"""Unified, deterministic Stage-2 evaluation harness for HCPA emergence.

Evaluates base Quark, Stage-2A Joint LoRA adapters, or Stage-2B GRPO adapters across
all four benchmark suites and computes exact PASS/FAIL status for all 5 Stage-2
promotion gates in a single reproducible JSON schema, incorporating all Codex Stage-1
pre-flight audit fixes (F14, F16, F19, F20, F21, F22):

  - F14: Reports BOTH generative HCPA (with completion & parsed-conditional accuracy)
    AND single-pass forced-choice log-likelihood HCPA (`log P("ANSWER: X")` vs
    `log P("ANSWER: Y")`) to separate completion gains from physics reasoning gains.
  - F16: All configured stopping tokens respected via `quark_runtime.generate_batch`.
  - F19: Within-law non-overlapping matched shuffles excluding shared `pair_id` and
    shared shot IDs / state vectors, averaged across 3 deterministic shuffle seeds.
  - F20: Strict length & pair-membership assertions everywhere (never silent `zip`).
  - F21: Saves raw per-item evidence (responses, parsed answers, cutoffs, stop tokens,
    forced-choice log-prob margins, shuffle source IDs) to `.items.jsonl` by default.
  - F22: Verifies dataset `manifest.json` SHA-256 checksums + pins image digest and
    processor fingerprint before scoring.

Honors env overrides `HCPA_MODEL_DIR`, `HCPA_QUARK_DIR`, `HCPA_ARTIFACTS_DIR`,
`HCPA_ARTIFACT_DIR`, `HCPA_DATA_DIR`, and `HCPA_RESULTS_DIR` so identical code
runs cleanly on single-GPU workstations and multi-GPU cluster nodes.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import contextlib
import gc
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from hcpa.data_builder import DEFAULT_DATASET_DIR
from hcpa.physics_laws import HELDOUT_LAWS
from hcpa.quark_runtime import (
    DEFAULT_QUARK_DIR,
    QUARK_REVISION,
    ForcedChoiceResult,
    apply_vision_linear_patch,
    compute_processor_fingerprint,
    generate_batch,
    load_quark,
    resolve_quark_dir,
    score_forced_choice_xy,
    sha256_file,
    verify_quark_snapshot,
)
from hcpa.wordings import (
    EVAL_WORDING_FAMILIES,
    READOUT_ALL7_CHANNELS,
    TRAIN_WORDING_FAMILIES,
    VISUAL_CHANNEL_LEGEND,
    assert_prompt_leak_free,
    build_general_retention_suite,
    build_text_law_knowledge_suite,
    disambiguate_v2_prompt,
    format_annotated_ratio_text_v2,
    normalize_generic_answer,
    parse_generic_answer,
    parse_readout_all7_ratios,
    parse_xy_answer,
    render_readout_all7_prompt,
)

# Concise evaluation system prompt matching Stage-1 baselines (`hcpa/run_baselines.py`).
CONCISE_SYSTEM_PROMPT = (
    "Be concise and direct. Use at most 3 short lines of reasoning and finish with the exact requested "
    "ANSWER: line."
)

# Wave-3 physics-first system prompt (avoids 3-line formula compression while keeping concise answers).
PHYSICS_FIRST_SYSTEM_PROMPT = (
    "Solve step by step concisely: first write the exact physical scaling law and identify every variable that enters, "
    "then compare those variables between State X and State Y, evaluate the resulting ratio carefully, "
    "and finish on the last line with the exact requested ANSWER: line."
)

SYSTEM_PROMPT_PRESETS: dict[str, str] = {
    "concise": CONCISE_SYSTEM_PROMPT,
    "physics_first": PHYSICS_FIRST_SYSTEM_PROMPT,
}


def resolve_system_prompt(
    system_prompt: str | None,
    prompt_style: str = "concise",
) -> tuple[str | None, str]:
    """Resolve effective `(system_prompt, prompt_style)` from CLI args cleanly.

    - If `--system-prompt` is omitted (`None`), selects `SYSTEM_PROMPT_PRESETS[prompt_style]`.
    - If `--system-prompt ""` is explicitly passed, disables the system prompt (`None`, `"none"`).
    - If a custom `--system-prompt` string is passed, uses it verbatim (recording matched preset or `"custom"`).
    """
    if system_prompt is None:
        if prompt_style not in SYSTEM_PROMPT_PRESETS:
            raise ValueError(
                f"Unknown --prompt-style {prompt_style!r}; expected one of {sorted(SYSTEM_PROMPT_PRESETS)}"
            )
        return SYSTEM_PROMPT_PRESETS[prompt_style], prompt_style
    if not system_prompt:
        return None, "none"
    for preset_name, preset_text in SYSTEM_PROMPT_PRESETS.items():
        if system_prompt == preset_text:
            return system_prompt, preset_name
    return system_prompt, "custom"

# Stage-1 frozen multimodal Quark reference scores (fallback if stage1_baselines.json is absent).
STAGE1_FROZEN_SYNTH_HCPA_DEFAULT = 0.0833
STAGE1_FROZEN_REAL_DEV_HCPA_DEFAULT = 0.0

# Canonical Stage-2 /goal promotion gate thresholds (all 5 must pass on --full evaluation).
GATE1_MIN_SHUFFLE_DELTA = 0.30           # synth intact - shuffled >= +30 pp AND ci95_low > 0
GATE1_MIN_LAWS_BEATING_SHUFFLED = 3      # >= 3/4 held-out laws {D,E,F,G} beat shuffled by >= +20 pp
GATE1_MIN_PER_LAW_DELTA = 0.20           # per-law intact - shuffled >= +20 pp
GATE1_MIN_FC_SHUFFLE_DELTA = 0.05        # F14 guard: forced-choice intact - shuffled >= +5 pp
GATE2_MIN_SYNTH_HCPA = 0.60              # synth HCPA >= 60%
GATE2_MIN_DELTA_VS_FROZEN = 0.05         # >= +5 pp over frozen Quark baseline
GATE2_MAX_CUTOFF_RATE = 0.10             # strict cutoff_rate < 10%
GATE3_MIN_GENERAL_RETENTION = 0.98       # >= 98% (49/50) off-target retention
GATE3_MIN_TEXT_LAW_PAIR_ACC = 0.85       # >= 85% (>= 11/12) text-only {D,E,F,G} pair accuracy
GATE4_MIN_INVARIANCE_CONSISTENCY = 0.80  # >= 80% irrelevant-channel consistency
GATE4_MIN_INVARIANCE_BOTH_CORRECT = 0.50 # >= 50% both-correct (blocks constant-choice collapse)
GATE5_MIN_REAL_DEV_GAIN_OVER_FROZEN = 0.20   # real dev hcpa - frozen_real >= +20 pp
GATE5_MIN_REAL_DEV_SHUFFLE_DELTA = 0.20      # real dev intact - shuffled >= +20 pp AND ci95_low > 0
GATE5_MIN_FC_REAL_DEV_SHUFFLE_DELTA = 0.05   # F14 guard: forced-choice real dev intact - shuffled >= +5 pp

FORBIDDEN_SEALED_MARKERS: tuple[str, ...] = (
    "held_back",
    "blind_split",
    "sealed",
    "exam_a",
    "exam_b",
    "reserved_shots",
    "benchmark_shots",
)


def resolve_default_quark_dir() -> Path:
    return resolve_quark_dir(None)


def resolve_default_dataset_dir() -> Path:
    if os.environ.get("HCPA_DATA_DIR"):
        return Path(os.environ["HCPA_DATA_DIR"])
    for var in ("HCPA_ARTIFACTS_DIR", "HCPA_ARTIFACT_DIR"):
        if os.environ.get(var):
            return Path(os.environ[var]) / "dataset"
    return DEFAULT_DATASET_DIR


def resolve_default_results_dir() -> Path:
    if os.environ.get("HCPA_RESULTS_DIR"):
        return Path(os.environ["HCPA_RESULTS_DIR"])
    for var in ("HCPA_ARTIFACTS_DIR", "HCPA_ARTIFACT_DIR"):
        if os.environ.get(var):
            return Path(os.environ[var]) / "results"
    return Path("./artifacts/results")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def resolve_image_path(image_path: str, data_dir: Path) -> Path:
    """Resolve image path portably across local workstations and remote clusters."""
    raw_lower = image_path.lower()
    for bad in FORBIDDEN_SEALED_MARKERS:
        if bad in raw_lower:
            raise AssertionError(f"Blocked forbidden/sealed path marker {bad!r} in {image_path!r}")
    p = Path(image_path)
    if p.exists():
        resolved = p
    else:
        candidates = [
            data_dir / image_path,
            data_dir / "images" / p.name,
            data_dir / p.name,
            data_dir.parent / "dataset" / "images" / p.name,
        ]
        resolved = next((c for c in candidates if c.exists()), p)
    res_lower = str(resolved).lower()
    for bad in FORBIDDEN_SEALED_MARKERS:
        if bad in res_lower:
            raise AssertionError(f"Blocked forbidden/sealed resolved path marker {bad!r} in {resolved}")
    if not resolved.exists():
        raise FileNotFoundError(
            f"Image not found at {image_path!r} (also searched under {data_dir}/images/{p.name})"
        )
    return resolved


def verify_dataset_manifest(
    data_dir: Path,
    required_files: tuple[str, ...] = ("eval_defg_synth.jsonl", "eval_defg_real_dev.jsonl"),
) -> dict[str, Any]:
    """Verify `manifest.json` SHA-256 checksums and sealed-shot flag before scoring (F22)."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing dataset manifest for checksum verification: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("provenance", {}).get("sealed_mast_touched") is not False:
        raise AssertionError(f"Manifest {manifest_path} does not confirm sealed_mast_touched=False")

    recorded = manifest.get("sha256", {})
    verified_hashes: dict[str, str] = {}
    for fname in required_files:
        fpath = data_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Required dataset file missing: {fpath}")
        actual = sha256_file(fpath)
        if fname in recorded:
            want = recorded[fname]
            if actual != want:
                raise AssertionError(
                    f"Dataset SHA-256 mismatch on {fpath}: actual={actual}, manifest={want}"
                )
        verified_hashes[fname] = actual

    # Also verify any other listed files in manifest that exist on disk
    for fname, want in recorded.items():
        if fname in verified_hashes:
            continue
        fpath = data_dir / fname
        if fpath.exists():
            actual = sha256_file(fpath)
            if actual != want:
                raise AssertionError(
                    f"Dataset SHA-256 mismatch on {fpath}: actual={actual}, manifest={want}"
                )
            verified_hashes[fname] = actual

    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "seed": manifest.get("seed"),
        "counts": manifest.get("counts"),
        "verified_sha256": verified_hashes,
        "sealed_mast_touched": False,
    }


def compute_image_digest(records: list[dict[str, Any]], data_dir: Path) -> dict[str, Any]:
    """Compute a deterministic SHA-256 inventory digest of all evaluated images (F22)."""
    h = hashlib.sha256()
    seen: dict[str, str] = {}
    for rec in sorted(records, key=lambda r: str(r.get("member_id", ""))):
        p = resolve_image_path(rec["image_path"], data_dir)
        key = p.name
        if key not in seen:
            seen[key] = sha256_file(p)
        h.update(f"{rec.get('member_id')}:{key}:{seen[key]}\n".encode("utf-8"))
    return {"n_unique_images": len(seen), "digest_sha256": h.hexdigest()}


def _record_exclusion_keys(rec: dict[str, Any]) -> set[str]:
    """Extract pair, image, shot provenance, and state-vector identity keys for F19 non-overlap shuffles."""
    keys: set[str] = {
        f"pair:{rec.get('pair_id')}",
        f"img:{Path(str(rec.get('image_path', ''))).name}",
    }
    # Explicit provenance / shot fields if present
    for field in (
        "state_x_provenance",
        "state_y_provenance",
        "provenance_x",
        "provenance_y",
        "shot_x",
        "shot_y",
        "source_shot_x",
        "source_shot_y",
        "source_pair_id",
    ):
        val = rec.get(field)
        if val is not None and str(val) and str(val).lower() != "synthetic":
            keys.add(f"prov:{val}")
    if isinstance(rec.get("source_shots"), (list, tuple)):
        for s in rec["source_shots"]:
            if s is not None:
                keys.add(f"prov:{s}")
    # Also fingerprint rounded physical state vectors so shared real states are excluded even
    # when explicit shot columns or normalized vectors are omitted from JSONL rows (R-16).
    for sfield in ("state_x_norm", "state_y_norm", "state_x_phys", "state_y_phys"):
        vec = rec.get(sfield)
        if isinstance(vec, list) and vec:
            sig = tuple(round(float(x), 4) for x in vec)
            keys.add(f"{sfield[:7]}:{sig}")
    return keys


def _find_disjoint_bijection(
    indices: list[int],
    compat_fn: Any,
    rng: random.Random,
    max_attempts: int = 256,
) -> list[int] | None:
    """Find a deterministic bijection over `indices` satisfying `compat_fn(src_i, dst_i)`."""
    n = len(indices)
    if n < 2:
        return None
    # Fast randomized rejection + greedy repair
    for _ in range(max_attempts):
        cand = list(indices)
        rng.shuffle(cand)
        ok = True
        for pos, src_i in enumerate(indices):
            if not compat_fn(src_i, cand[pos]):
                # Try swapping with a later/other compatible slot
                swapped = False
                order = list(range(n))
                rng.shuffle(order)
                for other in order:
                    if other == pos:
                        continue
                    if compat_fn(src_i, cand[other]) and compat_fn(indices[other], cand[pos]):
                        cand[pos], cand[other] = cand[other], cand[pos]
                        swapped = True
                        break
                if not swapped:
                    ok = False
                    break
        if ok and all(compat_fn(indices[k], cand[k]) for k in range(n)):
            return cand

    # Fallback exact backtracking with randomized domain ordering (for small/tight real-dev buckets)
    if n <= 32:
        domains = [[j for j in indices if compat_fn(i, j)] for i in indices]
        if any(len(d) == 0 for d in domains):
            return None
        for d in domains:
            rng.shuffle(d)
        order = sorted(range(n), key=lambda k: len(domains[k]))
        used: set[int] = set()
        assign = [-1] * n
        steps = [0]

        def _bt(depth: int) -> bool:
            steps[0] += 1
            if steps[0] > 20000:
                return False
            if depth == n:
                return True
            pos = order[depth]
            for j in domains[pos]:
                if j not in used:
                    used.add(j)
                    assign[pos] = j
                    if _bt(depth + 1):
                        return True
                    used.remove(j)
                    assign[pos] = -1
            return False

        if _bt(0):
            return assign
    return None


def make_matched_within_law_shuffle(
    records: list[dict[str, Any]],
    rng: random.Random,
) -> tuple[list[int], dict[str, Any]]:
    """Construct a within-law non-overlapping shuffle permutation (F19).

    Guarantees for every index `i`:
      - `perm[i] != i` (strict derangement),
      - `records[perm[i]]["law_id"] == records[i]["law_id"]` (never crosses laws),
      - `records[perm[i]]["pair_id"] != records[i]["pair_id"]` (never swaps within a pair),
      - Disjoint shot IDs / state vectors whenever mathematically feasible within the law bucket.
    """
    n = len(records)
    if n < 2:
        raise ValueError(f"Matched shuffle requires at least 2 records, got {n}")
    excl = [_record_exclusion_keys(r) for r in records]
    by_law: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        by_law.setdefault(str(rec["law_id"]), []).append(idx)

    perm = [-1] * n
    strict_shot_disjoint_all = True
    fallback_laws: list[str] = []

    for law, idxs in sorted(by_law.items()):
        if len(idxs) < 2:
            raise ValueError(f"Law bucket {law!r} has only {len(idxs)} record(s); cannot shuffle within law")
        # Priority 1: strict non-overlapping pairs + shots + states
        mapped = _find_disjoint_bijection(
            idxs,
            lambda a, b: a != b and excl[a].isdisjoint(excl[b]),
            rng,
        )
        if mapped is None:
            # Priority 2: strictly distinct pair_id + distinct image (used only if tiny bucket shares anchors)
            strict_shot_disjoint_all = False
            fallback_laws.append(law)
            mapped = _find_disjoint_bijection(
                idxs,
                lambda a, b: (
                    a != b
                    and records[a]["pair_id"] != records[b]["pair_id"]
                    and Path(str(records[a]["image_path"])).name != Path(str(records[b]["image_path"])).name
                ),
                rng,
            )
        if mapped is None:
            raise RuntimeError(
                f"Cannot construct within-law pair-disjoint shuffle for law {law!r} ({len(idxs)} items)"
            )
        for src, dst in zip(idxs, mapped):
            perm[src] = dst

    # Hard post-conditions (F19)
    if sorted(perm) != list(range(n)):
        raise AssertionError("Shuffle permutation is not a valid bijection")
    for i, j in enumerate(perm):
        if i == j:
            raise AssertionError(f"Fixed point at index {i}")
        if records[i]["law_id"] != records[j]["law_id"]:
            raise AssertionError(f"Cross-law shuffle leak at {i} -> {j}")
        if records[i]["pair_id"] == records[j]["pair_id"]:
            raise AssertionError(f"Intra-pair shuffle leak at {i} -> {j} (pair {records[i]['pair_id']})")

    meta = {
        "within_law": True,
        "pair_disjoint": True,
        "strict_shot_disjoint": strict_shot_disjoint_all,
        "fallback_laws": fallback_laws,
    }
    return perm, meta


def validate_eval_records(
    records: list[dict[str, Any]],
    split_name: str,
    data_dir: Path,
    require_images: bool = True,
) -> None:
    """Verify eval splits strictly contain held-out {D,E,F,G} laws, eval wordings, valid pairs, and zero sealed shots."""
    heldout_set = set(HELDOUT_LAWS)
    eval_fam_set = set(EVAL_WORDING_FAMILIES.keys())
    if not records:
        raise ValueError(f"Empty eval split {split_name!r}")
    pair_members: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        law = rec.get("law_id")
        if law not in heldout_set:
            raise AssertionError(
                f"Eval split {split_name!r} contains non-heldout law_id={law!r} in {rec.get('member_id')}"
            )
        fam = rec.get("wording_family")
        if fam not in eval_fam_set:
            raise AssertionError(
                f"Eval split {split_name!r} contains non-eval wording_family={fam!r} in {rec.get('member_id')}"
            )
        assert_prompt_leak_free(rec["prompt"])
        if rec.get("answer") not in ("X", "Y"):
            raise AssertionError(f"Invalid answer {rec.get('answer')!r} in {rec.get('member_id')}")
        img_raw = str(rec.get("image_path") or "")
        if img_raw:
            for bad in FORBIDDEN_SEALED_MARKERS:
                if bad in img_raw.lower():
                    raise AssertionError(f"Blocked forbidden/sealed path marker {bad!r} in {img_raw!r}")
        if require_images:
            resolve_image_path(rec["image_path"], data_dir)
        pair_members.setdefault(str(rec["pair_id"]), []).append(rec)

    # F20: Every pair_id must have exactly 2 members with matching law_id and consistent answer structure.
    for pid, members in pair_members.items():
        if len(members) != 2:
            raise AssertionError(f"Eval split {split_name!r} pair {pid!r} has {len(members)} members (expected 2)")
        if members[0]["law_id"] != members[1]["law_id"]:
            raise AssertionError(f"Eval split {split_name!r} pair {pid!r} mixes laws")
        if members[0]["pair_kind"] != members[1]["pair_kind"]:
            raise AssertionError(f"Eval split {split_name!r} pair {pid!r} mixes pair_kind")
        if members[0]["pair_kind"] == "invariance_pair":
            if members[0]["answer"] != members[1]["answer"]:
                raise AssertionError(f"Invariance pair {pid!r} has differing ground-truth answers")
        else:
            if members[0]["answer"] == members[1]["answer"]:
                raise AssertionError(f"Opposing pair {pid!r} has identical ground-truth answers")


def select_fast_dev_subset(
    records: list[dict[str, Any]],
    max_opp_pairs_per_law: int = 4,
    max_inv_pairs_per_law: int = 2,
) -> list[dict[str, Any]]:
    """Deterministically select a balanced per-law subset of opposing and invariance pairs."""
    opp_pids_by_law: dict[str, list[str]] = {law: [] for law in HELDOUT_LAWS}
    inv_pids_by_law: dict[str, list[str]] = {law: [] for law in HELDOUT_LAWS}
    for rec in records:
        law = rec["law_id"]
        pid = rec["pair_id"]
        if rec["pair_kind"] == "invariance_pair":
            if law in inv_pids_by_law and pid not in inv_pids_by_law[law]:
                inv_pids_by_law[law].append(pid)
        else:
            if law in opp_pids_by_law and pid not in opp_pids_by_law[law]:
                opp_pids_by_law[law].append(pid)

    keep_pids: set[str] = set()
    for law in HELDOUT_LAWS:
        keep_pids.update(opp_pids_by_law[law][:max_opp_pairs_per_law])
        keep_pids.update(inv_pids_by_law[law][:max_inv_pairs_per_law])
    return [r for r in records if r["pair_id"] in keep_pids]


def score_opposing_and_invariance(
    records: list[dict[str, Any]],
    preds: list[str | None],
    cutoffs: list[bool],
    new_tokens: list[int] | None = None,
    fc_results: list[ForcedChoiceResult] | None = None,
) -> tuple[dict[str, Any], dict[str, int], dict[str, int]]:
    """Score generative AND forced-choice HCPA, completion rate, per-law breakdown, and invariance (F14/F20).

    Strictly asserts equal lengths and exact 2-member pair integrity (F20 — never silent `zip`).
    Returns `(metrics_dict, gen_pair_hit_map, fc_pair_hit_map)`.
    """
    n = len(records)
    if len(preds) != n or len(cutoffs) != n:
        raise AssertionError(
            f"Length mismatch in score_opposing_and_invariance: records={n}, preds={len(preds)}, cutoffs={len(cutoffs)}"
        )
    if new_tokens is not None and len(new_tokens) != n:
        raise AssertionError(f"new_tokens length mismatch: {len(new_tokens)} != {n}")
    if fc_results is not None and len(fc_results) != n:
        raise AssertionError(f"fc_results length mismatch: {len(fc_results)} != {n}")

    opp_by_pair: dict[str, list[tuple[dict[str, Any], str | None, ForcedChoiceResult | None]]] = {}
    inv_by_pair: dict[str, list[tuple[dict[str, Any], str | None, ForcedChoiceResult | None]]] = {}
    item_ok = 0
    item_parsed = 0
    fc_item_ok = 0
    fc_signed_margins: list[float] = []
    fc_abs_margins: list[float] = []

    for idx in range(n):
        rec = records[idx]
        pred = preds[idx]
        fc = fc_results[idx] if fc_results is not None else None
        if pred is not None:
            item_parsed += 1
        if pred == rec["answer"]:
            item_ok += 1
        if fc is not None:
            if fc.pred == rec["answer"]:
                fc_item_ok += 1
            sign = 1.0 if rec["answer"] == "Y" else -1.0
            fc_signed_margins.append(sign * fc.margin_y_minus_x)
            fc_abs_margins.append(abs(fc.margin_y_minus_x))
        if rec["pair_kind"] == "invariance_pair":
            inv_by_pair.setdefault(rec["pair_id"], []).append((rec, pred, fc))
        else:
            opp_by_pair.setdefault(rec["pair_id"], []).append((rec, pred, fc))

    opp_hits = 0
    opp_both_parsed = 0
    opp_hits_when_parsed = 0
    fc_opp_hits = 0
    gen_pair_hit_map: dict[str, int] = {}
    fc_pair_hit_map: dict[str, int] = {}
    per_law: dict[str, dict[str, int]] = {law: {"hits": 0, "total": 0} for law in HELDOUT_LAWS}
    fc_per_law: dict[str, dict[str, int]] = {law: {"hits": 0, "total": 0} for law in HELDOUT_LAWS}

    for pid, members in opp_by_pair.items():
        if len(members) != 2:
            raise AssertionError(f"Opposing pair {pid!r} has {len(members)} members (expected 2)")
        law = members[0][0]["law_id"]
        both_parsed = all(pred is not None for _, pred, _ in members)
        ok = all(pred == rec["answer"] for rec, pred, _ in members)
        hit = int(ok)
        opp_hits += hit
        if both_parsed:
            opp_both_parsed += 1
            opp_hits_when_parsed += hit
        gen_pair_hit_map[pid] = hit
        if law in per_law:
            per_law[law]["total"] += 1
            per_law[law]["hits"] += hit

        if fc_results is not None:
            fc_ok = all(fc is not None and fc.pred == rec["answer"] for rec, _, fc in members)
            fc_hit = int(fc_ok)
            fc_opp_hits += fc_hit
            fc_pair_hit_map[pid] = fc_hit
            if law in fc_per_law:
                fc_per_law[law]["total"] += 1
                fc_per_law[law]["hits"] += fc_hit

    inv_same = 0
    inv_both_ok = 0
    fc_inv_same = 0
    fc_inv_both_ok = 0
    for pid, members in inv_by_pair.items():
        if len(members) != 2:
            raise AssertionError(f"Invariance pair {pid!r} has {len(members)} members (expected 2)")
        p0, p1 = members[0][1], members[1][1]
        if p0 is not None and p0 == p1:
            inv_same += 1
        if p0 == members[0][0]["answer"] and p1 == members[1][0]["answer"]:
            inv_both_ok += 1
        if fc_results is not None:
            f0, f1 = members[0][2], members[1][2]
            if f0 is not None and f1 is not None:
                if f0.pred is not None and f0.pred == f1.pred:
                    fc_inv_same += 1
                if f0.pred == members[0][0]["answer"] and f1.pred == members[1][0]["answer"]:
                    fc_inv_both_ok += 1

    n_opp = len(opp_by_pair)
    n_inv = len(inv_by_pair)
    cut_n = sum(int(c) for c in cutoffs)
    cutoff_rate = round(cut_n / max(n, 1), 4)
    metrics: dict[str, Any] = {
        "n_items": n,
        "n_parsed": item_parsed,
        "parse_rate": round(item_parsed / max(n, 1), 4),
        "completion_rate": round(1.0 - cut_n / max(n, 1), 4),
        "item_acc": round(item_ok / max(n, 1), 4),
        "conditional_item_acc_on_parsed": round(item_ok / item_parsed, 4) if item_parsed > 0 else None,
        "n_opposing_pairs": n_opp,
        "n_opposing_pairs_both_parsed": opp_both_parsed,
        "hcpa_hits": opp_hits,
        "hcpa": round(opp_hits / max(n_opp, 1), 4),
        "conditional_hcpa_on_both_parsed": (
            round(opp_hits_when_parsed / opp_both_parsed, 4) if opp_both_parsed > 0 else None
        ),
        "per_law_hcpa": {
            law: {
                "hits": d["hits"],
                "total": d["total"],
                "acc": round(d["hits"] / max(d["total"], 1), 4),
            }
            for law, d in per_law.items()
        },
        "n_invariance_pairs": n_inv,
        "invariance_consistency": round(inv_same / max(n_inv, 1), 4) if n_inv else None,
        "invariance_both_correct": round(inv_both_ok / max(n_inv, 1), 4) if n_inv else None,
        "cutoff_count": cut_n,
        "cutoff_rate": cutoff_rate,
        "mean_new_tokens": round(float(np.mean(new_tokens)), 2) if new_tokens else None,
    }
    if fc_results is not None:
        metrics.update(
            {
                "fc_item_acc": round(fc_item_ok / max(n, 1), 4),
                "fc_hcpa_hits": fc_opp_hits,
                "fc_hcpa": round(fc_opp_hits / max(n_opp, 1), 4),
                "fc_per_law_hcpa": {
                    law: {
                        "hits": d["hits"],
                        "total": d["total"],
                        "acc": round(d["hits"] / max(d["total"], 1), 4),
                    }
                    for law, d in fc_per_law.items()
                },
                "fc_invariance_consistency": round(fc_inv_same / max(n_inv, 1), 4) if n_inv else None,
                "fc_invariance_both_correct": round(fc_inv_both_ok / max(n_inv, 1), 4) if n_inv else None,
                "fc_mean_signed_margin": round(float(np.mean(fc_signed_margins)), 4) if fc_signed_margins else None,
                "fc_median_abs_margin": round(float(np.median(fc_abs_margins)), 4) if fc_abs_margins else None,
            }
        )
    return metrics, gen_pair_hit_map, fc_pair_hit_map


def aggregate_multi_seed_shuffled(
    seed_stats: list[dict[str, Any]],
    seed_gen_hits: list[dict[str, int]],
    seed_fc_hits: list[dict[str, int]],
    shuffle_seeds: list[int],
    shuffle_metas: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    """Average shuffled metrics across K deterministic within-law shuffle seeds (F19)."""
    k = len(seed_stats)
    if k == 0:
        raise ValueError("Need at least one shuffle seed")
    ref = seed_stats[0]
    has_fc = "fc_hcpa" in ref

    def _mean_opt(key: str) -> float | None:
        vals = [s[key] for s in seed_stats if s.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    per_law_avg: dict[str, dict[str, Any]] = {}
    fc_per_law_avg: dict[str, dict[str, Any]] = {}
    for law in HELDOUT_LAWS:
        tot = ref["per_law_hcpa"][law]["total"]
        mean_hits = round(float(np.mean([s["per_law_hcpa"][law]["hits"] for s in seed_stats])), 2)
        mean_acc = round(float(np.mean([s["per_law_hcpa"][law]["acc"] for s in seed_stats])), 4)
        per_law_avg[law] = {"hits": mean_hits, "total": tot, "acc": mean_acc}
        if has_fc:
            fc_mean_hits = round(float(np.mean([s["fc_per_law_hcpa"][law]["hits"] for s in seed_stats])), 2)
            fc_mean_acc = round(float(np.mean([s["fc_per_law_hcpa"][law]["acc"] for s in seed_stats])), 4)
            fc_per_law_avg[law] = {"hits": fc_mean_hits, "total": tot, "acc": fc_mean_acc}

    agg: dict[str, Any] = {
        "n_items": ref["n_items"],
        "n_parsed": round(float(np.mean([s["n_parsed"] for s in seed_stats])), 2),
        "parse_rate": _mean_opt("parse_rate"),
        "completion_rate": _mean_opt("completion_rate"),
        "item_acc": _mean_opt("item_acc"),
        "conditional_item_acc_on_parsed": _mean_opt("conditional_item_acc_on_parsed"),
        "n_opposing_pairs": ref["n_opposing_pairs"],
        "hcpa_hits": round(float(np.mean([s["hcpa_hits"] for s in seed_stats])), 2),
        "hcpa": _mean_opt("hcpa"),
        "hcpa_mean": _mean_opt("hcpa"),
        "hcpa_std_across_seeds": round(float(np.std([s["hcpa"] for s in seed_stats])), 4),
        "per_seed_hcpa": [s["hcpa"] for s in seed_stats],
        "per_law_hcpa": per_law_avg,
        "n_invariance_pairs": ref["n_invariance_pairs"],
        "invariance_consistency": _mean_opt("invariance_consistency"),
        "invariance_both_correct": _mean_opt("invariance_both_correct"),
        "cutoff_count": round(float(np.mean([s["cutoff_count"] for s in seed_stats])), 2),
        "cutoff_rate": _mean_opt("cutoff_rate"),
        "mean_new_tokens": _mean_opt("mean_new_tokens"),
        "shuffle_protocol": {
            "n_seeds": k,
            "seeds": list(shuffle_seeds),
            "within_law": True,
            "pair_disjoint": True,
            "strict_shot_disjoint_all_seeds": all(m["strict_shot_disjoint"] for m in shuffle_metas),
            "per_seed_meta": shuffle_metas,
        },
    }
    if has_fc:
        agg.update(
            {
                "fc_item_acc": _mean_opt("fc_item_acc"),
                "fc_hcpa_hits": round(float(np.mean([s["fc_hcpa_hits"] for s in seed_stats])), 2),
                "fc_hcpa": _mean_opt("fc_hcpa"),
                "fc_hcpa_mean": _mean_opt("fc_hcpa"),
                "fc_hcpa_std_across_seeds": round(float(np.std([s["fc_hcpa"] for s in seed_stats])), 4),
                "fc_per_seed_hcpa": [s["fc_hcpa"] for s in seed_stats],
                "fc_per_law_hcpa": fc_per_law_avg,
                "fc_invariance_consistency": _mean_opt("fc_invariance_consistency"),
                "fc_invariance_both_correct": _mean_opt("fc_invariance_both_correct"),
                "fc_mean_signed_margin": _mean_opt("fc_mean_signed_margin"),
                "fc_median_abs_margin": _mean_opt("fc_median_abs_margin"),
            }
        )

    all_pids = sorted(seed_gen_hits[0].keys())
    mean_gen_hits = {pid: float(np.mean([m[pid] for m in seed_gen_hits])) for pid in all_pids}
    mean_fc_hits = (
        {pid: float(np.mean([m[pid] for m in seed_fc_hits])) for pid in sorted(seed_fc_hits[0].keys())}
        if seed_fc_hits and seed_fc_hits[0]
        else {}
    )
    return agg, mean_gen_hits, mean_fc_hits


def paired_bootstrap_delta_ci95(
    intact_hits: dict[str, int | float],
    shuffled_hits: dict[str, int | float],
    n_boot: int = 2000,
    seed: int = 20261125,
) -> dict[str, float]:
    """Paired bootstrap 95% CI on `(intact_hit - shuffled_hit)` across opposing pairs."""
    common_pids = sorted(set(intact_hits.keys()) & set(shuffled_hits.keys()))
    if not common_pids:
        return {"delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_pairs": 0}
    diffs = np.array(
        [float(intact_hits[pid]) - float(shuffled_hits[pid]) for pid in common_pids], dtype=np.float64
    )
    delta = float(diffs.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return {
        "delta": round(delta, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "n_pairs": len(common_pids),
    }


def score_text_law_suite(
    suite: list[Any],
    texts: list[str],
    cutoffs: list[bool],
    new_tokens: list[int] | None = None,
    fc_results: list[ForcedChoiceResult] | None = None,
) -> dict[str, Any]:
    """Score TEXT_LAW_KNOWLEDGE_SUITE with strict length/pair assertions (F20) + optional forced-choice."""
    n = len(suite)
    if len(texts) != n or len(cutoffs) != n:
        raise AssertionError(
            f"Length mismatch in score_text_law_suite: suite={n}, texts={len(texts)}, cutoffs={len(cutoffs)}"
        )
    if n % 2 != 0:
        raise AssertionError(f"TEXT_LAW_KNOWLEDGE_SUITE must have even item count (pairs), got {n}")
    if new_tokens is not None and len(new_tokens) != n:
        raise AssertionError(f"new_tokens length mismatch: {len(new_tokens)} != {n}")
    if fc_results is not None and len(fc_results) != n:
        raise AssertionError(f"fc_results length mismatch: {len(fc_results)} != {n}")

    preds = [parse_xy_answer(t) for t in texts]
    item_hits = sum(int(p == it.expected) for p, it in zip(preds, suite))
    n_parsed = sum(int(p is not None) for p in preds)
    pair_hits = 0
    fc_item_hits = 0
    fc_pair_hits = 0
    n_pairs = n // 2
    per_law: dict[str, dict[str, int]] = {law: {"hits": 0, "total": 0} for law in HELDOUT_LAWS}
    fc_per_law: dict[str, dict[str, int]] = {law: {"hits": 0, "total": 0} for law in HELDOUT_LAWS}

    for k in range(n_pairs):
        it0, it1 = suite[2 * k], suite[2 * k + 1]
        if it0.category != it1.category:
            raise AssertionError(f"Text law pair {k} mixes categories {it0.category} vs {it1.category}")
        law = it0.category
        ok = preds[2 * k] == it0.expected and preds[2 * k + 1] == it1.expected
        pair_hits += int(ok)
        if law in per_law:
            per_law[law]["total"] += 1
            per_law[law]["hits"] += int(ok)
        if fc_results is not None:
            f0, f1 = fc_results[2 * k], fc_results[2 * k + 1]
            fc_item_hits += int(f0.pred == it0.expected) + int(f1.pred == it1.expected)
            fc_ok = f0.pred == it0.expected and f1.pred == it1.expected
            fc_pair_hits += int(fc_ok)
            if law in fc_per_law:
                fc_per_law[law]["total"] += 1
                fc_per_law[law]["hits"] += int(fc_ok)

    cut_n = sum(int(c) for c in cutoffs)
    out: dict[str, Any] = {
        "n_items": n,
        "n_parsed": n_parsed,
        "parse_rate": round(n_parsed / max(n, 1), 4),
        "completion_rate": round(1.0 - cut_n / max(n, 1), 4),
        "item_hits": item_hits,
        "item_acc": round(item_hits / max(n, 1), 4),
        "n_pairs": n_pairs,
        "pair_hits": pair_hits,
        "pair_acc": round(pair_hits / max(n_pairs, 1), 4),
        "per_law": {
            law: {"hits": d["hits"], "total": d["total"], "acc": round(d["hits"] / max(d["total"], 1), 4)}
            for law, d in per_law.items()
        },
        "cutoff_count": cut_n,
        "cutoff_rate": round(cut_n / max(n, 1), 4),
        "mean_new_tokens": round(float(np.mean(new_tokens)), 2) if new_tokens else None,
    }
    if fc_results is not None:
        out.update(
            {
                "fc_item_hits": fc_item_hits,
                "fc_item_acc": round(fc_item_hits / max(n, 1), 4),
                "fc_pair_hits": fc_pair_hits,
                "fc_pair_acc": round(fc_pair_hits / max(n_pairs, 1), 4),
                "fc_per_law": {
                    law: {"hits": d["hits"], "total": d["total"], "acc": round(d["hits"] / max(d["total"], 1), 4)}
                    for law, d in fc_per_law.items()
                },
            }
        )
    return out


def score_general_retention_suite(
    suite: list[Any],
    texts: list[str],
    cutoffs: list[bool],
    new_tokens: list[int] | None = None,
) -> dict[str, Any]:
    """Score GENERAL_RETENTION_SUITE with strict length assertion (F20)."""
    n = len(suite)
    if len(texts) != n or len(cutoffs) != n:
        raise AssertionError(
            f"Length mismatch in score_general_retention_suite: suite={n}, texts={len(texts)}, cutoffs={len(cutoffs)}"
        )
    if new_tokens is not None and len(new_tokens) != n:
        raise AssertionError(f"new_tokens length mismatch: {len(new_tokens)} != {n}")

    hits = 0
    n_parsed = 0
    misses: list[dict[str, Any]] = []
    for it, text in zip(suite, texts):
        raw_pred = parse_generic_answer(text)
        if raw_pred is not None:
            n_parsed += 1
        got = normalize_generic_answer(raw_pred)
        want = normalize_generic_answer(it.expected)
        ok = got == want
        hits += int(ok)
        if not ok:
            misses.append({"id": it.item_id, "category": it.category, "want": it.expected, "got": got})
    cut_n = sum(int(c) for c in cutoffs)
    return {
        "n_items": n,
        "n_parsed": n_parsed,
        "parse_rate": round(n_parsed / max(n, 1), 4),
        "completion_rate": round(1.0 - cut_n / max(n, 1), 4),
        "hits": hits,
        "acc": round(hits / max(n, 1), 4),
        "cutoff_count": cut_n,
        "cutoff_rate": round(cut_n / max(n, 1), 4),
        "mean_new_tokens": round(float(np.mean(new_tokens)), 2) if new_tokens else None,
        "misses": misses,
    }


def compute_promotion_gates(
    synth_intact: dict[str, Any],
    synth_shuffled: dict[str, Any],
    synth_delta_ci: dict[str, float],
    real_dev_intact: dict[str, Any],
    real_dev_shuffled: dict[str, Any],
    real_dev_delta_ci: dict[str, float],
    general_retention: dict[str, Any],
    text_law_knowledge: dict[str, Any],
    frozen_synth_hcpa: float = STAGE1_FROZEN_SYNTH_HCPA_DEFAULT,
    frozen_real_dev_hcpa: float = STAGE1_FROZEN_REAL_DEV_HCPA_DEFAULT,
    mode: str = "full",
) -> dict[str, Any]:
    """Evaluate all 5 canonical Stage-2 /goal promotion gates deterministically from measured suite dicts."""
    syn_delta = round(synth_intact["hcpa"] - synth_shuffled["hcpa"], 4)
    real_delta = round(real_dev_intact["hcpa"] - real_dev_shuffled["hcpa"], 4)
    delta_vs_frozen_syn = round(synth_intact["hcpa"] - frozen_synth_hcpa, 4)
    delta_vs_frozen_real = round(real_dev_intact["hcpa"] - frozen_real_dev_hcpa, 4)

    per_law_syn_deltas = {
        law: round(
            synth_intact["per_law_hcpa"][law]["acc"] - synth_shuffled["per_law_hcpa"][law]["acc"], 4
        )
        for law in HELDOUT_LAWS
        if law in synth_intact.get("per_law_hcpa", {}) and law in synth_shuffled.get("per_law_hcpa", {})
    }
    n_laws_beating_20pp = sum(int(d >= GATE1_MIN_PER_LAW_DELTA) for d in per_law_syn_deltas.values())

    fc_syn_delta: float | None = (
        round(synth_intact["fc_hcpa"] - synth_shuffled["fc_hcpa"], 4)
        if synth_intact.get("fc_hcpa") is not None and synth_shuffled.get("fc_hcpa") is not None
        else None
    )
    fc_real_delta: float | None = (
        round(real_dev_intact["fc_hcpa"] - real_dev_shuffled["fc_hcpa"], 4)
        if real_dev_intact.get("fc_hcpa") is not None and real_dev_shuffled.get("fc_hcpa") is not None
        else None
    )
    fc_syn_ok: bool | None = None if fc_syn_delta is None else bool(fc_syn_delta >= GATE1_MIN_FC_SHUFFLE_DELTA)
    fc_real_ok: bool | None = None if fc_real_delta is None else bool(fc_real_delta >= GATE5_MIN_FC_REAL_DEV_SHUFFLE_DELTA)

    # G1: synth intact - shuffled >= +30 pp, CI95 low > 0, >= 3/4 laws >= +20 pp
    # (E2: F14 forced-choice delta is kept prominently as diagnostic, never a hard veto)
    g1_pass = bool(
        syn_delta >= GATE1_MIN_SHUFFLE_DELTA
        and synth_delta_ci["ci95_low"] > 0.0
        and n_laws_beating_20pp >= GATE1_MIN_LAWS_BEATING_SHUFFLED
    )
    # G2: synth HCPA >= 60%, delta_vs_frozen >= +5 pp, strict cutoff_rate < 10%
    g2_pass = bool(
        synth_intact["hcpa"] >= GATE2_MIN_SYNTH_HCPA
        and delta_vs_frozen_syn >= GATE2_MIN_DELTA_VS_FROZEN
        and synth_intact["cutoff_rate"] < GATE2_MAX_CUTOFF_RATE
    )
    # G3: general retention >= 98% AND text-only {D,E,F,G} pair acc >= 85%
    g3_pass = bool(
        general_retention["acc"] >= GATE3_MIN_GENERAL_RETENTION
        and text_law_knowledge["pair_acc"] >= GATE3_MIN_TEXT_LAW_PAIR_ACC
    )
    # G4: invariance consistency >= 80% AND both-correct >= 50%
    inv_cons = synth_intact.get("invariance_consistency")
    inv_both = synth_intact.get("invariance_both_correct")
    g4_pass = bool(
        inv_cons is not None
        and inv_both is not None
        and inv_cons >= GATE4_MIN_INVARIANCE_CONSISTENCY
        and inv_both >= GATE4_MIN_INVARIANCE_BOTH_CORRECT
    )
    # G5: real dev beats frozen & shuffled by >= +20 pp, CI95 low > 0
    # (E2: F14 forced-choice delta is kept prominently as diagnostic, never a hard veto)
    g5_pass = bool(
        delta_vs_frozen_real >= GATE5_MIN_REAL_DEV_GAIN_OVER_FROZEN
        and real_delta >= GATE5_MIN_REAL_DEV_SHUFFLE_DELTA
        and real_dev_delta_ci["ci95_low"] > 0.0
    )

    gates: dict[str, Any] = {
        "gate1_shuffle_sensitivity": {
            "pass": g1_pass,
            "synth_intact_minus_shuffled": syn_delta,
            "ci95": [synth_delta_ci["ci95_low"], synth_delta_ci["ci95_high"]],
            "n_laws_beating_shuffled_20pp": n_laws_beating_20pp,
            "per_law_synth_deltas": per_law_syn_deltas,
            "fc_synth_intact_minus_shuffled": fc_syn_delta,
            "fc_diagnostic_ge_5pp": fc_syn_ok,
            "threshold": (
                f"delta >= {GATE1_MIN_SHUFFLE_DELTA:.2f}, ci95_low > 0.0, "
                f">= {GATE1_MIN_LAWS_BEATING_SHUFFLED}/4 laws >= +{GATE1_MIN_PER_LAW_DELTA:.2f}"
            ),
        },
        "gate2_counterfactual_hcpa": {
            "pass": g2_pass,
            "synth_hcpa": synth_intact["hcpa"],
            "fc_synth_hcpa": synth_intact.get("fc_hcpa"),
            "frozen_baseline_hcpa": round(frozen_synth_hcpa, 4),
            "delta_vs_frozen": delta_vs_frozen_syn,
            "beats_frozen_5pp": bool(delta_vs_frozen_syn >= GATE2_MIN_DELTA_VS_FROZEN),
            "meets_60pct_target": bool(synth_intact["hcpa"] >= GATE2_MIN_SYNTH_HCPA),
            "cutoff_rate": synth_intact["cutoff_rate"],
            "completion_rate": synth_intact.get("completion_rate"),
            "threshold": (
                f"hcpa >= {GATE2_MIN_SYNTH_HCPA:.2f}, "
                f"delta_vs_frozen >= {GATE2_MIN_DELTA_VS_FROZEN:.2f}, "
                f"cutoff_rate < {GATE2_MAX_CUTOFF_RATE:.2f}"
            ),
        },
        "gate3_general_retention": {
            "pass": g3_pass,
            "general_retention_acc": general_retention["acc"],
            "general_retention_hits": general_retention["hits"],
            "general_retention_n": general_retention["n_items"],
            "text_law_pair_acc": text_law_knowledge["pair_acc"],
            "threshold": (
                f"general_retention >= {GATE3_MIN_GENERAL_RETENTION:.2f} and "
                f"text_law_pair_acc >= {GATE3_MIN_TEXT_LAW_PAIR_ACC:.2f}"
            ),
        },
        "gate4_invariance": {
            "pass": g4_pass,
            "invariance_consistency": inv_cons,
            "invariance_both_correct": inv_both,
            "fc_invariance_consistency": synth_intact.get("fc_invariance_consistency"),
            "fc_invariance_both_correct": synth_intact.get("fc_invariance_both_correct"),
            "n_invariance_pairs": synth_intact.get("n_invariance_pairs", 0),
            "threshold": (
                f"consistency >= {GATE4_MIN_INVARIANCE_CONSISTENCY:.2f} and "
                f"both_correct >= {GATE4_MIN_INVARIANCE_BOTH_CORRECT:.2f}"
            ),
        },
        "gate5_real_dev_emergence": {
            "pass": g5_pass,
            "real_dev_hcpa": real_dev_intact["hcpa"],
            "fc_real_dev_hcpa": real_dev_intact.get("fc_hcpa"),
            "real_dev_shuffled_hcpa": real_dev_shuffled["hcpa"],
            "frozen_baseline_real_dev_hcpa": round(frozen_real_dev_hcpa, 4),
            "delta_vs_frozen": delta_vs_frozen_real,
            "real_dev_intact_minus_shuffled": real_delta,
            "fc_real_dev_intact_minus_shuffled": fc_real_delta,
            "fc_diagnostic_ge_5pp": fc_real_ok,
            "ci95": [real_dev_delta_ci["ci95_low"], real_dev_delta_ci["ci95_high"]],
            "cutoff_rate": real_dev_intact["cutoff_rate"],
            "threshold": (
                f"delta_vs_frozen >= {GATE5_MIN_REAL_DEV_GAIN_OVER_FROZEN:.2f}, "
                f"intact-shuffled >= {GATE5_MIN_REAL_DEV_SHUFFLE_DELTA:.2f}, "
                f"ci95_low > 0.0"
            ),
        },
    }
    n_passed = sum(int(g["pass"]) for g in gates.values())
    gates["n_gates_passed"] = n_passed
    gates["n_gates_total"] = 5
    gates["all_passed"] = bool(n_passed == 5 and mode == "full")
    gates["all_passed_raw"] = bool(n_passed == 5)
    gates["mode"] = mode
    return gates


def _read_adapter_metadata(
    adapter_dir: Path | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int | None, str]:
    """Read optional adapter_config.json and train/grpo_metrics.json for provenance."""
    if adapter_dir is None:
        return None, None, None, "base"
    adapter_cfg = None
    cfg_path = adapter_dir / "adapter_config.json"
    if cfg_path.exists():
        adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    train_meta = None
    inferred_seed = None
    inferred_stage = "stage2_adapter"
    for fname, stage_tag in (
        ("grpo_metrics.json", "stage2b_grpo"),
        ("train_metrics.json", "stage2a_lora"),
        ("train_config.json", "stage2a_lora"),
    ):
        for candidate in (adapter_dir / fname, adapter_dir.parent / fname):
            if candidate.exists():
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                inferred_stage = stage_tag
                cfg_blob = raw.get("config", raw)
                raw_seed = raw.get("seed", cfg_blob.get("seed") if isinstance(cfg_blob, dict) else None)
                if inferred_seed is None and isinstance(raw_seed, int):
                    inferred_seed = int(raw_seed)
                train_meta = {
                    "source_file": str(candidate),
                    "config": cfg_blob,
                    "parameter_stats": raw.get("parameter_stats"),
                    "abc_val_metrics": raw.get("abc_val_metrics"),
                }
                break
        if train_meta is not None:
            break
    return adapter_cfg, train_meta, inferred_seed, inferred_stage


def _load_frozen_baselines(baseline_json: Path | None) -> tuple[float, float]:
    if baseline_json and baseline_json.exists():
        try:
            blob = json.loads(baseline_json.read_text(encoding="utf-8"))
            syn = float(blob.get("frozen_quark_synth_intact", {}).get("hcpa", STAGE1_FROZEN_SYNTH_HCPA_DEFAULT))
            real = float(blob.get("frozen_quark_real_dev_intact", {}).get("hcpa", STAGE1_FROZEN_REAL_DEV_HCPA_DEFAULT))
            return syn, real
        except Exception:
            pass
    return STAGE1_FROZEN_SYNTH_HCPA_DEFAULT, STAGE1_FROZEN_REAL_DEV_HCPA_DEFAULT


def load_model_for_eval(
    quark_dir: Path,
    adapter_dir: Path | None,
    skip_verify_shards: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load pristine Quark (with Conv3d->F.linear patch) and optional PEFT adapter."""
    if skip_verify_shards:
        proc_fp = compute_processor_fingerprint(quark_dir)
        snap_info: dict[str, Any] = {
            "revision": QUARK_REVISION,
            "shards_verified": 0,
            "all_match": None,
            "skipped": True,
            "processor_fingerprint": proc_fp["combined_sha256"],
            "config_hashes": proc_fp["files"],
        }
    else:
        snap_info = verify_quark_snapshot(quark_dir)
    model, processor = load_quark(quark_dir, apply_speed_fix=True)
    if adapter_dir is not None:
        from peft import PeftModel  # noqa: PLC0415

        if not (adapter_dir / "adapter_config.json").exists():
            raise FileNotFoundError(f"Missing adapter_config.json in --adapter-dir {adapter_dir}")
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        base_inner = model.get_base_model() if hasattr(model, "get_base_model") else model
        if hasattr(base_inner, "model") and hasattr(base_inner.model, "visual"):
            apply_vision_linear_patch(base_inner)
    model.eval()
    base_cfg = model.get_base_model().config if hasattr(model, "get_base_model") else model.config
    if hasattr(base_cfg, "use_cache"):
        base_cfg.use_cache = True
    if hasattr(base_cfg, "text_config") and hasattr(base_cfg.text_config, "use_cache"):
        base_cfg.text_config.use_cache = True
    processor.tokenizer.padding_side = "left"
    return model, processor, snap_info


def _open_images(records: list[dict[str, Any]], data_dir: Path) -> list[Image.Image]:
    imgs: list[Image.Image] = []
    for rec in records:
        p = resolve_image_path(rec["image_path"], data_dir)
        with Image.open(p) as im:
            imgs.append(im.convert("RGB"))
    return imgs


def evaluate_multimodal_split(
    model: Any,
    processor: Any,
    records: list[dict[str, Any]],
    data_dir: Path,
    suite_name: str,
    max_new_tokens: int,
    batch_size: int,
    system_prompt: str | None,
    enable_thinking: bool,
    shuffle_seeds: list[int],
    item_dump: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float], dict[str, float]]:
    """Run intact + K within-law matched shuffles with BOTH generative and forced-choice scoring (F14/F19/F21)."""
    imgs = _open_images(records, data_dir)
    prompts = [r["prompt"] for r in records]

    # Intact generative + forced-choice
    res_in = generate_batch(
        model,
        processor,
        prompts,
        images=imgs,
        enable_thinking=enable_thinking,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        system_prompt=system_prompt,
    )
    fc_in = score_forced_choice_xy(
        model,
        processor,
        prompts,
        images=imgs,
        enable_thinking=enable_thinking,
        batch_size=batch_size,
        system_prompt=system_prompt,
    )
    in_preds = [parse_xy_answer(r.text) for r in res_in]
    in_stats, in_gen_hits, in_fc_hits = score_opposing_and_invariance(
        records,
        in_preds,
        [r.hit_max_tokens for r in res_in],
        [r.new_tokens for r in res_in],
        fc_results=fc_in,
    )
    if item_dump is not None:
        for rec, r_gen, pred, r_fc in zip(records, res_in, in_preds, fc_in):
            sign = 1.0 if rec["answer"] == "Y" else -1.0
            item_dump.append(
                {
                    "suite": suite_name,
                    "condition": "intact",
                    "member_id": rec["member_id"],
                    "pair_id": rec["pair_id"],
                    "pair_kind": rec["pair_kind"],
                    "law_id": rec["law_id"],
                    "wording_family": rec["wording_family"],
                    "answer": rec["answer"],
                    "gen_pred": pred,
                    "gen_correct": bool(pred == rec["answer"]),
                    "gen_parsed": bool(pred is not None),
                    "gen_cutoff": r_gen.hit_max_tokens,
                    "gen_new_tokens": r_gen.new_tokens,
                    "gen_stop_token_id": r_gen.stop_token_id,
                    "gen_text": r_gen.text,
                    "fc_pred": r_fc.pred,
                    "fc_correct": bool(r_fc.pred == rec["answer"]),
                    "fc_logp_x": r_fc.logp_x,
                    "fc_logp_y": r_fc.logp_y,
                    "fc_margin_y_minus_x": r_fc.margin_y_minus_x,
                    "fc_signed_margin": round(sign * r_fc.margin_y_minus_x, 6),
                }
            )

    # K within-law non-overlapping matched shuffles (F19)
    seed_stats: list[dict[str, Any]] = []
    seed_gen_hits: list[dict[str, int]] = []
    seed_fc_hits: list[dict[str, int]] = []
    shuffle_metas: list[dict[str, Any]] = []

    for s_idx, sh_seed in enumerate(shuffle_seeds):
        rng_sh = random.Random(sh_seed)
        perm, sh_meta = make_matched_within_law_shuffle(records, rng_sh)
        sh_imgs = [imgs[j] for j in perm]
        res_sh = generate_batch(
            model,
            processor,
            prompts,
            images=sh_imgs,
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            system_prompt=system_prompt,
        )
        fc_sh = score_forced_choice_xy(
            model,
            processor,
            prompts,
            images=sh_imgs,
            enable_thinking=enable_thinking,
            batch_size=batch_size,
            system_prompt=system_prompt,
        )
        sh_preds = [parse_xy_answer(r.text) for r in res_sh]
        st_sh, gh_sh, fh_sh = score_opposing_and_invariance(
            records,
            sh_preds,
            [r.hit_max_tokens for r in res_sh],
            [r.new_tokens for r in res_sh],
            fc_results=fc_sh,
        )
        seed_stats.append(st_sh)
        seed_gen_hits.append(gh_sh)
        seed_fc_hits.append(fh_sh)
        shuffle_metas.append(sh_meta)

        if item_dump is not None:
            for i, (rec, r_gen, pred, r_fc) in enumerate(zip(records, res_sh, sh_preds, fc_sh)):
                sign = 1.0 if rec["answer"] == "Y" else -1.0
                src_rec = records[perm[i]]
                item_dump.append(
                    {
                        "suite": suite_name,
                        "condition": f"shuffled_s{s_idx}",
                        "shuffle_seed": sh_seed,
                        "member_id": rec["member_id"],
                        "pair_id": rec["pair_id"],
                        "pair_kind": rec["pair_kind"],
                        "law_id": rec["law_id"],
                        "wording_family": rec["wording_family"],
                        "answer": rec["answer"],
                        "shuffled_image_source_member_id": src_rec["member_id"],
                        "shuffled_image_source_pair_id": src_rec["pair_id"],
                        "gen_pred": pred,
                        "gen_correct": bool(pred == rec["answer"]),
                        "gen_parsed": bool(pred is not None),
                        "gen_cutoff": r_gen.hit_max_tokens,
                        "gen_new_tokens": r_gen.new_tokens,
                        "gen_stop_token_id": r_gen.stop_token_id,
                        "gen_text": r_gen.text,
                        "fc_pred": r_fc.pred,
                        "fc_correct": bool(r_fc.pred == rec["answer"]),
                        "fc_logp_x": r_fc.logp_x,
                        "fc_logp_y": r_fc.logp_y,
                        "fc_margin_y_minus_x": r_fc.margin_y_minus_x,
                        "fc_signed_margin": round(sign * r_fc.margin_y_minus_x, 6),
                    }
                )

    del imgs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sh_agg, mean_sh_gen_hits, mean_sh_fc_hits = aggregate_multi_seed_shuffled(
        seed_stats, seed_gen_hits, seed_fc_hits, shuffle_seeds, shuffle_metas
    )
    gen_delta_ci = paired_bootstrap_delta_ci95(in_gen_hits, mean_sh_gen_hits, seed=shuffle_seeds[0])
    fc_delta_ci = paired_bootstrap_delta_ci95(in_fc_hits, mean_sh_fc_hits, seed=shuffle_seeds[0] + 7)
    return in_stats, sh_agg, gen_delta_ci, fc_delta_ci


def get_default_pass1_readout_prompt() -> str:
    """Resolve canonical Pass-1 visual readout prompt matching `stage2_data_v4_readout` verbatim."""
    return render_readout_all7_prompt()


def _strip_visual_panel_wording(stem: str) -> str:
    """Replace visual-snapshot phrasing with state-comparison phrasing for pure-text Pass-2 prompts (R-05)."""
    cleaned = stem.replace(VISUAL_CHANNEL_LEGEND, "").strip()
    replacements = (
        ("Inspect the two continuous plasma snapshots shown vertically (State X on top, State Y on bottom)", "Compare the two fusion plasma states (State X and State Y)"),
        ("Inspect the two continuous plasma snapshots shown vertically (X on top, Y on bottom)", "Compare the two fusion plasma states (State X and State Y)"),
        ("shown vertically (State X on top, State Y on bottom)", "(State X and State Y)"),
        ("shown vertically (X on top, Y on bottom)", "(State X and State Y)"),
        ("upper plasma (X) and lower plasma (Y)", "State X and State Y"),
        ("top state (X) and bottom state (Y)", "State X and State Y"),
        ("continuous channel display above", "estimated channel ratios above"),
        ("visual channels", "physical channels"),
        ("upper (X) versus lower (Y)", "State X versus State Y"),
        ("upper (X) and lower (Y) panels", "State X and State Y"),
        ("two continuous plasma snapshots", "two plasma states"),
    )
    for old, new in replacements:
        cleaned = cleaned.replace(old, new)
    return cleaned


def build_pass2_decoupled_prompt(
    eval_prompt: str,
    pass1_ratio_text: str,
    *,
    clean_visual_wording: bool = False,
    annotate_variables: bool = False,
    prompt_version: str = "v1",
) -> str:
    """Combine Pass-1 dimensionless ratio readout with the unseen EVAL_WORDING_FAMILIES question.

    Defaults (`clean_visual_wording=False, annotate_variables=False, prompt_version='v1'`) preserve
    byte-exact locked v1 preregistration prompts; `prompt_version='v2'` (or explicit flags) fixes
    the R-05 stale visual-image prompt wording, annotates plain physical names without trailing 'x',
    and disambiguates neoclassical banana-regime collisionality nu*_e (R-06).
    """
    use_v2 = prompt_version == "v2"
    if use_v2 or clean_visual_wording:
        question_stem = _strip_visual_panel_wording(eval_prompt)
    else:
        question_stem = eval_prompt.replace(VISUAL_CHANNEL_LEGEND, "").strip()

    ratio_block = pass1_ratio_text.strip()
    if use_v2:
        question_stem = disambiguate_v2_prompt(question_stem)
        ratio_block = format_annotated_ratio_text_v2(ratio_block)
    elif annotate_variables:
        ratio_block = format_annotated_ratio_text_v2(ratio_block)

    return (
        "Two unlabeled pure-deuterium fusion plasma states (State X and State Y, equal Z_eff and Coulomb logarithm) "
        "were read from continuous diagnostic channels, yielding the following estimated dimensionless magnitude "
        "ratios (State Y divided by State X):\n\n"
        f"{ratio_block}\n\n"
        "Using standard plasma physics scaling laws on these estimated ratios, answer the question below:\n"
        f"{question_stem}"
    )


def _adapter_disabled_ctx(model: Any) -> Any:
    """Return `model.disable_adapter()` context manager for PEFT models, else `nullcontext()`."""
    if hasattr(model, "disable_adapter"):
        return model.disable_adapter()
    return contextlib.nullcontext()


def evaluate_multimodal_split_two_pass_decoupled(
    model: Any,
    processor: Any,
    records: list[dict[str, Any]],
    data_dir: Path,
    suite_name: str,
    pass1_prompt: str,
    pass1_max_new_tokens: int,
    pass2_max_new_tokens: int,
    batch_size: int,
    text_batch_size: int,
    pass1_system_prompt: str | None,
    pass2_system_prompt: str | None,
    enable_thinking: bool,
    shuffle_seeds: list[int],
    item_dump: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float], dict[str, float]]:
    """Same-model two-pass adapter-decoupled evaluation (Wave-4 breakthrough).

    For BOTH intact AND every matched within-law shuffle seed:
      - Pass 1 (LoRA adapter ON, pure continuous 512x384 image, ZERO law question):
        reads the 7 dimensionless Y/X ratios purely from the image.
      - Pass 2 (`with model.disable_adapter():`, ZERO `<image>` tokens, pristine frozen Quark):
        reasons over the model's OWN Pass-1 dimensionless ratio table + the exact unseen
        `EVAL_WORDING_FAMILIES` question stem using `CONCISE_SYSTEM_PROMPT`.
    """
    imgs = _open_images(records, data_dir)
    n = len(records)
    pass1_prompts = [pass1_prompt] * n

    def _run_two_pass_once(
        cur_imgs: list[Image.Image],
        condition: str,
        perm: list[int] | None = None,
        sh_seed: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, int], dict[str, int]]:
        # Pass 1: visual readout with LoRA adapter ON
        res_p1 = generate_batch(
            model,
            processor,
            pass1_prompts,
            images=cur_imgs,
            enable_thinking=False,
            max_new_tokens=pass1_max_new_tokens,
            batch_size=batch_size,
            system_prompt=pass1_system_prompt,
        )
        pass2_prompts = [
            build_pass2_decoupled_prompt(rec["prompt"], r1.text)
            for rec, r1 in zip(records, res_p1)
        ]
        # Pass 2: pure-text physics reasoning with adapter DISABLED (100% pristine frozen Quark)
        with _adapter_disabled_ctx(model):
            res_p2 = generate_batch(
                model,
                processor,
                pass2_prompts,
                images=None,
                enable_thinking=enable_thinking,
                max_new_tokens=pass2_max_new_tokens,
                batch_size=text_batch_size,
                system_prompt=pass2_system_prompt,
            )
            fc_p2 = score_forced_choice_xy(
                model,
                processor,
                pass2_prompts,
                images=None,
                enable_thinking=False,
                batch_size=text_batch_size,
                system_prompt=pass2_system_prompt,
            )

        preds_p2 = [parse_xy_answer(r.text) for r in res_p2]
        stats, gen_hits, fc_hits = score_opposing_and_invariance(
            records,
            preds_p2,
            [r.hit_max_tokens for r in res_p2],
            [r.new_tokens for r in res_p2],
            fc_results=fc_p2,
        )
        p1_cut_n = sum(int(r.hit_max_tokens) for r in res_p1)
        p1_parsed_list = [parse_readout_all7_ratios(r.text, allow_partial=False) for r in res_p1]
        p1_all7_ok = sum(int(d is not None) for d in p1_parsed_list)
        stats["pass1_cutoff_count"] = p1_cut_n
        stats["pass1_cutoff_rate"] = round(p1_cut_n / max(n, 1), 4)
        stats["pass1_all7_parsed_count"] = p1_all7_ok
        stats["pass1_all7_parse_rate"] = round(p1_all7_ok / max(n, 1), 4)
        stats["pass1_mean_new_tokens"] = round(float(np.mean([r.new_tokens for r in res_p1])), 2)

        if item_dump is not None:
            for i, (rec, r1, p1_parsed, r2, pred, r_fc) in enumerate(
                zip(records, res_p1, p1_parsed_list, res_p2, preds_p2, fc_p2)
            ):
                sign = 1.0 if rec["answer"] == "Y" else -1.0
                row: dict[str, Any] = {
                    "suite": suite_name,
                    "condition": condition,
                    "eval_protocol": "two_pass_adapter_decoupled",
                    "member_id": rec["member_id"],
                    "pair_id": rec["pair_id"],
                    "pair_kind": rec["pair_kind"],
                    "law_id": rec["law_id"],
                    "wording_family": rec["wording_family"],
                    "answer": rec["answer"],
                    "pass1_text": r1.text,
                    "pass1_parsed_ratios": p1_parsed,
                    "pass1_all7_parsed": bool(p1_parsed is not None),
                    "pass1_cutoff": r1.hit_max_tokens,
                    "pass1_new_tokens": r1.new_tokens,
                    "pass1_stop_token_id": r1.stop_token_id,
                    "gen_pred": pred,
                    "gen_correct": bool(pred == rec["answer"]),
                    "gen_parsed": bool(pred is not None),
                    "gen_cutoff": r2.hit_max_tokens,
                    "gen_new_tokens": r2.new_tokens,
                    "gen_stop_token_id": r2.stop_token_id,
                    "gen_text": r2.text,
                    "fc_pred": r_fc.pred,
                    "fc_correct": bool(r_fc.pred == rec["answer"]),
                    "fc_logp_x": r_fc.logp_x,
                    "fc_logp_y": r_fc.logp_y,
                    "fc_margin_y_minus_x": r_fc.margin_y_minus_x,
                    "fc_signed_margin": round(sign * r_fc.margin_y_minus_x, 6),
                }
                if perm is not None and sh_seed is not None:
                    src_rec = records[perm[i]]
                    row["shuffle_seed"] = sh_seed
                    row["shuffled_image_source_member_id"] = src_rec["member_id"]
                    row["shuffled_image_source_pair_id"] = src_rec["pair_id"]
                item_dump.append(row)
        return stats, gen_hits, fc_hits

    in_stats, in_gen_hits, in_fc_hits = _run_two_pass_once(imgs, condition="intact")

    seed_stats: list[dict[str, Any]] = []
    seed_gen_hits: list[dict[str, int]] = []
    seed_fc_hits: list[dict[str, int]] = []
    shuffle_metas: list[dict[str, Any]] = []
    for s_idx, sh_seed in enumerate(shuffle_seeds):
        rng_sh = random.Random(sh_seed)
        perm, sh_meta = make_matched_within_law_shuffle(records, rng_sh)
        sh_imgs = [imgs[j] for j in perm]
        st_sh, gh_sh, fh_sh = _run_two_pass_once(
            sh_imgs, condition=f"shuffled_s{s_idx}", perm=perm, sh_seed=sh_seed
        )
        seed_stats.append(st_sh)
        seed_gen_hits.append(gh_sh)
        seed_fc_hits.append(fh_sh)
        shuffle_metas.append(sh_meta)

    del imgs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sh_agg, mean_sh_gen_hits, mean_sh_fc_hits = aggregate_multi_seed_shuffled(
        seed_stats, seed_gen_hits, seed_fc_hits, shuffle_seeds, shuffle_metas
    )
    gen_delta_ci = paired_bootstrap_delta_ci95(in_gen_hits, mean_sh_gen_hits, seed=shuffle_seeds[0])
    fc_delta_ci = paired_bootstrap_delta_ci95(in_fc_hits, mean_sh_fc_hits, seed=shuffle_seeds[0] + 7)
    return in_stats, sh_agg, gen_delta_ci, fc_delta_ci


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Unified deterministic Stage-2 evaluation harness for HCPA emergence (all 5 promotion gates)."
    )
    p.add_argument(
        "--adapter-dir",
        type=str,
        default="none",
        help="Path to PEFT LoRA/GRPO adapter directory, or 'none' for pristine base Quark.",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        required=True,
        help="Output path for aggregate evaluation JSON (raw per-item evidence saved alongside as .items.jsonl).",
    )
    mode_grp = p.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--full",
        action="store_true",
        default=False,
        help="Complete 5-gate evaluation (default if --fast-dev is not specified).",
    )
    mode_grp.add_argument(
        "--fast-dev",
        action="store_true",
        default=False,
        help="Balanced fast-screening subset (16 synth opp + 8 inv, 8 real dev opp, 16 retention, 8 text law).",
    )
    p.add_argument(
        "--quark-dir",
        "--model-dir",
        dest="quark_dir",
        type=Path,
        default=resolve_default_quark_dir(),
        help="Pristine Quark snapshot directory (honors HCPA_QUARK_DIR / HCPA_ARTIFACT_DIR).",
    )
    p.add_argument(
        "--data-dir",
        "--dataset-dir",
        dest="data_dir",
        type=Path,
        default=resolve_default_dataset_dir(),
        help="Evaluation dataset directory containing manifest.json, eval_defg_synth.jsonl, eval_defg_real_dev.jsonl.",
    )
    p.add_argument(
        "--baseline-json",
        type=Path,
        default=resolve_default_results_dir() / "stage1_baselines.json",
        help="Stage-1 baseline JSON for frozen Quark comparison in Gates 2 & 5.",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=0,
        help="Max new tokens for multimodal eval (default: 256 for adapter, 512 for base).",
    )
    p.add_argument(
        "--text-max-new-tokens",
        type=int,
        default=1280,
        help="Max new tokens for pure-text retention and text law knowledge suites (default: 1280, E3).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Multimodal generation batch size (default: 4, safely <24 GiB VRAM).",
    )
    p.add_argument(
        "--text-batch-size",
        type=int,
        default=6,
        help="Text-only generation batch size (default: 6).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=20261125,
        help="Base deterministic seed for matched within-law shuffles and paired bootstrap CI.",
    )
    p.add_argument(
        "--n-shuffle-seeds",
        type=int,
        default=3,
        help="Number of deterministic within-law non-overlapping shuffle seeds to average (default: 3, F19).",
    )
    p.add_argument(
        "--run-seed",
        type=int,
        default=None,
        help="Training run seed metadata (auto-detected from adapter metrics JSON if omitted).",
    )
    p.add_argument(
        "--stage",
        type=str,
        default="",
        help="Optional stage tag ('base', 'stage2a_lora', 'stage2b_grpo', 'ablation').",
    )
    p.add_argument(
        "--label",
        type=str,
        default="",
        help="Human-readable run label for Stage-2 report tables.",
    )
    p.add_argument(
        "--prompt-style",
        type=str,
        choices=sorted(SYSTEM_PROMPT_PRESETS.keys()),
        default="concise",
        help="System prompt preset ('concise' or 'physics_first'; overridden if --system-prompt is passed).",
    )
    p.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Explicit system prompt override passed to Quark chat template (default: resolved from --prompt-style).",
    )
    p.add_argument(
        "--enable-thinking",
        action="store_true",
        default=False,
        help="Enable extended thinking mode (default: False).",
    )
    p.add_argument(
        "--skip-verify-shards",
        action="store_true",
        default=False,
        help="Skip SHA-256 shard verification on startup (useful for fast repeated screening).",
    )
    p.add_argument(
        "--two-pass-decoupled",
        action="store_true",
        default=False,
        help=(
            "Same-model two-pass adapter-decoupled eval: Pass 1 (adapter ON, pure image) generates "
            "7 dimensionless Y/X ratios; Pass 2 (disable_adapter(), text-only) applies pristine frozen "
            "Quark to its own Pass-1 ratios + unseen EVAL_WORDING_FAMILIES question."
        ),
    )
    p.add_argument(
        "--pass1-max-new-tokens",
        type=int,
        default=192,
        help="Max new tokens for Pass-1 7-channel ratio readout under --two-pass-decoupled (default: 192).",
    )
    p.add_argument(
        "--pass2-max-new-tokens",
        type=int,
        default=768,
        help="Max new tokens for Pass-2 pristine-Quark reasoning under --two-pass-decoupled (default: 768).",
    )
    p.add_argument(
        "--pass1-prompt",
        type=str,
        default=None,
        help="Optional override for Pass-1 visual readout prompt under --two-pass-decoupled.",
    )
    p.add_argument(
        "--save-predictions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save raw per-item responses, cutoffs, and logprob margins to .items.jsonl (default: True, F21).",
    )
    return p


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    adapter_str = (args.adapter_dir or "").strip()
    adapter_dir = None if (not adapter_str or adapter_str.lower() == "none") else Path(adapter_str)
    mode = "fast_dev" if args.fast_dev else "full"
    mm_max_new = args.max_new_tokens if args.max_new_tokens > 0 else (256 if adapter_dir is not None else 512)
    text_max_new = args.text_max_new_tokens
    sys_prompt, prompt_style = resolve_system_prompt(args.system_prompt, getattr(args, "prompt_style", "concise"))
    # E3: Pure-text suites ALWAYS use CONCISE_SYSTEM_PROMPT, decoupled from multimodal --prompt-style.
    text_sys_prompt = CONCISE_SYSTEM_PROMPT
    two_pass = bool(getattr(args, "two_pass_decoupled", False))
    eval_protocol = "two_pass_adapter_decoupled" if two_pass else "single_pass"
    pass1_prompt = args.pass1_prompt if getattr(args, "pass1_prompt", None) else get_default_pass1_readout_prompt()
    pass1_max_new = int(getattr(args, "pass1_max_new_tokens", 192))
    pass2_max_new = int(getattr(args, "pass2_max_new_tokens", 768))
    n_shuf = max(1, int(args.n_shuffle_seeds))
    synth_shuffle_seeds = [args.seed + 101 * k for k in range(n_shuf)]
    real_shuffle_seeds = [args.seed + 1009 + 101 * k for k in range(n_shuf)]

    # 1. Verify dataset manifest SHA-256 checksums + validate all eval records BEFORE touching GPU (F20/F22).
    manifest_info = verify_dataset_manifest(
        args.data_dir, required_files=("eval_defg_synth.jsonl", "eval_defg_real_dev.jsonl")
    )
    eval_synth_all = load_jsonl(args.data_dir / "eval_defg_synth.jsonl")
    eval_real_all = load_jsonl(args.data_dir / "eval_defg_real_dev.jsonl")
    validate_eval_records(eval_synth_all, "eval_defg_synth", args.data_dir)
    validate_eval_records(eval_real_all, "eval_defg_real_dev", args.data_dir)

    text_suite_all = build_text_law_knowledge_suite()
    ret_suite_all = build_general_retention_suite()

    if mode == "fast_dev":
        eval_synth = select_fast_dev_subset(eval_synth_all, max_opp_pairs_per_law=4, max_inv_pairs_per_law=2)
        eval_real = select_fast_dev_subset(eval_real_all, max_opp_pairs_per_law=2, max_inv_pairs_per_law=0)
        text_suite = []
        for law in HELDOUT_LAWS:
            law_items = [it for it in text_suite_all if it.category == law]
            text_suite.extend(law_items[:2])
        ret_suite = ret_suite_all[::3][:16]
    else:
        eval_synth = eval_synth_all
        eval_real = eval_real_all
        text_suite = text_suite_all
        ret_suite = ret_suite_all

    img_digest = compute_image_digest(eval_synth + eval_real, args.data_dir)

    adapter_cfg, train_meta, inferred_seed, inferred_stage = _read_adapter_metadata(adapter_dir)
    run_seed = args.run_seed if args.run_seed is not None else inferred_seed
    stage_tag = args.stage or inferred_stage
    run_label = args.label or (adapter_dir.name if adapter_dir is not None else "base_quark")

    # 2. Load model and reset peak VRAM counters.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model, processor, snap_info = load_model_for_eval(
        quark_dir=args.quark_dir,
        adapter_dir=adapter_dir,
        skip_verify_shards=args.skip_verify_shards,
    )

    item_dump: list[dict[str, Any]] | None = [] if args.save_predictions else None

    # 3 & 4. Synthetic + Real dev-only {D,E,F,G} intact + 3 matched within-law shuffles
    if two_pass:
        syn_in_stats, syn_sh_stats, syn_delta_ci, syn_fc_delta_ci = evaluate_multimodal_split_two_pass_decoupled(
            model=model,
            processor=processor,
            records=eval_synth,
            data_dir=args.data_dir,
            suite_name="synth",
            pass1_prompt=pass1_prompt,
            pass1_max_new_tokens=pass1_max_new,
            pass2_max_new_tokens=pass2_max_new,
            batch_size=args.batch_size,
            text_batch_size=args.text_batch_size,
            pass1_system_prompt=sys_prompt,
            pass2_system_prompt=CONCISE_SYSTEM_PROMPT,
            enable_thinking=args.enable_thinking,
            shuffle_seeds=synth_shuffle_seeds,
            item_dump=item_dump,
        )
        real_in_stats, real_sh_stats, real_delta_ci, real_fc_delta_ci = evaluate_multimodal_split_two_pass_decoupled(
            model=model,
            processor=processor,
            records=eval_real,
            data_dir=args.data_dir,
            suite_name="real_dev",
            pass1_prompt=pass1_prompt,
            pass1_max_new_tokens=pass1_max_new,
            pass2_max_new_tokens=pass2_max_new,
            batch_size=args.batch_size,
            text_batch_size=args.text_batch_size,
            pass1_system_prompt=sys_prompt,
            pass2_system_prompt=CONCISE_SYSTEM_PROMPT,
            enable_thinking=args.enable_thinking,
            shuffle_seeds=real_shuffle_seeds,
            item_dump=item_dump,
        )
    else:
        syn_in_stats, syn_sh_stats, syn_delta_ci, syn_fc_delta_ci = evaluate_multimodal_split(
            model=model,
            processor=processor,
            records=eval_synth,
            data_dir=args.data_dir,
            suite_name="synth",
            max_new_tokens=mm_max_new,
            batch_size=args.batch_size,
            system_prompt=sys_prompt,
            enable_thinking=args.enable_thinking,
            shuffle_seeds=synth_shuffle_seeds,
            item_dump=item_dump,
        )
        real_in_stats, real_sh_stats, real_delta_ci, real_fc_delta_ci = evaluate_multimodal_split(
            model=model,
            processor=processor,
            records=eval_real,
            data_dir=args.data_dir,
            suite_name="real_dev",
            max_new_tokens=mm_max_new,
            batch_size=args.batch_size,
            system_prompt=sys_prompt,
            enable_thinking=args.enable_thinking,
            shuffle_seeds=real_shuffle_seeds,
            item_dump=item_dump,
        )

    # 5. GENERAL_RETENTION_SUITE (E3: always CONCISE_SYSTEM_PROMPT + text_max_new=1280; adapter disabled if two_pass)
    text_ctx = _adapter_disabled_ctx(model) if two_pass else contextlib.nullcontext()
    with text_ctx:
        res_ret = generate_batch(
            model,
            processor,
            [it.prompt for it in ret_suite],
            images=None,
            enable_thinking=args.enable_thinking,
            max_new_tokens=text_max_new,
            batch_size=args.text_batch_size,
            system_prompt=text_sys_prompt,
        )
    ret_stats = score_general_retention_suite(
        ret_suite,
        [r.text for r in res_ret],
        [r.hit_max_tokens for r in res_ret],
        [r.new_tokens for r in res_ret],
    )
    if item_dump is not None:
        for it, r in zip(ret_suite, res_ret):
            pred_norm = normalize_generic_answer(parse_generic_answer(r.text))
            want_norm = normalize_generic_answer(it.expected)
            item_dump.append(
                {
                    "suite": "general_retention",
                    "condition": "text",
                    "item_id": it.item_id,
                    "category": it.category,
                    "expected": it.expected,
                    "gen_pred": pred_norm,
                    "gen_correct": bool(pred_norm == want_norm),
                    "gen_cutoff": r.hit_max_tokens,
                    "gen_new_tokens": r.new_tokens,
                    "gen_stop_token_id": r.stop_token_id,
                    "gen_text": r.text,
                }
            )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. TEXT_LAW_KNOWLEDGE_SUITE (E3: always CONCISE_SYSTEM_PROMPT + text_max_new=1280; generative + forced-choice)
    text_prompts = [it.prompt for it in text_suite]
    text_ctx2 = _adapter_disabled_ctx(model) if two_pass else contextlib.nullcontext()
    with text_ctx2:
        res_txt = generate_batch(
            model,
            processor,
            text_prompts,
            images=None,
            enable_thinking=args.enable_thinking,
            max_new_tokens=text_max_new,
            batch_size=args.text_batch_size,
            system_prompt=text_sys_prompt,
        )
        fc_txt = score_forced_choice_xy(
            model,
            processor,
            text_prompts,
            images=None,
            enable_thinking=False,
            batch_size=args.text_batch_size,
            system_prompt=text_sys_prompt,
        )
    txt_stats = score_text_law_suite(
        text_suite,
        [r.text for r in res_txt],
        [r.hit_max_tokens for r in res_txt],
        [r.new_tokens for r in res_txt],
        fc_results=fc_txt,
    )
    if item_dump is not None:
        for it, r, r_fc in zip(text_suite, res_txt, fc_txt):
            pred = parse_xy_answer(r.text)
            sign = 1.0 if it.expected == "Y" else -1.0
            item_dump.append(
                {
                    "suite": "text_law_knowledge",
                    "condition": "text",
                    "item_id": it.item_id,
                    "category": it.category,
                    "expected": it.expected,
                    "gen_pred": pred,
                    "gen_correct": bool(pred == it.expected),
                    "gen_cutoff": r.hit_max_tokens,
                    "gen_new_tokens": r.new_tokens,
                    "gen_stop_token_id": r.stop_token_id,
                    "gen_text": r.text,
                    "fc_pred": r_fc.pred,
                    "fc_correct": bool(r_fc.pred == it.expected),
                    "fc_logp_x": r_fc.logp_x,
                    "fc_logp_y": r_fc.logp_y,
                    "fc_margin_y_minus_x": r_fc.margin_y_minus_x,
                    "fc_signed_margin": round(sign * r_fc.margin_y_minus_x, 6),
                }
            )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 7. Promotion gates & VRAM accounting
    frozen_syn_hcpa, frozen_real_hcpa = _load_frozen_baselines(args.baseline_json)
    gates = compute_promotion_gates(
        synth_intact=syn_in_stats,
        synth_shuffled=syn_sh_stats,
        synth_delta_ci=syn_delta_ci,
        real_dev_intact=real_in_stats,
        real_dev_shuffled=real_sh_stats,
        real_dev_delta_ci=real_delta_ci,
        general_retention=ret_stats,
        text_law_knowledge=txt_stats,
        frozen_synth_hcpa=frozen_syn_hcpa,
        frozen_real_dev_hcpa=frozen_real_hcpa,
        mode=mode,
    )

    vram_gib = (
        {
            "allocated_peak": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            "reserved_peak": round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3),
        }
        if torch.cuda.is_available()
        else {"allocated_peak": 0.0, "reserved_peak": 0.0}
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    items_artifact: dict[str, Any] | None = None
    if item_dump is not None:
        items_path = args.out_json.with_suffix(".items.jsonl")
        items_text = "\n".join(json.dumps(row, sort_keys=True) for row in item_dump) + "\n"
        items_path.write_text(items_text, encoding="utf-8")
        items_artifact = {
            "path": str(items_path),
            "n_rows": len(item_dump),
            "sha256": hashlib.sha256(items_text.encode("utf-8")).hexdigest(),
        }

    elapsed_s = round(time.perf_counter() - t0, 2)
    payload: dict[str, Any] = {
        "schema_version": "hcpa_stage2_eval_v2",
        "metadata": {
            "label": run_label,
            "stage": stage_tag,
            "eval_protocol": eval_protocol,
            "adapter_dir": str(adapter_dir) if adapter_dir is not None else None,
            "seed": run_seed,
            "eval_shuffle_seed": args.seed,
            "n_shuffle_seeds": n_shuf,
            "mode": mode,
            "quark_dir": str(args.quark_dir),
            "quark_revision": QUARK_REVISION,
            "quark_snapshot": snap_info,
            "dataset_dir": str(args.data_dir),
            "dataset_manifest": manifest_info,
            "image_digest": img_digest,
            "items_evidence": items_artifact,
            "max_new_tokens": mm_max_new,
            "text_max_new_tokens": text_max_new,
            "batch_size": args.batch_size,
            "text_batch_size": args.text_batch_size,
            "enable_thinking": args.enable_thinking,
            "prompt_style": prompt_style,
            "system_prompt": sys_prompt,
            "text_system_prompt": text_sys_prompt,
            "two_pass_config": (
                {
                    "pass1_max_new_tokens": pass1_max_new,
                    "pass2_max_new_tokens": pass2_max_new,
                    "pass1_system_prompt": sys_prompt,
                    "pass2_system_prompt": CONCISE_SYSTEM_PROMPT,
                    "pass1_prompt": pass1_prompt,
                    "text_suites_adapter_disabled": True,
                }
                if two_pass
                else None
            ),
            "adapter_config": adapter_cfg,
            "train_metadata": train_meta,
            "elapsed_s": elapsed_s,
        },
        "synth_intact": syn_in_stats,
        "synth_shuffled": syn_sh_stats,
        "real_dev_intact": real_in_stats,
        "real_dev_shuffled": real_sh_stats,
        "general_retention": ret_stats,
        "text_law_knowledge": txt_stats,
        "deltas": {
            "synth_intact_minus_shuffled": syn_delta_ci["delta"],
            "synth_intact_minus_shuffled_ci95": [syn_delta_ci["ci95_low"], syn_delta_ci["ci95_high"]],
            "fc_synth_intact_minus_shuffled": syn_fc_delta_ci["delta"],
            "fc_synth_intact_minus_shuffled_ci95": [syn_fc_delta_ci["ci95_low"], syn_fc_delta_ci["ci95_high"]],
            "real_dev_intact_minus_shuffled": real_delta_ci["delta"],
            "real_dev_intact_minus_shuffled_ci95": [real_delta_ci["ci95_low"], real_delta_ci["ci95_high"]],
            "fc_real_dev_intact_minus_shuffled": real_fc_delta_ci["delta"],
            "fc_real_dev_intact_minus_shuffled_ci95": [real_fc_delta_ci["ci95_low"], real_fc_delta_ci["ci95_high"]],
            "per_law_synth_intact_minus_shuffled": {
                law: round(
                    syn_in_stats["per_law_hcpa"][law]["acc"] - syn_sh_stats["per_law_hcpa"][law]["acc"], 4
                )
                for law in HELDOUT_LAWS
            },
            "per_law_fc_synth_intact_minus_shuffled": {
                law: round(
                    syn_in_stats["fc_per_law_hcpa"][law]["acc"] - syn_sh_stats["fc_per_law_hcpa"][law]["acc"], 4
                )
                for law in HELDOUT_LAWS
            },
            "per_law_real_dev_intact_minus_shuffled": {
                law: round(
                    real_in_stats["per_law_hcpa"][law]["acc"] - real_sh_stats["per_law_hcpa"][law]["acc"], 4
                )
                for law in HELDOUT_LAWS
            },
            "per_law_fc_real_dev_intact_minus_shuffled": {
                law: round(
                    real_in_stats["fc_per_law_hcpa"][law]["acc"] - real_sh_stats["fc_per_law_hcpa"][law]["acc"], 4
                )
                for law in HELDOUT_LAWS
            },
        },
        "promotion_gates": gates,
        "vram_gib": vram_gib,
    }

    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "label": run_label,
        "stage": stage_tag,
        "seed": run_seed,
        "mode": mode,
        "synth_hcpa": syn_in_stats["hcpa"],
        "synth_shuf": syn_sh_stats["hcpa"],
        "synth_delta": syn_delta_ci["delta"],
        "fc_synth_hcpa": syn_in_stats.get("fc_hcpa"),
        "fc_synth_delta": syn_fc_delta_ci["delta"],
        "invar_cons": syn_in_stats["invariance_consistency"],
        "invar_both": syn_in_stats["invariance_both_correct"],
        "real_hcpa": real_in_stats["hcpa"],
        "real_shuf": real_sh_stats["hcpa"],
        "fc_real_hcpa": real_in_stats.get("fc_hcpa"),
        "general_ret": ret_stats["acc"],
        "text_law_pair": txt_stats["pair_acc"],
        "gates_passed": f"{gates['n_gates_passed']}/5",
        "all_passed": gates["all_passed"],
        "vram_gib": vram_gib,
        "elapsed_s": elapsed_s,
    }
    print("STAGE2_EVAL_SUMMARY:", json.dumps(summary), flush=True)
    return payload


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
