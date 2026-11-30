"""Stage-2B Counterfactual-Pair GRPO / RLVR trainer for HCPA emergence on Quark.

Memory-efficient (<25 GiB VRAM on consumer GPUs; also portable to 96 GB
datacenter GPUs via `--quark-dir` / `--data-dir` / `--out-dir` or `HCPA_MODEL_DIR` /
`HCPA_ARTIFACTS_DIR` env vars) Reinforcement Learning with Verifiable Rewards (GRPO)
loading a Stage-2A Joint LoRA checkpoint and optimizing STRICTLY on `{A, B, C}`
opposing/contrastive plasma pairs (with optional disjoint off-target text replay KL
anchoring).

Key memory & correctness invariants (including Codex Stage-1 audit fixes F12/F16/F26):
  1. ZERO second 18 GiB base-model copy:
     - `--ref-mode stage2a` (default): loads a frozen second PEFT adapter `"ref"`
       from the Stage-2A checkpoint (~14-56 MiB) alongside trainable `"default"`
       on the single shared 9B base model.
     - `--ref-mode base`: uses `with peft_model.disable_adapter():` (0 extra bytes).
  2. Rollouts use the 379x `Conv3d -> F.linear` vision patch + KV cache enabled,
     and handle ALL configured stopping tokens (`eos_token_id` as `int` or `list[int]`
     from `generation_config` + `tokenizer`, e.g. `[248046, 248044]`, F16).
     Policy-gradient steps disable KV cache, enable non-reentrant gradient
     checkpointing, slice logits via `logits_to_keep = C + 1`, and compute exact
     float32 per-token logprobs in 32-token chunks at microbatch size 1.
  3. Verifiable counterfactual-pair reward strictly on `{A, B, C}` using tightened
     `parse_xy_answer` from `hcpa/wordings.py` plus strict F12 guards refusing
     unclosed `<think>`, contradictory `X`+`Y`, or non-terminal answer lines,
     with **Rao-Blackwellized per-branch credit assignment (E1)** (eliminating
     arbitrary `zip(a_i, b_i)` sign-flip variance):
       R(a_i) = r_base(a_i) + pair_bonus * I[a_i_ok] * mean_j(I[b_j_ok])
       R(b_j) = r_base(b_j) + pair_bonus * I[b_j_ok] * mean_i(I[a_i_ok])
     where `pair_bonus = +1.0` and `r_base` awards `+0.25` if correct, `-0.25`
     if unparsed or hit max tokens, and `+concise_bonus` (default `+0.10`) if
     `<= concise_max_tokens` with exact final `ANSWER: X`/`Y` line and no cutoff.
  4. Separate per-branch exact `float64` group advantage centering & std
     normalization (`eps=1e-6`, skipping a branch only if its own `std < 1e-8`
     while still training its non-degenerate partner), active-branch gradient
     accumulation with exact active-rollout scaling and zero-active-step skip (E4),
     10% linear warmup + cosine LR decay, clipped PPO/GRPO surrogate loss, and
     non-negative Schulman `k3` per-token KL clamped to `delta in [-5.0, 5.0]`.
  5. Hard runtime anti-leakage assertions refusing ANY prompt whose `law_id` is in
     `HELDOUT_LAWS`, whose `wording_family` is in `EVAL_WORDING_FAMILIES`, or that
     violates prompt/path leak-freedom.
  6. End-of-run multi-layer frozen-base checksum verification AND checkpoint
     save/reload weight + forward-logit equivalence verification (F26).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

# Set expandable CUDA allocator segments before any CUDA tensors are allocated.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, load_peft_weights
from PIL import Image

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from hcpa.physics_laws import HELDOUT_LAWS, TRAIN_LAWS  # noqa: E402
from hcpa.quark_runtime import (  # noqa: E402
    DEFAULT_QUARK_DIR,
    QUARK_REVISION,
    apply_vision_linear_patch,
    load_quark,
    sha256_file,
    verify_quark_snapshot,
)
from hcpa.smoke_lora import discover_joint_lora_targets  # noqa: E402
from hcpa.stage2_eval import (  # noqa: E402
    CONCISE_SYSTEM_PROMPT,
    PHYSICS_FIRST_SYSTEM_PROMPT,
    SYSTEM_PROMPT_PRESETS,
    resolve_system_prompt,
)
from hcpa.wordings import (  # noqa: E402
    EVAL_WORDING_FAMILIES,
    TRAIN_WORDING_FAMILIES,
    assert_prompt_leak_free,
    build_general_retention_suite,
    build_text_law_knowledge_suite,
    parse_xy_answer,
)

DEFAULT_ARTIFACT_DIR = Path(
    os.environ.get("HCPA_ARTIFACTS_DIR") or os.environ.get("HCPA_ARTIFACT_DIR") or "./artifacts"
)
DEFAULT_ENV_QUARK_DIR = Path(
    os.environ.get("HCPA_MODEL_DIR") or os.environ.get("HCPA_QUARK_DIR") or str(DEFAULT_ARTIFACT_DIR / "quark_model")
)
DEFAULT_STAGE2_DATA_DIR = Path(
    os.environ.get("HCPA_STAGE2_DATA_DIR", str(DEFAULT_ARTIFACT_DIR / "stage2_data"))
)
DEFAULT_RESULTS_DIR = Path(os.environ.get("HCPA_RESULTS_DIR", str(DEFAULT_ARTIFACT_DIR / "results")))

# Strict final-line format check for concise-format bonus: exact `ANSWER: X` or `ANSWER: Y`.
EXACT_ANSWER_LINE_RE = re.compile(r"^\s*ANSWER:\s*([XY])\s*$")
# Clean terminal answer line (allows mild markdown wrapping around ANSWER: X/Y, rejects trailing clauses like "ANSWER: X is wrong").
CLEAN_TERMINAL_ANSWER_LINE_RE = re.compile(r"^\s*[\*\`]*\s*ANSWER\s*:\s*([XY])\s*[\*\`\.]*\s*$", re.IGNORECASE)
_ANY_ANSWER_XY_RE = re.compile(r"ANSWER\s*:\s*([XY])\b", re.IGNORECASE)

# Forbidden path fragments (sealed exam / held-back split protection).
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "held_back",
    "blind_split",
    "exam_a",
    "exam_b",
    "reserved_shots",
    "benchmark_shots",
    "sealed",
)

# Forbidden held-out law keywords in text replay traces.
FORBIDDEN_HELDOUT_KEYWORDS: tuple[str, ...] = (
    "d_spitzer",
    "e_alfven",
    "f_greenwald",
    "g_collisionality",
    "spitzer",
    "alfven",
    "alfvén",
    "greenwald",
    "collisionality",
    "nu*",
    "nu_*",
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RewardConfig:
    pair_bonus: float = 1.0
    branch_correct_reward: float = 0.25
    unparsed_or_cutoff_penalty: float = -0.25
    concise_bonus: float = 0.10
    concise_max_tokens: int = 220


@dataclass(frozen=True)
class BranchEval:
    pred: str | None
    correct: bool
    unparsed: bool
    hit_max_tokens: bool
    new_tokens: int
    exact_answer_line: bool
    concise_ok: bool
    branch_reward: float


@dataclass(frozen=True)
class PairRewardBreakdown:
    total_reward: float
    pair_bonus: float
    both_correct: bool
    branch_a: BranchEval
    branch_b: BranchEval


@dataclass(frozen=True)
class RaoBlackwellPairEval:
    """Rao-Blackwellized per-branch counterfactual-pair reward & advantage breakdown (E1)."""

    branch_a_evals: tuple[BranchEval, ...]
    branch_b_evals: tuple[BranchEval, ...]
    p_a: float
    p_b: float
    expected_pair_acc: float
    rewards_a: np.ndarray  # float64, shape (G_a,)
    rewards_b: np.ndarray  # float64, shape (G_b,)
    adv_a: np.ndarray  # float64, shape (G_a,)
    adv_b: np.ndarray  # float64, shape (G_b,)
    mean_reward_a: float
    std_reward_a: float
    skip_a: bool
    mean_reward_b: float
    std_reward_b: float
    skip_b: bool
    mean_pair_reward: float


@dataclass(frozen=True)
class MemberRecord:
    member_id: str
    pair_id: str
    law_id: str
    wording_family: str
    prompt: str
    image_path: str
    answer: str
    pair_kind: str = "train_opposing"
    split: str = "train"


@dataclass(frozen=True)
class CounterfactualPairRecord:
    pair_id: str
    law_id: str
    member_a: MemberRecord
    member_b: MemberRecord
    pair_kind: str = "train_opposing"


@dataclass(frozen=True)
class TextReplayRecord:
    item_id: str
    prompt: str
    worked_trace: str
    law_id: str = "text_replay"
    wording_family: str = "text_replay"


@dataclass
class RolloutSample:
    text: str
    comp_ids: torch.Tensor  # 1D LongTensor on CPU, includes first stop token if stopped early
    new_tokens: int  # generated tokens before first stop token
    hit_max_tokens: bool
    stop_token_hit: int | None = None
    old_logp: torch.Tensor | None = None  # 1D FloatTensor on CPU, shape (C,)
    ref_logp: torch.Tensor | None = None  # 1D FloatTensor on CPU, shape (C,)


# ---------------------------------------------------------------------------
# Stopping-token handling (F16) & strict F12 answer parsing
# ---------------------------------------------------------------------------
def collect_stop_token_ids(model: Any, processor: Any) -> list[int]:
    """Collect ALL configured EOS/stopping token IDs from generation_config, config, and tokenizer (F16)."""
    found: list[int] = []

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (int, np.integer)):
            iv = int(val)
            if iv not in found:
                found.append(iv)
        elif isinstance(val, (list, tuple, set)):
            for el in val:
                _add(el)

    tok = getattr(processor, "tokenizer", None)
    if tok is not None:
        _add(getattr(tok, "eos_token_id", None))

    # Inspect model and unwrapped base_model / config / text_config / generation_config
    seen_ids: set[int] = set()
    objs: list[Any] = [model]
    cur = model
    for _ in range(4):
        for attr in ("base_model", "model"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and id(nxt) not in seen_ids:
                seen_ids.add(id(nxt))
                objs.append(nxt)
                cur = nxt

    for obj in objs:
        gcfg = getattr(obj, "generation_config", None)
        if gcfg is not None:
            _add(getattr(gcfg, "eos_token_id", None))
        cfg = getattr(obj, "config", None)
        if cfg is not None:
            _add(getattr(cfg, "eos_token_id", None))
            tcfg = getattr(cfg, "text_config", None)
            if tcfg is not None:
                _add(getattr(tcfg, "eos_token_id", None))

    if not found:
        raise RuntimeError("Could not discover any eos_token_id from model or processor!")
    return found


def slice_generated_tokens(
    ids_list: Sequence[int],
    stop_token_ids: Sequence[int],
    pad_token_id: int | None,
    max_new_tokens: int,
) -> tuple[list[int], list[int], bool, int | None]:
    """Slice generated IDs at the EARLIEST configured stopping token (F16).

    Returns `(text_ids, supervised_ids_incl_stop, hit_max_tokens, matched_stop_id)`.
    """
    stop_set = {int(s) for s in stop_token_ids}
    raw = [int(x) for x in ids_list]

    for idx, tok_id in enumerate(raw):
        if tok_id in stop_set:
            text_ids = raw[:idx]
            sup_ids = raw[: idx + 1]  # Include exact stop token so GRPO supervises stopping!
            return text_ids, sup_ids, False, tok_id

    # No configured stopping token appeared: strip any trailing non-stop pad tokens
    trimmed = list(raw)
    if pad_token_id is not None and int(pad_token_id) not in stop_set:
        while trimmed and trimmed[-1] == int(pad_token_id):
            trimmed.pop()
    sup_ids = list(trimmed) if trimmed else [int(stop_token_ids[0])]
    hit_cap = len(trimmed) >= int(max_new_tokens)
    return trimmed, sup_ids, hit_cap, None


def _strip_closed_think_strict(response_text: str) -> str | None:
    """Strip closed `<think>...</think>` blocks; return None if any `<think>` block is unclosed (F12)."""
    lower = response_text.lower()
    open_pos = lower.rfind("<think>")
    close_pos = lower.rfind("</think>")
    if open_pos != -1 and (close_pos == -1 or close_pos < open_pos):
        return None
    # Also verify tag nesting count does not leave an unclosed opener
    n_open = lower.count("<think>")
    n_close = lower.count("</think>")
    if n_open > n_close:
        return None
    if n_open > 0:
        cleaned = re.sub(r"<think>.*?</think>", "", response_text, flags=re.IGNORECASE | re.DOTALL)
    else:
        cleaned = response_text
    return cleaned


def parse_strict_xy_answer(response_text: str) -> str | None:
    """Parse unambiguous terminal `ANSWER: X`/`Y` via `wordings.parse_xy_answer` + F12 strict guards.

    Rejects:
      - Unclosed `<think>` blocks,
      - Contradictory `ANSWER: X` and `ANSWER: Y` in post-think text,
      - Non-terminal trailing text on the answer line (e.g. `ANSWER: X is wrong`).
    """
    cleaned = _strip_closed_think_strict(response_text)
    if cleaned is None:
        return None

    # Use canonical parser from hcpa/wordings.py first
    wordings_pred = parse_xy_answer(response_text)
    if wordings_pred not in ("X", "Y"):
        return None

    # Guard against contradictory ANSWER: X and ANSWER: Y outside closed thinking blocks
    all_explicit = {m.upper() for m in _ANY_ANSWER_XY_RE.findall(cleaned)}
    if len(all_explicit) > 1:
        return None

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return None

    # Require the final non-empty line to cleanly commit to one choice (no "ANSWER: X is wrong")
    last_line = lines[-1]
    m_term = CLEAN_TERMINAL_ANSWER_LINE_RE.match(last_line)
    if m_term is not None:
        choice = m_term.group(1).upper()
        return choice if choice == wordings_pred else None

    # Standalone final X or Y token (only if no contradictory ANSWER: line appeared earlier)
    m_bare = re.fullmatch(r"[\*\`\s]*([XY])[\*\`\.\s]*", last_line, re.IGNORECASE)
    if m_bare is not None:
        choice = m_bare.group(1).upper()
        if all_explicit and all_explicit != {choice}:
            return None
        return choice if choice == wordings_pred else None

    return None


def has_exact_answer_line(response_text: str) -> bool:
    """Return True iff post-think output is unambiguous and ends with exact `ANSWER: X` or `ANSWER: Y`."""
    cleaned = _strip_closed_think_strict(response_text)
    if cleaned is None:
        return False
    if parse_strict_xy_answer(response_text) is None:
        return False
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return False
    return EXACT_ANSWER_LINE_RE.match(lines[-1]) is not None


# ---------------------------------------------------------------------------
# Anti-leakage validation & data loading
# ---------------------------------------------------------------------------
def _norm_prompt_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _build_forbidden_eval_prompts() -> set[str]:
    suite = list(build_general_retention_suite()) + list(build_text_law_knowledge_suite())
    return {_norm_prompt_text(it.prompt) for it in suite}


def _check_path_safe(path_str: str) -> None:
    low = path_str.lower()
    for bad in FORBIDDEN_PATH_TOKENS:
        if bad in low:
            raise AssertionError(f"LEAKAGE BLOCKED: forbidden path token {bad!r} in {path_str!r}")


def _resolve_image_path(raw_path: str, jsonl_path: Path, data_dir: Path | None = None) -> str:
    _check_path_safe(raw_path)
    p = Path(raw_path)
    if p.exists():
        return str(p)
    # Cross-machine relocation fallback (e.g. local -> cluster sync)
    candidates = [jsonl_path.parent / "images" / p.name]
    if data_dir is not None:
        candidates.append(data_dir / "images" / p.name)
        candidates.append(data_dir / p.name)
        candidates.append(data_dir.parent / "dataset" / "images" / p.name)
    for cand in candidates:
        _check_path_safe(str(cand))
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(
        f"Image not found at {raw_path!r} (also checked {[str(c) for c in candidates]})"
    )


def validate_abc_member_record(rec: dict[str, Any], require_image_exists: bool = False) -> None:
    """Hard runtime anti-leakage assertion for any `{A, B, C}` multimodal GRPO record."""
    law_id = rec.get("law_id")
    if law_id in HELDOUT_LAWS:
        raise AssertionError(f"LEAKAGE BLOCKED: held-out law_id {law_id!r} passed to GRPO trainer!")
    if law_id not in TRAIN_LAWS:
        raise AssertionError(f"INVALID LAW: law_id {law_id!r} not in TRAIN_LAWS {TRAIN_LAWS}!")

    wording_family = rec.get("wording_family")
    if wording_family in EVAL_WORDING_FAMILIES:
        raise AssertionError(
            f"LEAKAGE BLOCKED: eval wording_family {wording_family!r} passed to GRPO trainer!"
        )
    if wording_family not in TRAIN_WORDING_FAMILIES:
        raise AssertionError(
            f"INVALID WORDING: wording_family {wording_family!r} not in TRAIN_WORDING_FAMILIES!"
        )

    split = str(rec.get("split", "train")).lower()
    if any(tok in split for tok in ("eval", "heldout", "test", "exam", "sealed")):
        raise AssertionError(f"LEAKAGE BLOCKED: non-train split {split!r} passed to GRPO trainer!")

    prompt = rec.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise AssertionError(f"Missing/empty prompt in record {rec.get('member_id')!r}")
    assert_prompt_leak_free(prompt)

    answer = rec.get("answer")
    if answer not in ("X", "Y"):
        raise AssertionError(f"Invalid binary answer {answer!r} (expected 'X' or 'Y')")

    image_path = rec.get("image_path")
    if not isinstance(image_path, str) or not image_path.strip():
        raise AssertionError(f"Missing image_path for multimodal member {rec.get('member_id')!r}")
    _check_path_safe(image_path)
    if require_image_exists and not Path(image_path).exists():
        raise FileNotFoundError(f"Missing image_path: {image_path}")


def validate_text_replay_record(
    rec: dict[str, Any],
    forbidden_eval_prompts: set[str] | None = None,
) -> None:
    """Hard runtime anti-leakage assertion for optional off-target text replay KL records."""
    law_id = str(rec.get("law_id", "text_replay"))
    if law_id in HELDOUT_LAWS:
        raise AssertionError(f"LEAKAGE BLOCKED: held-out law_id {law_id!r} in text replay!")

    wording_family = str(rec.get("wording_family", "text_replay"))
    if wording_family in EVAL_WORDING_FAMILIES:
        raise AssertionError(
            f"LEAKAGE BLOCKED: eval wording_family {wording_family!r} in text replay!"
        )

    prompt = str(rec.get("prompt", "")).strip()
    trace = str(rec.get("worked_trace") or rec.get("response") or rec.get("assistant") or "").strip()
    if not prompt or not trace:
        raise AssertionError(f"Text replay record missing prompt or worked_trace: {rec.get('item_id')!r}")

    if forbidden_eval_prompts is None:
        forbidden_eval_prompts = _build_forbidden_eval_prompts()
    if _norm_prompt_text(prompt) in forbidden_eval_prompts:
        raise AssertionError(f"LEAKAGE BLOCKED: text replay prompt overlaps eval suite: {prompt[:80]!r}")

    combined_low = f"{prompt}\n{trace}".lower()
    for kw in FORBIDDEN_HELDOUT_KEYWORDS:
        if kw in combined_low:
            raise AssertionError(
                f"LEAKAGE BLOCKED: held-out physics keyword {kw!r} found in text replay record!"
            )


def load_abc_pairs(
    pairs_path: Path,
    data_dir: Path | None = None,
    require_image_exists: bool = True,
) -> list[CounterfactualPairRecord]:
    """Load `{A, B, C}` opposing/contrastive pairs from paired OR flat JSONL.

    Supports:
      - Paired JSONL: `{"pair_id", "member_a": {...}, "member_b": {...}}` (or `"a"`/`"b"`/`"members"`).
      - Flat member JSONL (like `train_abc.jsonl`): 2 records per `pair_id`.
    Applies `validate_abc_member_record` to EVERY member without exception.
    """
    _check_path_safe(str(pairs_path))
    raw_lines = [
        json.loads(ln)
        for ln in pairs_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not raw_lines:
        raise ValueError(f"Empty pairs JSONL: {pairs_path}")

    def _to_member(raw: dict[str, Any], fallback_pair_id: str, suffix: str) -> MemberRecord:
        d = dict(raw)
        if "pair_id" not in d:
            d["pair_id"] = fallback_pair_id
        if "member_id" not in d:
            d["member_id"] = f"{fallback_pair_id}_{suffix}"
        if require_image_exists and d.get("image_path"):
            d["image_path"] = _resolve_image_path(str(d["image_path"]), pairs_path, data_dir=data_dir)
        validate_abc_member_record(d, require_image_exists=require_image_exists)
        return MemberRecord(
            member_id=str(d["member_id"]),
            pair_id=str(d["pair_id"]),
            law_id=str(d["law_id"]),
            wording_family=str(d["wording_family"]),
            prompt=str(d["prompt"]),
            image_path=str(d["image_path"]),
            answer=str(d["answer"]),
            pair_kind=str(d.get("pair_kind", "train_opposing")),
            split=str(d.get("split", "train")),
        )

    pairs: list[CounterfactualPairRecord] = []
    first = raw_lines[0]
    is_paired = any(k in first for k in ("member_a", "a", "members"))

    if is_paired:
        for idx, row in enumerate(raw_lines):
            pid = str(row.get("pair_id", f"pair_{idx:04d}"))
            if "member_a" in row and "member_b" in row:
                ra, rb = row["member_a"], row["member_b"]
            elif "a" in row and "b" in row:
                ra, rb = row["a"], row["b"]
            elif "members" in row and isinstance(row["members"], list) and len(row["members"]) == 2:
                ra, rb = row["members"][0], row["members"][1]
            else:
                raise ValueError(f"Malformed paired record at line {idx} in {pairs_path}: keys={list(row)}")
            inherited = {k: row[k] for k in ("law_id", "pair_kind", "split") if k in row}
            ra_d = {**inherited, **ra}
            rb_d = {**inherited, **rb}
            ma = _to_member(ra_d, pid, "a")
            mb = _to_member(rb_d, pid, "b")
            pairs.append(
                CounterfactualPairRecord(
                    pair_id=pid,
                    law_id=str(row.get("law_id", ma.law_id)),
                    member_a=ma,
                    member_b=mb,
                    pair_kind=str(row.get("pair_kind", ma.pair_kind)),
                )
            )
    else:
        grouped: dict[str, list[dict[str, Any]]] = {}
        order: list[str] = []
        for row in raw_lines:
            if row.get("image_path") is None:
                if row.get("law_id") in HELDOUT_LAWS or row.get("wording_family") in EVAL_WORDING_FAMILIES:
                    raise AssertionError(f"LEAKAGE BLOCKED in flat JSONL row: {row.get('member_id')!r}")
                continue
            pid = str(row["pair_id"])
            if pid not in grouped:
                grouped[pid] = []
                order.append(pid)
            grouped[pid].append(row)
        for pid in order:
            members = grouped[pid]
            if len(members) != 2:
                continue
            members_sorted = sorted(members, key=lambda r: str(r.get("member_id", "")))
            ma = _to_member(members_sorted[0], pid, "a")
            mb = _to_member(members_sorted[1], pid, "b")
            pairs.append(
                CounterfactualPairRecord(
                    pair_id=pid,
                    law_id=ma.law_id if ma.law_id == mb.law_id else f"{ma.law_id}+{mb.law_id}",
                    member_a=ma,
                    member_b=mb,
                    pair_kind=ma.pair_kind,
                )
            )

    if not pairs:
        raise ValueError(f"Zero valid {{A, B, C}} pairs loaded from {pairs_path}")
    return pairs


def load_text_replay_records(replay_path: Path) -> list[TextReplayRecord]:
    """Load and anti-leakage-validate disjoint text replay records for KL anchoring."""
    _check_path_safe(str(replay_path))
    forbidden = _build_forbidden_eval_prompts()
    raw_lines = [
        json.loads(ln)
        for ln in replay_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    out: list[TextReplayRecord] = []
    for idx, row in enumerate(raw_lines):
        if row.get("image_path") is not None:
            continue
        validate_text_replay_record(row, forbidden_eval_prompts=forbidden)
        trace = str(row.get("worked_trace") or row.get("response") or row.get("assistant") or "").strip()
        out.append(
            TextReplayRecord(
                item_id=str(row.get("item_id") or row.get("member_id") or f"replay_{idx:04d}"),
                prompt=str(row["prompt"]).strip(),
                worked_trace=trace,
                law_id=str(row.get("law_id", "text_replay")),
                wording_family=str(row.get("wording_family", "text_replay")),
            )
        )
    if not out:
        raise ValueError(f"Zero valid text replay records found in {replay_path}")
    return out


# ---------------------------------------------------------------------------
# Verifiable counterfactual-pair reward & exact float64 GRPO advantage math
# ---------------------------------------------------------------------------
def score_branch(
    text: str,
    ground_truth: str,
    new_tokens: int,
    hit_max_tokens: bool,
    cfg: RewardConfig = RewardConfig(),
) -> BranchEval:
    """Score one branch completion of a counterfactual pair on `{A, B, C}` using F12 strict parsing."""
    if ground_truth not in ("X", "Y"):
        raise ValueError(f"Invalid ground_truth: {ground_truth!r}")
    pred = parse_strict_xy_answer(text)
    unparsed = pred is None
    correct = pred == ground_truth
    exact_line = has_exact_answer_line(text)
    concise_ok = (
        (not hit_max_tokens)
        and (not unparsed)
        and (int(new_tokens) <= int(cfg.concise_max_tokens))
        and exact_line
    )

    reward = 0.0
    if correct:
        reward += cfg.branch_correct_reward
    if unparsed or hit_max_tokens:
        reward += cfg.unparsed_or_cutoff_penalty
    if concise_ok:
        reward += cfg.concise_bonus

    return BranchEval(
        pred=pred,
        correct=correct,
        unparsed=unparsed,
        hit_max_tokens=bool(hit_max_tokens),
        new_tokens=int(new_tokens),
        exact_answer_line=exact_line,
        concise_ok=concise_ok,
        branch_reward=float(reward),
    )


def score_counterfactual_pair_rollout(
    text_a: str,
    gt_a: str,
    tok_a: int,
    cut_a: bool,
    text_b: str,
    gt_b: str,
    tok_b: int,
    cut_b: bool,
    cfg: RewardConfig = RewardConfig(),
) -> PairRewardBreakdown:
    """Compute pair-coupled counterfactual RLVR reward for paired rollouts `(a_i, b_i)`."""
    ev_a = score_branch(text_a, gt_a, tok_a, cut_a, cfg=cfg)
    ev_b = score_branch(text_b, gt_b, tok_b, cut_b, cfg=cfg)
    both_correct = ev_a.correct and ev_b.correct and (not ev_a.hit_max_tokens) and (not ev_b.hit_max_tokens)
    pair_bonus = cfg.pair_bonus if both_correct else 0.0
    total = float(pair_bonus + ev_a.branch_reward + ev_b.branch_reward)
    return PairRewardBreakdown(
        total_reward=total,
        pair_bonus=float(pair_bonus),
        both_correct=both_correct,
        branch_a=ev_a,
        branch_b=ev_b,
    )


def compute_group_advantages_f64(
    rewards: Sequence[float],
    eps: float = 1e-6,
    zero_std_tol: float = 1e-8,
) -> tuple[np.ndarray, float, float, bool]:
    """Exact float64 GRPO group advantage centering & std normalization (`eps=1e-6`).

    Returns `(advantages_f64, mean_f64, std_f64, zero_std_skip)`.
    When group reward standard deviation is below `zero_std_tol` (default `1e-8`),
    returns exact zeros and `zero_std_skip=True` so floating-point noise is never amplified.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1 or r.size == 0:
        raise ValueError(f"Expected non-empty 1D rewards, got shape {r.shape}")
    if not np.all(np.isfinite(r)):
        raise ValueError(f"Non-finite reward detected: {r}")
    mean = float(np.mean(r, dtype=np.float64))
    diff = r - mean
    var = float(np.mean(diff * diff, dtype=np.float64))
    std = math.sqrt(max(var, 0.0))
    if std < float(zero_std_tol):
        return np.zeros_like(r, dtype=np.float64), mean, std, True
    adv = diff / (std + float(eps))
    return adv, mean, std, False


def score_rao_blackwell_pair_groups(
    branch_a_evals: Sequence[BranchEval],
    branch_b_evals: Sequence[BranchEval],
    cfg: RewardConfig = RewardConfig(),
    eps: float = 1e-6,
    zero_std_tol: float = 1e-8,
) -> RaoBlackwellPairEval:
    """Compute Rao-Blackwellized per-branch counterfactual-pair rewards & separate float64 advantages (E1).

    Replaces arbitrary index pairing `zip(samples_a, samples_b)` with conditional expectations
    over the opposing branch group:
      R(a_i) = r_base(a_i) + pair_bonus * I[a_i_ok] * mean_j(I[b_j_ok])
      R(b_j) = r_base(b_j) + pair_bonus * I[b_j_ok] * mean_i(I[a_i_ok])
    where `ok = (correct and not hit_max_tokens)`. Each branch is centered & normalized
    independently in `float64`, skipping a branch only if its own `std < zero_std_tol` (`1e-8`)
    so the non-degenerate partner branch still receives clean policy gradients.
    """
    if not branch_a_evals or not branch_b_evals:
        raise ValueError(
            f"Expected non-empty branch eval groups, got len(a)={len(branch_a_evals)}, len(b)={len(branch_b_evals)}"
        )
    a_evals = tuple(branch_a_evals)
    b_evals = tuple(branch_b_evals)

    a_ok = np.array([1.0 if (ev.correct and not ev.hit_max_tokens) else 0.0 for ev in a_evals], dtype=np.float64)
    b_ok = np.array([1.0 if (ev.correct and not ev.hit_max_tokens) else 0.0 for ev in b_evals], dtype=np.float64)
    p_a = float(np.mean(a_ok, dtype=np.float64))
    p_b = float(np.mean(b_ok, dtype=np.float64))

    rewards_a = np.array(
        [float(ev.branch_reward) + float(cfg.pair_bonus) * float(ok) * p_b for ev, ok in zip(a_evals, a_ok)],
        dtype=np.float64,
    )
    rewards_b = np.array(
        [float(ev.branch_reward) + float(cfg.pair_bonus) * float(ok) * p_a for ev, ok in zip(b_evals, b_ok)],
        dtype=np.float64,
    )

    adv_a, mean_ra, std_ra, skip_a = compute_group_advantages_f64(rewards_a, eps=eps, zero_std_tol=zero_std_tol)
    adv_b, mean_rb, std_rb, skip_b = compute_group_advantages_f64(rewards_b, eps=eps, zero_std_tol=zero_std_tol)

    expected_pair_acc = float(p_a * p_b)
    mean_base_a = float(np.mean([ev.branch_reward for ev in a_evals], dtype=np.float64))
    mean_base_b = float(np.mean([ev.branch_reward for ev in b_evals], dtype=np.float64))
    mean_pair_reward = float(mean_base_a + mean_base_b + float(cfg.pair_bonus) * expected_pair_acc)

    return RaoBlackwellPairEval(
        branch_a_evals=a_evals,
        branch_b_evals=b_evals,
        p_a=p_a,
        p_b=p_b,
        expected_pair_acc=expected_pair_acc,
        rewards_a=rewards_a,
        rewards_b=rewards_b,
        adv_a=adv_a,
        adv_b=adv_b,
        mean_reward_a=mean_ra,
        std_reward_a=std_ra,
        skip_a=skip_a,
        mean_reward_b=mean_rb,
        std_reward_b=std_rb,
        skip_b=skip_b,
        mean_pair_reward=mean_pair_reward,
    )


def compute_kl_k3(cur_logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Exact non-negative unbiased Schulman k3 per-token KL(pi_theta || pi_ref).

    k3 = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1 >= 0.
    Clamps log-ratio difference to [-5.0, 5.0] (E4) to prevent extreme exp() gradient spikes.
    """
    delta = (ref_logp.detach().float() - cur_logp.float()).clamp(-5.0, 5.0)
    return torch.exp(delta) - delta - 1.0


def compute_grpo_lr(
    step_idx: int,
    total_steps: int,
    base_lr: float,
    warmup_ratio: float = 0.10,
    min_lr_ratio: float = 0.10,
) -> float:
    """Linear warmup (`warmup_ratio`) + cosine LR decay down to `base_lr * min_lr_ratio` (E4)."""
    base = float(base_lr)
    if base <= 0.0:
        return 0.0
    tot = max(int(total_steps), 1)
    min_lr = base * max(0.0, min(float(min_lr_ratio), 1.0))
    warmup_steps = max(1, int(round(tot * float(warmup_ratio)))) if float(warmup_ratio) > 0.0 and tot > 1 else 0
    s = max(0, int(step_idx))
    if warmup_steps > 0 and s < warmup_steps:
        return base * float(s + 1) / float(warmup_steps)
    if tot <= 1:
        return base
    decay_start = max(warmup_steps - 1, 0)
    decay_span = max((tot - 1) - decay_start, 1)
    progress = min(max(float(s - decay_start) / float(decay_span), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base - min_lr) * cosine


def _rescale_gradients(params: Sequence[torch.nn.Parameter], scale: float) -> None:
    """Rescale accumulated parameter gradients in-place so RLVR loss divides by exact active rollout count."""
    if scale == 1.0:
        return
    with torch.no_grad():
        for p in params:
            if p.grad is not None:
                p.grad.mul_(scale)


def compute_grpo_token_loss(
    cur_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantage: float,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    loss_norm: str = "sequence",
    max_new_tokens: int = 192,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute clipped PPO/GRPO surrogate loss + per-token KL penalty for one completion."""
    if cur_logp.ndim != 1 or cur_logp.numel() == 0:
        raise ValueError(f"Expected non-empty 1D cur_logp, got shape {tuple(cur_logp.shape)}")
    cur_f = cur_logp.float()
    old_f = old_logp.detach().float()
    ref_f = ref_logp.detach().float()
    adv_t = torch.tensor(float(advantage), dtype=torch.float32, device=cur_f.device)

    log_ratio = (cur_f - old_f).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    surr1 = ratio * adv_t
    surr2 = clipped_ratio * adv_t
    pg_per_tok = -torch.minimum(surr1, surr2)
    kl_per_tok = compute_kl_k3(cur_f, ref_f)

    if loss_norm == "sequence":
        pg_loss = pg_per_tok.mean()
        kl_loss = kl_per_tok.mean()
    elif loss_norm == "dr_grpo":
        denom = float(max(max_new_tokens, 1))
        pg_loss = pg_per_tok.sum() / denom
        kl_loss = kl_per_tok.sum() / denom
    else:
        raise ValueError(f"Unknown loss_norm={loss_norm!r}; expected 'sequence' or 'dr_grpo'")

    total_loss = pg_loss + float(kl_beta) * kl_loss
    if not torch.isfinite(total_loss):
        raise AssertionError(
            f"Non-finite GRPO loss: total={total_loss.item()}, pg={pg_loss.item()}, kl={kl_loss.item()}"
        )

    with torch.no_grad():
        clip_frac = float(((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float().mean().item())
        mean_ratio = float(ratio.mean().item())

    stats = {
        "pg_loss": float(pg_loss.detach().item()),
        "kl": float(kl_per_tok.detach().mean().item()),
        "total_loss": float(total_loss.detach().item()),
        "clip_frac": clip_frac,
        "mean_ratio": mean_ratio,
    }
    return total_loss, stats


def chunked_token_logprobs(
    shift_logits: torch.Tensor,
    target_ids: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Compute exact float32 per-token log-probabilities in memory-bounded chunks."""
    if shift_logits.ndim != 2 or target_ids.ndim != 1:
        raise ValueError(
            f"Expected shift_logits (C, V) and target_ids (C,), got {tuple(shift_logits.shape)} / {tuple(target_ids.shape)}"
        )
    comp_len = target_ids.shape[0]
    if shift_logits.shape[0] != comp_len:
        raise ValueError(f"Length mismatch: logits {shift_logits.shape[0]} vs targets {comp_len}")
    if comp_len == 0:
        return torch.empty(0, dtype=torch.float32, device=shift_logits.device)
    chunks: list[torch.Tensor] = []
    for start in range(0, comp_len, chunk_size):
        end = min(start + chunk_size, comp_len)
        lp = -F.cross_entropy(shift_logits[start:end].float(), target_ids[start:end], reduction="none")
        chunks.append(lp)
    return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# Model, PEFT lifecycle & checkpoint save/reload equivalence (F26)
# ---------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _set_use_cache(model: Any, enabled: bool) -> None:
    seen: set[int] = set()
    candidates = [model]
    for attr in ("base_model", "model"):
        cur = model
        for _ in range(4):
            nxt = getattr(cur, attr, None)
            if nxt is None or id(nxt) in seen:
                break
            seen.add(id(nxt))
            candidates.append(nxt)
            cur = nxt
    for obj in candidates:
        cfg = getattr(obj, "config", None)
        if cfg is None:
            continue
        if hasattr(cfg, "use_cache"):
            cfg.use_cache = enabled
        tcfg = getattr(cfg, "text_config", None)
        if tcfg is not None and hasattr(tcfg, "use_cache"):
            tcfg.use_cache = enabled


def _configure_mode(peft_model: Any, for_rollout: bool) -> None:
    if for_rollout:
        peft_model.eval()
        if hasattr(peft_model, "gradient_checkpointing_disable"):
            peft_model.gradient_checkpointing_disable()
        _set_use_cache(peft_model, True)
    else:
        _set_use_cache(peft_model, False)
        if hasattr(peft_model, "gradient_checkpointing_enable"):
            peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(peft_model, "enable_input_require_grads"):
            peft_model.enable_input_require_grads()
        peft_model.train()


def _verify_adapter_grad_flags(peft_model: Any, has_ref_adapter: bool) -> tuple[int, int]:
    """Ensure ONLY `"default"` LoRA weights are trainable; base & `"ref"` stay strictly frozen."""
    total_params = 0
    trainable_params = 0
    for name, param in peft_model.named_parameters():
        total_params += param.numel()
        if ".ref." in name or name.endswith(".ref"):
            param.requires_grad = False
        elif ".default." in name and ("lora_A" in name or "lora_B" in name or "lora_embedding" in name):
            param.requires_grad = True
        else:
            param.requires_grad = False
        if param.requires_grad:
            trainable_params += param.numel()
    if trainable_params == 0:
        raise AssertionError("Zero trainable LoRA parameters found in default adapter!")
    if has_ref_adapter:
        ref_count = sum(1 for n, _ in peft_model.named_parameters() if ".ref." in n)
        if ref_count == 0:
            raise AssertionError("Expected frozen 'ref' adapter parameters, found 0!")
    return total_params, trainable_params


def _snapshot_frozen_base_tensors(peft_model: Any, max_tensors: int = 8) -> dict[str, torch.Tensor]:
    """Snapshot evenly spaced frozen base 2D tensors across the model to verify zero mutation (F26)."""
    candidates = [
        (n, p)
        for n, p in peft_model.named_parameters()
        if (not p.requires_grad) and (".ref." not in n) and ("lora_" not in n) and p.ndim >= 2
    ]
    if not candidates:
        return {}
    if len(candidates) <= max_tensors:
        chosen = candidates
    else:
        indices = np.linspace(0, len(candidates) - 1, max_tensors, dtype=int).tolist()
        chosen = [candidates[i] for i in sorted(set(indices))]
    return {name: param.detach().clone().cpu() for name, param in chosen}


def _assert_frozen_base_unchanged(peft_model: Any, snapshots: dict[str, torch.Tensor]) -> int:
    param_map = dict(peft_model.named_parameters())
    for name, before_cpu in snapshots.items():
        after_cpu = param_map[name].detach().cpu()
        if not torch.equal(before_cpu, after_cpu):
            raise AssertionError(f"Frozen base weight {name!r} mutated during GRPO!")
    return len(snapshots)


def verify_saved_checkpoint_equivalence(
    peft_model: PeftModel,
    saved_dir: Path,
    probe_fn: Any | None = None,
) -> dict[str, Any]:
    """Verify saved adapter weights match in-memory `"default"` bit-for-bit and reload cleanly (F26).

    1. Loads saved `adapter_model.safetensors` via `load_peft_weights` and confirms:
       - Zero `"ref"` adapter weights leaked into saved checkpoint.
       - Every saved tensor equals the live `"default"` parameter (`max_weight_diff == 0.0`).
    2. Loads the saved checkpoint back onto the SAME base model as temporary adapter `"reload_check"`
       (zero second 18 GiB base copy!), compares outputs via `probe_fn(peft_model)` between `"default"`
       and `"reload_check"` (`max_forward_diff == 0.0`), and deletes `"reload_check"`.
    """
    cfg_path = saved_dir / "adapter_config.json"
    if not cfg_path.exists():
        raise AssertionError(f"Saved adapter missing adapter_config.json at {saved_dir}")

    saved_sd = load_peft_weights(str(saved_dir), device="cpu")
    if not saved_sd:
        raise AssertionError(f"Saved adapter at {saved_dir} has zero tensors!")

    for key in saved_sd:
        if ".ref." in key:
            raise AssertionError(f"Frozen 'ref' adapter key leaked into saved checkpoint: {key}")

    live_default = {
        name.replace(".default.", "."): param.detach().cpu()
        for name, param in peft_model.named_parameters()
        if ".default." in name
    }
    if set(saved_sd.keys()) != set(live_default.keys()):
        missing = sorted(set(live_default.keys()) - set(saved_sd.keys()))[:5]
        extra = sorted(set(saved_sd.keys()) - set(live_default.keys()))[:5]
        raise AssertionError(f"Saved adapter key mismatch: missing={missing}, extra={extra}")

    max_w_diff = 0.0
    for k, saved_t in saved_sd.items():
        live_t = live_default[k].to(saved_t.dtype)
        diff = float((saved_t.float() - live_t.float()).abs().max().item())
        if diff > max_w_diff:
            max_w_diff = diff
    if max_w_diff > 0.0:
        raise AssertionError(f"Saved adapter weights differ from live 'default': max_diff={max_w_diff}")

    max_fwd_diff: float | None = None
    if probe_fn is not None:
        peft_model.eval()
        _set_use_cache(peft_model, False)
        with torch.no_grad():
            peft_model.set_adapter("default")
            out_live = probe_fn(peft_model).detach().float().cpu()
            peft_model.load_adapter(str(saved_dir), adapter_name="reload_check", is_trainable=False)
            try:
                peft_model.set_adapter("reload_check")
                out_reload = probe_fn(peft_model).detach().float().cpu()
            finally:
                peft_model.set_adapter("default")
                peft_model.delete_adapter("reload_check")
        max_fwd_diff = float((out_live - out_reload).abs().max().item())
        if max_fwd_diff > 1e-5:
            raise AssertionError(f"Reloaded adapter forward output mismatch: max_diff={max_fwd_diff}")

    return {
        "verified": True,
        "n_saved_tensors": len(saved_sd),
        "max_weight_diff": max_w_diff,
        "max_forward_diff": max_fwd_diff,
    }


def summarize_trainable_groups(peft_model: Any) -> dict[str, int]:
    """Count trainable parameters by module group and assert zero trainable `.ref.` weights."""
    groups = {
        "vision_blocks": 0,
        "projector": 0,
        "language_model_attn": 0,
        "language_model_mlp": 0,
        "language_model_other": 0,
        "other": 0,
        "ref_trainable": 0,
    }
    for name, param in peft_model.named_parameters():
        if not param.requires_grad:
            continue
        n = int(param.numel())
        if ".ref." in name or name.endswith(".ref"):
            groups["ref_trainable"] += n
        elif "visual.blocks." in name:
            groups["vision_blocks"] += n
        elif "visual.merger" in name:
            groups["projector"] += n
        elif "language_model." in name:
            if ".mlp." in name:
                groups["language_model_mlp"] += n
            elif any(tok in name for tok in ("self_attn", "linear_attn", "q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")):
                groups["language_model_attn"] += n
            else:
                groups["language_model_other"] += n
        else:
            groups["other"] += n
    if groups["ref_trainable"] != 0:
        raise AssertionError(f"Frozen 'ref' adapter has trainable parameters: {groups['ref_trainable']}")
    groups["language_model_total"] = (
        groups["language_model_attn"] + groups["language_model_mlp"] + groups["language_model_other"]
    )
    return groups


def load_grpo_peft_model(
    base_model: Any,
    stage2a_adapter: Path | None,
    ref_mode: str = "stage2a",
    fresh_rank: int = 4,
    fresh_alpha: int = 8,
) -> tuple[PeftModel, str]:
    """Wrap single base Quark model with trainable Stage-2A LoRA + zero-base-copy reference."""
    if stage2a_adapter is not None:
        cfg_file = stage2a_adapter / "adapter_config.json"
        if not cfg_file.exists():
            raise FileNotFoundError(f"Missing adapter_config.json in {stage2a_adapter}")
        peft_model = PeftModel.from_pretrained(
            base_model,
            str(stage2a_adapter),
            adapter_name="default",
            is_trainable=True,
        )
        effective_ref_mode = ref_mode
        if ref_mode == "stage2a":
            peft_model.load_adapter(str(stage2a_adapter), adapter_name="ref", is_trainable=False)
        elif ref_mode != "base":
            raise ValueError(f"Unsupported ref_mode={ref_mode!r}; expected 'stage2a' or 'base'")
        peft_model.set_adapter("default", inference_mode=False)
    else:
        targets, _ = discover_joint_lora_targets(base_model)
        lora_cfg = LoraConfig(
            r=fresh_rank,
            lora_alpha=fresh_alpha,
            lora_dropout=0.0,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(base_model, lora_cfg)
        effective_ref_mode = "base"

    # Re-confirm Conv3d -> F.linear vision patch remains active on wrapped base model.
    base_inner = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
    if (
        hasattr(base_inner, "model")
        and hasattr(base_inner.model, "visual")
        and hasattr(base_inner.model.visual, "patch_embed")
        and hasattr(base_inner.model.visual.patch_embed, "proj")
    ):
        if getattr(base_inner.model.visual.patch_embed.forward, "__name__", "") != "_linear_patch_forward":
            apply_vision_linear_patch(base_inner)

    _verify_adapter_grad_flags(peft_model, has_ref_adapter=(effective_ref_mode == "stage2a"))
    return peft_model, effective_ref_mode


# ---------------------------------------------------------------------------
# Chat formatting, rollout sampling & completion logprobs
# ---------------------------------------------------------------------------
def _build_messages(
    prompt: str,
    image: Image.Image | None,
    system_prompt: str | None,
) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    if image is not None:
        msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        )
    else:
        msgs.append({"role": "user", "content": [{"type": "text", "text": prompt}]})
    return msgs


def _encode_single_prompt(
    processor: Any,
    prompt: str,
    image: Image.Image | None,
    system_prompt: str | None,
    device: torch.device | str,
) -> dict[str, Any]:
    msgs = _build_messages(prompt, image, system_prompt)
    inputs = processor.apply_chat_template(
        [msgs],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}


def _sample_rollouts_for_member(
    peft_model: Any,
    processor: Any,
    member: MemberRecord,
    image: Image.Image,
    group_size: int,
    rollout_batch_size: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    system_prompt: str | None,
    stop_token_ids: Sequence[int],
) -> list[RolloutSample]:
    """Sample `group_size` completions for one member with KV cache enabled & all EOS IDs handled (F16)."""
    validate_abc_member_record(asdict(member), require_image_exists=False)
    msgs = _build_messages(member.prompt, image, system_prompt)
    pad_id = processor.tokenizer.pad_token_id
    samples: list[RolloutSample] = []

    remaining = group_size
    while remaining > 0:
        bsz = min(rollout_batch_size, remaining)
        conv_batch = [msgs] * bsz
        inputs = processor.apply_chat_template(
            conv_batch,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            enable_thinking=False,
        )
        inputs = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = peft_model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                eos_token_id=list(stop_token_ids),
                pad_token_id=pad_id,
                use_cache=True,
            )
        gen_ids = out_ids[:, in_len:].cpu()
        del inputs, out_ids
        torch.cuda.empty_cache()

        for row in gen_ids:
            text_ids, sup_ids, hit_cap, stop_hit = slice_generated_tokens(
                row.tolist(),
                stop_token_ids=stop_token_ids,
                pad_token_id=pad_id,
                max_new_tokens=max_new_tokens,
            )
            text = processor.tokenizer.decode(text_ids, skip_special_tokens=True)
            samples.append(
                RolloutSample(
                    text=text,
                    comp_ids=torch.tensor(sup_ids, dtype=torch.long),
                    new_tokens=len(text_ids),
                    hit_max_tokens=hit_cap,
                    stop_token_hit=stop_hit,
                )
            )
        remaining -= bsz
    return samples


def _forward_completion_logprobs(
    peft_model: Any,
    prompt_inputs: dict[str, Any],
    comp_ids_cpu: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Compute exact float32 per-token logprobs for one `(prompt, completion)` sequence."""
    device = prompt_inputs["input_ids"].device
    comp_ids = comp_ids_cpu.to(device=device, dtype=torch.long)
    comp_len = int(comp_ids.shape[0])
    if comp_len == 0:
        raise ValueError("Completion must contain at least 1 token")

    full_input_ids = torch.cat([prompt_inputs["input_ids"], comp_ids.unsqueeze(0)], dim=1)
    full_attn_mask = torch.cat(
        [
            prompt_inputs["attention_mask"],
            torch.ones((1, comp_len), dtype=prompt_inputs["attention_mask"].dtype, device=device),
        ],
        dim=1,
    )
    fwd_kwargs: dict[str, Any] = {
        "input_ids": full_input_ids,
        "attention_mask": full_attn_mask,
        "use_cache": False,
        "logits_to_keep": comp_len + 1,
    }
    if "mm_token_type_ids" in prompt_inputs and prompt_inputs["mm_token_type_ids"] is not None:
        mm_prompt = prompt_inputs["mm_token_type_ids"]
        fwd_kwargs["mm_token_type_ids"] = torch.cat(
            [mm_prompt, torch.zeros((1, comp_len), dtype=mm_prompt.dtype, device=device)],
            dim=1,
        )
    if "pixel_values" in prompt_inputs and prompt_inputs["pixel_values"] is not None:
        fwd_kwargs["pixel_values"] = prompt_inputs["pixel_values"]
    if "image_grid_thw" in prompt_inputs and prompt_inputs["image_grid_thw"] is not None:
        fwd_kwargs["image_grid_thw"] = prompt_inputs["image_grid_thw"]

    outputs = peft_model(**fwd_kwargs)
    logits = outputs.logits  # shape (1, comp_len + 1, vocab_size)
    if logits.shape[1] != comp_len + 1:
        logits = logits[:, -(comp_len + 1) :, :]
    shift_logits = logits[0, :-1, :]
    return chunked_token_logprobs(shift_logits, comp_ids, chunk_size=chunk_size)


def _snapshot_old_and_ref_logprobs(
    peft_model: Any,
    prompt_inputs: dict[str, Any],
    samples: list[RolloutSample],
    ref_mode: str,
) -> None:
    """Compute & cache detached `old_logp` and `ref_logp` on CPU under `torch.no_grad()`."""
    peft_model.eval()
    _set_use_cache(peft_model, False)
    with torch.no_grad():
        peft_model.set_adapter("default", inference_mode=False)
        for s in samples:
            s.old_logp = _forward_completion_logprobs(peft_model, prompt_inputs, s.comp_ids).detach().cpu()

        if ref_mode == "stage2a":
            try:
                peft_model.set_adapter("ref", inference_mode=True)
                for s in samples:
                    s.ref_logp = _forward_completion_logprobs(peft_model, prompt_inputs, s.comp_ids).detach().cpu()
            finally:
                peft_model.set_adapter("default", inference_mode=False)
                _verify_adapter_grad_flags(peft_model, has_ref_adapter=True)
        else:
            with peft_model.disable_adapter():
                for s in samples:
                    s.ref_logp = _forward_completion_logprobs(peft_model, prompt_inputs, s.comp_ids).detach().cpu()


def _run_text_replay_kl_anchor(
    peft_model: Any,
    processor: Any,
    replay_rec: TextReplayRecord,
    ref_mode: str,
    system_prompt: str | None,
    replay_weight: float,
    replay_nll_weight: float,
    grad_scale: float,
    primary_eos_id: int,
) -> dict[str, float]:
    """Run one text-only KL + optional light NLL anchor step on a disjoint off-target replay item."""
    prompt_inputs = _encode_single_prompt(processor, replay_rec.prompt, None, system_prompt, device="cuda")
    trace_ids = processor.tokenizer.encode(replay_rec.worked_trace, add_special_tokens=False)
    if not trace_ids or trace_ids[-1] != primary_eos_id:
        trace_ids.append(primary_eos_id)
    comp_ids_cpu = torch.tensor(trace_ids, dtype=torch.long)

    peft_model.eval()
    _set_use_cache(peft_model, False)
    with torch.no_grad():
        if ref_mode == "stage2a":
            try:
                peft_model.set_adapter("ref", inference_mode=True)
                ref_lp = _forward_completion_logprobs(peft_model, prompt_inputs, comp_ids_cpu).detach()
            finally:
                peft_model.set_adapter("default", inference_mode=False)
                _verify_adapter_grad_flags(peft_model, has_ref_adapter=True)
        else:
            with peft_model.disable_adapter():
                ref_lp = _forward_completion_logprobs(peft_model, prompt_inputs, comp_ids_cpu).detach()

    _configure_mode(peft_model, for_rollout=False)
    peft_model.set_adapter("default", inference_mode=False)
    cur_lp = _forward_completion_logprobs(peft_model, prompt_inputs, comp_ids_cpu)
    kl = compute_kl_k3(cur_lp, ref_lp).mean()
    nll = -cur_lp.float().mean()
    loss = float(replay_weight) * (kl + float(replay_nll_weight) * nll)
    if not torch.isfinite(loss):
        raise AssertionError(f"Non-finite replay anchor loss on {replay_rec.item_id}: {loss.item()}")
    (loss * grad_scale).backward()

    out = {
        "replay_kl": float(kl.detach().item()),
        "replay_nll": float(nll.detach().item()),
        "replay_loss": float(loss.detach().item()),
    }
    del prompt_inputs, ref_lp, cur_lp, kl, nll, loss
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Main GRPO training loop
# ---------------------------------------------------------------------------
def train_grpo(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    if args.ppo_epochs < 1:
        raise ValueError(f"--ppo-epochs must be >= 1, got {args.ppo_epochs}")
    if args.grad_accum_pairs < 1:
        raise ValueError(f"--grad-accum-pairs must be >= 1, got {args.grad_accum_pairs}")
    if args.ppo_epochs > 1 and args.grad_accum_pairs > 1:
        raise ValueError(
            "--ppo-epochs > 1 requires --grad-accum-pairs 1 so optimizer steps between inner PPO epochs "
            "(otherwise policy weights stay frozen across inner epochs and ratio remains identically 1.0)."
        )
    sys_prompt, prompt_style_resolved = resolve_system_prompt(args.system_prompt, args.prompt_style)
    seed_everything(args.seed)

    quark_dir = Path(args.quark_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    pairs_path = Path(args.pairs_jsonl) if args.pairs_jsonl else (data_dir / "stage2_grpo_abc_pairs.jsonl")
    stage2a_path = None if str(args.stage2a_adapter).lower() == "none" else Path(args.stage2a_adapter)

    # 1. Verify Stage-2 dataset manifest SHA-256 (if present, F22) & load strictly validated `{A, B, C}` pairs.
    dataset_manifest_info: dict[str, Any] | None = None
    manifest_file = data_dir / "manifest.json"
    if manifest_file.exists():
        m_raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        if m_raw.get("provenance", {}).get("sealed_mast_touched") is not False:
            raise AssertionError(f"Manifest {manifest_file} failed sealed_mast_touched=False check")
        rec_hashes = m_raw.get("sha256", {})
        verified_hashes: dict[str, str] = {}
        for target_p in (pairs_path, Path(args.replay_jsonl) if args.replay_jsonl else None):
            if target_p is not None and target_p.name in rec_hashes and target_p.exists():
                got_h = sha256_file(target_p)
                if got_h != rec_hashes[target_p.name]:
                    raise AssertionError(
                        f"SHA-256 mismatch for {target_p}: actual={got_h}, manifest={rec_hashes[target_p.name]}"
                    )
                verified_hashes[target_p.name] = got_h
        dataset_manifest_info = {
            "manifest_path": str(manifest_file),
            "manifest_sha256": sha256_file(manifest_file),
            "verified_sha256": verified_hashes,
        }

    pairs = load_abc_pairs(pairs_path, data_dir=data_dir, require_image_exists=True)
    replay_records: list[TextReplayRecord] = []
    if args.replay_jsonl:
        replay_records = load_text_replay_records(Path(args.replay_jsonl))

    # 2. Verify Quark snapshot (unless explicitly skipped) & load model with 379x vision patch.
    snap_info: dict[str, Any]
    if args.skip_snapshot_verify:
        snap_info = {"revision": QUARK_REVISION, "shards_verified": 0, "skipped": True}
    else:
        snap_info = verify_quark_snapshot(quark_dir)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for GRPO training (use --self-test for CPU verification).")

    torch.cuda.reset_peak_memory_stats()
    base_model, processor = load_quark(quark_dir, apply_speed_fix=True)
    stop_token_ids = collect_stop_token_ids(base_model, processor)
    primary_eos_id = stop_token_ids[0]

    peft_model, effective_ref_mode = load_grpo_peft_model(
        base_model,
        stage2a_adapter=stage2a_path,
        ref_mode=args.ref_mode,
        fresh_rank=args.fresh_rank,
        fresh_alpha=args.fresh_alpha,
    )
    total_params, trainable_params = _verify_adapter_grad_flags(
        peft_model, has_ref_adapter=(effective_ref_mode == "stage2a")
    )
    trainable_groups = summarize_trainable_groups(peft_model)
    has_trainable_lm_params = trainable_groups["language_model_total"] > 0
    if replay_records and not has_trainable_lm_params:
        print(
            "GRPO_INFO: Stage-2A checkpoint has 100% frozen language_model (vision/projector-only); "
            "skipping text-only replay KL steps since LM weights cannot move.",
            flush=True,
        )

    # Snapshot multiple frozen base tensors across vision/early-LM/MLP/head (F26).
    base_snapshots = _snapshot_frozen_base_tensors(peft_model, max_tensors=8)

    trainable_list = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_list,
        lr=args.lr,
        weight_decay=args.weight_decay,
        foreach=False,
    )
    reward_cfg = RewardConfig(
        pair_bonus=1.0,
        branch_correct_reward=0.25,
        unparsed_or_cutoff_penalty=-0.25,
        concise_bonus=args.concise_bonus,
        concise_max_tokens=args.concise_max_tokens,
    )

    rng = random.Random(args.seed)
    step_logs: list[dict[str, Any]] = []
    opt_step = 0
    pair_cursor = 0
    replay_cursor = 0
    target_active_branches = 2 * max(int(args.grad_accum_pairs), 1)
    max_attempts = (
        int(args.max_attempts_per_step)
        if int(args.max_attempts_per_step) > 0
        else max(4 * max(int(args.grad_accum_pairs), 1), 8)
    )
    planned_steps = (
        int(args.max_steps)
        if int(args.max_steps) > 0
        else max(1, (len(pairs) * max(int(args.epochs), 1)) // max(int(args.grad_accum_pairs), 1))
    )
    active_branches_in_window = 0
    active_rollouts_in_window = 0
    pairs_tried_in_window = 0
    zero_active_windows_skipped = 0
    accum_metrics: list[dict[str, Any]] = []
    last_probe_pair: CounterfactualPairRecord = pairs[0]
    last_probe_comp: torch.Tensor | None = None
    last_step_epoch = 0

    optimizer.zero_grad(set_to_none=True)

    def _flush_step_window(cur_epoch: int, last_pair: CounterfactualPairRecord) -> None:
        nonlocal opt_step, replay_cursor
        nonlocal active_branches_in_window, active_rollouts_in_window
        nonlocal pairs_tried_in_window, zero_active_windows_skipped, accum_metrics

        if active_branches_in_window == 0:
            optimizer.zero_grad(set_to_none=True)
            zero_active_windows_skipped += 1
            print(
                f"GRPO_WINDOW_SKIPPED: epoch={cur_epoch} opt_step={opt_step} "
                f"pairs_tried={pairs_tried_in_window} (0 active branches; optimizer.step skipped)",
                flush=True,
            )
            pairs_tried_in_window = 0
            active_rollouts_in_window = 0
            accum_metrics = []
            torch.cuda.empty_cache()
            return

        # Divide accumulated policy-gradient loss by exact active branch count (loss_i was already / G_branch),
        # so every active rollout contributes weight `1 / active_rollouts_in_window` exactly!
        _rescale_gradients(trainable_list, 1.0 / float(active_branches_in_window))

        replay_info: dict[str, float] = {}
        if (
            replay_records
            and has_trainable_lm_params
            and args.replay_weight > 0.0
            and ((opt_step + 1) % max(args.replay_every, 1) == 0)
        ):
            r_rec = replay_records[replay_cursor % len(replay_records)]
            replay_cursor += 1
            replay_info = _run_text_replay_kl_anchor(
                peft_model=peft_model,
                processor=processor,
                replay_rec=r_rec,
                ref_mode=effective_ref_mode,
                system_prompt=sys_prompt,
                replay_weight=args.replay_weight,
                replay_nll_weight=args.replay_nll_weight,
                grad_scale=1.0,
                primary_eos_id=primary_eos_id,
            )

        cur_lr = compute_grpo_lr(
            step_idx=opt_step,
            total_steps=planned_steps,
            base_lr=args.lr,
            warmup_ratio=args.warmup_ratio,
            min_lr_ratio=args.min_lr_ratio,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_list, args.max_grad_norm).item())
        if not math.isfinite(grad_norm):
            raise AssertionError(f"Non-finite gradient norm at step {opt_step + 1}: {grad_norm}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1

        peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)

        agg: dict[str, float] = {}
        for k in accum_metrics[0]:
            if k in ("pg_loss", "kl", "clip_frac"):
                vals = [float(m[k]) for m in accum_metrics if m[k] is not None]
                agg[k] = round(float(np.mean(vals)), 6) if vals else 0.0
            else:
                agg[k] = round(float(np.mean([float(m[k]) for m in accum_metrics])), 6)

        step_entry: dict[str, Any] = {
            "step": opt_step,
            "epoch": cur_epoch,
            "last_pair_id": last_pair.pair_id,
            "last_law_id": last_pair.law_id,
            **agg,
            "active_branches": active_branches_in_window,
            "active_rollouts": active_rollouts_in_window,
            "pairs_tried": pairs_tried_in_window,
            "grad_norm": round(grad_norm, 6),
            "lr": round(cur_lr, 10),
            "peak_allocated_gib": round(peak_alloc_gib, 3),
            "peak_reserved_gib": round(peak_res_gib, 3),
            **{k: round(v, 6) for k, v in replay_info.items()},
        }
        step_logs.append(step_entry)
        if opt_step % max(args.log_every, 1) == 0:
            print(f"GRPO_STEP {opt_step}: {json.dumps(step_entry)}", flush=True)

        if args.save_every > 0 and opt_step % args.save_every == 0:
            ckpt_dir = out_dir / f"checkpoint_step_{opt_step:04d}"
            peft_model.set_adapter("default")
            peft_model.save_pretrained(str(ckpt_dir), selected_adapters=["default"])

        active_branches_in_window = 0
        active_rollouts_in_window = 0
        pairs_tried_in_window = 0
        accum_metrics = []
        torch.cuda.empty_cache()

    for epoch in range(args.epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)

        for idx in order:
            if args.max_steps > 0 and opt_step >= args.max_steps:
                break
            pair = pairs[idx]
            last_probe_pair = pair
            last_step_epoch = epoch
            pair_cursor += 1
            pairs_tried_in_window += 1

            # Hard runtime assertion inside training loop as second line of defense.
            validate_abc_member_record(asdict(pair.member_a), require_image_exists=True)
            validate_abc_member_record(asdict(pair.member_b), require_image_exists=True)

            img_a = Image.open(pair.member_a.image_path).convert("RGB")
            img_b = Image.open(pair.member_b.image_path).convert("RGB")

            # Phase A: Sample G rollouts for both opposing members `(a, b)` with KV cache enabled.
            _configure_mode(peft_model, for_rollout=True)
            peft_model.set_adapter("default")
            samples_a = _sample_rollouts_for_member(
                peft_model=peft_model,
                processor=processor,
                member=pair.member_a,
                image=img_a,
                group_size=args.group_size,
                rollout_batch_size=args.rollout_batch_size,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                system_prompt=sys_prompt,
                stop_token_ids=stop_token_ids,
            )
            samples_b = _sample_rollouts_for_member(
                peft_model=peft_model,
                processor=processor,
                member=pair.member_b,
                image=img_b,
                group_size=args.group_size,
                rollout_batch_size=args.rollout_batch_size,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                system_prompt=sys_prompt,
                stop_token_ids=stop_token_ids,
            )
            last_probe_comp = samples_a[0].comp_ids

            # Phase B: Rao-Blackwellized per-branch verifiable rewards & separate float64 advantages (E1).
            evals_a = [
                score_branch(sa.text, pair.member_a.answer, sa.new_tokens, sa.hit_max_tokens, cfg=reward_cfg)
                for sa in samples_a
            ]
            evals_b = [
                score_branch(sb.text, pair.member_b.answer, sb.new_tokens, sb.hit_max_tokens, cfg=reward_cfg)
                for sb in samples_b
            ]
            rb = score_rao_blackwell_pair_groups(
                evals_a, evals_b, cfg=reward_cfg, eps=1e-6, zero_std_tol=1e-8
            )

            all_evals = evals_a + evals_b
            n_all = float(len(all_evals))
            pair_acc = rb.expected_pair_acc
            indiv_acc = sum(int(ev.correct) for ev in all_evals) / n_all
            cutoff_rate = sum(int(ev.hit_max_tokens) for ev in all_evals) / n_all
            exact_fmt_rate = sum(int(ev.exact_answer_line) for ev in all_evals) / n_all
            mean_tok = sum(ev.new_tokens for ev in all_evals) / n_all

            active_a = not (rb.skip_a and args.skip_zero_std)
            active_b = not (rb.skip_b and args.skip_zero_std)
            both_skipped = (not active_a) and (not active_b)
            branch_skip_rate = 0.5 * (float(not active_a) + float(not active_b))

            # Phase C: Snapshot old_logp & ref_logp under no_grad ONLY for active branches, then backward.
            pg_losses: list[float] = []
            kls: list[float] = []
            clip_fracs: list[float] = []

            active_specs: list[tuple[MemberRecord, Image.Image, list[RolloutSample], np.ndarray]] = []
            if active_a:
                active_specs.append((pair.member_a, img_a, samples_a, rb.adv_a))
            if active_b:
                active_specs.append((pair.member_b, img_b, samples_b, rb.adv_b))

            if active_specs:
                encoded_branches: list[tuple[dict[str, torch.Tensor], list[RolloutSample], np.ndarray]] = []
                for mem, im_obj, br_samples, br_adv in active_specs:
                    p_inp = _encode_single_prompt(processor, mem.prompt, im_obj, sys_prompt, device="cuda")
                    _snapshot_old_and_ref_logprobs(peft_model, p_inp, br_samples, effective_ref_mode)
                    encoded_branches.append((p_inp, br_samples, br_adv))

                _configure_mode(peft_model, for_rollout=False)
                peft_model.set_adapter("default", inference_mode=False)

                if args.ppo_epochs > 1:
                    inner_lr = compute_grpo_lr(
                        step_idx=opt_step,
                        total_steps=planned_steps,
                        base_lr=args.lr,
                        warmup_ratio=args.warmup_ratio,
                        min_lr_ratio=args.min_lr_ratio,
                    )
                    for pg in optimizer.param_groups:
                        pg["lr"] = inner_lr

                for ppo_ep in range(args.ppo_epochs):
                    is_inner_step = args.ppo_epochs > 1 and ppo_ep < args.ppo_epochs - 1
                    for p_inp, br_samples, br_adv in encoded_branches:
                        n_br = float(len(br_samples))
                        br_denom = (n_br * float(len(encoded_branches))) if is_inner_step else n_br
                        for g_idx, sample in enumerate(br_samples):
                            assert sample.old_logp is not None and sample.ref_logp is not None
                            cur_lp = _forward_completion_logprobs(peft_model, p_inp, sample.comp_ids)
                            loss_i, st_i = compute_grpo_token_loss(
                                cur_logp=cur_lp,
                                old_logp=sample.old_logp.to(cur_lp.device),
                                ref_logp=sample.ref_logp.to(cur_lp.device),
                                advantage=float(br_adv[g_idx]),
                                clip_eps=args.clip_eps,
                                kl_beta=args.kl_beta,
                                loss_norm=args.loss_norm,
                                max_new_tokens=args.max_new_tokens,
                            )
                            (loss_i / br_denom).backward()
                            pg_losses.append(st_i["pg_loss"])
                            kls.append(st_i["kl"])
                            clip_fracs.append(st_i["clip_frac"])
                            del cur_lp, loss_i
                    if is_inner_step:
                        inner_gn = float(torch.nn.utils.clip_grad_norm_(trainable_list, args.max_grad_norm).item())
                        if not math.isfinite(inner_gn):
                            raise AssertionError(f"Non-finite inner PPO grad_norm at ppo_ep={ppo_ep}: {inner_gn}")
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                active_branches_in_window += len(encoded_branches)
                active_rollouts_in_window += sum(len(br_s) for _, br_s, _ in encoded_branches)
                del encoded_branches
                torch.cuda.empty_cache()

            accum_metrics.append(
                {
                    "mean_pair_reward": rb.mean_pair_reward,
                    "std_pair_reward": 0.5 * (rb.std_reward_a + rb.std_reward_b),
                    "pair_acc": pair_acc,
                    "individual_acc": indiv_acc,
                    "cutoff_rate": cutoff_rate,
                    "exact_format_rate": exact_fmt_rate,
                    "mean_completion_tokens": mean_tok,
                    "pg_loss": float(np.mean(pg_losses)) if pg_losses else None,
                    "kl": float(np.mean(kls)) if kls else None,
                    "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else None,
                    "zero_std_skip": float(both_skipped),
                    "branch_skip_rate": branch_skip_rate,
                }
            )

            window_ready = (
                active_branches_in_window >= target_active_branches
                or pairs_tried_in_window >= max_attempts
                or (args.ppo_epochs > 1 and active_branches_in_window > 0)
            )
            if window_ready:
                _flush_step_window(epoch, pair)

        if args.max_steps > 0 and opt_step >= args.max_steps:
            break

    # Flush any trailing partial window with active gradients at the end of epochs.
    if active_branches_in_window > 0 and (args.max_steps == 0 or opt_step < args.max_steps):
        _flush_step_window(last_step_epoch, last_probe_pair)
    elif pairs_tried_in_window > 0:
        optimizer.zero_grad(set_to_none=True)
        zero_active_windows_skipped += 1

    # Verify all sampled frozen base tensors remained bit-identical throughout GRPO (F26).
    n_base_verified = _assert_frozen_base_unchanged(peft_model, base_snapshots)

    # Save ONLY the trainable `"default"` adapter at out_dir root so stage2_eval.py loads cleanly.
    peft_model.set_adapter("default")
    peft_model.save_pretrained(str(out_dir), selected_adapters=["default"])

    # F26: Verify saved checkpoint weight + forward-logit equivalence on a live probe.
    probe_fn = None
    if args.verify_reload and last_probe_comp is not None:
        probe_img = Image.open(last_probe_pair.member_a.image_path).convert("RGB")
        probe_inputs = _encode_single_prompt(
            processor, last_probe_pair.member_a.prompt, probe_img, sys_prompt, device="cuda"
        )
        probe_comp = last_probe_comp

        def _live_probe(m: PeftModel) -> torch.Tensor:
            return _forward_completion_logprobs(m, probe_inputs, probe_comp)

        probe_fn = _live_probe

    reload_check = verify_saved_checkpoint_equivalence(peft_model, out_dir, probe_fn=probe_fn)
    if args.verify_reload and last_probe_comp is not None:
        del probe_inputs
        torch.cuda.empty_cache()

    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
    wall_s = time.perf_counter() - t_start

    def _mean_key(key: str, last_n: int | None = None) -> float | None:
        if not step_logs:
            return None
        sl = step_logs[-last_n:] if last_n else step_logs
        vals = [float(x[key]) for x in sl if key in x and x[key] is not None]
        return round(float(np.mean(vals)), 6) if vals else None

    summary: dict[str, Any] = {
        "stage": "stage2b_grpo",
        "status": "PASS",
        "seed": args.seed,
        "quark_snapshot": snap_info,
        "stop_token_ids": stop_token_ids,
        "stage2a_adapter": str(stage2a_path) if stage2a_path else None,
        "ref_mode": effective_ref_mode,
        "out_dir": str(out_dir),
        "pairs_jsonl": str(pairs_path),
        "dataset_manifest": dataset_manifest_info,
        "n_train_pairs_loaded": len(pairs),
        "replay_jsonl": str(args.replay_jsonl) if args.replay_jsonl else None,
        "n_replay_records_loaded": len(replay_records),
        "train_laws_verified": sorted({p.member_a.law_id for p in pairs} | {p.member_b.law_id for p in pairs}),
        "heldout_laws_touched": False,
        "eval_wordings_touched": False,
        "frozen_base_unchanged": True,
        "frozen_base_tensors_verified": n_base_verified,
        "checkpoint_reload_check": reload_check,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
        "trainable_groups": trainable_groups,
        "frozen_lm": not has_trainable_lm_params,
        "config": {
            "seed": args.seed,
            "prompt_style": prompt_style_resolved,
            "system_prompt": sys_prompt,
            "advantage_mode": "rao_blackwell_per_branch",
            "kl_delta_clamp": 5.0,
            "group_size": args.group_size,
            "rollout_batch_size": args.rollout_batch_size,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens,
            "concise_max_tokens": args.concise_max_tokens,
            "concise_bonus": args.concise_bonus,
            "kl_beta": args.kl_beta,
            "clip_eps": args.clip_eps,
            "loss_norm": args.loss_norm,
            "ppo_epochs": args.ppo_epochs,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "min_lr_ratio": args.min_lr_ratio,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
            "grad_accum_pairs": args.grad_accum_pairs,
            "max_attempts_per_step": max_attempts,
            "max_steps": args.max_steps,
            "epochs": args.epochs,
            "replay_weight": args.replay_weight,
            "replay_nll_weight": args.replay_nll_weight,
            "replay_every": args.replay_every,
            "skip_zero_std": args.skip_zero_std,
        },
        "optimizer_steps_completed": opt_step,
        "pairs_processed": pair_cursor,
        "zero_active_windows_skipped": zero_active_windows_skipped,
        "wall_time_s": round(wall_s, 2),
        "vram_gib": {
            "allocated_peak": round(peak_alloc_gib, 3),
            "reserved_peak": round(peak_res_gib, 3),
        },
        "metrics_overall": {
            "mean_pair_reward": _mean_key("mean_pair_reward"),
            "mean_pair_acc": _mean_key("pair_acc"),
            "mean_individual_acc": _mean_key("individual_acc"),
            "mean_cutoff_rate": _mean_key("cutoff_rate"),
            "mean_kl": _mean_key("kl"),
            "mean_grad_norm": _mean_key("grad_norm"),
            "zero_std_skip_rate": _mean_key("zero_std_skip"),
            "branch_skip_rate": _mean_key("branch_skip_rate"),
        },
        "metrics_final_window": {
            "window_steps": min(10, len(step_logs)),
            "mean_pair_reward": _mean_key("mean_pair_reward", last_n=10),
            "mean_pair_acc": _mean_key("pair_acc", last_n=10),
            "mean_individual_acc": _mean_key("individual_acc", last_n=10),
            "mean_cutoff_rate": _mean_key("cutoff_rate", last_n=10),
            "mean_kl": _mean_key("kl", last_n=10),
        },
        "steps": step_logs,
    }

    metrics_path = out_dir / "grpo_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        "GRPO_TRAIN_DONE:",
        json.dumps(
            {
                "out_dir": str(out_dir),
                "steps": opt_step,
                "vram_gib": summary["vram_gib"],
                "reload_verified": reload_check["verified"],
                "metrics_final_window": summary["metrics_final_window"],
            }
        ),
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Pure CPU unit self-checks (run with `--self-test`, zero CUDA usage)
# ---------------------------------------------------------------------------
def run_cpu_self_tests() -> dict[str, Any]:
    """Comprehensive CPU unit tests for reward math, F12 parsing, F16 multi-EOS slicing,
    float64 GRPO advantages, KL/PPO gradients, chunked logprobs, anti-leakage guards,
    pair loader formats, and F26 dual-adapter save/reload equivalence.
    """
    checks_passed: list[str] = []
    cfg = RewardConfig()

    # 1. F12 strict answer parsing & counterfactual-pair reward math
    assert parse_strict_xy_answer("Comparing profiles.\nANSWER: Y") == "Y"
    assert parse_strict_xy_answer("<think>check X vs Y -> ANSWER: X</think>\nFinal:\nANSWER: Y") == "Y"
    assert parse_strict_xy_answer("<think>still thinking... ANSWER: Y") is None  # unclosed think
    assert parse_strict_xy_answer("ANSWER: X\nWait no, ANSWER: Y") is None  # contradictory
    assert parse_strict_xy_answer("ANSWER: X is wrong") is None  # non-terminal sentence

    # Case 1a: Both correct, concise, exact ANSWER: line -> 1.0 + 0.35 + 0.35 = 1.70
    r_both_concise = score_counterfactual_pair_rollout(
        "Density band is higher in Y.\nANSWER: Y", "Y", 14, False,
        "Density band is higher in X.\nANSWER: X", "X", 14, False, cfg,
    )
    assert math.isclose(r_both_concise.total_reward, 1.70, abs_tol=1e-12), r_both_concise
    assert r_both_concise.both_correct is True and r_both_concise.pair_bonus == 1.0

    # Case 1b: Both correct, verbose (>220 tok), no cutoff -> 1.0 + 0.25 + 0.25 = 1.50
    r_both_verbose = score_counterfactual_pair_rollout(
        "Long reasoning...\nANSWER: Y", "Y", 250, False,
        "Long reasoning...\nANSWER: X", "X", 245, False, cfg,
    )
    assert math.isclose(r_both_verbose.total_reward, 1.50, abs_tol=1e-12), r_both_verbose

    # Case 1b2: Physics-first 3-step prose (180 tokens <= default 220 concise threshold) earns concise bonus!
    r_phys_prose = score_counterfactual_pair_rollout(
        "Step 1: p_e = n_e * T_e.\nStep 2: Y has 2x n_e.\nANSWER: Y", "Y", 180, False,
        "Step 1: p_e = n_e * T_e.\nStep 2: X has 2x T_e.\nANSWER: X", "X", 175, False, cfg,
    )
    assert math.isclose(r_phys_prose.total_reward, 1.70, abs_tol=1e-12), r_phys_prose

    # Case 1c: Constant-X shortcut -> 0.0 + 0.10 + 0.35 = 0.45
    r_shortcut = score_counterfactual_pair_rollout(
        "ANSWER: X", "Y", 3, False,
        "ANSWER: X", "X", 3, False, cfg,
    )
    assert math.isclose(r_shortcut.total_reward, 0.45, abs_tol=1e-12), r_shortcut
    assert r_shortcut.both_correct is False and r_shortcut.pair_bonus == 0.0

    # Case 1d: Unclosed <think> or ambiguous answer penalized as unparsed (-0.25 each -> -0.50)
    r_f12 = score_counterfactual_pair_rollout(
        "<think>unfinished ANSWER: Y", "Y", 80, False,
        "ANSWER: X is wrong", "X", 10, False, cfg,
    )
    assert r_f12.branch_a.unparsed and r_f12.branch_b.unparsed
    assert math.isclose(r_f12.total_reward, -0.50, abs_tol=1e-12), r_f12

    # Case 1e: Cutoff truncation gets NO pair bonus & -0.25 penalty on cutoff branch
    r_trunc = score_counterfactual_pair_rollout(
        "Some text\nANSWER: Y", "Y", 192, True,
        "Concise.\nANSWER: X", "X", 12, False, cfg,
    )
    assert r_trunc.both_correct is False and r_trunc.pair_bonus == 0.0
    assert math.isclose(r_trunc.total_reward, 0.35, abs_tol=1e-12), r_trunc
    checks_passed.append("f12_strict_parsing_and_pair_reward_math")

    # 2. F16 multi-EOS stopping token slicing (handles [248046, 248044] cleanly)
    t_ids, s_ids, cap, hit = slice_generated_tokens([10, 20, 248044, 248044, 248044], [248046, 248044], 248044, 5)
    assert t_ids == [10, 20] and s_ids == [10, 20, 248044] and cap is False and hit == 248044
    t_ids2, s_ids2, cap2, hit2 = slice_generated_tokens([10, 20, 248046, 248044], [248046, 248044], 248044, 4)
    assert t_ids2 == [10, 20] and s_ids2 == [10, 20, 248046] and cap2 is False and hit2 == 248046
    t_ids3, s_ids3, cap3, hit3 = slice_generated_tokens([10, 20, 30, 40], [248046, 248044], 248044, 4)
    assert t_ids3 == [10, 20, 30, 40] and s_ids3 == [10, 20, 30, 40] and cap3 is True and hit3 is None
    checks_passed.append("f16_multi_eos_slicing")

    # 3. Exact float64 group advantage centering & std normalization
    rewards = [1.70, 0.45, 0.10, -0.50]
    adv, mean_r, std_r, zskip = compute_group_advantages_f64(rewards, eps=1e-6)
    assert adv.dtype == np.float64 and not zskip
    assert abs(float(np.mean(adv, dtype=np.float64))) < 1e-14
    expected_mean = sum(rewards) / 4.0
    expected_std = math.sqrt(sum((x - expected_mean) ** 2 for x in rewards) / 4.0)
    assert math.isclose(mean_r, expected_mean, rel_tol=1e-14)
    assert math.isclose(std_r, expected_std, rel_tol=1e-14)
    expected_adv = np.array([(x - expected_mean) / (expected_std + 1e-6) for x in rewards], dtype=np.float64)
    assert np.allclose(adv, expected_adv, rtol=1e-14, atol=1e-14)

    adv0, m0, s0, z0 = compute_group_advantages_f64([1.70, 1.70, 1.70, 1.70], eps=1e-6)
    assert z0 is True and s0 == 0.0 and np.all(adv0 == 0.0) and adv0.dtype == np.float64
    adv_tiny, _, _, z_tiny = compute_group_advantages_f64([1.0, 1.0 + 1e-10, 1.0, 1.0], eps=1e-6, zero_std_tol=1e-8)
    assert z_tiny is True and np.all(adv_tiny == 0.0)
    checks_passed.append("float64_group_advantages")

    # 3b. E1 Rao-Blackwellized per-branch counterfactual-pair reward: sign-flip immunity + partial-branch training
    # Scenario that caused literal sign-flip under arbitrary zip(a_i, b_i):
    #   a_0 is CORRECT (+0.35), a_1 is WRONG (+0.10)
    #   b_0 is CUTOFF/UNPARSED (-0.25), b_1 is CORRECT (+0.35)
    # Under old zip: (a_0, b_0) got +0.10 < (a_1, b_1) +0.45 -> CORRECT a_0 got NEGATIVE advantage!
    # Under Rao-Blackwell E1: p_a=0.5, p_b=0.5 -> R(a_0)=0.35+0.50=0.85 > R(a_1)=0.10 -> adv_a[0] > 0!
    ev_a0 = score_branch("Reasoning.\nANSWER: Y", "Y", 15, False, cfg)
    ev_a1 = score_branch("Wrong.\nANSWER: X", "Y", 15, False, cfg)
    ev_b0 = score_branch("Truncated...", "X", 320, True, cfg)
    ev_b1 = score_branch("Reasoning.\nANSWER: X", "X", 15, False, cfg)
    rb_flip = score_rao_blackwell_pair_groups([ev_a0, ev_a1], [ev_b0, ev_b1], cfg=cfg)
    assert rb_flip.rewards_a.dtype == np.float64 and rb_flip.adv_a.dtype == np.float64
    assert math.isclose(rb_flip.p_a, 0.5, abs_tol=1e-12) and math.isclose(rb_flip.p_b, 0.5, abs_tol=1e-12)
    assert math.isclose(rb_flip.expected_pair_acc, 0.25, abs_tol=1e-12)
    assert math.isclose(rb_flip.rewards_a[0], 0.85, abs_tol=1e-12)
    assert math.isclose(rb_flip.rewards_a[1], 0.10, abs_tol=1e-12)
    assert rb_flip.adv_a[0] > 0.0 and rb_flip.adv_a[1] < 0.0, f"Sign flip on branch A: {rb_flip.adv_a}"
    assert rb_flip.adv_b[0] < 0.0 and rb_flip.adv_b[1] > 0.0, f"Sign flip on branch B: {rb_flip.adv_b}"
    assert rb_flip.skip_a is False and rb_flip.skip_b is False

    # Order-invariance: shuffling branch B must leave branch A rewards & advantages bit-identical!
    rb_perm = score_rao_blackwell_pair_groups([ev_a0, ev_a1], [ev_b1, ev_b0], cfg=cfg)
    assert np.allclose(rb_flip.rewards_a, rb_perm.rewards_a, atol=1e-15, rtol=0.0)
    assert np.allclose(rb_flip.adv_a, rb_perm.adv_a, atol=1e-15, rtol=0.0)

    # Single-branch active: branch B 100% saturated (std=0 -> skip_b=True), branch A still trains with p_b=1.0!
    rb_one = score_rao_blackwell_pair_groups([ev_a0, ev_a1], [ev_b1, ev_b1], cfg=cfg)
    assert rb_one.skip_b is True and np.all(rb_one.adv_b == 0.0)
    assert rb_one.skip_a is False and math.isclose(rb_one.rewards_a[0], 1.35, abs_tol=1e-12)
    assert rb_one.adv_a[0] > 0.0 and rb_one.adv_a[1] < 0.0
    checks_passed.append("e1_rao_blackwell_per_branch_rewards")

    # 4. Clipped PPO/GRPO surrogate loss & k3 KL non-negativity + E4 [-5, 5] clamp + gradient direction
    old_lp = torch.tensor([-1.2, -0.8, -1.5, -0.4], dtype=torch.float32)
    ref_lp = torch.tensor([-1.1, -0.9, -1.4, -0.5], dtype=torch.float32)
    assert torch.allclose(compute_kl_k3(ref_lp, ref_lp), torch.zeros_like(ref_lp), atol=1e-7)
    for shift in (-5.0, -0.5, 0.5, 5.0):
        assert torch.all(compute_kl_k3(ref_lp + shift, ref_lp) > 0.0)
    # E4: Extreme log-ratio delta (+50) must clamp to +5.0 -> exp(5)-5-1 ~= 142.413, preventing grad spikes
    kl_extreme = compute_kl_k3(ref_lp - 50.0, ref_lp)
    expected_kl_cap = math.exp(5.0) - 5.0 - 1.0
    assert torch.allclose(kl_extreme, torch.full_like(kl_extreme, expected_kl_cap), rtol=1e-5, atol=1e-4)

    # E4: Warmup + cosine LR schedule + active-branch gradient rescaling + default replay_nll_weight == 0.0
    lrs = [compute_grpo_lr(s, 60, base_lr=5e-6, warmup_ratio=0.10, min_lr_ratio=0.10) for s in range(60)]
    assert math.isclose(lrs[0], 5e-6 / 6.0, rel_tol=1e-12)
    assert math.isclose(lrs[5], 5e-6, rel_tol=1e-12)
    assert math.isclose(lrs[-1], 5e-7, rel_tol=1e-12)
    assert all(lrs[i] < lrs[i + 1] for i in range(5)), "Warmup must strictly increase"
    assert all(lrs[i] >= lrs[i + 1] for i in range(5, 59)), "Cosine decay must monotonically decrease"
    p_scale = nn.Parameter(torch.ones(4))
    p_scale.grad = torch.tensor([3.0, 6.0, 9.0, 12.0])
    _rescale_gradients([p_scale], 1.0 / 3.0)
    assert torch.allclose(p_scale.grad, torch.tensor([1.0, 2.0, 3.0, 4.0]))
    default_args = build_arg_parser().parse_args([])
    assert default_args.replay_nll_weight == 0.0, f"Expected default replay_nll_weight=0.0, got {default_args.replay_nll_weight}"
    checks_passed.append("e4_kl_clamp_warmup_cosine_lr_and_grad_scaling")

    cur_pos = old_lp.clone().requires_grad_(True)
    loss_pos, st_pos = compute_grpo_token_loss(cur_pos, old_lp, old_lp, advantage=+1.5, clip_eps=0.2, kl_beta=0.04)
    loss_pos.backward()
    assert cur_pos.grad is not None and torch.all(cur_pos.grad < 0.0)
    assert math.isclose(st_pos["kl"], 0.0, abs_tol=1e-6)

    cur_hi = (old_lp + 0.5).detach().clone().requires_grad_(True)
    loss_hi, st_hi = compute_grpo_token_loss(cur_hi, old_lp, cur_hi.detach(), advantage=+1.5, clip_eps=0.2, kl_beta=0.0)
    loss_hi.backward()
    assert cur_hi.grad is not None and torch.allclose(cur_hi.grad, torch.zeros_like(cur_hi.grad), atol=1e-7)
    assert math.isclose(st_hi["clip_frac"], 1.0, abs_tol=1e-6)

    cur_lo = (old_lp - 0.5).detach().clone().requires_grad_(True)
    loss_lo, _ = compute_grpo_token_loss(cur_lo, old_lp, cur_lo.detach(), advantage=-1.5, clip_eps=0.2, kl_beta=0.0)
    loss_lo.backward()
    assert cur_lo.grad is not None and torch.allclose(cur_lo.grad, torch.zeros_like(cur_lo.grad), atol=1e-7)
    checks_passed.append("grpo_surrogate_and_kl_gradients")

    # 5. Chunked float32 token logprob exact parity with full log_softmax
    torch.manual_seed(7)
    logits = torch.randn(75, 128, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 128, (75,), dtype=torch.long)
    lp_chunked = chunked_token_logprobs(logits, targets, chunk_size=16)
    lp_ref = F.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lp_chunked, lp_ref, atol=1e-5, rtol=1e-5)
    g1 = torch.autograd.grad(lp_chunked.sum(), logits, retain_graph=True)[0]
    g2 = torch.autograd.grad(lp_ref.sum(), logits)[0]
    assert torch.allclose(g1, g2, atol=1e-4, rtol=1e-4)
    checks_passed.append("chunked_logprob_parity")

    # 6. Anti-leakage hard runtime assertions
    from hcpa.wordings import render_prompt  # noqa: PLC0415

    valid_rec = {
        "member_id": "tr_B_000_a",
        "pair_id": "tr_B_000",
        "law_id": "B_electron_pressure",
        "wording_family": "train_lab_direct",
        "split": "train",
        "prompt": render_prompt("B_electron_pressure", "train_lab_direct", split="train"),
        "image_path": "/tmp/fake_abc.png",
        "answer": "Y",
    }
    validate_abc_member_record(valid_rec, require_image_exists=False)
    for hl in HELDOUT_LAWS:
        try:
            validate_abc_member_record({**valid_rec, "law_id": hl}, require_image_exists=False)
            raise RuntimeError(f"Failed to block held-out law {hl}")
        except AssertionError:
            pass
    for ef in EVAL_WORDING_FAMILIES:
        try:
            validate_abc_member_record({**valid_rec, "wording_family": ef}, require_image_exists=False)
            raise RuntimeError(f"Failed to block eval wording {ef}")
        except AssertionError:
            pass
    try:
        validate_abc_member_record({**valid_rec, "image_path": "/tmp/hcpa/held_back/sealed/x.png"})
        raise RuntimeError("Failed to block sealed path")
    except AssertionError:
        pass
    ret0 = build_general_retention_suite()[0]
    try:
        validate_text_replay_record({"item_id": "bad", "prompt": ret0.prompt, "worked_trace": "ANSWER: 391"})
        raise RuntimeError("Failed to block GENERAL_RETENTION_SUITE overlap")
    except AssertionError:
        pass
    try:
        validate_text_replay_record(
            {"item_id": "bad2", "prompt": "Compute Greenwald fraction.", "worked_trace": "ANSWER: X"}
        )
        raise RuntimeError("Failed to block held-out law keyword in replay")
    except AssertionError:
        pass
    validate_text_replay_record(
        {"item_id": "ok", "prompt": "Compute 19 * 21.", "worked_trace": "19 * 21 = 399.\nANSWER: 399"}
    )
    checks_passed.append("anti_leakage_assertions")

    # 7. Pair loader (paired + flat) AND F26 dual-adapter PEFT save/reload equivalence
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        img_p = td / "images" / "dummy.png"
        img_p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (16, 16), (14, 16, 22)).save(img_p)

        rec_a = {**valid_rec, "member_id": "p0_a", "pair_id": "p0", "image_path": str(img_p), "answer": "Y"}
        rec_b = {**valid_rec, "member_id": "p0_b", "pair_id": "p0", "image_path": str(img_p), "answer": "X"}

        flat_file = td / "flat.jsonl"
        flat_file.write_text(json.dumps(rec_a) + "\n" + json.dumps(rec_b) + "\n", encoding="utf-8")
        flat_pairs = load_abc_pairs(flat_file, require_image_exists=True)
        assert len(flat_pairs) == 1 and flat_pairs[0].member_a.answer == "Y" and flat_pairs[0].member_b.answer == "X"

        paired_file = td / "paired.jsonl"
        paired_file.write_text(
            json.dumps({"pair_id": "p0", "law_id": "B_electron_pressure", "member_a": rec_a, "member_b": rec_b}) + "\n",
            encoding="utf-8",
        )
        paired_pairs = load_abc_pairs(paired_file, require_image_exists=True)
        assert len(paired_pairs) == 1 and paired_pairs[0].pair_id == "p0"

        class _ToyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj1 = nn.Linear(8, 8)
                self.proj2 = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj2(F.silu(self.proj1(x)))

        base0 = _ToyNet()
        base_sd = copy.deepcopy(base0.state_dict())
        m0 = get_peft_model(base0, LoraConfig(r=2, lora_alpha=4, target_modules=["proj1", "proj2"], bias="none"))
        with torch.no_grad():
            for n, p in m0.named_parameters():
                if "lora_B" in n:
                    p.fill_(0.25)
        s2a_dir = td / "s2a_adapter"
        m0.save_pretrained(str(s2a_dir))

        base1 = _ToyNet()
        base1.load_state_dict(base_sd)
        pm, eff_mode = load_grpo_peft_model(base1, stage2a_adapter=s2a_dir, ref_mode="stage2a")
        assert eff_mode == "stage2a"
        snaps = _snapshot_frozen_base_tensors(pm, max_tensors=4)
        assert len(snaps) == 2

        x_in = torch.randn(2, 8)
        y_init_def = pm(x_in)
        with torch.no_grad():
            pm.set_adapter("ref", inference_mode=True)
            assert all(not p.requires_grad for n, p in pm.named_parameters() if ".ref." in n), "ref became trainable!"
            y_init_ref = pm(x_in)
            pm.set_adapter("default", inference_mode=False)
            with pm.disable_adapter():
                y_base = pm(x_in)
        assert torch.allclose(y_init_def, y_init_ref, atol=1e-6)
        assert not torch.allclose(y_init_def, y_base, atol=1e-4)

        opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-1, foreach=False)
        opt.zero_grad()
        pm(x_in).pow(2).mean().backward()
        opt.step()

        assert _assert_frozen_base_unchanged(pm, snaps) == 2
        with torch.no_grad():
            pm.set_adapter("ref")
            y_after_ref = pm(x_in)
            pm.set_adapter("default")
            y_after_def = pm(x_in)
        assert torch.allclose(y_after_ref, y_init_ref, atol=1e-7), "Frozen ref adapter mutated!"
        assert not torch.allclose(y_after_def, y_init_def, atol=1e-5), "Default adapter failed to update!"

        saved_dir = td / "grpo_saved"
        pm.save_pretrained(str(saved_dir), selected_adapters=["default"])
        rc = verify_saved_checkpoint_equivalence(pm, saved_dir, probe_fn=lambda mod: mod(x_in))
        assert rc["verified"] is True and rc["max_weight_diff"] == 0.0 and rc["max_forward_diff"] == 0.0

        # Also verify standalone cold reload on fresh base
        base2 = _ToyNet()
        base2.load_state_dict(base_sd)
        reloaded = PeftModel.from_pretrained(base2, str(saved_dir), is_trainable=False)
        assert torch.allclose(reloaded(x_in), y_after_def, atol=1e-6)

        # 8. Wave-3 prompt-style preset resolution + realistic vision_proj_only (100% frozen LM)
        #    AND vis_early4 (vision+proj+L0..3, NO MLP) Stage-2A LoRA checkpoint GRPO loading & training!
        sp_c, st_c = resolve_system_prompt(None, "concise")
        sp_p, st_p = resolve_system_prompt(None, "physics_first")
        sp_n, st_n = resolve_system_prompt("", "physics_first")
        sp_u, st_u = resolve_system_prompt("Custom sys.", "physics_first")
        assert sp_c == CONCISE_SYSTEM_PROMPT and st_c == "concise"
        assert sp_p == PHYSICS_FIRST_SYSTEM_PROMPT and st_p == "physics_first"
        assert sp_n is None and st_n == "none"
        assert sp_u == "Custom sys." and st_u == "custom"

        class _ToyPatchEmbed(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_dim = 8
                self.proj = nn.Conv3d(1, 8, kernel_size=(1, 2, 2), stride=(1, 2, 2))

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                w = self.proj.weight.reshape(self.embed_dim, -1)
                return F.linear(hidden_states.reshape(-1, w.shape[1]).to(w.dtype), w, self.proj.bias)

        class _ToyVisBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.qkv = nn.Linear(8, 8)
                self.proj = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.proj(F.gelu(self.qkv(x)))

        class _ToyMerger(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear_fc1 = nn.Linear(8, 8)
                self.linear_fc2 = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.linear_fc2(F.gelu(self.linear_fc1(x)))

        class _ToyVisual(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.patch_embed = _ToyPatchEmbed()
                self.blocks = nn.ModuleList([_ToyVisBlock(), _ToyVisBlock()])
                self.merger = _ToyMerger()

            def forward(self, pv: torch.Tensor) -> torch.Tensor:
                h = self.patch_embed(pv)
                for blk in self.blocks:
                    h = blk(h)
                return self.merger(h)

        class _ToyLMLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = nn.ModuleDict({"q_proj": nn.Linear(8, 8), "o_proj": nn.Linear(8, 8)})
                self.mlp = nn.ModuleDict({"gate_proj": nn.Linear(8, 8), "down_proj": nn.Linear(8, 8)})

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                a = self.self_attn["o_proj"](self.self_attn["q_proj"](x))
                m = self.mlp["down_proj"](F.silu(self.mlp["gate_proj"](x + a)))
                return x + a + m

        class _ToyQuarkInner(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.visual = _ToyVisual()
                self.language_model = nn.Module()
                self.language_model.layers = nn.ModuleList([_ToyLMLayer() for _ in range(5)])

            def forward(self, pv: torch.Tensor) -> torch.Tensor:
                h = self.visual(pv)
                for layer in self.language_model.layers:
                    h = layer(h)
                return h

        class _ToyQuarkVLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = _ToyQuarkInner()
                self.lm_head = nn.Linear(8, 6)

            def forward(self, pv: torch.Tensor) -> torch.Tensor:
                return self.lm_head(self.model(pv))

        from hcpa.train_lora import discover_joint_lora_targets as _discover_v3  # noqa: PLC0415

        pv_in = torch.randn(3, 4)
        for variant, early_set in (("vision_proj_only", set()), ("vis_early4", {0, 1, 2, 3})):
            vlm_src = _ToyQuarkVLM()
            vlm_sd = copy.deepcopy(vlm_src.state_dict())
            t_list, _ = _discover_v3(
                vlm_src,
                early_attn_layer_ids=early_set,
                target_vision_proj=True,
                target_mlp=False,
                target_vision_blocks=True,
            )
            s2a_m = get_peft_model(
                vlm_src, LoraConfig(r=2, lora_alpha=4, target_modules=t_list, bias="none")
            )
            with torch.no_grad():
                for n, p in s2a_m.named_parameters():
                    if "lora_B" in n:
                        p.fill_(0.15)
            ckpt_var = td / f"s2a_{variant}"
            s2a_m.save_pretrained(str(ckpt_var))

            vlm_grpo_base = _ToyQuarkVLM()
            vlm_grpo_base.load_state_dict(vlm_sd)
            apply_vision_linear_patch(vlm_grpo_base)
            pm_v, em_v = load_grpo_peft_model(vlm_grpo_base, stage2a_adapter=ckpt_var, ref_mode="stage2a")
            assert em_v == "stage2a"
            # Verify Conv3d -> F.linear vision patch stayed active!
            inner_v = pm_v.get_base_model().model
            assert inner_v.visual.patch_embed.forward.__name__ == "_linear_patch_forward"

            grp = summarize_trainable_groups(pm_v)
            assert grp["vision_blocks"] > 0 and grp["projector"] > 0
            assert grp["language_model_mlp"] == 0 and grp["ref_trainable"] == 0
            if variant == "vision_proj_only":
                assert grp["language_model_total"] == 0, f"LM not 100% frozen in vision_proj_only: {grp}"
            else:
                assert grp["language_model_attn"] > 0, f"Expected L0..3 attn trainable in vis_early4: {grp}"

            # Snapshot frozen LM/base params, verify ref frozen while active, run 1 GRPO-style backward+step
            base_snaps_v = _snapshot_frozen_base_tensors(pm_v, max_tensors=8)
            with torch.no_grad():
                pm_v.set_adapter("ref", inference_mode=True)
                assert all(not p.requires_grad for n, p in pm_v.named_parameters() if ".ref." in n)
                y_ref0 = pm_v(pv_in)
                pm_v.set_adapter("default", inference_mode=False)
                _verify_adapter_grad_flags(pm_v, has_ref_adapter=True)
                y_def0 = pm_v(pv_in)
            assert torch.allclose(y_def0, y_ref0, atol=1e-6)

            opt_v = torch.optim.AdamW([p for p in pm_v.parameters() if p.requires_grad], lr=5e-2, foreach=False)
            opt_v.zero_grad()
            logits_v = pm_v(pv_in)
            cur_lp_v = F.log_softmax(logits_v.float(), dim=-1)[:, 0]
            ref_lp_v = F.log_softmax(y_ref0.float(), dim=-1)[:, 0].detach()
            loss_v, _ = compute_grpo_token_loss(cur_lp_v, cur_lp_v.detach(), ref_lp_v, advantage=1.25, kl_beta=0.04)
            loss_v.backward()
            # Ensure non-zero gradients flow cleanly back into visual.blocks and visual.merger!
            vis_gn = sum(
                float(p.grad.detach().float().pow(2).sum().item())
                for n, p in pm_v.named_parameters()
                if p.requires_grad and "visual.blocks." in n and p.grad is not None
            )
            proj_gn = sum(
                float(p.grad.detach().float().pow(2).sum().item())
                for n, p in pm_v.named_parameters()
                if p.requires_grad and "visual.merger" in n and p.grad is not None
            )
            assert vis_gn > 0.0 and proj_gn > 0.0, f"Zero vision/proj grad on {variant}: vis={vis_gn}, proj={proj_gn}"
            opt_v.step()

            _assert_frozen_base_unchanged(pm_v, base_snaps_v)
            with torch.no_grad():
                pm_v.set_adapter("ref", inference_mode=True)
                assert torch.allclose(pm_v(pv_in), y_ref0, atol=1e-7), f"ref mutated on {variant}"
                pm_v.set_adapter("default", inference_mode=False)

            out_v = td / f"grpo_out_{variant}"
            pm_v.save_pretrained(str(out_v), selected_adapters=["default"])
            rc_v = verify_saved_checkpoint_equivalence(pm_v, out_v, probe_fn=lambda m: m(pv_in))
            assert rc_v["verified"] is True and rc_v["max_weight_diff"] == 0.0 and rc_v["max_forward_diff"] == 0.0

    checks_passed.append("f26_pair_loader_and_checkpoint_reload_equivalence")
    checks_passed.append("wave3_prompt_style_and_vis_proj_only_vis_early4_grpo")

    return {"status": "PASS", "checks_passed": checks_passed, "n_checks": len(checks_passed)}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage-2B Counterfactual-Pair GRPO / RLVR trainer strictly on {A, B, C} pairs."
    )
    p.add_argument("--stage2a-adapter", type=str, default="none", help="Path to Stage-2A LoRA dir (or 'none').")
    p.add_argument(
        "--pairs-jsonl",
        type=str,
        default="",
        help="Path to {A, B, C} opposing/contrastive pairs JSONL (default: <data-dir>/stage2_grpo_abc_pairs.jsonl).",
    )
    p.add_argument("--data-dir", type=str, default=str(DEFAULT_STAGE2_DATA_DIR), help="Dataset root directory.")
    p.add_argument("--replay-jsonl", type=str, default="", help="Optional disjoint text replay JSONL for KL anchoring.")
    p.add_argument(
        "--out-dir",
        type=str,
        default=str(DEFAULT_ARTIFACT_DIR / "checkpoints" / "stage2b_grpo_seed42"),
        help="Output directory for adapted checkpoint and grpo_metrics.json.",
    )
    p.add_argument("--quark-dir", type=str, default=str(DEFAULT_ENV_QUARK_DIR), help="Pristine Quark snapshot dir.")
    p.add_argument("--skip-snapshot-verify", action="store_true", help="Skip 4-shard SHA-256 verification.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--group-size", type=int, default=4, help="Rollouts G per opposing pair.")
    p.add_argument("--rollout-batch-size", type=int, default=4, help="Generation batch size per forward call.")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=320, help="Max rollout tokens (default: 320 for physics-first prose).")
    p.add_argument(
        "--concise-max-tokens",
        type=int,
        default=220,
        help="Token ceiling for concise-format bonus (default: 220 for 3-step physics prose).",
    )
    p.add_argument("--concise-bonus", type=float, default=0.10)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--ref-mode", choices=("stage2a", "base"), default="stage2a")
    p.add_argument("--loss-norm", choices=("sequence", "dr_grpo"), default="sequence")
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--warmup-ratio", type=float, default=0.10, help="Linear warmup fraction of total steps (default: 0.10).")
    p.add_argument("--min-lr-ratio", type=float, default=0.10, help="Cosine decay floor fraction of base LR (default: 0.10).")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--grad-accum-pairs", type=int, default=2, help="Target active pair equivalents (2*N active branches) per step.")
    p.add_argument(
        "--max-attempts-per-step",
        type=int,
        default=0,
        help="Cap on pairs sampled per step window before flushing/skipping (0 = auto max(4*grad_accum_pairs, 8)).",
    )
    p.add_argument("--max-steps", type=int, default=60)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--replay-weight", type=float, default=0.25)
    p.add_argument("--replay-nll-weight", type=float, default=0.0, help="Text replay NLL weight (default 0.0 under ref-mode stage2a).")
    p.add_argument("--replay-every", type=int, default=2)
    p.add_argument("--fresh-rank", type=int, default=4, help="LoRA rank only if --stage2a-adapter none.")
    p.add_argument("--fresh-alpha", type=int, default=8, help="LoRA alpha only if --stage2a-adapter none.")
    p.add_argument(
        "--prompt-style",
        choices=sorted(SYSTEM_PROMPT_PRESETS.keys()),
        default="concise",
        help="System prompt preset matching stage2_eval.py / train_lora.py ('concise' or 'physics_first').",
    )
    p.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Optional explicit system prompt override (omit to use --prompt-style; pass '' to disable).",
    )
    p.add_argument("--skip-zero-std", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--verify-reload", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--self-test", action="store_true", help="Run CPU unit self-checks without touching CUDA.")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        res = run_cpu_self_tests()
        print("TRAIN_GRPO_SELF_TEST:", json.dumps(res, indent=2))
        return
    train_grpo(args)


if __name__ == "__main__":
    main()
