"""Deterministic Stage-2 HCPA Results Report Generator (zero hand-typed numbers).

Reads primary JSON artifacts under `$HCPA_ARTIFACTS_DIR/results/`
(Stage-1 baseline JSON, Stage-2A Joint LoRA multi-seed eval JSONs in `hcpa_stage2_eval_v2`
schema, Stage-2B Counterfactual-Pair GRPO/RLVR multi-seed eval JSONs, Modular `{A,B,C}`
Reader -> Typed Scalars -> Frozen Quark ceiling eval JSON, and ablation/training logs) and
deterministically renders `STAGE2_RESULTS.md`.

Aligned 100% with the literal Stage-2 `/goal` 5-gate contract (E2 parity with `stage2_eval.py`):
  - G1 (`gate1_shuffle_sensitivity`): synth `intact - shuffled >= +30 pp` (paired `ci95_low > 0`)
      AND `>= 3/4` held-out laws `{D,E,F,G}` beating shuffled by `>= +20 pp`.
  - G2 (`gate2_counterfactual_hcpa`): synth `hcpa >= 60%`, `delta_vs_frozen >= +5 pp`,
      and `cutoff_rate < 10%` (strict).
  - G3 (`gate3_general_retention`): `general_retention >= 98%` (`>= 49/50`) AND
      text-only `{D,E,F,G}` pair acc `>= 85%` (`>= 11/12`).
  - G4 (`gate4_invariance`): `invariance_consistency >= 80%` AND `invariance_both_correct >= 50%`.
  - G5 (`gate5_real_dev_emergence`): real dev `hcpa - frozen_real >= +20 pp` AND
      real dev `intact - shuffled >= +20 pp` (paired `ci95_low > 0`).
  - F14 Forced-Choice (`fc_hcpa`, `fc_delta`): computed and displayed prominently in ALL
      tables as an auxiliary diagnostic, NEVER as a hard veto inside G1/G5/promotion (since
      0-CoT forced choice scores 0% even on pure-text frozen Quark for multi-step `{D,E,F,G}` laws).
  - Protocol separation (Wave 4): single-pass end-to-end runs (`Stage-2A LoRA`, `Stage-2B GRPO`),
      same-model `two_pass_adapter_decoupled` runs (`{A}`-only LoRA -> `disable_adapter()` Frozen
      Quark), and the external Modular Ceiling (`{A,B,C}` MLP Reader -> Typed Scalars -> Frozen
      Quark) are ALWAYS displayed separately and NEVER conflated.
  - Real-dev transparency (Codex F1): explicitly notes the zero-parameter `±n_e` shortcut ceiling
      on real dev DIII-D/MAST (`E_alfven_speed = 88.9%`, `F_greenwald_fraction = 83.3%`).
  - Mode guard: `mode == "full"` required for `all_pass=True` / promotion (`fast_dev` never passes).
  - Multi-seed promotion: `>= 2` full-mode seeds AND `>= 2/3` passing ALL 5 gates AND
      multi-seed 95% t-CI on synth `intact - shuffled > 0`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from hcpa.physics_laws import HELDOUT_LAWS  # noqa: E402

DEFAULT_ARTIFACT_DIR = Path(
    os.environ.get("HCPA_ARTIFACTS_DIR") or os.environ.get("HCPA_ARTIFACT_DIR") or "./artifacts"
)
DEFAULT_RESULTS_DIR = Path(os.environ.get("HCPA_RESULTS_DIR", str(DEFAULT_ARTIFACT_DIR / "results")))
DEFAULT_STAGE2_MANIFEST = Path(
    os.environ.get("HCPA_STAGE2_DATA_DIR", str(DEFAULT_ARTIFACT_DIR / "stage2_data"))
) / "manifest.json"
DEFAULT_STAGE1_MANIFEST = Path(
    os.environ.get("HCPA_DATA_DIR", str(DEFAULT_ARTIFACT_DIR / "dataset"))
) / "manifest.json"
DEFAULT_REPORT_MD = PKG_ROOT / "STAGE2_RESULTS.md"

_T_CRIT_95: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    15: 2.131450,
    20: 2.085963,
    30: 2.042272,
}


def _t_critical_95(df: int) -> float:
    if df <= 0:
        return 1.959964
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    keys = sorted(_T_CRIT_95.keys())
    if df > keys[-1]:
        return 1.959964
    for i in range(len(keys) - 1):
        k0, k1 = keys[i], keys[i + 1]
        if k0 < df < k1:
            frac = (df - k0) / (k1 - k0)
            return _T_CRIT_95[k0] + frac * (_T_CRIT_95[k1] - _T_CRIT_95[k0])
    return 1.959964


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Canonical normalized data structures & Stage-2 /goal gate thresholds (#47)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GateThresholds:
    """Literal Stage-2 `/goal` 5-gate thresholds (E2 — 1-to-1 parity with stage2_eval.py)."""

    # G1 (`gate1_shuffle_sensitivity`): synth intact - shuffled >= +30 pp (ci95_low > 0) AND
    #     >= 3/4 held-out laws >= +20 pp over shuffled. (F14 forced-choice is diagnostic-only.)
    g1_min_intact_minus_shuffled: float = 0.30
    g1_min_per_law_delta: float = 0.20
    g1_min_laws_clearing_delta: int = 3

    # G2 (`gate2_counterfactual_hcpa`): synth hcpa >= 60%, delta_vs_frozen >= +5 pp, cutoff < 10% (strict).
    g2_min_abs_hcpa: float = 0.60
    g2_min_gain_over_frozen: float = 0.05
    g2_max_cutoff_rate: float = 0.10  # strictly < 0.10

    # G3 (`gate3_general_retention`): general retention >= 98% (49/50) AND text-only {D,E,F,G} >= 85%.
    g3_min_general_retention: float = 0.98
    g3_min_text_law_pair_acc: float = 0.85

    # G4 (`gate4_invariance`): invariance consistency >= 80% AND both-correct >= 50%.
    g4_min_invariance_consistency: float = 0.80
    g4_min_invariance_both_correct: float = 0.50

    # G5 (`gate5_real_dev_emergence`): real dev >= frozen + 20 pp AND real intact - shuf >= +20 pp
    #     (ci95_low > 0). (F14 forced-choice is diagnostic-only.)
    g5_min_gain_over_frozen: float = 0.20
    g5_min_intact_minus_shuffled: float = 0.20

    # Multi-seed promotion rule: >= 2 full-mode seeds AND >= 2/3 passing ALL 5 gates AND 95% t-CI > 0.
    min_seeds_for_promotion: int = 2
    min_seed_pass_fraction: float = 2.0 / 3.0 - 1e-9


@dataclass
class SplitMetrics:
    hcpa: float
    hcpa_hits: float  # float to preserve multi-seed shuffle mean (e.g., 11.33/48)
    n_opposing_pairs: int
    item_acc: float | None = None
    n_items: int | None = None
    n_parsed: float | None = None
    cutoff_rate: float | None = None
    cutoff_count: float | None = None
    completion_rate: float | None = None
    invariance_consistency: float | None = None
    invariance_both_correct: float | None = None
    n_invariance_pairs: int | None = None
    per_law_hcpa: dict[str, dict[str, Any]] = field(default_factory=dict)
    # F14: Forced-choice log-likelihood metrics
    fc_hcpa: float | None = None
    fc_hcpa_hits: float | None = None
    fc_item_acc: float | None = None
    fc_per_law_hcpa: dict[str, dict[str, Any]] = field(default_factory=dict)
    # F19: Multi-seed shuffle spread
    hcpa_std: float | None = None
    fc_hcpa_std: float | None = None
    # Wave-4 two-pass adapter-decoupled Pass-1 diagnostics
    pass1_all7_parse_rate: float | None = None
    pass1_cutoff_rate: float | None = None
    pass1_mean_new_tokens: float | None = None


@dataclass
class RetentionMetrics:
    acc: float
    hits: int
    n_items: int
    cutoff_rate: float | None = None


@dataclass
class TextLawMetrics:
    pair_acc: float
    pair_hits: int
    n_pairs: int
    item_acc: float | None = None
    item_hits: int | None = None
    n_items: int | None = None
    cutoff_rate: float | None = None
    fc_pair_acc: float | None = None
    per_law: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class EvalRunSummary:
    run_id: str
    label: str
    stage: str  # stage1_frozen | stage2a_lora | stage2b_grpo | two_pass_decoupled | modular_ceiling | ablation
    seed: int | None
    mode: str  # "full" | "fast_dev"
    source_path: str
    source_sha256: str
    eval_protocol: str = "single_pass"  # single_pass | two_pass_adapter_decoupled | modular_ceiling
    adapter_dir: str | None = None
    synth_intact: SplitMetrics | None = None
    synth_shuffled: SplitMetrics | None = None
    real_intact: SplitMetrics | None = None
    real_shuffled: SplitMetrics | None = None
    general_retention: RetentionMetrics | None = None
    text_law_knowledge: TextLawMetrics | None = None
    deltas_reported: dict[str, Any] = field(default_factory=dict)
    vram_allocated_gib: float | None = None
    vram_reserved_gib: float | None = None
    reported_gates: dict[str, Any] | None = None
    extra_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class GateEvaluation:
    g1_pass: bool
    g2_pass: bool
    g3_pass: bool
    g4_pass: bool
    g5_pass: bool
    all_pass: bool  # True ONLY if G1..G5 pass AND mode == "full"
    all_pass_raw: bool
    synth_delta: float | None
    real_delta: float | None
    synth_fc_delta: float | None
    real_fc_delta: float | None
    n_laws_clearing_20pp: int
    synth_delta_ci95: tuple[float, float] | None
    real_delta_ci95: tuple[float, float] | None
    reasons: dict[str, str]
    reported_gate_mismatch: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Flexible schema normalization (100% locked to hcpa_stage2_eval_v2 & modular_ceiling)
# ---------------------------------------------------------------------------
def _first_present(d: dict[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _is_close_to_int(x: float) -> bool:
    return abs(x - round(x)) < 1e-6


def _fmt_hits(hits: float) -> str:
    return str(int(round(hits))) if _is_close_to_int(hits) else f"{hits:.1f}"


def _parse_per_law_dict(per_law_raw: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(per_law_raw, dict):
        return out
    for law in HELDOUT_LAWS:
        ld = per_law_raw.get(law)
        if isinstance(ld, dict):
            lt = int(ld.get("total", 0))
            lh_raw = ld.get("hits", 0)
            lh = float(lh_raw) if lh_raw is not None else 0.0
            acc_raw = _first_present(ld, ("acc", "hcpa"))
            if acc_raw is not None:
                la = float(acc_raw)
                # Keep exact rational precision for integer intact counts (not averaged multi-seed shuffles)
                if lt > 0 and _is_close_to_int(lh) and abs(la - lh / lt) < 5e-4:
                    la = lh / lt
            else:
                la = (lh / lt) if lt > 0 else 0.0
            out[law] = {"hits": lh, "total": lt, "acc": la}
    return out


def _parse_split_metrics(raw: dict[str, Any] | None) -> SplitMetrics | None:
    if not isinstance(raw, dict):
        return None
    n_opp = int(_first_present(raw, ("n_opposing_pairs", "n_pairs", "total_pairs")) or 0)
    hits_raw = _first_present(raw, ("hcpa_hits", "pair_hits", "hits"))
    hits = float(hits_raw) if hits_raw is not None else 0.0
    hcpa_raw = _first_present(raw, ("hcpa", "hcpa_mean", "pair_acc", "acc"))
    is_multi_shuffle = "shuffle_protocol" in raw or "per_seed_hcpa" in raw or (
        hits_raw is not None and not _is_close_to_int(hits)
    )
    if hcpa_raw is not None:
        hcpa = float(hcpa_raw)
        if n_opp > 0 and hits_raw is not None and not is_multi_shuffle and abs(hcpa - hits / n_opp) < 5e-4:
            hcpa = hits / n_opp
    else:
        hcpa = hits / max(n_opp, 1)

    per_law = _parse_per_law_dict(_first_present(raw, ("per_law_hcpa", "per_law")))

    n_items = _first_present(raw, ("n_items",))
    item_acc = _first_present(raw, ("item_acc",))
    cutoff_rate = _first_present(raw, ("cutoff_rate",))
    cutoff_count = _first_present(raw, ("cutoff_count",))
    if cutoff_rate is None and cutoff_count is not None and n_items:
        cutoff_rate = float(cutoff_count) / max(int(n_items), 1)
    comp_rate = _first_present(raw, ("completion_rate", "completed_rate"))
    if comp_rate is None and cutoff_rate is not None:
        comp_rate = 1.0 - float(cutoff_rate)

    # F14: Forced-choice log-likelihood metrics (supports BOTH flat hcpa_stage2_eval_v2 AND nested dicts)
    fc_sub = _first_present(raw, ("forced_choice", "logprob_scoring", "forced_choice_ll", "ll"))
    fc_hcpa: float | None = None
    fc_hits: float | None = None
    fc_item_acc: float | None = None
    fc_per_law: dict[str, dict[str, Any]] = {}
    fc_std: float | None = None

    if isinstance(fc_sub, dict):
        f_h = _first_present(fc_sub, ("hcpa_hits", "pair_hits", "hits"))
        f_n = int(_first_present(fc_sub, ("n_opposing_pairs", "n_pairs")) or n_opp)
        f_v = _first_present(fc_sub, ("hcpa", "hcpa_mean", "pair_acc", "acc"))
        if f_h is not None:
            fc_hits = float(f_h)
        if f_v is not None:
            fc_hcpa = float(f_v)
            if f_n > 0 and fc_hits is not None and _is_close_to_int(fc_hits) and abs(fc_hcpa - fc_hits / f_n) < 5e-4:
                fc_hcpa = fc_hits / f_n
        elif fc_hits is not None and f_n > 0:
            fc_hcpa = fc_hits / f_n
        f_ia = _first_present(fc_sub, ("item_acc",))
        if f_ia is not None:
            fc_item_acc = float(f_ia)
        fc_per_law = _parse_per_law_dict(_first_present(fc_sub, ("per_law_hcpa", "per_law")))
        f_sd = _first_present(fc_sub, ("hcpa_std_across_seeds", "hcpa_std", "std"))
        if f_sd is not None:
            fc_std = float(f_sd)
    else:
        f_v = _first_present(raw, ("fc_hcpa", "forced_choice_hcpa", "logprob_hcpa", "ll_hcpa"))
        f_h = _first_present(raw, ("fc_hcpa_hits", "forced_choice_hcpa_hits", "logprob_hcpa_hits"))
        if f_h is not None:
            fc_hits = float(f_h)
        if f_v is not None:
            fc_hcpa = float(f_v)
            if n_opp > 0 and fc_hits is not None and not is_multi_shuffle and abs(fc_hcpa - fc_hits / n_opp) < 5e-4:
                fc_hcpa = fc_hits / n_opp
        elif fc_hits is not None and n_opp > 0:
            fc_hcpa = fc_hits / n_opp
        f_ia = _first_present(raw, ("fc_item_acc", "forced_choice_item_acc", "logprob_item_acc"))
        if f_ia is not None:
            fc_item_acc = float(f_ia)
        fc_per_law = _parse_per_law_dict(
            _first_present(raw, ("fc_per_law_hcpa", "forced_choice_per_law_hcpa", "logprob_per_law_hcpa"))
        )
        f_sd = _first_present(raw, ("fc_hcpa_std_across_seeds", "forced_choice_hcpa_std", "fc_hcpa_std"))
        if f_sd is not None:
            fc_std = float(f_sd)

    hcpa_std_raw = _first_present(raw, ("hcpa_std_across_seeds", "hcpa_std", "shuffle_hcpa_std"))
    return SplitMetrics(
        hcpa=float(hcpa),
        hcpa_hits=hits,
        n_opposing_pairs=n_opp,
        item_acc=float(item_acc) if item_acc is not None else None,
        n_items=int(n_items) if n_items is not None else None,
        n_parsed=float(raw["n_parsed"]) if raw.get("n_parsed") is not None else None,
        cutoff_rate=float(cutoff_rate) if cutoff_rate is not None else None,
        cutoff_count=float(cutoff_count) if cutoff_count is not None else None,
        completion_rate=float(comp_rate) if comp_rate is not None else None,
        invariance_consistency=(
            float(raw["invariance_consistency"]) if raw.get("invariance_consistency") is not None else None
        ),
        invariance_both_correct=(
            float(raw["invariance_both_correct"]) if raw.get("invariance_both_correct") is not None else None
        ),
        n_invariance_pairs=int(raw["n_invariance_pairs"]) if raw.get("n_invariance_pairs") is not None else None,
        per_law_hcpa=per_law,
        fc_hcpa=fc_hcpa,
        fc_hcpa_hits=fc_hits,
        fc_item_acc=fc_item_acc,
        fc_per_law_hcpa=fc_per_law,
        hcpa_std=float(hcpa_std_raw) if hcpa_std_raw is not None else None,
        fc_hcpa_std=fc_std,
        pass1_all7_parse_rate=(
            float(raw["pass1_all7_parse_rate"]) if raw.get("pass1_all7_parse_rate") is not None else None
        ),
        pass1_cutoff_rate=(
            float(raw["pass1_cutoff_rate"]) if raw.get("pass1_cutoff_rate") is not None else None
        ),
        pass1_mean_new_tokens=(
            float(raw["pass1_mean_new_tokens"]) if raw.get("pass1_mean_new_tokens") is not None else None
        ),
    )


def _parse_retention(raw: dict[str, Any] | None) -> RetentionMetrics | None:
    if not isinstance(raw, dict):
        return None
    n_items = int(_first_present(raw, ("n_items", "total")) or 0)
    hits = int(_first_present(raw, ("hits", "correct", "n_correct")) or 0)
    acc_raw = _first_present(raw, ("acc", "accuracy"))
    acc = (hits / n_items) if n_items > 0 else (float(acc_raw) if acc_raw is not None else 0.0)
    cut = _first_present(raw, ("cutoff_rate",))
    return RetentionMetrics(
        acc=float(acc),
        hits=hits,
        n_items=n_items,
        cutoff_rate=float(cut) if cut is not None else None,
    )


def _parse_text_law(raw: dict[str, Any] | None) -> TextLawMetrics | None:
    if not isinstance(raw, dict):
        return None
    n_pairs = int(_first_present(raw, ("n_pairs", "n_opposing_pairs")) or 0)
    pair_hits = int(_first_present(raw, ("pair_hits", "hcpa_hits")) or 0)
    pair_acc_raw = _first_present(raw, ("pair_acc", "hcpa"))
    pair_acc = (pair_hits / n_pairs) if n_pairs > 0 else (float(pair_acc_raw) if pair_acc_raw is not None else 0.0)
    per_law = _parse_per_law_dict(_first_present(raw, ("per_law", "per_law_hcpa")))
    fc_pa = _first_present(raw, ("fc_pair_acc",))
    return TextLawMetrics(
        pair_acc=float(pair_acc),
        pair_hits=pair_hits,
        n_pairs=n_pairs,
        item_acc=float(raw["item_acc"]) if raw.get("item_acc") is not None else None,
        item_hits=int(raw["item_hits"]) if raw.get("item_hits") is not None else None,
        n_items=int(raw["n_items"]) if raw.get("n_items") is not None else None,
        cutoff_rate=float(raw["cutoff_rate"]) if raw.get("cutoff_rate") is not None else None,
        fc_pair_acc=float(fc_pa) if fc_pa is not None else None,
        per_law=per_law,
    )


def _extract_vram(payload: dict[str, Any]) -> tuple[float | None, float | None]:
    v = _first_present(payload, ("vram_gib", "peak_vram_gib", "gpu_vram_gib"))
    if isinstance(v, dict):
        alloc = _first_present(v, ("allocated_peak", "peak_allocated_gib", "allocated_gib", "allocated"))
        res = _first_present(v, ("reserved_peak", "peak_reserved_gib", "reserved_gib", "reserved"))
        return (float(alloc) if alloc is not None else None, float(res) if res is not None else None)
    alloc = _first_present(payload, ("peak_allocated_gib", "allocated_peak_gib"))
    res = _first_present(payload, ("peak_reserved_gib", "reserved_peak_gib"))
    return (float(alloc) if alloc is not None else None, float(res) if res is not None else None)


def _infer_eval_protocol(payload: dict[str, Any], stage_hint: str = "") -> str:
    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    proto = str(
        _first_present(meta, ("eval_protocol", "protocol"))
        or _first_present(payload, ("eval_protocol", "protocol"))
        or ""
    ).strip()
    if proto:
        return proto
    if stage_hint == "modular_ceiling":
        return "modular_ceiling"
    return "single_pass"


def _infer_stage(path: Path, payload: dict[str, Any]) -> str:
    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    proto = _infer_eval_protocol(payload).lower()
    if "two_pass" in proto or "twopass" in proto or "decoupled" in proto:
        return "two_pass_decoupled"
    explicit = str(
        _first_present(payload, ("stage", "run_stage", "model_kind", "method", "model_type"))
        or _first_present(meta, ("stage", "run_stage", "model_kind", "method", "model_type"))
        or ""
    ).lower()
    fname = path.name.lower()
    blob = f"{explicit} {fname}"
    if "two_pass" in blob or "twopass" in blob or "decoupled" in blob:
        return "two_pass_decoupled"
    if "modular" in blob or "ceiling" in blob or "typed_scalar" in blob or "reader" in blob:
        return "modular_ceiling"
    if "ablation" in blob or "deloop" in blob or "wsp" in blob:
        return "ablation"
    if "stage2b" in blob or "grpo" in blob or "rlvr" in blob:
        return "stage2b_grpo"
    if "stage2a" in blob or "lora" in blob:
        return "stage2a_lora"
    if "stage1" in blob or "frozen" in blob or explicit == "base":
        return "stage1_frozen"
    return "ablation"


def _infer_seed(path: Path, payload: dict[str, Any]) -> int | None:
    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    s = _first_present(payload, ("seed",))
    if s is None:
        s = _first_present(meta, ("seed", "run_seed"))
    if s is None and isinstance(payload.get("adapter_metadata"), dict):
        s = payload["adapter_metadata"].get("seed")
    if s is not None:
        try:
            return int(s)
        except (TypeError, ValueError):
            pass
    m = re.search(r"seed[_-]?(\d+)", path.stem, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def normalize_eval_json(path: Path, forced_stage: str | None = None) -> EvalRunSummary:
    """Normalize any Stage-2 eval (`hcpa_stage2_eval_v2`), modular ceiling, or ablation JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    body = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else raw
    if not isinstance(body, dict):
        body = raw

    stage = forced_stage or _infer_stage(path, raw)
    eval_protocol = _infer_eval_protocol(raw, stage_hint=stage)
    if stage == "two_pass_decoupled" and eval_protocol == "single_pass":
        eval_protocol = "two_pass_adapter_decoupled"
    seed = _infer_seed(path, raw)
    run_id = str(_first_present(raw, ("run_id", "name", "tag")) or _first_present(meta, ("label",)) or path.stem)
    label = str(_first_present(raw, ("label", "display_name")) or _first_present(meta, ("label",)) or run_id)
    mode = str(
        _first_present(raw, ("mode",))
        or _first_present(meta, ("mode",))
        or ("fast_dev" if raw.get("fast_dev") else "full")
    )

    synth_in = _parse_split_metrics(
        _first_present(
            body,
            (
                "synth_intact",
                "defg_synth_intact",
                "eval_defg_synth_intact",
                "synth_defg_intact",
                "frozen_quark_synth_intact",
                "synth",
            ),
        )
    )
    synth_sh = _parse_split_metrics(
        _first_present(
            body,
            (
                "synth_shuffled",
                "defg_synth_shuffled",
                "eval_defg_synth_shuffled",
                "synth_defg_shuffled",
                "frozen_quark_synth_shuffled",
            ),
        )
    )
    real_in = _parse_split_metrics(
        _first_present(
            body,
            (
                "real_dev_intact",
                "real_intact",
                "defg_real_dev_intact",
                "eval_defg_real_dev_intact",
                "frozen_quark_real_dev_intact",
                "real_dev",
            ),
        )
    )
    real_sh = _parse_split_metrics(
        _first_present(
            body,
            (
                "real_dev_shuffled",
                "real_shuffled",
                "defg_real_dev_shuffled",
                "eval_defg_real_dev_shuffled",
                "frozen_quark_real_dev_shuffled",
            ),
        )
    )
    gen_ret = _parse_retention(
        _first_present(
            body,
            (
                "general_retention",
                "general_retention_suite",
                "general_retention_reference",
                "retention",
            ),
        )
    )
    txt_law = _parse_text_law(
        _first_present(
            body,
            (
                "text_law_knowledge",
                "text_law_knowledge_suite",
                "text_law_knowledge_nothink",
                "quark_text_law_knowledge_nothink",
                "text_knowledge",
            ),
        )
    )

    alloc_gib, res_gib = _extract_vram(raw)
    if alloc_gib is None and body is not raw:
        alloc_gib, res_gib = _extract_vram(body)

    adapter_dir = _first_present(raw, ("adapter_dir", "checkpoint_dir")) or _first_present(
        meta, ("adapter_dir", "checkpoint_dir")
    )
    reported_gates = _first_present(raw, ("promotion_gates", "gates", "gate_results"))
    deltas_rep = raw.get("deltas") if isinstance(raw.get("deltas"), dict) else {}

    extra: dict[str, Any] = {}
    for src in (meta, raw):
        for k in (
            "elapsed_s",
            "wall_time_s",
            "hardware",
            "host",
            "adapter_metadata",
            "adapter_config",
            "train_metadata",
            "reader_metrics",
            "reader_plus_exact_physics_synth",
            "reader_plus_exact_physics_real_dev",
            "items_evidence",
            "image_digest",
            "two_pass_config",
            "prompt_style",
            "text_max_new_tokens",
            "config",
        ):
            if k in src and src[k] is not None:
                extra[k] = src[k]

    return EvalRunSummary(
        run_id=run_id,
        label=label,
        stage=stage,
        seed=seed,
        mode=mode,
        source_path=str(path),
        source_sha256=sha256_file(path),
        eval_protocol=eval_protocol,
        adapter_dir=str(adapter_dir) if adapter_dir else None,
        synth_intact=synth_in,
        synth_shuffled=synth_sh,
        real_intact=real_in,
        real_shuffled=real_sh,
        general_retention=gen_ret,
        text_law_knowledge=txt_law,
        deltas_reported=deltas_rep,
        vram_allocated_gib=alloc_gib,
        vram_reserved_gib=res_gib,
        reported_gates=reported_gates if isinstance(reported_gates, dict) else None,
        extra_meta=extra,
    )


# ---------------------------------------------------------------------------
# Statistical intervals & exact Stage-2 /goal 5-gate verification (#47)
# ---------------------------------------------------------------------------
def _diff_proportion_ci95(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float] | None:
    if n1 <= 0 or n2 <= 0:
        return None
    se = math.sqrt(max(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2, 0.0))
    d = p1 - p2
    return (d - 1.959964 * se, d + 1.959964 * se)


def _extract_ci95_pair(deltas_dict: dict[str, Any], key: str) -> tuple[float, float] | None:
    val = deltas_dict.get(key)
    if isinstance(val, (list, tuple)) and len(val) == 2 and all(v is not None for v in val):
        return (float(val[0]), float(val[1]))
    return None


def compute_multiseed_ci95(values: Sequence[float]) -> dict[str, float | int | None]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci_lo": None, "ci_hi": None}
    mean = sum(values) / n
    if n == 1:
        return {"n": 1, "mean": mean, "sd": 0.0, "ci_lo": None, "ci_hi": None}
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    sd = math.sqrt(max(var, 0.0))
    se = sd / math.sqrt(n)
    half = _t_critical_95(n - 1) * se
    return {"n": n, "mean": mean, "sd": sd, "ci_lo": mean - half, "ci_hi": mean + half}


def evaluate_promotion_gates(
    run: EvalRunSummary,
    frozen_synth_hcpa: float,
    frozen_real_hcpa: float,
    thresholds: GateThresholds = GateThresholds(),
) -> GateEvaluation:
    """Independently compute exact PASS/FAIL for the canonical Stage-2 `/goal` 5-gate contract (#51)."""
    reasons: dict[str, str] = {}

    # Gate 1 (`gate1_shuffle_sensitivity`): synth intact - shuf >= +30 pp, CI95 low > 0,
    #         >= 3/4 held-out laws >= +20 pp over shuf. (F14 fc_synth_delta recorded as diagnostic only, E2.)
    synth_delta: float | None = None
    synth_fc_delta: float | None = None
    synth_ci: tuple[float, float] | None = None
    n_laws_20pp = 0

    if run.synth_intact is None or run.synth_shuffled is None:
        g1 = False
        reasons["G1"] = "missing synth intact/shuffled split"
    else:
        si, ss = run.synth_intact, run.synth_shuffled
        synth_delta = si.hcpa - ss.hcpa
        synth_ci = _extract_ci95_pair(run.deltas_reported, "synth_intact_minus_shuffled_ci95")
        if synth_ci is None:
            synth_ci = _diff_proportion_ci95(si.hcpa, si.n_opposing_pairs, ss.hcpa, ss.n_opposing_pairs)
        if si.fc_hcpa is not None and ss.fc_hcpa is not None:
            synth_fc_delta = si.fc_hcpa - ss.fc_hcpa

        for law in HELDOUT_LAWS:
            li = si.per_law_hcpa.get(law)
            ls = ss.per_law_hcpa.get(law)
            if li and ls and (li["acc"] - ls["acc"]) >= thresholds.g1_min_per_law_delta - 1e-12:
                n_laws_20pp += 1

        gap_ok = synth_delta >= thresholds.g1_min_intact_minus_shuffled - 1e-12
        ci_ok = (synth_ci is None) or (synth_ci[0] > 0.0)
        laws_ok = n_laws_20pp >= thresholds.g1_min_laws_clearing_delta
        g1 = gap_ok and ci_ok and laws_ok
        fc_note = f", diag fc_Δ={synth_fc_delta*100:+.1f}pp" if synth_fc_delta is not None else ""
        reasons["G1"] = (
            f"Δ={synth_delta*100:+.1f}pp (bar>=+30pp), laws>=+20pp={n_laws_20pp}/4 (bar>=3/4){fc_note}"
        )

    # Gate 2 (`gate2_counterfactual_hcpa`): synth HCPA >= 60%, delta_vs_frozen >= +5 pp, cutoff < 10% (strict).
    if run.synth_intact is None:
        g2 = False
        reasons["G2"] = "missing synth intact split"
    else:
        si = run.synth_intact
        delta_vs_frozen = si.hcpa - frozen_synth_hcpa
        abs_ok = si.hcpa >= thresholds.g2_min_abs_hcpa - 1e-12
        gain_ok = delta_vs_frozen >= thresholds.g2_min_gain_over_frozen - 1e-12
        cut_ok = (si.cutoff_rate is not None) and (si.cutoff_rate < thresholds.g2_max_cutoff_rate - 1e-12)
        g2 = abs_ok and gain_ok and cut_ok
        cut_s = f"{si.cutoff_rate*100:.1f}%" if si.cutoff_rate is not None else "missing"
        reasons["G2"] = (
            f"synth={si.hcpa*100:.1f}% (bar>=60%), vs_frozen={delta_vs_frozen*100:+.1f}pp (bar>=+5pp), "
            f"cutoff={cut_s} (bar<10%)"
        )

    # Gate 3 (`gate3_general_retention`): general retention >= 98% (49/50) AND text-only {D,E,F,G} >= 85%.
    if (
        run.general_retention is None
        or run.general_retention.n_items == 0
        or run.text_law_knowledge is None
        or run.text_law_knowledge.n_pairs == 0
    ):
        g3 = False
        reasons["G3"] = "missing general_retention or text_law_knowledge split"
    else:
        gr = run.general_retention
        tl = run.text_law_knowledge
        ret_ok = gr.acc >= thresholds.g3_min_general_retention - 1e-12
        txt_ok = tl.pair_acc >= thresholds.g3_min_text_law_pair_acc - 1e-12
        g3 = ret_ok and txt_ok
        reasons["G3"] = (
            f"ret={gr.acc*100:.1f}% ({gr.hits}/{gr.n_items}, bar>=98%), "
            f"text_defg={tl.pair_acc*100:.1f}% ({tl.pair_hits}/{tl.n_pairs}, bar>=85%)"
        )

    # Gate 4 (`gate4_invariance`): invariance consistency >= 80% AND both-correct >= 50%.
    if (
        run.synth_intact is None
        or run.synth_intact.invariance_consistency is None
        or run.synth_intact.invariance_both_correct is None
    ):
        g4 = False
        reasons["G4"] = "missing invariance metrics"
    else:
        ic = run.synth_intact.invariance_consistency
        ib = run.synth_intact.invariance_both_correct
        g4 = (ic >= thresholds.g4_min_invariance_consistency - 1e-12) and (
            ib >= thresholds.g4_min_invariance_both_correct - 1e-12
        )
        reasons["G4"] = f"invar_consist={ic*100:.1f}% (bar>=80%), both_ok={ib*100:.1f}% (bar>=50%)"

    # Gate 5 (`gate5_real_dev_emergence`): real dev >= frozen + 20 pp, real intact - shuf >= +20 pp,
    #         paired CI95 low > 0. (F14 fc_real_delta recorded as diagnostic only, E2.)
    real_delta: float | None = None
    real_fc_delta: float | None = None
    real_ci: tuple[float, float] | None = None
    if run.real_intact is None or run.real_shuffled is None or run.real_intact.n_opposing_pairs == 0:
        g5 = False
        reasons["G5"] = "missing real dev intact/shuffled split"
    else:
        ri, rs = run.real_intact, run.real_shuffled
        real_delta = ri.hcpa - rs.hcpa
        real_ci = _extract_ci95_pair(run.deltas_reported, "real_dev_intact_minus_shuffled_ci95")
        if real_ci is None:
            real_ci = _diff_proportion_ci95(ri.hcpa, ri.n_opposing_pairs, rs.hcpa, rs.n_opposing_pairs)
        if ri.fc_hcpa is not None and rs.fc_hcpa is not None:
            real_fc_delta = ri.fc_hcpa - rs.fc_hcpa
        gain_ok = (ri.hcpa - frozen_real_hcpa) >= thresholds.g5_min_gain_over_frozen - 1e-12
        gap_ok = real_delta >= thresholds.g5_min_intact_minus_shuffled - 1e-12
        ci_ok = (real_ci is None) or (real_ci[0] > 0.0)
        g5 = gain_ok and gap_ok and ci_ok
        fc_note = f", diag real_fc_Δ={real_fc_delta*100:+.1f}pp" if real_fc_delta is not None else ""
        reasons["G5"] = (
            f"real={ri.hcpa*100:.1f}% (vs_frozen={(ri.hcpa-frozen_real_hcpa)*100:+.1f}pp, bar>=+20pp), "
            f"real_Δ={real_delta*100:+.1f}pp (bar>=+20pp){fc_note}"
        )

    all_pass_raw = g1 and g2 and g3 and g4 and g5
    all_pass = all_pass_raw and (run.mode == "full")

    mismatches: list[str] = []
    if isinstance(run.reported_gates, dict):
        rep_all = _first_present(run.reported_gates, ("all_passed", "all_pass"))
        if rep_all is not None and bool(rep_all) != all_pass:
            mismatches.append(f"reported all_passed={rep_all} vs /goal recomputed {all_pass}")
        for gkey, local_val in (
            ("gate1_shuffle_sensitivity", g1),
            ("gate2_counterfactual_hcpa", g2),
            ("gate3_general_retention", g3),
            ("gate4_invariance", g4),
            ("gate5_real_dev_emergence", g5),
        ):
            sub = run.reported_gates.get(gkey)
            if isinstance(sub, dict) and "pass" in sub and bool(sub["pass"]) != local_val:
                mismatches.append(f"{gkey}: reported={sub['pass']} vs recomputed={local_val}")

    return GateEvaluation(
        g1_pass=g1,
        g2_pass=g2,
        g3_pass=g3,
        g4_pass=g4,
        g5_pass=g5,
        all_pass=all_pass,
        all_pass_raw=all_pass_raw,
        synth_delta=synth_delta,
        real_delta=real_delta,
        synth_fc_delta=synth_fc_delta,
        real_fc_delta=real_fc_delta,
        n_laws_clearing_20pp=n_laws_20pp,
        synth_delta_ci95=synth_ci,
        real_delta_ci95=real_ci,
        reasons=reasons,
        reported_gate_mismatch=mismatches,
    )


# ---------------------------------------------------------------------------
# Artifact discovery
# ---------------------------------------------------------------------------
def _is_train_log_file(path: Path) -> bool:
    low = path.name.lower()
    return (
        low.endswith("train_metrics.json")
        or low.startswith("train_metrics_")
        or low.endswith("grpo_metrics.json")
        or low.startswith("grpo_metrics_")
    )


def _is_eval_json_file(path: Path) -> bool:
    if path.suffix != ".json":
        return False
    low = path.name.lower()
    if low in (
        "stage1_baselines.json",
        "smoke_lora_result.json",
        "stage2_summary.json",
        "manifest.json",
        "adapter_config.json",
        "train_config.json",
    ):
        return False
    if low.startswith(("eval_s3a_", "eval_stage3", "rrsi_", "stage3_")):
        return False
    if _is_train_log_file(path):
        return False
    return True


def _infer_arm_key(run: EvalRunSummary) -> str:
    """Group multi-seed runs of the same architecture/recipe by stripping trailing seed suffixes."""
    base = re.sub(r"^eval_", "", run.run_id, flags=re.IGNORECASE)
    base = re.sub(r"([_-])(?:seed[_-]?|s)\d+$", "", base, flags=re.IGNORECASE)
    return base or run.run_id


def discover_result_files(
    results_dir: Path,
    stage1_json: Path | None = None,
    stage2a_jsons: Sequence[Path] | None = None,
    stage2b_jsons: Sequence[Path] | None = None,
    two_pass_jsons: Sequence[Path] | None = None,
    modular_json: Path | None = None,
    ablation_jsons: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Discover primary Stage-1 & Stage-2 JSON files under `results_dir` (with CLI overrides)."""
    s1 = stage1_json or (results_dir / "stage1_baselines.json")
    s2a: list[Path] = list(stage2a_jsons) if stage2a_jsons else []
    s2b: list[Path] = list(stage2b_jsons) if stage2b_jsons else []
    tp: list[Path] = list(two_pass_jsons) if two_pass_jsons else []
    mod_candidates: list[Path] = [modular_json] if modular_json else []
    abls: list[Path] = list(ablation_jsons) if ablation_jsons else []
    train_logs: list[Path] = []

    if results_dir.exists():
        all_jsons = sorted(p for p in results_dir.rglob("*.json") if p.is_file())
        for p in all_jsons:
            if _is_train_log_file(p):
                train_logs.append(p)
                continue
            if not _is_eval_json_file(p):
                continue
            explicit_set = set(s2a) | set(s2b) | set(tp) | set(abls) | set(mod_candidates) | {s1}
            if p in explicit_set:
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            body = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else raw
            has_eval_split = any(
                k in body
                for k in (
                    "synth_intact",
                    "defg_synth_intact",
                    "eval_defg_synth_intact",
                    "synth_defg_intact",
                    "frozen_quark_synth_intact",
                )
            )
            if not has_eval_split:
                continue
            stage = _infer_stage(p, raw)
            if stage == "two_pass_decoupled" and not two_pass_jsons:
                tp.append(p)
            elif stage == "stage2a_lora" and not stage2a_jsons:
                s2a.append(p)
            elif stage == "stage2b_grpo" and not stage2b_jsons:
                s2b.append(p)
            elif stage == "modular_ceiling" and modular_json is None:
                mod_candidates.append(p)
            elif stage == "ablation" and not ablation_jsons:
                abls.append(p)

    # Pick highest-scoring modular ceiling as headline; retain any secondary modular evals in ablations.
    mod: Path | None = None
    valid_mods = [p for p in sorted(mod_candidates) if p.exists()]
    if valid_mods:
        if modular_json is not None:
            mod = modular_json
        else:
            def _mod_score(p: Path) -> tuple[float, float]:
                try:
                    r = normalize_eval_json(p, forced_stage="modular_ceiling")
                    hi = r.synth_intact.hcpa if r.synth_intact else -1.0
                    sh = r.synth_shuffled.hcpa if r.synth_shuffled else 0.0
                    return (hi, hi - sh)
                except Exception:
                    return (-1.0, -1.0)

            mod = max(valid_mods, key=_mod_score)
            for other_m in valid_mods:
                if other_m != mod and other_m not in abls and not ablation_jsons:
                    abls.append(other_m)

    return {
        "stage1_json": s1 if s1.exists() else None,
        "stage2a_jsons": sorted(s2a),
        "stage2b_jsons": sorted(s2b),
        "two_pass_jsons": sorted(tp),
        "modular_json": mod if (mod and mod.exists()) else None,
        "ablation_jsons": sorted(abls),
        "train_logs": sorted(train_logs),
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _fmt_pct(val: float | None, hits: float | None = None, total: int | None = None) -> str:
    if val is None:
        return "—"
    if hits is not None and total is not None and total > 0:
        return f"{val*100:.1f}% ({_fmt_hits(hits)}/{total})"
    return f"{val*100:.1f}%"


def _fmt_pp(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val*100:+.1f} pp"


def _fmt_flag(ok: bool) -> str:
    return "**PASS**" if ok else "FAIL"


def _fmt_mean_sd_ci(stats: dict[str, float | int | None], is_pp: bool = False) -> str:
    m = stats.get("mean")
    if m is None:
        return "—"
    sd = stats.get("sd")
    lo = stats.get("ci_lo")
    hi = stats.get("ci_hi")
    if is_pp:
        base = f"{float(m)*100:+.1f}"
        if sd is not None and int(stats.get("n") or 0) > 1:
            base += f" ± {float(sd)*100:.1f} pp"
        else:
            base += " pp"
        if lo is not None and hi is not None:
            base += f" [{float(lo)*100:+.1f}, {float(hi)*100:+.1f}]"
        return base
    base = f"{float(m)*100:.1f}%"
    if sd is not None and int(stats.get("n") or 0) > 1:
        base += f" ± {float(sd)*100:.1f}%"
    return base


def _select_best_run(
    runs_with_gates: list[tuple[EvalRunSummary, GateEvaluation]],
) -> tuple[EvalRunSummary, GateEvaluation] | None:
    if not runs_with_gates:
        return None

    def _score_key(item: tuple[EvalRunSummary, GateEvaluation]) -> tuple[int, int, float, float, float]:
        r, g = item
        is_full = int(r.mode == "full")
        s_delta = g.synth_delta if g.synth_delta is not None else -9.0
        s_hcpa = r.synth_intact.hcpa if r.synth_intact is not None else -9.0
        r_delta = g.real_delta if g.real_delta is not None else -9.0
        return (is_full, int(g.all_pass), s_delta, s_hcpa, r_delta)

    return max(runs_with_gates, key=_score_key)


def _summarize_family(
    name: str,
    runs_with_gates: list[tuple[EvalRunSummary, GateEvaluation]],
    thresholds: GateThresholds,
) -> dict[str, Any]:
    # Only full-mode runs count toward multi-seed promotion
    full_runs = [(r, g) for r, g in runs_with_gates if r.mode == "full"]
    n = len(full_runs)
    n_pass = sum(int(g.all_pass) for _, g in full_runs)
    synth_deltas = [g.synth_delta for _, g in full_runs if g.synth_delta is not None]
    synth_fc_deltas = [g.synth_fc_delta for _, g in full_runs if g.synth_fc_delta is not None]
    real_deltas = [g.real_delta for _, g in full_runs if g.real_delta is not None]
    synth_intacts = [r.synth_intact.hcpa for r, _ in full_runs if r.synth_intact is not None]
    synth_fc_intacts = [
        r.synth_intact.fc_hcpa
        for r, _ in full_runs
        if r.synth_intact is not None and r.synth_intact.fc_hcpa is not None
    ]
    real_intacts = [r.real_intact.hcpa for r, _ in full_runs if r.real_intact is not None]
    cutoffs = [
        r.synth_intact.cutoff_rate
        for r, _ in full_runs
        if r.synth_intact is not None and r.synth_intact.cutoff_rate is not None
    ]
    rets = [r.general_retention.acc for r, _ in full_runs if r.general_retention is not None]

    s_delta_ci = compute_multiseed_ci95(synth_deltas)
    s_fc_delta_ci = compute_multiseed_ci95(synth_fc_deltas)
    r_delta_ci = compute_multiseed_ci95(real_deltas)
    ci_positive = (s_delta_ci["ci_lo"] is not None) and (float(s_delta_ci["ci_lo"]) > 0.0)
    # E2: Multi-seed promotion follows the literal /goal bar (forced-choice CI is diagnostic-only).
    promoted = (
        n >= thresholds.min_seeds_for_promotion
        and (n_pass / max(n, 1)) >= thresholds.min_seed_pass_fraction
        and ci_positive
    )
    return {
        "family": name,
        "n_seeds": n,
        "n_total_runs_incl_fastdev": len(runs_with_gates),
        "n_seeds_all_pass": n_pass,
        "pass_fraction": (n_pass / n) if n > 0 else 0.0,
        "synth_intact_stats": compute_multiseed_ci95(synth_intacts),
        "synth_delta_stats": s_delta_ci,
        "synth_fc_intact_stats": compute_multiseed_ci95(synth_fc_intacts),
        "synth_fc_delta_stats": s_fc_delta_ci,
        "real_intact_stats": compute_multiseed_ci95(real_intacts),
        "real_delta_stats": r_delta_ci,
        "mean_cutoff_rate": (sum(cutoffs) / len(cutoffs)) if cutoffs else None,
        "mean_general_retention": (sum(rets) / len(rets)) if rets else None,
        "ci95_synth_delta_gt_zero": ci_positive,
        "promoted": promoted,
    }


def _format_plain_baseline_row(plain_raw: dict[str, Any]) -> str:
    """Honest F9/F10/F11 rendering for PlainPlasmaNet: unsupported interface + best-trained-head proxy."""
    abc_acc = _first_present(plain_raw, ("train_abc_val_item_acc", "abc_val_item_acc"))
    abc_note = f"{float(abc_acc)*100:.1f}% `{{A,B,C}}` val" if abc_acc is not None else "trained on `{A,B,C}`"

    best_proxy = _first_present(
        plain_raw,
        (
            "best_trained_head_proxy_pair_acc",
            "best_head_proxy_pair_acc",
            "diagnostic_best_head_proxy_pair_acc",
            "diagnostic_pressure_head_b_proxy_pair_acc",
        ),
    )
    best_head_name = _first_present(
        plain_raw, ("best_trained_head_proxy_name", "best_head_proxy_name", "diagnostic_best_head_name")
    )
    if best_proxy is not None:
        head_lbl = f"`{best_head_name}`" if best_head_name else "best `{A,B,C}` head"
        proxy_s = f"Unsupported interface (N/A); {head_lbl} proxy: {float(best_proxy)*100:.1f}%"
    else:
        proxy_s = "Unsupported interface (N/A — no equation query head)"

    return (
        f"| **Plain Plasma MLP** ({abc_note}) | {proxy_s} | — | — | — | — | — | — | 100.0% / 0.0% |"
    )


# ---------------------------------------------------------------------------
# Report assembly & deterministic Markdown rendering
# ---------------------------------------------------------------------------
def build_stage2_report(
    stage1_path: Path | None,
    stage2a_paths: Sequence[Path],
    stage2b_paths: Sequence[Path],
    two_pass_paths: Sequence[Path] = (),
    modular_path: Path | None = None,
    ablation_paths: Sequence[Path] = (),
    train_log_paths: Sequence[Path] = (),
    stage1_manifest_path: Path | None = None,
    stage2_manifest_path: Path | None = None,
    thresholds: GateThresholds = GateThresholds(),
) -> tuple[str, dict[str, Any]]:
    """Build complete Markdown report + machine-readable summary purely from primary JSON files."""
    if stage1_path is None or not stage1_path.exists():
        raise FileNotFoundError(f"Primary Stage-1 baseline JSON is required: {stage1_path}")

    s1_raw = json.loads(stage1_path.read_text(encoding="utf-8"))
    s1_sha = sha256_file(stage1_path)
    provenance_files: list[dict[str, str]] = [
        {"role": "stage1_baselines", "path": str(stage1_path), "sha256": s1_sha}
    ]

    frozen_syn_in = _parse_split_metrics(s1_raw.get("frozen_quark_synth_intact"))
    frozen_syn_sh = _parse_split_metrics(s1_raw.get("frozen_quark_synth_shuffled"))
    frozen_real_in = _parse_split_metrics(s1_raw.get("frozen_quark_real_dev_intact"))
    frozen_real_sh = _parse_split_metrics(s1_raw.get("frozen_quark_real_dev_shuffled"))
    frozen_txt = _parse_text_law(s1_raw.get("quark_text_law_knowledge_nothink"))
    frozen_ret = _parse_retention(s1_raw.get("general_retention_reference"))
    plain_raw = s1_raw.get("plain_plasma_baseline") or {}

    assert frozen_syn_in is not None and frozen_syn_sh is not None
    frozen_synth_hcpa = frozen_syn_in.hcpa
    frozen_real_hcpa = frozen_real_in.hcpa if frozen_real_in is not None else 0.0

    # Parse all Stage-2A, Stage-2B, Modular Ceiling, and Ablation runs
    s2a_runs: list[tuple[EvalRunSummary, GateEvaluation]] = []
    for p in stage2a_paths:
        run = normalize_eval_json(p, forced_stage="stage2a_lora")
        gate = evaluate_promotion_gates(run, frozen_synth_hcpa, frozen_real_hcpa, thresholds)
        s2a_runs.append((run, gate))
        provenance_files.append({"role": "stage2a_lora_eval", "path": str(p), "sha256": run.source_sha256})

    s2b_runs: list[tuple[EvalRunSummary, GateEvaluation]] = []
    for p in stage2b_paths:
        run = normalize_eval_json(p, forced_stage="stage2b_grpo")
        gate = evaluate_promotion_gates(run, frozen_synth_hcpa, frozen_real_hcpa, thresholds)
        s2b_runs.append((run, gate))
        provenance_files.append({"role": "stage2b_grpo_eval", "path": str(p), "sha256": run.source_sha256})

    two_pass_runs: list[tuple[EvalRunSummary, GateEvaluation]] = []
    for p in two_pass_paths:
        run = normalize_eval_json(p, forced_stage="two_pass_decoupled")
        gate = evaluate_promotion_gates(run, frozen_synth_hcpa, frozen_real_hcpa, thresholds)
        two_pass_runs.append((run, gate))
        provenance_files.append({"role": "two_pass_decoupled_eval", "path": str(p), "sha256": run.source_sha256})

    modular_pair: tuple[EvalRunSummary, GateEvaluation] | None = None
    if modular_path is not None and modular_path.exists():
        mrun = normalize_eval_json(modular_path, forced_stage="modular_ceiling")
        mgate = evaluate_promotion_gates(mrun, frozen_synth_hcpa, frozen_real_hcpa, thresholds)
        modular_pair = (mrun, mgate)
        provenance_files.append({"role": "modular_ceiling_eval", "path": str(modular_path), "sha256": mrun.source_sha256})

    ablation_runs: list[tuple[EvalRunSummary, GateEvaluation]] = []
    for p in ablation_paths:
        arun = normalize_eval_json(p, forced_stage="ablation")
        agate = evaluate_promotion_gates(arun, frozen_synth_hcpa, frozen_real_hcpa, thresholds)
        ablation_runs.append((arun, agate))
        provenance_files.append({"role": "ablation_eval", "path": str(p), "sha256": arun.source_sha256})

    train_logs_parsed: list[dict[str, Any]] = []
    for p in train_log_paths:
        try:
            tl = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(tl, dict):
                tl_sha = sha256_file(p)
                train_logs_parsed.append({"path": str(p), "sha256": tl_sha, "data": tl})
                provenance_files.append({"role": "train_log", "path": str(p), "sha256": tl_sha})
        except Exception:
            continue

    best_s2a = _select_best_run(s2a_runs)
    best_s2b = _select_best_run(s2b_runs)
    best_two_pass = _select_best_run(two_pass_runs)

    fam_s2a = _summarize_family("Stage-2A Joint LoRA (single-pass, all runs)", s2a_runs, thresholds)
    fam_s2b = _summarize_family("Stage-2B Counterfactual-Pair RLVR/GRPO (single-pass, all runs)", s2b_runs, thresholds)
    fam_two_pass = _summarize_family(
        "Wave-4 Two-Pass Adapter-Decoupled ({A}-only LoRA -> Frozen Quark, all runs)",
        two_pass_runs,
        thresholds,
    )

    # Per-arm multi-seed summaries kept STRICTLY separated by evaluation protocol
    # (single-pass end-to-end vs. same-model two-pass adapter-decoupled).
    e2e_arm_summaries: list[dict[str, Any]] = []
    for stage_prefix, runs_list in (("Stage-2A (single-pass)", s2a_runs), ("Stage-2B (single-pass)", s2b_runs)):
        by_arm: dict[str, list[tuple[EvalRunSummary, GateEvaluation]]] = {}
        for item in runs_list:
            by_arm.setdefault(_infer_arm_key(item[0]), []).append(item)
        for arm_name in sorted(by_arm.keys()):
            e2e_arm_summaries.append(_summarize_family(f"{stage_prefix} `{arm_name}`", by_arm[arm_name], thresholds))

    two_pass_arm_summaries: list[dict[str, Any]] = []
    by_tp_arm: dict[str, list[tuple[EvalRunSummary, GateEvaluation]]] = {}
    for item in two_pass_runs:
        by_tp_arm.setdefault(_infer_arm_key(item[0]), []).append(item)
    for arm_name in sorted(by_tp_arm.keys()):
        two_pass_arm_summaries.append(
            _summarize_family(f"Wave-4 Two-Pass Decoupled `{arm_name}`", by_tp_arm[arm_name], thresholds)
        )

    arm_summaries = e2e_arm_summaries + two_pass_arm_summaries

    # Overall scientific verdict: NEVER conflate single-pass end-to-end with two-pass adapter-decoupled!
    e2e_promoted_arms = [a for a in e2e_arm_summaries if a["promoted"]]
    tp_promoted_arms = [a for a in two_pass_arm_summaries if a["promoted"]]
    max_e2e_arm_seeds = max((a["n_seeds"] for a in e2e_arm_summaries), default=0)
    max_tp_arm_seeds = max((a["n_seeds"] for a in two_pass_arm_summaries), default=0)
    total_e2e_full_seeds = fam_s2a["n_seeds"] + fam_s2b["n_seeds"]
    total_tp_full_seeds = fam_two_pass["n_seeds"]

    if e2e_promoted_arms or fam_s2a["promoted"] or fam_s2b["promoted"]:
        winners = [a["family"] for a in e2e_promoted_arms] or [
            f["family"] for f in (fam_s2a, fam_s2b) if f["promoted"]
        ]
        tp_extra = (
            f" Same-model two-pass adapter-decoupled arm(s) ALSO cleared all 5 gates: "
            f"{', '.join(a['family'] for a in tp_promoted_arms)}."
            if tp_promoted_arms
            else ""
        )
        verdict_code = "EMERGENCE CONFIRMED"
        verdict_detail = (
            f"Single-pass end-to-end multimodal emergence gate CLEARED by {', '.join(winners)} "
            f"(>=2/3 full-mode seeds passing all 5 literal /goal promotion gates G1-G5 with multi-seed 95% CI on "
            f"synthetic intact-minus-shuffled > 0 and >=98% off-target retention).{tp_extra}"
        )
    elif tp_promoted_arms or fam_two_pass["promoted"]:
        tp_winners = [a["family"] for a in tp_promoted_arms] or [fam_two_pass["family"]]
        e2e_status = (
            f"single-pass end-to-end remains NULL ({fam_s2a['n_seeds_all_pass']}/{fam_s2a['n_seeds']} Stage-2A, "
            f"{fam_s2b['n_seeds_all_pass']}/{fam_s2b['n_seeds']} Stage-2B all-pass)"
            if max_e2e_arm_seeds >= thresholds.min_seeds_for_promotion
            else f"single-pass end-to-end pending multi-seed completion ({total_e2e_full_seeds} full runs)"
        )
        verdict_code = "TWO-PASS ADAPTER-DECOUPLED EMERGENCE CONFIRMED (SINGLE-PASS NULL)"
        verdict_detail = (
            f"Same-model two-pass adapter-decoupled protocol (`two_pass_adapter_decoupled`: `{{A}}`-only LoRA readout -> "
            f"`disable_adapter()` pristine Frozen Quark) CLEARED all 5 literal /goal promotion gates via "
            f"{', '.join(tp_winners)}, while {e2e_status}. Single-pass and two-pass protocols are reported strictly separately."
        )
    elif (total_e2e_full_seeds + total_tp_full_seeds) == 0 or max(max_e2e_arm_seeds, max_tp_arm_seeds) < thresholds.min_seeds_for_promotion:
        verdict_code = "INCOMPLETE / PENDING MULTI-SEED EVALS"
        verdict_detail = (
            f"Fewer than {thresholds.min_seeds_for_promotion} completed full-mode seeds exist for any single arm "
            f"(Stage-2A full runs={fam_s2a['n_seeds']}, Stage-2B full runs={fam_s2b['n_seeds']}, "
            f"Two-Pass Decoupled full runs={fam_two_pass['n_seeds']}); "
            f"no emergence claim is permitted until multi-seed gates complete."
        )
    else:
        tp_pending_note = (
            f" (note: {fam_two_pass['n_seeds_all_pass']}/{fam_two_pass['n_seeds']} two-pass seed(s) cleared all 5 gates "
            f"but <{thresholds.min_seeds_for_promotion} full seeds completed for multi-seed promotion)"
            if (fam_two_pass["n_seeds_all_pass"] > 0 and fam_two_pass["n_seeds"] < thresholds.min_seeds_for_promotion)
            else ""
        )
        verdict_code = "HONEST NULL RESULT"
        verdict_detail = (
            f"Multi-seed Stage-2 runs completed across {len(arm_summaries)} arm(s) "
            f"(Stage-2A single-pass: {fam_s2a['n_seeds_all_pass']}/{fam_s2a['n_seeds']} all-pass; "
            f"Stage-2B single-pass: {fam_s2b['n_seeds_all_pass']}/{fam_s2b['n_seeds']} all-pass; "
            f"Wave-4 Two-Pass Decoupled: {fam_two_pass['n_seeds_all_pass']}/{fam_two_pass['n_seeds']} all-pass{tp_pending_note}), "
            f"but NO arm met the >=2/3 all-5-gates + positive 95% CI literal /goal promotion bar."
        )

    # -----------------------------------------------------------------------
    # Section 1: Head-to-Head Comparison (Generative + Forced-Choice LL + Completion)
    # -----------------------------------------------------------------------
    lines: list[str] = [
        "# Stage 2 — HCPA Grounded Emergence Results",
        "",
        f"> **Scientific Verdict:** **`{verdict_code}`** — {verdict_detail}",
        "",
        "## 1. Head-to-Head Comparison (Zero-Shot Held-Out `{D, E, F, G}`)",
        "",
        "| Model / Method | Synth Gen. HCPA (Intact) | Synth Gen. Shuf (Δ) | Synth Forced-Choice LL (Intact / Δ) | Real Dev HCPA (Intact / Δ / FC) | Invar Consist. (Both OK) | Gen. Retention | Text `{D,E,F,G}` | Completion / Cutoff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _head_row(
        name: str,
        syn_in: SplitMetrics | None,
        syn_sh: SplitMetrics | None,
        real_in: SplitMetrics | None,
        real_sh: SplitMetrics | None,
        ret: RetentionMetrics | None,
        txt: TextLawMetrics | None,
    ) -> str:
        s_in_s = _fmt_pct(syn_in.hcpa, syn_in.hcpa_hits, syn_in.n_opposing_pairs) if syn_in else "—"
        if syn_in and syn_sh:
            s_sh_s = f"{_fmt_pct(syn_sh.hcpa, syn_sh.hcpa_hits, syn_sh.n_opposing_pairs)} ({_fmt_pp(syn_in.hcpa - syn_sh.hcpa)})"
        elif syn_sh:
            s_sh_s = _fmt_pct(syn_sh.hcpa, syn_sh.hcpa_hits, syn_sh.n_opposing_pairs)
        else:
            s_sh_s = "—"

        if syn_in and syn_in.fc_hcpa is not None:
            fc_in = _fmt_pct(syn_in.fc_hcpa, syn_in.fc_hcpa_hits, syn_in.n_opposing_pairs)
            fc_d = _fmt_pp(syn_in.fc_hcpa - syn_sh.fc_hcpa) if (syn_sh and syn_sh.fc_hcpa is not None) else "—"
            fc_s = f"{fc_in} ({fc_d})"
        else:
            fc_s = "—"

        if real_in and real_in.n_opposing_pairs > 0:
            r_base = _fmt_pct(real_in.hcpa, real_in.hcpa_hits, real_in.n_opposing_pairs)
            r_d = _fmt_pp(real_in.hcpa - real_sh.hcpa) if real_sh else "—"
            if real_in.fc_hcpa is not None:
                r_fc = f"FC {real_in.fc_hcpa*100:.1f}%"
                if real_sh and real_sh.fc_hcpa is not None:
                    r_fc += f" {_fmt_pp(real_in.fc_hcpa - real_sh.fc_hcpa)}"
                r_s = f"{r_base} ({r_d}; {r_fc})"
            else:
                r_s = f"{r_base} ({r_d})"
        else:
            r_s = "—"

        if syn_in and syn_in.invariance_consistency is not None:
            ic_s = f"{syn_in.invariance_consistency*100:.1f}%"
            if syn_in.invariance_both_correct is not None:
                ic_s += f" ({syn_in.invariance_both_correct*100:.1f}%)"
        else:
            ic_s = "—"

        ret_s = _fmt_pct(ret.acc, ret.hits, ret.n_items) if ret else "—"
        txt_s = _fmt_pct(txt.pair_acc, txt.pair_hits, txt.n_pairs) if txt else "—"
        if syn_in and syn_in.cutoff_rate is not None:
            comp = syn_in.completion_rate if syn_in.completion_rate is not None else (1.0 - syn_in.cutoff_rate)
            cc_s = f"{comp*100:.1f}% / {syn_in.cutoff_rate*100:.1f}%"
        else:
            cc_s = "—"
        return f"| {name} | {s_in_s} | {s_sh_s} | {fc_s} | {r_s} | {ic_s} | {ret_s} | {txt_s} | {cc_s} |"

    lines.append(
        _head_row(
            "**Frozen Multimodal Quark** (Stage-1 baseline)",
            frozen_syn_in,
            frozen_syn_sh,
            frozen_real_in,
            frozen_real_sh,
            frozen_ret,
            frozen_txt,
        )
    )
    lines.append(_format_plain_baseline_row(plain_raw))

    if best_s2a is not None:
        r2a, _ = best_s2a
        seed_tag = f"seed {r2a.seed}" if r2a.seed is not None else r2a.run_id
        lines.append(
            _head_row(
                f"**Best Stage-2A Joint LoRA** (single-pass, {seed_tag})",
                r2a.synth_intact,
                r2a.synth_shuffled,
                r2a.real_intact,
                r2a.real_shuffled,
                r2a.general_retention,
                r2a.text_law_knowledge,
            )
        )
    else:
        lines.append("| **Best Stage-2A Joint LoRA** (single-pass) | *pending* | — | — | — | — | — | — | — |")

    if best_s2b is not None:
        r2b, _ = best_s2b
        seed_tag = f"seed {r2b.seed}" if r2b.seed is not None else r2b.run_id
        lines.append(
            _head_row(
                f"**Best Stage-2B RLVR/GRPO** (single-pass, {seed_tag})",
                r2b.synth_intact,
                r2b.synth_shuffled,
                r2b.real_intact,
                r2b.real_shuffled,
                r2b.general_retention,
                r2b.text_law_knowledge,
            )
        )
    else:
        lines.append("| **Best Stage-2B RLVR/GRPO** (single-pass) | *pending* | — | — | — | — | — | — | — |")

    if best_two_pass is not None:
        rtp, _ = best_two_pass
        seed_tag = f"seed {rtp.seed}" if rtp.seed is not None else rtp.run_id
        lines.append(
            _head_row(
                f"**Best Wave-4 Two-Pass Adapter-Decoupled** (`{{A}}`-only LoRA → Frozen Quark, {seed_tag})",
                rtp.synth_intact,
                rtp.synth_shuffled,
                rtp.real_intact,
                rtp.real_shuffled,
                rtp.general_retention,
                rtp.text_law_knowledge,
            )
        )
    else:
        lines.append(
            "| **Best Wave-4 Two-Pass Adapter-Decoupled** (`{A}`-only LoRA → Frozen Quark) | *pending* | — | — | — | — | — | — | — |"
        )

    if modular_pair is not None:
        rmod, _ = modular_pair
        lines.append(
            _head_row(
                "**Modular `{A,B,C}` Reader → Typed Scalars → Frozen Quark** (external ceiling)",
                rmod.synth_intact,
                rmod.synth_shuffled,
                rmod.real_intact,
                rmod.real_shuffled,
                rmod.general_retention or frozen_ret,
                rmod.text_law_knowledge or frozen_txt,
            )
        )
    else:
        lines.append(
            "| **Modular `{A,B,C}` Reader → Typed Scalars → Frozen Quark** (external ceiling) | *pending* | — | — | — | — | — | — | — |"
        )

    if frozen_txt is not None:
        txt_cut = frozen_txt.cutoff_rate or 0.0
        txt_fc_s = _fmt_pct(frozen_txt.fc_pair_acc) if frozen_txt.fc_pair_acc is not None else "—"
        lines.append(
            f"| *Reference: Quark Text-Only on `{{D,E,F,G}}`* (`think=False`) | "
            f"**{frozen_txt.pair_acc*100:.1f}%** ({frozen_txt.pair_hits}/{frozen_txt.n_pairs}) | — | {txt_fc_s} | — | — | "
            f"{_fmt_pct(frozen_ret.acc, frozen_ret.hits, frozen_ret.n_items) if frozen_ret else '—'} | "
            f"{_fmt_pct(frozen_txt.pair_acc, frozen_txt.pair_hits, frozen_txt.n_pairs)} | "
            f"{(1.0 - txt_cut)*100:.1f}% / {txt_cut*100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "> **Protocol Separation Note (Wave 4):** Single-pass end-to-end runs (`Stage-2A Joint LoRA`, `Stage-2B RLVR/GRPO`), "
            "same-model two-pass adapter-decoupled runs (`eval_protocol = \"two_pass_adapter_decoupled\"`: Pass 1 `{A}`-only LoRA "
            "reads 7 dimensionless `Y/X` ratios from the continuous `512×384` image → Pass 2 `disable_adapter()` runs 100% pristine "
            "frozen Quark with zero `<image>` tokens on its own Pass-1 ratios), and the external Modular Ceiling (`{A,B,C}` MLP Reader → "
            "Typed Scalars → Frozen Quark) are always tracked in separate rows/families and never conflated.",
        ]
    )

    # -----------------------------------------------------------------------
    # Section 2: Per-Law {D, E, F, G} Breakdown (Generative + Forced-Choice)
    # -----------------------------------------------------------------------
    lines.extend(
        [
            "",
            "## 2. Per-Law `{D, E, F, G}` Breakdown (Synthetic Held-Out Split)",
            "",
            "| Held-Out Law | Model | Gen. Intact | Gen. Shuffled | Gen. Intact−Shuf | Forced-Choice Intact | Forced-Choice Δ |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )

    law_models: list[tuple[str, SplitMetrics | None, SplitMetrics | None]] = [
        ("Frozen Quark", frozen_syn_in, frozen_syn_sh),
    ]
    if best_s2a is not None:
        law_models.append(("Best Stage-2A LoRA", best_s2a[0].synth_intact, best_s2a[0].synth_shuffled))
    if best_s2b is not None:
        law_models.append(("Best Stage-2B GRPO", best_s2b[0].synth_intact, best_s2b[0].synth_shuffled))
    if best_two_pass is not None:
        law_models.append(("Best Two-Pass Decoupled", best_two_pass[0].synth_intact, best_two_pass[0].synth_shuffled))
    if modular_pair is not None:
        law_models.append(("Modular Ceiling", modular_pair[0].synth_intact, modular_pair[0].synth_shuffled))

    for law in HELDOUT_LAWS:
        for mlabel, m_in, m_sh in law_models:
            li = m_in.per_law_hcpa.get(law) if m_in else None
            ls = m_sh.per_law_hcpa.get(law) if m_sh else None
            in_s = _fmt_pct(li["acc"], li["hits"], li["total"]) if li else "—"
            sh_s = _fmt_pct(ls["acc"], ls["hits"], ls["total"]) if ls else "—"
            d_s = _fmt_pp(li["acc"] - ls["acc"]) if (li and ls) else "—"

            fci = m_in.fc_per_law_hcpa.get(law) if m_in else None
            fcs = m_sh.fc_per_law_hcpa.get(law) if m_sh else None
            fc_in_s = _fmt_pct(fci["acc"], fci["hits"], fci["total"]) if fci else "—"
            fc_d_s = _fmt_pp(fci["acc"] - fcs["acc"]) if (fci and fcs) else "—"
            lines.append(f"| `{law}` | {mlabel} | {in_s} | {sh_s} | {d_s} | {fc_in_s} | {fc_d_s} |")

    real_law_models: list[tuple[str, SplitMetrics | None, SplitMetrics | None]] = [
        ("Frozen Quark", frozen_real_in, frozen_real_sh),
    ]
    if best_s2a is not None and best_s2a[0].real_intact is not None:
        real_law_models.append(("Best Stage-2A LoRA", best_s2a[0].real_intact, best_s2a[0].real_shuffled))
    if best_s2b is not None and best_s2b[0].real_intact is not None:
        real_law_models.append(("Best Stage-2B GRPO", best_s2b[0].real_intact, best_s2b[0].real_shuffled))
    if best_two_pass is not None and best_two_pass[0].real_intact is not None:
        real_law_models.append(("Best Two-Pass Decoupled", best_two_pass[0].real_intact, best_two_pass[0].real_shuffled))
    if modular_pair is not None and modular_pair[0].real_intact is not None:
        real_law_models.append(("Modular Ceiling", modular_pair[0].real_intact, modular_pair[0].real_shuffled))

    if any(m_in and m_in.per_law_hcpa for _, m_in, _ in real_law_models):
        lines.extend(
            [
                "",
                "### Per-Law `{D, E, F, G}` Breakdown (Real Dev-Only DIII-D / MAST Split)",
                "",
                "> **Real-Dev Shortcut Ceiling Note (Codex F1):** On the real dev DIII-D / MAST `{D,E,F,G}` split, a "
                "zero-parameter `±n_e` single-channel sign heuristic reaches **`88.9%` on `E_alfven_speed`** and "
                "**`83.3%` on `F_greenwald_fraction`** due to empirical `n_e` covariation across real tokamak shots. "
                "Real-dev accuracy on `E`/`F` alone therefore cannot substitute for multi-channel synthetic `{D,E,F,G}` "
                "emergence (`G1`–`G4`, `>=3/4` laws beating shuffled by `>=+20 pp`).",
                "",
                "| Held-Out Law | Model | Real Intact | Real Shuffled | Real Intact−Shuf | Real FC Intact | Real FC Δ |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for law in HELDOUT_LAWS:
            for mlabel, m_in, m_sh in real_law_models:
                li = m_in.per_law_hcpa.get(law) if m_in else None
                ls = m_sh.per_law_hcpa.get(law) if m_sh else None
                if not li and not ls:
                    continue
                in_s = _fmt_pct(li["acc"], li["hits"], li["total"]) if li else "—"
                sh_s = _fmt_pct(ls["acc"], ls["hits"], ls["total"]) if ls else "—"
                d_s = _fmt_pp(li["acc"] - ls["acc"]) if (li and ls) else "—"
                fci = m_in.fc_per_law_hcpa.get(law) if m_in else None
                fcs = m_sh.fc_per_law_hcpa.get(law) if m_sh else None
                fc_in_s = _fmt_pct(fci["acc"], fci["hits"], fci["total"]) if fci else "—"
                fc_d_s = _fmt_pp(fci["acc"] - fcs["acc"]) if (fci and fcs) else "—"
                lines.append(f"| `{law}` | {mlabel} | {in_s} | {sh_s} | {d_s} | {fc_in_s} | {fc_d_s} |")

    # -----------------------------------------------------------------------
    # Section 3: Multi-Seed Promotion-Gate Table (Exact Stage-2 /goal Gates)
    # -----------------------------------------------------------------------
    lines.extend(
        [
            "",
            "## 3. Multi-Seed Evaluation & Exact Stage-2 `/goal` 5-Gate Promotion Matrix",
            "",
            "Gate definitions (literal Stage-2 `/goal` contract, E2 1-to-1 parity with `stage2_eval.py`; `--full` mode required for promotion):",
            "- **G1 (`gate1_shuffle_sensitivity`):** Synth `intact − shuffled >= +30.0 pp` (paired `CI95 low > 0`) AND `>= 3/4` held-out laws `{D,E,F,G}` beating shuffled by `>= +20.0 pp`.",
            f"- **G2 (`gate2_counterfactual_hcpa`):** Synth `HCPA >= 60.0%`, `delta_vs_frozen >= +5.0 pp` (`>={(frozen_synth_hcpa + thresholds.g2_min_gain_over_frozen)*100:.1f}%`), and `cutoff_rate < 10.0%` (strict).",
            "- **G3 (`gate3_general_retention`):** `GENERAL_RETENTION_SUITE >= 98.0%` (`>= 49/50`) AND `TEXT_LAW_KNOWLEDGE_SUITE >= 85.0%` (`>= 11/12`).",
            "- **G4 (`gate4_invariance`):** Invariance consistency `>= 80.0%` AND invariance both-correct `>= 50.0%` (blocks constant-choice degeneracy).",
            f"- **G5 (`gate5_real_dev_emergence`):** Real dev `HCPA >= Frozen Real + 20.0 pp` (`>={(frozen_real_hcpa + thresholds.g5_min_gain_over_frozen)*100:.1f}%`) AND real `intact − shuffled >= +20.0 pp` (paired `CI95 low > 0`).",
            "- *F14 Diagnostic Note (E2):* Forced-choice log-likelihood (`Synth FC (Δ)`, `Real FC`) is displayed prominently across all tables as an auxiliary diagnostic, NOT as a hard veto in `G1`/`G5`/promotion (0-CoT forced choice scores `0%` even on pure-text frozen Quark for multi-step `{D,E,F,G}` laws).",
            "",
            "| Family | Run / Seed | Synth Gen (Δ, Laws≥20pp) | Synth FC (Δ) | Real (Δ) | Gen. Ret. | Invar (Both) | Text `{D,E,F,G}` | G1 | G2 | G3 | G4 | G5 | ALL 5 |",
            "|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
    )

    all_gated_rows: list[tuple[str, EvalRunSummary, GateEvaluation]] = []
    for r, g in s2a_runs:
        all_gated_rows.append(("Stage-2A LoRA", r, g))
    for r, g in s2b_runs:
        all_gated_rows.append(("Stage-2B GRPO", r, g))
    for r, g in two_pass_runs:
        all_gated_rows.append(("Wave-4 Two-Pass Decoupled", r, g))
    if modular_pair is not None:
        all_gated_rows.append(("Modular Ceiling (ref)", modular_pair[0], modular_pair[1]))
    for r, g in ablation_runs:
        all_gated_rows.append(("Ablation", r, g))

    if all_gated_rows:
        for fam_lbl, r, g in all_gated_rows:
            mode_tag = " [fast-dev]" if r.mode != "full" else ""
            seed_s = (
                f"seed {r.seed} (`{r.run_id}`){mode_tag}"
                if r.seed is not None
                else f"`{r.run_id}`{mode_tag}"
            )
            s_cell = (
                f"{r.synth_intact.hcpa*100:.1f}% ({_fmt_pp(g.synth_delta)}, {g.n_laws_clearing_20pp}/4)"
                if r.synth_intact
                else "—"
            )
            fc_cell = (
                f"{r.synth_intact.fc_hcpa*100:.1f}% ({_fmt_pp(g.synth_fc_delta)})"
                if (r.synth_intact and r.synth_intact.fc_hcpa is not None)
                else "—"
            )
            r_cell = (
                f"{r.real_intact.hcpa*100:.1f}% ({_fmt_pp(g.real_delta)})"
                if (r.real_intact and r.real_intact.n_opposing_pairs > 0)
                else "—"
            )
            ret_cell = (
                f"{r.general_retention.acc*100:.1f}% ({r.general_retention.hits}/{r.general_retention.n_items})"
                if r.general_retention
                else "—"
            )
            if r.synth_intact and r.synth_intact.invariance_consistency is not None:
                inv_cell = f"{r.synth_intact.invariance_consistency*100:.1f}%"
                if r.synth_intact.invariance_both_correct is not None:
                    inv_cell += f" ({r.synth_intact.invariance_both_correct*100:.1f}%)"
            else:
                inv_cell = "—"
            txt_cell = (
                f"{r.text_law_knowledge.pair_acc*100:.1f}% ({r.text_law_knowledge.pair_hits}/{r.text_law_knowledge.n_pairs})"
                if r.text_law_knowledge
                else "—"
            )
            lines.append(
                f"| {fam_lbl} | {seed_s} | {s_cell} | {fc_cell} | {r_cell} | {ret_cell} | {inv_cell} | {txt_cell} | "
                f"{_fmt_flag(g.g1_pass)} | {_fmt_flag(g.g2_pass)} | {_fmt_flag(g.g3_pass)} | "
                f"{_fmt_flag(g.g4_pass)} | {_fmt_flag(g.g5_pass)} | {_fmt_flag(g.all_pass)} |"
            )
    else:
        lines.append("| *none* | *no Stage-2 eval JSONs discovered yet* | — | — | — | — | — | — | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "### Multi-Seed Aggregate Summary by Arm (Full-Mode Seeds: Mean ± SD, 95% t-CI)",
            "",
            "| Model Arm / Family | Seeds Passing All 5 | Synth Gen Intact | Synth Gen Δ (95% CI) | Synth FC Δ (95% CI) | Real Δ (95% CI) | Mean Cutoff | Mean Gen. Ret. | Promoted? |",
            "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    agg_rows = arm_summaries if arm_summaries else [fam_s2a, fam_s2b]
    for fam in agg_rows:
        if fam["n_seeds"] == 0:
            lines.append(f"| {fam['family']} | 0/0 | — | — | — | — | — | — | FAIL |")
            continue
        lines.append(
            f"| {fam['family']} | {fam['n_seeds_all_pass']}/{fam['n_seeds']} | "
            f"{_fmt_mean_sd_ci(fam['synth_intact_stats'], is_pp=False)} | "
            f"{_fmt_mean_sd_ci(fam['synth_delta_stats'], is_pp=True)} | "
            f"{_fmt_mean_sd_ci(fam['synth_fc_delta_stats'], is_pp=True)} | "
            f"{_fmt_mean_sd_ci(fam['real_delta_stats'], is_pp=True)} | "
            f"{_fmt_pct(fam['mean_cutoff_rate'])} | {_fmt_pct(fam['mean_general_retention'])} | "
            f"{_fmt_flag(fam['promoted'])} |"
        )

    # -----------------------------------------------------------------------
    # Section 4: Training & RLVR Optimization Diagnostics (train_lora + train_grpo)
    # -----------------------------------------------------------------------
    if train_logs_parsed:
        lines.extend(
            [
                "",
                "## 4. Training & RLVR Optimization Diagnostics",
                "",
                "| Log File | Stage | Seed | Steps | Peak VRAM (Alloc / Res) | Key Training Metrics |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for item in train_logs_parsed:
            d = item["data"]
            cfg_d = d.get("config") if isinstance(d.get("config"), dict) else {}
            tstats = d.get("training_stats") if isinstance(d.get("training_stats"), dict) else {}
            st = str(d.get("stage") or d.get("schema_version") or "train")
            sd = d.get("seed", cfg_d.get("seed", "—"))
            steps = (
                d.get("optimizer_steps_completed")
                or tstats.get("total_opt_steps")
                or d.get("steps_completed")
                or "—"
            )
            al, rs = _extract_vram(d)
            vram_s = f"{al:.2f} / {rs:.2f} GiB" if (al is not None and rs is not None) else "—"
            if "metrics_final_window" in d and isinstance(d["metrics_final_window"], dict):
                fw = d["metrics_final_window"]
                key_s = (
                    f"final_pair_r={fw.get('mean_pair_reward')}, pair_acc={fw.get('mean_pair_acc')}, "
                    f"kl={fw.get('mean_kl')}, cutoff={fw.get('mean_cutoff_rate')}"
                )
            elif tstats or isinstance(d.get("abc_val_metrics"), dict):
                parts: list[str] = []
                if tstats.get("final_train_loss") is not None:
                    parts.append(f"final_loss={tstats['final_train_loss']}")
                if isinstance(d.get("abc_val_metrics"), dict):
                    av = d["abc_val_metrics"]
                    if av.get("val_kind") == "readout_all7" or av.get("parse_rate_all7") is not None:
                        if av.get("parse_rate_all7") is not None:
                            parts.append(f"val_parse_all7={float(av['parse_rate_all7'])*100:.1f}%")
                        if av.get("mean_log_ratio_mae") is not None:
                            parts.append(f"val_logMAE={av['mean_log_ratio_mae']}")
                        if av.get("direction_acc") is not None:
                            parts.append(f"val_dir_acc={float(av['direction_acc'])*100:.2f}%")
                    else:
                        if av.get("item_acc") is not None:
                            parts.append(f"abc_val_item={av['item_acc']}")
                        if av.get("pair_acc") is not None:
                            parts.append(f"abc_val_pair={av['pair_acc']}")
                if tstats.get("elapsed_s") is not None:
                    parts.append(f"elapsed={tstats['elapsed_s']}s")
                key_s = ", ".join(parts) or "recorded"
            else:
                key_s = "recorded"
            lines.append(f"| `{Path(item['path']).name}` | `{st}` | {sd} | {steps} | {vram_s} | {key_s} |")

    # -----------------------------------------------------------------------
    # Section 5: GPU/VRAM, Snapshot & Dataset Provenance
    # -----------------------------------------------------------------------
    vf = s1_raw.get("vision_speed_fix") or {}
    snap = s1_raw.get("quark_snapshot") or {}
    s1_counts = s1_raw.get("dataset_counts") or {}
    s1_vram = s1_raw.get("vram_gib") or {}

    s1_manifest = (
        json.loads(stage1_manifest_path.read_text(encoding="utf-8"))
        if (stage1_manifest_path and stage1_manifest_path.exists())
        else None
    )
    s2_manifest = (
        json.loads(stage2_manifest_path.read_text(encoding="utf-8"))
        if (stage2_manifest_path and stage2_manifest_path.exists())
        else None
    )
    if stage1_manifest_path and stage1_manifest_path.exists():
        provenance_files.append(
            {"role": "stage1_manifest", "path": str(stage1_manifest_path), "sha256": sha256_file(stage1_manifest_path)}
        )
    if stage2_manifest_path and stage2_manifest_path.exists():
        provenance_files.append(
            {"role": "stage2_manifest", "path": str(stage2_manifest_path), "sha256": sha256_file(stage2_manifest_path)}
        )

    lines.extend(
        [
            "",
            "## 5. Provenance (Quark Snapshot, GPU/VRAM & Datasets)",
            "",
            f"- **Quark model snapshot:** `FirstPrinciplesLabs/quark` rev `{snap.get('revision', s1_raw.get('revision', 'unknown'))}` "
            f"(`{snap.get('shards_verified', '?')}/4` safetensors SHA-256 checksums verified).",
        ]
    )
    if vf:
        lines.append(
            f"- **Vision `Conv3d -> F.linear` patch:** `{vf.get('stock_conv3d_s')} s -> {vf.get('fixed_linear_s')} s` "
            f"(`{vf.get('speedup_x')}x` speedup, cosine sim `{vf.get('feature_cosine_sim')}`)."
        )
    if s1_vram:
        lines.append(
            f"- **Stage-1 Eval Peak VRAM:** `{s1_vram.get('allocated_peak', 0.0):.2f} GiB` allocated / "
            f"`{s1_vram.get('reserved_peak', 0.0):.2f} GiB` reserved."
        )
    for fam_lbl, r, _ in all_gated_rows:
        if r.vram_allocated_gib is not None or r.vram_reserved_gib is not None:
            al_s = f"{r.vram_allocated_gib:.2f}" if r.vram_allocated_gib is not None else "?"
            rs_s = f"{r.vram_reserved_gib:.2f}" if r.vram_reserved_gib is not None else "?"
            hw = r.extra_meta.get("hardware") or r.extra_meta.get("host")
            hw_note = f" [{hw}]" if hw else ""
            lines.append(
                f"- **{fam_lbl} (`{r.run_id}`){hw_note} Eval Peak VRAM:** `{al_s} GiB` allocated / `{rs_s} GiB` reserved."
            )

    sealed_flag = (
        s1_manifest.get("provenance", {}).get("sealed_mast_touched", False) if isinstance(s1_manifest, dict) else False
    )
    lines.append(
        f"- **Stage-1 Dataset Provenance:** train `{{A,B,C}}` = `{s1_counts.get('train_abc_items', '?')}` items; "
        f"held-out synth `{{D,E,F,G}}` = `{s1_counts.get('eval_defg_synth_items', '?')}` items; "
        f"held-out real dev `{{D,E,F,G}}` = `{s1_counts.get('eval_defg_real_dev_items', '?')}` items "
        f"(`sealed_mast_touched={sealed_flag}`)."
    )
    if isinstance(s2_manifest, dict):
        s2c = s2_manifest.get("counts", s2_manifest)
        lines.append(
            f"- **Stage-2 Dataset Manifest:** `{json.dumps(s2c, sort_keys=True)}` "
            f"(strictly `{{A,B,C}}` + disjoint text replay; zero `{{D,E,F,G}}` / `eval_unseen_*` / `GENERAL_RETENTION_SUITE` overlap)."
        )
    if two_pass_runs:
        for tp_r, _ in two_pass_runs:
            tpc = tp_r.extra_meta.get("two_pass_config")
            p1_syn = (
                f"synth Pass-1 all7_parse=`{tp_r.synth_intact.pass1_all7_parse_rate*100:.1f}%`, "
                f"Pass-1 cutoff=`{(tp_r.synth_intact.pass1_cutoff_rate or 0.0)*100:.1f}%`"
                if (tp_r.synth_intact and tp_r.synth_intact.pass1_all7_parse_rate is not None)
                else "Pass-1 metrics recorded"
            )
            p1_real = (
                f", real Pass-1 all7_parse=`{tp_r.real_intact.pass1_all7_parse_rate*100:.1f}%`"
                if (tp_r.real_intact and tp_r.real_intact.pass1_all7_parse_rate is not None)
                else ""
            )
            cfg_note = (
                f" (Pass1 `{tpc.get('pass1_max_new_tokens')}` tok, Pass2 `{tpc.get('pass2_max_new_tokens')}` tok, "
                f"text_suites_adapter_disabled=`{tpc.get('text_suites_adapter_disabled')}`)"
                if isinstance(tpc, dict)
                else ""
            )
            lines.append(
                f"- **Wave-4 Two-Pass Provenance (`{tp_r.run_id}`, `eval_protocol={tp_r.eval_protocol}`):** "
                f"{p1_syn}{p1_real}{cfg_note}."
            )
    if modular_pair is not None:
        em = modular_pair[0].extra_meta
        if "reader_metrics" in em:
            lines.append(f"- **Modular Visual Reader (`{{A,B,C}}`-trained):** `{json.dumps(em['reader_metrics'], sort_keys=True)}`.")
        if isinstance(em.get("reader_plus_exact_physics_synth"), dict):
            rp = em["reader_plus_exact_physics_synth"]
            lines.append(
                f"- **Modular Reader + Exact Physics Formula Diagnostic (synth):** "
                f"HCPA `{float(rp.get('hcpa', 0.0))*100:.1f}%`, mean scalar MAPE `{rp.get('reader_mean_mape_pct')}%`."
            )

    lines.extend(
        [
            "",
            "### Primary Input JSON Checksums (Zero Hand-Typed Numbers Audit Trail)",
            "",
            "| Role | File | SHA-256 (16-hex) |",
            "|---|---|---|",
        ]
    )
    for pf in provenance_files:
        lines.append(f"| `{pf['role']}` | `{pf['path']}` | `{pf['sha256'][:16]}` |")

    # -----------------------------------------------------------------------
    # Section 6: Honest Scientific Verdict & Mechanistic Failure Diagnostics
    # -----------------------------------------------------------------------
    lines.extend(
        [
            "",
            "## 6. Honest Scientific Verdict & Failure Diagnostics",
            "",
            f"- **Verdict:** **`{verdict_code}`**",
            f"- **Summary:** {verdict_detail}",
        ]
    )

    diagnostics: list[str] = []
    best_e2e = _select_best_run(s2a_runs + s2b_runs)
    if best_e2e is not None:
        be_r, be_g = best_e2e
        if be_r.synth_intact is not None and frozen_syn_in.cutoff_rate is not None and be_r.synth_intact.cutoff_rate is not None:
            diagnostics.append(
                f"**Completion vs. Cutoff wall (F14):** Frozen Quark suffered `{frozen_syn_in.cutoff_rate*100:.1f}%` cutoffs "
                f"(`{(1.0-frozen_syn_in.cutoff_rate)*100:.1f}%` completion) on synthetic `{{D,E,F,G}}`; "
                f"best Stage-2 end-to-end run (`{be_r.run_id}`) achieved `{be_r.synth_intact.cutoff_rate*100:.1f}%` cutoffs "
                f"(`{(1.0-be_r.synth_intact.cutoff_rate)*100:.1f}%` completion)."
            )
        if be_r.synth_intact is not None and be_r.synth_shuffled is not None and be_g.synth_delta is not None:
            fc_part = ""
            if be_r.synth_intact.fc_hcpa is not None and be_g.synth_fc_delta is not None:
                fc_part = (
                    f" Auxiliary 0-CoT forced-choice log-likelihood HCPA (diagnostic only) was "
                    f"`{be_r.synth_intact.fc_hcpa*100:.1f}%` (intact−shuffled Δ = `{be_g.synth_fc_delta*100:+.1f} pp`)."
                )
            if be_g.synth_delta < thresholds.g1_min_intact_minus_shuffled:
                diagnostics.append(
                    f"**Completion/formatting-only vs. grounded reading diagnostic (single-pass):** Best single-pass end-to-end run scored "
                    f"`{be_r.synth_intact.hcpa*100:.1f}%` generative intact vs. `{be_r.synth_shuffled.hcpa*100:.1f}%` shuffled "
                    f"(Δ = `{be_g.synth_delta*100:+.1f} pp`; `{be_g.n_laws_clearing_20pp}/4` laws `>=+20 pp`).{fc_part} "
                    f"Falling short of the `+30 pp` /goal emergence bar indicates that raw "
                    f"HCPA gains over Frozen Quark (`{frozen_synth_hcpa*100:.1f}%`) reflect shorter formatting/higher "
                    f"completion rather than full grounded physical channel transfer into held-out `{{D,E,F,G}}` equations."
                )
            else:
                diagnostics.append(
                    f"**Grounded reading signal (single-pass):** Best single-pass end-to-end run achieved `{be_r.synth_intact.hcpa*100:.1f}%` generative intact vs. "
                    f"`{be_r.synth_shuffled.hcpa*100:.1f}%` shuffled (Δ = `{be_g.synth_delta*100:+.1f} pp`, "
                    f"`{be_g.n_laws_clearing_20pp}/4` laws `>=+20 pp`).{fc_part}"
                )

        failed_gates = [
            f"{gk} ({be_g.reasons[gk]})"
            for gk, passed in (
                ("G1", be_g.g1_pass),
                ("G2", be_g.g2_pass),
                ("G3", be_g.g3_pass),
                ("G4", be_g.g4_pass),
                ("G5", be_g.g5_pass),
            )
            if not passed
        ]
        if failed_gates:
            diagnostics.append("**Failed `/goal` gates on best single-pass end-to-end run:** " + "; ".join(failed_gates) + ".")
        else:
            diagnostics.append(
                f"**All 5 `/goal` gates PASSED on best single-pass end-to-end run (`{be_r.run_id}`):** "
                + "; ".join(be_g.reasons.values())
                + "."
            )

        if modular_pair is not None and modular_pair[0].synth_intact is not None and be_r.synth_intact is not None:
            m_hcpa = modular_pair[0].synth_intact.hcpa
            e2e_hcpa = be_r.synth_intact.hcpa
            gap = m_hcpa - e2e_hcpa
            diagnostics.append(
                f"**Single-pass End-to-End vs. External Modular Ceiling (`{{A,B,C}}` Reader → Typed Scalars → Frozen Quark):** "
                f"Modular ceiling scored `{m_hcpa*100:.1f}%` vs. best single-pass end-to-end `{e2e_hcpa*100:.1f}%` "
                f"(ceiling gap = `{gap*100:+.1f} pp`). "
                + (
                    "This large positive ceiling gap isolates the bottleneck to cross-modal latent-space transfer "
                    "into frozen equation circuits rather than insufficient visual signal or missing text-equation knowledge."
                    if gap >= 0.15
                    else "Single-pass end-to-end multimodal transfer approaches or matches the explicit typed-scalar modular ceiling."
                )
            )
    else:
        diagnostics.append(
            "No single-pass Stage-2A or Stage-2B evaluation JSONs were present at report generation time; rerun `hcpa/stage2_report.py` once Stage-2 evals complete."
        )

    if best_two_pass is not None:
        tp_r, tp_g = best_two_pass
        if tp_r.synth_intact is not None and tp_r.synth_shuffled is not None and tp_g.synth_delta is not None:
            e2e_cmp = ""
            if best_e2e is not None and best_e2e[0].synth_intact is not None:
                e2e_cmp = (
                    f" vs. best single-pass `{best_e2e[0].synth_intact.hcpa*100:.1f}%` "
                    f"(two-pass minus single-pass = `{(tp_r.synth_intact.hcpa - best_e2e[0].synth_intact.hcpa)*100:+.1f} pp`)"
                )
            diagnostics.append(
                f"**Wave-4 Same-Model Two-Pass Adapter-Decoupled (`{tp_r.run_id}`, `eval_protocol={tp_r.eval_protocol}`):** "
                f"Scored `{tp_r.synth_intact.hcpa*100:.1f}%` synth intact vs. `{tp_r.synth_shuffled.hcpa*100:.1f}%` shuffled "
                f"(Δ = `{tp_g.synth_delta*100:+.1f} pp`, `{tp_g.n_laws_clearing_20pp}/4` laws `>=+20 pp`, "
                f"ALL 5 = `{'PASS' if tp_g.all_pass else 'FAIL'}`){e2e_cmp}. "
                f"Reported strictly separately from single-pass end-to-end runs and external modular baselines."
            )

    diagnostics.append(
        "**Real-Dev `±n_e` Shortcut Ceiling Transparency (Codex F1):** On the real dev DIII-D/MAST `{D,E,F,G}` split, "
        "a zero-parameter `±n_e` sign heuristic reaches `88.9%` on `E_alfven_speed` and `83.3%` on `F_greenwald_fraction`; "
        "claims of grounded law transfer therefore require clearing synthetic `G1`–`G4` across `>=3/4` laws in addition to `G5`."
    )

    for diag in diagnostics:
        lines.append(f"- {diag}")
    lines.append("")

    summary_payload: dict[str, Any] = {
        "verdict": verdict_code,
        "verdict_detail": verdict_detail,
        "thresholds": asdict(thresholds),
        "stage2a_family": fam_s2a,
        "stage2b_family": fam_s2b,
        "two_pass_family": fam_two_pass,
        "arm_summaries": arm_summaries,
        "e2e_arm_summaries": e2e_arm_summaries,
        "two_pass_arm_summaries": two_pass_arm_summaries,
        "modular_ceiling": (
            {
                "run_id": modular_pair[0].run_id,
                "synth_intact_hcpa": modular_pair[0].synth_intact.hcpa if modular_pair[0].synth_intact else None,
                "gates": asdict(modular_pair[1]),
            }
            if modular_pair
            else None
        ),
        "runs": [
            {
                "family": fam_lbl,
                "run_id": r.run_id,
                "seed": r.seed,
                "mode": r.mode,
                "eval_protocol": r.eval_protocol,
                "source_path": r.source_path,
                "source_sha256": r.source_sha256,
                "gates": asdict(g),
            }
            for fam_lbl, r, g in all_gated_rows
        ],
        "diagnostics": diagnostics,
        "provenance_files": provenance_files,
    }
    return "\n".join(lines), summary_payload


# ---------------------------------------------------------------------------
# Dry-run CPU self-test using EXACT `hcpa_stage2_eval_v2` schema (incl. fractional multi-shuffle!)
# ---------------------------------------------------------------------------
def _make_mock_stage2_eval_v2(
    label: str,
    stage: str,
    seed: int,
    synth_hits_by_law: list[int],
    synth_shuf_hits_by_law: list[float],
    synth_fc_hits_by_law: list[int],
    synth_fc_shuf_hits_by_law: list[float],
    real_hits: int,
    real_shuf_hits: float,
    real_fc_hits: int,
    real_fc_shuf_hits: float,
    invar_consist: float,
    invar_both_ok: float,
    ret_hits: int,
    txt_pair_hits: int,
    cutoff_rate: float,
    mode: str = "full",
    eval_protocol: str = "single_pass",
) -> dict[str, Any]:
    def _per_law_from_list(hits_list: Sequence[float], total_per_law: int) -> dict[str, dict[str, Any]]:
        return {
            law: {
                "hits": round(float(h), 2),
                "total": total_per_law,
                "acc": round(float(h) / max(total_per_law, 1), 4),
            }
            for law, h in zip(HELDOUT_LAWS, hits_list)
        }

    syn_h = sum(synth_hits_by_law)
    syn_sh_h = round(sum(synth_shuf_hits_by_law), 2)
    syn_fc_h = sum(synth_fc_hits_by_law)
    syn_fc_sh_h = round(sum(synth_fc_shuf_hits_by_law), 2)

    syn_in_hcpa = round(syn_h / 48.0, 4)
    syn_sh_hcpa = round(syn_sh_h / 48.0, 4)
    syn_fc_in_hcpa = round(syn_fc_h / 48.0, 4)
    syn_fc_sh_hcpa = round(syn_fc_sh_h / 48.0, 4)
    real_in_hcpa = round(real_hits / 26.0, 4)
    real_sh_hcpa = round(real_shuf_hits / 26.0, 4)

    syn_delta = round(syn_in_hcpa - syn_sh_hcpa, 4)
    real_delta = round(real_in_hcpa - real_sh_hcpa, 4)

    return {
        "schema_version": "hcpa_stage2_eval_v2",
        "metadata": {
            "label": label,
            "stage": stage,
            "eval_protocol": eval_protocol,
            "adapter_dir": f"/tmp/mock/{label}",
            "seed": seed,
            "mode": mode,
            "elapsed_s": 42.5,
        },
        "synth_intact": {
            "n_items": 144,
            "n_parsed": int(round(144 * (1.0 - cutoff_rate))),
            "item_acc": round(min(1.0, syn_in_hcpa * 0.5 + 0.5), 4),
            "n_opposing_pairs": 48,
            "hcpa_hits": syn_h,
            "hcpa": syn_in_hcpa,
            "per_law_hcpa": _per_law_from_list(synth_hits_by_law, 12),
            "fc_hcpa_hits": syn_fc_h,
            "fc_hcpa": syn_fc_in_hcpa,
            "fc_item_acc": round(min(1.0, syn_fc_in_hcpa * 0.5 + 0.5), 4),
            "fc_per_law_hcpa": _per_law_from_list(synth_fc_hits_by_law, 12),
            "n_invariance_pairs": 24,
            "invariance_consistency": invar_consist,
            "invariance_both_correct": invar_both_ok,
            "cutoff_count": int(round(144 * cutoff_rate)),
            "cutoff_rate": cutoff_rate,
            "completion_rate": round(1.0 - cutoff_rate, 4),
        },
        "synth_shuffled": {
            "n_items": 144,
            "n_parsed": round(144 * (1.0 - cutoff_rate), 2),
            "item_acc": 0.5,
            "n_opposing_pairs": 48,
            "hcpa_hits": syn_sh_h,
            "hcpa": syn_sh_hcpa,
            "hcpa_std_across_seeds": 0.02,
            "per_seed_hcpa": [syn_sh_hcpa, syn_sh_hcpa, syn_sh_hcpa],
            "per_law_hcpa": _per_law_from_list(synth_shuf_hits_by_law, 12),
            "fc_hcpa_hits": syn_fc_sh_h,
            "fc_hcpa": syn_fc_sh_hcpa,
            "fc_hcpa_std_across_seeds": 0.02,
            "fc_per_law_hcpa": _per_law_from_list(synth_fc_shuf_hits_by_law, 12),
            "n_invariance_pairs": 24,
            "invariance_consistency": 0.5,
            "invariance_both_correct": 0.25,
            "cutoff_count": round(144 * cutoff_rate, 2),
            "cutoff_rate": cutoff_rate,
            "completion_rate": round(1.0 - cutoff_rate, 4),
            "shuffle_protocol": {"n_seeds": 3, "within_law": True, "pair_disjoint": True},
        },
        "real_dev_intact": {
            "n_items": 52,
            "n_parsed": int(round(52 * (1.0 - cutoff_rate))),
            "n_opposing_pairs": 26,
            "hcpa_hits": real_hits,
            "hcpa": real_in_hcpa,
            "fc_hcpa_hits": real_fc_hits,
            "fc_hcpa": round(real_fc_hits / 26.0, 4),
            "per_law_hcpa": _per_law_from_list([real_hits // 4] * 4, 6),
            "fc_per_law_hcpa": _per_law_from_list([real_fc_hits // 4] * 4, 6),
            "cutoff_count": int(round(52 * cutoff_rate)),
            "cutoff_rate": cutoff_rate,
            "completion_rate": round(1.0 - cutoff_rate, 4),
        },
        "real_dev_shuffled": {
            "n_items": 52,
            "n_parsed": round(52 * (1.0 - cutoff_rate), 2),
            "n_opposing_pairs": 26,
            "hcpa_hits": real_shuf_hits,
            "hcpa": real_sh_hcpa,
            "fc_hcpa_hits": real_fc_shuf_hits,
            "fc_hcpa": round(real_fc_shuf_hits / 26.0, 4),
            "per_law_hcpa": _per_law_from_list([real_shuf_hits / 4.0] * 4, 6),
            "fc_per_law_hcpa": _per_law_from_list([real_fc_shuf_hits / 4.0] * 4, 6),
            "cutoff_count": round(52 * cutoff_rate, 2),
            "cutoff_rate": cutoff_rate,
            "completion_rate": round(1.0 - cutoff_rate, 4),
            "shuffle_protocol": {"n_seeds": 3, "within_law": True, "pair_disjoint": True},
        },
        "general_retention": {"n_items": 50, "hits": ret_hits, "acc": round(ret_hits / 50.0, 4), "cutoff_rate": 0.0},
        "text_law_knowledge": {
            "n_pairs": 12,
            "pair_hits": txt_pair_hits,
            "pair_acc": round(txt_pair_hits / 12.0, 4),
            "n_items": 24,
            "item_hits": min(24, txt_pair_hits * 2),
            "item_acc": round(min(24, txt_pair_hits * 2) / 24.0, 4),
            "fc_pair_acc": round(txt_pair_hits / 12.0, 4),
            "cutoff_rate": 0.0,
        },
        "deltas": {
            "synth_intact_minus_shuffled": syn_delta,
            "synth_intact_minus_shuffled_ci95": [round(syn_delta - 0.10, 4), round(syn_delta + 0.10, 4)],
            "real_dev_intact_minus_shuffled": real_delta,
            "real_dev_intact_minus_shuffled_ci95": [round(real_delta - 0.12, 4), round(real_delta + 0.12, 4)],
        },
        "vram_gib": {"allocated_peak": 19.42, "reserved_peak": 20.15},
    }


def run_dry_run_self_test(stage1_path: Path | None = None) -> dict[str, Any]:
    """Verify report rendering on exact `hcpa_stage2_eval_v2` schema (Emergence, Honest Null, Pending)."""
    real_s1 = stage1_path or (DEFAULT_RESULTS_DIR / "stage1_baselines.json")
    if not real_s1.exists():
        raise FileNotFoundError(f"Expected Stage-1 baseline JSON for dry-run self-test: {real_s1}")

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)

        # Scenario A: Emergence Confirmed clearing ALL Stage-2 /goal bars across 3/3 full seeds
        # (synth >= 60%, intact-shuf >= +30 pp, >=3/4 laws >= +20 pp, real >= +20 pp, invar >= 80%/50%, ret >= 98%, text >= 85%, cutoff < 10%)
        sc_a = td / "scenario_emergence"
        sc_a.mkdir()
        s2a_a: list[Path] = []
        s2b_a: list[Path] = []
        for seed, bump in [(42, 0), (43, 1), (44, 0)]:
            p_a = sc_a / f"stage2a_lora_seed{seed}_eval.json"
            p_a.write_text(
                json.dumps(
                    _make_mock_stage2_eval_v2(
                        f"lora_s{seed}", "stage2a_lora", seed,
                        synth_hits_by_law=[9 + bump, 8, 8, 7],  # 32-33/48 = 66.7%-68.8%
                        synth_shuf_hits_by_law=[3.33, 2.67, 3.0, 2.67],  # 11.67/48 = 24.3% (fractional float!)
                        synth_fc_hits_by_law=[9, 9, 8, 8],
                        synth_fc_shuf_hits_by_law=[3.0, 3.0, 3.0, 3.0],
                        real_hits=15 + bump,  # 57.7%-61.5%
                        real_shuf_hits=6.33,  # 24.3% -> delta >= +33 pp
                        real_fc_hits=16,
                        real_fc_shuf_hits=6.0,
                        invar_consist=0.875,
                        invar_both_ok=0.625,
                        ret_hits=49,
                        txt_pair_hits=11,  # 91.7% >= 85%
                        cutoff_rate=0.04,  # < 10%
                    )
                ),
                encoding="utf-8",
            )
            s2a_a.append(p_a)

            p_b = sc_a / f"stage2b_grpo_seed{seed}_eval.json"
            p_b.write_text(
                json.dumps(
                    _make_mock_stage2_eval_v2(
                        f"grpo_s{seed}", "stage2b_grpo", seed,
                        synth_hits_by_law=[10, 9 + bump, 9, 9],  # 37-38/48 = 77.1%-79.2%
                        synth_shuf_hits_by_law=[3.33, 2.67, 3.0, 2.67],  # 11.67/48 = 24.3%
                        synth_fc_hits_by_law=[10, 9, 9, 9],
                        synth_fc_shuf_hits_by_law=[3.0, 3.0, 3.0, 3.0],
                        real_hits=18 + bump,  # 69.2%-73.1%
                        real_shuf_hits=6.33,
                        real_fc_hits=18,
                        real_fc_shuf_hits=6.0,
                        invar_consist=0.9167,
                        invar_both_ok=0.75,
                        ret_hits=50,
                        txt_pair_hits=11,
                        cutoff_rate=0.02,
                    )
                ),
                encoding="utf-8",
            )
            s2b_a.append(p_b)

        p_mod_a = sc_a / "modular_ceiling_eval.json"
        p_mod_a.write_text(
            json.dumps(
                _make_mock_stage2_eval_v2(
                    "modular_ceiling", "modular_ceiling", 42,
                    synth_hits_by_law=[11, 11, 10, 10],
                    synth_shuf_hits_by_law=[3.0, 3.0, 3.0, 3.0],
                    synth_fc_hits_by_law=[11, 11, 10, 10],
                    synth_fc_shuf_hits_by_law=[3.0, 3.0, 3.0, 3.0],
                    real_hits=21,
                    real_shuf_hits=6.0,
                    real_fc_hits=21,
                    real_fc_shuf_hits=6.0,
                    invar_consist=0.9583,
                    invar_both_ok=0.875,
                    ret_hits=50,
                    txt_pair_hits=11,
                    cutoff_rate=0.02,
                )
            ),
            encoding="utf-8",
        )
        # Verify auto-discovery infers stage from metadata.stage cleanly
        disc = discover_result_files(sc_a, stage1_json=real_s1)
        assert len(disc["stage2a_jsons"]) == 3 and len(disc["stage2b_jsons"]) == 3 and disc["modular_json"] == p_mod_a

        md_a, sum_a = build_stage2_report(
            stage1_path=real_s1,
            stage2a_paths=s2a_a,
            stage2b_paths=s2b_a,
            modular_path=p_mod_a,
            stage1_manifest_path=DEFAULT_STAGE1_MANIFEST if DEFAULT_STAGE1_MANIFEST.exists() else None,
        )
        assert sum_a["verdict"] == "EMERGENCE CONFIRMED", sum_a
        assert sum_a["stage2a_family"]["n_seeds_all_pass"] == 3
        assert sum_a["stage2b_family"]["n_seeds_all_pass"] == 3
        # Verify fractional multi-shuffle count (11.7/48, 24.3%) was NOT truncated to 11/48 (22.9%)!
        assert "24.3% (11.7/48)" in md_a, "Fractional multi-seed shuffle precision lost!"
        assert "Unsupported interface (N/A)" in md_a
        assert "Forced-Choice" in md_a

        # Scenario B: Honest Null Result (weak +15pp below /goal +30pp bar, F14 flat FC trap, hijack trap)
        sc_b = td / "scenario_null"
        sc_b.mkdir()
        s2a_b: list[Path] = []
        s2b_b: list[Path] = []
        for seed in (42, 43, 44):
            # Formatting-only trap: 25% vs 25%
            p_a = sc_b / f"stage2a_lora_seed{seed}_eval.json"
            p_a.write_text(
                json.dumps(
                    _make_mock_stage2_eval_v2(
                        f"lora_trap_s{seed}", "stage2a_lora", seed,
                        [3, 3, 3, 3], [3.0, 3.0, 3.0, 3.0], [3, 3, 3, 3], [3.0, 3.0, 3.0, 3.0],
                        6, 6.0, 6, 6.0, 0.95, 0.25, 49, 11, 0.0,
                    )
                ),
                encoding="utf-8",
            )
            s2a_b.append(p_a)

            # High generative on only 2/4 laws + flat forced-choice + low retention (40/50) -> MUST FAIL G1/G3/G5
            p_b = sc_b / f"stage2b_grpo_seed{seed}_eval.json"
            p_b.write_text(
                json.dumps(
                    _make_mock_stage2_eval_v2(
                        f"grpo_trap_s{seed}", "stage2b_grpo", seed,
                        [10, 10, 4, 4], [3.0, 3.0, 3.0, 3.0], [3, 3, 3, 3], [3.0, 3.0, 3.0, 3.0],
                        12, 6.0, 6, 6.0, 0.75, 0.40, 40, 9, 0.12,
                    )
                ),
                encoding="utf-8",
            )
            s2b_b.append(p_b)

        md_b, sum_b = build_stage2_report(
            stage1_path=real_s1,
            stage2a_paths=s2a_b,
            stage2b_paths=s2b_b,
            modular_path=p_mod_a,
        )
        assert sum_b["verdict"] == "HONEST NULL RESULT", sum_b
        assert sum_b["stage2a_family"]["n_seeds_all_pass"] == 0
        assert sum_b["stage2b_family"]["n_seeds_all_pass"] == 0
        for row in sum_b["runs"]:
            if row["family"] in ("Stage-2A LoRA", "Stage-2B GRPO"):
                assert row["gates"]["g1_pass"] is False
                assert row["gates"]["all_pass"] is False

        # Also verify fast_dev mode can NEVER pass all_pass even with perfect metrics
        p_fast = sc_b / "stage2a_lora_fastdev_seed99_eval.json"
        p_fast.write_text(
            json.dumps(
                _make_mock_stage2_eval_v2(
                    "lora_fastdev", "stage2a_lora", 99,
                    [11, 11, 11, 11], [2.0, 2.0, 2.0, 2.0], [11, 11, 11, 11], [2.0, 2.0, 2.0, 2.0],
                    22, 4.0, 22, 4.0, 0.95, 0.90, 50, 12, 0.0, mode="fast_dev",
                )
            ),
            encoding="utf-8",
        )
        fast_run = normalize_eval_json(p_fast)
        fast_gate = evaluate_promotion_gates(fast_run, 0.0833, 0.0)
        assert fast_gate.all_pass_raw is True and fast_gate.all_pass is False, "fast_dev must NEVER pass promotion!"

        # Verify E2: 0-CoT forced-choice = 0% (flat FC delta = 0 pp) MUST NOT veto G1/G5/promotion when all 5 literal /goal gates pass!
        sc_e2 = td / "scenario_e2_and_two_pass"
        sc_e2.mkdir()
        tp_files: list[Path] = []
        for seed, bump in [(101, 0), (202, 1), (303, 0)]:
            p_tp = sc_e2 / f"eval_w4_readout_lora_s{seed}.json"
            p_tp.write_text(
                json.dumps(
                    _make_mock_stage2_eval_v2(
                        f"w4_readout_s{seed}",
                        "stage2a_lora",  # Even if stage says stage2a_lora, eval_protocol MUST route it to two_pass_decoupled!
                        seed,
                        synth_hits_by_law=[9 + bump, 9, 8, 8],  # 34-35/48 = 70.8%-72.9%
                        synth_shuf_hits_by_law=[3.0, 3.0, 3.0, 3.0],  # 12/48 = 25.0% -> delta >= +45.8 pp
                        synth_fc_hits_by_law=[0, 0, 0, 0],  # 0-CoT forced-choice = 0% (E2 diagnostic only!)
                        synth_fc_shuf_hits_by_law=[0.0, 0.0, 0.0, 0.0],
                        real_hits=16 + bump,  # 61.5%-65.4%
                        real_shuf_hits=6.0,
                        real_fc_hits=0,
                        real_fc_shuf_hits=0.0,
                        invar_consist=0.9167,
                        invar_both_ok=0.75,
                        ret_hits=50,
                        txt_pair_hits=11,
                        cutoff_rate=0.02,
                        eval_protocol="two_pass_adapter_decoupled",
                    )
                ),
                encoding="utf-8",
            )
            tp_files.append(p_tp)

        disc_e2 = discover_result_files(sc_e2, stage1_json=real_s1)
        assert len(disc_e2["two_pass_jsons"]) == 3 and len(disc_e2["stage2a_jsons"]) == 0, (
            f"two_pass_adapter_decoupled was conflated into stage2a_jsons: {disc_e2}"
        )

        # Pair single-pass null (s2a_b) with winning Wave-4 two-pass decoupled (tp_files):
        # MUST NOT report single-pass EMERGENCE CONFIRMED; MUST distinguish TWO-PASS ADAPTER-DECOUPLED!
        md_tp, sum_tp = build_stage2_report(
            stage1_path=real_s1,
            stage2a_paths=s2a_b,
            stage2b_paths=[],
            two_pass_paths=tp_files,
            modular_path=p_mod_a,
        )
        assert sum_tp["verdict"] == "TWO-PASS ADAPTER-DECOUPLED EMERGENCE CONFIRMED (SINGLE-PASS NULL)", sum_tp["verdict"]
        assert sum_tp["two_pass_family"]["n_seeds_all_pass"] == 3, (
            f"E2 failed: 0% forced-choice vetoed two-pass promotion: {sum_tp['two_pass_family']}"
        )
        assert sum_tp["two_pass_family"]["promoted"] is True
        assert sum_tp["stage2a_family"]["n_seeds_all_pass"] == 0
        assert "Best Wave-4 Two-Pass Adapter-Decoupled" in md_tp
        assert "88.9%" in md_tp and "83.3%" in md_tp and "Codex F1" in md_tp

        # Scenario C: Stage-1-only pending guard (zero hard-coded Stage-1 numbers)
        md_c, sum_c = build_stage2_report(stage1_path=real_s1, stage2a_paths=[], stage2b_paths=[])
        assert sum_c["verdict"] == "INCOMPLETE / PENDING MULTI-SEED EVALS"
        s1_live = json.loads(real_s1.read_text(encoding="utf-8"))
        syn_live = _parse_split_metrics(s1_live["frozen_quark_synth_intact"])
        assert syn_live is not None
        expected_s1_cell = _fmt_pct(syn_live.hcpa, syn_live.hcpa_hits, syn_live.n_opposing_pairs)
        assert expected_s1_cell in md_c, f"Expected live Stage-1 cell {expected_s1_cell!r} in report"

        # Verify exact Markdown table column parity across EVERY table in all 4 reports
        for name_md, md_text in (("emergence", md_a), ("null", md_b), ("two_pass_e2", md_tp), ("pending", md_c)):
            expected_cols: int | None = None
            for ln in md_text.splitlines():
                if ln.startswith("|") and ln.endswith("|"):
                    n_cols = ln.count("|") - 1
                    if expected_cols is None:
                        expected_cols = n_cols
                    else:
                        assert n_cols == expected_cols, (
                            f"Markdown table column mismatch in {name_md}: expected {expected_cols}, got {n_cols} on {ln!r}"
                        )
                else:
                    expected_cols = None

    return {
        "status": "PASS",
        "scenarios_verified": [
            "emergence_confirmed_3seeds_goal_gates_v2_schema",
            "honest_null_and_2of4_law_traps",
            "e2_fc_diagnostic_only_and_wave4_two_pass_decoupled_separation",
            "real_dev_f1_shortcut_ceiling_note",
            "stage1_only_pending_guard_and_f9_plain_baseline",
            "fractional_multi_shuffle_precision_and_table_column_parity",
        ],
        "emergence_md_lines": len(md_a.splitlines()),
        "null_md_lines": len(md_b.splitlines()),
        "two_pass_md_lines": len(md_tp.splitlines()),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Render STAGE2_RESULTS.md strictly from primary JSON results."
    )
    p.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--out-md", type=str, default=str(DEFAULT_REPORT_MD))
    p.add_argument("--out-summary-json", type=str, default="", help="Optional path to emit machine-readable summary JSON.")
    p.add_argument("--stage1-json", type=str, default="", help="Override path to stage1_baselines.json.")
    p.add_argument("--stage2a-jsons", nargs="*", default=None, help="Explicit Stage-2A LoRA eval JSON paths.")
    p.add_argument("--stage2b-jsons", nargs="*", default=None, help="Explicit Stage-2B GRPO eval JSON paths.")
    p.add_argument("--two-pass-jsons", nargs="*", default=None, help="Explicit Wave-4 two-pass adapter-decoupled eval JSON paths.")
    p.add_argument("--modular-json", type=str, default="", help="Explicit modular ceiling eval JSON path.")
    p.add_argument("--ablation-jsons", nargs="*", default=None, help="Explicit ablation eval JSON paths.")
    p.add_argument("--stage1-manifest", type=str, default=str(DEFAULT_STAGE1_MANIFEST))
    p.add_argument("--stage2-manifest", type=str, default=str(DEFAULT_STAGE2_MANIFEST))
    p.add_argument(
        "--dry-run-self-test",
        action="store_true",
        help="Run dry-run report rendering tests (Emergence + Honest Null + Pending) in a temp dir.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dry_run_self_test:
        s1_override = Path(args.stage1_json) if args.stage1_json else None
        res = run_dry_run_self_test(stage1_path=s1_override)
        print("STAGE2_REPORT_SELF_TEST:", json.dumps(res, indent=2))
        return

    found = discover_result_files(
        results_dir=Path(args.results_dir),
        stage1_json=Path(args.stage1_json) if args.stage1_json else None,
        stage2a_jsons=[Path(x) for x in args.stage2a_jsons] if args.stage2a_jsons else None,
        stage2b_jsons=[Path(x) for x in args.stage2b_jsons] if args.stage2b_jsons else None,
        two_pass_jsons=[Path(x) for x in args.two_pass_jsons] if args.two_pass_jsons else None,
        modular_json=Path(args.modular_json) if args.modular_json else None,
        ablation_jsons=[Path(x) for x in args.ablation_jsons] if args.ablation_jsons else None,
    )
    md, summary = build_stage2_report(
        stage1_path=found["stage1_json"],
        stage2a_paths=found["stage2a_jsons"],
        stage2b_paths=found["stage2b_jsons"],
        two_pass_paths=found["two_pass_jsons"],
        modular_path=found["modular_json"],
        ablation_paths=found["ablation_jsons"],
        train_log_paths=found["train_logs"],
        stage1_manifest_path=Path(args.stage1_manifest) if args.stage1_manifest else None,
        stage2_manifest_path=Path(args.stage2_manifest) if args.stage2_manifest else None,
    )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")

    if args.out_summary_json:
        out_sum = Path(args.out_summary_json)
        out_sum.parent.mkdir(parents=True, exist_ok=True)
        out_sum.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        "STAGE2_REPORT_WRITTEN:",
        json.dumps(
            {
                "out_md": str(out_md),
                "verdict": summary["verdict"],
                "stage2a_seeds": summary["stage2a_family"]["n_seeds"],
                "stage2b_seeds": summary["stage2b_family"]["n_seeds"],
                "two_pass_seeds": summary["two_pass_family"]["n_seeds"],
                "modular_present": summary["modular_ceiling"] is not None,
                "n_primary_files": len(summary["provenance_files"]),
            }
        ),
    )


if __name__ == "__main__":
    main()
