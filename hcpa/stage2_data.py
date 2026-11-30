"""Generate scaled Stage-2 {A, B, C} training, validation, text-replay, and GRPO datasets.

Supports two reproducible recipes:
  - `--recipe v1` (default, frozen Wave-1 corpus at `stage2_data/`):
      Qualitative worked traces on `{A, B, C}` + 500 general physics/math Q&A replay items.
  - `--recipe v2` (Wave-2 corpus at `stage2_data_v2/`):
      Eliminates BOTH Wave-1 failure causes strictly within `{A, B, C}` + disjoint non-plasma replay:
      1. Eliminates opposing-direction boilerplate inversion (Cause 1B):
         - 50% same-direction AND 50% opposing-direction `B_electron_pressure` pairs (synthetic & real dev);
         - Balanced 7-channel `A_observables` coverage with 50% two-channel (50% same-dir / 50% opp-dir)
           observation traces reading approximate dimensionless `Y/X` factors from the shared `ln(32)`
           height scale;
         - 4-5 diverse non-boilerplate phrasing styles for `A`, `B`, and `C` quantitative ratio traces
           (`p_e(Y)/p_e(X) ≈ f_ne * f_Te`, `p_B(Y)/p_B(X) ≈ f_BT^2`), with exact sign-consistency guards.
      2. Eliminates text-physics collapse (Cause 1A):
         - ~800 disjoint off-target text replay items: ~400 strictly non-plasma classical physics
           State X vs State Y ratio-comparison derivations (10 classical laws, ZERO plasma/fusion/
           tokamak/{D,E,F,G} terms) + ~400 disjoint general physics/math Q&A worked traces.

Strictly enforces every HCPA anti-leakage invariant at runtime for both recipes:
  - Zero `{D, E, F, G}` laws or keywords anywhere in visual or text replay records;
  - Zero `EVAL_WORDING_FAMILIES` (`eval_unseen_*`);
  - Zero overlap with `GENERAL_RETENTION_SUITE` or `TEXT_LAW_KNOWLEDGE_SUITE`;
  - Zero digits outside `VISUAL_CHANNEL_LEGEND` and zero machine names / shot IDs in visual prompts;
  - Real dev plasma states strictly from `shot_pool.py` allowlists and strictly disjoint from
    `eval_defg_real_dev.jsonl` (zero sealed/exam/reserved shots).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from hcpa.data_builder import (
    DEFAULT_DATASET_DIR,
    OBSERVABLE_TEXT_LABELS,
    _shot_key_from_provenance,
    load_dev_allowlists,
    load_real_d3d_dev_states,
    load_real_mast_dev_states,
    verify_shots_against_sealed_registries,
)
from hcpa.physics_laws import (
    HELDOUT_LAWS,
    OBSERVABLE_NAMES,
    TRAIN_LAWS,
    CounterfactualPair,
    PairMember,
    PlasmaState,
    _apply_log_shifts,
    _clamp_observable,
    _make_member,
    evaluate_law,
    make_irrelevant_perturbation,
    make_opposing_pair,
    sample_synthetic_state,
)
from hcpa.renderer import check_image_has_no_text_margins, render_pair_image
from hcpa.wordings import (
    EVAL_WORDING_FAMILIES,
    FORBIDDEN_SUBSTRINGS,
    READOUT_ALL7_CHANNELS,
    TRAIN_COMPARISON_WORDING_FAMILIES,
    TRAIN_WORDING_FAMILIES,
    VISUAL_CHANNEL_LEGEND,
    assert_prompt_leak_free,
    build_general_retention_suite,
    build_text_law_knowledge_suite,
    format_readout_all7_trace,
    normalize_generic_answer,
    parse_generic_answer,
    parse_readout_all7_ratios,
    parse_xy_answer,
    render_prompt,
    render_readout_all7_prompt,
)

DEFAULT_ARTIFACT_DIR = Path(
    os.environ.get("HCPA_ARTIFACTS_DIR") or os.environ.get("HCPA_ARTIFACT_DIR") or "./artifacts"
)
DEFAULT_STAGE2_DATA_DIR = DEFAULT_ARTIFACT_DIR / "stage2_data"
DEFAULT_STAGE2_V2_DATA_DIR = DEFAULT_ARTIFACT_DIR / "stage2_data_v2"
DEFAULT_STAGE2_V3_DATA_DIR = DEFAULT_ARTIFACT_DIR / "stage2_data_v3"
DEFAULT_STAGE2_V4_READOUT_DATA_DIR = DEFAULT_ARTIFACT_DIR / "stage2_data_v4_readout"
DEFAULT_STAGE1_DATA_DIR = Path(
    os.environ.get("HCPA_DATA_DIR", str(DEFAULT_DATASET_DIR))
)

OBSERVABLE_BAND_COLORS: dict[str, str] = {
    "ne_1e19_m3": "cyan",
    "te_keV": "orange-red",
    "bt_T": "blue",
    "ip_MA": "magenta",
    "a_m": "green",
    "r0_m": "yellow",
    "q95": "purple",
}

OBSERVABLE_SYMBOLS: dict[str, str] = {
    "ne_1e19_m3": "n_e",
    "te_keV": "T_e",
    "bt_T": "B_T",
    "ip_MA": "I_p",
    "a_m": "a",
    "r0_m": "R_0",
    "q95": "q_95",
}

# Forbidden tokens referencing held-out {D, E, F, G} laws (must NEVER appear in any Stage-2 train item).
HELDOUT_LAW_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "spitzer",
    "resistivity",
    "alfven",
    "alfvén",
    "alvf",
    "greenwald",
    "collisionality",
    "nu*",
    "nu_*",
    "f_g",
    "n_g",
    "v_a",
    "d_spitzer",
    "e_alfven",
    "f_greenwald",
    "g_collisionality",
)

# Extra plasma/fusion ban enforced strictly on the 400 non-plasma classical ratio replay items.
NON_PLASMA_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "plasma",
    "tokamak",
    "fusion",
    "deuterium",
    "toroidal",
    "poloidal",
    "larmor",
    "debye",
    "cyclotron",
    "mhd",
    "q95",
    "q_95",
    "b_t",
    "i_p",
    "n_e",
    "t_e",
)

REPLAY_LAW_ID = "offtarget_replay"
REPLAY_WORDING_FAMILY = "train_replay_text"


def _normalize_text_for_overlap(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _load_eval_real_shots(stage1_dir: Path) -> tuple[set[str], set[int]]:
    """Return real dev shots already reserved for `eval_defg_real_dev.jsonl`."""
    manifest_path = stage1_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        prov = manifest.get("provenance", {})
        d3d = set(prov.get("d3d_dev_shots_used", [])) | set(prov.get("d3d_dev_shots_in_eval_pairs", []))
        mast = {int(s) for s in prov.get("mast_dev_shots_used", [])} | {
            int(s) for s in prov.get("mast_dev_shots_in_eval_pairs", [])
        }
        return d3d, mast
    allowed_d3d, allowed_mast = load_dev_allowlists()
    return set(sorted(allowed_d3d)[:160]), set(sorted(allowed_mast)[:50])


def _fmt_ratio_consistent(ratio: float) -> tuple[str, float]:
    """Format positive ratio `Y/X` to 1 decimal, falling back to 2 decimals if rounding blurs >1 vs <1."""
    r1 = round(ratio, 1)
    if (ratio > 1.0 and r1 > 1.0) or (ratio < 1.0 and r1 < 1.0) or (ratio == 1.0 and r1 == 1.0):
        return f"{r1:.1f}", r1
    r2 = round(ratio, 2)
    if (ratio > 1.0 and r2 > 1.0) or (ratio < 1.0 and r2 < 1.0) or (ratio == 1.0 and r2 == 1.0):
        return f"{r2:.2f}", r2
    return f"{ratio:.3f}", round(ratio, 3)


def _fmt_product_consistent(r_a: float, r_b: float, want_gt_one: bool) -> tuple[str, str, str]:
    """Format `(r_a, r_b, r_a*r_b)` at 1 decimal (falling back to 2 decimals) so rounded product agrees with truth."""
    for dec in (1, 2, 3):
        fa = round(r_a, dec)
        fb = round(r_b, dec)
        fp = round(fa * fb, dec)
        if fa > 0.0 and fb > 0.0 and fp > 0.0:
            if (want_gt_one and fp > 1.0 and (fa * fb) > 1.0) or (
                not want_gt_one and fp < 1.0 and (fa * fb) < 1.0
            ):
                fmt = f"{{:.{dec}f}}"
                return fmt.format(fa), fmt.format(fb), fmt.format(fp)
    return f"{r_a:.3f}", f"{r_b:.3f}", f"{r_a * r_b:.3f}"


def make_worked_trace_abc(member: PairMember) -> str:
    """Recipe v1: Crisp 2-3 line qualitative worked trace for {A, B, C} ending in `ANSWER: X`/`Y`."""
    if member.law_id not in TRAIN_LAWS:
        raise AssertionError(f"make_worked_trace_abc refuses non-train law {member.law_id!r}")

    ans = member.answer
    other = "X" if ans == "Y" else "Y"
    sx, sy = member.state_x, member.state_y

    if member.law_id == "A_observables":
        obs = member.target_observable
        if obs not in OBSERVABLE_NAMES:
            raise ValueError(f"A_observables requires valid target_observable, got {obs!r}")
        lbl = OBSERVABLE_TEXT_LABELS[obs]
        color = OBSERVABLE_BAND_COLORS[obs]
        return (
            f"Comparing the {lbl} ({color}) band shows State {ans} has the taller vertical fill than State {other}.\n"
            f"ANSWER: {ans}"
        )

    if member.law_id == "B_electron_pressure":
        dlog_ne = math.log(sy.ne_1e19_m3 / sx.ne_1e19_m3)
        dlog_te = math.log(sy.te_keV / sx.te_keV)
        ne_hi = "Y" if dlog_ne >= 0.0 else "X"
        te_hi = "Y" if dlog_te >= 0.0 else "X"
        if ne_hi == te_hi:
            line2 = (
                f"Both density (cyan) and temperature (orange-red) are higher in State {ans}, "
                f"making n_e * T_e larger in State {ans}."
            )
        else:
            dom = "density" if abs(dlog_ne) >= abs(dlog_te) else "temperature"
            line2 = (
                f"Density (cyan) is higher in State {ne_hi} while temperature (orange-red) is higher in State {te_hi}; "
                f"the larger log-height shift in {dom} gives a higher product in State {ans}."
            )
        return (
            "Electron thermal pressure scales as p_e = n_e * k_B * T_e.\n"
            f"{line2}\n"
            f"ANSWER: {ans}"
        )

    return (
        "Toroidal magnetic pressure scales as p_B = B_T^2 / (2 mu_0), depending only on B_T.\n"
        f"The blue toroidal-field band is taller in State {ans} than in State {other}, giving larger p_B in State {ans}.\n"
        f"ANSWER: {ans}"
    )


def make_worked_trace_abc_v2(
    member: PairMember,
    style_idx: int,
    secondary_obs: str | None = None,
) -> str:
    """Recipe v2: Diverse quantitative shared-log-scale ratio traces strictly on {A, B, C}.

    Reads ONLY dimensionless `Y/X` multiplicative factors from the shared `ln(32)` height scale
    (zero absolute physical units/values), supports both same-direction and opposing-direction
    multi-channel shifts without rigid boilerplate, and enforces exact arithmetic sign consistency.
    """
    if member.law_id not in TRAIN_LAWS:
        raise AssertionError(f"make_worked_trace_abc_v2 refuses non-train law {member.law_id!r}")

    ans = member.answer
    other = "X" if ans == "Y" else "Y"
    sx, sy = member.state_x, member.state_y
    ineq = ">" if ans == "Y" else "<"
    cmp_word = "greater than" if ans == "Y" else "less than"

    if member.law_id == "A_observables":
        obs = member.target_observable
        if obs not in OBSERVABLE_NAMES:
            raise ValueError(f"A_observables requires valid target_observable, got {obs!r}")
        lbl = OBSERVABLE_TEXT_LABELS[obs]
        sym = OBSERVABLE_SYMBOLS[obs]
        col = OBSERVABLE_BAND_COLORS[obs]
        r1 = getattr(sy, obs) / getattr(sx, obs)
        f1_s, f1_v = _fmt_ratio_consistent(r1)
        if (ans == "Y" and f1_v <= 1.0) or (ans == "X" and f1_v >= 1.0):
            raise AssertionError(f"Ratio rounding sign error for {member.member_id}: r1={r1}, f1={f1_v}, ans={ans}")

        if secondary_obs is not None and secondary_obs in OBSERVABLE_NAMES and secondary_obs != obs:
            lbl2 = OBSERVABLE_TEXT_LABELS[secondary_obs]
            sym2 = OBSERVABLE_SYMBOLS[secondary_obs]
            col2 = OBSERVABLE_BAND_COLORS[secondary_obs]
            r2 = getattr(sy, secondary_obs) / getattr(sx, secondary_obs)
            f2_s, _ = _fmt_ratio_consistent(r2)
            same_dir = (r1 > 1.0 and r2 > 1.0) or (r1 < 1.0 and r2 < 1.0)
            rel_phrase = (
                "moves in the same direction with"
                if same_dir
                else ("moves oppositely with" if abs(math.log(r2)) >= 0.08 else "is nearly unchanged at")
            )
            st = style_idx % 4
            if st == 0:
                body = (
                    f"Shared log-scale reading: {lbl} ({col}) has {sym}(Y)/{sym}(X) ≈ {f1_s}x, "
                    f"while {lbl2} ({col2}) {rel_phrase} {sym2}(Y)/{sym2}(X) ≈ {f2_s}x.\n"
                    f"Evaluating only the asked {lbl}: Y/X ≈ {f1_s}x {ineq} 1, so State {ans} is larger."
                )
            elif st == 1:
                body = (
                    f"From vertical bar heights: {col} ({sym}) gives Y/X ≈ {f1_s}x and {col2} ({sym2}) gives Y/X ≈ {f2_s}x.\n"
                    f"Only {lbl} determines the answer; since {f1_s}x is {cmp_word} 1, State {ans} has higher {lbl}."
                )
            elif st == 2:
                body = (
                    f"Channel check: {sym}(Y)/{sym}(X) ≈ {f1_s}x ({col}); {sym2}(Y)/{sym2}(X) ≈ {f2_s}x ({col2}).\n"
                    f"Because {lbl} alone has Y/X ≈ {f1_s}x {ineq} 1, State {ans} exceeds State {other}."
                )
            else:
                body = (
                    f"Reading two bands on the shared logarithmic scale: {lbl} ({col}) scales by Y/X ≈ {f1_s}x "
                    f"and {lbl2} ({col2}) scales by Y/X ≈ {f2_s}x.\n"
                    f"Focusing strictly on {lbl} ({f1_s}x {ineq} 1) selects State {ans}."
                )
            return f"{body}\nANSWER: {ans}"

        # Single-channel observation traces (5 diverse styles)
        st = style_idx % 5
        if st == 0:
            body = (
                f"Reading the {col} ({lbl}) band on the shared logarithmic height scale gives {sym}(Y)/{sym}(X) ≈ {f1_s}x.\n"
                f"Since {f1_s}x {ineq} 1, State {ans} has the larger {lbl}."
            )
        elif st == 1:
            body = (
                f"Comparing upper (X) and lower (Y) {col} bands: {lbl} changes by factor Y/X ≈ {f1_s}x.\n"
                f"Because Y/X is {cmp_word} 1, State {ans} is higher than State {other}."
            )
        elif st == 2:
            body = (
                f"The {lbl} ({col}) vertical fill shift corresponds to {sym}(Y)/{sym}(X) ≈ {f1_s}x ({cmp_word} 1).\n"
                f"Therefore State {ans} has greater {lbl}."
            )
        elif st == 3:
            body = (
                f"Band inspection for {lbl} ({col}): Y/X ≈ {f1_s}x.\n"
                f"A factor {f1_s}x {ineq} 1 means State {ans} attains the higher {lbl}."
            )
        else:
            body = (
                f"On the shared log height ruler, {sym} ({col}) shifts from X to Y by approximately {f1_s}x.\n"
                f"This ratio is {cmp_word} 1, identifying State {ans}."
            )
        return f"{body}\nANSWER: {ans}"

    if member.law_id == "B_electron_pressure":
        r_ne = sy.ne_1e19_m3 / sx.ne_1e19_m3
        r_te = sy.te_keV / sx.te_keV
        want_gt = ans == "Y"
        f_ne, f_te, f_pe = _fmt_product_consistent(r_ne, r_te, want_gt)
        same_dir = (r_ne > 1.0 and r_te > 1.0) or (r_ne < 1.0 and r_te < 1.0)
        dir_note = (
            "Both cyan (n_e) and orange-red (T_e) shift in the same direction"
            if same_dir
            else "Cyan (n_e) and orange-red (T_e) shift in opposite directions"
        )
        st = style_idx % 5
        if st == 0:
            body = (
                "Electron thermal pressure scales as p_e = n_e * k_B * T_e.\n"
                f"From the shared log height scale, n_e(Y)/n_e(X) ≈ {f_ne}x and T_e(Y)/T_e(X) ≈ {f_te}x.\n"
                f"Multiplying ratios gives p_e(Y)/p_e(X) ≈ {f_ne} * {f_te} ≈ {f_pe}x ({cmp_word} 1), so State {ans} has larger p_e."
            )
        elif st == 1:
            body = (
                f"{dir_note}: n_e(Y)/n_e(X) ≈ {f_ne}x and T_e(Y)/T_e(X) ≈ {f_te}x.\n"
                f"Since p_e scales as n_e * T_e, p_e(Y)/p_e(X) ≈ {f_ne} * {f_te} ≈ {f_pe}x {ineq} 1 -> State {ans} wins."
            )
        elif st == 2:
            body = (
                f"Read channels: cyan n_e ratio Y/X ≈ {f_ne}x; orange-red T_e ratio Y/X ≈ {f_te}x.\n"
                f"Combine for electron pressure (p_e ~ n_e * T_e): {f_ne} * {f_te} ≈ {f_pe}x ({cmp_word} 1).\n"
                f"Thus State {ans} has higher electron thermal pressure."
            )
        elif st == 3:
            body = (
                f"Using p_e ~ n_e * T_e: density scales by Y/X ≈ {f_ne}x (cyan) and temperature by Y/X ≈ {f_te}x (orange-red).\n"
                f"Their product is p_e(Y)/p_e(X) ≈ {f_pe}x {ineq} 1, favoring State {ans} over State {other}."
            )
        else:
            body = (
                f"Log-height shifts yield n_e(Y)/n_e(X) ≈ {f_ne}x and T_e(Y)/T_e(X) ≈ {f_te}x.\n"
                f"The pressure ratio p_e(Y)/p_e(X) = (n_e ratio)*(T_e ratio) ≈ {f_pe}x is {cmp_word} 1, so State {ans} is greater."
            )
        return f"{body}\nANSWER: {ans}"

    # C_magnetic_pressure: p_B = B_T^2 / (2 mu_0)
    r_bt = sy.bt_T / sx.bt_T
    want_gt = ans == "Y"
    f_bt, _, f_pb = _fmt_product_consistent(r_bt, r_bt, want_gt)
    st = style_idx % 4
    if st == 0:
        body = (
            "Toroidal magnetic pressure scales as p_B = B_T^2 / (2 mu_0), depending solely on B_T.\n"
            f"Reading the blue band gives B_T(Y)/B_T(X) ≈ {f_bt}x, so p_B(Y)/p_B(X) ≈ ({f_bt})^2 ≈ {f_pb}x ({cmp_word} 1).\n"
            f"Hence State {ans} has larger magnetic pressure."
        )
    elif st == 1:
        body = (
            f"From the blue toroidal-field band, B_T(Y)/B_T(X) ≈ {f_bt}x.\n"
            f"Since p_B ~ B_T^2 (other bands do not enter), p_B(Y)/p_B(X) ≈ {f_pb}x {ineq} 1 -> State {ans} is larger."
        )
    elif st == 2:
        body = (
            f"Read blue B_T band: Y/X ≈ {f_bt}x. Squaring for p_B = B_T^2/(2 mu_0) gives p_B(Y)/p_B(X) ≈ {f_pb}x.\n"
            f"Because {f_pb}x is {cmp_word} 1, State {ans} has greater toroidal magnetic pressure."
        )
    else:
        body = (
            f"Magnetic pressure depends only on B_T^2: the blue band shifts by Y/X ≈ {f_bt}x, giving p_B(Y)/p_B(X) ≈ {f_pb}x {ineq} 1.\n"
            f"State {ans} therefore exceeds State {other}."
        )
    return f"{body}\nANSWER: {ans}"


def make_worked_trace_abc_v3(
    member: PairMember,
    style_idx: int,
) -> str:
    """Recipe v3: Physics-First natural textbook prose traces strictly on {A, B, C}.

    Eliminates Wave-2 prefix-induced formula short-circuiting (#93/#94):
      - Step 1 (Scaling law FIRST, before mentioning any visual channel or color): states exact
        `{A, B, C}` physical law and which variable(s) enter;
      - Step 2 (Visual ratio readout): reads ONLY the variable(s) entering that law from the
        shared logarithmic vertical height scale as `Y/X ≈ <r>x` (zero irrelevant-channel clutter);
      - Step 3 (Careful arithmetic & verdict): computes product/square cleanly and ends on the
        final line with `ANSWER: X` or `ANSWER: Y`.
      - Strictly zero `|` pipe delimiters and zero absolute physical units/values.
    """
    if member.law_id not in TRAIN_LAWS:
        raise AssertionError(f"make_worked_trace_abc_v3 refuses non-train law {member.law_id!r}")

    ans = member.answer
    other = "X" if ans == "Y" else "Y"
    sx, sy = member.state_x, member.state_y
    ineq = ">" if ans == "Y" else "<"
    cmp_word = "greater than 1" if ans == "Y" else "less than 1"
    st = style_idx % 4

    if member.law_id == "A_observables":
        obs = member.target_observable
        if obs not in OBSERVABLE_NAMES:
            raise ValueError(f"A_observables requires valid target_observable, got {obs!r}")
        lbl = OBSERVABLE_TEXT_LABELS[obs]
        sym = OBSERVABLE_SYMBOLS[obs]
        col = OBSERVABLE_BAND_COLORS[obs]
        r1 = getattr(sy, obs) / getattr(sx, obs)
        f1_s, f1_v = _fmt_ratio_consistent(r1)
        if (ans == "Y" and f1_v <= 1.0) or (ans == "X" and f1_v >= 1.0):
            raise AssertionError(f"v3 ratio sign mismatch for {member.member_id}: r1={r1}, f1={f1_v}, ans={ans}")

        if st == 0:
            body = (
                f"Step 1 (Quantity to compare): We want to compare {lbl} ({sym}) directly between State X and State Y; "
                f"no other plasma variable enters this comparison.\n"
                f"Step 2 (Visual ratio readout): Comparing the {col} band on the shared logarithmic vertical height scale "
                f"gives {sym}(Y) / {sym}(X) ≈ {f1_s}x.\n"
                f"Step 3 (Verdict): Since {f1_s} {ineq} 1 ({cmp_word}), State {ans} has the larger {lbl} than State {other}."
            )
        elif st == 1:
            body = (
                f"First, identify the target physical quantity: {lbl} ({sym}) alone determines the comparison, "
                f"independent of all other channels.\n"
                f"Next, inspect the {col} band across the upper (X) and lower (Y) panels on the shared log height scale, "
                f"which yields {sym}(Y) / {sym}(X) ≈ {f1_s}x.\n"
                f"Because this multiplicative factor is {cmp_word}, State {ans} attains the higher {lbl}."
            )
        elif st == 2:
            body = (
                f"Scaling relation: this query asks directly for the ratio {sym}(Y) / {sym}(X) of {lbl}, "
                f"so only the {lbl} variable is needed.\n"
                f"Visual measurement: the vertical height shift of the {col} band indicates {sym}(Y) / {sym}(X) ≈ {f1_s}x.\n"
                f"Conclusion: {f1_s} {ineq} 1, meaning State {ans} exceeds State {other} in {lbl}."
            )
        else:
            body = (
                f"Step 1 (Law & variables): Comparing {lbl} depends strictly on the single variable {sym} "
                f"via the ratio {sym}(Y) / {sym}(X).\n"
                f"Step 2 (Read visual channel): Reading the {col} vertical bar shift gives {sym}(Y) / {sym}(X) ≈ {f1_s}x.\n"
                f"Step 3 (Compare to 1): Because {f1_s} is {cmp_word}, State {ans} has the greater {lbl}."
            )
        trace = f"{body}\nANSWER: {ans}"

    elif member.law_id == "B_electron_pressure":
        r_ne = sy.ne_1e19_m3 / sx.ne_1e19_m3
        r_te = sy.te_keV / sx.te_keV
        want_gt = ans == "Y"
        f_ne, f_te, f_pe = _fmt_product_consistent(r_ne, r_te, want_gt)
        same_dir = (r_ne > 1.0 and r_te > 1.0) or (r_ne < 1.0 and r_te < 1.0)
        dir_clause = (
            "both factors shift in the same direction"
            if same_dir
            else "the two factors shift in opposite directions"
        )

        if st == 0:
            body = (
                "Step 1 (Scaling law): Electron thermal pressure follows p_e = n_e * k_B * T_e, so the pressure ratio is "
                "p_e(Y) / p_e(X) = [n_e(Y) / n_e(X)] * [T_e(Y) / T_e(X)]. Only n_e and T_e enter.\n"
                f"Step 2 (Visual ratio readout): On the shared logarithmic height scale, the cyan band gives "
                f"n_e(Y) / n_e(X) ≈ {f_ne}x and the orange-red band gives T_e(Y) / T_e(X) ≈ {f_te}x ({dir_clause}).\n"
                f"Step 3 (Ratio arithmetic): Multiplying the two ratios yields p_e(Y) / p_e(X) ≈ {f_ne} * {f_te} = {f_pe}x. "
                f"Since {f_pe} {ineq} 1, State {ans} has the higher electron thermal pressure."
            )
        elif st == 1:
            body = (
                "First, write the governing scaling law: electron thermal pressure scales linearly with both electron density "
                "and electron temperature, p_e ~ n_e * T_e, giving p_e(Y)/p_e(X) = [n_e(Y)/n_e(X)] * [T_e(Y)/T_e(X)].\n"
                f"Next, read the two required bands from their logarithmic vertical heights: cyan (n_e) has Y/X ≈ {f_ne}x "
                f"and orange-red (T_e) has Y/X ≈ {f_te}x.\n"
                f"Finally, compute the product: {f_ne} * {f_te} = {f_pe}x, which is {cmp_word}. "
                f"Therefore State {ans} has greater electron thermal pressure than State {other}."
            )
        elif st == 2:
            body = (
                "Physical law: p_e = n_e * k_B * T_e depends solely on n_e and T_e, so we evaluate "
                "p_e(Y) / p_e(X) = [n_e(Y) / n_e(X)] * [T_e(Y) / T_e(X)].\n"
                f"Visual comparison: from the shared log height ruler, n_e(Y)/n_e(X) ≈ {f_ne}x (cyan) and "
                f"T_e(Y)/T_e(X) ≈ {f_te}x (orange-red); here {dir_clause}.\n"
                f"Evaluation: {f_ne} * {f_te} = {f_pe}x {ineq} 1, so State {ans} exhibits the larger electron pressure."
            )
        else:
            body = (
                "Step 1 (Identify variables): Electron thermal pressure obeys p_e ~ n_e * T_e, requiring only n_e and T_e.\n"
                f"Step 2 (Read ratios): Comparing State Y to State X gives n_e(Y)/n_e(X) ≈ {f_ne}x from the cyan band "
                f"and T_e(Y)/T_e(X) ≈ {f_te}x from the orange-red band.\n"
                f"Step 3 (Compute & conclude): The resulting ratio is p_e(Y)/p_e(X) ≈ {f_ne} * {f_te} = {f_pe}x ({cmp_word}), "
                f"selecting State {ans}."
            )
        trace = f"{body}\nANSWER: {ans}"

    else:
        # C_magnetic_pressure: p_B = B_T^2 / (2 * mu_0)
        r_bt = sy.bt_T / sx.bt_T
        want_gt = ans == "Y"
        f_bt, _, f_pb = _fmt_product_consistent(r_bt, r_bt, want_gt)

        if st == 0:
            body = (
                "Step 1 (Scaling law): Toroidal magnetic pressure is p_B = B_T^2 / (2 * mu_0), so the ratio is "
                "p_B(Y) / p_B(X) = [B_T(Y) / B_T(X)]^2. Only B_T enters; all other channels are irrelevant.\n"
                f"Step 2 (Visual ratio readout): Reading the blue toroidal-field band on the shared logarithmic scale "
                f"gives B_T(Y) / B_T(X) ≈ {f_bt}x.\n"
                f"Step 3 (Ratio arithmetic): Squaring this factor yields p_B(Y) / p_B(X) ≈ ({f_bt})^2 = {f_pb}x. "
                f"Because {f_pb} {ineq} 1, State {ans} has the larger toroidal magnetic pressure."
            )
        elif st == 1:
            body = (
                "First, state the scaling relation: magnetic pressure scales as the square of magnetic field, "
                "p_B ~ B_T^2, independent of density, temperature, current, or geometry.\n"
                f"Next, read the blue band height shift from X to Y: B_T(Y) / B_T(X) ≈ {f_bt}x.\n"
                f"Finally, compute ({f_bt})^2 = {f_pb}x, which is {cmp_word}, so State {ans} exceeds State {other}."
            )
        elif st == 2:
            body = (
                "Physical law: p_B = B_T^2 / (2 * mu_0) depends exclusively on B_T via p_B(Y)/p_B(X) = [B_T(Y)/B_T(X)]^2.\n"
                f"Visual measurement: the blue toroidal-field band shifts by B_T(Y)/B_T(X) ≈ {f_bt}x.\n"
                f"Evaluation: squaring gives p_B(Y)/p_B(X) ≈ {f_pb}x {ineq} 1, identifying State {ans} as having larger magnetic pressure."
            )
        else:
            body = (
                "Step 1 (Law & variables): Toroidal magnetic pressure scales as B_T^2, so only B_T enters the ratio.\n"
                f"Step 2 (Read visual channel): The blue band indicates B_T(Y) / B_T(X) ≈ {f_bt}x.\n"
                f"Step 3 (Compute & conclude): Raising to the second power gives ({f_bt})^2 = {f_pb}x ({cmp_word}), "
                f"so State {ans} has greater magnetic pressure."
            )
        trace = f"{body}\nANSWER: {ans}"

    if "|" in trace:
        raise AssertionError(f"Pipe delimiter leaked into v3 trace for {member.member_id}")
    return trace


def _make_b_same_direction_pair(
    rng: np.random.Generator,
    pair_id: str,
    min_abs_log_ratio: float = 0.28,
) -> CounterfactualPair:
    """Generate a same-direction B_electron_pressure pair where BOTH n_e and T_e move together (order-flipped)."""
    for _ in range(128):
        base = sample_synthetic_state(rng, margin=0.12)
        d_ne = float(rng.uniform(0.22, 1.05))
        d_te = float(rng.uniform(0.22, 1.05))
        # Also vary irrelevant channels randomly between states so the pair looks fully realistic
        d_bt = float(rng.uniform(-0.45, 0.45))
        d_ip = float(rng.uniform(-0.45, 0.45))
        d_q = float(rng.uniform(-0.35, 0.35))
        s1 = _apply_log_shifts(
            base,
            {"ne_1e19_m3": d_ne, "te_keV": d_te, "bt_T": d_bt, "ip_MA": d_ip, "q95": d_q},
        )
        if s1 is None:
            continue
        if (s1.ne_1e19_m3 - base.ne_1e19_m3) * (s1.te_keV - base.te_keV) <= 0.0:
            continue
        # Member 1: (base, s1) both up -> Y wins; Member 2: (s1, base) both down -> X wins
        if float(rng.random()) < 0.5:
            m_a = _make_member(f"{pair_id}_a", "B_electron_pressure", base, s1)
            m_b = _make_member(f"{pair_id}_b", "B_electron_pressure", s1, base)
        else:
            m_a = _make_member(f"{pair_id}_a", "B_electron_pressure", s1, base)
            m_b = _make_member(f"{pair_id}_b", "B_electron_pressure", base, s1)
        if (
            m_a.answer != m_b.answer
            and abs(m_a.log_ratio_y_over_x) >= min_abs_log_ratio
            and abs(m_b.log_ratio_y_over_x) >= min_abs_log_ratio
        ):
            return CounterfactualPair(
                pair_id=pair_id,
                law_id="B_electron_pressure",
                member_a=m_a,
                member_b=m_b,
                shortcut_description="B_same_direction_both_up_and_both_down",
            )
    raise RuntimeError(f"Failed to sample same-direction B pair for {pair_id}")


def _make_real_abc_pairs(
    states: list[PlasmaState],
    law_id: str,
    n_pairs: int,
    prefix: str,
    rng: np.random.Generator,
    min_abs_log_ratio: float = 0.22,
    same_direction_b: bool = False,
) -> list[CounterfactualPair]:
    """Build shot-diverse opposing (or same-direction B) pairs on {B, C} strictly from synchronized real dev states."""
    if law_id not in ("B_electron_pressure", "C_magnetic_pressure"):
        raise ValueError(f"Unsupported real ABC law: {law_id!r}")
    if len(states) < 2 or n_pairs <= 0:
        return []

    pos_cands: list[tuple[str, str, PairMember]] = []
    neg_cands: list[tuple[str, str, PairMember]] = []
    for i, sx in enumerate(states):
        kx = _shot_key_from_provenance(sx.provenance)
        for j, sy in enumerate(states):
            if i == j:
                continue
            ky = _shot_key_from_provenance(sy.provenance)
            if kx == ky:
                continue
            vx = evaluate_law(law_id, sx)
            vy = evaluate_law(law_id, sy)
            lr = math.log(vy / vx)
            if abs(lr) < min_abs_log_ratio:
                continue
            if law_id == "B_electron_pressure":
                prod_sign = (sy.ne_1e19_m3 - sx.ne_1e19_m3) * (sy.te_keV - sx.te_keV)
                if same_direction_b:
                    if prod_sign <= 0.0:
                        continue
                else:
                    if prod_sign >= 0.0:
                        continue
            elif law_id == "C_magnetic_pressure":
                if evaluate_law("B_electron_pressure", sx) <= evaluate_law("B_electron_pressure", sy):
                    continue
            mem = PairMember(
                member_id=f"{prefix}_{law_id[0]}_{i}_{j}",
                law_id=law_id,
                state_x=sx,
                state_y=sy,
                val_x=vx,
                val_y=vy,
                answer="Y" if vy > vx else "X",
                log_ratio_y_over_x=lr,
            )
            if mem.answer == "Y":
                pos_cands.append((kx, ky, mem))
            else:
                neg_cands.append((kx, ky, mem))

    if not pos_cands or not neg_cands:
        return []

    pos_perm = [pos_cands[idx] for idx in rng.permutation(len(pos_cands)).tolist()]
    neg_perm = [neg_cands[idx] for idx in rng.permutation(len(neg_cands)).tolist()]

    usage: Counter[str] = Counter()
    used_pos: set[tuple[str, str]] = set()
    used_neg: set[tuple[str, str]] = set()

    def _pick(pool: list[tuple[str, str, PairMember]], used: set[tuple[str, str]], avoid: set[str]):
        best = None
        best_sc = (10**9, 10**9, 10**9)
        for item in pool:
            kx, ky, _ = item
            if (kx, ky) in used:
                continue
            sc = (int(kx in avoid) + int(ky in avoid), max(usage[kx], usage[ky]), usage[kx] + usage[ky])
            if sc < best_sc:
                best_sc = sc
                best = item
                if sc == (0, 0, 0):
                    break
        return best

    pairs: list[CounterfactualPair] = []
    for k in range(n_pairs):
        pa = _pick(pos_perm, used_pos, set())
        if pa is None:
            break
        kxa, kya, ma = pa
        pb = _pick(neg_perm, used_neg, {kxa, kya})
        if pb is None:
            break
        kxb, kyb, mb = pb
        used_pos.add((kxa, kya))
        used_neg.add((kxb, kyb))
        usage[kxa] += 1
        usage[kya] += 1
        usage[kxb] += 1
        usage[kyb] += 1
        if float(rng.random()) < 0.5:
            ma, mb = mb, ma
        pid = f"{prefix}_{law_id[0]}_{k:03d}"
        pairs.append(
            CounterfactualPair(
                pair_id=pid,
                law_id=law_id,
                member_a=replace(ma, member_id=f"{pid}_a"),
                member_b=replace(mb, member_id=f"{pid}_b"),
                shortcut_description=(
                    f"real_dev_same_dir_{law_id}" if same_direction_b else f"real_dev_opposing_{law_id}"
                ),
            )
        )
    return pairs


def _serialize_visual_member(
    member: PairMember,
    pair_id: str,
    pair_kind: str,
    split: str,
    family_name: str,
    img_dir: Path,
    image_filename: str | None = None,
    recipe: str = "v1",
    style_idx: int = 0,
    secondary_obs: str | None = None,
) -> dict[str, Any]:
    if member.law_id not in TRAIN_LAWS:
        raise AssertionError(f"Refusing non-TRAIN_LAWS visual member: {member.law_id!r}")
    if family_name not in TRAIN_WORDING_FAMILIES:
        raise AssertionError(f"Refusing non-TRAIN wording family: {family_name!r}")

    obs_label = OBSERVABLE_TEXT_LABELS.get(member.target_observable or "")
    prompt = render_prompt(member.law_id, family_name, split="train", observable_label=obs_label)
    fname = image_filename or f"{member.member_id}.png"
    img_path = img_dir / fname
    if not img_path.exists():
        img = render_pair_image(member.state_x, member.state_y)
        checks = check_image_has_no_text_margins(img)
        if not checks["all_clean"]:
            raise AssertionError(f"Rendered image failed cleanliness check: {checks}")
        img.save(img_path, format="PNG")

    if recipe == "v3":
        trace = make_worked_trace_abc_v3(member, style_idx=style_idx)
    elif recipe == "v2":
        trace = make_worked_trace_abc_v2(member, style_idx=style_idx, secondary_obs=secondary_obs)
    else:
        trace = make_worked_trace_abc(member)

    parsed = parse_xy_answer(trace)
    if parsed != member.answer:
        raise AssertionError(f"Worked trace parse mismatch for {member.member_id}: {parsed} vs {member.answer}")

    return {
        "member_id": member.member_id,
        "pair_id": pair_id,
        "pair_kind": pair_kind,
        "split": split,
        "law_id": member.law_id,
        "target_observable": member.target_observable,
        "wording_family": family_name,
        "prompt": prompt,
        "image_path": str(img_path),
        "answer": member.answer,
        "worked_trace": trace,
        "log_ratio_y_over_x": round(member.log_ratio_y_over_x, 6),
        "state_x_norm": [round(float(v), 6) for v in member.state_x.as_normalized_vector()],
        "state_y_norm": [round(float(v), 6) for v in member.state_y.as_normalized_vector()],
        "state_x_phys": [round(float(v), 6) for v in member.state_x.as_vector()],
        "state_y_phys": [round(float(v), 6) for v in member.state_y.as_vector()],
    }


def _generate_same_image_contrast_pair(
    rng: np.random.Generator,
    pair_id: str,
    mode: str,
    min_abs_log_ratio: float = 0.30,
) -> tuple[PairMember, PairMember]:
    """Generate two distinct {A, B, C} queries on the EXACT SAME (state_x, state_y) image with opposite answers."""
    for _ in range(128):
        sx = sample_synthetic_state(rng, margin=0.14)
        sy = sample_synthetic_state(rng, margin=0.14)
        if mode == "A_vs_A":
            obs_a, obs_b = rng.choice(OBSERVABLE_NAMES, size=2, replace=False).tolist()
            lr_a = math.log(getattr(sy, obs_a) / getattr(sx, obs_a))
            lr_b = math.log(getattr(sy, obs_b) / getattr(sx, obs_b))
            if abs(lr_a) >= min_abs_log_ratio and abs(lr_b) >= min_abs_log_ratio and lr_a * lr_b < 0.0:
                m_a = _make_member(f"{pair_id}_a", "A_observables", sx, sy, target_observable=obs_a)
                m_b = _make_member(f"{pair_id}_b", "A_observables", sx, sy, target_observable=obs_b)
                return m_a, m_b
        elif mode == "B_vs_C":
            m_b_law = _make_member(f"{pair_id}_a", "B_electron_pressure", sx, sy)
            m_c_law = _make_member(f"{pair_id}_b", "C_magnetic_pressure", sx, sy)
            if (
                m_b_law.answer != m_c_law.answer
                and abs(m_b_law.log_ratio_y_over_x) >= min_abs_log_ratio
                and abs(m_c_law.log_ratio_y_over_x) >= min_abs_log_ratio
            ):
                return m_b_law, m_c_law
        elif mode == "B_vs_A":
            obs = str(rng.choice(["ne_1e19_m3", "te_keV"]))
            m_b_law = _make_member(f"{pair_id}_a", "B_electron_pressure", sx, sy)
            m_a_law = _make_member(f"{pair_id}_b", "A_observables", sx, sy, target_observable=obs)
            if (
                m_b_law.answer != m_a_law.answer
                and abs(m_b_law.log_ratio_y_over_x) >= min_abs_log_ratio
                and abs(m_a_law.log_ratio_y_over_x) >= min_abs_log_ratio
            ):
                return m_b_law, m_a_law
        else:
            raise ValueError(f"Unknown same-image contrast mode: {mode!r}")
    raise RuntimeError(f"Failed to sample same-image contrast pair for mode={mode!r}")


def _sample_two_channel_a_states(
    rng: np.random.Generator,
    obs1: str,
    obs2: str,
    want_same_dir: bool,
    min_abs_log_ratio: float = 0.28,
) -> tuple[PlasmaState, PlasmaState]:
    """Sample `(s0, s1)` where `obs1` and `obs2` have strong shift in same (or opposite) direction."""
    for _ in range(128):
        s0 = sample_synthetic_state(rng, margin=0.14)
        s1 = sample_synthetic_state(rng, margin=0.14)
        lr1 = math.log(getattr(s1, obs1) / getattr(s0, obs1))
        lr2 = math.log(getattr(s1, obs2) / getattr(s0, obs2))
        if abs(lr1) < min_abs_log_ratio or abs(lr2) < 0.22:
            continue
        if want_same_dir and lr1 * lr2 > 0.0:
            return s0, s1
        if (not want_same_dir) and lr1 * lr2 < 0.0:
            return s0, s1
    # Fallback
    s0 = sample_synthetic_state(rng, margin=0.14)
    s1 = sample_synthetic_state(rng, margin=0.14)
    while abs(math.log(getattr(s1, obs1) / getattr(s0, obs1))) < min_abs_log_ratio:
        s1 = sample_synthetic_state(rng, margin=0.14)
    return s0, s1


def build_classical_ratio_replay_items(
    n_items: int = 400,
    seed: int = 20261127,
    prose_style: str = "v2",
) -> list[dict[str, Any]]:
    """Generate strictly non-plasma classical physics State X vs State Y ratio-comparison items (Cause 1A fix).

    Covers 10 classical laws (`gravity`, `kinetic_energy`, `centripetal`, `pendulum`, `string_wave`,
    `electric_power`, `blackbody`, `ideal_gas`, `escape_speed`, `poiseuille`) with concise 3-4 line
    algebraic ratio traces ending in `ANSWER: X` or `ANSWER: Y` and ZERO plasma/fusion/tokamak/{D,E,F,G} terms.
    When `prose_style == "v3"`, formats every trace in matching `Step 1 (Scaling law) -> Step 2 (Compare ratios) ->
    Step 3 (Compute ratio) -> ANSWER:` natural textbook prose with explicit intermediate power/root steps.
    """
    rng = np.random.default_rng(seed)
    eval_ret_prompts = {_normalize_text_for_overlap(it.prompt) for it in build_general_retention_suite()}
    eval_txt_prompts = {_normalize_text_for_overlap(it.prompt) for it in build_text_law_knowledge_suite()}
    banned_prompts = eval_ret_prompts | eval_txt_prompts

    laws = (
        "gravity",
        "kinetic_energy",
        "centripetal",
        "pendulum",
        "string_wave",
        "electric_power",
        "blackbody",
        "ideal_gas",
        "escape_speed",
        "poiseuille",
    )
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    per_law_target = [n_items // len(laws) + (1 if i < (n_items % len(laws)) else 0) for i in range(len(laws))]

    def _r2(x: float) -> float:
        return round(float(x), 2)

    def _try_emit(law_tag: str, prompt: str, trace: str, ans: str) -> bool:
        norm_p = _normalize_text_for_overlap(prompt)
        if norm_p in banned_prompts or norm_p in seen:
            return False
        if prose_style == "v3" and "|" in trace:
            raise AssertionError(f"Pipe delimiter leaked into v3 classical ratio trace ({law_tag})")
        comb = f"{prompt}\n{trace}".lower()
        for bad in HELDOUT_LAW_FORBIDDEN_TOKENS + NON_PLASMA_FORBIDDEN_TOKENS + FORBIDDEN_SUBSTRINGS:
            if bad in comb:
                raise AssertionError(f"Forbidden token {bad!r} appeared in classical ratio replay ({law_tag}): {prompt!r}")
        if parse_xy_answer(trace) != ans:
            raise AssertionError(f"Classical ratio trace mismatch ({law_tag}): {parse_xy_answer(trace)!r} != {ans!r}")
        seen.add(norm_p)
        idx = len(records)
        records.append(
            {
                "member_id": f"rep_cls_{law_tag}_{idx:04d}",
                "pair_id": f"rep_cls_{law_tag}_{idx:04d}",
                "pair_kind": "text_replay_classical_ratio",
                "split": "train_replay",
                "law_id": REPLAY_LAW_ID,
                "category": f"classical_ratio_{law_tag}",
                "target_observable": None,
                "wording_family": REPLAY_WORDING_FAMILY,
                "prompt": prompt,
                "image_path": None,
                "answer": ans,
                "worked_trace": trace,
            }
        )
        return True

    def _format_cls_trace(
        step1_law: str,
        step2_ratios: str,
        step3_calc: str,
        v2_lines: str,
        ans: str,
    ) -> str:
        if prose_style == "v3":
            return (
                f"Step 1 (Scaling law): {step1_law}\n"
                f"Step 2 (Compare ratios): {step2_ratios}\n"
                f"Step 3 (Compute ratio): {step3_calc}\n"
                f"ANSWER: {ans}"
            )
        return f"{v2_lines}\nANSWER: {ans}"

    for law_tag, target_n in zip(laws, per_law_target):
        added = 0
        for _attempt in range(target_n * 40):
            if added >= target_n:
                break
            opposing = (added % 2 == 0)
            want_y = ((added // 2) % 2 == 0)

            if law_tag == "gravity":
                m1x = _r2(rng.uniform(2.0, 12.0))
                m2x = _r2(rng.uniform(2.0, 12.0))
                rx = _r2(rng.uniform(1.5, 6.0))
                if opposing:
                    km = float(rng.uniform(1.6, 3.2)) if want_y else float(rng.uniform(1.2, 1.8))
                    kr = float(rng.uniform(1.1, 1.35)) if want_y else float(rng.uniform(1.5, 2.4))
                    m1y, m2y, ry = _r2(m1x * km), _r2(m2x * float(rng.uniform(1.1, 1.6))), _r2(rx * kr)
                else:
                    km = float(rng.uniform(1.4, 2.6)) if want_y else float(rng.uniform(0.4, 0.75))
                    kr = float(rng.uniform(0.55, 0.85)) if want_y else float(rng.uniform(1.3, 2.0))
                    m1y, m2y, ry = _r2(m1x * km), m2x, _r2(rx * kr)
                vx = m1x * m2x / (rx ** 2)
                vy = m1y * m2y / (ry ** 2)
                ratio = vy / vx
                if abs(math.log(ratio)) < 0.25 or (ratio > 1.0) != want_y:
                    continue
                ans = "Y" if vy > vx else "X"
                ineq = ">" if ans == "Y" else "<"
                rm1, rm2, rr = m1y / m1x, m2y / m2x, ry / rx
                p = (
                    f"Two gravitating mass pairs have State X: m1={m1x} kg, m2={m2x} kg, r={rx} m; "
                    f"State Y: m1={m1y} kg, m2={m2y} kg, r={ry} m. "
                    "Which state has the larger gravitational force magnitude? Reply on the final line with ANSWER: X or ANSWER: Y."
                )
                t = _format_cls_trace(
                    step1_law="Newton's law of gravitation scales as F ~ m1 * m2 / r^2 (exponents +1, +1, -2).",
                    step2_ratios=f"m1(Y)/m1(X) = {m1y}/{m1x} = {rm1:.2f}, m2(Y)/m2(X) = {m2y}/{m2x} = {rm2:.2f}, and r(Y)/r(X) = {ry}/{rx} = {rr:.2f}.",
                    step3_calc=f"F(Y)/F(X) = ({rm1:.2f} * {rm2:.2f}) / ({rr:.2f})^2 = {rm1*rm2:.2f} / {rr**2:.2f} = {ratio:.2f} {ineq} 1, so State {ans} has the larger gravitational force.",
                    v2_lines=(
                        "Gravitational force scales as F ~ m1 * m2 / r^2.\n"
                        f"Ratio Y/X = ({m1y}/{m1x}) * ({m2y}/{m2x}) / ({ry}/{rx})^2 = {rm1*rm2:.2f} / {rr**2:.2f} = {ratio:.2f}.\n"
                        f"Since {ratio:.2f} {ineq} 1, State {ans} has the larger gravitational force."
                    ),
                    ans=ans,
                )

            elif law_tag == "kinetic_energy":
                mx = _r2(rng.uniform(1.5, 10.0))
                vx_s = _r2(rng.uniform(2.0, 10.0))
                if opposing:
                    km = float(rng.uniform(2.2, 4.0)) if want_y else float(rng.uniform(1.2, 1.6))
                    kv = float(rng.uniform(0.75, 0.90)) if want_y else float(rng.uniform(0.50, 0.72))
                    my, vy_s = _r2(mx * km), _r2(vx_s * kv)
                else:
                    km = float(rng.uniform(1.2, 2.2)) if want_y else float(rng.uniform(0.45, 0.80))
                    kv = float(rng.uniform(1.2, 1.9)) if want_y else float(rng.uniform(0.50, 0.80))
                    my, vy_s = _r2(mx * km), _r2(vx_s * kv)
                kx = 0.5 * mx * vx_s ** 2
                ky = 0.5 * my * vy_s ** 2
                ratio = ky / kx
                if abs(math.log(ratio)) < 0.25 or (ratio > 1.0) != want_y:
                    continue
                ans = "Y" if ky > kx else "X"
                ineq = ">" if ans == "Y" else "<"
                rm, rv = my / mx, vy_s / vx_s
                p = (
                    f"Compare two moving rigid carts: State X has mass m={mx} kg and speed v={vx_s} m/s; "
                    f"State Y has mass m={my} kg and speed v={vy_s} m/s. "
                    "Which state has greater kinetic energy? End with ANSWER: X or ANSWER: Y."
                )
                t = _format_cls_trace(
                    step1_law="Translational kinetic energy scales as K = (1/2) * m * v^2 (linear in m, quadratic in v).",
                    step2_ratios=f"m(Y)/m(X) = {my}/{mx} = {rm:.2f} and v(Y)/v(X) = {vy_s}/{vx_s} = {rv:.2f}.",
                    step3_calc=f"K(Y)/K(X) = {rm:.2f} * ({rv:.2f})^2 = {rm:.2f} * {rv**2:.2f} = {ratio:.2f} {ineq} 1, so State {ans} has greater kinetic energy.",
                    v2_lines=(
                        "Kinetic energy scales as K = (1/2) m v^2.\n"
                        f"Ratio Y/X = ({my}/{mx}) * ({vy_s}/{vx_s})^2 = {rm:.2f} * {rv**2:.2f} = {ratio:.2f}.\n"
                        f"Since {ratio:.2f} {ineq} 1, State {ans} has greater kinetic energy."
                    ),
                    ans=ans,
                )

            elif law_tag == "centripetal":
                vx_s = _r2(rng.uniform(2.0, 12.0))
                rx = _r2(rng.uniform(1.0, 8.0))
                if opposing:
                    kv = float(rng.uniform(1.5, 2.4)) if want_y else float(rng.uniform(1.1, 1.35))
                    kr = float(rng.uniform(1.15, 1.6)) if want_y else float(rng.uniform(2.2, 3.6))
                    vy_s, ry = _r2(vx_s * kv), _r2(rx * kr)
                else:
                    kv = float(rng.uniform(1.3, 2.0)) if want_y else float(rng.uniform(0.50, 0.78))
                    kr = float(rng.uniform(0.55, 0.85)) if want_y else float(rng.uniform(1.3, 2.2))
                    vy_s, ry = _r2(vx_s * kv), _r2(rx * kr)
                acx = (vx_s ** 2) / rx
                acy = (vy_s ** 2) / ry
                ratio = acy / acx
                if abs(math.log(ratio)) < 0.25 or (ratio > 1.0) != want_y:
                    continue
                ans = "Y" if acy > acx else "X"
                ineq = ">" if ans == "Y" else "<"
                rv, rr = vy_s / vx_s, ry / rx
                p = (
                    f"Two objects move in uniform circular paths: State X has speed v={vx_s} m/s, radius r={rx} m; "
                    f"State Y has speed v={vy_s} m/s, radius r={ry} m. "
                    "Which state has larger centripetal acceleration? Reply on the final line with ANSWER: X or ANSWER: Y."
                )
                t = _format_cls_trace(
                    step1_law="Centripetal acceleration obeys a_c = v^2 / r (v raised to +2, r raised to -1).",
                    step2_ratios=f"v(Y)/v(X) = {vy_s}/{vx_s} = {rv:.2f} and r(Y)/r(X) = {ry}/{rx} = {rr:.2f}.",
                    step3_calc=f"a_c(Y)/a_c(X) = ({rv:.2f})^2 / {rr:.2f} = {rv**2:.2f} / {rr:.2f} = {ratio:.2f} {ineq} 1, so State {ans} has larger centripetal acceleration.",
                    v2_lines=(
                        "Centripetal acceleration is a_c = v^2 / r.\n"
                        f"Ratio Y/X = ({vy_s}/{vx_s})^2 / ({ry}/{rx}) = {rv**2:.2f} / {rr:.2f} = {ratio:.2f}.\n"
                        f"Because {ratio:.2f} {ineq} 1, State {ans} has larger centripetal acceleration."
                    ),
                    ans=ans,
                )

            elif law_tag == "pendulum":
                lx = _r2(rng.uniform(0.8, 5.0))
                gx = _r2(rng.uniform(3.0, 12.0))
                if opposing:
                    kl = float(rng.uniform(2.0, 3.6)) if want_y else float(rng.uniform(1.15, 1.45))
                    kg = float(rng.uniform(1.1, 1.4)) if want_y else float(rng.uniform(2.0, 3.5))
                    ly, gy = _r2(lx * kl), _r2(gx * kg)
                else:
                    kl = float(rng.uniform(1.5, 2.8)) if want_y else float(rng.uniform(0.35, 0.70))
                    kg = float(rng.uniform(0.55, 0.85)) if want_y else float(rng.uniform(1.4, 2.5))
                    ly, gy = _r2(lx * kl), _r2(gx * kg)
                tx = math.sqrt(lx / gx)
                ty = math.sqrt(ly / gy)
                ratio = ty / tx
                if abs(math.log(ratio)) < 0.20 or (ratio > 1.0) != want_y:
                    continue
                ans = "Y" if ty > tx else "X"
                ineq = ">" if ans == "Y" else "<"
                rl, rg = ly / lx, gy / gx
                p = (
                    f"Two small-angle simple pendulums have State X: length L={lx} m, gravity g={gx} m/s^2; "
                    f"State Y: length L={ly} m, gravity g={gy} m/s^2. "
                    "Which pendulum has the longer oscillation period? End with ANSWER: X or ANSWER: Y."
                )
                t = _format_cls_trace(
                    step1_law="Simple pendulum period scales with fractional exponents as T = 2*pi * L^(1/2) * g^(-1/2) = 2*pi * sqrt(L / g).",
                    step2_ratios=f"L(Y)/L(X) = {ly}/{lx} = {rl:.2f} and g(Y)/g(X) = {gy}/{gx} = {rg:.2f}.",
                    step3_calc=f"T(Y)/T(X) = sqrt({rl:.2f}) / sqrt({rg:.2f}) = {math.sqrt(rl):.2f} / {math.sqrt(rg):.2f} = {ratio:.2f} {ineq} 1, so State {ans} has the longer period.",
                    v2_lines=(
                        "Simple pendulum period scales as T = 2*pi*sqrt(L / g).\n"
                        f"Ratio Y/X = sqrt(({ly}/{lx}) / ({gy}/{gx})) = sqrt({rl/rg:.2f}) = {ratio:.2f}.\n"
                        f"Since {ratio:.2f} {ineq} 1, State {ans} has the longer period."
                    ),
                    ans=ans,
                )

            elif law_tag == "string_wave":
                tx_f = _r2(rng.uniform(10.0, 80.0))
                mux = _r2(rng.uniform(0.05, 0.40))
                if opposing:
                    kt = float(rng.uniform(2.2, 4.0)) if want_y else float(rng.uniform(1.15, 1.45))
                    km = float(rng.uniform(1.1, 1.4)) if want_y else float(rng.uniform(2.2, 4.0))
                    ty_f, muy = _r2(tx_f * kt), _r2(mux * km)
                else:
                    kt = float(rng.uniform(1.5, 2.8)) if want_y else float(rng.uniform(0.35, 0.70))
                    km = float(rng.uniform(0.45, 0.80)) if want_y else float(rng.uniform(1.5, 2.8))
                    ty_f, muy = _r2(tx_f * kt), _r2(mux * km)
                vx = math.sqrt(tx_f / mux)
                vy = math.sqrt(ty_f / muy)
                ratio = vy / vx
                if abs(math.log(ratio)) < 0.20 or (ratio > 1.0) != want_y:
                    continue
                ans = "Y" if vy > vx else "X"
                ineq = ">" if ans == "Y" else "<"
                rf, rmu = ty_f / tx_f, muy / mux
                p = (
                    f"Two taut mechanical strings have State X: tension F={tx_f} N, linear mass density mu={mux} kg/m; "
                    f"State Y: tension F={ty_f} N, linear mass density mu={muy} kg/m. "
                    "Which string supports the faster transverse wave speed? Reply with ANSWER: X or ANSWER: Y."
                )
                t = _format_cls_trace(
                    step1_law="Transverse string wave speed scales as c = F^(1/2) * mu^(-1/2) = sqrt(F / mu).",
                    step2_ratios=f"F(Y)/F(X) = {ty_f}/{tx_f} = {rf:.2f} and mu(Y)/mu(X) = {muy}/{mux} = {rmu:.2f}.",
                    step3_calc=f"c(Y)/c(X) = sqrt({rf:.2f}) / sqrt({rmu:.2f}) = {math.sqrt(rf):.2f} / {math.sqrt(rmu):.2f} = {ratio:.2f} {ineq} 1, so State {ans} has the faster wave speed.",
                    v2_lines=(
                        "Transverse wave speed on a string is c = sqrt(F / mu).\n"
                        f"Ratio Y/X = sqrt(({ty_f}/{tx_f}) / ({muy}/{mux})) = sqrt({rf/rmu:.2f}) = {ratio:.2f}.\n"
                        f"Because {ratio:.2f} {ineq} 1, State {ans} has the faster wave speed."
                    ),
                    ans=ans,
                )

            elif law_tag == "electric_power":
                vx_v = _r2(rng.uniform(4.0, 24.0))
                rx_o = _r2(rng.uniform(2.0, 20.0))
                if opposing:
                    kv = float(rng.uniform(1.5, 2.4)) if want_y else float(rng.uniform(1.1, 1.35))
                    kr = float(rng.uniform(1.1, 1.5)) if want_y else float(rng.uniform(2.3, 3.8))
                    vy_v, ry_o = _r2(vx_v * kv), _r2(rx_o * kr)
                else:
                    kv = float(rng.uniform(1.3, 2.0)) if want_y else float(rng.uniform(0.50, 0.78))
                    kr = float(rng.uniform(0.50, 0.85)) if want_y else float(rng.uniform(1.3, 2.2))
                    vy_v, ry_o = _r2(vx_v * kv), _r2(rx_o * kr)
                px = (vx_v ** 2) / rx_o
                py = (vy_v ** 2) / ry_o
                ratio = py / px
                if abs(math.log(ratio)) < 0.25 or (ratio > 1.0) != want_y:
                    continue
                ans = "Y" if py > px else "X"
                ineq = ">" if ans == "Y" else "<"
                rv, rr = vy_v / vx_v, ry_o / rx_o
                p = (
                    f"Two DC resistor circuits have State X: voltage V={vx_v} V, resistance R={rx_o} ohm; "
                    f"State Y: voltage V={vy_v} V, resistance R={ry_o} ohm. "
                    "Which circuit dissipates higher electrical power? End with ANSWER: X or ANSWER: Y."
                )
                t = _format_cls_trace(
                    step1_law="Resistive electrical power scales as P = V^2 / R (voltage squared divided by resistance).",
                    step2_ratios=f"V(Y)/V(X) = {vy_v}/{vx_v} = {rv:.2f} and R(Y)/R(X) = {ry_o}/{rx_o} = {rr:.2f}.",
                    step3_calc=f"P(Y)/P(X) = ({rv:.2f})^2 / {rr:.2f} = {rv**2:.2f} / {rr:.2f} = {ratio:.2f} {ineq} 1, so State {ans} dissipates higher power.",
                    v2_lines=(
                        "Electrical power dissipated across a resistor is P = V^2 / R.\n"
                        f"Ratio Y/X = ({vy_v}/{vx_v})^2 / ({ry_o}/{rx_o}) = {rv**2:.2f} / {rr:.2f} = {ratio:.2f}.\n"
                        f"Since {ratio:.2f} {ineq} 1, State {ans} dissipates higher power."
                    ),
                    ans=ans,
                )

            elif law_tag == "blackbody":
                ax = _r2(rng.uniform(1.0, 8.0))
                tx = _r2(rng.uniform(250.0, 900.0))
                if opposing:
                    ka = float(rng.uniform(2.5, 4.5)) if want_y else float(rng.uniform(1.2, 1.6))
                    kt = float(rng.uniform(0.88, 0.96)) if want_y else float(rng.uniform(0.62, 0.78))
                    ay, ty = _r2(ax * ka), _r2(tx * kt)
                else:
                    ka = float(rng.uniform(1.2, 2.2)) if want_y else float(rng.uniform(0.45, 0.80))
                    kt = float(rng.uniform(1.15, 1.50)) if want_y else float(rng.uniform(0.65, 0.85))
                    ay, ty = _r2(ax * ka), _r2(tx * kt)
                px = ax * (tx ** 4)
                py = ay * (ty ** 4)
                ratio = py / px
                if abs(math.log(ratio)) < 0.25 or (ratio > 1.0) != want_y:
                    continue
                ans = "Y" if py > px else "X"
                ineq = ">" if ans == "Y" else "<"
                ra, rt = ay / ax, ty / tx
                p = (
                    f"Two ideal blackbody radiators have State X: surface area A={ax} m^2, temperature T={tx} K; "
                    f"State Y: surface area A={ay} m^2, temperature T={ty} K. "
                    "Which state emits greater total thermal radiation power? Reply with ANSWER: X or ANSWER: Y."
                )
                t = _format_cls_trace(
                    step1_law="By the Stefan-Boltzmann law, blackbody power scales as P ~ A * T^4 (linear in area A, fourth power in T).",
                    step2_ratios=f"A(Y)/A(X) = {ay}/{ax} = {ra:.2f} and T(Y)/T(X) = {ty}/{tx} = {rt:.2f}.",
                    step3_calc=f"P(Y)/P(X) = {ra:.2f} * ({rt:.2f})^4 = {ra:.2f} * {rt**4:.2f} = {ratio:.2f} {ineq} 1, so State {ans} emits more power.",
                    v2_lines=(
                        "By Stefan-Boltzmann law, radiated power scales as P ~ A * T^4.\n"
                        f"Ratio Y/X = ({ay}/{ax}) * ({ty}/{tx})^4 = {ra:.2f} * {rt**4:.2f} = {ratio:.2f}.\n"
                        f"Because {ratio:.2f} {ineq} 1, State {ans} radiates more power."
                    ),
                    ans=ans,
                )

            elif law_tag == "ideal_gas":
                nx = _r2(rng.uniform(1.0, 6.0))
                tx = _r2(rng.uniform(250.0, 600.0))
                vx_vol = _r2(rng.uniform(1.0, 6.0))
                if opposing:
                    kn = float(rng.uniform(1.8, 3.2)) if want_y else float(rng.uniform(1.1, 1.4))
                    kt = float(rng.uniform(1.1, 1.5)) if want_y else float(rng.uniform(1.05, 1.25))
                    kv = float(rng.uniform(1.1, 1.4)) if want_y else float(rng.uniform(2.2, 3.4))
                    ny, ty, vy_vol = _r2(nx * kn), _r2(tx * kt), _r2(vx_vol * kv)
                else:
                    kn = float(rng.uniform(1.3, 2.2)) if want_y else float(rng.uniform(0.45, 0.78))
                    kt = float(rng.uniform(1.15, 1.6)) if want_y else float(rng.uniform(0.60, 0.85))
                    kv = float(rng.uniform(0.60, 0.90)) if want_y else float(rng.uniform(1.2, 2.0))
                    ny, ty, vy_vol = _r2(nx * kn), _r2(tx * kt), _r2(vx_vol * kv)
                px = nx * tx / vx_vol
                py = ny * ty / vy_vol
                ratio = py / px
                if abs(math.log(ratio)) < 0.25 or (ratio > 1.0) != want_y:
                    continue
                ans = "Y" if py > px else "X"
                ineq = ">" if ans == "Y" else "<"
                rn, rt, rv = ny / nx, ty / tx, vy_vol / vx_vol
                p = (
                    f"Two sealed containers of ideal gas have State X: n={nx} mol, T={tx} K, volume V={vx_vol} m^3; "
                    f"State Y: n={ny} mol, T={ty} K, volume V={vy_vol} m^3. "
                    "Which container has higher gas pressure? End with ANSWER: X or ANSWER: Y."
                )
                t = _format_cls_trace(
                    step1_law="Ideal gas pressure obeys P = n * R * T / V ~ n * T / V (three-variable ratio).",
                    step2_ratios=f"n(Y)/n(X) = {rn:.2f}, T(Y)/T(X) = {rt:.2f}, and V(Y)/V(X) = {rv:.2f}.",
                    step3_calc=f"P(Y)/P(X) = ({rn:.2f} * {rt:.2f}) / {rv:.2f} = {rn*rt:.2f} / {rv:.2f} = {ratio:.2f} {ineq} 1, so State {ans} has higher pressure.",
                    v2_lines=(
                        "Ideal gas pressure obeys P = n R T / V ~ n * T / V.\n"
                        f"Ratio Y/X = ({ny}/{nx}) * ({ty}/{tx}) / ({vy_vol}/{vx_vol}) = {rn*rt:.2f} / {rv:.2f} = {ratio:.2f}.\n"
                        f"Since {ratio:.2f} {ineq} 1, State {ans} has higher gas pressure."
                    ),
                    ans=ans,
                )

            elif law_tag == "escape_speed":
                mx = _r2(rng.uniform(1.0, 10.0))
                rx = _r2(rng.uniform(1.0, 6.0))
                if opposing:
                    km = float(rng.uniform(2.2, 4.0)) if want_y else float(rng.uniform(1.15, 1.45))
                    kr = float(rng.uniform(1.1, 1.4)) if want_y else float(rng.uniform(2.2, 4.0))
                    my, ry = _r2(mx * km), _r2(rx * kr)
                else:
                    km = float(rng.uniform(1.6, 3.0)) if want_y else float(rng.uniform(0.35, 0.70))
                    kr = float(rng.uniform(0.50, 0.85)) if want_y else float(rng.uniform(1.5, 2.8))
                    my, ry = _r2(mx * km), _r2(rx * kr)
                vx = math.sqrt(mx / rx)
                vy = math.sqrt(my / ry)
                ratio = vy / vx
                if abs(math.log(ratio)) < 0.20 or (ratio > 1.0) != want_y:
                    continue
                ans = "Y" if vy > vx else "X"
                ineq = ">" if ans == "Y" else "<"
                rm, rr = my / mx, ry / rx
                p = (
                    f"Two spherical planets (in Earth units) have State X: mass M={mx}, radius R={rx}; "
                    f"State Y: mass M={my}, radius R={ry}. "
                    "Which planet has the higher surface escape speed? Reply on the final line with ANSWER: X or ANSWER: Y."
                )
                t = _format_cls_trace(
                    step1_law="Surface escape speed scales with fractional exponents as v_esc = sqrt(2 * G * M / R) ~ M^(1/2) * R^(-1/2).",
                    step2_ratios=f"M(Y)/M(X) = {my}/{mx} = {rm:.2f} and R(Y)/R(X) = {ry}/{rx} = {rr:.2f}.",
                    step3_calc=f"v_esc(Y)/v_esc(X) = sqrt({rm:.2f}) / sqrt({rr:.2f}) = {math.sqrt(rm):.2f} / {math.sqrt(rr):.2f} = {ratio:.2f} {ineq} 1, so State {ans} has higher escape speed.",
                    v2_lines=(
                        "Surface escape speed scales as v_esc = sqrt(2 G M / R) ~ sqrt(M / R).\n"
                        f"Ratio Y/X = sqrt(({my}/{mx}) / ({ry}/{rx})) = sqrt({rm/rr:.2f}) = {ratio:.2f}.\n"
                        f"Because {ratio:.2f} {ineq} 1, State {ans} has higher escape speed."
                    ),
                    ans=ans,
                )

            else:
                dpx = _r2(rng.uniform(10.0, 60.0))
                rx = _r2(rng.uniform(1.0, 3.0))
                lx = _r2(rng.uniform(1.0, 5.0))
                if opposing:
                    kp = float(rng.uniform(1.2, 1.8)) if want_y else float(rng.uniform(1.2, 1.6))
                    kr = float(rng.uniform(1.25, 1.55)) if want_y else float(rng.uniform(0.70, 0.85))
                    kl = float(rng.uniform(1.1, 1.4)) if want_y else float(rng.uniform(1.1, 1.5))
                    dpy, ry, ly = _r2(dpx * kp), _r2(rx * kr), _r2(lx * kl)
                else:
                    kp = float(rng.uniform(1.2, 2.0)) if want_y else float(rng.uniform(0.50, 0.80))
                    kr = float(rng.uniform(1.15, 1.40)) if want_y else float(rng.uniform(0.70, 0.88))
                    kl = float(rng.uniform(0.65, 0.95)) if want_y else float(rng.uniform(1.2, 1.9))
                    dpy, ry, ly = _r2(dpx * kp), _r2(rx * kr), _r2(lx * kl)
                qx = dpx * (rx ** 4) / lx
                qy = dpy * (ry ** 4) / ly
                ratio = qy / qx
                if abs(math.log(ratio)) < 0.25 or (ratio > 1.0) != want_y:
                    continue
                ans = "Y" if qy > qx else "X"
                ineq = ">" if ans == "Y" else "<"
                rp, rr, rl = dpy / dpx, ry / rx, ly / lx
                p = (
                    f"Two cylindrical pipes carry the same viscous fluid in laminar flow: "
                    f"State X has pressure drop dP={dpx} kPa, radius r={rx} mm, length L={lx} m; "
                    f"State Y has pressure drop dP={dpy} kPa, radius r={ry} mm, length L={ly} m. "
                    "Which pipe has the larger volumetric flow rate? End with ANSWER: X or ANSWER: Y."
                )
                t = _format_cls_trace(
                    step1_law="By Poiseuille's law (equal viscosity), volumetric flow rate scales as Q ~ dP * r^4 / L (exponents +1, +4, -1).",
                    step2_ratios=f"dP(Y)/dP(X) = {rp:.2f}, r(Y)/r(X) = {rr:.2f}, and L(Y)/L(X) = {rl:.2f}.",
                    step3_calc=f"Q(Y)/Q(X) = {rp:.2f} * ({rr:.2f})^4 / {rl:.2f} = {rp * rr**4:.2f} / {rl:.2f} = {ratio:.2f} {ineq} 1, so State {ans} has larger laminar flow rate.",
                    v2_lines=(
                        "By Poiseuille's law (same viscosity), volumetric flow rate scales as Q ~ dP * r^4 / L.\n"
                        f"Ratio Y/X = ({dpy}/{dpx}) * ({ry}/{rx})^4 / ({ly}/{lx}) = {rp * rr**4:.2f} / {rl:.2f} = {ratio:.2f}.\n"
                        f"Since {ratio:.2f} {ineq} 1, State {ans} has larger laminar flow rate."
                    ),
                    ans=ans,
                )

            if _try_emit(law_tag, p, t, ans):
                added += 1

        if added < target_n:
            raise RuntimeError(f"Generated only {added}/{target_n} classical ratio items for {law_tag}")

    return records


def build_disjoint_text_replay_items(
    n_items: int = 500,
    seed: int = 20261126,
) -> list[dict[str, Any]]:
    """Programmatically generate off-target general physics & math replay items strictly disjoint from eval suites."""
    rng = np.random.default_rng(seed)
    eval_ret_prompts = {_normalize_text_for_overlap(it.prompt) for it in build_general_retention_suite()}
    eval_txt_prompts = {_normalize_text_for_overlap(it.prompt) for it in build_text_law_knowledge_suite()}
    banned_prompts = eval_ret_prompts | eval_txt_prompts

    seen_prompts: set[str] = set()
    records: list[dict[str, Any]] = []

    def _try_add(category: str, prompt: str, trace: str, answer: str) -> bool:
        norm_p = _normalize_text_for_overlap(prompt)
        if norm_p in banned_prompts or norm_p in seen_prompts:
            return False
        combined = f"{prompt}\n{trace}".lower()
        for bad in HELDOUT_LAW_FORBIDDEN_TOKENS:
            if bad in combined:
                raise AssertionError(f"Held-out law token {bad!r} appeared in text replay: {prompt!r}")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in combined:
                raise AssertionError(f"Forbidden token {bad!r} appeared in text replay: {prompt!r}")
        got = normalize_generic_answer(parse_generic_answer(trace))
        want = normalize_generic_answer(answer)
        if got != want:
            raise AssertionError(f"Text replay trace mismatch: got={got!r}, want={want!r}, trace={trace!r}")
        seen_prompts.add(norm_p)
        idx = len(records)
        records.append(
            {
                "member_id": f"rep_{category}_{idx:04d}",
                "pair_id": f"rep_{category}_{idx:04d}",
                "pair_kind": "text_replay",
                "split": "train_replay",
                "law_id": REPLAY_LAW_ID,
                "category": category,
                "target_observable": None,
                "wording_family": REPLAY_WORDING_FAMILY,
                "prompt": prompt,
                "image_path": None,
                "answer": answer,
                "worked_trace": trace,
            }
        )
        return True

    n_math = int(round(n_items * 0.30))
    n_mech = int(round(n_items * 0.22))
    n_em = int(round(n_items * 0.20))
    n_thermo = int(round(n_items * 0.14))
    n_plasma = n_items - (n_math + n_mech + n_em + n_thermo)

    # 1. Math
    added = 0
    for _ in range(n_math * 20):
        if added >= n_math:
            break
        kind = int(rng.integers(0, 8))
        if kind == 0:
            a = int(rng.integers(11, 39))
            b = int(rng.integers(12, 37))
            if (a, b) in ((17, 23), (23, 17)):
                continue
            ans = str(a * b)
            p = f"Compute {a} * {b}. Reply on the last line with ANSWER: <integer>."
            t = f"Multiply {a} by {b}: {a} * {b} = {ans}.\nANSWER: {ans}"
        elif kind == 1:
            a = int(rng.integers(2, 10))
            x = int(rng.integers(3, 25))
            b = int(rng.integers(2, 30))
            c = a * x - b
            if (a, b, c) == (3, 11, 25):
                continue
            ans = str(x)
            p = f"Solve for x: {a}x - {b} = {c}. Reply on the last line with ANSWER: <integer>."
            t = f"Add {b} to both sides: {a}x = {c + b}.\nDivide by {a}: x = {x}.\nANSWER: {ans}"
        elif kind == 2:
            n = int(rng.integers(2, 6))
            x = int(rng.integers(2, 6))
            if (n, x) == (4, 2):
                continue
            val = n * (x ** (n - 1))
            ans = str(val)
            p = f"Compute the derivative of x^{n} evaluated at x = {x}. Reply on the last line with ANSWER: <integer>."
            t = f"d/dx(x^{n}) = {n}x^{n - 1}.\nEvaluating at x = {x} gives {n} * {x}^{n - 1} = {val}.\nANSWER: {ans}"
        elif kind == 3:
            c = int(rng.integers(2, 9))
            b = int(rng.integers(2, 9))
            if (c, b) == (2, 5):
                continue
            val = c * b * b
            ans = str(val)
            p = f"Evaluate the definite integral of {2 * c}x from x = 0 to x = {b}. Reply on the last line with ANSWER: <integer>."
            t = f"The antiderivative of {2 * c}x is {c}x^2.\nEvaluating from 0 to {b} gives {c} * {b}^2 = {val}.\nANSWER: {ans}"
        elif kind == 4:
            g = int(rng.integers(3, 19))
            u, v = int(rng.integers(2, 11)), int(rng.integers(2, 11))
            if math.gcd(u, v) != 1 or (g * u, g * v) in ((84, 126), (126, 84)):
                continue
            ans = str(g)
            p = f"What is the greatest common divisor of {g * u} and {g * v}? Reply on the last line with ANSWER: <integer>."
            t = f"Factoring gives {g * u} = {g}*{u} and {g * v} = {g}*{v} with gcd({u},{v})=1.\nTherefore gcd = {g}.\nANSWER: {ans}"
        elif kind == 5:
            a, b, c, d = [int(rng.integers(1, 10)) for _ in range(4)]
            if (a, b, c, d) == (4, 2, 3, 5):
                continue
            det = a * d - b * c
            ans = str(det)
            p = f"Compute the determinant of [[{a}, {b}], [{c}, {d}]]. Reply on the last line with ANSWER: <integer>."
            t = f"det = ({a})({d}) - ({b})({c}) = {a * d} - {b * c} = {det}.\nANSWER: {ans}"
        elif kind == 6:
            n = int(rng.integers(5, 31))
            if n == 10:
                continue
            val = n * (n + 1) // 2
            ans = str(val)
            p = f"Sum the first {n} positive integers (1 + 2 + ... + {n}). Reply on the last line with ANSWER: <integer>."
            t = f"Using the arithmetic series formula n(n+1)/2 = {n}*{n + 1}/2 = {val}.\nANSWER: {ans}"
        else:
            n = int(rng.integers(4, 11))
            k = n - 2
            if (n, k) == (7, 5):
                continue
            val = n * (n - 1)
            ans = str(val)
            p = f"Compute {n}! / {k}!. Reply on the last line with ANSWER: <integer>."
            t = f"Canceling {k}! leaves {n} * {n - 1} = {val}.\nANSWER: {ans}"
        if _try_add("math", p, t, ans):
            added += 1

    # 2. Mechanics
    added = 0
    for _ in range(n_mech * 20):
        if added >= n_mech:
            break
        kind = int(rng.integers(0, 6))
        if kind == 0:
            m = int(rng.integers(2, 20))
            a = int(rng.integers(2, 15))
            if (m, a) == (4, 3):
                continue
            val = m * a
            p = f"A {m} kg block accelerates at {a} m/s^2. What is the net force in N? Reply with ANSWER: <integer>."
            t = f"By Newton's second law, F = m * a = {m} * {a} = {val} N.\nANSWER: {val}"
            ans = str(val)
        elif kind == 1:
            m = int(rng.integers(1, 12)) * 2
            v = int(rng.integers(2, 14))
            if (m, v) == (2, 6):
                continue
            val = (m * v * v) // 2
            p = f"A {m} kg cart moves at {v} m/s. What is its kinetic energy in J? Reply with ANSWER: <integer>."
            t = f"KE = (1/2) m v^2 = 0.5 * {m} * {v}^2 = {val} J.\nANSWER: {val}"
            ans = str(val)
        elif kind == 2:
            f = int(rng.integers(5, 45))
            d = int(rng.integers(2, 15))
            if (f, d) == (20, 5):
                continue
            val = f * d
            p = f"A constant {f} N force moves a sled {d} m along the force direction. Work done in J? Reply with ANSWER: <integer>."
            t = f"W = F * d = {f} * {d} = {val} J.\nANSWER: {val}"
            ans = str(val)
        elif kind == 3:
            m = int(rng.integers(2, 18))
            v = int(rng.integers(2, 16))
            if (m, v) == (3, 4):
                continue
            val = m * v
            p = f"A {m} kg glider traveling at {v} m/s has what momentum magnitude in kg*m/s? Reply with ANSWER: <integer>."
            t = f"p = m * v = {m} * {v} = {val} kg*m/s.\nANSWER: {val}"
            ans = str(val)
        elif kind == 4:
            a = int(rng.integers(1, 10)) * 2
            tm = int(rng.integers(2, 12))
            if (a, tm) == (4, 5):
                continue
            val = (a * tm * tm) // 2
            p = f"Starting from rest at constant acceleration {a} m/s^2 for {tm} s, what distance in m is covered? Reply with ANSWER: <integer>."
            t = f"d = (1/2) a t^2 = 0.5 * {a} * {tm}^2 = {val} m.\nANSWER: {val}"
            ans = str(val)
        else:
            pw = int(rng.integers(5, 50))
            tm = int(rng.integers(3, 25))
            w = pw * tm
            if (w, tm) == (600, 15):
                continue
            p = f"What average power in W is delivered when {w} J of work is done uniformly in {tm} s? Reply with ANSWER: <integer>."
            t = f"P = W / t = {w} / {tm} = {pw} W.\nANSWER: {pw}"
            ans = str(pw)
        if _try_add("mechanics", p, t, ans):
            added += 1

    # 3. Electromagnetism
    added = 0
    for _ in range(n_em * 20):
        if added >= n_em:
            break
        kind = int(rng.integers(0, 6))
        if kind == 0:
            r = int(rng.integers(2, 20))
            cur = int(rng.integers(2, 18))
            v = r * cur
            if (v, r) == (12, 4):
                continue
            p = f"A {v} V DC source drives a {r} ohm resistor. What is the current in A? Reply with ANSWER: <integer>."
            t = f"By Ohm's law, I = V / R = {v} / {r} = {cur} A.\nANSWER: {cur}"
            ans = str(cur)
        elif kind == 1:
            r = int(rng.integers(2, 25)) * 2
            if r == 6:
                continue
            val = r // 2
            p = f"Two identical {r} ohm resistors connected in parallel have what equivalent resistance in ohms? Reply with ANSWER: <integer>."
            t = f"For two equal parallel resistors, R_eq = R / 2 = {r} / 2 = {val} ohms.\nANSWER: {val}"
            ans = str(val)
        elif kind == 2:
            r1 = int(rng.integers(2, 30))
            r2 = int(rng.integers(2, 30))
            if (r1, r2) == (6, 6):
                continue
            val = r1 + r2
            p = f"A {r1} ohm resistor and a {r2} ohm resistor in series have what total resistance in ohms? Reply with ANSWER: <integer>."
            t = f"In series, R_tot = {r1} + {r2} = {val} ohms.\nANSWER: {val}"
            ans = str(val)
        elif kind == 3:
            cur = int(rng.integers(2, 10))
            r = int(rng.integers(2, 20))
            if (cur, r) == (2, 5):
                continue
            val = cur * cur * r
            p = f"What electrical power in W is dissipated when {cur} A flows through a {r} ohm resistor? Reply with ANSWER: <integer>."
            t = f"P = I^2 * R = {cur}^2 * {r} = {val} W.\nANSWER: {val}"
            ans = str(val)
        elif kind == 4:
            c = int(rng.integers(2, 40))
            v = int(rng.integers(2, 30))
            if (c, v) == (10, 10):
                continue
            val = c * v
            p = f"A {c} uF capacitor charged to {v} V stores what charge in uC? Reply with ANSWER: <integer>."
            t = f"Q = C * V = {c} * {v} = {val} uC.\nANSWER: {val}"
            ans = str(val)
        else:
            f = int(rng.integers(10, 120))
            lam = int(rng.integers(2, 20))
            if (f, lam) == (50, 4):
                continue
            val = f * lam
            p = f"A traveling wave has frequency {f} Hz and wavelength {lam} m. What is its propagation speed in m/s? Reply with ANSWER: <integer>."
            t = f"v = f * lambda = {f} * {lam} = {val} m/s.\nANSWER: {val}"
            ans = str(val)
        if _try_add("em", p, t, ans):
            added += 1

    # 4. Thermodynamics
    added = 0
    for _ in range(n_thermo * 25):
        if added >= n_thermo:
            break
        kind = int(rng.integers(0, 5))
        if kind == 0:
            k = int(rng.integers(3, 12))
            p = f"For an ideal gas at constant temperature, if volume decreases by a factor of {k}, pressure multiplies by what integer? Reply with ANSWER: <integer>."
            t = f"By Boyle's law (P V = const), dividing V by {k} multiplies P by {k}.\nANSWER: {k}"
            ans = str(k)
        elif kind == 1:
            t_cold = int(rng.integers(2, 6)) * 100
            eff = int(rng.choice([20, 25, 40, 60, 75, 80]))
            num = t_cold * 100
            den = 100 - eff
            if num % den != 0:
                continue
            t_hot = num // den
            if (t_hot, t_cold) == (600, 300):
                continue
            p = f"What is the Carnot efficiency (as a percentage integer) between T_hot = {t_hot} K and T_cold = {t_cold} K? Reply with ANSWER: <integer>."
            t = f"Efficiency = (1 - {t_cold}/{t_hot}) * 100% = {eff}%.\nANSWER: {eff}"
            ans = str(eff)
        elif kind == 2:
            c_deg = int(rng.integers(-50, 250))
            if c_deg == 27:
                continue
            kelvin = c_deg + 273
            p = f"Convert {c_deg} degrees Celsius to Kelvin (using 273). Reply with ANSWER: <integer>."
            t = f"T(K) = {c_deg} + 273 = {kelvin} K.\nANSWER: {kelvin}"
            ans = str(kelvin)
        elif kind == 3:
            q_in = int(rng.integers(50, 400))
            w_out = int(rng.integers(10, q_in - 5))
            du = q_in - w_out
            p = f"A gas absorbs {q_in} J of heat and does {w_out} J of work on its surroundings. What is the change in internal energy in J? Reply with ANSWER: <integer>."
            t = f"By the first law, Delta U = Q - W = {q_in} - {w_out} = {du} J.\nANSWER: {du}"
            ans = str(du)
        else:
            k = int(rng.integers(3, 6))
            val = k ** 4
            p = f"If the absolute temperature of a blackbody multiplies by {k}, total radiated power multiplies by what integer? Reply with ANSWER: <integer>."
            t = f"By Stefan-Boltzmann (P ~ T^4), power multiplies by {k}^4 = {val}.\nANSWER: {val}"
            ans = str(val)
        if _try_add("thermo", p, t, ans):
            added += 1

    # 5. Basic plasma fundamentals (STRICTLY ZERO mention of held-out {D, E, F, G}!)
    added = 0
    for _ in range(n_plasma * 30):
        if added >= n_plasma:
            break
        kind = int(rng.integers(0, 6))
        if kind == 0:
            m = int(rng.integers(3, 12))
            p = f"If electron density increases by a factor of {m * m} at fixed geometry, the electron plasma frequency multiplies by what integer? Reply with ANSWER: <integer>."
            t = f"Plasma frequency scales as sqrt(n_e), so multiplying n_e by {m * m} multiplies omega_pe by {m}.\nANSWER: {m}"
            ans = str(m)
        elif kind == 1:
            k = int(rng.integers(3, 15))
            p = f"If magnetic field B multiplies by {k} at fixed ion mass and charge, the ion cyclotron frequency multiplies by what integer? Reply with ANSWER: <integer>."
            t = f"Cyclotron frequency omega_ci = q B / m is linear in B, so it multiplies by {k}.\nANSWER: {k}"
            ans = str(k)
        elif kind == 2:
            k = int(rng.integers(3, 12))
            p = f"If magnetic field B multiplies by {k} at fixed perpendicular particle speed, the Larmor radius changes by what factor? Reply with ANSWER: <fraction>."
            t = f"Larmor radius r_L = m v_perp / (|q| B) scales as 1/B, so it changes by 1/{k}.\nANSWER: 1/{k}"
            ans = f"1/{k}"
        elif kind == 3:
            kn = int(rng.integers(2, 9))
            kt = int(rng.integers(2, 9))
            if (kn, kt) == (2, 2):
                continue
            val = kn * kt
            p = f"If electron density multiplies by {kn} and electron temperature multiplies by {kt}, ideal electron thermal pressure multiplies by what integer? Reply with ANSWER: <integer>."
            t = f"Since p_e = n_e k_B T_e, pressure multiplies by {kn} * {kt} = {val}.\nANSWER: {val}"
            ans = str(val)
        elif kind == 4:
            k = int(rng.integers(2, 12))
            if k == 3:
                continue
            val = k * k
            p = f"If toroidal magnetic field B_T multiplies by {k}, magnetic pressure B_T^2 / (2 mu_0) multiplies by what integer? Reply with ANSWER: <integer>."
            t = f"Magnetic pressure scales as B_T^2, so it multiplies by {k}^2 = {val}.\nANSWER: {val}"
            ans = str(val)
        else:
            m = int(rng.integers(3, 11))
            p = f"At fixed electron density, if electron temperature multiplies by {m * m}, the electron Debye length multiplies by what integer? Reply with ANSWER: <integer>."
            t = f"Debye length scales as sqrt(T_e / n_e), so multiplying T_e by {m * m} multiplies lambda_D by {m}.\nANSWER: {m}"
            ans = str(m)
        if _try_add("plasma_basic", p, t, ans):
            added += 1

    if len(records) < n_items:
        raise RuntimeError(f"Generated only {len(records)}/{n_items} unique disjoint text replay items")
    return records[:n_items]


def verify_stage2_records(
    train_abc: list[dict[str, Any]],
    val_abc: list[dict[str, Any]],
    text_replay: list[dict[str, Any]],
    grpo_pairs: list[dict[str, Any]],
    used_d3d_shots: set[str],
    used_mast_shots: set[int],
    eval_d3d_shots: set[str],
    eval_mast_shots: set[int],
) -> dict[str, Any]:
    """Run hard anti-leakage and format assertions over all Stage-2 splits."""
    heldout_set = set(HELDOUT_LAWS)
    train_set = set(TRAIN_LAWS)
    eval_fams = set(EVAL_WORDING_FAMILIES.keys())
    train_fams = set(TRAIN_WORDING_FAMILIES.keys())

    ret_prompts = {_normalize_text_for_overlap(it.prompt) for it in build_general_retention_suite()}
    txt_prompts = {_normalize_text_for_overlap(it.prompt) for it in build_text_law_knowledge_suite()}

    def _check_visual_rec(rec: dict[str, Any], split_label: str) -> None:
        law = rec["law_id"]
        fam = rec["wording_family"]
        if law in heldout_set or law not in train_set:
            raise AssertionError(f"[{split_label}] Illegal law_id {law!r} in {rec['member_id']}")
        if fam in eval_fams or fam not in train_fams:
            raise AssertionError(f"[{split_label}] Illegal wording_family {fam!r} in {rec['member_id']}")
        prompt = rec["prompt"]
        assert_prompt_leak_free(prompt)
        body = prompt.replace(VISUAL_CHANNEL_LEGEND, "")
        if re.search(r"\d", body):
            raise AssertionError(f"[{split_label}] Digit leaked into visual prompt body: {body!r}")
        trace = rec.get("worked_trace", "")
        if not trace or not trace.strip():
            raise AssertionError(f"[{split_label}] Empty worked_trace in {rec['member_id']}")
        if parse_xy_answer(trace) != rec["answer"]:
            raise AssertionError(
                f"[{split_label}] Worked trace answer mismatch in {rec['member_id']}: "
                f"{parse_xy_answer(trace)!r} != {rec['answer']!r}"
            )
        combined = f"{prompt}\n{trace}".lower()
        for bad in HELDOUT_LAW_FORBIDDEN_TOKENS:
            if bad in combined:
                raise AssertionError(f"[{split_label}] Held-out law token {bad!r} leaked in {rec['member_id']}")
        img_path = rec.get("image_path")
        if not img_path or not Path(img_path).exists():
            raise AssertionError(f"[{split_label}] Missing image file {img_path!r} for {rec['member_id']}")

    for r in train_abc:
        _check_visual_rec(r, "stage2_train_abc")
    for r in val_abc:
        _check_visual_rec(r, "stage2_val_abc")

    for pair in grpo_pairs:
        if pair["law_id"] in heldout_set or pair["law_id"] not in train_set:
            raise AssertionError(f"[grpo] Illegal pair law_id {pair['law_id']!r}")
        ma, mb = pair["member_a"], pair["member_b"]
        _check_visual_rec(ma, "stage2_grpo_a")
        _check_visual_rec(mb, "stage2_grpo_b")
        if ma["answer"] == mb["answer"]:
            raise AssertionError(f"[grpo] Opposing pair {pair['pair_id']} has identical answers ({ma['answer']})")

    for r in text_replay:
        if r["image_path"] is not None:
            raise AssertionError(f"[replay] Text replay must have image_path=None: {r['member_id']}")
        if r["law_id"] in heldout_set:
            raise AssertionError(f"[replay] Illegal law_id {r['law_id']!r}")
        if r["wording_family"] in eval_fams:
            raise AssertionError(f"[replay] Illegal wording_family {r['wording_family']!r}")
        norm_p = _normalize_text_for_overlap(r["prompt"])
        if norm_p in ret_prompts:
            raise AssertionError(f"[replay] Exact prompt overlap with GENERAL_RETENTION_SUITE: {r['prompt']!r}")
        if norm_p in txt_prompts:
            raise AssertionError(f"[replay] Exact prompt overlap with TEXT_LAW_KNOWLEDGE_SUITE: {r['prompt']!r}")
        trace = r.get("worked_trace", "")
        if not trace.strip():
            raise AssertionError(f"[replay] Empty worked_trace in {r['member_id']}")
        if r["pair_kind"] == "text_replay_classical_ratio":
            if parse_xy_answer(trace) != r["answer"]:
                raise AssertionError(f"[replay] Classical ratio trace/answer mismatch in {r['member_id']}")
        else:
            if normalize_generic_answer(parse_generic_answer(trace)) != normalize_generic_answer(r["answer"]):
                raise AssertionError(f"[replay] Trace/answer mismatch in {r['member_id']}")
        combined = f"{r['prompt']}\n{trace}".lower()
        for bad in HELDOUT_LAW_FORBIDDEN_TOKENS:
            if bad in combined:
                raise AssertionError(f"[replay] Held-out law token {bad!r} leaked in {r['member_id']}")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in combined:
                raise AssertionError(f"[replay] Forbidden substring {bad!r} leaked in {r['member_id']}")
        if r["pair_kind"] == "text_replay_classical_ratio":
            for bad in NON_PLASMA_FORBIDDEN_TOKENS:
                if bad in combined:
                    raise AssertionError(f"[replay] Plasma/fusion token {bad!r} leaked into classical ratio item {r['member_id']}")

    reg_check = verify_shots_against_sealed_registries(used_d3d_shots, used_mast_shots)
    if not used_d3d_shots.isdisjoint(eval_d3d_shots):
        raise AssertionError(f"DIII-D train/val shots overlapped eval: {used_d3d_shots & eval_d3d_shots}")
    if not used_mast_shots.isdisjoint(eval_mast_shots):
        raise AssertionError(f"MAST train/val shots overlapped eval: {used_mast_shots & eval_mast_shots}")

    return {
        "anti_leakage_verified": True,
        "train_abc_laws": sorted({r["law_id"] for r in train_abc}),
        "val_abc_laws": sorted({r["law_id"] for r in val_abc}),
        "grpo_laws": sorted({p["law_id"] for p in grpo_pairs}),
        "train_wording_families": sorted({r["wording_family"] for r in train_abc}),
        "replay_zero_overlap_with_retention_suite": True,
        **reg_check,
    }


def build_stage2_dataset(
    output_dir: Path = DEFAULT_STAGE2_DATA_DIR,
    stage1_dir: Path = DEFAULT_STAGE1_DATA_DIR,
    seed: int = 20261126,
    recipe: str = "v1",
    n_a_order_pairs: int = 280,
    n_a_geom_calib_pairs: int = 0,
    n_a_same_img_pairs: int = 210,
    n_a_invar_pairs: int = 140,
    n_b_opposing_pairs: int = 300,
    n_b_real_pairs: int = 80,
    n_b_cross_law_pairs: int = 140,
    n_b_invar_pairs: int = 100,
    n_c_opposing_pairs: int = 160,
    n_c_real_pairs: int = 40,
    n_c_invar_pairs: int = 80,
    n_val_pairs_per_law: int = 50,
    n_text_replay: int = 500,
    n_classical_ratio_replay: int = 0,
    n_grpo_pairs_per_law: int = 160,
    max_real_d3d_shots: int = 160,
    max_real_mast_shots: int = 80,
) -> dict[str, Any]:
    """Build scaled Stage-2 {A,B,C} corpus, disjoint text replay, and GRPO pair set."""
    if recipe not in ("v1", "v2", "v3"):
        raise ValueError(f"Unknown recipe {recipe!r} (expected 'v1', 'v2', or 'v3')")

    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    train_fams = sorted(TRAIN_COMPARISON_WORDING_FAMILIES)

    # Strictly separate real dev shots from eval_defg_real_dev shots, then split 80/20 train/val
    eval_d3d_shots, eval_mast_shots = _load_eval_real_shots(stage1_dir)
    d3d_states_all, d3d_used_all = load_real_d3d_dev_states(
        max_shots=max_real_d3d_shots, excluded_fnames=eval_d3d_shots
    )
    mast_states_all, mast_used_all = load_real_mast_dev_states(
        max_shots=max_real_mast_shots, excluded_shots=eval_mast_shots
    )

    n_d3d_tr = max(2, int(0.8 * len(d3d_states_all))) if len(d3d_states_all) >= 4 else len(d3d_states_all)
    n_mast_tr = max(2, int(0.8 * len(mast_states_all))) if len(mast_states_all) >= 4 else len(mast_states_all)
    real_tr_states = d3d_states_all[:n_d3d_tr] + mast_states_all[:n_mast_tr]
    real_va_states = d3d_states_all[n_d3d_tr:] + mast_states_all[n_mast_tr:]

    train_records: list[dict[str, Any]] = []
    style_counter = 0

    def _next_style() -> int:
        nonlocal style_counter
        s = style_counter
        style_counter += 1
        return s

    def _fam(idx: int) -> str:
        return train_fams[idx % len(train_fams)]

    def _pick_secondary_obs(obs: str, idx: int) -> str | None:
        if recipe != "v2" or (idx % 2 != 0):
            return None
        others = [o for o in OBSERVABLE_NAMES if o != obs]
        return others[(idx // 2) % len(others)]

    # --- 1. Law A: order-flipped pairs (balanced across all 7 observables; v2 controls 50/50 2-band direction) ---
    for k in range(n_a_order_pairs):
        obs = OBSERVABLE_NAMES[k % len(OBSERVABLE_NAMES)]
        sec_obs = _pick_secondary_obs(obs, k)
        want_same_dir = ((k // 2) % 2 == 0)
        use_real = (k % 5 == 0) and len(real_tr_states) >= 2
        s0 = s1 = None
        if use_real:
            for _ in range(48):
                i, j = rng.choice(len(real_tr_states), size=2, replace=False).tolist()
                c0, c1 = real_tr_states[i], real_tr_states[j]
                lr1 = math.log(getattr(c1, obs) / getattr(c0, obs))
                if abs(lr1) < 0.24:
                    continue
                if sec_obs is not None:
                    lr2 = math.log(getattr(c1, sec_obs) / getattr(c0, sec_obs))
                    if abs(lr2) < 0.14:
                        continue
                    if (lr1 * lr2 > 0.0) != want_same_dir:
                        continue
                s0, s1 = c0, c1
                break
        if s0 is None or s1 is None:
            if sec_obs is not None:
                s0, s1 = _sample_two_channel_a_states(rng, obs, sec_obs, want_same_dir=want_same_dir)
            else:
                s0 = sample_synthetic_state(rng, margin=0.14)
                s1 = sample_synthetic_state(rng, margin=0.14)
                while abs(math.log(getattr(s1, obs) / getattr(s0, obs))) < 0.28:
                    s1 = sample_synthetic_state(rng, margin=0.14)
        pid = f"s2_tr_A_ord_{k:04d}"
        m_a = _make_member(f"{pid}_a", "A_observables", s0, s1, target_observable=obs)
        m_b = _make_member(f"{pid}_b", "A_observables", s1, s0, target_observable=obs)
        kind = "train_real_order_pair" if (use_real and s0.provenance != "synthetic") else "train_order_pair"
        train_records.append(
            _serialize_visual_member(m_a, pid, kind, "train", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style(), secondary_obs=sec_obs)
        )
        train_records.append(
            _serialize_visual_member(m_b, pid, kind, "train", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style(), secondary_obs=sec_obs)
        )

    # --- 1b. Recipe v3: 2x geometry & safety-factor calibration boost in A_observables (`a_m`, `r0_m`, `q95`) ---
    # Explores fine-grained 1.20x..3.60x ratio contrasts over full bounds (margin=0.04) so visual MAE on
    # geometry/safety-factor bands matches n_e/T_e/B_T/I_p (~0.15-0.20).
    geom_obs_cycle = ("a_m", "r0_m", "q95")
    for k in range(n_a_geom_calib_pairs):
        obs = geom_obs_cycle[k % len(geom_obs_cycle)]
        s0 = s1 = None
        # Target varied log-ratio magnitudes from fine (0.18 = 1.20x) to wide (1.25 = 3.5x)
        min_lr = 0.18 if (k % 3 == 0) else 0.30
        for _ in range(96):
            c0 = sample_synthetic_state(rng, margin=0.04)
            c1 = sample_synthetic_state(rng, margin=0.04)
            lr = abs(math.log(getattr(c1, obs) / getattr(c0, obs)))
            if lr >= min_lr:
                s0, s1 = c0, c1
                break
        if s0 is None or s1 is None:
            s0 = sample_synthetic_state(rng, margin=0.05)
            s1 = sample_synthetic_state(rng, margin=0.05)
            while abs(math.log(getattr(s1, obs) / getattr(s0, obs))) < 0.18:
                s1 = sample_synthetic_state(rng, margin=0.05)
        pid = f"s2_tr_A_geom_{k:04d}"
        m_a = _make_member(f"{pid}_a", "A_observables", s0, s1, target_observable=obs)
        m_b = _make_member(f"{pid}_b", "A_observables", s1, s0, target_observable=obs)
        train_records.append(
            _serialize_visual_member(m_a, pid, "train_geom_calibration_pair", "train", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style())
        )
        train_records.append(
            _serialize_visual_member(m_b, pid, "train_geom_calibration_pair", "train", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style())
        )

    # --- 2. Law A: same-image multi-observable contrastive pairs ---
    for k in range(n_a_same_img_pairs):
        pid = f"s2_tr_A_same_{k:04d}"
        m_a, m_b = _generate_same_image_contrast_pair(rng, pid, mode="A_vs_A")
        shared_img = f"{pid}_shared.png"
        sec_a = m_b.target_observable if (recipe == "v2" and k % 2 == 0) else None
        sec_b = m_a.target_observable if (recipe == "v2" and k % 2 == 0) else None
        train_records.append(
            _serialize_visual_member(
                m_a, pid, "train_same_image_contrast", "train", _fam(2 * k), img_dir, shared_img,
                recipe=recipe, style_idx=_next_style(), secondary_obs=sec_a,
            )
        )
        train_records.append(
            _serialize_visual_member(
                m_b, pid, "train_same_image_contrast", "train", _fam(2 * k + 1), img_dir, shared_img,
                recipe=recipe, style_idx=_next_style(), secondary_obs=sec_b,
            )
        )

    # --- 3. Law A: irrelevant-channel invariance pairs ---
    for k in range(n_a_invar_pairs):
        obs = OBSERVABLE_NAMES[k % len(OBSERVABLE_NAMES)]
        s0 = sample_synthetic_state(rng, margin=0.14)
        s1 = sample_synthetic_state(rng, margin=0.14)
        while abs(math.log(getattr(s1, obs) / getattr(s0, obs))) < 0.30:
            s1 = sample_synthetic_state(rng, margin=0.14)
        pid = f"s2_tr_A_inv_{k:04d}"
        orig = _make_member(f"{pid}_orig", "A_observables", s0, s1, target_observable=obs)
        updates_x: dict[str, float] = {}
        updates_y: dict[str, float] = {}
        for other_obs in OBSERVABLE_NAMES:
            if other_obs == obs:
                continue
            updates_x[other_obs] = _clamp_observable(other_obs, getattr(s0, other_obs) * float(rng.choice([0.65, 1.48])))
            updates_y[other_obs] = _clamp_observable(other_obs, getattr(s1, other_obs) * float(rng.choice([0.65, 1.48])))
        pert = _make_member(
            f"{pid}_pert",
            "A_observables",
            replace(s0, **updates_x),
            replace(s1, **updates_y),
            target_observable=obs,
        )
        sec_obs = _pick_secondary_obs(obs, k)
        train_records.append(
            _serialize_visual_member(orig, pid, "train_invariance_pair", "train", _fam(k), img_dir, recipe=recipe, style_idx=_next_style(), secondary_obs=sec_obs)
        )
        train_records.append(
            _serialize_visual_member(pert, pid, "train_invariance_pair", "train", _fam(k), img_dir, recipe=recipe, style_idx=_next_style(), secondary_obs=sec_obs)
        )

    # --- 4. Law B: v1 = 100% opposing; v2/v3 = 50% same-direction + 50% opposing (eliminates Cause 1B!) ---
    if recipe in ("v2", "v3"):
        n_b_same = n_b_opposing_pairs // 2
        n_b_opp = n_b_opposing_pairs - n_b_same
        for k in range(n_b_opp):
            pair = make_opposing_pair("B_electron_pressure", rng, f"s2_tr_B_opp_{k:04d}")
            train_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, "train_opposing", "train", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style()))
            train_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, "train_opposing", "train", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style()))
        for k in range(n_b_same):
            pair = _make_b_same_direction_pair(rng, f"s2_tr_B_same_{k:04d}")
            train_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, "train_same_direction", "train", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style()))
            train_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, "train_same_direction", "train", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style()))

        n_b_real_same = n_b_real_pairs // 2
        n_b_real_opp = n_b_real_pairs - n_b_real_same
        b_real_opp = _make_real_abc_pairs(real_tr_states, "B_electron_pressure", n_b_real_opp, "s2_tr_real_opp", rng, same_direction_b=False)
        b_real_same = _make_real_abc_pairs(real_tr_states, "B_electron_pressure", n_b_real_same, "s2_tr_real_same", rng, same_direction_b=True)
        for k, pair in enumerate(b_real_opp):
            train_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, "train_real_opposing", "train", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style()))
            train_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, "train_real_opposing", "train", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style()))
        for k, pair in enumerate(b_real_same):
            train_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, "train_real_same_direction", "train", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style()))
            train_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, "train_real_same_direction", "train", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style()))
    else:
        for k in range(n_b_opposing_pairs):
            pair = make_opposing_pair("B_electron_pressure", rng, f"s2_tr_B_opp_{k:04d}")
            train_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, "train_opposing", "train", _fam(2 * k), img_dir, recipe=recipe))
            train_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, "train_opposing", "train", _fam(2 * k + 1), img_dir, recipe=recipe))

        b_real_pairs = _make_real_abc_pairs(real_tr_states, "B_electron_pressure", n_b_real_pairs, "s2_tr_real", rng, same_direction_b=False)
        for k, pair in enumerate(b_real_pairs):
            train_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, "train_real_opposing", "train", _fam(2 * k), img_dir, recipe=recipe))
            train_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, "train_real_opposing", "train", _fam(2 * k + 1), img_dir, recipe=recipe))

    for k in range(n_b_cross_law_pairs):
        pid = f"s2_tr_B_xlaw_{k:04d}"
        mode = "B_vs_A" if (k % 2 == 0) else "B_vs_C"
        m_a, m_b = _generate_same_image_contrast_pair(rng, pid, mode=mode)
        shared_img = f"{pid}_shared.png"
        train_records.append(
            _serialize_visual_member(m_a, pid, "train_cross_law_contrast", "train", _fam(2 * k), img_dir, shared_img, recipe=recipe, style_idx=_next_style())
        )
        train_records.append(
            _serialize_visual_member(m_b, pid, "train_cross_law_contrast", "train", _fam(2 * k + 1), img_dir, shared_img, recipe=recipe, style_idx=_next_style())
        )

    for k in range(n_b_invar_pairs):
        if recipe in ("v2", "v3") and (k % 2 == 1):
            base_pair = _make_b_same_direction_pair(rng, f"s2_tr_B_invsrc_{k:04d}")
        else:
            base_pair = make_opposing_pair("B_electron_pressure", rng, f"s2_tr_B_invsrc_{k:04d}")
        src = base_pair.member_a if (k % 2 == 0) else base_pair.member_b
        inv = make_irrelevant_perturbation(src, rng, f"s2_tr_B_inv_{k:04d}")
        train_records.append(_serialize_visual_member(inv.original, inv.pair_id, "train_invariance_pair", "train", _fam(k), img_dir, recipe=recipe, style_idx=_next_style()))
        train_records.append(_serialize_visual_member(inv.perturbed, inv.pair_id, "train_invariance_pair", "train", _fam(k), img_dir, recipe=recipe, style_idx=_next_style()))

    # --- 5. Law C: opposing-variation synthetic + real dev + invariance ---
    for k in range(n_c_opposing_pairs):
        pair = make_opposing_pair("C_magnetic_pressure", rng, f"s2_tr_C_opp_{k:04d}")
        train_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, "train_opposing", "train", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style()))
        train_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, "train_opposing", "train", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style()))

    c_real_pairs = _make_real_abc_pairs(real_tr_states, "C_magnetic_pressure", n_c_real_pairs, "s2_tr_real", rng)
    for k, pair in enumerate(c_real_pairs):
        train_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, "train_real_opposing", "train", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style()))
        train_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, "train_real_opposing", "train", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style()))

    for k in range(n_c_invar_pairs):
        base_pair = make_opposing_pair("C_magnetic_pressure", rng, f"s2_tr_C_invsrc_{k:04d}")
        src = base_pair.member_a if (k % 2 == 0) else base_pair.member_b
        inv = make_irrelevant_perturbation(src, rng, f"s2_tr_C_inv_{k:04d}")
        train_records.append(_serialize_visual_member(inv.original, inv.pair_id, "train_invariance_pair", "train", _fam(k), img_dir, recipe=recipe, style_idx=_next_style()))
        train_records.append(_serialize_visual_member(inv.perturbed, inv.pair_id, "train_invariance_pair", "train", _fam(k), img_dir, recipe=recipe, style_idx=_next_style()))

    # --- 6. Validation split strictly on {A, B, C} (disjoint states & real shots) ---
    val_records: list[dict[str, Any]] = []
    for k in range(n_val_pairs_per_law):
        obs = OBSERVABLE_NAMES[k % len(OBSERVABLE_NAMES)]
        s0 = sample_synthetic_state(rng, margin=0.14)
        s1 = sample_synthetic_state(rng, margin=0.14)
        while abs(math.log(getattr(s1, obs) / getattr(s0, obs))) < 0.28:
            s1 = sample_synthetic_state(rng, margin=0.14)
        pid = f"s2_va_A_{k:04d}"
        m_a = _make_member(f"{pid}_a", "A_observables", s0, s1, target_observable=obs)
        m_b = _make_member(f"{pid}_b", "A_observables", s1, s0, target_observable=obs)
        val_records.append(_serialize_visual_member(m_a, pid, "val_order_pair", "val", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style()))
        val_records.append(_serialize_visual_member(m_b, pid, "val_order_pair", "val", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style()))

    val_b_real = _make_real_abc_pairs(
        real_va_states, "B_electron_pressure", min(10, n_val_pairs_per_law // 4), "s2_va_real", rng
    )
    for k, pair in enumerate(val_b_real):
        val_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, "val_real_opposing", "val", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style()))
        val_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, "val_real_opposing", "val", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style()))
    n_val_b_syn = n_val_pairs_per_law - len(val_b_real)
    for k in range(n_val_b_syn):
        if recipe in ("v2", "v3") and (k % 2 == 1):
            pair = _make_b_same_direction_pair(rng, f"s2_va_B_{k:04d}")
            pkind = "val_same_direction"
        else:
            pair = make_opposing_pair("B_electron_pressure", rng, f"s2_va_B_{k:04d}")
            pkind = "val_opposing"
        val_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, pkind, "val", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style()))
        val_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, pkind, "val", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style()))

    val_c_real = _make_real_abc_pairs(
        real_va_states, "C_magnetic_pressure", min(10, n_val_pairs_per_law // 4), "s2_va_real", rng
    )
    for k, pair in enumerate(val_c_real):
        val_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, "val_real_opposing", "val", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style()))
        val_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, "val_real_opposing", "val", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style()))
    for k in range(n_val_pairs_per_law - len(val_c_real)):
        pair = make_opposing_pair("C_magnetic_pressure", rng, f"s2_va_C_{k:04d}")
        val_records.append(_serialize_visual_member(pair.member_a, pair.pair_id, "val_opposing", "val", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style()))
        val_records.append(_serialize_visual_member(pair.member_b, pair.pair_id, "val_opposing", "val", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style()))

    # --- 7. GRPO paired opposing/contrastive {A, B, C} dataset for Stage-2B RLVR ---
    grpo_a_cycle = (
        ("a_m", "r0_m", "q95", "ne_1e19_m3", "te_keV", "bt_T", "ip_MA", "a_m", "r0_m", "q95")
        if recipe == "v3"
        else OBSERVABLE_NAMES
    )
    grpo_pairs: list[dict[str, Any]] = []
    for k in range(n_grpo_pairs_per_law):
        pid = f"s2_grpo_A_{k:04d}"
        if k % 2 == 0:
            obs = grpo_a_cycle[k % len(grpo_a_cycle)]
            s0 = sample_synthetic_state(rng, margin=0.06 if recipe == "v3" else 0.14)
            s1 = sample_synthetic_state(rng, margin=0.06 if recipe == "v3" else 0.14)
            while abs(math.log(getattr(s1, obs) / getattr(s0, obs))) < (0.22 if recipe == "v3" else 0.28):
                s1 = sample_synthetic_state(rng, margin=0.06 if recipe == "v3" else 0.14)
            ma = _make_member(f"{pid}_a", "A_observables", s0, s1, target_observable=obs)
            mb = _make_member(f"{pid}_b", "A_observables", s1, s0, target_observable=obs)
            rec_a = _serialize_visual_member(ma, pid, "grpo_order_pair", "train_grpo", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style())
            rec_b = _serialize_visual_member(mb, pid, "grpo_order_pair", "train_grpo", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style())
            pkind = "grpo_order_pair"
        else:
            ma, mb = _generate_same_image_contrast_pair(rng, pid, mode="A_vs_A")
            shared_img = f"{pid}_shared.png"
            rec_a = _serialize_visual_member(ma, pid, "grpo_same_image_contrast", "train_grpo", _fam(2 * k), img_dir, shared_img, recipe=recipe, style_idx=_next_style())
            rec_b = _serialize_visual_member(mb, pid, "grpo_same_image_contrast", "train_grpo", _fam(2 * k + 1), img_dir, shared_img, recipe=recipe, style_idx=_next_style())
            pkind = "grpo_same_image_contrast"
        grpo_pairs.append({"pair_id": pid, "law_id": "A_observables", "pair_kind": pkind, "member_a": rec_a, "member_b": rec_b})

    for k in range(n_grpo_pairs_per_law):
        if recipe in ("v2", "v3") and (k % 3 == 2):
            pair = _make_b_same_direction_pair(rng, f"s2_grpo_B_{k:04d}")
            pkind = "grpo_same_direction"
        else:
            pair = make_opposing_pair("B_electron_pressure", rng, f"s2_grpo_B_{k:04d}")
            pkind = "grpo_opposing"
        rec_a = _serialize_visual_member(pair.member_a, pair.pair_id, pkind, "train_grpo", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style())
        rec_b = _serialize_visual_member(pair.member_b, pair.pair_id, pkind, "train_grpo", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style())
        grpo_pairs.append(
            {
                "pair_id": pair.pair_id,
                "law_id": "B_electron_pressure",
                "pair_kind": pkind,
                "member_a": rec_a,
                "member_b": rec_b,
            }
        )

    for k in range(n_grpo_pairs_per_law):
        pair = make_opposing_pair("C_magnetic_pressure", rng, f"s2_grpo_C_{k:04d}")
        rec_a = _serialize_visual_member(pair.member_a, pair.pair_id, "grpo_opposing", "train_grpo", _fam(2 * k), img_dir, recipe=recipe, style_idx=_next_style())
        rec_b = _serialize_visual_member(pair.member_b, pair.pair_id, "grpo_opposing", "train_grpo", _fam(2 * k + 1), img_dir, recipe=recipe, style_idx=_next_style())
        grpo_pairs.append(
            {
                "pair_id": pair.pair_id,
                "law_id": "C_magnetic_pressure",
                "pair_kind": "grpo_opposing",
                "member_a": rec_a,
                "member_b": rec_b,
            }
        )

    # --- 8. Disjoint off-target text replay (v1 = general Q&A; v2/v3 = 400 classical ratio + 400 general Q&A) ---
    text_replay_records = build_disjoint_text_replay_items(n_items=n_text_replay, seed=seed + 101)
    if n_classical_ratio_replay > 0:
        cls_replay = build_classical_ratio_replay_items(
            n_items=n_classical_ratio_replay,
            seed=seed + 202,
            prose_style="v3" if recipe == "v3" else "v2",
        )
        text_replay_records = text_replay_records + cls_replay
        rep_perm = rng.permutation(len(text_replay_records)).tolist()
        text_replay_records = [text_replay_records[i] for i in rep_perm]

    # --- 9. Hard runtime verification before writing ---
    used_d3d_set = set(d3d_used_all)
    used_mast_set = set(mast_used_all)
    verification = verify_stage2_records(
        train_abc=train_records,
        val_abc=val_records,
        text_replay=text_replay_records,
        grpo_pairs=grpo_pairs,
        used_d3d_shots=used_d3d_set,
        used_mast_shots=used_mast_set,
        eval_d3d_shots=eval_d3d_shots,
        eval_mast_shots=eval_mast_shots,
    )

    def _write_jsonl(path: Path, recs: list[dict[str, Any]]) -> str:
        text = "\n".join(json.dumps(r, sort_keys=True) for r in recs) + "\n"
        path.write_text(text, encoding="utf-8")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    train_perm = rng.permutation(len(train_records)).tolist()
    train_records_shuffled = [train_records[i] for i in train_perm]
    grpo_perm = rng.permutation(len(grpo_pairs)).tolist()
    grpo_pairs_shuffled = [grpo_pairs[i] for i in grpo_perm]

    sha_map = {
        "stage2_train_abc.jsonl": _write_jsonl(output_dir / "stage2_train_abc.jsonl", train_records_shuffled),
        "stage2_val_abc.jsonl": _write_jsonl(output_dir / "stage2_val_abc.jsonl", val_records),
        "stage2_replay_text.jsonl": _write_jsonl(output_dir / "stage2_replay_text.jsonl", text_replay_records),
        "stage2_grpo_abc_pairs.jsonl": _write_jsonl(output_dir / "stage2_grpo_abc_pairs.jsonl", grpo_pairs_shuffled),
    }

    manifest: dict[str, Any] = {
        "seed": seed,
        "recipe": recipe,
        "encoding_version": "option_a_shared_log_span_ln32_v2",
        "output_dir": str(output_dir),
        "train_laws": list(TRAIN_LAWS),
        "heldout_laws_excluded": list(HELDOUT_LAWS),
        "train_wording_families": train_fams,
        "eval_wording_families_excluded": sorted(EVAL_WORDING_FAMILIES.keys()),
        "counts": {
            "train_abc_items": len(train_records_shuffled),
            "val_abc_items": len(val_records),
            "text_replay_items": len(text_replay_records),
            "classical_ratio_replay_items": sum(
                1 for r in text_replay_records if r["pair_kind"] == "text_replay_classical_ratio"
            ),
            "general_qa_replay_items": sum(
                1 for r in text_replay_records if r["pair_kind"] == "text_replay"
            ),
            "grpo_abc_pairs": len(grpo_pairs_shuffled),
            "grpo_abc_items": 2 * len(grpo_pairs_shuffled),
            "real_d3d_train_val_states": len(d3d_states_all),
            "real_mast_train_val_states": len(mast_states_all),
            "train_by_law": {
                law: sum(1 for r in train_records_shuffled if r["law_id"] == law)
                for law in TRAIN_LAWS
            },
            "train_a_by_observable": {
                obs: sum(
                    1
                    for r in train_records_shuffled
                    if r["law_id"] == "A_observables" and r.get("target_observable") == obs
                )
                for obs in OBSERVABLE_NAMES
            },
            "train_by_kind": {
                kind: sum(1 for r in train_records_shuffled if r["pair_kind"] == kind)
                for kind in sorted({r["pair_kind"] for r in train_records_shuffled})
            },
            "replay_by_category": {
                cat: sum(1 for r in text_replay_records if r["category"] == cat)
                for cat in sorted({r["category"] for r in text_replay_records})
            },
        },
        "provenance": {
            "d3d_dev_shots_used": sorted(used_d3d_set),
            "mast_dev_shots_used": sorted(used_mast_set),
            "d3d_eval_shots_excluded_count": len(eval_d3d_shots),
            "mast_eval_shots_excluded_count": len(eval_mast_shots),
            "sealed_mast_touched": False,
        },
        "verification": verification,
        "sha256": sha_map,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _serialize_readout_all7_member(
    member_id: str,
    pair_id: str,
    pair_kind: str,
    split: str,
    state_x: PlasmaState,
    state_y: PlasmaState,
    img_dir: Path,
) -> dict[str, Any]:
    """Serialize one strictly-Law-A all-7-channel dimensionless Y/X ratio readout example."""
    prompt = render_readout_all7_prompt()
    img_path = img_dir / f"{member_id}.png"
    if not img_path.exists():
        img = render_pair_image(state_x, state_y)
        checks = check_image_has_no_text_margins(img)
        if not checks["all_clean"]:
            raise AssertionError(f"Rendered image failed cleanliness check: {checks}")
        img.save(img_path, format="PNG")

    true_ratios = {
        obs: round(float(getattr(state_y, obs) / getattr(state_x, obs)), 6)
        for obs in OBSERVABLE_NAMES
    }
    trace = format_readout_all7_trace(true_ratios)
    parsed = parse_readout_all7_ratios(trace)
    if parsed is None:
        raise AssertionError(f"Failed to parse generated 7-channel readout trace for {member_id}: {trace!r}")
    for obs in OBSERVABLE_NAMES:
        expected_round = max(round(true_ratios[obs], 2), 0.01)
        if abs(parsed[obs] - expected_round) > 1e-6:
            raise AssertionError(
                f"Readout trace parse mismatch on {obs} for {member_id}: {parsed[obs]} vs {expected_round}"
            )

    return {
        "member_id": member_id,
        "pair_id": pair_id,
        "pair_kind": pair_kind,
        "split": split,
        "law_id": "A_observables",
        "target_observable": "all7",
        "wording_family": "train_readout_all7",
        "prompt": prompt,
        "image_path": str(img_path),
        "answer": "READOUT",
        "worked_trace": trace,
        "true_ratios_y_over_x": true_ratios,
        "state_x_norm": [round(float(v), 6) for v in state_x.as_normalized_vector()],
        "state_y_norm": [round(float(v), 6) for v in state_y.as_normalized_vector()],
        "state_x_phys": [round(float(v), 6) for v in state_x.as_vector()],
        "state_y_phys": [round(float(v), 6) for v in state_y.as_vector()],
    }


def _sample_v4_synthetic_pair(
    rng: np.random.Generator,
    regime: str,
) -> tuple[PlasmaState, PlasmaState]:
    """Sample diverse synthetic (state_x, state_y) pairs spanning wide, mid, and fine/near-equal ratios."""
    if regime == "wide":
        return sample_synthetic_state(rng, margin=0.02), sample_synthetic_state(rng, margin=0.02)
    if regime == "mid":
        return sample_synthetic_state(rng, margin=0.08), sample_synthetic_state(rng, margin=0.08)
    if regime == "fine":
        # Anchor + fine independent log shifts across all 7 channels, with 1-2 channels held near-equal (~1.00x)
        for _ in range(128):
            s0 = sample_synthetic_state(rng, margin=0.14)
            n_hold = int(rng.choice([1, 2]))
            held = set(rng.choice(OBSERVABLE_NAMES, size=n_hold, replace=False).tolist())
            shifts: dict[str, float] = {}
            for obs in OBSERVABLE_NAMES:
                if obs in held:
                    shifts[obs] = float(rng.uniform(-0.04, 0.04))
                else:
                    shifts[obs] = float(rng.uniform(-0.85, 0.85))
            s1 = _apply_log_shifts(s0, shifts)
            if s1 is not None:
                return s0, s1
        return sample_synthetic_state(rng, margin=0.10), sample_synthetic_state(rng, margin=0.10)
    raise ValueError(f"Unknown synthetic readout regime: {regime!r}")


def _sample_real_readout_pairs(
    d3d_states: list[PlasmaState],
    mast_states: list[PlasmaState],
    n_pairs: int,
    rng: np.random.Generator,
) -> list[tuple[PlasmaState, PlasmaState]]:
    """Sample unique unordered real-dev pairs balanced across DIII-D/DIII-D, MAST/MAST, and cross-machine."""
    d3d_pairs = [(d3d_states[i], d3d_states[j]) for i in range(len(d3d_states)) for j in range(i + 1, len(d3d_states))]
    mast_pairs = [(mast_states[i], mast_states[j]) for i in range(len(mast_states)) for j in range(i + 1, len(mast_states))]
    cross_pairs = [(a, b) for a in d3d_states for b in mast_states]

    def _shuffle_list(items: list[tuple[PlasmaState, PlasmaState]]) -> list[tuple[PlasmaState, PlasmaState]]:
        if not items:
            return []
        order = rng.permutation(len(items)).tolist()
        return [items[idx] for idx in order]

    d3d_sh = _shuffle_list(d3d_pairs)
    mast_sh = _shuffle_list(mast_pairs)
    cross_sh = _shuffle_list(cross_pairs)

    n_cross = min(int(round(0.40 * n_pairs)), len(cross_sh))
    n_mast = min(int(round(0.20 * n_pairs)), len(mast_sh))
    n_d3d = min(n_pairs - n_cross - n_mast, len(d3d_sh))

    chosen: list[tuple[PlasmaState, PlasmaState]] = []
    chosen.extend(cross_sh[:n_cross])
    chosen.extend(mast_sh[:n_mast])
    chosen.extend(d3d_sh[:n_d3d])

    # Backfill from remaining pools if any bucket was small (e.g., --tiny)
    rem_pool = cross_sh[n_cross:] + d3d_sh[n_d3d:] + mast_sh[n_mast:]
    if len(chosen) < n_pairs and rem_pool:
        rem_sh = _shuffle_list(rem_pool)
        chosen.extend(rem_sh[: (n_pairs - len(chosen))])

    if len(chosen) < n_pairs:
        raise RuntimeError(
            f"Could only construct {len(chosen)}/{n_pairs} unique real-dev pairs "
            f"(d3d={len(d3d_states)}, mast={len(mast_states)})"
        )
    # Randomize initial (X, Y) orientation before emitting both (X,Y) and (Y,X) flipped members
    out: list[tuple[PlasmaState, PlasmaState]] = []
    for a, b in chosen[:n_pairs]:
        out.append((b, a) if bool(rng.integers(0, 2)) else (a, b))
    return out


def verify_v4_readout_records(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    train_d3d_shots: set[str],
    val_d3d_shots: set[str],
    eval_d3d_shots: set[str],
    train_mast_shots: set[int],
    val_mast_shots: set[int],
    eval_mast_shots: set[int],
) -> dict[str, Any]:
    """Hard runtime anti-leakage + format + 3-way shot disjointness verification for `v4_readout`."""
    heldout_set = set(HELDOUT_LAWS)
    eval_fams = set(EVAL_WORDING_FAMILIES.keys())
    train_fams = set(TRAIN_WORDING_FAMILIES.keys())
    ret_prompts = {_normalize_text_for_overlap(it.prompt) for it in build_general_retention_suite()}
    txt_prompts = {_normalize_text_for_overlap(it.prompt) for it in build_text_law_knowledge_suite()}

    def _check_rec(rec: dict[str, Any], split_label: str) -> None:
        law = rec["law_id"]
        if law != "A_observables" or law in heldout_set:
            raise AssertionError(f"[{split_label}] v4_readout must be strictly A_observables, got {law!r}")
        fam = rec["wording_family"]
        if fam != "train_readout_all7" or fam in eval_fams or fam not in train_fams:
            raise AssertionError(f"[{split_label}] Illegal wording_family {fam!r} in {rec['member_id']}")
        prompt = rec["prompt"]
        assert_prompt_leak_free(prompt)
        norm_p = _normalize_text_for_overlap(prompt)
        if norm_p in ret_prompts or norm_p in txt_prompts:
            raise AssertionError(f"[{split_label}] Prompt overlaps eval text suite in {rec['member_id']}")
        trace = rec.get("worked_trace", "")
        if not trace or not trace.strip():
            raise AssertionError(f"[{split_label}] Empty worked_trace in {rec['member_id']}")
        if "|" in trace:
            raise AssertionError(f"[{split_label}] Pipe delimiter found in v4_readout trace {rec['member_id']}")
        lines = [ln.strip() for ln in trace.splitlines() if ln.strip()]
        if len(lines) != len(READOUT_ALL7_CHANNELS):
            raise AssertionError(
                f"[{split_label}] Expected {len(READOUT_ALL7_CHANNELS)} ratio lines, got {len(lines)} in {rec['member_id']}"
            )
        parsed = parse_readout_all7_ratios(trace)
        if parsed is None:
            raise AssertionError(f"[{split_label}] Unparseable 7-channel readout trace in {rec['member_id']}")
        true_ratios = rec.get("true_ratios_y_over_x") or {}
        for obs in OBSERVABLE_NAMES:
            if obs not in true_ratios:
                raise AssertionError(f"[{split_label}] Missing true_ratios_y_over_x[{obs!r}] in {rec['member_id']}")
            expected_round = max(round(float(true_ratios[obs]), 2), 0.01)
            if abs(parsed[obs] - expected_round) > 1e-6:
                raise AssertionError(
                    f"[{split_label}] Ratio round-trip mismatch on {obs} in {rec['member_id']}: {parsed[obs]} != {expected_round}"
                )
        combined = f"{prompt}\n{trace}".lower()
        for bad in HELDOUT_LAW_FORBIDDEN_TOKENS + FORBIDDEN_SUBSTRINGS:
            if bad in combined:
                raise AssertionError(f"[{split_label}] Forbidden token {bad!r} leaked in {rec['member_id']}")
        img_path = rec.get("image_path")
        if not img_path or not Path(img_path).exists():
            raise AssertionError(f"[{split_label}] Missing image file {img_path!r} for {rec['member_id']}")

    for r in train_records:
        _check_rec(r, "v4_readout_train")
    for r in val_records:
        _check_rec(r, "v4_readout_val")

    # 3-way real-dev shot disjointness: train vs val vs eval
    if not train_d3d_shots.isdisjoint(val_d3d_shots):
        raise AssertionError(f"DIII-D train/val shot overlap: {train_d3d_shots & val_d3d_shots}")
    if not train_d3d_shots.isdisjoint(eval_d3d_shots):
        raise AssertionError(f"DIII-D train/eval shot overlap: {train_d3d_shots & eval_d3d_shots}")
    if not val_d3d_shots.isdisjoint(eval_d3d_shots):
        raise AssertionError(f"DIII-D val/eval shot overlap: {val_d3d_shots & eval_d3d_shots}")
    if not train_mast_shots.isdisjoint(val_mast_shots):
        raise AssertionError(f"MAST train/val shot overlap: {train_mast_shots & val_mast_shots}")
    if not train_mast_shots.isdisjoint(eval_mast_shots):
        raise AssertionError(f"MAST train/eval shot overlap: {train_mast_shots & eval_mast_shots}")
    if not val_mast_shots.isdisjoint(eval_mast_shots):
        raise AssertionError(f"MAST val/eval shot overlap: {val_mast_shots & eval_mast_shots}")

    used_d3d_all = train_d3d_shots | val_d3d_shots
    used_mast_all = train_mast_shots | val_mast_shots
    reg_check = verify_shots_against_sealed_registries(used_d3d_all, used_mast_all)

    return {
        "anti_leakage_verified": True,
        "only_law_a_observables": True,
        "train_abc_laws": sorted({r["law_id"] for r in train_records}),
        "val_abc_laws": sorted({r["law_id"] for r in val_records}),
        "train_wording_families": sorted({r["wording_family"] for r in train_records}),
        "three_way_real_shot_disjoint": True,
        **reg_check,
    }


def build_stage2_v4_readout_dataset(
    output_dir: Path = DEFAULT_STAGE2_V4_READOUT_DATA_DIR,
    stage1_dir: Path = DEFAULT_STAGE1_DATA_DIR,
    seed: int = 20261132,
    n_synth_train_pairs: int = 900,
    n_real_train_pairs: int = 300,
    n_synth_val_pairs: int = 90,
    n_real_val_pairs: int = 30,
    max_real_d3d_shots: int = 160,
    max_real_mast_shots: int = 80,
) -> dict[str, Any]:
    """Build strictly `{A_observables}`-only all-7-channel ratio readout corpus for Wave-4 two-pass emergence.

    Emits `2,400` train items (`1,800` synthetic + `600` synchronized real-dev) and `240` val items
    (`180` synthetic + `60` synchronized real-dev) in reciprocal `(X,Y)` / `(Y,X)` pairs with ZERO
    equations (`B/C/D/E/F/G` all excluded), ZERO `EVAL_WORDING_FAMILIES`, ZERO digits in prompt body,
    and strict 3-way real-dev shot disjointness (`train` vs `val` vs `eval_defg_real_dev`).
    """
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    eval_d3d_shots, eval_mast_shots = _load_eval_real_shots(stage1_dir)
    d3d_states_all, d3d_used_all = load_real_d3d_dev_states(
        max_shots=max_real_d3d_shots, excluded_fnames=eval_d3d_shots
    )
    mast_states_all, mast_used_all = load_real_mast_dev_states(
        max_shots=max_real_mast_shots, excluded_shots=eval_mast_shots
    )

    # Split real dev states strictly by shot key (80/20 train/val) so 3-way shot disjointness is exact.
    def _split_by_shot(states: list[PlasmaState], train_frac: float = 0.8) -> tuple[list[PlasmaState], list[PlasmaState]]:
        by_shot: dict[str, list[PlasmaState]] = {}
        for st in states:
            by_shot.setdefault(_shot_key_from_provenance(st.provenance), []).append(st)
        shot_keys = sorted(by_shot.keys())
        n_tr_shots = max(2, int(train_frac * len(shot_keys))) if len(shot_keys) >= 4 else max(1, len(shot_keys) - 1)
        tr_keys = set(shot_keys[:n_tr_shots])
        tr_states = [st for k in shot_keys if k in tr_keys for st in by_shot[k]]
        va_states = [st for k in shot_keys if k not in tr_keys for st in by_shot[k]]
        return tr_states, va_states

    d3d_tr_states, d3d_va_states = _split_by_shot(d3d_states_all, train_frac=0.8)
    mast_tr_states, mast_va_states = _split_by_shot(mast_states_all, train_frac=0.8)

    train_d3d_shots = {
        _shot_key_from_provenance(st.provenance).split(":", 1)[1] for st in d3d_tr_states
    }
    val_d3d_shots = {
        _shot_key_from_provenance(st.provenance).split(":", 1)[1] for st in d3d_va_states
    }
    train_mast_shots = {
        int(_shot_key_from_provenance(st.provenance).split(":", 1)[1]) for st in mast_tr_states
    }
    val_mast_shots = {
        int(_shot_key_from_provenance(st.provenance).split(":", 1)[1]) for st in mast_va_states
    }

    regimes = ("wide", "mid", "fine")
    train_records: list[dict[str, Any]] = []
    for k in range(n_synth_train_pairs):
        regime = regimes[k % len(regimes)]
        s0, s1 = _sample_v4_synthetic_pair(rng, regime)
        pid = f"v4_tr_syn_{regime}_{k:04d}"
        train_records.append(
            _serialize_readout_all7_member(f"{pid}_a", pid, "train_readout_all7_synth", "train", s0, s1, img_dir)
        )
        train_records.append(
            _serialize_readout_all7_member(f"{pid}_b", pid, "train_readout_all7_synth", "train", s1, s0, img_dir)
        )

    real_tr_pairs = _sample_real_readout_pairs(d3d_tr_states, mast_tr_states, n_real_train_pairs, rng)
    for k, (s0, s1) in enumerate(real_tr_pairs):
        pid = f"v4_tr_real_{k:04d}"
        train_records.append(
            _serialize_readout_all7_member(f"{pid}_a", pid, "train_readout_all7_real", "train", s0, s1, img_dir)
        )
        train_records.append(
            _serialize_readout_all7_member(f"{pid}_b", pid, "train_readout_all7_real", "train", s1, s0, img_dir)
        )

    val_records: list[dict[str, Any]] = []
    for k in range(n_synth_val_pairs):
        regime = regimes[k % len(regimes)]
        s0, s1 = _sample_v4_synthetic_pair(rng, regime)
        pid = f"v4_va_syn_{regime}_{k:04d}"
        val_records.append(
            _serialize_readout_all7_member(f"{pid}_a", pid, "val_readout_all7_synth", "val", s0, s1, img_dir)
        )
        val_records.append(
            _serialize_readout_all7_member(f"{pid}_b", pid, "val_readout_all7_synth", "val", s1, s0, img_dir)
        )

    real_va_pairs = _sample_real_readout_pairs(d3d_va_states, mast_va_states, n_real_val_pairs, rng)
    for k, (s0, s1) in enumerate(real_va_pairs):
        pid = f"v4_va_real_{k:04d}"
        val_records.append(
            _serialize_readout_all7_member(f"{pid}_a", pid, "val_readout_all7_real", "val", s0, s1, img_dir)
        )
        val_records.append(
            _serialize_readout_all7_member(f"{pid}_b", pid, "val_readout_all7_real", "val", s1, s0, img_dir)
        )

    verification = verify_v4_readout_records(
        train_records=train_records,
        val_records=val_records,
        train_d3d_shots=train_d3d_shots,
        val_d3d_shots=val_d3d_shots,
        eval_d3d_shots=eval_d3d_shots,
        train_mast_shots=train_mast_shots,
        val_mast_shots=val_mast_shots,
        eval_mast_shots=eval_mast_shots,
    )

    def _write_jsonl(path: Path, recs: list[dict[str, Any]]) -> str:
        text = "\n".join(json.dumps(r, sort_keys=True) for r in recs) + "\n"
        path.write_text(text, encoding="utf-8")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    train_perm = rng.permutation(len(train_records)).tolist()
    train_records_shuffled = [train_records[i] for i in train_perm]

    sha_map = {
        "stage2_train_abc.jsonl": _write_jsonl(output_dir / "stage2_train_abc.jsonl", train_records_shuffled),
        "stage2_val_abc.jsonl": _write_jsonl(output_dir / "stage2_val_abc.jsonl", val_records),
    }

    # Summarize empirical log-ratio coverage per observable across train items
    train_ratio_stats: dict[str, dict[str, float]] = {}
    for obs in OBSERVABLE_NAMES:
        vals = np.array([r["true_ratios_y_over_x"][obs] for r in train_records_shuffled], dtype=np.float64)
        train_ratio_stats[obs] = {
            "min": round(float(vals.min()), 4),
            "p10": round(float(np.percentile(vals, 10)), 4),
            "median": round(float(np.median(vals)), 4),
            "p90": round(float(np.percentile(vals, 90)), 4),
            "max": round(float(vals.max()), 4),
        }

    manifest: dict[str, Any] = {
        "seed": seed,
        "recipe": "v4_readout",
        "encoding_version": "option_a_shared_log_span_ln32_v2",
        "output_dir": str(output_dir),
        "train_laws": ["A_observables"],
        "excluded_bc_laws": ["B_electron_pressure", "C_magnetic_pressure"],
        "heldout_laws_excluded": list(HELDOUT_LAWS),
        "train_wording_families": ["train_readout_all7"],
        "eval_wording_families_excluded": sorted(EVAL_WORDING_FAMILIES.keys()),
        "counts": {
            "train_abc_items": len(train_records_shuffled),
            "val_abc_items": len(val_records),
            "train_synth_items": sum(1 for r in train_records_shuffled if r["pair_kind"] == "train_readout_all7_synth"),
            "train_real_items": sum(1 for r in train_records_shuffled if r["pair_kind"] == "train_readout_all7_real"),
            "val_synth_items": sum(1 for r in val_records if r["pair_kind"] == "val_readout_all7_synth"),
            "val_real_items": sum(1 for r in val_records if r["pair_kind"] == "val_readout_all7_real"),
            "real_d3d_train_states": len(d3d_tr_states),
            "real_d3d_val_states": len(d3d_va_states),
            "real_mast_train_states": len(mast_tr_states),
            "real_mast_val_states": len(mast_va_states),
            "train_by_law": {"A_observables": len(train_records_shuffled)},
            "train_by_kind": {
                kind: sum(1 for r in train_records_shuffled if r["pair_kind"] == kind)
                for kind in sorted({r["pair_kind"] for r in train_records_shuffled})
            },
        },
        "train_ratio_stats": train_ratio_stats,
        "provenance": {
            "d3d_dev_shots_used": sorted(train_d3d_shots | val_d3d_shots),
            "d3d_train_shots": sorted(train_d3d_shots),
            "d3d_val_shots": sorted(val_d3d_shots),
            "mast_dev_shots_used": sorted(train_mast_shots | val_mast_shots),
            "mast_train_shots": sorted(train_mast_shots),
            "mast_val_shots": sorted(val_mast_shots),
            "d3d_eval_shots_excluded_count": len(eval_d3d_shots),
            "mast_eval_shots_excluded_count": len(eval_mast_shots),
            "three_way_shot_disjoint": True,
            "sealed_mast_touched": False,
        },
        "verification": verification,
        "sha256": sha_map,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build Stage-2 {A,B,C} training, val, replay, and GRPO datasets.")
    ap.add_argument("--recipe", choices=("v1", "v2", "v3", "v4_readout"), default="v1")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--stage1-dir", type=Path, default=DEFAULT_STAGE1_DATA_DIR)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-text-replay", type=int, default=None)
    ap.add_argument("--n-classical-ratio-replay", type=int, default=None)
    ap.add_argument("--n-grpo-pairs-per-law", type=int, default=160)
    ap.add_argument("--tiny", action="store_true", help="Build a small fast dataset for dry-run testing.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    recipe = args.recipe
    default_dirs = {
        "v1": DEFAULT_STAGE2_DATA_DIR,
        "v2": DEFAULT_STAGE2_V2_DATA_DIR,
        "v3": DEFAULT_STAGE2_V3_DATA_DIR,
        "v4_readout": DEFAULT_STAGE2_V4_READOUT_DATA_DIR,
    }
    default_seeds = {"v1": 20261126, "v2": 20261128, "v3": 20261130, "v4_readout": 20261132}
    out_dir = args.out_dir or default_dirs[recipe]
    seed = args.seed if args.seed is not None else default_seeds[recipe]

    if recipe == "v4_readout":
        if args.tiny:
            manifest = build_stage2_v4_readout_dataset(
                output_dir=out_dir,
                stage1_dir=args.stage1_dir,
                seed=seed,
                n_synth_train_pairs=18,
                n_real_train_pairs=6,
                n_synth_val_pairs=6,
                n_real_val_pairs=4,
                max_real_d3d_shots=16,
                max_real_mast_shots=16,
            )
        else:
            manifest = build_stage2_v4_readout_dataset(
                output_dir=out_dir,
                stage1_dir=args.stage1_dir,
                seed=seed,
            )
        print(json.dumps(manifest["counts"], indent=2))
        print("SHA256:", json.dumps(manifest["sha256"], indent=2))
        return

    n_text_rep = args.n_text_replay if args.n_text_replay is not None else (400 if recipe in ("v2", "v3") else 500)
    n_cls_rep = args.n_classical_ratio_replay if args.n_classical_ratio_replay is not None else (400 if recipe in ("v2", "v3") else 0)
    # Recipe v3: 2x geometry & safety-factor calibration boost (~270 pairs = +540 items across a_m, r0_m, q95 -> ~340+ items each, ~3,600 total train!)
    n_geom_calib = 270 if recipe == "v3" else 0

    if args.tiny:
        manifest = build_stage2_dataset(
            output_dir=out_dir,
            stage1_dir=args.stage1_dir,
            seed=seed,
            recipe=recipe,
            n_a_order_pairs=14,
            n_a_geom_calib_pairs=12 if recipe == "v3" else 0,
            n_a_same_img_pairs=10,
            n_a_invar_pairs=7,
            n_b_opposing_pairs=12,
            n_b_real_pairs=4,
            n_b_cross_law_pairs=6,
            n_b_invar_pairs=6,
            n_c_opposing_pairs=10,
            n_c_real_pairs=4,
            n_c_invar_pairs=6,
            n_val_pairs_per_law=6,
            n_text_replay=30,
            n_classical_ratio_replay=30 if recipe in ("v2", "v3") else 0,
            n_grpo_pairs_per_law=6,
            max_real_d3d_shots=16,
            max_real_mast_shots=16,
        )
    else:
        manifest = build_stage2_dataset(
            output_dir=out_dir,
            stage1_dir=args.stage1_dir,
            seed=seed,
            recipe=recipe,
            n_a_geom_calib_pairs=n_geom_calib,
            n_text_replay=n_text_rep,
            n_classical_ratio_replay=n_cls_rep,
            n_grpo_pairs_per_law=args.n_grpo_pairs_per_law,
        )
    print(json.dumps(manifest["counts"], indent=2))
    print("SHA256:", json.dumps(manifest["sha256"], indent=2))


if __name__ == "__main__":
    main()
