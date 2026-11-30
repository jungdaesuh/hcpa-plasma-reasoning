"""Build deterministic HCPA Stage-1 datasets from synthetic tuples and synchronized dev-only shots.

Strictly enforces dev-only real-shot selection through a dev-only
`shot_pool` registry (750 DIII-D dev + 102 MAST dev;
zero exam, reserved, benchmark, or sealed held-out shots ever accessed).

Pre-flight fixes incorporated:
  - F5/F6: Synchronized single-flattop-timestamp extraction for DIII-D and MAST using
    explicit deterministic physical units, rejecting out-of-range/missing states instead
    of silent clipping or geometry imputation.
  - F4: Uses profile-mean core density (`thomson_core_ne` mean on DIII-D; `lne_mean` on MAST)
    to better match line-averaged density in Greenwald fraction.
  - F7: Expands dev-shot scanning (`160` DIII-D + all `102` allowed MAST) and selects
    shot-diverse opposing pairs so `E_alfven_speed` has >=10 real pairs and anchors are
    not repeatedly reused.
  - F25: `_worked_trace_abc` determines dominance via exact physical log-ratios.
  - F28: Pre-filters MAST parquet strictly by `shot_pool` allowlist via PyArrow predicate
    pushdown before materializing rows and computes provenance/registry checks dynamically.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hcpa.physics_laws import (
    HELDOUT_LAWS,
    OBSERVABLE_BOUNDS,
    OBSERVABLE_NAMES,
    TRAIN_LAWS,
    CounterfactualPair,
    InvariancePair,
    PairMember,
    PlasmaState,
    evaluate_law,
    make_irrelevant_perturbation,
    make_opposing_pair,
    sample_synthetic_state,
)
from hcpa.renderer import check_image_has_no_text_margins, render_pair_image
from hcpa.wordings import (
    EVAL_WORDING_FAMILIES,
    TRAIN_COMPARISON_WORDING_FAMILIES,
    TRAIN_WORDING_FAMILIES,
    render_prompt,
)

REPO_ROOT = Path(os.environ.get("HCPA_REPO_ROOT", str(Path(__file__).resolve().parents[1])))
SHOT_POOL_DIR = Path(os.environ.get("HCPA_SHOT_POOL_DIR", str(REPO_ROOT / "data" / "shot_pool")))
D3D_LOCAL_DIR = Path(os.environ.get("HCPA_D3D_DIR", str(REPO_ROOT / "data" / "diii_d_train")))
MAST_DEV_TABLE = Path(os.environ.get("HCPA_MAST_DEV_TABLE", str(REPO_ROOT / "data" / "real_mast.parquet")))
DEFAULT_DATASET_DIR = Path(os.environ.get("HCPA_DATA_DIR", "./data"))

OBSERVABLE_TEXT_LABELS: dict[str, str] = {
    "ne_1e19_m3": "electron density",
    "te_keV": "electron temperature",
    "bt_T": "toroidal magnetic field",
    "ip_MA": "plasma current",
    "a_m": "minor radius",
    "r0_m": "major radius",
    "q95": "edge safety factor",
}


def load_dev_allowlists() -> tuple[set[str], set[int]]:
    """Load the official Nov 23 dev-only shot registries via `shot_pool.py`."""
    if str(SHOT_POOL_DIR) not in sys.path:
        sys.path.insert(0, str(SHOT_POOL_DIR))
    import shot_pool  # noqa: PLC0415

    return set(shot_pool.diii_d_filenames()), set(shot_pool.mast_shot_numbers())


def verify_shots_against_sealed_registries(
    d3d_shots: set[str],
    mast_shots: set[int],
) -> dict[str, Any]:
    """Dynamically verify dev shot sets against allowlists and excluded exam/reserved/benchmark registries (F28)."""
    allowed_d3d, allowed_mast = load_dev_allowlists()
    if str(SHOT_POOL_DIR) not in sys.path:
        sys.path.insert(0, str(SHOT_POOL_DIR))
    import shot_pool  # noqa: PLC0415

    exam_a = set(shot_pool.registry("job1/split/exam_A.json")["shots"])
    exam_b = set(shot_pool.registry("job1/split/exam_B.json")["shots"])
    mast_res = shot_pool.registry("stage4/dev_clean/RESERVED_SHOTS.json")
    mast_bench = set(shot_pool.registry("stage4/dev_benchmark/BENCHMARK_SHOTS.json")["shots"])
    blocked_mast = set(mast_res["shots"]) | set(mast_res["tuning_shots"]) | mast_bench

    d3d_outside = d3d_shots - allowed_d3d
    mast_outside = mast_shots - allowed_mast
    d3d_exam_hit = d3d_shots & (exam_a | exam_b)
    mast_blocked_hit = mast_shots & blocked_mast

    if d3d_outside:
        raise AssertionError(f"Non-dev DIII-D shots detected: {sorted(d3d_outside)[:5]}")
    if mast_outside:
        raise AssertionError(f"Non-dev MAST shots detected: {sorted(mast_outside)[:5]}")
    if d3d_exam_hit:
        raise AssertionError(f"Exam DIII-D shots detected: {sorted(d3d_exam_hit)[:5]}")
    if mast_blocked_hit:
        raise AssertionError(f"Reserved/benchmark MAST shots detected: {sorted(mast_blocked_hit)[:5]}")

    return {
        "d3d_allowlist_ok": True,
        "mast_allowlist_ok": True,
        "exam_or_reserved_overlap": False,
        "sealed_mast_touched": False,
    }


def _flatten_numeric(arr: Any) -> np.ndarray:
    if arr is None:
        return np.array([], dtype=np.float64)
    a = np.asarray(arr)
    if a.dtype == object:
        parts = [_flatten_numeric(el) for el in a.ravel() if el is not None]
        return np.concatenate(parts) if parts else np.array([], dtype=np.float64)
    return a.astype(np.float64).ravel()


def _validate_within_bounds(vals: dict[str, Any]) -> PlasmaState | None:
    """Strictly validate all 7 physical observables inside `OBSERVABLE_BOUNDS` (ZERO silent clipping, F6)."""
    for name, (lo, hi) in OBSERVABLE_BOUNDS.items():
        v = vals.get(name)
        if v is None or not isinstance(v, (int, float, np.floating)) or not math.isfinite(float(v)):
            return None
        fv = float(v)
        if fv < lo or fv > hi:
            return None
    if float(vals["r0_m"]) < 1.25 * float(vals["a_m"]):
        return None
    return PlasmaState(
        ne_1e19_m3=float(vals["ne_1e19_m3"]),
        te_keV=float(vals["te_keV"]),
        bt_T=float(vals["bt_T"]),
        ip_MA=float(vals["ip_MA"]),
        a_m=float(vals["a_m"]),
        r0_m=float(vals["r0_m"]),
        q95=float(vals["q95"]),
        provenance=str(vals.get("provenance", "real_dev")),
    )


def _extract_single_d3d_flattop_state(path: Path, fname: str) -> PlasmaState | None:
    """Extract ONE temporally synchronized flattop PlasmaState from a dev DIII-D parquet (F5/F6)."""
    df = pd.read_parquet(
        path,
        columns=[
            "efit_times",
            "efit_q95",
            "efit_r_axis",
            "efit_lcfs_r",
            "thomson_core_times",
            "thomson_core_Te",
            "thomson_core_ne",
            "magnetics_plasma_current",
            "magnetics_plasma_current_times",
            "magnetics_bcoil",
            "magnetics_time",
        ],
    )
    if len(df) == 0:
        return None
    row = df.iloc[0]

    efit_t = np.asarray(row["efit_times"], dtype=np.float64)
    ip_t = np.asarray(row["magnetics_plasma_current_times"], dtype=np.float64)
    ip_ka = np.abs(np.asarray(row["magnetics_plasma_current"], dtype=np.float64))
    mag_t = np.asarray(row["magnetics_time"], dtype=np.float64)
    bcoil_ka = np.abs(np.asarray(row["magnetics_bcoil"], dtype=np.float64))
    ts_t = np.asarray(row["thomson_core_times"], dtype=np.float64)
    q95_arr = np.abs(np.asarray(row["efit_q95"], dtype=np.float64))
    r0_arr = np.asarray(row["efit_r_axis"], dtype=np.float64)
    lcfs_r_seq = row["efit_lcfs_r"]
    te_seq = row["thomson_core_Te"]
    ne_seq = row["thomson_core_ne"]

    if efit_t.size == 0 or ip_t.size < 2 or mag_t.size < 2 or ts_t.size == 0:
        return None

    # Sort time arrays if needed for exact linear interpolation
    ip_ord = np.argsort(ip_t)
    ip_t, ip_ka = ip_t[ip_ord], ip_ka[ip_ord]
    mag_ord = np.argsort(mag_t)
    mag_t, bcoil_ka = mag_t[mag_ord], bcoil_ka[mag_ord]

    ip_valid = np.isfinite(ip_t) & np.isfinite(ip_ka)
    mag_valid = np.isfinite(mag_t) & np.isfinite(bcoil_ka)
    if ip_valid.sum() < 2 or mag_valid.sum() < 2:
        return None
    ip_t, ip_ka = ip_t[ip_valid], ip_ka[ip_valid]
    mag_t, bcoil_ka = mag_t[mag_valid], bcoil_ka[mag_valid]

    ip_max_ka = float(np.max(ip_ka))
    if not math.isfinite(ip_max_ka) or ip_max_ka < 300.0:
        return None

    # Restrict candidate EFIT timestamps strictly to overlap with both magnetics & Thomson windows
    t_min_valid = max(float(ip_t[0]), float(mag_t[0]), float(np.nanmin(ts_t)))
    t_max_valid = min(float(ip_t[-1]), float(mag_t[-1]), float(np.nanmax(ts_t)))

    ip_at_efit = np.interp(efit_t, ip_t, ip_ka)
    bcoil_at_efit = np.interp(efit_t, mag_t, bcoil_ka)

    # Flattop: Ip >= 0.85 * shot peak Ip AND >= 300 kA AND inside valid diagnostic time window
    flat_indices = [
        idx
        for idx in range(len(efit_t))
        if (
            t_min_valid <= efit_t[idx] <= t_max_valid
            and ip_at_efit[idx] >= 0.85 * ip_max_ka
            and ip_at_efit[idx] >= 300.0
            and math.isfinite(q95_arr[idx])
            and math.isfinite(r0_arr[idx])
            and r0_arr[idx] > 0.5
        )
    ]
    if not flat_indices:
        return None

    # Search outward from the middle of the flattop for the first timestamp where ALL diagnostics
    # synchronize within <= 25 ms and pass strict physical bounds without clipping or imputation.
    mid_pos = len(flat_indices) // 2
    ordered_pos = sorted(range(len(flat_indices)), key=lambda k: abs(k - mid_pos))

    for pos in ordered_pos:
        idx = flat_indices[pos]
        t_star = float(efit_t[idx])
        ts_idx = int(np.argmin(np.abs(ts_t - t_star)))
        if abs(float(ts_t[ts_idx]) - t_star) > 25.0:
            continue

        # Minor radius from EFIT LCFS at this exact timestamp (zero default imputation!)
        try:
            lcfs_r = _flatten_numeric(lcfs_r_seq[idx])
        except Exception:
            continue
        lcfs_r = lcfs_r[np.isfinite(lcfs_r) & (lcfs_r > 0.5)]
        if lcfs_r.size < 8:
            continue
        a_m = 0.5 * float(np.max(lcfs_r) - np.min(lcfs_r))

        # Core Thomson Te [eV] and ne [m^-3] at this exact synchronized timestamp
        te_ch = _flatten_numeric(te_seq[ts_idx])
        ne_ch = _flatten_numeric(ne_seq[ts_idx])
        te_valid = te_ch[np.isfinite(te_ch) & (te_ch > 10.0)]
        ne_valid = ne_ch[np.isfinite(ne_ch) & (ne_ch > 1.0e17)]
        if te_valid.size < 4 or ne_valid.size < 4:
            continue

        # Explicit deterministic DIII-D physical source units (zero heuristic guessing):
        #   thomson_core_Te: eV -> keV (/ 1e3)
        #   thomson_core_ne: m^-3 -> 1e19 m^-3 (/ 1e19), mean across core chords (line-avg proxy)
        #   magnetics_plasma_current: kA -> MA (/ 1e3)
        #   magnetics_bcoil: kA (24 TF coils x 6 turns = 144 turns) -> B_T(R0) = 2.88e-2 * I_kA / R0
        r0_m = float(r0_arr[idx])
        te_kev = float(np.quantile(te_valid, 0.75)) / 1000.0
        ne_19 = float(np.mean(ne_valid)) / 1.0e19
        ip_ma = float(ip_at_efit[idx]) / 1000.0
        bt_t = 2.88e-2 * float(bcoil_at_efit[idx]) / r0_m
        q95 = float(q95_arr[idx])

        st = _validate_within_bounds(
            {
                "ne_1e19_m3": ne_19,
                "te_keV": te_kev,
                "bt_T": bt_t,
                "ip_MA": ip_ma,
                "a_m": a_m,
                "r0_m": r0_m,
                "q95": q95,
                "provenance": f"dev_d3d:{fname}@t={t_star:.1f}ms",
            }
        )
        if st is not None:
            return st
    return None


def load_real_d3d_dev_states(
    max_shots: int = 160,
    excluded_fnames: set[str] | None = None,
) -> tuple[list[PlasmaState], list[str]]:
    """Extract synchronized flattop DIII-D PlasmaStates strictly from `shot_pool.diii_d_filenames()`."""
    allowed_d3d, _ = load_dev_allowlists()
    excl = excluded_fnames or set()
    chosen = [fn for fn in sorted(allowed_d3d) if fn not in excl]
    states: list[PlasmaState] = []
    used_names: list[str] = []
    for fname in chosen:
        if len(states) >= max_shots:
            break
        if fname not in allowed_d3d or fname in excl:
            raise AssertionError(f"Blocked non-dev/excluded DIII-D shot: {fname}")
        path = D3D_LOCAL_DIR / fname
        if not path.exists():
            continue
        st = _extract_single_d3d_flattop_state(path, fname)
        if st is not None:
            states.append(st)
            used_names.append(fname)
    return states, used_names


def load_real_mast_dev_states(
    max_shots: int = 102,
    excluded_shots: set[int] | None = None,
) -> tuple[list[PlasmaState], list[int]]:
    """Extract synchronized flattop MAST PlasmaStates strictly pre-filtered by `shot_pool.mast_shot_numbers()` (F28)."""
    _, allowed_mast = load_dev_allowlists()
    excl = excluded_shots or set()
    allowed_targets = sorted(allowed_mast - excl)
    if not allowed_targets or not MAST_DEV_TABLE.exists():
        return [], []

    # Predicate pushdown filters strictly by dev allowlist BEFORE reading non-dev rows into memory!
    df = pd.read_parquet(
        MAST_DEV_TABLE,
        columns=["shot", "ne_physical", "t", "flat", "lte_c", "lne_c", "lne_mean", "ip", "tf", "R0", "a", "q95"],
        filters=[("shot", "in", [str(s) for s in allowed_targets])],
    )
    if df.empty:
        return [], []
    df["shot_int"] = df["shot"].astype(int)
    if not set(df["shot_int"].unique()).issubset(allowed_mast):
        raise AssertionError("Non-dev MAST shot survived predicate pushdown!")

    # Strictly require verified physical density AND flattop flag AND non-null physical columns
    df = df[(df["ne_physical"] == True) & (df["flat"] == True)].copy()  # noqa: E712
    df = df.dropna(subset=["t", "lte_c", "lne_mean", "ip", "tf", "R0", "a", "q95"])

    states: list[PlasmaState] = []
    used_shots: list[int] = []
    for shot_id in sorted(int(s) for s in df["shot_int"].unique()):
        if len(states) >= max_shots:
            break
        if shot_id not in allowed_mast or shot_id in excl:
            raise AssertionError(f"Blocked non-dev/excluded MAST shot: {shot_id}")
        sub = df[df["shot_int"] == shot_id].sort_values("t")
        mid_pos = len(sub) // 2
        ordered_pos = sorted(range(len(sub)), key=lambda k: abs(k - mid_pos))
        for pos in ordered_pos:
            row = sub.iloc[pos]
            lte_c = float(row["lte_c"])
            lne_mean = float(row["lne_mean"])
            ip_ka = abs(float(row["ip"]))
            tf_ka = abs(float(row["tf"]))
            r0_m = float(row["R0"])
            a_m = float(row["a"])
            q95 = abs(float(row["q95"]))
            t_s = float(row["t"])
            if r0_m <= 0.4:
                continue

            # Explicit deterministic MAST physical source units (zero heuristic guessing):
            #   lte_c: ln(Te [eV]) -> keV = exp(lte_c) / 1000
            #   lne_mean: ln(profile-mean ne [1e19 m^-3]) -> 1e19 m^-3 = exp(lne_mean)
            #   ip: kA -> MA = |ip| / 1000
            #   tf: kA (12 TF coils x 2 turns = 24 turns) -> B_T(R0) = 4.8e-3 * |tf| / R0
            te_kev = math.exp(lte_c) / 1000.0
            ne_19 = math.exp(lne_mean)
            ip_ma = ip_ka / 1000.0
            bt_t = 4.8e-3 * tf_ka / r0_m

            st = _validate_within_bounds(
                {
                    "ne_1e19_m3": ne_19,
                    "te_keV": te_kev,
                    "bt_T": bt_t,
                    "ip_MA": ip_ma,
                    "a_m": a_m,
                    "r0_m": r0_m,
                    "q95": q95,
                    "provenance": f"dev_mast:{shot_id}@t={t_s:.4f}s",
                }
            )
            if st is not None:
                states.append(st)
                used_shots.append(shot_id)
                break
    return states, used_shots


def _shot_key_from_provenance(prov: str) -> str:
    """Extract canonical shot identifier (without `@t=...`) from internal provenance string."""
    return prov.split("@", 1)[0]


def _find_real_opposing_pairs(
    states: list[PlasmaState],
    law_id: str,
    n_pairs: int,
    prefix: str,
    min_abs_log_ratio: float = 0.22,
    rng: np.random.Generator | None = None,
) -> list[CounterfactualPair]:
    """Select diverse, non-reused opposing-variation pairs strictly from real dev-only states (F7)."""
    if len(states) < 2 or n_pairs <= 0:
        return []
    gen = rng if rng is not None else np.random.default_rng(20261125)

    pos_candidates: list[tuple[str, str, PairMember]] = []
    neg_candidates: list[tuple[str, str, PairMember]] = []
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
            if law_id == "D_spitzer_resistivity":
                if evaluate_law("B_electron_pressure", sx) <= evaluate_law("B_electron_pressure", sy):
                    continue
            elif law_id == "E_alfven_speed":
                if (sy.bt_T - sx.bt_T) * (sy.ne_1e19_m3 - sx.ne_1e19_m3) <= 0.0:
                    continue
            elif law_id == "F_greenwald_fraction":
                if (sy.ne_1e19_m3 - sx.ne_1e19_m3) * (sy.ip_MA - sx.ip_MA) <= 0.0:
                    continue
            elif law_id == "G_collisionality":
                if (sy.ne_1e19_m3 - sx.ne_1e19_m3) * (sy.te_keV - sx.te_keV) <= 0.0:
                    continue
            mem = PairMember(
                member_id=f"{prefix}_{law_id}_{i}_{j}",
                law_id=law_id,
                state_x=sx,
                state_y=sy,
                val_x=vx,
                val_y=vy,
                answer="Y" if vy > vx else "X",
                log_ratio_y_over_x=lr,
            )
            if mem.answer == "Y":
                pos_candidates.append((kx, ky, mem))
            else:
                neg_candidates.append((kx, ky, mem))

    if not pos_candidates or not neg_candidates:
        return []

    # Shuffle deterministically, then greedily pick candidates minimizing shot reuse across pairs!
    pos_perm = [pos_candidates[idx] for idx in gen.permutation(len(pos_candidates)).tolist()]
    neg_perm = [neg_candidates[idx] for idx in gen.permutation(len(neg_candidates)).tolist()]

    shot_usage: Counter[str] = Counter()
    used_edge_pos: set[tuple[str, str]] = set()
    used_edge_neg: set[tuple[str, str]] = set()

    def _pick_diverse(
        pool: list[tuple[str, str, PairMember]],
        used_edges: set[tuple[str, str]],
        avoid_shots: set[str],
    ) -> tuple[str, str, PairMember] | None:
        best_item = None
        best_score = (10**9, 10**9, 10**9)
        for item in pool:
            kx, ky, _mem = item
            if (kx, ky) in used_edges:
                continue
            overlap = int(kx in avoid_shots) + int(ky in avoid_shots)
            max_use = max(shot_usage[kx], shot_usage[ky])
            sum_use = shot_usage[kx] + shot_usage[ky]
            sc = (overlap, max_use, sum_use)
            if sc < best_score:
                best_score = sc
                best_item = item
                if sc == (0, 0, 0):
                    break
        return best_item

    pairs: list[CounterfactualPair] = []
    for k in range(n_pairs):
        pick_a = _pick_diverse(pos_perm, used_edge_pos, set())
        if pick_a is None:
            break
        kxa, kya, ma = pick_a
        pick_b = _pick_diverse(neg_perm, used_edge_neg, {kxa, kya})
        if pick_b is None:
            break
        kxb, kyb, mb = pick_b
        used_edge_pos.add((kxa, kya))
        used_edge_neg.add((kxb, kyb))
        shot_usage[kxa] += 1
        shot_usage[kya] += 1
        shot_usage[kxb] += 1
        shot_usage[kyb] += 1

        # Randomize member_a vs member_b order
        if float(gen.random()) < 0.5:
            ma, mb = mb, ma

        pid = f"{prefix}_{law_id}_p{k:02d}"
        pairs.append(
            CounterfactualPair(
                pair_id=pid,
                law_id=law_id,
                member_a=PairMember(
                    member_id=f"{pid}_a",
                    law_id=law_id,
                    state_x=ma.state_x,
                    state_y=ma.state_y,
                    val_x=ma.val_x,
                    val_y=ma.val_y,
                    answer=ma.answer,
                    log_ratio_y_over_x=ma.log_ratio_y_over_x,
                ),
                member_b=PairMember(
                    member_id=f"{pid}_b",
                    law_id=law_id,
                    state_x=mb.state_x,
                    state_y=mb.state_y,
                    val_x=mb.val_x,
                    val_y=mb.val_y,
                    answer=mb.answer,
                    log_ratio_y_over_x=mb.log_ratio_y_over_x,
                ),
                shortcut_description=f"real_dev_opposing_{law_id}",
            )
        )
    return pairs


def _worked_trace_abc(member: PairMember) -> str:
    """Short qualitative worked-solution trace for {A, B, C} using exact physical log-ratios (F25)."""
    sx, sy = member.state_x, member.state_y
    if member.law_id == "A_observables" and member.target_observable:
        lbl = OBSERVABLE_TEXT_LABELS[member.target_observable]
        comp = "higher in State Y" if getattr(sy, member.target_observable) > getattr(sx, member.target_observable) else "higher in State X"
        return f"Inspecting the {lbl} channel shows the continuous profile is {comp}.\nANSWER: {member.answer}"
    if member.law_id == "B_electron_pressure":
        dlog_ne = math.log(sy.ne_1e19_m3 / sx.ne_1e19_m3)
        dlog_te = math.log(sy.te_keV / sx.te_keV)
        ne_dir = "higher in Y" if dlog_ne >= 0.0 else "higher in X"
        te_dir = "higher in Y" if dlog_te >= 0.0 else "higher in X"
        dom = "density" if abs(dlog_ne) >= abs(dlog_te) else "temperature"
        return (
            f"Electron pressure scales as n_e * T_e. Density (cyan) is {ne_dir} while "
            f"temperature (orange-red) is {te_dir}; the larger relative shift in {dom} "
            f"makes the product larger in State {member.answer}.\nANSWER: {member.answer}"
        )
    bt_dir = "stronger in Y" if sy.bt_T > sx.bt_T else "stronger in X"
    return (
        f"Magnetic pressure scales as B_T^2 / (2 mu_0). The blue toroidal-field band is {bt_dir}, "
        f"so State {member.answer} has greater magnetic pressure.\nANSWER: {member.answer}"
    )


def _serialize_member(
    member: PairMember,
    pair_id: str,
    pair_kind: str,
    split: str,
    family_name: str,
    img_dir: Path,
    include_worked_trace: bool = False,
) -> dict[str, Any]:
    obs_label = OBSERVABLE_TEXT_LABELS.get(member.target_observable or "")
    prompt = render_prompt(member.law_id, family_name, split=split, observable_label=obs_label)
    img = render_pair_image(member.state_x, member.state_y)
    checks = check_image_has_no_text_margins(img)
    if not checks["all_clean"]:
        raise AssertionError(f"Rendered image failed margin/cleanliness check: {checks}")
    img_path = img_dir / f"{member.member_id}.png"
    img.save(img_path, format="PNG")
    rec: dict[str, Any] = {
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
        "log_ratio_y_over_x": round(member.log_ratio_y_over_x, 6),
        "state_x_norm": [round(float(v), 6) for v in member.state_x.as_normalized_vector()],
        "state_y_norm": [round(float(v), 6) for v in member.state_y.as_normalized_vector()],
        "state_x_phys": [round(float(v), 6) for v in member.state_x.as_vector()],
        "state_y_phys": [round(float(v), 6) for v in member.state_y.as_vector()],
    }
    if include_worked_trace:
        rec["worked_trace"] = _worked_trace_abc(member)
    return rec


def build_stage1_dataset(
    output_dir: Path = DEFAULT_DATASET_DIR,
    seed: int = 20261125,
    n_train_per_law: int = 100,
    n_eval_synth_pairs_per_law: int = 12,
    n_eval_invar_pairs_per_law: int = 6,
    n_eval_real_d3d_pairs_per_law: int = 6,
    n_eval_real_mast_pairs_per_law: int = 6,
    n_eval_real_d3d_alfven_pairs: int = 12,
    max_d3d_shots: int = 160,
    max_mast_shots: int = 102,
) -> dict[str, Any]:
    """Generate all Stage-1 train/eval JSONL files, pure-continuous PNGs, and audit manifest."""
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    train_families = sorted(TRAIN_COMPARISON_WORDING_FAMILIES)
    eval_families = sorted(EVAL_WORDING_FAMILIES.keys())

    # 1. Training records strictly over TRAIN_LAWS {A, B, C} with TRAIN_WORDING_FAMILIES.
    train_records: list[dict[str, Any]] = []
    for k in range(n_train_per_law):
        obs = OBSERVABLE_NAMES[k % len(OBSERVABLE_NAMES)]
        s0 = sample_synthetic_state(rng, margin=0.14)
        s1 = sample_synthetic_state(rng, margin=0.14)
        while abs(math.log(getattr(s1, obs) / getattr(s0, obs))) < 0.30:
            s1 = sample_synthetic_state(rng, margin=0.14)
        vx = evaluate_law("A_observables", s0, target_observable=obs)
        vy = evaluate_law("A_observables", s1, target_observable=obs)
        m_a = PairMember(f"tr_A_{k:03d}_a", "A_observables", s0, s1, vx, vy, "Y" if vy > vx else "X", math.log(vy / vx), obs)
        m_b = PairMember(f"tr_A_{k:03d}_b", "A_observables", s1, s0, vy, vx, "Y" if vx > vy else "X", math.log(vx / vy), obs)
        fam_a = train_families[(2 * k) % len(train_families)]
        fam_b = train_families[(2 * k + 1) % len(train_families)]
        train_records.append(_serialize_member(m_a, f"tr_A_{k:03d}", "train_order_pair", "train", fam_a, img_dir, True))
        train_records.append(_serialize_member(m_b, f"tr_A_{k:03d}", "train_order_pair", "train", fam_b, img_dir, True))

    for law_id in ("B_electron_pressure", "C_magnetic_pressure"):
        for k in range(n_train_per_law):
            pair = make_opposing_pair(law_id, rng, f"tr_{law_id[0]}_{k:03d}")
            fam_a = train_families[(2 * k) % len(train_families)]
            fam_b = train_families[(2 * k + 1) % len(train_families)]
            train_records.append(_serialize_member(pair.member_a, pair.pair_id, "train_opposing", "train", fam_a, img_dir, True))
            train_records.append(_serialize_member(pair.member_b, pair.pair_id, "train_opposing", "train", fam_b, img_dir, True))

    # 2. Held-out synthetic evaluation records strictly over HELDOUT_LAWS {D, E, F, G} with EVAL_WORDING_FAMILIES.
    eval_synth_records: list[dict[str, Any]] = []
    for law_id in HELDOUT_LAWS:
        for k in range(n_eval_synth_pairs_per_law):
            pair = make_opposing_pair(law_id, rng, f"ev_syn_{law_id[0]}_{k:02d}")
            fam = eval_families[k % len(eval_families)]
            eval_synth_records.append(_serialize_member(pair.member_a, pair.pair_id, "opposing_pair", "eval", fam, img_dir))
            eval_synth_records.append(_serialize_member(pair.member_b, pair.pair_id, "opposing_pair", "eval", fam, img_dir))
        for k in range(n_eval_invar_pairs_per_law):
            base_pair = make_opposing_pair(law_id, rng, f"ev_inv_src_{law_id[0]}_{k:02d}")
            src_member = base_pair.member_a if (k % 2 == 0) else base_pair.member_b
            inv: InvariancePair = make_irrelevant_perturbation(src_member, rng, f"ev_inv_{law_id[0]}_{k:02d}")
            fam = eval_families[(k + 1) % len(eval_families)]
            rec_orig = _serialize_member(inv.original, inv.pair_id, "invariance_pair", "eval", fam, img_dir)
            rec_pert = _serialize_member(inv.perturbed, inv.pair_id, "invariance_pair", "eval", fam, img_dir)
            rec_orig["perturbed_vars"] = list(inv.perturbed_vars)
            rec_pert["perturbed_vars"] = list(inv.perturbed_vars)
            eval_synth_records.append(rec_orig)
            eval_synth_records.append(rec_pert)

    # 3. Synchronized real dev-only evaluation pairs (strictly gated via shot_pool.py — zero sealed shots).
    # Note: reserve at most ~50% of MAST physical flattop shots (~32) for eval so Stage-2 {A,B,C}
    # keeps strictly disjoint real MAST dev shots for training/validation too!
    d3d_states, d3d_loaded = load_real_d3d_dev_states(max_shots=max_d3d_shots)
    mast_states_all, mast_loaded_all = load_real_mast_dev_states(max_shots=max_mast_shots)
    n_mast_eval = max(20, min(len(mast_states_all) // 2 + 6, len(mast_states_all))) if mast_states_all else 0
    mast_states = mast_states_all[:n_mast_eval]
    mast_loaded = mast_loaded_all[:n_mast_eval]

    eval_real_records: list[dict[str, Any]] = []
    real_pair_lineage: list[dict[str, Any]] = []
    used_d3d_in_pairs: set[str] = set()
    used_mast_in_pairs: set[int] = set()

    for tag, st_list in (("d3d_dev", d3d_states), ("mast_dev", mast_states)):
        for law_id in HELDOUT_LAWS:
            if tag == "d3d_dev":
                n_want = n_eval_real_d3d_alfven_pairs if law_id == "E_alfven_speed" else n_eval_real_d3d_pairs_per_law
            else:
                n_want = n_eval_real_mast_pairs_per_law
            pairs = _find_real_opposing_pairs(st_list, law_id, n_pairs=n_want, prefix=f"ev_{tag}", rng=rng)
            for idx, pair in enumerate(pairs):
                fam = eval_families[idx % len(eval_families)]
                rec_a = _serialize_member(pair.member_a, pair.pair_id, f"real_{tag}_opposing", "eval", fam, img_dir)
                rec_b = _serialize_member(pair.member_b, pair.pair_id, f"real_{tag}_opposing", "eval", fam, img_dir)
                eval_real_records.append(rec_a)
                eval_real_records.append(rec_b)

                # Track exact pair-level shot lineage (internal manifest only; NEVER in model prompts!)
                pair_provs = [
                    pair.member_a.state_x.provenance,
                    pair.member_a.state_y.provenance,
                    pair.member_b.state_x.provenance,
                    pair.member_b.state_y.provenance,
                ]
                real_pair_lineage.append(
                    {
                        "pair_id": pair.pair_id,
                        "law_id": law_id,
                        "machine_group": tag,
                        "provenances": pair_provs,
                    }
                )
                for prov in pair_provs:
                    key = _shot_key_from_provenance(prov)
                    if key.startswith("dev_d3d:"):
                        used_d3d_in_pairs.add(key.split(":", 1)[1])
                    elif key.startswith("dev_mast:"):
                        used_mast_in_pairs.add(int(key.split(":", 1)[1]))

    # Dynamically verify ALL loaded and pair-used real dev shots against registries (F28)
    reg_check = verify_shots_against_sealed_registries(
        set(d3d_loaded) | used_d3d_in_pairs,
        set(mast_loaded) | used_mast_in_pairs,
    )

    def _write_jsonl(path: Path, recs: list[dict[str, Any]]) -> str:
        text = "\n".join(json.dumps(r, sort_keys=True) for r in recs) + "\n"
        path.write_text(text, encoding="utf-8")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    real_pairs_by_law = {
        law: sum(1 for p in real_pair_lineage if p["law_id"] == law)
        for law in HELDOUT_LAWS
    }

    manifest = {
        "seed": seed,
        "encoding_version": "option_a_shared_log_span_ln32_v2",
        "collisionality_formula": "ne * q95 * R0^(5/2) / (Te^2 * a^(3/2))",
        "train_laws": list(TRAIN_LAWS),
        "heldout_laws": list(HELDOUT_LAWS),
        "train_wording_families": train_families,
        "eval_wording_families": eval_families,
        "counts": {
            "train_abc_items": len(train_records),
            "eval_defg_synth_items": len(eval_synth_records),
            "eval_defg_real_dev_items": len(eval_real_records),
            "eval_defg_real_dev_pairs_by_law": real_pairs_by_law,
            "d3d_dev_states_loaded": len(d3d_states),
            "mast_dev_states_loaded": len(mast_states),
        },
        "provenance": {
            "d3d_dev_shots_used": sorted(set(d3d_loaded)),
            "mast_dev_shots_used": sorted(set(mast_loaded)),
            "d3d_dev_shots_in_eval_pairs": sorted(used_d3d_in_pairs),
            "mast_dev_shots_in_eval_pairs": sorted(used_mast_in_pairs),
            "real_pair_lineage": real_pair_lineage,
            **reg_check,
        },
        "sha256": {
            "train_abc.jsonl": _write_jsonl(output_dir / "train_abc.jsonl", train_records),
            "eval_defg_synth.jsonl": _write_jsonl(output_dir / "eval_defg_synth.jsonl", eval_synth_records),
            "eval_defg_real_dev.jsonl": _write_jsonl(output_dir / "eval_defg_real_dev.jsonl", eval_real_records),
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_stage1_dataset()
    print(json.dumps(m["counts"], indent=2))
    print("SHA256:", json.dumps(m["sha256"], indent=2))
