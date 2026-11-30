"""Stage-4 Physics-Grounded Multimodal Reasoning (PGMR) real-tokamak dataset builder.

Constructs zero-leakage, non-formula experimental plasma benchmarks strictly from
dev-allowlisted DIII-D shots (train / val / locked blind_test, disjoint by shot ID
and disjoint from Stage-3A `eval_defg_real_dev`, `exam_A`, `exam_B`) and dev-allowlisted
MAST shots (100% held out for pure zero-shot DIII-D -> MAST evaluation; zero MAST
training data ever enters train/val/scalers).

Five real experimental tasks (each evaluated as opposing X/Y pairs in both orders):
  - `T1_beta_n` (TRAINED on DIII-D, TESTED on DIII-D + zero-shot MAST):
      Normalized Troyon beta (`beta_N`); opposing pairs select cases where the naive
      electron-only textbook proxy `<n_e T_e> / (I_p / (a_phys B_T))` fails or opposes
      true `beta_N`, requiring full profile/shaping/MHD reasoning.
  - `T2_li` (TRAINED on DIII-D, TESTED on DIII-D):
      Internal inductance (`l_i`, current-profile peakedness); opposing pairs select cases
      where raw `T_e` peaking alone fails or opposes true `l_i`.
  - `T3_future_dbeta_n` (TRAINED on DIII-D, TESTED on DIII-D + zero-shot MAST):
      Future experimental evolution `beta_N(t + ~100ms) - beta_N(t)` predicted strictly
      from causal raw diagnostics up to time `t` (`[t - 80ms, t]`, zero future inputs).
  - `T4_kappa_unseen` (100% HELD-OUT ZERO-SHOT PHYSICS TARGET, never trained):
      Plasma vertical elongation (`kappa`) from free-boundary coil shaping + plasma state.
  - `T5_delta_unseen` (100% HELD-OUT ZERO-SHOT PHYSICS TARGET, never trained):
      Plasma triangularity (`delta`) from hexapole coil moments + plasma state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from hcpa.data_builder import (
    D3D_LOCAL_DIR,
    DEFAULT_DATASET_DIR,
    MAST_DEV_TABLE,
    load_dev_allowlists,
    verify_shots_against_sealed_registries,
)
from hcpa.stage3b_data import (
    D3D_SOLENOID_CORE_TURNS,
    D3D_TF_TURNS,
    DEFAULT_MAST_RAW_CACHE,
    MAST_COIL_CENTROIDS,
    MAST_SOLENOID_KA_TURNS_PER_KA,
    MAST_TF_TURNS,
    MODALITY_IDS,
    RawDiagnosticSnapshot,
    RawSensorMeasurement,
    assert_zero_efit_columns,
    load_eval_defg_real_dev_shots,
    recover_d3d_ip_ka_on_frames,
)
from hcpa.stage3b_encoder import compute_vacuum_bz_and_grad, extract_physics_summary_features

STAGE4_TRAIN_TASKS: tuple[str, ...] = ("T1_beta_n", "T2_li", "T3_future_dbeta_n")
STAGE4_UNSEEN_TASKS: tuple[str, ...] = ("T4_kappa_unseen", "T5_delta_unseen")
STAGE4_ALL_TASKS: tuple[str, ...] = STAGE4_TRAIN_TASKS + STAGE4_UNSEEN_TASKS

# Causal past-frame raw sensor modality IDs appended to `raw_tokens` when `prev` exists (R6, P1-2).
# All IDs stay strictly < 12 (`V2EncoderConfig.n_modalities = 12`, disjoint from `MODALITY_IDS` 0..5).
PAST_MODALITY_IDS: dict[str, int] = {
    "prev_thomson_te": 6,
    "prev_thomson_ne": 7,
    "prev_plasma_current_ka": 8,
    "prev_dt_s": 9,
    "prev_pf_coil": 10,
    "prev_solenoid": 11,
}

STAGE4_TASK_META: dict[str, dict[str, str]] = {
    "T1_beta_n": {
        "name": "normalized Troyon beta (beta_N)",
        "target_key": "beta_n",
        "proxy_key": "beta_e_proxy",
        "question": (
            "Which tokamak plasma discharge state (State X or State Y) achieves the HIGHER "
            "experimental normalized Troyon beta (beta_N = beta_T / (I_p / (a B_T))), "
            "accounting for full radial thermal + fast-ion pressure integration, pedestal height, "
            "and shaped equilibrium volume rather than electron pressure alone?"
        ),
        "short_hint": "normalized Troyon beta (beta_N)",
    },
    "T2_li": {
        "name": "internal inductance (l_i)",
        "target_key": "li",
        "proxy_key": "te_peaking",
        "question": (
            "Which tokamak plasma discharge state (State X or State Y) has the HIGHER "
            "experimental internal inductance (l_i, indicating a more centrally peaked toroidal "
            "current density profile), combining Spitzer temperature-profile peaking, inductive "
            "current-ramp skin effects (dI_p/dt), and poloidal shaping / Shafranov shift?"
        ),
        "short_hint": "internal inductance (l_i)",
    },
    "T3_future_dbeta_n": {
        "name": "future 100 ms normalized beta evolution (Delta beta_N)",
        "target_key": "future_dbeta_n",
        "proxy_key": "dpe_dt_rel",
        "question": (
            "Given ONLY causal raw diagnostics measured up to time t (current profiles, coil "
            "currents, and recent 60-80 ms rates of change), which discharge (State X or State Y) "
            "experiences the MORE POSITIVE change in normalized beta (Delta beta_N = beta_N(t+100ms) - beta_N(t)) "
            "over the next ~100 ms?"
        ),
        "short_hint": "future 100 ms Delta beta_N",
    },
    "T4_kappa_unseen": {
        "name": "plasma vertical elongation (kappa)",
        "target_key": "kappa",
        "proxy_key": "pf_quadrupole_norm",
        "question": (
            "Which tokamak plasma discharge state (State X or State Y) has the HIGHER "
            "experimental plasma vertical elongation (kappa = (Z_max - Z_min) / (2 a)), "
            "determined by the free-boundary MHD force balance between the poloidal shaping "
            "coils (quadrupole/divertor pull), plasma current, and aspect ratio?"
        ),
        "short_hint": "vertical elongation (kappa)",
    },
    "T5_delta_unseen": {
        "name": "lower plasma triangularity (delta_bot)",
        "target_key": "delta",
        "proxy_key": "pf_hexapole_norm",
        "question": (
            "Which tokamak plasma discharge state (State X or State Y) has the HIGHER "
            "experimental lower plasma triangularity (delta_bot = (R_geo - R(Z_min)) / a, lower D-shaping strength), "
            "determined by the inboard-vs-outboard poloidal coil current balance and plasma geometry?"
        ),
        "short_hint": "lower triangularity (delta_bot)",
    },
}


@dataclass(frozen=True)
class Stage4StateRecord:
    """One synchronized real-tokamak state with causal raw diagnostics + real offline labels."""

    state_id: str
    machine: str  # metadata only, NEVER fed to model!
    shot_id: str
    time_s: float
    # Variable-length raw sensor tokens: list of [modality_id, r_m, z_m, value_si, signed_int]
    raw_tokens: list[list[float]]
    # Strictly input-only physics-anchor & dimensionless profile/causal-trend features (ZERO EFIT!)
    input_physics: dict[str, float]
    # Offline experimental targets (NEVER fed as inputs!)
    targets: dict[str, float | None]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _downsample_indices(n: int, max_pts: int = 24) -> list[int]:
    if n <= max_pts:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (max_pts - 1))) for i in range(max_pts)})


def _select_causal_index(times: np.ndarray, t_origin: float, max_lag: float) -> int | None:
    """Return index of the latest sample with `t_origin - max_lag <= times[i] <= t_origin`, or None."""
    valid = np.where((times <= t_origin) & (times >= t_origin - max_lag))[0]
    if valid.size == 0:
        return None
    return int(valid[int(np.argmax(times[valid]))])


def _compute_lcfs_shape(lcfs_r: np.ndarray, lcfs_z: np.ndarray) -> tuple[float, float, float, float] | None:
    """Compute (R_geo, a, kappa, delta_bot) from valid LCFS contour coordinates (offline target only).

    Uses lower triangularity `delta_bot = (R_geo - R(Z_min)) / a` to match MAST's `delta_b`
    target definition identically across machines.
    """
    mask = np.isfinite(lcfs_r) & np.isfinite(lcfs_z) & (lcfs_r > 0.2)
    r = lcfs_r[mask]
    z = lcfs_z[mask]
    if r.size < 8:
        return None
    r_max, r_min = float(r.max()), float(r.min())
    z_max, z_min = float(z.max()), float(z.min())
    r0 = 0.5 * (r_max + r_min)
    a = 0.5 * (r_max - r_min)
    if a <= 0.15 or r0 <= 0.35:
        return None
    kappa = 0.5 * (z_max - z_min) / a
    r_bot = float(r[int(np.argmin(z))])
    delta_bot = (r0 - r_bot) / a
    if not (0.9 <= kappa <= 3.0 and -0.4 <= delta_bot <= 1.1):
        return None
    return r0, a, kappa, delta_bot


def _compute_input_physics_features(
    meas: tuple[RawSensorMeasurement, ...],
    prev_te_mean: float | None,
    prev_ne_mean: float | None,
    prev_pe_mean: float | None,
    prev_ip_ka: float | None,
    prev_te_peaking: float | None,
    dt_prev_s: float | None,
    dt_ts_s: float | None = None,
) -> dict[str, float]:
    """Compute strictly zero-EFIT universal physics-anchor, profile-shape, and causal-trend features."""
    dummy_snap = RawDiagnosticSnapshot(
        machine="UNKNOWN",
        shot_id="x",
        time_s=0.0,
        provenance="x",
        measurements=meas,
        target_observables={},
    )
    anchor_vec = extract_physics_summary_features(dummy_snap)
    # Match `stage3b_encoder.py:181-205` & `stage4_v2_data.py:963`: [0]=ln(r_ref), [3]=ln(a_est), [10]=ln(qcyl_amp_turns).
    r0_phys = float(math.exp(float(anchor_vec[0])))
    a_phys = float(math.exp(float(anchor_vec[3])))
    q95_phys = float(math.exp(float(anchor_vec[10])))

    te_pts: list[tuple[float, float]] = []
    ne_pts: list[tuple[float, float]] = []
    pf_coils: list[tuple[float, float, float]] = []
    sol_sum = 0.0
    ip_ka = 500.0
    tf_ma_turns = 2.0
    for m in meas:
        if m.modality_id == MODALITY_IDS["thomson_te"]:
            te_pts.append((float(m.r_m), float(m.value_si)))
        elif m.modality_id == MODALITY_IDS["thomson_ne"]:
            ne_pts.append((float(m.r_m), float(m.value_si)))
        elif m.modality_id == MODALITY_IDS["pf_coil"]:
            pf_coils.append((float(m.r_m), float(m.z_m), float(m.value_si)))
        elif m.modality_id == MODALITY_IDS["solenoid_coil"]:
            sol_sum += float(m.value_si)
        elif m.modality_id == MODALITY_IDS["plasma_current_ka"]:
            ip_ka = max(float(m.value_si), 50.0)
        elif m.modality_id == MODALITY_IDS["tf_coil_ma_turns"]:
            tf_ma_turns = max(float(m.value_si), 0.1)

    bt_phys = float(0.2 * tf_ma_turns / max(r0_phys, 0.25))
    ip_ma = ip_ka / 1000.0
    te_vals = np.asarray([v for _, v in te_pts], dtype=np.float64)
    ne_vals = np.asarray([v for _, v in ne_pts], dtype=np.float64)
    r_vals = np.asarray([r for r, _ in te_pts], dtype=np.float64)
    n_pair = min(te_vals.size, ne_vals.size)
    pe_vals = te_vals[:n_pair] * ne_vals[:n_pair]  # proportional to p_e [keV * 1e19 m^-3]

    te_mean = float(np.mean(te_vals)) if te_vals.size else 0.5
    te_p90 = float(np.percentile(te_vals, 90)) if te_vals.size else 0.5
    te_p20 = float(np.percentile(te_vals, 20)) if te_vals.size else 0.1
    ne_mean = float(np.mean(ne_vals)) if ne_vals.size else 2.0
    ne_p90 = float(np.percentile(ne_vals, 90)) if ne_vals.size else 2.0
    pe_mean = float(np.mean(pe_vals)) if pe_vals.size else 1.0
    pe_p90 = float(np.percentile(pe_vals, 90)) if pe_vals.size else 1.0

    te_peaking = float(te_p90 / max(te_mean, 0.05))
    ne_peaking = float(ne_p90 / max(ne_mean, 0.1))
    pe_peaking = float(pe_p90 / max(pe_mean, 0.05))
    edge_pedestal_ratio = float(te_p20 / max(te_p90, 0.05))
    # Chord-agnostic dimensionless profile-integration factor & Te-ne correlation (valid on both vertical D3D & radial MAST!).
    pe_profile_factor = float(pe_mean / max(ne_mean * te_p90, 0.05))
    te_p50_over_p90 = float(np.percentile(te_vals, 50) / max(te_p90, 0.05)) if te_vals.size else 0.5
    if n_pair >= 4 and float(np.std(te_vals[:n_pair])) > 1e-6 and float(np.std(ne_vals[:n_pair])) > 1e-6:
        te_ne_corr = float(np.corrcoef(te_vals[:n_pair], ne_vals[:n_pair])[0, 1])
        if not math.isfinite(te_ne_corr):
            te_ne_corr = 0.0
    else:
        te_ne_corr = 0.0

    # Electron-only Troyon beta proxy: p_e / (B_T^2) * (a B_T / I_p) ~ <p_e> * a / (I_p * B_T)
    # Using exact SI: p_e[Pa] = 1.602e4 * ne[1e19] * te[keV]; beta_e[%] = 100 * 2*mu0*p_e / B_T^2
    # beta_N_e = beta_e[%] * a * B_T / I_p[MA] = 0.4026 * <ne*te> * a / (I_p[MA] * B_T)
    beta_e_proxy = float(0.4026 * pe_mean * a_phys / max(ip_ma * bt_phys, 0.05))
    beta_p_e_proxy = float(0.4026 * pe_mean * (a_phys ** 2) / max(ip_ma ** 2, 0.02))

    # NOTE (R1 audit fix): Do NOT compute `shafranov_rel` from raw Thomson R because DIII-D is a fixed-R vertical chord
    # (R_span=0.0m -> constant 0.147 machine fingerprint) while MAST is a midplane radial sweep. Neutralized to 0.0.
    shafranov_rel = 0.0

    # Dimensionless multipole coil moments normalized to plasma current I_p and (R0_phys, a_phys).
    # Apply exact R-16 `bz_vac <= 0` hoop-force polarity alignment (`stage3b_encoder.py:153-157`)
    # so PF shaping multipoles have universal sign across DIII-D and MAST.
    pf_polarity = 1.0
    if pf_coils:
        pf_ra = np.asarray([c[0] for c in pf_coils], dtype=np.float64)
        pf_za = np.asarray([c[1] for c in pf_coils], dtype=np.float64)
        pf_ia = np.asarray([c[2] for c in pf_coils], dtype=np.float64)
        bz_vac, _dbz_dr = compute_vacuum_bz_and_grad(r0_phys, pf_ra, pf_za, pf_ia)
        if bz_vac > 0.0:
            pf_polarity = -1.0

    quad_num = 0.0
    hex_num = 0.0
    inboard_pf = 0.0
    outboard_pf = 0.0
    divertor_pull = 0.0
    for cr, cz, c_ka in pf_coils:
        c_aligned = pf_polarity * c_ka
        dr = (cr - r0_phys) / max(a_phys, 0.2)
        dz = cz / max(a_phys, 0.2)
        dist2 = max(dr * dr + dz * dz, 0.25)
        # Positive vertical-stretch quadrupole moment: coils at large |Z| pulling plasma vertically
        quad_num += c_aligned * (dz * dz - 0.5 * dr * dr) / (dist2 ** 1.5)
        # Triangularity / hexapole moment: inboard-vs-outboard shaping at top/bottom
        hex_num += c_aligned * (-dr * (dz * dz - 0.25 * dr * dr)) / (dist2 ** 2.0)
        if cr < r0_phys:
            inboard_pf += c_aligned
        else:
            outboard_pf += c_aligned
        if abs(cz) > 0.7 * a_phys:
            divertor_pull += c_aligned
    pf_quadrupole_norm = float(quad_num / ip_ka)
    pf_hexapole_norm = float(hex_num / ip_ka)
    pf_in_out_asym = float((inboard_pf - outboard_pf) / ip_ka)
    pf_divertor_norm = float(divertor_pull / ip_ka)
    sol_norm = float(sol_sum / max(ip_ka, 50.0))

    # Strictly causal recent temporal trends over [t - dt_prev_s, t] (zero future leakage!).
    # Thomson-derived rates use actual causal Thomson timestamp delta `dt_ts_s` when `ts_prev_s < ts_cur_s`,
    # falling back to `dt_prev_s` only if Thomson timestamps are unavailable.
    dt_ip = max(float(dt_prev_s), 0.02) if dt_prev_s is not None and dt_prev_s > 0.005 else 0.08
    dt_ts = float(dt_ts_s) if (dt_ts_s is not None and math.isfinite(dt_ts_s) and dt_ts_s > 0.005) else dt_ip
    dip_dt_rel = (
        float((ip_ka - prev_ip_ka) / max(ip_ka, 50.0) / dt_ip)
        if prev_ip_ka is not None and math.isfinite(prev_ip_ka)
        else 0.0
    )
    dte_dt_rel = (
        float((te_mean - prev_te_mean) / max(te_mean, 0.05) / dt_ts)
        if prev_te_mean is not None and math.isfinite(prev_te_mean)
        else 0.0
    )
    dne_dt_rel = (
        float((ne_mean - prev_ne_mean) / max(ne_mean, 0.1) / dt_ts)
        if prev_ne_mean is not None and math.isfinite(prev_ne_mean)
        else 0.0
    )
    dpe_dt_rel = (
        float((pe_mean - prev_pe_mean) / max(pe_mean, 0.05) / dt_ts)
        if prev_pe_mean is not None and math.isfinite(prev_pe_mean)
        else 0.0
    )
    dte_peak_dt = (
        float((te_peaking - prev_te_peaking) / dt_ts)
        if prev_te_peaking is not None and math.isfinite(prev_te_peaking)
        else 0.0
    )

    return {
        "r0_phys": round(r0_phys, 5),
        "a_phys": round(a_phys, 5),
        "aspect_ratio_phys": round(r0_phys / max(a_phys, 0.15), 5),
        "q95_phys": round(q95_phys, 5),
        "bt_phys": round(bt_phys, 5),
        "ip_MA": round(ip_ma, 5),
        "te_p90_keV": round(te_p90, 5),
        "te_mean_keV": round(te_mean, 5),
        "ne_mean_1e19": round(ne_mean, 5),
        "pe_mean": round(pe_mean, 5),
        "te_peaking": round(te_peaking, 5),
        "ne_peaking": round(ne_peaking, 5),
        "pe_peaking": round(pe_peaking, 5),
        "edge_pedestal_ratio": round(edge_pedestal_ratio, 5),
        "pe_profile_factor": round(pe_profile_factor, 5),
        "te_p50_over_p90": round(te_p50_over_p90, 5),
        "te_ne_corr": round(te_ne_corr, 5),
        "has_causal_past": 1.0 if (dt_prev_s is not None and prev_pe_mean is not None) else 0.0,
        "beta_e_proxy": round(beta_e_proxy, 5),
        "beta_p_e_proxy": round(beta_p_e_proxy, 5),
        "shafranov_rel": round(shafranov_rel, 5),
        "pf_quadrupole_norm": round(pf_quadrupole_norm, 5),
        "pf_hexapole_norm": round(pf_hexapole_norm, 5),
        "pf_in_out_asym": round(pf_in_out_asym, 5),
        "pf_divertor_norm": round(pf_divertor_norm, 5),
        "sol_norm": round(sol_norm, 5),
        "dip_dt_rel": round(float(np.clip(dip_dt_rel, -20.0, 20.0)), 5),
        "dte_dt_rel": round(float(np.clip(dte_dt_rel, -20.0, 20.0)), 5),
        "dne_dt_rel": round(float(np.clip(dne_dt_rel, -20.0, 20.0)), 5),
        "dpe_dt_rel": round(float(np.clip(dpe_dt_rel, -20.0, 20.0)), 5),
        "dte_peak_dt": round(float(np.clip(dte_peak_dt, -20.0, 20.0)), 5),
        # True `stage3b_encoder.py:181-205` indices: [12]=asinh(shaf_bz), [4]=ln(a_est/r_ref), [11]=ln(beta_p_proxy), [13]=asinh(decay_index_proxy).
        "anchor_bz_ratio": round(float(anchor_vec[12]), 5),
        "anchor_aspect_log": round(float(anchor_vec[4]), 5),
        "anchor_pe_ratio": round(float(anchor_vec[11]), 5),
        "anchor_decay_index": round(float(anchor_vec[13]), 5),
    }


def _append_past_raw_tokens(
    raw_toks: list[list[float]],
    prev_meas: tuple[RawSensorMeasurement, ...],
    prev_ip: float,
    dt_prev_s: float,
) -> None:
    """Append strictly causal past-frame tokens (24-pt Thomson, Ip, dt, PF coils, solenoid; all mod IDs < 12)."""
    raw_toks.append([float(PAST_MODALITY_IDS["prev_plasma_current_ka"]), 0.0, 0.0, round(float(prev_ip), 5), 0.0])
    raw_toks.append([float(PAST_MODALITY_IDS["prev_dt_s"]), 0.0, 0.0, round(float(dt_prev_s), 5), 0.0])
    prev_te_pts = [m for m in prev_meas if m.modality_id == MODALITY_IDS["thomson_te"]]
    prev_ne_pts = [m for m in prev_meas if m.modality_id == MODALITY_IDS["thomson_ne"]]
    for k in _downsample_indices(len(prev_te_pts), max_pts=24):
        pm = prev_te_pts[k]
        raw_toks.append([float(PAST_MODALITY_IDS["prev_thomson_te"]), round(pm.r_m, 4), round(pm.z_m, 4), round(pm.value_si, 5), 0.0])
    for k in _downsample_indices(len(prev_ne_pts), max_pts=24):
        pm = prev_ne_pts[k]
        raw_toks.append([float(PAST_MODALITY_IDS["prev_thomson_ne"]), round(pm.r_m, 4), round(pm.z_m, 4), round(pm.value_si, 5), 0.0])
    for pm in prev_meas:
        if pm.modality_id == MODALITY_IDS["pf_coil"]:
            raw_toks.append([float(PAST_MODALITY_IDS["prev_pf_coil"]), round(pm.r_m, 4), round(pm.z_m, 4), round(pm.value_si, 5), 1.0])
        elif pm.modality_id == MODALITY_IDS["solenoid_coil"]:
            raw_toks.append([float(PAST_MODALITY_IDS["prev_solenoid"]), round(pm.r_m, 4), round(pm.z_m, 4), round(pm.value_si, 5), 1.0])


def _d3d_coil_cols() -> list[str]:
    return [f"magnetics_F{i}{s}" for i in range(1, 10) for s in ("A", "B")] + ["magnetics_ECOILA"]


def _extract_d3d_frame_meas(
    row: Any,
    e_idx: int,
    efit_t: np.ndarray,
    ip_signed_ka: np.ndarray,
    mag_ts: np.ndarray,
    mag_ord: np.ndarray,
    bcoil: np.ndarray,
    ts_t: np.ndarray,
    coil_cols: list[str],
    coil_geom: dict[str, tuple[float, float]],
) -> tuple[tuple[RawSensorMeasurement, ...], float, float, float, float, float, float] | None:
    """Extract raw zero-EFIT measurements at one DIII-D frame + (ip_ka, te_mean, ne_mean, pe_mean, te_peak, ts_s)."""
    t_ms = float(efit_t[e_idx])
    ip_val_signed = float(ip_signed_ka[e_idx])
    ip_ka = abs(ip_val_signed)
    ip_sign = 1.0 if ip_val_signed >= 0.0 else -1.0
    if not (math.isfinite(ip_ka) and ip_ka >= 250.0):
        return None
    mag_idx = _select_causal_index(mag_ts, t_ms, max_lag=50.0)
    if mag_idx is None:
        return None
    bcoil_ka = float(abs(bcoil[mag_ord[mag_idx]]))
    if not (math.isfinite(bcoil_ka) and bcoil_ka >= 10.0):
        return None
    tf_ma_turns = D3D_TF_TURNS * bcoil_ka / 1000.0

    ts_idx = _select_causal_index(ts_t, t_ms, max_lag=35.0)
    if ts_idx is None:
        return None
    te_prof = np.asarray(row["thomson_core_Te"][ts_idx], dtype=np.float64)
    ne_prof = np.asarray(row["thomson_core_ne"][ts_idx], dtype=np.float64)
    core_r = np.asarray(row["thomson_core_R"], dtype=np.float64)
    chord_z = np.asarray(row["thomson_chord_Z"], dtype=np.float64)
    n_pts = min(len(te_prof), len(ne_prof), len(core_r))
    valid_pts: list[tuple[float, float, float, float]] = []
    for k in range(n_pts):
        r_k = float(core_r[k])
        z_k = float(chord_z[k]) if k < len(chord_z) else 0.0
        te_ev = float(te_prof[k])
        ne_m3 = float(ne_prof[k])
        if (
            math.isfinite(r_k)
            and math.isfinite(z_k)
            and math.isfinite(te_ev)
            and 20.0 <= te_ev <= 25000.0
            and math.isfinite(ne_m3)
            and 1e18 <= ne_m3 <= 5e20
        ):
            valid_pts.append((r_k, z_k, te_ev / 1e3, ne_m3 / 1e19))
    if len(valid_pts) < 6:
        return None

    meas: list[RawSensorMeasurement] = [
        RawSensorMeasurement(MODALITY_IDS["plasma_current_ka"], 0.0, 0.0, ip_ka, signed=False),
        RawSensorMeasurement(MODALITY_IDS["tf_coil_ma_turns"], 0.0, 0.0, tf_ma_turns, signed=False),
    ]
    for c_col in coil_cols:
        c_arr = np.asarray(row[c_col], dtype=np.float64)
        c_val = float(c_arr[mag_ord[mag_idx]])
        if not math.isfinite(c_val):
            continue
        cr, cz = coil_geom.get(c_col, (0.0, 0.0))
        if cr <= 0.0:
            continue
        if c_col == "magnetics_ECOILA":
            meas.append(
                RawSensorMeasurement(
                    MODALITY_IDS["solenoid_coil"], cr, cz, ip_sign * c_val * D3D_SOLENOID_CORE_TURNS, signed=True
                )
            )
        else:
            meas.append(RawSensorMeasurement(MODALITY_IDS["pf_coil"], cr, cz, ip_sign * c_val, signed=True))

    ds_pts = [valid_pts[k] for k in _downsample_indices(len(valid_pts), max_pts=24)]
    for r_k, z_k, te_kev, ne_19 in ds_pts:
        meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_te"], r_k, z_k, te_kev, signed=False))
        meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_ne"], r_k, z_k, ne_19, signed=False))

    # Compute summary stats on the IDENTICAL downsampled chord subset so current & past averages match (R6)!
    te_arr = np.asarray([p[2] for p in ds_pts], dtype=np.float64)
    ne_arr = np.asarray([p[3] for p in ds_pts], dtype=np.float64)
    te_mean = float(np.mean(te_arr))
    ne_mean = float(np.mean(ne_arr))
    pe_mean = float(np.mean(te_arr * ne_arr))
    te_peak = float(np.percentile(te_arr, 90) / max(te_mean, 0.05))
    ts_s = float(ts_t[ts_idx]) / 1000.0
    return tuple(meas), ip_ka, te_mean, ne_mean, pe_mean, te_peak, ts_s


def extract_stage4_d3d_states(
    allowed_files: list[str],
    d3d_dir: Path = D3D_LOCAL_DIR,
    frames_per_shot: int = 3,
) -> list[Stage4StateRecord]:
    """Extract multi-frame real experimental states strictly from pre-verified DIII-D allowlist files."""
    verify_shots_against_sealed_registries(d3d_shots=set(allowed_files), mast_shots=set())
    coil_cols = _d3d_coil_cols()
    raw_input_cols = coil_cols + [
        "magnetics_bcoil",
        "magnetics_plasma_current",
        "magnetics_plasma_current_times",
        "magnetics_time",
        "thomson_core_times",
        "thomson_core_Te",
        "thomson_core_ne",
        "thomson_core_R",
        "thomson_chord_Z",
        "coil_input_column",
        "coil_R",
        "coil_Z",
    ]
    assert_zero_efit_columns(raw_input_cols)
    label_cols = [
        "efit_times",
        "efit_beta_n",
        "efit_li",
        "efit_q95",
        "efit_lcfs_r",
        "efit_lcfs_z",
        "efit_lcfs_n",
    ]

    states: list[Stage4StateRecord] = []
    for fname in allowed_files:
        fpath = d3d_dir / fname
        if not fpath.exists():
            continue
        row = pq.read_table(fpath, columns=raw_input_cols + label_cols).to_pandas().iloc[0]
        efit_t = np.asarray(row["efit_times"], dtype=np.float64)
        mag_t = np.asarray(row["magnetics_time"], dtype=np.float64)
        bcoil = np.asarray(row["magnetics_bcoil"], dtype=np.float64)
        ts_t = np.asarray(row["thomson_core_times"], dtype=np.float64)
        bn_arr = np.asarray(row["efit_beta_n"], dtype=np.float64)
        li_arr = np.asarray(row["efit_li"], dtype=np.float64)
        q95_arr = np.abs(np.asarray(row["efit_q95"], dtype=np.float64))
        if len(efit_t) < 8 or len(mag_t) < 2 or len(ts_t) < 3:
            continue
        try:
            ip_signed_ka = recover_d3d_ip_ka_on_frames(
                row["magnetics_plasma_current"],
                row["magnetics_plasma_current_times"],
                mag_t,
                efit_t,
                causal=True,
            )
        except ValueError:
            continue

        mag_ord = np.argsort(mag_t)
        mag_ts = mag_t[mag_ord]
        coil_geom = {
            str(cn): (float(cr), float(cz))
            for cn, cr, cz in zip(row["coil_input_column"], row["coil_R"], row["coil_Z"])
        }

        # Pick up to `frames_per_shot` well-spaced valid interior frames (with causal past AND ~85ms future!)
        lo_i = max(2, len(efit_t) // 6)
        hi_i = min(len(efit_t) - 3, (5 * len(efit_t)) // 6)
        if hi_i <= lo_i:
            continue
        cand_idxs = sorted({int(round(x)) for x in np.linspace(lo_i, hi_i, num=frames_per_shot)})
        for e_idx in cand_idxs:
            cur = _extract_d3d_frame_meas(
                row, e_idx, efit_t, ip_signed_ka, mag_ts, mag_ord, bcoil, ts_t, coil_cols, coil_geom
            )
            if cur is None:
                continue
            meas, ip_ka, te_m, ne_m, pe_m, te_pk, ts_cur_s = cur

            # Strictly causal past frame (~50-120 ms earlier)
            t_ms = float(efit_t[e_idx])
            past_cands = np.where((efit_t <= t_ms - 35.0) & (efit_t >= t_ms - 130.0))[0]
            prev_te = prev_ne = prev_pe = prev_ip = prev_pk = dt_prev_s = dt_ts_s = None
            prev_meas: tuple[RawSensorMeasurement, ...] | None = None
            if past_cands.size > 0:
                p_idx = int(past_cands[np.argmin(np.abs(efit_t[past_cands] - (t_ms - 75.0)))])
                prev = _extract_d3d_frame_meas(
                    row, p_idx, efit_t, ip_signed_ka, mag_ts, mag_ord, bcoil, ts_t, coil_cols, coil_geom
                )
                if prev is not None:
                    prev_meas, prev_ip, prev_te, prev_ne, prev_pe, prev_pk, ts_prev_s = prev
                    dt_prev_s = (t_ms - float(efit_t[p_idx])) / 1000.0
                    if math.isfinite(ts_prev_s) and math.isfinite(ts_cur_s) and ts_prev_s < ts_cur_s:
                        dt_ts_s = ts_cur_s - ts_prev_s

            # Offline future experimental label (~60-120 ms later, matched across D3D & MAST; NEVER fed as input!)
            fut_cands = np.where((efit_t >= t_ms + 60.0) & (efit_t <= t_ms + 120.0))[0]
            fut_dbn: float | None = None
            fut_dbn_rate: float | None = None
            bn_now = float(bn_arr[e_idx])
            if fut_cands.size > 0 and math.isfinite(bn_now):
                f_idx = int(fut_cands[np.argmin(np.abs(efit_t[fut_cands] - (t_ms + 85.0)))])
                bn_fut = float(bn_arr[f_idx])
                dt_fut_s = (float(efit_t[f_idx]) - t_ms) / 1000.0
                if math.isfinite(bn_fut) and 0.05 <= bn_fut <= 6.0 and dt_fut_s > 0.04:
                    fut_dbn = bn_fut - bn_now
                    fut_dbn_rate = fut_dbn / dt_fut_s

            li_now = float(li_arr[e_idx])
            q95_now = float(q95_arr[e_idx])
            lcfs_n = int(np.asarray(row["efit_lcfs_n"])[e_idx])
            lcfs_r = np.asarray(row["efit_lcfs_r"][e_idx], dtype=np.float64)[:lcfs_n]
            lcfs_z = np.asarray(row["efit_lcfs_z"][e_idx], dtype=np.float64)[:lcfs_n]
            shape = _compute_lcfs_shape(lcfs_r, lcfs_z)
            if shape is None:
                continue
            r0_geo, a_m, kappa, delta = shape
            if not (
                math.isfinite(bn_now)
                and 0.10 <= bn_now <= 5.5
                and math.isfinite(li_now)
                and 0.35 <= li_now <= 2.5
                and math.isfinite(q95_now)
                and 1.5 <= q95_now <= 15.0
            ):
                continue

            in_phys = _compute_input_physics_features(
                meas, prev_te, prev_ne, prev_pe, prev_ip, prev_pk, dt_prev_s, dt_ts_s=dt_ts_s
            )
            raw_toks = [
                [float(m.modality_id), round(m.r_m, 4), round(m.z_m, 4), round(m.value_si, 5), 1.0 if m.signed else 0.0]
                for m in meas
            ]
            # Append strictly causal past-frame tokens so pure raw-token encoders observe temporal evolution (R6, P1-2).
            if prev_meas is not None and dt_prev_s is not None and prev_ip is not None:
                _append_past_raw_tokens(raw_toks, prev_meas, prev_ip, dt_prev_s)
            states.append(
                Stage4StateRecord(
                    state_id=f"d3d:{fname}:i{e_idx}",
                    machine="DIII-D",
                    shot_id=fname,
                    time_s=round(t_ms / 1000.0, 4),
                    raw_tokens=raw_toks,
                    input_physics=in_phys,
                    targets={
                        "beta_n": round(bn_now, 5),
                        "li": round(li_now, 5),
                        "q95": round(q95_now, 5),
                        "r0_m": round(r0_geo, 5),
                        "a_m": round(a_m, 5),
                        "kappa": round(kappa, 5),
                        "delta": round(delta, 5),
                        "future_dbeta_n": round(fut_dbn, 5) if fut_dbn is not None else None,
                        "future_dbeta_n_rate": round(fut_dbn_rate, 5) if fut_dbn_rate is not None else None,
                    },
                )
            )
    return states


def extract_stage4_mast_states(
    mast_parquet: Path = MAST_DEV_TABLE,
    mast_raw_cache: Path = DEFAULT_MAST_RAW_CACHE,
    exclude_eval_defg_shots: bool = True,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    frames_per_shot: int = 3,
) -> list[Stage4StateRecord]:
    """Extract zero-EFIT multi-frame real states strictly from dev-allowlisted MAST shots + raw Thomson npz."""
    _, allowed_mast = load_dev_allowlists()
    _, eval_mast = load_eval_defg_real_dev_shots(dataset_dir, strict=True) if exclude_eval_defg_shots else (set(), set())
    candidate_shots = sorted(allowed_mast - eval_mast)
    verify_shots_against_sealed_registries(d3d_shots=set(), mast_shots=set(candidate_shots))

    allowed_str = [str(s) for s in candidate_shots]
    coil_cols = sorted(MAST_COIL_CENTROIDS.keys())
    raw_input_cols = ["shot", "t", "ip", "tf"] + coil_cols
    assert_zero_efit_columns(raw_input_cols)
    label_cols = ["R0", "a", "q95", "betan", "kappa", "delta_b"]

    df = pq.read_table(
        mast_parquet,
        filters=[("shot", "in", allowed_str)],
        columns=raw_input_cols + label_cols,
    ).to_pandas()

    states: list[Stage4StateRecord] = []
    for shot_str, grp in df.groupby("shot", sort=True):
        ts_path = mast_raw_cache / str(shot_str) / "thomson_scattering.npz"
        if not ts_path.exists():
            continue
        grp = grp.sort_values("t").reset_index(drop=True)
        if len(grp) < 4:
            continue
        with np.load(ts_path, allow_pickle=False) as z:
            ts_time = np.asarray(z["time"], dtype=np.float64)
            ts_r = np.asarray(z["major_radius"], dtype=np.float64)
            ts_te = np.asarray(z["t_e"], dtype=np.float64)
            ts_ne = np.asarray(z["n_e"], dtype=np.float64)
        if ts_time.size == 0 or ts_r.size < 6:
            continue

        def _mast_frame(ridx: int) -> tuple[tuple[RawSensorMeasurement, ...], float, float, float, float, float, float] | None:
            row = grp.iloc[ridx]
            t_s = float(row["t"])
            ip_val_signed = float(row["ip"])
            ip_ka = abs(ip_val_signed)
            ip_sign = 1.0 if ip_val_signed >= 0.0 else -1.0
            tf_ka = float(abs(row["tf"]))
            if not (math.isfinite(ip_ka) and ip_ka >= 200.0 and math.isfinite(tf_ka) and tf_ka >= 20.0):
                return None
            tf_ma_turns = MAST_TF_TURNS * tf_ka / 1000.0
            ts_idx = _select_causal_index(ts_time, t_s, max_lag=0.035)
            if ts_idx is None:
                return None
            te_col = ts_te[:, ts_idx] if ts_te.shape[0] == ts_r.size else ts_te[ts_idx, :]
            ne_col = ts_ne[:, ts_idx] if ts_ne.shape[0] == ts_r.size else ts_ne[ts_idx, :]
            valid_pts: list[tuple[float, float, float, float]] = []
            for k in range(ts_r.size):
                r_k = float(ts_r[k])
                te_ev = float(te_col[k])
                ne_m3 = float(ne_col[k])
                if (
                    math.isfinite(r_k)
                    and 0.2 <= r_k <= 2.0
                    and math.isfinite(te_ev)
                    and 20.0 <= te_ev <= 25000.0
                    and math.isfinite(ne_m3)
                    and 1e18 <= ne_m3 <= 5e20
                ):
                    valid_pts.append((r_k, 0.0, te_ev / 1e3, ne_m3 / 1e19))
            if len(valid_pts) < 6:
                return None
            meas: list[RawSensorMeasurement] = [
                RawSensorMeasurement(MODALITY_IDS["plasma_current_ka"], 0.0, 0.0, ip_ka, signed=False),
                RawSensorMeasurement(MODALITY_IDS["tf_coil_ma_turns"], 0.0, 0.0, tf_ma_turns, signed=False),
            ]
            for c_col in coil_cols:
                c_val = float(row[c_col])
                if not math.isfinite(c_val):
                    continue
                cr, cz = MAST_COIL_CENTROIDS[c_col]
                if "sol" in c_col:
                    meas.append(
                        RawSensorMeasurement(
                            MODALITY_IDS["solenoid_coil"], cr, cz, ip_sign * c_val * MAST_SOLENOID_KA_TURNS_PER_KA, signed=True
                        )
                    )
                else:
                    meas.append(RawSensorMeasurement(MODALITY_IDS["pf_coil"], cr, cz, ip_sign * c_val, signed=True))
            ds_pts = [valid_pts[k] for k in _downsample_indices(len(valid_pts), max_pts=24)]
            for r_k, z_k, te_kev, ne_19 in ds_pts:
                meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_te"], r_k, z_k, te_kev, signed=False))
                meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_ne"], r_k, z_k, ne_19, signed=False))
            # Compute summary stats on the IDENTICAL downsampled chord subset (R6)!
            te_arr = np.asarray([p[2] for p in ds_pts], dtype=np.float64)
            ne_arr = np.asarray([p[3] for p in ds_pts], dtype=np.float64)
            return (
                tuple(meas),
                ip_ka,
                float(np.mean(te_arr)),
                float(np.mean(ne_arr)),
                float(np.mean(te_arr * ne_arr)),
                float(np.percentile(te_arr, 90) / max(float(np.mean(te_arr)), 0.05)),
                float(ts_time[ts_idx]),
            )

        t_arr = grp["t"].to_numpy(dtype=np.float64)
        lo_i = max(1, len(grp) // 5)
        hi_i = min(len(grp) - 2, (4 * len(grp)) // 5)
        if hi_i < lo_i:
            lo_i, hi_i = 0, len(grp) - 1
        cand_idxs = sorted({int(round(x)) for x in np.linspace(lo_i, hi_i, num=min(frames_per_shot, len(grp)))})
        for ridx in cand_idxs:
            cur = _mast_frame(ridx)
            if cur is None:
                continue
            meas, ip_ka, te_m, ne_m, pe_m, te_pk, ts_cur_s = cur
            row = grp.iloc[ridx]
            t_s = float(row["t"])

            # Causal past frame (~30-120ms earlier on MAST's shorter pulses)
            past_cands = np.where((t_arr <= t_s - 0.025) & (t_arr >= t_s - 0.125))[0]
            prev_te = prev_ne = prev_pe = prev_ip = prev_pk = dt_prev_s = dt_ts_s = None
            prev_meas: tuple[RawSensorMeasurement, ...] | None = None
            if past_cands.size > 0:
                p_idx = int(past_cands[np.argmin(np.abs(t_arr[past_cands] - (t_s - 0.060)))])
                prev = _mast_frame(p_idx)
                if prev is not None:
                    prev_meas, prev_ip, prev_te, prev_ne, prev_pe, prev_pk, ts_prev_s = prev
                    dt_prev_s = t_s - float(t_arr[p_idx])
                    if math.isfinite(ts_prev_s) and math.isfinite(ts_cur_s) and ts_prev_s < ts_cur_s:
                        dt_ts_s = ts_cur_s - ts_prev_s

            # Future experimental evolution (~50-120ms later on MAST, normalized to rate d(beta_N)/dt!)
            fut_cands = np.where((t_arr >= t_s + 0.050) & (t_arr <= t_s + 0.120))[0]
            fut_dbn: float | None = None
            fut_dbn_rate: float | None = None
            bn_now = float(row["betan"]) if math.isfinite(float(row["betan"])) else float("nan")
            if fut_cands.size > 0 and math.isfinite(bn_now):
                f_idx = int(fut_cands[np.argmin(np.abs(t_arr[fut_cands] - (t_s + 0.085)))])
                bn_fut = float(grp.iloc[f_idx]["betan"])
                dt_fut_s = float(t_arr[f_idx]) - t_s
                if math.isfinite(bn_fut) and 0.05 <= bn_fut <= 8.0 and dt_fut_s > 0.04:
                    fut_dbn = bn_fut - bn_now
                    fut_dbn_rate = fut_dbn / dt_fut_s

            r0_geo = float(row["R0"])
            a_m = float(row["a"])
            q95 = float(abs(row["q95"]))
            kappa = float(row["kappa"])
            delta = float(row["delta_b"])
            if not (
                0.3 < r0_geo < 2.0
                and 0.2 < a_m < 1.0
                and 1.2 <= q95 <= 15.0
                and math.isfinite(bn_now)
                and 0.10 <= bn_now <= 8.0
                and math.isfinite(kappa)
                and 1.0 <= kappa <= 3.0
                and math.isfinite(delta)
                and -0.4 <= delta <= 1.1
            ):
                continue

            in_phys = _compute_input_physics_features(
                meas, prev_te, prev_ne, prev_pe, prev_ip, prev_pk, dt_prev_s, dt_ts_s=dt_ts_s
            )
            raw_toks = [
                [float(m.modality_id), round(m.r_m, 4), round(m.z_m, 4), round(m.value_si, 5), 1.0 if m.signed else 0.0]
                for m in meas
            ]
            if prev_meas is not None and dt_prev_s is not None and prev_ip is not None:
                _append_past_raw_tokens(raw_toks, prev_meas, prev_ip, dt_prev_s)
            states.append(
                Stage4StateRecord(
                    state_id=f"mast:{shot_str}:i{ridx}",
                    machine="MAST",
                    shot_id=str(shot_str),
                    time_s=round(t_s, 4),
                    raw_tokens=raw_toks,
                    input_physics=in_phys,
                    targets={
                        "beta_n": round(bn_now, 5),
                        "li": None,
                        "q95": round(q95, 5),
                        "r0_m": round(r0_geo, 5),
                        "a_m": round(a_m, 5),
                        "kappa": round(kappa, 5),
                        "delta": round(delta, 5),
                        "future_dbeta_n": round(fut_dbn, 5) if fut_dbn is not None else None,
                        "future_dbeta_n_rate": round(fut_dbn_rate, 5) if fut_dbn_rate is not None else None,
                    },
                )
            )
    return states


def format_7scalar_text_summary(state_x: Stage4StateRecord, state_y: Stage4StateRecord) -> str:
    """Format ONLY the 7 classical summary ratios (for Arm D text-only ablation; zero profiles/coils!)."""
    px, py = state_x.input_physics, state_y.input_physics
    lines = [
        "7-scalar estimated plasma summary ratios (State Y / State X):",
        f"n_e(Y)/n_e(X) = {py['ne_mean_1e19'] / max(px['ne_mean_1e19'], 0.05):.2f}x",
        f"T_e(Y)/T_e(X) = {py['te_p90_keV'] / max(px['te_p90_keV'], 0.05):.2f}x",
        f"B_T(Y)/B_T(X) = {py['bt_phys'] / max(px['bt_phys'], 0.05):.2f}x",
        f"I_p(Y)/I_p(X) = {py['ip_MA'] / max(px['ip_MA'], 0.05):.2f}x",
        f"a(Y)/a(X) = {py['a_phys'] / max(px['a_phys'], 0.05):.2f}x",
        f"R_0(Y)/R_0(X) = {py['r0_phys'] / max(px['r0_phys'], 0.05):.2f}x",
        f"q_95(Y)/q_95(X) = {py['q95_phys'] / max(px['q95_phys'], 0.05):.2f}x",
    ]
    return "\n".join(lines)


def format_full_raw_diagnostic_text(state_x: Stage4StateRecord, state_y: Stage4StateRecord) -> str:
    """Format zero-EFIT dimensionless physics-anchor, profile-shape, coil-multipole & causal-trend table."""
    px, py = state_x.input_physics, state_y.input_physics
    keys = [
        ("I_p [MA]", "ip_MA"),
        ("B_T_phys [T]", "bt_phys"),
        ("R_0_phys [m]", "r0_phys"),
        ("a_phys [m]", "a_phys"),
        ("R_0/a (aspect)", "aspect_ratio_phys"),
        ("q_95_phys", "q95_phys"),
        ("<n_e> [1e19 m^-3]", "ne_mean_1e19"),
        ("T_e,p90 [keV]", "te_p90_keV"),
        ("T_e peaking (p90/mean)", "te_peaking"),
        ("n_e peaking (p90/mean)", "ne_peaking"),
        ("p_e peaking (p90/mean)", "pe_peaking"),
        ("edge/core T_e pedestal", "edge_pedestal_ratio"),
        ("<n_e*T_e> profile mean", "pe_mean"),
        ("profile factor <neTe>/(<ne>Te90)", "pe_profile_factor"),
        ("Te-ne chord correlation", "te_ne_corr"),
        ("beta_e_proxy (e-only)", "beta_e_proxy"),
        ("beta_p_e_proxy", "beta_p_e_proxy"),
        ("PF quadrupole / I_p", "pf_quadrupole_norm"),
        ("PF hexapole / I_p", "pf_hexapole_norm"),
        ("PF inboard-outboard / I_p", "pf_in_out_asym"),
        ("PF divertor pull / I_p", "pf_divertor_norm"),
        ("Solenoid kA-t / I_p", "sol_norm"),
        ("causal dI_p/dt [rel/s]", "dip_dt_rel"),
        ("causal dT_e/dt [rel/s]", "dte_dt_rel"),
        ("causal dn_e/dt [rel/s]", "dne_dt_rel"),
        ("causal dp_e/dt [rel/s]", "dpe_dt_rel"),
        ("causal d(T_e_peak)/dt [1/s]", "dte_peak_dt"),
    ]
    lines = ["Raw zero-EFIT diagnostic invariants (State X vs State Y; no machine IDs):"]
    for label, k in keys:
        lines.append(f"- {label}: X={px[k]:.3f} | Y={py[k]:.3f}")
    return "\n".join(lines)


def render_stage4_pair_plot(
    state_x: Stage4StateRecord,
    state_y: Stage4StateRecord,
    out_path: Path,
) -> None:
    """Render clean 3-panel raw-diagnostic comparison plot (T_e(rho), n_e(rho), PF coils & trends) for B1."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=100)

    def _extract_prof(st: Stage4StateRecord, mod: int) -> tuple[np.ndarray, np.ndarray, str]:
        r0 = max(st.input_physics["r0_phys"], 0.2)
        a = max(st.input_physics["a_phys"], 0.15)
        raw = [t for t in st.raw_tokens if int(t[0]) == mod]
        if not raw:
            return np.array([0.0]), np.array([0.0]), "(R-R0)/a"
        r_span = max(t[1] for t in raw) - min(t[1] for t in raw)
        z_span = max(t[2] for t in raw) - min(t[2] for t in raw)
        # Auto-detect vertical chord (DIII-D: R_span~0, Z_span~0.7m) vs horizontal midplane chord (MAST: R_span~0.95m)
        if r_span >= z_span and r_span > 0.15:
            pts = [((t[1] - r0) / a, t[3]) for t in raw]
            axis_lbl = "(R-R0)/a"
        else:
            pts = [(t[2] / a, t[3]) for t in raw]
            axis_lbl = "Z/a"
        pts.sort(key=lambda p: p[0])
        return np.asarray([p[0] for p in pts]), np.asarray([p[1] for p in pts]), axis_lbl

    rx_te, vx_te, ax_x = _extract_prof(state_x, MODALITY_IDS["thomson_te"])
    ry_te, vy_te, ax_y = _extract_prof(state_y, MODALITY_IDS["thomson_te"])
    x_lbl = ax_x if ax_x == ax_y else "chord coord (s/a)"
    axes[0].plot(rx_te, vx_te, "o-", color="#1f77b4", label=f"X ({ax_x})", markersize=3)
    axes[0].plot(ry_te, vy_te, "s--", color="#d62728", label=f"Y ({ax_y})", markersize=3)
    axes[0].set_title(f"T_e({x_lbl}) [keV]", fontsize=9)
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)

    rx_ne, vx_ne, _ = _extract_prof(state_x, MODALITY_IDS["thomson_ne"])
    ry_ne, vy_ne, _ = _extract_prof(state_y, MODALITY_IDS["thomson_ne"])
    axes[1].plot(rx_ne, vx_ne, "o-", color="#1f77b4", label="X", markersize=3)
    axes[1].plot(ry_ne, vy_ne, "s--", color="#d62728", label="Y", markersize=3)
    axes[1].set_title(f"n_e({x_lbl}) [1e19]", fontsize=9)
    axes[1].grid(alpha=0.3)

    bar_keys = ["beta_e_proxy", "pe_profile_factor", "te_peaking", "edge_pedestal_ratio", "dpe_dt_rel", "dip_dt_rel"]
    bar_lbls = ["be", "f_prof", "Tpk", "ped", "dpe", "dIp"]
    x_pos = np.arange(len(bar_keys))
    vals_x = [float(np.clip(state_x.input_physics[k], -4.0, 4.0)) for k in bar_keys]
    vals_y = [float(np.clip(state_y.input_physics[k], -4.0, 4.0)) for k in bar_keys]
    axes[2].bar(x_pos - 0.18, vals_x, width=0.35, color="#1f77b4", label="X")
    axes[2].bar(x_pos + 0.18, vals_y, width=0.35, color="#d62728", label="Y")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(bar_lbls, fontsize=7)
    axes[2].set_title("Shaping & Causal Trends", fontsize=9)
    axes[2].grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def _worked_physics_trace(task_id: str, sx: Stage4StateRecord, sy: Stage4StateRecord, ans: str) -> str:
    """Generate physics-grounded worked-solution trace on DIII-D TRAIN pairs ONLY (never leaks test labels)."""
    px, py = sx.input_physics, sy.input_physics
    tx, ty = sx.targets, sy.targets
    hi_lbl = "State X" if ans == "X" else "State Y"
    if task_id == "T1_beta_n":
        return (
            f"Compare normalized Troyon beta (beta_N = beta_T / (I_p / (a B_T))).\n"
            f"Electron-only proxy gives beta_e(X)={px['beta_e_proxy']:.2f} vs beta_e(Y)={py['beta_e_proxy']:.2f}, "
            f"with T_e peaking {px['te_peaking']:.2f} vs {py['te_peaking']:.2f}, edge pedestal ratio "
            f"{px['edge_pedestal_ratio']:.2f} vs {py['edge_pedestal_ratio']:.2f}, and profile factor "
            f"{px.get('pe_profile_factor', 0.5):.2f} vs {py.get('pe_profile_factor', 0.5):.2f}.\n"
            f"Integrating total thermal + fast-ion pressure and equilibrium shaping volume, "
            f"beta_N(X)={tx['beta_n']:.2f} vs beta_N(Y)={ty['beta_n']:.2f}, so {hi_lbl} is higher.\n"
            f"ANSWER: {ans}"
        )
    if task_id == "T2_li":
        return (
            f"Compare internal inductance l_i (current-profile peakedness).\n"
            f"By Spitzer resistivity j ~ T_e^(3/2), T_e peaking is {px['te_peaking']:.2f} (X) vs {py['te_peaking']:.2f} (Y), "
            f"current ramp dI_p/dt is {px['dip_dt_rel']:.2f} vs {py['dip_dt_rel']:.2f} (negative ramp peaks j; positive broadens), "
            f"and profile factor + shaping moment are {px.get('pe_profile_factor', 0.5):.2f}/{px['pf_quadrupole_norm']:.2f} vs "
            f"{py.get('pe_profile_factor', 0.5):.2f}/{py['pf_quadrupole_norm']:.2f}.\n"
            f"Combining ohmic profile peaking and inductive ramp history yields l_i(X)={tx['li']:.2f} vs l_i(Y)={ty['li']:.2f}, "
            f"so {hi_lbl} has higher internal inductance.\n"
            f"ANSWER: {ans}"
        )
    if task_id == "T3_future_dbeta_n":
        return (
            f"Forecast 100 ms normalized beta evolution (Delta beta_N) from causal diagnostics.\n"
            f"Recent pressure trend dp_e/dt is {px['dpe_dt_rel']:.2f}/s (X) vs {py['dpe_dt_rel']:.2f}/s (Y), "
            f"dI_p/dt is {px['dip_dt_rel']:.2f}/s vs {py['dip_dt_rel']:.2f}/s, pedestal ratio is "
            f"{px['edge_pedestal_ratio']:.2f} vs {py['edge_pedestal_ratio']:.2f}, and current beta_e is "
            f"{px['beta_e_proxy']:.2f} vs {py['beta_e_proxy']:.2f}.\n"
            f"Over the next ~100 ms, Delta beta_N is {tx['future_dbeta_n']:+.2f} (X) vs {ty['future_dbeta_n']:+.2f} (Y), "
            f"so {hi_lbl} evolves more positively.\n"
            f"ANSWER: {ans}"
        )
    raise ValueError(f"Worked traces are strictly restricted to training tasks, got {task_id!r}")


def _build_pairs_for_task(
    states: list[Stage4StateRecord],
    task_id: str,
    n_pairs: int,
    rng: np.random.Generator,
    split_name: str,
    hard_opposing_fraction: float,
    render_img_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample shot-diverse pairs for `task_id` with explicit opposing-proxy anti-shortcut control."""
    meta = STAGE4_TASK_META[task_id]
    tkey = meta["target_key"]
    pkey = meta["proxy_key"]
    valid = [s for s in states if s.targets.get(tkey) is not None and math.isfinite(float(s.targets[tkey]))]
    if len(valid) < 4:
        return [], {"n_pairs": 0, "proxy_acc_on_pairs": None}

    tvals = np.asarray([float(s.targets[tkey]) for s in valid], dtype=np.float64)
    pvals = np.asarray([float(s.input_physics[pkey]) for s in valid], dtype=np.float64)
    t_std = max(float(np.std(tvals)), 1e-4)
    # Require a physically meaningful difference (>= 0.45 std, or >= 0.12 for future Delta beta_N)
    min_gap = 0.12 if task_id == "T3_future_dbeta_n" else max(0.35 * t_std, 0.08)

    opposing_cands: list[tuple[int, int, float]] = []
    regular_cands: list[tuple[int, int, float]] = []
    n_v = len(valid)
    for i in range(n_v):
        for j in range(i + 1, n_v):
            if valid[i].shot_id == valid[j].shot_id:
                continue
            dt = float(tvals[j] - tvals[i])
            if abs(dt) < min_gap:
                continue
            if task_id == "T3_future_dbeta_n":
                # Require genuine opposite-sign evolution (one rising, one dropping) when possible!
                if not ((tvals[i] > 0.05 and tvals[j] < -0.05) or (tvals[j] > 0.05 and tvals[i] < -0.05)):
                    continue
            dp = float(pvals[j] - pvals[i])
            if dt * dp < 0.0:
                opposing_cands.append((i, j, abs(dt)))
            else:
                regular_cands.append((i, j, abs(dt)))

    rng.shuffle(opposing_cands)
    rng.shuffle(regular_cands)

    # Select shot-diverse pairs hitting `hard_opposing_fraction` so naive proxy fails (~35-55% pair acc!)
    n_opp_target = int(round(n_pairs * hard_opposing_fraction))
    used_shots: dict[str, int] = {}
    chosen: list[tuple[int, int, bool]] = []
    seen_pairs: set[tuple[int, int]] = set()

    def _pick(pool: list[tuple[int, int, float]], limit: int, is_opp: bool, max_reuse: int) -> None:
        for i, j, _gap in pool:
            if len([c for c in chosen if c[2] == is_opp]) >= limit:
                break
            if (i, j) in seen_pairs:
                continue
            si, sj = valid[i].shot_id, valid[j].shot_id
            if used_shots.get(si, 0) >= max_reuse or used_shots.get(sj, 0) >= max_reuse:
                continue
            seen_pairs.add((i, j))
            used_shots[si] = used_shots.get(si, 0) + 1
            used_shots[sj] = used_shots.get(sj, 0) + 1
            chosen.append((i, j, is_opp))

    for reuse in (1, 2, 4, 8, 20):
        _pick(opposing_cands, n_opp_target, True, reuse)
        _pick(regular_cands, n_pairs - n_opp_target, False, reuse)
        if len(chosen) >= n_pairs:
            break
    # Top up from remaining pool if strict opposing pool was smaller than target
    for reuse in (2, 4, 8, 20):
        if len(chosen) < n_pairs:
            _pick(opposing_cands, n_pairs, True, reuse)
        if len(chosen) < n_pairs:
            _pick(regular_cands, n_pairs, False, reuse)

    chosen = chosen[:n_pairs]
    rng.shuffle(chosen)

    records: list[dict[str, Any]] = []
    proxy_pair_hits = 0
    for pidx, (i, j, is_opp) in enumerate(chosen):
        sx, sy = valid[i], valid[j]
        pair_id = f"{split_name}_{task_id}_p{pidx:04d}"
        if not is_opp:
            proxy_pair_hits += 1

        # Create BOTH directions (A: (sx, sy), B: (sy, sx)) so pair accuracy requires exact X<->Y consistency!
        for branch, (a_st, b_st) in (("A", (sx, sy)), ("B", (sy, sx))):
            va = float(a_st.targets[tkey])
            vb = float(b_st.targets[tkey])
            ans = "X" if va > vb else "Y"
            member_id = f"{pair_id}_{branch}"
            img_rel: str | None = None
            if render_img_dir is not None:
                img_file = render_img_dir / f"{member_id}.png"
                render_stage4_pair_plot(a_st, b_st, img_file)
                img_rel = f"images/{member_id}.png"
            rec: dict[str, Any] = {
                "member_id": member_id,
                "pair_id": pair_id,
                "branch": branch,
                "split": split_name,
                "task_id": task_id,
                "target_key": tkey,
                "proxy_key": pkey,
                "is_proxy_opposing": bool(is_opp),
                "question": meta["question"],
                "answer": ans,
                "target_x": va,
                "target_y": vb,
                "proxy_x": float(a_st.input_physics[pkey]),
                "proxy_y": float(b_st.input_physics[pkey]),
                "state_x": asdict(a_st),
                "state_y": asdict(b_st),
                "text_7scalar": format_7scalar_text_summary(a_st, b_st),
                "text_full_raw": format_full_raw_diagnostic_text(a_st, b_st),
                "image_rel": img_rel,
            }
            if split_name == "train" and task_id in STAGE4_TRAIN_TASKS:
                rec["worked_trace"] = _worked_physics_trace(task_id, a_st, b_st, ans)
            records.append(rec)

    stats = {
        "n_pairs": len(chosen),
        "n_items": len(records),
        "n_proxy_opposing": sum(1 for _, _, o in chosen if o),
        "proxy_pair_acc": round(proxy_pair_hits / max(len(chosen), 1), 4),
    }
    return records, stats


def build_stage4_dataset(
    out_dir: Path,
    seed: int = 20261127,
    render_eval_images: bool = True,
) -> dict[str, Any]:
    """Build and SHA-256-lock the complete Stage-4 real-tokamak benchmark (100% DIII-D train, zero-shot MAST)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed_d3d, allowed_mast = load_dev_allowlists()
    eval_d3d, eval_mast = load_eval_defg_real_dev_shots(DEFAULT_DATASET_DIR, strict=True)

    d3d_pool = sorted(allowed_d3d - eval_d3d)
    mast_pool = sorted(allowed_mast - eval_mast)
    reg_check = verify_shots_against_sealed_registries(d3d_shots=set(d3d_pool), mast_shots=set(mast_pool))

    # Deterministic shot-level split of DIII-D into train / val / locked blind_test (ZERO shot overlap!)
    rng = np.random.default_rng(seed)
    d3d_perm = list(d3d_pool)
    rng.shuffle(d3d_perm)
    n_d3d = len(d3d_perm)
    n_train = int(round(0.64 * n_d3d))
    n_val = int(round(0.17 * n_d3d))
    d3d_train_files = sorted(d3d_perm[:n_train])
    d3d_val_files = sorted(d3d_perm[n_train : n_train + n_val])
    d3d_blind_files = sorted(d3d_perm[n_train + n_val :])
    assert set(d3d_train_files).isdisjoint(d3d_val_files)
    assert set(d3d_train_files).isdisjoint(d3d_blind_files)
    assert set(d3d_val_files).isdisjoint(d3d_blind_files)

    print(
        f"[Stage4] Extracting real zero-EFIT states: D3D train={len(d3d_train_files)}, "
        f"val={len(d3d_val_files)}, blind={len(d3d_blind_files)}, MAST zero-shot pool={len(mast_pool)}",
        flush=True,
    )
    train_states = extract_stage4_d3d_states(d3d_train_files, frames_per_shot=4)
    val_states = extract_stage4_d3d_states(d3d_val_files, frames_per_shot=3)
    blind_states = extract_stage4_d3d_states(d3d_blind_files, frames_per_shot=3)
    mast_states = extract_stage4_mast_states(frames_per_shot=3)

    print(
        f"[Stage4] Valid states extracted: train={len(train_states)}, val={len(val_states)}, "
        f"blind={len(blind_states)}, mast_zeroshot={len(mast_states)}",
        flush=True,
    )

    # Save raw state banks (for non-LLM ML baseline B4 and WeightLoop low-shot calibration)
    state_bank_files: dict[str, str] = {}
    for bname, sbank in (
        ("states_d3d_train.jsonl", train_states),
        ("states_d3d_val.jsonl", val_states),
        ("states_d3d_blind.jsonl", blind_states),
        ("states_mast_zeroshot.jsonl", mast_states),
    ):
        p = out_dir / bname
        p.write_text("\n".join(json.dumps(asdict(s), sort_keys=True) for s in sbank) + "\n", encoding="utf-8")
        state_bank_files[bname] = _sha256_file(p)

    img_dir = (out_dir / "images") if render_eval_images else None
    split_specs: list[tuple[str, list[Stage4StateRecord], tuple[str, ...], int, float, bool]] = [
        # (filename, states, tasks, pairs_per_task, hard_opposing_frac, render_imgs)
        ("stage4_train.jsonl", train_states, STAGE4_TRAIN_TASKS, 220, 0.50, False),
        ("stage4_d3d_val.jsonl", val_states, STAGE4_ALL_TASKS, 20, 0.55, render_eval_images),
        ("stage4_d3d_blind_test.jsonl", blind_states, STAGE4_ALL_TASKS, 20, 0.55, render_eval_images),
        ("stage4_mast_zeroshot.jsonl", mast_states, ("T1_beta_n", "T3_future_dbeta_n", "T4_kappa_unseen", "T5_delta_unseen"), 16, 0.55, render_eval_images),
    ]

    split_summaries: dict[str, Any] = {}
    verified_sha256: dict[str, str] = dict(state_bank_files)
    for fname, sbank, tasks, n_per_task, opp_frac, do_img in split_specs:
        split_key = fname.replace("stage4_", "").replace(".jsonl", "")
        all_recs: list[dict[str, Any]] = []
        per_task_stats: dict[str, Any] = {}
        for tid in tasks:
            recs, st = _build_pairs_for_task(
                sbank,
                tid,
                n_pairs=n_per_task,
                rng=rng,
                split_name=split_key,
                hard_opposing_fraction=opp_frac,
                render_img_dir=(img_dir if do_img else None),
            )
            all_recs.extend(recs)
            per_task_stats[tid] = st
        out_p = out_dir / fname
        out_p.write_text("\n".join(json.dumps(r, sort_keys=True) for r in all_recs) + "\n", encoding="utf-8")
        verified_sha256[fname] = _sha256_file(out_p)
        split_summaries[fname] = {
            "n_items": len(all_recs),
            "n_pairs": len(all_recs) // 2,
            "per_task": per_task_stats,
        }

    manifest = {
        "schema_version": "hcpa_stage4_pgmr_v1",
        "seed": seed,
        "registry_verification": reg_check,
        "sealed_mast_touched": False,
        "mast_shots_in_training": 0,
        "train_tasks": list(STAGE4_TRAIN_TASKS),
        "unseen_zeroshot_tasks": list(STAGE4_UNSEEN_TASKS),
        "shot_counts": {
            "d3d_train_shots": len(d3d_train_files),
            "d3d_val_shots": len(d3d_val_files),
            "d3d_blind_shots": len(d3d_blind_files),
            "mast_zeroshot_shots": len({s.shot_id for s in mast_states}),
        },
        "state_counts": {
            "d3d_train": len(train_states),
            "d3d_val": len(val_states),
            "d3d_blind": len(blind_states),
            "mast_zeroshot": len(mast_states),
        },
        "splits": split_summaries,
        "verified_sha256": verified_sha256,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build Stage-4 real-tokamak non-formula PGMR dataset.")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("HCPA_ARTIFACTS_DIR") or os.environ.get("HCPA_ARTIFACT_DIR") or "./artifacts") / "stage4_data",
    )
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--no-images", action="store_true", default=False)
    args = p.parse_args()
    man = build_stage4_dataset(args.out_dir, seed=args.seed, render_eval_images=not args.no_images)
    print(json.dumps({k: man[k] for k in ("shot_counts", "state_counts", "splits")}, indent=2))


if __name__ == "__main__":
    main()
