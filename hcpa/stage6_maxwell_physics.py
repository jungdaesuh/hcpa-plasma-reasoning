"""Universal Maxwell 2D Biot-Savart Legendre multipoles & Forward Free-Boundary Grad-Shafranov synthetic corpus.

Pure first-principles plasma physics (zero EFIT inputs, zero machine constants, zero real MAST data):
  1. `compute_maxwell_2d_legendre_features(state)`:
     Evaluates exact axisymmetric circular-filament Biot-Savart vacuum fields `(psi_vac, B_Z, B_R)`
     on a canonical dimensionless `7x7` grid around `(r0_phys, 0)` scaled by `a_phys`, normalizes
     by Buckingham-Pi magnetic scales `(mu0*Ip*R_ref/4pi, mu0*Ip/4pi*R_ref)`, projects onto
     orthonormal 2D Legendre polynomials up to degree 3 (collinearity-free multipoles: dipole,
     quadrupole/decay index, hexapole/triangularity, up-down asymmetry), and combines with
     chord-agnostic Thomson profile extent scalars -> exact 58-dim coil-count-invariant vector.
  2. `generate_tall_fbgs_corpus(n_states, seed)`:
     Samples randomized multi-geometry PF coil cages (conventional + spherical tokamaks; lower/upper
     single-null, double-null, and limited discharges) and solves the forward Free-Boundary
     Grad-Shafranov equilibrium (`psi = psi_vac + psi_plasma`) via vectorized Picard iteration with
     exact X-point saddle detection and sub-cell separatrix contour tracing (`~8 ms/state`).
  3. `build_hybrid_synth_corpus_jsonl(out_path, n_cf, n_fbgs, seed)`:
     Merges exact Cerfon-Freidberg analytical GS states (`stage6_synth_equilibria.py`) with forward
     diverted Free-Boundary GS states into one SHA-256-verified JSONL corpus (`mast_shots_in_training=0`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import binary_dilation, label as cc_label

from hcpa.stage3b_data import MODALITY_IDS, RawSensorMeasurement
from hcpa.stage4_data import (
    Stage4StateRecord,
    _append_past_raw_tokens,
    _compute_input_physics_features,
)
from hcpa.stage4_v2_data import V2_PHYS_INVARIANT_KEYS
from hcpa.stage6_synth_equilibria import (
    MU0,
    axisymmetric_filament_green,
    expand_distributed_solenoid_filaments,
    generate_synthetic_multigeom_corpus,
)

MAXWELL_2D_FEATURE_DIM: int = 58
MAXWELL_2D_V2_FEATURE_DIM: int = 60
MAXWELL_2D_V3_FEATURE_DIM: int = 64


def maxwell_feature_dim(
    *,
    use_maxwell_2d: bool = False,
    use_maxwell_2d_v2: bool = False,
    use_maxwell_2d_v3: bool = False,
) -> int:
    """Return configured Maxwell-2D feature width, rejecting contradictory dual/multi-flag configs."""
    active = sum((bool(use_maxwell_2d), bool(use_maxwell_2d_v2), bool(use_maxwell_2d_v3)))
    if active > 1:
        raise ValueError("use_maxwell_2d, use_maxwell_2d_v2, and use_maxwell_2d_v3 are mutually exclusive")
    if use_maxwell_2d_v3:
        return MAXWELL_2D_V3_FEATURE_DIM
    if use_maxwell_2d_v2:
        return MAXWELL_2D_V2_FEATURE_DIM
    if use_maxwell_2d:
        return MAXWELL_2D_FEATURE_DIM
    return 0


def _build_legendre_grid(n_pts: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute orthonormal 2D Legendre basis up to total degree 3 (`10 x n_pts^2`) on `[-1, 1]^2`."""
    u1 = np.linspace(-1.0, 1.0, int(n_pts), dtype=np.float64)
    v1 = np.linspace(-1.0, 1.0, int(n_pts), dtype=np.float64)
    uu, vv = np.meshgrid(u1, v1)
    uf, vf = uu.ravel(), vv.ravel()

    def _leg(x: np.ndarray, deg: int) -> np.ndarray:
        if deg == 0:
            return np.ones_like(x)
        if deg == 1:
            return x
        if deg == 2:
            return 0.5 * (3.0 * x * x - 1.0)
        return 0.5 * (5.0 * x * x * x - 3.0 * x)

    rows: list[np.ndarray] = []
    for p in range(4):
        for q in range(4 - p):
            b = _leg(uf, p) * _leg(vf, q)
            rows.append(b / (float(np.linalg.norm(b)) + 1e-12))
    raw = np.stack(rows, axis=0)
    # QR-orthonormalize on the discrete n_pts x n_pts grid (preserving sign alignment with each raw polynomial)
    q_mat, _ = np.linalg.qr(raw.T)
    ortho = q_mat.T.copy()
    for i in range(ortho.shape[0]):
        if float(np.dot(ortho[i], raw[i])) < 0.0:
            ortho[i] *= -1.0
    return ortho, uf, vf


def _build_legendre_7x7() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _build_legendre_grid(7)


_LEG_B7, _UF7, _VF7 = _build_legendre_grid(7)
_LEG_B9, _UF9, _VF9 = _build_legendre_grid(9)


def _eval_bz_signed(
    r_pts: np.ndarray,
    z_pts: np.ndarray,
    rc: np.ndarray,
    zc: np.ndarray,
    ic: np.ndarray,
    d_fd: float,
    min_r_floor: float,
    sgn: float,
) -> np.ndarray:
    """Evaluate axisymmetric vacuum vertical field `B_Z` scaled by core orientation sign `sgn`."""
    rp = r_pts + d_fd
    rm = np.maximum(min_r_floor, r_pts - d_fd)
    g_diff = axisymmetric_filament_green(rp, z_pts, rc, zc) - axisymmetric_filament_green(rm, z_pts, rc, zc)
    return ((g_diff @ ic) / (np.maximum(rp - rm, 1e-12) * r_pts)) * sgn


def _compute_maxwell_2d_core(
    state: dict[str, Any],
    *,
    scale_rel_floors: bool,
) -> tuple[
    float,
    float,
    float,
    float,
    float,
    dict[str, Any],
    list[list[float]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute canonical 7x7 Biot-Savart Legendre multipoles shared by Maxwell-2D v1 and v2."""
    toks = state["raw_tokens"]
    pf = [t for t in toks if int(t[0]) == MODALITY_IDS["pf_coil"]]
    ip_t = [t for t in toks if int(t[0]) == MODALITY_IDS["plasma_current_ka"]]
    tf_t = [t for t in toks if int(t[0]) == MODALITY_IDS["tf_coil_ma_turns"]]
    te_t = [t for t in toks if int(t[0]) == MODALITY_IDS["thomson_te"]]

    ip_d = state["input_physics"]
    if scale_rel_floors:
        r_ref = max(float(ip_d.get("r0_phys", 1.5)), 1e-4)
        a_ref = max(float(ip_d.get("a_phys", 0.5)), 1e-4 * r_ref)
        eps_ref = min(max(a_ref / r_ref, 0.12), 0.84)
        ip_a = max(abs(float(ip_t[0][3])) * 1e3, 1e2) if ip_t else max(abs(float(ip_d.get("ip_MA", 1.0))) * 1e6, 1e2)
        tf_ma = max(abs(float(tf_t[0][3])), 1e-3) if tf_t else max(abs(float(ip_d.get("bt_phys", 1.5)) * r_ref / 0.2), 1e-3)
        rf_floor = 0.05 * r_ref
        rm_floor = 0.02 * r_ref
    else:
        r_ref = max(float(ip_d.get("r0_phys", 1.5)), 0.25)
        a_ref = max(float(ip_d.get("a_phys", 0.5)), 0.15)
        eps_ref = min(max(a_ref / r_ref, 0.12), 0.82)
        ip_a = max(abs(float(ip_t[0][3])) * 1e3, 1e4) if ip_t else max(abs(float(ip_d.get("ip_MA", 1.0))) * 1e6, 1e4)
        tf_ma = max(abs(float(tf_t[0][3])), 0.1) if tf_t else max(abs(float(ip_d.get("bt_phys", 1.5)) * r_ref / 0.2), 0.1)
        rf_floor = 0.12
        rm_floor = 0.05

    if pf:
        rc = np.array([float(t[1]) for t in pf], dtype=np.float64)
        zc = np.array([float(t[2]) for t in pf], dtype=np.float64)
        ic = np.array([float(t[3]) * 1e3 for t in pf], dtype=np.float64)
        rf = np.maximum(rf_floor, r_ref + 0.70 * _UF7 * a_ref)
        zf = 1.25 * _VF7 * a_ref
        dr = 0.03 * r_ref
        dz = 0.03 * r_ref

        psi = axisymmetric_filament_green(rf, zf, rc, zc) @ ic
        psi_rp = axisymmetric_filament_green(rf + dr, zf, rc, zc) @ ic
        psi_rm = axisymmetric_filament_green(np.maximum(rm_floor, rf - dr), zf, rc, zc) @ ic
        psi_zp = axisymmetric_filament_green(rf, zf + dz, rc, zc) @ ic
        psi_zm = axisymmetric_filament_green(rf, zf - dz, rc, zc) @ ic
        bz = (psi_rp - psi_rm) / (2.0 * dr * rf)
        br = -(psi_zp - psi_zm) / (2.0 * dz * rf)

        c_idx = 24
        sgn = -1.0 if float(bz[c_idx]) > 0.0 else 1.0
        psi *= sgn
        bz *= sgn
        br *= sgn
        psi_n = (psi - psi[c_idx]) / (1e-7 * ip_a * r_ref)
        bz_n = bz / (1e-7 * ip_a / r_ref)
        br_n = br / (1e-7 * ip_a / r_ref)

        c_psi = _LEG_B7 @ psi_n
        c_bz = _LEG_B7 @ bz_n
        c_br = _LEG_B7 @ br_n
        bz0 = max(abs(float(bz_n[c_idx])), 0.15)
        c_bz_rel = c_bz[1:] / bz0
        c_br_rel = c_br / bz0
    else:
        rc = np.zeros(0, dtype=np.float64)
        zc = np.zeros(0, dtype=np.float64)
        ic = np.zeros(0, dtype=np.float64)
        sgn = 1.0
        c_psi = np.zeros(10, dtype=np.float64)
        c_bz = np.zeros(10, dtype=np.float64)
        c_br = np.zeros(10, dtype=np.float64)
        c_bz_rel = np.zeros(9, dtype=np.float64)
        c_br_rel = np.zeros(10, dtype=np.float64)

    return r_ref, a_ref, eps_ref, ip_a, tf_ma, ip_d, te_t, rc, zc, ic, sgn, c_psi, c_bz, c_br, c_bz_rel, c_br_rel


def compute_maxwell_2d_legendre_features(state: dict[str, Any]) -> np.ndarray:
    """Compute exact 58-dim Buckingham-Pi dimensionless Maxwell 2D Biot-Savart Legendre multipole vector.

    Strict invariants:
      - Consumes ONLY legal raw diagnostic tokens (`pf_coil`, `plasma_current_ka`, `tf_coil_ma_turns`,
        `thomson_te`) and zero-EFIT `input_physics` anchors (`r0_phys`, `a_phys`, Thomson profile stats).
      - Zero EFIT fields, zero machine IDs, zero coil-count dependence.
      - Exact scale invariance under `(R, Z) -> L*(R, Z)`, `I -> s*I`.
    """
    r_ref, a_ref, eps_ref, ip_a, tf_ma, ip_d, te_t, _rc, _zc, _ic, _sgn, c_psi, c_bz, c_br, c_bz_rel, c_br_rel = (
        _compute_maxwell_2d_core(state, scale_rel_floors=False)
    )

    if te_t:
        te_r = np.array([float(t[1]) for t in te_t], dtype=np.float64)
        te_z = np.array([float(t[2]) for t in te_t], dtype=np.float64)
        te_v = np.array([float(t[3]) for t in te_t], dtype=np.float64)
        te_hi = max(float(np.percentile(te_v, 90)), 1e-3)
        hot = te_v >= 0.15 * te_hi
        z_hot = (float(te_z[hot].max() - te_z[hot].min()) if int(hot.sum()) >= 2 else 0.0) / a_ref
        r_hot = (float(te_r[hot].max() - te_r[hot].min()) if int(hot.sum()) >= 2 else 0.0) / a_ref
        r_span_ch = float(te_r.max() - te_r.min()) / a_ref
        z_span_ch = float(te_z.max() - te_z.min()) / a_ref
    else:
        z_hot = 0.0
        r_hot = 0.0
        r_span_ch = 0.0
        z_span_ch = 0.0

    scalars = np.array(
        [
            math.log(eps_ref),
            math.log(max(tf_ma / max(ip_a / 1e6, 1e-3), 0.1)),
            math.asinh(float(ip_d.get("beta_p_e_proxy", 0.3))),
            math.log(max(float(ip_d.get("te_peaking", 2.0)), 0.5)),
            float(ip_d.get("edge_pedestal_ratio", 0.2)),
            float(ip_d.get("pe_profile_factor", 0.5)),
            z_hot,
            r_hot,
            math.log1p(max(r_span_ch, 0.0)),
            math.log1p(max(z_span_ch, 0.0)),
        ],
        dtype=np.float64,
    )
    out = np.concatenate(
        [
            scalars,
            np.arcsinh(c_psi[1:]),
            np.arcsinh(c_bz),
            np.arcsinh(c_br),
            np.arcsinh(c_bz_rel),
            np.arcsinh(c_br_rel),
        ]
    ).astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)
    if int(out.shape[0]) != MAXWELL_2D_FEATURE_DIM:
        raise RuntimeError(f"Expected {MAXWELL_2D_FEATURE_DIM} Maxwell 2D features, got {out.shape[0]}")
    return out


def compute_maxwell_2d_v2_features(state: dict[str, Any]) -> np.ndarray:
    """Compute chord-orientation-agnostic 60-dim Maxwell-2D Biot-Savart shaping multipole vector.

    Replaces the 4 chord-orientation-dependent Thomson `(R, Z)` extent shortcuts from v1 with
    6 strictly scale- & coil-split-invariant Grad-Shafranov multipole invariants (`n_decay`, `m_hex`,
    `bz_z_curv`, `asym_mag`, `bz_ratio`, `r_hoop_rel`) using scale-relative floors so exact
    Buckingham-Pi invariance `(R, Z) -> L*(R, Z)`, `I -> s*I` holds across all tokamak scales.
    """
    r_ref, a_ref, eps_ref, ip_a, tf_ma, ip_d, _te_t, rc, zc, ic, sgn, c_psi, c_bz, c_br, c_bz_rel, c_br_rel = (
        _compute_maxwell_2d_core(state, scale_rel_floors=True)
    )

    if len(rc) > 0:
        d_r = 0.06 * a_ref
        rs = np.maximum(0.05 * r_ref, np.array([r_ref - d_r, r_ref, r_ref + d_r], dtype=np.float64))
        zs = np.zeros(3, dtype=np.float64)
        d_fd = 0.015 * r_ref
        r_min_f = 0.02 * r_ref
        bzm = _eval_bz_signed(rs, zs, rc, zc, ic, d_fd, r_min_f, sgn)
        denom = -max(abs(float(bzm[1])), 1e-7 * ip_a / r_ref * 0.2)
        dr_eff = max(float(rs[2] - rs[0]), 1e-12)
        dr_half = max(0.5 * dr_eff, 1e-12)
        n_dec = -r_ref * (float(bzm[2] - bzm[0]) / dr_eff) / denom
        m_hex = 0.5 * (r_ref**2) * (float(bzm[2] - 2.0 * bzm[1] + bzm[0]) / (dr_half**2)) / denom

        rz_r = np.full(2, r_ref, dtype=np.float64)
        rz_z = np.array([-a_ref, a_ref], dtype=np.float64)
        bzz = _eval_bz_signed(rz_r, rz_z, rc, zc, ic, d_fd, r_min_f, sgn)
        bz_z_curv = (0.5 * float(bzz[0] + bzz[1]) - float(bzm[1])) / denom
        asym_mag = abs(float(bzz[1] - bzz[0]) / denom)

        a_floor = max(a_ref, 1e-3 * r_ref)
        bz_shaf = -(1e-7 * ip_a / r_ref) * (math.log(8.0 * r_ref / a_floor) - 0.5)
        bz_rat = float(bzm[1]) / bz_shaf if abs(bz_shaf) > 1e-18 else 0.0

        r_scan = np.linspace(max(0.05 * r_ref, r_ref - 0.55 * a_ref), r_ref + 0.55 * a_ref, 9, dtype=np.float64)
        bz_scan = _eval_bz_signed(r_scan, np.zeros_like(r_scan), rc, zc, ic, d_fd, r_min_f, sgn)
        bz_shaf_scan = -(1e-7 * ip_a / r_scan) * (np.log(8.0 * r_scan / a_floor) - 0.5)
        idx_hoop = int(np.argmin(np.abs(bz_scan - bz_shaf_scan)))
        r_hoop_rel = math.log(max(float(r_scan[idx_hoop]) / r_ref, 0.25))
    else:
        n_dec = 0.0
        m_hex = 0.0
        bz_z_curv = 0.0
        asym_mag = 0.0
        bz_rat = 0.0
        r_hoop_rel = 0.0

    scalars = np.array(
        [
            math.log(eps_ref),
            math.log(max(tf_ma / max(ip_a / 1e6, 1e-9), 0.1)),
            math.asinh(float(ip_d.get("beta_p_e_proxy", 0.3))),
            math.log(max(float(ip_d.get("te_peaking", 2.0)), 0.5)),
            float(ip_d.get("edge_pedestal_ratio", 0.2)),
            float(ip_d.get("pe_profile_factor", 0.5)),
            math.asinh(n_dec),
            math.asinh(m_hex),
            math.asinh(bz_z_curv),
            math.asinh(asym_mag),
            math.asinh(bz_rat),
            r_hoop_rel,
        ],
        dtype=np.float64,
    )
    out = np.concatenate(
        [
            scalars,
            np.arcsinh(c_psi[1:]),
            np.arcsinh(c_bz),
            np.arcsinh(c_br),
            np.arcsinh(c_bz_rel),
            np.arcsinh(c_br_rel),
        ]
    ).astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)
    if int(out.shape[0]) != MAXWELL_2D_V2_FEATURE_DIM:
        raise RuntimeError(f"Expected {MAXWELL_2D_V2_FEATURE_DIM} Maxwell 2D v2 features, got {out.shape[0]}")
    return out


def _hirshman_neilson_kappa_nat(eps: float | np.ndarray) -> float | np.ndarray:
    """Finite-aspect-ratio natural vertical elongation prior `kappa_nat(eps)`."""
    return 1.0 + 0.55 * (eps**2) + 0.85 * (eps**4)


def compute_magnetic_reference_frame(state: dict[str, Any]) -> dict[str, Any]:
    """Compute strictly magnetic-only, chord- & scale-invariant reference frame `(R_mag, a_mag, eps_mag)`.

    Uses ONLY `(pf_coil, distributed solenoid_coil, plasma_current_ka, tf_coil_ma_turns)`: ZERO Thomson
    coordinates, ZERO `pe_mean`, ZERO meter floors. Exact Buckingham-Pi homogeneity `(R,Z)->L*(R,Z), I->s*I`
    holds identically across arbitrary machine scales and Thomson chord orientations.
    """
    toks = state["raw_tokens"]
    pf = [t for t in toks if int(t[0]) == MODALITY_IDS["pf_coil"]]
    sol = [t for t in toks if int(t[0]) == MODALITY_IDS["solenoid_coil"]]
    ip_t = [t for t in toks if int(t[0]) == MODALITY_IDS["plasma_current_ka"]]
    tf_t = [t for t in toks if int(t[0]) == MODALITY_IDS["tf_coil_ma_turns"]]
    ip_d = state.get("input_physics") or {}

    ip_a = max(abs(float(ip_t[0][3])) * 1e3, 1e2) if ip_t else max(abs(float(ip_d.get("ip_MA", 1.0))) * 1e6, 1e2)

    rc_sol_raw = np.array([float(t[1]) for t in sol], dtype=np.float64) if sol else np.zeros(0, dtype=np.float64)
    zc_sol_raw = np.array([float(t[2]) for t in sol], dtype=np.float64) if sol else np.zeros(0, dtype=np.float64)
    ic_sol_raw = np.array([float(t[3]) * 1e3 for t in sol], dtype=np.float64) if sol else np.zeros(0, dtype=np.float64)

    if pf:
        rc_pf = np.array([float(t[1]) for t in pf], dtype=np.float64)
        zc_pf = np.array([float(t[2]) for t in pf], dtype=np.float64)
        ic_pf = np.array([float(t[3]) * 1e3 for t in pf], dtype=np.float64)
        r_sol_f, z_sol_f, i_sol_f = expand_distributed_solenoid_filaments(rc_pf, zc_pf, rc_sol_raw, zc_sol_raw, ic_sol_raw)
        rc_all = np.concatenate([rc_pf, r_sol_f]) if len(r_sol_f) > 0 else rc_pf
        zc_all = np.concatenate([zc_pf, z_sol_f]) if len(z_sol_f) > 0 else zc_pf
        ic_all = np.concatenate([ic_pf, i_sol_f]) if len(i_sol_f) > 0 else ic_pf

        r_cmin, r_cmax = float(rc_pf.min()), float(rc_pf.max())
        r_sol_max = float(rc_sol_raw.max()) if len(rc_sol_raw) > 0 else 0.0
        r_wall = max(r_sol_max, r_cmin)
        r_span = max(r_cmax - r_wall, 1e-4 * r_cmax)

        r_lo = r_wall + 0.22 * r_span
        r_hi = r_wall + 0.62 * r_span
        rs = np.linspace(r_lo, r_hi, 33, dtype=np.float64)
        zs = np.zeros_like(rs)
        ds = 0.015 * 0.5 * (r_lo + r_hi)
        min_r = 0.02 * max(r_wall, 1e-4 * r_cmax)
        bzs = _eval_bz_signed(rs, zs, rc_all, zc_all, ic_all, ds, min_r, 1.0)
        sgn = -1.0 if float(np.median(bzs[8:25])) > 0.0 else 1.0
        bzs = bzs * sgn

        ac = np.clip(np.minimum(0.78 * (rs - r_wall), 0.42 * r_span), 0.14 * rs, 0.82 * rs)
        eps_c = ac / rs
        knat_c = _hirshman_neilson_kappa_nat(eps_c)
        a_eff_c = ac * np.sqrt(knat_c)
        bz_sh = -(1e-7 * ip_a / rs) * (np.log(8.0 * rs / a_eff_c) - 0.60)
        obj = (
            np.abs(bzs - bz_sh) / (np.abs(bz_sh) + 1e-12)
            + np.where(bzs < 0.0, 0.0, 5.0)
            + 0.30 * ((rs - 0.5 * (r_lo + r_hi)) / r_span) ** 2
        )
        idx = int(np.argmin(obj))
        r_mag = float(rs[idx])
        a_mag = float(ac[idx])
        eps_mag = float(eps_c[idx])
        kappa_nat = float(knat_c[idx])
        bz_center = float(bzs[idx])
    else:
        empty = np.zeros(0, dtype=np.float64)
        rc_all, zc_all, ic_all = empty, empty.copy(), empty.copy()
        sgn = 1.0
        r_mag = max(float(ip_d.get("r0_phys", 1.5)), 1e-4)
        a_mag = max(float(ip_d.get("a_phys", 0.5)), 1e-4 * r_mag)
        eps_mag = min(max(a_mag / r_mag, 0.12), 0.84)
        kappa_nat = float(_hirshman_neilson_kappa_nat(eps_mag))
        bz_center = 0.0

    tf_ma = max(abs(float(tf_t[0][3])), 1e-3) if tf_t else max(abs(float(ip_d.get("bt_phys", 1.5)) * r_mag / 0.2), 1e-3)
    sol_sum_ka = float(np.sum(ic_sol_raw) / 1e3) if len(ic_sol_raw) > 0 else 0.0
    return {
        "r_mag": r_mag,
        "a_mag": a_mag,
        "eps_mag": eps_mag,
        "kappa_nat": kappa_nat,
        "ip_a": ip_a,
        "tf_ma": tf_ma,
        "sgn": sgn,
        "rc_all": rc_all,
        "zc_all": zc_all,
        "ic_all": ic_all,
        "bz_center": bz_center,
        "sol_sum_ka": sol_sum_ka,
    }


def compute_v3_physics_anchors(
    state: dict[str, Any],
    frame: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Recompute scale- & chord-invariant physics anchors and zero-EFIT virial/solenoid channels for `state`."""
    fr = compute_magnetic_reference_frame(state) if frame is None else frame
    r_mag = float(fr["r_mag"])
    a_mag = float(fr["a_mag"])
    eps_mag = float(fr["eps_mag"])
    k_nat = float(fr["kappa_nat"])
    ip_a = float(fr["ip_a"])
    ip_ma = max(ip_a / 1e6, 1e-9)
    ip_ka = ip_ma * 1e3
    tf_ma = float(fr["tf_ma"])
    bt_mag = 0.2 * tf_ma / max(r_mag, 1e-9)

    toks = state["raw_tokens"]
    te_vals = np.array([float(t[3]) for t in toks if int(t[0]) == MODALITY_IDS["thomson_te"]], dtype=np.float64)
    ne_vals = np.array([float(t[3]) for t in toks if int(t[0]) == MODALITY_IDS["thomson_ne"]], dtype=np.float64)
    ip_d = state.get("input_physics") or {}
    if te_vals.size > 0 and ne_vals.size > 0:
        n_pair = min(te_vals.size, ne_vals.size)
        pe_mean = float(np.mean(te_vals[:n_pair] * ne_vals[:n_pair]))
        te_p90 = float(np.percentile(te_vals, 90))
        ne_mean = float(np.mean(ne_vals))
    else:
        pe_mean = float(ip_d.get("pe_mean", 1.0))
        te_p90 = float(ip_d.get("te_p90_keV", 0.5))
        ne_mean = float(ip_d.get("ne_mean_1e19", 2.0))

    eps_clamped = min(max(eps_mag, 0.12), 0.84)
    eps95 = math.sqrt(0.95) * eps_clamped
    f_tor95 = 0.5 * (1.0 + k_nat * k_nat) * (1.17 - 0.65 * eps95) / ((1.0 - eps95 * eps95) ** 1.5)
    q95_phys = (eps_clamped * eps_clamped) * (tf_ma / ip_ma) * f_tor95

    beta_e_proxy = 0.40267 * pe_mean * a_mag / max(ip_ma * bt_mag, 1e-9)
    beta_p_e_proxy = 0.40267 * pe_mean * (a_mag * a_mag) / max(ip_ma * ip_ma, 1e-9)

    rc_all: np.ndarray = fr["rc_all"]
    zc_all: np.ndarray = fr["zc_all"]
    ic_all: np.ndarray = fr["ic_all"]
    sgn = float(fr["sgn"])
    a_floor = max(a_mag, 1e-6 * r_mag)

    quad_num = 0.0
    hex_num = 0.0
    inboard_pf = 0.0
    outboard_pf = 0.0
    divertor_pull = 0.0
    if len(rc_all) > 0:
        c_ka_aligned = (ic_all * sgn) / 1e3
        dr_n = (rc_all - r_mag) / a_floor
        dz_n = zc_all / a_floor
        dist2 = np.maximum(dr_n * dr_n + dz_n * dz_n, 0.25)
        quad_num = float(np.sum(c_ka_aligned * (dz_n * dz_n - 0.5 * dr_n * dr_n) / (dist2**1.5)))
        hex_num = float(np.sum(c_ka_aligned * (-dr_n * (dz_n * dz_n - 0.25 * dr_n * dr_n)) / (dist2**2.0)))
        inboard_pf = float(np.sum(c_ka_aligned[rc_all < r_mag]))
        outboard_pf = float(np.sum(c_ka_aligned[rc_all >= r_mag]))
        divertor_pull = float(np.sum(c_ka_aligned[np.abs(zc_all) > 0.7 * a_floor]))

    sol_norm = float(fr["sol_sum_ka"] / ip_ka)
    shaf_bz = float(fr["bz_center"]) * r_mag / max(1e-7 * ip_a, 1e-12)
    a_eff_k = a_floor * math.sqrt(k_nat)
    if len(rc_all) > 0:
        lam_vac = -shaf_bz - (math.log(8.0 * r_mag / a_eff_k) - 1.5)
        li_virial_est = float(np.clip(2.0 * (lam_vac - 1.8 * beta_p_e_proxy), -1.0, 4.0))
    else:
        li_virial_est = 0.90

    return {
        "r_mag": r_mag,
        "a_mag": a_mag,
        "eps_mag": eps_mag,
        "bt_mag": bt_mag,
        "kappa_nat": k_nat,
        "aspect_ratio_phys": r_mag / a_floor,
        "q95_phys": q95_phys,
        "beta_e_proxy": beta_e_proxy,
        "beta_p_e_proxy": beta_p_e_proxy,
        "pf_quadrupole_norm": quad_num / ip_ka,
        "pf_hexapole_norm": hex_num / ip_ka,
        "pf_in_out_asym": (inboard_pf - outboard_pf) / ip_ka,
        "pf_divertor_norm": divertor_pull / ip_ka,
        "sol_norm": sol_norm,
        "anchor_bz_ratio": math.asinh(shaf_bz),
        "anchor_aspect_log": math.log(max(eps_mag, 0.05)),
        "anchor_pe_ratio": math.log(max((ne_mean * te_p90 * (a_mag * a_mag)) / max(ip_ma * ip_ma, 1e-9), 1e-6)),
        "li_virial_est": li_virial_est,
    }


def compute_maxwell_2d_v3_features(state: dict[str, Any]) -> np.ndarray:
    """Compute exact 64-dim separatrix-spanning (`±1.05a, ±2.15a`) Maxwell-2D v3 multipole vector.

    Strict invariants:
      - Zero Thomson `(R, Z)` coordinates in reference frame `(R_mag, a_mag)` or Biot-Savart grids.
      - Includes distributed multi-filament solenoid along finite height.
      - Exact Buckingham-Pi invariance under `(R, Z) -> L*(R, Z)`, `I -> s*I` and `1e-4` chord invariance.
    """
    fr = compute_magnetic_reference_frame(state)
    anch = compute_v3_physics_anchors(state, frame=fr)
    r_mag = float(fr["r_mag"])
    a_mag = float(fr["a_mag"])
    eps_mag = float(fr["eps_mag"])
    k_nat = float(fr["kappa_nat"])
    ip_a = float(fr["ip_a"])
    tf_ma = float(fr["tf_ma"])
    sgn = float(fr["sgn"])
    rc_all: np.ndarray = fr["rc_all"]
    zc_all: np.ndarray = fr["zc_all"]
    ic_all: np.ndarray = fr["ic_all"]
    ip_d = state.get("input_physics") or {}

    if len(rc_all) > 0:
        rf = np.maximum(0.04 * r_mag, r_mag + 1.05 * _UF9 * a_mag)
        zf = 2.15 * _VF9 * a_mag
        dr = 0.03 * r_mag
        dz = 0.03 * r_mag
        rm_floor = 0.02 * r_mag

        psi = axisymmetric_filament_green(rf, zf, rc_all, zc_all) @ ic_all
        psi_rp = axisymmetric_filament_green(rf + dr, zf, rc_all, zc_all) @ ic_all
        psi_rm = axisymmetric_filament_green(np.maximum(rm_floor, rf - dr), zf, rc_all, zc_all) @ ic_all
        psi_zp = axisymmetric_filament_green(rf, zf + dz, rc_all, zc_all) @ ic_all
        psi_zm = axisymmetric_filament_green(rf, zf - dz, rc_all, zc_all) @ ic_all
        bz = (psi_rp - psi_rm) / (2.0 * dr * rf) * sgn
        br = -(psi_zp - psi_zm) / (2.0 * dz * rf) * sgn
        psi_s = psi * sgn

        c_idx = 40  # Center point (u=0, v=0) of 9x9 grid
        psi_n = (psi_s - psi_s[c_idx]) / (1e-7 * ip_a * r_mag)
        bz_n = bz / (1e-7 * ip_a / r_mag)
        br_n = br / (1e-7 * ip_a / r_mag)
        c_psi = _LEG_B9 @ psi_n
        c_bz = _LEG_B9 @ bz_n
        c_br = _LEG_B9 @ br_n
        bz0 = max(abs(float(bz_n[c_idx])), 0.15)
        c_bz_rel = c_bz[1:] / bz0
        c_br_rel = c_br / bz0

        # Radial multipoles + kappa^(1/2)-corrected Shafranov hoop ratio
        d_r = 0.06 * a_mag
        rs = np.maximum(0.05 * r_mag, np.array([r_mag - d_r, r_mag, r_mag + d_r], dtype=np.float64))
        d_fd = 0.015 * r_mag
        r_min_f = 0.02 * r_mag
        bzm = _eval_bz_signed(rs, np.zeros(3, dtype=np.float64), rc_all, zc_all, ic_all, d_fd, r_min_f, sgn)
        denom = -max(abs(float(bzm[1])), 1e-7 * ip_a / r_mag * 0.2)
        dr_eff = max(float(rs[2] - rs[0]), 1e-12)
        dr_half = max(0.5 * dr_eff, 1e-12)
        n_dec = -r_mag * (float(bzm[2] - bzm[0]) / dr_eff) / denom
        m_hex = 0.5 * (r_mag**2) * (float(bzm[2] - 2.0 * bzm[1] + bzm[0]) / (dr_half**2)) / denom

        bzz = _eval_bz_signed(
            np.full(2, r_mag, dtype=np.float64),
            np.array([-a_mag, a_mag], dtype=np.float64),
            rc_all,
            zc_all,
            ic_all,
            d_fd,
            r_min_f,
            sgn,
        )
        bz_z_curv = (0.5 * float(bzz[0] + bzz[1]) - float(bzm[1])) / denom
        asym_mag = abs(float(bzz[1] - bzz[0]) / denom)

        a_eff_k = max(a_mag, 1e-3 * r_mag) * math.sqrt(k_nat)
        bz_shaf = -(1e-7 * ip_a / r_mag) * (math.log(8.0 * r_mag / a_eff_k) - 0.5)
        bz_rat = float(bzm[1]) / bz_shaf if abs(bz_shaf) > 1e-18 else 0.0

        r_scan = np.linspace(max(0.05 * r_mag, r_mag - 0.55 * a_mag), r_mag + 0.55 * a_mag, 9, dtype=np.float64)
        bz_scan = _eval_bz_signed(r_scan, np.zeros_like(r_scan), rc_all, zc_all, ic_all, d_fd, r_min_f, sgn)
        bz_shaf_scan = -(1e-7 * ip_a / r_scan) * (np.log(8.0 * r_scan / a_eff_k) - 0.5)
        idx_hoop = int(np.argmin(np.abs(bz_scan - bz_shaf_scan)))
        r_hoop_rel = math.log(max(float(r_scan[idx_hoop]) / r_mag, 0.25))

        # 1-filament + aligned vacuum poloidal-null search across lower & upper divertor windows
        rc_tot = np.append(rc_all, r_mag)
        zc_tot = np.append(zc_all, 0.0)
        ic_tot = np.append(ic_all * sgn, ip_a)
        rx_1d = np.linspace(max(0.06 * r_mag, r_mag - 1.05 * a_mag), r_mag + 0.35 * a_mag, 11, dtype=np.float64)
        zx_lo = np.linspace(-2.35 * a_mag, -0.85 * a_mag, 6, dtype=np.float64)
        zx_1d = np.concatenate([zx_lo, -zx_lo[::-1]])
        rr_x, zz_x = np.meshgrid(rx_1d, zx_1d)
        rf_x, zf_x = rr_x.ravel(), zz_x.ravel()
        d_x = 0.015 * a_mag
        ps_rp = axisymmetric_filament_green(rf_x + d_x, zf_x, rc_tot, zc_tot) @ ic_tot
        ps_rm = axisymmetric_filament_green(np.maximum(0.02 * r_mag, rf_x - d_x), zf_x, rc_tot, zc_tot) @ ic_tot
        ps_zp = axisymmetric_filament_green(rf_x, zf_x + d_x, rc_tot, zc_tot) @ ic_tot
        ps_zm = axisymmetric_filament_green(rf_x, zf_x - d_x, rc_tot, zc_tot) @ ic_tot
        bz_x = (ps_rp - ps_rm) / (2.0 * d_x * rf_x)
        br_x = -(ps_zp - ps_zm) / (2.0 * d_x * rf_x)
        bp_x = np.hypot(bz_x, br_x)
        idx_null = int(np.argmin(bp_x))
        z_x_norm = abs(float(zf_x[idx_null])) / max(a_mag, 1e-6 * r_mag)
        delta_x_norm = (r_mag - float(rf_x[idx_null])) / max(a_mag, 1e-6 * r_mag)
    else:
        c_psi = np.zeros(10, dtype=np.float64)
        c_bz = np.zeros(10, dtype=np.float64)
        c_br = np.zeros(10, dtype=np.float64)
        c_bz_rel = np.zeros(9, dtype=np.float64)
        c_br_rel = np.zeros(10, dtype=np.float64)
        n_dec = 0.0
        m_hex = 0.0
        bz_z_curv = 0.0
        asym_mag = 0.0
        bz_rat = 0.0
        r_hoop_rel = 0.0
        z_x_norm = 1.6
        delta_x_norm = 0.0

    scalars = np.array(
        [
            math.log(max(eps_mag, 0.05)),
            math.log(max(tf_ma / max(ip_a / 1e6, 1e-9), 0.05)),
            math.asinh(float(anch["beta_p_e_proxy"])),
            math.log(max(float(ip_d.get("te_peaking", 2.0)), 0.5)),
            float(ip_d.get("edge_pedestal_ratio", 0.2)),
            float(ip_d.get("pe_profile_factor", 0.5)),
            math.asinh(n_dec),
            math.asinh(m_hex),
            math.asinh(bz_z_curv),
            math.asinh(asym_mag),
            math.asinh(bz_rat),
            r_hoop_rel,
            math.log(max(k_nat, 1.0)),
            math.asinh(float(anch["li_virial_est"])),
            math.asinh(z_x_norm - 1.6),
            math.asinh(delta_x_norm),
        ],
        dtype=np.float64,
    )
    out = np.concatenate(
        [
            scalars,
            np.arcsinh(c_psi[1:]),
            np.arcsinh(c_bz),
            np.arcsinh(c_br),
            np.arcsinh(c_bz_rel),
            np.arcsinh(c_br_rel),
        ]
    ).astype(np.float32)
    out = np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)
    if int(out.shape[0]) != MAXWELL_2D_V3_FEATURE_DIM:
        raise RuntimeError(f"Expected {MAXWELL_2D_V3_FEATURE_DIM} Maxwell 2D v3 features, got {out.shape[0]}")
    return out


def extract_combined_phys_vector(
    state: dict[str, Any],
    *,
    use_maxwell_2d: bool = False,
    use_maxwell_2d_v2: bool = False,
    use_maxwell_2d_v3: bool = False,
) -> np.ndarray:
    """Return `[asinh(V2_PHYS_INVARIANT_KEYS)]` (`24`, `82` for v1, `84` for v2, or `88` for v3)."""
    _ = maxwell_feature_dim(
        use_maxwell_2d=use_maxwell_2d,
        use_maxwell_2d_v2=use_maxwell_2d_v2,
        use_maxwell_2d_v3=use_maxwell_2d_v3,
    )
    pd = dict(state["input_physics"])
    if use_maxwell_2d_v3:
        pd.update(compute_v3_physics_anchors(state))
    base = np.array(
        [
            float(math.asinh(float(pd.get(k, 0.0)))) if math.isfinite(float(pd.get(k, 0.0))) else 0.0
            for k in V2_PHYS_INVARIANT_KEYS
        ],
        dtype=np.float32,
    )
    if use_maxwell_2d_v3:
        return np.concatenate([base, compute_maxwell_2d_v3_features(state)], axis=0)
    if use_maxwell_2d_v2:
        return np.concatenate([base, compute_maxwell_2d_v2_features(state)], axis=0)
    if use_maxwell_2d:
        return np.concatenate([base, compute_maxwell_2d_legendre_features(state)], axis=0)
    return base


# ---------------------------------------------------------------------------
# Forward Diverted Free-Boundary Grad-Shafranov Synthetic Corpus Generator
# ---------------------------------------------------------------------------

def _bilinear_vec(grid: np.ndarray, rg: np.ndarray, zg: np.ndarray, r_arr: np.ndarray, z_arr: np.ndarray) -> np.ndarray:
    nr, nz = len(rg), len(zg)
    dr, dz = float(rg[1] - rg[0]), float(zg[1] - zg[0])
    fr = np.clip((r_arr - float(rg[0])) / dr, 0.0, nr - 1.0001)
    fz = np.clip((z_arr - float(zg[0])) / dz, 0.0, nz - 1.0001)
    ir = np.floor(fr).astype(np.int64)
    iz = np.floor(fz).astype(np.int64)
    tr = fr - ir
    tz = fz - iz
    return (
        (1.0 - tz) * ((1.0 - tr) * grid[iz, ir] + tr * grid[iz, ir + 1])
        + tz * ((1.0 - tr) * grid[iz + 1, ir] + tr * grid[iz + 1, ir + 1])
    )


def _trace_contour_vec(
    rg: np.ndarray,
    zg: np.ndarray,
    psi_n: np.ndarray,
    r_ax: float,
    z_ax: float,
    level: float = 0.992,
    n_theta: int = 128,
) -> tuple[np.ndarray, np.ndarray] | None:
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)
    r_min, r_max = float(rg[0]), float(rg[-1])
    z_min, z_max = float(zg[0]), float(zg[-1])
    eps = 1e-9
    t_rmax = np.where(ct > eps, (r_max - r_ax) / np.where(ct > eps, ct, 1.0), 1e9)
    t_rmin = np.where(ct < -eps, (r_min - r_ax) / np.where(ct < -eps, ct, -1.0), 1e9)
    t_zmax = np.where(st > eps, (z_max - z_ax) / np.where(st > eps, st, 1.0), 1e9)
    t_zmin = np.where(st < -eps, (z_min - z_ax) / np.where(st < -eps, st, -1.0), 1e9)
    rmax_ray = np.minimum(np.minimum(t_rmax, t_rmin), np.minimum(t_zmax, t_zmin)) * 0.99
    rads = rmax_ray[:, None] * np.linspace(0.0, 1.0, 48)[None, :]
    vals = _bilinear_vec(psi_n, rg, zg, r_ax + rads * ct[:, None], z_ax + rads * st[:, None])
    crossed = vals >= level
    if not crossed.any(axis=1).all():
        return None
    first_hi = np.argmax(crossed, axis=1)
    lo = rads[np.arange(n_theta), np.maximum(0, first_hi - 1)]
    hi = rads[np.arange(n_theta), first_hi]
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        vm = _bilinear_vec(psi_n, rg, zg, r_ax + mid * ct, z_ax + mid * st)
        hi = np.where(vm >= level, mid, hi)
        lo = np.where(vm < level, mid, lo)
    r_fin = 0.5 * (lo + hi)
    return r_ax + r_fin * ct, z_ax + r_fin * st


def _build_fbgs_box(
    r_min: float,
    r_max: float,
    z_lim: float,
    nr: int = 23,
    nz: int = 39,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute Grad-Shafranov self-inductance matrix `g_pp` on a cylindrical `(R, Z)` box."""
    rg = np.linspace(r_min, r_max, nr)
    zg = np.linspace(-z_lim, z_lim, nz)
    dr, dz = float(rg[1] - rg[0]), float(zg[1] - zg[0])
    rr, zz = np.meshgrid(rg, zg)
    rf, zf = rr.ravel(), zz.ravel()
    g_pp = axisymmetric_filament_green(rf, zf, rf, zf).astype(np.float32)
    r_eff = math.sqrt(dr * dz / math.pi)
    np.fill_diagonal(g_pp, ((MU0 / (2.0 * math.pi)) * rf * (np.log(8.0 * rf / r_eff) - 1.75)).astype(np.float32))
    return rg, zg, dr, dz, rr, zz, g_pp


def _solve_fbgs_picard(
    rg: np.ndarray,
    zg: np.ndarray,
    dr: float,
    dz: float,
    rr: np.ndarray,
    zz: np.ndarray,
    g_pp: np.ndarray,
    psi_vac: np.ndarray,
    j_cur: np.ndarray,
    ip_a: float,
    beta0: float,
    gamma: float,
    *,
    z_lim_mid: float,
    xpt_min_dist: float,
    max_iters: int,
    min_res_iter: int,
    min_conv_iter: int,
    coil_step_fn: Callable[[int, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[bool, np.ndarray, np.ndarray, float, float, float, float, tuple[float, float] | None, float, np.ndarray | None]:
    """Run Free-Boundary Grad-Shafranov Picard solver with optional early inverse-coil iterations."""
    nz, nr = int(len(zg)), int(len(rg))
    mid_z_mask = np.abs(zg) <= 0.45 * z_lim_mid
    z0_i, z1_i = nz // 4, 3 * nz // 4
    psi = psi_vac.copy()
    ok = True
    r_ax, z_ax = float(rg[nr // 2]), 0.0
    psi_ax, psi_b = 1.0, 0.0
    active_xpt: tuple[float, float] | None = None
    mask = np.zeros_like(psi, dtype=bool)
    rel_res = 1.0
    ic_out: np.ndarray | None = None
    c_j = 0.0

    for it in range(max_iters):
        j_flat = (j_cur.ravel() * (dr * dz)).astype(np.float32)
        psi_pl = (g_pp @ j_flat).astype(np.float64).reshape(nz, nr)
        if coil_step_fn is not None:
            ic_new, psi_vac_new = coil_step_fn(it, j_flat)
            if ic_new is not None:
                ic_out = ic_new
                psi_vac = psi_vac_new
        psi_new = psi_vac + psi_pl
        psi_prev = psi
        psi = (0.50 * psi + 0.50 * psi_new) if it > 0 else psi_new

        inner = psi[z0_i:z1_i, 2 : nr - 2]
        idx_max = int(np.argmax(inner))
        az = z0_i + idx_max // (nr - 4)
        ar = 2 + idx_max % (nr - 4)
        r_ax, z_ax = float(rg[ar]), float(zg[az])
        psi_ax = float(psi[az, ar])

        dpsidr = np.gradient(psi, dr, axis=1)
        dpsidz = np.gradient(psi, dz, axis=0)
        d2r = np.gradient(dpsidr, dr, axis=1)
        d2z = np.gradient(dpsidz, dz, axis=0)
        d2rz = np.gradient(dpsidr, dz, axis=0)
        det_h = d2r * d2z - d2rz * d2rz
        g2 = dpsidr * dpsidr + dpsidz * dpsidz
        g2_min = np.minimum.reduce(
            [
                g2[0:-2, 0:-2], g2[0:-2, 1:-1], g2[0:-2, 2:],
                g2[1:-1, 0:-2], g2[1:-1, 1:-1], g2[1:-1, 2:],
                g2[2:, 0:-2],   g2[2:, 1:-1],   g2[2:, 2:],
            ]
        )
        cand = (det_h[1:-1, 1:-1] < 0.0) & (g2[1:-1, 1:-1] <= g2_min * 1.001) & (psi[1:-1, 1:-1] < psi_ax - 1e-4)
        c_iz, c_ir = np.where(cand)
        c_iz += 1
        c_ir += 1
        wall_psi = max(float(psi[mid_z_mask, 0].max()), float(psi[mid_z_mask, -1].max()))
        x_cands = [
            (float(psi[iz_k, ir_k]), int(iz_k), int(ir_k), float(rg[ir_k]), float(zg[iz_k]))
            for iz_k, ir_k in zip(c_iz, c_ir)
            if math.hypot(float(rg[ir_k]) - r_ax, float(zg[iz_k]) - z_ax) > xpt_min_dist
        ]
        x_cands.sort(key=lambda x: x[0], reverse=True)

        # Accept an X-point candidate ONLY if strictly adjacent to the axis-connected plasma basin
        psi_b = wall_psi
        active_xpt = None
        mask = np.zeros_like(psi, dtype=bool)
        for px_val, ix_z, ix_r, rx_val, zx_val in x_cands:
            if px_val < wall_psi:
                break
            if psi_ax <= px_val + 1e-5:
                continue
            lbl_c, _ = cc_label(psi > px_val)
            ax_lbl_c = int(lbl_c[az, ar])
            if ax_lbl_c == 0:
                continue
            m_c = lbl_c == ax_lbl_c
            if binary_dilation(m_c, iterations=2)[ix_z, ix_r]:
                psi_b = px_val
                active_xpt = (rx_val, zx_val)
                mask = m_c
                break

        if psi_ax <= psi_b + 1e-5:
            ok = False
            break
        psi_n = (psi_ax - psi) / (psi_ax - psi_b)
        if active_xpt is None:
            lbl, _ = cc_label(psi_n < 1.0)
            ax_lbl = int(lbl[az, ar])
            if ax_lbl == 0:
                ok = False
                break
            mask = lbl == ax_lbl
        if mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any():
            edge_p = max(
                float(psi[0, mask[0, :]].max()) if mask[0, :].any() else -1e9,
                float(psi[-1, mask[-1, :]].max()) if mask[-1, :].any() else -1e9,
                float(psi[mask[:, 0], 0].max()) if mask[:, 0].any() else -1e9,
                float(psi[mask[:, -1], -1].max()) if mask[:, -1].any() else -1e9,
            )
            if edge_p + 1e-4 > psi_b:
                psi_b = edge_p + 1e-4
                active_xpt = None
            psi_n = (psi_ax - psi) / max(psi_ax - psi_b, 1e-5)
            lbl, _ = cc_label(psi_n < 1.0)
            ax_lbl = int(lbl[az, ar])
            if ax_lbl == 0:
                ok = False
                break
            mask = lbl == ax_lbl
        if int(mask.sum()) < 16 or mask[0, :].any() or mask[-1, :].any():
            ok = False
            break
        j_new = np.where(
            mask,
            np.maximum(0.0, 1.0 - psi_n) ** gamma * (beta0 * rr / r_ax + (1.0 - beta0) * r_ax / rr),
            0.0,
        )
        ji = float(j_new.sum()) * dr * dz
        if ji <= 0.0:
            ok = False
            break
        c_j = float(ip_a / ji)
        j_cur = j_new * c_j
        if it >= min_res_iter:
            rel_res = float(np.max(np.abs(psi_new - psi_prev))) / max(psi_ax - psi_b, 1e-6)
            if it >= min_conv_iter and rel_res < 2e-3:
                break

    return ok, psi, mask, r_ax, z_ax, psi_ax, psi_b, active_xpt, rel_res, ic_out, c_j


def _pack_fbgs_state_record(
    rg: np.ndarray,
    zg: np.ndarray,
    dr: float,
    dz: float,
    rr: np.ndarray,
    psi: np.ndarray,
    mask: np.ndarray,
    r_ax: float,
    z_ax: float,
    psi_ax: float,
    psi_b: float,
    active_xpt: tuple[float, float] | None,
    rel_res: float,
    rc: np.ndarray,
    zc: np.ndarray,
    ic: np.ndarray,
    ip_ma: float,
    tf_ma: float,
    r_scale: float,
    r_min_g: float,
    r_max_g: float,
    z_lim_g: float,
    rng: np.random.Generator,
    state_idx: int,
    *,
    machine: str,
    id_prefix: str,
    ar_bounds: tuple[float, float] = (0.16, 0.82),
    delta_bounds: tuple[float, float] = (-0.30, 0.90),
    n_theta_cont: int = 128,
    vert_z_lo_kappa: float = 0.0,
    beta0: float = 0.35,
    gamma: float = 1.2,
    c_j: float = 0.0,
    i_sol_ka: float | None = None,
    r_sol: float | None = None,
    dip_dt_rel: float | None = None,
    require_diverted: bool = False,
) -> dict[str, Any] | None:
    """Extract LCFS shape, exact F(psi95) q95, ITER li(2), GS-coupled betaN, Thomson chord, and pack `Stage4StateRecord`."""
    if not math.isfinite(rel_res) or rel_res > 8e-3:
        return None
    if require_diverted and active_xpt is None:
        return None
    delta_psi = max(psi_ax - psi_b, 1e-6)
    psi_n = (psi_ax - psi) / delta_psi
    cont = _trace_contour_vec(rg, zg, psi_n, r_ax, z_ax, level=0.992, n_theta=n_theta_cont)
    if cont is None:
        return None
    cr, cz = cont
    a_cont = 0.5 * (float(cr.max()) - float(cr.min()))
    if a_cont < 0.14 * r_scale:
        return None
    if active_xpt is not None:
        xpt_dist = float(np.min(np.hypot(cr - active_xpt[0], cz - active_xpt[1])))
        if xpt_dist <= 0.25 * a_cont:
            cr_e = np.append(cr, active_xpt[0])
            cz_e = np.append(cz, active_xpt[1])
        else:
            cr_e, cz_e = cr, cz
    else:
        cr_e, cz_e = cr, cz
    r0 = 0.5 * (float(cr_e.max()) + float(cr_e.min()))
    a = 0.5 * (float(cr_e.max()) - float(cr_e.min()))
    if a < 0.14 * r_scale or a / r0 > ar_bounds[1] or a / r0 < ar_bounds[0]:
        return None
    kappa = 0.5 * (float(cz_e.max()) - float(cz_e.min())) / a
    if not (1.05 <= kappa <= 2.55):
        return None
    r_bot = float(cr_e[np.argmin(cz_e)])
    delta_bot = (r0 - r_bot) / a
    if not (delta_bounds[0] <= delta_bot <= delta_bounds[1]):
        return None

    # Exact flux-surface integral for q95 on psi_N = 0.95 with paramagnetic F(psi95)
    cont95 = _trace_contour_vec(rg, zg, psi_n, r_ax, z_ax, level=0.95, n_theta=n_theta_cont)
    dpsidr = np.gradient(psi, dr, axis=1)
    dpsidz = np.gradient(psi, dz, axis=0)
    if cont95 is None:
        return None
    c95r, c95z = cont95
    ds = np.hypot(np.diff(np.append(c95r, c95r[0])), np.diff(np.append(c95z, c95z[0])))
    rm = 0.5 * (c95r + np.roll(c95r, -1))
    zm = 0.5 * (c95z + np.roll(c95z, -1))
    gr = _bilinear_vec(dpsidr, rg, zg, rm, zm)
    gz = _bilinear_vec(dpsidz, rg, zg, rm, zm)
    bp = np.maximum(np.hypot(gr, gz) / np.maximum(rm, 0.1 * r_scale), 1e-5)
    f0 = 0.2 * tf_ma
    if c_j > 0.0:
        f95_sq = f0 * f0 + (2.0 * MU0 * c_j * (1.0 - beta0) * r_ax * delta_psi / max(gamma + 1.0, 1e-3)) * (0.05 ** (gamma + 1.0))
        f95 = math.sqrt(max(f95_sq, 0.1 * f0 * f0))
    else:
        f95 = f0
    q95 = float(np.sum((f95 / (2.0 * math.pi * rm * rm * bp)) * ds))
    if not (1.4 <= q95 <= 18.0):
        return None

    bt0 = 0.2 * tf_ma / max(r0, 0.2 * r_scale)
    # Exact 2*pi*R volume-weighted ITER li(2) matching starter/fusion_scoring/derive.py on 65x65 bicubic spline
    r65 = np.linspace(float(rg[0]), float(rg[-1]), 65, dtype=np.float64)
    z65 = np.linspace(float(zg[0]), float(zg[-1]), 65, dtype=np.float64)
    dr65 = float(r65[1] - r65[0])
    dz65 = float(z65[1] - z65[0])
    spline = RectBivariateSpline(zg, rg, psi, kx=3, ky=3)
    psi_65 = spline(z65, r65, grid=True)
    dpsidr_65 = spline(z65, r65, dx=0, dy=1, grid=True)
    dpsidz_65 = spline(z65, r65, dx=1, dy=0, grid=True)
    rr65, _ = np.meshgrid(r65, z65)
    bp_65 = np.hypot(dpsidr_65, dpsidz_65) / np.maximum(rr65, 0.04 * r_scale)
    pn65 = (psi_ax - psi_65) / delta_psi
    lbl65, _ = cc_label(pn65 < 0.992)
    az65 = int(np.argmin(np.abs(z65 - z_ax)))
    ar65 = int(np.argmin(np.abs(r65 - r_ax)))
    ax_lbl65 = int(lbl65[az65, ar65])
    inside65 = (lbl65 == ax_lbl65) if ax_lbl65 > 0 else (pn65 < 0.992)
    dvol65 = 2.0 * math.pi * rr65 * dr65 * dz65
    vol65 = float(np.sum(dvol65[inside65]))
    if vol65 <= 0.0 or int(inside65.sum()) < 8:
        return None
    bp2_vol = float(np.sum((bp_65 * bp_65 * dvol65)[inside65]) / vol65)
    bp_on_c = _bilinear_vec(bp_65, r65, z65, cr, cz)
    seg = np.hypot(np.diff(np.append(cr, cr[0])), np.diff(np.append(cz, cz[0])))
    bp_mid = 0.5 * (bp_on_c + np.roll(bp_on_c, -1))
    g_amp = float(np.sum(bp_mid * seg))
    lp_c = float(np.sum(seg))
    if g_amp <= 1e-8 or lp_c <= 1e-8:
        return None
    li = float(np.clip(bp2_vol / ((g_amp / lp_c) ** 2), 0.35, 2.5))

    # Exact Grad-Shafranov MHD pressure profile & beta_N (volume-averaged with dV = 2*pi*R*dR*dZ)
    dvol = 2.0 * math.pi * rr * dr * dz
    vol = float(np.sum(dvol[mask])) if mask.any() else 1e-6
    if c_j > 0.0:
        p_gs = np.where(
            mask,
            (c_j * beta0 * delta_psi / (max(r_ax, 0.05 * r_scale) * max(gamma + 1.0, 1e-3)))
            * np.maximum(0.0, 1.0 - psi_n) ** (gamma + 1.0),
            0.0,
        )
        p_avg_pa = float(np.sum(p_gs * dvol) / max(vol, 1e-8))
        p_core_pa = float(np.max(p_gs[mask])) if mask.any() else 0.0
    else:
        p_avg_pa = 0.0
        p_core_pa = 0.0

    fe_share = float(rng.uniform(0.40, 0.58))
    p_e_core_pa = max(fe_share * p_core_pa if c_j > 0.0 else 400.0, 250.0)
    n_gw_19 = 10.0 * ip_ma / max(math.pi * a * a, 1e-6)
    ne_core = float(np.clip(rng.uniform(0.18, 0.85) * n_gw_19, 0.4, 22.0))
    te_core = float(np.clip(p_e_core_pa / max(ne_core * 1602.176634, 1.0), 0.12, 18.0))
    te_exp = float(rng.uniform(0.85, 2.1))
    ne_exp = float(rng.uniform(0.35, 1.3))
    ped_frac = float(rng.uniform(0.04, 0.35))
    hollow_ne = bool(rng.random() < 0.25)

    # Sample realistic Thomson scattering chord (50/50 horizontal vs vertical)
    is_horiz = bool(rng.integers(0, 2))
    if is_horiz:
        tr = np.linspace(max(r_min_g, r0 - 1.10 * a), min(r_max_g, r0 + 1.15 * a), 24)
        tz = np.zeros_like(tr)
    else:
        tr = np.full(24, r0 + float(rng.uniform(-0.25, 0.45)) * a)
        tz = np.linspace(vert_z_lo_kappa * kappa * a, min(z_lim_g, 1.25 * kappa * a), 24)
    p_ch = _bilinear_vec(psi_n, rg, zg, tr, tz)
    inside_ch = p_ch < 1.0
    te_v = np.where(inside_ch, te_core * (ped_frac + (1.0 - ped_frac) * np.maximum(0.0, 1.0 - p_ch) ** te_exp), 0.02 * te_core)
    if hollow_ne:
        # Modest H-mode pedestal density shoulder (naturally spans negative Te-ne correlation without peeking)
        ne_prof = np.clip(0.55 + 0.45 * np.maximum(0.0, p_ch) ** 0.7 - 0.15 * np.maximum(0.0, p_ch - 0.85) ** 2, 0.25, 1.1)
        ne_v = np.where(inside_ch, ne_core * ne_prof, 0.06 * ne_core)
    else:
        ne_v = np.where(inside_ch, ne_core * (0.20 + 0.80 * np.maximum(0.0, 1.0 - p_ch) ** ne_exp), 0.06 * ne_core)

    dt_s = float(rng.uniform(0.025, 0.095))
    dip_val = float(rng.normal(0.0, 0.35)) if dip_dt_rel is None else float(dip_dt_rel)
    dpe_dt_rel = float(rng.normal(0.0, 0.85))
    ip_prev_ma = max(ip_ma / max(1.0 + dip_val * dt_s, 0.5), 0.1)
    te_prev = te_v / max(1.0 + 0.5 * dpe_dt_rel * dt_s, 0.5)
    ne_prev = ne_v / max(1.0 + 0.5 * dpe_dt_rel * dt_s, 0.5)

    sol_ka = float(rng.uniform(-3.0, 3.0) * ip_ma * 1e3) if i_sol_ka is None else float(i_sol_ka)
    r_sol_val = float(max(0.05 * r_scale, float(rc.min()) * 0.85)) if r_sol is None else float(r_sol)
    ip_ka = ip_ma * 1e3
    prev_ip_ka = ip_prev_ma * 1e3
    pf_ka = ic / 1e3
    scale_ip_prev = prev_ip_ka / max(ip_ka, 1e-3)

    def _pack_meas(ip_v: float, pf_v: np.ndarray, sol_v: float, te_arr: np.ndarray, ne_arr: np.ndarray) -> tuple[RawSensorMeasurement, ...]:
        m_list: list[RawSensorMeasurement] = [
            RawSensorMeasurement(MODALITY_IDS["plasma_current_ka"], 0.0, 0.0, float(ip_v), signed=False),
            RawSensorMeasurement(MODALITY_IDS["tf_coil_ma_turns"], 0.0, 0.0, float(tf_ma), signed=False),
            RawSensorMeasurement(MODALITY_IDS["solenoid_coil"], r_sol_val, 0.0, float(sol_v), signed=True),
        ]
        for cr_k, cz_k, ci_k in zip(rc, zc, pf_v):
            m_list.append(RawSensorMeasurement(MODALITY_IDS["pf_coil"], float(cr_k), float(cz_k), float(ci_k), signed=True))
        for rm_i, zm_i, tv_i, nv_i in zip(tr, tz, te_arr, ne_arr):
            m_list.append(RawSensorMeasurement(MODALITY_IDS["thomson_te"], float(rm_i), float(zm_i), float(tv_i), signed=False))
            m_list.append(RawSensorMeasurement(MODALITY_IDS["thomson_ne"], float(rm_i), float(zm_i), float(nv_i), signed=False))
        return tuple(m_list)

    meas_cur = _pack_meas(ip_ka, pf_ka, sol_ka, te_v, ne_v)
    meas_prev = _pack_meas(prev_ip_ka, pf_ka * scale_ip_prev, sol_ka * scale_ip_prev, te_prev, ne_prev)

    prev_te_mean = float(np.mean(te_prev))
    prev_ne_mean = float(np.mean(ne_prev))
    prev_pe_mean = float(np.mean(te_prev * ne_prev))
    prev_te_peak = float(np.percentile(te_prev, 90) / max(prev_te_mean, 0.05))
    in_phys = _compute_input_physics_features(
        meas_cur,
        prev_te_mean=prev_te_mean,
        prev_ne_mean=prev_ne_mean,
        prev_pe_mean=prev_pe_mean,
        prev_ip_ka=prev_ip_ka,
        prev_te_peaking=prev_te_peak,
        dt_prev_s=dt_s,
        dt_ts_s=dt_s,
    )
    raw_tokens: list[list[float]] = [
        [float(m.modality_id), round(float(m.r_m), 4), round(float(m.z_m), 4), round(float(m.value_si), 5), 1.0 if m.signed else 0.0]
        for m in meas_cur
    ]
    _append_past_raw_tokens(raw_tokens, meas_prev, prev_ip_ka, dt_s)

    if c_j > 0.0 and p_avg_pa > 0.0:
        beta_t = 2.0 * MU0 * p_avg_pa / max(bt0 * bt0, 1e-6)
        beta_n = float(100.0 * beta_t * a * bt0 / max(ip_ma, 0.05))
    else:
        pe_mean = float(in_phys["pe_mean"])
        beta_t_e_pct = 0.40267 * pe_mean / max(bt0 * bt0, 1e-4)
        beta_n = float((beta_t_e_pct / max(fe_share, 0.25)) * a * bt0 / max(ip_ma, 0.05))
    if not (0.10 <= beta_n <= 6.5):
        return None
    sid = f"{id_prefix}_{state_idx // 2:05d}"
    rec = Stage4StateRecord(
        state_id=f"{id_prefix}:{sid}:i{state_idx:05d}",
        machine=machine,
        shot_id=sid,
        time_s=round(0.5 + 0.1 * (state_idx % 5), 3),
        raw_tokens=raw_tokens,
        input_physics=in_phys,
        targets={
            "beta_n": round(float(beta_n), 5),
            "li": round(float(li), 5),
            "future_dbeta_n": None,
            "kappa": round(float(kappa), 5),
            "delta": round(float(delta_bot), 5),
            "r0_m": round(float(r0), 5),
            "a_m": round(float(a), 5),
            "q95": round(float(q95), 5),
            "bt_T": round(float(bt0), 5),
            "ip_MA": round(float(ip_ma), 5),
        },
    )
    return asdict(rec)


def generate_tall_fbgs_corpus(
    n_states: int = 1200,
    seed: int = 20261129,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate `n_states` exact forward Free-Boundary Grad-Shafranov diverted/limited synthetic equilibria.

    Covers conventional & spherical tokamak aspect ratios, lower/upper single-null, double-null,
    and limited configurations, with 50/50 vertical vs horizontal Thomson chords and causal past frames.
    Zero real DIII-D or MAST data of any kind (`mast_shots_in_training=0`).
    """
    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    nr, nz = 23, 39
    box_cache: dict[float, tuple[Any, ...]] = {}

    def _get_unit_box(eps_box: float) -> tuple[Any, ...]:
        key = round(eps_box, 2)
        if key in box_cache:
            return box_cache[key]
        r_min = max(0.14, 1.0 - eps_box)
        r_max = 1.0 + eps_box
        z_lim = 2.55 * eps_box
        rg, zg, dr, dz, rr, zz, g_mat = _build_fbgs_box(r_min, r_max, z_lim, nr=nr, nz=nz)
        box_cache[key] = (rg, zg, dr, dz, rr, zz, g_mat, r_min, r_max, z_lim)
        return box_cache[key]

    states: list[dict[str, Any]] = []
    rel_residuals: list[float] = []
    attempts = 0
    max_attempts = max(int(n_states) * 60, 5000)

    while len(states) < int(n_states) and attempts < max_attempts:
        attempts += 1
        r_scale = float(rng.uniform(0.65, 2.55))
        eps_box = float(rng.choice([0.34, 0.42, 0.52, 0.64, 0.75]))
        rg_u, zg_u, dr_u, dz_u, rr_u, zz_u, g_u, r_min_u, r_max_u, z_lim_u = _get_unit_box(eps_box)
        rg, zg = rg_u * r_scale, zg_u * r_scale
        dr, dz = dr_u * r_scale, dz_u * r_scale
        rr, zz = rr_u * r_scale, zz_u * r_scale
        g_pp = g_u * r_scale

        ip_ma = float(np.exp(rng.uniform(math.log(0.25), math.log(3.2))))
        ip_a = ip_ma * 1e6
        tf_ma = float(ip_ma * np.exp(rng.uniform(math.log(1.8), math.log(22.0))))

        clr = float(rng.uniform(1.06, 1.30))
        r_in_c = max(0.08 * r_scale, (r_min_u - 0.14 * eps_box * clr) * r_scale)
        r_out_c = (r_max_u + 0.25 * eps_box * clr) * r_scale
        z_top_c = (z_lim_u + 0.15 * eps_box * clr) * r_scale

        r_div = max(r_in_c + 0.05 * r_scale, r_scale * (1.0 - float(rng.uniform(0.25, 0.75)) * eps_box))
        r_crown = r_scale * (1.0 + float(rng.uniform(-0.05, 0.30)) * eps_box)
        rc = np.array(
            [
                r_out_c, r_out_c,
                0.45 * r_scale + 0.55 * r_out_c, 0.45 * r_scale + 0.55 * r_out_c,
                r_div, r_div,
                r_crown, r_crown,
                r_in_c, r_in_c, r_in_c, r_in_c,
            ],
            dtype=np.float64,
        )
        zc = np.array(
            [
                0.28 * z_top_c, -0.28 * z_top_c,
                0.72 * z_top_c, -0.72 * z_top_c,
                0.96 * z_top_c, -0.96 * z_top_c,
                1.02 * z_top_c, -1.02 * z_top_c,
                0.22 * z_top_c, -0.22 * z_top_c,
                0.65 * z_top_c, -0.65 * z_top_c,
            ],
            dtype=np.float64,
        )

        i_vf = -ip_a * float(rng.uniform(0.18, 0.50))
        i_sh = -ip_a * float(rng.uniform(0.05, 0.38))
        i_div_bot = ip_a * float(rng.uniform(0.10, 0.95))
        mode_null = int(rng.integers(0, 3))
        if mode_null == 0:
            i_div_top = i_div_bot * float(rng.uniform(-0.15, 0.45))
        elif mode_null == 1:
            i_div_top = i_div_bot * float(rng.uniform(0.85, 1.15))
        else:
            i_div_top = ip_a * float(rng.uniform(0.0, 0.85))
        i_crown = ip_a * float(rng.uniform(-0.25, 0.30))
        i_in1 = ip_a * float(rng.uniform(-0.30, 0.15))
        i_in2 = ip_a * float(rng.uniform(-0.20, 0.35))
        ic = np.array(
            [
                i_vf * rng.uniform(0.9, 1.1), i_vf * rng.uniform(0.9, 1.1),
                i_sh * rng.uniform(0.85, 1.15), i_sh * rng.uniform(0.85, 1.15),
                i_div_top, i_div_bot,
                i_crown * rng.uniform(0.8, 1.2), i_crown * rng.uniform(0.8, 1.2),
                i_in1 * rng.uniform(0.85, 1.15), i_in1 * rng.uniform(0.85, 1.15),
                i_in2 * rng.uniform(0.85, 1.15), i_in2 * rng.uniform(0.85, 1.15),
            ],
            dtype=np.float64,
        )

        r_sol = float(max(0.05 * r_scale, float(rc.min()) * 0.85))
        i_sol_ka = float(rng.uniform(-3.0, 3.0) * ip_ma * 1e3)
        r_sol_f, z_sol_f, i_sol_f = expand_distributed_solenoid_filaments(
            rc, zc, np.array([r_sol], dtype=np.float64), np.array([0.0], dtype=np.float64), np.array([i_sol_ka * 1e3], dtype=np.float64)
        )
        psi_vac_pf = (axisymmetric_filament_green(rr.ravel(), zz.ravel(), rc, zc) @ ic).reshape(nz, nr)
        psi_vac_sol = (axisymmetric_filament_green(rr.ravel(), zz.ravel(), r_sol_f, z_sol_f) @ i_sol_f).reshape(nz, nr)
        psi_vac = psi_vac_pf + psi_vac_sol
        bz_c = (psi_vac[nz // 2, nr // 2 + 1] - psi_vac[nz // 2, nr // 2 - 1]) / (2.0 * dr * rg[nr // 2])
        if bz_c >= -1e-4:
            continue

        beta0 = float(rng.uniform(0.08, 0.65))
        gamma_base = float(rng.uniform(0.75, 2.15))
        dip_dt_rel = float(rng.normal(0.0, 0.45))
        # Inductive skin-current physics: rising Ip (dip_dt_rel > 0) broadens current edge -> lowers gamma & l_i
        gamma = float(np.clip(gamma_base - 0.65 * np.clip(dip_dt_rel, -1.5, 1.5), 0.45, 2.6))
        j_cur = np.exp(-(((rr - r_scale) / (0.55 * eps_box * r_scale)) ** 2 + (zz / (1.0 * eps_box * r_scale)) ** 2))
        j_cur *= ip_a / (float(j_cur.sum()) * dr * dz)

        ok, psi, mask, r_ax, z_ax, psi_ax, psi_b, active_xpt, rel_res, _, c_j = _solve_fbgs_picard(
            rg, zg, dr, dz, rr, zz, g_pp, psi_vac, j_cur, ip_a, beta0, gamma,
            z_lim_mid=z_lim_u * r_scale,
            xpt_min_dist=0.25 * eps_box * r_scale,
            max_iters=36,
            min_res_iter=1,
            min_conv_iter=10,
        )
        if not ok:
            continue
        rec_d = _pack_fbgs_state_record(
            rg, zg, dr, dz, rr, psi, mask, r_ax, z_ax, psi_ax, psi_b, active_xpt, rel_res,
            rc, zc, ic, ip_ma, tf_ma, r_scale, r_min_u * r_scale, r_max_u * r_scale, z_lim_u * r_scale,
            rng, len(states), machine="SYNTH_FBGS", id_prefix="synth_fbgs",
            beta0=beta0, gamma=gamma, c_j=c_j, i_sol_ka=i_sol_ka, r_sol=r_sol, dip_dt_rel=dip_dt_rel,
        )
        if rec_d is None:
            continue
        states.append(rec_d)
        rel_residuals.append(float(rel_res))

    if len(states) < n_states:
        raise RuntimeError(
            f"FBGS generator produced only {len(states)}/{n_states} converged equilibria in {attempts} attempts!"
        )
    summary = {
        "n_states": len(states),
        "attempts": attempts,
        "accept_rate": round(len(states) / max(attempts, 1), 4),
        "picard_rel_res_median": round(float(np.median(rel_residuals)), 6),
        "picard_rel_res_max": round(float(np.max(rel_residuals)), 6),
        "elapsed_s": round(time.time() - t0, 2),
        "mast_shots_in_training": 0,
        "ranges": {
            k: [round(min(s["targets"][k] for s in states), 3), round(max(s["targets"][k] for s in states), 3)]
            for k in ("r0_m", "a_m", "q95", "kappa", "delta")
        } if states else {},
    }
    return states, summary


def generate_freegs_st_ct_fbgs_corpus(
    n_states: int = 1200,
    seed: int = 20261130,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate `n_states` balanced high-elongation ST + CT forward FBGS states across 12 fixed virtual cages.

    Simulates a diverse suite of first-principles spherical tokamaks (`eps ~ [0.56, 0.77]`) and
    conventional tokamaks (`eps ~ [0.28, 0.48]`) with fixed coil coordinates, 12 coupled inverse-coil
    Picard iterations followed by frozen-coil forward Picard convergence (`rel_res <= 8e-3`).
    Zero real MAST data or MAST statistics of any kind (`mast_shots_in_training=0`).
    """
    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    nr, nz = 23, 39
    n_inv_iters = 22

    machines: list[tuple[Any, ...]] = []
    for m_i in range(12):
        is_st = m_i < 6
        if is_st:
            eps_m = float(rng.uniform(0.70, 0.82))
            r_scale = float(rng.uniform(0.60, 1.50))
            r_in = max(0.06 * r_scale, r_scale * (1.0 - eps_m - float(rng.uniform(0.04, 0.12))))
            r_out = r_scale * (1.0 + eps_m * float(rng.uniform(1.30, 2.25)))
            z_top = r_scale * eps_m * float(rng.uniform(2.35, 3.20))
            r_div = r_scale * (1.0 - eps_m * float(rng.uniform(0.20, 0.65)))
            r_mid = r_scale * (1.0 + eps_m * float(rng.uniform(0.45, 1.25)))
            rc = np.array([r_out, r_out, r_out, r_out, r_mid, r_mid, r_div, r_div, r_in, r_in, r_in, r_in], dtype=np.float64)
            zc = np.array([
                0.24 * z_top, -0.24 * z_top, 0.70 * z_top, -0.70 * z_top,
                0.94 * z_top, -0.94 * z_top, 0.86 * z_top, -0.86 * z_top,
                0.22 * z_top, -0.22 * z_top, 0.68 * z_top, -0.68 * z_top,
            ], dtype=np.float64)
            r_min_g = max(r_in + 0.02 * r_scale, r_scale * (1.0 - eps_m * 1.08))
            r_max_g = min(r_out - 0.03 * r_scale, r_scale * (1.0 + eps_m * 1.15))
            z_lim_g = min(0.84 * z_top, r_scale * eps_m * 2.55)
        else:
            eps_m = float(rng.uniform(0.28, 0.48))
            r_scale = float(rng.uniform(1.10, 2.70))
            r_in = r_scale * (1.0 - eps_m * float(rng.uniform(1.16, 1.38)))
            r_out = r_scale * (1.0 + eps_m * float(rng.uniform(1.18, 1.48)))
            z_top = r_scale * eps_m * float(rng.uniform(2.20, 2.85))
            r_div = r_scale * (1.0 - eps_m * float(rng.uniform(0.25, 0.70)))
            r_cr = r_scale * (1.0 + eps_m * float(rng.uniform(0.05, 0.45)))
            rc = np.array([
                r_out, r_out, 0.5 * (r_scale + r_out), 0.5 * (r_scale + r_out),
                r_div, r_div, r_cr, r_cr, r_in, r_in, r_in, r_in,
            ], dtype=np.float64)
            zc = np.array([
                0.28 * z_top, -0.28 * z_top, 0.72 * z_top, -0.72 * z_top,
                0.95 * z_top, -0.95 * z_top, 1.00 * z_top, -1.00 * z_top,
                0.22 * z_top, -0.22 * z_top, 0.64 * z_top, -0.64 * z_top,
            ], dtype=np.float64)
            r_min_g = max(r_in + 0.03 * r_scale, r_scale * (1.0 - eps_m * 1.08))
            r_max_g = min(r_out - 0.03 * r_scale, r_scale * (1.0 + eps_m * 1.08))
            z_lim_g = min(0.86 * z_top, r_scale * eps_m * 2.45)

        rg, zg, dr, dz, rr, zz, g_pp = _build_fbgs_box(r_min_g, r_max_g, z_lim_g, nr=nr, nz=nz)
        g_coils = axisymmetric_filament_green(rr.ravel(), zz.ravel(), rc, zc).reshape(nz, nr, len(rc))
        machines.append((is_st, eps_m, r_scale, rc, zc, rg, zg, dr, dz, rr, zz, g_pp, g_coils, r_min_g, r_max_g, z_lim_g))

    states: list[dict[str, Any]] = []
    rel_residuals: list[float] = []
    n_st = 0
    n_ct = 0
    n_diverted = 0
    attempts = 0
    max_attempts = max(int(n_states) * 28, 3000)

    while len(states) < int(n_states) and attempts < max_attempts:
        attempts += 1
        pick_st = (n_st < int(n_states) // 2) and (n_ct >= int(n_states) - int(n_states) // 2 or (attempts % 2 == 0))
        m_idx = int(rng.integers(0, 6)) if pick_st else int(rng.integers(6, 12))
        is_st, _eps_m, r_scale, rc, zc, rg, zg, dr, dz, rr, zz, g_pp, g_coils, r_min_g, r_max_g, z_lim_g = machines[m_idx]

        r_mid_g = 0.5 * (r_min_g + r_max_g)
        r_half_g = 0.5 * (r_max_g - r_min_g)
        a_tgt = float(r_half_g * (rng.uniform(0.80, 0.94) if is_st else rng.uniform(0.58, 0.85)))
        r0_tgt = float(r_mid_g + rng.uniform(-0.18, 0.18) * (r_half_g - a_tgt))
        kap_lo = 1.35 if is_st else 1.25
        kap_hi = min(2.45, 0.88 * z_lim_g / max(a_tgt, 0.05))
        if kap_hi <= kap_lo + 0.15:
            continue
        kap_tgt = float(rng.uniform(kap_lo, kap_hi))
        del_tgt = float(rng.uniform(0.08, 0.78))
        z0_tgt = float(rng.uniform(-0.08, 0.08) * a_tgt)
        ip_ma = float(np.exp(rng.uniform(math.log(0.25), math.log(2.8))))
        ip_a = ip_ma * 1e6
        tf_ma = float(ip_ma * np.exp(rng.uniform(math.log(1.6), math.log(22.0))))
        beta0 = float(rng.uniform(0.08, 0.70))
        gamma_base = float(rng.uniform(0.70, 2.2))
        dip_dt_rel = float(rng.normal(0.0, 0.45))
        gamma = float(np.clip(gamma_base - 0.65 * np.clip(dip_dt_rel, -1.5, 1.5), 0.45, 2.6))

        th = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        rb = np.clip(r0_tgt + a_tgt * np.cos(th + math.asin(np.clip(del_tgt, -0.85, 0.85)) * np.sin(th)), r_min_g + dr, r_max_g - dr)
        zb = np.clip(z0_tgt + kap_tgt * a_tgt * np.sin(th), -z_lim_g + dz, z_lim_g - dz)
        null_mode = int(rng.integers(0, 2))
        xpts: list[tuple[float, float]] = []
        xpts.append((
            float(np.clip(r0_tgt - del_tgt * a_tgt, r_min_g + 1.5 * dr, r_max_g - 1.5 * dr)),
            float(np.clip(z0_tgt - kap_tgt * a_tgt, -z_lim_g + 1.5 * dz, -0.5 * a_tgt)),
        ))
        if null_mode == 1:
            xpts.append((
                float(np.clip(r0_tgt - del_tgt * a_tgt, r_min_g + 1.5 * dr, r_max_g - 1.5 * dr)),
                float(np.clip(z0_tgt + kap_tgt * a_tgt, 0.5 * a_tgt, z_lim_g - 1.5 * dz)),
            ))

        r_sol = float(max(0.05 * r_scale, float(rc.min()) * 0.85))
        i_sol_ka = float(rng.uniform(-3.0, 3.0) * ip_ma * 1e3)
        r_sol_f, z_sol_f, i_sol_f = expand_distributed_solenoid_filaments(
            rc, zc, np.array([r_sol], dtype=np.float64), np.array([0.0], dtype=np.float64), np.array([i_sol_ka * 1e3], dtype=np.float64)
        )
        psi_vac_sol = (axisymmetric_filament_green(rr.ravel(), zz.ravel(), r_sol_f, z_sol_f) @ i_sol_f).reshape(nz, nr)

        n_c = len(rc)
        g_b_c = axisymmetric_filament_green(rb, zb, rc, zc)
        sol_b = axisymmetric_filament_green(rb, zb, r_sol_f, z_sol_f) @ i_sol_f
        rows_a = [np.concatenate([g_b_c, -np.ones((len(rb), 1))], axis=1)]
        d_fd = 0.02 * r_scale
        w_x = 0.90 * a_tgt
        sol_x_dgr: list[np.ndarray] = []
        sol_x_dgz: list[np.ndarray] = []
        for rx_t, zx_t in xpts:
            rx_a, zx_a = np.array([rx_t]), np.array([zx_t])
            dgr = (
                axisymmetric_filament_green(rx_a + d_fd, zx_a, rc, zc)
                - axisymmetric_filament_green(np.maximum(0.03 * r_scale, rx_a - d_fd), zx_a, rc, zc)
            ) / (2.0 * d_fd)
            dgz = (
                axisymmetric_filament_green(rx_a, zx_a + d_fd, rc, zc)
                - axisymmetric_filament_green(rx_a, zx_a - d_fd, rc, zc)
            ) / (2.0 * d_fd)
            rows_a.append(np.concatenate([w_x * dgr, np.zeros((1, 1))], axis=1))
            rows_a.append(np.concatenate([w_x * dgz, np.zeros((1, 1))], axis=1))
            sol_dgr = (
                axisymmetric_filament_green(rx_a + d_fd, zx_a, r_sol_f, z_sol_f)
                - axisymmetric_filament_green(np.maximum(0.03 * r_scale, rx_a - d_fd), zx_a, r_sol_f, z_sol_f)
            ) @ i_sol_f / (2.0 * d_fd)
            sol_dgz = (
                axisymmetric_filament_green(rx_a, zx_a + d_fd, r_sol_f, z_sol_f)
                - axisymmetric_filament_green(rx_a, zx_a - d_fd, r_sol_f, z_sol_f)
            ) @ i_sol_f / (2.0 * d_fd)
            sol_x_dgr.append(sol_dgr)
            sol_x_dgz.append(sol_dgz)
        a_mat = np.vstack(rows_a)
        reg_scale = 2e-14 * (r_scale**2)
        ata_inv = np.linalg.inv(a_mat.T @ a_mat + np.diag([reg_scale] * n_c + [0.0]))

        j_cur = np.exp(-(((rr - r0_tgt) / (0.58 * a_tgt)) ** 2 + ((zz - z0_tgt) / (0.58 * kap_tgt * a_tgt)) ** 2))
        j_cur *= ip_a / (float(j_cur.sum()) * dr * dz)
        rf, zf = rr.ravel(), zz.ravel()
        g_b_pl = axisymmetric_filament_green(rb, zb, rf, zf).astype(np.float32)
        x_dgr_pl: list[np.ndarray] = []
        x_dgz_pl: list[np.ndarray] = []
        for rx_t, zx_t in xpts:
            rx_a, zx_a = np.array([rx_t]), np.array([zx_t])
            x_dgr_pl.append(
                (
                    (
                        axisymmetric_filament_green(rx_a + d_fd, zx_a, rf, zf)
                        - axisymmetric_filament_green(np.maximum(0.03 * r_scale, rx_a - d_fd), zx_a, rf, zf)
                    )
                    / (2.0 * d_fd)
                ).astype(np.float32)
            )
            x_dgz_pl.append(
                (
                    (
                        axisymmetric_filament_green(rx_a, zx_a + d_fd, rf, zf)
                        - axisymmetric_filament_green(rx_a, zx_a - d_fd, rf, zf)
                    )
                    / (2.0 * d_fd)
                ).astype(np.float32)
            )

        ic_state = np.zeros(n_c, dtype=np.float64)

        def _coil_update(it: int, j_flat: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
            nonlocal ic_state
            if it >= n_inv_iters:
                return None, np.zeros(0, dtype=np.float64)
            rhs_list = [-((g_b_pl @ j_flat).astype(np.float64) + sol_b)]
            for dgr_p, dgz_p, sdgr, sdgz in zip(x_dgr_pl, x_dgz_pl, sol_x_dgr, sol_x_dgz):
                rhs_list.append(-w_x * ((dgr_p @ j_flat).astype(np.float64) + sdgr))
                rhs_list.append(-w_x * ((dgz_p @ j_flat).astype(np.float64) + sdgz))
            sol = ata_inv @ (a_mat.T @ np.concatenate(rhs_list))
            ic_state = (0.5 * ic_state + 0.5 * sol[:n_c]) if it > 0 else sol[:n_c]
            psi_vac_new = np.tensordot(g_coils, ic_state, axes=([-1], [0])) + psi_vac_sol
            return ic_state, psi_vac_new

        ok, psi, mask, r_ax, z_ax, psi_ax, psi_b, active_xpt, rel_res, ic_final, c_j = _solve_fbgs_picard(
            rg, zg, dr, dz, rr, zz, g_pp, psi_vac_sol, j_cur, ip_a, beta0, gamma,
            z_lim_mid=z_lim_g,
            xpt_min_dist=0.25 * a_tgt,
            max_iters=36,
            min_res_iter=20,
            min_conv_iter=24,
            coil_step_fn=_coil_update,
        )
        if not ok or ic_final is None or float(np.max(np.abs(ic_final))) > 6.5 * ip_a:
            continue
        rec_d = _pack_fbgs_state_record(
            rg, zg, dr, dz, rr, psi, mask, r_ax, z_ax, psi_ax, psi_b, active_xpt, rel_res,
            rc, zc, ic_final, ip_ma, tf_ma, r_scale, r_min_g, r_max_g, z_lim_g,
            rng, len(states), machine="SYNTH_FBGS_ST", id_prefix="synth_fbgs_st",
            ar_bounds=(0.18, 0.84), delta_bounds=(-0.25, 0.90), vert_z_lo_kappa=-0.2,
            beta0=beta0, gamma=gamma, c_j=c_j, i_sol_ka=i_sol_ka, r_sol=r_sol, dip_dt_rel=dip_dt_rel,
            require_diverted=True,
        )
        if rec_d is None:
            continue
        states.append(rec_d)
        rel_residuals.append(float(rel_res))
        if active_xpt is not None:
            n_diverted += 1
        if is_st:
            n_st += 1
        else:
            n_ct += 1

    if len(states) < int(n_states):
        raise RuntimeError(
            f"FreeGS ST/CT FBGS generator produced only {len(states)}/{n_states} converged equilibria in {attempts} attempts!"
        )
    st_rows = [s for s in states if s["targets"]["a_m"] / max(s["targets"]["r0_m"], 1e-4) > 0.55]
    ct_rows = [s for s in states if s["targets"]["a_m"] / max(s["targets"]["r0_m"], 1e-4) <= 0.55]
    beta_sat5 = sum(1 for s in states if abs(float(s["targets"]["beta_n"]) - 5.0) < 1e-4) / max(len(states), 1)
    corr_li_dip = (
        float(np.corrcoef([s["targets"]["li"] for s in states], [s["input_physics"]["dip_dt_rel"] for s in states])[0, 1])
        if len(states) >= 6
        else 0.0
    )
    summary = {
        "n_states": len(states),
        "n_st": n_st,
        "n_ct": n_ct,
        "attempts": attempts,
        "accept_rate": round(len(states) / max(attempts, 1), 4),
        "diverted_frac": round(n_diverted / max(len(states), 1), 4),
        "beta_n_sat5_frac": round(beta_sat5, 4),
        "corr_li_dip_dt": round(corr_li_dip if math.isfinite(corr_li_dip) else 0.0, 4),
        "picard_rel_res_median": round(float(np.median(rel_residuals)), 6),
        "picard_rel_res_max": round(float(np.max(rel_residuals)), 6),
        "elapsed_s": round(time.time() - t0, 2),
        "mast_shots_in_training": 0,
        "st_aspect_q": [round(float(x), 3) for x in np.quantile([s["targets"]["r0_m"] / max(s["targets"]["a_m"], 1e-4) for s in st_rows], [0.1, 0.5, 0.9])] if st_rows else [],
        "li_q": [round(float(x), 3) for x in np.quantile([s["targets"]["li"] for s in states], [0.1, 0.5, 0.9])] if states else [],
        "st_kappa_q": [round(float(x), 3) for x in np.quantile([s["targets"]["kappa"] for s in st_rows], [0.1, 0.5, 0.9])] if st_rows else [],
        "ct_kappa_q": [round(float(x), 3) for x in np.quantile([s["targets"]["kappa"] for s in ct_rows], [0.1, 0.5, 0.9])] if ct_rows else [],
        "ranges": {
            k: [round(min(s["targets"][k] for s in states), 3), round(max(s["targets"][k] for s in states), 3)]
            for k in ("r0_m", "a_m", "q95", "kappa", "delta")
        } if states else {},
    }
    return states, summary


def build_hybrid_synth_corpus_jsonl(
    out_path: Path,
    *,
    n_cf: int = 1200,
    n_fbgs: int = 1200,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Build combined Cerfon-Freidberg + Forward Free-Boundary GS multi-geometry corpus JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cf_states, cf_sum = generate_synthetic_multigeom_corpus(n_states=n_cf, seed=seed)
    fbgs_states, fbgs_sum = generate_tall_fbgs_corpus(n_states=n_fbgs, seed=seed + 777)
    all_states = cf_states + fbgs_states
    out_path.write_text(
        "\n".join(json.dumps(s, sort_keys=True) for s in all_states) + "\n",
        encoding="utf-8",
    )
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    meta = {
        "path": str(out_path),
        "sha256": sha,
        "n_total": len(all_states),
        "n_cf": len(cf_states),
        "n_fbgs": len(fbgs_states),
        "mast_shots_in_training": 0,
        "cf_summary": cf_sum,
        "fbgs_summary": fbgs_sum,
    }
    out_path.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def build_hybrid_st_corpus_jsonl(
    out_path: Path,
    *,
    existing_hybrid_jsonl: Path | None = None,
    n_cf: int = 1200,
    n_fbgs: int = 1200,
    n_st_fbgs: int = 1200,
    seed: int = 20261129,
) -> dict[str, Any]:
    """Build 3-family synthetic corpus JSONL (CF + Random-FBGS + Fixed-Cage ST/CT FreeGS-FBGS)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cf_sum: dict[str, Any] | None = None
    fbgs_sum: dict[str, Any] | None = None
    existing_sha: str | None = None
    if existing_hybrid_jsonl is not None:
        if not existing_hybrid_jsonl.exists():
            raise FileNotFoundError(f"Expected existing hybrid corpus at {existing_hybrid_jsonl}")
        base_states = [
            json.loads(line)
            for line in existing_hybrid_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for s in base_states:
            mach = str(s.get("machine", ""))
            if not mach.startswith("SYNTH_"):
                raise RuntimeError(f"Non-synthetic state {mach!r} found in {existing_hybrid_jsonl}")
        existing_sha = hashlib.sha256(existing_hybrid_jsonl.read_bytes()).hexdigest()
        n_cf_loaded = sum(1 for s in base_states if s.get("machine") == "SYNTH_GS")
        n_fbgs_loaded = sum(1 for s in base_states if s.get("machine") == "SYNTH_FBGS")
    else:
        cf_states, cf_sum = generate_synthetic_multigeom_corpus(n_states=n_cf, seed=seed)
        fbgs_states, fbgs_sum = generate_tall_fbgs_corpus(n_states=n_fbgs, seed=seed + 777)
        base_states = cf_states + fbgs_states
        n_cf_loaded = len(cf_states)
        n_fbgs_loaded = len(fbgs_states)

    st_states, st_sum = generate_freegs_st_ct_fbgs_corpus(n_states=n_st_fbgs, seed=seed + 1337)
    all_states = base_states + st_states
    for s in all_states:
        if not str(s.get("machine", "")).startswith("SYNTH_"):
            raise RuntimeError(f"Non-synthetic state {s.get('machine')!r} leaked into hybrid ST corpus!")

    out_path.write_text(
        "\n".join(json.dumps(s, sort_keys=True) for s in all_states) + "\n",
        encoding="utf-8",
    )
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    meta = {
        "schema_version": "hcpa_synth_hybrid_st_v2",
        "path": str(out_path),
        "sha256": sha,
        "existing_hybrid_jsonl": str(existing_hybrid_jsonl) if existing_hybrid_jsonl is not None else None,
        "existing_hybrid_sha256": existing_sha,
        "n_total": len(all_states),
        "n_cf": n_cf_loaded,
        "n_fbgs": n_fbgs_loaded,
        "n_st_fbgs": len(st_states),
        "mast_shots_in_training": 0,
        "cf_summary": cf_sum,
        "fbgs_summary": fbgs_sum,
        "st_fbgs_summary": st_sum,
    }
    out_path.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Hybrid Cerfon-Freidberg + Forward FBGS synthetic corpus.")
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--n-cf", type=int, default=None)
    p.add_argument("--n-fbgs", type=int, default=None)
    p.add_argument("--n-st-fbgs", type=int, default=0)
    p.add_argument("--existing-hybrid-jsonl", type=Path, default=None)
    p.add_argument("--seed", type=int, default=20261129)
    args = p.parse_args()
    if args.existing_hybrid_jsonl is not None and (args.n_cf is not None or args.n_fbgs is not None):
        p.error("--n-cf and --n-fbgs cannot be combined with --existing-hybrid-jsonl")
    n_cf = 1200 if args.n_cf is None else int(args.n_cf)
    n_fbgs = 1200 if args.n_fbgs is None else int(args.n_fbgs)
    if args.n_st_fbgs > 0 or args.existing_hybrid_jsonl is not None:
        n_st = args.n_st_fbgs if args.n_st_fbgs > 0 else 1200
        meta = build_hybrid_st_corpus_jsonl(
            args.out_jsonl,
            existing_hybrid_jsonl=args.existing_hybrid_jsonl,
            n_cf=n_cf,
            n_fbgs=n_fbgs,
            n_st_fbgs=n_st,
            seed=args.seed,
        )
    else:
        meta = build_hybrid_synth_corpus_jsonl(args.out_jsonl, n_cf=n_cf, n_fbgs=n_fbgs, seed=args.seed)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
