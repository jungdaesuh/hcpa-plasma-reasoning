"""Phase P2 First-Principles Multi-Geometry Synthetic Tokamak Equilibrium Generator.

Solves exact Cerfon-Freidberg (2010, Phys. Plasmas 17, 032502) analytic Grad-Shafranov
equilibria across universal tokamak geometries (spanning spherical to high-aspect-ratio
configurations with ZERO real MAST data or test statistics), inverts exact axisymmetric
circular-filament Biot-Savart Green's functions (`scipy.special.ellipk/ellipe`) for
self-consistent poloidal-field (PF) coil currents matching the LCFS flux contour, samples
dual-orientation Thomson chords (vertical and midplane horizontal) directly on the solved
2D normalized flux map `psi_N(R, Z)`, and emits schema-identical `Stage4StateRecord`
dictionaries via `_compute_input_physics_features` and `_append_past_raw_tokens`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import ellipe, ellipk

from hcpa.stage3b_data import MODALITY_IDS, RawSensorMeasurement
from hcpa.stage4_data import (
    Stage4StateRecord,
    _append_past_raw_tokens,
    _compute_input_physics_features,
    _compute_lcfs_shape,
)

MU0: float = 4.0e-7 * math.pi  # H / m
EV_TO_J: float = 1.602176634e-19


def _cf_basis_and_derivs(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the 7 Cerfon-Freidberg homogeneous GS basis functions and partial derivatives.

    Returns `(psi, psi_x, psi_y, psi_xx, psi_yy)` each of shape `(*x.shape, 7)`.
    Every basis function satisfies `Delta* psi_j = psi_xx - (1/x)*psi_x + psi_yy == 0` identically.
    """
    x2 = x * x
    x3 = x2 * x
    x4 = x2 * x2
    x5 = x4 * x
    x6 = x4 * x2
    y2 = y * y
    y3 = y2 * y
    y4 = y2 * y2
    y5 = y4 * y
    y6 = y4 * y2
    lx = np.log(np.maximum(x, 1e-8))

    # psi_1 = 1
    p1 = np.ones_like(x)
    p1_x = np.zeros_like(x)
    p1_y = np.zeros_like(x)
    p1_xx = np.zeros_like(x)
    p1_yy = np.zeros_like(x)

    # psi_2 = x^2
    p2 = x2
    p2_x = 2.0 * x
    p2_y = np.zeros_like(x)
    p2_xx = np.full_like(x, 2.0)
    p2_yy = np.zeros_like(x)

    # psi_3 = y^2 - x^2 ln x
    p3 = y2 - x2 * lx
    p3_x = -2.0 * x * lx - x
    p3_y = 2.0 * y
    p3_xx = -2.0 * lx - 3.0
    p3_yy = np.full_like(x, 2.0)

    # psi_4 = x^4 - 4 x^2 y^2
    p4 = x4 - 4.0 * x2 * y2
    p4_x = 4.0 * x3 - 8.0 * x * y2
    p4_y = -8.0 * x2 * y
    p4_xx = 12.0 * x2 - 8.0 * y2
    p4_yy = -8.0 * x2

    # psi_5 = 2 y^4 - 9 x^2 y^2 + 3 x^4 ln x - 12 x^2 y^2 ln x
    p5 = 2.0 * y4 - 9.0 * x2 * y2 + 3.0 * x4 * lx - 12.0 * x2 * y2 * lx
    p5_x = -18.0 * x * y2 + 12.0 * x3 * lx + 3.0 * x3 - 24.0 * x * y2 * lx - 12.0 * x * y2
    p5_y = 8.0 * y3 - 18.0 * x2 * y - 24.0 * x2 * y * lx
    p5_xx = -30.0 * y2 + 36.0 * x2 * lx + 21.0 * x2 - 24.0 * y2 * lx - 24.0 * y2
    p5_yy = 24.0 * y2 - 18.0 * x2 - 24.0 * x2 * lx

    # psi_6 = x^6 - 12 x^4 y^2 + 8 x^2 y^4
    p6 = x6 - 12.0 * x4 * y2 + 8.0 * x2 * y4
    p6_x = 6.0 * x5 - 48.0 * x3 * y2 + 16.0 * x * y4
    p6_y = -24.0 * x4 * y + 32.0 * x2 * y3
    p6_xx = 30.0 * x4 - 144.0 * x2 * y2 + 16.0 * y4
    p6_yy = -24.0 * x4 + 96.0 * x2 * y2

    # psi_7 = 8 y^6 - 140 x^2 y^4 + 75 x^4 y^2 - 15 x^6 ln x + 180 x^4 y^2 ln x - 120 x^2 y^4 ln x
    p7 = 8.0 * y6 - 140.0 * x2 * y4 + 75.0 * x4 * y2 - 15.0 * x6 * lx + 180.0 * x4 * y2 * lx - 120.0 * x2 * y4 * lx
    p7_x = (
        -280.0 * x * y4
        + 300.0 * x3 * y2
        - 90.0 * x5 * lx
        - 15.0 * x5
        + 720.0 * x3 * y2 * lx
        + 180.0 * x3 * y2
        - 240.0 * x * y4 * lx
        - 120.0 * x * y4
    )
    p7_y = 48.0 * y5 - 560.0 * x2 * y3 + 150.0 * x4 * y + 360.0 * x4 * y * lx - 480.0 * x2 * y3 * lx
    p7_xx = (
        -400.0 * y4
        + 1440.0 * x2 * y2
        - 450.0 * x4 * lx
        - 165.0 * x4
        + 2160.0 * x2 * y2 * lx
        + 720.0 * x2 * y2
        - 240.0 * y4 * lx
        - 240.0 * y4
    )
    p7_yy = 240.0 * y4 - 1680.0 * x2 * y2 + 150.0 * x4 + 360.0 * x4 * lx - 1440.0 * x2 * y2 * lx

    psi = np.stack([p1, p2, p3, p4, p5, p6, p7], axis=-1)
    psi_x = np.stack([p1_x, p2_x, p3_x, p4_x, p5_x, p6_x, p7_x], axis=-1)
    psi_y = np.stack([p1_y, p2_y, p3_y, p4_y, p5_y, p6_y, p7_y], axis=-1)
    psi_xx = np.stack([p1_xx, p2_xx, p3_xx, p4_xx, p5_xx, p6_xx, p7_xx], axis=-1)
    psi_yy = np.stack([p1_yy, p2_yy, p3_yy, p4_yy, p5_yy, p6_yy, p7_yy], axis=-1)
    return psi, psi_x, psi_y, psi_xx, psi_yy


def _cf_particular_and_derivs(
    x: np.ndarray,
    y: np.ndarray,
    a_param: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Particular Solov'ev solution `psi_p = ((1 - A)/8) x^4 + (A/2) x^2 ln x` satisfying `Delta* psi_p = (1 - A) x^2 + A`."""
    lx = np.log(np.maximum(x, 1e-8))
    c_p = 0.125 * (1.0 - a_param)
    c_a = 0.5 * a_param
    p = c_p * (x**4) + c_a * (x**2) * lx
    p_x = 4.0 * c_p * (x**3) + c_a * (2.0 * x * lx + x)
    p_y = np.zeros_like(x)
    p_xx = 12.0 * c_p * (x**2) + c_a * (2.0 * lx + 3.0)
    p_yy = np.zeros_like(x)
    return p, p_x, p_y, p_xx, p_yy


def solve_cerfon_freidberg_coeffs(
    eps: float,
    kappa: float,
    delta: float,
    a_param: float,
) -> np.ndarray:
    """Solve the 7x7 Cerfon-Freidberg (2010) boundary-condition system for normalized equilibrium coefficients `c[7]`."""
    alpha = math.asin(max(min(float(delta), 0.92), -0.85))
    n1 = -((1.0 + alpha) ** 2) / (eps * (kappa**2))
    n2 = ((1.0 - alpha) ** 2) / (eps * (kappa**2))
    n3 = -kappa / (eps * (math.cos(alpha) ** 2))

    # Three boundary points: outer equator, inner equator, top point
    pts_x = np.array([1.0 + eps, 1.0 - eps, 1.0 - delta * eps], dtype=np.float64)
    pts_y = np.array([0.0, 0.0, kappa * eps], dtype=np.float64)
    b, bx, by, bxx, byy = _cf_basis_and_derivs(pts_x, pts_y)
    p, px, py, pxx, pyy = _cf_particular_and_derivs(pts_x, pts_y, a_param)

    mat = np.zeros((7, 7), dtype=np.float64)
    rhs = np.zeros(7, dtype=np.float64)
    # 1..3: psi = 0 at outer equator, inner equator, top point
    for i in range(3):
        mat[i] = b[i]
        rhs[i] = -p[i]
    # 4: psi_x = 0 at top point
    mat[3] = bx[2]
    rhs[3] = -px[2]
    # 5: psi_yy + N1 psi_x = 0 at outer equator
    mat[4] = byy[0] + n1 * bx[0]
    rhs[4] = -(pyy[0] + n1 * px[0])
    # 6: psi_yy + N2 psi_x = 0 at inner equator
    mat[5] = byy[1] + n2 * bx[1]
    rhs[5] = -(pyy[1] + n2 * px[1])
    # 7: psi_xx + N3 psi_y = 0 at top point
    mat[6] = bxx[2] + n3 * by[2]
    rhs[6] = -(pxx[2] + n3 * py[2])
    return np.linalg.solve(mat, rhs)


def eval_cerfon_freidberg(
    x: np.ndarray,
    y: np.ndarray,
    coeffs: np.ndarray,
    a_param: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate normalized `(psi_hat, dpsi_dx, dpsi_dy)` on arrays `(x, y)`."""
    b, bx, by, _, _ = _cf_basis_and_derivs(x, y)
    p, px, py, _, _ = _cf_particular_and_derivs(x, y, a_param)
    psi = p + np.tensordot(b, coeffs, axes=([-1], [0]))
    psi_x = px + np.tensordot(bx, coeffs, axes=([-1], [0]))
    psi_y = py + np.tensordot(by, coeffs, axes=([-1], [0]))
    return psi, psi_x, psi_y


def axisymmetric_filament_green(
    r_obs: np.ndarray,
    z_obs: np.ndarray,
    r_src: np.ndarray,
    z_src: np.ndarray,
) -> np.ndarray:
    """Exact circular-filament poloidal flux per radian `G(R, Z; R', Z')` [Wb/(rad*A)] via elliptic integrals.

    `psi(R, Z) = sum_j G(R, Z; R_j, Z_j) * I_j` satisfies `Delta* psi = -mu0 * R * J_phi`
    and `B_Z = +(1/R) dpsi/dR`, `B_R = -(1/R) dpsi/dZ`.
    """
    ro = np.asarray(r_obs, dtype=np.float64)[:, None]
    zo = np.asarray(z_obs, dtype=np.float64)[:, None]
    rs = np.asarray(r_src, dtype=np.float64)[None, :]
    zs = np.asarray(z_src, dtype=np.float64)[None, :]
    denom = (ro + rs) ** 2 + (zo - zs) ** 2 + 1e-8
    k2 = np.clip((4.0 * ro * rs) / denom, 1e-12, 1.0 - 1e-10)
    k = np.sqrt(k2)
    kk = ellipk(k2)
    ek = ellipe(k2)
    return (MU0 / (2.0 * math.pi)) * np.sqrt(np.maximum(ro * rs, 1e-12)) * (((2.0 - k2) * kk - 2.0 * ek) / k)


def expand_distributed_solenoid_filaments(
    rc_pf: np.ndarray,
    zc_pf: np.ndarray,
    rc_sol: np.ndarray,
    zc_sol: np.ndarray,
    ic_sol: np.ndarray,
    *,
    n_filaments: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand lumped `z=0` central-solenoid tokens along finite solenoid height (scale-homogeneous)."""
    if len(rc_sol) == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    z_pf_scale = float(np.max(np.abs(zc_pf))) if len(zc_pf) > 0 else float(np.max(rc_sol))
    n_f = max(int(n_filaments), 2)
    r_out: list[np.ndarray] = []
    z_out: list[np.ndarray] = []
    i_out: list[np.ndarray] = []
    for rs, zs, is_v in zip(rc_sol, zc_sol, ic_sol):
        r_s = float(rs)
        z_s = float(zs)
        i_s = float(is_v)
        if abs(z_s) <= 0.1 * max(r_s, 1e-6):
            z_half = 1.05 * z_pf_scale if z_pf_scale > 0.0 else 1.5 * max(r_s, 1e-6)
            r_out.append(np.full(n_f, r_s, dtype=np.float64))
            z_out.append(np.linspace(-z_half, z_half, n_f, dtype=np.float64))
            i_out.append(np.full(n_f, i_s / float(n_f), dtype=np.float64))
        else:
            r_out.append(np.array([r_s], dtype=np.float64))
            z_out.append(np.array([z_s], dtype=np.float64))
            i_out.append(np.array([i_s], dtype=np.float64))
    return np.concatenate(r_out), np.concatenate(z_out), np.concatenate(i_out)


def _connected_plasma_mask(psi_hat: np.ndarray) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Return boolean mask of connected `< 0` plasma interior containing the magnetic axis minimum."""
    nz, nr = psi_hat.shape
    # Restrict axis search to interior region away from outer borders
    inner = psi_hat[2 : nz - 2, 2 : nr - 2]
    if not np.any(inner < -1e-6):
        return None
    flat_min = int(np.argmin(inner))
    az = 2 + flat_min // (nr - 4)
    ar = 2 + flat_min % (nr - 4)
    if float(psi_hat[az, ar]) >= -1e-6:
        return None

    neg = psi_hat < 0.0
    visited = np.zeros_like(neg, dtype=np.bool_)
    stack = [(az, ar)]
    visited[az, ar] = True
    while stack:
        iz, ir = stack.pop()
        for dz, dr in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nz_i, nr_i = iz + dz, ir + dr
            if 0 <= nz_i < nz and 0 <= nr_i < nr and neg[nz_i, nr_i] and not visited[nz_i, nr_i]:
                visited[nz_i, nr_i] = True
                stack.append((nz_i, nr_i))
    # Reject solutions whose plasma leaks to the outer computational grid boundary
    if visited[0, :].any() or visited[-1, :].any() or visited[:, 0].any() or visited[:, -1].any():
        return None
    if int(visited.sum()) < 40:
        return None
    return visited, (az, ar)


def _trace_flux_contour(
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    psi_n: np.ndarray,
    r_ax: float,
    z_ax: float,
    level: float,
    n_theta: int = 96,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Trace closed contour `psi_N(R, Z) = level` around `(r_ax, z_ax)` via radial ray bisection."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    r_min, r_max = float(r_grid[0]), float(r_grid[-1])
    z_min, z_max = float(z_grid[0]), float(z_grid[-1])
    dr = float(r_grid[1] - r_grid[0])
    dz = float(z_grid[1] - z_grid[0])
    nz, nr = psi_n.shape

    def _interp(r_val: float, z_val: float) -> float:
        fr = (r_val - r_min) / dr
        fz = (z_val - z_min) / dz
        ir0 = max(0, min(nr - 2, int(math.floor(fr))))
        iz0 = max(0, min(nz - 2, int(math.floor(fz))))
        tr = max(0.0, min(1.0, fr - ir0))
        tz = max(0.0, min(1.0, fz - iz0))
        return float(
            (1.0 - tz) * ((1.0 - tr) * psi_n[iz0, ir0] + tr * psi_n[iz0, ir0 + 1])
            + tz * ((1.0 - tr) * psi_n[iz0 + 1, ir0] + tr * psi_n[iz0 + 1, ir0 + 1])
        )

    out_r = np.zeros(n_theta, dtype=np.float64)
    out_z = np.zeros(n_theta, dtype=np.float64)
    max_rad = math.hypot(r_max - r_min, z_max - z_min)
    for k, th in enumerate(thetas):
        ct, st = math.cos(th), math.sin(th)
        lo = 0.0
        hi = None
        step = 0.25 * min(dr, dz)
        rad = step
        while rad < max_rad:
            rr = r_ax + rad * ct
            zz = z_ax + rad * st
            if rr <= r_min + dr or rr >= r_max - dr or zz <= z_min + dz or zz >= z_max - dz:
                break
            val = _interp(rr, zz)
            if val >= level:
                hi = rad
                break
            lo = rad
            rad += step
        if hi is None:
            return None
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if _interp(r_ax + mid * ct, z_ax + mid * st) >= level:
                hi = mid
            else:
                lo = mid
        r_hit = 0.5 * (lo + hi)
        out_r[k] = r_ax + r_hit * ct
        out_z[k] = z_ax + r_hit * st
    return out_r, out_z


def _build_conformal_pf_cage(
    r0: float,
    a: float,
    kappa: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate a randomized axisymmetric PF coil cage with independent vessel clearance margins.

    Wide, independent inboard/outboard/vertical clearances prevent any shortcut from coil
    coordinates alone to `(R_0, a, kappa)`, forcing the encoder to read Biot-Savart PF currents
    and Thomson profile extents to infer plasma geometry.
    """
    r_in_clear = max(0.18 * r0, r0 - rng.uniform(1.18, 2.05) * a)
    r_out_clear = r0 + rng.uniform(1.25, 2.25) * a
    z_clear = kappa * a * rng.uniform(1.22, 2.05)
    r_sol = max(0.10, min(r_in_clear * rng.uniform(0.50, 0.82), r_in_clear - 0.05))

    # 6–8 up-down coil pairs around the plasma cage (12–16 PF coils total)
    n_pairs = int(rng.integers(6, 9))
    angles = np.linspace(0.18, math.pi - 0.18, n_pairs)
    r_mid = 0.5 * (r_in_clear + r_out_clear)
    r_half = 0.5 * (r_out_clear - r_in_clear)
    pf_r: list[float] = []
    pf_z: list[float] = []
    for ang in angles:
        rc = max(r_in_clear, r_mid + r_half * math.cos(ang) * rng.uniform(0.94, 1.06))
        zc = max(0.18 * a, z_clear * math.sin(ang) * rng.uniform(0.92, 1.08))
        pf_r.extend([rc, rc])
        pf_z.extend([zc, -zc])
    return np.asarray(pf_r, dtype=np.float64), np.asarray(pf_z, dtype=np.float64), float(r_sol)


def synthesize_one_equilibrium_state(
    rng: np.random.Generator,
    state_idx: int,
    *,
    shot_id: str | None = None,
) -> Stage4StateRecord | None:
    """Synthesize one exact Cerfon-Freidberg + Biot-Savart multi-geometry equilibrium `Stage4StateRecord`.

    Samples universal tokamak geometry/profile parameters (zero MAST constants or real test stats),
    solves the exact 2D Grad-Shafranov equilibrium, computes exact `q95`, `beta_N`, `l_i`, `kappa`,
    `delta`, `a_m`, `r0_m`, solves axisymmetric Biot-Savart PF coil currents matching the LCFS,
    samples a vertical OR horizontal Thomson chord on the 2D flux surface, and attaches a strictly
    causal past frame (`t - dt`) for signed temporal rates (`dpe_dt_rel`, `dip_dt_rel`).
    """
    # 1. Universal tokamak design-space sampling (spans spherical STs, conventional tokamaks, compact high-field)
    aspect = float(rng.uniform(1.38, 4.10))
    a_tgt = float(rng.uniform(0.28, 0.95))
    r0_tgt = float(aspect * a_tgt)
    if not (0.55 <= r0_tgt <= 3.30):
        r0_tgt = float(np.clip(r0_tgt, 0.55, 3.30))
        a_tgt = r0_tgt / aspect
    eps = a_tgt / r0_tgt
    kappa_tgt = float(rng.uniform(1.12, 2.25))
    delta_tgt = float(rng.uniform(-0.15, 0.72))
    # Solov'ev A parameter controls beta_p vs diamagnetism
    a_param = float(rng.uniform(-0.22, 0.52))

    # Physics-consistent Ip and Bt (keeping q95 in realistic tokamak range ~2.2..11.0)
    bt_tgt = float(math.exp(rng.uniform(math.log(0.38), math.log(4.8))))
    q95_rough = float(rng.uniform(2.5, 9.5))
    f_tor = 0.5 * (1.0 + kappa_tgt**2) * (1.17 - 0.65 * eps) / ((1.0 - eps**2) ** 1.5)
    ip_ma = float(np.clip(5.0 * (a_tgt**2) * bt_tgt * f_tor / (r0_tgt * q95_rough), 0.25, 3.8))

    try:
        coeffs = solve_cerfon_freidberg_coeffs(eps, kappa_tgt, delta_tgt, a_param)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(coeffs).all():
        return None

    # 2. Evaluate exact 2D Grad-Shafranov solution on 65x65 grid
    r_lo = max(0.12 * r0_tgt, r0_tgt - 1.35 * a_tgt)
    r_hi = r0_tgt + 1.35 * a_tgt
    z_hi = 1.35 * kappa_tgt * a_tgt
    r_grid = np.linspace(r_lo, r_hi, 65, dtype=np.float64)
    z_grid = np.linspace(-z_hi, z_hi, 65, dtype=np.float64)
    rr, zz = np.meshgrid(r_grid, z_grid)  # (65, 65)
    xx, yy = rr / r0_tgt, zz / r0_tgt
    psi_hat, dpsi_dx, dpsi_dy = eval_cerfon_freidberg(xx, yy, coeffs, a_param)

    cm = _connected_plasma_mask(psi_hat)
    if cm is None:
        return None
    inside, (az, ar) = cm
    psi_ax_hat = float(psi_hat[az, ar])
    r_ax = float(r_grid[ar])
    z_ax = float(z_grid[az])
    psi_n = np.clip((psi_hat - psi_ax_hat) / max(-psi_ax_hat, 1e-10), 0.0, 2.0)

    # Toroidal current density J_phi_hat = [(1 - A) x + A / x] inside LCFS; reject inverted current cores
    j_hat = np.where(inside, (1.0 - a_param) * xx + a_param / np.maximum(xx, 1e-4), 0.0)
    if float(np.min(j_hat[inside])) < -0.15 * float(np.max(j_hat[inside])):
        return None
    dr = float(r_grid[1] - r_grid[0])
    dz = float(z_grid[1] - z_grid[0])
    i_hat = float(np.sum(j_hat) * dr * dz)
    if i_hat <= 1e-8:
        return None

    ip_amps = ip_ma * 1e6
    # From Delta* psi = -mu0 R J_phi and psi = psi_scale * psi_hat (with psi_hat < 0 inside, Delta* psi_hat > 0):
    # J_phi = (psi_scale / (mu0 * R0^3)) * j_hat  =>  psi_scale = Ip * mu0 * R0^3 / i_hat
    psi_scale = ip_amps * MU0 * (r0_tgt**3) / i_hat
    j_phi = (psi_scale / (MU0 * (r0_tgt**3))) * j_hat  # A / m^2
    # Physical flux derivatives [Wb / (rad * m)]
    dpsi_dr = (psi_scale / r0_tgt) * dpsi_dx
    dpsi_dz = (psi_scale / r0_tgt) * dpsi_dy
    grad_psi = np.hypot(dpsi_dr, dpsi_dz)

    # Trace exact LCFS (psi_N=1.0) and psi_N=0.95 surface for exact shape & q95!
    lcfs = _trace_flux_contour(r_grid, z_grid, psi_n, r_ax, z_ax, level=1.0, n_theta=96)
    surf95 = _trace_flux_contour(r_grid, z_grid, psi_n, r_ax, z_ax, level=0.95, n_theta=96)
    if lcfs is None or surf95 is None:
        return None
    lcfs_r, lcfs_z = lcfs
    shape = _compute_lcfs_shape(lcfs_r, lcfs_z)
    if shape is None:
        return None
    r0_true, a_true, kappa_true, delta_true = shape

    # Exact q95 = (1 / 2pi) * oint [F(psi95) / (R * |grad psi|)] dl
    s95_r, s95_z = surf95
    ds_r = np.roll(s95_r, -1) - s95_r
    ds_z = np.roll(s95_z, -1) - s95_z
    dl = np.hypot(ds_r, ds_z)
    rm = 0.5 * (s95_r + np.roll(s95_r, -1))
    zm = 0.5 * (s95_z + np.roll(s95_z, -1))
    _, gx95, gy95 = eval_cerfon_freidberg(rm / r0_tgt, zm / r0_tgt, coeffs, a_param)
    gp95 = (psi_scale / r0_tgt) * np.hypot(gx95, gy95)
    if float(np.min(gp95)) < 1e-7:
        return None
    f0 = r0_true * bt_tgt
    psi95_phys = psi_scale * (0.05 * psi_ax_hat)  # psi_b = 0, psi_ax = psi_scale * psi_ax_hat (< 0)
    f95_sq = f0 * f0 - 2.0 * a_param * (psi_scale / (r0_tgt**2)) * psi95_phys
    if f95_sq <= 0.1 * f0 * f0:
        return None
    f95 = math.sqrt(f95_sq)
    q95_true = float(np.sum((f95 / (rm * gp95)) * dl) / (2.0 * math.pi))
    if not (1.5 <= q95_true <= 18.0):
        return None

    # Exact internal inductance l_i and normalized beta_N from 2D equilibrium fields
    bp_sq = (grad_psi / np.maximum(rr, 1e-4)) ** 2
    dvol = 2.0 * math.pi * rr * dr * dz
    vol = float(np.sum(dvol[inside]))
    bp2_avg = float(np.sum((bp_sq * dvol)[inside]) / max(vol, 1e-8))
    lcfs_perim = float(np.sum(np.hypot(np.roll(lcfs_r, -1) - lcfs_r, np.roll(lcfs_z, -1) - lcfs_z)))
    bp_lcfs = MU0 * ip_amps / max(lcfs_perim, 1e-6)
    li_true = float(np.clip(bp2_avg / max(bp_lcfs * bp_lcfs, 1e-12), 0.35, 2.5))

    # Solov'ev pressure profile p(psi) = -(1 - A) * psi_scale / (mu0 * R0^4) * psi
    # (note psi < 0 inside so p > 0 when A < 1; scale with ion/fast-ion factor ~1.6..2.4 -> electron pressure)
    p_total_pa = np.where(inside, -(1.0 - a_param) * (psi_scale / (MU0 * (r0_tgt**4))) * (psi_scale * psi_hat), 0.0)
    p_avg_pa = float(np.sum((p_total_pa * dvol)[inside]) / max(vol, 1e-8))
    beta_t = 2.0 * MU0 * p_avg_pa / max(bt_tgt * bt_tgt, 1e-6)
    beta_n_true = float(100.0 * beta_t / max(ip_ma / (a_true * bt_tgt), 1e-6))
    if not (0.10 <= beta_n_true <= 6.5):
        return None

    # 3. Exact axisymmetric Biot-Savart PF-coil + distributed solenoid current inversion matching LCFS!
    pf_r, pf_z, r_sol = _build_conformal_pf_cage(r0_true, a_true, kappa_true, rng)
    sol_ka_turns = float(rng.uniform(-4.0, 4.0) * (ip_ma * 1e3))
    idx_b = np.linspace(0, len(lcfs_r) - 1, 32, endpoint=False, dtype=np.int64)
    rb, zb = lcfs_r[idx_b], lcfs_z[idx_b]
    in_r = rr[inside]
    in_z = zz[inside]
    in_i = j_phi[inside] * dr * dz  # [A] per interior cell
    g_pl = axisymmetric_filament_green(rb, zb, in_r, in_z)  # (32, N_in)
    psi_pl_b = g_pl @ in_i  # (32,) [Wb/rad]
    r_sol_f, z_sol_f, i_sol_f = expand_distributed_solenoid_filaments(
        pf_r, pf_z, np.array([r_sol], dtype=np.float64), np.array([0.0], dtype=np.float64), np.array([sol_ka_turns * 1e3], dtype=np.float64)
    )
    psi_sol_b = axisymmetric_filament_green(rb, zb, r_sol_f, z_sol_f) @ i_sol_f

    g_pf = axisymmetric_filament_green(rb, zb, pf_r, pf_z)  # (32, C)
    # Solve min || G_pf I_pf + psi_sol_b - psi_b * 1 + psi_pl_b ||^2 + reg * ||I_pf||^2 with free constant offset psi_b
    n_c = len(pf_r)
    design = np.concatenate([g_pf, -np.ones((len(rb), 1), dtype=np.float64)], axis=1)
    reg = np.diag([1e-13] * n_c + [0.0])
    sol = np.linalg.solve(design.T @ design + reg, -design.T @ (psi_pl_b + psi_sol_b))
    pf_amps = sol[:n_c]
    psi_b_const = float(sol[n_c])
    rel_bc_err = float(np.std(g_pf @ pf_amps + psi_sol_b + psi_pl_b - psi_b_const) / max(np.std(psi_pl_b), 1e-8))
    if not (math.isfinite(rel_bc_err) and rel_bc_err < 0.08):
        return None
    pf_ka_turns = pf_amps / 1e3

    # 4. Realistic core + pedestal electron profiles T_e(psi_N), n_e(psi_N) consistent with p_total_pa
    # Electron pressure share ~ 0.35..0.55 of total MHD pressure (ions + fast ions provide remainder)
    fe_share = float(rng.uniform(0.35, 0.55))
    p_e_core_pa = max(fe_share * float(np.max(p_total_pa[inside])), 400.0)
    # Peak electron density in 1e19 m^-3 (capped below Greenwald limit n_G = 10 * Ip[MA] / (pi * a^2))
    n_gw_19 = 10.0 * ip_ma / (math.pi * a_true * a_true)
    ne0_19 = float(np.clip(rng.uniform(0.18, 0.85) * n_gw_19, 0.6, 18.0))
    # p_e [Pa] = ne [1e19 m^-3] * 1e19 * Te [keV] * 1e3 * eV_to_J = ne_19 * Te_keV * 1602.18
    te0_kev = float(np.clip(p_e_core_pa / max(ne0_19 * 1602.18, 1.0), 0.18, 14.0))

    # Profile shaping exponents & pedestal height (H-mode vs L-mode diversity)
    alpha_te = float(rng.uniform(0.85, 2.6))
    alpha_ne = float(rng.uniform(0.35, 1.5))
    ped_te_frac = float(rng.uniform(0.06, 0.38))
    ped_ne_frac = float(rng.uniform(0.18, 0.65))

    def _eval_te_ne(r_pts: np.ndarray, z_pts: np.ndarray, scale_t: float = 1.0, scale_n: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        p_h, _, _ = eval_cerfon_freidberg(r_pts / r0_tgt, z_pts / r0_tgt, coeffs, a_param)
        pn = np.clip((p_h - psi_ax_hat) / max(-psi_ax_hat, 1e-10), 0.0, 1.3)
        core_m = np.maximum(0.0, 1.0 - pn)
        # Smooth tanh pedestal near psi_N = 0.94 + scrape-off layer exponential decay outside LCFS
        ped_env = 0.5 * (1.0 - np.tanh((pn - 0.96) / 0.055))
        te_v = te0_kev * scale_t * (ped_te_frac * ped_env + (1.0 - ped_te_frac) * (core_m**alpha_te))
        ne_v = ne0_19 * scale_n * (ped_ne_frac * ped_env + (1.0 - ped_ne_frac) * (core_m**alpha_ne))
        te_v = np.clip(te_v, 0.025, 20.0)
        ne_v = np.clip(ne_v, 0.12, 35.0)
        return te_v, ne_v

    # 5. Dual-orientation Thomson chord sampling: 50% vertical (DIII-D-like) + 50% horizontal midplane (ST/MAST-like)
    n_ts = 24
    is_vertical = bool(rng.random() < 0.50)
    if is_vertical:
        r_chord = float(r0_true + rng.uniform(-0.12, 0.32) * a_true)
        z_span = float(kappa_true * a_true * rng.uniform(0.92, 1.15))
        ts_r = np.full(n_ts, r_chord, dtype=np.float64)
        ts_z = np.linspace(-0.25 * z_span, z_span, n_ts, dtype=np.float64)
    else:
        # Horizontal midplane chord with optional random inboard truncation
        r_left = float(r0_true - a_true * rng.uniform(0.55, 1.08))
        r_right = float(r0_true + a_true * rng.uniform(0.95, 1.12))
        ts_r = np.linspace(max(r_lo + 0.02, r_left), min(r_hi - 0.02, r_right), n_ts, dtype=np.float64)
        ts_z = np.full(n_ts, float(rng.uniform(-0.04, 0.04) * a_true), dtype=np.float64)

    te_cur, ne_cur = _eval_te_ne(ts_r, ts_z)
    # Add small realistic diagnostic noise (1.5%)
    te_cur = np.clip(te_cur * rng.normal(1.0, 0.015, size=n_ts), 0.025, 20.0)
    ne_cur = np.clip(ne_cur * rng.normal(1.0, 0.015, size=n_ts), 0.12, 35.0)

    # 6. Strictly causal past frame at t - dt (dt in [0.025, 0.10] s) for realistic signed rates!
    dt_prev = float(rng.uniform(0.025, 0.10))
    dpe_rate = float(rng.uniform(-6.0, 6.0))
    dip_rate = float(rng.uniform(-2.5, 2.5))
    scale_ip_prev = float(np.clip(1.0 - dip_rate * dt_prev, 0.65, 1.45))
    scale_t_prev = float(np.clip(1.0 - 0.6 * dpe_rate * dt_prev, 0.55, 1.55))
    scale_n_prev = float(np.clip(1.0 - 0.4 * dpe_rate * dt_prev, 0.65, 1.45))
    te_prev, ne_prev = _eval_te_ne(ts_r, ts_z, scale_t=scale_t_prev, scale_n=scale_n_prev)
    ip_ka = ip_ma * 1e3
    prev_ip_ka = ip_ka * scale_ip_prev
    tf_ma_turns = 5.0 * r0_true * bt_tgt  # Exact Ampere's law: B_T(R0) = 0.2 * TF_MA_turns / R0

    def _pack_meas(ip_v: float, pf_v: np.ndarray, sol_v: float, te_v: np.ndarray, ne_v: np.ndarray) -> tuple[RawSensorMeasurement, ...]:
        m_list: list[RawSensorMeasurement] = [
            RawSensorMeasurement(MODALITY_IDS["plasma_current_ka"], 0.0, 0.0, float(ip_v), signed=False),
            RawSensorMeasurement(MODALITY_IDS["tf_coil_ma_turns"], 0.0, 0.0, float(tf_ma_turns), signed=False),
            RawSensorMeasurement(MODALITY_IDS["solenoid_coil"], float(r_sol), 0.0, float(sol_v), signed=True),
        ]
        for cr, cz, ci in zip(pf_r, pf_z, pf_v):
            m_list.append(RawSensorMeasurement(MODALITY_IDS["pf_coil"], float(cr), float(cz), float(ci), signed=True))
        for rk, zk, tk, nk in zip(ts_r, ts_z, te_v, ne_v):
            m_list.append(RawSensorMeasurement(MODALITY_IDS["thomson_te"], float(rk), float(zk), float(tk), signed=False))
            m_list.append(RawSensorMeasurement(MODALITY_IDS["thomson_ne"], float(rk), float(zk), float(nk), signed=False))
        return tuple(m_list)

    meas_cur = _pack_meas(ip_ka, pf_ka_turns, sol_ka_turns, te_cur, ne_cur)
    meas_prev = _pack_meas(prev_ip_ka, pf_ka_turns * scale_ip_prev, sol_ka_turns * scale_ip_prev, te_prev, ne_prev)

    prev_te_mean = float(np.mean(te_prev))
    prev_ne_mean = float(np.mean(ne_prev))
    prev_pe_mean = float(np.mean(te_prev * ne_prev))
    prev_te_peak = float(np.percentile(te_prev, 90) / max(prev_te_mean, 0.05))

    input_physics = _compute_input_physics_features(
        meas_cur,
        prev_te_mean=prev_te_mean,
        prev_ne_mean=prev_ne_mean,
        prev_pe_mean=prev_pe_mean,
        prev_ip_ka=prev_ip_ka,
        prev_te_peaking=prev_te_peak,
        dt_prev_s=dt_prev,
        dt_ts_s=dt_prev,
    )

    raw_toks: list[list[float]] = [
        [float(m.modality_id), round(float(m.r_m), 4), round(float(m.z_m), 4), round(float(m.value_si), 5), 1.0 if m.signed else 0.0]
        for m in meas_cur
    ]
    _append_past_raw_tokens(raw_toks, meas_prev, prev_ip_ka, dt_prev)

    # Exact offline targets (matching Stage-4 v2/v3 schema!)
    # Note: future_dbeta_n is set to None (synthetic static equilibrium snapshot, not used for RealExp T3)
    sid = shot_id or f"synth_gs_{state_idx // 2:05d}"
    return Stage4StateRecord(
        state_id=f"synth_gs:{sid}:i{state_idx:05d}",
        machine="SYNTH_GS",
        shot_id=sid,
        time_s=round(0.5 + 0.1 * (state_idx % 5), 3),
        raw_tokens=raw_toks,
        input_physics=input_physics,
        targets={
            "beta_n": round(beta_n_true, 5),
            "li": round(li_true, 5),
            "future_dbeta_n": None,
            "kappa": round(kappa_true, 5),
            "delta": round(delta_true, 5),
            "r0_m": round(r0_true, 5),
            "a_m": round(a_true, 5),
            "q95": round(q95_true, 5),
            "bt_T": round(bt_tgt, 5),
            "ip_MA": round(ip_ma, 5),
            "lcfs_bc_rel_err": round(rel_bc_err, 5),
        },
    )


def generate_synthetic_multigeom_corpus(
    n_states: int,
    seed: int = 20261129,
    out_jsonl: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate `n_states` physically self-consistent multi-geometry synthetic tokamak equilibria."""
    rng = np.random.default_rng(int(seed))
    states: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = max(n_states * 8, 200)
    while len(states) < n_states and attempts < max_attempts:
        attempts += 1
        rec = synthesize_one_equilibrium_state(rng, len(states))
        if rec is not None:
            states.append(asdict(rec))
    if len(states) < n_states:
        raise RuntimeError(f"Only generated {len(states)}/{n_states} valid synthetic equilibria after {attempts} attempts")

    r0s = [s["targets"]["r0_m"] for s in states]
    as_ = [s["targets"]["a_m"] for s in states]
    ks = [s["targets"]["kappa"] for s in states]
    ds = [s["targets"]["delta"] for s in states]
    q95s = [s["targets"]["q95"] for s in states]
    bc_errs = [s["targets"]["lcfs_bc_rel_err"] for s in states]
    summary = {
        "schema_version": "hcpa_stage6_synth_multigeom_v1",
        "n_states": len(states),
        "attempts": attempts,
        "accept_rate": round(len(states) / max(attempts, 1), 4),
        "seed": int(seed),
        "mast_shots_in_training": 0,
        "r0_m_range": [round(float(min(r0s)), 4), round(float(max(r0s)), 4)],
        "a_m_range": [round(float(min(as_)), 4), round(float(max(as_)), 4)],
        "kappa_range": [round(float(min(ks)), 4), round(float(max(ks)), 4)],
        "delta_range": [round(float(min(ds)), 4), round(float(max(ds)), 4)],
        "q95_range": [round(float(min(q95s)), 4), round(float(max(q95s)), 4)],
        "median_lcfs_bc_rel_err": round(float(np.median(bc_errs)), 5),
    }

    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text(
            "\n".join(json.dumps(s, sort_keys=True) for s in states) + "\n",
            encoding="utf-8",
        )
        h = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
        summary["out_jsonl"] = str(out_jsonl)
        summary["sha256"] = h
        out_jsonl.with_suffix(".summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return states, summary


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Phase P2 Cerfon-Freidberg + Biot-Savart multi-geometry synthetic equilibria.")
    p.add_argument("--n-states", type=int, default=1600)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--out-jsonl", type=Path, required=True)
    args = p.parse_args()
    _, summary = generate_synthetic_multigeom_corpus(args.n_states, seed=args.seed, out_jsonl=args.out_jsonl)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
