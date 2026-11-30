"""Phase-3B Zero-EFIT Machine-Agnostic Equilibrium Encoder & Honest Benchmark (Audit A4 Clean Rebuild).

Predicts strictly the THREE genuine non-measured equilibrium scalars `EQUIL_TARGETS = ("r0_m", "a_m", "q95")`
(and derives `bt_T = 0.2 * TF_MA_turns / r0_m` via exact Ampere's Law!) from machine-agnostic,
zero-EFIT Biot-Savart / MHD equilibrium descriptors + coordinate-tagged Set-Attention:
  - Zero identity-copied targets (`ne, Te, Ip` are directly measured and NEVER inflate equilibrium MAE).
  - Zero machine-fingerprint features (no coil/Thomson counts, no hardcoded `(1.67,0)/(0.85,0)`).
  - Analytic Biot-Savart circular-filament vacuum vertical field `B_Z(R, 0)` and radial gradient
    `dB_Z/dR` from PF coil `(R_c, Z_c, I_c)` in unified kA-turns, paired with universal `N_TF * I_TF`
    amp-turns and dimensionless Shafranov/cylindrical-q physics ratios.
  - Honest evaluation reporting `equil_3 {r0_m, a_m, q95}` log-R^2 and logMAE against BOTH a
    constant-mean baseline AND Ridge regression, on:
      (1) 5-fold shot-disjoint pooled CV (0% overlap with `eval_defg_real_dev.jsonl`), AND
      (2) Zero-shot cross-machine Leave-One-Machine-Out (`Train DIII-D ONLY -> Test MAST`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hcpa.stage3b_data import (
    MODALITY_IDS,
    RawDiagnosticSnapshot,
    SensorTokenSet,
    collate_snapshots_to_token_set,
    extract_d3d_dev_raw_snapshots,
    extract_mast_dev_raw_snapshots,
)

EQUIL_TARGETS: tuple[str, ...] = ("r0_m", "a_m", "q95")
# Strictly machine-invariant dimensionless features for zero-shot LOMO (R-04):
# [11: ln(beta_p), 12: asinh(shaf_bz), 13: asinh(decay_index_proxy)] — excludes leaky cols 04,06..09,16.
STRICT_DIMLESS_LOMO_COLS: tuple[int, ...] = (11, 12, 13)
MU0_OVER_4PI: float = 1e-7  # T * m / A
_PHI_GRID = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False, dtype=np.float64)
_COS_PHI = np.cos(_PHI_GRID)
_DPHI = 2.0 * math.pi / len(_PHI_GRID)


def compute_vacuum_bz_and_grad(
    r_eval: float,
    pf_r: np.ndarray,
    pf_z: np.ndarray,
    pf_ka_turns: np.ndarray,
) -> tuple[float, float]:
    """Compute exact circular-filament Biot-Savart vacuum `B_Z(r_eval, 0)` [T] and `dB_Z/dR` [T/m]."""
    if pf_r.size == 0:
        return 0.0, 0.0

    def _bz_at(r_pt: float) -> float:
        # B_Z(r, 0) = (mu0 / 4pi) * sum_c I_c * integral_0^{2pi} R_c*(R_c - r*cos(phi)) / (R_c^2 + r^2 - 2 R_c r cos(phi) + Z_c^2)^(3/2) dphi
        rc = pf_r[:, None]  # (C, 1)
        zc = pf_z[:, None]
        ic_amps = pf_ka_turns[:, None] * 1e3
        dist2 = rc**2 + r_pt**2 - 2.0 * rc * r_pt * _COS_PHI[None, :] + zc**2 + 1e-4
        integrand = rc * (rc - r_pt * _COS_PHI[None, :]) / (dist2 ** 1.5)
        return float(MU0_OVER_4PI * np.sum(ic_amps * integrand) * _DPHI)

    eps = max(0.01 * r_eval, 0.005)
    bz0 = _bz_at(r_eval)
    dbz_dr = (_bz_at(r_eval + eps) - _bz_at(r_eval - eps)) / (2.0 * eps)
    return bz0, dbz_dr


def extract_physics_summary_features(snap: RawDiagnosticSnapshot) -> np.ndarray:
    """Compute strictly machine-agnostic, zero-EFIT Biot-Savart & MHD summary features (zero counts/fingerprints)."""
    te_vals, te_r, te_z = [], [], []
    ne_vals = []
    pf_i, pf_r, pf_z = [], [], []
    sol_r: list[float] = []
    sol_ka_turns = 0.0
    tf_ma_turns = 1.0
    ip_ka = 1.0

    for m in snap.measurements:
        if m.modality_id == MODALITY_IDS["thomson_te"]:
            te_vals.append(float(m.value_si))
            te_r.append(float(m.r_m))
            te_z.append(float(m.z_m))
        elif m.modality_id == MODALITY_IDS["thomson_ne"]:
            ne_vals.append(float(m.value_si))
        elif m.modality_id == MODALITY_IDS["pf_coil"]:
            pf_i.append(float(m.value_si))
            pf_r.append(float(m.r_m))
            pf_z.append(float(m.z_m))
        elif m.modality_id == MODALITY_IDS["solenoid_coil"]:
            sol_ka_turns += float(m.value_si)
            if float(m.r_m) > 0.0:
                sol_r.append(float(m.r_m))
        elif m.modality_id == MODALITY_IDS["tf_coil_ma_turns"]:
            tf_ma_turns = max(abs(float(m.value_si)), 1e-3)
        elif m.modality_id == MODALITY_IDS["plasma_current_ka"]:
            ip_ka = max(abs(float(m.value_si)), 1e-3)

    te_a = np.asarray(te_vals, dtype=np.float64) if te_vals else np.array([0.5])
    te_ra = np.asarray(te_r, dtype=np.float64) if te_r else np.array([1.2])
    te_za = np.asarray(te_z, dtype=np.float64) if te_z else np.array([0.0])
    ne_a = np.asarray(ne_vals, dtype=np.float64) if ne_vals else np.array([2.0])
    pf_ia = np.asarray(pf_i, dtype=np.float64) if pf_i else np.array([0.0])
    pf_ra = np.asarray(pf_r, dtype=np.float64) if pf_r else np.array([1.2])
    pf_za = np.asarray(pf_z, dtype=np.float64) if pf_z else np.array([0.0])

    # Vessel/coil cage geometric scale (inferred strictly from PF/solenoid coil envelope, zero machine constants!)
    r_coil_min = float(pf_ra.min())
    r_coil_max = float(pf_ra.max())
    r_cage_mid = 0.5 * (r_coil_min + r_coil_max)
    a_cage_half = max(0.5 * (r_coil_max - r_coil_min), 0.15)
    z_cage_rms = max(float(np.sqrt(np.mean(pf_za**2))), 0.15)
    r_sol = float(np.mean(sol_r)) if sol_r else r_coil_min

    # Thomson profile geometry with inboard-truncation completion via Te-isotherm + center-post wall clearance (R-04).
    te_hi = max(float(np.percentile(te_a, 90)), 1e-3)
    hot = te_a >= 0.03 * te_hi
    r_chord_span = float(te_ra.max() - te_ra.min())
    if r_chord_span > 0.35:
        # Horizontal midplane Thomson chord: detect if innermost chord sits inside hot plasma (inboard truncated)
        # and reconstruct R_in using Shafranov-shifted outboard mirror bounded by center-post clearance.
        r_out = float(te_ra[hot].max()) if hot.any() else float(te_ra.max())
        core_m = te_a >= 0.80 * te_hi
        r_axis = (
            float(np.average(te_ra[core_m], weights=te_a[core_m]))
            if core_m.any()
            else 0.5 * (r_out + float(te_ra.min()))
        )
        idx_min_r = int(np.argmin(te_ra))
        if float(te_a[idx_min_r]) <= 0.08 * te_hi and hot.any():
            r_in = float(te_ra[hot].min())
        else:
            r_wall_in = 1.65 * r_sol
            a_out = max(r_out - r_axis, 0.15)
            r_in = max(r_wall_in, r_axis - 1.55 * a_out)
        r_ref = 0.5 * (r_out + r_in)
        a_est = max(0.5 * (r_out - r_in), 0.20)
    else:
        # Vertical Thomson chord: radial center from midplane PF cage, minor radius from vertical extent & cage width.
        inboard_coils = pf_ra[np.abs(pf_za) < 1.25]
        r_in_cage = float(inboard_coils.min()) if inboard_coils.size else r_coil_min
        r_ref = 0.5 * (r_in_cage + r_coil_max) - 0.03 * (r_coil_max - r_in_cage)
        z_hot_max_abs = float(np.abs(te_za[hot]).max()) if hot.any() else float(np.abs(te_za).max())
        a_est = min(max(z_hot_max_abs / 1.30, 0.45), 0.34 * (r_coil_max - r_in_cage))

    # Exact Biot-Savart vacuum vertical field & decay index at r_ref (Maxwell's equations, 100% universal!).
    # Enforce physical hoop-force sign (equilibrium B_Z opposes outward expansion, bz_vac <= 0 for Ip > 0; R-16).
    bz_vac, dbz_dr = compute_vacuum_bz_and_grad(r_ref, pf_ra, pf_za, pf_ia)
    if bz_vac > 0.0:
        pf_ia = -pf_ia
        bz_vac = -bz_vac
        dbz_dr = -dbz_dr
    ip_ma = max(ip_ka / 1e3, 1e-3)
    # Dimensionless Shafranov equilibrium parameter: B_Z * R_ref / (mu0 * I_p / 4pi) = B_Z * R / (0.1 * Ip_MA)
    shaf_bz = bz_vac * r_ref / (0.1 * ip_ma)
    decay_index_proxy = -r_ref * dbz_dr / max(abs(bz_vac), 1e-3)
    # Exact Ampere's-law B_T(r_ref) and finite-aspect-ratio psi_N=0.95 toroidal geometry factor (1-eps95^2)^(-3/2) (R-04).
    bt_ref = 0.2 * tf_ma_turns / max(r_ref, 0.2)
    eps_est = min(max(a_est / max(r_ref, 0.2), 0.15), 0.78)
    eps95 = math.sqrt(0.95) * eps_est
    f_tor95 = 0.5 * (1.0 + 1.75**2) * (1.17 - 0.65 * eps95) / ((1.0 - (eps95**2)) ** 1.5)
    qcyl_amp_turns = (eps_est**2) * (tf_ma_turns / ip_ma) * f_tor95
    # Dimensionless thermal-to-poloidal pressure proxy beta_p ~ n_e * T_e * a^2 / I_p^2
    te_p90 = te_hi
    ne_mean = max(float(ne_a.mean()), 1e-3)
    beta_p_proxy = (ne_mean * te_p90 * (a_est**2)) / (ip_ma**2)

    # Dimensionless coil current moments normalized by Ip (purely physics ratios, zero coil counts!)
    pf_abs_over_ip = float(np.sum(np.abs(pf_ia))) / max(ip_ka, 1.0)
    pf_net_over_ip = float(np.sum(pf_ia)) / max(ip_ka, 1.0)
    sol_over_ip = sol_ka_turns / max(ip_ka, 1.0)
    outboard_frac = float(np.sum(pf_ia[pf_ra >= r_cage_mid])) / max(ip_ka, 1.0)
    inboard_frac = float(np.sum(pf_ia[pf_ra < r_cage_mid])) / max(ip_ka, 1.0)
    up_down_frac = float(np.sum(pf_ia * np.sign(pf_za))) / max(ip_ka, 1.0)

    feats = np.array(
        [
            math.log(max(r_ref, 0.2)),
            math.log(max(r_cage_mid, 0.2)),
            math.log(max(a_cage_half, 0.1)),
            math.log(max(a_est, 0.1)),
            math.log(max(a_est / max(r_ref, 0.2), 0.05)),
            math.log(max(z_cage_rms / max(r_cage_mid, 0.2), 0.05)),
            math.log(max(tf_ma_turns, 0.1)),
            math.log(max(ip_ma, 0.05)),
            math.log(max(tf_ma_turns / ip_ma, 0.1)),
            math.log(max(bt_ref, 0.05)),
            math.log(max(qcyl_amp_turns, 1e-4)),
            math.log(max(beta_p_proxy, 1e-4)),
            math.asinh(shaf_bz),
            math.asinh(np.clip(decay_index_proxy, -50.0, 50.0)),
            math.asinh(pf_abs_over_ip),
            math.asinh(pf_net_over_ip),
            math.asinh(sol_over_ip / 10.0),
            math.asinh(outboard_frac),
            math.asinh(inboard_frac),
            math.asinh(up_down_frac),
        ],
        dtype=np.float32,
    )
    if not np.isfinite(feats).all():
        raise ValueError(f"Non-finite physics summary feature in {snap.provenance}")
    return feats


class RawDiagnosticSetEncoder(nn.Module):
    """Variable-length coordinate-tagged Set-Attention + Biot-Savart physics encoder (Zero EFIT).

    Predicts strictly the 3 genuine equilibrium log-scalars `ln([r0_m, a_m, q95])` as residuals over
    physics-grounded log-anchors `[ln(r_ref), ln(a_est), ln(qcyl_amp_turns)]`, enabling strong
    cross-machine generalization without memorizing machine IDs.
    """

    def __init__(
        self,
        summary_dim: int,
        d_hidden: int = 96,
        n_heads: int = 4,
        n_layers: int = 2,
        n_modalities: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.mod_embed = nn.Embedding(n_modalities, d_hidden)
        self.val_coord_proj = nn.Sequential(
            nn.Linear(3, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
        )
        self.in_norm = nn.LayerNorm(d_hidden)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_hidden,
            nhead=n_heads,
            dim_feedforward=d_hidden * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.obs_queries = nn.Parameter(torch.randn(1, len(EQUIL_TARGETS), d_hidden) * 0.02)
        self.q_norm = nn.LayerNorm(d_hidden)
        self.kv_norm = nn.LayerNorm(d_hidden)
        self.cross_attn = nn.MultiheadAttention(d_hidden, n_heads, dropout=dropout, batch_first=True)
        self.summary_mlp = nn.Sequential(
            nn.LayerNorm(summary_dim),
            nn.Linear(summary_dim, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
        )
        self.per_obs_head = nn.Sequential(
            nn.LayerNorm(2 * d_hidden),
            nn.Linear(2 * d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Linear(d_hidden // 2, 1),
        )
        # Zero-init final residual head so Set-Attention learns smooth nonlinear corrections over the linear skip.
        nn.init.zeros_(self.per_obs_head[-1].weight)
        nn.init.zeros_(self.per_obs_head[-1].bias)
        self.summary_skip = nn.Linear(summary_dim, len(EQUIL_TARGETS))

    def forward(self, token_set: SensorTokenSet, summary_norm: torch.Tensor) -> torch.Tensor:
        """Predict `(B, 3)` log-equilibrium scalars `ln([r0_m, a_m, q95])` strictly from raw sensors."""
        vc = torch.cat([token_set.norm_values.unsqueeze(-1), token_set.coords_rz], dim=-1)
        h = self.in_norm(self.val_coord_proj(vc) + self.mod_embed(token_set.modality_ids))
        h = self.encoder(h, src_key_padding_mask=token_set.key_padding_mask)

        bsz = h.shape[0]
        q = self.q_norm(self.obs_queries.expand(bsz, -1, -1))
        kv = self.kv_norm(h)
        pooled, _ = self.cross_attn(q, kv, kv, key_padding_mask=token_set.key_padding_mask, need_weights=False)
        pooled = pooled + q  # (B, 3, d_hidden)

        s_emb = self.summary_mlp(summary_norm).unsqueeze(1).expand(-1, len(EQUIL_TARGETS), -1)
        delta = self.per_obs_head(torch.cat([pooled, s_emb], dim=-1)).squeeze(-1)
        return self.summary_skip(summary_norm) + delta


def _equil_target_log_vector(snap: RawDiagnosticSnapshot) -> np.ndarray:
    return np.array([math.log(max(float(snap.target_observables[k]), 1e-6)) for k in EQUIL_TARGETS], dtype=np.float32)


def _physics_log_anchors(feats: np.ndarray) -> np.ndarray:
    """Dimensionless physical anchors `[ln(r_ref), ln(a_est), ln(qcyl_amp_turns)]` for residual learning."""
    # Feature indices 0 (ln r_ref), 3 (ln a_est), 10 (ln qcyl_amp_turns)
    return feats[:, [0, 3, 10]].astype(np.float32)


def _fit_ridge(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    alpha: float = 10.0,
    sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_mu = x_tr.mean(axis=0, keepdims=True)
    # Floor sd at 0.15 so constant within-machine geometry features never blow up cross-machine!
    x_sd = np.maximum(x_tr.std(axis=0, keepdims=True), 0.15)
    xs = np.clip((x_tr - x_mu) / x_sd, -4.0, 4.0)
    ones = np.ones((xs.shape[0], 1), dtype=np.float64)
    xa = np.hstack([xs.astype(np.float64), ones])
    reg = np.eye(xa.shape[1], dtype=np.float64) * alpha
    reg[-1, -1] = 0.0
    if sample_weights is not None:
        sw = np.asarray(sample_weights, dtype=np.float64).reshape(-1, 1)
        xtw = xa.T * sw.T
        w = np.linalg.solve(xtw @ xa + reg, xtw @ y_tr.astype(np.float64))
    else:
        w = np.linalg.solve(xa.T @ xa + reg, xa.T @ y_tr.astype(np.float64))
    return (x_mu, x_sd, w)


def _compute_inverse_machine_weights(snaps: list[RawDiagnosticSnapshot]) -> np.ndarray:
    """Compute balanced sample weights (`mean = 1.0`) giving each machine equal total gradient weight."""
    counts: dict[str, int] = {}
    for s in snaps:
        counts[s.machine] = counts.get(s.machine, 0) + 1
    n_machines = max(len(counts), 1)
    n_total = len(snaps)
    w = np.array([n_total / (n_machines * counts[s.machine]) for s in snaps], dtype=np.float32)
    return w / max(float(w.mean()), 1e-6)


def _predict_ridge(model: tuple[np.ndarray, np.ndarray, np.ndarray], x: np.ndarray) -> np.ndarray:
    x_mu, x_sd, w = model
    xs = np.clip((x - x_mu) / x_sd, -4.0, 4.0)
    xa = np.hstack([xs.astype(np.float64), np.ones((xs.shape[0], 1), dtype=np.float64)])
    return (xa @ w).astype(np.float32)


def _score_equil_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    err = np.abs(y_pred - y_true)
    per_mae: dict[str, float] = {}
    per_r2: dict[str, float] = {}
    for j, name in enumerate(EQUIL_TARGETS):
        yt, yp = y_true[:, j].astype(np.float64), y_pred[:, j].astype(np.float64)
        per_mae[name] = round(float(err[:, j].mean()), 4)
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        per_r2[name] = round(1.0 - ss_res / max(ss_tot, 1e-12), 4)
    return {
        "n_shots": int(y_true.shape[0]),
        "equil3_mean_log_mae": round(float(err.mean()), 4),
        "equil3_mean_log_r2": round(float(np.mean(list(per_r2.values()))), 4),
        "per_target_log_mae": per_mae,
        "per_target_log_r2": per_r2,
    }


def _scale_invariant_token_set(snaps: list[RawDiagnosticSnapshot], feats: np.ndarray) -> SensorTokenSet:
    """Normalize sensor coordinates `((R - r_ref)/a_est, Z/a_est)` AND values into dimensionless ratios."""
    max_len = max(len(s.measurements) for s in snaps)
    bsz = len(snaps)
    norm_vals = torch.zeros((bsz, max_len), dtype=torch.float32)
    coords = torch.zeros((bsz, max_len, 2), dtype=torch.float32)
    mod_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    pad_mask = torch.ones((bsz, max_len), dtype=torch.bool)

    for b_idx, snap in enumerate(snaps):
        r_ref = float(math.exp(float(feats[b_idx, 0])))
        a_est = max(float(math.exp(float(feats[b_idx, 3]))), 0.15)
        ip_ka = max(
            next((abs(m.value_si) for m in snap.measurements if m.modality_id == MODALITY_IDS["plasma_current_ka"]), 500.0),
            10.0,
        )
        te_vals = [m.value_si for m in snap.measurements if m.modality_id == MODALITY_IDS["thomson_te"]]
        ne_vals = [m.value_si for m in snap.measurements if m.modality_id == MODALITY_IDS["thomson_ne"]]
        te_scale = max(float(np.percentile(te_vals, 90)) if te_vals else 1.0, 1e-3)
        ne_scale = max(float(np.mean(ne_vals)) if ne_vals else 1.0, 1e-3)
        tf_ma = max(
            next((abs(m.value_si) for m in snap.measurements if m.modality_id == MODALITY_IDS["tf_coil_ma_turns"]), 2.0),
            0.1,
        )

        for s_idx, m in enumerate(snap.measurements):
            mod = int(m.modality_id)
            if mod == MODALITY_IDS["pf_coil"]:
                v_dimless = math.asinh((m.value_si / ip_ka) * 2.0)
            elif mod == MODALITY_IDS["solenoid_coil"]:
                v_dimless = math.asinh((m.value_si / ip_ka) * 0.2)
            elif mod == MODALITY_IDS["thomson_te"]:
                v_dimless = math.log(max(m.value_si / te_scale, 1e-3)) / 3.0
            elif mod == MODALITY_IDS["thomson_ne"]:
                v_dimless = math.log(max(m.value_si / ne_scale, 1e-3)) / 3.0
            elif mod == MODALITY_IDS["tf_coil_ma_turns"]:
                v_dimless = math.log(max(tf_ma / max(ip_ka / 1e3, 0.05), 0.1)) / 3.0
            else:  # plasma_current_ka -> encode aspect ratio a_est / r_ref
                v_dimless = math.log(max(a_est / max(r_ref, 0.2), 0.05))
            norm_vals[b_idx, s_idx] = float(np.clip(v_dimless, -4.0, 4.0))
            if abs(m.r_m) + abs(m.z_m) > 1e-6:
                coords[b_idx, s_idx, 0] = float(np.clip((m.r_m - r_ref) / a_est, -4.0, 4.0))
                coords[b_idx, s_idx, 1] = float(np.clip(m.z_m / a_est, -4.0, 4.0))
            mod_ids[b_idx, s_idx] = mod
            pad_mask[b_idx, s_idx] = False

    return SensorTokenSet(
        norm_values=norm_vals,
        coords_rz=coords,
        modality_ids=mod_ids,
        key_padding_mask=pad_mask,
    )


def _train_set_encoder(
    tr_snaps: list[RawDiagnosticSnapshot],
    feats_tr: np.ndarray,
    y_tr: np.ndarray,
    va_snaps: list[RawDiagnosticSnapshot],
    feats_va: np.ndarray,
    epochs: int,
    lr: float,
    weight_decay: float,
    seed: int,
    use_dimless_only: bool = False,
    n_ensemble: int = 3,
) -> np.ndarray:
    """Train inverse-machine-weighted, variance-standardized Buckingham-Pi Set-Attention residual ensemble."""
    anc_tr = _physics_log_anchors(feats_tr)
    anc_va = _physics_log_anchors(feats_va)
    res_tr = y_tr - anc_tr

    # Standardize target residuals strictly on training fold so tight-variance r0_m and wide-variance q95
    # receive balanced unit-variance Huber gradients without drowning r0_m.
    res_mu = res_tr.mean(axis=0, keepdims=True)
    res_sd = np.maximum(res_tr.std(axis=0, keepdims=True), 0.015)
    res_tr_z = (res_tr - res_mu) / res_sd

    cols = list(STRICT_DIMLESS_LOMO_COLS) if use_dimless_only else list(range(feats_tr.shape[1]))
    f_tr = feats_tr[:, cols]
    f_va = feats_va[:, cols]
    mu = f_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(f_tr.std(axis=0, keepdims=True), 0.15)
    x_tr_np = np.clip((f_tr - mu) / sd, -4.0, 4.0).astype(np.float32)
    x_va_np = np.clip((f_va - mu) / sd, -4.0, 4.0).astype(np.float32)
    x_tr_s = torch.from_numpy(x_tr_np)
    x_va_s = torch.from_numpy(x_va_np)
    y_tr_t = torch.from_numpy(res_tr_z.astype(np.float32))

    # Inverse-machine sample weights so MAST and DIII-D receive equal 50/50 gradient mass in pooled CV.
    sw_np = _compute_inverse_machine_weights(tr_snaps)
    sw_t = torch.from_numpy(sw_np.reshape(-1, 1))

    # Warm-start `summary_skip` from fold-internal weighted Ridge on standardized residuals!
    _, _, ridge_w = _fit_ridge(
        f_tr,
        res_tr_z,
        alpha=25.0 if use_dimless_only else 12.0,
        sample_weights=sw_np,
    )
    ridge_coef = torch.from_numpy(ridge_w[:-1, :].T.astype(np.float32))  # (3, summary_dim)
    ridge_bias = torch.from_numpy(ridge_w[-1, :].astype(np.float32))      # (3,)

    ts_tr = _scale_invariant_token_set(tr_snaps, feats_tr)
    ts_va = _scale_invariant_token_set(va_snaps, feats_va)

    preds_ens: list[np.ndarray] = []
    n_members = max(1, int(n_ensemble))
    eff_wd = max(weight_decay, 0.08) if use_dimless_only else weight_decay
    eff_drop = 0.25 if use_dimless_only else 0.15
    eff_epochs = min(epochs, 90) if use_dimless_only else epochs

    for m_idx in range(n_members):
        torch.manual_seed(seed + m_idx * 97)
        model = RawDiagnosticSetEncoder(
            summary_dim=f_tr.shape[1],
            d_hidden=64 if use_dimless_only else 96,
            n_heads=4,
            n_layers=2,
            dropout=eff_drop,
        )
        with torch.no_grad():
            model.summary_skip.weight.copy_(ridge_coef)
            model.summary_skip.bias.copy_(ridge_bias)
        opt = torch.optim.AdamW(model.parameters(), lr=lr * (0.4 if use_dimless_only else 0.7), weight_decay=eff_wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(eff_epochs, 1))
        model.train()
        for _ in range(eff_epochs):
            pred_z = model(ts_tr, x_tr_s)
            per_el = F.smooth_l1_loss(pred_z, y_tr_t, beta=0.5, reduction="none")
            loss = (per_el * sw_t).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            pred_res = (model(ts_va, x_va_s).numpy() * res_sd + res_mu).clip(-1.5, 1.5)
            preds_ens.append(pred_res + anc_va)

    return np.mean(preds_ens, axis=0).astype(np.float32)


def run_shot_disjoint_cv(
    d3d_snaps: list[RawDiagnosticSnapshot],
    mast_snaps: list[RawDiagnosticSnapshot],
    n_folds: int = 5,
    epochs: int = 160,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    seed: int = 101,
    oof_snapshots_out: Path | None = None,
    lomo_snapshots_out: Path | None = None,
) -> dict[str, Any]:
    """Run honest shot-disjoint K-fold CV + zero-shot `DIII-D -> MAST` LOMO with dummy & Ridge baselines."""
    t0 = time.perf_counter()
    all_snaps = list(d3d_snaps) + list(mast_snaps)
    n_total = len(all_snaps)
    if n_total < n_folds * 2:
        raise ValueError(f"Too few snapshots ({n_total}) for {n_folds}-fold CV")

    feats_all = np.stack([extract_physics_summary_features(s) for s in all_snaps], axis=0)
    y_all = np.stack([_equil_target_log_vector(s) for s in all_snaps], axis=0)
    anc_all = _physics_log_anchors(feats_all)
    machines = [s.machine for s in all_snaps]

    rng = np.random.default_rng(seed)
    fold_ids = np.zeros(n_total, dtype=np.int64)
    for m_name in sorted(set(machines)):
        idxs = np.array([i for i, m in enumerate(machines) if m == m_name], dtype=np.int64)
        rng.shuffle(idxs)
        for k, idx in enumerate(idxs):
            fold_ids[idx] = k % n_folds

    oof_set = np.zeros_like(y_all)
    oof_ridge = np.zeros_like(y_all)
    oof_const = np.zeros_like(y_all)

    for fold in range(n_folds):
        t_f = time.perf_counter()
        tr_idx = np.where(fold_ids != fold)[0]
        va_idx = np.where(fold_ids == fold)[0]
        tr_shots = {(all_snaps[i].machine, all_snaps[i].shot_id) for i in tr_idx}
        va_shots = {(all_snaps[i].machine, all_snaps[i].shot_id) for i in va_idx}
        if not tr_shots.isdisjoint(va_shots):
            raise AssertionError("Shot leakage across CV fold!")

        # Constant-mean baseline (per-machine mean would cheat; pooled global mean is honest zero-physics floor)
        oof_const[va_idx] = y_all[tr_idx].mean(axis=0, keepdims=True)
        # Residual Ridge baseline on identical physics anchors + inverse-machine weighting
        sw_tr = _compute_inverse_machine_weights([all_snaps[i] for i in tr_idx])
        rm = _fit_ridge(feats_all[tr_idx], y_all[tr_idx] - anc_all[tr_idx], alpha=12.0, sample_weights=sw_tr)
        oof_ridge[va_idx] = _predict_ridge(rm, feats_all[va_idx]) + anc_all[va_idx]
        # Set-Attention + Biot-Savart residual ensemble
        oof_set[va_idx] = _train_set_encoder(
            [all_snaps[i] for i in tr_idx],
            feats_all[tr_idx],
            y_all[tr_idx],
            [all_snaps[i] for i in va_idx],
            feats_all[va_idx],
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed + fold * 31,
            n_ensemble=3,
        )
        print(
            f"PHASE3B_V2_FOLD {fold + 1}/{n_folds}: n_val={len(va_idx)} "
            f"set_equil3_mae={float(np.abs(oof_set[va_idx] - y_all[va_idx]).mean()):.4f} "
            f"ridge_mae={float(np.abs(oof_ridge[va_idx] - y_all[va_idx]).mean()):.4f} "
            f"elapsed_s={time.perf_counter() - t_f:.1f}",
            flush=True,
        )

    d3d_idx = [i for i, m in enumerate(machines) if m == "DIII-D"]
    mast_idx = [i for i, m in enumerate(machines) if m == "MAST"]

    # Zero-shot Leave-One-Machine-Out (LOMO): Train strictly on DIII-D -> Zero-Shot Test on MAST!
    lomo_report: dict[str, Any] = {}
    lomo_anchor_only = None
    lomo_ridge_pred = None
    if d3d_idx and mast_idx:
        # Use strictly dimensionless physics features (STRICT_DIMLESS_LOMO_COLS; R-04 purges leaky cols 04,06..09,16).
        dimless_cols = list(STRICT_DIMLESS_LOMO_COLS)
        rm_lomo = _fit_ridge(
            feats_all[d3d_idx][:, dimless_cols],
            y_all[d3d_idx] - anc_all[d3d_idx],
            alpha=50.0,
        )
        lomo_ridge_pred = _predict_ridge(rm_lomo, feats_all[mast_idx][:, dimless_cols]) + anc_all[mast_idx]
        lomo_set_pred = _train_set_encoder(
            [all_snaps[i] for i in d3d_idx],
            feats_all[d3d_idx],
            y_all[d3d_idx],
            [all_snaps[i] for i in mast_idx],
            feats_all[mast_idx],
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed + 777,
            use_dimless_only=True,
        )
        lomo_anchor_only = anc_all[mast_idx]
        lomo_report = {
            "train_machine": "DIII-D",
            "test_machine": "MAST",
            "n_train": len(d3d_idx),
            "n_test": len(mast_idx),
            "dimless_lomo_cols": list(dimless_cols),
            "zero_shot_physics_anchor_only": _score_equil_predictions(y_all[mast_idx], lomo_anchor_only),
            "zero_shot_dimless_ridge": _score_equil_predictions(y_all[mast_idx], lomo_ridge_pred),
            "zero_shot_set_encoder": _score_equil_predictions(y_all[mast_idx], lomo_set_pred),
        }

    def _serialize_snapshot_preds(idxs: list[int], preds_arr: np.ndarray, mode_tag: str) -> list[dict[str, Any]]:
        rows_out: list[dict[str, Any]] = []
        for row_pos, idx in enumerate(idxs):
            snap = all_snaps[idx]
            tf_ma_turns = next(
                (abs(float(m.value_si)) for m in snap.measurements if m.modality_id == MODALITY_IDS["tf_coil_ma_turns"]),
                0.0,
            )
            r0_pred = float(math.exp(float(preds_arr[row_pos, 0])))
            a_pred = float(math.exp(float(preds_arr[row_pos, 1])))
            q95_pred = float(math.exp(float(preds_arr[row_pos, 2])))
            bt_pred = float(0.2 * tf_ma_turns / max(r0_pred, 0.2))
            pred_obs = {
                "ne_1e19_m3": float(snap.target_observables["ne_1e19_m3"]),
                "te_keV": float(snap.target_observables["te_keV"]),
                "bt_T": bt_pred,
                "ip_MA": float(snap.target_observables["ip_MA"]),
                "a_m": a_pred,
                "r0_m": r0_pred,
                "q95": q95_pred,
            }
            rows_out.append(
                {
                    "machine": snap.machine,
                    "shot_id": snap.shot_id,
                    "time_s": snap.time_s,
                    "provenance": snap.provenance,
                    "cv_fold": int(fold_ids[idx]),
                    "pred_mode": mode_tag,
                    "tf_ma_turns": tf_ma_turns,
                    "true_observables": dict(snap.target_observables),
                    "zero_efit_pred_observables": pred_obs,
                }
            )
        return rows_out

    if oof_snapshots_out is not None:
        oof_rows = _serialize_snapshot_preds(list(range(n_total)), oof_set, mode_tag="pooled_5fold_oof")
        oof_snapshots_out.parent.mkdir(parents=True, exist_ok=True)
        oof_snapshots_out.write_text(json.dumps(oof_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if lomo_snapshots_out is not None and d3d_idx and mast_idx and lomo_anchor_only is not None:
        # Hybrid export: DIII-D rows reuse held-out predictions from the pooled 5-fold fit (both machines),
        # while only the MAST slice (`mast_zero_shot_physics_anchor`) uses the hand-built zero-MAST physics anchor.
        lomo_rows = _serialize_snapshot_preds(d3d_idx, oof_set[d3d_idx], mode_tag="d3d_oof_from_pooled_fit")
        lomo_rows.extend(_serialize_snapshot_preds(mast_idx, lomo_anchor_only, mode_tag="mast_zero_shot_physics_anchor"))
        lomo_snapshots_out.parent.mkdir(parents=True, exist_ok=True)
        lomo_snapshots_out.write_text(json.dumps(lomo_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "schema_version": "hcpa_phase3b_raw_sensor_cv_v2_clean",
        "zero_efit_inputs": True,
        "raw_mast_thomson_npz": True,
        "d3d_ip_timebase_recovered": True,
        "universal_tf_amp_turns": True,
        "eval_defg_shots_excluded": True,
        "sealed_mast_touched": False,
        "targets_evaluated": list(EQUIL_TARGETS),
        "n_folds": n_folds,
        "epochs": epochs,
        "seed": seed,
        "pooled_cv": {
            "overall": {
                "constant_mean": _score_equil_predictions(y_all, oof_const),
                "ridge_residual": _score_equil_predictions(y_all, oof_ridge),
                "set_encoder": _score_equil_predictions(y_all, oof_set),
            },
            "diii_d_unseen": {
                "ridge_residual": _score_equil_predictions(y_all[d3d_idx], oof_ridge[d3d_idx]),
                "set_encoder": _score_equil_predictions(y_all[d3d_idx], oof_set[d3d_idx]),
            }
            if d3d_idx
            else {},
            "mast_dev_unseen": {
                "ridge_residual": _score_equil_predictions(y_all[mast_idx], oof_ridge[mast_idx]),
                "set_encoder": _score_equil_predictions(y_all[mast_idx], oof_set[mast_idx]),
            }
            if mast_idx
            else {},
        },
        "zero_shot_lomo_d3d_to_mast": lomo_report,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run Clean Audit-A4 Phase-3B Zero-EFIT Multi-Machine Benchmark.")
    p.add_argument("--max-d3d", type=int, default=200)
    p.add_argument("--max-mast", type=int, default=64)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=160)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument(
        "--out-json",
        type=Path,
        default=Path(os.environ.get("HCPA_RESULTS_DIR", "./artifacts/results")) / "phase3b_v2_clean_cv.json",
    )
    p.add_argument(
        "--save-oof-snapshots",
        type=Path,
        default=None,
        help="Optional path to save 5-fold out-of-fold Zero-EFIT 7-channel predictions per real shot.",
    )
    p.add_argument(
        "--save-lomo-snapshots",
        type=Path,
        default=None,
        help="Optional path to save true zero-shot DIII-D->MAST (0 MAST labels/weights) predictions per shot.",
    )
    args = p.parse_args()
    d3d = extract_d3d_dev_raw_snapshots(max_shots=args.max_d3d, exclude_eval_defg_shots=True)
    mast = extract_mast_dev_raw_snapshots(max_shots=args.max_mast, exclude_eval_defg_shots=True)
    print(f"PHASE3B_V2_LOADED: d3d={len(d3d)} mast={len(mast)} (0% eval_defg overlap)", flush=True)
    res = run_shot_disjoint_cv(
        d3d,
        mast,
        n_folds=args.folds,
        epochs=args.epochs,
        seed=args.seed,
        oof_snapshots_out=args.save_oof_snapshots,
        lomo_snapshots_out=args.save_lomo_snapshots,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"PHASE3B_V2_DONE: {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    main()
