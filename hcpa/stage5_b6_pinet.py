"""Standalone honest CPU baseline B6: pi-Net bounded physics residual + Mondrian conformal OOD trust layer.

Implements a zero-MAST-training, zero-EFIT, shot-disjoint DIII-D-only continuous state scorer for
`RealExp` tasks (`T1_beta_n`, `T2_li`, `T3_dbeta_dt`) combining:
  1. Bounded differentiable physics-residual decomposition (`pi-Net`, arXiv:2610.16504):
       y_hat(x) = y_phys(x) + g_OOD(x) * tanh(r_hat(x) / s_max) * s_max
  2. M=5 shot-disjoint bagged Ridge residual ensemble + DIII-D out-of-fold Mondrian conformal
     trust gating combining Ledoit-Wolf Mahalanobis distance and ensemble spread (arXiv:2611.06597).
  3. Unlabeled prediction-time TCC-KS distribution-shift diagnostic (arXiv:2609.10737; zero labels).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import ks_2samp

from hcpa.stage2_eval import load_jsonl
from hcpa.stage4_v2_data import (
    AXIS_REALEXP_TASKS,
    V2_PHYS_INVARIANT_KEYS,
    _target_value_for_task,
    score_v2_predictions,
)
from hcpa.wordings import parse_xy_answer

DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = (1.0, 5.0, 10.0, 25.0, 100.0, 250.0)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_split_jsonl(data_dir: Path, split: str) -> Path:
    """Resolve split JSONL file across Stage-4 v3 and v2 naming conventions."""
    for candidate in (
        data_dir / f"stage4_v3_{split}.jsonl",
        data_dir / f"stage4_v2_{split}.jsonl",
        data_dir / f"{split}.jsonl",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find split JSONL for {split!r} in {data_dir} "
        f"(checked stage4_v3_{split}.jsonl, stage4_v2_{split}.jsonl, {split}.jsonl)"
    )


def enforce_locked_blind_guard(splits: Sequence[str], confirm_locked_blind: bool = False) -> None:
    """Block evaluation on any `*blind*` split unless `--confirm-locked-blind` is explicitly set."""
    blocked = [sp for sp in splits if "blind" in sp.lower()]
    if blocked and not confirm_locked_blind:
        raise PermissionError(
            f"Refusing to evaluate locked blind split(s) {blocked!r} without explicit "
            "`confirm_locked_blind=True` (--confirm-locked-blind)."
        )


def compute_physics_proxy(task_id: str, state: dict[str, Any]) -> float:
    """Compute zero-parameter invariant physics proxy `y_phys(x)` strictly from zero-EFIT inputs."""
    ip = state["input_physics"]
    if task_id == "T1_beta_n":
        return math.log(max(float(ip["beta_e_proxy"]), 1e-4))
    if task_id == "T2_li":
        return math.log(max(float(ip["te_peaking"]), 1e-4)) - 0.35 * math.asinh(float(ip["dip_dt_rel"]))
    if task_id == "T3_dbeta_dt":
        return math.asinh(float(ip["dpe_dt_rel"]))
    raise ValueError(f"Unsupported RealExp task_id for B6 physics proxy: {task_id!r}")


def transform_realexp_target(task_id: str, raw_target: float) -> float:
    """Map raw experimental target into the monotonic space aligned with `y_phys(x)`."""
    if task_id in ("T1_beta_n", "T2_li"):
        return math.log(max(float(raw_target), 1e-4))
    if task_id == "T3_dbeta_dt":
        return math.asinh(float(raw_target))
    raise ValueError(f"Unsupported RealExp task_id: {task_id!r}")


def _extract_raw_feature_matrix(
    states: Sequence[dict[str, Any]],
    keys: Sequence[str],
) -> np.ndarray:
    """Extract `asinh`-stabilized zero-EFIT dimensionless feature matrix `(N, D)`."""
    return np.asarray(
        [[math.asinh(float(st["input_physics"].get(k, 0.0))) for k in keys] for st in states],
        dtype=np.float64,
    )


def fit_ledoit_wolf_precision(
    z_centered: np.ndarray,
    min_shrinkage: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Ledoit-Wolf shrinkage covariance and its precision matrix in pure NumPy.

    Shrinks the sample covariance `S` toward `mu * I` (`mu = tr(S)/d`) with closed-form
    Ledoit-Wolf optimal intensity clamped to `[min_shrinkage, 1.0]` for guaranteed SPD inversion.
    """
    n, d = z_centered.shape
    if n < 2 or d < 1:
        raise ValueError(f"Need at least 2 samples and 1 feature for covariance, got shape {(n, d)}")
    s_mat = (z_centered.T @ z_centered) / float(n)
    mu = max(float(np.trace(s_mat)) / float(d), 1e-6)
    eye = np.eye(d, dtype=np.float64)
    delta2 = float(np.sum((s_mat - mu * eye) ** 2)) / float(d)
    row_sq_norm = np.sum(z_centered ** 2, axis=1)
    s_frob2 = float(np.sum(s_mat ** 2))
    beta2 = max(0.0, float(np.mean(row_sq_norm ** 2)) - s_frob2) / float(n * d)
    lam = float(np.clip(beta2 / delta2, min_shrinkage, 1.0)) if delta2 > 1e-12 else 1.0
    cov_lw = (1.0 - lam) * s_mat + lam * mu * eye
    cov_lw = 0.5 * (cov_lw + cov_lw.T)
    precision = np.linalg.inv(cov_lw)
    precision = 0.5 * (precision + precision.T)
    return precision, cov_lw, lam


def _fit_ridge(z: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Solve L2-regularized linear regression with unpenalized intercept."""
    n, d = z.shape
    x_aug = np.hstack([z, np.ones((n, 1), dtype=np.float64)])
    reg = float(alpha) * np.eye(d + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    coef = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)
    return coef[:-1].astype(np.float64), float(coef[-1])


def _make_shot_disjoint_folds(
    shot_ids: Sequence[str],
    n_folds: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Assign each sample to one of `k <= n_folds` balanced shot-disjoint folds."""
    unique_shots = sorted(set(str(s) for s in shot_ids))
    k = min(int(n_folds), len(unique_shots))
    if k < 2:
        raise ValueError(f"Need at least 2 unique shots for shot-disjoint folds, got {len(unique_shots)}")
    perm = list(unique_shots)
    rng.shuffle(perm)
    shot_to_fold = {sh: idx % k for idx, sh in enumerate(perm)}
    return np.asarray([shot_to_fold[str(s)] for s in shot_ids], dtype=np.int64)


def _conformal_quantile(values: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split-conformal quantile: `ceil((n+1)*(1-alpha))`-th order statistic (1-indexed)."""
    n = len(values)
    if n == 0:
        return 0.0
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    k = int(math.ceil((n + 1) * (1.0 - float(alpha))))
    idx = min(n - 1, max(0, k - 1))
    return float(ordered[idx])


def _mahalanobis_batch(z: np.ndarray, precision: np.ndarray) -> np.ndarray:
    quad = np.einsum("ni,ij,nj->n", z, precision, z)
    return np.sqrt(np.maximum(quad, 0.0))


@dataclass(frozen=True)
class StatePrediction:
    """Per-state prediction and conformal/OOD diagnostics for a single `RealExp` task."""

    y_hat: float
    y_phys: float
    r_hat: float
    bounded_residual: float
    g_ood: float
    d_m: float
    sigma_ens: float
    ood_score: float
    ood_alarm: bool
    conformal_half_width: float


@dataclass(frozen=True)
class TaskPiNetConformalModel:
    """Fitted DIII-D-only `pi-Net` bounded physics residual + Mondrian conformal OOD trust model."""

    task_id: str
    active_feature_keys: list[str]
    dropped_constant_keys: list[str]
    x_mu: list[float]
    x_sd: list[float]
    lw_precision: list[list[float]]
    lw_shrinkage: float
    ridge_alpha: float
    ridge_weights: list[list[float]]  # shape (M, D)
    ridge_intercepts: list[float]  # shape (M,)
    r_offset: float
    s_max: float
    d_m_med: float
    sigma_med: float
    q90_ood: float
    ood_scale: float
    mondrian_bin_edges: list[float]
    mondrian_half_widths: list[float]
    oof_scores: list[float]
    oof_stats: dict[str, Any]

    def _standardize(self, states: Sequence[dict[str, Any]]) -> np.ndarray:
        raw = _extract_raw_feature_matrix(states, self.active_feature_keys)
        mu = np.asarray(self.x_mu, dtype=np.float64)
        sd = np.asarray(self.x_sd, dtype=np.float64)
        return (raw - mu) / sd

    def _mondrian_width(self, ood_score: float) -> float:
        if not self.mondrian_half_widths:
            return 0.0
        if not self.mondrian_bin_edges:
            return float(self.mondrian_half_widths[0])
        bin_idx = int(np.searchsorted(np.asarray(self.mondrian_bin_edges, dtype=np.float64), ood_score, side="right"))
        bin_idx = min(max(bin_idx, 0), len(self.mondrian_half_widths) - 1)
        return float(self.mondrian_half_widths[bin_idx])

    def predict_states(self, states: Sequence[dict[str, Any]]) -> list[StatePrediction]:
        """Predict decomposed physics + OOD-gated bounded residual scores for a batch of states."""
        if not states:
            return []
        z = self._standardize(states)
        prec = np.asarray(self.lw_precision, dtype=np.float64)
        d_m_arr = _mahalanobis_batch(z, prec)
        w_mat = np.asarray(self.ridge_weights, dtype=np.float64)  # (M, D)
        b_vec = np.asarray(self.ridge_intercepts, dtype=np.float64)  # (M,)
        # Member predictions shape (N, M)
        r_members = z @ w_mat.T + b_vec[None, :]
        r_hat_arr = r_members.mean(axis=1)
        sigma_arr = r_members.std(axis=1, ddof=1) if w_mat.shape[0] > 1 else np.zeros(len(states), dtype=np.float64)

        ood_scores = 0.7 * (d_m_arr / self.d_m_med) + 0.3 * (sigma_arr / self.sigma_med)
        excess = np.maximum(0.0, ood_scores - self.q90_ood)
        g_ood_arr = np.clip(np.exp(-excess / self.ood_scale), 0.0, 1.0)
        bounded_res_arr = np.tanh(r_hat_arr / self.s_max) * self.s_max

        out: list[StatePrediction] = []
        for idx, st in enumerate(states):
            y_phys = compute_physics_proxy(self.task_id, st)
            b_res = float(bounded_res_arr[idx])
            g_ood = float(g_ood_arr[idx])
            y_hat = y_phys + self.r_offset + g_ood * b_res
            sc = float(ood_scores[idx])
            out.append(
                StatePrediction(
                    y_hat=float(y_hat),
                    y_phys=float(y_phys),
                    r_hat=float(r_hat_arr[idx]),
                    bounded_residual=b_res,
                    g_ood=g_ood,
                    d_m=float(d_m_arr[idx]),
                    sigma_ens=float(sigma_arr[idx]),
                    ood_score=sc,
                    ood_alarm=bool(sc > self.q90_ood),
                    conformal_half_width=self._mondrian_width(sc),
                )
            )
        return out

    def predict_state(self, state: dict[str, Any]) -> StatePrediction:
        """Predict decomposed physics + OOD-gated bounded residual score for one state."""
        return self.predict_states([state])[0]

    def tcc_ks_shift_diagnostic(
        self,
        states: Sequence[dict[str, Any]],
        alpha: float = 0.10,
    ) -> dict[str, Any]:
        """Compute unlabeled prediction-time TCC-KS shift diagnostic vs DIII-D OOF calibration.

        Consumes strictly unlabeled input states (zero target labels) to quantify upward OOD
        nonconformity shift `delta+ = sup_t (F_cal(t) - F_target(t))`, two-sided KS distance,
        tightened miscoverage `alpha* = max(0, alpha - delta+)`, and target `g_OOD` distribution.
        """
        if not states:
            return {
                "n_states": 0,
                "ks_stat": 0.0,
                "ks_one_sided_shift": 0.0,
                "ks_pvalue": 1.0,
                "tcc_alpha_star": float(alpha),
                "mean_g_ood": 1.0,
                "median_g_ood": 1.0,
                "p10_g_ood": 1.0,
                "p90_g_ood": 1.0,
                "ood_alarm_rate": 0.0,
                "mean_d_m": 0.0,
                "mean_sigma_ens": 0.0,
            }
        preds = self.predict_states(states)
        cal = np.asarray(self.oof_scores, dtype=np.float64)
        tgt = np.asarray([p.ood_score for p in preds], dtype=np.float64)
        g_arr = np.asarray([p.g_ood for p in preds], dtype=np.float64)
        dm_arr = np.asarray([p.d_m for p in preds], dtype=np.float64)
        sg_arr = np.asarray([p.sigma_ens for p in preds], dtype=np.float64)

        ks_two = ks_2samp(cal, tgt, alternative="two-sided")
        # If target scores are stochastically LARGER than cal, F_cal(t) > F_target(t) => alternative="greater"
        ks_up = ks_2samp(cal, tgt, alternative="greater")
        delta_plus = float(max(0.0, ks_up.statistic))
        return {
            "n_states": len(preds),
            "ks_stat": round(float(ks_two.statistic), 4),
            "ks_one_sided_shift": round(delta_plus, 4),
            "ks_pvalue": round(float(ks_two.pvalue), 6),
            "tcc_alpha_star": round(max(0.0, float(alpha) - delta_plus), 4),
            "mean_g_ood": round(float(np.mean(g_arr)), 4),
            "median_g_ood": round(float(np.median(g_arr)), 4),
            "p10_g_ood": round(float(np.percentile(g_arr, 10)), 4),
            "p90_g_ood": round(float(np.percentile(g_arr, 90)), 4),
            "ood_alarm_rate": round(float(np.mean([p.ood_alarm for p in preds])), 4),
            "mean_d_m": round(float(np.mean(dm_arr)), 4),
            "mean_sigma_ens": round(float(np.mean(sg_arr)), 4),
        }


def _fit_pinet_core_strict(
    x_tr: np.ndarray,
    r_raw_tr: np.ndarray,
    shot_ids_tr: Sequence[str],
    *,
    n_folds: int,
    ridge_alphas: Sequence[float],
    min_feature_std: float,
    conformal_alpha: float,
    n_mondrian_bins: int,
    s_max_override: float | None,
    seed: int,
) -> dict[str, Any]:
    """Fit all supervised parameters strictly on `(x_tr, r_raw_tr)` using internal shot-disjoint CV."""
    n_samples = len(r_raw_tr)
    r_offset = float(np.mean(r_raw_tr))
    r_centered = r_raw_tr - r_offset
    s_max = (
        float(s_max_override)
        if s_max_override is not None
        else float(np.clip(2.0 * float(np.std(r_centered)), 0.25, 2.5))
    )
    x_mu = x_tr.mean(axis=0)
    x_sd = np.maximum(x_tr.std(axis=0), min_feature_std)
    z_full = (x_tr - x_mu) / x_sd

    rng = np.random.default_rng(int(seed))
    folds = _make_shot_disjoint_folds(shot_ids_tr, n_folds=n_folds, rng=rng)
    k_folds = int(folds.max()) + 1

    # 1. Select Ridge alpha strictly via in-fold centering, saturation bound, and standardization
    best_alpha = float(ridge_alphas[0])
    best_mse = float("inf")
    for cand_alpha in ridge_alphas:
        pred_raw_a = np.zeros(n_samples, dtype=np.float64)
        for f_id in range(k_folds):
            val_m = folds == f_id
            tr_m = ~val_m
            r_off_f = float(np.mean(r_raw_tr[tr_m]))
            r_tr_f = r_raw_tr[tr_m] - r_off_f
            s_max_f = (
                float(s_max_override)
                if s_max_override is not None
                else float(np.clip(2.0 * float(np.std(r_tr_f)), 0.25, 2.5))
            )
            mu_f = x_tr[tr_m].mean(axis=0)
            sd_f = np.maximum(x_tr[tr_m].std(axis=0), min_feature_std)
            z_tr = (x_tr[tr_m] - mu_f) / sd_f
            z_va = (x_tr[val_m] - mu_f) / sd_f
            w_f, b_f = _fit_ridge(z_tr, r_tr_f, alpha=float(cand_alpha))
            pred_raw_a[val_m] = r_off_f + np.tanh((z_va @ w_f + b_f) / s_max_f) * s_max_f
        mse = float(np.mean((pred_raw_a - r_raw_tr) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(cand_alpha)

    # 2. Inner OOF calibration of d_M, ensemble spread sigma_ens, and bounded residuals on training shots
    in_d_m = np.zeros(n_samples, dtype=np.float64)
    in_sigma = np.zeros(n_samples, dtype=np.float64)
    in_r_hat = np.zeros(n_samples, dtype=np.float64)
    in_r_off = np.zeros(n_samples, dtype=np.float64)
    in_s_max = np.zeros(n_samples, dtype=np.float64)

    for f_id in range(k_folds):
        val_m = folds == f_id
        tr_m = ~val_m
        r_off_f = float(np.mean(r_raw_tr[tr_m]))
        r_tr_f = r_raw_tr[tr_m] - r_off_f
        s_max_f = (
            float(s_max_override)
            if s_max_override is not None
            else float(np.clip(2.0 * float(np.std(r_tr_f)), 0.25, 2.5))
        )
        mu_f = x_tr[tr_m].mean(axis=0)
        sd_f = np.maximum(x_tr[tr_m].std(axis=0), min_feature_std)
        z_tr = (x_tr[tr_m] - mu_f) / sd_f
        z_va = (x_tr[val_m] - mu_f) / sd_f

        prec_f, _, _ = fit_ledoit_wolf_precision(z_tr)
        in_d_m[val_m] = _mahalanobis_batch(z_va, prec_f)

        tr_shots = [shot_ids_tr[i] for i in np.flatnonzero(tr_m)]
        sub_k = min(k_folds, len(set(tr_shots)))
        if sub_k >= 2:
            sub_folds = _make_shot_disjoint_folds(tr_shots, n_folds=sub_k, rng=np.random.default_rng(int(seed) + 31 * (f_id + 1)))
            n_sub = int(sub_folds.max()) + 1
            sub_preds = np.zeros((int(val_m.sum()), n_sub), dtype=np.float64)
            for sf_id in range(n_sub):
                sub_tr = sub_folds != sf_id
                w_s, b_s = _fit_ridge(z_tr[sub_tr], r_tr_f[sub_tr], alpha=best_alpha)
                sub_preds[:, sf_id] = z_va @ w_s + b_s
            in_r_hat[val_m] = sub_preds.mean(axis=1)
            in_sigma[val_m] = sub_preds.std(axis=1, ddof=1) if n_sub > 1 else 0.0
        else:
            w_s, b_s = _fit_ridge(z_tr, r_tr_f, alpha=best_alpha)
            in_r_hat[val_m] = z_va @ w_s + b_s
            in_sigma[val_m] = 0.0
        in_r_off[val_m] = r_off_f
        in_s_max[val_m] = s_max_f

    d_m_med = max(float(np.median(in_d_m)), 1e-4)
    sigma_med = max(float(np.median(in_sigma)), 1e-4)
    in_scores = 0.7 * (in_d_m / d_m_med) + 0.3 * (in_sigma / sigma_med)
    q50_ood = float(np.median(in_scores))
    q90_ood = _conformal_quantile(in_scores, alpha=conformal_alpha)
    ood_scale = max(q90_ood - q50_ood, 0.25)

    in_g_ood = np.clip(np.exp(-np.maximum(0.0, in_scores - q90_ood) / ood_scale), 0.0, 1.0)
    in_bounded = np.tanh(in_r_hat / in_s_max) * in_s_max
    in_abs_err = np.abs(r_raw_tr - (in_r_off + in_g_ood * in_bounded))

    eff_bins = max(1, min(int(n_mondrian_bins), len(in_scores) // 10))
    edges = (
        [float(np.quantile(in_scores, q)) for q in np.linspace(0.0, 1.0, eff_bins + 1)[1:-1]]
        if eff_bins > 1
        else []
    )
    bin_ids = (
        np.searchsorted(np.asarray(edges, dtype=np.float64), in_scores, side="right")
        if edges
        else np.zeros(len(in_scores), dtype=np.int64)
    )
    mondrian_widths: list[float] = []
    mondrian_counts: list[int] = []
    for b_idx in range(eff_bins):
        mask_b = bin_ids == b_idx
        errs_b = in_abs_err[mask_b]
        mondrian_counts.append(int(mask_b.sum()))
        q_b = (
            _conformal_quantile(errs_b, alpha=conformal_alpha)
            if len(errs_b) > 0
            else _conformal_quantile(in_abs_err, alpha=conformal_alpha)
        )
        mondrian_widths.append(round(float(q_b), 6))

    lw_prec, _, lw_shrink = fit_ledoit_wolf_precision(z_full)
    w_list: list[list[float]] = []
    b_list: list[float] = []
    for f_id in range(k_folds):
        tr_m = folds != f_id
        w_m, b_m = _fit_ridge(z_full[tr_m], r_centered[tr_m], alpha=best_alpha)
        w_list.append(w_m.tolist())
        b_list.append(float(b_m))

    return {
        "x_mu": x_mu,
        "x_sd": x_sd,
        "lw_prec": lw_prec,
        "lw_shrink": float(lw_shrink),
        "best_alpha": float(best_alpha),
        "w_list": w_list,
        "b_list": b_list,
        "r_offset": float(r_offset),
        "s_max": float(s_max),
        "d_m_med": float(d_m_med),
        "sigma_med": float(sigma_med),
        "q50_ood": float(q50_ood),
        "q90_ood": float(q90_ood),
        "ood_scale": float(ood_scale),
        "edges": edges,
        "mondrian_widths": mondrian_widths,
        "mondrian_counts": mondrian_counts,
        "in_scores": in_scores,
        "k_folds": k_folds,
        "folds": folds,
    }


def _predict_from_core(
    core: dict[str, Any],
    x_eval: np.ndarray,
    y_phys_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict `(y_hat, g_ood, ood_scores, conformal_half_widths)` strictly from a fitted core dict."""
    z = (x_eval - core["x_mu"]) / core["x_sd"]
    d_m_arr = _mahalanobis_batch(z, core["lw_prec"])
    w_mat = np.asarray(core["w_list"], dtype=np.float64)
    b_vec = np.asarray(core["b_list"], dtype=np.float64)
    r_members = z @ w_mat.T + b_vec[None, :]
    r_hat = r_members.mean(axis=1)
    sigma = r_members.std(axis=1, ddof=1) if w_mat.shape[0] > 1 else np.zeros(len(x_eval), dtype=np.float64)
    scores = 0.7 * (d_m_arr / core["d_m_med"]) + 0.3 * (sigma / core["sigma_med"])
    g_ood = np.clip(np.exp(-np.maximum(0.0, scores - core["q90_ood"]) / core["ood_scale"]), 0.0, 1.0)
    bounded = np.tanh(r_hat / core["s_max"]) * core["s_max"]
    y_hat = y_phys_eval + core["r_offset"] + g_ood * bounded

    edges = core["edges"]
    widths_tbl = core["mondrian_widths"]
    if not widths_tbl:
        hw = np.zeros(len(x_eval), dtype=np.float64)
    elif not edges:
        hw = np.full(len(x_eval), float(widths_tbl[0]), dtype=np.float64)
    else:
        b_idx = np.clip(np.searchsorted(np.asarray(edges, dtype=np.float64), scores, side="right"), 0, len(widths_tbl) - 1)
        hw = np.asarray([widths_tbl[int(i)] for i in b_idx], dtype=np.float64)
    return y_hat, g_ood, scores, hw


def fit_task_b6_pinet_model(
    task_id: str,
    train_states: Sequence[dict[str, Any]],
    *,
    feature_keys: Sequence[str] = V2_PHYS_INVARIANT_KEYS,
    n_folds: int = 5,
    ridge_alphas: Sequence[float] = DEFAULT_RIDGE_ALPHAS,
    min_feature_std: float = 1e-4,
    conformal_alpha: float = 0.10,
    n_mondrian_bins: int = 3,
    s_max_override: float | None = None,
    seed: int = 20261128,
) -> TaskPiNetConformalModel:
    """Fit one DIII-D-only `TaskPiNetConformalModel` with strictly nested shot-disjoint OOF calibration.

    Every supervised transformation (target centering `r_offset`, saturation bound `s_max`,
    feature standardization, Ridge `alpha`, OOD quantiles, and Mondrian conformal widths) is fit
    strictly inside each outer training fold when computing out-of-fold predictions and coverage,
    ensuring zero label leakage across folds. Drops constant features (`std <= min_feature_std`)
    and asserts zero MAST training states and zero `efit_*` feature keys.
    """
    if not train_states:
        raise ValueError("train_states must be non-empty")
    if not all(str(s.get("machine")) == "DIII-D" for s in train_states):
        raise AssertionError("Non-DIII-D state leaked into B6 pi-Net training!")
    if any("efit" in k.lower() for k in feature_keys):
        raise AssertionError(f"Forbidden efit_* key found in feature_keys: {feature_keys!r}")

    valid_pairs = [(s, _target_value_for_task(task_id, s)) for s in train_states]
    valid_pairs = [(s, float(v)) for s, v in valid_pairs if v is not None]
    if len(valid_pairs) < 10:
        raise ValueError(f"Insufficient valid DIII-D train states for {task_id!r}: {len(valid_pairs)}")

    v_states = [s for s, _ in valid_pairs]
    y_true = np.asarray([transform_realexp_target(task_id, v) for _, v in valid_pairs], dtype=np.float64)
    y_phys = np.asarray([compute_physics_proxy(task_id, s) for s in v_states], dtype=np.float64)
    r_raw = y_true - y_phys

    # Unsupervised X-only extraction; constant-column dropping happens strictly inside each outer
    # training fold below (and on full DIII-D train for the deployed model) so outer OOF has zero
    # access to held-out fold labels OR features.
    x_all = _extract_raw_feature_matrix(v_states, feature_keys)
    raw_std = x_all.std(axis=0)
    active_idx = [i for i, sd in enumerate(raw_std) if float(sd) > min_feature_std]
    active_keys = [str(feature_keys[i]) for i in active_idx]
    dropped_keys = [str(feature_keys[i]) for i, sd in enumerate(raw_std) if float(sd) <= min_feature_std]
    if not active_keys:
        raise AssertionError(f"All candidate features were constant/zero-variance for {task_id!r}")
    if any("efit" in k.lower() for k in active_keys):
        raise AssertionError("EFIT feature leaked into active_keys!")

    x_act = x_all[:, active_idx]
    shot_ids = [str(s["shot_id"]) for s in v_states]

    # 1. Strictly nested outer shot-disjoint OOF evaluation (ZERO access to held-out fold labels/features)
    outer_rng = np.random.default_rng(int(seed))
    outer_folds = _make_shot_disjoint_folds(shot_ids, n_folds=n_folds, rng=outer_rng)
    k_outer = int(outer_folds.max()) + 1

    oof_y_hat = np.zeros(len(v_states), dtype=np.float64)
    oof_g_ood = np.zeros(len(v_states), dtype=np.float64)
    oof_half_widths = np.zeros(len(v_states), dtype=np.float64)
    oof_phys_only_err = np.zeros(len(v_states), dtype=np.float64)
    fold_selected_alphas: list[float] = []

    for f_id in range(k_outer):
        val_m = outer_folds == f_id
        tr_m = ~val_m
        fold_raw_std = x_all[tr_m].std(axis=0)
        fold_active = [i for i, sd in enumerate(fold_raw_std) if float(sd) > min_feature_std]
        if not fold_active:
            raise AssertionError(f"All candidate features were constant in outer fold {f_id} for {task_id!r}")
        tr_shots = [shot_ids[i] for i in np.flatnonzero(tr_m)]
        fold_core = _fit_pinet_core_strict(
            x_all[tr_m][:, fold_active],
            r_raw[tr_m],
            tr_shots,
            n_folds=min(n_folds, max(2, len(set(tr_shots)))),
            ridge_alphas=ridge_alphas,
            min_feature_std=min_feature_std,
            conformal_alpha=conformal_alpha,
            n_mondrian_bins=n_mondrian_bins,
            s_max_override=s_max_override,
            seed=int(seed) + 1009 * (f_id + 1),
        )
        fold_selected_alphas.append(float(fold_core["best_alpha"]))
        vy_hat, vg_ood, _vsc, vhw = _predict_from_core(fold_core, x_all[val_m][:, fold_active], y_phys[val_m])
        oof_y_hat[val_m] = vy_hat
        oof_g_ood[val_m] = vg_ood
        oof_half_widths[val_m] = vhw
        oof_phys_only_err[val_m] = np.abs(y_true[val_m] - (y_phys[val_m] + fold_core["r_offset"]))

    oof_abs_err = np.abs(y_true - oof_y_hat)
    true_oof_covered = int(np.sum(oof_abs_err <= oof_half_widths))

    # 2. Fit deployed model on full DIII-D training states (for external held-out splits d3d_val / mast_val)
    full_core = _fit_pinet_core_strict(
        x_act,
        r_raw,
        shot_ids,
        n_folds=n_folds,
        ridge_alphas=ridge_alphas,
        min_feature_std=min_feature_std,
        conformal_alpha=conformal_alpha,
        n_mondrian_bins=n_mondrian_bins,
        s_max_override=s_max_override,
        seed=int(seed),
    )

    oof_stats = {
        "n_train_states": len(v_states),
        "n_train_shots": len(set(shot_ids)),
        "n_folds": k_outer,
        "n_active_features": len(active_keys),
        "n_dropped_constant_features": len(dropped_keys),
        "selected_ridge_alpha": float(full_core["best_alpha"]),
        "fold_selected_alphas": fold_selected_alphas,
        "lw_shrinkage": round(float(full_core["lw_shrink"]), 4),
        "s_max": round(float(full_core["s_max"]), 4),
        "q50_ood": round(float(full_core["q50_ood"]), 4),
        "q90_ood": round(float(full_core["q90_ood"]), 4),
        "ood_scale": round(float(full_core["ood_scale"]), 4),
        "oof_mean_g_ood": round(float(np.mean(oof_g_ood)), 4),
        "oof_residual_mae_physics_only": round(float(np.mean(oof_phys_only_err)), 4),
        "oof_residual_mae_bounded_b6": round(float(np.mean(oof_abs_err)), 4),
        "oof_predictions_by_state_id": {
            str(s.get("state_id", idx)): round(float(oof_y_hat[idx]), 6)
            for idx, s in enumerate(v_states)
        },
        "mondrian_bins": {
            "n_bins": len(full_core["mondrian_widths"]),
            "alpha": float(conformal_alpha),
            "edges": [round(e, 4) for e in full_core["edges"]],
            "counts": full_core["mondrian_counts"],
            "half_widths": [round(w, 4) for w in full_core["mondrian_widths"]],
            "empirical_oof_coverage": round(float(true_oof_covered / max(len(oof_abs_err), 1)), 4),
            "strict_nested_oof_coverage": True,
        },
    }

    return TaskPiNetConformalModel(
        task_id=task_id,
        active_feature_keys=active_keys,
        dropped_constant_keys=dropped_keys,
        x_mu=full_core["x_mu"].tolist(),
        x_sd=full_core["x_sd"].tolist(),
        lw_precision=full_core["lw_prec"].tolist(),
        lw_shrinkage=float(full_core["lw_shrink"]),
        ridge_alpha=float(full_core["best_alpha"]),
        ridge_weights=full_core["w_list"],
        ridge_intercepts=full_core["b_list"],
        r_offset=float(full_core["r_offset"]),
        s_max=float(full_core["s_max"]),
        d_m_med=float(full_core["d_m_med"]),
        sigma_med=float(full_core["sigma_med"]),
        q90_ood=float(full_core["q90_ood"]),
        ood_scale=float(full_core["ood_scale"]),
        mondrian_bin_edges=full_core["edges"],
        mondrian_half_widths=full_core["mondrian_widths"],
        oof_scores=full_core["in_scores"].tolist(),
        oof_stats=oof_stats,
    )


class Stage5B6PiNetBaseline:
    """Multi-task (`T1_beta_n`, `T2_li`, `T3_dbeta_dt`) honest CPU baseline B6 wrapper."""

    def __init__(self, models: dict[str, TaskPiNetConformalModel]) -> None:
        self.models = dict(models)

    @classmethod
    def fit(
        cls,
        train_states: Sequence[dict[str, Any]],
        *,
        tasks: Sequence[str] = AXIS_REALEXP_TASKS,
        n_folds: int = 5,
        ridge_alphas: Sequence[float] = DEFAULT_RIDGE_ALPHAS,
        min_feature_std: float = 1e-4,
        seed: int = 20261128,
    ) -> Stage5B6PiNetBaseline:
        """Fit strictly on DIII-D training states across all requested `RealExp` tasks."""
        models: dict[str, TaskPiNetConformalModel] = {}
        for idx, tid in enumerate(tasks):
            models[tid] = fit_task_b6_pinet_model(
                tid,
                train_states,
                n_folds=n_folds,
                ridge_alphas=ridge_alphas,
                min_feature_std=min_feature_std,
                seed=seed + 17 * idx,
            )
        return cls(models)

    def predict_state(self, task_id: str, state: dict[str, Any]) -> StatePrediction:
        return self.models[task_id].predict_state(state)

    def predict_pair(
        self,
        task_id: str,
        state_x: dict[str, Any],
        state_y: dict[str, Any],
    ) -> tuple[str | None, StatePrediction, StatePrediction]:
        """Score a `(state_x, state_y)` pair symmetrically; abstains cleanly on exact ties."""
        px, py = self.models[task_id].predict_states([state_x, state_y])
        if px.y_hat > py.y_hat:
            pred: str | None = "X"
        elif py.y_hat > px.y_hat:
            pred = "Y"
        else:
            pred = None
        return pred, px, py

    def tcc_ks_shift_diagnostic(
        self,
        states: Sequence[dict[str, Any]],
        alpha: float = 0.10,
    ) -> dict[str, Any]:
        """Run unlabeled prediction-time TCC-KS shift diagnostic across all fitted tasks."""
        per_task = {
            tid: mdl.tcc_ks_shift_diagnostic(states, alpha=alpha)
            for tid, mdl in sorted(self.models.items())
        }
        mean_g = float(np.mean([v["mean_g_ood"] for v in per_task.values()])) if per_task else 1.0
        mean_ks = float(np.mean([v["ks_stat"] for v in per_task.values()])) if per_task else 0.0
        mean_up = float(np.mean([v["ks_one_sided_shift"] for v in per_task.values()])) if per_task else 0.0
        return {
            "n_unique_states": len(states),
            "mean_g_ood": round(mean_g, 4),
            "mean_ks_stat": round(mean_ks, 4),
            "mean_ks_one_sided_shift": round(mean_up, 4),
            "per_task": per_task,
        }

    def to_dict(self) -> dict[str, Any]:
        return {tid: asdict(mdl) for tid, mdl in sorted(self.models.items())}


def _fit_b4_ridge_reference(
    train_states: Sequence[dict[str, Any]],
    alpha: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, float]]]:
    """Fit exact Stage-4 v2 B4 DIII-D-only Ridge baseline for apples-to-apples side-by-side comparison."""
    x_tr_all = _extract_raw_feature_matrix(train_states, V2_PHYS_INVARIANT_KEYS)
    mu = x_tr_all.mean(axis=0)
    sd = np.maximum(x_tr_all.std(axis=0), 1e-5)
    ridge_m: dict[str, tuple[np.ndarray, float]] = {}
    for tid in AXIS_REALEXP_TASKS:
        valid = [(s, _target_value_for_task(tid, s)) for s in train_states]
        valid = [(s, float(v)) for s, v in valid if v is not None]
        if not valid:
            continue
        x_m = (_extract_raw_feature_matrix([s for s, _ in valid], V2_PHYS_INVARIANT_KEYS) - mu) / sd
        y_m = np.asarray([v for _, v in valid], dtype=np.float64)
        ridge_m[tid] = _fit_ridge(x_m, y_m, alpha=alpha)
    return mu, sd, ridge_m


def _pred_y_rate(preds: Sequence[str | None]) -> float | None:
    valid = [p for p in preds if p in ("X", "Y")]
    if not valid:
        return None
    return round(float(sum(1 for p in valid if p == "Y") / len(valid)), 4)


def _extract_realexp_summary(stats: dict[str, Any], preds: Sequence[str | None]) -> dict[str, Any]:
    re_ax = stats.get("per_axis", {}).get("RealExp")
    per_task = {
        tid: stats["per_task"][tid]
        for tid in AXIS_REALEXP_TASKS
        if tid in stats.get("per_task", {})
    }
    return {
        "RealExp": re_ax,
        "per_task": per_task,
        "pred_y_rate": _pred_y_rate(preds),
    }


def evaluate_b6_on_splits(
    data_dir: Path,
    splits: Sequence[str],
    out_json: Path,
    *,
    confirm_locked_blind: bool = False,
    n_folds: int = 5,
    seed: int = 20261128,
) -> dict[str, Any]:
    """Fit B6 on DIII-D train, evaluate requested splits, write JSON + `.items.jsonl`, and verify EXACT recount."""
    enforce_locked_blind_guard(splits, confirm_locked_blind=confirm_locked_blind)

    train_states = load_jsonl(data_dir / "states_d3d_train.jsonl")
    if not all(str(s["machine"]) == "DIII-D" for s in train_states):
        raise AssertionError("MAST state leaked into states_d3d_train!")

    b6 = Stage5B6PiNetBaseline.fit(train_states, n_folds=n_folds, seed=seed)
    b4_mu, b4_sd, b4_ridge = _fit_b4_ridge_reference(train_states, alpha=10.0)

    split_records: dict[str, list[dict[str, Any]]] = {}
    split_sha256: dict[str, str] = {}
    split_stats: dict[str, dict[str, Any]] = {}
    comparison: dict[str, dict[str, Any]] = {}
    item_rows: list[dict[str, Any]] = []

    for sp in splits:
        sp_path = resolve_split_jsonl(data_dir, sp)
        recs = load_jsonl(sp_path)
        split_records[sp] = recs
        split_sha256[sp] = _sha256_file(sp_path)

        p_b6: list[str | None] = []
        p_b3: list[str | None] = []
        p_b3_phys: list[str | None] = []
        p_b4: list[str | None] = []
        g_ood_vals: list[float] = []
        unique_realexp_states: dict[str, dict[str, Any]] = {}

        for rec in recs:
            tid = str(rec["task_id"])
            if tid in b6.models:
                sx, sy = rec["state_x"], rec["state_y"]
                unique_realexp_states[str(sx.get("state_id", id(sx)))] = sx
                unique_realexp_states[str(sy.get("state_id", id(sy)))] = sy

                pred_b6, dx, dy = b6.predict_pair(tid, sx, sy)
                p_b6.append(pred_b6)
                g_ood_vals.extend([dx.g_ood, dy.g_ood])

                # B3 single proxy (exact Stage-4 v2 proxy_x > proxy_y)
                px_val, py_val = float(rec["proxy_x"]), float(rec["proxy_y"])
                p_b3.append("X" if px_val > py_val else ("Y" if py_val > px_val else None))

                # Pure physics anchor y_phys (B6 with g_OOD == 0)
                p_b3_phys.append("X" if dx.y_phys > dy.y_phys else ("Y" if dy.y_phys > dx.y_phys else None))

                # B4 DIII-D-only linear Ridge reference
                wr, br = b4_ridge[tid]
                fx = (_extract_raw_feature_matrix([sx], V2_PHYS_INVARIANT_KEYS)[0] - b4_mu) / b4_sd
                fy = (_extract_raw_feature_matrix([sy], V2_PHYS_INVARIANT_KEYS)[0] - b4_mu) / b4_sd
                vx, vy = float(fx @ wr + br), float(fy @ wr + br)
                p_b4.append("X" if vx > vy else ("Y" if vy > vx else None))

                ans_line = f"ANSWER: {pred_b6}" if pred_b6 in ("X", "Y") else "ABSTAIN"
                raw_txt = (
                    f"B6_pinet task={tid} y_hat_x={dx.y_hat:.6f} y_hat_y={dy.y_hat:.6f} "
                    f"y_phys_x={dx.y_phys:.6f} y_phys_y={dy.y_phys:.6f} "
                    f"g_ood_x={dx.g_ood:.4f} g_ood_y={dy.g_ood:.4f}\n{ans_line}"
                )
            else:
                p_b6.append(None)
                p_b3.append(None)
                p_b3_phys.append(None)
                p_b4.append(None)
                raw_txt = f"B6_pinet task={tid} axis={rec['axis']} status=ABSTAIN_NON_REALEXP"

            item_rows.append(
                {
                    "split": sp,
                    "axis": rec["axis"],
                    "cluster_id": rec["cluster_id"],
                    "member_id": rec["member_id"],
                    "pair_id": rec["pair_id"],
                    "task_id": tid,
                    "answer": rec["answer"],
                    "pred": p_b6[-1],
                    "correct": p_b6[-1] == rec["answer"],
                    "hit_max_tokens": False,
                    "budget_forced": False,
                    "new_tokens": 0,
                    "raw_text": raw_txt,
                }
            )

        zeros = [False] * len(recs)
        z_tok = [0] * len(recs)
        st_b6, _ = score_v2_predictions(recs, p_b6, zeros, z_tok)
        st_b3, _ = score_v2_predictions(recs, p_b3, zeros, z_tok)
        st_b3_phys, _ = score_v2_predictions(recs, p_b3_phys, zeros, z_tok)
        st_b4, _ = score_v2_predictions(recs, p_b4, zeros, z_tok)

        tcc_diag = b6.tcc_ks_shift_diagnostic(list(unique_realexp_states.values()))
        # Out-of-sample held-out conformal coverage evaluated strictly on separate split states
        heldout_cov: dict[str, Any] = {}
        uniq_list = list(unique_realexp_states.values())
        for tid, mdl in sorted(b6.models.items()):
            valid_st = [(s, _target_value_for_task(tid, s)) for s in uniq_list]
            valid_st = [(s, float(v)) for s, v in valid_st if v is not None]
            if not valid_st:
                continue
            preds_s = mdl.predict_states([s for s, _ in valid_st])
            errs = [
                abs(transform_realexp_target(tid, v) - pr.y_hat)
                for (_, v), pr in zip(valid_st, preds_s)
            ]
            cov_hits = sum(1 for err, pr in zip(errs, preds_s) if err <= pr.conformal_half_width)
            heldout_cov[tid] = {
                "n_states": len(valid_st),
                "covered": int(cov_hits),
                "empirical_coverage": round(float(cov_hits / len(valid_st)), 4),
                "mean_abs_err": round(float(np.mean(errs)), 4),
                "mean_half_width": round(float(np.mean([pr.conformal_half_width for pr in preds_s])), 4),
            }
        st_b6["pred_y_rate"] = _pred_y_rate(p_b6)
        st_b6["mean_g_ood"] = round(float(np.mean(g_ood_vals)), 4) if g_ood_vals else None
        st_b6["tcc_ks_shift"] = tcc_diag
        st_b6["heldout_conformal_coverage"] = heldout_cov
        split_stats[sp] = st_b6

        b6_re = _extract_realexp_summary(st_b6, p_b6)
        b3_re = _extract_realexp_summary(st_b3, p_b3)
        b3p_re = _extract_realexp_summary(st_b3_phys, p_b3_phys)
        b4_re = _extract_realexp_summary(st_b4, p_b4)

        b6_h = float(b6_re["RealExp"]["hcpa"]) if b6_re["RealExp"] else 0.0
        b3_h = float(b3_re["RealExp"]["hcpa"]) if b3_re["RealExp"] else 0.0
        b4_h = float(b4_re["RealExp"]["hcpa"]) if b4_re["RealExp"] else 0.0
        comparison[sp] = {
            "B6_pinet_conformal": {**b6_re, "mean_g_ood": st_b6["mean_g_ood"]},
            "B3_single_proxy": b3_re,
            "B3_phys_anchor": b3p_re,
            "B4_ridge_d3d_only": b4_re,
            "delta_b6_minus_b3_pp": round(100.0 * (b6_h - b3_h), 2),
            "delta_b6_minus_b4_pp": round(100.0 * (b6_h - b4_h), 2),
        }

    # Write `.items.jsonl` and perform independent EXACT recount from raw_text
    out_json.parent.mkdir(parents=True, exist_ok=True)
    items_path = out_json.with_suffix(".items.jsonl")
    items_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in item_rows) + "\n", encoding="utf-8")

    reloaded = load_jsonl(items_path)
    by_sp_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in reloaded:
        by_sp_rows[str(r["split"])].append(r)

    recount_ok = True
    for sp, recs in split_records.items():
        sp_rows = by_sp_rows.get(sp, [])
        if len(sp_rows) != len(recs):
            recount_ok = False
            continue
        re_preds = [parse_xy_answer(str(r["raw_text"]), require_closed_think=False) for r in sp_rows]
        re_cuts = [bool(r["hit_max_tokens"]) for r in sp_rows]
        re_toks = [int(r["new_tokens"]) for r in sp_rows]
        re_st, _ = score_v2_predictions(recs, re_preds, re_cuts, re_toks)
        if re_st["hcpa_hits"] != split_stats[sp]["hcpa_hits"] or re_st["cutoff_count"] != split_stats[sp]["cutoff_count"]:
            recount_ok = False
        for ax, ax_rep in split_stats[sp]["per_axis"].items():
            if re_st["per_axis"][ax]["hits"] != ax_rep["hits"]:
                recount_ok = False
    if not recount_ok:
        raise AssertionError(f"Independent .items.jsonl recount failed for {out_json}!")

    payload = {
        "schema_version": "hcpa_stage5_b6_pinet_v1",
        "metadata": {
            "mode": "b6_pinet_conformal_cpu",
            "enable_thinking": False,
            "data_dir": str(data_dir),
            "splits": list(splits),
            "split_sha256": split_sha256,
            "d3d_train_shots": len({str(s["shot_id"]) for s in train_states}),
            "d3d_train_states": len(train_states),
            "mast_shots_in_training": 0,
            "zero_efit_inputs": True,
            "n_folds": int(n_folds),
            "seed": int(seed),
            "active_feature_keys_by_task": {tid: mdl.active_feature_keys for tid, mdl in sorted(b6.models.items())},
            "dropped_constant_keys_by_task": {tid: mdl.dropped_constant_keys for tid, mdl in sorted(b6.models.items())},
            "items_evidence": {
                "path": str(items_path),
                "n_rows": len(item_rows),
                "sha256": _sha256_file(items_path),
                "recount_status": "EXACT",
            },
        },
        "oof_calibration": {
            tid: {k: v for k, v in mdl.oof_stats.items() if k != "oof_predictions_by_state_id"}
            for tid, mdl in sorted(b6.models.items())
        },
        "splits": split_stats,
        "comparison": comparison,
    }
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run standalone honest CPU baseline B6 (pi-Net bounded physics residual + Mondrian conformal OOD trust)."
    )
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--splits", type=str, required=True, help="Comma-separated split names (e.g. d3d_val,mast_val).")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument(
        "--confirm-locked-blind",
        action="store_true",
        default=False,
        help="Required explicit confirmation to touch any `*blind*` split.",
    )
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261128)
    args = p.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not splits:
        raise ValueError("--splits must specify at least one split")
    payload = evaluate_b6_on_splits(
        args.data_dir,
        splits,
        args.out_json,
        confirm_locked_blind=args.confirm_locked_blind,
        n_folds=args.n_folds,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "recount": payload["metadata"]["items_evidence"]["recount_status"],
                "dropped_constant_keys": payload["metadata"]["dropped_constant_keys_by_task"],
                "oof_calibration": payload["oof_calibration"],
                "comparison": payload["comparison"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
