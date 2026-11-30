"""Behavioral tests for Stage-4/5 2-way cluster-x-seed bootstrap, strict recounting, and B6 pi-Net + Conformal OOD."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hcpa.stage4_v2_data import AXIS_REALEXP_TASKS, V2_PHYS_INVARIANT_KEYS
from hcpa.stage4_v2_report import (
    _cluster_paired_ci,
    _cluster_paired_ci_multi_seed,
    _extract_text_law,
    _format_ret_law_group,
    _recount_file,
)
from hcpa.stage5_b6_pinet import (
    Stage5B6PiNetBaseline,
    compute_physics_proxy,
    enforce_locked_blind_guard,
    evaluate_b6_on_splits,
    fit_task_b6_pinet_model,
)


def _naive_seed_avg_cluster_ci(
    hits_a_list: list[dict[tuple[str, str, str], int]],
    hits_b_list: list[dict[tuple[str, str, str], int]],
    cluster_map: dict[tuple[str, str], str],
    split: str,
    axis: str,
    n_boot: int = 10000,
    seed: int = 20261128,
) -> tuple[float, float]:
    """Reference implementation of the old naive seed-averaged cluster bootstrap (masks seed variance)."""
    keys = sorted(k for k in hits_a_list[0] if k[0] == split and k[1] == axis and k in hits_b_list[0])
    by_c: dict[str, list[tuple[float, float]]] = {}
    for k in keys:
        pa = float(np.mean([h[k] for h in hits_a_list]))
        pb = float(np.mean([h[k] for h in hits_b_list]))
        by_c.setdefault(cluster_map[(split, k[2])], []).append((pa, pb))
    c_arr = [(sum(a for a, _ in by_c[c]), sum(b for _, b in by_c[c]), len(by_c[c])) for c in sorted(by_c)]
    rng = np.random.default_rng(seed)
    a_v = np.array([x[0] for x in c_arr], dtype=np.float64)
    b_v = np.array([x[1] for x in c_arr], dtype=np.float64)
    n_v = np.array([x[2] for x in c_arr], dtype=np.float64)
    idx = rng.integers(0, len(c_arr), size=(n_boot, len(c_arr)))
    diffs = (a_v[idx].sum(axis=1) - b_v[idx].sum(axis=1)) / n_v[idx].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def _make_seed_hit_dicts(
    totals_per_seed: list[int],
    n_pairs: int = 60,
    n_clusters: int = 20,
    split: str = "d3d_blind",
    axis: str = "U_eq",
    rng_seed: int = 123,
) -> tuple[list[dict[tuple[str, str, str], int]], dict[tuple[str, str], str]]:
    """Construct synthetic per-seed pair-hit dicts with exact requested hit totals across balanced clusters."""
    rng = np.random.default_rng(rng_seed)
    cluster_map: dict[tuple[str, str], str] = {}
    pids = [f"p{i:03d}" for i in range(n_pairs)]
    for i, pid in enumerate(pids):
        cluster_map[(split, pid)] = f"blk{i % n_clusters:02d}"
    out: list[dict[tuple[str, str, str], int]] = []
    for tot in totals_per_seed:
        arr = np.zeros(n_pairs, dtype=int)
        arr[:tot] = 1
        rng.shuffle(arr)
        out.append({(split, axis, pid): int(v) for pid, v in zip(pids, arr)})
    return out, cluster_map


def _make_synthetic_plasma_state(
    shot_id: str,
    state_idx: int,
    rng: np.random.Generator,
    *,
    machine: str = "DIII-D",
    ood_shift: float = 0.0,
    constant_machine_keys: bool = True,
) -> dict[str, Any]:
    """Generate a synthetic plasma state where true targets follow physics + nonlinear/linear residual."""
    # Latent dimensionless coordinates (shifted strongly on OOD states)
    z = rng.normal(loc=ood_shift, scale=1.0, size=len(V2_PHYS_INVARIANT_KEYS))
    ip: dict[str, float] = {}
    for i, k in enumerate(V2_PHYS_INVARIANT_KEYS):
        ip[k] = float(np.sinh(0.45 * z[i]))

    # Ensure strictly positive physics-proxy quantities with wide dynamic range
    ip["beta_e_proxy"] = float(np.exp(rng.normal(0.0, 0.7)))
    ip["te_peaking"] = float(np.exp(0.6 + rng.normal(0.0, 0.35)))
    ip["dip_dt_rel"] = float(rng.normal(0.0, 0.6))
    ip["dpe_dt_rel"] = float(rng.normal(0.0, 1.4))
    ip["has_causal_past"] = 1.0

    # Optionally pin two columns to exact constants on DIII-D (and different constants on OOD)
    if constant_machine_keys:
        ip["aspect_ratio_phys"] = 0.96974 if machine == "DIII-D" else 0.61500
        ip["q95_phys"] = 0.87585 if machine == "DIII-D" else 0.57580

    # Ground truth:
    # - In-distribution (ood_shift == 0): true residual is a strong linear function of dimensionless features
    #   (so a learned residual beats y_phys decisively on ID!).
    # - Out-of-distribution (ood_shift != 0): true target follows the universal physics law y_phys ONLY,
    #   while shifted features would cause an unconstrained linear Ridge to explode!
    f_edge = math.asinh(ip["edge_pedestal_ratio"])
    f_quad = math.asinh(ip["pf_quadrupole_norm"])
    f_corr = math.asinh(ip["te_ne_corr"])
    f_dte = math.asinh(ip["dte_dt_rel"])
    id_weight = 1.0 if abs(ood_shift) < 1e-6 else 0.0

    y_phys_t1 = math.log(max(ip["beta_e_proxy"], 1e-4))
    y_phys_t2 = math.log(max(ip["te_peaking"], 1e-4)) - 0.35 * math.asinh(ip["dip_dt_rel"])
    y_phys_t3 = math.asinh(ip["dpe_dt_rel"])

    r_t1 = id_weight * (0.45 * f_edge + 0.35 * f_quad - 0.25 * f_corr) + float(rng.normal(0.0, 0.04))
    r_t2 = id_weight * (-0.30 * f_edge + 0.35 * f_quad + 0.20 * f_corr) + float(rng.normal(0.0, 0.03))
    r_t3 = id_weight * (0.60 * f_dte + 0.45 * f_edge - 0.35 * f_quad) + float(rng.normal(0.0, 0.05))

    return {
        "state_id": f"{machine}:{shot_id}:i{state_idx}",
        "machine": machine,
        "shot_id": shot_id,
        "time_s": 0.5 + 0.2 * state_idx,
        "input_physics": ip,
        "targets": {
            "beta_n": float(np.exp(y_phys_t1 + r_t1)),
            "li": float(np.exp(y_phys_t2 + r_t2)),
            "future_dbeta_n_rate": float(np.sinh(y_phys_t3 + r_t3)),
        },
    }


def _build_synthetic_pairs(
    states: list[dict[str, Any]],
    split_name: str,
    n_pairs_per_task: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Build balanced two-branch `(A, B)` pair records across `T1_beta_n`, `T2_li`, `T3_dbeta_dt`."""
    target_key = {"T1_beta_n": "beta_n", "T2_li": "li", "T3_dbeta_dt": "future_dbeta_n_rate"}
    proxy_key = {"T1_beta_n": "beta_e_proxy", "T2_li": "te_peaking", "T3_dbeta_dt": "dpe_dt_rel"}
    recs: list[dict[str, Any]] = []
    for tid in AXIS_REALEXP_TASKS:
        made = 0
        attempts = 0
        while made < n_pairs_per_task and attempts < 5000:
            attempts += 1
            i, j = int(rng.integers(0, len(states))), int(rng.integers(0, len(states)))
            if i == j or states[i]["shot_id"] == states[j]["shot_id"]:
                continue
            sx, sy = states[i], states[j]
            vx = float(sx["targets"][target_key[tid]])
            vy = float(sy["targets"][target_key[tid]])
            if abs(vx - vy) < 0.05:
                continue
            pid = f"{split_name}_{tid}_p{made:04d}"
            cid = f"{split_name}_blk{made % 10:02d}"
            px = float(sx["input_physics"][proxy_key[tid]])
            py = float(sy["input_physics"][proxy_key[tid]])
            is_opp = bool((vy - vx) * (py - px) < 0.0)
            for branch, (a_st, b_st, va, vb, pa, pb) in (
                ("A", (sx, sy, vx, vy, px, py)),
                ("B", (sy, sx, vy, vx, py, px)),
            ):
                recs.append(
                    {
                        "member_id": f"{pid}_{branch}",
                        "pair_id": pid,
                        "cluster_id": cid,
                        "branch": branch,
                        "split": split_name,
                        "axis": "RealExp",
                        "task_id": tid,
                        "is_proxy_opposing": is_opp,
                        "answer": "X" if va > vb else "Y",
                        "target_x": va,
                        "target_y": vb,
                        "proxy_x": pa,
                        "proxy_y": pb,
                        "state_x": a_st,
                        "state_y": b_st,
                    }
                )
            made += 1
    return recs


def test_two_way_cluster_x_seed_bootstrap_widens_ci_on_high_variance_seeds() -> None:
    """2-way (cluster x seed) bootstrap must widen CI substantially vs naive seed-averaged bootstrap on [34,17,37] vs [42,29,39]."""
    arm_a, cmap = _make_seed_hit_dicts([34, 17, 37], n_pairs=60, n_clusters=20, rng_seed=11)
    arm_b, _ = _make_seed_hit_dicts([42, 29, 39], n_pairs=60, n_clusters=20, rng_seed=29)

    naive_lo, naive_hi = _naive_seed_avg_cluster_ci(arm_a, arm_b, cmap, "d3d_blind", "U_eq", n_boot=10000, seed=20261128)
    two_way = _cluster_paired_ci_multi_seed(arm_a, arm_b, cmap, "d3d_blind", "U_eq", n_boot=10000, seed=20261128)

    naive_width = naive_hi - naive_lo
    two_way_width = two_way["ci_hi"] - two_way["ci_lo"]
    assert two_way["bootstrap_mode"] == "2way_cluster_x_seed"
    assert two_way["n_seeds_a"] == 3 and two_way["n_seeds_b"] == 3
    assert math.isclose(two_way["mean_a"], (34 + 17 + 37) / 3.0, abs_tol=1e-9)
    assert math.isclose(two_way["mean_b"], (42 + 29 + 39) / 3.0, abs_tol=1e-9)
    # High seed variance MUST widen the 95% CI dramatically (by >= 1.5x) and span zero (`ns`)
    assert two_way_width > 1.5 * naive_width, (
        f"Expected 2-way cluster x seed CI width ({two_way_width:.4f}) to exceed 1.5x naive width ({naive_width:.4f})"
    )
    assert two_way["ci_lo"] < 0.0 < two_way["ci_hi"], (
        f"Expected 2-way CI to span zero under high seed variance [34,17,37] vs [42,29,39], got [{two_way['ci_lo']:.4f}, {two_way['ci_hi']:.4f}]"
    )
    assert two_way["sig"] == "ns"

    # Single-seed mode collapses cleanly to single-seed cluster bootstrap
    single_ref = _cluster_paired_ci(arm_a[0], arm_b[0], cmap, "d3d_blind", "U_eq", n_boot=10000, seed=20261128)
    single_via_multi = _cluster_paired_ci_multi_seed([arm_a[0]], [arm_b[0]], cmap, "d3d_blind", "U_eq", n_boot=10000, seed=20261128)
    assert math.isclose(single_via_multi["delta"], single_ref["delta"], abs_tol=1e-12)
    assert math.isclose(single_via_multi["ci_lo"], single_ref["ci_lo"], abs_tol=1e-12)
    assert math.isclose(single_via_multi["ci_hi"], single_ref["ci_hi"], abs_tol=1e-12)


def test_recount_strict_closed_think_records_unclosed_and_supports_text_law_v3(tmp_path: Path) -> None:
    """Default `require_closed_think=True` rejects unclosed `<think>` traces and records `n_unclosed_think`."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    recs = [
        {"member_id": "p0_A", "pair_id": "p0", "cluster_id": "c0", "split": "d3d_val", "axis": "U_eq", "task_id": "U1_tau_R", "answer": "X", "is_proxy_opposing": False},
        {"member_id": "p0_B", "pair_id": "p0", "cluster_id": "c0", "split": "d3d_val", "axis": "U_eq", "task_id": "U1_tau_R", "answer": "Y", "is_proxy_opposing": False},
    ]
    (data_dir / "stage4_v3_d3d_val.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    # Case 1: unclosed thinking trace (missing `</think>`) claiming 1/1 hit under lax parser
    jpath = tmp_path / "run_unclosed.json"
    items = [
        {"split": "d3d_val", "axis": "U_eq", "cluster_id": "c0", "member_id": "p0_A", "pair_id": "p0", "task_id": "U1_tau_R", "answer": "X", "hit_max_tokens": False, "new_tokens": 50, "raw_text": "thinking without closing tag\nANSWER: X"},
        {"split": "d3d_val", "axis": "U_eq", "cluster_id": "c0", "member_id": "p0_B", "pair_id": "p0", "task_id": "U1_tau_R", "answer": "Y", "hit_max_tokens": False, "new_tokens": 50, "raw_text": "<think>ok</think>\nANSWER: Y"},
    ]
    jpath.with_suffix(".items.jsonl").write_text("\n".join(json.dumps(r) for r in items) + "\n", encoding="utf-8")
    summary = {
        "splits": {
            "d3d_val": {
                "hcpa_hits": 1,
                "cutoff_count": 0,
                "per_axis": {"U_eq": {"hits": 1, "total": 1}},
            }
        }
    }
    jpath.write_text(json.dumps(summary), encoding="utf-8")

    strict_res = _recount_file(jpath, data_dir)  # default require_closed_think=True
    assert strict_res["require_closed_think"] is True
    assert strict_res["n_unclosed_think"] == 1
    assert strict_res["recount"].startswith("MISMATCH("), "Strict recount must flag hit inflation from unclosed think"

    lax_res = _recount_file(jpath, data_dir, require_closed_think=False)
    assert lax_res["recount"] == "EXACT"
    assert lax_res["n_unclosed_think"] == 1
    assert math.isclose(lax_res["pred_y_rate_overall"], 0.5, abs_tol=1e-9)

    # Non-thinking artifacts (e.g., B6 CPU baseline with metadata.enable_thinking=False) recount EXACT under default strict mode!
    jpath_nothink = tmp_path / "run_b6_nothink.json"
    jpath_nothink.with_suffix(".items.jsonl").write_text("\n".join(json.dumps(r) for r in items) + "\n", encoding="utf-8")
    summary_nothink = {**summary, "metadata": {"enable_thinking": False}}
    jpath_nothink.write_text(json.dumps(summary_nothink), encoding="utf-8")
    b6_rec = _recount_file(jpath_nothink, data_dir)  # default require_closed_think=True
    assert b6_rec["recount"] == "EXACT"
    assert b6_rec["effective_require_closed_think"] is False
    assert b6_rec["n_unclosed_think"] == 0

    # Programmatic Ret/Law helper reads real producer keys (text_law_v3_think / text_law_v3_nothink) ahead of v2 fallback!
    real_producer_group = [
        {
            "general_retention": {"hits": 49, "n_items": 50},
            "text_law_v2": {"pair_hits": 12, "n_pairs": 15},
            "text_law_v3_nothink": {"pair_hits": 50, "n_pairs": 60},
            "text_law_v3_think": {"pair_hits": 54, "n_pairs": 60},
        },
        {
            "general_retention": {"hits": 50, "n_items": 50},
            "text_law_v2": {"pair_hits": 13, "n_pairs": 15},
            "text_law_v3_nothink": {"pair_hits": 52, "n_pairs": 60},
            "text_law_v3_think": {"pair_hits": 56, "n_pairs": 60},
        },
    ]
    assert _extract_text_law(real_producer_group[0]) == (54, 60, "v3:think")
    assert _format_ret_law_group(real_producer_group) == "49.5/50 / 55.0/60 (v3:think)"
    only_v3_nothink = {"text_law_v3_nothink": {"pair_hits": 51, "n_pairs": 60}}
    assert _extract_text_law(only_v3_nothink) == (51, 60, "v3:nothink")


def test_b6_pinet_ood_trust_gate_id_vs_ood_and_constant_column_drop() -> None:
    """On ID synthetic points g_OOD ~= 1 (beats y_phys); on shifted OOD g_OOD -> 0 (falls back to y_phys, unlike linear Ridge)."""
    rng = np.random.default_rng(20261128)
    train_states = [
        _make_synthetic_plasma_state(f"d3d_tr_{i // 3:03d}", i % 3, rng, machine="DIII-D", ood_shift=0.0, constant_machine_keys=True)
        for i in range(150)
    ]
    id_states = [
        _make_synthetic_plasma_state(f"d3d_id_{i // 2:03d}", i % 2, rng, machine="DIII-D", ood_shift=0.0, constant_machine_keys=True)
        for i in range(60)
    ]
    ood_states = [
        _make_synthetic_plasma_state(f"mast_ood_{i // 2:03d}", i % 2, rng, machine="MAST", ood_shift=5.5, constant_machine_keys=True)
        for i in range(60)
    ]

    mdl = fit_task_b6_pinet_model("T1_beta_n", train_states, n_folds=5, seed=20261128)

    # Constant machine-ID columns must be automatically dropped (zero leakage!)
    assert "aspect_ratio_phys" in mdl.dropped_constant_keys
    assert "q95_phys" in mdl.dropped_constant_keys
    assert "aspect_ratio_phys" not in mdl.active_feature_keys
    assert "q95_phys" not in mdl.active_feature_keys

    # In-distribution: g_OOD ~= 1 and learned bounded residual significantly beats pure y_phys!
    id_preds = mdl.predict_states(id_states)
    id_g = np.array([p.g_ood for p in id_preds])
    id_y_true = np.array([math.log(s["targets"]["beta_n"]) for s in id_states])
    id_y_phys = np.array([p.y_phys for p in id_preds])
    id_y_hat = np.array([p.y_hat for p in id_preds])
    mae_phys_id = float(np.mean(np.abs(id_y_true - id_y_phys)))
    mae_b6_id = float(np.mean(np.abs(id_y_true - id_y_hat)))
    assert float(np.mean(id_g)) > 0.88, f"Expected ID mean g_OOD > 0.88, got {np.mean(id_g):.4f}"
    assert mae_b6_id < 0.65 * mae_phys_id, (
        f"Expected B6 ID MAE ({mae_b6_id:.4f}) to beat y_phys MAE ({mae_phys_id:.4f}) by >35%"
    )

    # Shifted OOD: g_OOD -> 0, so B6 falls back smoothly to y_phys while raw linear Ridge residual explodes!
    ood_preds = mdl.predict_states(ood_states)
    ood_g = np.array([p.g_ood for p in ood_preds])
    ood_y_true = np.array([math.log(s["targets"]["beta_n"]) for s in ood_states])
    ood_y_phys = np.array([p.y_phys for p in ood_preds])
    ood_y_hat = np.array([p.y_hat for p in ood_preds])
    ood_linear_ridge = ood_y_phys + np.array([p.r_hat for p in ood_preds])

    assert float(np.mean(ood_g)) < 0.05, f"Expected OOD mean g_OOD < 0.05, got {np.mean(ood_g):.4f}"
    max_fallback_diff = float(np.max(np.abs(ood_y_hat - (ood_y_phys + mdl.r_offset))))
    assert max_fallback_diff < 0.05, (
        f"Expected OOD B6 predictions to fall back smoothly to y_phys + r_offset (diff < 0.05), got {max_fallback_diff:.4f}"
    )
    mae_b6_ood = float(np.mean(np.abs(ood_y_true - ood_y_hat)))
    mae_ridge_ood = float(np.mean(np.abs(ood_y_true - ood_linear_ridge)))
    assert mae_b6_ood < 0.25 * mae_ridge_ood, (
        f"Expected B6 OOD MAE ({mae_b6_ood:.4f}) to avoid linear Ridge explosion ({mae_ridge_ood:.4f})"
    )

    # TCC-KS unlabeled shift diagnostic detects strong shift on OOD vs small shift on ID
    ks_id = mdl.tcc_ks_shift_diagnostic(id_states)
    ks_ood = mdl.tcc_ks_shift_diagnostic(ood_states)
    assert ks_ood["ks_one_sided_shift"] > 0.90 and ks_id["ks_one_sided_shift"] < 0.35

    # Strict training hygiene assertions: refuse MAST training data and efit_* keys
    with pytest.raises(AssertionError, match="Non-DIII-D"):
        fit_task_b6_pinet_model("T1_beta_n", train_states[:20] + ood_states[:2])
    with pytest.raises(AssertionError, match="efit_"):
        fit_task_b6_pinet_model("T1_beta_n", train_states, feature_keys=("efit_beta_n", "te_peaking"))


def test_b6_locked_blind_guard_and_end_to_end_recount(tmp_path: Path) -> None:
    """Locked `*blind*` splits raise `PermissionError` without `--confirm-locked-blind`; dev splits run & recount EXACT."""
    with pytest.raises(PermissionError, match="confirm-locked-blind"):
        enforce_locked_blind_guard(["d3d_val", "mast_blind"], confirm_locked_blind=False)
    with pytest.raises(PermissionError, match="confirm-locked-blind"):
        enforce_locked_blind_guard(["d3d_blind"], confirm_locked_blind=False)
    # Explicit confirmation allows evaluation
    enforce_locked_blind_guard(["d3d_blind", "mast_blind"], confirm_locked_blind=True)

    # Build miniature end-to-end synthetic v3 dataset directory
    rng = np.random.default_rng(77)
    data_dir = tmp_path / "stage4_data_v3_synth"
    data_dir.mkdir()
    train_states = [
        _make_synthetic_plasma_state(f"d3d_tr_{i // 3:03d}", i % 3, rng, machine="DIII-D", ood_shift=0.0)
        for i in range(150)
    ]
    val_states = [
        _make_synthetic_plasma_state(f"d3d_va_{i // 2:03d}", i % 2, rng, machine="DIII-D", ood_shift=0.0)
        for i in range(40)
    ]
    mast_states = [
        _make_synthetic_plasma_state(f"mast_va_{i // 2:03d}", i % 2, rng, machine="MAST", ood_shift=5.5)
        for i in range(40)
    ]
    (data_dir / "states_d3d_train.jsonl").write_text("\n".join(json.dumps(s) for s in train_states) + "\n", encoding="utf-8")

    d3d_val_recs = _build_synthetic_pairs(val_states, "d3d_val", n_pairs_per_task=12, rng=rng)
    mast_val_recs = _build_synthetic_pairs(mast_states, "mast_val", n_pairs_per_task=12, rng=rng)
    (data_dir / "stage4_v3_d3d_val.jsonl").write_text("\n".join(json.dumps(r) for r in d3d_val_recs) + "\n", encoding="utf-8")
    (data_dir / "stage4_v3_mast_val.jsonl").write_text("\n".join(json.dumps(r) for r in mast_val_recs) + "\n", encoding="utf-8")
    (data_dir / "stage4_v3_mast_blind.jsonl").write_text("\n".join(json.dumps(r) for r in mast_val_recs) + "\n", encoding="utf-8")

    out_json = tmp_path / "b6_out.json"
    with pytest.raises(PermissionError, match="confirm-locked-blind"):
        evaluate_b6_on_splits(data_dir, ["d3d_val", "mast_blind"], out_json, confirm_locked_blind=False)

    payload = evaluate_b6_on_splits(data_dir, ["d3d_val", "mast_val"], out_json, confirm_locked_blind=False, seed=20261128)
    assert out_json.exists() and out_json.with_suffix(".items.jsonl").exists()
    assert payload["metadata"]["mast_shots_in_training"] == 0
    assert payload["metadata"]["zero_efit_inputs"] is True
    assert payload["metadata"]["items_evidence"]["recount_status"] == "EXACT"

    # Cross-check independent report recount under DEFAULT require_closed_think=True (honors enable_thinking=False!)
    rec_check = _recount_file(out_json, data_dir)
    assert rec_check["recount"] == "EXACT"
    assert rec_check["effective_require_closed_think"] is False
    assert rec_check["n_unclosed_think"] == 0

    # ID vs OOD comparison invariants
    d3d_cmp = payload["comparison"]["d3d_val"]
    mast_cmp = payload["comparison"]["mast_val"]
    assert d3d_cmp["B6_pinet_conformal"]["pred_y_rate"] == 0.5
    assert mast_cmp["B6_pinet_conformal"]["pred_y_rate"] == 0.5
    assert payload["splits"]["d3d_val"]["mean_g_ood"] > 0.85
    assert payload["splits"]["mast_val"]["mean_g_ood"] < 0.05
    assert d3d_cmp["B6_pinet_conformal"]["RealExp"]["hcpa"] >= d3d_cmp["B3_single_proxy"]["RealExp"]["hcpa"]
    assert mast_cmp["B6_pinet_conformal"]["RealExp"]["hcpa"] > mast_cmp["B4_ridge_d3d_only"]["RealExp"]["hcpa"]

    # Verify T2 physics proxy includes inductive ramp term (-0.35 * asinh(dip_dt_rel))
    s_pos = _make_synthetic_plasma_state("ramp_p", 0, rng)
    s_neg = json.loads(json.dumps(s_pos))
    s_pos["input_physics"]["dip_dt_rel"] = 2.0
    s_neg["input_physics"]["dip_dt_rel"] = -2.0
    assert compute_physics_proxy("T2_li", s_pos) < compute_physics_proxy("T2_li", s_neg)
    # Multi-task wrapper fits cleanly across all 3 RealExp tasks
    b6 = Stage5B6PiNetBaseline.fit(train_states, seed=20261128)
    assert set(b6.models.keys()) == set(AXIS_REALEXP_TASKS)


def test_b6_nonzero_r_offset_conformal_coverage_and_python_optimize_gate() -> None:
    """Verify predict_states restores r_offset for ~90% Mondrian coverage AND anti-leakage holds under `python -O`."""
    rng = np.random.default_rng(20261129)
    offset_true = 1.35
    train_states = []
    for i in range(180):
        s = _make_synthetic_plasma_state(f"d3d_tr_{i // 3:03d}", i % 3, rng, machine="DIII-D", ood_shift=0.0)
        s["targets"]["beta_n"] = float(s["targets"]["beta_n"] * math.exp(offset_true))
        train_states.append(s)
    val_states = []
    for i in range(120):
        s = _make_synthetic_plasma_state(f"d3d_va_{i // 2:03d}", i % 2, rng, machine="DIII-D", ood_shift=0.0)
        s["targets"]["beta_n"] = float(s["targets"]["beta_n"] * math.exp(offset_true))
        val_states.append(s)

    mdl = fit_task_b6_pinet_model("T1_beta_n", train_states, n_folds=5, conformal_alpha=0.10, seed=20261129)
    assert abs(mdl.r_offset - offset_true) < 0.25
    preds = mdl.predict_states(val_states)
    y_true = np.array([math.log(s["targets"]["beta_n"]) for s in val_states])
    y_hat = np.array([p.y_hat for p in preds])
    widths = np.array([p.conformal_half_width for p in preds])
    mae = float(np.mean(np.abs(y_true - y_hat)))
    cov = float(np.mean(np.abs(y_true - y_hat) <= widths))
    assert mae < 0.20, f"Single-state MAE={mae:.4f} indicates r_offset was dropped!"
    assert cov >= 0.80, f"Nominal 90% Mondrian coverage collapsed to {cov:.3f}!"

    # Verify anti-leakage gate is NOT stripped under `python -O` (Crucible P282)!
    pkg_root = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys; sys.path.insert(0, %r); "
        "from hcpa.stage5_b6_pinet import fit_task_b6_pinet_model; "
        "fit_task_b6_pinet_model('T1_beta_n', [{'machine': 'MAST', 'shot_id': 'm1'}])"
    ) % (pkg_root,)
    proc = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert "Non-DIII-D state leaked" in proc.stderr
