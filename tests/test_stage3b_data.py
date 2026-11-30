"""Unit and integration tests for Clean Audit-A4 Phase-3B Zero-EFIT raw diagnostic extraction & encoder."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HCPA_ROOT = Path(__file__).resolve().parents[1]
if str(HCPA_ROOT) not in sys.path:
    sys.path.insert(0, str(HCPA_ROOT))

from hcpa.data_builder import D3D_LOCAL_DIR, MAST_DEV_TABLE
from hcpa.plasma_encoder import ContinuousPlasmaEncoder, PlasmaEncoderConfig
from hcpa.stage3b_data import (
    DEFAULT_MAST_RAW_CACHE,
    LN_1E19,
    assert_zero_efit_columns,
    collate_snapshots_to_token_set,
    extract_d3d_dev_raw_snapshots,
    extract_mast_dev_raw_snapshots,
    load_eval_defg_real_dev_shots,
    normalize_mast_log_ne_to_1e19,
)
from hcpa.stage3b_encoder import (
    EQUIL_TARGETS,
    RawDiagnosticSetEncoder,
    compute_vacuum_bz_and_grad,
    extract_physics_summary_features,
    run_shot_disjoint_cv,
)
from hcpa.stage3b_eval_real_dev import build_zero_efit_real_dev_suite


def test_zero_efit_column_guard_blocks_efit_dsep_and_mast_efit_binned_ts() -> None:
    assert_zero_efit_columns(["thomson_core_Te", "magnetics_F1A", "coil_R", "magnetics_bcoil"])
    with pytest.raises(AssertionError, match="Banned EFIT"):
        assert_zero_efit_columns(["thomson_core_Te", "efit_q95"])
    with pytest.raises(AssertionError, match="Banned EFIT"):
        assert_zero_efit_columns(["magnetics_F1A", "magnetics_dsep"])
    # Audit A4: EFIT-axis-binned parquet columns `lte_c`/`lne_b1` MUST be blocked!
    with pytest.raises(AssertionError, match="Banned EFIT"):
        assert_zero_efit_columns(["ip", "lte_c", "lne_b1"])


def test_mast_bimodal_density_unit_normalization() -> None:
    expected = math.log(3.0)
    assert math.isclose(normalize_mast_log_ne_to_1e19(expected, ne_physical=True), expected, abs_tol=1e-6)
    assert math.isclose(normalize_mast_log_ne_to_1e19(expected + LN_1E19, ne_physical=False), expected, abs_tol=1e-6)
    with pytest.raises(ValueError, match="out of physical bounds"):
        normalize_mast_log_ne_to_1e19(45.0, ne_physical=True)


def test_biot_savart_circular_loop_matches_analytic_on_axis_limit() -> None:
    # Single circular filament of radius R=1.0 m at Z=0 carrying I=1000 kA (= 1e6 A):
    # At center r -> 0, exact B_Z(0, 0) = mu_0 * I / (2 * R) = 4pi*1e-7 * 1e6 / 2 = 0.2*pi = 0.6283185 T
    bz, _ = compute_vacuum_bz_and_grad(0.001, np.array([1.0]), np.array([0.0]), np.array([1000.0]))
    assert math.isclose(bz, 0.2 * math.pi, rel_tol=1e-3), f"Expected {0.2 * math.pi:.5f} T, got {bz:.5f} T"


def _require_external_dev_data() -> None:
    if not (D3D_LOCAL_DIR.exists() and MAST_DEV_TABLE.exists() and DEFAULT_MAST_RAW_CACHE.exists()):
        pytest.skip("External DIII-D/MAST dev tables not present in standalone repo")


def test_real_dev_d3d_and_mast_extraction_zero_eval_overlap_and_raw_ts() -> None:
    _require_external_dev_data()
    eval_d3d, eval_mast = load_eval_defg_real_dev_shots()
    d3d = extract_d3d_dev_raw_snapshots(max_shots=6, exclude_eval_defg_shots=True)
    mast = extract_mast_dev_raw_snapshots(max_shots=6, exclude_eval_defg_shots=True)
    assert len(d3d) >= 4, f"Expected >=4 disjoint dev DIII-D snapshots, got {len(d3d)}"
    assert len(mast) >= 4, f"Expected >=4 disjoint dev MAST snapshots, got {len(mast)}"

    # Audit A4: 0% overlap with eval_defg_real_dev.jsonl!
    assert {s.shot_id for s in d3d}.isdisjoint(eval_d3d)
    assert {int(s.shot_id) for s in mast}.isdisjoint(eval_mast)

    for snap in d3d + mast:
        t = snap.target_observables
        assert 0.05 <= t["te_keV"] <= 15.0, f"Bad Te on {snap.provenance}: {t['te_keV']}"
        assert 0.2 <= t["ne_1e19_m3"] <= 20.0, f"Bad ne on {snap.provenance}: {t['ne_1e19_m3']}"
        assert 0.2 <= t["ip_MA"] <= 3.0, f"Bad Ip on {snap.provenance}: {t['ip_MA']}"
        assert 0.2 <= t["bt_T"] <= 4.0, f"Bad BT on {snap.provenance}: {t['bt_T']}"
        assert len(snap.measurements) >= 20, f"Too few sensor tokens on {snap.provenance}"

    token_set = collate_snapshots_to_token_set(d3d[:2] + mast[:2])
    cfg = PlasmaEncoderConfig(d_hidden=64, n_heads=4, n_transformer_layers=1, n_plasma_tokens=8, d_model=128)
    enc = ContinuousPlasmaEncoder(cfg)
    out = enc.forward_token_set(
        token_set.norm_values,
        token_set.modality_ids,
        torch.zeros_like(token_set.modality_ids),
        key_padding_mask=token_set.key_padding_mask,
    )
    assert out.shape == (4, 8, 128) and torch.isfinite(out).all()


def test_phase3b_v2_equil3_encoder_cv_and_zero_shot_lomo() -> None:
    _require_external_dev_data()
    d3d = extract_d3d_dev_raw_snapshots(max_shots=6, exclude_eval_defg_shots=True)
    mast = extract_mast_dev_raw_snapshots(max_shots=6, exclude_eval_defg_shots=True)
    feats = torch.tensor([extract_physics_summary_features(s).tolist() for s in d3d + mast], dtype=torch.float32)
    ts = collate_snapshots_to_token_set(d3d + mast)
    model = RawDiagnosticSetEncoder(summary_dim=feats.shape[1], d_hidden=32, n_heads=4, n_layers=1)
    pred = model(ts, feats)
    assert pred.shape == (len(d3d) + len(mast), len(EQUIL_TARGETS))
    assert torch.isfinite(pred).all()

    res = run_shot_disjoint_cv(d3d, mast, n_folds=2, epochs=10, seed=7)
    assert res["zero_efit_inputs"] is True
    assert res["raw_mast_thomson_npz"] is True
    assert res["d3d_ip_timebase_recovered"] is True
    assert res["universal_tf_amp_turns"] is True
    assert res["eval_defg_shots_excluded"] is True
    assert res["sealed_mast_touched"] is False
    assert set(res["targets_evaluated"]) == set(EQUIL_TARGETS)
    assert "zero_shot_dimless_ridge" in res["zero_shot_lomo_d3d_to_mast"]


def test_phase3b_zero_efit_real_dev_suite_builder(tmp_path: Path) -> None:
    _res_dir = Path(
        os.environ.get("HCPA_RESULTS_DIR")
        or str(Path(os.environ.get("HCPA_ARTIFACTS_DIR") or os.environ.get("HCPA_ARTIFACT_DIR") or "./artifacts") / "results")
    )
    oof_src = _res_dir / "phase3b_v3_oof_snapshots.json"
    if not oof_src.exists():
        pytest.skip("OOF snapshot JSON not present yet")
    out_jsonl = tmp_path / "ze_suite.jsonl"
    summary = build_zero_efit_real_dev_suite(
        oof_src, out_jsonl, n_d3d_pairs_per_law=2, n_mast_pairs_per_law=1, seed=123
    )
    assert summary["zero_efit_inputs"] is True
    assert summary["strict_oof_disjoint"] is True
    assert summary["sealed_mast_touched"] is False
    assert summary["n_pairs"] == 12
    assert summary["n_items"] == 24
    assert summary["zero_efit_analytical_hcpa_ceiling"] >= 0.75
