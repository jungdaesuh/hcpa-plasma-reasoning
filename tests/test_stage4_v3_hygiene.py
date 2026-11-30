"""Hygiene & regression tests for Stage-4 v3 P0–P1 data contracts (stage4_data, stage4_v2_data, wordings)."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from hcpa.stage2_eval import load_jsonl, score_text_law_suite
from hcpa.stage3b_data import MODALITY_IDS, RawDiagnosticSnapshot, RawSensorMeasurement
from hcpa.stage3b_encoder import compute_vacuum_bz_and_grad, extract_physics_summary_features
from hcpa.stage4_data import (
    PAST_MODALITY_IDS,
    _append_past_raw_tokens,
    _compute_input_physics_features,
)
from hcpa.stage4_v2_data import (
    AXIS_PROFILE_TASKS,
    AXIS_REALEXP_TASKS,
    AXIS_UEQ_TASKS,
    AXIS_UPDE_TASKS,
    MAST_V3_SPLIT_PROVENANCE,
    V2_PHYS_INVARIANT_KEYS,
    V2_TASK_META,
    _build_stage4_v3_from_state_banks,
    _make_pair_records,
    assert_locked_blind_allowed,
    assert_states_physical_sanity,
    run_v2_cpu_baselines,
    score_v2_predictions,
)
from hcpa.stage4_v2_runner import (
    COMPARATIVE_PHYSICS_REPLAY,
    ChannelTaggedPlasmaEncoder,
    V2EncoderConfig,
    collate_v2_pair_batch,
)
from hcpa.stage5_lora_null import DISJOINT_PRESERVATION_CORPUS
from hcpa.wordings import (
    FORBIDDEN_SUBSTRINGS,
    TextEvalItem,
    TextLawItem,
    build_general_retention_suite,
    build_text_law_knowledge_suite_v2,
    build_text_law_knowledge_suite_v3,
)


def _make_realistic_measurements(
    machine: str = "DIII-D",
    pf_sign: float = 1.0,
    te_scale: float = 1.0,
    ne_scale: float = 1.0,
    ip_ka: float = 1100.0,
) -> tuple[RawSensorMeasurement, ...]:
    """Build a realistic 24-chord Thomson + PF/solenoid/TF/Ip measurement tuple (zero EFIT)."""
    meas: list[RawSensorMeasurement] = [
        RawSensorMeasurement(MODALITY_IDS["plasma_current_ka"], 0.0, 0.0, ip_ka, signed=False),
    ]
    if machine == "DIII-D":
        meas.append(RawSensorMeasurement(MODALITY_IDS["tf_coil_ma_turns"], 0.0, 0.0, 16.5, signed=False))
        # Realistic DIII-D PF coil cage around R ~ [0.86, 2.60] m, Z ~ [-1.3, +1.3] m
        pf_specs = [
            (0.86, 0.35, -30.0), (0.86, -0.35, -30.0),
            (1.10, 1.15, -45.0), (1.10, -1.15, -55.0),
            (1.65, 1.35, -25.0), (1.65, -1.35, -35.0),
            (2.38, 0.95, -60.0), (2.38, -0.95, -65.0),
            (2.58, 0.40, -50.0), (2.58, -0.40, -50.0),
        ]
        meas.append(RawSensorMeasurement(MODALITY_IDS["solenoid_coil"], 0.55, 0.0, 2400.0, signed=True))
        for cr, cz, ci in pf_specs:
            meas.append(RawSensorMeasurement(MODALITY_IDS["pf_coil"], cr, cz, pf_sign * ci, signed=True))
        # Vertical Thomson chord at R=1.94 m, 24 Z points spanning [-0.70, +0.70] m
        zs = np.linspace(-0.70, 0.70, 24)
        for z_k in zs:
            prof = max(0.05, 1.0 - 0.85 * (z_k / 0.75) ** 2)
            meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_te"], 1.94, float(z_k), 2.8 * te_scale * prof, signed=False))
            meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_ne"], 1.94, float(z_k), 4.5 * ne_scale * (0.3 + 0.7 * prof), signed=False))
    else:
        meas.append(RawSensorMeasurement(MODALITY_IDS["tf_coil_ma_turns"], 0.0, 0.0, 2.2, signed=False))
        pf_specs = [
            (0.50, -1.73, -15.0), (0.50, 1.74, -15.0),
            (1.10, -1.09, -22.0), (1.10, 1.10, -20.0),
            (1.50, -1.10, -35.0), (1.50, 1.10, -32.0),
            (1.65, -0.50, -40.0), (1.65, 0.50, -40.0),
        ]
        meas.append(RawSensorMeasurement(MODALITY_IDS["solenoid_coil"], 0.14, 0.0, 1800.0, signed=True))
        for cr, cz, ci in pf_specs:
            meas.append(RawSensorMeasurement(MODALITY_IDS["pf_coil"], cr, cz, pf_sign * ci, signed=True))
        # Horizontal midplane Thomson chord spanning R in [0.35, 1.42] m (24 points)
        rs = np.linspace(0.35, 1.42, 24)
        for r_k in rs:
            u = (r_k - 0.88) / 0.55
            prof = max(0.04, 1.0 - 0.90 * min(u * u, 1.0))
            meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_te"], float(r_k), 0.0, 1.2 * te_scale * prof, signed=False))
            meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_ne"], float(r_k), 0.0, 3.6 * ne_scale * (0.25 + 0.75 * prof), signed=False))
    return tuple(meas)


def test_stage4_data_anchor_indices_and_r16_pf_polarity_invariance() -> None:
    """Verify [0,3,10] equilibrium anchors, [12,4,11,13] auxiliary anchor indices, and R-16 PF sign alignment."""
    for machine in ("DIII-D", "MAST"):
        meas_pos = _make_realistic_measurements(machine=machine, pf_sign=+1.0, ip_ka=1050.0 if machine == "DIII-D" else 650.0)
        meas_neg = _make_realistic_measurements(machine=machine, pf_sign=-1.0, ip_ka=1050.0 if machine == "DIII-D" else 650.0)

        snap = RawDiagnosticSnapshot(machine, "s0", 1.0, "test", meas_pos, {})
        anchor_vec = extract_physics_summary_features(snap)

        ip_pos = _compute_input_physics_features(meas_pos, None, None, None, None, None, None)
        ip_neg = _compute_input_physics_features(meas_neg, None, None, None, None, None, None)

        # 1. Exact [0, 3, 10] equilibrium anchor mapping (NOT buggy [0, 1, 2] coil cage!)
        assert abs(ip_pos["r0_phys"] - math.exp(float(anchor_vec[0]))) < 1e-4
        assert abs(ip_pos["a_phys"] - math.exp(float(anchor_vec[3]))) < 1e-4
        assert abs(ip_pos["q95_phys"] - math.exp(float(anchor_vec[10]))) < 1e-4
        assert abs(ip_pos["a_phys"] - math.exp(float(anchor_vec[1]))) > 0.20, f"{machine} still reading r_cage_mid!"
        assert abs(ip_pos["q95_phys"] - math.exp(float(anchor_vec[2]))) > 1.00, f"{machine} still reading a_cage_half!"
        assert ip_pos["a_phys"] < ip_pos["r0_phys"]
        assert 1.2 <= ip_pos["q95_phys"] <= 16.0

        # 2. Exact auxiliary anchor indices matching `stage3b_encoder.py:181-205`
        assert abs(ip_pos["anchor_bz_ratio"] - float(anchor_vec[12])) < 1e-4
        assert abs(ip_pos["anchor_aspect_log"] - float(anchor_vec[4])) < 1e-4
        assert abs(ip_pos["anchor_pe_ratio"] - float(anchor_vec[11])) < 1e-4
        assert abs(ip_pos["anchor_decay_index"] - float(anchor_vec[13])) < 1e-4

        # 3. Exact R-16 `bz_vac <= 0` polarity alignment: negating all PF currents leaves multipoles IDENTICAL!
        pf_ra = np.array([m.r_m for m in meas_pos if m.modality_id == MODALITY_IDS["pf_coil"]])
        pf_za = np.array([m.z_m for m in meas_pos if m.modality_id == MODALITY_IDS["pf_coil"]])
        pf_ia = np.array([m.value_si for m in meas_pos if m.modality_id == MODALITY_IDS["pf_coil"]])
        bz_pos, _ = compute_vacuum_bz_and_grad(ip_pos["r0_phys"], pf_ra, pf_za, pf_ia)
        bz_neg, _ = compute_vacuum_bz_and_grad(ip_pos["r0_phys"], pf_ra, pf_za, -pf_ia)
        assert bz_pos * bz_neg < 0.0, "Test fixture must flip vacuum B_Z sign when PF polarity flips"
        for k in ("pf_quadrupole_norm", "pf_hexapole_norm", "pf_in_out_asym", "pf_divertor_norm"):
            assert ip_pos[k] == ip_neg[k], f"R-16 PF sign alignment failed on {machine}/{k}: {ip_pos[k]} vs {ip_neg[k]}"


def test_stage4_data_causal_thomson_dt_ts_and_past_tokens_under_n_modalities() -> None:
    """Verify actual Thomson `dt_ts_s`, fallback to `dt_prev_s`, 24-pt past chords, and prev coil tokens < 12."""
    meas_cur = _make_realistic_measurements(machine="DIII-D", te_scale=1.2, ne_scale=1.1, ip_ka=1200.0)
    meas_prev = _make_realistic_measurements(machine="DIII-D", te_scale=1.0, ne_scale=1.0, ip_ka=1000.0)

    # Extract summary means for prev
    te_prev = float(np.mean([m.value_si for m in meas_prev if m.modality_id == MODALITY_IDS["thomson_te"]]))
    ne_prev = float(np.mean([m.value_si for m in meas_prev if m.modality_id == MODALITY_IDS["thomson_ne"]]))
    pe_prev = float(
        np.mean(
            [
                mt.value_si * mn.value_si
                for mt, mn in zip(
                    [m for m in meas_prev if m.modality_id == MODALITY_IDS["thomson_te"]],
                    [m for m in meas_prev if m.modality_id == MODALITY_IDS["thomson_ne"]],
                )
            ]
        )
    )

    # With dt_ts_s = 0.040 vs dt_prev_s = 0.080: Thomson rates MUST scale by 2x, while dip_dt_rel stays on dt_prev_s!
    ip_with_ts = _compute_input_physics_features(
        meas_cur, te_prev, ne_prev, pe_prev, 1000.0, 1.5, dt_prev_s=0.080, dt_ts_s=0.040
    )
    ip_fallback = _compute_input_physics_features(
        meas_cur, te_prev, ne_prev, pe_prev, 1000.0, 1.5, dt_prev_s=0.080, dt_ts_s=None
    )
    assert abs(ip_with_ts["dip_dt_rel"] - ip_fallback["dip_dt_rel"]) < 1e-5
    for k in ("dte_dt_rel", "dne_dt_rel", "dpe_dt_rel"):
        assert ip_fallback[k] != 0.0
        assert abs(ip_with_ts[k] - 2.0 * ip_fallback[k]) < 1e-3, f"{k} did not use dt_ts_s: {ip_with_ts[k]} vs {ip_fallback[k]}"

    # Modality ID hygiene: all current + past modality IDs disjoint and strictly < 12 (`V2EncoderConfig.n_modalities`)
    cfg = V2EncoderConfig(d_hidden=32, n_heads=4, n_layers=1, d_model=64)
    all_mod_ids = list(MODALITY_IDS.values()) + list(PAST_MODALITY_IDS.values())
    assert len(all_mod_ids) == len(set(all_mod_ids)), f"Duplicate modality IDs: {all_mod_ids}"
    assert max(all_mod_ids) < cfg.n_modalities, f"Modality ID exceeds n_modalities={cfg.n_modalities}"

    # Past raw tokens preserve 24-pt Thomson chords AND include prev_pf_coil + prev_solenoid
    raw_toks = [
        [float(m.modality_id), round(m.r_m, 4), round(m.z_m, 4), round(m.value_si, 5), 1.0 if m.signed else 0.0]
        for m in meas_cur
    ]
    _append_past_raw_tokens(raw_toks, meas_prev, prev_ip=1000.0, dt_prev_s=0.080)
    mod_counts = Counter(int(t[0]) for t in raw_toks)
    assert mod_counts[PAST_MODALITY_IDS["prev_thomson_te"]] == 24
    assert mod_counts[PAST_MODALITY_IDS["prev_thomson_ne"]] == 24
    assert mod_counts[PAST_MODALITY_IDS["prev_pf_coil"]] == mod_counts[MODALITY_IDS["pf_coil"]]
    assert mod_counts[PAST_MODALITY_IDS["prev_solenoid"]] == mod_counts[MODALITY_IDS["solenoid_coil"]]
    assert max(int(t[0]) for t in raw_toks) < cfg.n_modalities

    # End-to-end forward pass through `collate_v2_pair_batch` + `ChannelTaggedPlasmaEncoder` with new modalities
    st = {
        "state_id": "s_past",
        "machine": "DIII-D",
        "shot_id": "sh0",
        "time_s": 1.5,
        "raw_tokens": raw_toks,
        "input_physics": ip_with_ts,
        "targets": {"beta_n": 1.8, "li": 1.1, "q95": 4.2, "r0_m": 1.68, "a_m": 0.58, "kappa": 1.7, "delta": 0.4},
    }
    enc = ChannelTaggedPlasmaEncoder(cfg).eval()
    with torch.no_grad():
        emb, ox, oy, lm_obs, aux = enc(collate_v2_pair_batch([{"state_x": st, "state_y": st}]))
    assert torch.isfinite(emb).all() and torch.isfinite(oy).all() and torch.isfinite(aux).all()


def test_locked_blind_guard_and_seeded_physical_sanity_defects() -> None:
    """Prove missing `--confirm-locked-blind` and seeded constant/unphysical anchors raise loudly."""
    # 1. Locked blind guard
    assert_locked_blind_allowed(["d3d_val", "mast_val", "cross_val"], confirm_locked_blind=False)
    for bad_split in ("d3d_blind", "mast_blind", "cross_blind", "MAST_BLIND_TEST"):
        with pytest.raises(PermissionError, match="confirm-locked-blind"):
            assert_locked_blind_allowed(["d3d_val", bad_split], confirm_locked_blind=False)
        assert_locked_blind_allowed(["d3d_val", bad_split], confirm_locked_blind=True)

    # 2. Valid diverse states pass physical sanity
    good_states = [
        {"input_physics": {"r0_phys": 1.65, "a_phys": 0.52 + 0.04 * i, "q95_phys": 3.0 + 1.1 * i}}
        for i in range(6)
    ]
    summary = assert_states_physical_sanity(good_states, "good_test")
    assert summary["a_phys_std"] > 0.01 and summary["q95_phys_std"] > 0.5

    # 3. Seeded defect: old stage4_data.py:222 bug (a_phys >= r0_phys)
    defect_torus = [
        {"input_physics": {"r0_phys": 1.68, "a_phys": 1.737, "q95_phys": 3.5 + i}}
        for i in range(4)
    ]
    with pytest.raises(AssertionError, match="a_phys < r0_phys"):
        assert_states_physical_sanity(defect_torus, "defect_torus")

    # 4. Seeded defect: constant a_phys (std == 0)
    defect_const_a = [
        {"input_physics": {"r0_phys": 1.68, "a_phys": 0.58, "q95_phys": 3.0 + 1.0 * i}}
        for i in range(4)
    ]
    with pytest.raises(AssertionError, match=r"std\(a_phys\)"):
        assert_states_physical_sanity(defect_const_a, "defect_const_a")

    # 5. Seeded defect: constant q95_phys (std == 0)
    defect_const_q = [
        {"input_physics": {"r0_phys": 1.68, "a_phys": 0.52 + 0.04 * i, "q95_phys": 4.2}}
        for i in range(4)
    ]
    with pytest.raises(AssertionError, match=r"std\(q95_phys\)"):
        assert_states_physical_sanity(defect_const_q, "defect_const_q")

    # 6. Seeded defect: old stage4_data.py:223 bug (median q95_phys < 1.2 despite non-degenerate std > 0.5)
    q_low_vals = [0.2, 0.9, 2.0, 0.2, 0.9, 2.0]  # median=0.9 < 1.2, std=0.74 > 0.5
    defect_low_q = [
        {"input_physics": {"r0_phys": 1.68, "a_phys": 0.52 + 0.04 * i, "q95_phys": q_low_vals[i]}}
        for i in range(6)
    ]
    with pytest.raises(AssertionError, match=r"median\(q95_phys\)"):
        assert_states_physical_sanity(defect_low_q, "defect_low_q")

    # 7. Seeded defect: unphysically high median q95_phys > 16.0
    defect_high_q = [
        {"input_physics": {"r0_phys": 1.68, "a_phys": 0.52 + 0.04 * i, "q95_phys": 15.0 + 2.0 * i}}
        for i in range(6)
    ]
    with pytest.raises(AssertionError, match=r"median\(q95_phys\)"):
        assert_states_physical_sanity(defect_high_q, "defect_high_q")

    # 8. Seeded defect: empty states
    with pytest.raises(AssertionError, match="empty"):
        assert_states_physical_sanity([], "defect_empty")


def test_v2_task_meta_formula_free_question_recall_and_pair_records() -> None:
    """Verify formula-free `question_recall` on U_eq & ProfileMorph and fallback equality on RealExp & U_pde."""
    for tid in AXIS_UEQ_TASKS + AXIS_PROFILE_TASKS:
        meta = V2_TASK_META[tid]
        assert "question" in meta and "question_recall" in meta
        qr = meta["question_recall"]
        assert qr != meta["question"], f"{tid} question_recall must remove explicit monomial formulas"
        for forbidden_formula_tok in ("^", "sqrt", "proportional to", "~", " * ", "/"):
            assert forbidden_formula_tok not in qr, f"{tid} question_recall leaked formula token {forbidden_formula_tok!r}: {qr}"

    # Build pair records for one U_eq, one ProfileMorph, one RealExp, and one U_pde task
    meas = _make_realistic_measurements("DIII-D")
    ip_a = _compute_input_physics_features(meas, None, None, None, None, None, None)
    ip_a["has_causal_past"] = 1.0
    raw = [[float(m.modality_id), round(m.r_m, 4), round(m.z_m, 4), round(m.value_si, 5), 1.0 if m.signed else 0.0] for m in meas]
    sx = {
        "state_id": "sx", "machine": "DIII-D", "shot_id": "s1", "time_s": 1.0,
        "raw_tokens": raw, "input_physics": ip_a,
        "targets": {"beta_n": 1.5, "li": 1.0, "q95": 3.5, "r0_m": 1.66, "a_m": 0.56, "kappa": 1.65, "delta": 0.35, "future_dbeta_n": 0.1, "future_dbeta_n_rate": 1.2},
    }
    sy = {
        "state_id": "sy", "machine": "DIII-D", "shot_id": "s2", "time_s": 1.0,
        "raw_tokens": raw, "input_physics": dict(ip_a, te_p90_keV=4.2, pe_mean=14.0),
        "targets": {"beta_n": 2.4, "li": 1.4, "q95": 5.5, "r0_m": 1.70, "a_m": 0.62, "kappa": 1.90, "delta": 0.55, "future_dbeta_n": -0.1, "future_dbeta_n_rate": -1.2},
    }
    for tid in ("U1_tau_R", "P1_profile_Wth", "T1_beta_n", "T4_kappa_unseen"):
        recs = _make_pair_records(sx, sy, f"p_{tid}", "d3d_val", tid, True, "c0", None, is_geom_opposing=True)
        assert len(recs) == 2
        for r in recs:
            assert r["question"] == V2_TASK_META[tid]["question"]
            if tid in AXIS_UEQ_TASKS or tid in AXIS_PROFILE_TASKS:
                assert r["question_recall"] == V2_TASK_META[tid]["question_recall"]
            else:
                assert r["question_recall"] == r["question"]


def test_score_v2_predictions_pred_y_rate_and_order_flip_rate() -> None:
    """Verify `pred_y_rate` (top-level & per-axis) and `order_flip_rate` over valid pairs."""
    recs = [
        # Pair 0 (U_eq): X, Y -> hit, flipped=True, pred_y=1/2
        {"pair_id": "p0", "axis": "U_eq", "task_id": "U1_tau_R", "answer": "X", "is_proxy_opposing": True},
        {"pair_id": "p0", "axis": "U_eq", "task_id": "U1_tau_R", "answer": "Y", "is_proxy_opposing": True},
        # Pair 1 (U_eq): Y, Y -> miss, flipped=False, pred_y=2/2
        {"pair_id": "p1", "axis": "U_eq", "task_id": "U3_greenwald", "answer": "X", "is_proxy_opposing": False},
        {"pair_id": "p1", "axis": "U_eq", "task_id": "U3_greenwald", "answer": "Y", "is_proxy_opposing": False},
        # Pair 2 (ProfileMorph): Y, X -> miss (inverted), flipped=True, pred_y=1/2
        {"pair_id": "p2", "axis": "ProfileMorph", "task_id": "P1_profile_Wth", "answer": "X", "is_proxy_opposing": True},
        {"pair_id": "p2", "axis": "ProfileMorph", "task_id": "P1_profile_Wth", "answer": "Y", "is_proxy_opposing": True},
        # Pair 3 (RealExp): None, Y -> invalid pair for order_flip_rate, parsed=1, pred_y=1/1
        {"pair_id": "p3", "axis": "RealExp", "task_id": "T1_beta_n", "answer": "X", "is_proxy_opposing": False},
        {"pair_id": "p3", "axis": "RealExp", "task_id": "T1_beta_n", "answer": "Y", "is_proxy_opposing": False},
        # Pair 4 (U_pde): None, None -> 0 parsed -> pred_y_rate is None
        {"pair_id": "p4", "axis": "U_pde", "task_id": "T4_kappa_unseen", "answer": "X", "is_proxy_opposing": False},
        {"pair_id": "p4", "axis": "U_pde", "task_id": "T4_kappa_unseen", "answer": "Y", "is_proxy_opposing": False},
    ]
    preds: list[str | None] = ["X", "Y", "Y", "Y", "Y", "X", None, "Y", None, None]
    stats, pair_hits = score_v2_predictions(recs, preds, [False] * 10, [50] * 10)

    # All legacy keys preserved
    for key in ("n_items", "n_pairs", "hcpa_hits", "hcpa", "item_acc", "parse_rate", "cutoff_count", "cutoff_rate", "mean_new_tokens", "per_axis", "per_task"):
        assert key in stats
    assert pair_hits == {"p0": 1, "p1": 0, "p2": 0, "p3": 0, "p4": 0}
    # 7 parsed items: 5 are "Y" -> 5/7 = 0.7143
    assert stats["pred_y_rate"] == round(5 / 7, 4)
    # 3 valid pairs (p0, p1, p2): p0 flipped, p1 not flipped, p2 flipped -> 2/3 = 0.6667
    assert stats["order_flip_rate"] == round(2 / 3, 4)
    assert stats["per_axis"]["U_eq"]["pred_y_rate"] == round(3 / 4, 4)
    assert stats["per_axis"]["ProfileMorph"]["pred_y_rate"] == 0.5
    assert stats["per_axis"]["RealExp"]["pred_y_rate"] == 1.0
    assert stats["per_axis"]["U_pde"]["pred_y_rate"] is None


def _make_synthetic_state_bank(
    machine: str,
    n_shots: int,
    frames_per_shot: int,
    seed: int,
) -> list[dict]:
    """Generate production-shaped synthetic state bank spanning diverse equilibrium geometry & profiles."""
    rng = np.random.default_rng(seed)
    states: list[dict] = []
    base_meas = _make_realistic_measurements(machine=machine)
    base_raw = [
        [float(m.modality_id), round(m.r_m, 4), round(m.z_m, 4), round(m.value_si, 5), 1.0 if m.signed else 0.0]
        for m in base_meas
    ]
    is_d3d = machine == "DIII-D"
    for s_idx in range(n_shots):
        shot_id = f"{'d3d' if is_d3d else 'mast'}_shot_{seed}_{s_idx:04d}"
        # Deliberate realistic geometry + plasma parameter spread across shots
        r0_s = float(rng.uniform(1.58, 1.78) if is_d3d else rng.uniform(0.76, 0.98))
        a_s = float(rng.uniform(0.46, 0.66) if is_d3d else rng.uniform(0.42, 0.64))
        q95_s = float(rng.uniform(2.4, 8.8) if is_d3d else rng.uniform(2.8, 10.2))
        tf_ma = float(rng.uniform(11.0, 20.0) if is_d3d else rng.uniform(1.6, 3.2))
        for f_idx in range(frames_per_shot):
            ip_ma = float(rng.uniform(0.65, 1.85) if is_d3d else rng.uniform(0.40, 1.05))
            ne = float(rng.uniform(1.8, 8.5))
            te = float(rng.uniform(0.7, 4.8) if is_d3d else rng.uniform(0.4, 2.2))
            prof_f = float(rng.uniform(0.28, 0.88))
            pe = ne * te * prof_f
            bt = 0.2 * tf_ma / r0_s
            raw_toks = [list(t) for t in base_raw]
            for t in raw_toks:
                if int(t[0]) == MODALITY_IDS["tf_coil_ma_turns"]:
                    t[3] = round(tf_ma, 5)
                elif int(t[0]) == MODALITY_IDS["plasma_current_ka"]:
                    t[3] = round(ip_ma * 1000.0, 5)
            ip_dict = {k: round(float(rng.uniform(-1.5, 1.5)), 5) for k in V2_PHYS_INVARIANT_KEYS}
            ip_dict.update(
                {
                    "r0_phys": round(r0_s * float(rng.uniform(0.97, 1.03)), 5),
                    "a_phys": round(a_s * float(rng.uniform(0.96, 1.04)), 5),
                    "aspect_ratio_phys": round(r0_s / a_s, 5),
                    "q95_phys": round(q95_s * float(rng.uniform(0.92, 1.08)), 5),
                    "bt_phys": round(bt, 5),
                    "ip_MA": round(ip_ma, 5),
                    "te_p90_keV": round(te, 5),
                    "te_mean_keV": round(te * 0.6, 5),
                    "ne_mean_1e19": round(ne, 5),
                    "pe_mean": round(pe, 5),
                    "pe_profile_factor": round(prof_f, 5),
                    "te_peaking": round(float(rng.uniform(1.1, 2.6)), 5),
                    "ne_peaking": round(float(rng.uniform(1.0, 2.0)), 5),
                    "pe_peaking": round(float(rng.uniform(1.2, 3.0)), 5),
                    "edge_pedestal_ratio": round(float(rng.uniform(0.1, 0.7)), 5),
                    "te_p50_over_p90": round(float(rng.uniform(0.3, 0.8)), 5),
                    "te_ne_corr": round(float(rng.uniform(-0.2, 0.9)), 5),
                    "has_causal_past": 1.0,
                    "beta_e_proxy": round(0.4026 * pe * a_s / max(ip_ma * bt, 0.05), 5),
                    "beta_p_e_proxy": round(0.4026 * pe * a_s * a_s / max(ip_ma * ip_ma, 0.02), 5),
                    "shafranov_rel": 0.0,
                    "dip_dt_rel": round(float(rng.uniform(-2.0, 2.0)), 5),
                    "dte_dt_rel": round(float(rng.uniform(-4.0, 4.0)), 5),
                    "dne_dt_rel": round(float(rng.uniform(-4.0, 4.0)), 5),
                    "dpe_dt_rel": round(float(rng.uniform(-4.0, 4.0)), 5),
                    "dte_peak_dt": round(float(rng.uniform(-2.0, 2.0)), 5),
                }
            )
            fut_rate = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 4.5))
            states.append(
                {
                    "state_id": f"{shot_id}:f{f_idx}",
                    "machine": machine,
                    "shot_id": shot_id,
                    "time_s": round(0.5 + 0.3 * f_idx, 4),
                    "raw_tokens": raw_toks,
                    "input_physics": ip_dict,
                    "targets": {
                        "beta_n": round(float(rng.uniform(0.6, 3.6)), 5),
                        "li": round(float(rng.uniform(0.6, 1.8)), 5) if is_d3d else None,
                        "q95": round(q95_s, 5),
                        "r0_m": round(r0_s, 5),
                        "a_m": round(a_s, 5),
                        "kappa": round(float(rng.uniform(1.4, 2.2)), 5),
                        "delta": round(float(rng.uniform(0.15, 0.75)), 5),
                        "future_dbeta_n": round(fut_rate * 0.085, 5),
                        "future_dbeta_n_rate": round(fut_rate, 5),
                    },
                }
            )
    return states


def test_build_stage4_v3_disjoint_mast_split_geometry_decisive_and_manifest(tmp_path: Path) -> None:
    """Verify v3 30/31 MAST split, 0% cross overlap, BlindTwin <= 0.60, sanity checks, and blind guard."""
    d3d_train = _make_synthetic_state_bank("DIII-D", n_shots=80, frames_per_shot=3, seed=11)
    d3d_val = _make_synthetic_state_bank("DIII-D", n_shots=60, frames_per_shot=3, seed=22)
    d3d_blind = _make_synthetic_state_bank("DIII-D", n_shots=60, frames_per_shot=3, seed=33)
    mast_all = _make_synthetic_state_bank("MAST", n_shots=61, frames_per_shot=3, seed=44)

    out_dir = tmp_path / "v3_data"
    manifest = _build_stage4_v3_from_state_banks(
        out_dir=out_dir,
        train_st=d3d_train,
        val_st=d3d_val,
        blind_st=d3d_blind,
        mast_all_st=mast_all,
        reg_check={"sealed_mast_touched": False, "d3d_allowlist_ok": True, "mast_allowlist_ok": True},
        seed=20261129,
        render_eval_images=False,
    )

    # 1. Exact 30/31 MAST split, provenance string, and 0% overlap
    assert manifest["mast_split_provenance"] == MAST_V3_SPLIT_PROVENANCE
    assert manifest["actual_state_shot_counts"]["mast_val_shots"] == 30
    assert manifest["actual_state_shot_counts"]["mast_blind_shots"] == 31
    assert manifest["mast_shot_overlap_val_vs_blind"] == 0
    assert manifest["cross_mast_shot_overlap_val_vs_blind"] == 0
    assert manifest["mast_shots_in_training"] == 0

    mv_shots = {s["shot_id"] for s in load_jsonl(out_dir / "states_mast_val.jsonl")}
    mb_shots = {s["shot_id"] for s in load_jsonl(out_dir / "states_mast_blind.jsonl")}
    assert len(mv_shots) == 30 and len(mb_shots) == 31 and mv_shots.isdisjoint(mb_shots)

    # Verify cross_val pairs strictly with mast_val and cross_blind strictly with mast_blind
    xv_recs = load_jsonl(out_dir / "stage4_v2_cross_val.jsonl")
    xb_recs = load_jsonl(out_dir / "stage4_v2_cross_blind.jsonl")
    xv_mast = {r[s]["shot_id"] for r in xv_recs for s in ("state_x", "state_y") if r[s]["machine"] == "MAST"}
    xb_mast = {r[s]["shot_id"] for r in xb_recs for s in ("state_x", "state_y") if r[s]["machine"] == "MAST"}
    assert xv_mast.issubset(mv_shots) and xb_mast.issubset(mb_shots) and xv_mast.isdisjoint(xb_mast)

    # 2. Geometry-decisive U_eq pairing (g_opp >= 50%) & Equilibrium-Blind Twin <= 0.60 recorded in manifest
    on_disk_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    for sp in ("d3d_val", "d3d_blind", "mast_val", "mast_blind", "cross_val", "cross_blind"):
        fname = f"stage4_v2_{sp}.jsonl"
        bt = on_disk_manifest["equilibrium_blind_twin"][fname]
        assert bt["ueq_g_opp_fraction"] >= 0.50, f"{fname} g_opp={bt['ueq_g_opp_fraction']} < 0.50"
        assert bt["ueq_hcpa"] <= 0.60, f"{fname} blind_twin_ueq_hcpa={bt['ueq_hcpa']} > 0.60"
        # Every record carries `question_recall`
        sp_recs = load_jsonl(out_dir / fname)
        assert all("question_recall" in r and r["question_recall"] for r in sp_recs)

    # 3. CPU baselines respect locked-blind guard
    with pytest.raises(PermissionError, match="confirm-locked-blind"):
        run_v2_cpu_baselines(
            out_dir, tmp_path / "b_fail.json", tmp_path / "br_fail.json",
            splits_to_eval=("d3d_val", "mast_blind"), confirm_locked_blind=False,
        )
    res_dev = run_v2_cpu_baselines(
        out_dir, tmp_path / "b_dev.json", tmp_path / "br_dev.json",
        confirm_locked_blind=False,
    )
    assert set(res_dev["baselines"]["B3_single_proxy"].keys()) == {"d3d_val", "mast_val", "cross_val"}

    # 4. Seeded defect: constant a_phys inside a state bank MUST fail build loudly!
    corrupt_mast = [dict(s, input_physics=dict(s["input_physics"], a_phys=0.55)) for s in mast_all]
    with pytest.raises(AssertionError, match=r"std\(a_phys\)"):
        _build_stage4_v3_from_state_banks(
            out_dir=tmp_path / "v3_bad",
            train_st=d3d_train,
            val_st=d3d_val,
            blind_st=d3d_blind,
            mast_all_st=corrupt_mast,
            reg_check={"sealed_mast_touched": False},
            seed=20261129,
            render_eval_images=False,
        )


def test_text_law_knowledge_suite_v3_contract_balance_and_disjointness() -> None:
    """Verify 60-pair (120-item) text_law_v3 suite balance, geometry sweep, disjointness, and v2 preservation."""
    # v2 stays strictly unchanged
    v2 = build_text_law_knowledge_suite_v2()
    assert len(v2) == 30

    v3 = build_text_law_knowledge_suite_v3()
    assert len(v3) == 120
    assert all(isinstance(it, TextEvalItem) and isinstance(it, TextLawItem) for it in v3)
    assert len({it.item_id for it in v3}) == 120
    assert len({it.prompt for it in v3}) == 120

    # Exact 15 pairs (30 items) per law & exact 50/50 X/Y balance overall and per law
    cat_counts = Counter(it.category for it in v3)
    assert cat_counts == {
        "D_spitzer_resistivity": 30,
        "E_alfven_speed": 30,
        "F_greenwald_fraction": 30,
        "G_collisionality": 30,
    }
    assert Counter(it.expected for it in v3) == {"X": 60, "Y": 60}
    for cat in cat_counts:
        cat_exp = Counter(it.expected for it in v3 if it.category == cat)
        assert cat_exp == {"X": 15, "Y": 15}, f"Imbalanced X/Y on {cat}: {cat_exp}"

    # Every consecutive pair (2k, 2k+1) has matching category and opposing answers {X, Y}
    for k in range(60):
        a, b = v3[2 * k], v3[2 * k + 1]
        assert a.category == b.category
        assert {a.expected, b.expected} == {"X", "Y"}

    # Geometry-swept verification across laws: diverse minor radius `a` and major radius `R_0`
    a_vals = set(re.findall(r"minor radius a=([0-9]+\.[0-9]+)", "\n".join(it.prompt for it in v3)))
    r0_vals = set(re.findall(r"major radius R_0=([0-9]+\.[0-9]+)", "\n".join(it.prompt for it in v3)))
    assert len(a_vals) >= 15 and len(r0_vals) >= 15

    # 0% overlap with DISJOINT_PRESERVATION_CORPUS, general retention, replay bank, and forbidden tokens
    norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())
    v3_norm = {norm(it.prompt) for it in v3}
    pres_norm = {norm(q) for q, _, _ in DISJOINT_PRESERVATION_CORPUS}
    ret_norm = {norm(it.prompt) for it in build_general_retention_suite()}
    rep_norm = {norm(q) for q, _, _ in COMPARATIVE_PHYSICS_REPLAY}
    assert v3_norm.isdisjoint(pres_norm)
    assert v3_norm.isdisjoint(ret_norm)
    assert v3_norm.isdisjoint(rep_norm)
    for it in v3:
        lo = it.prompt.lower()
        for bad in FORBIDDEN_SUBSTRINGS:
            assert bad not in lo, f"Forbidden token {bad!r} in {it.item_id}"

    # Compatible with `score_text_law_suite` contract (60/60 perfect; 0/60 constant-Y collapse)
    sc_ok = score_text_law_suite(v3, [f"ANSWER: {it.expected}" for it in v3], [False] * 120, [10] * 120)
    assert sc_ok["n_pairs"] == 60 and sc_ok["pair_hits"] == 60
    assert all(d["hits"] == 15 and d["total"] == 15 for d in sc_ok["per_law"].values())

    sc_y = score_text_law_suite(v3, ["ANSWER: Y"] * 120, [False] * 120, [10] * 120)
    assert sc_y["pair_hits"] == 0 and sc_y["item_acc"] == 0.5
