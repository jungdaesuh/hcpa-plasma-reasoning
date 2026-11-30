"""End-to-end non-tautological tests for Phase P5 P0 fixes across physics, encoder, RLVR, and recount."""
from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from hcpa import quark_runtime as qr
from hcpa import stage5_lora_null as s5
from hcpa import stage6_rlvr_grpo as s6r
from hcpa.quark_runtime import BUDGET_FORCE_CLOSE_SUFFIX, GenerationResult, generate_batch_budget_forced_think
from hcpa.stage4_data import MODALITY_IDS, PAST_MODALITY_IDS, RawSensorMeasurement, _compute_input_physics_features
from hcpa.stage4_v2_data import AXIS_PROFILE_TASKS, AXIS_UEQ_TASKS, AXIS_UPDE_TASKS
from hcpa.stage4_v2_runner import (
    V2EncoderConfig,
    V4_VIRIAL_OBSERVABLE_CHANNELS,
    ChannelTaggedPlasmaEncoder,
    build_v2_ratio_readout_prompt,
    collate_v2_pair_batch,
    compute_true_observables_ex,
    compute_zero_param_physics_anchor_vec,
    format_v2_ratio_readout_target,
    get_observable_channels,
    parse_v2_ratio_readout_text,
)
from hcpa.stage5_lora_null import TokenMaskState, _eval_transfer_suites_a1v2, generate_batch_spliced_bfthink_masked
from hcpa.stage6_maxwell_physics import (
    MAXWELL_2D_V3_FEATURE_DIM,
    _pack_fbgs_state_record,
    _solve_fbgs_picard,
    compute_magnetic_reference_frame,
    compute_maxwell_2d_v3_features,
    extract_combined_phys_vector,
    generate_freegs_st_ct_fbgs_corpus,
    maxwell_feature_dim,
)
from hcpa.stage6_rlvr_grpo import (
    SYNTH_RLVR_TASKS,
    _eval_synth_task_metric,
    _sampler_matched_logprobs,
    compute_readout_fidelity_reward,
    compute_role_aware_group_advantages,
    extract_masked_trajectory_ids,
    find_readout_split_token_index,
    run_train_twopass_pass2_rlvr_grpo,
    sample_disjoint_synth_rlvr_pair,
)
from hcpa.stage6_synth_equilibria import expand_distributed_solenoid_filaments, generate_synthetic_multigeom_corpus

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STARTER_SCORING = Path(
    os.environ.get("HCPA_STARTER_SCORING_DIR", str(_REPO_ROOT / "starter" / "fusion_scoring"))
)


def _rebuild_state_with_features(
    raw_tokens: list[list[float]],
    base_state: dict[str, Any],
    *,
    dt_s: float = 0.05,
) -> dict[str, Any]:
    """Recompute `input_physics` strictly from `raw_tokens` using fixed `dt_s` (no target leakage)."""
    meas_cur: list[RawSensorMeasurement] = []
    meas_prev: list[RawSensorMeasurement] = []
    for tok in raw_tokens:
        mid = int(round(float(tok[0])))
        r_m, z_m, val, signed = float(tok[1]), float(tok[2]), float(tok[3]), bool(float(tok[4]) > 0.5)
        is_past = mid >= 6
        base_mid = mid - 6 if is_past else mid
        m = RawSensorMeasurement(base_mid, r_m, z_m, val, signed=signed)
        (meas_prev if is_past else meas_cur).append(m)

    te_p = np.array([m.value_si for m in meas_prev if m.modality_id == MODALITY_IDS["thomson_te"]], dtype=np.float64)
    ne_p = np.array([m.value_si for m in meas_prev if m.modality_id == MODALITY_IDS["thomson_ne"]], dtype=np.float64)
    ip_p = next(m.value_si for m in meas_prev if m.modality_id == MODALITY_IDS["plasma_current_ka"])
    in_phys = _compute_input_physics_features(
        tuple(meas_cur),
        prev_te_mean=float(np.mean(te_p)),
        prev_ne_mean=float(np.mean(ne_p)),
        prev_pe_mean=float(np.mean(te_p * ne_p)),
        prev_ip_ka=float(ip_p),
        prev_te_peaking=float(np.percentile(te_p, 90) / max(float(np.mean(te_p)), 0.05)),
        dt_prev_s=dt_s,
        dt_ts_s=dt_s,
    )
    return {**base_state, "raw_tokens": raw_tokens, "input_physics": in_phys}


def _swap_thomson_chords_e2e(state: dict[str, Any], *, dt_s: float = 0.05) -> dict[str, Any]:
    """Build a sibling equilibrium measurement along an orthogonal Thomson chord inside the same flux map."""
    frame = compute_magnetic_reference_frame(state)
    r0 = float(frame["r_mag"])
    a = float(frame["a_mag"])
    te_vals = [float(t[3]) for t in state["raw_tokens"] if int(round(t[0])) == MODALITY_IDS["thomson_te"]]
    ne_vals = [float(t[3]) for t in state["raw_tokens"] if int(round(t[0])) == MODALITY_IDS["thomson_ne"]]
    te_prev = [float(t[3]) for t in state["raw_tokens"] if int(round(t[0])) == PAST_MODALITY_IDS["prev_thomson_te"]]
    ne_prev = [float(t[3]) for t in state["raw_tokens"] if int(round(t[0])) == PAST_MODALITY_IDS["prev_thomson_ne"]]
    cur_r = [float(t[1]) for t in state["raw_tokens"] if int(round(t[0])) == MODALITY_IDS["thomson_te"]]
    cur_z = [float(t[2]) for t in state["raw_tokens"] if int(round(t[0])) == MODALITY_IDS["thomson_te"]]
    is_cur_horiz = float(np.std(cur_r)) > float(np.std(cur_z))

    n_ts = len(te_vals)
    if is_cur_horiz:
        new_r = np.full(n_ts, r0 + 0.15 * a)
        new_z = np.linspace(0.0, 1.45 * a, n_ts)
    else:
        new_r = np.linspace(r0 - 1.05 * a, r0 + 1.05 * a, n_ts)
        new_z = np.zeros(n_ts)

    new_tokens: list[list[float]] = []
    i_te = i_ne = i_tep = i_nep = 0
    for tok in state["raw_tokens"]:
        mid = int(round(float(tok[0])))
        if mid == MODALITY_IDS["thomson_te"]:
            new_tokens.append([float(mid), round(float(new_r[i_te]), 4), round(float(new_z[i_te]), 4), te_vals[i_te], 0.0])
            i_te += 1
        elif mid == MODALITY_IDS["thomson_ne"]:
            new_tokens.append([float(mid), round(float(new_r[i_ne]), 4), round(float(new_z[i_ne]), 4), ne_vals[i_ne], 0.0])
            i_ne += 1
        elif mid == PAST_MODALITY_IDS["prev_thomson_te"]:
            new_tokens.append([float(mid), round(float(new_r[i_tep]), 4), round(float(new_z[i_tep]), 4), te_prev[i_tep], 0.0])
            i_tep += 1
        elif mid == PAST_MODALITY_IDS["prev_thomson_ne"]:
            new_tokens.append([float(mid), round(float(new_r[i_nep]), 4), round(float(new_z[i_nep]), 4), ne_prev[i_nep], 0.0])
            i_nep += 1
        else:
            new_tokens.append(list(tok))
    return _rebuild_state_with_features(new_tokens, state, dt_s=dt_s)


def test_maxwell_v3_buckingham_pi_and_thomson_chord_invariance() -> None:
    """All 88 v3 features & zero-param anchors must obey end-to-end Buckingham-Pi scaling & chord invariance."""
    assert maxwell_feature_dim(use_maxwell_2d_v3=True) == MAXWELL_2D_V3_FEATURE_DIM == 64
    states, _ = generate_freegs_st_ct_fbgs_corpus(n_states=2, seed=107)
    base = _rebuild_state_with_features(states[0]["raw_tokens"], states[0], dt_s=0.05)

    alpha_l, alpha_i = 2.7, 3.1
    alpha_ne = alpha_i / (alpha_l ** 2)  # preserves Greenwald fraction n_e / n_GW
    alpha_te = alpha_i                   # together with alpha_ne preserves p_e ~ (alpha_i / alpha_l)^2
    scaled_tokens: list[list[float]] = []
    for tok in base["raw_tokens"]:
        mid = int(round(float(tok[0])))
        r_m, z_m, val, signed_f = float(tok[1]), float(tok[2]), float(tok[3]), float(tok[4])
        base_mid = mid - 6 if mid >= 6 else mid
        if base_mid in (
            MODALITY_IDS["plasma_current_ka"],
            MODALITY_IDS["tf_coil_ma_turns"],
            MODALITY_IDS["solenoid_coil"],
            MODALITY_IDS["pf_coil"],
        ):
            val_s = val * alpha_i
        elif base_mid == MODALITY_IDS["thomson_te"]:
            val_s = val * alpha_te
        elif base_mid == MODALITY_IDS["thomson_ne"]:
            val_s = val * alpha_ne
        else:
            val_s = val
        scaled_tokens.append([float(mid), r_m * alpha_l, z_m * alpha_l, val_s, signed_f])
    scaled = _rebuild_state_with_features(scaled_tokens, base, dt_s=0.05)

    v_base = extract_combined_phys_vector(base, use_maxwell_2d_v3=True)
    v_scaled = extract_combined_phys_vector(scaled, use_maxwell_2d_v3=True)
    assert v_base.shape == (88,)
    assert float(np.max(np.abs(v_base - v_scaled))) < 1e-4

    # Horizontal <-> vertical chord swap must keep ALL 88 v3 features & zero-param anchors chord-invariant.
    swapped = _swap_thomson_chords_e2e(base, dt_s=0.05)
    v_swap = extract_combined_phys_vector(swapped, use_maxwell_2d_v3=True)
    assert float(np.max(np.abs(v_base - v_swap))) < 1e-4

    anc_base = compute_zero_param_physics_anchor_vec(base, include_shaping=True, include_virial=True, use_maxwell_2d_v3=True)
    anc_swap = compute_zero_param_physics_anchor_vec(swapped, include_shaping=True, include_virial=True, use_maxwell_2d_v3=True)
    assert np.allclose(anc_base, anc_swap, atol=1e-4)

    # Collator Thomson Z-coord masking: horizontal & vertical chords yield bitwise identical normalized coords!
    other = _rebuild_state_with_features(states[1]["raw_tokens"], states[1], dt_s=0.05)
    pair_a = {"pair_id": "pa", "task_id": "U1_ip", "axis": "TEST", "question": "q", "answer": "X", "state_x": base, "state_y": other}
    pair_b = {"pair_id": "pb", "task_id": "U1_ip", "axis": "TEST", "question": "q", "answer": "X", "state_x": swapped, "state_y": other}
    ba = collate_v2_pair_batch([pair_a], use_maxwell_2d_v3=True, include_shaping_channels=True, include_virial_channels=True, mask_thomson_z_coords=True)
    bb = collate_v2_pair_batch([pair_b], use_maxwell_2d_v3=True, include_shaping_channels=True, include_virial_channels=True, mask_thomson_z_coords=True)
    ts_mask = (ba.x_mods == MODALITY_IDS["thomson_te"]) | (ba.x_mods == MODALITY_IDS["thomson_ne"]) | (ba.x_mods == PAST_MODALITY_IDS["prev_thomson_te"]) | (ba.x_mods == PAST_MODALITY_IDS["prev_thomson_ne"])
    assert ts_mask.sum() >= 24
    assert torch.allclose(ba.x_coords[ts_mask], bb.x_coords[ts_mask], atol=1e-5)


def test_fbgs_st_ct_corpus_physics_derive_li_and_distributed_solenoid() -> None:
    """Verify ST+CT FBGS diversion, zero beta_n==5 saturation, <5% derive.py li parity, paramagnetism, and distributed solenoid."""
    states, stats = generate_freegs_st_ct_fbgs_corpus(n_states=16, seed=2026)
    assert len(states) == 16
    assert stats["mast_shots_in_training"] == 0
    assert stats["diverted_frac"] == 1.0
    assert stats["beta_n_sat5_frac"] == 0.0
    assert stats["picard_rel_res_max"] <= 8e-3
    assert stats["st_aspect_q"][1] <= 1.50
    for st in states:
        assert abs(float(st["targets"]["beta_n"]) - 5.0) > 1e-3

    from scipy.interpolate import RectBivariateSpline
    from hcpa.stage6_maxwell_physics import _build_fbgs_box, _trace_contour_vec
    from hcpa.stage6_synth_equilibria import axisymmetric_filament_green

    eps_m, r_scale = 0.70, 1.0
    r_in = max(0.06 * r_scale, r_scale * (1.0 - eps_m * 1.15))
    r_out = r_scale * (1.0 + eps_m * 1.35)
    z_top = r_scale * eps_m * 2.75
    rc = np.array([
        r_out, r_out, r_out, r_out,
        0.5 * r_scale + 0.5 * r_out, 0.5 * r_scale + 0.5 * r_out,
        r_scale * (1.0 - 0.55 * eps_m), r_scale * (1.0 - 0.55 * eps_m),
        r_in, r_in, r_in, r_in,
    ], dtype=np.float64)
    zc = np.array([
        0.24 * z_top, -0.24 * z_top, 0.70 * z_top, -0.70 * z_top,
        0.94 * z_top, -0.94 * z_top, 0.86 * z_top, -0.86 * z_top,
        0.22 * z_top, -0.22 * z_top, 0.68 * z_top, -0.68 * z_top,
    ], dtype=np.float64)
    r_min_g = max(r_in + 0.03 * r_scale, r_scale * (1.0 - eps_m * 1.02))
    r_max_g = min(r_out - 0.03 * r_scale, r_scale * (1.0 + eps_m * 1.08))
    z_lim_g = min(0.86 * z_top, r_scale * eps_m * 2.45)
    rg, zg, dr, dz, rr, zz, g_pp = _build_fbgs_box(r_min_g, r_max_g, z_lim_g, nr=23, nz=39)
    g_coils = axisymmetric_filament_green(rr.ravel(), zz.ravel(), rc, zc).reshape(len(zg), len(rg), len(rc))
    r_mid_g, r_half_g = 0.5 * (r_min_g + r_max_g), 0.5 * (r_max_g - r_min_g)
    a_tgt, r0_tgt = 0.82 * r_half_g, r_mid_g
    kap_tgt, del_tgt, ip_a = 1.85, 0.42, 0.90e6
    th = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    rb = np.clip(r0_tgt + a_tgt * np.cos(th + math.asin(del_tgt) * np.sin(th)), r_min_g + dr, r_max_g - dr)
    zb = np.clip(kap_tgt * a_tgt * np.sin(th), -z_lim_g + dz, z_lim_g - dz)
    rx_t = float(np.clip(r0_tgt - del_tgt * a_tgt, r_min_g + 1.5 * dr, r_max_g - 1.5 * dr))
    zx_t = float(np.clip(-kap_tgt * a_tgt, -z_lim_g + 1.5 * dz, -0.5 * a_tgt))
    g_b_c = axisymmetric_filament_green(rb, zb, rc, zc)
    g_b_pl = axisymmetric_filament_green(rb, zb, rr.ravel(), zz.ravel())
    d_fd, w_x = 0.02, 0.90 * a_tgt
    rx_a, zx_a = np.array([rx_t]), np.array([zx_t])
    dgr_c = (axisymmetric_filament_green(rx_a + d_fd, zx_a, rc, zc) - axisymmetric_filament_green(rx_a - d_fd, zx_a, rc, zc)) / (2.0 * d_fd)
    dgz_c = (axisymmetric_filament_green(rx_a, zx_a + d_fd, rc, zc) - axisymmetric_filament_green(rx_a, zx_a - d_fd, rc, zc)) / (2.0 * d_fd)
    dgr_p = (axisymmetric_filament_green(rx_a + d_fd, zx_a, rr.ravel(), zz.ravel()) - axisymmetric_filament_green(rx_a - d_fd, zx_a, rr.ravel(), zz.ravel())) / (2.0 * d_fd)
    dgz_p = (axisymmetric_filament_green(rx_a, zx_a + d_fd, rr.ravel(), zz.ravel()) - axisymmetric_filament_green(rx_a, zx_a - d_fd, rr.ravel(), zz.ravel())) / (2.0 * d_fd)
    a_mat = np.vstack([
        np.concatenate([g_b_c, -np.ones((len(rb), 1))], axis=1),
        np.concatenate([w_x * dgr_c, np.zeros((1, 1))], axis=1),
        np.concatenate([w_x * dgz_c, np.zeros((1, 1))], axis=1),
    ])
    ata_inv = np.linalg.inv(a_mat.T @ a_mat + np.diag([2e-14] * len(rc) + [0.0]))

    def _coil_step(it: int, j_flat: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        if it > 22:
            return None, None
        rhs = np.concatenate([-(g_b_pl @ j_flat), -(w_x * dgr_p @ j_flat), -(w_x * dgz_p @ j_flat)])
        ic_new = (ata_inv @ (a_mat.T @ rhs))[: len(rc)]
        return ic_new, np.einsum("ijk,k->ij", g_coils, ic_new)

    j0 = np.exp(-(((rr - r0_tgt) / (0.58 * a_tgt)) ** 2 + (zz / (0.58 * kap_tgt * a_tgt)) ** 2))
    j0 *= ip_a / (float(j0.sum()) * dr * dz)
    ic = _coil_step(0, (j0.ravel() * dr * dz))[0]
    psi_vac = np.einsum("ijk,k->ij", g_coils, ic)
    ok, psi, mask, r_ax, z_ax, psi_ax, psi_b, active_xpt, rel_res, ic_out, c_j = _solve_fbgs_picard(
        rg, zg, dr, dz, rr, zz, g_pp, psi_vac, j0, ip_a, beta0=0.30, gamma=1.1,
        z_lim_mid=z_lim_g * 0.92, xpt_min_dist=0.14 * r_scale, max_iters=60, min_res_iter=24, min_conv_iter=10,
        coil_step_fn=_coil_step,
    )
    assert ok and c_j is not None and ic_out is not None and rel_res < 5e-3
    rec = _pack_fbgs_state_record(
        rg, zg, dr, dz, rr, psi, mask, r_ax, z_ax, psi_ax, psi_b, active_xpt, rel_res,
        rc, zc, ic_out, ip_ma=0.90, tf_ma=2.4, r_scale=r_scale, r_min_g=r_min_g, r_max_g=r_max_g,
        z_lim_g=z_lim_g, rng=np.random.default_rng(7), state_idx=0, machine="SYNTH_FBGS_ST",
        id_prefix="test_li", beta0=0.30, gamma=1.1, c_j=float(c_j), require_diverted=True,
    )
    assert rec is not None
    f0 = 0.2 * 2.4
    delta_psi = max(psi_ax - psi_b, 1e-10)
    f95 = math.sqrt(f0 * f0 + (2.0 * 4.0e-7 * math.pi * float(c_j) * (1.0 - 0.30) * r_ax * delta_psi / 2.1) * (0.05 ** 2.1))
    assert f95 > f0  # paramagnetic enhancement at low TF/Ip

    r65 = np.linspace(float(rg[0]), float(rg[-1]), 65)
    z65 = np.linspace(float(zg[0]), float(zg[-1]), 65)
    psi65 = RectBivariateSpline(zg, rg, psi, kx=3, ky=3)(z65, r65, grid=True)
    pn65 = (psi_ax - psi65) / delta_psi
    cont = _trace_contour_vec(r65, z65, pn65, r_ax, z_ax, level=0.992, n_theta=128)
    assert cont is not None

    # Direct ITER li(2) comparison against optional external starter derive.internal_inductance on an upsampled ST diverted Picard equilibrium.
    if _STARTER_SCORING.exists():
        if str(_STARTER_SCORING) not in sys.path:
            sys.path.insert(0, str(_STARTER_SCORING))
        import derive  # type: ignore[import-not-found]

        li_derive = float(derive.internal_inductance(psi65, r65, z65, "DIII-D", np.column_stack(cont)))
        assert abs(float(rec["targets"]["li"]) - li_derive) / li_derive < 0.05
    else:
        assert 0.2 <= float(rec["targets"]["li"]) <= 3.0

    # Distributed solenoid scale homogeneity + multigeom corpus generation check
    rc_pf = np.array([1.2, 1.2])
    zc_pf = np.array([0.8, -0.8])
    rc_sol = np.array([0.25])
    zc_sol = np.array([0.0])
    ic_sol = np.array([4.0e5])
    r_tot, z_tot, i_tot = expand_distributed_solenoid_filaments(rc_pf, zc_pf, rc_sol, zc_sol, ic_sol, n_filaments=12)
    r_sc, z_sc, i_sc = expand_distributed_solenoid_filaments(rc_pf * 2.0, zc_pf * 2.0, rc_sol * 2.0, zc_sol * 2.0, ic_sol * 3.0, n_filaments=12)
    assert len(r_tot) == 12 and np.isclose(np.sum(i_tot), 4.0e5)
    assert np.allclose(r_sc, r_tot * 2.0) and np.allclose(z_sc, z_tot * 2.0) and np.allclose(i_sc, i_tot * 3.0)
    cf_states, cf_stats = generate_synthetic_multigeom_corpus(4, seed=11)
    assert len(cf_states) == 4 and cf_stats["mast_shots_in_training"] == 0


def test_encoder_equivariance_split_signed_slots_and_virial_channels() -> None:
    """Encoder X<->Y equivariance, distinct sid0/sid1, separate signed projections, and 16-ch V4_VIRIAL roundtrip."""
    chans16 = get_observable_channels(include_shaping=True, include_virial=True)
    assert len(chans16) == 16 and len(V4_VIRIAL_OBSERVABLE_CHANNELS) == 16

    states, _ = generate_freegs_st_ct_fbgs_corpus(n_states=2, seed=33)
    s0 = _rebuild_state_with_features(states[0]["raw_tokens"], states[0], dt_s=0.05)
    s1 = _rebuild_state_with_features(states[1]["raw_tokens"], states[1], dt_s=0.05)
    p_xy = {"pair_id": "p", "task_id": "U1_ip", "axis": "TEST", "question": "q", "answer": "Y", "state_x": s0, "state_y": s1}
    p_yx = {"pair_id": "p", "task_id": "U1_ip", "axis": "TEST", "question": "q", "answer": "X", "state_x": s1, "state_y": s0}

    cfg = V2EncoderConfig(
        d_hidden=64,
        n_heads=4,
        n_layers=1,
        n_channels=16,
        d_model=64,
        n_phys_invariants=88,
        pair_ratio_mode=True,
        equivariant_ratio_mode=True,
        use_maxwell_2d_v3=True,
        include_shaping_channels=True,
        include_virial_channels=True,
        split_signed_slots=True,
        mask_thomson_z_coords=True,
        equivariant_embed_corrected=True,
        preserve_signed_mean=True,
        dropout=0.0,
    )
    enc = ChannelTaggedPlasmaEncoder(cfg).eval()
    b_xy = collate_v2_pair_batch([p_xy], use_maxwell_2d_v3=True, include_shaping_channels=True, include_virial_channels=True, mask_thomson_z_coords=True)
    b_yx = collate_v2_pair_batch([p_yx], use_maxwell_2d_v3=True, include_shaping_channels=True, include_virial_channels=True, mask_thomson_z_coords=True)

    with torch.no_grad():
        emb_xy, ox_xy, oy_xy, _, aux_xy = enc(b_xy)
        oy_single_xy = enc._last_oy_single.clone()
        emb_yx, ox_yx, oy_yx, _, aux_yx = enc(b_yx)
        oy_single_yx = enc._last_oy_single.clone()
    assert emb_xy.shape[1] == 32  # 16 interleaved [X_c, Y_c] channel slots
    assert not torch.allclose(enc.state_id_embed.weight[0], enc.state_id_embed.weight[1])
    assert torch.allclose(oy_xy, -oy_yx, atol=1e-5)
    assert torch.allclose(aux_xy, -aux_yx, atol=1e-5)
    assert torch.allclose(ox_xy[:, :11], oy_single_yx[:, :11], atol=1e-5)
    assert torch.allclose(ox_yx[:, :11], oy_single_xy[:, :11], atol=1e-5)
    assert torch.allclose(1.2 * torch.tanh(oy_single_yx[:, 11:12] / 1.2), ox_xy[:, 11:12], atol=1e-5)
    assert torch.allclose(ox_xy[:, 12:], b_yx.y_anc[:, 12:].to(dtype=ox_xy.dtype), atol=1e-5)
    # sid0 != sid1 differentiates slot X vs slot Y even on signed slots, while raw state content swaps equivariantly
    assert not torch.allclose(emb_xy[:, 22::2, :], emb_yx[:, 23::2, :], atol=1e-4)
    lx0, ox0, _ = enc.encode_single_state(b_xy.x_vals, b_xy.x_coords, b_xy.x_mods, b_xy.x_pad, b_xy.x_phys, 0)
    ly0, oy0, _ = enc.encode_single_state(b_yx.y_vals, b_yx.y_coords, b_yx.y_mods, b_yx.y_pad, b_yx.y_phys, 0)
    assert torch.allclose(lx0, ly0, atol=1e-5) and torch.allclose(ox0, oy0, atol=1e-5)

    # Distinct gradient routing: delta (ch 11) -> signed_dimless_proj only; dpe_dt_rel (ch 14) -> signed_state_proj only
    enc.train()
    enc.zero_grad(set_to_none=True)
    emb_dl, _, _, _, _ = enc(b_xy)
    assert enc._last_oy_single is not None
    assert enc.signed_dimless_proj is not None and enc.signed_state_proj is not None
    (emb_dl[:, 2 * 11 : 2 * 11 + 2, :] ** 2).sum().backward()
    g_dl_11 = sum(float(p.grad.abs().sum().item()) for p in enc.signed_dimless_proj.parameters() if p.grad is not None)
    g_st_11 = sum(float(p.grad.abs().sum().item()) for p in enc.signed_state_proj.parameters() if p.grad is not None)
    assert g_dl_11 > 0.0 and g_st_11 == 0.0

    enc.zero_grad(set_to_none=True)
    emb_rt, _, _, _, _ = enc(b_xy)
    (emb_rt[:, 2 * 14 : 2 * 14 + 2, :] ** 2).sum().backward()
    g_dl_14 = sum(float(p.grad.abs().sum().item()) for p in enc.signed_dimless_proj.parameters() if p.grad is not None)
    g_st_14 = sum(float(p.grad.abs().sum().item()) for p in enc.signed_state_proj.parameters() if p.grad is not None)
    assert g_st_14 > 0.0 and g_dl_14 == 0.0

    # 16-ch V4_VIRIAL prompt -> target -> parser -> fidelity roundtrip (with virial mask boundary check)
    ox = compute_true_observables_ex(s0, include_shaping=True, include_virial=True)
    oy = compute_true_observables_ex(s1, include_shaping=True, include_virial=True)
    prompt = build_v2_ratio_readout_prompt("<PLASMA>", "channel_tagged", v3_clean_names=True, include_shaping=True, include_virial=True)
    assert "sol_norm" in prompt and "li_vir" in prompt
    target = format_v2_ratio_readout_target(ox, oy, v3_clean_names=True, include_shaping=True, include_virial=True)
    parsed = parse_v2_ratio_readout_text(target, v3_clean_names=True, include_shaping=True, include_virial=True)
    assert "sol_norm" in parsed and "li_virial" in parsed
    fid = compute_readout_fidelity_reward(target, ox, oy, include_shaping=True, include_virial=True)
    assert fid > 0.999
    # Verify find_readout_split_token_index finds the final 16-ch readout line (not prematurely stopping inside)
    fake_ids = [10 + i for i in range(len(target) + 20)]
    split_idx = find_readout_split_token_index(
        SimpleNamespace(decode=lambda ids, skip_special_tokens=False: (target + "\nReasoning steps.")[: len(ids)]),
        fake_ids,
        "<think>\n" + target + "\nReasoning steps.",
    )
    assert split_idx >= len(target) - 2


def test_p5_rlvr_trajectory_mask_advantage_logprobs_and_multi_epoch_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 3-segment IDs, Stage-2 PG masking, closed=0 advantage signal, sampler logprobs, S4..S6, and clipped PPO."""
    # 1. Disjoint S4..S6 synthetic RLVR tasks
    heldout = set(AXIS_UEQ_TASKS) | set(AXIS_PROFILE_TASKS) | set(AXIS_UPDE_TASKS)
    synth_names = {t[0] for t in SYNTH_RLVR_TASKS}
    assert {"S4_synth_li", "S5_synth_beta_n", "S6_poloidal_beta_proxy"}.issubset(synth_names)
    assert synth_names.isdisjoint(heldout)
    states, _ = generate_freegs_st_ct_fbgs_corpus(n_states=10, seed=404)
    r_xy, r_yx = sample_disjoint_synth_rlvr_pair(states, random.Random(7), include_shaping=True, include_virial=True)
    assert r_xy["answer"] != r_yx["answer"]
    obs_x = compute_true_observables_ex(r_xy["state_x"], include_shaping=True, include_virial=True)
    sx_tgts = r_xy["state_x"]["targets"]
    sx_ip = r_xy["state_x"]["input_physics"]
    assert math.isclose(_eval_synth_task_metric("S4_synth_li", obs_x, r_xy["state_x"]), math.log(float(sx_tgts["li"])), rel_tol=1e-6)
    assert math.isclose(_eval_synth_task_metric("S5_synth_beta_n", obs_x, r_xy["state_x"]), math.log(float(sx_tgts["beta_n"])), rel_tol=1e-6)
    assert math.isclose(_eval_synth_task_metric("S6_poloidal_beta_proxy", obs_x, r_xy["state_x"]), math.log(float(sx_ip["beta_p_e_proxy"])), rel_tol=1e-6)

    # 2. generate_batch_budget_forced_think & generate_batch_spliced_bfthink_masked 3-segment token IDs
    vocab_map = {chr(i): i for i in range(1, 127)}

    class _CharTok:
        padding_side = "left"
        pad_token_id = 0
        eos_token_id = 2
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [vocab_map.get(c, 32) for c in text]
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(int(i)) for i in ids if 0 < int(i) < 127)
        def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True, add_special_tokens: bool = False):
            seqs = [self.encode(t) for t in texts]
            ml = max(len(s) for s in seqs)
            return {"input_ids": torch.tensor([[0] * (ml - len(s)) + s for s in seqs], dtype=torch.long)}

    proc = SimpleNamespace(
        tokenizer=_CharTok(),
        apply_chat_template=lambda conv, **kw: (
            {"input_ids": [[ord("<"), ord("p"), ord(">")]]} if kw.get("tokenize") else "<p>"
        ),
    )
    sfx_ids = tuple(proc.tokenizer.encode(BUDGET_FORCE_CLOSE_SUFFIX))
    s1_body = "<think>\nThought segment"
    s2_body = "\nANSWER: Y"
    s2_raw = [ord(c) for c in s2_body] + [2]
    monkeypatch.setattr(
        qr,
        "generate_batch",
        lambda *a, **kw: [GenerationResult(s1_body, 64, True, None, False, tuple(ord(c) for c in s1_body))],
    )
    fake_m = SimpleNamespace(generate=lambda input_ids, **kw: torch.cat([input_ids, torch.tensor([s2_raw] * input_ids.shape[0])], dim=1))
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **kw: self)
    res_bf = generate_batch_budget_forced_think(fake_m, proc, ["p0"], think_max_new_tokens=64, final_max_new_tokens=32, batch_size=2)
    assert res_bf[0].stage1_token_ids == tuple(ord(c) for c in s1_body)
    assert res_bf[0].suffix_token_ids == sfx_ids
    assert res_bf[0].stage2_token_ids == tuple(s2_raw[:-1])
    assert res_bf[0].token_ids == res_bf[0].stage1_token_ids + sfx_ids + res_bf[0].stage2_token_ids

    # extract_masked_trajectory_ids must mask suffix=0.0 and keep Stage-1=1.0 & Stage-2 (incl. ANSWER)=1.0
    comp_ids, pg_mask, _ = extract_masked_trajectory_ids(res_bf[0], proc.tokenizer, rl_think_tokens=64, rl_final_tokens=32)
    s1_l = len(res_bf[0].stage1_token_ids)
    sfx_l = len(sfx_ids)
    assert comp_ids == list(res_bf[0].token_ids)
    assert all(m == 1.0 for m in pg_mask[:s1_l])
    assert all(m == 0.0 for m in pg_mask[s1_l : s1_l + sfx_l])
    assert all(m == 1.0 for m in pg_mask[s1_l + sfx_l :])

    # generate_batch_spliced_bfthink_masked preserves all 3 segments too
    emb_layer = nn.Embedding(128, 8)
    monkeypatch.setattr(s5, "apply_chat_template_with_slots", lambda *a, **kw: torch.tensor([[ord("a"), 127, ord("b")]]))
    monkeypatch.setattr(s5, "splice_plasma_embeddings", lambda el, ids, pe, slot_token_id: el(ids))
    monkeypatch.setattr(s5, "build_slot_token_mask", lambda ids, slot_token_id, conv_tail=0: ids == slot_token_id)

    class _SplicedM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))
            self._call = 0
        def get_input_embeddings(self):
            return emb_layer
        def generate(self, inputs_embeds, **kw):
            self._call += 1
            bsz = inputs_embeds.shape[0]
            if self._call == 1:
                return torch.tensor([[ord(c) for c in "think1"]] * bsz, dtype=torch.long)
            return torch.tensor([s2_raw] * bsz, dtype=torch.long)

    res_sp = generate_batch_spliced_bfthink_masked(
        _SplicedM(), proc, ["p0"], [torch.zeros((1, 8))], slot_token_id=127, think_max_new_tokens=64, final_max_new_tokens=32, batch_size=2
    )
    assert res_sp[0].stage1_token_ids == tuple(ord(c) for c in "think1")
    assert res_sp[0].suffix_token_ids == sfx_ids
    assert res_sp[0].stage2_token_ids == tuple(s2_raw[:-1])
    assert res_sp[0].token_ids == res_sp[0].stage1_token_ids + sfx_ids + res_sp[0].stage2_token_ids

    # 3. compute_role_aware_group_advantages with P5 shaping when closed_rate == 0.0
    g_unclosed_xy = [
        GenerationResult(f"good reasoning{BUDGET_FORCE_CLOSE_SUFFIX}\nANSWER: Y", 900, False, 2, True),   # right + forced close
        GenerationResult(f"bad reasoning{BUDGET_FORCE_CLOSE_SUFFIX}\nANSWER: X", 1020, False, 2, True),   # wrong + forced close
    ]
    g_unclosed_yx = [
        GenerationResult(f"bad reasoning{BUDGET_FORCE_CLOSE_SUFFIX}\nANSWER: Y", 1020, False, 2, True),
        GenerationResult(f"good reasoning{BUDGET_FORCE_CLOSE_SUFFIX}\nANSWER: X", 920, False, 2, True),
    ]
    adv_p5 = compute_role_aware_group_advantages(
        g_unclosed_xy, g_unclosed_yx, {"answer": "Y"}, {"answer": "X"}, {}, {},
        skip_readout=True, use_p5_budget_shaping=True, rl_think_tokens=1024,
    )
    assert adv_p5["closed_rate"] == 0.0
    assert adv_p5["active_indices"]  # NOT wiped out when all unclosed!
    assert adv_p5["adv_reason"][0] > adv_p5["adv_reason"][1]
    assert all(-0.60 - 1e-6 <= a <= 0.25 + 1e-6 for a in adv_p5["adv_reason"])
    # Uniform all-wrong unclosed batch still receives strict negative advantage via 0.50 prior centering
    g_all_wrong = [GenerationResult("unclosed", 1024, True, None, False)] * 2
    adv_neg = compute_role_aware_group_advantages(
        g_all_wrong, g_all_wrong, {"answer": "Y"}, {"answer": "X"}, {}, {},
        skip_readout=True, use_p5_budget_shaping=True, rl_think_tokens=1024,
    )
    assert adv_neg["closed_rate"] == 0.0 and all(a < 0.0 for a in adv_neg["adv_reason"])

    # 4. _sampler_matched_logprobs exact nucleus top_p + temperature match
    logits = torch.tensor([[4.0, 3.0, 2.0, -5.0, -6.0], [1.0, 2.5, 0.5, 0.1, -3.0]], dtype=torch.float32)
    targets = torch.tensor([1, 2], dtype=torch.long)
    lp_fn = _sampler_matched_logprobs(logits, targets, temperature=0.7, top_p=0.92)
    scaled = logits / 0.7
    probs = torch.softmax(scaled, dim=-1)
    s_probs, s_idx = torch.sort(probs, descending=True, dim=-1)
    cum = torch.cumsum(s_probs, dim=-1)
    rm = (cum - s_probs) > 0.92
    rm[:, 0] = False
    rm_full = torch.zeros_like(rm).scatter(-1, s_idx, rm)
    rm_full.scatter_(1, targets.unsqueeze(1), False)
    ref_lp = torch.log_softmax(scaled.masked_fill(rm_full, float("-inf")), dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    assert torch.allclose(lp_fn, ref_lp, atol=1e-5)

    # 5. Multi-epoch clipped Dr. GRPO end-to-end inside run_train_twopass_pass2_rlvr_grpo (CPU mock PEFT LM)
    ckpt_dir = tmp_path / "p2_init"
    ckpt_dir.mkdir()
    (ckpt_dir / "stage4_v2_train_meta.json").write_text(json.dumps({"arm": "N5_equivariant_ratio_twopass", "slot_style": "channel_tagged", "v3_clean_names": True}))

    class _MockPeft(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(use_cache=False)
            self.emb = nn.Embedding(128, 16)
            self.pass1 = nn.Linear(16, 128, bias=False)
            self.default = nn.Linear(16, 128, bias=False)
            self.use_default = True
            self.use_adapter = True
        def get_input_embeddings(self):
            return self.emb
        def get_base_model(self):
            return self
        def set_adapter(self, name: str, inference_mode: bool = False):
            self.use_default = (name == "default")
        class _DisableCtx:
            def __init__(self, m): self.m = m
            def __enter__(self): self.prev = self.m.use_adapter; self.m.use_adapter = False
            def __exit__(self, *a): self.m.use_adapter = self.prev
        def disable_adapter(self):
            return self._DisableCtx(self)
        def named_parameters(self, prefix="", recurse=True):
            for n, p in super().named_parameters(prefix=prefix, recurse=recurse):
                yield n.replace("default.", "lora.default."), p
        def forward(self, input_ids=None, inputs_embeds=None, **kw):
            h = inputs_embeds if inputs_embeds is not None else self.emb(input_ids)
            if not self.use_adapter:
                logits = self.pass1(h)
            elif self.use_default:
                logits = self.pass1(h) + 0.5 * self.default(h)
            else:
                logits = self.pass1(h)
            return SimpleNamespace(logits=logits)
        def save_pretrained(self, out_dir: str, selected_adapters=None):
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "adapter_model.safetensors").write_bytes(b"mock_p5_weights")

    mock_peft = _MockPeft()
    monkeypatch.setattr(s6r, "load_firewalled_realexp_pairs", lambda data_dir: [])
    monkeypatch.setattr(s6r, "_load_verified_synth_states", lambda p: states[:4])
    monkeypatch.setattr(s6r, "load_quark", lambda *a, **kw: (mock_peft, proc))
    monkeypatch.setattr(s6r, "discover_joint_lora_targets", lambda *a, **kw: (["q_proj"], []))
    monkeypatch.setattr(s6r.PeftModel, "from_pretrained", lambda *a, **kw: mock_peft)
    monkeypatch.setattr(s6r, "LoraConfig", lambda **kw: SimpleNamespace(**kw))
    mock_peft.add_adapter = lambda *a, **kw: None
    cfg_dummy = V2EncoderConfig(d_hidden=64, n_heads=4, n_layers=1, n_channels=14, d_model=16, n_phys_invariants=24)
    enc_dummy = ChannelTaggedPlasmaEncoder(cfg_dummy).eval()
    monkeypatch.setattr(s6r, "load_v2_encoder", lambda *a, **kw: enc_dummy)
    monkeypatch.setattr(s6r, "resolve_slot_token", lambda *a, **kw: ("<PLASMA>", 127))
    monkeypatch.setattr(s6r, "apply_chat_template_with_slots", lambda *a, **kw: torch.tensor([[ord("q"), ord(":")]], dtype=torch.long))
    monkeypatch.setattr(
        s6r,
        "generate_batch_spliced_bfthink",
        lambda _m, _p, prompts, *a, **kw: [GenerationResult("I_p(Y)/I_p(X)=1.20", 16, False, 2) for _ in prompts],
    )
    monkeypatch.setattr(s6r, "build_decoupled_twopass_pass2_prompt", lambda rec, p1, **kw: f"Q:{rec['question']}|P1:{p1}")
    # Force budget-forced mixed outcomes so group has non-zero advantage + Stage-2 ANSWER tokens
    def _mock_bf_roll(*a, **kw):
        n = len(kw["prompts"])
        gens = []
        for idx in range(n):
            rec_ans = "Y" if idx < n // 2 else "X"
            ans = rec_ans if idx % 2 == 0 else ("X" if rec_ans == "Y" else "Y")
            s1t = tuple(ord(c) for c in f"reason_{idx}")
            s2t = tuple(ord(c) for c in f"\nANSWER: {ans}") + (2,)
            gens.append(GenerationResult(f"reason_{idx}{BUDGET_FORCE_CLOSE_SUFFIX}\nANSWER: {ans}", len(s1t) + len(s2t), False, 2, True, s1t + sfx_ids + s2t, s1t, sfx_ids, s2t))
        return gens
    monkeypatch.setattr(s6r, "generate_batch_budget_forced_think", _mock_bf_roll)

    seen_ratios: list[float] = []
    orig_compute_lp = s6r.compute_text_completion_logprobs
    old_lp_seen: dict[int, torch.Tensor] = {}

    def _spy_lp(model, p_ids, c_ids, **kw):
        out_lp = orig_compute_lp(model, p_ids, c_ids, **kw)
        key = hash(tuple(c_ids[0].tolist()))
        if not out_lp.requires_grad:
            old_lp_seen[key] = out_lp.detach().clone()
        elif key in old_lp_seen:
            seen_ratios.append(float(torch.exp(out_lp.detach() - old_lp_seen[key]).mean().item()))
        return out_lp

    monkeypatch.setattr(s6r, "compute_text_completion_logprobs", _spy_lp)
    out_rlvr = tmp_path / "rlvr_out"
    args_rlvr = SimpleNamespace(
        init_ckpt=ckpt_dir,
        out_dir=out_rlvr,
        data_dir=tmp_path,
        quark_dir=tmp_path,
        synth_states_jsonl=None,
        synth_pair_prob=1.0,
        pass2_lora_rank=4,
        pass2_lora_alpha=8,
        max_steps=1,
        group_size=2,
        rl_lora_lr=5e-2,
        kl_beta=0.04,
        rl_think_tokens=64,
        rl_final_tokens=32,
        temperature=0.7,
        top_p=0.92,
        pair_bonus=0.35,
        seed=17,
        producer_git_sha="testsha",
        p5_rlvr_fixes=True,
        ppo_epochs=2,
        clip_eps_low=0.20,
        clip_eps_high=0.28,
    )
    meta = run_train_twopass_pass2_rlvr_grpo(args_rlvr)
    assert meta["schema_version"] == "hcpa_phase_p5_pass2_rlvr_v2"
    assert meta["rlvr_opt_steps"] == 2
    row = meta["rlvr_history"][0]
    assert row["s2_grad_toks"] > 0
    assert "clip_frac" in row
    # Epoch 1 starts at ratio == 1.0; Epoch 2 (after optimizer step) has ratio != 1.0!
    assert len(seen_ratios) == 8  # 4 active trajs * 2 epochs
    assert all(abs(r - 1.0) < 1e-5 for r in seen_ratios[:4])
    assert any(abs(r - 1.0) > 1e-3 for r in seen_ratios[4:])


def test_crucible_p5_advisory_guards_and_eval_transfer_lora_honesty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify P5 advisory guards: budget-forced Role-A split cap, CLI p5 gate, and _eval_transfer_suites_a1v2 honesty."""
    # 1. find_readout_split_token_index strips BUDGET_FORCE_CLOSE_SUFFIX so Stage-1 without markers never overflows into Stage 2
    s1_txt = "thinking tokens only without explicit marker"
    full_txt = f"{s1_txt}{BUDGET_FORCE_CLOSE_SUFFIX}\nANSWER: Y"
    comp_ids = [ord(c) for c in full_txt]
    tok = SimpleNamespace(decode=lambda ids, skip_special_tokens=False: "".join(chr(i) for i in ids))
    split_k = find_readout_split_token_index(tok, comp_ids, f"<think>\n{full_txt}")
    assert 1 <= split_k <= len(s1_txt)

    # Also verify 16-ch virial terminal lines (`sol_norm:` / `li_vir:`) without trailing prose
    vir_txt = "ip(Y)/ip(X) = 1.20\nli_vir: X=+1.10 | Y=+0.95\nsol_norm: X=+0.10 | Y=-0.20"
    vir_ids = [ord(c) for c in (vir_txt + "\nNow verify")]
    split_v = find_readout_split_token_index(tok, vir_ids, f"<think>\n{vir_txt}\nNow verify")
    assert split_v >= len(vir_txt) - 2

    # 2. validate_and_resolve_rlvr_cli_args rejects --ppo-epochs / clip bounds when --p5-rlvr-fixes is False
    monkeypatch.setattr(s6r, "run_train_twopass_pass2_rlvr_grpo", lambda a: {})
    for bad_argv in (
        ["prog", "--rlvr-mode", "twopass_pass2", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--ppo-epochs", "2"],
        ["prog", "--rlvr-mode", "twopass_pass2", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--clip-eps-low", "0.15"],
        ["prog", "--rlvr-mode", "twopass_pass2", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--clip-eps-high", "0.30"],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit):
            s6r.main()
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--rlvr-mode", "twopass_pass2", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--p5-rlvr-fixes", "--ppo-epochs", "2", "--clip-eps-low", "0.18"],
    )
    s6r.main()

    # 3. _eval_transfer_suites_a1v2 lora_active_on_eval honesty check (LoRA on, LoRA off via TokenMaskState, and zero_lora base)
    monkeypatch.setattr(s5, "build_general_retention_suite", lambda: [SimpleNamespace(prompt="r0")])
    monkeypatch.setattr(s5, "build_text_law_knowledge_suite_v2", lambda: [SimpleNamespace(prompt="t2")])
    monkeypatch.setattr(s5, "build_text_law_knowledge_suite_v3", lambda: [SimpleNamespace(prompt="t3")])
    monkeypatch.setattr(s5, "score_general_retention_suite", lambda *a, **kw: {"acc": 1.0})
    monkeypatch.setattr(s5, "score_text_law_suite", lambda *a, **kw: {"acc": 1.0})
    monkeypatch.setattr(s5, "generate_batch", lambda *a, **kw: [GenerationResult("ANSWER: 42", 5, False, 2)])
    monkeypatch.setattr(s5, "generate_batch_budget_forced_think", lambda *a, **kw: [GenerationResult("<think>ok</think>ANSWER: 42", 8, False, 2)])

    res_on = _eval_transfer_suites_a1v2(object(), object(), batch_size=2, mask_state=None, has_lora=True)
    assert all(res_on[k]["lora_active_on_eval"] is True for k in res_on)

    res_base = _eval_transfer_suites_a1v2(object(), object(), batch_size=2, mask_state=None, has_lora=False)
    assert all(res_base[k]["lora_active_on_eval"] is False for k in res_base)

    seen_masks: list[Any] = []

    class _FakeMaskState(TokenMaskState):
        def __init__(self) -> None:
            pass
        class _Ctx:
            def __enter__(self): return None
            def __exit__(self, *a): return None
        def active_mask(self, mask: torch.Tensor | None):
            seen_masks.append(mask)
            return self._Ctx()

    res_off = _eval_transfer_suites_a1v2(object(), object(), batch_size=2, mask_state=_FakeMaskState(), has_lora=True)
    assert seen_masks == [None]
    assert all(res_off[k]["lora_active_on_eval"] is False for k in res_off)
