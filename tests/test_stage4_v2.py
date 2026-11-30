"""Behavioral regression tests for Stage-4 v2 fixes (R1..R7, disjoint blocks, Path-B manifold, native encoder)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from hcpa.stage3b_data import load_eval_defg_real_dev_shots, recover_d3d_ip_ka_on_frames
from hcpa.stage4_v2_data import (
    V2_OBSERVABLE_CHANNELS,
    V2_PHYS_INVARIANT_KEYS,
    count_shot_clusters,
    evaluate_7scalar_formula,
    evaluate_physics_law,
    partition_shots_into_disjoint_blocks,
    score_v2_predictions,
)
from hcpa.stage4_v2_runner import (
    ChannelTaggedPlasmaEncoder,
    V2EncoderConfig,
    assert_replay_disjoint_from_text_law,
    build_path_b_manifold_prompt_and_embeds,
    build_path_b_manifold_v2_prompt_and_embeds,
    build_v2_native_qa_prompt,
    build_v2_native_readout_prompt,
    build_v2_ratio_readout_prompt,
    collate_v2_pair_batch,
    format_path_b_text_v2_prompt,
    format_v2_ratio_readout_target,
    format_v2_readout_target,
    load_v2_encoder,
    parse_v2_ratio_readout_text,
    parse_v2_readout_text,
    save_v2_encoder,
)


def _make_v2_state(shot_id: str, scale: float, machine: str = "DIII-D") -> dict:
    ip = {k: 0.25 * scale for k in V2_PHYS_INVARIANT_KEYS}
    ip.update(
        {
            "r0_phys": 1.65,
            "a_phys": 0.58,
            "bt_phys": 2.0,
            "ip_MA": 1.1 * scale,
            "ne_mean_1e19": 4.0 * scale,
            "te_p90_keV": 2.5 * scale,
            "pe_mean": 6.0 * scale * scale,
            "pe_profile_factor": 0.60,
            "te_peaking": 1.5,
            "edge_pedestal_ratio": 0.35,
            "dpe_dt_rel": 0.4 * scale,
            "dip_dt_rel": -0.2 * scale,
            "has_causal_past": 1.0,
        }
    )
    toks = [
        [5.0, 0.0, 0.0, 1100.0 * scale, 0.0],
        [4.0, 0.0, 0.0, 16.5, 0.0],
        [0.0, 1.94, 0.0, 2.5 * scale, 0.0],
        [1.0, 1.94, 0.0, 4.0 * scale, 0.0],
        [2.0, 2.3, 0.5, 10.0 * scale, 1.0],
        [6.0, 1.94, 0.0, 2.2 * scale, 0.0],  # causal past Te
        [7.0, 1.94, 0.0, 3.8 * scale, 0.0],  # causal past ne
        [8.0, 0.0, 0.0, 1120.0 * scale, 0.0],  # causal past Ip
        [9.0, 0.0, 0.0, 0.075, 0.0],  # dt_prev_s
    ]
    return {
        "state_id": f"{shot_id}_0",
        "machine": machine,
        "shot_id": shot_id,
        "time_s": 1.5,
        "raw_tokens": toks,
        "input_physics": ip,
        "targets": {
            "beta_n": 1.8 * scale,
            "li": 1.1,
            "q95": 4.2,
            "r0_m": 1.68,
            "a_m": 0.59,
            "kappa": 1.75,
            "delta": 0.45,
            "future_dbeta_n": 0.15,
            "future_dbeta_n_rate": 1.8,
        },
    }


def test_causal_ip_recovery_never_peeks_future_and_strict_manifest_guard(tmp_path: Path) -> None:
    # Construct valid 2kHz placeholder stored array & step jump at t=1000.5 ms
    n = 100
    stored = -858.1870727539062 + 0.5 * np.arange(n, dtype=np.float64)
    mag_t = -8189.5 + 0.5 * np.arange(n, dtype=np.float64)  # true_t = 0.0, 0.5, 1.0, ...
    cur_ka = np.where(np.arange(n) < 10, 500.0, 1500.0)  # jump happens at true_t = 5.0 ms
    # Target at 4.9 ms MUST read 500.0 (causal last-value-hold), NOT linearly interpolated 1300.0!
    res_causal = recover_d3d_ip_ka_on_frames(cur_ka, stored, mag_t, np.array([4.9, 5.0]), causal=True)
    assert res_causal[0] == 500.0 and res_causal[1] == 1500.0
    res_noncausal = recover_d3d_ip_ka_on_frames(cur_ka, stored, mag_t, np.array([4.9]), causal=False)
    assert res_noncausal[0] > 1000.0  # proves causal=True genuinely fixes the future interpolation leak!

    with pytest.raises(FileNotFoundError, match="refusing silent exclusion bypass"):
        load_eval_defg_real_dev_shots(tmp_path / "missing_dir", strict=True)


def test_disjoint_shot_blocks_prevent_giant_cluster_percolation() -> None:
    rng = np.random.default_rng(7)
    states = [_make_v2_state(f"shot_{i:03d}", 1.0 + 0.01 * i) for i in range(80)]
    blocks = partition_shots_into_disjoint_blocks(states, n_blocks=20, rng=rng)
    assert len(blocks) == 20
    # Build 3 pairs inside every block -> 60 pairs MUST remain exactly 20 balanced clusters of size 3!
    recs = []
    for b_idx, blk in enumerate(blocks):
        for k in range(3):
            sx, sy = blk[k % len(blk)], blk[(k + 1) % len(blk)]
            pid = f"p_{b_idx}_{k}"
            recs.append({"pair_id": pid, "state_x": sx, "state_y": sy})
            recs.append({"pair_id": pid, "state_x": sy, "state_y": sx})
    c_info = count_shot_clusters(recs)
    assert c_info["n_pairs"] == 60
    assert c_info["n_shot_clusters"] == 20
    assert c_info["max_cluster_pairs"] == 3


def test_profile_morph_opposes_7scalar_and_manifold_prompt_has_zero_digits() -> None:
    # State X: broad H-mode pedestal (higher <ne*Te>=8.0, lower ne_mean*Te_p90=10.0)
    # State Y: peaked L-mode core (lower <ne*Te>=6.0, higher ne_mean*Te_p90=12.0)
    ox = {"ip_MA": 1.0, "bt_T": 2.0, "r0_m": 1.7, "a_m": 0.6, "q95": 4.0, "ne_mean": 4.0, "te_p90": 2.5, "pe_mean": 8.0, "te_peaking": 1.2, "edge_pedestal_ratio": 0.6, "dpe_dt_rel": 0.5, "dip_dt_rel": -0.3}
    oy = {"ip_MA": 1.0, "bt_T": 2.0, "r0_m": 1.7, "a_m": 0.6, "q95": 4.0, "ne_mean": 4.0, "te_p90": 3.0, "pe_mean": 6.0, "te_peaking": 2.2, "edge_pedestal_ratio": 0.15, "dpe_dt_rel": -0.4, "dip_dt_rel": 0.2}
    wx, _, _ = evaluate_physics_law("P1_profile_Wth", ox)
    wy, _, _ = evaluate_physics_law("P1_profile_Wth", oy)
    w7x = evaluate_7scalar_formula("P1_profile_Wth", ox)
    w7y = evaluate_7scalar_formula("P1_profile_Wth", oy)
    assert wx > wy and w7x < w7y  # True profile energy genuinely opposes 7-scalar estimate!

    digits = torch.randn(10, 32)
    plus_e, minus_e = torch.randn(32), torch.randn(32)
    rec = {"question": "Which state has higher W_e?"}
    pr, emb = build_path_b_manifold_prompt_and_embeds(rec, ox, oy, "<|fim_pad|>", digits, plus_e, minus_e)
    # 10 positive ratios * 3 slots + 2 signed rates * 2 states * 3 slots = 42 continuous slots, ZERO printed measurements!
    assert emb.shape == (42, 32)
    assert pr.count("<|fim_pad|>") == 42
    assert "8.0" not in pr and "6.0" not in pr and "2.5" not in pr and "3.0" not in pr


def test_v2_channel_tagged_encoder_bf16_roundtrip_and_readout_parser(tmp_path: Path) -> None:
    assert_replay_disjoint_from_text_law()
    cfg = V2EncoderConfig(d_hidden=32, n_heads=4, n_layers=1, d_model=64, slot_style="channel_tagged")
    enc = ChannelTaggedPlasmaEncoder(cfg).eval()
    sx = _make_v2_state("s1", 1.0)
    sy = _make_v2_state("s2", 1.6)
    rec = {"state_x": sx, "state_y": sy, "question": "Q?"}
    batch = collate_v2_pair_batch([rec])
    with torch.no_grad():
        emb, ox, oy, lm_obs, aux = enc(batch)
    assert emb.shape == (1, 2 * len(V2_OBSERVABLE_CHANNELS), 64)
    assert ox.shape == (1, len(V2_OBSERVABLE_CHANNELS))
    assert lm_obs.shape == (1, 2 * len(V2_OBSERVABLE_CHANNELS))
    assert aux.shape == (1, 3)

    save_v2_encoder(enc, tmp_path)
    enc_bf16 = load_v2_encoder(tmp_path, device="cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        emb_b, _, _, _, aux_b = enc_bf16(batch)
    assert emb_b.dtype == torch.bfloat16 and torch.isfinite(emb_b).all() and torch.isfinite(aux_b).all()

    pr_qa = build_v2_native_qa_prompt(rec, "<|fim_pad|>", "channel_tagged")
    pr_ro = build_v2_native_readout_prompt("<|fim_pad|>", "channel_tagged")
    assert pr_qa.count("<|fim_pad|>") == 24 and pr_ro.count("<|fim_pad|>") == 24
    # Verify slots sit at the END of the prompt (Stage-3A GDN fix)
    assert pr_qa.rfind("<|fim_pad|>") > pr_qa.find("ANSWER: Y")

    obs_x = {k: (0.3 if s else 1.5) for k, _, s in V2_OBSERVABLE_CHANNELS}
    obs_y = {k: (-0.4 if s else 2.4) for k, _, s in V2_OBSERVABLE_CHANNELS}
    tgt = format_v2_readout_target(obs_x, obs_y, with_think=True)
    parsed = parse_v2_readout_text(tgt)
    assert len(parsed) == len(V2_OBSERVABLE_CHANNELS)
    assert abs(parsed["dpe_dt_rel"][0] - 0.3) < 1e-3 and abs(parsed["dpe_dt_rel"][1] - (-0.4)) < 1e-3

    # Verify per-axis scoring separates U_eq, RealExp, ProfileMorph cleanly
    recs_s = [
        {"pair_id": "p0", "axis": "U_eq", "task_id": "U2_alfven", "answer": "X", "is_proxy_opposing": True},
        {"pair_id": "p0", "axis": "U_eq", "task_id": "U2_alfven", "answer": "Y", "is_proxy_opposing": True},
        {"pair_id": "p1", "axis": "ProfileMorph", "task_id": "P1_profile_Wth", "answer": "Y", "is_proxy_opposing": True},
        {"pair_id": "p1", "axis": "ProfileMorph", "task_id": "P1_profile_Wth", "answer": "X", "is_proxy_opposing": True},
    ]
    st, hits = score_v2_predictions(recs_s, ["X", "Y", "Y", "Y"], [False] * 4, [100] * 4)
    assert st["per_axis"]["U_eq"]["hits"] == 1 and st["per_axis"]["ProfileMorph"]["hits"] == 0
    assert hits == {"p0": 1, "p1": 0}


def test_wave_c_manifold_v2_and_ratio_encoder_antisymmetry() -> None:
    """Verify Wave-C `<n_e*T_e>_prof` zero-digit manifold v2, ratio readout parser, and antisymmetric pair_ratio_mode."""
    ox = {k: (0.4 if s else 2.0) for k, _, s in V2_OBSERVABLE_CHANNELS}
    oy = {k: (-0.6 if s else 3.0) for k, _, s in V2_OBSERVABLE_CHANNELS}
    digits = torch.randn(10, 16)
    plus_e, minus_e = torch.randn(16), torch.randn(16)
    pr_m2, emb_m2 = build_path_b_manifold_v2_prompt_and_embeds({"question": "Q?"}, ox, oy, "<|fim_pad|>", digits, plus_e, minus_e)
    assert emb_m2.shape == (42, 16) and pr_m2.count("<|fim_pad|>") == 42
    assert "<n_e*T_e>_prof(Y)/<n_e*T_e>_prof(X) = <|fim_pad|>.<|fim_pad|><|fim_pad|>" in pr_m2
    assert "<|fim_pad|>x" not in pr_m2  # trailing x removed!

    pr_t2 = format_path_b_text_v2_prompt({"question": "Q?"}, ox, oy)
    assert "<n_e*T_e>_prof(Y)/<n_e*T_e>_prof(X) = 1.50" in pr_t2

    pr_r = build_v2_ratio_readout_prompt("<|fim_pad|>", "channel_tagged")
    assert pr_r.count("<|fim_pad|>") == 24 and "<n_e*T_e>_prof: X=<|fim_pad|> Y=<|fim_pad|>" in pr_r
    tgt_r = format_v2_ratio_readout_target(ox, oy)
    parsed_r = parse_v2_ratio_readout_text(tgt_r)
    assert len(parsed_r) == len(V2_OBSERVABLE_CHANNELS)
    assert abs(parsed_r["pe_mean"] - 1.50) < 1e-3
    assert abs(parsed_r["dpe_dt_rel"] - (-1.0)) < 1e-3

    # N3 pair_ratio_mode encoder produces valid BF16 embeddings and ratio predictions
    cfg = V2EncoderConfig(d_hidden=32, n_heads=4, n_layers=1, d_model=64, slot_style="channel_tagged", pair_ratio_mode=True)
    enc = ChannelTaggedPlasmaEncoder(cfg).eval()
    sx, sy = _make_v2_state("s1", 1.0), _make_v2_state("s2", 1.5)
    with torch.no_grad():
        emb, ox_h, oy_r, lm_obs, aux = enc(collate_v2_pair_batch([{"state_x": sx, "state_y": sy}]))
    assert emb.shape == (1, 24, 64) and oy_r.shape == (1, 12) and torch.isfinite(emb).all()


def test_n5_equivariant_ratio_exact_antisymmetry_and_buckingham_shift(tmp_path: Path) -> None:
    """Verify N5 exact X<->Y antisymmetry, Buckingham-Pi dimensional shift equivariance, and BF16 save/load."""
    cfg = V2EncoderConfig(
        d_hidden=32, n_heads=4, n_layers=1, d_model=64,
        slot_style="channel_tagged", pair_ratio_mode=True, equivariant_ratio_mode=True,
    )
    enc = ChannelTaggedPlasmaEncoder(cfg).eval()
    sx, sy = _make_v2_state("s1", 1.0), _make_v2_state("s2", 1.7)
    b_xy = collate_v2_pair_batch([{"state_x": sx, "state_y": sy}])
    b_yx = collate_v2_pair_batch([{"state_x": sy, "state_y": sx}])
    with torch.no_grad():
        emb_xy, _, oy_xy, _, aux_xy = enc(b_xy)
        emb_yx, _, oy_yx, _, aux_yx = enc(b_yx)
        shift = torch.tensor([[0.3, -0.5, 0.7, 0.4, 0.2, 0.1, -0.2, -0.1, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        _, _, oy_shifted, _, _ = enc(b_xy, dim_shift=shift)
    # Exact antisymmetry under sensor swap (X <-> Y)
    assert torch.allclose(oy_xy, -oy_yx, atol=1e-5)
    assert torch.allclose(aux_xy, -aux_yx, atol=1e-5)
    # Exact Buckingham-Pi scale equivariance: shifting delta_anc by `shift` shifts oy by EXACTLY `shift`!
    assert torch.allclose(oy_shifted - oy_xy, shift, atol=1e-5)

    save_v2_encoder(enc, tmp_path)
    enc_bf16 = load_v2_encoder(tmp_path, device="cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        emb_b, _, oy_b, _, _ = enc_bf16(b_xy)
    assert emb_b.dtype == torch.bfloat16 and torch.isfinite(emb_b).all() and torch.isfinite(oy_b).all()

