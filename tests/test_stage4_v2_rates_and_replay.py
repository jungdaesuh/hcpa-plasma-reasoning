"""Behavioral tests for P0-2 / P1-2 Stage-4 v2 runner fixes: replay balance, signed-rate encoder, time-scale shift, manifold v3, and eval hygiene."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path
from typing import Any

import pytest
import torch

from hcpa import stage4_v2_data, stage4_v2_runner, wordings
from hcpa.quark_runtime import GenerationResult
from hcpa.stage4_v2_data import V2_OBSERVABLE_CHANNELS, V2_PHYS_INVARIANT_KEYS, score_v2_predictions
from hcpa.stage4_v2_runner import (
    COMPARATIVE_PHYSICS_REPLAY,
    ChannelTaggedPlasmaEncoder,
    V2EncoderConfig,
    _encode_obs_target_vec,
    _encode_signed_rate_to_3_embeds,
    _encode_signed_rate_to_4_embeds,
    _resolve_record_question,
    _v2_sym,
    _write_v2_items_and_recount,
    assert_replay_disjoint_from_text_law,
    build_path_b_manifold_v2_prompt_and_embeds,
    build_path_b_manifold_v3_prompt_and_embeds,
    build_v2_native_qa_prompt,
    build_v2_ratio_readout_prompt,
    collate_v2_pair_batch,
    compute_equivariant_obs_targets,
    eval_transfer_suite_v3,
    format_path_b_text_v2_prompt,
    format_v2_ratio_readout_target,
    is_unclosed_think,
    load_v2_encoder,
    parse_v2_ratio_readout_text,
    sample_buckingham_dim_shift,
    save_v2_encoder,
)
from hcpa.wordings import (
    TextEvalItem,
    build_general_retention_suite,
    build_text_law_knowledge_suite_v2,
    parse_xy_answer,
)


def _make_state(
    shot_id: str,
    scale: float = 1.0,
    dpe_dt_rel: float = 0.0,
    dip_dt_rel: float = 0.0,
) -> dict[str, Any]:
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
            "dpe_dt_rel": float(dpe_dt_rel),
            "dip_dt_rel": float(dip_dt_rel),
            "has_causal_past": 1.0,
        }
    )
    toks = [
        [5.0, 0.0, 0.0, 1100.0 * scale, 0.0],
        [4.0, 0.0, 0.0, 16.5, 0.0],
        [0.0, 1.94, 0.0, 2.5 * scale, 0.0],
        [1.0, 1.94, 0.0, 4.0 * scale, 0.0],
        [2.0, 2.3, 0.5, 10.0 * scale, 1.0],
        [6.0, 1.94, 0.0, 2.2 * scale, 0.0],
        [7.0, 1.94, 0.0, 3.8 * scale, 0.0],
        [8.0, 0.0, 0.0, 1120.0 * scale, 0.0],
        [9.0, 0.0, 0.0, 0.075, 0.0],
    ]
    return {
        "state_id": f"{shot_id}_0",
        "machine": "DIII-D",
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


def test_comparative_physics_replay_is_balanced_50_50_and_disjoint() -> None:
    """COMPARATIVE_PHYSICS_REPLAY must be balanced 50/50 X vs Y, disjoint from plasma evals, and internally consistent."""
    assert_replay_disjoint_from_text_law()

    xy_answers: list[str] = []
    for q_txt, th_txt, ans_txt in COMPARATIVE_PHYSICS_REPLAY:
        parsed = parse_xy_answer(ans_txt)
        if parsed is not None:
            xy_answers.append(parsed)
            if parsed == "X":
                assert "X > Y" in th_txt, f"Expected X > Y in derivation for {q_txt!r}"
            else:
                assert "Y > X" in th_txt, f"Expected Y > X in derivation for {q_txt!r}"

    n_x = sum(a == "X" for a in xy_answers)
    n_y = sum(a == "Y" for a in xy_answers)
    assert len(xy_answers) >= 12, f"Expected at least 12 XY comparative items, got {len(xy_answers)}"
    assert n_x == n_y, f"COMPARATIVE_PHYSICS_REPLAY must be exact 50/50 X vs Y, got X={n_x}, Y={n_y}"

    ret_prompts = {it.prompt.strip().lower() for it in build_general_retention_suite()}
    law_prompts = {it.prompt.strip().lower() for it in build_text_law_knowledge_suite_v2()}
    for q_txt, _th, _ans in COMPARATIVE_PHYSICS_REPLAY:
        low = q_txt.strip().lower()
        assert low not in ret_prompts, f"Replay overlaps general_retention prompt: {q_txt!r}"
        assert low not in law_prompts, f"Replay overlaps text_law_v2 prompt: {q_txt!r}"


def test_preserve_signed_mean_retains_pair_mean_and_exact_xy_equivariance() -> None:
    """preserve_signed_mean=True retains pair-mean (vx+vy)/2 on channels 10-11 and swaps lx_eff/ly_eff cleanly under X<->Y."""
    torch.manual_seed(17)
    cfg_legacy = V2EncoderConfig(
        d_hidden=32,
        n_heads=4,
        n_layers=1,
        d_model=64,
        slot_style="channel_tagged",
        pair_ratio_mode=True,
        equivariant_ratio_mode=True,
        preserve_signed_mean=False,
    )
    enc_legacy = ChannelTaggedPlasmaEncoder(cfg_legacy).eval()

    torch.manual_seed(17)
    cfg_keep = V2EncoderConfig(
        d_hidden=32,
        n_heads=4,
        n_layers=1,
        d_model=64,
        slot_style="channel_tagged",
        pair_ratio_mode=True,
        equivariant_ratio_mode=True,
        preserve_signed_mean=True,
    )
    enc_keep = ChannelTaggedPlasmaEncoder(cfg_keep).eval()

    # Equal-state baseline shifted jointly by (+5.0, +5.0) on BOTH signed-rate channels (10 & 11):
    # Legacy mode sets lx_eff = sid0 - 0.5*diff, ly_eff = sid1 + 0.5*diff -> exact 0 change!
    # preserve_signed_mean=True must produce a LARGE embedding shift on tokens 20..23!
    s_zero = _make_state("s0", scale=1.0, dpe_dt_rel=0.0, dip_dt_rel=0.0)
    s_plus5 = _make_state("s5", scale=1.0, dpe_dt_rel=5.0, dip_dt_rel=5.0)
    b_zero = collate_v2_pair_batch([{"state_x": s_zero, "state_y": copy.deepcopy(s_zero)}])
    b_plus5 = collate_v2_pair_batch([{"state_x": s_plus5, "state_y": copy.deepcopy(s_plus5)}])

    with torch.no_grad():
        emb_leg_0, _, _, _, _ = enc_legacy(b_zero)
        emb_leg_5, _, _, _, _ = enc_legacy(b_plus5)
        emb_keep_0, _, _, _, _ = enc_keep(b_zero)
        emb_keep_5, _, _, _, _ = enc_keep(b_plus5)

    delta_legacy = float((emb_leg_5[:, 20:24] - emb_leg_0[:, 20:24]).abs().max().item())
    delta_keep_ch10 = float((emb_keep_5[:, 20:22] - emb_keep_0[:, 20:22]).norm().item())
    delta_keep_ch11 = float((emb_keep_5[:, 22:24] - emb_keep_0[:, 22:24]).norm().item())
    ref_norm = float(emb_keep_0[:, 20:22].norm().item())

    assert delta_legacy < 1e-5, f"Legacy mode should erase pair mean (got delta={delta_legacy})"
    assert delta_keep_ch10 > 0.10 * ref_norm, (
        f"preserve_signed_mean=True failed to retain pair-mean shift on ch10: delta={delta_keep_ch10}, ref={ref_norm}"
    )
    assert delta_keep_ch11 > 0.10 * ref_norm, (
        f"preserve_signed_mean=True failed to retain pair-mean shift on ch11: delta={delta_keep_ch11}, ref={ref_norm}"
    )
    # Positive channels 0..9 remain strictly antisymmetric even with preserve_signed_mean=True
    assert torch.allclose(emb_keep_5[:, :20], emb_keep_0[:, :20], atol=1e-5)

    # Exact X <-> Y equivariance on distinct asymmetric states: swapping X and Y swaps lx_eff & ly_eff on ch 10-11!
    sx = _make_state("sx", scale=1.0, dpe_dt_rel=-1.4, dip_dt_rel=0.6)
    sy = _make_state("sy", scale=1.7, dpe_dt_rel=6.8, dip_dt_rel=-2.3)
    b_xy = collate_v2_pair_batch([{"state_x": sx, "state_y": sy}])
    b_yx = collate_v2_pair_batch([{"state_x": sy, "state_y": sx}])

    with torch.no_grad():
        emb_xy, _, oy_xy, lm_obs_xy, aux_xy = enc_keep(b_xy)
        emb_yx, _, oy_yx, lm_obs_yx, aux_yx = enc_keep(b_yx)

    # Interleaved channel_tagged slots: ch10 -> (20=X, 21=Y), ch11 -> (22=X, 23=Y)
    assert torch.allclose(emb_yx[:, 20], emb_xy[:, 21], atol=1e-5), "ch10 X-slot failed X<->Y equivariance"
    assert torch.allclose(emb_yx[:, 21], emb_xy[:, 20], atol=1e-5), "ch10 Y-slot failed X<->Y equivariance"
    assert torch.allclose(emb_yx[:, 22], emb_xy[:, 23], atol=1e-5), "ch11 X-slot failed X<->Y equivariance"
    assert torch.allclose(emb_yx[:, 23], emb_xy[:, 22], atol=1e-5), "ch11 Y-slot failed X<->Y equivariance"
    assert torch.allclose(lm_obs_yx[:, 20], lm_obs_xy[:, 21], atol=1e-5)
    assert torch.allclose(lm_obs_yx[:, 21], lm_obs_xy[:, 20], atol=1e-5)
    assert torch.allclose(lm_obs_yx[:, 22], lm_obs_xy[:, 23], atol=1e-5)
    assert torch.allclose(lm_obs_yx[:, 23], lm_obs_xy[:, 22], atol=1e-5)
    assert torch.allclose(oy_yx, -oy_xy, atol=1e-5), "oy must remain strictly odd across all 12 channels"
    assert torch.allclose(aux_yx, -aux_xy, atol=1e-5)


def test_buckingham_time_scale_shift_and_multiplicative_asinh_equivariance() -> None:
    """sample_buckingham_dim_shift(include_time_scale=True) samples identical d_tau in ch 10-11 and scales rates multiplicatively."""
    # Backward compatibility when include_time_scale=False
    rng_a = random.Random(2026)
    sh_legacy = sample_buckingham_dim_shift(rng_a, include_time_scale=False)
    assert len(sh_legacy) == len(V2_OBSERVABLE_CHANNELS) == 12
    assert sh_legacy[10] == 0.0 and sh_legacy[11] == 0.0

    # Time-scale mode draws d_tau in [-1.5, +1.5] placed identically into elements 10 and 11
    rng_b = random.Random(2026)
    taus = []
    for _ in range(64):
        sh = sample_buckingham_dim_shift(rng_b, include_time_scale=True)
        assert len(sh) == 12
        assert sh[10] == sh[11], f"Channels 10 and 11 must share identical time-scale shift: {sh[10]} vs {sh[11]}"
        assert -1.5 <= sh[10] <= 1.5
        taus.append(sh[10])
    assert any(t != 0.0 for t in taus)
    assert min(taus) < -0.5 and max(taus) > 0.5, f"Expected broad coverage of [-1.5, 1.5], got [{min(taus)}, {max(taus)}]"

    # Multiplicative Buckingham-Pi time scaling v -> v * exp(d_tau) inside asinh in ChannelTaggedPlasmaEncoder
    torch.manual_seed(42)
    cfg = V2EncoderConfig(
        d_hidden=32,
        n_heads=4,
        n_layers=1,
        d_model=64,
        slot_style="channel_tagged",
        pair_ratio_mode=True,
        equivariant_ratio_mode=True,
        preserve_signed_mean=True,
    )
    enc = ChannelTaggedPlasmaEncoder(cfg).eval()
    sx = _make_state("sx", scale=1.0, dpe_dt_rel=2.4, dip_dt_rel=-0.8)
    sy = _make_state("sy", scale=1.4, dpe_dt_rel=-1.5, dip_dt_rel=3.1)
    b_base = collate_v2_pair_batch([{"state_x": sx, "state_y": sy}])

    d_tau = 1.25
    shift_tau = torch.tensor([[0.0] * 10 + [d_tau, d_tau]], dtype=torch.float32)

    # Directly scale anchor signed rates by exp(d_tau) without dim_shift and compare outputs
    t_mult = math.exp(d_tau)
    x_anc_scaled = b_base.x_anc.clone()
    y_anc_scaled = b_base.y_anc.clone()
    x_anc_scaled[:, 10:12] = torch.asinh(torch.sinh(b_base.x_anc[:, 10:12]) * t_mult)
    y_anc_scaled[:, 10:12] = torch.asinh(torch.sinh(b_base.y_anc[:, 10:12]) * t_mult)
    b_rescaled = stage4_v2_runner.V2PairBatch(
        b_base.x_vals, b_base.x_coords, b_base.x_mods, b_base.x_pad, b_base.x_phys,
        b_base.y_vals, b_base.y_coords, b_base.y_mods, b_base.y_pad, b_base.y_phys,
        x_anc_scaled, y_anc_scaled,
    )

    with torch.no_grad():
        emb_shift, _, oy_shift, lm_obs_shift, _ = enc(b_base, dim_shift=shift_tau)
        emb_ref, _, oy_ref, lm_obs_ref, _ = enc(b_rescaled, dim_shift=None)

    assert torch.allclose(emb_shift, emb_ref, atol=1e-5), "dim_shift on ch 10-11 must apply exact multiplicative time scaling"
    assert torch.allclose(oy_shift, oy_ref, atol=1e-5)
    assert torch.allclose(lm_obs_shift, lm_obs_ref, atol=1e-5)

    # Verify SSOT target helper computes matching individual X/Y targets on ch 10-11 and antisymmetric targets on ch 0..9
    ox_obs = {k: (2.4 if k == "dpe_dt_rel" else (-0.8 if k == "dip_dt_rel" else 2.0)) for k, _, _ in V2_OBSERVABLE_CHANNELS}
    oy_obs = {k: (-1.5 if k == "dpe_dt_rel" else (3.1 if k == "dip_dt_rel" else 3.0)) for k, _, _ in V2_OBSERVABLE_CHANNELS}
    tx_t = torch.tensor([_encode_obs_target_vec(ox_obs)], dtype=torch.float32)
    ty_t = torch.tensor([_encode_obs_target_vec(oy_obs)], dtype=torch.float32)
    ratio_tgt, tgt_xy = compute_equivariant_obs_targets(tx_t, ty_t, dim_shift=shift_tau, preserve_signed_mean=True)
    assert abs(float(tgt_xy[0, 20].item()) - math.asinh(2.4 * t_mult)) < 1e-5
    assert abs(float(tgt_xy[0, 21].item()) - math.asinh(-1.5 * t_mult)) < 1e-5
    assert abs(float(tgt_xy[0, 22].item()) - math.asinh(-0.8 * t_mult)) < 1e-5
    assert abs(float(tgt_xy[0, 23].item()) - math.asinh(3.1 * t_mult)) < 1e-5
    assert abs(float(ratio_tgt[0, 10].item()) - (math.asinh(-1.5 * t_mult) - math.asinh(2.4 * t_mult))) < 1e-5


def test_legacy_and_v3_encoder_checkpoint_strict_roundtrip(tmp_path: Path) -> None:
    """Old checkpoints without `preserve_signed_mean` load strictly unchanged; new checkpoints round-trip in BF16."""
    # 1. Simulate legacy on-disk checkpoint missing `preserve_signed_mean` key in config JSON
    leg_dir = tmp_path / "legacy"
    cfg_leg = V2EncoderConfig(
        d_hidden=32, n_heads=4, n_layers=1, d_model=64,
        slot_style="channel_tagged", pair_ratio_mode=True, equivariant_ratio_mode=True,
    )
    enc_leg = ChannelTaggedPlasmaEncoder(cfg_leg).eval()
    assert enc_leg.signed_state_proj is None
    save_v2_encoder(enc_leg, leg_dir)
    cfg_path = leg_dir / "stage4_v2_encoder_config.json"
    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    meta["config"].pop("preserve_signed_mean", None)
    cfg_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    reloaded_leg = load_v2_encoder(leg_dir, device="cpu", dtype=torch.float32)
    assert reloaded_leg.config.preserve_signed_mean is False
    assert reloaded_leg.signed_state_proj is None
    b = collate_v2_pair_batch([{"state_x": _make_state("a", 1.0, 1.0, -0.5), "state_y": _make_state("b", 1.5, 4.0, 2.0)}])
    with torch.no_grad():
        assert torch.allclose(enc_leg(b)[0], reloaded_leg(b)[0], atol=1e-6)

    # 2. Save/reload v3 preserve_signed_mean=True encoder in BF16 with large MAST-scale rates (+45.0, -28.5)
    v3_dir = tmp_path / "v3"
    cfg_v3 = V2EncoderConfig(
        d_hidden=32, n_heads=4, n_layers=1, d_model=64,
        slot_style="channel_tagged", pair_ratio_mode=True, equivariant_ratio_mode=True,
        preserve_signed_mean=True,
    )
    enc_v3 = ChannelTaggedPlasmaEncoder(cfg_v3).eval()
    assert enc_v3.signed_state_proj is not None
    save_v2_encoder(enc_v3, v3_dir)
    reloaded_bf16 = load_v2_encoder(v3_dir, device="cpu", dtype=torch.bfloat16)
    assert reloaded_bf16.config.preserve_signed_mean is True
    b_mast = collate_v2_pair_batch(
        [{"state_x": _make_state("mx", 0.9, 45.0, -12.0), "state_y": _make_state("my", 1.3, -28.5, 18.0)}]
    )
    with torch.no_grad():
        emb_bf16, _, oy_bf16, _, _ = reloaded_bf16(b_mast, dim_shift=torch.tensor([[0.0] * 10 + [1.5, 1.5]]))
    assert emb_bf16.dtype == torch.bfloat16 and torch.isfinite(emb_bf16).all() and torch.isfinite(oy_bf16).all()


def test_signed_rate_4_embeds_avoids_clipping_and_manifold_v3_clean_names() -> None:
    """_encode_signed_rate_to_4_embeds spans [-99.9, +99.9] without ±9.9 clipping; v3 naming replaces `ped` cleanly."""
    # Orthonormal basis vectors for digits 0..9, '+', '-' so every digit slot is uniquely identifiable
    basis = torch.eye(12, dtype=torch.float32)
    digits, plus_e, minus_e = basis[:10], basis[10], basis[11]

    # Legacy 3-embed clips both +15.0 and +45.0 to +9.9
    e3_15 = _encode_signed_rate_to_3_embeds(15.0, digits, plus_e, minus_e)
    e3_45 = _encode_signed_rate_to_3_embeds(45.0, digits, plus_e, minus_e)
    assert torch.allclose(e3_15, e3_45), "Legacy 3-embed should preserve ±9.9 backward-compatible behavior"

    # New 4-embed distinguishes +15.0 vs +45.0 cleanly (no ±9.9 clipping!)
    e4_15 = _encode_signed_rate_to_4_embeds(15.0, digits, plus_e, minus_e)
    e4_45 = _encode_signed_rate_to_4_embeds(45.0, digits, plus_e, minus_e)
    assert e4_15.shape == (4, 12) and e4_45.shape == (4, 12)
    assert not torch.allclose(e4_15, e4_45), "4-embed must distinguish +15.0/s from +45.0/s"
    assert torch.allclose(e4_15[0], plus_e) and torch.allclose(e4_15[1], digits[1]) and torch.allclose(e4_15[2], digits[5]) and torch.allclose(e4_15[3], digits[0])
    assert torch.allclose(e4_45[0], plus_e) and torch.allclose(e4_45[1], digits[4]) and torch.allclose(e4_45[2], digits[5]) and torch.allclose(e4_45[3], digits[0])

    # Check negative rate, asymmetric fractional tenths interpolation (7.75 -> 0.25*d7 + 0.75*d8), and ±99.9 saturation
    e4_neg = _encode_signed_rate_to_4_embeds(-23.775, digits, plus_e, minus_e)
    assert torch.allclose(e4_neg[0], minus_e)
    assert torch.allclose(e4_neg[1], digits[2])
    assert torch.allclose(e4_neg[2], digits[3])
    assert torch.allclose(e4_neg[3], 0.25 * digits[7] + 0.75 * digits[8], atol=1e-5)

    e4_cap = _encode_signed_rate_to_4_embeds(-150.0, digits, plus_e, minus_e)
    assert torch.allclose(e4_cap, torch.stack([minus_e, digits[9], digits[9], digits[9]], dim=0))

    # Clean v3 channel symbol option preserves v2 default (`ped`) while exposing `T_e_edge/T_e_core`
    assert _v2_sym("edge_pedestal_ratio", "ped") == "ped"
    assert _v2_sym("edge_pedestal_ratio", "ped", v3_clean_names=True) == "T_e_edge/T_e_core"

    ox = {k: (15.0 if s else 2.0) for k, _, s in V2_OBSERVABLE_CHANNELS}
    oy = {k: (45.0 if s else 3.0) for k, _, s in V2_OBSERVABLE_CHANNELS}
    pr_m3, emb_m3 = build_path_b_manifold_v3_prompt_and_embeds(
        {"question": "Q_formula?", "question_recall": "Q_recall?"},
        ox, oy, "<|fim_pad|>", digits, plus_e, minus_e, question_field="question_recall",
    )
    # 10 positive * 3 + 2 signed * 2 states * 4 = 46 continuous slots
    assert emb_m3.shape == (46, 12)
    assert pr_m3.count("<|fim_pad|>") == 46
    assert "T_e_edge/T_e_core(Y)/T_e_edge/T_e_core(X)" in pr_m3
    assert "ped(" not in pr_m3
    assert "Q_recall?" in pr_m3 and "Q_formula?" not in pr_m3
    assert "15.0" not in pr_m3 and "45.0" not in pr_m3

    # v3 ratio readout prompt & parser round-trip with T_e_edge/T_e_core
    pr_ro_v3 = build_v2_ratio_readout_prompt("<|fim_pad|>", "channel_tagged", v3_clean_names=True)
    assert "T_e_edge/T_e_core: X=<|fim_pad|> Y=<|fim_pad|>" in pr_ro_v3
    tgt_v3 = format_v2_ratio_readout_target(ox, oy, v3_clean_names=True)
    assert "T_e_edge/T_e_core(Y)/T_e_edge/T_e_core(X) = 1.50" in tgt_v3
    parsed_v3 = parse_v2_ratio_readout_text(tgt_v3, v3_clean_names=True)
    assert len(parsed_v3) == len(V2_OBSERVABLE_CHANNELS)
    assert abs(parsed_v3["edge_pedestal_ratio"] - 1.50) < 1e-3
    assert abs(parsed_v3["dpe_dt_rel"] - 30.0) < 1e-3


def test_hygiene_hooks_question_recall_unclosed_think_locked_blind_and_transfer_v3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify --question-field, --require-closed-think recount, locked-blind guard, and eval_transfer_suite_v3."""
    # 1. question_recall resolution + fail-loud guard on U_eq records missing question_recall
    rec_ueq = {"axis": "U_eq", "pair_id": "p0", "member_id": "A", "question": "Formula Q", "question_recall": "Recall Q"}
    assert _resolve_record_question(rec_ueq, "question") == "Formula Q"
    assert _resolve_record_question(rec_ueq, "question_recall") == "Recall Q"

    rec_real_no_recall = {"axis": "RealExp", "pair_id": "p1", "member_id": "A", "question": "RealExp Q"}
    assert _resolve_record_question(rec_real_no_recall, "question_recall") == "RealExp Q"

    rec_ueq_missing = {"axis": "U_eq", "pair_id": "p2", "member_id": "A", "question": "Formula Q"}
    with pytest.raises(KeyError, match="question_recall"):
        _resolve_record_question(rec_ueq_missing, "question_recall")

    ox = {k: (0.2 if s else 2.0) for k, _, s in V2_OBSERVABLE_CHANNELS}
    oy = {k: (0.4 if s else 3.0) for k, _, s in V2_OBSERVABLE_CHANNELS}
    assert "Recall Q" in format_path_b_text_v2_prompt(rec_ueq, ox, oy, question_field="question_recall")
    assert "Recall Q" in build_v2_native_qa_prompt(rec_ueq, "<|fim_pad|>", "channel_tagged", question_field="question_recall")
    digits = torch.randn(10, 8)
    pr_m2, _ = build_path_b_manifold_v2_prompt_and_embeds(
        rec_ueq, ox, oy, "<|fim_pad|>", digits, torch.randn(8), torch.randn(8), question_field="question_recall"
    )
    assert "Recall Q" in pr_m2 and "Formula Q" not in pr_m2

    # 2. Unclosed-think detection & exact recount under require_closed_think=True vs False
    assert is_unclosed_think("reasoning without closing tag\nANSWER: X") is True
    assert is_unclosed_think("reasoning\n</think>\n\nANSWER: X") is False
    assert is_unclosed_think("reasoning</think><think>reopened") is True

    recs = [
        {"pair_id": "p0", "axis": "U_eq", "cluster_id": "c0", "member_id": "A", "task_id": "U1_tau_R", "answer": "X"},
        {"pair_id": "p0", "axis": "U_eq", "cluster_id": "c0", "member_id": "B", "task_id": "U1_tau_R", "answer": "Y"},
    ]
    gens = [
        GenerationResult("step 1\n</think>\n\nANSWER: X", 20, False, None, False),
        GenerationResult("truncated inside think\nANSWER: Y", 1024, True, None, False),
    ]
    for req_closed, want_hits in ((False, 1), (True, 0)):
        preds = [parse_xy_answer(g.text, require_closed_think=req_closed) for g in gens]
        st, _ = score_v2_predictions(recs, preds, [g.hit_max_tokens for g in gens], [g.new_tokens for g in gens])
        assert st["hcpa_hits"] == want_hits
        out_j = tmp_path / f"eval_rc_{req_closed}.json"
        ev = _write_v2_items_and_recount(
            out_j, {"d3d_val": recs}, {"d3d_val": gens}, {"d3d_val": preds}, {"d3d_val": st},
            require_closed_think=req_closed,
        )
        assert ev["recount_status"] == "EXACT"

    # 3. Locked-blind guard fires BEFORE loading data or GPU models in both eval entrypoints
    base_args = argparse.Namespace(
        mode="eval_base",
        splits="d3d_val,d3d_blind",
        confirm_locked_blind=False,
        data_dir=tmp_path,
        quark_dir=tmp_path,
        out_json=tmp_path / "out.json",
    )
    with pytest.raises(PermissionError, match="confirm-locked-blind"):
        stage4_v2_runner._run_eval_base_or_path_b(base_args)
    with pytest.raises(PermissionError, match="confirm-locked-blind"):
        stage4_v2_runner._run_eval_native(
            argparse.Namespace(
                splits="cross_blind",
                confirm_locked_blind=False,
                ckpt_dir=tmp_path,
                data_dir=tmp_path,
                quark_dir=tmp_path,
                out_json=tmp_path / "out_n.json",
            )
        )

    # 4. eval_transfer_suite_v3 invokes retention (50), text_law_v2 (15 pairs), text_law_v3 nothink & bfThink(1536+512)
    fake_v3 = [
        TextEvalItem(f"v3_{i}a", "D_spitzer_resistivity", f"Q {i}a", "X")
        if k == 0
        else TextEvalItem(f"v3_{i}b", "D_spitzer_resistivity", f"Q {i}b", "Y")
        for i in range(60)
        for k in (0, 1)
    ]
    if not hasattr(wordings, "build_text_law_knowledge_suite_v3"):
        monkeypatch.setattr(wordings, "build_text_law_knowledge_suite_v3", lambda: fake_v3, raising=False)
    v3_suite = wordings.build_text_law_knowledge_suite_v3()
    ret_suite = build_general_retention_suite()
    v2_suite = build_text_law_knowledge_suite_v2()
    expected_by_prompt = {
        **{it.prompt: it.expected for it in ret_suite},
        **{it.prompt: it.expected for it in v2_suite},
        **{it.prompt: it.expected for it in v3_suite},
    }

    bfthink_calls: list[tuple[int, int, int]] = []

    def _fake_gen_batch(_m: Any, _p: Any, prompts: list[str], **_kw: Any) -> list[GenerationResult]:
        return [GenerationResult(f"ANSWER: {expected_by_prompt[pr]}", 12, False, None, False) for pr in prompts]

    def _fake_gen_bfthink(
        _m: Any,
        _p: Any,
        prompts: list[str],
        think_max_new_tokens: int = 1536,
        final_max_new_tokens: int = 256,
        **_kw: Any,
    ) -> list[GenerationResult]:
        bfthink_calls.append((len(prompts), think_max_new_tokens, final_max_new_tokens))
        out_g = []
        for idx, pr in enumerate(prompts):
            if idx == 0:
                out_g.append(GenerationResult(f"unclosed think\nANSWER: {expected_by_prompt[pr]}", 1536, True, None, False))
            else:
                out_g.append(GenerationResult(f"ok\n</think>\n\nANSWER: {expected_by_prompt[pr]}", 64, False, None, False))
        return out_g

    monkeypatch.setattr(stage4_v2_runner, "generate_batch", _fake_gen_batch)
    monkeypatch.setattr(stage4_v2_runner, "generate_batch_budget_forced_think", _fake_gen_bfthink)

    res = eval_transfer_suite_v3(model=None, processor=None, batch_size=16)
    assert set(res.keys()) == {"general_retention", "text_law_v2", "text_law_v3_nothink", "text_law_v3_think"}
    assert res["general_retention"]["hits"] == len(ret_suite) == 50
    assert res["text_law_v2"]["pair_hits"] == len(v2_suite) // 2 == 15
    assert res["text_law_v3_nothink"]["n_pairs"] == len(v3_suite) // 2 == 60
    assert res["text_law_v3_nothink"]["pair_hits"] == 60
    assert res["text_law_v3_think"]["n_pairs"] == len(v3_suite) // 2 == 60
    assert res["text_law_v3_think"]["n_unclosed_think"] == 1
    assert bfthink_calls == [(len(v3_suite), 1536, 512)]


def test_stage4_v2_runner_default_require_closed_think_and_spliced_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI default `--require-closed-think` is True (with `--no-require-closed-think` opt-out) and spliced stage-1 normalizes `<think>`."""
    captured: list[Any] = []

    def _capture_eval(args: Any) -> None:
        captured.append(args)

    monkeypatch.setattr(stage4_v2_runner, "_run_eval_base_or_path_b", _capture_eval)
    monkeypatch.setattr(
        "sys.argv",
        ["stage4_v2_runner.py", "--mode", "eval_base", "--data-dir", "/tmp/d", "--out-json", "/tmp/o.json"],
    )
    stage4_v2_runner.main()
    assert captured[-1].require_closed_think is True

    monkeypatch.setattr(
        "sys.argv",
        [
            "stage4_v2_runner.py",
            "--mode",
            "eval_base",
            "--data-dir",
            "/tmp/d",
            "--out-json",
            "/tmp/o.json",
            "--no-require-closed-think",
        ],
    )
    stage4_v2_runner.main()
    assert captured[-1].require_closed_think is False
