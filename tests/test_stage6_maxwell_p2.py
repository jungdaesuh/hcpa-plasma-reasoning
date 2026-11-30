"""Phase P2 unit & contract tests: Maxwell 2D Biot-Savart Legendre, corrected equivariance, and zero-real-shaping masking."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from hcpa.stage3b_data import MODALITY_IDS
from hcpa.stage4_v2_data import V2_PHYS_INVARIANT_KEYS
from hcpa.stage4_v2_runner import (
    ChannelTaggedPlasmaEncoder,
    V2EncoderConfig,
    _build_thinking_sft_example,
    _fill_masked_shaping_context_from_encoder,
    _load_verified_synth_states,
    _tokenize_with_line_masks,
    build_v2_native_qa_prompt,
    build_v2_native_readout_prompt,
    collate_v2_pair_batch,
    compute_true_observables_ex,
    format_v2_ratio_readout_target,
    format_v2_readout_target,
    load_v2_encoder,
    parse_v2_ratio_readout_text,
    parse_v2_readout_text,
    sample_buckingham_dim_shift,
    save_v2_encoder,
)
from hcpa.stage5_lora_null import (
    build_obs_supervision_masks,
    build_obs_supervision_targets,
    build_prefix_only_sft_example,
    compute_eval_hygiene_diagnostics,
    parse_singlepass_think_ratios,
)
from hcpa.quark_runtime import GenerationResult
from hcpa.stage6_maxwell_physics import (
    MAXWELL_2D_FEATURE_DIM,
    _LEG_B7,
    compute_maxwell_2d_legendre_features,
    generate_tall_fbgs_corpus,
)


class _DummyTok:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Deterministic byte-level encoding excluding eos_token_id=2
        return [10 + (b % 200) for b in text.encode("utf-8")]


class _DummyProc:
    tokenizer = _DummyTok()

    def apply_chat_template(self, conv: Any, **kw: Any) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([[3, 4, 5, 6]], dtype=torch.long)}


def _scale_state_buckingham(state: dict[str, Any], scale_l: float, scale_i: float) -> dict[str, Any]:
    """Scale a plasma state by exact Maxwell/Buckingham-Pi transformation (R, Z)->L*(R, Z), I->s*I."""
    new_toks = []
    for t in state["raw_tokens"]:
        mod, r, z, v, sgn = float(t[0]), float(t[1]), float(t[2]), float(t[3]), float(t[4])
        if int(mod) in (MODALITY_IDS["pf_coil"], MODALITY_IDS["solenoid_coil"], MODALITY_IDS["plasma_current_ka"], MODALITY_IDS["tf_coil_ma_turns"], 9):
            new_toks.append([mod, r * scale_l, z * scale_l, v * scale_i, sgn])
        else:
            new_toks.append([mod, r * scale_l, z * scale_l, v, sgn])
    ip_new = dict(state["input_physics"])
    ip_new["r0_phys"] = float(ip_new["r0_phys"]) * scale_l
    ip_new["a_phys"] = float(ip_new["a_phys"]) * scale_l
    return {**state, "raw_tokens": new_toks, "input_physics": ip_new}


def test_maxwell_2d_legendre_exact_buckingham_scale_invariance() -> None:
    """Maxwell 2D Biot-Savart Legendre features must be invariant under (R,Z)->L*(R,Z) and I->s*I."""
    states, summary = generate_tall_fbgs_corpus(n_states=4, seed=42)
    assert len(states) == 4
    assert summary["mast_shots_in_training"] == 0
    s0 = states[0]
    f_orig = compute_maxwell_2d_legendre_features(s0)
    assert f_orig.shape == (MAXWELL_2D_FEATURE_DIM,)
    assert np.isfinite(f_orig).all()

    s_scaled = _scale_state_buckingham(s0, scale_l=2.3, scale_i=0.41)
    f_scaled = compute_maxwell_2d_legendre_features(s_scaled)
    max_diff = float(np.max(np.abs(f_orig - f_scaled)))
    assert max_diff < 1e-4, f"Maxwell 2D features violated Buckingham-Pi scale invariance: max_diff={max_diff}"


def test_p2_corrected_encoder_exact_xy_equivariance_and_roundtrip(tmp_path: Path) -> None:
    """Upgraded 14-channel Maxwell-2D encoder preserves exact X<->Y equivariance and strict checkpoint roundtrip."""
    states, _ = generate_tall_fbgs_corpus(n_states=4, seed=7)
    rec_xy = {"state_x": states[0], "state_y": states[1]}
    rec_yx = {"state_x": states[1], "state_y": states[0]}

    cfg = V2EncoderConfig(
        d_hidden=64,
        n_heads=4,
        n_layers=1,
        n_channels=14,
        d_model=32,
        n_phys_invariants=len(V2_PHYS_INVARIANT_KEYS) + MAXWELL_2D_FEATURE_DIM,
        slot_style="channel_tagged",
        pair_ratio_mode=True,
        equivariant_ratio_mode=True,
        preserve_signed_mean=True,
        use_maxwell_2d=True,
        include_shaping_channels=True,
        equivariant_embed_corrected=True,
        dropout=0.0,
    )
    torch.manual_seed(101)
    enc = ChannelTaggedPlasmaEncoder(cfg)
    enc.fit_phys_scaler(states)
    enc.eval()

    pb_xy = collate_v2_pair_batch([rec_xy], use_maxwell_2d=True, include_shaping_channels=True)
    pb_yx = collate_v2_pair_batch([rec_yx], use_maxwell_2d=True, include_shaping_channels=True)
    with torch.no_grad():
        emb_xy, ox_xy, oy_xy, _, aux_xy = enc(pb_xy)
        emb_yx, ox_yx, oy_yx, _, aux_yx = enc(pb_yx)

    assert emb_xy.shape == (1, 28, 32)
    assert oy_xy.shape == (1, 14)
    # Exact antisymmetry of predicted log-ratios & signed diffs across ALL 14 channels!
    assert torch.allclose(oy_xy, -oy_yx, atol=1e-5), f"Max oy asymmetry: {(oy_xy + oy_yx).abs().max().item()}"
    assert torch.allclose(aux_xy, -aux_yx, atol=1e-5)
    # Exact slot swap on channel 11 (delta_bot single-state) and signed rates 12-13!
    assert torch.allclose(ox_xy[:, 11:], ox_yx[:, 11:] + oy_yx[:, 11:], atol=1e-5)
    assert torch.allclose(ox_yx[:, 11:], ox_xy[:, 11:] + oy_xy[:, 11:], atol=1e-5)

    # Verify strict checkpoint save/load roundtrip preserves phys_mu/phys_sd and identical outputs
    save_v2_encoder(enc, tmp_path)
    enc2 = load_v2_encoder(tmp_path)
    assert enc2.config.use_maxwell_2d is True
    assert enc2.config.include_shaping_channels is True
    assert enc2.config.equivariant_embed_corrected is True
    with torch.no_grad():
        emb2, _, oy2, _, _ = enc2(pb_xy)
    assert torch.allclose(emb_xy, emb2, atol=1e-6)
    assert torch.allclose(oy_xy, oy2, atol=1e-6)


def test_zero_real_shaping_label_masking_and_shaping_parse_roundtrip(tmp_path: Path) -> None:
    """Mutating real DIII-D kappa/delta by 1000x must produce bitwise 0.0 difference when mask_real_shaping_labels=True."""
    states, _ = generate_tall_fbgs_corpus(n_states=2, seed=99)
    # Clone as real DIII-D states with wildly different EFIT kappa/delta
    real_a = {**states[0], "machine": "DIII-D", "targets": {**states[0]["targets"], "kappa": 1.80, "delta": 0.55}}
    real_b = {**states[1], "machine": "DIII-D", "targets": {**states[1]["targets"], "kappa": 1.50, "delta": 0.25}}
    real_a_mut = {**real_a, "targets": {**real_a["targets"], "kappa": 999.0, "delta": -999.0}}
    real_b_mut = {**real_b, "targets": {**real_b["targets"], "kappa": 0.001, "delta": 999.0}}

    ox1 = compute_true_observables_ex(real_a, include_shaping=True, mask_real_shaping=True)
    oy1 = compute_true_observables_ex(real_b, include_shaping=True, mask_real_shaping=True)
    ox2 = compute_true_observables_ex(real_a_mut, include_shaping=True, mask_real_shaping=True)
    oy2 = compute_true_observables_ex(real_b_mut, include_shaping=True, mask_real_shaping=True)
    assert math.isnan(ox1["kappa"]) and math.isnan(ox1["delta"])

    r1, t1 = build_obs_supervision_targets([ox1], [oy1], None, preserve_signed_mean=True, device="cpu", include_shaping=True)
    r2, t2 = build_obs_supervision_targets([ox2], [oy2], None, preserve_signed_mean=True, device="cpu", include_shaping=True)
    mx, mp, mxy = build_obs_supervision_masks([ox1], [oy1], device="cpu", include_shaping=True)
    assert torch.equal(r1, r2) and torch.equal(t1, t2)
    assert mp[0, 10].item() == 0.0 and mp[0, 11].item() == 0.0
    assert mp[0, 0].item() == 1.0 and mp[0, 12].item() == 1.0 and mp[0, 13].item() == 1.0

    # Verify SFT line-level label masking hides kappa/delta_bot tokens completely while preserving think_cue tail
    proc = _DummyProc()
    ox_syn = compute_true_observables_ex(states[0], include_shaping=True, mask_real_shaping=False)
    oy_syn = compute_true_observables_ex(states[1], include_shaping=True, mask_real_shaping=False)
    f_ids, lbls = build_prefix_only_sft_example(
        proc, "prompt", ox_syn, oy_syn, include_shaping=True, tail_mode="think_cue", mask_line_prefixes=("kappa(", "delta_bot:")
    )
    assert f_ids.shape == lbls.shape
    # Some response tokens must be masked (-100) for kappa/delta_bot, while non-shaping lines stay active!
    resp_lbl = lbls[0, 4:]
    assert int((resp_lbl == -100).sum().item()) > 10
    assert int((resp_lbl != -100).sum().item()) > 50

    # Verify readout formatting + parsing roundtrip for all 14 channels (including kappa & delta_bot!)
    body = format_v2_ratio_readout_target(ox_syn, oy_syn, v3_clean_names=True, include_shaping=True)
    parsed = parse_v2_ratio_readout_text(body, v3_clean_names=True, include_shaping=True)
    parsed_sp = parse_singlepass_think_ratios(body, include_shaping=True)
    assert len(parsed) == 14 and len(parsed_sp) == 14
    assert parsed["kappa"] == pytest.approx(oy_syn["kappa"] / ox_syn["kappa"], abs=0.02)
    assert parsed["delta"] == pytest.approx(oy_syn["delta"] - ox_syn["delta"], abs=0.02)

    # Verify _load_verified_synth_states rejects real MAST/DIII-D contamination
    bad_p = tmp_path / "bad_synth.jsonl"
    bad_p.write_text(json.dumps({**states[0], "machine": "MAST"}) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Non-synthetic state"):
        _load_verified_synth_states(bad_p)


class _MergeBpeTok:
    """Mock fast BPE tokenizer that merges `\\n\\n` into one token ID (999) and emits offsets."""

    eos_token_id = 2
    is_fast = True

    def _tok_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        offs: list[tuple[int, int]] = []
        i = 0
        while i < len(text):
            if text[i : i + 2] == "\n\n":
                ids.append(999)
                offs.append((i, i + 2))
                i += 2
            else:
                ids.append(10 + (ord(text[i]) % 200))
                offs.append((i, i + 1))
                i += 1
        return ids, offs

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok_with_offsets(text)[0]

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False) -> dict[str, Any]:
        ids, offs = self._tok_with_offsets(text)
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out


def test_p2_crucible_f1_to_f6_regressions() -> None:
    """Regression proofs for Crucible Phase P2 findings F1..F6 + U_pde ceiling telemetry."""
    # F1 + Adv2: Legendre basis is strictly orthonormal and FBGS converges below residual threshold
    gram = _LEG_B7 @ _LEG_B7.T
    assert np.allclose(gram, np.eye(10), atol=1e-12)
    states, summ = generate_tall_fbgs_corpus(n_states=6, seed=1234)
    assert len(states) == 6
    assert summ["picard_rel_res_max"] <= 8e-3

    # F2: 14-channel native QA/readout prompts emit exactly 28 slot tokens & roundtrip parse
    slot = "<|slot|>"
    rec_fake = {"question": "Compare kappa.", "axis": "U_pde"}
    p_qa = build_v2_native_qa_prompt(rec_fake, slot, "channel_tagged", include_shaping=True)
    p_ro = build_v2_native_readout_prompt(slot, "channel_tagged", include_shaping=True)
    assert p_qa.count(slot) == 28 and p_ro.count(slot) == 28
    ox_s = compute_true_observables_ex(states[0], include_shaping=True)
    oy_s = compute_true_observables_ex(states[1], include_shaping=True)
    ro_txt = format_v2_readout_target(ox_s, oy_s, with_think=True, include_shaping=True)
    assert len(parse_v2_readout_text(ro_txt, include_shaping=True)) == 14

    # F4: fail-closed allowlist masking (unknown/empty machine is masked) + missing unmasked target raises
    unk = {**states[0], "machine": "EAST"}
    ox_u = compute_true_observables_ex(unk, include_shaping=True, mask_real_shaping=True)
    assert math.isnan(ox_u["kappa"]) and math.isnan(ox_u["delta"])
    missing_k = {**states[0], "targets": {k: v for k, v in states[0]["targets"].items() if k != "kappa"}}
    with pytest.raises(ValueError, match="Missing shaping"):
        compute_true_observables_ex(missing_k, include_shaping=True, mask_real_shaping=False)

    # F5: exact BPE input_ids parity (merged `\n\n` preserved identically between masked & unmasked!)
    btok = _MergeBpeTok()
    txt = "I_p(Y)/I_p(X) = 1.10\nkappa(Y)/kappa(X) = 1.05\ndelta_bot: X=+0.20 | Y=+0.45\ndI_p/dt: X=+0.10/s | Y=-0.10/s\n\nNow I will apply..."
    ids_unm, lbl_unm = _tokenize_with_line_masks(btok, txt, ())
    ids_msk, lbl_msk = _tokenize_with_line_masks(btok, txt, ("kappa(", "delta_bot:"))
    assert ids_unm == ids_msk
    assert 999 in ids_msk
    assert lbl_unm == ids_unm
    assert lbl_msk.count(-100) > 20 and lbl_msk[-1] != -100

    # U_pde readout ceiling check in compute_eval_hygiene_diagnostics
    recs_upde = [
        {"pair_id": "p_k", "axis": "U_pde", "task_id": "T4_kappa_unseen", "answer": "Y"},
        {"pair_id": "p_k", "axis": "U_pde", "task_id": "T4_kappa_unseen", "answer": "X"},
        {"pair_id": "p_d", "axis": "U_pde", "task_id": "T5_delta_unseen", "answer": "X"},
        {"pair_id": "p_d", "axis": "U_pde", "task_id": "T5_delta_unseen", "answer": "Y"},
    ]
    gens_u = [GenerationResult("ok</think>\nANSWER: Y", 10, False, 2, False)] * 4
    hyg = compute_eval_hygiene_diagnostics(
        recs_upde,
        gens_u,
        ["Y", "X", "X", "Y"],
        [{"kappa": 1.25}, {"kappa": 0.80}, {"delta": -0.15}, {"delta": +0.15}],
        include_shaping=True,
    )
    assert hyg["readout_ceiling"]["U_pde"] == {"hits": 2, "total": 2, "hcpa": 1.0}
