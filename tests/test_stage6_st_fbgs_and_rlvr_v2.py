"""Unit, physics invariance, and anti-leakage firewall tests for ST-FBGS + Maxwell-2D v2 + RLVR v2."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model

from hcpa import stage6_maxwell_physics, stage6_rlvr_grpo
from hcpa.quark_runtime import BUDGET_FORCE_CLOSE_SUFFIX, GenerationResult
from hcpa.stage3b_data import MODALITY_IDS
from hcpa.stage4_v2_data import V2_PHYS_INVARIANT_KEYS
from hcpa.stage4_v2_runner import (
    ChannelTaggedPlasmaEncoder,
    V2EncoderConfig,
    _load_verified_synth_states,
    build_decoupled_twopass_pass2_prompt,
    collate_v2_pair_batch,
    compute_true_observables_ex,
    format_v2_ratio_readout_target,
    load_v2_encoder,
    save_v2_encoder,
    validate_pass2_lora_eval_args,
)
from hcpa.stage6_maxwell_physics import (
    MAXWELL_2D_V2_FEATURE_DIM,
    build_hybrid_st_corpus_jsonl,
    compute_maxwell_2d_v2_features,
    extract_combined_phys_vector,
    generate_freegs_st_ct_fbgs_corpus,
    maxwell_feature_dim,
)
from hcpa.stage6_rlvr_grpo import (
    _set_pg_train_mode,
    compute_role_aware_group_advantages,
    extract_on_policy_completion_ids,
    load_firewalled_realexp_pairs,
)


def _scale_state_buckingham(state: dict[str, Any], scale_l: float, scale_i: float) -> dict[str, Any]:
    new_toks = []
    for t in state["raw_tokens"]:
        mod, r, z, v, sgn = float(t[0]), float(t[1]), float(t[2]), float(t[3]), float(t[4])
        if int(mod) in (
            MODALITY_IDS["pf_coil"],
            MODALITY_IDS["solenoid_coil"],
            MODALITY_IDS["plasma_current_ka"],
            MODALITY_IDS["tf_coil_ma_turns"],
            9,
        ):
            new_toks.append([mod, r * scale_l, z * scale_l, v * scale_i, sgn])
        else:
            new_toks.append([mod, r * scale_l, z * scale_l, v, sgn])
    ip_new = dict(state["input_physics"])
    ip_new["r0_phys"] = float(ip_new["r0_phys"]) * scale_l
    ip_new["a_phys"] = float(ip_new["a_phys"]) * scale_l
    return {**state, "raw_tokens": new_toks, "input_physics": ip_new}


def _split_pf_filaments(state: dict[str, Any]) -> dict[str, Any]:
    """Replace each PF coil filament with two superimposed half-current filaments."""
    new_toks = []
    for t in state["raw_tokens"]:
        if int(t[0]) == MODALITY_IDS["pf_coil"]:
            half_i = float(t[3]) * 0.5
            new_toks.append([t[0], t[1], t[2], half_i, t[4]])
            new_toks.append([t[0], t[1], t[2], half_i, t[4]])
        else:
            new_toks.append(list(t))
    return {**state, "raw_tokens": new_toks}


def _mutate_thomson_coords_to_horizontal(state: dict[str, Any]) -> dict[str, Any]:
    """Overwrite Thomson `(R, Z)` coordinates while leaving PF coils & `input_physics` untouched."""
    new_toks = []
    for j, t in enumerate(state["raw_tokens"]):
        if int(t[0]) in (MODALITY_IDS["thomson_te"], MODALITY_IDS["thomson_ne"]):
            new_toks.append([t[0], 0.8 + 0.02 * (j % 24), 0.0, t[3], t[4]])
        else:
            new_toks.append(list(t))
    return {**state, "raw_tokens": new_toks}


def test_maxwell_2d_v2_invariances_and_chord_agnostic() -> None:
    """Maxwell-2D v2 must be 60-dim, scale/coil-split invariant, chord-agnostic, and mutually exclusive with v1."""
    states, summ = generate_freegs_st_ct_fbgs_corpus(n_states=12, seed=123)
    assert len(states) == 12
    assert summ["n_st"] == 6 and summ["n_ct"] == 6
    assert summ["picard_rel_res_max"] <= 8e-3
    assert summ["mast_shots_in_training"] == 0

    for s in states:
        assert s["machine"] == "SYNTH_FBGS_ST"
        assert s["targets"]["future_dbeta_n"] is None
        for k in ("kappa", "delta", "q95", "li", "beta_n", "r0_m", "a_m"):
            assert math.isfinite(float(s["targets"][k]))

    s0 = states[0]
    f0 = compute_maxwell_2d_v2_features(s0)
    assert f0.shape == (MAXWELL_2D_V2_FEATURE_DIM,)
    assert np.isfinite(f0).all()

    # Exact Buckingham-Pi scale invariance
    s_scaled = _scale_state_buckingham(s0, scale_l=2.3, scale_i=1.7)
    f_scaled = compute_maxwell_2d_v2_features(s_scaled)
    assert float(np.max(np.abs(f0 - f_scaled))) < 1e-4

    # Exact coil-split invariance
    s_split = _split_pf_filaments(s0)
    f_split = compute_maxwell_2d_v2_features(s_split)
    assert float(np.max(np.abs(f0 - f_split))) < 1e-4

    # Bitwise ZERO dependence on Thomson (R, Z) chord orientation
    s_horiz = _mutate_thomson_coords_to_horizontal(s0)
    f_horiz = compute_maxwell_2d_v2_features(s_horiz)
    assert np.array_equal(f0, f_horiz)

    # Empty PF coils fallback stays finite and 60-dim
    s_nopf = {**s0, "raw_tokens": [t for t in s0["raw_tokens"] if int(t[0]) != MODALITY_IDS["pf_coil"]]}
    f_nopf = compute_maxwell_2d_v2_features(s_nopf)
    assert f_nopf.shape == (MAXWELL_2D_V2_FEATURE_DIM,) and np.isfinite(f_nopf).all()

    # Mutual exclusion with v1 must fail loudly (in helpers AND V2EncoderConfig constructor)
    assert maxwell_feature_dim(use_maxwell_2d=True) == 58
    assert maxwell_feature_dim(use_maxwell_2d_v2=True) == 60
    with pytest.raises(ValueError, match="mutually exclusive"):
        maxwell_feature_dim(use_maxwell_2d=True, use_maxwell_2d_v2=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        extract_combined_phys_vector(s0, use_maxwell_2d=True, use_maxwell_2d_v2=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        V2EncoderConfig(use_maxwell_2d=True, use_maxwell_2d_v2=True)

    comb_v2 = extract_combined_phys_vector(s0, use_maxwell_2d_v2=True)
    assert comb_v2.shape == (len(V2_PHYS_INVARIANT_KEYS) + MAXWELL_2D_V2_FEATURE_DIM,)


def test_st_fbgs_verified_synth_loader_and_encoder_roundtrip(tmp_path: Path) -> None:
    """`SYNTH_FBGS_ST` passes verified synth loader and 84-dim Maxwell-2D v2 encoder roundtrips cleanly."""
    states, _ = generate_freegs_st_ct_fbgs_corpus(n_states=4, seed=901)
    p = tmp_path / "st_synth.jsonl"
    p.write_text("\n".join(json.dumps(s) for s in states) + "\n", encoding="utf-8")
    loaded = _load_verified_synth_states(p)
    assert len(loaded) == 4 and all(s["machine"] == "SYNTH_FBGS_ST" for s in loaded)

    cfg = V2EncoderConfig(
        d_hidden=32,
        n_heads=4,
        n_layers=1,
        n_channels=14,
        d_model=16,
        n_phys_invariants=len(V2_PHYS_INVARIANT_KEYS) + MAXWELL_2D_V2_FEATURE_DIM,
        slot_style="channel_tagged",
        pair_ratio_mode=True,
        equivariant_ratio_mode=True,
        preserve_signed_mean=True,
        use_maxwell_2d=False,
        use_maxwell_2d_v2=True,
        include_shaping_channels=True,
        equivariant_embed_corrected=True,
        dropout=0.0,
    )
    enc = ChannelTaggedPlasmaEncoder(cfg)
    enc.fit_phys_scaler(loaded)
    enc.eval()
    rec = {"state_x": loaded[0], "state_y": loaded[1]}
    pb = collate_v2_pair_batch([rec], use_maxwell_2d_v2=True, include_shaping_channels=True)
    with torch.no_grad():
        emb, _, oy, _, _ = enc(pb)
    save_v2_encoder(enc, tmp_path)
    enc2 = load_v2_encoder(tmp_path)
    assert enc2.config.use_maxwell_2d_v2 is True and enc2.config.use_maxwell_2d is False
    with torch.no_grad():
        emb2, _, oy2, _, _ = enc2(pb)
    assert torch.allclose(emb, emb2, atol=1e-6)
    assert torch.allclose(oy, oy2, atol=1e-6)


def test_rlvr_v2_soft_budget_reward_and_skip_readout() -> None:
    """Soft budget-close reward breaks 512/1024 zero-variance deadlocks and preserves natural > budget ordering."""
    states, _ = generate_freegs_st_ct_fbgs_corpus(n_states=2, seed=77)
    ox = compute_true_observables_ex(states[0], include_shaping=True)
    oy = compute_true_observables_ex(states[1], include_shaping=True)
    rec_xy = {"pair_id": "p1", "task_id": "T1_beta_n", "answer": "Y", "state_x": states[0], "state_y": states[1]}
    rec_yx = {"pair_id": "p1", "task_id": "T1_beta_n", "answer": "X", "state_x": states[1], "state_y": states[0]}

    ro_xy = format_v2_ratio_readout_target(ox, oy, include_shaping=True)
    g_xy = [
        GenerationResult(f"{ro_xy}\nReason.\n</think>\nANSWER: Y", 100, False, 2, False),  # +1.0 (+bonus)
        GenerationResult(f"{ro_xy}\nLong.\n</think>\nANSWER: Y", 1024, False, 2, True),   # +0.35 (budget clean correct)
        GenerationResult(f"{ro_xy}\nWrong.\n</think>\nANSWER: X", 100, False, 2, False),  # 0.0 (wrong natural)
        GenerationResult(f"{ro_xy}\nWrongBf.\n</think>\nANSWER: X", 1024, False, 2, True),# -0.25 (wrong budget clean)
        GenerationResult("Unclosed think ANSWER: Y", 1024, True, None, False),             # -0.60 (unclosed)
    ]
    g_yx = [
        GenerationResult("Reason.\n</think>\nANSWER: X", 1024, False, 2, True),
        GenerationResult("Wrong.\n</think>\nANSWER: Y", 1024, False, 2, True),
        GenerationResult("Reason.\n</think>\nANSWER: X", 1024, False, 2, True),
        GenerationResult("Wrong.\n</think>\nANSWER: Y", 1024, False, 2, True),
        GenerationResult("Reason.\n</think>\nANSWER: X", 1024, False, 2, True),
    ]

    info_sp = compute_role_aware_group_advantages(g_xy, g_yx, rec_xy, rec_yx, ox, oy, include_shaping=True)
    r_adv = info_sp["adv_reason"][:5]
    assert r_adv[0] > r_adv[1] > r_adv[2] > r_adv[3] > r_adv[4]

    # When ALL closed rollouts hit budget-forced close (`ok_xy=0` naturally), signal STILL remains active!
    g_bf_only = [
        GenerationResult("T\n</think>\nANSWER: Y", 1024, False, 2, True),
        GenerationResult("T\n</think>\nANSWER: X", 1024, False, 2, True),
    ]
    g_bf_yx = [
        GenerationResult("T\n</think>\nANSWER: X", 1024, False, 2, True),
        GenerationResult("T\n</think>\nANSWER: Y", 1024, False, 2, True),
    ]
    info_p2 = compute_role_aware_group_advantages(
        g_bf_only, g_bf_yx, rec_xy, rec_yx, {}, {}, skip_readout=True
    )
    assert info_p2["adv_read"] == [0.0, 0.0, 0.0, 0.0]
    assert info_p2["adv_reason"][0] > info_p2["adv_reason"][1]
    assert len(info_p2["active_indices"]) == 4
    assert info_p2["any_ok_xy"] == 0.5 and info_p2["ok_xy"] == 0.0


def test_twopass_pass2_prompt_firewalls_and_multiadapter(tmp_path: Path) -> None:
    """Verify Pass-2 prompt extraction, anti-leakage firewalls (survive `-O`), and Pass-1/Pass-2 LoRA separation."""
    rec = {"question": "Which state has higher beta_N?"}
    p1 = "<think>\nThinking...\n</think>\nI_p(Y)/I_p(X) = 1.20\nB_T(Y)/B_T(X) = 1.00"
    p2 = build_decoupled_twopass_pass2_prompt(rec, p1)
    assert "Thinking..." not in p2
    assert "I_p(Y)/I_p(X) = 1.20" in p2
    assert "Which state has higher beta_N?" in p2

    # On-policy completion extraction must exclude real BUDGET_FORCE_CLOSE_SUFFIX prose AND keep closed </think>+ANS
    class _Tok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in txt]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(i) for i in ids)

    g_early = GenerationResult(
        "<think>\nprefix text" + BUDGET_FORCE_CLOSE_SUFFIX + "ANSWER: Y",
        100,
        False,
        None,
        True,
        (),
    )
    ids, raw_txt = extract_on_policy_completion_ids(g_early, _Tok(), rl_think_tokens=1024, rl_final_tokens=192)
    assert raw_txt == "prefix text"
    assert "I have finished thinking." not in raw_txt
    assert ids == [ord(c) for c in "prefix text"]

    # Already-closed Stage-1 rollout finalized cleanly without force-close suffix retains </think> and answer prefix
    g_closed_bf = GenerationResult("<think>\nReason.\n</think>\nANSWER: X", 68, False, 2, True, ())
    ids_c, raw_c = extract_on_policy_completion_ids(g_closed_bf, _Tok(), rl_think_tokens=64, rl_final_tokens=192)
    assert "</think>" in raw_c and "ANSWER: X" in raw_c
    assert ids_c == [ord(c) for c in "Reason.\n</think>\nANSWER: X"]

    # Spliced closed Stage-1 rollout with token_ids retains Stage-1 prefix up to rl_think_tokens without "\nANSWER:" seam
    s1_str = "Reason.\n</think>\nANS"
    s1_tok = _Tok().encode(s1_str)
    g_sp_bf = GenerationResult("<think>\n" + s1_str + "\nANSWER: X", len(s1_tok) + 2, False, 2, True, tuple(s1_tok + [65, 88]))
    ids_sp, raw_sp = extract_on_policy_completion_ids(g_sp_bf, _Tok(), rl_think_tokens=len(s1_tok), rl_final_tokens=192)
    assert ids_sp == s1_tok and "</think>" in raw_sp

    # Non-budget-forced natural completion keeps exact token_ids
    g_nat = GenerationResult("<think>\nDone.\n</think>\nANSWER: Y", 5, False, 2, False, (10, 11, 12, 13))
    ids_nat, _ = extract_on_policy_completion_ids(g_nat, _Tok(), rl_think_tokens=1024, rl_final_tokens=192)
    assert ids_nat == [10, 11, 12, 13]

    # Anti-leakage firewalls (explicit RuntimeError -> active even under `python -O`)
    states, _ = generate_freegs_st_ct_fbgs_corpus(n_states=2, seed=55)
    bad_d = tmp_path / "bad_task"
    bad_d.mkdir()
    bad_rec = {
        "pair_id": "p0",
        "task_id": "U1_tau_R",
        "state_x": {**states[0], "machine": "DIII-D"},
        "state_y": {**states[1], "machine": "DIII-D"},
    }
    (bad_d / "stage4_v2_train.jsonl").write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Non-RealExp"):
        load_firewalled_realexp_pairs(bad_d)

    bad_m = tmp_path / "bad_mach"
    bad_m.mkdir()
    bad_mrec = {
        "pair_id": "p0",
        "task_id": "T1_beta_n",
        "state_x": {**states[0], "machine": "MAST"},
        "state_y": {**states[1], "machine": "DIII-D"},
    }
    (bad_m / "stage4_v2_train.jsonl").write_text(json.dumps(bad_mrec) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Non-DIII-D"):
        load_firewalled_realexp_pairs(bad_m)

    # Multi-adapter save/load separation (`pass1_frozen` vs trainable `default` -> `pass2_rlvr`)
    base1 = nn.Sequential(nn.Linear(8, 8))
    p1_m = get_peft_model(base1, LoraConfig(r=4, lora_alpha=8, target_modules=["0"], bias="none"))
    with torch.no_grad():
        for p in p1_m.parameters():
            if p.requires_grad:
                p.fill_(0.25)
    p1_dir = tmp_path / "p1_ckpt"
    p1_m.save_pretrained(str(p1_dir))

    base2 = nn.Sequential(nn.Linear(8, 8))
    with torch.no_grad():
        base2[0].weight.copy_(base1[0].weight)
        base2[0].bias.copy_(base1[0].bias)
    m = PeftModel.from_pretrained(base2, str(p1_dir), adapter_name="pass1_frozen", is_trainable=False)
    m.add_adapter("default", LoraConfig(r=4, lora_alpha=8, target_modules=["0"], bias="none"))
    m.set_adapter("default")
    with torch.no_grad():
        for n, p in m.named_parameters():
            if ".default." in n:
                p.fill_(0.15)
    p2_dir = tmp_path / "p2_ckpt"
    m.save_pretrained(str(p2_dir), selected_adapters=["default"])
    assert (p2_dir / "adapter_model.safetensors").exists()

    # Load into eval topology: default (Pass 1) + pass2_rlvr (Pass 2)
    base_ev = nn.Sequential(nn.Linear(8, 8))
    with torch.no_grad():
        base_ev[0].weight.copy_(base1[0].weight)
        base_ev[0].bias.copy_(base1[0].bias)
    ev = PeftModel.from_pretrained(base_ev, str(p1_dir), adapter_name="default", is_trainable=False)
    ev.load_adapter(str(p2_dir), adapter_name="pass2_rlvr", is_trainable=False)
    x = torch.randn(2, 8)
    ev.set_adapter("default")
    y_ev1 = ev(x).detach()
    y_p1 = p1_m(x).detach()
    assert torch.allclose(y_ev1, y_p1, atol=1e-6)
    ev.set_adapter("pass2_rlvr")
    y_ev2 = ev(x).detach()
    assert not torch.allclose(y_ev1, y_ev2, atol=1e-3)

    # `--pass2-lora-dir` validation guards
    with pytest.raises(ValueError, match="decoupled_twopass"):
        validate_pass2_lora_eval_args(p2_dir, is_text_only=False, native_eval_mode="singlepass")
    with pytest.raises(ValueError, match="text-only"):
        validate_pass2_lora_eval_args(p2_dir, is_text_only=True, native_eval_mode="decoupled_twopass")
    with pytest.raises(FileNotFoundError):
        validate_pass2_lora_eval_args(tmp_path / "missing_dir", is_text_only=False, native_eval_mode="decoupled_twopass")
    validate_pass2_lora_eval_args(p2_dir, is_text_only=False, native_eval_mode="decoupled_twopass")


def test_crucible_f1_to_f5_cli_path_and_hook_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify explicit missing hybrid path raises, CLI rejects mode-inapplicable flags, and grad hooks don't pile up."""
    # F-stage6-maxwell-existing-path-silent-fallback (python API + CLI --n-cf conflict)
    missing = tmp_path / "does_not_exist_hybrid.jsonl"
    with pytest.raises(FileNotFoundError):
        build_hybrid_st_corpus_jsonl(tmp_path / "out.jsonl", existing_hybrid_jsonl=missing, n_st_fbgs=2, seed=1)

    dummy_hyb = tmp_path / "hyb.jsonl"
    dummy_hyb.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--out-jsonl", str(tmp_path / "o.jsonl"), "--existing-hybrid-jsonl", str(dummy_hyb), "--n-cf", "10"],
    )
    with pytest.raises(SystemExit):
        stage6_maxwell_physics.main()

    # F-stage6-rlvr-cli-mode-ignores-options (both twopass_pass2 and singlepass)
    monkeypatch.setattr(stage6_rlvr_grpo, "run_train_twopass_pass2_rlvr_grpo", lambda a: {})
    monkeypatch.setattr(stage6_rlvr_grpo, "run_train_rlvr_grpo", lambda a: {})
    for bad_argv in (
        ["prog", "--rlvr-mode", "twopass_pass2", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--no-mask-real-shaping-labels"],
        ["prog", "--rlvr-mode", "twopass_pass2", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--rl-encoder-lr", "0.1"],
        ["prog", "--rlvr-mode", "twopass_pass2", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--obs-anchor-weight", "0.5"],
        ["prog", "--rlvr-mode", "twopass_pass2", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--w-read-self", "0.2"],
        ["prog", "--rlvr-mode", "singlepass", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--pass2-lora-rank", "64"],
        ["prog", "--rlvr-mode", "singlepass", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--pass2-lora-alpha", "128"],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit):
            stage6_rlvr_grpo.main()

    # Valid twopass_pass2 & singlepass invocations pass CLI validation cleanly
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--rlvr-mode", "twopass_pass2", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--pass2-lora-rank", "8"],
    )
    stage6_rlvr_grpo.main()
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--rlvr-mode", "singlepass", "--data-dir", "/tmp/d", "--init-ckpt", "/tmp/i", "--out-dir", "/tmp/o", "--rl-encoder-lr", "5e-5"],
    )
    stage6_rlvr_grpo.main()

    # F-stage6-rlvr-duplicate-input-grad-hooks: _set_pg_train_mode registers at most 1 input hook across steps
    class _TinyStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(8, 4)
            self.config = type("Cfg", (), {"use_cache": True})()

        def get_input_embeddings(self) -> nn.Module:
            return self.emb

        def enable_input_require_grads(self) -> None:
            self.emb.register_forward_hook(lambda m, i, o: o)

    stub = _TinyStub()
    for _ in range(5):
        _set_pg_train_mode(stub, stub)
    assert len(stub.emb._forward_hooks) == 1

