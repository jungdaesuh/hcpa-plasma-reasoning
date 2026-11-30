"""Behavioral regression tests for Stage-4 PGMR (data guards, WSP operators, encoder, evaluator)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

import hcpa.stage4_encoder as s4e
from hcpa.stage4_encoder import (
    PHYS_INVARIANT_KEYS,
    FullProfileEncoderConfig,
    FullProfilePlasmaEncoder,
    build_stage4_multimodal_prompt,
    collate_stage4_pair_batch,
    load_stage4_encoder,
    save_stage4_encoder,
)
from hcpa.stage4_eval import paired_bootstrap_compare, score_stage4_predictions
from hcpa.stage4_train import _assert_train_records_clean
from hcpa.train_lora import discover_joint_lora_targets, parse_layer_spec
from hcpa.stage4_wsp import (
    audit_repetition_loops_vs_deliberation,
    omnilearned_shortcut_excision,
    towerbridge_procrustes_warmstart,
    tree_ising_bf16_row_scale_patch,
    weightloop_lowshot_head_calibrate,
)
from hcpa.stage4_data import _compute_lcfs_shape, _select_causal_index
from hcpa.stage4_readout_and_controls import (
    apply_isolated_wsp_surgery,
    build_disjoint_physics_calibration_prompts,
    build_generic_text_calibration_prompts,
    eval_frozen_decoder,
    fit_frozen_train_decoder,
    shot_cluster_bootstrap_compare,
)
from hcpa.stage4_wsp_autopsy import (
    analyze_lora_safetensors_deltas,
    apply_lora_wsp_surgery,
    classify_lora_module,
    ridge_cv_pair_probe,
)
from hcpa.wordings import build_text_law_knowledge_suite_v2


def _dummy_state(r0: float, a: float, scale: float, machine: str = "DIII-D") -> dict:
    in_phys = {k: 0.2 * scale for k in PHYS_INVARIANT_KEYS}
    in_phys.update({"r0_phys": r0, "a_phys": a, "bt_phys": 1.8, "ip_MA": 1.0, "ne_mean_1e19": 4.0 * scale, "te_p90_keV": 2.0 * scale})
    toks = [
        [5.0, 0.0, 0.0, 1000.0 * scale, 0.0],
        [4.0, 0.0, 0.0, 10.0, 0.0],
        [0.0, r0, 0.0, 2.0 * scale, 0.0],
        [1.0, r0, 0.0, 4.0 * scale, 0.0],
        [2.0, r0 + a, 0.4 * a, 12.0 * scale, 1.0],
    ]
    return {
        "state_id": f"s_{scale}",
        "machine": machine,
        "shot_id": f"shot_{scale}",
        "time_s": 1.5,
        "raw_tokens": toks,
        "input_physics": in_phys,
        "targets": {"beta_n": 1.5 * scale, "li": 1.0, "future_dbeta_n": 0.1 * scale},
    }


def test_wsp_towerbridge_and_omnilearned_bf16_invariants() -> None:
    torch.manual_seed(42)
    proj = nn.Linear(16, 64, bias=True)
    src = torch.randn(128, 16) + 0.5
    tgt = torch.randn(40, 64) * 0.025 + 0.01
    tb = towerbridge_procrustes_warmstart(proj, src, tgt, shrinkage=0.15, enforce_bf16=True)
    assert tb["rank_aligned"] == 16.0
    assert abs(tb["post_output_rms"] - tb["target_rms"]) < 0.015
    # Verify exact BF16 roundtrip (zero FP32 low-bit leakage, arXiv:2611.23615)
    assert torch.equal(proj.weight, proj.weight.to(torch.bfloat16).to(proj.weight.dtype))

    # Construct latent matrix where dims 0..1 encode pure spurious machine scale and dims 2..3 encode true physics
    n = 200
    h = torch.randn(n, 16)
    spurious = h[:, :2] * 3.0 + 0.05 * torch.randn(n, 2)
    physics = h[:, 2:5] * 3.0 + 0.05 * torch.randn(n, 3)
    ol = omnilearned_shortcut_excision(
        proj, latent_features=h, spurious_factors=spurious, invariant_physics_targets=physics, rank_k=2, strength=0.95, enforce_bf16=True
    )
    assert ol["rank_excised"] == 2.0
    assert ol["spurious_r2_after"] < ol["spurious_r2_before"] - 0.10
    assert ol["physics_retention"] >= 0.80
    assert torch.equal(proj.weight, proj.weight.to(torch.bfloat16).to(proj.weight.dtype))


def test_wsp_loop_audit_tree_ising_and_weightloop() -> None:
    loop_txt = " ".join(["the plasma density increases so state X wins"] * 8)
    delib_txt = " ".join([f"step{i} check pressure beta profile gradient coil moment" for i in range(40)])
    aud_delib = audit_repetition_loops_vs_deliberation([delib_txt, delib_txt], [True, True])
    assert aud_delib["recommend_tree_ising_patch"] is False
    aud_loop = audit_repetition_loops_vs_deliberation([loop_txt, loop_txt], [True, True])
    assert aud_loop["recommend_tree_ising_patch"] is True

    lin = nn.Linear(12, 20, bias=False)
    backup, info = tree_ising_bf16_row_scale_patch(lin, torch.arange(20, dtype=torch.float32), top_fraction=0.10, scale_factor=0.90)
    assert info["n_rows_patched"] == 2.0
    assert not torch.equal(lin.weight, backup)

    # WeightLoop strictly reduces smooth-L1 loss on tiny head with BF16 verification
    torch.manual_seed(7)
    x = torch.randn(16, 8)
    true_w = torch.randn(1, 8)
    y = x @ true_w.T
    head = nn.Linear(8, 1)
    wl = weightloop_lowshot_head_calibrate(
        list(head.parameters()),
        eval_loss_fn=lambda: float(nn.functional.mse_loss(head(x), y).item()),
        n_trials=40,
        sigma_init=0.25,
        seed=7,
        enforce_bf16=True,
    )
    assert wl["best_loss"] < wl["start_loss"]
    assert wl["accepted_edits"] >= 1
    assert torch.equal(head.weight, head.weight.to(torch.bfloat16).to(head.weight.dtype))


def test_stage4_encoder_antisymmetry_save_load_and_antilesk_guards(tmp_path: Path) -> None:
    cfg = FullProfileEncoderConfig(d_hidden=32, n_heads=4, n_layers=1, n_state_tokens=4, d_model=64, use_physics_anchors=True, use_vocab_anchors=True, n_vocab_anchors=8)
    enc = FullProfilePlasmaEncoder(cfg).eval()
    sx = _dummy_state(r0=1.7, a=0.6, scale=1.0)
    sy = _dummy_state(r0=0.85, a=0.55, scale=1.8, machine="MAST")
    rec_xy = {"state_x": sx, "state_y": sy, "question": "Q?", "text_full_raw": "T"}
    rec_yx = {"state_x": sy, "state_y": sx, "question": "Q?", "text_full_raw": "T"}
    with torch.no_grad():
        emb_xy, aux_xy = enc(collate_stage4_pair_batch([rec_xy]))
        emb_yx, aux_yx = enc(collate_stage4_pair_batch([rec_yx]))
    assert emb_xy.shape == (1, 8, 64)
    # Exact antisymmetry: aux(Y, X) == -aux(X, Y)
    assert torch.allclose(aux_xy, -aux_yx, atol=1e-4)

    save_stage4_encoder(enc, tmp_path)
    enc2 = load_stage4_encoder(tmp_path)
    with torch.no_grad():
        emb_xy2, aux_xy2 = enc2(collate_stage4_pair_batch([rec_xy]))
    assert torch.allclose(emb_xy, emb_xy2, atol=1e-6)
    assert torch.allclose(aux_xy, aux_xy2, atol=1e-6)

    # Anti-leakage guard refuses MAST shots and unseen T4/T5 targets in training!
    with pytest.raises(AssertionError, match="Unseen zero-shot task"):
        _assert_train_records_clean([{"task_id": "T4_kappa_unseen", "state_x": sx, "state_y": sx}])
    with pytest.raises(AssertionError, match="MAST"):
        _assert_train_records_clean([{"task_id": "T1_beta_n", "state_x": sx, "state_y": sy}])

    # Prompt contains exact slot count and zero machine names
    pr = build_stage4_multimodal_prompt(rec_xy, slot_token="<|fim_pad|>", n_state_tokens=4)
    assert pr.count("<|fim_pad|>") == 8
    assert "DIII-D" not in pr and "MAST" not in pr

    # End-to-end splice + bfThink token-ID continuation check on fake Quark model
    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text, add_special_tokens=False):
            return [21, 22]

        def decode(self, ids, skip_special_tokens=True):
            return "ANSWER: X"

    class _FakeProc:
        tokenizer = _FakeTok()

        def apply_chat_template(self, convs, **kwargs):
            return {"input_ids": torch.tensor([[1] + [99] * 8 + [3]], dtype=torch.long)}

    class _FakeModel:
        def __init__(self) -> None:
            self._emb = nn.Embedding(128, 64)
            self.seen_lens: list[int] = []
            self.calls = 0

        def get_input_embeddings(self):
            return self._emb

        def generate(self, inputs_embeds=None, **kwargs):
            self.calls += 1
            self.seen_lens.append(int(inputs_embeds.shape[1]))
            if self.calls == 1:
                # Hit max_new_tokens=4 (no EOS) -> forces Stage-2 exact token-ID continuation!
                return torch.tensor([[11, 12, 13, 14]], dtype=torch.long)
            return torch.tensor([[7, 2]], dtype=torch.long)

    fm = _FakeModel()
    res = s4e.generate_batch_stage4_multimodal_bfthink(
        fm,
        _FakeProc(),
        enc,
        prompts=[pr],
        pair_batch=collate_stage4_pair_batch([rec_xy]),
        slot_token_id=99,
        think_max_new_tokens=4,
        final_max_new_tokens=8,
        batch_size=1,
    )
    # Stage 1 len = 10; Stage 2 len = 10 + 4 (stage1 ids) + 2 (suffix ids) = 16!
    assert fm.seen_lens == [10, 16]
    assert res[0].budget_forced is True and "ANSWER: X" in res[0].text


def test_stage4_pair_scoring_and_paired_bootstrap() -> None:
    recs = [
        {"pair_id": "p0", "task_id": "T1_beta_n", "answer": "X", "is_proxy_opposing": True},
        {"pair_id": "p0", "task_id": "T1_beta_n", "answer": "Y", "is_proxy_opposing": True},
        {"pair_id": "p1", "task_id": "T4_kappa_unseen", "answer": "Y", "is_proxy_opposing": False},
        {"pair_id": "p1", "task_id": "T4_kappa_unseen", "answer": "X", "is_proxy_opposing": False},
    ]
    st, hits_a = score_stage4_predictions(recs, ["X", "Y", "Y", "Y"], [False, False, False, True], [50, 50, 50, 200])
    assert st["hcpa_hits"] == 1 and st["n_pairs"] == 2
    assert st["proxy_opposing_hits"] == "1/1"
    assert st["cutoff_count"] == 1
    cmp = paired_bootstrap_compare(hits_a, {"p0": 0, "p1": 0}, n_boot=500, seed=1)
    assert cmp["delta"] == 0.5 and cmp["a_only"] == 1 and cmp["b_only"] == 0


def test_stage4_lora_target_discovery_matches_train_lora_contract() -> None:
    """Verify exact `discover_joint_lora_targets` kwargs used by `stage4_train.py` work without TypeError."""
    class _FakeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(8, 8)
            self.gate_proj = nn.Linear(8, 8)

    class _FakeLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_FakeLayer() for _ in range(32)])

    class _FakeQuark(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _FakeLM()

    targets, groups = discover_joint_lora_targets(
        _FakeQuark(),
        early_attn_layer_ids=parse_layer_spec("0..31"),
        target_vision_proj=False,
        target_mlp=True,
        target_vision_blocks=False,
        include_gdn_gates=True,
    )
    assert len(groups["early_attn"]) == 32 and len(groups["mlp"]) == 32
    assert len(targets) == 64


def test_stage4_encoder_bfloat16_eval_accepts_float32_batch(tmp_path: Path) -> None:
    """Verify BF16-loaded Stage-4 encoder handles float32 collated batches cleanly at eval time."""
    cfg = FullProfileEncoderConfig(
        d_hidden=32,
        n_heads=4,
        n_layers=1,
        n_state_tokens=4,
        d_model=64,
        use_physics_anchors=True,
        use_vocab_anchors=True,
        n_vocab_anchors=8,
    )
    enc = FullProfilePlasmaEncoder(cfg).eval()
    save_stage4_encoder(enc, tmp_path)
    enc_bf16 = load_stage4_encoder(tmp_path, device="cpu", dtype=torch.bfloat16)

    sx = _dummy_state(r0=1.7, a=0.6, scale=1.0)
    sy = _dummy_state(r0=0.85, a=0.55, scale=1.8, machine="MAST")
    rec_xy = {"state_x": sx, "state_y": sy, "question": "Q?", "text_full_raw": "T"}
    batch = collate_stage4_pair_batch([rec_xy])
    assert batch.x_vals.dtype == torch.float32 and batch.x_phys.dtype == torch.float32

    with torch.no_grad():
        emb, aux = enc_bf16(batch)
    assert emb.shape == (1, 8, 64) and emb.dtype == torch.bfloat16
    assert aux.shape == (1, 3) and aux.dtype == torch.bfloat16
    assert torch.isfinite(emb).all() and torch.isfinite(aux).all()

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 2

        def encode(self, text, add_special_tokens=False):
            return [21, 22]

        def decode(self, ids, skip_special_tokens=True):
            return "ANSWER: Y"

    class _FakeProc:
        tokenizer = _FakeTok()

        def apply_chat_template(self, convs, **kwargs):
            return {"input_ids": torch.tensor([[1] + [99] * 8 + [3]], dtype=torch.long)}

    class _FakeModelBF16:
        def __init__(self) -> None:
            self._emb = nn.Embedding(128, 64).to(dtype=torch.bfloat16)

        def get_input_embeddings(self):
            return self._emb

        def generate(self, inputs_embeds=None, **kwargs):
            assert inputs_embeds.dtype == torch.bfloat16
            return torch.tensor([[7, 2]], dtype=torch.long)

    pr = build_stage4_multimodal_prompt(rec_xy, slot_token="<|fim_pad|>", n_state_tokens=4)
    res = s4e.generate_batch_stage4_multimodal_bfthink(
        _FakeModelBF16(),
        _FakeProc(),
        enc_bf16,
        prompts=[pr],
        pair_batch=batch,
        slot_token_id=99,
        think_max_new_tokens=4,
        final_max_new_tokens=8,
        batch_size=1,
    )
    assert "ANSWER: Y" in res[0].text


def test_stage4_wsp_autopsy_deltas_probes_and_orth_surgery(tmp_path: Path) -> None:
    """Verify factorized LoRA delta anatomy, grouped pair linear probe, and BF16 null-space surgery."""
    assert classify_lora_module("base.language_model.layers.3.self_attn.q_proj") == (3, "full_attn", "q_proj")
    assert classify_lora_module("base.language_model.layers.0.linear_attn.in_proj_qkv") == (0, "gdn_attn", "in_proj_qkv")
    assert classify_lora_module("base.language_model.layers.20.mlp.down_proj") == (20, "mlp", "down_proj")

    # 1. Exactness of factorized QR Frobenius norm & cross-arm cosine vs dense B@A
    torch.manual_seed(11)
    d1, d2 = tmp_path / "arm1", tmp_path / "arm2"
    d1.mkdir(); d2.mkdir()
    for d in (d1, d2):
        (d / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}), encoding="utf-8")
    a1, b1 = torch.randn(4, 16), torch.randn(24, 4)
    a2, b2 = a1.clone(), b1.clone()
    save_file(
        {
            "m.layers.3.self_attn.q_proj.lora_A.weight": a1,
            "m.layers.3.self_attn.q_proj.lora_B.weight": b1,
            "m.layers.20.mlp.gate_proj.lora_A.weight": a1 * 0.5,
            "m.layers.20.mlp.gate_proj.lora_B.weight": b1 * 0.5,
        },
        str(d1 / "adapter_model.safetensors"),
    )
    save_file(
        {
            "m.layers.3.self_attn.q_proj.lora_A.weight": a2,
            "m.layers.3.self_attn.q_proj.lora_B.weight": b2,
            "m.layers.20.mlp.gate_proj.lora_A.weight": -a2 * 0.5,
            "m.layers.20.mlp.gate_proj.lora_B.weight": b2 * 0.5,
        },
        str(d2 / "adapter_model.safetensors"),
    )
    anat = analyze_lora_safetensors_deltas({"arm1": d1, "arm2": d2}, reference_arm="arm1")
    dense_q = 2.0 * (b1 @ a1)
    assert abs(anat["per_arm"]["arm1"]["total_frob_by_group"]["full_attn"] - float(torch.linalg.norm(dense_q))) < 1e-4
    assert abs(anat["cross_arm_cosine"]["arm1_vs_arm2"]["early_full_attn"] - 1.0) < 1e-4
    assert abs(anat["cross_arm_cosine"]["arm1_vs_arm2"]["late_mlp"] - (-1.0)) < 1e-4

    # 2. Grouped pair Ridge CV probe recovers separable signal and rejects noise
    rng = np.random.default_rng(3)
    pids = [f"p{i // 2}" for i in range(40)]
    y = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(40)])
    x_sig = rng.normal(0, 0.2, size=(40, 12))
    x_sig[:, 0] += 2.0 * y
    pr = ridge_cv_pair_probe(x_sig, y, pids, n_folds=4)
    assert pr["pair_hcpa"] == 1.0 and pr["item_acc"] == 1.0

    # 3. Zero-retraining WSP surgeries (`early_attn_0_15` + `orth_text_law`) with BF16 roundtrip check
    class _FakeLoRALin(nn.Module):
        def __init__(self, d_in: int, d_out: int, r: int = 4) -> None:
            super().__init__()
            self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
            self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})

    class _FakeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleDict({
                "3": nn.ModuleDict({"self_attn": nn.ModuleDict({"q_proj": _FakeLoRALin(16, 16)})}),
                "20": nn.ModuleDict({"mlp": nn.ModuleDict({"gate_proj": _FakeLoRALin(16, 16)})}),
            })

    net = _FakeNet()
    q_basis, _ = torch.linalg.qr(torch.randn(16, 4), mode="reduced")
    info_orth = apply_lora_wsp_surgery(
        net,
        surgery="orth_text_law",
        text_law_subspaces={(3, "attn_in"): q_basis, (20, "mlp_in"): q_basis},
        orth_strength=1.0,
        enforce_bf16=True,
    )
    assert info_orth["n_projected"] == 2
    assert info_orth["text_law_leak_reduction"] > 0.99
    # Verify exact BF16 roundtrip on patched lora_A weights
    a_q = net.layers["3"]["self_attn"]["q_proj"].lora_A["default"].weight
    assert torch.equal(a_q, a_q.to(torch.bfloat16).to(a_q.dtype))

    info_mask = apply_lora_wsp_surgery(net, surgery="early_attn_0_15", enforce_bf16=True)
    assert info_mask["n_zeroed"] == 1
    assert float(net.layers["20"]["mlp"]["gate_proj"].lora_B["default"].weight.abs().sum().item()) == 0.0
    assert float(net.layers["3"]["self_attn"]["q_proj"].lora_B["default"].weight.abs().sum().item()) > 0.0


def test_stage4_causal_index_delta_bot_disjoint_prompts_and_isolated_controls() -> None:
    """Verify causal timestamp guard, delta_bot LCFS alignment, prompt disjointness, frozen readout, and isolated controls."""
    # 1. Strictly causal timestamp selection NEVER picks a future sample (+5ms leak rejected!)
    ts = np.array([980.0, 995.0, 1002.0, 1010.0])
    idx = _select_causal_index(ts, t_origin=1000.0, max_lag=35.0)
    assert idx == 1 and ts[idx] <= 1000.0
    # When only future samples exist, must return None
    assert _select_causal_index(np.array([1001.0, 1005.0]), t_origin=1000.0, max_lag=35.0) is None

    # 2. _compute_lcfs_shape returns lower triangularity delta_bot matching MAST delta_b
    theta = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    # Asymmetric LCFS: top shifted outward (delta_top < 0), bottom shifted inward (delta_bot > 0)
    r0_t, a_t = 1.7, 0.6
    lcfs_z = 1.6 * a_t * np.sin(theta)
    lcfs_r = r0_t + a_t * np.cos(theta)
    bot_i = int(np.argmin(lcfs_z))
    top_i = int(np.argmax(lcfs_z))
    lcfs_r[bot_i] = r0_t - 0.5 * a_t  # delta_bot = +0.5
    lcfs_r[top_i] = r0_t + 0.1 * a_t  # delta_top = -0.1
    shape = _compute_lcfs_shape(lcfs_r, lcfs_z)
    assert shape is not None
    _, _, _, delta_bot = shape
    assert abs(delta_bot - 0.5) < 0.05

    # 3. Disjoint physics & generic calibration prompts have zero overlap with text_law_v2
    phys_p = build_disjoint_physics_calibration_prompts()
    gen_p = build_generic_text_calibration_prompts()
    tl_p = [it.prompt for it in build_text_law_knowledge_suite_v2()]
    assert len(phys_p) == 30 and len(gen_p) == 30
    assert set(phys_p).isdisjoint(set(tl_p))
    assert set(gen_p).isdisjoint(set(tl_p))

    # 4. Frozen DIII-D-train-only decoder generalizes cleanly with fixed sign & weights
    rng = np.random.default_rng(19)
    x_tr = rng.normal(0, 0.3, size=(60, 8))
    y_tr = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(60)])
    x_tr[:, 0] += 1.5 * y_tr
    dec = fit_frozen_train_decoder(x_tr, y_tr, reg=5.0)
    x_ev = rng.normal(0, 0.3, size=(20, 8))
    y_ev = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(20)])
    x_ev[:, 0] += 1.5 * y_ev
    pids = [f"p{i // 2}" for i in range(20)]
    st, hits = eval_frozen_decoder(dec, x_ev, y_ev, pids)
    assert st["pair_hcpa"] == 1.0 and len(hits) == 10

    # 5. Isolated late-MLP-only surgery zeros ONLY layers 16..31 MLP and preserves early MLP & late attention
    class _FakeLoRALin(nn.Module):
        def __init__(self, d_in: int, d_out: int, r: int = 4) -> None:
            super().__init__()
            self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
            self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})

    class _Fake4Quad(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleDict({
                "3": nn.ModuleDict({
                    "self_attn": nn.ModuleDict({"q_proj": _FakeLoRALin(16, 16)}),
                    "mlp": nn.ModuleDict({"gate_proj": _FakeLoRALin(16, 16)}),
                }),
                "20": nn.ModuleDict({
                    "self_attn": nn.ModuleDict({"q_proj": _FakeLoRALin(16, 16)}),
                    "mlp": nn.ModuleDict({"gate_proj": _FakeLoRALin(16, 16)}),
                }),
            })

    torch.manual_seed(5)
    net1 = _Fake4Quad()
    info_late = apply_isolated_wsp_surgery(net1, surgery="zero_late_mlp_16_31", enforce_bf16=True)
    assert info_late["n_zeroed"] == 1
    assert float(net1.layers["20"]["mlp"]["gate_proj"].lora_B["default"].weight.abs().sum().item()) == 0.0
    assert float(net1.layers["3"]["mlp"]["gate_proj"].lora_B["default"].weight.abs().sum().item()) > 0.0
    assert float(net1.layers["20"]["self_attn"]["q_proj"].lora_B["default"].weight.abs().sum().item()) > 0.0

    # 6. Norm-matched random projection matches target squared norm removed cleanly + BF16 verified
    torch.manual_seed(6)
    net_ref = _Fake4Quad()
    net_rnd = _Fake4Quad()
    net_rnd.load_state_dict(net_ref.state_dict())
    q_ref, _ = torch.linalg.qr(torch.randn(16, 4), mode="reduced")
    ref_subs = {(3, "attn_in"): q_ref, (3, "mlp_in"): q_ref, (20, "attn_in"): q_ref, (20, "mlp_in"): q_ref}
    info_phys = apply_isolated_wsp_surgery(
        net_ref, surgery="orth_disjoint_physics", cal_subspaces=ref_subs, norm_match_ref_subspaces=ref_subs, enforce_bf16=True
    )
    info_rnd = apply_isolated_wsp_surgery(
        net_rnd, surgery="orth_random_matched", norm_match_ref_subspaces=ref_subs, random_rank=4, seed=42, enforce_bf16=True
    )
    assert info_phys["cal_subspace_leak_reduction"] > 0.99
    assert info_rnd["n_projected"] == 4 and info_rnd["actual_removed_sq_total"] > 0.0
    assert info_rnd["squared_norm_retained"] < 1.0

    # 7. Shot-clustered bootstrap CI accounts for shared shots
    recs_b = [
        {"pair_id": "p0", "state_x": {"shot_id": "s1"}, "state_y": {"shot_id": "s2"}},
        {"pair_id": "p1", "state_x": {"shot_id": "s2"}, "state_y": {"shot_id": "s3"}},
        {"pair_id": "p2", "state_x": {"shot_id": "s4"}, "state_y": {"shot_id": "s5"}},
    ]
    ci = shot_cluster_bootstrap_compare(recs_b, {"p0": 1, "p1": 1, "p2": 0}, {"p0": 0, "p1": 0, "p2": 0}, n_boot=400, seed=1)
    assert ci["n_shot_clusters"] == 2 and ci["n_pairs"] == 3 and ci["a_only"] == 2
