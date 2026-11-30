"""Unit and contract tests for Stage-3 native raw-tensor plasma encoder (CPU, zero GPU required)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch
import torch.nn as nn

from hcpa.physics_laws import OBSERVABLE_NAMES, PlasmaState
from hcpa.plasma_encoder import (
    ContinuousPlasmaEncoder,
    PlasmaEncoderConfig,
    PlasmaPairBatch,
    adapt_prompt_for_raw_tensor,
    assert_tensor_prompt_leak_free,
    load_plasma_encoder,
    render_tensor_readout_all7_prompt,
    save_plasma_encoder,
    splice_plasma_embeddings,
)
from hcpa.wordings import EVAL_WORDING_FAMILIES, TRAIN_WORDING_FAMILIES, render_prompt


def _sample_pair_batch(bsz: int = 4) -> PlasmaPairBatch:
    rng = np.random.default_rng(20261125)
    x = rng.uniform(0.15, 0.85, size=(bsz, len(OBSERVABLE_NAMES))).astype(np.float32)
    y = rng.uniform(0.15, 0.85, size=(bsz, len(OBSERVABLE_NAMES))).astype(np.float32)
    return PlasmaPairBatch(state_x_norm=torch.from_numpy(x), state_y_norm=torch.from_numpy(y))


def test_plasma_pair_batch_validates_bounds_and_finiteness_loudly() -> None:
    good_x = PlasmaState(3.0, 2.0, 1.5, 1.0, 0.5, 1.5, 4.0)
    good_y = PlasmaState(6.0, 1.0, 2.0, 1.2, 0.45, 1.4, 5.0)
    batch = PlasmaPairBatch.from_physical([good_x.as_vector()], [good_y.as_vector()])
    assert batch.batch_size == 1
    assert torch.allclose(batch.state_x_norm[0], torch.tensor(good_x.as_normalized_vector(), dtype=torch.float32), atol=1e-6)
    assert torch.allclose(batch.state_y_norm[0], torch.tensor(good_y.as_normalized_vector(), dtype=torch.float32), atol=1e-6)

    bad_nan = good_x.as_vector()
    bad_nan[2] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        PlasmaPairBatch.from_physical([bad_nan], [good_y.as_vector()])

    bad_neg = good_x.as_vector()
    bad_neg[0] = -1.0
    with pytest.raises(ValueError, match="Non-positive"):
        PlasmaPairBatch.from_physical([bad_neg], [good_y.as_vector()])

    bad_oob = good_x.as_vector()
    bad_oob[1] = 999.0
    with pytest.raises(ValueError, match="outside physical bounds"):
        PlasmaPairBatch.from_physical([bad_oob], [good_y.as_vector()])


def test_continuous_plasma_encoder_output_shape_rms_and_order_sensitivity() -> None:
    cfg = PlasmaEncoderConfig(d_hidden=64, n_heads=4, n_transformer_layers=2, n_plasma_tokens=16, d_model=128, target_embed_rms=0.03)
    enc = ContinuousPlasmaEncoder(cfg)
    enc.eval()

    batch = _sample_pair_batch(bsz=4)
    out, aux = enc.forward_with_aux(batch)
    assert out.shape == (4, 16, 128)
    assert aux.shape == (4, 7)
    assert torch.isfinite(out).all() and torch.isfinite(aux).all()
    # Output RMS must match calibrated target_embed_rms * output_scale cleanly.
    expected_rms = 0.03 * float(enc.output_scale.item())
    got_rms = float(out.float().pow(2).mean(dim=-1).sqrt().mean().item())
    assert math.isclose(got_rms, expected_rms, rel_tol=1e-3), f"Expected RMS ~{expected_rms}, got {got_rms}"

    # Direct per-channel tokens must exhibit strong cross-batch input variance (anti-collapse guard!).
    std_over_rms = float(out.float().std(dim=0).mean().item()) / max(got_rms, 1e-9)
    assert std_over_rms > 0.15, f"Direct channel tokens collapsed: std/rms={std_over_rms}"

    # Swapping X and Y must materially change the encoded plasma tokens relative to RMS scale.
    swapped = PlasmaPairBatch(state_x_norm=batch.state_y_norm, state_y_norm=batch.state_x_norm)
    out_swapped = enc(swapped)
    diff = float((out - out_swapped).abs().max().item())
    assert diff / got_rms > 0.25, f"Swapping State X/Y barely changed tokens (rel_diff={diff / got_rms})"


def test_aux_log_ratio_supervision_converges_without_token_collapse_on_cpu() -> None:
    from hcpa.physics_laws import SHARED_LOG_SPAN

    torch.manual_seed(42)
    cfg = PlasmaEncoderConfig(d_hidden=64, n_heads=4, n_transformer_layers=1, n_plasma_tokens=16, d_model=64, target_embed_rms=0.02)
    enc = ContinuousPlasmaEncoder(cfg)
    opt = torch.optim.AdamW(enc.parameters(), lr=3e-3)
    batch = _sample_pair_batch(bsz=32)
    true_lr = (batch.state_y_norm - batch.state_x_norm) * float(SHARED_LOG_SPAN)

    for _ in range(50):
        opt.zero_grad()
        toks, pred_lr = enc.forward_with_aux(batch)
        loss = torch.nn.functional.smooth_l1_loss(pred_lr, true_lr, beta=0.05)
        loss.backward()
        opt.step()

    enc.eval()
    with torch.no_grad():
        toks, pred_lr = enc.forward_with_aux(batch)
        mae = float((pred_lr - true_lr).abs().mean().item())
        rms = float(toks.pow(2).mean(dim=-1).sqrt().mean().item())
        std_over_rms = float(toks.std(dim=0).mean().item()) / max(rms, 1e-9)
    assert mae < 0.08, f"Aux log-ratio head failed to converge quickly on CPU: mae={mae}"
    assert std_over_rms > 0.20, f"Tokens collapsed during aux training: std/rms={std_over_rms}"


def test_splice_plasma_embeddings_left_padding_and_gradient_flow_with_frozen_lm() -> None:
    d_model = 64
    k_tok = 4
    slot_id = 99
    pad_id = 0
    embed = nn.Embedding(128, d_model)
    for p in embed.parameters():
        p.requires_grad_(False)

    # Left-padded batch where slot span sits at DIFFERENT column indices per row!
    input_ids = torch.tensor(
        [
            [pad_id, pad_id, 5, slot_id, slot_id, slot_id, slot_id, 11, 12],
            [5, 6, 7, 8, slot_id, slot_id, slot_id, slot_id, 12],
        ],
        dtype=torch.long,
    )
    cfg = PlasmaEncoderConfig(d_hidden=32, n_heads=4, n_transformer_layers=1, n_plasma_tokens=k_tok, d_model=d_model)
    enc = ContinuousPlasmaEncoder(cfg)
    batch = _sample_pair_batch(bsz=2)
    plasma_toks = enc(batch)

    spliced = splice_plasma_embeddings(embed, input_ids, plasma_toks, slot_token_id=slot_id)
    assert spliced.shape == (2, 9, d_model)

    # Verify exact positions replaced and untouched text positions preserved bit-for-bit.
    raw = embed(input_ids)
    assert torch.equal(spliced[0, 3:7], plasma_toks[0])
    assert torch.equal(spliced[1, 4:8], plasma_toks[1])
    assert torch.equal(spliced[0, :3], raw[0, :3])
    assert torch.equal(spliced[0, 7:], raw[0, 7:])
    assert torch.equal(spliced[1, :4], raw[1, :4])
    assert torch.equal(spliced[1, 8:], raw[1, 8:])

    # Verify gradients flow cleanly into encoder while embedding table stays frozen.
    loss = spliced.pow(2).mean()
    loss.backward()
    grad_norms = [float(p.grad.norm().item()) for p in enc.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and max(grad_norms) > 0.0
    assert embed.weight.grad is None

    # Wrong slot count must fail loudly at the boundary.
    bad_ids = input_ids.clone()
    bad_ids[0, 3] = 7
    with pytest.raises(AssertionError, match="Expected exactly 4 plasma slot tokens"):
        splice_plasma_embeddings(embed, bad_ids, plasma_toks, slot_token_id=slot_id)


def test_tensor_prompts_have_zero_digits_or_visual_image_leakage() -> None:
    slot_tok = "<|fim_pad|>"
    p_readout = render_tensor_readout_all7_prompt(slot_tok, n_plasma_tokens=8)
    assert p_readout.endswith("\n" + slot_tok * 8)
    assert "image" not in p_readout.lower()
    assert "cyan" not in p_readout.lower()
    assert_tensor_prompt_leak_free(p_readout.rsplit("\n", 1)[0])

    for fam in list(TRAIN_WORDING_FAMILIES.keys()) + list(EVAL_WORDING_FAMILIES.keys()):
        if fam == "train_readout_all7":
            continue
        split = "train" if fam in TRAIN_WORDING_FAMILIES else "eval"
        law = "B_electron_pressure" if split == "train" else "D_spitzer_resistivity"
        vis_prompt = render_prompt(law, fam, split=split)
        t_prompt = adapt_prompt_for_raw_tensor(vis_prompt, slot_tok, n_plasma_tokens=8)
        assert t_prompt.endswith("\n" + slot_tok * 8)
        body = t_prompt.rsplit("\n", 1)[0]
        assert "image" not in body.lower(), f"Visual wording leaked into tensor prompt for {fam}"
        assert "visual" not in body.lower(), f"'visual' leaked into tensor prompt for {fam}"
        assert "cyan" not in body.lower(), f"Color legend leaked into tensor prompt for {fam}"
        assert_tensor_prompt_leak_free(body)


def test_plasma_encoder_checkpoint_roundtrip_and_sha256_guard(tmp_path: Path) -> None:
    cfg = PlasmaEncoderConfig(d_hidden=32, n_heads=4, n_transformer_layers=1, n_plasma_tokens=4, d_model=64)
    enc = ContinuousPlasmaEncoder(cfg)
    enc.eval()
    batch = _sample_pair_batch(bsz=2)
    ref = enc(batch)

    meta = save_plasma_encoder(enc, tmp_path)
    assert meta["n_params"] > 0
    loaded = load_plasma_encoder(tmp_path, device="cpu")
    got = loaded(batch)
    assert torch.equal(ref, got), "Reloaded plasma encoder diverged from saved weights"

    # Tampering with checkpoint must trip SHA-256 verification loudly.
    (tmp_path / "plasma_encoder.pt").write_bytes(b"corrupted")
    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        load_plasma_encoder(tmp_path, device="cpu")


def test_stage3_eval_pass1_ratio_accuracy_and_arch_b_frozen_lm_guard() -> None:
    from hcpa.eval_stage3 import _compute_pass1_ratio_accuracy
    from hcpa.train_stage3 import build_arg_parser

    # Exact ratio match -> logMAE == 0.0, dir_acc == 1.0
    x = [2.0, 1.0, 1.0, 1.0, 0.5, 1.5, 3.0]
    y = [4.0, 0.5, 1.5, 0.8, 0.5, 1.5, 4.5]
    rec = {"state_x_phys": x, "state_y_phys": y}
    parsed = {name: y[i] / x[i] for i, name in enumerate(OBSERVABLE_NAMES)}
    acc = _compute_pass1_ratio_accuracy([rec], [parsed])
    assert acc["mean_log_ratio_mae"] == 0.0
    assert acc["direction_acc"] == 1.0

    # Parser defaults verify both architectures exist cleanly
    parser = build_arg_parser()
    a_args = parser.parse_args(["--arch", "decoupled_twopass", "--data-dir", "/tmp", "--out-dir", "/tmp"])
    b_args = parser.parse_args(
        ["--arch", "direct_latent_frozen_lm", "--lora-rank", "0", "--data-dir", "/tmp", "--out-dir", "/tmp"]
    )
    assert a_args.arch == "decoupled_twopass"
    assert b_args.arch == "direct_latent_frozen_lm" and b_args.lora_rank == 0


def test_rrsi_pass2_critic_blocks_leakage_and_evolve_suite_is_non_plasma() -> None:
    from hcpa.rrsi_pass2 import (
        NON_PLASMA_EVOLVE_LAWS,
        Pass2Harness,
        build_candidate_harnesses,
        build_native_thinking_candidates,
        build_non_plasma_evolve_suite,
        build_self_consistency_candidates,
        critic_screen_harness,
        rrsi_select,
    )

    for cand in build_candidate_harnesses() + build_self_consistency_candidates() + build_native_thinking_candidates():
        ok, viol = critic_screen_harness(cand)
        assert ok, f"Candidate {cand.harness_id} tripped Critic unexpectedly: {viol}"

    # Any harness mentioning a plasma law or hardcoded formula MUST be blocked by the Critic.
    for bad_text in (
        "Remember trapped-electron collisionality scales as nu*.",
        "Use Spitzer resistivity T_e^(-3/2) carefully.",
        "Always check Greenwald density fraction n_e a^2 / I_p.",
        "By Poiseuille law, Q scales as r^4.",
    ):
        leaky = Pass2Harness("leaky", "prompt", 1, "bad", bad_text, "{ratio_text}", 512)
        ok, viol = critic_screen_harness(leaky)
        assert not ok and len(viol) >= 1, f"Critic failed to block leaky harness: {bad_text}"

    # Evolve suite must be 100% non-plasma & strictly opposing (balanced X/Y pairs).
    items = build_non_plasma_evolve_suite(pairs_per_law=4, seed=123)
    assert len(items) == len(NON_PLASMA_EVOLVE_LAWS) * 4 * 2
    for it in items:
        blob = (it["ratio_text"] + " " + it["question_stem"]).lower()
        for bad in ("tokamak", "plasma", "spitzer", "alfven", "greenwald", "collisionality", "diii-d", "mast"):
            assert bad not in blob, f"Plasma term {bad!r} leaked into RRSI non-plasma evolve suite!"

    # RRSI selection rule enforces cutoff guard, noise floor, cost rule, and pruning.
    acc_gain, _ = rrsi_select(0.60, 500.0, 0.72, 600.0, 0.01)
    assert acc_gain is True
    rej_cut, _ = rrsi_select(0.60, 500.0, 0.90, 500.0, 0.12)
    assert rej_cut is False
    rej_noise, _ = rrsi_select(0.60, 500.0, 0.61, 520.0, 0.0)
    assert rej_noise is False
    acc_prune, _ = rrsi_select(0.60, 800.0, 0.60, 450.0, 0.0)
    assert acc_prune is True


def test_vocab_anchored_projector_roundtrip_and_grad_flow(tmp_path: Path) -> None:
    cfg = PlasmaEncoderConfig(
        d_hidden=32,
        n_heads=4,
        n_transformer_layers=1,
        n_plasma_tokens=16,
        d_model=64,
        use_vocab_anchors=True,
        n_vocab_anchors=16,
    )
    enc = ContinuousPlasmaEncoder(cfg)

    class _DummyTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [abs(hash(s)) % 100]

    class _DummyModel:
        def __init__(self) -> None:
            self._emb = nn.Embedding(100, 64)
            nn.init.normal_(self._emb.weight, std=0.02)

        def get_input_embeddings(self) -> nn.Embedding:
            return self._emb

    n_loaded = enc.init_vocab_anchors_from_model(_DummyModel(), _DummyTok())
    assert n_loaded == 16
    assert float(enc.vocab_anchors.abs().sum().item()) > 0.0

    batch = _sample_pair_batch(bsz=4)
    toks, aux = enc.forward_with_aux(batch)
    assert toks.shape == (4, 16, 64) and aux.shape == (4, 7)
    assert torch.isfinite(toks).all()
    (toks.pow(2).mean() + aux.pow(2).mean()).backward()
    assert enc.anchor_head[1].weight.grad is not None and float(enc.anchor_head[1].weight.grad.abs().sum().item()) > 0.0
    assert enc.residual_gate.grad is not None and float(enc.residual_gate.grad.abs().sum().item()) > 0.0

    enc.eval()
    ref = enc(batch)
    save_plasma_encoder(enc, tmp_path)
    loaded = load_plasma_encoder(tmp_path, device="cpu")
    got = loaded(batch)
    assert torch.equal(ref, got), "Vocab-anchored encoder reload mismatch"


def test_digit_manifold_singlepass_prewarm_and_leak_free_prompt(tmp_path: Path) -> None:
    from hcpa.eval_stage3 import build_arg_parser as build_eval_parser
    from hcpa.plasma_encoder import build_manifold_singlepass_prompt
    from hcpa.wordings import parse_readout_all7_ratios

    torch.manual_seed(7)
    cfg = PlasmaEncoderConfig(
        d_hidden=64,
        n_heads=4,
        n_transformer_layers=1,
        n_plasma_tokens=16,
        d_model=64,
        use_digit_manifold=True,
        digit_temp=0.25,
    )
    enc = ContinuousPlasmaEncoder(cfg)

    class _DigitTok:
        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [int(s)]

    class _DigitModel:
        def __init__(self) -> None:
            self._emb = nn.Embedding(16, 64)
            nn.init.normal_(self._emb.weight, std=0.05)

        def get_input_embeddings(self) -> nn.Embedding:
            return self._emb

    assert enc.init_digit_manifold_from_model(_DigitModel(), _DigitTok()) == 10
    batch = _sample_pair_batch(bsz=16)
    opt = torch.optim.AdamW(enc.parameters(), lr=3e-3)
    for _ in range(80):
        opt.zero_grad()
        loss, mae, dacc = enc.compute_digit_manifold_prewarm_loss(batch)
        loss.backward()
        opt.step()

    enc.eval()
    with torch.no_grad():
        embeds, logits, aux_lr = enc.forward_digit_manifold(batch)
    assert embeds.shape == (16, 21, 64)
    assert logits.shape == (16, 7, 3, 10)
    assert aux_lr.shape == (16, 7)
    assert torch.isfinite(embeds).all()
    assert mae < 0.08, f"Expected aux MAE < 0.08 on CPU, got {mae}"
    assert dacc > 0.85, f"Expected digit manifold acc > 0.85 on CPU, got {dacc}"

    # Verify SensorHead ratio-table formatting parses cleanly for all 7 channels
    ratio_texts = enc.predict_ratio_table_texts(batch)
    assert len(ratio_texts) == 16
    for txt in ratio_texts:
        parsed = parse_readout_all7_ratios(txt, allow_partial=False)
        assert parsed is not None and len(parsed) == 7

    # Verify manifold single-pass prompt contains exact 21 slot tokens and zero leaked measurement digits
    slot_tok = "<|fim_pad|>"
    for fam in EVAL_WORDING_FAMILIES:
        vis_p = render_prompt("G_collisionality", fam, split="eval")
        mp = build_manifold_singlepass_prompt(vis_p, slot_tok)
        assert mp.count(slot_tok) == 21, f"Expected 21 inline manifold slots for {fam}, got {mp.count(slot_tok)}"
        assert "cyan" not in mp.lower() and "image" not in mp.lower()

    # Checkpoint roundtrip preserves digit_vocab_embeds + digit_head bit-exactly
    save_plasma_encoder(enc, tmp_path)
    reloaded = load_plasma_encoder(tmp_path, device="cpu")
    with torch.no_grad():
        emb2, _, _ = reloaded.forward_digit_manifold(batch)
    assert torch.equal(embeds, emb2), "Reloaded digit-manifold embeddings mismatched"

    # Eval CLI supports sensorhead_twopass, manifold_singlepass, and self-consistency flags
    ep = build_eval_parser()
    ea = ep.parse_args(
        [
            "--ckpt-dir", "/tmp", "--out-json", "/tmp/o.json", "--label", "t",
            "--arch", "manifold_singlepass", "--pass2-n-samples", "3", "--pass2-temperature", "0.35",
        ]
    )
    assert ea.arch == "manifold_singlepass" and ea.pass2_n_samples == 3 and math.isclose(ea.pass2_temperature, 0.35)




