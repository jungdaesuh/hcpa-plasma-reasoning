"""Regression tests verifying all clean-room adversarial audit fixes (A1-A3, A5-A11)."""
from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch
import torch.nn as nn

import hcpa.plasma_encoder as pe
import hcpa.quark_runtime as qr
from hcpa.eval_stage3 import (
    _apply_honest_cutoff_stats,
    _generate_with_majority_vote,
    run_length_sorted,
)
from hcpa.physics_laws import HELDOUT_LAWS, OBSERVABLE_NAMES
from hcpa.plasma_encoder import (
    ContinuousPlasmaEncoder,
    PlasmaEncoderConfig,
    PlasmaPairBatch,
    adapt_prompt_for_raw_tensor,
    build_manifold_singlepass_prompt,
    format_slot_prefix,
    generate_batch_with_plasma_budget_forced_think,
    render_tensor_readout_all7_prompt,
)
from hcpa.quark_runtime import (
    BUDGET_FORCE_CLOSE_SUFFIX,
    GenerationResult,
    clear_model_rope_deltas,
    generate_batch_budget_forced_think,
    normalize_thinking_decoded_text,
)
from hcpa.rrsi_pass2 import (
    NON_PLASMA_EVOLVE_LAWS,
    Pass2Harness,
    build_bfthink512_candidates,
    build_native_thinking_candidates,
    build_non_plasma_evolve_suite,
    critic_screen_harness,
    invert_ratio_text_xy,
    rrsi_select,
)
from hcpa.stage2_eval import (
    _record_exclusion_keys,
    build_pass2_decoupled_prompt,
    compute_promotion_gates,
    make_matched_within_law_shuffle,
)
from hcpa.stage2_report import _is_eval_json_file
from hcpa.stage3_controls import (
    _load_existing_controls_preserving_other_budgets,
    _load_resumable_controls,
    _write_controls_atomic,
    build_unpeeked_synth_confirm_split,
    format_control_budget_tag,
)
from hcpa.stage3_report import (
    clopper_pearson_ci95,
    evaluate_phase3b_equilibrium_blind_twin,
    evaluate_phase3b_textbook_on_rounded_strings,
    generate_stage3_report,
    hierarchical_arm_bootstrap_ci,
    recount_control_items_jsonl,
    recount_phase3b_items_jsonl,
    recount_stage3_items_jsonl,
)
from hcpa.stage3b_eval_real_dev import (
    build_paired_prediction_table,
    build_zero_efit_real_dev_suite,
    evaluate_equilibrium_blind_twin,
)
from hcpa.train_lora import discover_joint_lora_targets
from hcpa.train_stage3 import _prepare_text_target_pair, build_post_equals_ratio_digit_mask
from hcpa.wordings import (
    build_text_law_knowledge_suite_v2,
    parse_generic_answer,
    parse_readout_all7_ratios,
    parse_xy_answer,
)


def _make_dummy_eval_json(
    label: str,
    arch: str,
    seed: int,
    hcpa: float = 0.75,
    delta: float = 0.45,
    all_passed: bool = True,
    max_tok: int = 1280,
    n_samples: int = 1,
    temp: float = 0.0,
) -> dict:
    per_law = {law: {"hits": 9, "total": 12, "acc": hcpa} for law in HELDOUT_LAWS}
    return {
        "schema_version": "hcpa_stage3_eval_v2",
        "metadata": {
            "mode": "full",
            "label": label,
            "arch": arch,
            "seed": seed,
            "pass2_max_new_tokens": max_tok,
            "pass2_n_samples": n_samples,
            "pass2_temperature": temp,
            "pass2_enable_thinking": False,
            "pass2_budget_force_think": 0,
            "quark_snapshot": {"shards_verified": 4},
        },
        "synth_intact": {
            "hcpa": hcpa,
            "hcpa_hits": int(round(hcpa * 48)),
            "n_opposing_pairs": 48,
            "invariance_consistency": 0.90,
            "invariance_both_correct": 0.80,
            "cutoff_rate": 0.01,
            "per_law_hcpa": per_law,
            "pass1_ratio_accuracy": {"mean_log_ratio_mae": 0.02, "direction_acc": 0.98},
        },
        "real_dev_intact": {"hcpa": 0.85, "per_law_hcpa": per_law},
        "general_retention": {"acc": 1.0, "hits": 50, "n_items": 50},
        "text_law_knowledge": {"pair_acc": 0.9167, "pair_hits": 11, "n_pairs": 12},
        "deltas": {
            "synth_intact_minus_shuffled": delta,
            "synth_intact_minus_shuffled_ci95": [delta - 0.10, delta + 0.10],
            "real_dev_intact_minus_shuffled": 0.55,
            "real_dev_intact_minus_shuffled_ci95": [0.40, 0.70],
        },
        "promotion_gates": {
            "all_passed": all_passed,
            "n_gates_passed": 5 if all_passed else 4,
            "n_gates_total": 5,
            "gate1_shuffle_sensitivity": {"pass": True},
            "gate2_counterfactual_hcpa": {"pass": True},
            "gate3_general_retention": {"pass": all_passed},
            "gate4_invariance": {"pass": True},
            "gate5_real_dev_emergence": {"pass": True},
        },
    }


def test_a1_stage3_report_real_s1_keys_separates_4_archs_and_blocks_duplicate_seed(tmp_path: Path) -> None:
    # Real stage1_baselines.json key schema (`general_retention_reference`, `quark_text_law_knowledge_nothink`)
    s1 = {
        "frozen_quark_synth_intact": {
            "hcpa": 0.0625,
            "cutoff_rate": 0.6806,
            "invariance_consistency": 0.0833,
            "invariance_both_correct": 0.0,
        },
        "frozen_quark_synth_shuffled": {"hcpa": 0.0417},
        "frozen_quark_real_dev_intact": {"hcpa": 0.0926},
        "frozen_quark_real_dev_shuffled": {"hcpa": 0.0556},
        "general_retention_reference": {"acc": 1.0, "hits": 50, "n_items": 50},
        "quark_text_law_knowledge_nothink": {"pair_acc": 0.8333, "pair_hits": 10, "n_pairs": 12},
    }
    (tmp_path / "stage1_baselines.json").write_text(json.dumps(s1), encoding="utf-8")

    # Write 2 seeds of decoupled_twopass + 1 seed of sensorhead_twopass + 1 seed of manifold_singlepass
    (tmp_path / "eval_s3a_v4_s101.json").write_text(
        json.dumps(_make_dummy_eval_json("s3a_v4_s101", "decoupled_twopass", 101, hcpa=0.72, delta=0.44)),
        encoding="utf-8",
    )
    (tmp_path / "eval_s3a_v4_s202.json").write_text(
        json.dumps(_make_dummy_eval_json("s3a_v4_s202", "decoupled_twopass", 202, hcpa=0.76, delta=0.48)),
        encoding="utf-8",
    )
    (tmp_path / "eval_s3a_sensor_s101.json").write_text(
        json.dumps(_make_dummy_eval_json("s3a_sensor_s101", "sensorhead_twopass", 101, hcpa=0.68, delta=0.45)),
        encoding="utf-8",
    )
    (tmp_path / "eval_s3a_manifold_s101.json").write_text(
        json.dumps(_make_dummy_eval_json("s3a_manifold_s101", "manifold_singlepass", 101, hcpa=0.67, delta=0.43)),
        encoding="utf-8",
    )

    out_md = tmp_path / "STAGE3_RESULTS.md"
    summary = generate_stage3_report(tmp_path, out_md)
    md = out_md.read_text(encoding="utf-8")
    assert summary["verdict"] == "STAGE-3A RAW-TENSOR EMERGENCE CONFIRMED"
    assert "stage1_baselines" in md
    assert "`sensorhead_twopass`" in md and "`manifold_singlepass`" in md
    # Sensorhead must NOT be pooled into decoupled_twopass (decoupled_twopass has exactly 2 seeds, not 3!)
    arm_map = {(a["arch"], a["arm"]): a for a in summary["arm_summaries"]}
    assert arm_map[("decoupled_twopass", "s3a_v4")]["n_unique_seeds"] == 2
    assert arm_map[("sensorhead_twopass", "s3a_sensor")]["n_unique_seeds"] == 1
    assert arm_map[("sensorhead_twopass", "s3a_sensor")]["promoted"] is False

    # Adding a duplicate seed=101 under the SAME arm/config MUST raise ValueError!
    (tmp_path / "eval_s3a_v4_s101_dup.json").write_text(
        json.dumps(_make_dummy_eval_json("s3a_v4_s101", "decoupled_twopass", 101, hcpa=0.73, delta=0.45)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate seed=101"):
        generate_stage3_report(tmp_path, out_md)

    # Stage-2 report discovery must exclude Stage-3A & RRSI JSONs.
    assert _is_eval_json_file(tmp_path / "eval_s3a_v4_s101.json") is False
    assert _is_eval_json_file(tmp_path / "rrsi_pass2_v3_results.json") is False
    assert _is_eval_json_file(tmp_path / "eval_w4_twopass_a7_s101.json") is True


def test_a2_majority_vote_honest_per_sample_cutoff_map_anchor_and_guard() -> None:
    # K>1 with T<=0 MUST raise loudly (never silently run K=1 while logging K=3).
    with pytest.raises(ValueError, match="requires temperature > 0.0"):
        _generate_with_majority_vote(lambda **kw: [], n_items=2, n_samples=3, temperature=0.0, top_p=0.9)

    # 3 items x 3 samples = 9 draws; 3 draws cut off (1 per item -> all_cut=0%, any_cut=100%, per_sample=33.3%!).
    calls: list[tuple[float, int | None]] = []
    sample_outputs = [
        # Sample 0 (greedy MAP anchor): item0=X(ok), item1=Y(ok), item2=cut(None)
        [
            GenerationResult("MAP X\nANSWER: X", 50, False),
            GenerationResult("MAP Y\nANSWER: Y", 60, False),
            GenerationResult("cut draw 0", 1280, True),
        ],
        # Sample 1: item0=Y(ok), item1=cut(None), item2=X(ok)
        [
            GenerationResult("S1 Y\nANSWER: Y", 70, False),
            GenerationResult("cut draw 1", 1280, True),
            GenerationResult("S1 X\nANSWER: X", 80, False),
        ],
        # Sample 2: item0=cut(None), item1=Y(ok), item2=X(ok)
        [
            GenerationResult("cut draw 2", 1280, True),
            GenerationResult("S2 Y\nANSWER: Y", 90, False),
            GenerationResult("S2 X\nANSWER: X", 100, False),
        ],
    ]

    def _fake_gen(temperature: float, top_p: float, seed: int | None) -> list[GenerationResult]:
        idx = len(calls)
        calls.append((temperature, seed))
        return sample_outputs[idx]

    mv = _generate_with_majority_vote(_fake_gen, n_items=3, n_samples=3, temperature=0.35, top_p=0.9)
    # Sample 0 MUST be greedy MAP anchor (T=0.0, seed=None)
    assert calls[0] == (0.0, None)
    assert calls[1][0] == 0.35 and calls[1][1] is not None
    # Item 0 tied 1-1 -> breaks to MAP anchor X! Item 1 = Y (2-0), Item 2 = X (2-0) with winning_text from S1!
    assert mv.preds == ["X", "Y", "X"]
    assert "S1 X" in mv.winning_texts[2]
    assert mv.all_cutoff_rate == 0.0
    assert mv.any_cutoff_rate == 1.0
    assert math.isclose(mv.per_sample_cutoff_rate, 3.0 / 9.0, rel_tol=1e-6)
    stats: dict = {}
    _apply_honest_cutoff_stats(stats, mv)
    assert stats["cutoff_rate"] == 0.3333
    assert stats["cutoff_count"] == 3 and stats["cutoff_denom"] == 9


def test_a3_unclosed_think_rejection_and_prefix_restoration() -> None:
    raw_unclosed = "Let me check... draft ANSWER: X wait maybe Y"
    normalized = normalize_thinking_decoded_text(raw_unclosed, enable_thinking=True)
    assert normalized.startswith("<think>\n")
    assert parse_xy_answer(normalized) is None
    # Even without `<think>` prefix, `require_closed_think=True` MUST reject missing `</think>`!
    assert parse_xy_answer(raw_unclosed, require_closed_think=True) is None
    assert parse_generic_answer("draft ANSWER: 42", require_closed_think=True) is None
    assert parse_readout_all7_ratios("n_e(Y)/n_e(X) = 1.50x", allow_partial=True, require_closed_think=True) is None

    closed = normalize_thinking_decoded_text("draft ANSWER: Y</think>\nANSWER: X", enable_thinking=True)
    assert parse_xy_answer(closed, require_closed_think=True) == "X"


def test_a5_joint_gaussian_digit_manifold_smooth_and_honest_text_decode() -> None:
    cfg = PlasmaEncoderConfig(
        d_hidden=32,
        n_heads=4,
        n_transformer_layers=1,
        n_plasma_tokens=16,
        d_model=64,
        use_digit_manifold=True,
        digit_manifold_mode="joint_gaussian",
        digit_temp=0.25,
    )
    enc = ContinuousPlasmaEncoder(cfg)
    enc.digit_vocab_embeds.copy_(torch.randn(10, 64))
    batch = PlasmaPairBatch(
        state_x_norm=torch.full((2, 7), 0.4, dtype=torch.float32),
        state_y_norm=torch.full((2, 7), 0.6, dtype=torch.float32),
    )
    embeds, logits, aux_lr = enc.forward_digit_manifold(batch)
    assert embeds.shape == (2, 21, 64)
    assert logits.shape == (2, 7, 3, 10)
    assert torch.isfinite(embeds).all() and torch.isfinite(logits).all()
    dm_texts = enc.predict_digit_manifold_ratio_texts(batch)
    assert len(dm_texts) == 2
    for t in dm_texts:
        parsed = parse_readout_all7_ratios(t, allow_partial=False)
        assert parsed is not None and len(parsed) == 7

    # Spatial cue in manifold single-pass prompt must refer to "above" (not "below")
    mp = build_manifold_singlepass_prompt(
        "Inspect the two continuous plasma snapshots shown vertically (X on top, Y on bottom). "
        "Which has higher Spitzer resistivity? ANSWER: X or ANSWER: Y.",
        "<|fim_pad|>",
    )
    assert "encoded above" in mp and "encoded below" not in mp


def test_a6_unpeeked_confirm_split_disjoint_and_valid(tmp_path: Path) -> None:
    p = build_unpeeked_synth_confirm_split(tmp_path / "confirm", seed=20261199)
    recs = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(recs) == 4 * (12 * 2 + 6 * 2)  # 144 items
    assert {r["law_id"] for r in recs} == set(HELDOUT_LAWS)
    assert all(r["member_id"].startswith("cf_") for r in recs)
    perm, meta = make_matched_within_law_shuffle(recs, random.Random(20261199))
    assert len(perm) == len(recs) and meta["strict_shot_disjoint"] is True


def test_a7_clear_model_rope_deltas_clears_nested_caches() -> None:
    class _Inner:
        def __init__(self) -> None:
            self.rope_deltas = torch.ones((2, 1))

    class _Base:
        def __init__(self) -> None:
            self.model = _Inner()

    class _PeftWrap:
        def __init__(self) -> None:
            self._b = _Base()

        def get_base_model(self) -> _Base:
            return self._b

    m = _PeftWrap()
    assert m.get_base_model().model.rope_deltas is not None
    clear_model_rope_deltas(m)
    assert m.get_base_model().model.rope_deltas is None


def test_a8_interleaved_slots_gdn_gates_and_post_equals_digit_mask() -> None:
    # 1. Interleaved layout places (X_c, Y_c) adjacent in output tokens
    cfg = PlasmaEncoderConfig(
        d_hidden=32, n_heads=4, n_transformer_layers=1, n_plasma_tokens=16, d_model=64, slot_layout="interleaved"
    )
    enc = ContinuousPlasmaEncoder(cfg)
    enc.eval()
    batch = PlasmaPairBatch(
        state_x_norm=torch.full((2, 7), 0.3, dtype=torch.float32),
        state_y_norm=torch.full((2, 7), 0.7, dtype=torch.float32),
    )
    toks, aux = enc.forward_with_aux(batch)
    assert toks.shape == (2, 16, 64) and aux.shape == (2, 7)

    # 2. GatedDeltaNet gate discovery
    class _FakeGDN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj_qkv = nn.Linear(4, 4)
            self.in_proj_z = nn.Linear(4, 4)
            self.in_proj_a = nn.Linear(4, 4)
            self.in_proj_b = nn.Linear(4, 4)
            self.out_proj = nn.Linear(4, 4)

    class _FakeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_attn = _FakeGDN()

    class _FakeLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_FakeLayer()])

    class _FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _FakeLM()

    t_no_gdn, _ = discover_joint_lora_targets(
        _FakeModel(), early_attn_layer_ids={0}, target_vision_proj=False, target_mlp=False, include_gdn_gates=False
    )
    t_with_gdn, _ = discover_joint_lora_targets(
        _FakeModel(), early_attn_layer_ids={0}, target_vision_proj=False, target_mlp=False, include_gdn_gates=True
    )
    assert len(t_no_gdn) == 2
    assert len(t_with_gdn) == 5

    # 3. Post-equals digit mask MUST exclude '0' in R_0, '9'/'5' in q_95, and '.'
    tok_table = {
        0: "R", 1: "_", 2: "0", 3: "(Y)/R_0(X)", 4: " =", 5: " 1", 6: ".", 7: "2", 8: "5", 9: "x\n",
        10: "q", 11: "_", 12: "9", 13: "5", 14: "(Y)/q_95(X)", 15: " =", 16: " 0", 17: ".", 18: "8", 19: "4", 20: "x",
    }
    labels = torch.tensor([[-100, -100, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]])
    mask = build_post_equals_ratio_digit_mask(labels, tok_table)[0].tolist()
    # Indices with True must be ONLY tokens 5(' 1'), 7('2'), 8('5'), 16(' 0'), 18('8'), 19('4') -> positions 7, 9, 10, 18, 20, 21!
    true_positions = [i for i, flag in enumerate(mask) if flag]
    assert true_positions == [7, 9, 10, 18, 20, 21], f"Unexpected masked positions: {true_positions}"


def test_a9_fc_diagnostic_is_none_when_unmeasured_and_a10_length_sort_roundtrips() -> None:
    # A9: fc_diagnostic_ge_5pp must be None (not True!) when fc_results=None
    dummy_split = {
        "hcpa": 0.70,
        "cutoff_rate": 0.02,
        "completion_rate": 0.98,
        "invariance_consistency": 0.90,
        "invariance_both_correct": 0.80,
        "per_law_hcpa": {law: {"acc": 0.70} for law in HELDOUT_LAWS},
    }
    dummy_shuf = {
        "hcpa": 0.25,
        "per_law_hcpa": {law: {"acc": 0.25} for law in HELDOUT_LAWS},
    }
    gates = compute_promotion_gates(
        synth_intact=dummy_split,
        synth_shuffled=dummy_shuf,
        synth_delta_ci={"ci95_low": 0.30, "ci95_high": 0.60},
        real_dev_intact=dummy_split,
        real_dev_shuffled=dummy_shuf,
        real_dev_delta_ci={"ci95_low": 0.30, "ci95_high": 0.60},
        general_retention={"acc": 1.0, "hits": 50, "n_items": 50},
        text_law_knowledge={"pair_acc": 0.9167},
    )
    assert gates["gate1_shuffle_sensitivity"]["fc_diagnostic_ge_5pp"] is None
    assert gates["gate5_real_dev_emergence"]["fc_diagnostic_ge_5pp"] is None

    # A10: run_length_sorted preserves exact output order
    prompts = ["G_long_prompt_123456", "D_short", "F_medium_12", "D_shorter"]
    keys = [("G",), ("D",), ("F",), ("D",)]
    out = run_length_sorted(prompts, keys, lambda sp: [GenerationResult(p, len(p), False) for p in sp])
    assert [r.text for r in out] == prompts


def test_a11_hardened_critic_12_non_plasma_laws_and_xy_inversion() -> None:
    assert len(NON_PLASMA_EVOLVE_LAWS) == 12
    for cand in build_native_thinking_candidates():
        ok, viol = critic_screen_harness(cand)
        assert ok, f"Clean candidate {cand.harness_id} tripped Critic: {viol}"

    for subtle_leak in (
        "Remember electrical resistivity scales inversely with temperature.",
        "Check the density limit using minor radius squared.",
        "Apply the aspect ratio exponent ^-3/2 carefully.",
        "Toroidal magnetic field enters as B^1.",
    ):
        bad = Pass2Harness("bad", "prompt", 1, "leak", subtle_leak, "{ratio_text}", 512)
        ok, _ = critic_screen_harness(bad)
        assert not ok, f"Hardened Critic missed subtle leak: {subtle_leak}"

    items = build_non_plasma_evolve_suite(pairs_per_law=2, seed=77)
    assert len(items) == 12 * 2 * 2
    inv = invert_ratio_text_xy("n_e(Y)/n_e(X) = 2.00x\nT_e(Y)/T_e(X) = 0.50x")
    assert "n_e(Y)/n_e(X) = 0.50x" in inv and "T_e(Y)/T_e(X) = 2.00x" in inv

    # Paired bootstrap check inside rrsi_select rejects noisy gains and accepts consistent gains
    inc_hits = {f"p{i}": 0 for i in range(40)}
    cand_hits = {f"p{i}": (1 if i < 20 else 0) for i in range(40)}
    ok_boot, _ = rrsi_select(0.0, 500.0, 0.50, 600.0, 0.0, incumbent_pair_hits=inc_hits, candidate_pair_hits=cand_hits)
    assert ok_boot is True


def test_budget_forced_think_microbatch_cap_prevents_prefill_oom(monkeypatch: pytest.MonkeyPatch) -> None:
    """Long-think Stage-1/Stage-2 micro-batches must stay <=24 / <=12 even if caller passes batch_size=72."""
    stage1_bs_seen: list[int] = []
    stage2_bs_seen: list[int] = []

    def _fake_generate_batch(model, processor, prompts, **kwargs):
        stage1_bs_seen.append(int(kwargs["batch_size"]))
        # Simulate 30 unclosed items hitting the 1536 think cap + 2 naturally closed items.
        out = []
        for i, _p in enumerate(prompts):
            if i < 30:
                out.append(GenerationResult("<think>\nstill thinking...", 1536, True, None))
            else:
                out.append(GenerationResult("<think>\ndone</think>\nANSWER: X", 40, False, 2))
        return out

    class _FakeTok:
        padding_side = "left"
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
            stage2_bs_seen.append(len(texts))
            return {"input_ids": torch.ones((len(texts), 5), dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            return "ANSWER: Y"

    class _FakeProc:
        tokenizer = _FakeTok()

        def apply_chat_template(self, conv, **kwargs):
            return "<|user|>p<|assistant|><think>\n"

    class _FakeModel:
        def generate(self, input_ids, **kwargs):
            bsz = int(input_ids.shape[0])
            gen = torch.tensor([[7, 2]] * bsz, dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, gen], dim=1)

    monkeypatch.setattr(qr, "generate_batch", _fake_generate_batch)
    # Keep fake tensors on CPU in unit tests even on GPU hosts.
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **kw: self)

    res = generate_batch_budget_forced_think(
        _FakeModel(),
        _FakeProc(),
        prompts=[f"prompt {i}" for i in range(32)],
        think_max_new_tokens=1536,
        final_max_new_tokens=256,
        batch_size=72,
    )
    assert stage1_bs_seen == [24]
    assert stage2_bs_seen == [12, 12, 6]
    assert len(res) == 32
    assert all(r.budget_forced for r in res[:30])
    assert all(not r.budget_forced for r in res[30:])
    assert all(BUDGET_FORCE_CLOSE_SUFFIX in r.text and parse_xy_answer(r.text, require_closed_think=True) == "Y" for r in res[:30])
    assert all(r.new_tokens == 1537 and not r.hit_max_tokens for r in res[:30])


def test_channel_tagged_slots_shuffled_readout_and_symmetrized_eval() -> None:
    # 1. Channel-tagged block places exact 16 slots next to all 7 channel keys with zero leaked values
    block = format_slot_prefix("<|fim_pad|>", 16, slot_style="channel_tagged")
    assert block.count("<|fim_pad|>") == 16
    for sym in ("n_e", "T_e", "B_T", "I_p", "a", "R_0", "q_95"):
        assert f"{sym}: X=<|fim_pad|> Y=<|fim_pad|>" in block
    assert "global: <|fim_pad|><|fim_pad|>" in block

    p_eval = render_tensor_readout_all7_prompt("<|fim_pad|>", 16, slot_style="channel_tagged")
    assert p_eval.count("<|fim_pad|>") == 16
    assert "in this exact order: n_e, T_e, B_T, I_p, a, R_0, q_95." in p_eval

    p_dir = adapt_prompt_for_raw_tensor(
        "Compare upper plasma (X) and lower plasma (Y). Which has larger electron pressure?",
        "<|fim_pad|>",
        16,
        slot_style="channel_tagged",
    )
    assert p_dir.count("<|fim_pad|>") == 16 and "q_95: X=<|fim_pad|> Y=<|fim_pad|>" in p_dir

    # 2. Shuffled readout lines permute BOTH prompt order instruction and target worked_trace lines identically
    rec = {
        "member_id": "m1",
        "pair_kind": "train_readout_all7_synth",
        "answer": "READOUT",
        "prompt": "Read all seven...",
        "worked_trace": (
            "n_e(Y)/n_e(X) = 1.20x\nT_e(Y)/T_e(X) = 0.80x\nB_T(Y)/B_T(X) = 1.50x\n"
            "I_p(Y)/I_p(X) = 0.90x\na(Y)/a(X) = 1.10x\nR_0(Y)/R_0(X) = 1.05x\nq_95(Y)/q_95(X) = 2.00x"
        ),
    }
    rng = random.Random(42)
    ptxt, ttxt = _prepare_text_target_pair(
        rec,
        is_replay=False,
        slot_token="<|fim_pad|>",
        n_plasma_tokens=16,
        slot_style="channel_tagged",
        shuffle_readout_lines=True,
        rng=rng,
    )
    assert ptxt.count("<|fim_pad|>") == 16
    target_syms = [ln.split("(Y)")[0] for ln in ttxt.splitlines()]
    assert f"in this exact order: {', '.join(target_syms)}." in ptxt
    assert set(target_syms) == {"n_e", "T_e", "B_T", "I_p", "a", "R_0", "q_95"}

    # 3. Symmetrized X<->Y majority vote flips inverted verdicts back cleanly
    mv = _generate_with_majority_vote(
        gen_fn=lambda **kw: [GenerationResult("orig\nANSWER: Y", 20, False), GenerationResult("orig\nANSWER: X", 20, False)],
        inv_gen_fn=lambda **kw: [GenerationResult("inv\nANSWER: X", 20, False), GenerationResult("inv\nANSWER: Y", 20, False)],
        n_items=2,
        n_samples=2,
        temperature=0.0,
        top_p=1.0,
        symmetrize_xy=True,
    )
    assert mv.preds == ["Y", "X"]
    assert mv.sample_votes == [["Y", "Y"], ["X", "X"]]
    assert mv.per_sample_cutoff_rate == 0.0


def test_budget_forced_think_continues_late_closed_truncation_without_duplicate_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Items that close </think> late and hit cap mid-answer must continue without duplicating </think>."""
    rendered_seen: list[str] = []

    def _fake_generate_batch(model, processor, prompts, **kwargs):
        return [
            GenerationResult("<think>\nstill thinking", 1536, True, None),
            GenerationResult("<think>\nreasoning done</think>\nTherefore State ", 1536, True, None),
            GenerationResult("<think>\nfast</think>\nANSWER: X", 40, False, 2),
        ]

    class _FakeTok:
        padding_side = "left"
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
            rendered_seen.extend(texts)
            return {"input_ids": torch.ones((len(texts), 5), dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            return "Y.\nANSWER: Y"

    class _FakeProc:
        tokenizer = _FakeTok()

        def apply_chat_template(self, conv, **kwargs):
            return "<|user|>p<|assistant|><think>\n"

    class _FakeModel:
        def generate(self, input_ids, **kwargs):
            bsz = int(input_ids.shape[0])
            gen = torch.tensor([[7, 2]] * bsz, dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, gen], dim=1)

    monkeypatch.setattr(qr, "generate_batch", _fake_generate_batch)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **kw: self)

    res = generate_batch_budget_forced_think(
        _FakeModel(),
        _FakeProc(),
        prompts=["p0", "p1", "p2"],
        think_max_new_tokens=1536,
        final_max_new_tokens=512,
        batch_size=48,
    )
    assert len(rendered_seen) == 2
    assert rendered_seen[0].count("</think>") == 1
    assert rendered_seen[1].count("</think>") == 1
    assert res[0].text.count("</think>") == 1 and res[0].budget_forced is True
    assert res[1].text.count("</think>") == 1 and res[1].budget_forced is True
    assert res[2].budget_forced is False
    assert parse_xy_answer(res[1].text, require_closed_think=True) == "Y"


def test_v4_bfthink512_candidates_pass_critic_and_controls_resume_atomically(tmp_path: Path) -> None:
    cands = build_bfthink512_candidates()
    assert len(cands) == 4
    bf_cands = [c for c in cands if c.budget_force_think_tokens > 0]
    assert len(bf_cands) == 2
    assert all(c.final_max_new_tokens == 512 for c in bf_cands)
    for c in cands:
        ok, viol = critic_screen_harness(c)
        assert ok, f"v4 candidate {c.harness_id} tripped Critic: {viol}"

    out_json = tmp_path / "stage3_matched_controls.json"
    _write_controls_atomic(
        out_json,
        {
            "quark_revision": qr.QUARK_REVISION,
            "controls": {
                "exact_ratio_text_oracle_1280": {"budget": "1280t K=1", "synth_intact": {"hcpa": 0.6458}},
                "wrong_budget": {"budget": "768t K=1"},
            },
        },
    )
    loaded = _load_resumable_controls(out_json, max_new_tokens=1280)
    assert list(loaded.keys()) == ["exact_ratio_text_oracle_1280"]
    assert _load_resumable_controls(out_json, max_new_tokens=512) == {}


def test_phase3b_paired_prediction_table_tracks_exact_agreement_and_disagreements() -> None:
    """Paired table must distinguish equal aggregate accuracy (1/2 vs 1/2) from pair-level agreement."""
    records = [
        {"member_id": "p0_a", "pair_id": "p0", "law_id": "D_spitzer_resistivity", "machine": "DIII-D", "wording_family": "f0", "answer": "X"},
        {"member_id": "p0_b", "pair_id": "p0", "law_id": "D_spitzer_resistivity", "machine": "DIII-D", "wording_family": "f0", "answer": "Y"},
        {"member_id": "p1_a", "pair_id": "p1", "law_id": "G_collisionality", "machine": "MAST", "wording_family": "f1", "answer": "Y"},
        {"member_id": "p1_b", "pair_id": "p1", "law_id": "G_collisionality", "machine": "MAST", "wording_family": "f1", "answer": "X"},
    ]
    # Zero-EFIT gets p0 right and p1 wrong; EFIT oracle gets p0 wrong and p1 right -> tied 1/2 vs 1/2, 0% pair agreement!
    ze_items = [
        {"pred": "X", "cutoff": False, "new_tokens": 20, "text": "ANSWER: X"},
        {"pred": "Y", "cutoff": False, "new_tokens": 20, "text": "ANSWER: Y"},
        {"pred": "X", "cutoff": False, "new_tokens": 20, "text": "ANSWER: X"},
        {"pred": "X", "cutoff": False, "new_tokens": 20, "text": "ANSWER: X"},
    ]
    ef_items = [
        {"pred": "Y", "cutoff": False, "new_tokens": 25, "text": "ANSWER: Y"},
        {"pred": "Y", "cutoff": False, "new_tokens": 25, "text": "ANSWER: Y"},
        {"pred": "Y", "cutoff": False, "new_tokens": 25, "text": "ANSWER: Y"},
        {"pred": "X", "cutoff": False, "new_tokens": 25, "text": "ANSWER: X"},
    ]
    rows, agreement = build_paired_prediction_table(records, ze_items, ef_items)
    assert len(rows) == 4
    assert agreement == {
        "n_pairs": 2,
        "both_correct": 0,
        "zero_efit_only": 1,
        "efit_oracle_only": 1,
        "both_wrong": 0,
        "n_pairs_differ": 2,
        "exact_pair_agreement_rate": 0.0,
        "item_outcome_agreement_rate": 0.5,
    }
    assert rows[0]["zero_efit_correct"] is True and rows[0]["efit_oracle_correct"] is False
    assert rows[2]["zero_efit_correct"] is False and rows[2]["efit_oracle_correct"] is True


def test_stage3_report_recounts_items_jsonl_and_flags_tampered_summary(tmp_path: Path) -> None:
    """Recount helper must verify exact match from .items.jsonl and detect tampered summary counts."""
    eval_path = tmp_path / "eval_s3a_demo_s101.json"
    items_path = tmp_path / "eval_s3a_demo_s101.items.jsonl"
    items = [
        {"suite": "synth", "condition": "intact", "pair_id": "s0", "pair_kind": "opposing_pair", "law_id": "D_spitzer_resistivity", "answer": "X", "gen_pred": "X", "gen_cutoff": False, "gen_new_tokens": 10},
        {"suite": "synth", "condition": "intact", "pair_id": "s0", "pair_kind": "opposing_pair", "law_id": "D_spitzer_resistivity", "answer": "Y", "gen_pred": "Y", "gen_cutoff": False, "gen_new_tokens": 10},
        {"suite": "real_dev", "condition": "intact", "pair_id": "r0", "pair_kind": "real_opposing_pair", "law_id": "E_alfven_speed", "answer": "Y", "gen_pred": "Y", "gen_cutoff": False, "gen_new_tokens": 12},
        {"suite": "real_dev", "condition": "intact", "pair_id": "r0", "pair_kind": "real_opposing_pair", "law_id": "E_alfven_speed", "answer": "X", "gen_pred": "X", "gen_cutoff": False, "gen_new_tokens": 12},
    ]
    items_path.write_text("\n".join(json.dumps(r) for r in items) + "\n", encoding="utf-8")
    summary = {
        "synth_intact": {
            "hcpa": 1.0,
            "hcpa_hits": 1,
            "n_opposing_pairs": 1,
            "invariance_consistency": None,
            "per_law_hcpa": {"D_spitzer_resistivity": {"hits": 1, "total": 1, "acc": 1.0}},
        },
        "real_dev_intact": {
            "hcpa": 1.0,
            "hcpa_hits": 1,
            "n_opposing_pairs": 1,
            "per_law_hcpa": {"E_alfven_speed": {"hits": 1, "total": 1, "acc": 1.0}},
        },
    }
    eval_path.write_text(json.dumps(summary), encoding="utf-8")

    ok_res = recount_stage3_items_jsonl(eval_path, summary)
    assert ok_res["status"] == "EXACT"
    assert ok_res["n_rows"] == 4
    assert ok_res["mismatches"] == []

    # Tampering summary hits must fail recount loudly.
    tampered = json.loads(json.dumps(summary))
    tampered["synth_intact"]["hcpa_hits"] = 0
    bad_res = recount_stage3_items_jsonl(eval_path, tampered)
    assert bad_res["status"] == "MISMATCH"
    assert any("synth:intact hcpa_hits=1/1 vs summary=0/1" in m for m in bad_res["mismatches"])

    # Textbook-formula check on rounded ratio strings returns exact pair counts
    p3b_suite = tmp_path / "phase3b.jsonl"
    p3b_suite.write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                {
                    "pair_id": "p0",
                    "pair_kind": "phase3b_zero_efit_p3b_d3d_opposing",
                    "law_id": "D_spitzer_resistivity",
                    "answer": "X",
                    "zero_efit_ratio_text": "n_e(Y)/n_e(X) = 1.00x\nT_e(Y)/T_e(X) = 2.00x\nB_T(Y)/B_T(X) = 1.00x\nI_p(Y)/I_p(X) = 1.00x\na(Y)/a(X) = 1.00x\nR_0(Y)/R_0(X) = 1.00x\nq_95(Y)/q_95(X) = 1.00x",
                    "efit_oracle_ratio_text": "n_e(Y)/n_e(X) = 1.00x\nT_e(Y)/T_e(X) = 2.00x\nB_T(Y)/B_T(X) = 1.00x\nI_p(Y)/I_p(X) = 1.00x\na(Y)/a(X) = 1.00x\nR_0(Y)/R_0(X) = 1.00x\nq_95(Y)/q_95(X) = 1.00x",
                },
                {
                    "pair_id": "p0",
                    "pair_kind": "phase3b_zero_efit_p3b_d3d_opposing",
                    "law_id": "D_spitzer_resistivity",
                    "answer": "Y",
                    "zero_efit_ratio_text": "n_e(Y)/n_e(X) = 1.00x\nT_e(Y)/T_e(X) = 0.50x\nB_T(Y)/B_T(X) = 1.00x\nI_p(Y)/I_p(X) = 1.00x\na(Y)/a(X) = 1.00x\nR_0(Y)/R_0(X) = 1.00x\nq_95(Y)/q_95(X) = 1.00x",
                    "efit_oracle_ratio_text": "n_e(Y)/n_e(X) = 1.00x\nT_e(Y)/T_e(X) = 0.50x\nB_T(Y)/B_T(X) = 1.00x\nI_p(Y)/I_p(X) = 1.00x\na(Y)/a(X) = 1.00x\nR_0(Y)/R_0(X) = 1.00x\nq_95(Y)/q_95(X) = 1.00x",
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    tb = evaluate_phase3b_textbook_on_rounded_strings(p3b_suite)
    assert tb is not None
    assert tb["zero_efit_ratio_text"]["hcpa_hits"] == 1
    assert tb["efit_oracle_ratio_text"]["hcpa_hits"] == 1


def test_majority_vote_archives_all_k_raw_sample_texts_and_raw_recount_verifies_them(tmp_path: Path) -> None:
    """All K raw sample texts (winning + non-winning) must be archived and re-parseable on recount."""
    draws_orig = [
        [GenerationResult("<think>d0</think>\nANSWER: X", 10, False)],
        [GenerationResult("<think>d2</think>\nANSWER: Y", 10, False)],
    ]
    draws_inv = [
        [GenerationResult("<think>d1_inv</think>\nANSWER: Y", 10, False)],  # inverted Y -> X
    ]
    orig_calls = 0
    inv_calls = 0

    def _orig(**_kw):
        nonlocal orig_calls
        out = draws_orig[orig_calls]
        orig_calls += 1
        return out

    def _inv(**_kw):
        nonlocal inv_calls
        out = draws_inv[inv_calls]
        inv_calls += 1
        return out

    mv = _generate_with_majority_vote(
        gen_fn=_orig,
        inv_gen_fn=_inv,
        n_items=1,
        n_samples=3,
        temperature=0.35,
        top_p=0.9,
        require_closed_think=True,
        symmetrize_xy=True,
    )
    assert mv.preds == ["X"]
    assert mv.sample_votes == [["X", "X", "Y"]]
    assert len(mv.sample_texts[0]) == 3
    assert "d0" in mv.sample_texts[0][0]
    assert "d1_inv" in mv.sample_texts[0][1]
    assert "d2" in mv.sample_texts[0][2]

    # Verify recount_stage3_items_jsonl re-parses all K raw texts cleanly and catches tampered raw text.
    eval_path = tmp_path / "eval_blind_demo.json"
    items_path = tmp_path / "eval_blind_demo.items.jsonl"
    rows = [
        {
            "suite": "synth_confirm",
            "condition": "intact",
            "member_id": "m0",
            "pair_id": "p0",
            "pair_kind": "opposing_pair",
            "law_id": "D_spitzer_resistivity",
            "answer": "X",
            "gen_pred": "X",
            "gen_cutoff": False,
            "gen_new_tokens": 30,
            "gen_sample_votes": ["X", "X", "Y"],
            "gen_sample_texts": mv.sample_texts[0],
        },
        {
            "suite": "synth_confirm",
            "condition": "intact",
            "member_id": "m1",
            "pair_id": "p0",
            "pair_kind": "opposing_pair",
            "law_id": "D_spitzer_resistivity",
            "answer": "Y",
            "gen_pred": "Y",
            "gen_cutoff": False,
            "gen_new_tokens": 30,
            "gen_sample_votes": ["Y", "Y", "Y"],
            "gen_sample_texts": [
                "<think>a</think>\nANSWER: Y",
                "<think>b</think>\nANSWER: X",  # inverted X -> Y
                "<think>c</think>\nANSWER: Y",
            ],
        },
    ]
    items_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    blind_summary = {
        "metadata": {"pass2_budget_force_think": 1536, "pass2_symmetrize_xy": True},
        "synth_confirm": {
            "intact": {
                "hcpa": 1.0,
                "hcpa_hits": 1,
                "n_opposing_pairs": 1,
                "invariance_consistency": None,
                "per_law_hcpa": {"D_spitzer_resistivity": {"hits": 1, "total": 1, "acc": 1.0}},
            }
        },
    }
    eval_path.write_text(json.dumps(blind_summary), encoding="utf-8")
    ok = recount_stage3_items_jsonl(eval_path, blind_summary)
    assert ok["status"] == "EXACT" and ok["raw_draws_verified"] == 6

    # Tamper draw 2 text from ANSWER: Y to ANSWER: X while leaving gen_sample_votes unchanged -> must flag MISMATCH.
    rows[0]["gen_sample_texts"][2] = "<think>tampered</think>\nANSWER: X"
    items_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    bad = recount_stage3_items_jsonl(eval_path, blind_summary)
    assert bad["status"] == "MISMATCH"
    assert any("raw_draw_votes" in m for m in bad["mismatches"])

    # H16 budget tag formatting & resume isolation
    h16_tag = format_control_budget_tag(
        max_new_tokens=1280, n_samples=3, temperature=0.35, budget_force_think=1536, final_tokens=512, symmetrize_xy=True
    )
    assert h16_tag == "bfThink(1536+512) K=3(T=0.35) symXY"
    ctrl_json = tmp_path / "ctrls.json"
    _write_controls_atomic(
        ctrl_json,
        {
            "quark_revision": qr.QUARK_REVISION,
            "controls": {
                "oracle_h16": {"budget": h16_tag},
                "oracle_1280": {"budget": "1280t K=1"},
            },
        },
    )
    assert list(_load_resumable_controls(ctrl_json, 1280, budget_tag=h16_tag).keys()) == ["oracle_h16"]
    assert list(_load_resumable_controls(ctrl_json, 1280).keys()) == ["oracle_1280"]

    # Distinct confirm seeds produce zero exact physical-state overlap (tested with dummy seeds; never touches 20261201)
    p_a = build_unpeeked_synth_confirm_split(tmp_path / "s_a", seed=999998, n_opposing_pairs_per_law=2, n_invar_pairs_per_law=1)
    p_b = build_unpeeked_synth_confirm_split(tmp_path / "s_b", seed=999999, n_opposing_pairs_per_law=2, n_invar_pairs_per_law=1)
    states_a = {
        (tuple(r["state_x_phys"]), tuple(r["state_y_phys"]))
        for r in (json.loads(ln) for ln in p_a.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    states_b = {
        (tuple(r["state_x_phys"]), tuple(r["state_y_phys"]))
        for r in (json.loads(ln) for ln in p_b.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    assert states_a.isdisjoint(states_b)


def test_r05_r06_pass2_v2_strips_visual_wording_and_disambiguates_nu_star() -> None:
    """v1 prompt stays locked while v2 strips stale visual wording, removes 'x', and disambiguates nu*_e."""
    raw_q = (
        "Inspect the two continuous plasma snapshots shown vertically (State X on top, State Y on bottom). "
        "Which state has higher trapped-electron collisionality? End with ANSWER: X or ANSWER: Y."
    )
    ratio_s = "n_e(Y)/n_e(X) = 1.50x\na(Y)/a(X) = 0.80x\nR_0(Y)/R_0(X) = 1.25x"
    p_v1 = build_pass2_decoupled_prompt(raw_q, ratio_s, prompt_version="v1")
    p_v2 = build_pass2_decoupled_prompt(raw_q, ratio_s, prompt_version="v2")
    assert "shown vertically" in p_v1
    assert "shown vertically" not in p_v2
    assert "plasma snapshots" not in p_v2
    assert "neoclassical banana-regime electron collisionality parameter (nu*_e)" in p_v2
    assert "minor radius ratio a(Y)/a(X) = 0.80" in p_v2
    assert "major radius ratio R_0(Y)/R_0(X) = 1.25" in p_v2
    assert "0.80x" not in p_v2

    # Geometry-swept Gate-3 v2 suite varies a on F and R_0/a/q95 on G.
    s_v2 = build_text_law_knowledge_suite_v2()
    assert len(s_v2) == 30
    assert any(it.item_id == "text_G_geom_4a" and "R_0=1.80" in it.prompt for it in s_v2)
    assert any(it.item_id == "text_F_geom_4a" and "a=0.65" in it.prompt for it in s_v2)


def test_r07_channel_separable_encoder_has_zero_cross_channel_leakage_and_rms_anchors() -> None:
    """Channel-separable attention must have exact 0 crosstalk on irrelevant perturbations; RMS anchor preserves norm."""
    torch.manual_seed(7)
    cfg = PlasmaEncoderConfig(
        d_hidden=64,
        n_heads=4,
        n_transformer_layers=2,
        n_plasma_tokens=16,
        d_model=128,
        slot_layout="interleaved",
        prompt_slot_style="channel_tagged",
        use_vocab_anchors=True,
        n_vocab_anchors=16,
        normalize_anchor_mix=True,
        channel_separable_encoder=True,
    )
    enc = ContinuousPlasmaEncoder(cfg).eval()
    with torch.no_grad():
        enc.vocab_anchors.copy_(torch.randn_like(enc.vocab_anchors) * 0.025)
    x = torch.full((1, 7), 0.5)
    y0 = torch.tensor([[0.6, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5]])
    y1 = torch.tensor([[0.6, 0.4, 0.9, 0.1, 0.5, 0.95, 0.5]])  # Perturb B_T, I_p, R_0 only
    with torch.no_grad():
        tok0, aux0 = enc.forward_with_aux(PlasmaPairBatch(x, y0))
        tok1, aux1 = enc.forward_with_aux(PlasmaPairBatch(x, y1))
    # Unperturbed channels (0: n_e, 1: T_e, 4: a, 6: q95) must have IDENTICAL tokens & aux ratios!
    for ch in (0, 1, 4, 6):
        assert torch.allclose(aux0[0, ch], aux1[0, ch], atol=1e-6), f"Crosstalk on channel {ch}"
        assert torch.allclose(tok0[0, 2 * ch : 2 * ch + 2], tok1[0, 2 * ch : 2 * ch + 2], atol=1e-6)
    # RMS-normalized anchor_mix preserves target_embed_rms scale even under uniform weights.
    tok_rms = float(tok0.float().pow(2).mean(dim=-1).sqrt().mean().item())
    assert tok_rms >= 0.015


def test_r10_r13_r18_recount_catches_vote_cutoff_shuffle_tampering_and_cis_and_resume(tmp_path: Path) -> None:
    """Recount must catch vote->pred, cutoff_rate, synth_confirm:shuffled, control, and Phase-3B tampering."""
    eval_path = tmp_path / "eval_blind20261201_demo_s101.json"
    items_path = tmp_path / "eval_blind20261201_demo_s101.items.jsonl"
    base_rows = [
        {
            "suite": "synth_confirm",
            "condition": "intact",
            "member_id": "m0",
            "pair_id": "p0",
            "pair_kind": "opposing_pair",
            "law_id": "D_spitzer_resistivity",
            "answer": "X",
            "gen_pred": "X",
            "gen_cutoff": False,
            "gen_sample_cutoffs": [False, False, False],
            "gen_new_tokens": 30,
            "gen_sample_votes": ["X", "X", "Y"],
            "gen_sample_texts": ["<think>a</think>\nANSWER: X", "<think>b</think>\nANSWER: Y", "<think>c</think>\nANSWER: Y"],
        },
        {
            "suite": "synth_confirm",
            "condition": "intact",
            "member_id": "m1",
            "pair_id": "p0",
            "pair_kind": "opposing_pair",
            "law_id": "D_spitzer_resistivity",
            "answer": "Y",
            "gen_pred": "Y",
            "gen_cutoff": False,
            "gen_sample_cutoffs": [False, False, False],
            "gen_new_tokens": 30,
            "gen_sample_votes": ["Y", "Y", "Y"],
            "gen_sample_texts": ["<think>a</think>\nANSWER: Y", "<think>b</think>\nANSWER: X", "<think>c</think>\nANSWER: Y"],
        },
        {
            "suite": "synth_confirm",
            "condition": "shuffled_s0",
            "member_id": "m0",
            "pair_id": "p0",
            "pair_kind": "opposing_pair",
            "law_id": "D_spitzer_resistivity",
            "answer": "X",
            "gen_pred": "Y",
            "gen_cutoff": False,
            "gen_sample_cutoffs": [False, False, False],
            "gen_new_tokens": 30,
            "gen_sample_votes": ["Y", "Y", "Y"],
            "gen_sample_texts": ["<think>a</think>\nANSWER: Y", "<think>b</think>\nANSWER: X", "<think>c</think>\nANSWER: Y"],
        },
        {
            "suite": "synth_confirm",
            "condition": "shuffled_s0",
            "member_id": "m1",
            "pair_id": "p0",
            "pair_kind": "opposing_pair",
            "law_id": "D_spitzer_resistivity",
            "answer": "Y",
            "gen_pred": "Y",
            "gen_cutoff": False,
            "gen_sample_cutoffs": [False, False, False],
            "gen_new_tokens": 30,
            "gen_sample_votes": ["Y", "Y", "Y"],
            "gen_sample_texts": ["<think>a</think>\nANSWER: Y", "<think>b</think>\nANSWER: X", "<think>c</think>\nANSWER: Y"],
        },
    ]
    items_path.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
    summary = {
        "metadata": {"pass2_budget_force_think": 1536, "pass2_symmetrize_xy": True},
        "synth_confirm": {
            "intact": {
                "hcpa": 1.0,
                "hcpa_hits": 1,
                "n_opposing_pairs": 1,
                "cutoff_rate": 0.0,
                "invariance_consistency": None,
                "per_law_hcpa": {"D_spitzer_resistivity": {"hits": 1, "total": 1, "acc": 1.0}},
            },
            "shuffled": {"hcpa": 0.0},
        },
    }
    eval_path.write_text(json.dumps(summary), encoding="utf-8")
    ok = recount_stage3_items_jsonl(eval_path, summary)
    assert ok["status"] == "EXACT" and ok["raw_draws_verified"] == 12

    # Tamper synth_confirm:shuffled summary -> caught!
    bad_sh = json.loads(json.dumps(summary))
    bad_sh["synth_confirm"]["shuffled"]["hcpa"] = 0.5
    assert recount_stage3_items_jsonl(eval_path, bad_sh)["status"] == "MISMATCH"

    # Tamper cutoff_rate -> caught!
    bad_cut = json.loads(json.dumps(summary))
    bad_cut["synth_confirm"]["intact"]["cutoff_rate"] = 0.25
    assert recount_stage3_items_jsonl(eval_path, bad_cut)["status"] == "MISMATCH"

    # Tamper gen_pred away from gen_sample_votes majority -> caught!
    bad_rows = json.loads(json.dumps(base_rows))
    bad_rows[0]["gen_pred"] = "Y"  # votes are [X, X, Y] -> must be X!
    items_path.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    res_vp = recount_stage3_items_jsonl(eval_path, summary)
    assert res_vp["status"] == "MISMATCH" and any("votes_pred" in m for m in res_vp["mismatches"])

    # Restore valid rows and verify hierarchical bootstrap CI + Clopper-Pearson bounds (R-13).
    items_path.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
    hb = hierarchical_arm_bootstrap_ci([eval_path], "synth_confirm", n_boot=200)
    assert hb is not None and hb["hcpa_mean"] == 1.0 and hb["delta_mean"] == 1.0
    cp_lo, cp_hi = clopper_pearson_ci95(43, 48)
    assert 0.76 <= cp_lo <= 0.79 and 0.96 <= cp_hi <= 0.98
    assert clopper_pearson_ci95(0, 10)[0] == 0.0 and clopper_pearson_ci95(10, 10)[1] == 1.0

    # Phase-3B paired recount catches tampered agreement counts (R-10).
    p3b_json = tmp_path / "p3b_demo.json"
    p3b_items = tmp_path / "p3b_demo.items.jsonl"
    p3b_rows = [
        {"pair_id": "p0", "answer": "X", "zero_efit_pred": "X", "efit_oracle_pred": "X"},
        {"pair_id": "p0", "answer": "Y", "zero_efit_pred": "Y", "efit_oracle_pred": "X"},
    ]
    p3b_items.write_text("\n".join(json.dumps(r) for r in p3b_rows) + "\n", encoding="utf-8")
    p3b_data = {
        "zero_efit_raw_sensors": {"intact": {"hcpa_hits": 1}},
        "efit_oracle_ceiling": {"intact": {"hcpa_hits": 0}},
        "paired_agreement": {"n_pairs": 1, "both_correct": 0, "zero_efit_only": 1, "efit_oracle_only": 0, "both_wrong": 0},
    }
    assert recount_phase3b_items_jsonl(p3b_json, p3b_data)["status"] == "EXACT"
    p3b_bad = json.loads(json.dumps(p3b_data))
    p3b_bad["paired_agreement"]["both_correct"] = 1
    assert recount_phase3b_items_jsonl(p3b_json, p3b_bad)["status"] == "MISMATCH"

    # Cross-budget resume preserves other budgets without overwrite (R-18).
    ctrl_p = tmp_path / "multi_budget_ctrls.json"
    _write_controls_atomic(
        ctrl_p,
        {"quark_revision": qr.QUARK_REVISION, "controls": {"c_a": {"budget": "1280t K=1"}, "c_b": {"budget": "bfThink(1536+512) K=3(T=0.35) symXY"}}},
    )
    matched, preserved = _load_existing_controls_preserving_other_budgets(ctrl_p, 1280, budget_tag="bfThink(1536+512) K=3(T=0.35) symXY")
    assert list(matched.keys()) == ["c_b"] and list(preserved.keys()) == ["c_a"]


def test_r01_r16_exclusion_keys_phys_and_equilibrium_blind_twin_cross_machine(tmp_path: Path) -> None:
    """_record_exclusion_keys must fingerprint state_x/y_phys; cross-machine suite must defeat Blind Twin."""
    keys = _record_exclusion_keys({"pair_id": "p0", "image_path": "a.png", "state_x_phys": [1.0, 2.0, 3.0, 1.0, 0.5, 1.5, 4.0]})
    assert any(k.startswith("state_x:") for k in keys)

    _res_dir = Path(
        os.environ.get("HCPA_RESULTS_DIR")
        or str(Path(os.environ.get("HCPA_ARTIFACTS_DIR") or os.environ.get("HCPA_ARTIFACT_DIR") or "./artifacts") / "results")
    )
    oof_src = _res_dir / "phase3b_v3_oof_snapshots.json"
    if not oof_src.exists():
        pytest.skip("OOF snapshot JSON not present")
    cross_jsonl = tmp_path / "p3b_cross.jsonl"
    summary = build_zero_efit_real_dev_suite(
        oof_src,
        cross_jsonl,
        n_d3d_pairs_per_law=0,
        n_mast_pairs_per_law=0,
        n_cross_machine_pairs_per_law=3,
        require_geometry_flip_cross=True,
        seed=20261126,
    )
    bt = summary["equilibrium_blind_twin"]
    assert summary["n_cross_machine_items"] == 24
    # On cross-machine geometry-decisive pairs, Blind Twin MUST score 0/3 on F and G (<= 50% overall vs 100% v3 trap)!
    assert bt["per_law_unrounded"]["F_greenwald_fraction"] == "0/3"
    assert bt["per_law_unrounded"]["G_collisionality"] == "0/3"
    assert bt["unrounded_hcpa"] <= 0.55
    bt_rep = evaluate_phase3b_equilibrium_blind_twin(cross_jsonl)
    assert bt_rep is not None and bt_rep["unrounded_hits"] == bt["unrounded_hits"]


def test_r15_r17_token_id_continuation_and_manifold_bfthink(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both text-only and single-pass plasma bfThink must continue via exact Stage-1 token IDs without BPE drift."""
    # 1. Text-only generate_batch_budget_forced_think uses exact Stage-1 token_ids without calling tokenizer(texts).
    tok_string_called = False
    seen_in_lens: list[int] = []

    def _fake_gb_ids(*_args, **_kwargs):
        return [
            GenerationResult("<think>\nstep1", 4, True, None, False, token_ids=(11, 12, 13, 14)),
            GenerationResult("<think>\nok</think>\nANSWER: X", 3, False, 2, False, token_ids=(15, 16, 2)),
        ]

    class _FakeTokIds:
        padding_side = "left"
        pad_token_id = 0
        eos_token_id = 2

        def __call__(self, *args, **kwargs):
            nonlocal tok_string_called
            tok_string_called = True
            raise AssertionError("Should use exact token_ids instead of string re-tokenization!")

        def encode(self, text, add_special_tokens=False):
            return [21, 22]

        def decode(self, ids, skip_special_tokens=True):
            return "ANSWER: Y"

    class _FakeProcIds:
        tokenizer = _FakeTokIds()

        def apply_chat_template(self, conv, **kwargs):
            # Return base ids [1, 3, 99, 99, 99, ...] (3 tokens for text-only, 21 slots for manifold)
            if kwargs.get("return_tensors") == "pt":
                ids = [1] + [99] * 21 + [3]
                return {"input_ids": torch.tensor([ids], dtype=torch.long)}
            return {"input_ids": [1, 3, 4]}

    class _FakeModelIds:
        def __init__(self) -> None:
            self._emb = nn.Embedding(128, 32)

        def get_input_embeddings(self):
            return self._emb

        def generate(self, input_ids=None, inputs_embeds=None, **kwargs):
            if input_ids is not None:
                seen_in_lens.append(int(input_ids.shape[1]))
                gen = torch.tensor([[7, 2]] * int(input_ids.shape[0]), dtype=torch.long)
                return torch.cat([input_ids, gen], dim=1)
            assert inputs_embeds is not None
            seen_in_lens.append(int(inputs_embeds.shape[1]))
            return torch.tensor([[7, 2]] * int(inputs_embeds.shape[0]), dtype=torch.long)

    monkeypatch.setattr(qr, "generate_batch", _fake_gb_ids)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **kw: self)
    res_txt = generate_batch_budget_forced_think(
        _FakeModelIds(), _FakeProcIds(), prompts=["p0", "p1"], think_max_new_tokens=4, final_max_new_tokens=8
    )
    assert not tok_string_called
    # base (3) + stage1 token_ids (4) + suffix (2) = 9 exact tokens!
    assert seen_in_lens == [9]
    assert res_txt[0].budget_forced is True and parse_xy_answer(res_txt[0].text, require_closed_think=True) == "Y"
    assert res_txt[1].budget_forced is False

    # 2. Single-pass manifold_v2 bfThink splices 21 continuous digit-manifold slots + Stage-1 token_ids + suffix!
    cfg = PlasmaEncoderConfig(
        d_hidden=32, n_heads=4, n_transformer_layers=1, n_plasma_tokens=16, d_model=32, use_digit_manifold=True
    )
    enc = ContinuousPlasmaEncoder(cfg).eval()
    monkeypatch.setattr(pe, "generate_batch_with_plasma", _fake_gb_ids)
    batch = PlasmaPairBatch(torch.full((2, 7), 0.4), torch.full((2, 7), 0.6))
    seen_in_lens.clear()
    res_mp = generate_batch_with_plasma_budget_forced_think(
        _FakeModelIds(),
        _FakeProcIds(),
        enc,
        prompts=["mp0", "mp1"],
        plasma_batch=batch,
        slot_token_id=99,
        think_max_new_tokens=4,
        final_max_new_tokens=8,
        use_digit_manifold=True,
    )
    # base (23 incl. 21 manifold slots) + stage1 (4) + suffix (2) = 29 exact embedding positions!
    assert seen_in_lens == [29]
    assert res_mp[0].budget_forced is True and parse_xy_answer(res_mp[0].text, require_closed_think=True) == "Y"
    assert res_mp[1].budget_forced is False


def test_nov26_independent_review_label_and_reference_wording() -> None:
    """Pooled DIII-D OOF export must never be labeled zero-MAST, and Phase-3B comparison must be labeled a reference."""
    enc_src = (
        Path(__file__).resolve().parents[1] / "hcpa" / "stage3b_encoder.py"
    ).read_text(encoding="utf-8")
    assert "d3d_oof_zero_mast" not in enc_src
    assert 'mode_tag="d3d_oof_from_pooled_fit"' in enc_src
    rep_src = (
        Path(__file__).resolve().parents[1] / "hcpa" / "stage3_report.py"
    ).read_text(encoding="utf-8")
    assert "reconstruction-input reference" in rep_src
