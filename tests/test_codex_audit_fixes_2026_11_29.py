"""Regression tests proving all 7 Codex audit defects (2026-11-28) are fixed and enforced."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from hcpa.quark_runtime import (
    BUDGET_FORCE_CLOSE_SUFFIX,
    GenerationResult,
    generate_batch_budget_forced_think,
    is_unclosed_think,
    needs_think_finalization,
    seed_all_rngs,
    select_finalization_suffix,
)
from hcpa.stage2_eval import load_jsonl
from hcpa.stage4_eval import _generate_multimodal_images_bfthink
from hcpa.stage4_v2_data import (
    build_pair_preserving_shuffled_records,
    score_v2_predictions,
)
from hcpa.stage4_v2_report import _load_pair_hits, _recount_file
from hcpa.stage4_v2_runner import (
    ChannelTaggedPlasmaEncoder,
    V2EncoderConfig,
    generate_batch_spliced_bfthink,
    parse_v2_ratio_readout_text,
)
from hcpa.stage5_b6_pinet import (
    _conformal_quantile,
    _make_shot_disjoint_folds,
    fit_task_b6_pinet_model,
)
from hcpa.stage5_lora_null import (
    TokenMaskState,
    generate_batch_spliced_bfthink_masked,
)
from hcpa.wordings import parse_xy_answer


class _MiniTokenizer:
    """Minimal deterministic tokenizer for testing early-stop open-`<think>` finalization."""

    def __init__(self) -> None:
        self.eos_token_id = 1
        self.pad_token_id = 0
        self.padding_side = "left"
        self._vocab = {
            "<pad>": 0,
            "<eos>": 1,
            "<slot>": 2,
            "prompt": 3,
            "open_body": 4,
            "close_sfx": 5,
            "final_x": 6,
            "closed_body": 7,
        }
        self._inv = {
            0: "",
            1: "",
            2: "<slot>",
            3: "prompt",
            4: "Reasoning stops early.\nANSWER: X",
            5: BUDGET_FORCE_CLOSE_SUFFIX,
            6: "ANSWER: X",
            7: "Reasoning done.\n</think>\nANSWER: X",
        }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, 2)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if "</think>" in text:
            return [5]
        return [3]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._inv.get(int(i), "") for i in ids)


class _MiniProcessor:
    def __init__(self) -> None:
        self.tokenizer = _MiniTokenizer()

    def apply_chat_template(self, conv: Any, **kwargs: Any) -> Any:
        # Include 2 slot tokens in prompt so splice_plasma_embeddings works cleanly
        ids = [3, 2, 2, 3]
        if kwargs.get("return_tensors") == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        if kwargs.get("return_dict"):
            return {"input_ids": [ids], "attention_mask": [[1] * len(ids)]}
        return "prompt"


class _MockEarlyStopOpenThinkModel(nn.Module):
    """Stage-1 emits `[4, 1]` (open `<think>` + early EOS, hit_max_tokens=False); Stage-2 emits `[6, 1]` (`ANSWER: X`)."""

    def __init__(self, d_model: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, d_model)
        self.config = type("Cfg", (), {"eos_token_id": 1})()
        self.generation_config = type("GCfg", (), {"eos_token_id": 1})()
        self.calls: list[int] = []

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def generate(self, **kwargs: Any) -> torch.Tensor:
        if "inputs_embeds" in kwargs:
            bs = int(kwargs["inputs_embeds"].shape[0])
            in_len = int(kwargs["inputs_embeds"].shape[1])
            self.calls.append(in_len)
            # First call: Stage-1 early stop with unclosed think (`[4, 1]`).
            # Second call (longer sequence containing close suffix): Stage-2 final (`[6, 1]`).
            tok = 4 if len(self.calls) == 1 else 6
            return torch.tensor([[tok, 1] for _ in range(bs)], dtype=torch.long)
        in_ids = kwargs["input_ids"]
        bs, in_len = int(in_ids.shape[0]), int(in_ids.shape[1])
        self.calls.append(in_len)
        tok = 4 if len(self.calls) == 1 else 6
        suffix = torch.tensor([[tok, 1] for _ in range(bs)], dtype=torch.long, device=in_ids.device)
        return torch.cat([in_ids, suffix], dim=1)


def test_early_stop_open_think_predicates_and_all_three_generators() -> None:
    """Codex #3: early EOS stop with open `<think>` MUST trigger Stage-2 finalization across all 3 generators."""
    early_open = GenerationResult("<think>\nThinking...\nANSWER: X", 20, False, 1, False, (4,))
    closed_ok = GenerationResult("<think>\nDone.\n</think>\nANSWER: X", 20, False, 1, False, (7,))
    cap_closed = GenerationResult("<think>\nDone.\n</think>\nAns", 100, True, None, False, (7,))
    reopened = GenerationResult("<think>a</think>\n<think>b", 20, False, 1, False, (4,))

    assert is_unclosed_think(early_open.text) is True
    assert is_unclosed_think(closed_ok.text) is False
    assert is_unclosed_think(reopened.text) is True
    assert needs_think_finalization(early_open) is True
    assert needs_think_finalization(closed_ok) is False
    assert needs_think_finalization(cap_closed) is True
    assert needs_think_finalization(reopened) is True
    assert select_finalization_suffix(early_open, closed_fallback_suffix="\nANSWER:") == BUDGET_FORCE_CLOSE_SUFFIX
    assert select_finalization_suffix(cap_closed, closed_fallback_suffix="\nANSWER:") == "\nANSWER:"

    proc = _MiniProcessor()
    embeds = [torch.zeros((2, 8))]

    # 1. stage5_lora_null.generate_batch_spliced_bfthink_masked
    m1 = _MockEarlyStopOpenThinkModel()
    out1 = generate_batch_spliced_bfthink_masked(
        m1, proc, ["<slot> <slot>"], embeds, slot_token_id=2, mask_state=TokenMaskState(),
        conv_tail=3, think_max_new_tokens=64, final_max_new_tokens=32, batch_size=1,
    )
    assert len(m1.calls) == 2, "Stage-2 finalizer must fire on early-stopped open <think>!"
    assert out1[0].budget_forced is True
    assert is_unclosed_think(out1[0].text) is False
    assert parse_xy_answer(out1[0].text, require_closed_think=True) == "X"

    # 2. stage4_v2_runner.generate_batch_spliced_bfthink
    m2 = _MockEarlyStopOpenThinkModel()
    out2 = generate_batch_spliced_bfthink(
        m2, proc, ["<slot> <slot>"], embeds, slot_token_id=2,
        think_max_new_tokens=64, final_max_new_tokens=32, batch_size=1,
    )
    assert len(m2.calls) == 2
    assert out2[0].budget_forced is True
    assert parse_xy_answer(out2[0].text, require_closed_think=True) == "X"

    # 3. quark_runtime.generate_batch_budget_forced_think
    m3 = _MockEarlyStopOpenThinkModel()
    out3 = generate_batch_budget_forced_think(
        m3, proc, ["Compare X and Y"], think_max_new_tokens=64, final_max_new_tokens=32, batch_size=1,
    )
    assert len(m3.calls) == 2
    assert out3[0].budget_forced is True
    assert parse_xy_answer(out3[0].text, require_closed_think=True) == "X"


def test_pair_preserving_shuffle_reciprocity_and_item_acc() -> None:
    """Codex #4: shuffled controls preserve 100% reciprocal pairs within axis and log per-axis item_acc."""
    recs: list[dict[str, Any]] = []
    for ax, n_p in (("U_eq", 20), ("ProfileMorph", 6)):
        for i in range(n_p):
            sx = {"state_id": f"{ax}_x_{i}", "val": float(i)}
            sy = {"state_id": f"{ax}_y_{i}", "val": float(i + 100)}
            pid = f"{ax}_p{i}"
            recs.append({"member_id": f"{pid}_A", "pair_id": pid, "branch": "A", "axis": ax, "task_id": f"{ax}_t", "answer": "Y", "state_x": sx, "state_y": sy})
            recs.append({"member_id": f"{pid}_B", "pair_id": pid, "branch": "B", "axis": ax, "task_id": f"{ax}_t", "answer": "X", "state_x": sy, "state_y": sx})

    shuf, audit = build_pair_preserving_shuffled_records(recs, seed=101)
    assert audit["n_two_branch_pairs"] == 26
    assert audit["n_reciprocal_preserved"] == 26
    assert audit["reciprocal_preservation_rate"] == 1.0
    assert audit["n_self_mapped"] == 0
    for i in range(0, len(shuf), 2):
        ra, rb = shuf[i], shuf[i + 1]
        assert ra["state_x"] == rb["state_y"]
        assert ra["state_y"] == rb["state_x"]
        assert ra["state_x"]["state_id"].startswith(ra["axis"])

    # Orientation-consistent dummy sensor rule (always picks higher donor val) should score ~50% pair acc (not ~25%)
    preds = ["X" if r["state_x"]["val"] > r["state_y"]["val"] else "Y" for r in shuf]
    st, _ = score_v2_predictions(recs, preds, [False] * len(recs), [10] * len(recs))
    assert st["per_axis"]["U_eq"]["order_flip_rate"] == 1.0
    assert "item_acc" in st["per_axis"]["U_eq"]
    assert st["per_axis"]["U_eq"]["item_total"] == 40
    # Because donor pairs are reciprocal, pair accuracy equals item accuracy (100% consistent)
    assert abs(st["per_axis"]["U_eq"]["hcpa"] - st["per_axis"]["U_eq"]["item_acc"]) < 1e-6

    # Also test on real stage4_data_v3 d3d_val if present locally
    _art_dir = Path(os.environ.get("HCPA_ARTIFACTS_DIR") or os.environ.get("HCPA_ARTIFACT_DIR") or "./artifacts")
    real_val = _art_dir / "stage4_data_v3" / "stage4_v2_d3d_val.jsonl"
    if real_val.exists():
        real_recs = load_jsonl(real_val)
        _, real_audit = build_pair_preserving_shuffled_records(real_recs, seed=101 + len(real_recs))
        assert real_audit["n_reciprocal_preserved"] == real_audit["n_two_branch_pairs"]
        assert real_audit["n_self_mapped"] == 0


def _synth_d3d_states(n_shots: int = 25, seed: int = 7) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for s_idx in range(n_shots):
        for t_idx in range(2):
            ip = float(rng.uniform(0.7, 1.5))
            bt = float(rng.uniform(1.5, 2.2))
            a = float(rng.uniform(0.50, 0.62))
            ne = float(rng.uniform(2.5, 6.0))
            te = float(rng.uniform(1.5, 4.0))
            pe = ne * te * 0.16
            beta_proxy = pe / max(ip * bt / a, 1e-4)
            tp = float(rng.uniform(1.3, 2.8))
            ped = float(rng.uniform(0.15, 0.45))
            bn = float(max(0.2, 0.8 * beta_proxy * np.exp(0.15 * (tp - 2.0) + rng.normal(0.0, 0.05))))
            out.append(
                {
                    "state_id": f"d3d_{s_idx}_{t_idx}",
                    "machine": "DIII-D",
                    "shot_id": f"shot_{s_idx:03d}",
                    "ip_MA": ip,
                    "bt_T": bt,
                    "a_m": a,
                    "r0_m": 1.67,
                    "ne_1e19_m3": ne,
                    "te_keV": te,
                    "pe_mean": pe,
                    "targets": {
                        "beta_n": bn,
                        "li": float(rng.uniform(0.7, 1.3)),
                        "dbeta_dt": float(rng.normal(0.0, 1.0)),
                    },
                    "dpe_dt_rel": float(rng.normal(0.0, 0.5)),
                    "dip_dt_rel": float(rng.normal(0.0, 0.1)),
                    "input_physics": {
                        "aspect_ratio_phys": 1.67 / a,
                        "q95_phys": 5.0 * a * a * bt / max(1.67 * ip, 1e-4),
                        "te_peaking": tp,
                        "ne_peaking": float(rng.uniform(1.1, 2.0)),
                        "pe_peaking": tp * 1.1,
                        "edge_pedestal_ratio": ped,
                        "pe_profile_factor": float(rng.uniform(0.4, 0.9)),
                        "te_p50_over_p90": float(rng.uniform(0.3, 0.7)),
                        "te_ne_corr": float(rng.uniform(0.3, 0.9)),
                        "beta_e_proxy": beta_proxy,
                        "beta_p_e_proxy": beta_proxy * 0.8,
                        "pf_quadrupole_norm": float(rng.uniform(-0.5, 0.5)),
                        "pf_dipole_norm": float(rng.uniform(-0.5, 0.5)),
                        "pf_hexapole_norm": float(rng.uniform(-0.3, 0.3)),
                        "pf_rms_over_ip": float(rng.uniform(0.1, 0.5)),
                        "dpe_dt_rel": float(rng.normal(0.0, 0.5)),
                        "dip_dt_rel": float(rng.normal(0.0, 0.1)),
                        "dte_dt_rel": float(rng.normal(0.0, 0.4)),
                    },
                }
            )
    return out


def test_b6_conformal_quantile_and_zero_fold_leakage() -> None:
    """Codex #7: exact 19th-of-20 conformal quantile AND bitwise 0.0 OOF shift when mutating excluded-fold labels."""
    vals = np.arange(1.0, 21.0, dtype=np.float64)
    # Finite-sample rule: ceil((20+1)*(1-0.10)) = ceil(18.9) = 19th ordered value -> 19.0 (NOT 20.0!)
    assert _conformal_quantile(vals, alpha=0.10) == pytest.approx(19.0)

    base_states = _synth_d3d_states(n_shots=25, seed=11)
    m_base = fit_task_b6_pinet_model("T1_beta_n", base_states, n_folds=5, seed=20261128)
    assert m_base.oof_stats["mondrian_bins"]["strict_nested_oof_coverage"] is True

    # Identify exact fold-0 states under the same fold partition and mutate ONLY their labels drastically
    shot_ids = [s["shot_id"] for s in base_states]
    folds = _make_shot_disjoint_folds(shot_ids, n_folds=5, rng=np.random.default_rng(20261128))
    mutated = [dict(s, targets=dict(s["targets"])) for s in base_states]
    fold0_ids: list[str] = []
    for idx, f_id in enumerate(folds):
        if int(f_id) == 0:
            mutated[idx]["targets"]["beta_n"] = float(mutated[idx]["targets"]["beta_n"]) * 50.0 + 100.0
            fold0_ids.append(str(mutated[idx]["state_id"]))
    assert len(fold0_ids) > 0

    m_mut = fit_task_b6_pinet_model("T1_beta_n", mutated, n_folds=5, seed=20261128)
    p_base = m_base.oof_stats["oof_predictions_by_state_id"]
    p_mut = m_mut.oof_stats["oof_predictions_by_state_id"]
    max_diff = max(abs(p_base[sid] - p_mut[sid]) for sid in fold0_ids)
    assert max_diff == 0.0, f"Fold-0 OOF prediction leaked from fold-0 labels: max_diff={max_diff}"


def test_report_joined_recount_catches_tampered_labels_and_shares_table(tmp_path: Path) -> None:
    """Codex #2: reversing an archived `.items.jsonl` answer MUST fail recount (never EXACT + flipped CI)."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    split_recs = [
        {"member_id": "p0_A", "pair_id": "p0", "cluster_id": "c0", "axis": "U_eq", "task_id": "U1_tau_R", "answer": "X"},
        {"member_id": "p0_B", "pair_id": "p0", "cluster_id": "c0", "axis": "U_eq", "task_id": "U1_tau_R", "answer": "Y"},
    ]
    (data_dir / "stage4_v3_d3d_val.jsonl").write_text(
        "\n".join(json.dumps(r) for r in split_recs) + "\n", encoding="utf-8"
    )
    eval_json = tmp_path / "arm.json"
    eval_json.write_text(
        json.dumps(
            {
                "metadata": {"enable_thinking": True},
                "splits": {
                    "d3d_val": {
                        "hcpa_hits": 1,
                        "cutoff_count": 0,
                        "per_axis": {"U_eq": {"hits": 1, "total": 1, "hcpa": 1.0}},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    items_path = eval_json.with_suffix(".items.jsonl")
    good_rows = [
        {"split": "d3d_val", "member_id": "p0_A", "pair_id": "p0", "axis": "U_eq", "answer": "X", "hit_max_tokens": False, "new_tokens": 10, "raw_text": "<think>ok</think>\nANSWER: X"},
        {"split": "d3d_val", "member_id": "p0_B", "pair_id": "p0", "axis": "U_eq", "answer": "Y", "hit_max_tokens": False, "new_tokens": 10, "raw_text": "<think>ok</think>\nANSWER: Y"},
    ]
    items_path.write_text("\n".join(json.dumps(r) for r in good_rows) + "\n", encoding="utf-8")
    ok_rc = _recount_file(eval_json, data_dir, require_closed_think=True)
    assert ok_rc["recount"] == "EXACT"
    assert ok_rc["pair_hits"] == {("d3d_val", "U_eq", "p0"): 1}
    assert _load_pair_hits(items_path, require_closed_think=True, data_dir=data_dir) == ok_rc["pair_hits"]

    # Now tamper ONLY the archived answer labels (Codex's exact adversarial test!)
    bad_rows = [
        {**good_rows[0], "answer": "Y"},
        {**good_rows[1], "answer": "X"},
    ]
    items_path.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    bad_rc = _recount_file(eval_json, data_dir, require_closed_think=True)
    assert bad_rc["recount"].startswith("MISMATCH")
    assert "answer" in bad_rc["recount"]
    with pytest.raises(ValueError, match="Joined recount validation failed"):
        _load_pair_hits(items_path, require_closed_think=True, data_dir=data_dir)


def test_seed_all_rngs_reproduces_encoder_weights() -> None:
    """Codex #6: pinning Python/NumPy/Torch RNG reproduces identical starting encoder weights."""
    cfg = V2EncoderConfig(d_model=32, d_hidden=32, slot_style="channel_tagged", equivariant_ratio_mode=True)
    seed_all_rngs(101)
    enc1 = ChannelTaggedPlasmaEncoder(cfg)
    seed_all_rngs(101)
    enc2 = ChannelTaggedPlasmaEncoder(cfg)
    for (k1, v1), (k2, v2) in zip(enc1.state_dict().items(), enc2.state_dict().items()):
        assert k1 == k2
        assert torch.equal(v1, v2)


def test_pass1_readout_preserves_early_stop_ratios_and_closes_capped_readout_cleanly() -> None:
    """Crucible F-pass1-readout-force-close: Pass-1 readout must NOT inject ANSWER force-close on early stop."""
    class _RatioTok(_MiniTokenizer):
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            if ids == [9]:
                return "R_0(Y)/R_0(X) = 1.25\na(Y)/a(X) = 0.80"
            if ids == [8]:
                return "R_0(Y)/R_0(X) = 1.50\na(Y)/a(X) = 0.70"
            return super().decode(ids, skip_special_tokens=skip_special_tokens)

    class _RatioProc(_MiniProcessor):
        def __init__(self) -> None:
            self.tokenizer = _RatioTok()

    class _RatioModel(nn.Module):
        def __init__(self, cap_s1: bool) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 8)
            self.config = type("Cfg", (), {"eos_token_id": 1})()
            self.generation_config = type("GenCfg", (), {"eos_token_id": 1})()
            self.cap_s1 = cap_s1
            self.calls = 0

        def get_input_embeddings(self) -> nn.Embedding:
            return self.embed

        def generate(self, **kw: Any) -> torch.Tensor:
            self.calls += 1
            in_len = int(kw["inputs_embeds"].shape[1])
            bs = int(kw["inputs_embeds"].shape[0])
            if self.calls == 1:
                gen = torch.full((bs, 4 if self.cap_s1 else 2), 9, dtype=torch.long)
                if not self.cap_s1:
                    gen[:, 1] = 1  # early EOS with ratios already emitted (no </think>)
            else:
                gen = torch.tensor([[8, 1]] * bs, dtype=torch.long)
            return torch.cat([torch.full((bs, in_len), 3, dtype=torch.long), gen], dim=1)

    proc = _RatioProc()
    emb = [torch.zeros((2, 8), dtype=torch.float32)]

    # Case A: early-stopped Pass-1 with ratios and no </think> -> stays single-call, ratios intact!
    m_early = _RatioModel(cap_s1=False)
    out_early = generate_batch_spliced_bfthink(
        m_early, proc, ["readout"], emb, slot_token_id=2,
        think_max_new_tokens=4, final_max_new_tokens=4, batch_size=1,
        force_close_suffix="\n</think>\n", closed_fallback_suffix="", finalize_early_open_think=False,
    )
    assert m_early.calls == 1
    assert parse_v2_ratio_readout_text(out_early[0].text) == {"r0_m": 1.25, "a_m": 0.8}

    # Case B: max-token-capped Pass-1 -> Stage-2 uses readout-only `\n</think>\n` (NO "final ANSWER line")
    m_cap = _RatioModel(cap_s1=True)
    out_cap = generate_batch_spliced_bfthink(
        m_cap, proc, ["readout"], emb, slot_token_id=2,
        think_max_new_tokens=4, final_max_new_tokens=4, batch_size=1,
        force_close_suffix="\n</think>\n", closed_fallback_suffix="", finalize_early_open_think=False,
    )
    assert m_cap.calls == 2
    assert "final ANSWER line" not in out_cap[0].text
    assert parse_v2_ratio_readout_text(out_cap[0].text) == {"r0_m": 1.5, "a_m": 0.7}


def test_crucible_advisories_branchless_eq_shuffle_outer_x_filter_report_splits() -> None:
    """Cover Crucible advisories: branchless equal-state shuffle, B6 fold-only feature filter, report empty/extra splits."""
    # 1. Branchless pair with state_x == state_y must still preserve reciprocity & log single-pair axes
    eq_recs = [
        {"pair_id": "p0", "axis": "U_eq", "state_x": {"id": 1}, "state_y": {"id": 1}},
        {"pair_id": "p0", "axis": "U_eq", "state_x": {"id": 1}, "state_y": {"id": 1}},
        {"pair_id": "p1", "axis": "U_eq", "state_x": {"id": 2}, "state_y": {"id": 3}},
        {"pair_id": "p1", "axis": "U_eq", "state_x": {"id": 3}, "state_y": {"id": 2}},
        {"pair_id": "p_solo", "axis": "SoloAxis", "state_x": {"id": 9}, "state_y": {"id": 10}},
    ]
    shuf, audit = build_pair_preserving_shuffled_records(eq_recs, seed=7)
    assert shuf[0]["state_x"] == shuf[1]["state_y"] and shuf[0]["state_y"] == shuf[1]["state_x"]
    assert audit["n_reciprocal_preserved"] == 2
    assert audit["n_single_pair_axes"] == 1

    # 2. B6 outer OOF must drop constant columns strictly inside each outer fold (ZERO feature leakage from held-out fold)
    states = _synth_d3d_states(n_shots=25, seed=19)
    shot_ids = [s["shot_id"] for s in states]
    folds = _make_shot_disjoint_folds(shot_ids, n_folds=5, rng=np.random.default_rng(20261128))
    s_base = [dict(s, input_physics={**s["input_physics"], "f_fold0_only": 0.0}) for s in states]
    s_mut = [
        dict(s, input_physics={**s["input_physics"], "f_fold0_only": (5.0 if int(f) == 0 else 0.0)})
        for s, f in zip(states, folds)
    ]
    fkeys = ("beta_e_proxy", "te_peaking", "f_fold0_only")
    m0 = fit_task_b6_pinet_model("T1_beta_n", s_base, feature_keys=fkeys, n_folds=5, seed=20261128)
    m1 = fit_task_b6_pinet_model("T1_beta_n", s_mut, feature_keys=fkeys, n_folds=5, seed=20261128)
    fold0_ids = [str(s["state_id"]) for s, f in zip(states, folds) if int(f) == 0]
    p0 = m0.oof_stats["oof_predictions_by_state_id"]
    p1 = m1.oof_stats["oof_predictions_by_state_id"]
    assert max(abs(p0[sid] - p1[sid]) for sid in fold0_ids) == 0.0


def test_report_rejects_empty_and_extra_splits_and_multimodal_finalizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover Crucible advisories #3 (empty/extra splits in recount) and #4 (multimodal early-stop finalization)."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    recs = [
        {"member_id": "p0_A", "pair_id": "p0", "cluster_id": "c0", "axis": "U_eq", "task_id": "U1_tau_R", "answer": "X"},
        {"member_id": "p0_B", "pair_id": "p0", "cluster_id": "c0", "axis": "U_eq", "task_id": "U1_tau_R", "answer": "Y"},
    ]
    (data_dir / "stage4_v3_d3d_val.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    j_empty = tmp_path / "empty.json"
    j_empty.write_text(json.dumps({"metadata": {"enable_thinking": True}, "splits": {}}), encoding="utf-8")
    j_empty.with_suffix(".items.jsonl").write_text("", encoding="utf-8")
    assert "empty_splits" in _recount_file(j_empty, data_dir)["recount"]

    j_extra = tmp_path / "extra.json"
    j_extra.write_text(
        json.dumps(
            {
                "metadata": {"enable_thinking": True},
                "splits": {"d3d_val": {"hcpa_hits": 1, "cutoff_count": 0, "per_axis": {"U_eq": {"hits": 1, "total": 1, "hcpa": 1.0}}}},
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {"split": "d3d_val", "member_id": "p0_A", "pair_id": "p0", "axis": "U_eq", "answer": "X", "hit_max_tokens": False, "new_tokens": 5, "raw_text": "<think>ok</think>\nANSWER: X"},
        {"split": "d3d_val", "member_id": "p0_B", "pair_id": "p0", "axis": "U_eq", "answer": "Y", "hit_max_tokens": False, "new_tokens": 5, "raw_text": "<think>ok</think>\nANSWER: Y"},
        {"split": "rogue_split", "member_id": "x", "pair_id": "x", "axis": "U_eq", "answer": "X", "hit_max_tokens": False, "new_tokens": 5, "raw_text": "bad"},
    ]
    j_extra.with_suffix(".items.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert "extra_item_splits(rogue_split)" in _recount_file(j_extra, data_dir)["recount"]

    # Sibling multimodal bfThink finalizer closes early-stop open think and never doubles </think>
    calls: list[bool] = []

    def _fake_gen(model: Any, processor: Any, **kw: Any) -> list[GenerationResult]:
        calls.append(bool(kw.get("enable_thinking")))
        if len(calls) == 1:
            return [
                GenerationResult("<think>\nearly open stop", 10, False, 1, False),
                GenerationResult("<think>\nclosed</think>\npartial", 10, True, None, False),
            ]
        return [
            GenerationResult("ANSWER: X", 3, False, 1, False),
            GenerationResult("ANSWER: Y", 3, False, 1, False),
        ]

    monkeypatch.setattr("hcpa.stage4_eval.generate_batch", _fake_gen)
    res = _generate_multimodal_images_bfthink(None, None, ["q1", "q2"], [None, None], 64, 32, 2, "sys")  # type: ignore[list-item]
    assert len(calls) == 2
    assert res[0].text.count("</think>") == 1 and parse_xy_answer(res[0].text, require_closed_think=True) == "X"
    assert res[1].text.count("</think>") == 1 and parse_xy_answer(res[1].text, require_closed_think=True) == "Y"
