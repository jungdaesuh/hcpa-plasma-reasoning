"""Stage-3A native raw-tensor evaluation harness (1-to-1 gate parity with Stage-2 HCPA).

Evaluates trained Stage-3A checkpoints (`plasma_encoder.pt` + optional Pass-1 LoRA) on the
EXACT frozen Stage-1/Stage-2 held-out splits (`eval_defg_synth.jsonl`, `eval_defg_real_dev.jsonl`,
`GENERAL_RETENTION_SUITE`, `TEXT_LAW_KNOWLEDGE_SUITE`) with ZERO images, ZERO rendering, and ZERO
vision-tower calls, supporting four strictly separated protocols:
  - `decoupled_twopass` (Flagship end-to-end): Pass 1 raw-tensor readout via `ContinuousPlasmaEncoder`
    -> Pass 2 `disable_adapter()` + zero plasma tokens on pristine frozen Quark.
  - `direct_latent_frozen_lm`: single-pass raw-tensor token injection directly into 100%-frozen Quark.
  - `manifold_singlepass` (Mechanistic diagnostic): 21 inline continuous digit-manifold slots ->
    100%-frozen Quark in a single pass (reports true digit-manifold error alongside aux error).
  - `sensorhead_twopass` (Neural-modular ceiling): encoder `aux_ratio_head` -> 100%-frozen Quark.

Audit fixes enforced (A2, A3, A5, A9, A10):
  - Honest `per_sample_cutoff_rate = cut_draws / (N * K)` gates Gate 2 (`< 10%`) for all `K >= 1`.
  - Greedy sample-0 MAP anchor + `K - 1` seeded draws with full vote/cutoff/winning-text logging.
  - Unclosed `<think>` rejection (`require_closed_think`) + `system_prompt=None` default for thinking.
  - Optional domain-blind s1-style budget-forced `</think>` closing (`--pass2-budget-force-think`).
  - Cached Pass-1 outputs across shuffles (75% fewer Pass-1 decodes), length-sorted Pass-2 batches,
    and single packed `ret + text` batch (`2.5x-4x` faster on A100-40GB).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from peft import PeftModel

from hcpa.physics_laws import HELDOUT_LAWS, OBSERVABLE_NAMES
from hcpa.plasma_encoder import (
    ContinuousPlasmaEncoder,
    PlasmaPairBatch,
    adapt_prompt_for_raw_tensor,
    build_manifold_singlepass_prompt,
    generate_batch_with_plasma,
    generate_batch_with_plasma_budget_forced_think,
    load_plasma_encoder,
    render_tensor_readout_all7_prompt,
    resolve_slot_token,
)
from hcpa.quark_runtime import (
    QUARK_REVISION,
    GenerationResult,
    compute_processor_fingerprint,
    generate_batch,
    generate_batch_budget_forced_think,
    load_quark,
    resolve_quark_dir,
    sha256_file,
    verify_quark_snapshot,
)
from hcpa.stage2_eval import (
    CONCISE_SYSTEM_PROMPT,
    _adapter_disabled_ctx,
    _load_frozen_baselines,
    aggregate_multi_seed_shuffled,
    build_pass2_decoupled_prompt,
    compute_promotion_gates,
    load_jsonl,
    make_matched_within_law_shuffle,
    paired_bootstrap_delta_ci95,
    resolve_default_dataset_dir,
    resolve_default_results_dir,
    resolve_system_prompt,
    score_general_retention_suite,
    score_opposing_and_invariance,
    score_text_law_suite,
    validate_eval_records,
    verify_dataset_manifest,
)
from hcpa.wordings import (
    READOUT_ALL7_CHANNELS,
    build_general_retention_suite,
    build_text_law_knowledge_suite,
    build_text_law_knowledge_suite_v2,
    flip_xy_answer,
    invert_ratio_text_xy,
    parse_readout_all7_ratios,
    parse_xy_answer,
)


@dataclass
class MajorityVoteBatch:
    """Complete per-item and per-draw accounting for `K >= 1` decoding (never shrinks cutoffs to `p^K`)."""

    preds: list[str | None]
    per_item_any_cut: list[bool]
    per_item_all_cut: list[bool]
    sample_votes: list[list[str | None]]
    sample_cutoffs: list[list[bool]]
    tok_counts: list[int]
    winning_texts: list[str]
    total_cut_draws: int
    total_draws: int
    per_sample_cutoff_rate: float
    any_cutoff_rate: float
    all_cutoff_rate: float
    budget_forced_draws: int = 0
    sample_texts: list[list[str]] = field(default_factory=list)
    winning_sample_idxs: list[int] = field(default_factory=list)
    winning_sample_xy_inverted: list[bool] = field(default_factory=list)


def _compute_pass1_ratio_accuracy(
    records: list[dict[str, Any]],
    parsed_list: list[dict[str, float] | None],
) -> dict[str, Any]:
    """Measure Pass-1 physical ratio precision (`logMAE` & `dir_acc`) against ground-truth state pairs."""
    obs_keys = [k for k, _ in READOUT_ALL7_CHANNELS]
    per_ch_errs: dict[str, list[float]] = {c: [] for c in obs_keys}
    per_ch_dir: dict[str, list[int]] = {c: [] for c in obs_keys}
    for rec, parsed in zip(records, parsed_list):
        if not parsed:
            continue
        x_phys = rec.get("state_x_phys")
        y_phys = rec.get("state_y_phys")
        if not x_phys or not y_phys:
            continue
        for idx, c in enumerate(OBSERVABLE_NAMES):
            if c not in parsed:
                continue
            gt_v = float(y_phys[idx]) / max(float(x_phys[idx]), 1e-12)
            pr_v = float(parsed[c])
            if gt_v > 0.0 and pr_v > 0.0:
                per_ch_errs[c].append(abs(math.log(pr_v) - math.log(gt_v)))
                if abs(math.log(gt_v)) >= 0.05:
                    per_ch_dir[c].append(int((pr_v > 1.0) == (gt_v > 1.0)))
    all_errs = [e for v in per_ch_errs.values() for e in v]
    all_dirs = [d for v in per_ch_dir.values() for d in v]
    return {
        "mean_log_ratio_mae": round(float(np.mean(all_errs)), 4) if all_errs else None,
        "direction_acc": round(float(np.mean(all_dirs)), 4) if all_dirs else None,
        "per_channel_log_mae": {
            c: round(float(np.mean(v)), 4) if v else None for c, v in per_ch_errs.items()
        },
    }


def run_length_sorted(
    items: list[str],
    sort_keys: list[tuple[Any, ...]],
    fn: Callable[[list[str]], list[GenerationResult]],
) -> list[GenerationResult]:
    """Sort prompts by `(group_key, prompt_len)` to prevent short items waiting on long ones, then unsort."""
    n = len(items)
    if n <= 1:
        return fn(items)
    order = sorted(range(n), key=lambda i: (sort_keys[i], len(items[i])))
    sorted_items = [items[i] for i in order]
    sorted_out = fn(sorted_items)
    if len(sorted_out) != n:
        raise AssertionError(f"Expected {n} results from sorted generation, got {len(sorted_out)}")
    restored: list[GenerationResult | None] = [None] * n
    for pos, orig_i in enumerate(order):
        restored[orig_i] = sorted_out[pos]
    return [r for r in restored if r is not None]


def _generate_with_majority_vote(
    gen_fn: Callable[..., list[GenerationResult]],
    n_items: int,
    n_samples: int,
    temperature: float,
    top_p: float,
    require_closed_think: bool = False,
    base_seed: int = 20261125,
    inv_gen_fn: Callable[..., list[GenerationResult]] | None = None,
    symmetrize_xy: bool = False,
) -> MajorityVoteBatch:
    """Run greedy (K=1) or MAP-anchored seeded K-sample majority vote with honest per-sample cutoff rate.

    Raises `ValueError` if `n_samples > 1` with `temperature <= 0.0` (unless `symmetrize_xy=True`
    with `n_samples == 2`, where Pass 0 is greedy original and Pass 1 is greedy X<->Y inverted).
    Sample 0 uses greedy decoding (MAP anchor) so ties resolve deterministically toward the MAP path.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if symmetrize_xy and inv_gen_fn is None:
        raise ValueError("symmetrize_xy=True requires inv_gen_fn")
    if n_samples > 1 and temperature <= 0.0 and not (symmetrize_xy and n_samples == 2):
        raise ValueError(
            f"n_samples={n_samples} > 1 requires temperature > 0.0 (got {temperature}); "
            "refusing to silently run greedy K=1 while logging K>1."
        )

    if n_samples == 1:
        res = gen_fn(temperature=0.0, top_p=1.0, seed=None)
        preds = [parse_xy_answer(r.text, require_closed_think=require_closed_think) for r in res]
        cuts = [bool(r.hit_max_tokens) for r in res]
        toks = [int(r.new_tokens) for r in res]
        texts = [r.text for r in res]
        cut_draws = sum(int(c) for c in cuts)
        bf_draws = sum(int(getattr(r, "budget_forced", False)) for r in res)
        rate = cut_draws / max(n_items, 1)
        return MajorityVoteBatch(
            preds=preds,
            per_item_any_cut=cuts,
            per_item_all_cut=cuts,
            sample_votes=[[p] for p in preds],
            sample_cutoffs=[[c] for c in cuts],
            tok_counts=toks,
            winning_texts=texts,
            total_cut_draws=cut_draws,
            total_draws=n_items,
            per_sample_cutoff_rate=rate,
            any_cutoff_rate=rate,
            all_cutoff_rate=rate,
            budget_forced_draws=bf_draws,
            sample_texts=[[t] for t in texts],
            winning_sample_idxs=[0] * n_items,
            winning_sample_xy_inverted=[False] * n_items,
        )

    votes: list[list[str | None]] = [[] for _ in range(n_items)]
    cut_lists: list[list[bool]] = [[] for _ in range(n_items)]
    text_lists: list[list[str]] = [[] for _ in range(n_items)]
    tok_counts = [0] * n_items
    total_cut_draws = 0
    bf_draws = 0

    for s_idx in range(n_samples):
        if s_idx == 0:
            # Sample 0: deterministic greedy MAP anchor on original ordering.
            res_s = gen_fn(temperature=0.0, top_p=1.0, seed=None)
            is_inv = False
        elif symmetrize_xy and s_idx == 1:
            assert inv_gen_fn is not None
            res_s = inv_gen_fn(temperature=0.0, top_p=1.0, seed=None)
            is_inv = True
        else:
            is_inv = bool(symmetrize_xy and (s_idx % 2 == 1))
            call_fn = inv_gen_fn if (is_inv and inv_gen_fn is not None) else gen_fn
            res_s = call_fn(temperature=temperature, top_p=top_p, seed=base_seed + s_idx * 997)
        for i, r in enumerate(res_s):
            raw_v = parse_xy_answer(r.text, require_closed_think=require_closed_think)
            v = flip_xy_answer(raw_v) if is_inv else raw_v
            c = bool(r.hit_max_tokens)
            votes[i].append(v)
            cut_lists[i].append(c)
            text_lists[i].append(r.text)
            tok_counts[i] += int(r.new_tokens)
            total_cut_draws += int(c)
            bf_draws += int(getattr(r, "budget_forced", False))

    preds = []
    winning_texts = []
    winning_idxs: list[int] = []
    winning_invs: list[bool] = []
    any_cut: list[bool] = []
    all_cut: list[bool] = []
    for i in range(n_items):
        v_list = votes[i]
        nx = sum(1 for v in v_list if v == "X")
        ny = sum(1 for v in v_list if v == "Y")
        if nx > ny:
            pred: str | None = "X"
        elif ny > nx:
            pred = "Y"
        else:
            # Deterministic MAP-anchored tie-break (prefers sample 0 if parsed, else first parsed vote).
            pred = next((v for v in v_list if v in ("X", "Y")), None)
        preds.append(pred)
        win_idx = next((j for j, v in enumerate(v_list) if v == pred), 0)
        winning_idxs.append(win_idx)
        winning_invs.append(bool(symmetrize_xy and (win_idx % 2 == 1)))
        winning_texts.append(text_lists[i][win_idx])
        any_cut.append(any(cut_lists[i]))
        all_cut.append(all(cut_lists[i]))

    total_draws = n_items * n_samples
    return MajorityVoteBatch(
        preds=preds,
        per_item_any_cut=any_cut,
        per_item_all_cut=all_cut,
        sample_votes=votes,
        sample_cutoffs=cut_lists,
        tok_counts=tok_counts,
        winning_texts=winning_texts,
        total_cut_draws=total_cut_draws,
        total_draws=total_draws,
        per_sample_cutoff_rate=total_cut_draws / max(total_draws, 1),
        any_cutoff_rate=sum(int(c) for c in any_cut) / max(n_items, 1),
        all_cutoff_rate=sum(int(c) for c in all_cut) / max(n_items, 1),
        budget_forced_draws=bf_draws,
        sample_texts=text_lists,
        winning_sample_idxs=winning_idxs,
        winning_sample_xy_inverted=winning_invs,
    )


def _apply_honest_cutoff_stats(stats: dict[str, Any], mv: MajorityVoteBatch) -> None:
    """Stamp honest per-sample cutoff metrics onto `stats` so Gate 2 never sees `p^K`-shrunk rates."""
    stats["cutoff_count"] = mv.total_cut_draws
    stats["cutoff_denom"] = mv.total_draws
    stats["cutoff_rate"] = round(mv.per_sample_cutoff_rate, 4)
    stats["completion_rate"] = round(1.0 - mv.per_sample_cutoff_rate, 4)
    stats["any_cutoff_rate"] = round(mv.any_cutoff_rate, 4)
    stats["all_cutoff_rate"] = round(mv.all_cutoff_rate, 4)
    if mv.budget_forced_draws > 0:
        stats["budget_forced_draws"] = mv.budget_forced_draws
        stats["budget_forced_rate"] = round(mv.budget_forced_draws / max(mv.total_draws, 1), 4)


def evaluate_raw_tensor_split(
    model: Any,
    processor: Any,
    encoder: ContinuousPlasmaEncoder,
    records: list[dict[str, Any]],
    suite_name: str,
    arch: str,
    slot_token: str,
    slot_token_id: int,
    pass1_max_new_tokens: int,
    pass2_max_new_tokens: int,
    batch_size: int,
    text_batch_size: int,
    pass1_system_prompt: str | None,
    pass2_system_prompt: str | None,
    pass2_enable_thinking: bool,
    shuffle_seeds: list[int],
    item_dump: list[dict[str, Any]] | None = None,
    pass2_n_samples: int = 1,
    pass2_temperature: float = 0.0,
    pass2_top_p: float = 0.9,
    pass2_budget_force_think: int = 0,
    pass2_final_tokens: int = 256,
    pass2_symmetrize_xy: bool = False,
    prompt_version: str = "v1",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    """Evaluate intact + K within-law shot-disjoint shuffles strictly from continuous plasma tensors."""
    full_batch = PlasmaPairBatch.from_records(records)
    n = len(records)
    n_tok = encoder.config.n_plasma_tokens
    slot_style = encoder.config.prompt_slot_style
    pass1_prompt = render_tensor_readout_all7_prompt(slot_token, n_tok, slot_style=slot_style)
    use_bf_think = pass2_budget_force_think > 0
    require_closed_think = bool(pass2_enable_thinking or use_bf_think)
    law_sort_keys = [(str(rec["law_id"]),) for rec in records]

    # Cache intact Pass-1 outputs once across intact + all K shuffles (A10: 75% fewer Pass-1 decodes!).
    cached_p1: tuple[list[str], list[bool], list[int]] | None = None
    if arch == "sensorhead_twopass":
        p1_texts_intact = encoder.predict_ratio_table_texts(full_batch)
        cached_p1 = (p1_texts_intact, [False] * n, [0] * n)
    elif arch == "decoupled_twopass":
        res_p1 = generate_batch_with_plasma(
            model,
            processor,
            encoder,
            prompts=[pass1_prompt] * n,
            plasma_batch=full_batch,
            slot_token_id=slot_token_id,
            enable_thinking=False,
            max_new_tokens=pass1_max_new_tokens,
            batch_size=batch_size,
            system_prompt=pass1_system_prompt,
        )
        cached_p1 = (
            [r.text for r in res_p1],
            [bool(r.hit_max_tokens) for r in res_p1],
            [int(r.new_tokens) for r in res_p1],
        )

    def _slice_batch(perm: list[int] | None) -> PlasmaPairBatch:
        if perm is None:
            return full_batch
        idx_t = torch.tensor(perm, dtype=torch.long)
        return PlasmaPairBatch(
            state_x_norm=full_batch.state_x_norm[idx_t],
            state_y_norm=full_batch.state_y_norm[idx_t],
        )

    def _run_once(
        cur_batch: PlasmaPairBatch,
        condition: str,
        perm: list[int] | None = None,
        sh_seed: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, int]]:
        if arch in ("decoupled_twopass", "sensorhead_twopass"):
            assert cached_p1 is not None
            raw_t1, raw_c1, raw_nt1 = cached_p1
            if perm is None:
                p1_texts, p1_cuts, p1_toks = raw_t1, raw_c1, raw_nt1
            else:
                p1_texts = [raw_t1[j] for j in perm]
                p1_cuts = [raw_c1[j] for j in perm]
                p1_toks = [raw_nt1[j] for j in perm]
            proto_tag = (
                "stage3_raw_tensor_sensorhead_twopass"
                if arch == "sensorhead_twopass"
                else "stage3_raw_tensor_two_pass"
            )
            pass2_prompts = [
                build_pass2_decoupled_prompt(rec["prompt"], t1, prompt_version=prompt_version)
                for rec, t1 in zip(records, p1_texts)
            ]
            inv_pass2_prompts = (
                [
                    build_pass2_decoupled_prompt(
                        rec["prompt"], invert_ratio_text_xy(t1), prompt_version=prompt_version
                    )
                    for rec, t1 in zip(records, p1_texts)
                ]
                if pass2_symmetrize_xy
                else None
            )

            def _make_p2_call(target_prompts: list[str]) -> Callable[..., list[GenerationResult]]:
                def _p2_call(temperature: float, top_p: float, seed: int | None) -> list[GenerationResult]:
                    def _inner(sorted_prompts: list[str]) -> list[GenerationResult]:
                        if use_bf_think:
                            return generate_batch_budget_forced_think(
                                model,
                                processor,
                                sorted_prompts,
                                think_max_new_tokens=pass2_budget_force_think,
                                final_max_new_tokens=pass2_final_tokens,
                                batch_size=text_batch_size,
                                system_prompt=pass2_system_prompt,
                                temperature=temperature,
                                top_p=top_p,
                                seed=seed,
                            )
                        return generate_batch(
                            model,
                            processor,
                            sorted_prompts,
                            images=None,
                            enable_thinking=pass2_enable_thinking,
                            max_new_tokens=pass2_max_new_tokens,
                            batch_size=text_batch_size,
                            system_prompt=pass2_system_prompt,
                            temperature=temperature,
                            top_p=top_p,
                            seed=seed,
                        )

                    return run_length_sorted(target_prompts, law_sort_keys, _inner)

                return _p2_call

            with _adapter_disabled_ctx(model):
                mv = _generate_with_majority_vote(
                    _make_p2_call(pass2_prompts),
                    n_items=n,
                    n_samples=pass2_n_samples,
                    temperature=pass2_temperature,
                    top_p=pass2_top_p,
                    require_closed_think=require_closed_think,
                    inv_gen_fn=(_make_p2_call(inv_pass2_prompts) if inv_pass2_prompts is not None else None),
                    symmetrize_xy=pass2_symmetrize_xy,
                )
            stats, gen_hits, _ = score_opposing_and_invariance(
                records,
                mv.preds,
                mv.per_item_any_cut,
                mv.tok_counts,
                fc_results=None,
            )
            _apply_honest_cutoff_stats(stats, mv)
            p1_parsed = [parse_readout_all7_ratios(t1, allow_partial=False) for t1 in p1_texts]
            p1_ok = sum(int(d is not None) for d in p1_parsed)
            p1_cut = sum(int(c) for c in p1_cuts)
            stats["pass1_all7_parse_rate"] = round(p1_ok / max(n, 1), 4)
            stats["pass1_cutoff_rate"] = round(p1_cut / max(n, 1), 4)
            stats["pass1_mean_new_tokens"] = round(float(np.mean(p1_toks)), 2)
            if condition == "intact":
                stats["pass1_ratio_accuracy"] = _compute_pass1_ratio_accuracy(records, p1_parsed)

            if item_dump is not None:
                for i, (rec, t1, c1, p1d) in enumerate(zip(records, p1_texts, p1_cuts, p1_parsed)):
                    row: dict[str, Any] = {
                        "suite": suite_name,
                        "condition": condition,
                        "eval_protocol": proto_tag,
                        "member_id": rec["member_id"],
                        "pair_id": rec["pair_id"],
                        "pair_kind": rec["pair_kind"],
                        "law_id": rec["law_id"],
                        "wording_family": rec["wording_family"],
                        "answer": rec["answer"],
                        "pass1_text": t1,
                        "pass1_parsed_ratios": p1d,
                        "pass1_all7_parsed": bool(p1d is not None),
                        "pass1_cutoff": c1,
                        "gen_pred": mv.preds[i],
                        "gen_correct": bool(mv.preds[i] == rec["answer"]),
                        "gen_parsed": bool(mv.preds[i] is not None),
                        "gen_cutoff": mv.per_item_any_cut[i],
                        "gen_all_cutoff": mv.per_item_all_cut[i],
                        "gen_sample_votes": mv.sample_votes[i],
                        "gen_sample_cutoffs": mv.sample_cutoffs[i],
                        "gen_sample_texts": mv.sample_texts[i],
                        "gen_new_tokens": mv.tok_counts[i],
                        "gen_text": mv.winning_texts[i],
                        "winning_sample_idx": mv.winning_sample_idxs[i],
                        "winning_sample_xy_inverted": mv.winning_sample_xy_inverted[i],
                    }
                    if perm is not None and sh_seed is not None:
                        row["shuffle_seed"] = sh_seed
                        row["shuffled_source_member_id"] = records[perm[i]]["member_id"]
                    item_dump.append(row)
            return stats, gen_hits

        # Single-pass architectures: direct_latent_frozen_lm OR manifold_singlepass (100% frozen LM).
        is_manifold = arch == "manifold_singlepass"
        direct_prompts = [
            (
                build_manifold_singlepass_prompt(
                    rec["prompt"], slot_token, prompt_version=prompt_version
                )
                if is_manifold
                else adapt_prompt_for_raw_tensor(
                    rec["prompt"], slot_token, n_tok, verify_leak_free=True, slot_style=slot_style
                )
            )
            for rec in records
        ]

        # Length-sort both prompts and PlasmaPairBatch together for homogeneous decode batches (A10).
        order = sorted(range(n), key=lambda i: (str(records[i]["law_id"]), len(direct_prompts[i])))
        inv_order = [0] * n
        for pos, orig_i in enumerate(order):
            inv_order[orig_i] = pos
        sorted_prompts = [direct_prompts[i] for i in order]
        ord_t = torch.tensor(order, dtype=torch.long)
        sorted_batch = PlasmaPairBatch(
            state_x_norm=cur_batch.state_x_norm[ord_t],
            state_y_norm=cur_batch.state_y_norm[ord_t],
        )

        def _make_dir_call(target_batch: PlasmaPairBatch) -> Callable[..., list[GenerationResult]]:
            def _dir_call(temperature: float, top_p: float, seed: int | None) -> list[GenerationResult]:
                if use_bf_think:
                    res_sorted = generate_batch_with_plasma_budget_forced_think(
                        model,
                        processor,
                        encoder,
                        prompts=sorted_prompts,
                        plasma_batch=target_batch,
                        slot_token_id=slot_token_id,
                        think_max_new_tokens=pass2_budget_force_think,
                        final_max_new_tokens=pass2_final_tokens,
                        batch_size=batch_size,
                        system_prompt=pass2_system_prompt,
                        use_digit_manifold=is_manifold,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                    )
                else:
                    res_sorted = generate_batch_with_plasma(
                        model,
                        processor,
                        encoder,
                        prompts=sorted_prompts,
                        plasma_batch=target_batch,
                        slot_token_id=slot_token_id,
                        enable_thinking=pass2_enable_thinking,
                        max_new_tokens=pass2_max_new_tokens,
                        batch_size=batch_size,
                        system_prompt=pass2_system_prompt,
                        use_digit_manifold=is_manifold,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                    )
                return [res_sorted[inv_order[i]] for i in range(n)]

            return _dir_call

        inv_sorted_batch = (
            PlasmaPairBatch(
                state_x_norm=sorted_batch.state_y_norm,
                state_y_norm=sorted_batch.state_x_norm,
            )
            if pass2_symmetrize_xy
            else None
        )

        mv = _generate_with_majority_vote(
            _make_dir_call(sorted_batch),
            n_items=n,
            n_samples=pass2_n_samples,
            temperature=pass2_temperature,
            top_p=pass2_top_p,
            require_closed_think=require_closed_think,
            inv_gen_fn=(_make_dir_call(inv_sorted_batch) if inv_sorted_batch is not None else None),
            symmetrize_xy=pass2_symmetrize_xy,
        )
        stats, gen_hits, _ = score_opposing_and_invariance(
            records,
            mv.preds,
            mv.per_item_any_cut,
            mv.tok_counts,
            fc_results=None,
        )
        _apply_honest_cutoff_stats(stats, mv)
        if is_manifold and condition == "intact":
            # A5 fix: report the ACTUAL injected digit-manifold ratio error as primary, aux as secondary!
            dm_texts = encoder.predict_digit_manifold_ratio_texts(cur_batch)
            dm_parsed = [parse_readout_all7_ratios(t1, allow_partial=False) for t1 in dm_texts]
            stats["pass1_ratio_accuracy"] = _compute_pass1_ratio_accuracy(records, dm_parsed)
            aux_texts = encoder.predict_ratio_table_texts(cur_batch)
            aux_parsed = [parse_readout_all7_ratios(t1, allow_partial=False) for t1 in aux_texts]
            stats["aux_ratio_accuracy"] = _compute_pass1_ratio_accuracy(records, aux_parsed)

        if item_dump is not None:
            for i, rec in enumerate(records):
                row = {
                    "suite": suite_name,
                    "condition": condition,
                    "eval_protocol": (
                        "stage3_raw_tensor_manifold_singlepass"
                        if is_manifold
                        else "stage3_raw_tensor_direct_latent"
                    ),
                    "member_id": rec["member_id"],
                    "pair_id": rec["pair_id"],
                    "pair_kind": rec["pair_kind"],
                    "law_id": rec["law_id"],
                    "wording_family": rec["wording_family"],
                    "answer": rec["answer"],
                    "gen_pred": mv.preds[i],
                    "gen_correct": bool(mv.preds[i] == rec["answer"]),
                    "gen_parsed": bool(mv.preds[i] is not None),
                    "gen_cutoff": mv.per_item_any_cut[i],
                    "gen_all_cutoff": mv.per_item_all_cut[i],
                    "gen_sample_votes": mv.sample_votes[i],
                    "gen_sample_cutoffs": mv.sample_cutoffs[i],
                    "gen_sample_texts": mv.sample_texts[i],
                    "gen_new_tokens": mv.tok_counts[i],
                    "gen_text": mv.winning_texts[i],
                }
                if perm is not None and sh_seed is not None:
                    row["shuffle_seed"] = sh_seed
                    row["shuffled_source_member_id"] = records[perm[i]]["member_id"]
                item_dump.append(row)
        return stats, gen_hits

    in_stats, in_gen_hits = _run_once(full_batch, condition="intact")

    seed_stats: list[dict[str, Any]] = []
    seed_gen_hits: list[dict[str, int]] = []
    seed_fc_hits: list[dict[str, int]] = []
    shuffle_metas: list[dict[str, Any]] = []
    for s_idx, sh_seed in enumerate(shuffle_seeds):
        rng_sh = random.Random(sh_seed)
        perm, sh_meta = make_matched_within_law_shuffle(records, rng_sh)
        st_sh, gh_sh = _run_once(_slice_batch(perm), condition=f"shuffled_s{s_idx}", perm=perm, sh_seed=sh_seed)
        seed_stats.append(st_sh)
        seed_gen_hits.append(gh_sh)
        seed_fc_hits.append({})
        shuffle_metas.append(sh_meta)

    sh_agg, mean_sh_gen_hits, _ = aggregate_multi_seed_shuffled(
        seed_stats, seed_gen_hits, seed_fc_hits, shuffle_seeds, shuffle_metas
    )
    gen_delta_ci = paired_bootstrap_delta_ci95(in_gen_hits, mean_sh_gen_hits, seed=shuffle_seeds[0])
    return in_stats, sh_agg, gen_delta_ci


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage-3A raw-tensor evaluation harness (exact Stage-2 gate parity).")
    p.add_argument("--ckpt-dir", type=Path, required=True, help="Directory with plasma_encoder.pt (+ optional adapter).")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument(
        "--arch",
        type=str,
        choices=["decoupled_twopass", "sensorhead_twopass", "manifold_singlepass", "direct_latent_frozen_lm"],
        default="decoupled_twopass",
    )
    p.add_argument("--label", type=str, required=True)
    p.add_argument("--run-seed", type=int, default=101)
    p.add_argument("--quark-dir", type=Path, default=resolve_quark_dir(None))
    p.add_argument("--data-dir", type=Path, default=resolve_default_dataset_dir())
    p.add_argument("--baseline-json", type=Path, default=resolve_default_results_dir() / "stage1_baselines.json")
    p.add_argument("--confirm-synth-jsonl", type=Path, default=None, help="Optional synthetic {D,E,F,G} confirmation/blind JSONL.")
    p.add_argument("--confirm-only", action="store_true", default=False, help="Evaluate ONLY --confirm-synth-jsonl (skips synth/real_dev/ret/text).")
    p.add_argument("--producer-git-sha", type=str, default=None, help="Optional immutable producer commit SHA stamped in metadata.")
    p.add_argument("--pass1-max-new-tokens", type=int, default=192)
    p.add_argument("--pass2-max-new-tokens", type=int, default=1280)
    p.add_argument("--pass2-n-samples", type=int, default=1, help="Self-consistency vote count (requires temp > 0 when > 1).")
    p.add_argument("--pass2-temperature", type=float, default=0.0, help="Sampling temperature when pass2-n-samples > 1 (e.g. 0.35).")
    p.add_argument("--pass2-top-p", type=float, default=0.9)
    p.add_argument("--pass2-enable-thinking", action="store_true", default=False)
    p.add_argument("--pass2-budget-force-think", type=int, default=0, help="If >0, run domain-blind s1-style budget-forced <think> up to this cap.")
    p.add_argument("--pass2-final-tokens", type=int, default=256, help="Final answer budget after forced </think> closing.")
    p.add_argument("--pass2-symmetrize-xy", action="store_true", default=False, help="Domain-blind X<->Y ratio-inversion symmetry voting across Pass-2 samples.")
    p.add_argument("--pass2-system-prompt", type=str, default=None, help="Explicit Pass-2 system prompt override ('' disables).")
    p.add_argument("--text-max-new-tokens", type=int, default=1280)
    p.add_argument("--batch-size", type=int, default=72)
    p.add_argument("--text-batch-size", type=int, default=72)
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--n-shuffle-seeds", type=int, default=3)
    p.add_argument("--prompt-style", type=str, default="concise", choices=["concise", "physics_first"])
    p.add_argument("--prompt-version", type=str, default="v1", choices=["v1", "v2"], help="v1 locked preregistration prompts or v2 clean raw-tensor + disambiguated nu*_e prompts (R-05, R-06).")
    p.add_argument("--allow-no-adapter", action="store_true", default=False, help="Explicitly allow decoupled_twopass without adapter_config.json (default fails loudly per R-12).")
    p.add_argument("--skip-verify-shards", action="store_true", default=False)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.pass2_n_samples > 1 and args.pass2_temperature <= 0.0 and not (args.pass2_symmetrize_xy and args.pass2_n_samples == 2):
        raise ValueError(
            f"--pass2-n-samples={args.pass2_n_samples} requires --pass2-temperature > 0.0"
        )
    if (args.pass2_budget_force_think > 0 or args.pass2_symmetrize_xy) and args.arch not in (
        "decoupled_twopass",
        "sensorhead_twopass",
        "manifold_singlepass",
    ):
        raise ValueError("--pass2-budget-force-think / --pass2-symmetrize-xy require decoupled_twopass, sensorhead_twopass, or manifold_singlepass")

    t0 = time.perf_counter()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    # Honor --prompt-style and avoid fighting native <think> with CONCISE_SYSTEM_PROMPT (A3, A9).
    if args.pass2_system_prompt is not None:
        pass2_sys_prompt, prompt_style = resolve_system_prompt(args.pass2_system_prompt, args.prompt_style)
    elif args.pass2_enable_thinking or args.pass2_budget_force_think > 0:
        pass2_sys_prompt, prompt_style = None, "none_thinking"
    else:
        pass2_sys_prompt, prompt_style = resolve_system_prompt(None, args.prompt_style)

    manifest_info = verify_dataset_manifest(args.data_dir)
    synth_recs = load_jsonl(args.data_dir / "eval_defg_synth.jsonl")
    real_recs = load_jsonl(args.data_dir / "eval_defg_real_dev.jsonl")
    # A9: enforce held-out law, eval wording, pair symmetry, and sealed-shot markers on every record!
    validate_eval_records(synth_recs, "synth", args.data_dir, require_images=False)
    validate_eval_records(real_recs, "real_dev", args.data_dir, require_images=False)
    confirm_recs: list[dict[str, Any]] | None = None
    if args.confirm_synth_jsonl is not None:
        confirm_recs = load_jsonl(args.confirm_synth_jsonl)
        validate_eval_records(confirm_recs, "synth_confirm", args.confirm_synth_jsonl.parent, require_images=False)

    frozen_syn, frozen_real = _load_frozen_baselines(args.baseline_json)

    if args.skip_verify_shards:
        proc_fp = compute_processor_fingerprint(args.quark_dir)
        snap_info: dict[str, Any] = {
            "revision": QUARK_REVISION,
            "shards_verified": 0,
            "skipped": True,
            "processor_fingerprint": proc_fp["combined_sha256"],
        }
    else:
        snap_info = verify_quark_snapshot(args.quark_dir)

    torch.cuda.reset_peak_memory_stats()
    model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    # A9 + R-12: attach Pass-1 PEFT adapter on decoupled_twopass, pin its SHA-256, and fail loudly if missing!
    adapter_loaded = False
    adapter_model_sha256: str | None = None
    if args.arch == "decoupled_twopass":
        adapter_cfg = args.ckpt_dir / "adapter_config.json"
        if not adapter_cfg.exists():
            if not args.allow_no_adapter:
                raise FileNotFoundError(
                    f"decoupled_twopass requires {adapter_cfg} (pass --allow-no-adapter to override)"
                )
        else:
            adapter_weights = args.ckpt_dir / "adapter_model.safetensors"
            if adapter_weights.exists():
                adapter_model_sha256 = sha256_file(adapter_weights)
            model = PeftModel.from_pretrained(model, str(args.ckpt_dir), is_trainable=False)
            adapter_loaded = True
    model.eval()
    base_cfg = model.get_base_model().config if hasattr(model, "get_base_model") else model.config
    if hasattr(base_cfg, "use_cache"):
        base_cfg.use_cache = True
    if hasattr(base_cfg, "text_config") and hasattr(base_cfg.text_config, "use_cache"):
        base_cfg.text_config.use_cache = True

    encoder = load_plasma_encoder(args.ckpt_dir, device="cuda", dtype=torch.float32)
    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)

    syn_seeds = [args.seed + 101 * k for k in range(args.n_shuffle_seeds)]
    real_seeds = [args.seed + 1009 + 101 * k for k in range(args.n_shuffle_seeds)]

    item_dump: list[dict[str, Any]] = []
    if args.confirm_only:
        if confirm_recs is None or args.confirm_synth_jsonl is None:
            raise ValueError("--confirm-only requires --confirm-synth-jsonl")
        conf_seeds = [args.seed + 3001 + 101 * k for k in range(args.n_shuffle_seeds)]
        c_in, c_sh, c_ci = evaluate_raw_tensor_split(
            model,
            processor,
            encoder,
            records=confirm_recs,
            suite_name="synth_confirm",
            arch=args.arch,
            slot_token=slot_token,
            slot_token_id=slot_token_id,
            pass1_max_new_tokens=args.pass1_max_new_tokens,
            pass2_max_new_tokens=args.pass2_max_new_tokens,
            batch_size=args.batch_size,
            text_batch_size=args.text_batch_size,
            pass1_system_prompt=CONCISE_SYSTEM_PROMPT,
            pass2_system_prompt=pass2_sys_prompt,
            pass2_enable_thinking=args.pass2_enable_thinking,
            shuffle_seeds=conf_seeds,
            item_dump=item_dump,
            pass2_n_samples=args.pass2_n_samples,
            pass2_temperature=args.pass2_temperature,
            pass2_top_p=args.pass2_top_p,
            pass2_budget_force_think=args.pass2_budget_force_think,
            pass2_final_tokens=args.pass2_final_tokens,
            pass2_symmetrize_xy=args.pass2_symmetrize_xy,
            prompt_version=args.prompt_version,
        )
        items_path = args.out_json.with_suffix(".items.jsonl")
        with open(items_path, "w", encoding="utf-8") as f:
            for row in item_dump:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        items_sha = sha256_file(items_path)
        blind_result: dict[str, Any] = {
            "schema_version": "hcpa_stage3_blind_eval_v1",
            "metadata": {
                "mode": "blind_confirm_only",
                "label": args.label,
                "arch": args.arch,
                "adapter_loaded": adapter_loaded,
                "adapter_model_sha256": adapter_model_sha256,
                "prompt_version": args.prompt_version,
                "pass2_n_samples": args.pass2_n_samples,
                "pass2_temperature": args.pass2_temperature,
                "pass2_top_p": args.pass2_top_p,
                "pass2_enable_thinking": args.pass2_enable_thinking,
                "pass2_budget_force_think": args.pass2_budget_force_think,
                "pass2_final_tokens": args.pass2_final_tokens,
                "pass2_symmetrize_xy": args.pass2_symmetrize_xy,
                "pass2_system_prompt": pass2_sys_prompt,
                "prompt_slot_style": encoder.config.prompt_slot_style,
                "seed": args.run_seed,
                "ckpt_dir": str(args.ckpt_dir),
                "producer_git_sha": args.producer_git_sha,
                "quark_revision": QUARK_REVISION,
                "quark_snapshot": snap_info,
                "pass1_max_new_tokens": args.pass1_max_new_tokens,
                "pass2_max_new_tokens": args.pass2_max_new_tokens,
                "n_shuffle_seeds": args.n_shuffle_seeds,
                "items_evidence": {"path": str(items_path), "n_rows": len(item_dump), "sha256": items_sha},
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            "synth_confirm": {
                "source_jsonl": str(args.confirm_synth_jsonl),
                "source_sha256": sha256_file(args.confirm_synth_jsonl),
                "intact": c_in,
                "shuffled": c_sh,
                "intact_minus_shuffled": round(c_in["hcpa"] - c_sh["hcpa"], 4),
                "intact_minus_shuffled_ci95": [c_ci["ci95_low"], c_ci["ci95_high"]],
            },
            "vram_gib": {
                "allocated_peak": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                "reserved_peak": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
            },
        }
        args.out_json.write_text(json.dumps(blind_result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"STAGE3_BLIND_EVAL_SUMMARY: {json.dumps({'label': args.label, 'seed': args.run_seed, 'hcpa': c_in['hcpa'], 'hits': c_in['hcpa_hits'], 'delta': round(c_in['hcpa'] - c_sh['hcpa'], 4), 'invar': c_in['invariance_consistency'], 'cut': c_in['cutoff_rate'], 'elapsed_s': blind_result['metadata']['elapsed_s']})}",
            flush=True,
        )
        return

    syn_in, syn_sh, syn_ci = evaluate_raw_tensor_split(
        model,
        processor,
        encoder,
        records=synth_recs,
        suite_name="synth",
        arch=args.arch,
        slot_token=slot_token,
        slot_token_id=slot_token_id,
        pass1_max_new_tokens=args.pass1_max_new_tokens,
        pass2_max_new_tokens=args.pass2_max_new_tokens,
        batch_size=args.batch_size,
        text_batch_size=args.text_batch_size,
        pass1_system_prompt=CONCISE_SYSTEM_PROMPT,
        pass2_system_prompt=pass2_sys_prompt,
        pass2_enable_thinking=args.pass2_enable_thinking,
        shuffle_seeds=syn_seeds,
        item_dump=item_dump,
        pass2_n_samples=args.pass2_n_samples,
        pass2_temperature=args.pass2_temperature,
        pass2_top_p=args.pass2_top_p,
        pass2_budget_force_think=args.pass2_budget_force_think,
        pass2_final_tokens=args.pass2_final_tokens,
        pass2_symmetrize_xy=args.pass2_symmetrize_xy,
        prompt_version=args.prompt_version,
    )
    real_in, real_sh, real_ci = evaluate_raw_tensor_split(
        model,
        processor,
        encoder,
        records=real_recs,
        suite_name="real_dev",
        arch=args.arch,
        slot_token=slot_token,
        slot_token_id=slot_token_id,
        pass1_max_new_tokens=args.pass1_max_new_tokens,
        pass2_max_new_tokens=args.pass2_max_new_tokens,
        batch_size=args.batch_size,
        text_batch_size=args.text_batch_size,
        pass1_system_prompt=CONCISE_SYSTEM_PROMPT,
        pass2_system_prompt=pass2_sys_prompt,
        pass2_enable_thinking=args.pass2_enable_thinking,
        shuffle_seeds=real_seeds,
        item_dump=item_dump,
        pass2_n_samples=args.pass2_n_samples,
        pass2_temperature=args.pass2_temperature,
        pass2_top_p=args.pass2_top_p,
        pass2_budget_force_think=args.pass2_budget_force_think,
        pass2_final_tokens=args.pass2_final_tokens,
        pass2_symmetrize_xy=args.pass2_symmetrize_xy,
        prompt_version=args.prompt_version,
    )

    confirm_payload: dict[str, Any] | None = None
    if confirm_recs is not None:
        conf_seeds = [args.seed + 3001 + 101 * k for k in range(args.n_shuffle_seeds)]
        c_in, c_sh, c_ci = evaluate_raw_tensor_split(
            model,
            processor,
            encoder,
            records=confirm_recs,
            suite_name="synth_confirm",
            arch=args.arch,
            slot_token=slot_token,
            slot_token_id=slot_token_id,
            pass1_max_new_tokens=args.pass1_max_new_tokens,
            pass2_max_new_tokens=args.pass2_max_new_tokens,
            batch_size=args.batch_size,
            text_batch_size=args.text_batch_size,
            pass1_system_prompt=CONCISE_SYSTEM_PROMPT,
            pass2_system_prompt=pass2_sys_prompt,
            pass2_enable_thinking=args.pass2_enable_thinking,
            shuffle_seeds=conf_seeds,
            item_dump=item_dump,
            pass2_n_samples=args.pass2_n_samples,
            pass2_temperature=args.pass2_temperature,
            pass2_top_p=args.pass2_top_p,
            pass2_budget_force_think=args.pass2_budget_force_think,
            pass2_final_tokens=args.pass2_final_tokens,
            pass2_symmetrize_xy=args.pass2_symmetrize_xy,
            prompt_version=args.prompt_version,
        )
        confirm_payload = {
            "source_jsonl": str(args.confirm_synth_jsonl),
            "source_sha256": sha256_file(args.confirm_synth_jsonl),
            "intact": c_in,
            "shuffled": c_sh,
            "intact_minus_shuffled": round(c_in["hcpa"] - c_sh["hcpa"], 4),
            "intact_minus_shuffled_ci95": [c_ci["ci95_low"], c_ci["ci95_high"]],
        }

    # Pure-text reference suites: pack ret (50) + text (24 or v2 30) into ONE length-sorted call (A10).
    ret_suite = build_general_retention_suite()
    text_suite = (
        build_text_law_knowledge_suite_v2()
        if args.prompt_version == "v2"
        else build_text_law_knowledge_suite()
    )
    combined_prompts = [it.prompt for it in ret_suite] + [it.prompt for it in text_suite]
    combined_keys = [("ret",)] * len(ret_suite) + [("text",)] * len(text_suite)
    with _adapter_disabled_ctx(model):
        combined_res = run_length_sorted(
            combined_prompts,
            combined_keys,
            lambda sp: generate_batch(
                model,
                processor,
                sp,
                images=None,
                enable_thinking=False,
                max_new_tokens=args.text_max_new_tokens,
                batch_size=max(args.text_batch_size, len(combined_prompts)),
                system_prompt=CONCISE_SYSTEM_PROMPT,
            ),
        )
    ret_res = combined_res[: len(ret_suite)]
    text_res = combined_res[len(ret_suite) :]
    ret_stats = score_general_retention_suite(
        ret_suite,
        [r.text for r in ret_res],
        [r.hit_max_tokens for r in ret_res],
        [r.new_tokens for r in ret_res],
    )
    text_stats = score_text_law_suite(
        text_suite,
        [r.text for r in text_res],
        [r.hit_max_tokens for r in text_res],
        [r.new_tokens for r in text_res],
        fc_results=None,
    )

    gates = compute_promotion_gates(
        synth_intact=syn_in,
        synth_shuffled=syn_sh,
        synth_delta_ci=syn_ci,
        real_dev_intact=real_in,
        real_dev_shuffled=real_sh,
        real_dev_delta_ci=real_ci,
        general_retention=ret_stats,
        text_law_knowledge=text_stats,
        frozen_synth_hcpa=frozen_syn,
        frozen_real_dev_hcpa=frozen_real,
        mode="full",
    )

    items_path = args.out_json.with_suffix(".items.jsonl")
    with open(items_path, "w", encoding="utf-8") as f:
        for row in item_dump:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    items_sha = sha256_file(items_path)

    train_meta_path = args.ckpt_dir / "train_metrics.json"
    train_meta = json.loads(train_meta_path.read_text(encoding="utf-8")) if train_meta_path.exists() else None

    result: dict[str, Any] = {
        "schema_version": "hcpa_stage3_eval_v2",
        "metadata": {
            "mode": "full",
            "label": args.label,
            "arch": args.arch,
            "eval_protocol": {
                "decoupled_twopass": "stage3_raw_tensor_two_pass",
                "sensorhead_twopass": "stage3_raw_tensor_sensorhead_twopass",
                "manifold_singlepass": "stage3_raw_tensor_manifold_singlepass",
                "direct_latent_frozen_lm": "stage3_raw_tensor_direct_latent",
            }[args.arch],
            "adapter_loaded": adapter_loaded,
            "adapter_model_sha256": adapter_model_sha256,
            "prompt_version": args.prompt_version,
            "pass2_n_samples": args.pass2_n_samples,
            "pass2_temperature": args.pass2_temperature,
            "pass2_top_p": args.pass2_top_p,
            "pass2_enable_thinking": args.pass2_enable_thinking,
            "pass2_budget_force_think": args.pass2_budget_force_think,
            "pass2_final_tokens": args.pass2_final_tokens,
            "pass2_symmetrize_xy": args.pass2_symmetrize_xy,
            "pass2_system_prompt": pass2_sys_prompt,
            "prompt_slot_style": encoder.config.prompt_slot_style,
            "seed": args.run_seed,
            "ckpt_dir": str(args.ckpt_dir),
            "producer_git_sha": args.producer_git_sha,
            "quark_revision": QUARK_REVISION,
            "quark_snapshot": snap_info,
            "dataset_manifest": manifest_info,
            "slot_token": slot_token,
            "slot_token_id": slot_token_id,
            "pass1_max_new_tokens": args.pass1_max_new_tokens,
            "pass2_max_new_tokens": args.pass2_max_new_tokens,
            "text_max_new_tokens": args.text_max_new_tokens,
            "prompt_style": prompt_style,
            "n_shuffle_seeds": args.n_shuffle_seeds,
            "items_evidence": {"path": str(items_path), "n_rows": len(item_dump), "sha256": items_sha},
            "train_summary": (
                {
                    "final_loss": train_meta.get("final_loss"),
                    "parameter_stats": train_meta.get("parameter_stats"),
                    "abc_val_metrics": train_meta.get("abc_val_metrics"),
                }
                if isinstance(train_meta, dict)
                else None
            ),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "synth_intact": syn_in,
        "synth_shuffled": syn_sh,
        "real_dev_intact": real_in,
        "real_dev_shuffled": real_sh,
        "general_retention": ret_stats,
        "text_law_knowledge": text_stats,
        "deltas": {
            "synth_intact_minus_shuffled": round(syn_in["hcpa"] - syn_sh["hcpa"], 4),
            "synth_intact_minus_shuffled_ci95": [syn_ci["ci95_low"], syn_ci["ci95_high"]],
            "real_dev_intact_minus_shuffled": round(real_in["hcpa"] - real_sh["hcpa"], 4),
            "real_dev_intact_minus_shuffled_ci95": [real_ci["ci95_low"], real_ci["ci95_high"]],
            "per_law_synth_intact_minus_shuffled": {
                law: round(syn_in["per_law_hcpa"][law]["acc"] - syn_sh["per_law_hcpa"][law]["acc"], 4)
                for law in HELDOUT_LAWS
            },
            "per_law_real_dev_intact_minus_shuffled": {
                law: round(real_in["per_law_hcpa"][law]["acc"] - real_sh["per_law_hcpa"][law]["acc"], 4)
                for law in HELDOUT_LAWS
            },
        },
        "promotion_gates": gates,
        "vram_gib": {
            "allocated_peak": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "reserved_peak": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
        },
    }
    if confirm_payload is not None:
        result["synth_confirm"] = confirm_payload
    args.out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary = {
        "label": args.label,
        "arch": args.arch,
        "seed": args.run_seed,
        "synth_hcpa": syn_in["hcpa"],
        "synth_delta": result["deltas"]["synth_intact_minus_shuffled"],
        "synth_cut": syn_in["cutoff_rate"],
        "pass1_synth_mae": (syn_in.get("pass1_ratio_accuracy") or {}).get("mean_log_ratio_mae"),
        "real_hcpa": real_in["hcpa"],
        "real_delta": result["deltas"]["real_dev_intact_minus_shuffled"],
        "invar": (syn_in["invariance_consistency"], syn_in["invariance_both_correct"]),
        "ret": ret_stats["acc"],
        "text_law": text_stats["pair_acc"],
        "gates": f"{gates['n_gates_passed']}/{gates['n_gates_total']}",
        "all_passed": gates["all_passed"],
        "vram_gib": result["vram_gib"],
        "elapsed_s": result["metadata"]["elapsed_s"],
    }
    print(f"STAGE3_EVAL_SUMMARY: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
