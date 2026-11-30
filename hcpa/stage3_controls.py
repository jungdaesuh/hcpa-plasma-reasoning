"""Stage-3A Mandatory Matched-Compute Control Battery & Unpeeked Confirmation Split Builder (A6).

Neutralizes the decoding-compute confound (`512` Stage-1 vs `768` Stage-2 vs `1280 K=1` Stage-3A)
and constructs a brand-new unpeeked synthetic `{D, E, F, G}` confirmation split (`seed=20261199`)
in a single reproducible GPU job with full shard verification and SHA-256 provenance:
  1. Unpeeked synthetic `{D, E, F, G}` confirmation split (`seed=20261199`, 48 opposing pairs +
     24 invariance pairs = 144 items; zero overlap with `seed=20261125`).
  2. Exact-Ratio Text Oracle -> Frozen Quark (`1280t K=1`, `CONCISE_SYSTEM_PROMPT`) across
     `eval_defg_synth`, `eval_defg_real_dev`, and `eval_defg_synth_confirm` (intact + 3 shuffles).
  3. Stage-2 Visual Two-Pass `w4_twopass_a7_s{101,202,303}` saved Pass-1 ratios replayed at
     `1280t K=1` (intact + 3 shuffles) on `eval_defg_synth` and `eval_defg_real_dev`.
  4. Frozen Multimodal Quark at `1280t K=1` (intact + 3 shuffles on `eval_defg_synth` and
     `eval_defg_real_dev`, with verified `apply_vision_linear_patch`).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from hcpa.eval_stage3 import (
    _apply_honest_cutoff_stats,
    _generate_with_majority_vote,
    run_length_sorted,
)
from hcpa.physics_laws import (
    HELDOUT_LAWS,
    OBSERVABLE_NAMES,
    InvariancePair,
    PairMember,
    make_irrelevant_perturbation,
    make_opposing_pair,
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
    aggregate_multi_seed_shuffled,
    build_pass2_decoupled_prompt,
    load_jsonl,
    make_matched_within_law_shuffle,
    paired_bootstrap_delta_ci95,
    resolve_default_dataset_dir,
    resolve_default_results_dir,
    resolve_image_path,
    resolve_system_prompt,
    score_opposing_and_invariance,
    validate_eval_records,
    verify_dataset_manifest,
)
from hcpa.wordings import (
    EVAL_WORDING_FAMILIES,
    format_readout_all7_trace,
    invert_ratio_text_xy,
    parse_xy_answer,
    render_prompt,
)


def build_unpeeked_synth_confirm_split(
    out_dir: Path,
    seed: int = 20261199,
    n_opposing_pairs_per_law: int = 12,
    n_invar_pairs_per_law: int = 6,
) -> Path:
    """Deterministically generate a fresh unpeeked synthetic `{D,E,F,G}` confirmation split (zero images)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "eval_defg_synth_confirm.jsonl"
    manifest_path = out_dir / "manifest.json"
    if jsonl_path.exists() and manifest_path.exists():
        return jsonl_path

    rng = np.random.default_rng(seed)
    eval_families = sorted(EVAL_WORDING_FAMILIES.keys())

    def _ser(member: PairMember, pair_id: str, pair_kind: str, fam: str) -> dict[str, Any]:
        prompt = render_prompt(member.law_id, fam, split="eval")
        return {
            "member_id": member.member_id,
            "pair_id": pair_id,
            "pair_kind": pair_kind,
            "split": "eval_confirm",
            "law_id": member.law_id,
            "target_observable": member.target_observable,
            "wording_family": fam,
            "prompt": prompt,
            "image_path": f"synthetic_no_image/{member.member_id}.png",
            "answer": member.answer,
            "log_ratio_y_over_x": round(member.log_ratio_y_over_x, 6),
            "state_x_norm": [round(float(v), 6) for v in member.state_x.as_normalized_vector()],
            "state_y_norm": [round(float(v), 6) for v in member.state_y.as_normalized_vector()],
            "state_x_phys": [round(float(v), 6) for v in member.state_x.as_vector()],
            "state_y_phys": [round(float(v), 6) for v in member.state_y.as_vector()],
        }

    records: list[dict[str, Any]] = []
    for law_id in HELDOUT_LAWS:
        for k in range(n_opposing_pairs_per_law):
            pair = make_opposing_pair(law_id, rng, f"cf_syn_{law_id[0]}_{k:02d}")
            fam = eval_families[k % len(eval_families)]
            records.append(_ser(pair.member_a, pair.pair_id, "opposing_pair", fam))
            records.append(_ser(pair.member_b, pair.pair_id, "opposing_pair", fam))
        for k in range(n_invar_pairs_per_law):
            base_pair = make_opposing_pair(law_id, rng, f"cf_inv_src_{law_id[0]}_{k:02d}")
            src_member = base_pair.member_a if (k % 2 == 0) else base_pair.member_b
            inv: InvariancePair = make_irrelevant_perturbation(src_member, rng, f"cf_inv_{law_id[0]}_{k:02d}")
            fam = eval_families[(k + 1) % len(eval_families)]
            r0 = _ser(inv.original, inv.pair_id, "invariance_pair", fam)
            r1 = _ser(inv.perturbed, inv.pair_id, "invariance_pair", fam)
            r0["perturbed_vars"] = list(inv.perturbed_vars)
            r1["perturbed_vars"] = list(inv.perturbed_vars)
            records.append(r0)
            records.append(r1)

    validate_eval_records(records, "synth_confirm", out_dir, require_images=False)
    tmp_jsonl = jsonl_path.with_suffix(".jsonl.tmp")
    tmp_jsonl.write_text("\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n", encoding="utf-8")
    os.replace(tmp_jsonl, jsonl_path)
    manifest = {
        "seed": seed,
        "counts": {"eval_defg_synth_confirm_items": len(records)},
        "provenance": {"sealed_mast_touched": False, "synthetic_only": True},
        "sha256": {jsonl_path.name: sha256_file(jsonl_path)},
    }
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return jsonl_path


def format_control_budget_tag(
    max_new_tokens: int,
    n_samples: int = 1,
    temperature: float = 0.0,
    budget_force_think: int = 0,
    final_tokens: int = 256,
    symmetrize_xy: bool = False,
) -> str:
    """Format decoding compute budget string matching `stage3_report._decode_budget_tag`."""
    t_part = f"bfThink({budget_force_think}+{final_tokens})" if budget_force_think > 0 else f"{max_new_tokens}t"
    k_part = f"K={n_samples}(T={temperature:g})" if n_samples > 1 else "K=1"
    sym_part = " symXY" if symmetrize_xy else ""
    return f"{t_part} {k_part}{sym_part}"


def _eval_ratio_texts_with_shuffles(
    model: Any,
    processor: Any,
    records: list[dict[str, Any]],
    ratio_texts: list[str],
    max_new_tokens: int,
    batch_size: int,
    shuffle_seeds: list[int],
    *,
    suite_name: str = "synth",
    pass2_system_prompt: str | None = CONCISE_SYSTEM_PROMPT,
    pass2_budget_force_think: int = 0,
    pass2_final_tokens: int = 256,
    pass2_n_samples: int = 1,
    pass2_temperature: float = 0.0,
    pass2_top_p: float = 0.9,
    pass2_symmetrize_xy: bool = False,
    prompt_version: str = "v1",
    item_dump: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    law_keys = [(str(r["law_id"]),) for r in records]
    n = len(records)
    use_bf_think = pass2_budget_force_think > 0
    require_closed_think = use_bf_think

    def _run(
        cur_ratios: list[str],
        condition: str,
        perm: list[int] | None = None,
        sh_seed: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, int]]:
        prompts = [
            build_pass2_decoupled_prompt(rec["prompt"], rt, prompt_version=prompt_version)
            for rec, rt in zip(records, cur_ratios)
        ]
        inv_prompts = (
            [
                build_pass2_decoupled_prompt(
                    rec["prompt"], invert_ratio_text_xy(rt), prompt_version=prompt_version
                )
                for rec, rt in zip(records, cur_ratios)
            ]
            if pass2_symmetrize_xy
            else None
        )

        def _make_call(target_prompts: list[str]):
            def _call(temperature: float, top_p: float, seed: int | None) -> list[GenerationResult]:
                def _inner(sp: list[str]) -> list[GenerationResult]:
                    if use_bf_think:
                        return generate_batch_budget_forced_think(
                            model,
                            processor,
                            sp,
                            think_max_new_tokens=pass2_budget_force_think,
                            final_max_new_tokens=pass2_final_tokens,
                            batch_size=batch_size,
                            system_prompt=pass2_system_prompt,
                            temperature=temperature,
                            top_p=top_p,
                            seed=seed,
                        )
                    return generate_batch(
                        model,
                        processor,
                        sp,
                        images=None,
                        enable_thinking=False,
                        max_new_tokens=max_new_tokens,
                        batch_size=batch_size,
                        system_prompt=pass2_system_prompt,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                    )

                return run_length_sorted(target_prompts, law_keys, _inner)

            return _call

        mv = _generate_with_majority_vote(
            _make_call(prompts),
            n_items=n,
            n_samples=pass2_n_samples,
            temperature=pass2_temperature,
            top_p=pass2_top_p,
            require_closed_think=require_closed_think,
            inv_gen_fn=(_make_call(inv_prompts) if inv_prompts is not None else None),
            symmetrize_xy=pass2_symmetrize_xy,
        )
        stats, hits, _ = score_opposing_and_invariance(
            records, mv.preds, mv.per_item_any_cut, mv.tok_counts, fc_results=None
        )
        _apply_honest_cutoff_stats(stats, mv)
        if item_dump is not None:
            for i, (rec, rt) in enumerate(zip(records, cur_ratios)):
                row: dict[str, Any] = {
                    "suite": suite_name,
                    "condition": condition,
                    "member_id": rec["member_id"],
                    "pair_id": rec["pair_id"],
                    "pair_kind": rec["pair_kind"],
                    "law_id": rec["law_id"],
                    "wording_family": rec["wording_family"],
                    "answer": rec["answer"],
                    "pass1_text": rt,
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
        return stats, hits

    in_st, in_hits = _run(ratio_texts, condition="intact")
    sh_stats, sh_hits, sh_metas = [], [], []
    for s_idx, sh_seed in enumerate(shuffle_seeds):
        perm, sh_meta = make_matched_within_law_shuffle(records, random.Random(sh_seed))
        st_s, h_s = _run([ratio_texts[j] for j in perm], condition=f"shuffled_s{s_idx}", perm=perm, sh_seed=sh_seed)
        sh_stats.append(st_s)
        sh_hits.append(h_s)
        sh_metas.append(sh_meta)
    sh_agg, mean_sh_hits, _ = aggregate_multi_seed_shuffled(
        sh_stats, sh_hits, [{} for _ in sh_stats], shuffle_seeds, sh_metas
    )
    ci = paired_bootstrap_delta_ci95(in_hits, mean_sh_hits, seed=shuffle_seeds[0])
    return in_st, sh_agg, ci


def _eval_frozen_multimodal_split(
    model: Any,
    processor: Any,
    records: list[dict[str, Any]],
    data_dir: Path,
    max_new_tokens: int,
    batch_size: int,
    shuffle_seeds: list[int],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    imgs = [Image.open(resolve_image_path(r["image_path"], data_dir)).convert("RGB") for r in records]
    prompts = [r["prompt"] for r in records]
    order = sorted(range(len(records)), key=lambda i: (str(records[i]["law_id"]), len(prompts[i])))
    inv_order = [0] * len(records)
    for pos, orig_i in enumerate(order):
        inv_order[orig_i] = pos

    def _run(cur_imgs: list[Image.Image]) -> tuple[dict[str, Any], dict[str, int]]:
        sp = [prompts[i] for i in order]
        si = [cur_imgs[i] for i in order]
        res_s = generate_batch(
            model,
            processor,
            sp,
            images=si,
            enable_thinking=False,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            system_prompt=CONCISE_SYSTEM_PROMPT,
        )
        res = [res_s[inv_order[i]] for i in range(len(records))]
        preds = [parse_xy_answer(r.text) for r in res]
        cuts = [bool(r.hit_max_tokens) for r in res]
        toks = [int(r.new_tokens) for r in res]
        stats, hits, _ = score_opposing_and_invariance(records, preds, cuts, toks, fc_results=None)
        return stats, hits

    in_st, in_hits = _run(imgs)
    sh_stats, sh_hits, sh_metas = [], [], []
    for sh_seed in shuffle_seeds:
        perm, sh_meta = make_matched_within_law_shuffle(records, random.Random(sh_seed))
        st_s, h_s = _run([imgs[j] for j in perm])
        sh_stats.append(st_s)
        sh_hits.append(h_s)
        sh_metas.append(sh_meta)
    sh_agg, mean_sh_hits, _ = aggregate_multi_seed_shuffled(
        sh_stats, sh_hits, [{} for _ in sh_stats], shuffle_seeds, sh_metas
    )
    ci = paired_bootstrap_delta_ci95(in_hits, mean_sh_hits, seed=shuffle_seeds[0])
    return in_st, sh_agg, ci


def _exact_ratio_texts(records: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for rec in records:
        x_p, y_p = rec["state_x_phys"], rec["state_y_phys"]
        ratios = {nm: float(y_p[i]) / max(float(x_p[i]), 1e-12) for i, nm in enumerate(OBSERVABLE_NAMES)}
        out.append(format_readout_all7_trace(ratios))
    return out


def _saved_pass1_ratio_texts(records: list[dict[str, Any]], items_jsonl: Path, suite: str) -> list[str]:
    p1_map: dict[str, str] = {}
    for ln in items_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if row.get("suite") == suite and row.get("condition") == "intact":
            p1_map[row["member_id"]] = str(row["pass1_text"])
    return [p1_map[rec["member_id"]].strip() for rec in records]


def _write_controls_atomic(out_path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist matched-control JSON so timeouts never lose completed controls."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)


def _load_existing_controls_preserving_other_budgets(
    out_path: Path,
    max_new_tokens: int,
    budget_tag: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load `(matching_budget_controls, preserved_other_budget_controls)` so resume never clobbers prior budgets (R-18)."""
    if not out_path.exists():
        return {}, {}
    try:
        prev = json.loads(out_path.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}
    if prev.get("quark_revision") != QUARK_REVISION:
        return {}, {}
    want_budget = budget_tag or f"{max_new_tokens}t K=1"
    matched: dict[str, Any] = {}
    preserved: dict[str, Any] = {}
    for key, val in (prev.get("controls") or {}).items():
        if not isinstance(val, dict):
            continue
        if val.get("budget") == want_budget:
            matched[str(key)] = val
        else:
            preserved[str(key)] = val
    return matched, preserved


def _load_resumable_controls(
    out_path: Path,
    max_new_tokens: int,
    budget_tag: str | None = None,
) -> dict[str, Any]:
    """Load completed controls from an existing partial output file if revision and budget match."""
    matched, _preserved = _load_existing_controls_preserving_other_budgets(
        out_path, max_new_tokens, budget_tag=budget_tag
    )
    return matched


def _write_control_items(out_path: Path, ctrl_key: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    items_path = out_path.with_name(f"{out_path.stem}.{ctrl_key}.items.jsonl")
    items_path.parent.mkdir(parents=True, exist_ok=True)
    with open(items_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return {
        "path": str(items_path),
        "n_rows": len(rows),
        "sha256": sha256_file(items_path),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run mandatory A6 Stage-3A matched-compute control battery.")
    p.add_argument("--quark-dir", type=Path, default=resolve_quark_dir(None))
    p.add_argument("--data-dir", type=Path, default=resolve_default_dataset_dir())
    p.add_argument("--confirm-dir", type=Path, default=None)
    p.add_argument("--confirm-seed", type=int, default=20261199)
    p.add_argument("--results-dir", type=Path, default=resolve_default_results_dir())
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--max-new-tokens", type=int, default=1280)
    p.add_argument("--pass2-budget-force-think", type=int, default=0)
    p.add_argument("--pass2-final-tokens", type=int, default=256)
    p.add_argument("--pass2-n-samples", type=int, default=1)
    p.add_argument("--pass2-temperature", type=float, default=0.0)
    p.add_argument("--pass2-top-p", type=float, default=0.9)
    p.add_argument("--pass2-symmetrize-xy", action="store_true", default=False)
    p.add_argument("--pass2-system-prompt", type=str, default=None)
    p.add_argument("--prompt-version", type=str, default="v1", choices=["v1", "v2"])
    p.add_argument("--control-suffix", type=str, default=None, help="Optional control key suffix (e.g. 'h16'); defaults to max_new_tokens.")
    p.add_argument("--only-controls", type=str, default=None, help="Comma-separated base control names to run (exact_ratio_text_oracle,stage2_w4_twopass_s101,...).")
    p.add_argument("--only-splits", type=str, default="synth,real_dev,confirm", help="Comma-separated splits to run per control (synth,real_dev,confirm).")
    p.add_argument("--producer-git-sha", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=72)
    p.add_argument("--mm-batch-size", type=int, default=24)
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--n-shuffle-seeds", type=int, default=3)
    p.add_argument("--skip-multimodal", action="store_true", default=False)
    p.add_argument("--skip-verify-shards", action="store_true", default=False)
    p.add_argument("--no-resume", action="store_true", default=False, help="Recompute all controls instead of resuming partial output.")
    args = p.parse_args()

    t0 = time.perf_counter()
    only_splits = {s.strip() for s in args.only_splits.split(",") if s.strip()}
    only_controls = (
        {c.strip() for c in args.only_controls.split(",") if c.strip()}
        if args.only_controls
        else None
    )
    budget_tag = format_control_budget_tag(
        max_new_tokens=args.max_new_tokens,
        n_samples=args.pass2_n_samples,
        temperature=args.pass2_temperature,
        budget_force_think=args.pass2_budget_force_think,
        final_tokens=args.pass2_final_tokens,
        symmetrize_xy=args.pass2_symmetrize_xy,
    )
    key_suffix = args.control_suffix or str(args.max_new_tokens)
    if args.pass2_system_prompt is not None:
        pass2_sys_prompt, _ = resolve_system_prompt(args.pass2_system_prompt, "concise")
    elif args.pass2_budget_force_think > 0:
        pass2_sys_prompt = None
    else:
        pass2_sys_prompt = CONCISE_SYSTEM_PROMPT

    confirm_dir = args.confirm_dir or (args.data_dir.parent / f"dataset_confirm_{args.confirm_seed}")
    confirm_jsonl = build_unpeeked_synth_confirm_split(confirm_dir, seed=args.confirm_seed)
    confirm_recs = load_jsonl(confirm_jsonl)

    manifest_info = verify_dataset_manifest(args.data_dir)
    synth_recs = load_jsonl(args.data_dir / "eval_defg_synth.jsonl")
    real_recs = load_jsonl(args.data_dir / "eval_defg_real_dev.jsonl")
    validate_eval_records(synth_recs, "synth", args.data_dir, require_images=not args.skip_multimodal)
    validate_eval_records(real_recs, "real_dev", args.data_dir, require_images=not args.skip_multimodal)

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

    out_path = args.out_json or (args.results_dir / "stage3_matched_controls.json")
    if args.no_resume:
        controls: dict[str, Any] = {}
        preserved_other_budgets: dict[str, Any] = {}
    else:
        controls, preserved_other_budgets = _load_existing_controls_preserving_other_budgets(
            out_path, args.max_new_tokens, budget_tag=budget_tag
        )
    if controls:
        print(f"CONTROL_RESUME loaded {len(controls)} completed controls from {out_path}: {sorted(controls)}", flush=True)

    confirm_meta = {
        "path": str(confirm_jsonl),
        "sha256": sha256_file(confirm_jsonl),
        "seed": args.confirm_seed,
        "n_items": len(confirm_recs),
    }

    def _checkpoint_payload() -> dict[str, Any]:
        merged_controls = dict(preserved_other_budgets)
        merged_controls.update(controls)
        payload = {
            "schema_version": "hcpa_stage3_matched_controls_v1",
            "producer_git_sha": args.producer_git_sha,
            "prompt_version": args.prompt_version,
            "budget": budget_tag,
            "pass2_config": {
                "max_new_tokens": args.max_new_tokens,
                "budget_force_think": args.pass2_budget_force_think,
                "final_tokens": args.pass2_final_tokens,
                "n_samples": args.pass2_n_samples,
                "temperature": args.pass2_temperature,
                "top_p": args.pass2_top_p,
                "symmetrize_xy": args.pass2_symmetrize_xy,
                "system_prompt": pass2_sys_prompt,
                "prompt_version": args.prompt_version,
            },
            "quark_revision": QUARK_REVISION,
            "quark_snapshot": snap_info,
            "dataset_manifest": manifest_info,
            "confirm_split": confirm_meta,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "controls": merged_controls,
        }
        _write_controls_atomic(out_path, payload)
        return payload

    def _want(base_name: str) -> bool:
        return only_controls is None or base_name in only_controls

    torch.cuda.reset_peak_memory_stats()
    model, processor = load_quark(args.quark_dir, apply_speed_fix=not args.skip_multimodal)
    syn_seeds = [args.seed + 101 * k for k in range(args.n_shuffle_seeds)]
    real_seeds = [args.seed + 1009 + 101 * k for k in range(args.n_shuffle_seeds)]
    conf_seeds = [args.seed + 3001 + 101 * k for k in range(args.n_shuffle_seeds)]

    p2_kw: dict[str, Any] = {
        "pass2_system_prompt": pass2_sys_prompt,
        "pass2_budget_force_think": args.pass2_budget_force_think,
        "pass2_final_tokens": args.pass2_final_tokens,
        "pass2_n_samples": args.pass2_n_samples,
        "pass2_temperature": args.pass2_temperature,
        "pass2_top_p": args.pass2_top_p,
        "pass2_symmetrize_xy": args.pass2_symmetrize_xy,
        "prompt_version": args.prompt_version,
    }

    # 1. Exact-Ratio Text Oracle -> Frozen Quark
    or_key = f"exact_ratio_text_oracle_{key_suffix}"
    if _want("exact_ratio_text_oracle") and or_key not in controls:
        or_items: list[dict[str, Any]] = []
        or_entry: dict[str, Any] = {"budget": budget_tag}
        if "synth" in only_splits:
            or_syn_in, or_syn_sh, or_syn_ci = _eval_ratio_texts_with_shuffles(
                model, processor, synth_recs, _exact_ratio_texts(synth_recs),
                args.max_new_tokens, args.batch_size, syn_seeds,
                suite_name="synth", item_dump=or_items, **p2_kw,
            )
            or_entry.update(
                {
                    "synth_intact": or_syn_in,
                    "synth_shuffled": or_syn_sh,
                    "synth_delta_ci95": [or_syn_ci["ci95_low"], or_syn_ci["ci95_high"]],
                }
            )
        if "real_dev" in only_splits:
            or_real_in, or_real_sh, or_real_ci = _eval_ratio_texts_with_shuffles(
                model, processor, real_recs, _exact_ratio_texts(real_recs),
                args.max_new_tokens, args.batch_size, real_seeds,
                suite_name="real_dev", item_dump=or_items, **p2_kw,
            )
            or_entry.update(
                {
                    "real_dev_intact": or_real_in,
                    "real_dev_shuffled": or_real_sh,
                    "real_dev_delta_ci95": [or_real_ci["ci95_low"], or_real_ci["ci95_high"]],
                }
            )
        if "confirm" in only_splits:
            or_conf_in, or_conf_sh, or_conf_ci = _eval_ratio_texts_with_shuffles(
                model, processor, confirm_recs, _exact_ratio_texts(confirm_recs),
                args.max_new_tokens, args.batch_size, conf_seeds,
                suite_name="synth_confirm", item_dump=or_items, **p2_kw,
            )
            or_entry.update(
                {
                    "synth_confirm_intact": or_conf_in,
                    "synth_confirm_shuffled": or_conf_sh,
                    "synth_confirm_delta_ci95": [or_conf_ci["ci95_low"], or_conf_ci["ci95_high"]],
                }
            )
        or_entry["items_evidence"] = _write_control_items(out_path, or_key, or_items)
        controls[or_key] = or_entry
        _checkpoint_payload()
        print(
            f"CONTROL_DONE {or_key}: synth={(or_entry.get('synth_intact') or {}).get('hcpa')} "
            f"real={(or_entry.get('real_dev_intact') or {}).get('hcpa')} "
            f"confirm={(or_entry.get('synth_confirm_intact') or {}).get('hcpa')}",
            flush=True,
        )

    # 2. Stage-2 Visual Two-Pass w4_twopass_a7_s{101,202,303} Pass-1 replayed at matched Pass-2 budget
    for seed_tag in ("s101", "s202", "s303"):
        base_name = f"stage2_w4_twopass_{seed_tag}"
        ctrl_key = f"{base_name}_{key_suffix}"
        if not _want(base_name) or ctrl_key in controls:
            continue
        items_path = args.results_dir / f"eval_w4_twopass_a7_{seed_tag}.items.jsonl"
        if not items_path.exists():
            continue
        c_items: list[dict[str, Any]] = []
        c_entry: dict[str, Any] = {
            "budget": budget_tag,
            "source_items_jsonl": str(items_path),
            "source_items_sha256": sha256_file(items_path),
        }
        if "synth" in only_splits:
            s_in, s_sh, s_ci = _eval_ratio_texts_with_shuffles(
                model, processor, synth_recs, _saved_pass1_ratio_texts(synth_recs, items_path, "synth"),
                args.max_new_tokens, args.batch_size, syn_seeds,
                suite_name="synth", item_dump=c_items, **p2_kw,
            )
            c_entry.update(
                {
                    "synth_intact": s_in,
                    "synth_shuffled": s_sh,
                    "synth_delta_ci95": [s_ci["ci95_low"], s_ci["ci95_high"]],
                }
            )
        if "real_dev" in only_splits:
            r_in, r_sh, r_ci = _eval_ratio_texts_with_shuffles(
                model, processor, real_recs, _saved_pass1_ratio_texts(real_recs, items_path, "real_dev"),
                args.max_new_tokens, args.batch_size, real_seeds,
                suite_name="real_dev", item_dump=c_items, **p2_kw,
            )
            c_entry.update(
                {
                    "real_dev_intact": r_in,
                    "real_dev_shuffled": r_sh,
                    "real_dev_delta_ci95": [r_ci["ci95_low"], r_ci["ci95_high"]],
                }
            )
        c_entry["items_evidence"] = _write_control_items(out_path, ctrl_key, c_items)
        controls[ctrl_key] = c_entry
        _checkpoint_payload()
        print(
            f"CONTROL_DONE {ctrl_key}: synth={(c_entry.get('synth_intact') or {}).get('hcpa')} "
            f"real={(c_entry.get('real_dev_intact') or {}).get('hcpa')}",
            flush=True,
        )

    # 3. Frozen Multimodal Quark at 1280t K=1 (neutralizes Stage-1 512t cutoff confound!)
    fm_key = f"frozen_multimodal_quark_{key_suffix}"
    if not args.skip_multimodal and _want("frozen_multimodal_quark") and fm_key not in controls:
        fm_syn_in, fm_syn_sh, fm_syn_ci = _eval_frozen_multimodal_split(
            model, processor, synth_recs, args.data_dir, args.max_new_tokens, args.mm_batch_size, syn_seeds
        )
        fm_real_in, fm_real_sh, fm_real_ci = _eval_frozen_multimodal_split(
            model, processor, real_recs, args.data_dir, args.max_new_tokens, args.mm_batch_size, real_seeds
        )
        controls[fm_key] = {
            "budget": budget_tag,
            "synth_intact": fm_syn_in,
            "synth_shuffled": fm_syn_sh,
            "synth_delta_ci95": [fm_syn_ci["ci95_low"], fm_syn_ci["ci95_high"]],
            "real_dev_intact": fm_real_in,
            "real_dev_shuffled": fm_real_sh,
            "real_dev_delta_ci95": [fm_real_ci["ci95_low"], fm_real_ci["ci95_high"]],
        }
        _checkpoint_payload()
        print(
            f"CONTROL_DONE {fm_key}: synth={fm_syn_in['hcpa']} (cut={fm_syn_in['cutoff_rate']}) real={fm_real_in['hcpa']}",
            flush=True,
        )

    payload = _checkpoint_payload()
    print(f"STAGE3_CONTROLS_DONE: out={out_path} elapsed_s={payload['elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
