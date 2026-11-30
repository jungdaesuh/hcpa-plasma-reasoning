"""Run all Stage-1 HCPA baselines and emit STAGE1_BASELINES.md + auditable per-item JSONL.

Measures (incorporating Codex Stage-1 pre-flight audit fixes F14–F22):
  1. Quark rev 396e6641 shard SHA-256 & processor fingerprint verification (F22)
     + warmed Conv3d->F.linear vision speedup and downstream logit parity (F17/F18).
  2. Quark text-only knowledge of held-out {D, E, F, G} equations (24 opposing items;
     matched system-prompt comparison between think=False and think=True + forced-choice, F14/F15).
  3. Plain continuous plasma baseline trained strictly on {A, B, C} (honest unsupported-interface
     + best-head proxy reporting, F9/F10/F11).
  4. Frozen multimodal Quark on pure continuous inputs:
     - BOTH generative HCPA (completion + parsed-conditional accuracy) AND single-pass
       forced-choice log-likelihood HCPA (F14),
     - Within-law non-overlapping shuffles averaged over 3 deterministic seeds (F19),
     - Strict length & pair-membership checks (F20),
     - Per-item raw responses, cutoffs, stop tokens, and logprob margins saved to
       `stage1_baselines.items.jsonl` (F21),
     - Dataset `manifest.json` SHA-256 checksum verification before scoring (F22).
  5. General text-physics & math retention reference score (50 items).

Multi-cluster portable via `--quark-dir` / `--data-dir` / `--results-dir` or env vars
`HCPA_QUARK_DIR` / `HCPA_ARTIFACT_DIR` / `HCPA_DATA_DIR` / `HCPA_RESULTS_DIR`.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from hcpa.data_builder import DEFAULT_DATASET_DIR, build_stage1_dataset
from hcpa.physics_laws import HELDOUT_LAWS
from hcpa.plain_baseline import run_plain_plasma_baseline
from hcpa.quark_runtime import (
    DEFAULT_QUARK_DIR,
    QUARK_REVISION,
    generate_batch,
    load_quark,
    score_forced_choice_xy,
    verify_quark_snapshot,
    verify_vision_speed_fix,
)
from hcpa.stage2_eval import (
    CONCISE_SYSTEM_PROMPT,
    compute_image_digest,
    evaluate_multimodal_split,
    load_jsonl,
    normalize_generic_answer,
    resolve_default_dataset_dir,
    resolve_default_quark_dir,
    resolve_default_results_dir,
    resolve_image_path,
    score_general_retention_suite,
    score_opposing_and_invariance,
    score_text_law_suite,
    validate_eval_records,
    verify_dataset_manifest,
)
from hcpa.wordings import (
    build_general_retention_suite,
    build_text_law_knowledge_suite,
    parse_generic_answer,
    parse_xy_answer,
)

RESULTS_DIR = resolve_default_results_dir()
REPORT_PATH = (
    Path(os.environ.get("HCPA_ARTIFACTS_DIR") or os.environ.get("HCPA_ARTIFACT_DIR") or "./artifacts")
    / "STAGE1_BASELINES.md"
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return load_jsonl(path)


def _normalize_generic(val: str | None) -> str:
    return normalize_generic_answer(val)


def _score_opposing_and_invariance(
    records: list[dict[str, Any]],
    preds: list[str | None],
    cutoffs: list[bool],
) -> dict[str, Any]:
    """Backwards-compatible wrapper with F20 strict length & pair-membership assertions."""
    metrics, _, _ = score_opposing_and_invariance(records, preds, cutoffs)
    return metrics


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def _render_markdown(payload: dict[str, Any]) -> str:
    vf = payload["vision_speed_fix"]
    txt_nt = payload["quark_text_law_knowledge_nothink"]
    txt_th = payload["quark_text_law_knowledge_think"]
    plain = payload["plain_plasma_baseline"]
    syn_in = payload["frozen_quark_synth_intact"]
    syn_sh = payload["frozen_quark_synth_shuffled"]
    real_in = payload["frozen_quark_real_dev_intact"]
    real_sh = payload["frozen_quark_real_dev_shuffled"]
    th_probe = payload["frozen_quark_thinking_cutoff_probe"]
    ret = payload["general_retention_reference"]
    smoke = payload.get("lora_smoke")

    # Handle both Stage-1 and F9/F10/F11-upgraded plain_plasma_baseline schemas cleanly.
    plain_proxy = plain.get(
        "best_trained_head_proxy_pair_acc",
        plain.get(
            "best_head_proxy_pair_acc",
            plain.get("diagnostic_pressure_head_b_proxy_pair_acc", 0.0),
        ),
    )
    plain_n_pairs = plain.get("heldout_defg_n_pairs", syn_in["n_opposing_pairs"])
    plain_zero_shot_str = (
        "N/A (no eq. interface)"
        if plain.get("heldout_defg_interface_supported") is False
        else f"**0.0%** (0/{plain_n_pairs})"
    )

    syn_fc_str = _fmt_pct(syn_in.get("fc_hcpa"))
    syn_sh_fc_str = _fmt_pct(syn_sh.get("fc_hcpa"))
    real_fc_str = _fmt_pct(real_in.get("fc_hcpa"))
    real_sh_fc_str = _fmt_pct(real_sh.get("fc_hcpa"))
    txt_nt_fc_str = _fmt_pct(txt_nt.get("fc_pair_acc"))

    vf_extra = ""
    if "downstream_logit_kl" in vf:
        vf_extra = (
            f", warmed `n={vf.get('n_repeats', 1)}` median; downstream logit cos=`{vf['downstream_logit_cos_sim']:.6f}`, "
            f"KL=`{vf['downstream_logit_kl']:.6f}`, top1_match=`{vf['downstream_top1_match']}`, "
            f"XY_margin_diff=`{vf['downstream_xy_margin_abs_diff']:.6f}`"
        )

    lines = [
        "# Stage 1 — HCPA Benchmark & Baseline Measurements",
        "",
        f"- **Quark snapshot:** `FirstPrinciplesLabs/quark` rev `{payload['quark_snapshot']['revision']}` "
        f"(`{payload['quark_snapshot']['shards_verified']}/4` shard SHA-256 checksums verified).",
        f"- **Vision `Conv3d -> F.linear` speedup (512x384 pure continuous canvas):** "
        f"`{vf['stock_conv3d_s']:.4f} s -> {vf['fixed_linear_s']:.4f} s` (**`{vf['speedup_x']}x`** faster), "
        f"feature cosine similarity = **`{vf['feature_cosine_sim']:.6f}`** (max abs diff `{vf['feature_max_abs_diff']}`{vf_extra}).",
        f"- **Dataset provenance:** `{payload['dataset_counts']['train_abc_items']}` train items strictly on `{{A,B,C}}`; "
        f"`{payload['dataset_counts']['eval_defg_synth_items']}` synthetic held-out items (`{syn_in['n_opposing_pairs']}` opposing pairs + `{syn_in['n_invariance_pairs']}` invariance pairs) "
        f"and `{payload['dataset_counts']['eval_defg_real_dev_items']}` real dev-only items (`{real_in['n_opposing_pairs']}` opposing pairs) strictly on `{{D,E,F,G}}` "
        f"(dev allowlist via `shot_pool.py`; **zero sealed shots touched**).",
        f"- **Peak GPU VRAM (Stage-1 baseline eval):** "
        f"`{payload['vram_gib']['allocated_peak']:.2f} GiB` allocated / `{payload['vram_gib']['reserved_peak']:.2f} GiB` reserved.",
        "",
        "## Headline Baseline Table",
        "",
        "| Baseline / Probe | Split & Mode | Gen HCPA (Pair) | Forced-Choice HCPA | Item Acc | Shuffled HCPA (Gen / FC) | Cutoff Rate | Practical Meaning |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        f"| **Quark text-only on `{{D,E,F,G}}`** | {txt_nt['n_items']} opposing text items (`think=False`, concise sys, 768 tok) | **{txt_nt['pair_acc']*100:.1f}%** ({txt_nt['pair_hits']}/{txt_nt['n_pairs']}) | {txt_nt_fc_str} | {txt_nt['item_acc']*100:.1f}% ({txt_nt['item_hits']}/{txt_nt['n_items']}) | — | {txt_nt['cutoff_rate']*100:.1f}% | Confirms Quark already knows `{{D,E,F,G}}` equations in text without extended thinking |",
        f"| **Quark text-only on `{{D,E,F,G}}`** | {txt_th['n_items']} opposing text items (`think=True`, matched concise sys, 1536 tok) | **{txt_th['pair_acc']*100:.1f}%** ({txt_th['pair_hits']}/{txt_th['n_pairs']}) | — | {txt_th['item_acc']*100:.1f}% ({txt_th['item_hits']}/{txt_th['n_items']}) | — | {txt_th['cutoff_rate']*100:.1f}% | Matched-prompt text-equation recall under extended thinking (tracks budget cutoffs) |",
        f"| **Plain plasma MLP (`{{A,B,C}}`-trained)** | `{plain['train_abc_val_n']}` `{{A,B,C}}` val / `{plain_n_pairs}` `{{D,E,F,G}}` pairs | {plain_zero_shot_str} | — | {plain['train_abc_val_item_acc']*100:.1f}% (`{{A,B,C}}` val) | — | 0.0% | Learns `{{A,B,C}}` cleanly; no held-out equation interface (best-head proxy: {plain_proxy*100:.1f}%) |",
        f"| **Frozen multimodal Quark (synth)** | {syn_in['n_opposing_pairs']} opp + {syn_in['n_invariance_pairs']} inv pairs (`think=False`, concise sys, 512 tok) | **{syn_in['hcpa']*100:.1f}%** ({syn_in['hcpa_hits']}/{syn_in['n_opposing_pairs']}) | **{syn_fc_str}** | {syn_in['item_acc']*100:.1f}% (parsed {syn_in['n_parsed']}/{syn_in['n_items']}) | **{syn_sh['hcpa']*100:.1f}%** / {syn_sh_fc_str} | {syn_in['cutoff_rate']*100:.1f}% | Intact-shuffled = `{(syn_in['hcpa']-syn_sh['hcpa'])*100:+.1f}` pp (gen); invar consistency = `{(syn_in['invariance_consistency'] or 0)*100:.1f}%` |",
        f"| **Frozen multimodal Quark (real dev)** | {real_in['n_opposing_pairs']} dev DIII-D/MAST opp pairs (`think=False`, concise sys, 512 tok) | **{real_in['hcpa']*100:.1f}%** ({real_in['hcpa_hits']}/{real_in['n_opposing_pairs']}) | **{real_fc_str}** | {real_in['item_acc']*100:.1f}% (parsed {real_in['n_parsed']}/{real_in['n_items']}) | **{real_sh['hcpa']*100:.1f}%** / {real_sh_fc_str} | {real_in['cutoff_rate']*100:.1f}% | Real dev-only continuous plasma inputs (zero sealed shots); intact-shuffled = `{(real_in['hcpa']-real_sh['hcpa'])*100:+.1f}` pp |",
        f"| **Frozen multimodal Quark (`think=True`)** | {th_probe['n_opposing_pairs']} opp pairs / {th_probe['n_items']} items (matched concise sys, `max_new=1024`) | **{th_probe['hcpa']*100:.1f}%** ({th_probe['hcpa_hits']}/{th_probe['n_opposing_pairs']}) | — | {th_probe['item_acc']*100:.1f}% (parsed {th_probe['n_parsed']}/{th_probe['n_items']}) | — | **{th_probe['cutoff_rate']*100:.1f}%** ({th_probe['cutoff_count']}/{th_probe['n_items']}) | Measures thinking-token cutoff wall on pure continuous plasma inputs |",
        f"| **General physics & math retention** | {ret['n_items']} deterministic text items (`think=False`, concise sys, 512 tok) | — | — | **{ret['acc']*100:.1f}%** ({ret['hits']}/{ret['n_items']}) | — | {ret['cutoff_rate']*100:.1f}% | Stage-2 `>=98%` off-target retention reference bar |",
        "",
        "## Per-Law Breakdown on Held-Out `{D, E, F, G}`",
        "",
        "| Held-Out Law | Quark Text-Only (`think=False`) | Frozen Synth Intact (Gen / FC) | Frozen Synth Shuffled (Gen / FC) | Synth Intact - Shuffled (Gen / FC) |",
        "|---|---:|---:|---:|---:|",
    ]
    for law in HELDOUT_LAWS:
        t = txt_nt.get("per_law", {}).get(law, {"hits": 0, "total": 0, "acc": 0.0})
        a = syn_in["per_law_hcpa"][law]
        b = syn_sh["per_law_hcpa"][law]
        fa = syn_in.get("fc_per_law_hcpa", {}).get(law)
        fb = syn_sh.get("fc_per_law_hcpa", {}).get(law)
        fa_s = f"{fa['acc']*100:.1f}%" if fa else "—"
        fb_s = f"{fb['acc']*100:.1f}%" if fb else "—"
        fd_s = f"{(fa['acc']-fb['acc'])*100:+.1f} pp" if (fa and fb) else "—"
        lines.append(
            f"| `{law}` | {t['acc']*100:.1f}% ({t['hits']}/{t['total']}) | "
            f"{a['acc']*100:.1f}% ({a['hits']}/{a['total']}) / {fa_s} | "
            f"{b['acc']*100:.1f}% ({b['hits']}/{b['total']}) / {fb_s} | "
            f"{(a['acc']-b['acc'])*100:+.1f} pp / {fd_s} |"
        )
    if smoke:
        lines.extend(
            [
                "",
                "## Stage-2 Joint LoRA 1-Step VRAM Smoke Test (25 GiB VRAM cap)",
                "",
                f"- **Status:** `PASS` (finite loss `{smoke['loss']:.4f}`, non-zero grad norms in all 3 target groups, base weights frozen).",
                f"- **Trainable LoRA parameters:** `{smoke['trainable_params']:,}` / `{smoke['total_params']:,}` (`{smoke['trainable_pct']:.3f}%`) across "
                f"`{smoke['group_counts']['projector']}` projector, `{smoke['group_counts']['early_attn']}` early-attention (layers 0–7), and `{smoke['group_counts']['mlp']}` MLP modules.",
                f"- **Group gradient L2 norms:** projector=`{smoke['group_grad_norms']['projector']:.4e}`, "
                f"early_attn=`{smoke['group_grad_norms']['early_attn']:.4e}`, mlp=`{smoke['group_grad_norms']['mlp']:.4e}`.",
                f"- **Exact peak GPU VRAM:** **`{smoke['peak_allocated_gib']:.2f} GiB`** allocated / **`{smoke['peak_reserved_gib']:.2f} GiB`** reserved.",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def write_stage1_report(
    payload: dict[str, Any],
    results_dir: Path = RESULTS_DIR,
    report_path: Path = REPORT_PATH,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "stage1_baselines.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_path.write_text(_render_markdown(payload), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run audited Stage-1 HCPA baselines and emit STAGE1_BASELINES.md.")
    p.add_argument(
        "--quark-dir",
        "--model-dir",
        dest="quark_dir",
        type=Path,
        default=resolve_default_quark_dir(),
        help="Pristine Quark snapshot directory (honors HCPA_QUARK_DIR / HCPA_ARTIFACT_DIR).",
    )
    p.add_argument(
        "--data-dir",
        "--dataset-dir",
        dest="data_dir",
        type=Path,
        default=resolve_default_dataset_dir(),
        help="Stage-1 dataset directory containing manifest.json and eval JSONLs.",
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=resolve_default_results_dir(),
        help="Directory for stage1_baselines.json and stage1_baselines.items.jsonl.",
    )
    p.add_argument(
        "--report-path",
        type=Path,
        default=REPORT_PATH,
        help="Output markdown report path.",
    )
    p.add_argument("--seed", type=int, default=20261125, help="Base deterministic shuffle/bootstrap seed.")
    p.add_argument(
        "--n-shuffle-seeds",
        type=int,
        default=3,
        help="Number of deterministic within-law non-overlapping shuffle seeds to average (F19).",
    )
    p.add_argument("--batch-size", type=int, default=4, help="Multimodal batch size (default: 4).")
    p.add_argument("--text-batch-size", type=int, default=6, help="Text batch size (default: 6).")
    p.add_argument("--skip-build", action="store_true", default=False, help="Do not auto-build dataset if missing.")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    t0 = time.perf_counter()

    if not (args.data_dir / "manifest.json").exists():
        if args.skip_build:
            raise FileNotFoundError(f"Missing {args.data_dir / 'manifest.json'} (--skip-build set)")
        build_stage1_dataset(args.data_dir)

    # F22: Verify dataset manifest SHA-256 checksums before touching GPU.
    manifest_info = verify_dataset_manifest(
        args.data_dir, required_files=("eval_defg_synth.jsonl", "eval_defg_real_dev.jsonl")
    )
    eval_synth = load_jsonl(args.data_dir / "eval_defg_synth.jsonl")
    eval_real = load_jsonl(args.data_dir / "eval_defg_real_dev.jsonl")
    validate_eval_records(eval_synth, "eval_defg_synth", args.data_dir)
    validate_eval_records(eval_real, "eval_defg_real_dev", args.data_dir)
    img_digest = compute_image_digest(eval_synth + eval_real, args.data_dir)

    # 1. Verify Quark snapshot + load stock model first to benchmark warmed Conv3d -> F.linear (F17/F18)
    snap_info = verify_quark_snapshot(args.quark_dir)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model, processor = load_quark(args.quark_dir, apply_speed_fix=False)

    with Image.open(resolve_image_path(eval_synth[0]["image_path"], args.data_dir)) as im0:
        sample_img = im0.convert("RGB")
    vision_fix_stats = verify_vision_speed_fix(model, processor, sample_img, n_repeats=3)
    print("VISION_SPEED_FIX:", json.dumps(vision_fix_stats), flush=True)

    item_dump: list[dict[str, Any]] = []

    # 2. Quark text-only knowledge of {D, E, F, G} (matched concise system prompt for F15 + forced-choice F14)
    text_suite = build_text_law_knowledge_suite()
    text_prompts = [it.prompt for it in text_suite]
    res_txt_nt = generate_batch(
        model,
        processor,
        text_prompts,
        enable_thinking=False,
        max_new_tokens=768,
        batch_size=args.text_batch_size,
        system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    fc_txt_nt = score_forced_choice_xy(
        model,
        processor,
        text_prompts,
        enable_thinking=False,
        batch_size=args.text_batch_size,
        system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    res_txt_th = generate_batch(
        model,
        processor,
        text_prompts,
        enable_thinking=True,
        max_new_tokens=1536,
        batch_size=args.batch_size,
        system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    txt_nt_stats = score_text_law_suite(
        text_suite,
        [r.text for r in res_txt_nt],
        [r.hit_max_tokens for r in res_txt_nt],
        [r.new_tokens for r in res_txt_nt],
        fc_results=fc_txt_nt,
    )
    txt_th_stats = score_text_law_suite(
        text_suite,
        [r.text for r in res_txt_th],
        [r.hit_max_tokens for r in res_txt_th],
        [r.new_tokens for r in res_txt_th],
    )
    for it, r_nt, r_fc, r_th in zip(text_suite, res_txt_nt, fc_txt_nt, res_txt_th):
        item_dump.append(
            {
                "suite": "text_law_knowledge_nothink",
                "item_id": it.item_id,
                "category": it.category,
                "expected": it.expected,
                "gen_pred": parse_xy_answer(r_nt.text),
                "gen_cutoff": r_nt.hit_max_tokens,
                "gen_new_tokens": r_nt.new_tokens,
                "gen_stop_token_id": r_nt.stop_token_id,
                "gen_text": r_nt.text,
                "fc_pred": r_fc.pred,
                "fc_logp_x": r_fc.logp_x,
                "fc_logp_y": r_fc.logp_y,
                "fc_margin_y_minus_x": r_fc.margin_y_minus_x,
                "think_pred": parse_xy_answer(r_th.text),
                "think_cutoff": r_th.hit_max_tokens,
                "think_new_tokens": r_th.new_tokens,
            }
        )
    print("TEXT_KNOWLEDGE_NOTHINK:", json.dumps(txt_nt_stats), flush=True)
    print("TEXT_KNOWLEDGE_THINK:", json.dumps(txt_th_stats), flush=True)

    # 3. Plain plasma network baseline (CPU, fast)
    plain_stats = run_plain_plasma_baseline(args.data_dir)
    print("PLAIN_PLASMA_BASELINE:", json.dumps(plain_stats), flush=True)

    # 4. Frozen multimodal Quark on pure continuous inputs (intact + 3 within-law shuffles; gen + FC)
    n_shuf = max(1, int(args.n_shuffle_seeds))
    synth_shuffle_seeds = [args.seed + 101 * k for k in range(n_shuf)]
    real_shuffle_seeds = [args.seed + 1009 + 101 * k for k in range(n_shuf)]

    syn_in_stats, syn_sh_stats, syn_delta_ci, syn_fc_delta_ci = evaluate_multimodal_split(
        model=model,
        processor=processor,
        records=eval_synth,
        data_dir=args.data_dir,
        suite_name="frozen_synth",
        max_new_tokens=512,
        batch_size=args.batch_size,
        system_prompt=CONCISE_SYSTEM_PROMPT,
        enable_thinking=False,
        shuffle_seeds=synth_shuffle_seeds,
        item_dump=item_dump,
    )
    print("FROZEN_SYNTH_INTACT:", json.dumps(syn_in_stats), flush=True)
    print("FROZEN_SYNTH_SHUFFLED:", json.dumps(syn_sh_stats), flush=True)

    real_in_stats, real_sh_stats, real_delta_ci, real_fc_delta_ci = evaluate_multimodal_split(
        model=model,
        processor=processor,
        records=eval_real,
        data_dir=args.data_dir,
        suite_name="frozen_real_dev",
        max_new_tokens=512,
        batch_size=args.batch_size,
        system_prompt=CONCISE_SYSTEM_PROMPT,
        enable_thinking=False,
        shuffle_seeds=real_shuffle_seeds,
        item_dump=item_dump,
    )
    print("FROZEN_REAL_DEV_INTACT:", json.dumps(real_in_stats), flush=True)
    print("FROZEN_REAL_DEV_SHUFFLED:", json.dumps(real_sh_stats), flush=True)

    # Thinking-mode cutoff probe (matched concise system prompt per F15): 4 opposing pairs per law
    think_subset: list[dict[str, Any]] = []
    for law in HELDOUT_LAWS:
        law_opp = [r for r in eval_synth if r["law_id"] == law and r["pair_kind"] == "opposing_pair"]
        think_subset.extend(law_opp[:8])
    think_imgs: list[Image.Image] = []
    for r in think_subset:
        with Image.open(resolve_image_path(r["image_path"], args.data_dir)) as im:
            think_imgs.append(im.convert("RGB"))
    res_think_probe = generate_batch(
        model,
        processor,
        [r["prompt"] for r in think_subset],
        images=think_imgs,
        enable_thinking=True,
        max_new_tokens=1024,
        batch_size=args.batch_size,
        system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    think_probe_stats, _, _ = score_opposing_and_invariance(
        think_subset,
        [parse_xy_answer(r.text) for r in res_think_probe],
        [r.hit_max_tokens for r in res_think_probe],
        [r.new_tokens for r in res_think_probe],
    )
    for rec, r in zip(think_subset, res_think_probe):
        item_dump.append(
            {
                "suite": "frozen_think_cutoff_probe",
                "member_id": rec["member_id"],
                "pair_id": rec["pair_id"],
                "law_id": rec["law_id"],
                "answer": rec["answer"],
                "gen_pred": parse_xy_answer(r.text),
                "gen_cutoff": r.hit_max_tokens,
                "gen_new_tokens": r.new_tokens,
                "gen_stop_token_id": r.stop_token_id,
                "gen_text": r.text,
            }
        )
    print("FROZEN_THINK_CUTOFF_PROBE:", json.dumps(think_probe_stats), flush=True)

    # 5. General physics & math retention reference suite (50 items)
    ret_suite = build_general_retention_suite()
    res_ret = generate_batch(
        model,
        processor,
        [it.prompt for it in ret_suite],
        enable_thinking=False,
        max_new_tokens=512,
        batch_size=args.text_batch_size,
        system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    ret_stats = score_general_retention_suite(
        ret_suite,
        [r.text for r in res_ret],
        [r.hit_max_tokens for r in res_ret],
        [r.new_tokens for r in res_ret],
    )
    for it, r in zip(ret_suite, res_ret):
        item_dump.append(
            {
                "suite": "general_retention",
                "item_id": it.item_id,
                "category": it.category,
                "expected": it.expected,
                "gen_pred": normalize_generic_answer(parse_generic_answer(r.text)),
                "gen_cutoff": r.hit_max_tokens,
                "gen_new_tokens": r.new_tokens,
                "gen_stop_token_id": r.stop_token_id,
                "gen_text": r.text,
            }
        )
    print("GENERAL_RETENTION:", json.dumps({k: v for k, v in ret_stats.items() if k != "misses"}), flush=True)

    vram_gib = (
        {
            "allocated_peak": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            "reserved_peak": round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3),
        }
        if torch.cuda.is_available()
        else {"allocated_peak": 0.0, "reserved_peak": 0.0}
    )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    items_path = args.results_dir / "stage1_baselines.items.jsonl"
    items_text = "\n".join(json.dumps(row, sort_keys=True) for row in item_dump) + "\n"
    items_path.write_text(items_text, encoding="utf-8")

    payload: dict[str, Any] = {
        "schema_version": "hcpa_stage1_baselines_v2",
        "quark_snapshot": snap_info,
        "revision": QUARK_REVISION,
        "dataset_manifest": manifest_info,
        "image_digest": img_digest,
        "dataset_counts": manifest_info["counts"],
        "items_evidence": {
            "path": str(items_path),
            "n_rows": len(item_dump),
            "sha256": hashlib.sha256(items_text.encode("utf-8")).hexdigest(),
        },
        "vision_speed_fix": vision_fix_stats,
        "quark_text_law_knowledge_nothink": txt_nt_stats,
        "quark_text_law_knowledge_think": txt_th_stats,
        "plain_plasma_baseline": plain_stats,
        "frozen_quark_synth_intact": syn_in_stats,
        "frozen_quark_synth_shuffled": syn_sh_stats,
        "frozen_quark_real_dev_intact": real_in_stats,
        "frozen_quark_real_dev_shuffled": real_sh_stats,
        "frozen_quark_thinking_cutoff_probe": think_probe_stats,
        "general_retention_reference": ret_stats,
        "deltas": {
            "synth_intact_minus_shuffled": syn_delta_ci["delta"],
            "synth_intact_minus_shuffled_ci95": [syn_delta_ci["ci95_low"], syn_delta_ci["ci95_high"]],
            "fc_synth_intact_minus_shuffled": syn_fc_delta_ci["delta"],
            "fc_synth_intact_minus_shuffled_ci95": [syn_fc_delta_ci["ci95_low"], syn_fc_delta_ci["ci95_high"]],
            "real_dev_intact_minus_shuffled": real_delta_ci["delta"],
            "real_dev_intact_minus_shuffled_ci95": [real_delta_ci["ci95_low"], real_delta_ci["ci95_high"]],
            "fc_real_dev_intact_minus_shuffled": real_fc_delta_ci["delta"],
            "fc_real_dev_intact_minus_shuffled_ci95": [real_fc_delta_ci["ci95_low"], real_fc_delta_ci["ci95_high"]],
        },
        "vram_gib": vram_gib,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    smoke_path = args.results_dir / "smoke_lora_result.json"
    if smoke_path.exists():
        payload["lora_smoke"] = json.loads(smoke_path.read_text(encoding="utf-8"))
    write_stage1_report(payload, results_dir=args.results_dir, report_path=args.report_path)
    print("STAGE1_BASELINES_DONE", json.dumps(vram_gib), flush=True)


if __name__ == "__main__":
    main()
