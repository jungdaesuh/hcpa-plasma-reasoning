"""Unified Stage-4 PGMR evaluator: Baselines (B1-B4), SFT/WSP/GRPO models, and exact recounts.

Evaluates every arm and every honest baseline on identical SHA-256-locked Stage-4 splits:
  - `baselines_cpu`: (B3) Textbook Proxy Formulas + (B4) Non-LLM ML (Ridge + MLP) trained
    strictly on DIII-D train shots and evaluated on DIII-D val, DIII-D blind, & zero-shot MAST.
  - `base_multimodal_plot`: (B1a) Untouched multimodal base Quark (`bfThink`) on 3-panel raw plots.
  - `base_raw_text`: (B1b) Untouched base Quark (`bfThink`) on full raw invariants or 7-scalar text.
  - `stage3a_base_mm_bfthink`: Untouched multimodal base Quark (`bfThink 1536+512`) on Stage-3A plots.
  - `eval_ckpt`: Any Stage-4 SFT/WSP/GRPO checkpoint on specified splits + `text_law_v2` + `general_retention`
    + `audit_repetition_loops_vs_deliberation` (`2611.20566`) + optional `Tree-Ising` A/B check (`2611.14210`).
  - `weightloop_lowshot`: Separate post-FT low-shot MAST head calibration (`2611.07319`, BF16-verified).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from PIL import Image

from hcpa.plasma_encoder import resolve_slot_token
from hcpa.quark_runtime import (
    QUARK_REVISION,
    GenerationResult,
    apply_vision_linear_patch,
    generate_batch,
    generate_batch_budget_forced_think,
    is_unclosed_think,
    load_quark,
    needs_think_finalization,
    resolve_quark_dir,
    sha256_file,
)
from hcpa.stage2_eval import (
    CONCISE_SYSTEM_PROMPT,
    load_jsonl,
    resolve_image_path,
    score_general_retention_suite,
    score_opposing_and_invariance,
    score_text_law_suite,
)
from hcpa.stage4_data import STAGE4_ALL_TASKS, STAGE4_TASK_META, STAGE4_TRAIN_TASKS
from hcpa.stage4_encoder import (
    PHYS_INVARIANT_KEYS,
    build_stage4_multimodal_prompt,
    build_stage4_text_only_prompt,
    collate_stage4_pair_batch,
    generate_batch_stage4_multimodal_bfthink,
    load_stage4_encoder,
)
from hcpa.stage4_wsp import (
    audit_repetition_loops_vs_deliberation,
    weightloop_lowshot_head_calibrate,
)
from hcpa.wordings import (
    build_general_retention_suite,
    build_text_law_knowledge_suite_v2,
    parse_xy_answer,
)

BRIEF_STAGE4_SYS = (
    "You are an expert tokamak plasma physicist. Reason carefully from MHD equilibrium, "
    "transport, and coil-shaping physics, then finish with one exact final line: ANSWER: X or ANSWER: Y."
)


def score_stage4_predictions(
    records: list[dict[str, Any]],
    preds: list[str | None],
    hit_max_flags: list[bool],
    tok_counts: list[int],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Score opposing X/Y pairs (both branches required for pair hit -> random = 25%)."""
    if not (len(records) == len(preds) == len(hit_max_flags) == len(tok_counts)):
        raise ValueError("Mismatched prediction/record lengths in score_stage4_predictions")

    by_pair: dict[str, list[tuple[dict[str, Any], str | None, bool]]] = defaultdict(list)
    n_parsed = 0
    item_hits = 0
    n_cut = 0
    for rec, pr, cut in zip(records, preds, hit_max_flags):
        if pr is not None:
            n_parsed += 1
        if pr == rec["answer"]:
            item_hits += 1
        if cut:
            n_cut += 1
        by_pair[rec["pair_id"]].append((rec, pr, cut))

    pair_hits_map: dict[str, int] = {}
    per_task_hits: dict[str, int] = defaultdict(int)
    per_task_tot: dict[str, int] = defaultdict(int)
    opp_hits = 0
    opp_tot = 0
    reg_hits = 0
    reg_tot = 0

    for pid, members in sorted(by_pair.items()):
        task_id = members[0][0]["task_id"]
        is_opp = bool(members[0][0].get("is_proxy_opposing", False))
        ok = len(members) == 2 and all(pr == rec["answer"] for rec, pr, _ in members)
        pair_hits_map[pid] = 1 if ok else 0
        per_task_tot[task_id] += 1
        if ok:
            per_task_hits[task_id] += 1
        if is_opp:
            opp_tot += 1
            if ok:
                opp_hits += 1
        else:
            reg_tot += 1
            if ok:
                reg_hits += 1

    n_pairs = len(by_pair)
    total_pair_hits = sum(pair_hits_map.values())
    per_task_summary: dict[str, dict[str, Any]] = {}
    for tid in sorted(per_task_tot):
        h = per_task_hits[tid]
        t = per_task_tot[tid]
        per_task_summary[tid] = {"hits": h, "total": t, "acc": round(h / max(t, 1), 4)}

    stats = {
        "n_items": len(records),
        "n_pairs": n_pairs,
        "hcpa_hits": total_pair_hits,
        "hcpa": round(total_pair_hits / max(n_pairs, 1), 4),
        "item_hits": item_hits,
        "item_acc": round(item_hits / max(len(records), 1), 4),
        "parse_rate": round(n_parsed / max(len(records), 1), 4),
        "cutoff_count": n_cut,
        "cutoff_rate": round(n_cut / max(len(records), 1), 4),
        "mean_new_tokens": round(float(np.mean(tok_counts)) if tok_counts else 0.0, 2),
        "proxy_opposing_hcpa": round(opp_hits / max(opp_tot, 1), 4) if opp_tot else None,
        "proxy_opposing_hits": f"{opp_hits}/{opp_tot}",
        "proxy_aligned_hcpa": round(reg_hits / max(reg_tot, 1), 4) if reg_tot else None,
        "proxy_aligned_hits": f"{reg_hits}/{reg_tot}",
        "per_task": per_task_summary,
    }
    return stats, pair_hits_map


def paired_bootstrap_compare(
    hits_a: dict[str, int],
    hits_b: dict[str, int],
    n_boot: int = 4000,
    seed: int = 20261127,
) -> dict[str, Any]:
    """Paired bootstrap CI95 for `mean(hits_a) - mean(hits_b)` over shared pair IDs."""
    keys = sorted(set(hits_a.keys()) & set(hits_b.keys()))
    if not keys:
        return {"n_shared_pairs": 0}
    a = np.asarray([hits_a[k] for k in keys], dtype=np.float64)
    b = np.asarray([hits_b[k] for k in keys], dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boot = diff[idx].mean(axis=1)
    return {
        "n_shared_pairs": len(keys),
        "acc_a": round(float(a.mean()), 4),
        "acc_b": round(float(b.mean()), 4),
        "delta": round(float(diff.mean()), 4),
        "ci95": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
        "both_ok": int(((a == 1) & (b == 1)).sum()),
        "a_only": int(((a == 1) & (b == 0)).sum()),
        "b_only": int(((a == 0) & (b == 1)).sum()),
        "both_wrong": int(((a == 0) & (b == 0)).sum()),
    }


def _state_feature_vector(st: dict[str, Any]) -> np.ndarray:
    """Extract strictly zero-EFIT dimensionless feature vector for non-LLM ML baseline B4."""
    ip = st["input_physics"]
    return np.asarray([math.asinh(float(ip.get(k, 0.0))) for k in PHYS_INVARIANT_KEYS], dtype=np.float64)


def run_cpu_baselines_b3_b4(data_dir: Path, out_json: Path, seed: int = 20261127) -> dict[str, Any]:
    """Run (B3) Textbook Proxy Formulas and (B4) DIII-D-only Ridge + MLP on val, blind, and zero-shot MAST."""
    train_states = load_jsonl(data_dir / "states_d3d_train.jsonl")
    splits = {
        "d3d_val": load_jsonl(data_dir / "stage4_d3d_val.jsonl"),
        "d3d_blind_test": load_jsonl(data_dir / "stage4_d3d_blind_test.jsonl"),
        "mast_zeroshot": load_jsonl(data_dir / "stage4_mast_zeroshot.jsonl"),
    }

    # --- Baseline B3: Textbook analytical single-proxy formulas ---
    b3_results: dict[str, Any] = {}
    for sp_name, recs in splits.items():
        preds = [("X" if float(r["proxy_x"]) > float(r["proxy_y"]) else "Y") for r in recs]
        st, _ = score_stage4_predictions(recs, preds, [False] * len(recs), [0] * len(recs))
        b3_results[sp_name] = st

    # --- Baseline B4: Non-LLM ML (Ridge + 2-layer MLP) trained STRICTLY on DIII-D train tasks (T1, T2, T3) ---
    # Note: Pure supervised ML has ZERO labels for unseen tasks T4_kappa_unseen & T5_delta_unseen!
    x_tr_all = np.vstack([_state_feature_vector(s) for s in train_states])
    mu = x_tr_all.mean(axis=0, keepdims=True)
    sd = np.maximum(x_tr_all.std(axis=0, keepdims=True), 1e-5)

    ridge_models: dict[str, tuple[np.ndarray, float]] = {}
    mlp_models: dict[str, nn.Module] = {}
    torch.manual_seed(seed)

    for tid in STAGE4_TRAIN_TASKS:
        tkey = STAGE4_TASK_META[tid]["target_key"]
        valid_s = [s for s in train_states if s["targets"].get(tkey) is not None and math.isfinite(float(s["targets"][tkey]))]
        x_m = (np.vstack([_state_feature_vector(s) for s in valid_s]) - mu) / sd
        y_m = np.asarray([float(s["targets"][tkey]) for s in valid_s], dtype=np.float64)
        # Ridge closed form
        n_m, d_m = x_m.shape
        x_aug = np.hstack([x_m, np.ones((n_m, 1))])
        reg = 10.0 * np.eye(d_m + 1)
        reg[-1, -1] = 0.0
        w_r = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_m)
        ridge_models[tid] = (w_r[:-1], float(w_r[-1]))

        # Small regularized MLP (zero GPU needed)
        net = nn.Sequential(nn.Linear(d_m, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        xt = torch.tensor(x_m, dtype=torch.float32)
        yt = torch.tensor((y_m - y_m.mean()) / max(float(y_m.std()), 1e-4), dtype=torch.float32).unsqueeze(-1)
        net.train()
        for _ in range(250):
            opt.zero_grad()
            loss = F.smooth_l1_loss(net(xt), yt)
            loss.backward()
            opt.step()
        net.eval()
        mlp_models[tid] = net

    b4_ridge: dict[str, Any] = {}
    b4_mlp: dict[str, Any] = {}
    for sp_name, recs in splits.items():
        preds_r: list[str | None] = []
        preds_m: list[str | None] = []
        for r in recs:
            tid = r["task_id"]
            if tid not in ridge_models:
                # Non-LLM supervised ML trained on (T1, T2, T3) cannot predict unseen zero-shot targets (T4, T5)!
                preds_r.append(None)
                preds_m.append(None)
                continue
            fx = (_state_feature_vector(r["state_x"]) - mu[0]) / sd[0]
            fy = (_state_feature_vector(r["state_y"]) - mu[0]) / sd[0]
            w_r, b_r = ridge_models[tid]
            preds_r.append("X" if float(fx @ w_r + b_r) > float(fy @ w_r + b_r) else "Y")
            with torch.no_grad():
                mx = float(mlp_models[tid](torch.tensor(fx, dtype=torch.float32).unsqueeze(0)).item())
                my = float(mlp_models[tid](torch.tensor(fy, dtype=torch.float32).unsqueeze(0)).item())
            preds_m.append("X" if mx > my else "Y")
        b4_ridge[sp_name], _ = score_stage4_predictions(recs, preds_r, [False] * len(recs), [0] * len(recs))
        b4_mlp[sp_name], _ = score_stage4_predictions(recs, preds_m, [False] * len(recs), [0] * len(recs))

    payload = {
        "schema_version": "hcpa_stage4_cpu_baselines_v1",
        "seed": seed,
        "mast_shots_in_training": 0,
        "B3_textbook_proxy_formulas": b3_results,
        "B4_non_llm_ridge_d3d_only": b4_ridge,
        "B4_non_llm_mlp_d3d_only": b4_mlp,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _generate_multimodal_images_bfthink(
    model: Any,
    processor: Any,
    prompts: list[str],
    images: list[Image.Image],
    think_max_new_tokens: int,
    final_max_new_tokens: int,
    batch_size: int,
    system_prompt: str,
) -> list[GenerationResult]:
    """Run untouched multimodal base Quark with budget-forced `<think>` on raw-profile / Stage-3A images."""
    st1 = generate_batch(
        model,
        processor,
        prompts=prompts,
        images=images,
        enable_thinking=True,
        max_new_tokens=think_max_new_tokens,
        batch_size=batch_size,
        system_prompt=system_prompt,
    )
    out = list(st1)
    need = [i for i, r in enumerate(st1) if needs_think_finalization(r)]
    if need:
        # Concise Stage-2 verdict extraction from Stage-1 think trace (text-only so base VLM doesn't restart essay!)
        cont_prompts: list[str] = []
        for idx in need:
            cont_prompts.append(
                f"Question:\n{prompts[idx]}\n\n"
                f"Your reasoning so far:\n{st1[idx].text[-2400:]}\n\n"
                "Stop reasoning now. In 1-2 short sentences, state your final choice and end with exactly: ANSWER: X or ANSWER: Y."
            )
        st2 = generate_batch(
            model,
            processor,
            prompts=cont_prompts,
            images=None,
            enable_thinking=False,
            max_new_tokens=max(final_max_new_tokens, 256),
            batch_size=max(batch_size, 32),
            system_prompt="Give only a 1-2 sentence final verdict ending with ANSWER: X or ANSWER: Y.",
        )
        for idx, r2 in zip(need, st2):
            r1 = st1[idx]
            sep = "\n</think>\n" if is_unclosed_think(r1.text) else "\n"
            out[idx] = GenerationResult(
                text=r1.text + sep + r2.text,
                new_tokens=r1.new_tokens + r2.new_tokens,
                hit_max_tokens=r2.hit_max_tokens,
                stop_token_id=r2.stop_token_id,
                budget_forced=True,
            )
    return out


def _write_items_and_recount(
    out_json: Path,
    split_records: dict[str, list[dict[str, Any]]],
    split_gens: dict[str, list[GenerationResult]],
    split_preds: dict[str, list[str | None]],
    split_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    items_path = out_json.with_suffix(".items.jsonl")
    rows: list[dict[str, Any]] = []
    for sp, recs in split_records.items():
        for rec, g, pr in zip(recs, split_gens[sp], split_preds[sp]):
            rows.append(
                {
                    "split": sp,
                    "member_id": rec["member_id"],
                    "pair_id": rec["pair_id"],
                    "task_id": rec["task_id"],
                    "answer": rec["answer"],
                    "pred": pr,
                    "correct": pr == rec["answer"],
                    "hit_max_tokens": bool(g.hit_max_tokens),
                    "budget_forced": bool(g.budget_forced),
                    "new_tokens": int(g.new_tokens),
                    "raw_text": g.text,
                }
            )
    items_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")

    # Immediate independent recount from archived JSONL!
    reloaded = load_jsonl(items_path)
    recount_ok = True
    for sp, recs in split_records.items():
        sp_rows = [r for r in reloaded if r["split"] == sp]
        re_preds = [parse_xy_answer(r["raw_text"], require_closed_think=False) for r in sp_rows]
        re_cuts = [bool(r["hit_max_tokens"]) for r in sp_rows]
        re_toks = [int(r["new_tokens"]) for r in sp_rows]
        re_st, _ = score_stage4_predictions(recs, re_preds, re_cuts, re_toks)
        if re_st["hcpa_hits"] != split_stats[sp]["hcpa_hits"] or re_st["cutoff_count"] != split_stats[sp]["cutoff_count"]:
            recount_ok = False
    return {
        "path": str(items_path),
        "n_rows": len(rows),
        "sha256": sha256_file(items_path),
        "recount_status": "EXACT" if recount_ok else "MISMATCH",
    }


def run_weightloop_lowshot_branch(
    data_dir: Path,
    ckpt_dir: Path,
    out_json: Path,
    n_calib_shots: int = 12,
    seed: int = 20261127,
) -> dict[str, Any]:
    """Strictly separate post-FT low-shot `WeightLoop` calibration on MAST (`2611.07319`, BF16-verified)."""
    mast_recs = load_jsonl(data_dir / "stage4_mast_zeroshot.jsonl")
    mast_states = load_jsonl(data_dir / "states_mast_zeroshot.jsonl")
    all_shots = sorted({s["shot_id"] for s in mast_states})
    rng = np.random.default_rng(seed)
    perm = list(all_shots)
    rng.shuffle(perm)
    calib_shots = set(perm[: min(n_calib_shots, len(perm) // 3)])
    eval_shots = set(perm[min(n_calib_shots, len(perm) // 3) :])

    calib_states = [s for s in mast_states if s["shot_id"] in calib_shots]
    eval_recs = [
        r
        for r in mast_recs
        if r["state_x"]["shot_id"] in eval_shots and r["state_y"]["shot_id"] in eval_shots and r["task_id"] == "T1_beta_n"
    ]
    if not calib_states or not eval_recs:
        out = {"status": "INSUFFICIENT_SHOTS", "n_calib_states": len(calib_states), "n_eval_recs": len(eval_recs)}
        out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return out

    enc = load_stage4_encoder(ckpt_dir, device="cpu", dtype=torch.float32)
    enc.eval()

    # Extract frozen encoder representations for tiny calibration head (<= 257 params!)
    with torch.no_grad():
        cal_pairs = [
            {"state_x": s, "state_y": s}
            for s in calib_states
            if s["targets"].get("beta_n") is not None
        ]
        cal_b = collate_stage4_pair_batch(cal_pairs)
        lx, _ = enc.encode_single_state_latent(cal_b.x_vals, cal_b.x_coords, cal_b.x_mods, cal_b.x_pad, cal_b.x_phys, 0)
        cal_feat = lx.mean(dim=1)  # (N_cal, d)
        cal_y = torch.tensor([float(s["targets"]["beta_n"]) for s in calib_states if s["targets"].get("beta_n") is not None], dtype=torch.float32)

        ev_b = collate_stage4_pair_batch(eval_recs)
        ev_lx, _ = enc.encode_single_state_latent(ev_b.x_vals, ev_b.x_coords, ev_b.x_mods, ev_b.x_pad, ev_b.x_phys, 0)
        ev_ly, _ = enc.encode_single_state_latent(ev_b.y_vals, ev_b.y_coords, ev_b.y_mods, ev_b.y_pad, ev_b.y_phys, 1)
        ev_fx = ev_lx.mean(dim=1)
        ev_fy = ev_ly.mean(dim=1)

    d_h = int(cal_feat.shape[1])
    cal_head = nn.Linear(d_h, 1)
    # Initialize from closed-form ridge on DIII-D train representations so WeightLoop starts from frozen theta_best
    d3d_states = load_jsonl(data_dir / "states_d3d_train.jsonl")
    with torch.no_grad():
        d3d_pairs = [{"state_x": s, "state_y": s} for s in d3d_states if s["targets"].get("beta_n") is not None]
        db = collate_stage4_pair_batch(d3d_pairs)
        dlx, _ = enc.encode_single_state_latent(db.x_vals, db.x_coords, db.x_mods, db.x_pad, db.x_phys, 0)
        dfeat = dlx.mean(dim=1)
        dy = torch.tensor([float(s["targets"]["beta_n"]) for s in d3d_states if s["targets"].get("beta_n") is not None], dtype=torch.float32)
        daug = torch.cat([dfeat, torch.ones((dfeat.shape[0], 1))], dim=1)
        reg = 5.0 * torch.eye(d_h + 1)
        reg[-1, -1] = 0.0
        w_init = torch.linalg.solve(daug.T @ daug + reg, daug.T @ dy)
        cal_head.weight.copy_(w_init[:-1].unsqueeze(0))
        cal_head.bias.copy_(w_init[-1:])

    def _eval_pair_acc() -> dict[str, Any]:
        with torch.no_grad():
            px = cal_head(ev_fx).squeeze(-1)
            py = cal_head(ev_fy).squeeze(-1)
            preds = ["X" if float(a) > float(b) else "Y" for a, b in zip(px, py)]
        st, _ = score_stage4_predictions(eval_recs, preds, [False] * len(eval_recs), [0] * len(eval_recs))
        return st

    before = _eval_pair_acc()
    wl_res = weightloop_lowshot_head_calibrate(
        list(cal_head.parameters()),
        eval_loss_fn=lambda: float(F.smooth_l1_loss(cal_head(cal_feat).squeeze(-1), cal_y).item()),
        n_trials=64,
        sigma_init=0.04,
        seed=seed,
        enforce_bf16=True,
    )
    after = _eval_pair_acc()
    payload = {
        "schema_version": "hcpa_stage4_weightloop_lowshot_v1",
        "track": "SEPARATE_LOWSHOT_ADAPTATION_NOT_ZEROSHOT",
        "n_calib_shots": len(calib_shots),
        "n_eval_shots": len(eval_shots),
        "n_eval_pairs": len(eval_recs) // 2,
        "before_weightloop": before,
        "weightloop_trace": wl_res,
        "after_weightloop_bf16": after,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Stage-4 PGMR unified evaluator & baselines.")
    p.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "baselines_cpu",
            "base_multimodal_plot",
            "base_raw_text",
            "base_7scalar_text",
            "stage3a_base_mm_bfthink",
            "eval_ckpt",
            "weightloop_lowshot",
        ],
    )
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--quark-dir", type=Path, default=resolve_quark_dir(None))
    p.add_argument("--stage3a-data-dir", type=Path, default=None)
    p.add_argument("--splits", type=str, default="d3d_val,mast_zeroshot")
    p.add_argument("--think-tokens", type=int, default=1024)
    p.add_argument("--final-tokens", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mm-batch-size", type=int, default=16)
    p.add_argument("--skip-retention", action="store_true", default=False)
    p.add_argument("--producer-git-sha", type=str, default="UNSET")
    p.add_argument("--seed", type=int, default=20261127)
    args = p.parse_args()

    t0 = time.perf_counter()
    if args.mode == "baselines_cpu":
        res = run_cpu_baselines_b3_b4(args.data_dir, args.out_json, seed=args.seed)
        print("STAGE4_CPU_BASELINES_DONE:", json.dumps(res, indent=2), flush=True)
        return

    if args.mode == "weightloop_lowshot":
        assert args.ckpt_dir is not None
        res = run_weightloop_lowshot_branch(args.data_dir, args.ckpt_dir, args.out_json, seed=args.seed)
        print("STAGE4_WEIGHTLOOP_DONE:", json.dumps(res, indent=2), flush=True)
        return

    # GPU evaluation modes
    apply_vision = args.mode in ("base_multimodal_plot", "stage3a_base_mm_bfthink")
    model, processor = load_quark(args.quark_dir, apply_speed_fix=apply_vision)
    if apply_vision:
        apply_vision_linear_patch(model)

    if args.mode == "stage3a_base_mm_bfthink":
        assert args.stage3a_data_dir is not None
        syn_recs = load_jsonl(args.stage3a_data_dir / "eval_defg_synth.jsonl")
        real_recs = load_jsonl(args.stage3a_data_dir / "eval_defg_real_dev.jsonl")
        out_s3: dict[str, Any] = {
            "schema_version": "hcpa_stage3a_base_mm_bfthink_v1",
            "producer_git_sha": args.producer_git_sha,
            "think_tokens": args.think_tokens,
            "final_tokens": args.final_tokens,
        }
        for sp_name, recs in (("synth", syn_recs), ("real_dev", real_recs)):
            imgs = [Image.open(resolve_image_path(r["image_path"], args.stage3a_data_dir)).convert("RGB") for r in recs]
            prompts = [r["prompt"] for r in recs]
            gens = _generate_multimodal_images_bfthink(
                model, processor, prompts, imgs, args.think_tokens, args.final_tokens, args.mm_batch_size, CONCISE_SYSTEM_PROMPT
            )
            preds = [parse_xy_answer(g.text, require_closed_think=False) for g in gens]
            stats, _, _ = score_opposing_and_invariance(
                recs, preds, [g.hit_max_tokens for g in gens], [g.new_tokens for g in gens]
            )
            stats["loop_audit"] = audit_repetition_loops_vs_deliberation(
                [g.text for g in gens], [g.hit_max_tokens for g in gens]
            )
            out_s3[sp_name] = stats
        out_s3["elapsed_s"] = round(time.perf_counter() - t0, 2)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out_s3, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("STAGE3A_BASE_MM_BFTHINK_DONE:", json.dumps(out_s3, indent=2), flush=True)
        return

    wanted_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    split_records: dict[str, list[dict[str, Any]]] = {}
    split_sha256: dict[str, str] = {}
    for sp in wanted_splits:
        sp_path = args.data_dir / f"stage4_{sp}.jsonl"
        split_records[sp] = load_jsonl(sp_path)
        split_sha256[sp] = sha256_file(sp_path)
    split_gens: dict[str, list[GenerationResult]] = {}
    split_preds: dict[str, list[str | None]] = {}
    split_stats: dict[str, dict[str, Any]] = {}
    meta: dict[str, Any] = {
        "mode": args.mode,
        "data_dir": str(args.data_dir),
        "split_sha256": split_sha256,
        "producer_git_sha": args.producer_git_sha,
        "quark_revision": QUARK_REVISION,
        "think_tokens": args.think_tokens,
        "final_tokens": args.final_tokens,
    }

    encoder = None
    slot_token = ""
    slot_token_id = -1
    arm_type = args.mode
    include_raw_text = False
    if args.mode == "eval_ckpt":
        assert args.ckpt_dir is not None
        train_meta = json.loads((args.ckpt_dir / "stage4_train_meta.json").read_text(encoding="utf-8"))
        arm_type = str(train_meta["arm"])
        include_raw_text = bool(train_meta.get("include_raw_text_invariants", False))
        meta["ckpt_dir"] = str(args.ckpt_dir)
        meta["arm"] = arm_type
        if (args.ckpt_dir / "adapter_config.json").exists():
            model = PeftModel.from_pretrained(model, str(args.ckpt_dir), is_trainable=False)
            model.eval()
            meta["adapter_loaded"] = True
            adp_file = args.ckpt_dir / "adapter_model.safetensors"
            if adp_file.exists():
                meta["adapter_weights_sha256"] = sha256_file(adp_file)
        else:
            meta["adapter_loaded"] = False
        if arm_type != "text_only_7scalar":
            encoder = load_stage4_encoder(args.ckpt_dir, device="cuda", dtype=torch.bfloat16)
            enc_file = args.ckpt_dir / "stage4_encoder.pt"
            if enc_file.exists():
                meta["encoder_weights_sha256"] = sha256_file(enc_file)
            slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)

    for sp, recs in split_records.items():
        if args.mode == "base_multimodal_plot":
            imgs = [Image.open(args.data_dir / r["image_rel"]).convert("RGB") for r in recs]
            prompts = [
                f"Inspect the 3-panel tokamak raw diagnostic plot (State X blue solid vs State Y red dashed).\n\n{r['question']}\n\nFinish with one exact final line: ANSWER: X or ANSWER: Y."
                for r in recs
            ]
            gens = _generate_multimodal_images_bfthink(
                model, processor, prompts, imgs, args.think_tokens, args.final_tokens, args.mm_batch_size, BRIEF_STAGE4_SYS
            )
        elif args.mode in ("base_raw_text", "base_7scalar_text") or arm_type == "text_only_7scalar":
            use_full = args.mode == "base_raw_text"
            prompts = [build_stage4_text_only_prompt(r, full_raw_text=use_full) for r in recs]
            gens = generate_batch_budget_forced_think(
                model,
                processor,
                prompts=prompts,
                think_max_new_tokens=args.think_tokens,
                final_max_new_tokens=args.final_tokens,
                batch_size=args.batch_size,
                system_prompt=BRIEF_STAGE4_SYS,
            )
        else:
            assert encoder is not None
            prompts = [
                build_stage4_multimodal_prompt(
                    r,
                    slot_token=slot_token,
                    n_state_tokens=encoder.config.n_state_tokens,
                    include_raw_text_invariants=include_raw_text,
                )
                for r in recs
            ]
            pbatch = collate_stage4_pair_batch(recs)
            gens = generate_batch_stage4_multimodal_bfthink(
                model,
                processor,
                encoder,
                prompts=prompts,
                pair_batch=pbatch,
                slot_token_id=slot_token_id,
                think_max_new_tokens=args.think_tokens,
                final_max_new_tokens=args.final_tokens,
                batch_size=args.batch_size,
                system_prompt=BRIEF_STAGE4_SYS,
            )

        preds = [parse_xy_answer(g.text, require_closed_think=False) for g in gens]
        st, _ = score_stage4_predictions(recs, preds, [g.hit_max_tokens for g in gens], [g.new_tokens for g in gens])
        st["loop_audit"] = audit_repetition_loops_vs_deliberation(
            [g.text for g in gens], [g.hit_max_tokens for g in gens]
        )
        split_gens[sp] = gens
        split_preds[sp] = preds
        split_stats[sp] = st
        print(
            f"STAGE4_SPLIT {args.mode}/{arm_type} {sp}: hcpa={st['hcpa']} ({st['hcpa_hits']}/{st['n_pairs']}) "
            f"opp={st['proxy_opposing_hits']} cut={st['cutoff_rate']} tasks={st['per_task']}",
            flush=True,
        )

    retention: dict[str, Any] | None = None
    text_law_v2: dict[str, Any] | None = None
    if not args.skip_retention:
        ret_suite = build_general_retention_suite()
        ret_gens = generate_batch(
            model,
            processor,
            prompts=[it.prompt for it in ret_suite],
            enable_thinking=False,
            max_new_tokens=256,
            batch_size=args.batch_size,
            system_prompt=CONCISE_SYSTEM_PROMPT,
        )
        retention = score_general_retention_suite(
            ret_suite,
            [g.text for g in ret_gens],
            [g.hit_max_tokens for g in ret_gens],
            [g.new_tokens for g in ret_gens],
        )
        tl_suite = build_text_law_knowledge_suite_v2()
        tl_gens = generate_batch(
            model,
            processor,
            prompts=[it.prompt for it in tl_suite],
            enable_thinking=False,
            max_new_tokens=1280,
            batch_size=args.batch_size,
            system_prompt=CONCISE_SYSTEM_PROMPT,
        )
        text_law_v2 = score_text_law_suite(
            tl_suite,
            [g.text for g in tl_gens],
            [g.hit_max_tokens for g in tl_gens],
            [g.new_tokens for g in tl_gens],
        )
        print(
            f"STAGE4_TRANSFER {args.mode}/{arm_type}: general_ret={retention['hits']}/{retention['n_items']} "
            f"text_law_v2={text_law_v2['pair_hits']}/{text_law_v2['n_pairs']} ({text_law_v2['pair_acc']})",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    items_ev = _write_items_and_recount(args.out_json, split_records, split_gens, split_preds, split_stats)
    meta["elapsed_s"] = round(time.perf_counter() - t0, 2)
    meta["items_evidence"] = items_ev

    payload = {
        "schema_version": "hcpa_stage4_eval_v1",
        "metadata": meta,
        "splits": split_stats,
        "general_retention": retention,
        "text_law_v2": text_law_v2,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"STAGE4_EVAL_DONE out={args.out_json} recount={items_ev['recount_status']}", flush=True)


if __name__ == "__main__":
    main()
