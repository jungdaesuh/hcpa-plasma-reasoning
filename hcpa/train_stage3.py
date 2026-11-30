"""Stage-3A native raw-tensor plasma encoder trainer on pristine Quark (zero images, zero ViT).

Supports two cleanly separated architectures on identical SHA-256-verified datasets:
  - `decoupled_twopass` (Arch A, primary): trains `ContinuousPlasmaEncoder` (FP32 weights,
    `~12M` params) + optional Pass-1 `{A}`-only LoRA (`--lora-rank`) strictly on 7-channel
    dimensionless ratio readout (`stage2_data_v4_readout`, zero formulas).
  - `direct_latent_frozen_lm` (Arch B, controlled single-pass comparison): trains ONLY
    `ContinuousPlasmaEncoder` with 100%-frozen Quark LM (`--lora-rank` forced to 0) on
    `{A, B, C}` (`stage2_data_v3`) to test whether removing ViT soft-prompt artifacts breaks
    Stage 2's 39.6% single-pass emergence ceiling.

Enforces all Stage-2 anti-leakage runtime guards via `train_lora.validate_training_records`
and saves SHA-256-verified checkpoints (`plasma_encoder.pt`, optional PEFT adapter, and
`train_metrics.json`) with bit-exact reload verification.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from hcpa.physics_laws import SHARED_LOG_SPAN
from hcpa.plasma_encoder import (
    ContinuousPlasmaEncoder,
    PlasmaEncoderConfig,
    PlasmaPairBatch,
    adapt_prompt_for_raw_tensor,
    generate_batch_with_plasma,
    load_plasma_encoder,
    render_tensor_readout_all7_prompt,
    resolve_slot_token,
    save_plasma_encoder,
    splice_plasma_embeddings,
)
from hcpa.quark_runtime import (
    QUARK_REVISION,
    clear_model_rope_deltas,
    compute_processor_fingerprint,
    load_quark,
    resolve_quark_dir,
    verify_quark_snapshot,
)
from hcpa.stage2_eval import (
    resolve_system_prompt,
    verify_dataset_manifest,
)
from hcpa.train_lora import (
    build_epoch_schedule,
    compute_lr_scale,
    discover_joint_lora_targets,
    load_jsonl,
    parse_layer_spec,
    validate_training_records,
)
from hcpa.wordings import (
    READOUT_ALL7_CHANNELS,
    parse_readout_all7_ratios,
    parse_xy_answer,
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _shuffle_readout_target(
    target: str,
    rng: random.Random,
    shuffle_prob: float = 0.85,
) -> tuple[list[str] | None, str]:
    """Randomly permute the 7 readout lines so every channel appears at line 1 equally during training."""
    if rng.random() > shuffle_prob:
        return None, target
    lines = [ln.strip() for ln in target.splitlines() if ln.strip()]
    if len(lines) != len(READOUT_ALL7_CHANNELS):
        return None, target
    sym_to_line: dict[str, str] = {}
    for _obs_key, sym in READOUT_ALL7_CHANNELS:
        prefix = f"{sym}(Y)/{sym}(X)"
        matched = [ln for ln in lines if ln.startswith(prefix)]
        if len(matched) != 1:
            return None, target
        sym_to_line[sym] = matched[0]
    order = [sym for _, sym in READOUT_ALL7_CHANNELS]
    rng.shuffle(order)
    return order, "\n".join(sym_to_line[s] for s in order)


def _prepare_text_target_pair(
    record: dict[str, Any],
    is_replay: bool,
    slot_token: str,
    n_plasma_tokens: int,
    slot_style: str = "raw",
    shuffle_readout_lines: bool = False,
    rng: random.Random | None = None,
) -> tuple[str, str]:
    target = str(record.get("worked_trace") or "").strip()
    if not target:
        raise ValueError(f"Empty worked_trace in record {record.get('member_id') or record.get('item_id')}")
    if is_replay:
        return str(record["prompt"]), target
    raw_prompt = str(record["prompt"])
    is_readout = (
        "readout_all7" in str(record.get("pair_kind") or "")
        or str(record.get("wording_family") or "") == "train_readout_all7"
        or str(record.get("answer") or "").upper() == "READOUT"
    )
    if is_readout:
        ch_order: list[str] | None = None
        if shuffle_readout_lines and rng is not None:
            ch_order, target = _shuffle_readout_target(target, rng)
        return (
            render_tensor_readout_all7_prompt(
                slot_token,
                n_plasma_tokens,
                slot_style=slot_style,
                channel_order=ch_order,
            ),
            target,
        )
    return (
        adapt_prompt_for_raw_tensor(
            raw_prompt,
            slot_token,
            n_plasma_tokens,
            verify_leak_free=True,
            slot_style=slot_style,
        ),
        target,
    )


def tokenize_supervised_batch(
    processor: Any,
    prompts: list[str],
    targets: list[str],
    system_prompt: str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize a micro-batch with right-padded sequences and assistant-only CE labels (incl. EOS)."""
    tokenizer = processor.tokenizer
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    if eos_id is None:
        raise AssertionError("Tokenizer eos_token_id is None")

    seq_ids: list[list[int]] = []
    seq_labels: list[list[int]] = []

    for prompt_txt, target_txt in zip(prompts, targets):
        prompt_msgs: list[dict[str, Any]] = []
        if system_prompt:
            prompt_msgs.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        prompt_msgs.append({"role": "user", "content": [{"type": "text", "text": prompt_txt}]})
        full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target_txt}]}]

        p_enc = processor.apply_chat_template(
            [prompt_msgs],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        f_enc = processor.apply_chat_template(
            [full_msgs],
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        p_ids = p_enc["input_ids"][0][p_enc["attention_mask"][0] == 1].tolist()
        f_ids = f_enc["input_ids"][0][f_enc["attention_mask"][0] == 1].tolist()

        plen = len(p_ids)
        if len(f_ids) <= plen or f_ids[:plen] != p_ids:
            raise AssertionError("Prompt prefix mismatch in tokenize_supervised_batch")
        asst_slice = f_ids[plen:]
        if eos_id not in asst_slice:
            raise AssertionError(f"Assistant span missing eos_token_id={eos_id}")
        eos_pos = plen + asst_slice.index(eos_id)
        sup_end = eos_pos + 1
        trimmed_ids = f_ids[:sup_end]
        labels = [-100] * plen + trimmed_ids[plen:sup_end]
        seq_ids.append(trimmed_ids)
        seq_labels.append(labels)

    max_len = max(len(s) for s in seq_ids)
    bsz = len(seq_ids)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels_t = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (ids, lbs) in enumerate(zip(seq_ids, seq_labels)):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels_t[i, :n] = torch.tensor(lbs, dtype=torch.long)
    return input_ids, attention_mask, labels_t


def evaluate_stage3_val(
    model: Any,
    processor: Any,
    encoder: ContinuousPlasmaEncoder,
    val_records: list[dict[str, Any]],
    slot_token: str,
    slot_token_id: int,
    system_prompt: str | None,
    batch_size: int = 32,
    max_new_tokens: int = 192,
) -> dict[str, Any]:
    """Evaluate trained raw-tensor encoder strictly on {A, B, C} validation items (zero {D,E,F,G})."""
    if not val_records:
        return {"n_items": 0}

    model.eval()
    encoder.eval()
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "gradient_checkpointing_disable"):
        base.gradient_checkpointing_disable()
    if hasattr(base.config, "use_cache"):
        base.config.use_cache = True
    if hasattr(base.config, "text_config") and hasattr(base.config.text_config, "use_cache"):
        base.config.text_config.use_cache = True

    is_readout_val = all(
        "readout_all7" in str(r.get("pair_kind") or "")
        or str(r.get("answer") or "").upper() == "READOUT"
        or str(r.get("wording_family") or "") == "train_readout_all7"
        for r in val_records
    )
    n_tok = encoder.config.n_plasma_tokens
    slot_style = encoder.config.prompt_slot_style
    if is_readout_val:
        prompts = [render_tensor_readout_all7_prompt(slot_token, n_tok, slot_style=slot_style)] * len(val_records)
    else:
        prompts = [
            adapt_prompt_for_raw_tensor(
                str(r["prompt"]), slot_token, n_tok, verify_leak_free=True, slot_style=slot_style
            )
            for r in val_records
        ]
    plasma_batch = PlasmaPairBatch.from_records(val_records)
    res = generate_batch_with_plasma(
        model,
        processor,
        encoder,
        prompts=prompts,
        plasma_batch=plasma_batch,
        slot_token_id=slot_token_id,
        enable_thinking=False,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        system_prompt=system_prompt,
    )
    cut_n = sum(int(r.hit_max_tokens) for r in res)

    if is_readout_val:
        obs_keys = [obs_key for obs_key, _ in READOUT_ALL7_CHANNELS]
        n_all7 = 0
        per_ch_errs: dict[str, list[float]] = {c: [] for c in obs_keys}
        per_ch_dir: dict[str, list[int]] = {c: [] for c in obs_keys}
        for rec, r_gen in zip(val_records, res):
            gt = rec.get("true_ratios_y_over_x")
            if not isinstance(gt, dict):
                gt = parse_readout_all7_ratios(str(rec.get("worked_trace") or ""), allow_partial=False) or {}
            pr_full = parse_readout_all7_ratios(r_gen.text, allow_partial=False)
            pr = pr_full if pr_full is not None else (parse_readout_all7_ratios(r_gen.text, allow_partial=True) or {})
            if pr_full is not None:
                n_all7 += 1
            for c in obs_keys:
                if c in gt and c in pr and float(gt[c]) > 0.0 and float(pr[c]) > 0.0:
                    gt_v, pr_v = float(gt[c]), float(pr[c])
                    per_ch_errs[c].append(abs(math.log(pr_v) - math.log(gt_v)))
                    if abs(math.log(gt_v)) >= 0.05:
                        per_ch_dir[c].append(int((pr_v > 1.0) == (gt_v > 1.0)))
        all_errs = [e for errs in per_ch_errs.values() for e in errs]
        all_dirs = [d for dirs in per_ch_dir.values() for d in dirs]
        out: dict[str, Any] = {
            "val_kind": "readout_all7",
            "n_items": len(val_records),
            "n_parsed_all7": n_all7,
            "parse_rate_all7": round(n_all7 / max(len(val_records), 1), 4),
            "mean_log_ratio_mae": round(float(np.mean(all_errs)), 4) if all_errs else None,
            "direction_acc": round(float(np.mean(all_dirs)), 4) if all_dirs else None,
            "per_channel_log_mae": {
                c: round(float(np.mean(v)), 4) if v else None for c, v in per_ch_errs.items()
            },
            "per_channel_dir_acc": {
                c: round(float(np.mean(v)), 4) if v else None for c, v in per_ch_dir.items()
            },
            "cutoff_count": cut_n,
            "cutoff_rate": round(cut_n / max(len(val_records), 1), 4),
            "mean_new_tokens": round(float(np.mean([r.new_tokens for r in res])), 2),
        }
    else:
        preds = [parse_xy_answer(r.text) for r in res]
        hits = sum(int(p == r["answer"]) for p, r in zip(preds, val_records))
        by_pair: dict[str, list[bool]] = {}
        for p, r in zip(preds, val_records):
            by_pair.setdefault(str(r.get("pair_id", r.get("member_id"))), []).append(p == r["answer"])
        pair_hits = sum(int(all(v)) for v in by_pair.values() if len(v) >= 2)
        n_pairs = sum(int(len(v) >= 2) for v in by_pair.values())
        out = {
            "val_kind": "abc_xy",
            "n_items": len(val_records),
            "item_acc": round(hits / max(len(val_records), 1), 4),
            "pair_acc": round(pair_hits / max(n_pairs, 1), 4) if n_pairs else None,
            "n_pairs": n_pairs,
            "cutoff_count": cut_n,
            "cutoff_rate": round(cut_n / max(len(val_records), 1), 4),
            "mean_new_tokens": round(float(np.mean([r.new_tokens for r in res])), 2),
        }

    # Restore training state
    if hasattr(base.config, "use_cache"):
        base.config.use_cache = False
    if hasattr(base.config, "text_config") and hasattr(base.config.text_config, "use_cache"):
        base.config.text_config.use_cache = False
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    encoder.train()
    return out


def _build_token_text_table(tokenizer: Any) -> dict[int, str]:
    """Map vocabulary IDs to decoded surface strings once for fast post-`=` ratio-digit masking."""
    out: dict[int, str] = {}
    for tok_str, tid in tokenizer.get_vocab().items():
        # Convert common BPE whitespace/newline markers cleanly so '=' / '\n' / digits match reliably.
        out[int(tid)] = tok_str.replace("Ġ", " ").replace("Ċ", "\n")
    return out


def build_post_equals_ratio_digit_mask(
    labels: torch.Tensor,
    token_text_table: dict[int, str],
) -> torch.Tensor:
    """Mask strictly ratio-value digit tokens after `=` on each readout line (excludes `R_0`, `q_95`, `.`).

    If a supervised target contains no `=` (e.g., non-readout `{A,B,C}` comparison trace), falls back
    to digit-only tokens (still excluding decimal points).
    """
    bsz, seq_len = labels.shape
    labels_cpu = labels.detach().cpu().tolist()
    mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    for b, row in enumerate(labels_cpu):
        row_has_equals = any("=" in token_text_table.get(tid, "") for tid in row if tid >= 0)
        in_value = False
        for t, tid in enumerate(row):
            if tid < 0:
                in_value = False
                continue
            s = token_text_table.get(tid, "")
            has_digit = any(ch.isdigit() for ch in s)
            if not row_has_equals:
                if has_digit and "." not in s:
                    mask[b, t] = True
                continue
            if "=" in s:
                after_eq = s.rsplit("=", 1)[1]
                if any(ch.isdigit() for ch in after_eq):
                    mask[b, t] = True
                in_value = ("\n" not in after_eq) and ("x" not in after_eq.lower())
                continue
            if in_value:
                if has_digit:
                    mask[b, t] = True
                if "\n" in s or "x" in s.lower():
                    in_value = False
    return mask.to(device=labels.device)


def compute_weighted_causal_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    numeric_token_mask: torch.Tensor | None,
    numeric_weight: float = 1.0,
) -> torch.Tensor:
    """Shift-aligned causal cross-entropy with optional upweighting on numeric digit tokens."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid = shift_labels != -100
    if not bool(valid.any().item()):
        raise RuntimeError("Batch contains zero valid supervised label tokens")
    per_tok = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]).float(),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(shift_labels.shape)
    if numeric_token_mask is None or numeric_weight <= 1.0:
        return per_tok[valid].mean()
    shift_num = numeric_token_mask[:, 1:]
    weights = torch.where(shift_num & valid, float(numeric_weight), 1.0) * valid.float()
    return (per_tok * weights).sum() / weights.sum().clamp_min(1.0)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage-3A native raw-tensor plasma encoder trainer on Quark.")
    p.add_argument(
        "--arch",
        type=str,
        choices=["decoupled_twopass", "direct_latent_frozen_lm"],
        default="decoupled_twopass",
        help="Stage-3A architecture: Arch A (`decoupled_twopass`) or Arch B (`direct_latent_frozen_lm`).",
    )
    p.add_argument("--data-dir", type=Path, required=True, help="Stage-2/3 dataset directory (v4_readout or v3).")
    p.add_argument("--out-dir", type=Path, required=True, help="Checkpoint output directory.")
    p.add_argument("--quark-dir", type=Path, default=resolve_quark_dir(None))
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2, help="Effective batch = micro_batch_size * grad_accum.")
    p.add_argument("--encoder-lr", type=float, default=3e-4)
    p.add_argument("--projector-lr", type=float, default=0.0, help="Optional separate LR for LM projector (`pool_ffn`/`anchor_head`); 0 uses encoder_lr.")
    p.add_argument("--lora-lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--n-plasma-tokens", type=int, default=16)
    p.add_argument("--d-hidden", type=int, default=512)
    p.add_argument("--n-transformer-layers", type=int, default=2)
    p.add_argument("--n-fourier-freqs", type=int, default=4)
    p.add_argument(
        "--slot-layout",
        type=str,
        choices=["interleaved", "grouped"],
        default="interleaved",
        help="Direct channel slot order: interleaved [X0,Y0..X6,Y6] (distance 1 for GatedDeltaNet) or legacy grouped.",
    )
    p.add_argument(
        "--prompt-slot-style",
        type=str,
        choices=["raw", "channel_tagged"],
        default="raw",
        help="Continuous slot prompt formatting: raw contiguous K slots or symmetric channel-tagged (`sym: X=<slot> Y=<slot>`).",
    )
    p.add_argument(
        "--shuffle-readout-lines",
        action="store_true",
        default=False,
        help="Randomly permute the 7 readout channels per training step so all 7 channels grok symmetrically.",
    )
    p.add_argument("--use-vocab-anchors", action="store_true", default=False, help="Enable in-manifold vocabulary-anchored continuous projection.")
    p.add_argument("--n-vocab-anchors", type=int, default=64)
    p.add_argument("--normalize-anchor-mix", action="store_true", default=False, help="RMS-normalize vocab anchor_mix to prevent s202 tok_std collapse (R-07).")
    p.add_argument("--channel-separable-encoder", action="store_true", default=False, help="Block cross-channel attention among (X_c, Y_c) pair tokens for exact 0 crosstalk (R-07).")
    p.add_argument("--tok-std-floor", type=float, default=0.0, help="Diversity floor penalty on tok_std_over_rms (e.g. 0.20 prevents representation collapse; 0 disables).")
    p.add_argument("--invariance-aug-prob", type=float, default=0.0, help="Fraction of readout training items with 1-3 channels held to exact 1.00x (R-07).")
    p.add_argument("--save-best-val", action="store_true", default=False, help="Evaluate val_log_mae every --val-every steps and keep lowest-val_log_mae checkpoint (R-07).")
    p.add_argument("--val-every", type=int, default=150, help="Validation cadence (steps) when --save-best-val is set.")
    p.add_argument("--use-digit-manifold", action="store_true", default=False, help="Enable 21-slot continuous digit-manifold projector for single-pass frozen-LM inference.")
    p.add_argument(
        "--digit-manifold-mode",
        type=str,
        choices=["joint_gaussian", "independent_ce"],
        default="joint_gaussian",
        help="Digit-manifold projection mode: smooth joint-999-grid Gaussian kernel or legacy independent 3x10 CE.",
    )
    p.add_argument("--digit-temp", type=float, default=0.25, help="Temperature for continuous digit-manifold soft mixtures.")
    p.add_argument("--prewarm-aux-steps", type=int, default=0, help="Fast encoder-only {A} log-ratio (+ digit-manifold) prewarm steps.")
    p.add_argument(
        "--lora-rank",
        type=int,
        default=8,
        help="Optional Pass-1 LM LoRA rank for decoupled_twopass (0 = 100% frozen LM; forced 0 for direct_latent_frozen_lm).",
    )
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--early-attn-layers", type=str, default="0..7")
    p.add_argument(
        "--include-gdn-gates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include GatedDeltaNet recurrent gates (in_proj_z, in_proj_a, in_proj_b) in Pass-1 LoRA.",
    )
    p.add_argument("--target-mlp", action="store_true", default=False)
    p.add_argument("--replay-ratio", type=float, default=0.0)
    p.add_argument(
        "--aux-ratio-weight",
        type=float,
        default=2.0,
        help="Weight for {A_observables}-only SmoothL1 auxiliary log-ratio loss (0 disables; prevents collapse).",
    )
    p.add_argument(
        "--numeric-token-weight",
        type=float,
        default=6.0,
        help="CE weight multiplier on digit/decimal tokens in assistant targets (1.0 = uniform).",
    )
    p.add_argument("--prompt-style", type=str, default="concise", choices=["concise", "physics_first"])
    p.add_argument("--system-prompt", type=str, default=None)
    p.add_argument("--eval-abc-val", action="store_true", default=False)
    p.add_argument("--val-batch-size", type=int, default=32)
    p.add_argument("--skip-verify-shards", action="store_true", default=False)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.arch == "direct_latent_frozen_lm" and args.lora_rank != 0:
        raise ValueError(
            "Arch B (`direct_latent_frozen_lm`) requires 100% frozen Quark LM (--lora-rank 0)."
        )
    if args.use_digit_manifold and args.max_steps > 0:
        raise ValueError(
            "`--use-digit-manifold` uses 21 inline digit slots and only trains via `--prewarm-aux-steps` with `--max-steps 0`."
        )
    if args.prompt_slot_style == "channel_tagged" and args.slot_layout != "interleaved":
        raise ValueError("`--prompt-slot-style channel_tagged` requires `--slot-layout interleaved` so slots align 1-to-1.")

    _seed_everything(args.seed)
    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    system_prompt, prompt_style = resolve_system_prompt(args.system_prompt, args.prompt_style)

    # 1. Verify dataset manifest & strict anti-leakage on EVERY record before loading model.
    required_files = ["stage2_train_abc.jsonl"]
    if (args.data_dir / "stage2_val_abc.jsonl").exists():
        required_files.append("stage2_val_abc.jsonl")
    if args.replay_ratio > 0.0 and (args.data_dir / "stage2_replay_text.jsonl").exists():
        required_files.append("stage2_replay_text.jsonl")
    manifest_info = verify_dataset_manifest(args.data_dir, required_files=tuple(required_files))

    train_records = load_jsonl(args.data_dir / "stage2_train_abc.jsonl")
    val_records = (
        load_jsonl(args.data_dir / "stage2_val_abc.jsonl")
        if (args.data_dir / "stage2_val_abc.jsonl").exists()
        else []
    )
    replay_records = (
        load_jsonl(args.data_dir / "stage2_replay_text.jsonl")
        if args.replay_ratio > 0.0 and (args.data_dir / "stage2_replay_text.jsonl").exists()
        else []
    )
    validate_training_records(
        train_records, args.data_dir, split_label="stage3_train", require_worked_trace=True, require_images=False
    )
    if val_records:
        validate_training_records(
            val_records, args.data_dir, split_label="stage3_val", require_worked_trace=False, require_images=False
        )
    if replay_records:
        validate_training_records(
            replay_records, args.data_dir, split_label="stage3_replay", require_worked_trace=True, require_images=False
        )

    # Verify every plasma record has exact raw continuous tensors.
    _ = PlasmaPairBatch.from_records(train_records[:8])

    # 2. Verify & load pristine Quark (NO vision linear patch needed — vision tower is completely bypassed!).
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
    for p in model.parameters():
        p.requires_grad_(False)

    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)
    embed_layer = model.get_input_embeddings()
    embed_dim = int(embed_layer.weight.shape[1])

    # 3. Optional Pass-1 LoRA (Arch A only; Arch B always keeps 100% frozen LM).
    lora_targets: list[str] = []
    lora_groups: dict[str, list[str]] = {"vision": [], "projector": [], "early_attn": [], "mlp": []}
    if args.lora_rank > 0:
        early_ids = parse_layer_spec(args.early_attn_layers)
        lora_targets, lora_groups = discover_joint_lora_targets(
            model,
            early_attn_layer_ids=early_ids,
            target_vision_proj=False,  # Zero vision projector in Stage 3!
            target_mlp=args.target_mlp,
            target_vision_blocks=False,
            include_gdn_gates=args.include_gdn_gates,
        )
        peft_cfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=lora_targets,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base.config, "use_cache"):
        base.config.use_cache = False
    if hasattr(base.config, "text_config") and hasattr(base.config.text_config, "use_cache"):
        base.config.text_config.use_cache = False
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    # 4. Initialize FP32 ContinuousPlasmaEncoder calibrated to Quark's exact embedding RMS.
    enc_cfg = PlasmaEncoderConfig(
        n_fourier_freqs=args.n_fourier_freqs,
        d_hidden=args.d_hidden,
        n_transformer_layers=args.n_transformer_layers,
        n_plasma_tokens=args.n_plasma_tokens,
        d_model=embed_dim,
        slot_layout=args.slot_layout,
        prompt_slot_style=args.prompt_slot_style,
        use_vocab_anchors=args.use_vocab_anchors,
        n_vocab_anchors=args.n_vocab_anchors,
        normalize_anchor_mix=args.normalize_anchor_mix,
        channel_separable_encoder=args.channel_separable_encoder,
        use_digit_manifold=args.use_digit_manifold,
        digit_temp=args.digit_temp,
        digit_manifold_mode=args.digit_manifold_mode,
    )
    encoder = ContinuousPlasmaEncoder(enc_cfg).to(device="cuda", dtype=torch.float32)
    embed_rms = encoder.set_target_embed_rms_from_model(model)
    n_anchors_loaded = encoder.init_vocab_anchors_from_model(model, processor.tokenizer)
    n_digits_loaded = encoder.init_digit_manifold_from_model(model, processor.tokenizer)
    encoder.train()

    # Optional Phase-A fast encoder-only {A_observables} prewarm (seconds on GPU; zero Quark forwards)
    # so the encoder reaches <0.5% internal ratio error (+ ~99% digit-manifold acc) BEFORE LM alignment.
    prewarm_final_mae = None
    prewarm_final_digit_acc = None
    if args.prewarm_aux_steps > 0:
        pw_decay = [p for n, p in encoder.named_parameters() if p.requires_grad and p.ndim >= 2]
        pw_nodecay = [p for n, p in encoder.named_parameters() if p.requires_grad and p.ndim < 2]
        prewarm_opt = torch.optim.AdamW(
            [
                {"params": pw_decay, "lr": max(args.encoder_lr, 1e-3), "weight_decay": args.weight_decay},
                {"params": pw_nodecay, "lr": max(args.encoder_lr, 1e-3), "weight_decay": 0.0},
            ]
        )
        pw_rng = random.Random(args.seed + 7919)
        for pw_step in range(1, args.prewarm_aux_steps + 1):
            pw_lr_mult = compute_lr_scale(pw_step - 1, args.prewarm_aux_steps, max(1, args.prewarm_aux_steps // 10), "cosine")
            for pg in prewarm_opt.param_groups:
                pg["lr"] = max(args.encoder_lr, 1e-3) * pw_lr_mult
            pw_recs = pw_rng.sample(train_records, k=min(64, len(train_records)))
            pb = PlasmaPairBatch.from_records(pw_recs)
            pw_loss, pw_mae, pw_dacc = encoder.compute_digit_manifold_prewarm_loss(pb)
            prewarm_opt.zero_grad(set_to_none=True)
            pw_loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            prewarm_opt.step()
            prewarm_final_mae = pw_mae
            prewarm_final_digit_acc = pw_dacc
        print(
            f"STAGE3_PREWARM_DONE: steps={args.prewarm_aux_steps} final_aux_log_mae={prewarm_final_mae:.4f} "
            f"digit_acc={prewarm_final_digit_acc:.4f} anchors={n_anchors_loaded} digits={n_digits_loaded}",
            flush=True,
        )

    proj_prefixes = ("pool_ffn.", "anchor_head.", "output_scale", "residual_gate")
    proj_decay: list[nn.Parameter] = []
    proj_nodecay: list[nn.Parameter] = []
    back_decay: list[nn.Parameter] = []
    back_nodecay: list[nn.Parameter] = []
    for n, p in encoder.named_parameters():
        if not p.requires_grad:
            continue
        is_proj = n.startswith(proj_prefixes)
        is_no_decay = (p.ndim < 2) or ("norm" in n.lower()) or n.endswith(".bias")
        if is_proj:
            (proj_nodecay if is_no_decay else proj_decay).append(p)
        else:
            (back_nodecay if is_no_decay else back_decay).append(p)
    backbone_enc_params = back_decay + back_nodecay
    proj_params = proj_decay + proj_nodecay
    enc_params = backbone_enc_params + proj_params
    lora_params = [p for p in model.parameters() if p.requires_grad]
    proj_lr = args.projector_lr if args.projector_lr > 0.0 else args.encoder_lr
    param_groups: list[dict[str, Any]] = []
    if back_decay:
        param_groups.append({"params": back_decay, "lr": args.encoder_lr, "weight_decay": args.weight_decay, "base_lr": args.encoder_lr, "role": "encoder"})
    if back_nodecay:
        param_groups.append({"params": back_nodecay, "lr": args.encoder_lr, "weight_decay": 0.0, "base_lr": args.encoder_lr, "role": "encoder"})
    if proj_decay:
        param_groups.append({"params": proj_decay, "lr": proj_lr, "weight_decay": args.weight_decay, "base_lr": proj_lr, "role": "projector"})
    if proj_nodecay:
        param_groups.append({"params": proj_nodecay, "lr": proj_lr, "weight_decay": 0.0, "base_lr": proj_lr, "role": "projector"})
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lora_lr, "weight_decay": args.weight_decay, "base_lr": args.lora_lr, "role": "lora"})
    optimizer = torch.optim.AdamW(param_groups)
    all_trainable = enc_params + lora_params

    # 5. Deterministic epoch schedule & training loop.
    rng = random.Random(args.seed)
    warmup_steps = max(1, int(round(args.max_steps * args.warmup_ratio)))
    schedule: list[tuple[dict[str, Any], bool]] = []
    sched_pos = 0
    epoch_idx = 0

    def _next_microbatch() -> tuple[list[dict[str, Any]], bool]:
        nonlocal schedule, sched_pos, epoch_idx
        if sched_pos >= len(schedule):
            epoch_idx += 1
            schedule = build_epoch_schedule(
                train_records, replay_records, args.replay_ratio, rng, group_by_pair=True
            )
            sched_pos = 0
        # Keep each microbatch homogeneous (all plasma OR all text replay) for clean vectorized splicing.
        first_rec, first_is_replay = schedule[sched_pos]
        batch_recs = [first_rec]
        sched_pos += 1
        while len(batch_recs) < args.micro_batch_size and sched_pos < len(schedule):
            nxt_rec, nxt_is_replay = schedule[sched_pos]
            if nxt_is_replay != first_is_replay:
                break
            batch_recs.append(nxt_rec)
            sched_pos += 1
        return batch_recs, first_is_replay

    step_history: list[dict[str, Any]] = []
    best_val_mae = float("inf")
    best_val_step: int | None = None
    best_enc_state: dict[str, torch.Tensor] | None = None
    best_lora_state: dict[str, torch.Tensor] | None = None
    embed_layer = model.get_input_embeddings()
    token_text_table = (
        _build_token_text_table(processor.tokenizer) if args.numeric_token_weight > 1.0 else None
    )

    def _augment_exact_unity_channels(rec: dict[str, Any]) -> dict[str, Any]:
        """Hold 1..3 random channels to exact y_c = x_c (ratio 1.00x) on readout items to teach exact invariance (R-07)."""
        is_readout = (
            "readout_all7" in str(rec.get("pair_kind") or "")
            or str(rec.get("wording_family") or "") == "train_readout_all7"
            or str(rec.get("answer") or "").upper() == "READOUT"
        )
        if not is_readout or "state_x_norm" not in rec or "state_y_norm" not in rec:
            return rec
        new_rec = dict(rec)
        xn = list(rec["state_x_norm"])
        yn = list(rec["state_y_norm"])
        n_hold = rng.randint(1, 3)
        hold_idxs = rng.sample(range(len(xn)), k=min(n_hold, len(xn)))
        for ci in hold_idxs:
            yn[ci] = xn[ci]
        new_rec["state_y_norm"] = yn
        if "state_x_phys" in rec and "state_y_phys" in rec:
            xp = list(rec["state_x_phys"])
            yp = list(rec["state_y_phys"])
            for ci in hold_idxs:
                yp[ci] = xp[ci]
            new_rec["state_y_phys"] = yp
        # Re-render exact 7-channel worked_trace from updated normalized states
        ratios_map = {
            obs_k: math.exp((float(yn[ci]) - float(xn[ci])) * float(SHARED_LOG_SPAN))
            for ci, (obs_k, _sym) in enumerate(READOUT_ALL7_CHANNELS)
        }
        new_rec["worked_trace"] = "\n".join(
            f"{sym}(Y)/{sym}(X) = {ratios_map[obs_k]:.2f}x" for obs_k, sym in READOUT_ALL7_CHANNELS
        )
        return new_rec

    for opt_step in range(1, args.max_steps + 1):
        lr_mult = compute_lr_scale(opt_step - 1, args.max_steps, warmup_steps, "cosine")
        for pg in optimizer.param_groups:
            pg["lr"] = float(pg["base_lr"]) * lr_mult
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_ce = 0.0
        step_aux = 0.0
        step_aux_mae = 0.0
        step_std_over_rms = 0.0
        n_plasma_mb = 0
        n_plasma_items = 0
        n_replay_items = 0

        for _ in range(args.grad_accum):
            mb_recs, is_replay = _next_microbatch()
            if not is_replay and args.invariance_aug_prob > 0.0:
                mb_recs = [
                    _augment_exact_unity_channels(r) if rng.random() < args.invariance_aug_prob else r
                    for r in mb_recs
                ]
            prompts: list[str] = []
            targets: list[str] = []
            for rec in mb_recs:
                ptxt, ttxt = _prepare_text_target_pair(
                    rec,
                    is_replay,
                    slot_token,
                    args.n_plasma_tokens,
                    slot_style=args.prompt_slot_style,
                    shuffle_readout_lines=args.shuffle_readout_lines,
                    rng=rng,
                )
                prompts.append(ptxt)
                targets.append(ttxt)

            input_ids, attn_mask, labels = tokenize_supervised_batch(
                processor, prompts, targets, system_prompt
            )
            input_ids = input_ids.to("cuda")
            attn_mask = attn_mask.to("cuda")
            labels = labels.to("cuda")

            aux_loss_t = torch.tensor(0.0, device="cuda", dtype=torch.float32)
            div_loss_t = torch.tensor(0.0, device="cuda", dtype=torch.float32)
            if is_replay:
                n_replay_items += len(mb_recs)
                inputs_embeds = embed_layer(input_ids)
            else:
                n_plasma_items += len(mb_recs)
                n_plasma_mb += 1
                p_batch = PlasmaPairBatch.from_records(mb_recs)
                plasma_tokens, aux_pred = encoder.forward_with_aux(p_batch)
                inputs_embeds = splice_plasma_embeddings(embed_layer, input_ids, plasma_tokens, slot_token_id)

                # Strictly {A_observables}-only log-ratio supervision (zero formula leakage).
                true_log_ratios = (
                    (p_batch.state_y_norm - p_batch.state_x_norm).to(device="cuda", dtype=torch.float32)
                    * float(SHARED_LOG_SPAN)
                )
                aux_loss_t = F.smooth_l1_loss(aux_pred.float(), true_log_ratios, beta=0.05)
                step_aux_mae += float((aux_pred.detach().float() - true_log_ratios).abs().mean().item())
                if plasma_tokens.shape[0] > 1:
                    t_f = plasma_tokens.float()
                    t_rms_t = t_f.pow(2).mean(dim=-1).sqrt().mean().clamp_min(1e-6)
                    t_std_t = t_f.std(dim=0).mean()
                    ratio_t = t_std_t / t_rms_t
                    step_std_over_rms += float(ratio_t.detach().item())
                    if args.tok_std_floor > 0.0:
                        div_loss_t = F.relu(float(args.tok_std_floor) - ratio_t).pow(2)

            clear_model_rope_deltas(model)
            outputs = model(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                use_cache=False,
            )
            num_mask = None
            if token_text_table is not None and not is_replay:
                num_mask = build_post_equals_ratio_digit_mask(labels, token_text_table)
            ce_loss_t = compute_weighted_causal_ce(
                outputs.logits,
                labels,
                numeric_token_mask=num_mask,
                numeric_weight=args.numeric_token_weight if not is_replay else 1.0,
            )
            total_mb_loss = (
                ce_loss_t
                + (float(args.aux_ratio_weight) * aux_loss_t if (not is_replay and args.aux_ratio_weight > 0.0) else 0.0)
                + (2.0 * div_loss_t if (not is_replay and args.tok_std_floor > 0.0) else 0.0)
            )
            loss = total_mb_loss / float(args.grad_accum)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {opt_step}: {loss.item()}")
            loss.backward()
            step_loss += float(total_mb_loss.detach().item()) / float(args.grad_accum)
            step_ce += float(ce_loss_t.detach().item()) / float(args.grad_accum)
            step_aux += float(aux_loss_t.detach().item()) / float(args.grad_accum)
            del outputs, ce_loss_t, aux_loss_t, div_loss_t, total_mb_loss, loss, inputs_embeds, input_ids, attn_mask, labels

        # Clip backbone encoder, LM projector, and LoRA separately so aux_loss grads never starve CE projector grads!
        gn_back = float(torch.nn.utils.clip_grad_norm_(backbone_enc_params, args.max_grad_norm).item()) if backbone_enc_params else 0.0
        gn_proj = float(torch.nn.utils.clip_grad_norm_(proj_params, args.max_grad_norm).item()) if proj_params else 0.0
        gn_lora = float(torch.nn.utils.clip_grad_norm_(lora_params, args.max_grad_norm).item()) if lora_params else 0.0
        grad_norm = math.sqrt(gn_back**2 + gn_proj**2 + gn_lora**2)
        optimizer.step()

        if (
            args.save_best_val
            and val_records
            and args.val_every > 0
            and (opt_step % args.val_every == 0 or opt_step == args.max_steps)
        ):
            mid_val = evaluate_stage3_val(
                model,
                processor,
                encoder,
                val_records=val_records,
                slot_token=slot_token,
                slot_token_id=slot_token_id,
                system_prompt=system_prompt,
                batch_size=args.val_batch_size,
                max_new_tokens=192,
            )
            cur_mae = mid_val.get("mean_log_ratio_mae")
            if isinstance(cur_mae, (int, float)) and float(cur_mae) < best_val_mae:
                best_val_mae = float(cur_mae)
                best_val_step = opt_step
                best_enc_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
                if args.lora_rank > 0:
                    best_lora_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k
                    }
            print(
                f"STAGE3_MID_VAL step={opt_step}: mae={cur_mae} best_mae={best_val_mae:.4f} best_step={best_val_step}",
                flush=True,
            )
            if hasattr(base.config, "use_cache"):
                base.config.use_cache = False
            if hasattr(base.config, "text_config") and hasattr(base.config.text_config, "use_cache"):
                base.config.text_config.use_cache = False
            if hasattr(base, "gradient_checkpointing_enable"):
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
            encoder.train()

        if opt_step == 1 or opt_step % 10 == 0 or opt_step == args.max_steps:
            role_lr = {pg["role"]: float(pg["lr"]) for pg in optimizer.param_groups}
            rec_log = {
                "step": opt_step,
                "epoch": round(epoch_idx - 1 + sched_pos / max(len(schedule), 1), 3),
                "encoder_lr": round(role_lr.get("encoder", 0.0), 8),
                "projector_lr": round(role_lr.get("projector", 0.0), 8),
                "lora_lr": round(role_lr.get("lora", 0.0), 8),
                "loss": round(step_loss, 6),
                "ce_loss": round(step_ce, 6),
                "aux_loss": round(step_aux, 6),
                "aux_log_mae": round(step_aux_mae / max(n_plasma_mb, 1), 4),
                "tok_std_over_rms": round(step_std_over_rms / max(n_plasma_mb, 1), 4),
                "grad_norm": round(grad_norm, 6),
                "proj_grad_norm": round(gn_proj, 6),
                "output_scale": round(float(encoder.output_scale.detach().item()), 4),
                "plasma_count": n_plasma_items,
                "replay_count": n_replay_items,
            }
            step_history.append(rec_log)
            print(f"STAGE3_STEP {opt_step}/{args.max_steps}: {json.dumps(rec_log)}", flush=True)

    # Restore lowest-val_log_mae checkpoint when --save-best-val found an earlier optimum (R-07).
    if args.save_best_val and best_enc_state is not None:
        encoder.load_state_dict({k: v.to(device="cuda") for k, v in best_enc_state.items()}, strict=True)
        if args.lora_rank > 0 and best_lora_state is not None:
            model.load_state_dict({k: v.to(device="cuda") for k, v in best_lora_state.items()}, strict=False)
        print(f"STAGE3_RESTORED_BEST_VAL: step={best_val_step} val_log_mae={best_val_mae:.4f}", flush=True)

    # 6. Validation strictly on {A, B, C} val split.
    val_metrics = None
    if args.eval_abc_val and val_records:
        if args.max_steps == 0:
            encoder.eval()
            pb_val = PlasmaPairBatch.from_records(val_records)
            with torch.no_grad():
                _, v_mae, v_dacc = encoder.compute_digit_manifold_prewarm_loss(pb_val)
                _, v_aux = encoder.forward_with_aux(pb_val)
                true_lr = (pb_val.state_y_norm - pb_val.state_x_norm).to(device=v_aux.device, dtype=torch.float32) * float(SHARED_LOG_SPAN)
                mask = true_lr.abs() >= 0.05
                v_dir = float((((v_aux.float() > 0) == (true_lr > 0))[mask]).float().mean().item())
            val_metrics = {
                "val_kind": "encoder_sensorhead_val",
                "n_items": len(val_records),
                "mean_log_ratio_mae": round(v_mae, 4),
                "direction_acc": round(v_dir, 4),
                "digit_manifold_acc": round(v_dacc, 4) if args.use_digit_manifold else None,
            }
        else:
            val_metrics = evaluate_stage3_val(
                model,
                processor,
                encoder,
                val_records=val_records,
                slot_token=slot_token,
                slot_token_id=slot_token_id,
                system_prompt=system_prompt,
                batch_size=args.val_batch_size,
                max_new_tokens=192,
            )
        print(f"FINAL_STAGE3_VAL: {json.dumps(val_metrics)}", flush=True)

    # 7. Save checkpoints & verify bit-exact reload.
    enc_meta = save_plasma_encoder(encoder, args.out_dir)
    if args.lora_rank > 0:
        model.save_pretrained(str(args.out_dir))

    # Bit-exact reload verification on encoder
    encoder.eval()
    probe_batch = PlasmaPairBatch.from_records(train_records[:4])
    with torch.no_grad():
        ref_toks = encoder(probe_batch).detach().cpu()
    reloaded_enc = load_plasma_encoder(args.out_dir, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        got_toks = reloaded_enc(probe_batch).detach().cpu()
    reload_max_diff = float((ref_toks - got_toks).abs().max().item())
    if reload_max_diff != 0.0:
        raise AssertionError(f"Encoder reload mismatch: max_abs_diff={reload_max_diff}")
    del reloaded_enc

    elapsed_s = round(time.perf_counter() - t_start, 2)
    metrics = {
        "schema_version": "hcpa_stage3_train_v1",
        "arch": args.arch,
        "seed": args.seed,
        "opt_steps": args.max_steps,
        "final_loss": step_history[-1]["loss"] if step_history else None,
        "elapsed_s": elapsed_s,
        "slot_token": slot_token,
        "slot_token_id": slot_token_id,
        "embed_weight_rms": round(embed_rms, 6),
        "quark_snapshot": snap_info,
        "dataset_manifest": manifest_info,
        "encoder_meta": enc_meta,
        "parameter_stats": {
            "encoder_params": int(sum(p.numel() for p in enc_params)),
            "lm_lora_params": int(sum(p.numel() for p in lora_params)),
            "language_model_fully_frozen": bool(len(lora_params) == 0),
            "lora_group_counts": {k: len(v) for k, v in lora_groups.items()},
        },
        "config": {
            "arch": args.arch,
            "data_dir": str(args.data_dir),
            "out_dir": str(args.out_dir),
            "seed": args.seed,
            "max_steps": args.max_steps,
            "micro_batch_size": args.micro_batch_size,
            "grad_accum": args.grad_accum,
            "encoder_lr": args.encoder_lr,
            "projector_lr": proj_lr,
            "lora_lr": args.lora_lr,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "early_attn_layers": args.early_attn_layers,
            "target_mlp": args.target_mlp,
            "replay_ratio": args.replay_ratio,
            "prompt_style": prompt_style,
            "system_prompt": system_prompt,
            "n_plasma_tokens": args.n_plasma_tokens,
            "d_hidden": args.d_hidden,
            "n_transformer_layers": args.n_transformer_layers,
            "n_fourier_freqs": args.n_fourier_freqs,
            "slot_layout": args.slot_layout,
            "prompt_slot_style": args.prompt_slot_style,
            "shuffle_readout_lines": args.shuffle_readout_lines,
            "include_gdn_gates": args.include_gdn_gates,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "max_grad_norm": args.max_grad_norm,
            "aux_ratio_weight": args.aux_ratio_weight,
            "numeric_token_weight": args.numeric_token_weight,
            "use_vocab_anchors": args.use_vocab_anchors,
            "n_vocab_anchors": args.n_vocab_anchors,
            "use_digit_manifold": args.use_digit_manifold,
            "digit_manifold_mode": args.digit_manifold_mode,
            "digit_temp": args.digit_temp,
            "prewarm_aux_steps": args.prewarm_aux_steps,
            "prewarm_final_aux_mae": round(prewarm_final_mae, 4) if prewarm_final_mae is not None else None,
            "prewarm_final_digit_acc": round(prewarm_final_digit_acc, 4) if prewarm_final_digit_acc is not None else None,
            "n_vocab_anchors_loaded": n_anchors_loaded,
            "n_digits_loaded": n_digits_loaded,
        },
        "abc_val_metrics": val_metrics,
        "checkpoint_verification": {"encoder_exact_match": True, "max_abs_diff": reload_max_diff},
        "vram_gib": {
            "allocated_peak": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "reserved_peak": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
        },
        "step_history": step_history,
    }
    (args.out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "arch": args.arch,
        "seed": args.seed,
        "final_loss": metrics["final_loss"],
        "val": val_metrics,
        "vram_gib": metrics["vram_gib"],
        "elapsed_s": elapsed_s,
    }
    print(f"STAGE3_TRAIN_DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
