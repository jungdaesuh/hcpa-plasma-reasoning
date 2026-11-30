"""Stage-4 PGMR trainer: Wave-1 Physics-Grounded SFT (with WSP warmstart/excision) & Wave-2 GRPO/RLVR.

Trains strictly on DIII-D `stage4_train.jsonl` (`T1_beta_n`, `T2_li`, `T3_future_dbeta_n`,
ZERO MAST training shots, ZERO unseen `T4_kappa_unseen`/`T5_delta_unseen` labels, ZERO
`text_law_v2` / `general_retention` leakage) with 25% off-target general-physics replay so
the model never suffers template hijack (`2611.27089`).

Four Wave-1 architectures + Wave-2 GRPO/RLVR:
  - `multimodal_cot`: Full-profile `FullProfilePlasmaEncoder` + `TowerBridge` Procrustes
    warm-start (`2611.31233`) + unfrozen Quark LoRA (`r=16, alpha=32`) + MHD worked CoT.
  - `multimodal_direct`: Same full-profile encoder + `TowerBridge` + unfrozen LoRA trained
    with ultra-compact direct physics reasoning (tests continuous latent grounding).
  - `multimodal_hybrid_wsp`: Full-profile encoder + dimensionless physics anchors +
    `TowerBridge` warm-start + `OmniLearned` mechanistic WSP shortcut excision (`2611.27079`,
    BF16-verified) + unfrozen LoRA + MHD CoT.
  - `text_only_7scalar` (Arm D / Baseline B2): Identical Quark LoRA, identical training shots,
    identical MHD CoT + replay, given ONLY 7 scalar summary text ratios (no raw profiles/coils).
  - `--mode grpo`: Loads any Wave-1 checkpoint, freezes an in-memory `"ref"` LoRA copy, and
    optimizes `<think>` reasoning chains directly against verifiable real DIII-D experimental
    outcomes with Rao-Blackwellized X/Y pair consistency reward + Schulman `k3` KL anchor.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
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
from peft import LoraConfig, PeftModel, get_peft_model

from hcpa.plasma_encoder import (
    resolve_slot_token,
    splice_plasma_embeddings,
)
from hcpa.quark_runtime import (
    QUARK_REVISION,
    clear_model_rope_deltas,
    generate_batch_budget_forced_think,
    load_quark,
    resolve_quark_dir,
)
from hcpa.train_lora import discover_joint_lora_targets, parse_layer_spec
from hcpa.stage2_eval import load_jsonl
from hcpa.stage4_data import STAGE4_TRAIN_TASKS
from hcpa.stage4_encoder import (
    SPURIOUS_SCALE_KEYS,
    FullProfileEncoderConfig,
    FullProfilePlasmaEncoder,
    apply_chat_template_with_slots,
    build_stage4_multimodal_prompt,
    build_stage4_text_only_prompt,
    collate_stage4_pair_batch,
    generate_batch_stage4_multimodal_bfthink,
    load_stage4_encoder,
    save_stage4_encoder,
)
from hcpa.stage4_eval import BRIEF_STAGE4_SYS
from hcpa.stage4_wsp import omnilearned_shortcut_excision, towerbridge_procrustes_warmstart
from hcpa.wordings import parse_xy_answer

PHYSICS_ANCHOR_WORDS: tuple[str, ...] = (
    "plasma", "beta", "pressure", "current", "magnetic", "field", "temperature", "density",
    "profile", "core", "edge", "pedestal", "coil", "elongation", "triangularity", "inductance",
    "equilibrium", "radius", "shift", "flux", "gradient", "higher", "lower", "ratio",
    "State", "X", "Y", "ANSWER", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
)

OFF_TARGET_REPLAY_BANK: tuple[tuple[str, str], ...] = (
    ("A car accelerates from 10 m/s to 22 m/s in 4 seconds. What is its average acceleration?", "a = (22 - 10) / 4 = 3 m/s^2.\nANSWER: 3 m/s^2"),
    ("Compute 17 * 24 - 18.", "17 * 24 = 408; 408 - 18 = 390.\nANSWER: 390"),
    ("An ideal gas at constant volume has its absolute temperature doubled. By what factor does its pressure change?", "By P V = n R T at constant V, pressure doubles (factor of 2).\nANSWER: 2"),
    ("Two resistors of 6 ohms and 3 ohms are connected in parallel. What is their equivalent resistance?", "1/R_eq = 1/6 + 1/3 = 1/2, so R_eq = 2 ohms.\nANSWER: 2 ohms"),
    ("If a wave has frequency 50 Hz and wavelength 6 m, what is its wave speed?", "v = f * lambda = 50 * 6 = 300 m/s.\nANSWER: 300 m/s"),
    ("What is the derivative of f(x) = 3x^4 - 2x^2 + 7 with respect to x?", "f'(x) = 12x^3 - 4x.\nANSWER: 12x^3 - 4x"),
    ("A photon has twice the wavelength of another photon. How does its energy compare?", "E = hc/lambda, so doubling wavelength halves the energy.\nANSWER: half"),
    ("Solve for x: 5x - 11 = 24.", "5x = 35, so x = 7.\nANSWER: 7"),
)


def _assert_train_records_clean(records: list[dict[str, Any]]) -> None:
    """Hard anti-leakage guard: refuse any MAST record or unseen T4/T5 target during training."""
    for r in records:
        if r["task_id"] not in STAGE4_TRAIN_TASKS:
            raise AssertionError(f"Unseen zero-shot task leaked into Stage-4 training: {r['task_id']}")
        if r["state_x"].get("machine") != "DIII-D" or r["state_y"].get("machine") != "DIII-D":
            raise AssertionError("Non-DIII-D (MAST) shot leaked into Stage-4 training!")


def _collect_physics_anchor_ids(tokenizer: Any) -> list[int]:
    ids: list[int] = []
    for w in PHYSICS_ANCHOR_WORDS:
        toks = tokenizer.encode(w, add_special_tokens=False)
        if toks:
            ids.append(int(toks[0]))
    return list(dict.fromkeys(ids))


def _prewarm_encoder_and_apply_wsp(
    encoder: FullProfilePlasmaEncoder,
    train_records: list[dict[str, Any]],
    embed_weight: torch.Tensor,
    anchor_ids: list[int],
    prewarm_steps: int,
    apply_towerbridge: bool,
    towerbridge_shrinkage: float,
    apply_omnilearned: bool,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Prewarm `FullProfilePlasmaEncoder` on DIII-D train pairs, then apply TowerBridge + OmniLearned WSP."""
    encoder.init_vocab_anchors(embed_weight, anchor_ids)
    rng = random.Random(seed)
    t_idx_map = {"T1_beta_n": 0, "T2_li": 1, "T3_future_dbeta_n": 2}
    opt = torch.optim.AdamW(encoder.parameters(), lr=1e-3, weight_decay=1e-2)
    encoder.train()
    last_acc = 0.0
    for step in range(1, prewarm_steps + 1):
        mb = [train_records[rng.randrange(len(train_records))] for _ in range(32)]
        batch = collate_stage4_pair_batch(mb).to(device)
        _, aux_diff = encoder.forward_latent(batch)  # (B, 3)
        t_idxs = torch.tensor([t_idx_map[r["task_id"]] for r in mb], dtype=torch.long, device=device)
        logits = aux_diff.gather(1, t_idxs.unsqueeze(1)).squeeze(1)
        labels = torch.tensor([1.0 if r["answer"] == "X" else 0.0 for r in mb], dtype=torch.float32, device=device)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()
        if step == prewarm_steps or step % 50 == 0:
            last_acc = float(((logits > 0.0).float() == labels).float().mean().item())

    report: dict[str, Any] = {"prewarm_steps": prewarm_steps, "prewarm_pair_dir_acc": round(last_acc, 4)}

    # Gather latent features over a 256-sample DIII-D snapshot bank for closed-form WSP!
    encoder.eval()
    sample_recs = train_records[: min(256, len(train_records))]
    with torch.no_grad():
        sbatch = collate_stage4_pair_batch(sample_recs).to(device)
        lat_toks, _ = encoder.forward_latent(sbatch)  # (N, 2*K_s, d_h)
        lat_flat = lat_toks.reshape(-1, lat_toks.shape[-1])
        lat_mean_x = lat_toks[:, : encoder.config.n_state_tokens, :].mean(dim=1)  # (N, d_h)

        if apply_towerbridge:
            idx_t = torch.tensor(anchor_ids, dtype=torch.long, device=embed_weight.device)
            tgt_emb = embed_weight.detach().float().index_select(0, idx_t).to(device=device)
            tb_info = towerbridge_procrustes_warmstart(
                encoder.lm_proj,
                source_features=lat_flat[:512],
                target_embeddings=tgt_emb,
                shrinkage=towerbridge_shrinkage,
                enforce_bf16=True,
            )
            report["towerbridge_warmstart"] = tb_info

        if apply_omnilearned:
            spur = torch.tensor(
                [[math.log(max(float(r["state_x"]["input_physics"][k]), 0.05)) for k in SPURIOUS_SCALE_KEYS] for r in sample_recs],
                dtype=torch.float32,
                device=device,
            )
            phys_prot = torch.tensor(
                [
                    [
                        float(r["state_x"]["targets"]["beta_n"] or 0.0),
                        float(r["state_x"]["targets"]["li"] or 0.0),
                        float(r["state_x"]["input_physics"]["q95_phys"]),
                        float(r["state_x"]["input_physics"]["te_peaking"]),
                        float(r["state_x"]["input_physics"]["pf_quadrupole_norm"]),
                        float(r["state_x"]["input_physics"]["pf_hexapole_norm"]),
                    ]
                    for r in sample_recs
                ],
                dtype=torch.float32,
                device=device,
            )
            ol_info = omnilearned_shortcut_excision(
                encoder.lm_proj,
                latent_features=lat_mean_x,
                spurious_factors=spur,
                invariant_physics_targets=phys_prot,
                rank_k=4,
                strength=0.85,
                enforce_bf16=True,
            )
            report["omnilearned_excision"] = ol_info

    return report


def _build_sft_example(
    processor: Any,
    prompt: str,
    target_text: str,
    system_prompt: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `(full_ids[1, L], labels[1, L])` with prompt tokens masked to `-100`."""
    prompt_ids = apply_chat_template_with_slots(
        processor, prompt, system_prompt=system_prompt, enable_thinking=False
    )[0]
    eos_id = processor.tokenizer.eos_token_id
    resp_ids = processor.tokenizer.encode(target_text, add_special_tokens=False)
    if eos_id is not None and (not resp_ids or resp_ids[-1] != int(eos_id)):
        resp_ids.append(int(eos_id))
    resp_t = torch.tensor(resp_ids, dtype=torch.long)
    full_ids = torch.cat([prompt_ids, resp_t], dim=0).unsqueeze(0)
    labels = torch.full_like(full_ids, -100)
    labels[0, prompt_ids.shape[0] :] = resp_t
    return full_ids, labels


def _run_sft_training(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    train_recs = load_jsonl(args.data_dir / "stage4_train.jsonl")
    _assert_train_records_clean(train_recs)

    model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base.config, "use_cache"):
        base.config.use_cache = False
    if hasattr(base.config, "text_config") and hasattr(base.config.text_config, "use_cache"):
        base.config.text_config.use_cache = False
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    # Unfreeze LoRA inside Quark (attn + MLP across layers 0..31 so physics reasoning can actually improve!)
    target_modules, _ = discover_joint_lora_targets(
        model,
        early_attn_layer_ids=parse_layer_spec("0..31"),
        target_vision_proj=False,
        target_mlp=True,
        target_vision_blocks=False,
        include_gdn_gates=True,
    )
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    embed_layer = model.get_input_embeddings()
    embed_dev = embed_layer.weight.device
    embed_dtype = embed_layer.weight.dtype
    d_model = int(embed_layer.weight.shape[1])

    encoder: FullProfilePlasmaEncoder | None = None
    slot_token = ""
    slot_token_id = -1
    wsp_report: dict[str, Any] = {}
    include_raw_text = args.arm == "multimodal_hybrid_wsp"

    if args.arm != "text_only_7scalar":
        slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)
        enc_cfg = FullProfileEncoderConfig(
            d_hidden=256,
            n_heads=8,
            n_layers=2,
            n_state_tokens=12,
            d_model=d_model,
            use_physics_anchors=(args.arm == "multimodal_hybrid_wsp"),
            use_vocab_anchors=True,
            n_vocab_anchors=64,
        )
        encoder = FullProfilePlasmaEncoder(enc_cfg).to(device=embed_dev, dtype=torch.float32)
        anchor_ids = _collect_physics_anchor_ids(processor.tokenizer)
        wsp_report = _prewarm_encoder_and_apply_wsp(
            encoder=encoder,
            train_records=train_recs,
            embed_weight=embed_layer.weight,
            anchor_ids=anchor_ids,
            prewarm_steps=args.prewarm_steps,
            apply_towerbridge=args.apply_towerbridge,
            towerbridge_shrinkage=args.towerbridge_shrinkage,
            apply_omnilearned=(args.arm == "multimodal_hybrid_wsp"),
            device=embed_dev,
            seed=args.seed,
        )
        encoder.train()
        print(f"STAGE4_PREWARM_WSP ({args.arm}): {json.dumps(wsp_report)}", flush=True)

    param_groups: list[dict[str, Any]] = [
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lora_lr, "weight_decay": 0.01}
    ]
    if encoder is not None:
        param_groups.append({"params": list(encoder.parameters()), "lr": args.encoder_lr, "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups)
    all_params = [p for pg in param_groups for p in pg["params"]]

    rng = random.Random(args.seed)
    t_idx_map = {"T1_beta_n": 0, "T2_li": 1, "T3_future_dbeta_n": 2}
    history: list[dict[str, Any]] = []
    warmup = max(1, int(0.08 * args.max_steps))

    for step in range(1, args.max_steps + 1):
        # Cosine LR schedule
        if step <= warmup:
            lr_mult = step / float(warmup)
        else:
            prog = (step - warmup) / max(float(args.max_steps - warmup), 1.0)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lora_lr * lr_mult
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = args.encoder_lr * lr_mult

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for acc_i in range(args.grad_accum):
            # 25% off-target general physics/math replay to prevent template hijack (2611.27089)
            if rng.random() < args.replay_ratio:
                q_txt, a_txt = OFF_TARGET_REPLAY_BANK[rng.randrange(len(OFF_TARGET_REPLAY_BANK))]
                f_ids, lbls = _build_sft_example(processor, q_txt, a_txt, BRIEF_STAGE4_SYS)
                f_ids, lbls = f_ids.to(embed_dev), lbls.to(embed_dev)
                clear_model_rope_deltas(model)
                out = model(input_ids=f_ids, labels=lbls)
                loss = out.loss / float(args.grad_accum)
                loss.backward()
                step_loss += float(loss.item())
                continue

            rec = train_recs[rng.randrange(len(train_recs))]
            if args.arm == "multimodal_direct":
                target_txt = f"Based on the raw profile and coil balance, State {rec['answer']} is higher.\nANSWER: {rec['answer']}"
            else:
                target_txt = rec["worked_trace"]

            if encoder is None:
                prompt = build_stage4_text_only_prompt(rec, full_raw_text=False)
                f_ids, lbls = _build_sft_example(processor, prompt, target_txt, BRIEF_STAGE4_SYS)
                f_ids, lbls = f_ids.to(embed_dev), lbls.to(embed_dev)
                clear_model_rope_deltas(model)
                out = model(input_ids=f_ids, labels=lbls)
                loss = out.loss / float(args.grad_accum)
            else:
                prompt = build_stage4_multimodal_prompt(
                    rec,
                    slot_token=slot_token,
                    n_state_tokens=encoder.config.n_state_tokens,
                    include_raw_text_invariants=include_raw_text,
                )
                f_ids, lbls = _build_sft_example(processor, prompt, target_txt, BRIEF_STAGE4_SYS)
                f_ids, lbls = f_ids.to(embed_dev), lbls.to(embed_dev)
                pbatch = collate_stage4_pair_batch([rec]).to(embed_dev)
                plasma_emb, aux_diff = encoder(pbatch)
                spliced = splice_plasma_embeddings(
                    embed_layer, f_ids, plasma_emb.to(dtype=embed_dtype), slot_token_id=slot_token_id
                )
                clear_model_rope_deltas(model)
                out = model(inputs_embeds=spliced, attention_mask=torch.ones_like(f_ids), labels=lbls)
                # Auxiliary antisymmetric direction loss keeps encoder physically grounded
                t_i = t_idx_map[rec["task_id"]]
                aux_lbl = torch.tensor([1.0 if rec["answer"] == "X" else 0.0], dtype=torch.float32, device=embed_dev)
                aux_loss = F.binary_cross_entropy_with_logits(aux_diff[:, t_i], aux_lbl)
                loss = (out.loss + 0.35 * aux_loss) / float(args.grad_accum)

            loss.backward()
            step_loss += float(loss.item())

        gn = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
        opt.step()
        if step == 1 or step % 25 == 0 or step == args.max_steps:
            rec_h = {"step": step, "loss": round(step_loss, 5), "grad_norm": round(gn, 4)}
            history.append(rec_h)
            print(f"STAGE4_SFT_STEP {step}/{args.max_steps}: {json.dumps(rec_h)}", flush=True)

    # Post-SFT OmniLearned shortcut excision pass for hybrid_wsp arm (ensures zero gradient re-leakage!)
    post_wsp: dict[str, Any] = {}
    if encoder is not None and args.arm == "multimodal_hybrid_wsp":
        encoder.eval()
        sample_recs = train_recs[: min(256, len(train_recs))]
        with torch.no_grad():
            sbatch = collate_stage4_pair_batch(sample_recs).to(embed_dev)
            lat_toks, _ = encoder.forward_latent(sbatch)
            lat_mean_x = lat_toks[:, : encoder.config.n_state_tokens, :].mean(dim=1)
            spur = torch.tensor(
                [[math.log(max(float(r["state_x"]["input_physics"][k]), 0.05)) for k in SPURIOUS_SCALE_KEYS] for r in sample_recs],
                dtype=torch.float32,
                device=embed_dev,
            )
            phys_prot = torch.tensor(
                [
                    [
                        float(r["state_x"]["targets"]["beta_n"] or 0.0),
                        float(r["state_x"]["targets"]["li"] or 0.0),
                        float(r["state_x"]["input_physics"]["q95_phys"]),
                        float(r["state_x"]["input_physics"]["te_peaking"]),
                        float(r["state_x"]["input_physics"]["pf_quadrupole_norm"]),
                        float(r["state_x"]["input_physics"]["pf_hexapole_norm"]),
                    ]
                    for r in sample_recs
                ],
                dtype=torch.float32,
                device=embed_dev,
            )
            post_wsp = omnilearned_shortcut_excision(
                encoder.lm_proj,
                latent_features=lat_mean_x,
                spurious_factors=spur,
                invariant_physics_targets=phys_prot,
                rank_k=4,
                strength=0.80,
                enforce_bf16=True,
            )
            print(f"STAGE4_POST_SFT_OMNILEARNED: {json.dumps(post_wsp)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out_dir))
    enc_meta = save_stage4_encoder(encoder, args.out_dir) if encoder is not None else None
    meta = {
        "schema_version": "hcpa_stage4_train_v1",
        "mode": "sft",
        "arm": args.arm,
        "include_raw_text_invariants": include_raw_text,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "grad_accum": args.grad_accum,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_lr": args.lora_lr,
        "encoder_lr": args.encoder_lr,
        "replay_ratio": args.replay_ratio,
        "wsp_pre_sft": wsp_report,
        "wsp_post_sft": post_wsp,
        "encoder_meta": enc_meta,
        "quark_revision": QUARK_REVISION,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (args.out_dir / "stage4_train_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def _compute_completion_logprobs(
    model: Any,
    embed_layer: nn.Module,
    prompt_ids: torch.Tensor,
    comp_ids: torch.Tensor,
    plasma_emb: torch.Tensor | None,
    slot_token_id: int,
) -> torch.Tensor:
    """Compute exact float32 per-token log-probabilities for `comp_ids` conditioned on prompt (+ plasma)."""
    dev = embed_layer.weight.device
    full_ids = torch.cat([prompt_ids, comp_ids], dim=1).to(dev)
    p_len = int(prompt_ids.shape[1])
    c_len = int(comp_ids.shape[1])
    clear_model_rope_deltas(model)
    if plasma_emb is not None:
        spliced = splice_plasma_embeddings(
            embed_layer, full_ids, plasma_emb.to(device=dev, dtype=embed_layer.weight.dtype), slot_token_id=slot_token_id
        )
        out = model(inputs_embeds=spliced, attention_mask=torch.ones_like(full_ids), use_cache=False)
    else:
        out = model(input_ids=full_ids, attention_mask=torch.ones_like(full_ids), use_cache=False)
    # Shift logits aligning positions [p_len-1 .. p_len+c_len-2] -> comp_ids [0 .. c_len-1]
    logits = out.logits[0, p_len - 1 : p_len + c_len - 1, :].float()
    logp = F.log_softmax(logits, dim=-1)
    tgt = comp_ids[0].to(dev)
    return logp.gather(1, tgt.unsqueeze(1)).squeeze(1)


def _run_grpo_rlvr(args: argparse.Namespace) -> dict[str, Any]:
    """Wave-2 Counterfactual-Pair GRPO / RLVR optimizing `<think>` directly on real DIII-D experimental outcomes."""
    assert args.init_ckpt is not None
    t0 = time.perf_counter()
    train_recs = load_jsonl(args.data_dir / "stage4_train.jsonl")
    _assert_train_records_clean(train_recs)
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        by_pair[r["pair_id"]].append(r)
    pairs = [v for v in by_pair.values() if len(v) == 2]

    init_meta = json.loads((args.init_ckpt / "stage4_train_meta.json").read_text(encoding="utf-8"))
    arm_type = str(init_meta["arm"])
    include_raw_text = bool(init_meta.get("include_raw_text_invariants", False))

    base_model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    model = PeftModel.from_pretrained(base_model, str(args.init_ckpt), adapter_name="default", is_trainable=True)
    # Load frozen reference adapter (~56 MiB, zero 2nd 9B copy!)
    model.load_adapter(str(args.init_ckpt), adapter_name="ref", is_trainable=False)
    model.set_adapter("default")

    embed_layer = model.get_input_embeddings()
    embed_dev = embed_layer.weight.device
    encoder: FullProfilePlasmaEncoder | None = None
    slot_token = ""
    slot_token_id = -1
    if arm_type != "text_only_7scalar":
        encoder = load_stage4_encoder(args.init_ckpt, device=embed_dev, dtype=torch.float32)
        slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad and "ref" not in n]
    if encoder is not None:
        trainable_params.extend(list(encoder.parameters()))
    opt = torch.optim.AdamW(trainable_params, lr=args.grpo_lr, weight_decay=0.01)

    rng = random.Random(args.seed)
    history: list[dict[str, Any]] = []
    g_size = int(args.group_size)
    base_inner = model.get_base_model()

    for step in range(1, args.max_steps + 1):
        pair_ab = pairs[rng.randrange(len(pairs))]
        rec_a, rec_b = pair_ab[0], pair_ab[1]

        # 1. Rollout phase (KV cache enabled, eval mode)
        model.eval()
        if encoder is not None:
            encoder.eval()
        if hasattr(base_inner, "gradient_checkpointing_disable"):
            base_inner.gradient_checkpointing_disable()
        if hasattr(base_inner.config, "use_cache"):
            base_inner.config.use_cache = True
        if hasattr(base_inner.config, "text_config") and hasattr(base_inner.config.text_config, "use_cache"):
            base_inner.config.text_config.use_cache = True

        roll_recs = [rec_a] * g_size + [rec_b] * g_size
        if encoder is None:
            roll_prompts = [build_stage4_text_only_prompt(r, full_raw_text=False) for r in roll_recs]
            roll_gens = generate_batch_budget_forced_think(
                model,
                processor,
                prompts=roll_prompts,
                think_max_new_tokens=args.grpo_think_tokens,
                final_max_new_tokens=args.grpo_final_tokens,
                batch_size=len(roll_recs),
                system_prompt=BRIEF_STAGE4_SYS,
                temperature=0.7,
                top_p=0.92,
                seed=args.seed + step * 101,
            )
        else:
            roll_prompts = [
                build_stage4_multimodal_prompt(
                    r,
                    slot_token=slot_token,
                    n_state_tokens=encoder.config.n_state_tokens,
                    include_raw_text_invariants=include_raw_text,
                )
                for r in roll_recs
            ]
            pbatch = collate_stage4_pair_batch(roll_recs).to(embed_dev)
            roll_gens = generate_batch_stage4_multimodal_bfthink(
                model,
                processor,
                encoder,
                prompts=roll_prompts,
                pair_batch=pbatch,
                slot_token_id=slot_token_id,
                think_max_new_tokens=args.grpo_think_tokens,
                final_max_new_tokens=args.grpo_final_tokens,
                batch_size=len(roll_recs),
                system_prompt=BRIEF_STAGE4_SYS,
                temperature=0.7,
                top_p=0.92,
                seed=args.seed + step * 101,
            )

        # 2. Verifiable counterfactual-pair rewards (Rao-Blackwellized X<->Y consistency!)
        ok_a = [
            1.0 if (parse_xy_answer(g.text, require_closed_think=False) == rec_a["answer"] and not g.hit_max_tokens) else 0.0
            for g in roll_gens[:g_size]
        ]
        ok_b = [
            1.0 if (parse_xy_answer(g.text, require_closed_think=False) == rec_b["answer"] and not g.hit_max_tokens) else 0.0
            for g in roll_gens[g_size:]
        ]
        mean_ok_a = float(np.mean(ok_a))
        mean_ok_b = float(np.mean(ok_b))

        def _branch_rewards(gens_sub: list[GenerationResult], ok_sub: list[float], partner_mean: float) -> np.ndarray:
            rew = []
            for g, ok in zip(gens_sub, ok_sub):
                r_base = 0.5 if ok > 0.5 else (-0.25 if parse_xy_answer(g.text, require_closed_think=False) is None else 0.0)
                r_cut = -0.25 if g.hit_max_tokens else 0.05
                r_pair = 1.0 * ok * partner_mean
                rew.append(r_base + r_cut + r_pair)
            return np.asarray(rew, dtype=np.float64)

        rew_a = _branch_rewards(roll_gens[:g_size], ok_a, mean_ok_b)
        rew_b = _branch_rewards(roll_gens[g_size:], ok_b, mean_ok_a)
        advs: list[float] = []
        active_indices: list[int] = []
        for offset, rew in ((0, rew_a), (g_size, rew_b)):
            sd = float(np.std(rew))
            if sd > 1e-6:
                norm_a = (rew - float(np.mean(rew))) / (sd + 1e-6)
                for j in range(g_size):
                    advs.append(float(norm_a[j]))
                    active_indices.append(offset + j)
            else:
                for _ in range(g_size):
                    advs.append(0.0)

        if not active_indices:
            history.append({"step": step, "skipped": True, "ok_a": mean_ok_a, "ok_b": mean_ok_b})
            continue

        # 3. Policy-gradient + Schulman k3 KL update (gradient checkpointing enabled, microbatch=1)
        model.train()
        if encoder is not None:
            encoder.train()
        if hasattr(base_inner.config, "use_cache"):
            base_inner.config.use_cache = False
        if hasattr(base_inner.config, "text_config") and hasattr(base_inner.config.text_config, "use_cache"):
            base_inner.config.text_config.use_cache = False
        if hasattr(base_inner, "gradient_checkpointing_enable"):
            base_inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        opt.zero_grad(set_to_none=True)
        total_pg = 0.0
        total_kl = 0.0
        n_act = 0
        for idx in active_indices:
            g = roll_gens[idx]
            comp_list = list(g.token_ids)[: args.grpo_think_tokens + args.grpo_final_tokens]
            if len(comp_list) < 2:
                continue
            rec = roll_recs[idx]
            p_ids = apply_chat_template_with_slots(
                processor, roll_prompts[idx], system_prompt=BRIEF_STAGE4_SYS, enable_thinking=True
            )
            c_ids = torch.tensor([comp_list], dtype=torch.long)

            # Frozen reference logprobs
            with torch.no_grad():
                model.set_adapter("ref")
                ref_pemb = encoder(collate_stage4_pair_batch([rec]).to(embed_dev))[0] if encoder is not None else None
                ref_lp = _compute_completion_logprobs(model, embed_layer, p_ids, c_ids, ref_pemb, slot_token_id)

            model.set_adapter("default")
            cur_pemb = encoder(collate_stage4_pair_batch([rec]).to(embed_dev))[0] if encoder is not None else None
            cur_lp = _compute_completion_logprobs(model, embed_layer, p_ids, c_ids, cur_pemb, slot_token_id)

            # Importance ratio (1-step on-policy: old_lp = cur_lp.detach()) + Schulman k3 KL
            ratio = torch.exp((cur_lp - cur_lp.detach()).clamp(-5.0, 5.0))
            adv_t = float(advs[idx])
            pg_loss = -(ratio * adv_t).mean()
            log_r = (ref_lp - cur_lp).clamp(-5.0, 5.0)
            kl_k3 = (torch.exp(log_r) - log_r - 1.0).mean()
            loss = (pg_loss + args.kl_beta * kl_k3) / float(max(len(active_indices), 1))
            loss.backward()
            total_pg += float(pg_loss.item())
            total_kl += float(kl_k3.item())
            n_act += 1

        # Off-target general-physics SFT anchor every 4th step to protect 50/50 general retention!
        if step % 4 == 0:
            q_txt, a_txt = OFF_TARGET_REPLAY_BANK[rng.randrange(len(OFF_TARGET_REPLAY_BANK))]
            f_ids, lbls = _build_sft_example(processor, q_txt, a_txt, BRIEF_STAGE4_SYS)
            f_ids, lbls = f_ids.to(embed_dev), lbls.to(embed_dev)
            clear_model_rope_deltas(model)
            rep_loss = 0.25 * model(input_ids=f_ids, labels=lbls).loss
            rep_loss.backward()

        gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        opt.step()

        row_h = {
            "step": step,
            "ok_a": round(mean_ok_a, 3),
            "ok_b": round(mean_ok_b, 3),
            "pg_loss": round(total_pg / max(n_act, 1), 5),
            "kl_k3": round(total_kl / max(n_act, 1), 5),
            "grad_norm": round(gn, 4),
        }
        history.append(row_h)
        if step == 1 or step % 5 == 0 or step == args.max_steps:
            print(f"STAGE4_GRPO_STEP {step}/{args.max_steps}: {json.dumps(row_h)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("default")
    model.save_pretrained(str(args.out_dir), selected_adapters=["default"])
    enc_meta = save_stage4_encoder(encoder, args.out_dir) if encoder is not None else None
    meta = {
        "schema_version": "hcpa_stage4_train_v1",
        "mode": "grpo",
        "arm": arm_type,
        "init_ckpt": str(args.init_ckpt),
        "include_raw_text_invariants": include_raw_text,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "group_size": g_size,
        "grpo_lr": args.grpo_lr,
        "kl_beta": args.kl_beta,
        "encoder_meta": enc_meta,
        "quark_revision": QUARK_REVISION,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (args.out_dir / "stage4_train_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Stage-4 PGMR trainer (SFT+WSP & GRPO/RLVR).")
    p.add_argument("--mode", type=str, required=True, choices=["sft", "grpo"])
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--quark-dir", type=Path, default=resolve_quark_dir(None))
    p.add_argument(
        "--arm",
        type=str,
        default="multimodal_cot",
        choices=["multimodal_cot", "multimodal_direct", "multimodal_hybrid_wsp", "text_only_7scalar"],
    )
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--prewarm-steps", type=int, default=200)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-lr", type=float, default=1.5e-4)
    p.add_argument("--encoder-lr", type=float, default=5e-4)
    p.add_argument("--replay-ratio", type=float, default=0.25)
    p.add_argument("--apply-towerbridge", action="store_true", default=False)
    p.add_argument("--towerbridge-shrinkage", type=float, default=0.15)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--grpo-lr", type=float, default=2e-5)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--grpo-think-tokens", type=int, default=512)
    p.add_argument("--grpo-final-tokens", type=int, default=192)
    args = p.parse_args()

    if args.mode == "sft":
        meta = _run_sft_training(args)
    else:
        meta = _run_grpo_rlvr(args)
    print(f"STAGE4_TRAIN_COMPLETE mode={args.mode} out={args.out_dir} elapsed_s={meta['elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
