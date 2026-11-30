"""Phase 0 + Phase 1 GPU verification for Stage 3 native raw-tensor plasma encoder.

Runs cleanly on GPU workstations or cluster nodes (honoring HCPA_* env vars):
  1. Verifies `inputs_embeds` forward, greedy `.generate()`, PEFT `disable_adapter()`,
     `resolve_slot_token`, `ContinuousPlasmaEncoder`, `splice_plasma_embeddings`,
     frozen-base gradient flow, and `generate_batch_with_plasma` on pristine Quark.
  2. Replays saved Wave-4 Stage-2 Pass-1 outputs (`s303` synth `G_collisionality` opposing
     and `s101` synth invariance) under `enable_thinking=False` (1280 tok) vs
     `enable_thinking=True` (1536 tok) to isolate the exact `G_collisionality` fix.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import json
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model

from hcpa.plasma_encoder import (
    ContinuousPlasmaEncoder,
    PlasmaEncoderConfig,
    PlasmaPairBatch,
    generate_batch_with_plasma,
    render_tensor_readout_all7_prompt,
    resolve_slot_token,
    splice_plasma_embeddings,
)
from hcpa.quark_runtime import (
    generate_batch,
    get_stop_token_ids,
    load_quark,
    resolve_quark_dir,
    trim_generated_ids,
)
from hcpa.stage2_eval import (
    CONCISE_SYSTEM_PROMPT,
    build_pass2_decoupled_prompt,
    load_jsonl,
    resolve_default_dataset_dir,
    resolve_default_results_dir,
    score_opposing_and_invariance,
)
from hcpa.wordings import parse_xy_answer


def run_inputs_embeds_and_encoder_check(model: Any, processor: Any) -> dict[str, Any]:
    """Verify exact forward/generate/grad parity and full `ContinuousPlasmaEncoder` splice on Quark."""
    processor.tokenizer.padding_side = "left"
    stop_ids = get_stop_token_ids(model, processor)
    stop_set = set(stop_ids)
    pad_id = processor.tokenizer.pad_token_id

    slot_tok, slot_id = resolve_slot_token(processor.tokenizer, model)

    prompts = [
        "State X has temperature 2 keV and State Y has temperature 4 keV. Which has higher Spitzer resistivity? End with ANSWER: X or ANSWER: Y.",
        "What is 17 * 23? End with ANSWER: <number>.",
    ]
    convs = [
        [
            {"role": "system", "content": [{"type": "text", "text": CONCISE_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": p}]},
        ]
        for p in prompts
    ]
    enc = processor.apply_chat_template(
        convs,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        enable_thinking=False,
    )
    input_ids = enc["input_ids"].to("cuda")
    attention_mask = enc["attention_mask"].to("cuda")
    in_len = int(input_ids.shape[1])

    embed_layer = model.get_input_embeddings()
    embed_rms = float(embed_layer.weight.detach().float().pow(2).mean(dim=-1).sqrt().mean().item())
    embed_dim = int(embed_layer.weight.shape[1])

    with torch.no_grad():
        inputs_embeds = embed_layer(input_ids)
        logits_ids = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits.float()
        logits_emb = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False).logits.float()
        fwd_max_abs = float((logits_ids - logits_emb).abs().max().item())

        gen_kwargs = {
            "do_sample": False,
            "max_new_tokens": 48,
            "pad_token_id": pad_id,
            "eos_token_id": stop_ids,
        }
        out_ids = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
        out_emb = model.generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **gen_kwargs)

    ids_new = out_ids[:, in_len:].cpu()
    emb_shape = tuple(int(x) for x in out_emb.shape)
    ids_shape = tuple(int(x) for x in out_ids.shape)
    emb_has_prompt_prefix = emb_shape[1] >= in_len and emb_shape[1] == ids_shape[1]
    emb_new = out_emb[:, in_len:].cpu() if emb_has_prompt_prefix else out_emb.cpu()

    texts_ids = [
        processor.tokenizer.decode(trim_generated_ids(r.tolist(), stop_set, 48, pad_id)[0], skip_special_tokens=True)
        for r in ids_new
    ]
    texts_emb = [
        processor.tokenizer.decode(trim_generated_ids(r.tolist(), stop_set, 48, pad_id)[0], skip_special_tokens=True)
        for r in emb_new
    ]
    exact_gen_match = texts_ids == texts_emb

    # End-to-end test of ContinuousPlasmaEncoder + splice_plasma_embeddings + backward grad flow
    for p in model.parameters():
        p.requires_grad_(False)
    plasma_cfg = PlasmaEncoderConfig(d_model=embed_dim, target_embed_rms=embed_rms)
    plasma_enc = ContinuousPlasmaEncoder(plasma_cfg).to(device="cuda", dtype=torch.bfloat16)
    plasma_enc.set_target_embed_rms_from_model(model)
    p_prompt = render_tensor_readout_all7_prompt(slot_tok, plasma_cfg.n_plasma_tokens)
    p_convs = [
        [
            {"role": "system", "content": [{"type": "text", "text": CONCISE_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": p_prompt}]},
            {"role": "assistant", "content": [{"type": "text", "text": "n_e(Y)/n_e(X) = 1.50x"}]},
        ]
        for _ in range(2)
    ]
    p_enc = processor.apply_chat_template(
        p_convs,
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        enable_thinking=False,
    )
    p_ids = p_enc["input_ids"].to("cuda")
    p_mask = p_enc["attention_mask"].to("cuda")
    p_labels = p_ids.clone()
    p_labels[p_mask == 0] = -100
    p_labels[:, :-8] = -100

    pair_batch = PlasmaPairBatch(
        state_x_norm=torch.full((2, 7), 0.4, dtype=torch.float32),
        state_y_norm=torch.full((2, 7), 0.6, dtype=torch.float32),
    )
    plasma_toks = plasma_enc(pair_batch)
    spliced = splice_plasma_embeddings(embed_layer, p_ids, plasma_toks, slot_token_id=slot_id)
    out_grad = model(inputs_embeds=spliced, attention_mask=p_mask, labels=p_labels, use_cache=False)
    out_grad.loss.backward()
    enc_grad_norms = [float(p.grad.float().norm().item()) for p in plasma_enc.parameters() if p.grad is not None]
    grad_ok = len(enc_grad_norms) > 0 and max(enc_grad_norms) > 0.0 and bool(torch.isfinite(out_grad.loss).item())

    # End-to-end greedy generation through `generate_batch_with_plasma`
    plasma_enc.eval()
    plasma_gen = generate_batch_with_plasma(
        model,
        processor,
        plasma_enc,
        prompts=[p_prompt, p_prompt],
        plasma_batch=pair_batch,
        slot_token_id=slot_id,
        enable_thinking=False,
        max_new_tokens=24,
        batch_size=2,
        system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    del out_grad, spliced, plasma_toks, p_ids, p_mask, p_labels, plasma_enc
    torch.cuda.empty_cache()

    # Verify PEFT wrapper + disable_adapter() compatibility with inputs_embeds.
    peft_cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["model.language_model.layers.0.mlp.gate_proj"])
    peft_model = get_peft_model(model, peft_cfg)
    peft_model.eval()
    with torch.no_grad():
        with peft_model.disable_adapter():
            logits_dis = peft_model(
                inputs_embeds=embed_layer(input_ids), attention_mask=attention_mask, use_cache=False
            ).logits.float()
            dis_max_abs = float((logits_ids - logits_dis).abs().max().item())
    base_restored = peft_model.unload()
    del peft_model, logits_ids, logits_emb, logits_dis
    torch.cuda.empty_cache()

    return {
        "slot_token": slot_tok,
        "slot_token_id": slot_id,
        "embed_dim": embed_dim,
        "embed_weight_rms": round(embed_rms, 6),
        "forward_max_abs_diff": fwd_max_abs,
        "out_ids_shape": ids_shape,
        "out_emb_shape": emb_shape,
        "generate_embeds_returns_new_only": not emb_has_prompt_prefix,
        "exact_greedy_generate_match": exact_gen_match,
        "texts_ids": texts_ids,
        "texts_emb": texts_emb,
        "plasma_encoder_grad_flow_ok": grad_ok,
        "plasma_encoder_n_params_with_grad": len(enc_grad_norms),
        "plasma_encoder_max_grad_norm": round(max(enc_grad_norms), 6) if enc_grad_norms else 0.0,
        "plasma_generate_sample": [r.text[:120] for r in plasma_gen],
        "peft_disable_adapter_max_abs_diff": dis_max_abs,
        "_base_restored": base_restored,
    }


def _load_saved_pass1_map(items_jsonl: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for ln in items_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if row.get("suite") == "synth" and row.get("condition") == "intact":
            out[row["member_id"]] = str(row["pass1_text"])
    return out


def run_pass2_diagnostic(model: Any, processor: Any) -> dict[str, Any]:
    """Replay saved Stage-2 Pass-1 ratios on G_collisionality (s303) and invariance (s101)."""
    ds_dir = resolve_default_dataset_dir()
    res_dir = resolve_default_results_dir()
    synth_recs = load_jsonl(ds_dir / "eval_defg_synth.jsonl")

    g_src = res_dir / "eval_w4_twopass_a7_s303.items.jsonl"
    if not g_src.exists():
        g_src = res_dir / "eval_w4_twopass_a7_s202.items.jsonl"
    p1_g = _load_saved_pass1_map(g_src)
    p1_s101 = _load_saved_pass1_map(res_dir / "eval_w4_twopass_a7_s101.items.jsonl")

    g_recs = [r for r in synth_recs if r["law_id"] == "G_collisionality" and r["pair_kind"] == "opposing_pair"]
    inv_recs = [r for r in synth_recs if r["pair_kind"] == "invariance_pair"]

    g_prompts = [build_pass2_decoupled_prompt(r["prompt"], p1_g[r["member_id"]]) for r in g_recs]
    inv_prompts = [build_pass2_decoupled_prompt(r["prompt"], p1_s101[r["member_id"]]) for r in inv_recs]

    configs = [
        ("concise_1280", False, 1280, CONCISE_SYSTEM_PROMPT),
        ("think_1536", True, 1536, CONCISE_SYSTEM_PROMPT),
    ]
    report: dict[str, Any] = {"g_source_items": g_src.name}
    for name, think, max_tok, sys_p in configs:
        t0 = time.perf_counter()
        g_res = generate_batch(
            model,
            processor,
            g_prompts,
            images=None,
            enable_thinking=think,
            max_new_tokens=max_tok,
            batch_size=24,
            system_prompt=sys_p,
        )
        g_preds = [parse_xy_answer(r.text) for r in g_res]
        g_stats, _, _ = score_opposing_and_invariance(
            g_recs, g_preds, [r.hit_max_tokens for r in g_res], [r.new_tokens for r in g_res]
        )

        inv_res = generate_batch(
            model,
            processor,
            inv_prompts,
            images=None,
            enable_thinking=think,
            max_new_tokens=max_tok,
            batch_size=24,
            system_prompt=sys_p,
        )
        inv_preds = [parse_xy_answer(r.text) for r in inv_res]
        inv_stats, _, _ = score_opposing_and_invariance(
            inv_recs, inv_preds, [r.hit_max_tokens for r in inv_res], [r.new_tokens for r in inv_res]
        )
        elapsed = round(time.perf_counter() - t0, 2)
        report[name] = {
            "enable_thinking": think,
            "max_new_tokens": max_tok,
            "elapsed_s": elapsed,
            "G_opposing": {
                "hcpa": g_stats["hcpa"],
                "hcpa_hits": g_stats["hcpa_hits"],
                "n_pairs": g_stats["n_opposing_pairs"],
                "item_acc": g_stats["item_acc"],
                "cutoff_rate": g_stats["cutoff_rate"],
                "mean_new_tokens": g_stats["mean_new_tokens"],
                "sample_tail": g_res[0].text[-260:],
            },
            "s101_invariance": {
                "consistency": inv_stats["invariance_consistency"],
                "both_correct": inv_stats["invariance_both_correct"],
                "cutoff_rate": inv_stats["cutoff_rate"],
                "mean_new_tokens": inv_stats["mean_new_tokens"],
            },
        }
    return report


def main() -> None:
    torch.cuda.reset_peak_memory_stats()
    quark_dir = resolve_quark_dir(None)
    model, processor = load_quark(quark_dir, apply_speed_fix=False)
    check_a = run_inputs_embeds_and_encoder_check(model, processor)
    model = check_a.pop("_base_restored")
    check_b = run_pass2_diagnostic(model, processor)
    out = {
        "inputs_embeds_check": check_a,
        "pass2_replay_diagnostic": check_b,
        "vram_gib": {
            "allocated_peak": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "reserved_peak": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
        },
    }
    out_path = resolve_default_results_dir() / "stage3_phase0_check.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("PHASE0_DONE:", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
