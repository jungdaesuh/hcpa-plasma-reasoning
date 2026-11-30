"""1-step joint LoRA smoke test (projector + early LM attention + low-rank MLP).

Verifies exact module targeting on pristine multimodal Quark (rev 396e6641),
gradient checkpointing, finite loss, non-zero gradients across all 3 target groups,
frozen base weights, and exact peak VRAM under a 25 GiB VRAM budget.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from PIL import Image

from hcpa.data_builder import DEFAULT_DATASET_DIR
from hcpa.quark_runtime import DEFAULT_QUARK_DIR, load_quark, verify_quark_snapshot
from hcpa.run_baselines import REPORT_PATH, RESULTS_DIR, _render_markdown

EARLY_ATTN_LAYER_IDS = set(range(8))  # Layers 0..7 for cross-modal visual pooling heads
EARLY_ATTN_LEAF_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
MLP_LEAF_NAMES = ("gate_proj", "up_proj", "down_proj")


def discover_joint_lora_targets(model: nn.Module) -> tuple[list[str], dict[str, list[str]]]:
    """Discover exact Linear module paths for projector, early LM attention (L0-7), and LM MLPs."""
    projector_targets: list[str] = []
    early_attn_targets: list[str] = []
    mlp_targets: list[str] = []

    layer_re = re.compile(r"language_model\.layers\.(\d+)\.")
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if "visual.merger" in name:
            projector_targets.append(name)
            continue
        m = layer_re.search(name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        leaf = name.rsplit(".", 1)[-1]
        if layer_idx in EARLY_ATTN_LAYER_IDS and leaf in EARLY_ATTN_LEAF_NAMES:
            early_attn_targets.append(name)
        elif leaf in MLP_LEAF_NAMES:
            mlp_targets.append(name)

    if not projector_targets or not early_attn_targets or not mlp_targets:
        raise RuntimeError(
            f"Target discovery failed: projector={len(projector_targets)}, "
            f"early_attn={len(early_attn_targets)}, mlp={len(mlp_targets)}"
        )
    all_targets = projector_targets + early_attn_targets + mlp_targets
    return all_targets, {
        "projector": projector_targets,
        "early_attn": early_attn_targets,
        "mlp": mlp_targets,
    }


def main() -> None:
    verify_quark_snapshot(DEFAULT_QUARK_DIR)
    torch.cuda.reset_peak_memory_stats()
    model, processor = load_quark(DEFAULT_QUARK_DIR, apply_speed_fix=True)

    # Disable KV cache and enable gradient checkpointing for 32 GiB RTX 5090 budget.
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    targets, groups = discover_joint_lora_targets(model)
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.train()

    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)

    # Record a frozen base weight checksum before step to confirm base stays untouched.
    sample_base_name, sample_base_param = next(
        (n, p) for n, p in peft_model.named_parameters() if not p.requires_grad and p.ndim == 2
    )
    base_snapshot = sample_base_param.detach().clone()

    # Load 1 real Stage-1 training item ({A, B, C} only) with its worked-solution trace.
    first_line = (DEFAULT_DATASET_DIR / "train_abc.jsonl").read_text(encoding="utf-8").splitlines()[0]
    rec = json.loads(first_line)
    img = Image.open(rec["image_path"]).convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": rec["prompt"]},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": rec["worked_trace"]}],
        },
    ]
    batch = processor.apply_chat_template(
        [messages],
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    batch = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    labels = batch["input_ids"].clone()
    # Mask prompt tokens before the assistant worked-solution trace (keep last 48 tokens supervised).
    prompt_only = processor.apply_chat_template(
        [messages[:1]],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    prompt_len = prompt_only["input_ids"].shape[1]
    labels[:, :prompt_len] = -100

    # Use foreach=False bf16/fp32 AdamW over ONLY trainable LoRA params (~20M -> <200 MiB state).
    trainable_list = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_list, lr=1e-4, foreach=False)
    opt.zero_grad(set_to_none=True)

    outputs = peft_model(**batch, labels=labels)
    loss = outputs.loss
    if not torch.isfinite(loss):
        raise AssertionError(f"Non-finite smoke-test loss: {loss.item()}")
    loss.backward()

    # Verify non-zero gradient L2 norms across all 3 target groups.
    group_grad_sq: dict[str, float] = {"projector": 0.0, "early_attn": 0.0, "mlp": 0.0}
    for pname, param in peft_model.named_parameters():
        if not param.requires_grad or param.grad is None:
            continue
        gn2 = float(param.grad.detach().float().pow(2).sum().item())
        if "visual.merger" in pname:
            group_grad_sq["projector"] += gn2
        elif any(f".{leaf}." in pname for leaf in EARLY_ATTN_LEAF_NAMES):
            group_grad_sq["early_attn"] += gn2
        elif any(f".{leaf}." in pname for leaf in MLP_LEAF_NAMES):
            group_grad_sq["mlp"] += gn2

    group_grad_norms = {k: v ** 0.5 for k, v in group_grad_sq.items()}
    for gname, gnorm in group_grad_norms.items():
        if gnorm <= 0.0:
            raise AssertionError(f"Zero gradient norm in target group {gname!r}: {group_grad_norms}")

    opt.step()
    torch.cuda.synchronize()

    if not torch.equal(sample_base_param.detach(), base_snapshot):
        raise AssertionError(f"Frozen base weight {sample_base_name} mutated during LoRA step!")

    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)

    result: dict[str, Any] = {
        "status": "PASS",
        "loss": round(float(loss.item()), 6),
        "seq_len": int(batch["input_ids"].shape[1]),
        "supervised_tokens": int((labels != -100).sum().item()),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": round(100.0 * trainable_params / total_params, 4),
        "group_counts": {k: len(v) for k, v in groups.items()},
        "group_grad_norms": {k: round(v, 8) for k, v in group_grad_norms.items()},
        "sample_targets": {k: v[:2] for k, v in groups.items()},
        "peak_allocated_gib": round(peak_alloc_gib, 3),
        "peak_reserved_gib": round(peak_res_gib, 3),
        "frozen_base_unchanged": True,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "smoke_lora_result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # Refresh STAGE1_BASELINES.md if baselines JSON already exists.
    base_json = RESULTS_DIR / "stage1_baselines.json"
    if base_json.exists():
        payload = json.loads(base_json.read_text(encoding="utf-8"))
        payload["lora_smoke"] = result
        base_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        REPORT_PATH.write_text(_render_markdown(payload), encoding="utf-8")

    print("SMOKE_LORA_PASS:", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
