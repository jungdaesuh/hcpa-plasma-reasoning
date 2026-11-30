"""Production multi-seed Stage-2A Joint LoRA trainer on pristine multimodal Quark.

Trains joint low-rank LoRA adapters across:
  1. Vision projector (`visual.merger` linear layers),
  2. Early LM attention layers (configurable e.g. `0..7` or `0..11`), and
  3. LM MLP projections (`gate_proj`, `up_proj`, `down_proj`),

strictly on training laws {A_observables, B_electron_pressure, C_magnetic_pressure}
and `TRAIN_WORDING_FAMILIES` (`train_*`), optionally interleaved with disjoint
off-target general physics/math text replay batches (`image_path: null`) to maintain
>= 98% off-target retention, plus optional branch-contrastive / pair-aware decision-token
margin supervision on opposing {A, B, C} pairs (zero extra VRAM).

Hard anti-leakage runtime guards refuse ANY record belonging to `HELDOUT_LAWS`
({D, E, F, G}), `EVAL_WORDING_FAMILIES`, `GENERAL_RETENTION_SUITE`,
`TEXT_LAW_KNOWLEDGE_SUITE`, or sealed/exam shot registries.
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
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from PIL import Image

from hcpa.physics_laws import HELDOUT_LAWS, TRAIN_LAWS
from hcpa.quark_runtime import (
    DEFAULT_QUARK_DIR,
    QUARK_REVISION,
    compute_processor_fingerprint,
    generate_batch,
    load_quark,
    verify_quark_snapshot,
)
from hcpa.stage2_eval import (
    CONCISE_SYSTEM_PROMPT,
    FORBIDDEN_SEALED_MARKERS,
    PHYSICS_FIRST_SYSTEM_PROMPT,
    SYSTEM_PROMPT_PRESETS,
    resolve_default_quark_dir,
    resolve_image_path,
    resolve_system_prompt,
    verify_dataset_manifest,
)
from hcpa.wordings import (
    EVAL_WORDING_FAMILIES,
    READOUT_ALL7_CHANNELS,
    TRAIN_WORDING_FAMILIES,
    assert_prompt_leak_free,
    build_general_retention_suite,
    build_text_law_knowledge_suite,
    parse_readout_all7_ratios,
    parse_xy_answer,
)

EARLY_ATTN_LEAF_NAMES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "out_proj",
)
GDN_GATE_LEAF_NAMES: tuple[str, ...] = (
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
)
MLP_LEAF_NAMES: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")

# Substrings strictly forbidden anywhere in training / replay law_id, prompts, or traces.
HELDOUT_LAW_LEAK_MARKERS: tuple[str, ...] = (
    "d_spitzer",
    "e_alfven",
    "f_greenwald",
    "g_collisionality",
    "spitzer",
    "alfven",
    "alfvén",
    "greenwald",
    "collisionality",
    "nu*",
)

DEFAULT_STAGE2_DATA_DIR = Path(
    os.environ.get("HCPA_STAGE2_DATA_DIR", "./artifacts/stage2_data")
)


def resolve_default_stage2_data_dir() -> Path:
    if os.environ.get("HCPA_STAGE2_DATA_DIR"):
        return Path(os.environ["HCPA_STAGE2_DATA_DIR"])
    for var in ("HCPA_ARTIFACTS_DIR", "HCPA_ARTIFACT_DIR"):
        if os.environ.get(var):
            return Path(os.environ[var]) / "stage2_data"
    if os.environ.get("HCPA_DATA_DIR"):
        return Path(os.environ["HCPA_DATA_DIR"])
    return DEFAULT_STAGE2_DATA_DIR


def parse_layer_spec(spec: str, max_layers: int = 32) -> set[int]:
    """Parse layer spec like '0..7', '0-11', '0,1,2,3', 'all', or 'none'."""
    s = spec.strip().lower()
    if not s or s == "none":
        return set()
    if s == "all":
        return set(range(max_layers))
    layers: set[int] = set()
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ".." in tok:
            a, b = tok.split("..", 1)
            lo, hi = int(a), int(b)
            if lo > hi or lo < 0:
                raise ValueError(f"Invalid layer range {tok!r}")
            layers.update(range(lo, hi + 1))
        elif "-" in tok:
            a, b = tok.split("-", 1)
            lo, hi = int(a), int(b)
            if lo > hi or lo < 0:
                raise ValueError(f"Invalid layer range {tok!r}")
            layers.update(range(lo, hi + 1))
        else:
            val = int(tok)
            if val < 0:
                raise ValueError(f"Negative layer index {val}")
            layers.add(val)
    return layers


def discover_joint_lora_targets(
    model: nn.Module,
    early_attn_layer_ids: set[int],
    target_vision_proj: bool = True,
    target_mlp: bool = True,
    mlp_layer_ids: set[int] | None = None,
    target_vision_blocks: bool = False,
    include_gdn_gates: bool = False,
) -> tuple[list[str], dict[str, list[str]]]:
    """Discover exact nn.Linear module paths for vision blocks, projector, early attention, and LM MLPs."""
    vision_targets: list[str] = []
    projector_targets: list[str] = []
    early_attn_targets: list[str] = []
    mlp_targets: list[str] = []
    attn_leaves = EARLY_ATTN_LEAF_NAMES + (GDN_GATE_LEAF_NAMES if include_gdn_gates else ())

    layer_re = re.compile(r"language_model\.layers\.(\d+)\.")
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if target_vision_blocks and "visual.blocks." in name:
            vision_targets.append(name)
            continue
        if target_vision_proj and "visual.merger" in name:
            projector_targets.append(name)
            continue
        m = layer_re.search(name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        leaf = name.rsplit(".", 1)[-1]
        if early_attn_layer_ids and layer_idx in early_attn_layer_ids and leaf in attn_leaves:
            early_attn_targets.append(name)
        elif target_mlp and leaf in MLP_LEAF_NAMES:
            if mlp_layer_ids is None or layer_idx in mlp_layer_ids:
                mlp_targets.append(name)

    if target_vision_blocks and not vision_targets:
        raise RuntimeError("Target discovery failed: requested vision blocks but found 0 visual.blocks.* Linear layers")
    if target_vision_proj and not projector_targets:
        raise RuntimeError("Target discovery failed: requested vision projector but found 0 visual.merger Linear layers")
    if early_attn_layer_ids and not early_attn_targets:
        raise RuntimeError(
            f"Target discovery failed: requested early_attn layers {sorted(early_attn_layer_ids)} but found 0 modules"
        )
    if target_mlp and not mlp_targets:
        raise RuntimeError("Target discovery failed: requested LM MLPs but found 0 modules")

    all_targets = vision_targets + projector_targets + early_attn_targets + mlp_targets
    if not all_targets:
        raise RuntimeError(
            "No LoRA target modules enabled! Enable at least one of vision_blocks, vision_proj, early_attn, or mlp."
        )
    return all_targets, {
        "vision": vision_targets,
        "projector": projector_targets,
        "early_attn": early_attn_targets,
        "mlp": mlp_targets,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def validate_training_records(
    records: list[dict[str, Any]],
    data_dir: Path,
    split_label: str = "train",
    require_worked_trace: bool = True,
    require_images: bool = True,
) -> None:
    """Hard runtime anti-leakage assertions on EVERY training/replay/val record.

    Refuses:
      - Any law_id in HELDOUT_LAWS or any held-out law keyword in law_id/prompt/worked_trace.
      - Any wording_family in EVAL_WORDING_FAMILIES or prefixed with 'eval_'.
      - Any multimodal record whose law_id is not in TRAIN_LAWS or wording_family not in TRAIN_WORDING_FAMILIES.
      - Any exact prompt overlap with GENERAL_RETENTION_SUITE or TEXT_LAW_KNOWLEDGE_SUITE.
      - Any sealed/exam shot path marker.
      - Any missing/empty worked_trace when `require_worked_trace=True`.
    """
    heldout_set = set(HELDOUT_LAWS)
    train_law_set = set(TRAIN_LAWS)
    eval_fam_set = set(EVAL_WORDING_FAMILIES.keys())
    train_fam_set = set(TRAIN_WORDING_FAMILIES.keys())

    def _norm_ws(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())

    retention_prompts = {_norm_ws(it.prompt) for it in build_general_retention_suite()}
    text_law_prompts = {_norm_ws(it.prompt) for it in build_text_law_knowledge_suite()}
    banned_prompts = retention_prompts | text_law_prompts

    for idx, rec in enumerate(records):
        rec_id = rec.get("member_id") or rec.get("item_id") or f"{split_label}[{idx}]"
        law_id = str(rec.get("law_id") or "")
        wording_family = str(rec.get("wording_family") or "")
        pair_kind = str(rec.get("pair_kind") or "")
        prompt = str(rec.get("prompt") or "")
        worked_trace = rec.get("worked_trace")
        image_path = rec.get("image_path")
        is_readout_all7 = (
            "readout_all7" in pair_kind
            or wording_family == "train_readout_all7"
            or str(rec.get("answer") or "").upper() == "READOUT"
        )

        # 0. Hard ban on sealed/exam shot markers in ANY record metadata (multimodal OR replay).
        meta_blob = json.dumps(rec, sort_keys=True).lower()
        for bad in FORBIDDEN_SEALED_MARKERS:
            if bad in meta_blob:
                raise AssertionError(f"ANTI-LEAKAGE VIOLATION ({split_label}): sealed marker {bad!r} in {rec_id}")

        # 1. Hard ban on held-out {D, E, F, G} laws.
        if law_id in heldout_set:
            raise AssertionError(f"ANTI-LEAKAGE VIOLATION ({split_label}): held-out law_id={law_id!r} in {rec_id}")
        law_low = law_id.lower()
        prompt_low = _norm_ws(prompt)
        trace_low = str(worked_trace or "").lower()
        for bad in HELDOUT_LAW_LEAK_MARKERS:
            if bad in law_low or bad in prompt_low or bad in trace_low:
                raise AssertionError(
                    f"ANTI-LEAKAGE VIOLATION ({split_label}): held-out law marker {bad!r} found in {rec_id}"
                )

        # 2. Hard ban on EVAL_WORDING_FAMILIES.
        if wording_family in eval_fam_set or wording_family.lower().startswith("eval_"):
            raise AssertionError(
                f"ANTI-LEAKAGE VIOLATION ({split_label}): eval wording_family={wording_family!r} in {rec_id}"
            )

        # 3. Hard ban on overlap with GENERAL_RETENTION_SUITE or TEXT_LAW_KNOWLEDGE_SUITE.
        if prompt_low in banned_prompts:
            raise AssertionError(
                f"ANTI-LEAKAGE VIOLATION ({split_label}): prompt overlaps eval text suite in {rec_id}"
            )

        # 4. Worked-solution trace supervision check.
        if require_worked_trace:
            if not isinstance(worked_trace, str) or not worked_trace.strip():
                raise AssertionError(f"Missing/empty worked_trace in {split_label} record {rec_id}")
            if is_readout_all7:
                # 7-channel dimensionless ratio readout table verified via canonical wordings parser.
                parsed_all7 = parse_readout_all7_ratios(worked_trace, allow_partial=False)
                if parsed_all7 is None:
                    raise AssertionError(
                        f"readout_all7 worked_trace failed parse_readout_all7_ratios(allow_partial=False) in {rec_id}"
                    )
            else:
                if "answer:" not in trace_low:
                    raise AssertionError(f"worked_trace missing 'ANSWER:' line in {split_label} record {rec_id}")

        # 5. Multimodal-specific checks.
        if image_path is not None:
            if is_readout_all7:
                if law_id != "A_observables":
                    raise AssertionError(
                        f"ANTI-LEAKAGE VIOLATION ({split_label}): readout_all7 record {rec_id} must use "
                        f"law_id='A_observables', got {law_id!r}"
                    )
                allowed_readout_fams = train_fam_set | {"train_readout_all7"}
                if wording_family not in allowed_readout_fams:
                    raise AssertionError(
                        f"ANTI-LEAKAGE VIOLATION ({split_label}): readout_all7 record {rec_id} has "
                        f"wording_family={wording_family!r} not in {sorted(allowed_readout_fams)}"
                    )
                if str(rec.get("answer") or "").upper() not in ("READOUT", "X", "Y"):
                    raise AssertionError(
                        f"readout_all7 {split_label} record {rec_id} has invalid answer={rec.get('answer')!r}"
                    )
            else:
                if law_id not in train_law_set:
                    raise AssertionError(
                        f"ANTI-LEAKAGE VIOLATION ({split_label}): multimodal record {rec_id} has law_id={law_id!r} not in {TRAIN_LAWS}"
                    )
                if wording_family not in train_fam_set:
                    raise AssertionError(
                        f"ANTI-LEAKAGE VIOLATION ({split_label}): multimodal record {rec_id} has wording_family={wording_family!r} "
                        f"not in {sorted(train_fam_set)}"
                    )
                if rec.get("answer") not in ("X", "Y"):
                    raise AssertionError(
                        f"Multimodal {split_label} record {rec_id} has invalid answer={rec.get('answer')!r}"
                    )
            assert_prompt_leak_free(prompt)
            if require_images:
                resolve_image_path(str(image_path), data_dir)


def discover_stage2_files(
    data_dir: Path,
    train_jsonl: Path | None = None,
    val_jsonl: Path | None = None,
    replay_jsonl: Path | None = None,
) -> tuple[Path, Path | None, Path | None]:
    """Locate train, val, and optional replay JSONLs inside `data_dir` cleanly."""
    if train_jsonl is not None:
        tr_path = train_jsonl
    else:
        tr_candidates = [
            data_dir / "stage2_train_abc.jsonl",
            data_dir / "stage2_train_readout.jsonl",
            data_dir / "train_abc.jsonl",
            data_dir / "train_stage2.jsonl",
            data_dir / "train.jsonl",
        ]
        tr_path = next((p for p in tr_candidates if p.exists()), tr_candidates[0])
    if not tr_path.exists():
        raise FileNotFoundError(f"Training JSONL not found under {data_dir} (checked {tr_path})")

    if val_jsonl is not None:
        va_path: Path | None = val_jsonl
    else:
        va_candidates = [
            data_dir / "stage2_val_abc.jsonl",
            data_dir / "stage2_val_readout.jsonl",
            data_dir / "val_abc.jsonl",
            data_dir / "val_stage2.jsonl",
            data_dir / "val.jsonl",
        ]
        va_path = next((p for p in va_candidates if p.exists()), None)

    if replay_jsonl is not None:
        rp_path: Path | None = replay_jsonl
    else:
        rp_candidates = [
            data_dir / "stage2_replay_text.jsonl",
            data_dir / "replay_text.jsonl",
            data_dir / "general_replay.jsonl",
            data_dir / "replay.jsonl",
        ]
        rp_path = next((p for p in rp_candidates if p.exists()), None)

    return tr_path, va_path, rp_path


def load_and_partition_datasets(
    data_dir: Path,
    train_jsonl: Path | None,
    val_jsonl: Path | None,
    replay_jsonl: Path | None,
    replay_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load, validate, and partition multimodal {A,B,C} train, {A,B,C} val, and text replay pools."""
    tr_path, va_path, rp_path = discover_stage2_files(data_dir, train_jsonl, val_jsonl, replay_jsonl)
    raw_train = load_jsonl(tr_path)
    validate_training_records(raw_train, data_dir, split_label="train", require_worked_trace=True)

    mm_train = [r for r in raw_train if r.get("image_path") is not None]
    inline_replay = [r for r in raw_train if r.get("image_path") is None]

    replay_pool: list[dict[str, Any]] = []
    if replay_ratio > 0.0:
        replay_pool = list(inline_replay)
        if rp_path is not None:
            ext_replay = load_jsonl(rp_path)
            validate_training_records(ext_replay, data_dir, split_label="replay", require_worked_trace=True)
            # Ensure replay records are strictly text-only
            for r in ext_replay:
                if r.get("image_path") is not None:
                    raise AssertionError(f"Replay file {rp_path} contains non-null image_path={r.get('image_path')!r}")
            seen_prompts = {r["prompt"] for r in replay_pool}
            for r in ext_replay:
                if r["prompt"] not in seen_prompts:
                    replay_pool.append(r)
                    seen_prompts.add(r["prompt"])

    if va_path is not None:
        val_abc = load_jsonl(va_path)
        validate_training_records(val_abc, data_dir, split_label="val_abc", require_worked_trace=False)
        val_abc = [r for r in val_abc if r.get("image_path") is not None]
    else:
        # Deterministic law-stratified pair-level 85/15 split fallback (prevents Codex F10 single-law val).
        pids_by_law: dict[str, set[str]] = {}
        for r in mm_train:
            pids_by_law.setdefault(str(r["law_id"]), set()).add(str(r["pair_id"]))
        val_pids: set[str] = set()
        for law in sorted(pids_by_law.keys()):
            law_pids = sorted(pids_by_law[law])
            if len(law_pids) >= 2:
                n_val = max(1, int(round(0.15 * len(law_pids))))
                n_val = min(n_val, len(law_pids) - 1)
                val_pids.update(law_pids[-n_val:])
        val_abc = [r for r in mm_train if str(r["pair_id"]) in val_pids]
        mm_train = [r for r in mm_train if str(r["pair_id"]) not in val_pids]

    if not mm_train:
        raise ValueError(f"No multimodal {{A,B,C}} training records found in {tr_path}")
    if replay_ratio > 0.0 and not replay_pool:
        raise ValueError(
            f"--replay-ratio={replay_ratio} requested, but no text-only replay records (image_path: null) "
            f"were found in {data_dir}. Provide --replay-jsonl or pass --replay-ratio 0.0."
        )
    return mm_train, val_abc, replay_pool


@dataclass
class SupervisedBatch:
    model_inputs: dict[str, torch.Tensor]
    prompt_len: int
    supervised_len: int
    eos_pos: int
    answer_token_pos: int | None
    supervised_text: str


def build_supervised_example(
    processor: Any,
    record: dict[str, Any],
    data_dir: Path,
    system_prompt: str | None = CONCISE_SYSTEM_PROMPT,
    image_override: Image.Image | None = None,
) -> SupervisedBatch:
    """Build a single exact assistant-only supervised training example for Qwen3.5 chat template.

    Verifies:
      1. Exact token-for-token prefix equality between `prompt_only(add_generation_prompt=True)`
         and `full(add_generation_prompt=False)` over unpadded tokens (immune to left/right padding).
      2. Labels are -100 on EVERY prompt token, EVERY pad token, and any trailing token after `<|im_end|>`.
      3. Labels equal `input_ids` strictly on the assistant response tokens THROUGH `<|im_end|>` inclusive.
      4. Locates the exact decision-token index (`" X"` / `" Y"` right after `ANSWER:`) for optional
         branch-contrastive supervision.
    """
    target_text = str(record["worked_trace"]).strip()
    if not target_text:
        raise ValueError("Empty worked_trace")

    prompt_messages: list[dict[str, Any]] = []
    if system_prompt:
        prompt_messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})

    if record.get("image_path") is not None or image_override is not None:
        if image_override is not None:
            img = image_override
        else:
            img_path = resolve_image_path(str(record["image_path"]), data_dir)
            with Image.open(img_path) as im:
                img = im.convert("RGB")
        prompt_messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": record["prompt"]},
                ],
            }
        )
    else:
        prompt_messages.append(
            {
                "role": "user",
                "content": [{"type": "text", "text": record["prompt"]}],
            }
        )

    full_messages = prompt_messages + [
        {"role": "assistant", "content": [{"type": "text", "text": target_text}]}
    ]

    prompt_batch = processor.apply_chat_template(
        [prompt_messages],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    full_batch = processor.apply_chat_template(
        [full_messages],
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )

    full_ids = full_batch["input_ids"][0]
    attn_mask = full_batch["attention_mask"][0]
    valid_idx = torch.nonzero(attn_mask == 1, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        raise AssertionError("Tokenized example has zero valid attention_mask tokens")
    start_pos = int(valid_idx[0].item())
    end_pos = int(valid_idx[-1].item()) + 1

    prompt_mask = prompt_batch["attention_mask"][0]
    prompt_valid_ids = prompt_batch["input_ids"][0][prompt_mask == 1]
    plen = int(prompt_valid_ids.shape[0])

    if start_pos + plen >= end_pos:
        raise AssertionError(
            f"Full sequence ({end_pos - start_pos}) not strictly longer than prompt ({plen})"
        )
    if not torch.equal(full_ids[start_pos : start_pos + plen], prompt_valid_ids):
        raise AssertionError(
            "Chat template prompt prefix mismatch! Prompt tokens do not align exactly with full conversation."
        )

    sup_start = start_pos + plen
    eos_id = processor.tokenizer.eos_token_id
    if eos_id is None:
        raise AssertionError("Tokenizer eos_token_id is None")

    # Find the FIRST eos_token_id (<|im_end|>) inside the assistant response span.
    assistant_slice = full_ids[sup_start:end_pos].tolist()
    if eos_id not in assistant_slice:
        raise AssertionError(
            f"Assistant response missing eos_token_id ({eos_id}) in Qwen3.5 chat template output"
        )
    rel_eos = assistant_slice.index(eos_id)
    eos_pos = sup_start + rel_eos
    sup_end = eos_pos + 1  # inclusive of <|im_end|>, excluding trailing post-EOS '\n'

    labels = torch.full_like(full_ids, -100)
    labels[sup_start:sup_end] = full_ids[sup_start:sup_end]
    labels[attn_mask == 0] = -100

    supervised_len = sup_end - sup_start
    if supervised_len < 2:
        raise AssertionError(f"Expected >= 2 supervised tokens (content + EOS), got {supervised_len}")

    # Verify decoded supervised content matches target_text cleanly.
    sup_text = processor.tokenizer.decode(
        full_ids[sup_start:eos_pos].tolist(), skip_special_tokens=False
    )
    if sup_text.strip() != target_text:
        raise AssertionError(
            f"Supervised token decode mismatch:\n  got:  {sup_text.strip()!r}\n  want: {target_text!r}"
        )

    # Locate decision token position (" X" / " Y" or "X" / "Y") immediately before <|im_end|>
    # (scanning past any trailing punctuation/markdown tokens like '.' or '*').
    answer_token_pos: int | None = None
    ans = record.get("answer")
    if ans in ("X", "Y"):
        for cand_pos in range(eos_pos - 1, sup_start - 1, -1):
            tok_txt = processor.tokenizer.decode([int(full_ids[cand_pos].item())], skip_special_tokens=False).strip()
            if not tok_txt or all(ch in ".*`!?;, \n\r\t" for ch in tok_txt):
                continue
            if tok_txt.upper() == ans:
                answer_token_pos = cand_pos
            break

    model_inputs = {k: v for k, v in full_batch.items() if isinstance(v, torch.Tensor)}
    model_inputs["labels"] = labels.unsqueeze(0)
    return SupervisedBatch(
        model_inputs=model_inputs,
        prompt_len=plen,
        supervised_len=supervised_len,
        eos_pos=eos_pos,
        answer_token_pos=answer_token_pos,
        supervised_text=sup_text,
    )


def resolve_xy_token_pairs(tokenizer: Any) -> dict[str, tuple[int, int]]:
    """Resolve exact single-token IDs for (' X', ' Y') and ('X', 'Y') in Qwen3.5 tokenizer."""
    pairs: dict[str, tuple[int, int]] = {}
    for key, (sx, sy) in (("spaced", (" X", " Y")), ("bare", ("X", "Y"))):
        ix = tokenizer.encode(sx, add_special_tokens=False)
        iy = tokenizer.encode(sy, add_special_tokens=False)
        if len(ix) == 1 and len(iy) == 1:
            pairs[key] = (int(ix[0]), int(iy[0]))
    if not pairs:
        raise RuntimeError("Could not resolve single-token IDs for X/Y answers")
    return pairs


def compute_decision_contrastive_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    answer_token_pos: int | None,
    answer: str | None,
    xy_token_pairs: dict[str, tuple[int, int]],
    margin: float = 0.0,
) -> torch.Tensor | None:
    """Compute binary contrastive loss on the decision token `ANSWER: X/Y` (zero extra VRAM).

    At CausalLM position `answer_token_pos - 1` (immediately after `"ANSWER:"`), pushes
    `logit(correct_choice) - logit(opposite_choice)` above `margin` via softplus
    (`margin=0` is exact binary cross-entropy `-log softmax([l_pos, l_neg])[0]`).
    """
    if answer_token_pos is None or answer not in ("X", "Y") or answer_token_pos <= 0:
        return None
    target_tok = int(input_ids[0, answer_token_pos].item())
    pos_id: int | None = None
    neg_id: int | None = None
    for tx, ty in xy_token_pairs.values():
        if answer == "X" and target_tok == tx:
            pos_id, neg_id = tx, ty
            break
        if answer == "Y" and target_tok == ty:
            pos_id, neg_id = ty, tx
            break
    if pos_id is None or neg_id is None:
        return None
    pred_logits = logits[0, answer_token_pos - 1]
    logit_diff = pred_logits[pos_id].float() - pred_logits[neg_id].float()
    return F.softplus(margin - logit_diff)


def build_epoch_schedule(
    mm_train: list[dict[str, Any]],
    replay_pool: list[dict[str, Any]],
    replay_ratio: float,
    rng: random.Random,
    group_by_pair: bool = True,
) -> list[tuple[dict[str, Any], bool]]:
    """Build one epoch's ordered list of `(record, is_replay)` micro-examples.

    When `group_by_pair=True`, opposing members sharing a `pair_id` are kept adjacent so
    each gradient accumulation step observes balanced X/Y opposing updates.
    Replay text examples are deterministically interleaved at exact `replay_ratio`.
    """
    if group_by_pair:
        by_pair: dict[str, list[dict[str, Any]]] = {}
        for rec in mm_train:
            pid = str(rec.get("pair_id") or rec.get("member_id") or id(rec))
            by_pair.setdefault(pid, []).append(rec)
        pids = list(by_pair.keys())
        rng.shuffle(pids)
        ordered_mm: list[dict[str, Any]] = []
        for pid in pids:
            members = list(by_pair[pid])
            rng.shuffle(members)
            ordered_mm.extend(members)
    else:
        ordered_mm = list(mm_train)
        rng.shuffle(ordered_mm)

    if replay_ratio <= 0.0 or not replay_pool:
        return [(r, False) for r in ordered_mm]

    if not (0.0 <= replay_ratio < 1.0):
        raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {replay_ratio}")

    n_mm = len(ordered_mm)
    n_replay = max(1, int(round(n_mm * replay_ratio / (1.0 - replay_ratio))))

    # Sample replay records evenly with shuffled cycling
    rp_seq: list[dict[str, Any]] = []
    while len(rp_seq) < n_replay:
        chunk = list(replay_pool)
        rng.shuffle(chunk)
        rp_seq.extend(chunk)
    rp_seq = rp_seq[:n_replay]

    # Deterministic even interleaving via Bresenham-style accumulator
    schedule: list[tuple[dict[str, Any], bool]] = []
    mm_i = 0
    rp_i = 0
    total = n_mm + n_replay
    for step_idx in range(total):
        want_rp = int(round((step_idx + 1) * n_replay / total))
        if rp_i < want_rp and rp_i < n_replay:
            schedule.append((rp_seq[rp_i], True))
            rp_i += 1
        elif mm_i < n_mm:
            schedule.append((ordered_mm[mm_i], False))
            mm_i += 1
        elif rp_i < n_replay:
            schedule.append((rp_seq[rp_i], True))
            rp_i += 1
    return schedule


def compute_lr_scale(step: int, total_steps: int, warmup_steps: int, scheduler: str) -> float:
    """Deterministic LR multiplier for warmup + cosine/linear/constant decay."""
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    if scheduler == "constant":
        return 1.0
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    if scheduler == "linear":
        return max(0.05, 1.0 - progress)
    # cosine decay to 5% floor
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


def evaluate_abc_val(
    peft_model: Any,
    processor: Any,
    val_records: list[dict[str, Any]],
    data_dir: Path,
    system_prompt: str | None,
    batch_size: int = 4,
    max_new_tokens: int = 192,
) -> dict[str, Any]:
    """Evaluate trained adapter on strictly {A, B, C} validation items (never {D, E, F, G})."""
    if not val_records:
        return {"n_items": 0, "item_acc": None, "pair_acc": None}

    peft_model.eval()
    base = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
    if hasattr(base, "gradient_checkpointing_disable"):
        base.gradient_checkpointing_disable()
    if hasattr(base.config, "use_cache"):
        base.config.use_cache = True
    if hasattr(base.config, "text_config") and hasattr(base.config.text_config, "use_cache"):
        base.config.text_config.use_cache = True
    processor.tokenizer.padding_side = "left"

    imgs: list[Image.Image] = []
    for rec in val_records:
        with Image.open(resolve_image_path(str(rec["image_path"]), data_dir)) as im:
            imgs.append(im.convert("RGB"))
    prompts = [r["prompt"] for r in val_records]

    res = generate_batch(
        peft_model,
        processor,
        prompts,
        images=imgs,
        enable_thinking=False,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        system_prompt=system_prompt,
    )
    del imgs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    is_readout_val = all(
        "readout_all7" in str(r.get("pair_kind") or "")
        or str(r.get("answer") or "").upper() == "READOUT"
        or str(r.get("wording_family") or "") == "train_readout_all7"
        for r in val_records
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

        if hasattr(base.config, "use_cache"):
            base.config.use_cache = False
        if hasattr(base.config, "text_config") and hasattr(base.config.text_config, "use_cache"):
            base.config.text_config.use_cache = False
        if hasattr(base, "gradient_checkpointing_enable"):
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        peft_model.train()

        return {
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

    preds = [parse_xy_answer(r.text) for r in res]
    if len(preds) != len(val_records):
        raise AssertionError(f"ABC val prediction length mismatch: {len(preds)} != {len(val_records)}")
    n_parsed = sum(int(p is not None) for p in preds)
    n_ok = sum(int(p == rec["answer"]) for p, rec in zip(preds, val_records))

    by_pair: dict[str, list[tuple[dict[str, Any], str | None]]] = {}
    per_law: dict[str, dict[str, int]] = {law: {"hits": 0, "total": 0} for law in TRAIN_LAWS}
    for rec, pred in zip(val_records, preds):
        law = rec["law_id"]
        if law in per_law:
            per_law[law]["total"] += 1
            per_law[law]["hits"] += int(pred == rec["answer"])
        by_pair.setdefault(str(rec["pair_id"]), []).append((rec, pred))

    pair_hits = sum(
        int(len(m) >= 2 and all(pred == rec["answer"] for rec, pred in m))
        for m in by_pair.values()
    )
    n_pairs = sum(int(len(m) >= 2) for m in by_pair.values())

    # Restore training state on base model
    if hasattr(base.config, "use_cache"):
        base.config.use_cache = False
    if hasattr(base.config, "text_config") and hasattr(base.config.text_config, "use_cache"):
        base.config.text_config.use_cache = False
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.train()

    return {
        "n_items": len(val_records),
        "n_parsed": n_parsed,
        "item_acc": round(n_ok / max(len(val_records), 1), 4),
        "n_pairs": n_pairs,
        "pair_hits": pair_hits,
        "pair_acc": round(pair_hits / max(n_pairs, 1), 4) if n_pairs else None,
        "per_law_item_acc": {
            law: {
                "hits": d["hits"],
                "total": d["total"],
                "acc": round(d["hits"] / max(d["total"], 1), 4),
            }
            for law, d in per_law.items()
        },
        "cutoff_count": cut_n,
        "cutoff_rate": round(cut_n / max(len(val_records), 1), 4),
        "mean_new_tokens": round(float(np.mean([r.new_tokens for r in res])), 2),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Production multi-seed Stage-2A Joint LoRA trainer on pristine multimodal Quark."
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for training order and LoRA init.")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=resolve_default_stage2_data_dir(),
        help="Stage-2 training data directory (honors HCPA_DATA_DIR / HCPA_ARTIFACT_DIR).",
    )
    p.add_argument("--train-jsonl", type=Path, default=None, help="Explicit override for training JSONL.")
    p.add_argument("--val-jsonl", type=Path, default=None, help="Explicit override for {A,B,C} val JSONL.")
    p.add_argument("--replay-jsonl", type=Path, default=None, help="Explicit override for text replay JSONL.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for PEFT adapter and train_metrics.json.")
    p.add_argument(
        "--quark-dir",
        "--model-dir",
        dest="quark_dir",
        type=Path,
        default=resolve_default_quark_dir(),
        help="Pristine Quark snapshot directory (honors HCPA_QUARK_DIR / HCPA_ARTIFACT_DIR).",
    )
    p.add_argument("--rank", type=int, default=8, help="LoRA rank r (e.g., 4, 8, 16).")
    p.add_argument("--lora-alpha", type=int, default=0, help="LoRA alpha (default: 0 -> auto 2*rank).")
    p.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout (default: 0.0).")
    p.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate for AdamW(foreach=False).")
    p.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    p.add_argument("--warmup-ratio", type=float, default=0.05, help="Warmup fraction of total optimizer steps.")
    p.add_argument(
        "--lr-scheduler",
        type=str,
        choices=["cosine", "linear", "constant"],
        default="cosine",
        help="Learning rate schedule after warmup.",
    )
    p.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Gradient clipping norm (default: 1.0; e.g. 5.0 for vision-only LoRA, E6).",
    )
    p.add_argument("--epochs", type=float, default=3.0, help="Number of training epochs.")
    p.add_argument("--grad-accum", type=int, default=8, help="Micro-steps per optimizer step.")
    p.add_argument(
        "--early-attn-layers",
        type=str,
        default="0..7",
        help="Early LM attention layers to adapt (e.g. '0..7', '0..11', '0..3', 'none', or '').",
    )
    p.add_argument(
        "--target-vision-blocks",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also adapt vision encoder nn.Linear layers under visual.blocks.* (default: False).",
    )
    p.add_argument(
        "--target-vision-proj",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Adapt visual.merger projector linear layers (default: True).",
    )
    p.add_argument(
        "--target-mlp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Adapt LM MLP gate/up/down projections (default: True).",
    )
    p.add_argument(
        "--mlp-layers",
        type=str,
        default="all",
        help="LM MLP layers to adapt when --target-mlp is enabled (default: 'all').",
    )
    p.add_argument(
        "--replay-ratio",
        type=float,
        default=0.20,
        help="Fraction of micro-steps drawn from off-target text replay (default: 0.20).",
    )
    p.add_argument(
        "--contrastive-weight",
        type=float,
        default=0.0,
        help="Weight for branch-contrastive decision-token loss on {A,B,C} opposing pairs (default: 0.0).",
    )
    p.add_argument(
        "--contrastive-margin",
        type=float,
        default=0.0,
        help="Optional logit margin inside softplus contrastive loss (default: 0.0 = binary CE).",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Optional hard cap on optimizer steps (0 = run full --epochs).",
    )
    p.add_argument(
        "--eval-abc-val",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run {A,B,C} validation evaluation at end of training (default: True).",
    )
    p.add_argument(
        "--eval-abc-val-max",
        type=int,
        default=0,
        help="Optional cap on {A,B,C} validation items evaluated (0 = all).",
    )
    p.add_argument("--eval-abc-batch-size", type=int, default=4, help="Batch size for {A,B,C} val eval.")
    p.add_argument("--eval-abc-max-new-tokens", type=int, default=192, help="Max new tokens for {A,B,C} val eval.")
    p.add_argument(
        "--eval-every-epoch",
        action="store_true",
        default=False,
        help="Also evaluate {A,B,C} validation accuracy after each epoch.",
    )
    p.add_argument(
        "--prompt-style",
        type=str,
        choices=sorted(SYSTEM_PROMPT_PRESETS.keys()),
        default="concise",
        help="System prompt preset matching stage2_eval.py ('concise' or 'physics_first'; overridden if --system-prompt is passed).",
    )
    p.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Explicit system prompt override matching stage2_eval.py (default: resolved from --prompt-style).",
    )
    p.add_argument("--log-every", type=int, default=10, help="Log metrics every N optimizer steps.")
    p.add_argument(
        "--skip-verify-shards",
        action="store_true",
        default=False,
        help="Skip SHA-256 shard check on startup.",
    )
    return p


def train(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    if args.rank <= 0:
        raise ValueError(f"--rank must be positive, got {args.rank}")
    if args.grad_accum <= 0:
        raise ValueError(f"--grad-accum must be positive, got {args.grad_accum}")
    if args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}")

    lora_alpha = args.lora_alpha if args.lora_alpha > 0 else (2 * args.rank)
    sys_prompt, prompt_style = resolve_system_prompt(args.system_prompt, getattr(args, "prompt_style", "concise"))

    # 1. Seed all RNGs cleanly.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 2. Verify dataset manifest checksums (if present) and validate ALL records BEFORE GPU allocation (F22).
    manifest_info = None
    if (args.data_dir / "manifest.json").exists():
        manifest_info = verify_dataset_manifest(args.data_dir, required_files=())
    mm_train, val_abc, replay_pool = load_and_partition_datasets(
        data_dir=args.data_dir,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        replay_jsonl=args.replay_jsonl,
        replay_ratio=args.replay_ratio,
    )
    if args.eval_abc_val_max > 0:
        val_abc = val_abc[: args.eval_abc_val_max]

    # 3. Verify Quark snapshot + load pristine model with Conv3d->F.linear speed patch.
    if args.skip_verify_shards:
        proc_fp = compute_processor_fingerprint(args.quark_dir)
        snap_info: dict[str, Any] = {
            "revision": QUARK_REVISION,
            "shards_verified": 0,
            "all_match": None,
            "skipped": True,
            "processor_fingerprint": proc_fp["combined_sha256"],
            "config_hashes": proc_fp["files"],
        }
    else:
        snap_info = verify_quark_snapshot(args.quark_dir)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model, processor = load_quark(args.quark_dir, apply_speed_fix=True)

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    num_layers = int(getattr(getattr(model.config, "text_config", model.config), "num_hidden_layers", 32))
    early_attn_ids = parse_layer_spec(args.early_attn_layers, max_layers=num_layers)
    mlp_layer_ids = None if args.mlp_layers.strip().lower() == "all" else parse_layer_spec(args.mlp_layers, max_layers=num_layers)

    targets, groups = discover_joint_lora_targets(
        model,
        early_attn_layer_ids=early_attn_ids,
        target_vision_proj=args.target_vision_proj,
        target_mlp=args.target_mlp,
        mlp_layer_ids=mlp_layer_ids,
        target_vision_blocks=args.target_vision_blocks,
    )
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.train()

    lm_trainable_params = sum(
        p.numel() for n, p in peft_model.named_parameters() if p.requires_grad and "language_model." in n
    )
    if (not early_attn_ids) and (not args.target_mlp) and lm_trainable_params != 0:
        raise AssertionError(
            f"Expected 100% frozen language_model.* when early_attn=none and --no-target-mlp, "
            f"but found {lm_trainable_params} trainable LM parameters!"
        )
    if lm_trainable_params == 0 and args.replay_ratio != 0.0:
        raise AssertionError(
            f"--replay-ratio must be 0.0 when language_model.* is 100% frozen (lm_trainable_params=0), "
            f"got replay_ratio={args.replay_ratio} (E6)."
        )

    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params_list = [p for p in peft_model.parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for p in trainable_params_list)
    xy_token_pairs = resolve_xy_token_pairs(processor.tokenizer)

    # Snapshot multiple diverse frozen base tensors (vision, projector, LM early/mid/late attn & MLP) (F26).
    frozen_snapshots: list[tuple[str, torch.nn.Parameter, torch.Tensor]] = []
    for marker in (
        "visual.patch_embed",
        "visual.blocks.0.",
        "visual.merger",
        "language_model.layers.0.",
        "language_model.layers.16.",
        "language_model.layers.31.",
        "mlp.down_proj",
    ):
        hit = next(
            ((n, p) for n, p in peft_model.named_parameters() if (not p.requires_grad) and p.ndim >= 2 and marker in n),
            None,
        )
        if hit is not None and all(hit[0] != existing[0] for existing in frozen_snapshots):
            frozen_snapshots.append((hit[0], hit[1], hit[1].detach().clone()))
    if not frozen_snapshots:
        n0, p0 = next((n, p) for n, p in peft_model.named_parameters() if not p.requires_grad and p.ndim >= 2)
        frozen_snapshots.append((n0, p0, p0.detach().clone()))

    # 4. Build full multi-epoch micro-step schedule and compute total optimizer steps.
    sched_rng = random.Random(args.seed + 1009)
    full_epochs = int(math.floor(args.epochs))
    frac_epoch = args.epochs - full_epochs
    micro_schedule: list[tuple[int, dict[str, Any], bool]] = []
    for ep in range(full_epochs):
        ep_items = build_epoch_schedule(
            mm_train, replay_pool, args.replay_ratio, sched_rng, group_by_pair=True
        )
        micro_schedule.extend((ep, rec, is_rp) for rec, is_rp in ep_items)
    if frac_epoch > 1e-6:
        ep_items = build_epoch_schedule(
            mm_train, replay_pool, args.replay_ratio, sched_rng, group_by_pair=True
        )
        take = max(1, int(round(len(ep_items) * frac_epoch)))
        micro_schedule.extend((full_epochs, rec, is_rp) for rec, is_rp in ep_items[:take])

    planned_opt_steps = max(1, math.ceil(len(micro_schedule) / args.grad_accum))
    if args.max_steps > 0:
        planned_opt_steps = min(planned_opt_steps, args.max_steps)
    warmup_steps = int(round(planned_opt_steps * args.warmup_ratio))

    opt = torch.optim.AdamW(
        trainable_params_list,
        lr=args.lr,
        weight_decay=args.weight_decay,
        foreach=False,
    )
    opt.zero_grad(set_to_none=True)

    # 5. Main training loop (single-example microbatches + grad accumulation for < 20 GiB VRAM).
    loss_curve: list[dict[str, Any]] = []
    epoch_val_history: list[dict[str, Any]] = []
    opt_step = 0
    micro_step = 0
    total_mm_micro = 0
    total_rp_micro = 0
    last_epoch = 0

    accum_total_loss = 0.0
    accum_ce_loss = 0.0
    accum_cont_loss = 0.0
    accum_cont_n = 0
    accum_mm_loss = 0.0
    accum_mm_n = 0
    accum_rp_loss = 0.0
    accum_rp_n = 0
    accum_count = 0

    def _finish_optimizer_step(cur_epoch: int) -> None:
        nonlocal opt_step, accum_total_loss, accum_ce_loss, accum_cont_loss, accum_cont_n
        nonlocal accum_mm_loss, accum_mm_n, accum_rp_loss, accum_rp_n, accum_count
        if accum_count == 0:
            return
        # Rescale gradients if final partial accumulation window had fewer than grad_accum examples.
        if accum_count != args.grad_accum:
            scale_fix = float(args.grad_accum) / float(accum_count)
            for p in trainable_params_list:
                if p.grad is not None:
                    p.grad.mul_(scale_fix)

        lr_mult = compute_lr_scale(opt_step, planned_opt_steps, warmup_steps, args.lr_scheduler)
        cur_lr = args.lr * lr_mult
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params_list, args.max_grad_norm).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad_norm={grad_norm} at optimizer step {opt_step}")

        opt.step()
        opt.zero_grad(set_to_none=True)
        opt_step += 1

        entry = {
            "step": opt_step,
            "epoch": round(micro_step / max(len(micro_schedule), 1) * args.epochs, 4),
            "lr": round(cur_lr, 8),
            "loss": round(accum_total_loss / accum_count, 6),
            "ce_loss": round(accum_ce_loss / accum_count, 6),
            "contrastive_loss": round(accum_cont_loss / accum_cont_n, 6) if accum_cont_n else 0.0,
            "mm_loss": round(accum_mm_loss / accum_mm_n, 6) if accum_mm_n else None,
            "replay_loss": round(accum_rp_loss / accum_rp_n, 6) if accum_rp_n else None,
            "grad_norm": round(grad_norm, 6),
            "mm_count": accum_mm_n,
            "replay_count": accum_rp_n,
        }
        loss_curve.append(entry)
        if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == planned_opt_steps:
            print(f"TRAIN_STEP {opt_step}/{planned_opt_steps}: {json.dumps(entry)}", flush=True)

        accum_total_loss = 0.0
        accum_ce_loss = 0.0
        accum_cont_loss = 0.0
        accum_cont_n = 0
        accum_mm_loss = 0.0
        accum_mm_n = 0
        accum_rp_loss = 0.0
        accum_rp_n = 0
        accum_count = 0

    for ep_idx, rec, is_replay in micro_schedule:
        if args.max_steps > 0 and opt_step >= args.max_steps:
            break
        if args.eval_every_epoch and ep_idx > last_epoch and args.eval_abc_val:
            if accum_count > 0:
                _finish_optimizer_step(last_epoch)
                if args.max_steps > 0 and opt_step >= args.max_steps:
                    break
            val_ep = evaluate_abc_val(
                peft_model,
                processor,
                val_abc,
                args.data_dir,
                sys_prompt,
                batch_size=args.eval_abc_batch_size,
                max_new_tokens=args.eval_abc_max_new_tokens,
            )
            epoch_val_history.append({"after_epoch": last_epoch + 1, "step": opt_step, "metrics": val_ep})
            print(f"EPOCH_{last_epoch + 1}_ABC_VAL: {json.dumps(val_ep)}", flush=True)
        last_epoch = ep_idx

        sup = build_supervised_example(
            processor=processor,
            record=rec,
            data_dir=args.data_dir,
            system_prompt=sys_prompt,
        )
        batch_cuda = {k: v.to("cuda") for k, v in sup.model_inputs.items()}
        outputs = peft_model(**batch_cuda)
        ce_loss = outputs.loss
        if not torch.isfinite(ce_loss):
            raise RuntimeError(
                f"Non-finite CE loss ({ce_loss.item()}) at micro_step={micro_step}, rec={rec.get('member_id')}"
            )

        total_loss = ce_loss
        cont_val = 0.0
        if (not is_replay) and args.contrastive_weight > 0.0:
            c_loss = compute_decision_contrastive_loss(
                logits=outputs.logits,
                input_ids=batch_cuda["input_ids"],
                answer_token_pos=sup.answer_token_pos,
                answer=rec.get("answer"),
                xy_token_pairs=xy_token_pairs,
                margin=args.contrastive_margin,
            )
            if c_loss is not None:
                if not torch.isfinite(c_loss):
                    raise RuntimeError(f"Non-finite contrastive loss at micro_step={micro_step}")
                total_loss = total_loss + args.contrastive_weight * c_loss
                cont_val = float(c_loss.detach().item())
                accum_cont_loss += cont_val
                accum_cont_n += 1

        (total_loss / float(args.grad_accum)).backward()

        tl_f = float(total_loss.detach().item())
        ce_f = float(ce_loss.detach().item())
        accum_total_loss += tl_f
        accum_ce_loss += ce_f
        accum_count += 1
        micro_step += 1
        if is_replay:
            total_rp_micro += 1
            accum_rp_loss += ce_f
            accum_rp_n += 1
        else:
            total_mm_micro += 1
            accum_mm_loss += ce_f
            accum_mm_n += 1

        del outputs, total_loss, ce_loss, batch_cuda, sup
        if accum_count >= args.grad_accum:
            _finish_optimizer_step(ep_idx)
            if torch.cuda.is_available() and (opt_step % 8 == 0):
                torch.cuda.empty_cache()

    # Flush trailing partial accumulation window unless max_steps already reached.
    if accum_count > 0 and (args.max_steps <= 0 or opt_step < args.max_steps):
        _finish_optimizer_step(last_epoch)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    for fname, fparam, fsnap in frozen_snapshots:
        if not torch.equal(fparam.detach(), fsnap):
            raise AssertionError(f"Frozen base weight {fname} mutated during LoRA training!")

    # 6. Optional end-of-training {A, B, C} validation accuracy.
    abc_val_metrics = None
    if args.eval_abc_val and val_abc:
        abc_val_metrics = evaluate_abc_val(
            peft_model,
            processor,
            val_abc,
            args.data_dir,
            sys_prompt,
            batch_size=args.eval_abc_batch_size,
            max_new_tokens=args.eval_abc_max_new_tokens,
        )
        print("FINAL_ABC_VAL:", json.dumps(abc_val_metrics), flush=True)

    # 7. Save PEFT adapter + verify checkpoint serialization roundtrip (F26) + config + train_metrics.json.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(args.out_dir))

    adapter_weights_path = args.out_dir / "adapter_model.safetensors"
    if not (args.out_dir / "adapter_config.json").exists() or not adapter_weights_path.exists():
        raise AssertionError(f"PEFT save_pretrained did not write expected adapter files in {args.out_dir}")
    from peft import get_peft_model_state_dict  # noqa: PLC0415
    from safetensors.torch import load_file as safetensors_load_file  # noqa: PLC0415

    in_mem_sd = get_peft_model_state_dict(peft_model)
    reloaded_sd = safetensors_load_file(str(adapter_weights_path), device="cpu")
    if set(reloaded_sd.keys()) != set(in_mem_sd.keys()):
        raise AssertionError(
            f"Saved adapter keys mismatch: disk={len(reloaded_sd)} vs mem={len(in_mem_sd)}"
        )
    max_reload_diff = 0.0
    for k, mem_t in in_mem_sd.items():
        diff = float((mem_t.detach().cpu().float() - reloaded_sd[k].float()).abs().max().item())
        if diff > max_reload_diff:
            max_reload_diff = diff
    if max_reload_diff > 0.0:
        raise AssertionError(f"Saved adapter weights differ from in-memory state dict (max_diff={max_reload_diff})")
    reload_verify_info = {
        "adapter_safetensors_keys": len(reloaded_sd),
        "max_abs_diff": max_reload_diff,
        "exact_match": True,
        "frozen_base_tensors_checked": [name for name, _, _ in frozen_snapshots],
    }
    del in_mem_sd, reloaded_sd

    vram_gib = (
        {
            "allocated_peak": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            "reserved_peak": round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3),
        }
        if torch.cuda.is_available()
        else {"allocated_peak": 0.0, "reserved_peak": 0.0}
    )

    train_config = {
        "seed": args.seed,
        "data_dir": str(args.data_dir),
        "out_dir": str(args.out_dir),
        "quark_dir": str(args.quark_dir),
        "quark_revision": QUARK_REVISION,
        "rank": args.rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler": args.lr_scheduler,
        "max_grad_norm": args.max_grad_norm,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "max_steps": args.max_steps,
        "early_attn_layers": sorted(early_attn_ids),
        "target_vision_blocks": args.target_vision_blocks,
        "target_vision_proj": args.target_vision_proj,
        "target_mlp": args.target_mlp,
        "mlp_layers": args.mlp_layers,
        "replay_ratio": args.replay_ratio,
        "contrastive_weight": args.contrastive_weight,
        "contrastive_margin": args.contrastive_margin,
        "prompt_style": prompt_style,
        "system_prompt": sys_prompt,
    }
    (args.out_dir / "train_config.json").write_text(
        json.dumps(train_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    last_pt = loss_curve[-1] if loss_curve else {}
    metrics_payload: dict[str, Any] = {
        "schema_version": "hcpa_stage2a_train_v2",
        "config": train_config,
        "quark_snapshot": snap_info,
        "dataset_manifest": manifest_info,
        "checkpoint_verification": reload_verify_info,
        "parameter_stats": {
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "lm_trainable_params": int(lm_trainable_params),
            "language_model_fully_frozen": bool(lm_trainable_params == 0),
            "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
            "group_counts": {k: len(v) for k, v in groups.items()},
            "sample_targets": {k: v[:2] for k, v in groups.items()},
            "frozen_base_unchanged": True,
        },
        "dataset_stats": {
            "n_train_mm": len(mm_train),
            "n_train_replay": len(replay_pool),
            "n_val_abc": len(val_abc),
            "train_laws": sorted({r["law_id"] for r in mm_train}),
            "train_wording_families": sorted({r["wording_family"] for r in mm_train}),
            "anti_leakage_verified": True,
        },
        "training_stats": {
            "total_opt_steps": opt_step,
            "total_micro_steps": micro_step,
            "mm_micro_steps": total_mm_micro,
            "replay_micro_steps": total_rp_micro,
            "effective_replay_fraction": round(total_rp_micro / max(micro_step, 1), 4),
            "final_train_loss": last_pt.get("loss"),
            "final_ce_loss": last_pt.get("ce_loss"),
            "final_contrastive_loss": last_pt.get("contrastive_loss"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "loss_curve": loss_curve,
        "epoch_val_history": epoch_val_history,
        "abc_val_metrics": abc_val_metrics,
        "vram_gib": vram_gib,
    }
    (args.out_dir / "train_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        "STAGE2A_LORA_DONE:",
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "seed": args.seed,
                "opt_steps": opt_step,
                "final_loss": last_pt.get("loss"),
                "abc_val_item_acc": abc_val_metrics.get("item_acc") if abc_val_metrics else None,
                "abc_val_pair_acc": abc_val_metrics.get("pair_acc") if abc_val_metrics else None,
                "vram_gib": vram_gib,
                "elapsed_s": metrics_payload["training_stats"]["elapsed_s"],
            }
        ),
        flush=True,
    )
    return metrics_payload


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
