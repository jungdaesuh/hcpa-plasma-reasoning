"""Pristine multimodal Quark (rev 396e6641) runtime with verified Conv3d->F.linear fix.

Loads FirstPrinciplesLabs/quark via AutoModelForImageTextToText in bfloat16, verifies
shard & processor integrity (F22), applies the warmed/logit-verified Conv3d->F.linear
vision patch-embedder replacement (F17/F18), handles all configured stopping tokens
(F16), and exposes both deterministic batched greedy generation and single-pass
forced-choice log-likelihood scoring (`log P("ANSWER: X")` vs `log P("ANSWER: Y")`, F14).
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

QUARK_REVISION = "396e6641aa16e20eb07484d75ed36544117d35ae"
DEFAULT_QUARK_DIR = Path(
    os.environ.get("HCPA_MODEL_DIR") or os.environ.get("HCPA_QUARK_DIR") or "./models/qwen3.5-9b"
)

EXPECTED_SHARD_SHA256: dict[str, str] = {
    "model-00001-of-00004.safetensors": "3a4d18c883c1255cd3746b038c231e206a342883c09456d7512418717208641b",
    "model-00002-of-00004.safetensors": "04ebcca282cb44e39f41faff8527c12c2424a6fce3a36c384ebc8cdc9c249474",
    "model-00003-of-00004.safetensors": "0404b7f2e1153c4e9774781b6b3e1ff0d6feea38451fc9de0088e1ed25dc27d2",
    "model-00004-of-00004.safetensors": "a7e9908fad52737a68d73ea86d1b83ca64a02f713ecd4482a8df6a5b50c00b64",
}

PROCESSOR_FINGERPRINT_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "chat_template.jinja",
)


def resolve_quark_dir(model_dir: Path | None = None) -> Path:
    """Resolve model snapshot directory honoring explicit arg, HCPA_MODEL_DIR, HCPA_QUARK_DIR, or HCPA_ARTIFACTS_DIR."""
    if model_dir is not None:
        return Path(model_dir)
    for var in ("HCPA_MODEL_DIR", "HCPA_QUARK_DIR"):
        if os.environ.get(var):
            return Path(os.environ[var])
    for var in ("HCPA_ARTIFACTS_DIR", "HCPA_ARTIFACT_DIR"):
        if os.environ.get(var):
            return Path(os.environ[var]) / "quark_model"
    return DEFAULT_QUARK_DIR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_processor_fingerprint(model_dir: Path = DEFAULT_QUARK_DIR) -> dict[str, Any]:
    """Compute SHA-256 hashes of model/tokenizer/processor/chat-template configs (F22)."""
    file_hashes: dict[str, str] = {}
    combined = hashlib.sha256()
    for fname in PROCESSOR_FINGERPRINT_FILES:
        fpath = model_dir / fname
        if fpath.exists():
            digest = sha256_file(fpath)
            file_hashes[fname] = digest
            combined.update(f"{fname}:{digest}\n".encode("utf-8"))
    return {
        "combined_sha256": combined.hexdigest(),
        "files": file_hashes,
    }


def verify_quark_snapshot(model_dir: Path = DEFAULT_QUARK_DIR) -> dict[str, Any]:
    """Verify revision pin, all 4 safetensors shard SHA-256 checksums, and processor fingerprint."""
    rev_file = model_dir / "REVISION"
    rev = rev_file.read_text(encoding="utf-8").strip() if rev_file.exists() else "MISSING"
    if rev != QUARK_REVISION:
        raise AssertionError(f"Expected Quark revision {QUARK_REVISION}, got {rev!r} in {model_dir}")
    verified: dict[str, str] = {}
    for fname, want in EXPECTED_SHARD_SHA256.items():
        fpath = model_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing Quark shard: {fpath}")
        got = sha256_file(fpath)
        if got != want:
            raise AssertionError(f"SHA-256 mismatch on {fname}: got {got}, want {want}")
        verified[fname] = got
    proc_fp = compute_processor_fingerprint(model_dir)
    return {
        "revision": rev,
        "shards_verified": len(verified),
        "all_match": True,
        "processor_fingerprint": proc_fp["combined_sha256"],
        "config_hashes": proc_fp["files"],
    }


def apply_vision_linear_patch(model: Any) -> Any:
    """Replace Qwen3.5-VL bf16 Conv3d patch embedding with equivalent F.linear matmul.

    Returns the original forward method so verification routines can benchmark stock vs fixed.
    """
    pe = model.model.visual.patch_embed
    orig_forward = pe.forward

    def _linear_patch_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        w = pe.proj.weight.reshape(pe.embed_dim, -1)
        return F.linear(hidden_states.reshape(-1, w.shape[1]).to(w.dtype), w, pe.proj.bias)

    pe.forward = _linear_patch_forward
    return orig_forward


def get_stop_token_ids(model: Any, processor: Any) -> list[int]:
    """Collect ALL configured stopping token IDs from generation_config, config, and tokenizer (F16)."""
    stop_ids: set[int] = set()
    sources = (
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
        getattr(getattr(getattr(model, "config", None), "text_config", None), "eos_token_id", None),
        getattr(processor.tokenizer, "eos_token_id", None),
    )
    if hasattr(model, "get_base_model"):
        base = model.get_base_model()
        sources = sources + (
            getattr(getattr(base, "generation_config", None), "eos_token_id", None),
            getattr(getattr(base, "config", None), "eos_token_id", None),
            getattr(getattr(getattr(base, "config", None), "text_config", None), "eos_token_id", None),
        )
    for src in sources:
        if isinstance(src, int):
            stop_ids.add(int(src))
        elif isinstance(src, (list, tuple, set)):
            for val in src:
                if val is not None:
                    stop_ids.add(int(val))
    return sorted(stop_ids)


def trim_generated_ids(
    ids_list: list[int],
    stop_token_ids: set[int],
    max_new_tokens: int,
    pad_token_id: int | None = None,
) -> tuple[list[int], bool, int | None]:
    """Trim generated token IDs at the earliest configured stopping token (F16).

    Returns `(trimmed_ids, hit_max_tokens, matched_stop_token_id)`.
    """
    earliest_idx: int | None = None
    matched_stop: int | None = None
    for idx, tok in enumerate(ids_list):
        if tok in stop_token_ids:
            earliest_idx = idx
            matched_stop = tok
            break
    if earliest_idx is not None:
        return ids_list[:earliest_idx], False, matched_stop

    # No explicit stop token seen; strip trailing pad tokens only if distinct from stop tokens.
    trimmed = list(ids_list)
    if pad_token_id is not None and pad_token_id not in stop_token_ids:
        while trimmed and trimmed[-1] == pad_token_id:
            trimmed.pop()
    hit_cap = len(trimmed) >= max_new_tokens
    return trimmed, hit_cap, None


def verify_vision_speed_fix(
    model: Any,
    processor: Any,
    sample_image: Image.Image,
    n_repeats: int = 3,
) -> dict[str, Any]:
    """Benchmark warmed stock Conv3d vs warmed F.linear + verify FP32 & downstream logit parity (F17/F18)."""
    pe = model.model.visual.patch_embed
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": sample_image},
                {
                    "type": "text",
                    "text": "Compare State X and State Y. Reply with ANSWER: X or ANSWER: Y.",
                },
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    pixel_values = inputs["pixel_values"].to(device="cuda", dtype=torch.bfloat16)
    image_grid_thw = inputs["image_grid_thw"].to(device="cuda")
    mm_inputs_cuda = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    # Append "ANSWER:" prefix so we can directly verify downstream X/Y logit margin parity.
    ans_prefix = processor.tokenizer.encode("ANSWER:", add_special_tokens=False)
    tok_x = processor.tokenizer.encode(" X", add_special_tokens=False)[0]
    tok_y = processor.tokenizer.encode(" Y", add_special_tokens=False)[0]
    pref_t = torch.tensor([ans_prefix], dtype=mm_inputs_cuda["input_ids"].dtype, device="cuda")
    mm_inputs_cuda["input_ids"] = torch.cat([mm_inputs_cuda["input_ids"], pref_t], dim=1)
    mm_inputs_cuda["attention_mask"] = torch.cat(
        [mm_inputs_cuda["attention_mask"], torch.ones_like(pref_t)], dim=1
    )
    if "mm_token_type_ids" in mm_inputs_cuda:
        mm_inputs_cuda["mm_token_type_ids"] = torch.cat(
            [mm_inputs_cuda["mm_token_type_ids"], torch.zeros_like(pref_t)], dim=1
        )

    def _extract_vis_tensor(out: Any) -> torch.Tensor:
        t = out[0] if isinstance(out, tuple) else getattr(out, "pooler_output", out)
        if not isinstance(t, torch.Tensor):
            t = out.last_hidden_state
        return t

    with torch.no_grad():
        # Warmed stock Conv3d repeated timings (F18)
        _ = model.model.visual(pixel_values, grid_thw=image_grid_thw)
        torch.cuda.synchronize()
        stock_times: list[float] = []
        stock_out = None
        for _ in range(max(1, n_repeats)):
            t0 = time.perf_counter()
            stock_out = model.model.visual(pixel_values, grid_thw=image_grid_thw)
            torch.cuda.synchronize()
            stock_times.append(time.perf_counter() - t0)
        stock_tensor = _extract_vis_tensor(stock_out).float().reshape(-1)
        stock_logits = model(**mm_inputs_cuda, use_cache=False).logits[0, -1, :].float()

        # Patch-embed FP32 reference check (F17)
        w_fp32 = pe.proj.weight.detach().float().reshape(pe.embed_dim, -1)
        b_fp32 = pe.proj.bias.detach().float() if pe.proj.bias is not None else None
        patch_ref_fp32 = F.linear(pixel_values.float().reshape(-1, w_fp32.shape[1]), w_fp32, b_fp32)
        patch_stock_bf16 = pe(pixel_values).float()

        # Apply F.linear patch, warm, and run repeated timings
        apply_vision_linear_patch(model)
        patch_fixed_bf16 = pe(pixel_values).float()
        _ = model.model.visual(pixel_values, grid_thw=image_grid_thw)
        torch.cuda.synchronize()
        fixed_times: list[float] = []
        fixed_out = None
        for _ in range(max(1, n_repeats)):
            t1 = time.perf_counter()
            fixed_out = model.model.visual(pixel_values, grid_thw=image_grid_thw)
            torch.cuda.synchronize()
            fixed_times.append(time.perf_counter() - t1)
        fixed_tensor = _extract_vis_tensor(fixed_out).float().reshape(-1)
        fixed_logits = model(**mm_inputs_cuda, use_cache=False).logits[0, -1, :].float()

        # Feature parity (stock vs fixed, plus both vs FP32 patch-embed reference)
        cos = float(F.cosine_similarity(stock_tensor.unsqueeze(0), fixed_tensor.unsqueeze(0)).item())
        max_abs = float((stock_tensor - fixed_tensor).abs().max().item())
        patch_stock_vs_fp32_max = float((patch_stock_bf16 - patch_ref_fp32).abs().max().item())
        patch_fixed_vs_fp32_max = float((patch_fixed_bf16 - patch_ref_fp32).abs().max().item())

        # Downstream LM logit parity (F17)
        logit_cos = float(F.cosine_similarity(stock_logits.unsqueeze(0), fixed_logits.unsqueeze(0)).item())
        logit_max_abs = float((stock_logits - fixed_logits).abs().max().item())
        top1_stock = int(stock_logits.argmax().item())
        top1_fixed = int(fixed_logits.argmax().item())
        p_stock = F.softmax(stock_logits, dim=-1)
        logp_stock = F.log_softmax(stock_logits, dim=-1)
        logp_fixed = F.log_softmax(fixed_logits, dim=-1)
        logit_kl = float((p_stock * (logp_stock - logp_fixed)).sum().item())
        xy_margin_stock = float((logp_stock[tok_y] - logp_stock[tok_x]).item())
        xy_margin_fixed = float((logp_fixed[tok_y] - logp_fixed[tok_x]).item())
        xy_margin_abs_diff = abs(xy_margin_stock - xy_margin_fixed)
        n_patches = float(pixel_values.shape[0])

    stock_med = float(statistics.median(stock_times))
    fixed_med = float(statistics.median(fixed_times))

    del (
        stock_out,
        fixed_out,
        stock_tensor,
        fixed_tensor,
        stock_logits,
        fixed_logits,
        patch_ref_fp32,
        patch_stock_bf16,
        patch_fixed_bf16,
        pixel_values,
        image_grid_thw,
        mm_inputs_cuda,
        inputs,
    )
    torch.cuda.empty_cache()

    return {
        "image_width": float(sample_image.width),
        "image_height": float(sample_image.height),
        "n_patches": n_patches,
        "n_repeats": int(max(1, n_repeats)),
        "both_warmed": True,
        "stock_conv3d_s": round(stock_med, 4),
        "fixed_linear_s": round(fixed_med, 4),
        "stock_times_s": [round(t, 4) for t in stock_times],
        "fixed_times_s": [round(t, 4) for t in fixed_times],
        "speedup_x": round(stock_med / max(fixed_med, 1e-6), 1),
        "feature_cosine_sim": round(cos, 6),
        "feature_max_abs_diff": round(max_abs, 4),
        "patch_stock_vs_fp32_max_abs": round(patch_stock_vs_fp32_max, 6),
        "patch_fixed_vs_fp32_max_abs": round(patch_fixed_vs_fp32_max, 6),
        "downstream_top1_match": bool(top1_stock == top1_fixed),
        "downstream_logit_cos_sim": round(logit_cos, 6),
        "downstream_logit_max_abs_diff": round(logit_max_abs, 4),
        "downstream_logit_kl": round(logit_kl, 6),
        "downstream_xy_margin_abs_diff": round(xy_margin_abs_diff, 6),
    }


def load_quark(
    model_dir: Path | None = None,
    apply_speed_fix: bool = True,
) -> tuple[Any, Any]:
    """Load pristine multimodal Quark in bfloat16 on CUDA (strictly offline)."""
    resolved_dir = resolve_quark_dir(model_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    processor = AutoProcessor.from_pretrained(str(resolved_dir), local_files_only=True)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        str(resolved_dir),
        dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=True,
    )
    model.eval()
    if apply_speed_fix:
        apply_vision_linear_patch(model)
    return model, processor


@dataclass
class GenerationResult:
    text: str
    new_tokens: int
    hit_max_tokens: bool
    stop_token_id: int | None = None
    budget_forced: bool = False
    token_ids: tuple[int, ...] | None = None
    stage1_token_ids: tuple[int, ...] | None = None
    suffix_token_ids: tuple[int, ...] | None = None
    stage2_token_ids: tuple[int, ...] | None = None


def clear_model_rope_deltas(model: Any) -> None:
    """Clear stale Qwen3.5 `rope_deltas` caches so `inputs_embeds` forwards never inherit prior-batch shifts."""
    visited: set[int] = set()
    stack: list[Any] = [model]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in visited:
            continue
        visited.add(id(cur))
        if hasattr(cur, "rope_deltas"):
            try:
                cur.rope_deltas = None
            except Exception:
                pass
        if hasattr(cur, "get_base_model"):
            try:
                stack.append(cur.get_base_model())
            except Exception:
                pass
        for attr in ("base_model", "model"):
            sub = getattr(cur, attr, None)
            if sub is not None and id(sub) not in visited:
                stack.append(sub)


@contextlib.contextmanager
def seeded_rng_context(seed: int | None, enabled: bool) -> Any:
    """Fork CPU/CUDA RNG state for reproducible sampling without mutating caller RNG streams."""
    if not enabled or seed is None:
        yield
        return
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices, enabled=True):
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        yield


def normalize_thinking_decoded_text(text: str, enable_thinking: bool) -> str:
    """Restore `<think>\n` prefix stripped by `out_ids[:, in_len:]` when the chat template opened `<think>`."""
    if enable_thinking and not text.lstrip().lower().startswith("<think>"):
        return "<think>\n" + text
    return text


@dataclass
class ForcedChoiceResult:
    pred: str | None
    logp_x: float
    logp_y: float
    margin_y_minus_x: float


def _build_conv_batch(
    prompts: list[str],
    images: list[Image.Image] | None,
    start: int,
    end: int,
    system_prompt: str | None,
) -> list[list[dict[str, Any]]]:
    conv_batch: list[list[dict[str, Any]]] = []
    for idx in range(start, end):
        msgs: list[dict[str, Any]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        if images is not None:
            msgs.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": images[idx]},
                        {"type": "text", "text": prompts[idx]},
                    ],
                }
            )
        else:
            msgs.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompts[idx]}],
                }
            )
        conv_batch.append(msgs)
    return conv_batch


def generate_batch(
    model: Any,
    processor: Any,
    prompts: list[str],
    images: list[Image.Image] | None = None,
    enable_thinking: bool = False,
    max_new_tokens: int = 64,
    batch_size: int = 8,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
) -> list[GenerationResult]:
    """Batched generation (greedy when temperature<=0, seeded sampling otherwise; F16 stop-token aware).

    Restores the `<think>\\n` prefix when `enable_thinking=True` so unclosed thinking traces are
    unambiguously identifiable downstream, and clears Qwen3.5 `rope_deltas` caches in `finally`.
    """
    if images is not None and len(images) != len(prompts):
        raise ValueError(f"prompts ({len(prompts)}) and images ({len(images)}) length mismatch")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    processor.tokenizer.padding_side = "left"
    stop_ids_list = get_stop_token_ids(model, processor)
    stop_ids_set = set(stop_ids_list)
    pad_id = processor.tokenizer.pad_token_id

    results: list[GenerationResult] = []
    n = len(prompts)
    with seeded_rng_context(seed, enabled=temperature > 0.0):
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            conv_batch = _build_conv_batch(prompts, images, start, end, system_prompt)
            inputs = processor.apply_chat_template(
                conv_batch,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
                enable_thinking=enable_thinking,
            )
            target_dev = (
                next((p.device for p in model.parameters()), torch.device("cpu"))
                if hasattr(model, "parameters")
                else torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )
            inputs = {k: v.to(target_dev) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            in_len = inputs["input_ids"].shape[1]
            gen_kwargs: dict[str, Any] = {
                "do_sample": bool(temperature > 0.0),
                "max_new_tokens": max_new_tokens,
                "pad_token_id": pad_id,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
            if stop_ids_list:
                gen_kwargs["eos_token_id"] = stop_ids_list
            clear_model_rope_deltas(model)
            try:
                with torch.no_grad():
                    out_ids = model.generate(**inputs, **gen_kwargs)
            finally:
                clear_model_rope_deltas(model)
            gen_ids = out_ids[:, in_len:].cpu()
            del inputs, out_ids
            for row_ids in gen_ids:
                trimmed, hit_cap, matched_stop = trim_generated_ids(
                    row_ids.tolist(),
                    stop_token_ids=stop_ids_set,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=pad_id,
                )
                text = processor.tokenizer.decode(trimmed, skip_special_tokens=True)
                text = normalize_thinking_decoded_text(text, enable_thinking=enable_thinking)
                results.append(
                    GenerationResult(
                        text=text,
                        new_tokens=len(trimmed),
                        hit_max_tokens=hit_cap,
                        stop_token_id=matched_stop,
                        token_ids=tuple(trimmed),
                    )
                )
    if len(results) != len(prompts):
        raise AssertionError(f"generate_batch returned {len(results)} items for {len(prompts)} prompts")
    return results


BUDGET_FORCE_CLOSE_SUFFIX = (
    "\n\nI have finished thinking. I will now state the brief conclusion and final ANSWER line immediately.\n</think>\n"
)


def is_unclosed_think(text: str) -> bool:
    """Return True if a thinking-mode response lacks a closing `</think>` or re-opens `<think>` after it."""
    lower = str(text).lower()
    last_close = lower.rfind("</think>")
    if last_close == -1:
        return True
    last_open = lower.rfind("<think>")
    return last_open != -1 and last_close < last_open


def needs_think_finalization(res: GenerationResult) -> bool:
    """Return True if Stage-1 generation needs Stage-2 finalization (max-token cap OR early stop with open `<think>`)."""
    return bool(res.hit_max_tokens or is_unclosed_think(res.text))


def select_finalization_suffix(
    res: GenerationResult,
    *,
    force_close_suffix: str = BUDGET_FORCE_CLOSE_SUFFIX,
    closed_fallback_suffix: str = "",
) -> str:
    """Choose the Stage-2 continuation suffix: force-close unclosed `<think>`, else use `closed_fallback_suffix`."""
    return str(force_close_suffix) if is_unclosed_think(res.text) else str(closed_fallback_suffix)


def seed_all_rngs(seed: int) -> None:
    """Pin Python, NumPy, and PyTorch (CPU + CUDA) RNG state before model/adapter initialization."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def generate_batch_budget_forced_think(
    model: Any,
    processor: Any,
    prompts: list[str],
    think_max_new_tokens: int = 1536,
    final_max_new_tokens: int = 256,
    batch_size: int = 48,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    top_p: float = 0.9,
    seed: int | None = None,
) -> list[GenerationResult]:
    """Domain-blind s1-style budget-forced `<think>` generation for text-only Pass-2 reasoning.

    Runs native `enable_thinking=True` up to `think_max_new_tokens`. For any item that either hits
    the Stage-1 cap OR stops early with an unclosed `<think>` tag, continues for up to
    `final_max_new_tokens` — injecting a neutral `</think>` closing cue if `</think>` is open, or
    continuing directly without duplicating `</think>` if the item closed late and truncated
    mid-answer. Internally caps Stage-1/Stage-2 micro-batches so long `torch_chunk_gated_delta_rule`
    prefills fit in 40 GB VRAM.
    """
    think_bs = max(1, min(batch_size, 24 if think_max_new_tokens >= 1024 else 36))
    final_bs = max(1, min(batch_size, 12 if think_max_new_tokens >= 1024 else 24))

    stage1 = generate_batch(
        model,
        processor,
        prompts,
        images=None,
        enable_thinking=True,
        max_new_tokens=think_max_new_tokens,
        batch_size=think_bs,
        system_prompt=system_prompt,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    for r_i in stage1:
        if r_i.token_ids is not None and r_i.stage1_token_ids is None:
            r_i.stage1_token_ids = tuple(r_i.token_ids)
            r_i.suffix_token_ids = ()
            r_i.stage2_token_ids = ()
    needs_cont_idxs = [i for i, r in enumerate(stage1) if needs_think_finalization(r)]
    if not needs_cont_idxs:
        return stage1

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    processor.tokenizer.padding_side = "left"
    stop_ids_list = get_stop_token_ids(model, processor)
    stop_ids_set = set(stop_ids_list)
    pad_id = processor.tokenizer.pad_token_id
    out = list(stage1)

    with seeded_rng_context(None if seed is None else int(seed) + 4099, enabled=temperature > 0.0):
        for start in range(0, len(needs_cont_idxs), final_bs):
            chunk_idxs = needs_cont_idxs[start : start + final_bs]
            use_exact_token_ids = all(stage1[idx].token_ids is not None for idx in chunk_idxs)
            chunk_suffixes: list[str] = []
            chunk_s1_ids: list[tuple[int, ...] | None] = []
            chunk_sfx_ids: list[tuple[int, ...]] = []
            if use_exact_token_ids:
                # Exact Stage-1 token-ID continuation (R-17): eliminates BPE boundary drift on re-tokenization.
                seq_id_lists: list[list[int]] = []
                for idx in chunk_idxs:
                    conv = _build_conv_batch(prompts, None, idx, idx + 1, system_prompt)[0]
                    base_enc = processor.apply_chat_template(
                        conv,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        enable_thinking=True,
                    )
                    raw_base = base_enc["input_ids"]
                    base_ids = list(raw_base[0] if raw_base and isinstance(raw_base[0], (list, tuple)) else raw_base)
                    suffix = select_finalization_suffix(stage1[idx], closed_fallback_suffix="")
                    chunk_suffixes.append(suffix)
                    s1_t = tuple(int(x) for x in (stage1[idx].token_ids or ()))
                    sfx_t = tuple(int(x) for x in processor.tokenizer.encode(suffix, add_special_tokens=False)) if suffix else ()
                    chunk_s1_ids.append(s1_t)
                    chunk_sfx_ids.append(sfx_t)
                    seq_id_lists.append(base_ids + list(s1_t) + list(sfx_t))
                max_len = max(len(s) for s in seq_id_lists)
                fill_id = int(pad_id) if pad_id is not None else 0
                padded_ids = [[fill_id] * (max_len - len(s)) + s for s in seq_id_lists]
                padded_mask = [[0] * (max_len - len(s)) + [1] * len(s) for s in seq_id_lists]
                target_dev = (
                    next((p.device for p in model.parameters()), torch.device("cpu"))
                    if hasattr(model, "parameters")
                    else torch.device("cuda" if torch.cuda.is_available() else "cpu")
                )
                inputs = {
                    "input_ids": torch.tensor(padded_ids, dtype=torch.long).to(target_dev),
                    "attention_mask": torch.tensor(padded_mask, dtype=torch.long).to(target_dev),
                }
            else:
                rendered_texts: list[str] = []
                for idx in chunk_idxs:
                    conv = _build_conv_batch(prompts, None, idx, idx + 1, system_prompt)[0]
                    base_str = processor.apply_chat_template(
                        conv,
                        add_generation_prompt=True,
                        tokenize=False,
                        enable_thinking=True,
                    )
                    thought_body = stage1[idx].text
                    if thought_body.lower().startswith("<think>\n"):
                        thought_body = thought_body[len("<think>\n") :]
                    elif thought_body.lower().startswith("<think>"):
                        thought_body = thought_body[len("<think>") :]
                    suffix = select_finalization_suffix(stage1[idx], closed_fallback_suffix="")
                    chunk_suffixes.append(suffix)
                    if hasattr(processor.tokenizer, "encode"):
                        s1_t: tuple[int, ...] | None = tuple(
                            int(x) for x in processor.tokenizer.encode(thought_body, add_special_tokens=False)
                        )
                        sfx_t = (
                            tuple(int(x) for x in processor.tokenizer.encode(suffix, add_special_tokens=False))
                            if suffix
                            else ()
                        )
                    else:
                        s1_t = None
                        sfx_t = ()
                    chunk_s1_ids.append(s1_t)
                    chunk_sfx_ids.append(sfx_t)
                    rendered_texts.append(base_str + thought_body + suffix)
                enc = processor.tokenizer(
                    rendered_texts,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                inputs = {k: v.to("cuda") for k, v in enc.items()}
            in_len = int(inputs["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {
                "do_sample": bool(temperature > 0.0),
                "max_new_tokens": final_max_new_tokens,
                "pad_token_id": pad_id,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
            if stop_ids_list:
                gen_kwargs["eos_token_id"] = stop_ids_list
            clear_model_rope_deltas(model)
            try:
                with torch.no_grad():
                    out_ids = model.generate(**inputs, **gen_kwargs)
            finally:
                clear_model_rope_deltas(model)
            gen_ids = out_ids[:, in_len:].cpu()
            del inputs, out_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for idx, suffix, s1_t, sfx_t, row_ids in zip(chunk_idxs, chunk_suffixes, chunk_s1_ids, chunk_sfx_ids, gen_ids):
                trimmed, hit_cap, matched_stop = trim_generated_ids(
                    row_ids.tolist(),
                    stop_token_ids=stop_ids_set,
                    max_new_tokens=final_max_new_tokens,
                    pad_token_id=pad_id,
                )
                s2_t = tuple(int(x) for x in trimmed)
                comb_t = (s1_t + sfx_t + s2_t) if s1_t is not None else None
                final_txt = processor.tokenizer.decode(trimmed, skip_special_tokens=True)
                full_txt = stage1[idx].text + suffix + final_txt
                out[idx] = GenerationResult(
                    text=full_txt,
                    new_tokens=stage1[idx].new_tokens + len(trimmed),
                    hit_max_tokens=hit_cap,
                    stop_token_id=matched_stop,
                    budget_forced=True,
                    token_ids=comb_t,
                    stage1_token_ids=s1_t,
                    suffix_token_ids=(sfx_t if s1_t is not None else None),
                    stage2_token_ids=s2_t,
                )
    return out


def build_forced_choice_inputs(
    processor: Any,
    conv_batch: list[list[dict[str, Any]]],
    answer_prefix: str = "ANSWER:",
    enable_thinking: bool = False,
) -> tuple[dict[str, Any], int, int]:
    """Prepare left-padded batch with forced assistant `ANSWER:` prefix and resolve X/Y token IDs (F14).

    Forced-choice scoring always formats with `enable_thinking=False` so `ANSWER:` is placed
    strictly outside any `<think>...</think>` block (never inside an unclosed `<think>` tag).
    """
    _ = enable_thinking  # Always force closed non-thinking template for forced-choice prefix scoring.
    processor.tokenizer.padding_side = "left"
    inputs = processor.apply_chat_template(
        conv_batch,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        enable_thinking=False,
    )
    # Guard against placing ANSWER: inside an unclosed <think> block.
    think_open_id = processor.tokenizer.convert_tokens_to_ids("<think>")
    think_close_id = processor.tokenizer.convert_tokens_to_ids("</think>")
    if isinstance(think_open_id, int) and isinstance(think_close_id, int) and think_open_id >= 0 and think_close_id >= 0:
        row0 = inputs["input_ids"][0].tolist()
        last_open = max((i for i, t in enumerate(row0) if t == think_open_id), default=-1)
        last_close = max((i for i, t in enumerate(row0) if t == think_close_id), default=-1)
        if last_open != -1 and last_close < last_open:
            raise AssertionError("Forced-choice prompt ended inside an unclosed <think> block!")

    prefix_ids = processor.tokenizer.encode(answer_prefix, add_special_tokens=False)
    tok_x_ids = processor.tokenizer.encode(" X", add_special_tokens=False)
    tok_y_ids = processor.tokenizer.encode(" Y", add_special_tokens=False)
    if not prefix_ids or len(tok_x_ids) != 1 or len(tok_y_ids) != 1:
        raise RuntimeError(
            f"Unexpected forced-choice tokenization: prefix={prefix_ids}, X={tok_x_ids}, Y={tok_y_ids}"
        )

    bsz = int(inputs["input_ids"].shape[0])
    pref_len = len(prefix_ids)
    pref_tensor = torch.tensor(prefix_ids, dtype=inputs["input_ids"].dtype).unsqueeze(0).expand(bsz, pref_len)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], pref_tensor], dim=1)
    if "attention_mask" in inputs:
        ones = torch.ones((bsz, pref_len), dtype=inputs["attention_mask"].dtype)
        inputs["attention_mask"] = torch.cat([inputs["attention_mask"], ones], dim=1)
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in inputs and isinstance(inputs[key], torch.Tensor):
            zeros = torch.zeros((bsz, pref_len), dtype=inputs[key].dtype)
            inputs[key] = torch.cat([inputs[key], zeros], dim=1)

    return inputs, int(tok_x_ids[0]), int(tok_y_ids[0])


def score_forced_choice_xy(
    model: Any,
    processor: Any,
    prompts: list[str],
    images: list[Image.Image] | None = None,
    enable_thinking: bool = False,
    batch_size: int = 4,
    system_prompt: str | None = None,
    answer_prefix: str = "ANSWER:",
) -> list[ForcedChoiceResult]:
    """Compute exact forced-choice `log P("ANSWER: X")` vs `log P("ANSWER: Y")` on prompt prefix (F14).

    Because `ANSWER:` is shared identically by both options,
    `log P("ANSWER: Y" | prompt) - log P("ANSWER: X" | prompt)` equals
    `log P(" Y" | prompt + "ANSWER:") - log P(" X" | prompt + "ANSWER:")`,
    requiring only a single batched prefill forward pass (zero autoregressive decoding).
    """
    if images is not None and len(images) != len(prompts):
        raise ValueError(f"prompts ({len(prompts)}) and images ({len(images)}) length mismatch")
    results: list[ForcedChoiceResult] = []
    n = len(prompts)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        conv_batch = _build_conv_batch(prompts, images, start, end, system_prompt)
        inputs, tok_x, tok_y = build_forced_choice_inputs(
            processor,
            conv_batch,
            answer_prefix=answer_prefix,
            enable_thinking=enable_thinking,
        )
        inputs_cuda = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs_cuda, use_cache=False)
            last_logits = outputs.logits[:, -1, :].float()
            log_probs = F.log_softmax(last_logits, dim=-1)
            lp_x = log_probs[:, tok_x].cpu().tolist()
            lp_y = log_probs[:, tok_y].cpu().tolist()
        del outputs, last_logits, log_probs, inputs_cuda, inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for lx, ly in zip(lp_x, lp_y):
            margin = float(ly - lx)
            pred: str | None = "Y" if ly > lx else ("X" if lx > ly else None)
            results.append(
                ForcedChoiceResult(
                    pred=pred,
                    logp_x=round(float(lx), 6),
                    logp_y=round(float(ly), 6),
                    margin_y_minus_x=round(margin, 6),
                )
            )
    if len(results) != len(prompts):
        raise AssertionError(f"score_forced_choice_xy returned {len(results)} items for {len(prompts)} prompts")
    return results
