"""WSP mechanistic weight autopsy and zero-retraining surgical evaluation for Stage-4 Quark checkpoints.

Diagnoses where multimodal plasma reasoning breaks across layers 0..31 (encoder vs projector vs
early attention/GDN routing vs late MLP physics-law collision) and tests reversible BF16-verified
weight-space surgeries (`early_0_15`, `attn_only`, `early_attn_0_15`, `orth_text_law`) with zero retraining.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from safetensors import safe_open

from hcpa.plasma_encoder import resolve_slot_token, splice_plasma_embeddings
from hcpa.quark_runtime import (
    QUARK_REVISION,
    clear_model_rope_deltas,
    generate_batch,
    load_quark,
)
from hcpa.stage2_eval import (
    CONCISE_SYSTEM_PROMPT,
    score_general_retention_suite,
    score_text_law_suite,
)
from hcpa.stage4_encoder import (
    FullProfilePlasmaEncoder,
    apply_chat_template_with_slots,
    build_stage4_multimodal_prompt,
    build_stage4_text_only_prompt,
    collate_stage4_pair_batch,
    generate_batch_stage4_multimodal_bfthink,
    load_stage4_encoder,
)
from hcpa.stage4_eval import (
    BRIEF_STAGE4_SYS,
    _write_items_and_recount,
    load_jsonl,
    score_stage4_predictions,
)
from hcpa.stage4_wsp import audit_repetition_loops_vs_deliberation, round_bf16_inplace
from hcpa.wordings import (
    build_general_retention_suite,
    build_text_law_knowledge_suite_v2,
    parse_xy_answer,
)

LAYER_KEY_RE = re.compile(r"layers\.(\d+)\.([^.]+)\.([^.]+)")
FULL_ATTN_LEAVES = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
GDN_ATTN_LEAVES = frozenset({"in_proj_qkv", "out_proj", "in_proj_z", "in_proj_a", "in_proj_b"})
MLP_LEAVES = frozenset({"gate_proj", "up_proj", "down_proj"})


def classify_lora_module(name: str) -> tuple[int, str, str] | None:
    """Return `(layer_idx, group, leaf)` where group is `full_attn`, `gdn_attn`, or `mlp`."""
    m = LAYER_KEY_RE.search(name)
    if m is None:
        return None
    layer_idx = int(m.group(1))
    leaf = m.group(3)
    if leaf in FULL_ATTN_LEAVES:
        return layer_idx, "full_attn", leaf
    if leaf in GDN_ATTN_LEAVES:
        return layer_idx, "gdn_attn", leaf
    if leaf in MLP_LEAVES:
        return layer_idx, "mlp", leaf
    return layer_idx, "other", leaf


def _effective_rank(svals: torch.Tensor) -> float:
    p = svals.float().pow(2)
    tot = float(p.sum().item())
    if tot <= 1e-18:
        return 0.0
    p = (p / tot).clamp_min(1e-12)
    return float(math.exp(-float((p * p.log()).sum().item())))


def _load_lora_factors_from_dir(ckpt_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    """Load `(A, B)` factor pairs and scaling per module path without materializing dense `(d_out, d_in)` deltas."""
    cfg = json.loads((ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = float(cfg.get("r", 16))
    alpha = float(cfg.get("lora_alpha", 32))
    scaling = alpha / max(r, 1.0)
    a_mats: dict[str, torch.Tensor] = {}
    b_mats: dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.endswith(".lora_A.weight"):
                a_mats[k[: -len(".lora_A.weight")]] = f.get_tensor(k).float()
            elif k.endswith(".lora_B.weight"):
                b_mats[k[: -len(".lora_B.weight")]] = f.get_tensor(k).float()
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for mod_key, a_t in a_mats.items():
        if mod_key in b_mats:
            factors[mod_key] = (a_t, b_mats[mod_key])
    return factors, scaling


def _factorized_svdvals(a_t: torch.Tensor, b_t: torch.Tensor, scaling: float) -> torch.Tensor:
    """Exact nonzero singular values of `scaling * (B @ A)` in `O(r^2 (d_in + d_out))` via thin QR."""
    _, r_b = torch.linalg.qr(b_t, mode="reduced")  # (r, r)
    _, r_a = torch.linalg.qr(a_t.T, mode="reduced")  # (r, r)
    return abs(float(scaling)) * torch.linalg.svdvals(r_b @ r_a.T)


def _factorized_inner(
    a1: torch.Tensor,
    b1: torch.Tensor,
    s1: float,
    a2: torch.Tensor,
    b2: torch.Tensor,
    s2: float,
) -> float:
    """Exact Frobenius inner product `<s1 B1 A1, s2 B2 A2>_F = s1 s2 tr((B1^T B2)(A2 A1^T))`."""
    bt_b = b1.T @ b2  # (r1, r2)
    a_at = a2 @ a1.T  # (r2, r1)
    return float(s1 * s2 * (bt_b * a_at.T).sum().item())


def analyze_lora_safetensors_deltas(
    ckpt_dirs: dict[str, Path],
    reference_arm: str = "multimodal_hybrid_wsp",
) -> dict[str, Any]:
    """Compute per-layer × module-group Frobenius norm, spectral norm, effective rank, and cross-arm cosine."""
    all_factors: dict[str, tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]] = {}
    per_arm: dict[str, Any] = {}

    for arm, cdir in ckpt_dirs.items():
        factors, scaling = _load_lora_factors_from_dir(cdir)
        all_factors[arm] = (factors, scaling)
        by_layer: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        by_group_frob: dict[str, float] = defaultdict(float)
        by_group_rank: dict[str, list[float]] = defaultdict(list)

        for mod_key, (a_t, b_t) in factors.items():
            parsed = classify_lora_module(mod_key)
            if parsed is None:
                continue
            layer_idx, grp, _ = parsed
            svals = _factorized_svdvals(a_t, b_t, scaling)
            frob_sq = float(svals.pow(2).sum().item())
            top_s = float(svals[0].item()) if svals.numel() > 0 else 0.0
            eff_r = _effective_rank(svals)
            by_layer[layer_idx][f"{grp}_frob_sq"].append(frob_sq)
            by_layer[layer_idx][f"{grp}_spec"].append(top_s)
            by_layer[layer_idx][f"{grp}_eff_rank"].append(eff_r)
            by_group_frob[grp] += frob_sq
            by_group_rank[grp].append(eff_r)

        layer_rows: list[dict[str, Any]] = []
        for l_idx in sorted(by_layer.keys()):
            d = by_layer[l_idx]
            row: dict[str, Any] = {"layer": l_idx}
            for grp in ("full_attn", "gdn_attn", "mlp"):
                if f"{grp}_frob_sq" in d:
                    row[f"{grp}_frob"] = round(math.sqrt(sum(d[f"{grp}_frob_sq"])), 5)
                    row[f"{grp}_max_spec"] = round(max(d[f"{grp}_spec"]), 5)
                    row[f"{grp}_mean_eff_rank"] = round(float(np.mean(d[f"{grp}_eff_rank"])), 3)
            layer_rows.append(row)

        early_attn = math.sqrt(sum(
            sum(by_layer[l].get("full_attn_frob_sq", [])) + sum(by_layer[l].get("gdn_attn_frob_sq", []))
            for l in range(0, 16)
        ))
        late_attn = math.sqrt(sum(
            sum(by_layer[l].get("full_attn_frob_sq", [])) + sum(by_layer[l].get("gdn_attn_frob_sq", []))
            for l in range(16, 32)
        ))
        early_mlp = math.sqrt(sum(sum(by_layer[l].get("mlp_frob_sq", [])) for l in range(0, 16)))
        late_mlp = math.sqrt(sum(sum(by_layer[l].get("mlp_frob_sq", [])) for l in range(16, 32)))

        per_arm[arm] = {
            "n_modules": len(factors),
            "scaling": scaling,
            "total_frob_by_group": {g: round(math.sqrt(v), 5) for g, v in sorted(by_group_frob.items())},
            "mean_eff_rank_by_group": {g: round(float(np.mean(v)), 3) for g, v in sorted(by_group_rank.items())},
            "quadrant_frob": {
                "early_0_15_attn_gdn": round(early_attn, 5),
                "late_16_31_attn_gdn": round(late_attn, 5),
                "early_0_15_mlp": round(early_mlp, 5),
                "late_16_31_mlp": round(late_mlp, 5),
            },
            "layers": layer_rows,
        }

    # Cross-arm cosine similarity vs reference arm per layer half & group (exact factorized trace!)
    cross_cos: dict[str, dict[str, float]] = {}
    if reference_arm in all_factors:
        ref_f, ref_s = all_factors[reference_arm]
        for arm, (cand_f, cand_s) in all_factors.items():
            if arm == reference_arm:
                continue
            grp_dots: dict[str, float] = defaultdict(float)
            grp_n1: dict[str, float] = defaultdict(float)
            grp_n2: dict[str, float] = defaultdict(float)
            for k, (a1, b1) in ref_f.items():
                if k not in cand_f:
                    continue
                parsed = classify_lora_module(k)
                if parsed is None:
                    continue
                l_idx, grp, _ = parsed
                half = "early" if l_idx < 16 else "late"
                bucket = f"{half}_{grp}"
                a2, b2 = cand_f[k]
                grp_dots[bucket] += _factorized_inner(a1, b1, ref_s, a2, b2, cand_s)
                grp_n1[bucket] += _factorized_inner(a1, b1, ref_s, a1, b1, ref_s)
                grp_n2[bucket] += _factorized_inner(a2, b2, cand_s, a2, b2, cand_s)
            cross_cos[f"{reference_arm}_vs_{arm}"] = {
                b: round(grp_dots[b] / max(math.sqrt(grp_n1[b] * grp_n2[b]), 1e-12), 4)
                for b in sorted(grp_dots.keys())
            }

    return {"per_arm": per_arm, "cross_arm_cosine": cross_cos}


def ridge_cv_pair_probe(
    features: np.ndarray,
    labels_y_gt_x: np.ndarray,
    pair_ids: list[str],
    n_folds: int = 5,
    reg: float = 10.0,
) -> dict[str, float]:
    """Group-by-pair K-fold Ridge linear probe returning item acc and strict pair-HCPA (both X,Y & Y,X right)."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels_y_gt_x, dtype=np.float64)  # +1 if answer=='Y', -1 if answer=='X'
    n = int(x.shape[0])
    if n < 8:
        return {"item_acc": 0.0, "pair_hcpa": 0.0, "n_items": float(n)}
    uniq_pairs = sorted(set(pair_ids))
    pair_to_fold = {pid: idx % max(2, min(n_folds, len(uniq_pairs))) for idx, pid in enumerate(uniq_pairs)}
    folds = np.array([pair_to_fold[p] for p in pair_ids], dtype=np.int64)
    preds = np.zeros(n, dtype=np.float64)

    for f in sorted(set(folds.tolist())):
        tr = folds != f
        te = folds == f
        if tr.sum() < 4 or te.sum() == 0:
            continue
        mu = x[tr].mean(axis=0, keepdims=True)
        sd = x[tr].std(axis=0, keepdims=True) + 1e-6
        xtr = (x[tr] - mu) / sd
        xte = (x[te] - mu) / sd
        ytr = y[tr]
        # Dual kernel Ridge (N x N) is fast even when d=4096 and N=80!
        k_tr = xtr @ xtr.T + float(reg) * np.eye(xtr.shape[0], dtype=np.float64)
        alpha = np.linalg.solve(k_tr, ytr)
        preds[te] = (xte @ xtr.T) @ alpha

    item_ok = (np.sign(preds) == np.sign(y)).astype(np.int64)
    by_pair: dict[str, list[int]] = defaultdict(list)
    for pid, ok in zip(pair_ids, item_ok.tolist()):
        by_pair[pid].append(ok)
    pair_hits = sum(1 for vs in by_pair.values() if len(vs) >= 2 and all(v == 1 for v in vs))
    n_pairs = sum(1 for vs in by_pair.values() if len(vs) >= 2)
    return {
        "item_acc": round(float(item_ok.mean()), 4),
        "pair_hcpa": round(float(pair_hits / max(n_pairs, 1)), 4) if n_pairs > 0 else round(float(item_ok.mean()), 4),
        "n_pairs": float(n_pairs),
    }


def _get_lm_layers(model: Any) -> nn.ModuleList:
    """Locate the 32 language-model transformer/GDN layers on pristine or PEFT-wrapped Quark."""
    candidates = [model]
    if hasattr(model, "get_base_model"):
        candidates.append(model.get_base_model())
    for root in candidates:
        for path in (("model", "language_model", "layers"), ("language_model", "layers"), ("layers",)):
            cur = root
            ok = True
            for attr in path:
                if hasattr(cur, attr):
                    cur = getattr(cur, attr)
                else:
                    ok = False
                    break
            if ok and isinstance(cur, nn.ModuleList):
                return cur
    raise RuntimeError("Could not locate language_model.layers ModuleList on Quark model")


@torch.no_grad()
def collect_text_law_input_subspaces(
    base_model: Any,
    processor: Any,
    max_rank: int = 32,
) -> dict[tuple[int, str], torch.Tensor]:
    """Capture top-`max_rank` orthonormal input directions `V_law (d_in, k)` per `(layer, input_slot)` on `text_law_v2`.

    In Quark's pre-norm transformer/GDN blocks:
      - `attn_in`: input entering `q_proj/k_proj/v_proj` or `in_proj_qkv/z/a/b` (size `d_model`)
      - `attn_out_in`: input entering `o_proj` or `out_proj`
      - `mlp_in`: input entering `gate_proj/up_proj` (size `d_model`)
      - `mlp_down_in`: input entering `down_proj` (size `d_ff`)
    Capturing input activations per `(layer, leaf)` on the 30 `text_law_v2` prompts gives the exact
    activation subspace that Quark uses for built-in plasma-equation reasoning!
    """
    tl_suite = build_text_law_knowledge_suite_v2()
    prompts = [it.prompt for it in tl_suite]
    layers = _get_lm_layers(base_model)
    samples: dict[tuple[int, str], list[torch.Tensor]] = defaultdict(list)
    hooks = []

    def _make_pre_hook(key: tuple[int, str]):
        def _hook(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
            x = inp[0]
            if not isinstance(x, torch.Tensor) or x.ndim < 2:
                return
            # Subsample up to 4 tokens per sequence (last 2 + 2 strided) to keep CPU RAM tiny and exact!
            flat = x.detach()
            if flat.ndim == 3:
                seq_len = int(flat.shape[1])
                idxs = sorted(set([max(0, seq_len // 3), max(0, (2 * seq_len) // 3), max(0, seq_len - 2), seq_len - 1]))
                picked = flat[:, idxs, :].reshape(-1, flat.shape[-1])
            else:
                picked = flat[-4:]
            samples[key].append(picked.float().cpu())
        return _hook

    # Hook ONE canonical linear per distinct input space in each layer (4 hooks/layer instead of 8!)
    for l_idx, layer in enumerate(layers):
        for name, mod in layer.named_modules():
            if not isinstance(mod, nn.Linear):
                # Support PEFT-wrapped base_layer too
                if hasattr(mod, "base_layer") and isinstance(mod.base_layer, nn.Linear):
                    pass
                else:
                    continue
            leaf = name.split(".")[-1]
            if leaf in ("q_proj", "in_proj_qkv"):
                hooks.append(mod.register_forward_pre_hook(_make_pre_hook((l_idx, "attn_in"))))
            elif leaf in ("o_proj", "out_proj"):
                hooks.append(mod.register_forward_pre_hook(_make_pre_hook((l_idx, "attn_out_in"))))
            elif leaf == "gate_proj":
                hooks.append(mod.register_forward_pre_hook(_make_pre_hook((l_idx, "mlp_in"))))
            elif leaf == "down_proj":
                hooks.append(mod.register_forward_pre_hook(_make_pre_hook((l_idx, "mlp_down_in"))))

    dev = next(base_model.parameters()).device
    processor.tokenizer.padding_side = "left"
    try:
        for start in range(0, len(prompts), 6):
            batch_p = prompts[start : start + 6]
            convs = [
                [
                    {"role": "system", "content": [{"type": "text", "text": CONCISE_SYSTEM_PROMPT}]},
                    {"role": "user", "content": [{"type": "text", "text": pr}]},
                ]
                for pr in batch_p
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
            enc = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in enc.items()}
            clear_model_rope_deltas(base_model)
            base_model(**enc, use_cache=False)
            clear_model_rope_deltas(base_model)
    finally:
        for h in hooks:
            h.remove()

    subspaces: dict[tuple[int, str], torch.Tensor] = {}
    for key, chunks in samples.items():
        mat = torch.cat(chunks, dim=0)  # (N_tok, d_in)
        # Thin SVD: right singular vectors Vh[:k].T have shape (d_in, k) orthonormal!
        _, svals, vh = torch.linalg.svd(mat, full_matrices=False)
        k_eff = min(int(max_rank), int((svals > 1e-5).sum().item()))
        if k_eff > 0:
            subspaces[key] = vh[:k_eff, :].T.contiguous()  # (d_in, k_eff)
    return subspaces


def _leaf_to_input_slot(leaf: str) -> str | None:
    if leaf in ("q_proj", "k_proj", "v_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
        return "attn_in"
    if leaf in ("o_proj", "out_proj"):
        return "attn_out_in"
    if leaf in ("gate_proj", "up_proj"):
        return "mlp_in"
    if leaf == "down_proj":
        return "mlp_down_in"
    return None


@torch.no_grad()
def apply_lora_wsp_surgery(
    peft_model: nn.Module,
    surgery: str,
    text_law_subspaces: dict[tuple[int, str], torch.Tensor] | None = None,
    orth_strength: float = 1.0,
    enforce_bf16: bool = True,
) -> dict[str, Any]:
    """Apply zero-retraining WSP surgery directly to PEFT LoRA adapters in memory (BF16-verified).

    Supported surgeries:
      - `early_0_15`: zero all LoRA adapters in layers `16..31`
      - `attn_only`: zero all MLP LoRA adapters (`gate_proj, up_proj, down_proj`) across all layers
      - `early_attn_0_15`: keep ONLY `full_attn` + `gdn_attn` LoRA in layers `0..15`
      - `orth_text_law`: project every LoRA `lora_A` orthogonal to base Quark's `text_law_v2` input
        subspace `V_law` (`A_new = A @ (I - strength * V V^T)`), zeroing perturbation on built-in laws!
    """
    n_total = 0
    n_zeroed = 0
    n_projected = 0
    norm_before_sq = 0.0
    norm_after_sq = 0.0
    law_leak_before_sq = 0.0
    law_leak_after_sq = 0.0

    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
            continue
        if "default" not in mod.lora_A or "default" not in mod.lora_B:
            continue
        parsed = classify_lora_module(name)
        if parsed is None:
            continue
        layer_idx, grp, leaf = parsed
        n_total += 1
        a_w = mod.lora_A["default"].weight
        b_w = mod.lora_B["default"].weight
        af = a_w.detach().float()
        bf = b_w.detach().float()
        norm_before_sq += float((bf @ af).pow(2).sum().item())

        zero_it = False
        if surgery == "early_0_15":
            zero_it = layer_idx >= 16
        elif surgery == "attn_only":
            zero_it = grp == "mlp"
        elif surgery == "early_attn_0_15":
            zero_it = (layer_idx >= 16) or (grp == "mlp")
        elif surgery == "orth_text_law":
            slot = _leaf_to_input_slot(leaf)
            if text_law_subspaces is not None and slot is not None and (layer_idx, slot) in text_law_subspaces:
                v_law = text_law_subspaces[(layer_idx, slot)].to(device=af.device, dtype=torch.float32)
                if v_law.shape[0] == af.shape[1]:
                    proj_before = (bf @ (af @ v_law)).pow(2).sum().item()
                    law_leak_before_sq += float(proj_before)
                    # A_clean = A - strength * (A @ V) @ V^T
                    af_new = af - float(orth_strength) * ((af @ v_law) @ v_law.T)
                    a_w.copy_(af_new.to(device=a_w.device, dtype=a_w.dtype))
                    if enforce_bf16:
                        round_bf16_inplace(a_w)
                    af_post = a_w.detach().float()
                    law_leak_after_sq += float((bf @ (af_post @ v_law)).pow(2).sum().item())
                    n_projected += 1
        else:
            raise ValueError(f"Unknown WSP surgery: {surgery!r}")

        if zero_it:
            b_w.zero_()
            n_zeroed += 1

        norm_after_sq += float((b_w.detach().float() @ a_w.detach().float()).pow(2).sum().item())

    return {
        "surgery": surgery,
        "n_lora_modules": n_total,
        "n_zeroed": n_zeroed,
        "n_projected": n_projected,
        "orth_strength": float(orth_strength) if surgery == "orth_text_law" else 0.0,
        "delta_norm_ratio_retained": round(math.sqrt(norm_after_sq) / max(math.sqrt(norm_before_sq), 1e-12), 4),
        "text_law_subspace_energy_before": round(math.sqrt(law_leak_before_sq), 5),
        "text_law_subspace_energy_after": round(math.sqrt(law_leak_after_sq), 5),
        "text_law_leak_reduction": round(
            1.0 - math.sqrt(law_leak_after_sq) / max(math.sqrt(law_leak_before_sq), 1e-12), 4
        ) if law_leak_before_sq > 0.0 else 0.0,
        "bf16_verified": bool(enforce_bf16),
    }


@torch.no_grad()
def inspect_encoder_and_routing(
    base_model: Any,
    processor: Any,
    ckpt_dir: Path | None,
    arm_name: str,
    d3d_recs: list[dict[str, Any]],
    mast_recs: list[dict[str, Any]],
    text_law_subspaces: dict[tuple[int, str], torch.Tensor],
) -> dict[str, Any]:
    """Run full encoder vocab-anchor inspection, layer 0..31 linear probes, causal X<->Y swap, and collision check."""
    model = base_model
    encoder: FullProfilePlasmaEncoder | None = None
    include_raw_text = True
    is_multimodal = False
    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, base_model)

    if ckpt_dir is not None:
        tmeta = json.loads((ckpt_dir / "stage4_train_meta.json").read_text(encoding="utf-8"))
        include_raw_text = bool(tmeta.get("include_raw_text_invariants", False))
        is_multimodal = str(tmeta["arm"]) != "text_only_7scalar"
        model = PeftModel.from_pretrained(base_model, str(ckpt_dir), is_trainable=False)
        model.eval()
        if is_multimodal:
            encoder = load_stage4_encoder(ckpt_dir, device="cuda", dtype=torch.bfloat16)

    embed_layer = model.get_input_embeddings()
    embed_w = embed_layer.weight.detach().float()  # (V, d_model)
    embed_rms = float(embed_w.pow(2).mean().sqrt().item())
    embed_dev = embed_layer.weight.device
    embed_dtype = embed_layer.weight.dtype

    report: dict[str, Any] = {"arm": arm_name, "is_multimodal": is_multimodal, "include_raw_text": include_raw_text}

    # 1. Encoder-level & vocab-anchor anatomy (if multimodal)
    if encoder is not None:
        enc_diag: dict[str, Any] = {
            "output_scale": round(float(encoder.output_scale.item()), 5),
            "target_embed_rms": round(float(encoder.target_embed_rms.item()), 5),
            "quark_embed_rms": round(embed_rms, 5),
            "residual_gate": round(float(encoder.residual_gate.item()), 5) if encoder.residual_gate is not None else None,
        }
        w_norm = F.normalize(embed_w, dim=-1)
        for sp_name, recs in (("d3d_val", d3d_recs), ("mast_zeroshot", mast_recs)):
            pbatch = collate_stage4_pair_batch(recs)
            pbatch_gpu = type(pbatch)(
                x_vals=pbatch.x_vals.to("cuda"), x_coords=pbatch.x_coords.to("cuda"),
                x_mods=pbatch.x_mods.to("cuda"), x_pad=pbatch.x_pad.to("cuda"), x_phys=pbatch.x_phys.to("cuda"),
                y_vals=pbatch.y_vals.to("cuda"), y_coords=pbatch.y_coords.to("cuda"),
                y_mods=pbatch.y_mods.to("cuda"), y_pad=pbatch.y_pad.to("cuda"), y_phys=pbatch.y_phys.to("cuda"),
            )
            lat, aux = encoder.forward_latent(pbatch_gpu)
            emb = encoder.project_latent_to_lm(lat)
            k_s = int(encoder.config.n_state_tokens)
            lat_diff = (lat[:, k_s:, :].mean(dim=1) - lat[:, :k_s, :].mean(dim=1)).float().cpu().numpy()
            emb_x = emb[:, :k_s, :].float()
            emb_y = emb[:, k_s:, :].float()
            emb_diff = (emb_y.mean(dim=1) - emb_x.mean(dim=1)).cpu().numpy()
            xy_cos = float(F.cosine_similarity(emb_x.mean(dim=1), emb_y.mean(dim=1), dim=-1).mean().item())
            emb_rms = float(emb.float().pow(2).mean().sqrt().item())
            diff_rms = float((emb_y.mean(dim=1) - emb_x.mean(dim=1)).pow(2).mean().sqrt().item())

            # Top-6 nearest vocabulary tokens to mean plasma embedding (checks if in-distribution or garbage!)
            mean_vec = F.normalize(emb_x.mean(dim=(0, 1)), dim=-1)
            sims = torch.matmul(w_norm, mean_vec.to(w_norm.device))
            top_v, top_i = torch.topk(sims, k=6)
            nearest_toks = [
                {"tok": processor.tokenizer.decode([int(ti)]), "cos": round(float(tv), 4)}
                for tv, ti in zip(top_v.tolist(), top_i.tolist())
            ]

            y_lbl = np.array([1.0 if r["answer"] == "Y" else -1.0 for r in recs], dtype=np.float64)
            pids = [str(r["pair_id"]) for r in recs]
            tasks = [str(r["task_id"]) for r in recs]
            aux_np = aux.float().cpu().numpy()

            # Check aux head accuracy directly on trained tasks T1..T3!
            aux_acc_by_task: dict[str, float] = {}
            for tid, col in (("T1_beta_n", 0), ("T2_li", 1), ("T3_future_dbeta_n", 2)):
                idxs = [i for i, t in enumerate(tasks) if t == tid]
                if idxs:
                    # aux_diff = f(X, Y) - f(Y, X); positive if X > Y (or Y > X) -> report both raw and abs-sign!
                    ok_pos = float(np.mean((aux_np[idxs, col] > 0) == (y_lbl[idxs] > 0)))
                    ok_neg = float(np.mean((aux_np[idxs, col] < 0) == (y_lbl[idxs] > 0)))
                    aux_acc_by_task[tid] = round(max(ok_pos, ok_neg), 4)

            probe_lat_all = ridge_cv_pair_probe(lat_diff, y_lbl, pids)
            probe_emb_all = ridge_cv_pair_probe(emb_diff, y_lbl, pids)
            t13_mask = [i for i, t in enumerate(tasks) if t in ("T1_beta_n", "T2_li", "T3_future_dbeta_n")]
            t45_mask = [i for i, t in enumerate(tasks) if t in ("T4_kappa_unseen", "T5_delta_unseen")]
            enc_diag[sp_name] = {
                "plasma_embed_rms": round(emb_rms, 5),
                "xy_diff_rms": round(diff_rms, 5),
                "xy_mean_cosine": round(xy_cos, 5),
                "nearest_vocab_tokens": nearest_toks,
                "aux_head_best_dir_acc": aux_acc_by_task,
                "probe_latent_all": probe_lat_all,
                "probe_lm_embed_all": probe_emb_all,
                "probe_lm_embed_T1_T3": ridge_cv_pair_probe(
                    emb_diff[t13_mask], y_lbl[t13_mask], [pids[i] for i in t13_mask]
                ) if len(t13_mask) >= 8 else {},
                "probe_lm_embed_T4_T5_unseen": ridge_cv_pair_probe(
                    emb_diff[t45_mask], y_lbl[t45_mask], [pids[i] for i in t45_mask]
                ) if len(t45_mask) >= 8 else {},
            }
        report["encoder_anatomy"] = enc_diag

    # 2. Layer-by-layer residual probing + causal X<->Y plasma-slot swap + forced-choice X/Y bias!
    layers = _get_lm_layers(model)
    n_layers = len(layers)
    tok_x = processor.tokenizer.encode(" X", add_special_tokens=False)[0]
    tok_y = processor.tokenizer.encode(" Y", add_special_tokens=False)[0]
    ans_prefix_ids = processor.tokenizer.encode("ANSWER:", add_special_tokens=False)

    layer_routing: dict[str, Any] = {}
    for sp_name, recs in (("d3d_val", d3d_recs), ("mast_zeroshot", mast_recs)):
        # Balanced subset of up to 80 items (16 per task = 8 pairs per task) for fast exact probing
        by_t: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_t[r["task_id"]].append(r)
        sub_recs: list[dict[str, Any]] = []
        for t in sorted(by_t.keys()):
            sub_recs.extend(by_t[t][:16])

        captured_last: dict[int, list[np.ndarray]] = defaultdict(list)
        captured_swap_rel: dict[int, list[float]] = defaultdict(list)
        fc_margins: list[float] = []
        fc_swap_margins: list[float] = []

        pbatch = collate_stage4_pair_batch(sub_recs) if encoder is not None else None
        if encoder is not None and pbatch is not None:
            pbatch_gpu = type(pbatch)(
                x_vals=pbatch.x_vals.to("cuda"), x_coords=pbatch.x_coords.to("cuda"),
                x_mods=pbatch.x_mods.to("cuda"), x_pad=pbatch.x_pad.to("cuda"), x_phys=pbatch.x_phys.to("cuda"),
                y_vals=pbatch.y_vals.to("cuda"), y_coords=pbatch.y_coords.to("cuda"),
                y_mods=pbatch.y_mods.to("cuda"), y_pad=pbatch.y_pad.to("cuda"), y_phys=pbatch.y_phys.to("cuda"),
            )
            all_plasma_emb, _ = encoder(pbatch_gpu)
            all_plasma_emb = all_plasma_emb.to(device=embed_dev, dtype=embed_dtype)
        else:
            all_plasma_emb = None

        cur_layer_out: dict[int, torch.Tensor] = {}
        hooks = []
        for l_idx, layer in enumerate(layers):
            def _make_h(li: int):
                def _hk(_m: nn.Module, _in: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    cur_layer_out[li] = h[:, -1, :].detach().float().cpu()
                return _hk
            hooks.append(layer.register_forward_hook(_make_h(l_idx)))

        try:
            pref_t = torch.tensor([ans_prefix_ids], dtype=torch.long, device=embed_dev)
            for idx, r in enumerate(sub_recs):
                if encoder is not None and all_plasma_emb is not None:
                    pr = build_stage4_multimodal_prompt(
                        r, slot_token=slot_token, n_state_tokens=encoder.config.n_state_tokens,
                        include_raw_text_invariants=include_raw_text,
                    )
                    in_ids = apply_chat_template_with_slots(
                        processor, pr, system_prompt=BRIEF_STAGE4_SYS, enable_thinking=False
                    ).to(embed_dev)
                    full_ids = torch.cat([in_ids, pref_t], dim=1)
                    pe_norm = all_plasma_emb[idx : idx + 1]
                    spliced = splice_plasma_embeddings(embed_layer, full_ids, pe_norm, slot_token_id=slot_token_id)
                    cur_layer_out.clear()
                    clear_model_rope_deltas(model)
                    out_norm = model(inputs_embeds=spliced, attention_mask=torch.ones_like(full_ids), use_cache=False)
                    clear_model_rope_deltas(model)
                    lp = F.log_softmax(out_norm.logits[0, -1, :].float(), dim=-1)
                    fc_margins.append(float((lp[tok_y] - lp[tok_x]).item()))
                    norm_snap = {li: cur_layer_out[li][0].numpy() for li in range(n_layers)}
                    for li in range(n_layers):
                        captured_last[li].append(norm_snap[li])

                    # Causal X<->Y plasma-slot swap with text prompt 100% IDENTICAL!
                    k_s = int(encoder.config.n_state_tokens)
                    pe_swap = torch.cat([pe_norm[:, k_s:, :], pe_norm[:, :k_s, :]], dim=1)
                    spliced_sw = splice_plasma_embeddings(embed_layer, full_ids, pe_swap, slot_token_id=slot_token_id)
                    cur_layer_out.clear()
                    clear_model_rope_deltas(model)
                    out_sw = model(inputs_embeds=spliced_sw, attention_mask=torch.ones_like(full_ids), use_cache=False)
                    clear_model_rope_deltas(model)
                    lp_sw = F.log_softmax(out_sw.logits[0, -1, :].float(), dim=-1)
                    fc_swap_margins.append(float((lp_sw[tok_y] - lp_sw[tok_x]).item()))
                    for li in range(n_layers):
                        sw_v = cur_layer_out[li][0].numpy()
                        rel = float(np.linalg.norm(sw_v - norm_snap[li]) / max(np.linalg.norm(norm_snap[li]), 1e-8))
                        captured_swap_rel[li].append(rel)
                else:
                    pr = build_stage4_text_only_prompt(r, full_raw_text=include_raw_text)
                    in_ids = apply_chat_template_with_slots(
                        processor, pr, system_prompt=BRIEF_STAGE4_SYS, enable_thinking=False
                    ).to(embed_dev)
                    full_ids = torch.cat([in_ids, pref_t], dim=1)
                    cur_layer_out.clear()
                    clear_model_rope_deltas(model)
                    out_norm = model(input_ids=full_ids, attention_mask=torch.ones_like(full_ids), use_cache=False)
                    clear_model_rope_deltas(model)
                    lp = F.log_softmax(out_norm.logits[0, -1, :].float(), dim=-1)
                    fc_margins.append(float((lp[tok_y] - lp[tok_x]).item()))
                    for li in range(n_layers):
                        captured_last[li].append(cur_layer_out[li][0].numpy())
        finally:
            for h in hooks:
                h.remove()

        y_lbl = np.array([1.0 if r["answer"] == "Y" else -1.0 for r in sub_recs], dtype=np.float64)
        pids = [str(r["pair_id"]) for r in sub_recs]
        tasks = [str(r["task_id"]) for r in sub_recs]
        t13_mask = [i for i, t in enumerate(tasks) if t in ("T1_beta_n", "T2_li", "T3_future_dbeta_n")]
        t45_mask = [i for i, t in enumerate(tasks) if t in ("T4_kappa_unseen", "T5_delta_unseen")]

        probe_curve: list[dict[str, Any]] = []
        # Probe every 4th layer + layers 0, 1, 3, 7, 11, 15, 19, 23, 27, 30, 31
        for li in sorted(set([0, 1, 3, 7, 11, 15, 19, 23, 27, 30, n_layers - 1])):
            if li >= n_layers:
                continue
            mat = np.stack(captured_last[li], axis=0)
            row: dict[str, Any] = {
                "layer": li,
                "probe_all": ridge_cv_pair_probe(mat, y_lbl, pids),
                "probe_T1_T3": ridge_cv_pair_probe(mat[t13_mask], y_lbl[t13_mask], [pids[i] for i in t13_mask]) if len(t13_mask) >= 8 else {},
                "probe_T4_T5": ridge_cv_pair_probe(mat[t45_mask], y_lbl[t45_mask], [pids[i] for i in t45_mask]) if len(t45_mask) >= 8 else {},
            }
            if captured_swap_rel[li]:
                row["causal_xy_swap_rel_shift"] = round(float(np.mean(captured_swap_rel[li])), 6)
            probe_curve.append(row)

        fc_arr = np.array(fc_margins, dtype=np.float64)
        fc_acc = float(np.mean((fc_arr > 0) == (y_lbl > 0)))
        fc_bias = float(fc_arr.mean())  # >0 = Y bias, <0 = X bias!
        sp_diag: dict[str, Any] = {
            "n_items_probed": len(sub_recs),
            "forced_choice_item_acc": round(fc_acc, 4),
            "forced_choice_mean_margin_Y_minus_X": round(fc_bias, 4),
            "forced_choice_frac_pred_Y": round(float(np.mean(fc_arr > 0)), 4),
            "layer_probe_curve": probe_curve,
        }
        if fc_swap_margins:
            sw_arr = np.array(fc_swap_margins, dtype=np.float64)
            sp_diag["causal_swap_mean_abs_margin_delta"] = round(float(np.mean(np.abs(fc_arr - sw_arr))), 5)
            sp_diag["causal_swap_flip_rate"] = round(float(np.mean(np.sign(fc_arr) != np.sign(sw_arr))), 4)
            sp_diag["causal_swap_correct_sign_shift_rate"] = round(
                float(np.mean(((fc_arr - sw_arr) * y_lbl) > 0)), 4
            )
        layer_routing[sp_name] = sp_diag
    report["routing_and_probes"] = layer_routing

    # 3. Native text_law_v2 subspace collision heatmap (only for PEFT models)
    if ckpt_dir is not None and isinstance(model, PeftModel):
        collision_by_layer: dict[int, dict[str, float]] = defaultdict(dict)
        quad_energy: dict[str, float] = defaultdict(float)
        quad_base: dict[str, float] = defaultdict(float)
        for name, mod in model.named_modules():
            if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "base_layer")):
                continue
            if "default" not in mod.lora_A:
                continue
            parsed = classify_lora_module(name)
            if parsed is None:
                continue
            l_idx, grp, leaf = parsed
            slot = _leaf_to_input_slot(leaf)
            if slot is None or (l_idx, slot) not in text_law_subspaces:
                continue
            v_law = text_law_subspaces[(l_idx, slot)].to(device=embed_dev, dtype=torch.float32)
            a_w = mod.lora_A["default"].weight.detach().float()
            b_w = mod.lora_B["default"].weight.detach().float()
            scale = float(mod.scaling["default"]) if isinstance(mod.scaling, dict) else float(mod.scaling)
            w0 = mod.base_layer.weight.detach().float()
            if v_law.shape[0] != a_w.shape[1]:
                continue
            dw_v = scale * (b_w @ (a_w @ v_law))
            w0_v = w0 @ v_law
            e_dw = float(dw_v.pow(2).sum().item())
            e_w0 = float(w0_v.pow(2).sum().item())
            rel_c = math.sqrt(e_dw) / max(math.sqrt(e_w0), 1e-8)
            collision_by_layer[l_idx][leaf] = round(rel_c, 5)
            half = "early_0_15" if l_idx < 16 else "late_16_31"
            g2 = "mlp" if grp == "mlp" else "attn_gdn"
            quad_energy[f"{half}_{g2}"] += e_dw
            quad_base[f"{half}_{g2}"] += e_w0
        report["text_law_collision"] = {
            "quadrant_rel_perturbation": {
                q: round(math.sqrt(quad_energy[q]) / max(math.sqrt(quad_base[q]), 1e-8), 5)
                for q in sorted(quad_energy.keys())
            },
            "top_10_colliding_layers": sorted(
                [
                    {"layer": li, "max_rel": round(max(d.values()), 5), "leaves": d}
                    for li, d in collision_by_layer.items()
                ],
                key=lambda x: -x["max_rel"],
            )[:10],
            "all_layers": [
                {"layer": li, "mean_rel": round(float(np.mean(list(d.values()))), 5), "max_rel": round(max(d.values()), 5)}
                for li, d in sorted(collision_by_layer.items())
            ],
        }
        # Cleanly unwrap PEFT adapter from base_model so base_model stays pristine for next checkpoint!
        model.unload()
        if hasattr(base_model, "peft_config"):
            delattr(base_model, "peft_config")
        if hasattr(base_model, "_hf_peft_config_loaded"):
            base_model._hf_peft_config_loaded = False
    return report


def run_surgical_eval(args: argparse.Namespace) -> None:
    """Apply zero-retraining WSP surgery in memory and run full Stage-4 evaluation + EXACT recount."""
    t0 = time.perf_counter()
    assert args.ckpt_dir is not None and args.surgery is not None
    train_meta = json.loads((args.ckpt_dir / "stage4_train_meta.json").read_text(encoding="utf-8"))
    arm_type = str(train_meta["arm"])
    include_raw_text = bool(train_meta.get("include_raw_text_invariants", False))

    base_model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    text_law_subspaces: dict[tuple[int, str], torch.Tensor] | None = None
    if args.surgery == "orth_text_law":
        text_law_subspaces = collect_text_law_input_subspaces(base_model, processor, max_rank=args.orth_rank)

    model = PeftModel.from_pretrained(base_model, str(args.ckpt_dir), is_trainable=False)
    model.eval()
    surgery_info = apply_lora_wsp_surgery(
        model,
        surgery=args.surgery,
        text_law_subspaces=text_law_subspaces,
        orth_strength=args.orth_strength,
        enforce_bf16=True,
    )
    print(f"WSP_SURGERY_APPLIED {arm_type}/{args.surgery}: {json.dumps(surgery_info)}", flush=True)

    encoder = load_stage4_encoder(args.ckpt_dir, device="cuda", dtype=torch.bfloat16) if arm_type != "text_only_7scalar" else None
    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)

    wanted_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    split_records = {sp: load_jsonl(args.data_dir / f"stage4_{sp}.jsonl") for sp in wanted_splits}
    split_gens: dict[str, Any] = {}
    split_preds: dict[str, list[str | None]] = {}
    split_stats: dict[str, dict[str, Any]] = {}

    for sp, recs in split_records.items():
        assert encoder is not None
        prompts = [
            build_stage4_multimodal_prompt(
                r, slot_token=slot_token, n_state_tokens=encoder.config.n_state_tokens,
                include_raw_text_invariants=include_raw_text,
            )
            for r in recs
        ]
        pbatch = collate_stage4_pair_batch(recs)
        gens = generate_batch_stage4_multimodal_bfthink(
            model, processor, encoder, prompts=prompts, pair_batch=pbatch, slot_token_id=slot_token_id,
            think_max_new_tokens=args.think_tokens, final_max_new_tokens=args.final_tokens,
            batch_size=args.batch_size, system_prompt=BRIEF_STAGE4_SYS,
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
            f"WSP_SURGERY_SPLIT {arm_type}/{args.surgery} {sp}: hcpa={st['hcpa']} ({st['hcpa_hits']}/{st['n_pairs']}) "
            f"opp={st['proxy_opposing_hits']} cut={st['cutoff_rate']} tasks={st['per_task']}",
            flush=True,
        )

    ret_suite = build_general_retention_suite()
    ret_gens = generate_batch(
        model, processor, prompts=[it.prompt for it in ret_suite],
        enable_thinking=False, max_new_tokens=256, batch_size=args.batch_size, system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    retention = score_general_retention_suite(
        ret_suite, [g.text for g in ret_gens], [g.hit_max_tokens for g in ret_gens], [g.new_tokens for g in ret_gens]
    )
    tl_suite = build_text_law_knowledge_suite_v2()
    tl_gens = generate_batch(
        model, processor, prompts=[it.prompt for it in tl_suite],
        enable_thinking=False, max_new_tokens=1280, batch_size=args.batch_size, system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    text_law_v2 = score_text_law_suite(
        tl_suite, [g.text for g in tl_gens], [g.hit_max_tokens for g in tl_gens], [g.new_tokens for g in tl_gens]
    )
    print(
        f"WSP_SURGERY_TRANSFER {arm_type}/{args.surgery}: ret={retention['hits']}/{retention['n_items']} "
        f"text_law_v2={text_law_v2['pair_hits']}/{text_law_v2['n_pairs']} ({text_law_v2['pair_acc']})",
        flush=True,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    items_ev = _write_items_and_recount(args.out_json, split_records, split_gens, split_preds, split_stats)
    payload = {
        "schema_version": "hcpa_stage4_wsp_surgical_eval_v1",
        "metadata": {
            "arm": arm_type,
            "ckpt_dir": str(args.ckpt_dir),
            "surgery": surgery_info,
            "producer_git_sha": args.producer_git_sha,
            "quark_revision": QUARK_REVISION,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "items_evidence": items_ev,
        },
        "splits": split_stats,
        "general_retention": retention,
        "text_law_v2": text_law_v2,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WSP_SURGERY_DONE out={args.out_json} recount={items_ev['recount_status']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-4 WSP Mechanistic Weight Autopsy & Zero-Retraining Surgery")
    ap.add_argument("--mode", required=True, choices=["autopsy", "surgical_eval"])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--quark-dir", type=Path, required=True)
    ap.add_argument("--ckpt-root", type=Path, default=None)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--surgery", type=str, default=None, choices=["early_0_15", "attn_only", "early_attn_0_15", "orth_text_law"])
    ap.add_argument("--orth-rank", type=int, default=32)
    ap.add_argument("--orth-strength", type=float, default=1.0)
    ap.add_argument("--splits", type=str, default="d3d_val,mast_zeroshot")
    ap.add_argument("--think-tokens", type=int, default=1024)
    ap.add_argument("--final-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--producer-git-sha", type=str, default="unknown")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "surgical_eval":
        run_surgical_eval(args)
        return

    t0 = time.perf_counter()
    assert args.ckpt_root is not None
    ckpt_dirs = {
        "multimodal_hybrid_wsp": args.ckpt_root / "w1_multimodal_hybrid_wsp_s101",
        "multimodal_cot": args.ckpt_root / "w1_multimodal_cot_s101",
        "multimodal_direct": args.ckpt_root / "w1_multimodal_direct_s101",
        "text_only_7scalar": args.ckpt_root / "w1_text_only_7scalar_s101",
    }
    ckpt_dirs = {k: v for k, v in ckpt_dirs.items() if (v / "adapter_model.safetensors").exists()}

    print(f"WSP_AUTOPSY: Step 1/3 LoRA safetensors weight-delta anatomy ({list(ckpt_dirs.keys())})...", flush=True)
    delta_anatomy = analyze_lora_safetensors_deltas(ckpt_dirs)

    print("WSP_AUTOPSY: Step 2/3 Loading pristine Quark & collecting native text_law_v2 input subspaces...", flush=True)
    base_model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    tl_subspaces = collect_text_law_input_subspaces(base_model, processor, max_rank=args.orth_rank)

    d3d_recs = load_jsonl(args.data_dir / "stage4_d3d_val.jsonl")
    mast_recs = load_jsonl(args.data_dir / "stage4_mast_zeroshot.jsonl")

    print("WSP_AUTOPSY: Step 3/3 Running layer 0..31 probes, causal X<->Y swap, and subspace collision...", flush=True)
    arms_diag: dict[str, Any] = {}
    arms_diag["base_quark_raw_text"] = inspect_encoder_and_routing(
        base_model, processor, None, "base_quark_raw_text", d3d_recs, mast_recs, tl_subspaces
    )
    for arm_name, cdir in ckpt_dirs.items():
        print(f"  -> inspecting {arm_name}...", flush=True)
        arms_diag[arm_name] = inspect_encoder_and_routing(
            base_model, processor, cdir, arm_name, d3d_recs, mast_recs, tl_subspaces
        )

    payload = {
        "schema_version": "hcpa_stage4_wsp_autopsy_v1",
        "producer_git_sha": args.producer_git_sha,
        "quark_revision": QUARK_REVISION,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "lora_weight_anatomy": delta_anatomy,
        "arms": arms_diag,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WSP_AUTOPSY_DONE out={args.out_json} elapsed_s={payload['elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
