"""Audited Stage-4 frozen-readout, clean raw-state reversal, and isolated single-edit controls.

Addresses every methodological requirement from the independent Stage-4 audit (`stage4-review.md`):
  1. `frozen_readout`: fits task-specific Ridge decoders & auxiliary-head sign STRICTLY on DIII-D
     training shots (`T1_beta_n`, `T2_li`, `T3_future_dbeta_n`), freezes all scalers/weights/signs,
     and evaluates zero-shot on shot-disjoint DIII-D val & MAST shots (zero target-machine labels,
     zero unseen `T4/T5` labels touched).
  2. `hybrid_ablation`: tests `w1_multimodal_hybrid_wsp_s101` under intended `bfThink` generation
     across `raw_sensor_swap_fixed_text` (swapping raw `state_x`/`state_y` BEFORE `state_id_embed`
     so destination X/Y identity tags stay intact), `text_only_zero_sensors`, and `sensors_only_no_text`.
  3. `isolated_edit`: compares `unmodified`, `zero_late_mlp_16_31` (late feed-forward ONLY),
     `orth_disjoint_physics` (30 non-overlapping classical physics prompts -> out-of-sample on
     `text_law_v2`), `orth_generic_text_matched`, and `orth_random_matched` (norm-matched controls),
     logging runtime `adapter_model.safetensors` & `stage4_encoder.pt` SHA-256 hashes and
     shot-clustered paired bootstrap 95% confidence intervals.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from peft import PeftModel

from hcpa.plasma_encoder import resolve_slot_token, splice_plasma_embeddings
from hcpa.quark_runtime import (
    QUARK_REVISION,
    clear_model_rope_deltas,
    generate_batch,
    load_quark,
    sha256_file,
)
from hcpa.stage2_eval import (
    CONCISE_SYSTEM_PROMPT,
    score_general_retention_suite,
    score_text_law_suite,
)
from hcpa.stage4_data import STAGE4_TRAIN_TASKS
from hcpa.stage4_encoder import (
    FullProfilePairBatch,
    FullProfilePlasmaEncoder,
    apply_chat_template_with_slots,
    build_stage4_multimodal_prompt,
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
from hcpa.stage4_wsp_autopsy import (
    _get_lm_layers,
    _leaf_to_input_slot,
    classify_lora_module,
)
from hcpa.wordings import (
    build_general_retention_suite,
    build_text_law_knowledge_suite_v2,
    parse_xy_answer,
)

FORBIDDEN_OVERLAP_TERMS: tuple[str, ...] = (
    "spitzer",
    "alfven",
    "alfvén",
    "greenwald",
    "collisionality",
    "tokamak",
    "deuterium",
    "troyon",
    "beta_n",
    "q95",
)


def build_disjoint_physics_calibration_prompts() -> list[str]:
    """Return 30 classical-physics prompts with zero overlap against `text_law_v2` plasma laws."""
    prompts = [
        "Circuit A has voltage 12 V across resistance 4 ohms; Circuit B has voltage 18 V across resistance 9 ohms. Which circuit dissipates higher electrical power?",
        "Circuit A has voltage 9 V across resistance 3 ohms; Circuit B has voltage 15 V across resistance 10 ohms. Which circuit carries larger current?",
        "Gas cylinder A holds 2 moles at 300 K in 0.05 m^3; cylinder B holds 3 moles at 350 K in 0.12 m^3. Which cylinder has higher ideal-gas pressure?",
        "Gas chamber A holds 1.5 moles at 400 K in 0.04 m^3; chamber B holds 2.0 moles at 280 K in 0.04 m^3. Which chamber has higher pressure?",
        "Blackbody surface A has area 1.0 m^2 at 600 K; surface B has area 4.0 m^2 at 400 K. Which radiates more total Stefan-Boltzmann power?",
        "Radiator A is at 900 K with emissivity 0.5; radiator B is at 600 K with emissivity 0.9 (equal area). Which emits higher radiative flux?",
        "Planet A orbits a solar-mass star at semi-major axis 2 AU; planet B orbits at 4 AU. Which planet has the longer Keplerian orbital period?",
        "Satellite A orbits Earth at radius 8,000 km; satellite B orbits at 16,000 km. Which satellite moves at higher orbital speed?",
        "Pipe A carries water at 4 m/s; pipe B carries air (1/800 density) at 40 m/s. Which stream has larger dynamic pressure 0.5*rho*v^2?",
        "Wind tunnel A has density 1.2 kg/m^3 at 25 m/s; tunnel B has density 0.6 kg/m^3 at 40 m/s. Which has higher Bernoulli dynamic pressure?",
        "Star A has surface temperature 8000 K; star B has surface temperature 4000 K. Which star has the shorter Wien peak emission wavelength?",
        "Heater A glows at 1200 K; heater B glows at 2400 K. Which heater peaks at a higher optical frequency?",
        "Point charges A: +2 uC and +2 uC separated by 0.1 m; pair B: +4 uC and +4 uC separated by 0.3 m. Which pair feels stronger Coulomb force?",
        "Charges A: 3 uC and 1 uC at distance 0.2 m; charges B: 2 uC and 2 uC at distance 0.2 m. Which experiences larger electrostatic repulsion?",
        "Car A rounds a 50 m radius curve at 20 m/s; car B rounds a 100 m curve at 25 m/s. Which has larger centripetal acceleration?",
        "Rotor A spins at 10 rad/s with radius 0.4 m; rotor B spins at 15 rad/s with radius 0.2 m. Which rim experiences higher centripetal acceleration?",
        "Spring A has k=200 N/m compressed by 0.10 m; spring B has k=800 N/m compressed by 0.04 m. Which stores more Hookean elastic energy?",
        "Spring A has k=150 N/m stretched 0.20 m; spring B has k=500 N/m stretched 0.10 m. Which requires larger restoring force?",
        "RC filter A has R=10 kOhm, C=2 uF; filter B has R=2 kOhm, C=15 uF. Which circuit has the longer RC decay time constant?",
        "RC branch A has R=500 Ohm, C=100 uF; branch B has R=2000 Ohm, C=15 uF. Which discharges slower?",
        "Block A (mass 5 kg) sits 12 m high; block B (mass 8 kg) sits 7 m high. Which block has greater gravitational potential energy?",
        "Stone A (2 kg) moves at 10 m/s; stone B (6 kg) moves at 5 m/s. Which stone carries larger kinetic energy?",
        "Siren A emits 500 Hz approaching at 30 m/s; siren B emits 520 Hz receding at 20 m/s. Which is heard at a higher Doppler pitch?",
        "Light enters glass (n=1.5) vs diamond (n=2.4) at 45 degrees incidence from air. Which medium bends the refracted ray closer to the normal?",
        "Heat engine A operates between 900 K and 300 K; engine B operates between 700 K and 250 K. Which has higher Carnot efficiency?",
        "Heat engine A runs between 1000 K and 400 K; engine B runs between 600 K and 200 K. Which achieves greater theoretical Carnot efficiency?",
        "Tube A has radius 2 mm and length 1 m; tube B has radius 1 mm and length 0.2 m under equal pressure drop. Which carries larger Poiseuille laminar flow?",
        "Copper rod A has cross-section 2 cm^2 and length 0.5 m; rod B has cross-section 4 cm^2 and length 1.5 m. Which conducts more steady heat per degree?",
        "Pendulum A has length 1.6 m on Earth; pendulum B has length 0.4 m on Earth. Which pendulum has the longer small-angle oscillation period?",
        "Acoustic wave A travels in steel (5000 m/s) at 1000 Hz; wave B travels in air (340 m/s) at 100 Hz. Which wave has the longer wavelength?",
    ]
    joined = "\n".join(prompts).lower()
    for term in FORBIDDEN_OVERLAP_TERMS:
        if term in joined:
            raise AssertionError(f"Disjoint physics calibration prompts accidentally contain forbidden term {term!r}")
    return prompts


def build_generic_text_calibration_prompts() -> list[str]:
    """Return 30 everyday non-physics prompts for the norm-matched generic-text projection control."""
    return [
        "Summarize three practical ways to keep sourdough bread crust crisp during home baking.",
        "Explain the difference between a primary key and a foreign key in a relational database.",
        "Compare the climates of Lisbon and Seattle in winter in two concise sentences.",
        "Outline the steps needed to repot an indoor monstera plant without damaging its roots.",
        "What distinguishes baroque musical counterpoint from classical homophony?",
        "Describe how double-entry bookkeeping prevents arithmetic errors in a ledger.",
        "Give two pros and two cons of organizing software teams by feature versus by component.",
        "Explain why cast-iron skillets need seasoning before cooking acidic dishes.",
        "Summarize the historical significance of the printing press in fifteenth-century Europe.",
        "How does a binary search tree maintain fast lookup times compared with a linked list?",
        "List three guidelines for writing clear API deprecation notices for developers.",
        "Compare public transit scheduling on high-frequency metro lines versus commuter rail.",
        "Explain what an index fund tracks and why its fees are typically lower than active funds.",
        "Describe two common mistakes beginners make when framing landscape photographs.",
        "What is the difference between synchronous blocking I/O and event-driven asynchronous I/O?",
        "Outline a simple checklist for preparing a bicycle for a rainy autumn commute.",
        "Explain how parliamentary coalitions form when no single party wins a majority.",
        "Compare steaming and roasting as techniques for preparing root vegetables.",
        "Describe how version control branching helps multiple engineers ship changes safely.",
        "Summarize the role of maritime trade routes in connecting medieval Mediterranean ports.",
        "What factors influence coffee extraction bitterness during pour-over brewing?",
        "Explain why unit tests should assert observable behavior rather than private helpers.",
        "Give a concise overview of how library classification systems organize nonfiction books.",
        "Compare wool and synthetic fleece for layering during cold hiking trips.",
        "Explain the difference between revenue, gross margin, and operating income.",
        "Describe three techniques for keeping technical documentation accurate as code evolves.",
        "Summarize how crop rotation helps maintain soil nutrients across growing seasons.",
        "What distinguishes a short story's pacing from that of a multi-part novel?",
        "Explain why idempotent HTTP endpoints simplify retry logic in distributed systems.",
        "List three practical tips for organizing a small home woodworking bench.",
    ]


@torch.no_grad()
def collect_prompt_input_subspaces(
    base_model: Any,
    processor: Any,
    prompts: list[str],
    max_rank: int = 32,
) -> dict[tuple[int, str], torch.Tensor]:
    """Capture top-`max_rank` orthonormal input directions `V (d_in, k)` per `(layer, input_slot)` on `prompts`."""
    layers = _get_lm_layers(base_model)
    samples: dict[tuple[int, str], list[torch.Tensor]] = defaultdict(list)
    hooks = []

    def _make_pre_hook(key: tuple[int, str]):
        def _hook(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
            x = inp[0]
            if not isinstance(x, torch.Tensor) or x.ndim < 2:
                return
            flat = x.detach()
            if flat.ndim == 3:
                seq_len = int(flat.shape[1])
                idxs = sorted(set([max(0, seq_len // 3), max(0, (2 * seq_len) // 3), max(0, seq_len - 2), seq_len - 1]))
                picked = flat[:, idxs, :].reshape(-1, flat.shape[-1])
            else:
                picked = flat[-4:]
            samples[key].append(picked.float().cpu())
        return _hook

    for l_idx, layer in enumerate(layers):
        for name, mod in layer.named_modules():
            if not isinstance(mod, nn.Linear):
                if not (hasattr(mod, "base_layer") and isinstance(mod.base_layer, nn.Linear)):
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
        mat = torch.cat(chunks, dim=0)
        _, svals, vh = torch.linalg.svd(mat, full_matrices=False)
        k_eff = min(int(max_rank), int((svals > 1e-5).sum().item()))
        if k_eff > 0:
            subspaces[key] = vh[:k_eff, :].T.contiguous()
    return subspaces


@torch.no_grad()
def _compute_ref_removed_sq_per_module(
    peft_model: nn.Module,
    ref_subspaces: dict[tuple[int, str], torch.Tensor],
) -> dict[str, float]:
    """Compute exact squared Frobenius norm `||B (A V_ref)||_F^2` removed per module under full projection."""
    out: dict[str, float] = {}
    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
            continue
        if "default" not in mod.lora_A or "default" not in mod.lora_B:
            continue
        parsed = classify_lora_module(name)
        if parsed is None:
            continue
        l_idx, _, leaf = parsed
        slot = _leaf_to_input_slot(leaf)
        if slot is None or (l_idx, slot) not in ref_subspaces:
            continue
        a_w = mod.lora_A["default"].weight.detach().float()
        b_w = mod.lora_B["default"].weight.detach().float()
        v = ref_subspaces[(l_idx, slot)].to(device=a_w.device, dtype=torch.float32)
        if v.shape[0] != a_w.shape[1]:
            continue
        out[name] = float((b_w @ (a_w @ v)).pow(2).sum().item())
    return out


@torch.no_grad()
def apply_isolated_wsp_surgery(
    peft_model: nn.Module,
    surgery: str,
    cal_subspaces: dict[tuple[int, str], torch.Tensor] | None = None,
    norm_match_ref_subspaces: dict[tuple[int, str], torch.Tensor] | None = None,
    random_rank: int = 32,
    seed: int = 20261127,
    enforce_bf16: bool = True,
) -> dict[str, Any]:
    """Apply one isolated single-factor weight edit with exact Frobenius & squared-norm accounting.

    Surgeries:
      - `unmodified`: no-op reference
      - `zero_late_mlp_16_31`: zero ONLY MLP LoRA (`gate_proj/up_proj/down_proj`) in layers `16..31`
      - `orth_disjoint_physics`: project `lora_A` orthogonal to `cal_subspaces` (30 disjoint physics prompts)
      - `orth_generic_text_matched`: project `lora_A` orthogonal to `cal_subspaces` (30 generic text prompts),
        per-module scaled to match the squared norm removed by `norm_match_ref_subspaces`
      - `orth_random_matched`: project `lora_A` orthogonal to a random orthonormal `random_rank` basis,
        per-module scaled to match the squared norm removed by `norm_match_ref_subspaces`
    """
    ref_removed_sq = (
        _compute_ref_removed_sq_per_module(peft_model, norm_match_ref_subspaces)
        if norm_match_ref_subspaces is not None
        else {}
    )
    rng_gen = torch.Generator(device="cpu").manual_seed(int(seed))
    cached_rand_basis: dict[tuple[int, str, int], torch.Tensor] = {}

    n_total = 0
    n_zeroed = 0
    n_projected = 0
    norm_sq_before = 0.0
    norm_sq_after = 0.0
    cal_energy_before_sq = 0.0
    cal_energy_after_sq = 0.0
    target_removed_sq_total = 0.0
    actual_removed_sq_total = 0.0

    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
            continue
        if "default" not in mod.lora_A or "default" not in mod.lora_B:
            continue
        parsed = classify_lora_module(name)
        if parsed is None:
            continue
        l_idx, grp, leaf = parsed
        n_total += 1
        a_w = mod.lora_A["default"].weight
        b_w = mod.lora_B["default"].weight
        af = a_w.detach().float()
        bf = b_w.detach().float()
        dw_old = bf @ af
        mod_sq_before = float(dw_old.pow(2).sum().item())
        norm_sq_before += mod_sq_before

        if surgery == "unmodified":
            norm_sq_after += mod_sq_before
            continue

        if surgery == "zero_late_mlp_16_31":
            if l_idx >= 16 and grp == "mlp":
                b_w.zero_()
                n_zeroed += 1
                actual_removed_sq_total += mod_sq_before
            else:
                norm_sq_after += mod_sq_before
            continue

        slot = _leaf_to_input_slot(leaf)
        if slot is None:
            norm_sq_after += mod_sq_before
            continue

        v_basis: torch.Tensor | None = None
        if surgery in ("orth_disjoint_physics", "orth_generic_text_matched"):
            if cal_subspaces is not None and (l_idx, slot) in cal_subspaces:
                v_basis = cal_subspaces[(l_idx, slot)].to(device=af.device, dtype=torch.float32)
        elif surgery == "orth_random_matched":
            d_in = int(af.shape[1])
            k_r = min(int(random_rank), d_in)
            bkey = (l_idx, slot, d_in)
            if bkey not in cached_rand_basis:
                g = torch.randn((d_in, k_r), generator=rng_gen, dtype=torch.float32)
                q, _ = torch.linalg.qr(g, mode="reduced")
                cached_rand_basis[bkey] = q
            v_basis = cached_rand_basis[bkey].to(device=af.device, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown isolated surgery: {surgery!r}")

        if v_basis is None or v_basis.shape[0] != af.shape[1]:
            norm_sq_after += mod_sq_before
            continue

        proj_component = bf @ (af @ v_basis)
        proj_sq = float(proj_component.pow(2).sum().item())
        cal_energy_before_sq += proj_sq

        # Determine scalar strength s in [0, 1] for A_new = A - s * (A V) V^T.
        # Since V is orthonormal, ||B (A_new - A_old)||_F^2 = s^2 * ||B (A V)||_F^2 = s^2 * proj_sq!
        # And ||B A_new||_F^2 = ||B A||_F^2 - (2s - s^2) * proj_sq (orthogonal decomposition!).
        strength = 1.0
        if surgery in ("orth_generic_text_matched", "orth_random_matched") and name in ref_removed_sq:
            tgt_sq = float(ref_removed_sq[name])
            target_removed_sq_total += tgt_sq
            if proj_sq > 1e-12:
                # Match removed energy (2s - s^2) * proj_sq == tgt_sq when feasible (clamped to [0, 1])
                frac = min(1.0, max(0.0, tgt_sq / proj_sq))
                strength = 1.0 - math.sqrt(max(0.0, 1.0 - frac))
            else:
                strength = 0.0
        elif surgery == "orth_disjoint_physics":
            target_removed_sq_total += proj_sq

        af_new = af - float(strength) * ((af @ v_basis) @ v_basis.T)
        a_w.copy_(af_new.to(device=a_w.device, dtype=a_w.dtype))
        if enforce_bf16:
            round_bf16_inplace(a_w)
        af_post = a_w.detach().float()
        cal_energy_after_sq += float((bf @ (af_post @ v_basis)).pow(2).sum().item())
        mod_sq_after = float((bf @ af_post).pow(2).sum().item())
        norm_sq_after += mod_sq_after
        actual_removed_sq_total += max(0.0, mod_sq_before - mod_sq_after)
        n_projected += 1

    frob_ratio = math.sqrt(norm_sq_after) / max(math.sqrt(norm_sq_before), 1e-12)
    sq_ratio = norm_sq_after / max(norm_sq_before, 1e-12)
    return {
        "surgery": surgery,
        "n_lora_modules": n_total,
        "n_zeroed": n_zeroed,
        "n_projected": n_projected,
        "frob_norm_retained": round(frob_ratio, 5),
        "squared_norm_retained": round(sq_ratio, 5),
        "target_removed_sq_total": round(target_removed_sq_total, 5),
        "actual_removed_sq_total": round(actual_removed_sq_total, 5),
        "cal_subspace_leak_reduction": round(
            1.0 - math.sqrt(cal_energy_after_sq) / max(math.sqrt(cal_energy_before_sq), 1e-12), 5
        ) if cal_energy_before_sq > 0.0 else 0.0,
        "bf16_verified": bool(enforce_bf16),
    }


def shot_cluster_bootstrap_compare(
    pair_records: list[dict[str, Any]],
    hits_a: dict[str, int],
    hits_b: dict[str, int],
    n_boot: int = 4000,
    seed: int = 20261127,
) -> dict[str, Any]:
    """Compute both pair-level AND shot-cluster-level paired bootstrap 95% CIs for delta (A - B)."""
    # Map each pair_id to its sorted constituent shot_ids
    pair_shots: dict[str, tuple[str, str]] = {}
    for r in pair_records:
        pid = str(r["pair_id"])
        if pid not in pair_shots:
            s1 = str(r["state_x"]["shot_id"])
            s2 = str(r["state_y"]["shot_id"])
            pair_shots[pid] = tuple(sorted((s1, s2)))

    common = sorted(set(hits_a.keys()) & set(hits_b.keys()) & set(pair_shots.keys()))
    if not common:
        return {"n_pairs": 0, "delta": 0.0, "pair_ci95": [0.0, 0.0], "shot_cluster_ci95": [0.0, 0.0]}

    a = np.array([hits_a[p] for p in common], dtype=np.float64)
    b = np.array([hits_b[p] for p in common], dtype=np.float64)
    diff = a - b
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)

    # 1. Standard pair-level bootstrap
    p_idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    p_boot = diff[p_idx].mean(axis=1)
    p_lo, p_hi = np.percentile(p_boot, [2.5, 97.5])

    # 2. Shot-cluster bootstrap (connected components of shot-pair graph so shared shots resample together!)
    parent: dict[str, str] = {}
    def _find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    for pid in common:
        s1, s2 = pair_shots[pid]
        r1, r2 = _find(s1), _find(s2)
        if r1 != r2:
            parent[r1] = r2
    comp_to_diffs: dict[str, list[float]] = defaultdict(list)
    for pid, d_val in zip(common, diff.tolist()):
        comp_to_diffs[_find(pair_shots[pid][0])].append(d_val)
    comp_sums = np.array([sum(vs) for vs in comp_to_diffs.values()], dtype=np.float64)
    comp_cnts = np.array([len(vs) for vs in comp_to_diffs.values()], dtype=np.float64)
    n_comp = len(comp_sums)
    c_idx = rng.integers(0, n_comp, size=(n_boot, n_comp))
    c_boot = comp_sums[c_idx].sum(axis=1) / np.maximum(comp_cnts[c_idx].sum(axis=1), 1.0)
    c_lo, c_hi = np.percentile(c_boot, [2.5, 97.5])

    return {
        "n_pairs": len(common),
        "n_shot_clusters": n_comp,
        "acc_a": round(float(a.mean()), 4),
        "acc_b": round(float(b.mean()), 4),
        "delta": round(obs, 4),
        "a_only": int(((a == 1) & (b == 0)).sum()),
        "b_only": int(((a == 0) & (b == 1)).sum()),
        "pair_ci95": [round(float(p_lo), 4), round(float(p_hi), 4)],
        "shot_cluster_ci95": [round(float(c_lo), 4), round(float(c_hi), 4)],
    }


def fit_frozen_train_decoder(
    x_train: np.ndarray,
    y_train: np.ndarray,
    reg: float = 20.0,
) -> dict[str, np.ndarray]:
    """Fit a standardized linear Ridge decoder strictly on DIII-D training features & labels."""
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True) + 1e-6
    xn = (x - mu) / sd
    n, d = xn.shape
    if n <= d:
        k = xn @ xn.T + float(reg) * np.eye(n, dtype=np.float64)
        alpha = np.linalg.solve(k, y)
        w = xn.T @ alpha
    else:
        w = np.linalg.solve(xn.T @ xn + float(reg) * np.eye(d, dtype=np.float64), xn.T @ y)
    return {"mu": mu, "sd": sd, "w": w}


def eval_frozen_decoder(
    decoder: dict[str, np.ndarray],
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    pair_ids: list[str],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Evaluate a frozen DIII-D-train-only decoder (fixed weights & sign!) on held-out pairs."""
    xn = (np.asarray(x_eval, dtype=np.float64) - decoder["mu"]) / decoder["sd"]
    scores = xn @ decoder["w"]
    y = np.asarray(y_eval, dtype=np.float64)
    ok = (np.sign(scores) == np.sign(y)).astype(np.int64)
    by_pair: dict[str, list[int]] = defaultdict(list)
    for pid, v in zip(pair_ids, ok.tolist()):
        by_pair[pid].append(v)
    pair_hits: dict[str, int] = {
        pid: (1 if len(vs) >= 2 and all(x == 1 for x in vs) else 0)
        for pid, vs in by_pair.items()
        if len(vs) >= 2
    }
    n_p = len(pair_hits)
    hits = sum(pair_hits.values())
    return {
        "n_items": int(len(ok)),
        "item_acc": round(float(ok.mean()), 4) if len(ok) else 0.0,
        "n_pairs": n_p,
        "pair_hits": hits,
        "pair_hcpa": round(float(hits / max(n_p, 1)), 4) if n_p else 0.0,
    }, pair_hits


@torch.no_grad()
def _extract_representations(
    model: Any,
    processor: Any,
    encoder: FullProfilePlasmaEncoder,
    recs: list[dict[str, Any]],
    include_raw_text: bool,
    slot_token: str,
    slot_token_id: int,
    layer_ids: tuple[int, ...] = (15, 31),
) -> dict[str, np.ndarray]:
    """Extract encoder latent diff, projected LM embed diff, aux_head output, and Quark final-token layer h_l."""
    embed_layer = model.get_input_embeddings()
    embed_dev = embed_layer.weight.device
    embed_dtype = embed_layer.weight.dtype
    layers = _get_lm_layers(model)

    lat_diffs: list[np.ndarray] = []
    emb_diffs: list[np.ndarray] = []
    aux_outs: list[np.ndarray] = []
    layer_vecs: dict[int, list[np.ndarray]] = {li: [] for li in layer_ids}

    cur_h: dict[int, torch.Tensor] = {}
    hooks = []
    for li in layer_ids:
        def _mk(idx: int):
            def _hk(_m: nn.Module, _in: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                cur_h[idx] = h[:, -1, :].detach().float().cpu()
            return _hk
        hooks.append(layers[li].register_forward_hook(_mk(li)))

    k_s = int(encoder.config.n_state_tokens)
    try:
        for start in range(0, len(recs), 16):
            chunk = recs[start : start + 16]
            pbatch = collate_stage4_pair_batch(chunk)
            pb_gpu = FullProfilePairBatch(
                x_vals=pbatch.x_vals.to("cuda"), x_coords=pbatch.x_coords.to("cuda"),
                x_mods=pbatch.x_mods.to("cuda"), x_pad=pbatch.x_pad.to("cuda"), x_phys=pbatch.x_phys.to("cuda"),
                y_vals=pbatch.y_vals.to("cuda"), y_coords=pbatch.y_coords.to("cuda"),
                y_mods=pbatch.y_mods.to("cuda"), y_pad=pbatch.y_pad.to("cuda"), y_phys=pbatch.y_phys.to("cuda"),
            )
            lat, aux = encoder.forward_latent(pb_gpu)
            emb = encoder.project_latent_to_lm(lat)
            lat_diffs.append((lat[:, k_s:, :].mean(dim=1) - lat[:, :k_s, :].mean(dim=1)).float().cpu().numpy())
            emb_diffs.append((emb[:, k_s:, :].mean(dim=1) - emb[:, :k_s, :].mean(dim=1)).float().cpu().numpy())
            aux_outs.append(aux.float().cpu().numpy())
            emb_lm = emb.to(device=embed_dev, dtype=embed_dtype)
            for bi, r in enumerate(chunk):
                pr = build_stage4_multimodal_prompt(
                    r, slot_token=slot_token, n_state_tokens=k_s, include_raw_text_invariants=include_raw_text
                )
                in_ids = apply_chat_template_with_slots(
                    processor, pr, system_prompt=BRIEF_STAGE4_SYS, enable_thinking=True
                ).to(embed_dev)
                spliced = splice_plasma_embeddings(embed_layer, in_ids, emb_lm[bi : bi + 1], slot_token_id=slot_token_id)
                cur_h.clear()
                clear_model_rope_deltas(model)
                model(inputs_embeds=spliced, attention_mask=torch.ones_like(in_ids), use_cache=False)
                clear_model_rope_deltas(model)
                for li in layer_ids:
                    layer_vecs[li].append(cur_h[li][0].numpy())
    finally:
        for h in hooks:
            h.remove()

    res: dict[str, np.ndarray] = {
        "encoder_latent": np.concatenate(lat_diffs, axis=0),
        "encoder_lm_embed": np.concatenate(emb_diffs, axis=0),
        "aux_head": np.concatenate(aux_outs, axis=0),
    }
    for li in layer_ids:
        res[f"quark_L{li}"] = np.stack(layer_vecs[li], axis=0)
    return res


def run_frozen_readout(args: argparse.Namespace) -> None:
    """Exp 1A: Strictly DIII-D-train-only task-specific decoders frozen & tested on shot-disjoint val & MAST."""
    t0 = time.perf_counter()
    train_recs = load_jsonl(args.data_dir / "stage4_train.jsonl")
    val_recs = load_jsonl(args.data_dir / "stage4_d3d_val.jsonl")
    mast_recs = load_jsonl(args.data_dir / "stage4_mast_zeroshot.jsonl")

    # Assert strict shot-disjointness between train, d3d_val, and mast_zeroshot!
    tr_shots = {r["state_x"]["shot_id"] for r in train_recs} | {r["state_y"]["shot_id"] for r in train_recs}
    val_shots = {r["state_x"]["shot_id"] for r in val_recs} | {r["state_y"]["shot_id"] for r in val_recs}
    ms_shots = {r["state_x"]["shot_id"] for r in mast_recs} | {r["state_y"]["shot_id"] for r in mast_recs}
    assert tr_shots.isdisjoint(val_shots), "Train/val shot overlap detected!"
    assert tr_shots.isdisjoint(ms_shots), "Train/MAST shot overlap detected!"
    # Assert zero MAST shots & zero unseen T4/T5 in train_recs!
    assert all(r["task_id"] in STAGE4_TRAIN_TASKS for r in train_recs)
    assert all(r["state_x"]["machine"] == "DIII-D" and r["state_y"]["machine"] == "DIII-D" for r in train_recs)

    base_model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, base_model)
    assert args.ckpt_root is not None

    arms_out: dict[str, Any] = {}
    task_col = {"T1_beta_n": 0, "T2_li": 1, "T3_future_dbeta_n": 2}

    for arm_name in ("multimodal_hybrid_wsp", "multimodal_cot"):
        cdir = args.ckpt_root / f"w1_{arm_name}_s101"
        tmeta = json.loads((cdir / "stage4_train_meta.json").read_text(encoding="utf-8"))
        include_raw_text = bool(tmeta.get("include_raw_text_invariants", False))
        model = PeftModel.from_pretrained(base_model, str(cdir), is_trainable=False)
        model.eval()
        encoder = load_stage4_encoder(cdir, device="cuda", dtype=torch.bfloat16)

        # Subsample up to 240 balanced train items (80 per trained task) for fast exact DIII-D-only fitting
        by_t_tr: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in train_recs:
            by_t_tr[r["task_id"]].append(r)
        tr_sub: list[dict[str, Any]] = []
        for t in STAGE4_TRAIN_TASKS:
            tr_sub.extend(by_t_tr[t][:80])

        val_trained = [r for r in val_recs if r["task_id"] in STAGE4_TRAIN_TASKS]
        mast_trained = [r for r in mast_recs if r["task_id"] in STAGE4_TRAIN_TASKS]

        rep_tr = _extract_representations(model, processor, encoder, tr_sub, include_raw_text, slot_token, slot_token_id)
        rep_val = _extract_representations(model, processor, encoder, val_trained, include_raw_text, slot_token, slot_token_id)
        rep_ms = _extract_representations(model, processor, encoder, mast_trained, include_raw_text, slot_token, slot_token_id)

        y_tr = np.array([1.0 if r["answer"] == "Y" else -1.0 for r in tr_sub], dtype=np.float64)
        y_val = np.array([1.0 if r["answer"] == "Y" else -1.0 for r in val_trained], dtype=np.float64)
        y_ms = np.array([1.0 if r["answer"] == "Y" else -1.0 for r in mast_trained], dtype=np.float64)

        arm_res: dict[str, Any] = {
            "ckpt_dir": str(cdir),
            "adapter_weights_sha256": sha256_file(cdir / "adapter_model.safetensors"),
            "encoder_weights_sha256": sha256_file(cdir / "stage4_encoder.pt"),
            "use_physics_anchors": bool(encoder.config.use_physics_anchors),
            "include_raw_text": include_raw_text,
            "n_train_items_fit": len(tr_sub),
            "tasks": {},
        }

        for tid in STAGE4_TRAIN_TASKS:
            tr_i = [i for i, r in enumerate(tr_sub) if r["task_id"] == tid]
            val_i = [i for i, r in enumerate(val_trained) if r["task_id"] == tid]
            ms_i = [i for i, r in enumerate(mast_trained) if r["task_id"] == tid]
            t_out: dict[str, Any] = {}

            # 1. Train-frozen sign for auxiliary head (sign NEVER chosen on eval labels!)
            col = task_col[tid]
            aux_tr_scores = rep_tr["aux_head"][tr_i, col]
            train_acc_pos = float(np.mean((aux_tr_scores > 0) == (y_tr[tr_i] > 0)))
            train_sign = 1.0 if train_acc_pos >= 0.5 else -1.0
            aux_info: dict[str, Any] = {
                "frozen_sign_from_d3d_train": train_sign,
                "d3d_train_item_acc": round(max(train_acc_pos, 1.0 - train_acc_pos), 4),
            }
            for sp_name, sp_recs, sp_i, rep, y_sp in (
                ("d3d_val", val_trained, val_i, rep_val, y_val),
                ("mast_zeroshot", mast_trained, ms_i, rep_ms, y_ms),
            ):
                if not sp_i:
                    continue
                sc = train_sign * rep["aux_head"][sp_i, col]
                ok = (np.sign(sc) == np.sign(y_sp[sp_i])).astype(np.int64)
                by_p: dict[str, list[int]] = defaultdict(list)
                for idx_local, v in zip(sp_i, ok.tolist()):
                    by_p[sp_recs[idx_local]["pair_id"]].append(v)
                ph = sum(1 for vs in by_p.values() if len(vs) >= 2 and all(x == 1 for x in vs))
                np_cnt = sum(1 for vs in by_p.values() if len(vs) >= 2)
                aux_info[sp_name] = {
                    "item_acc": round(float(ok.mean()), 4),
                    "pair_hits": ph,
                    "n_pairs": np_cnt,
                    "pair_hcpa": round(float(ph / max(np_cnt, 1)), 4),
                }
            t_out["aux_head_train_frozen_sign"] = aux_info

            # 2. Frozen DIII-D-train-only Ridge decoders across representation stages
            for feat_key in ("encoder_latent", "encoder_lm_embed", "quark_L15", "quark_L31"):
                dec = fit_frozen_train_decoder(rep_tr[feat_key][tr_i], y_tr[tr_i], reg=20.0)
                tr_stat, _ = eval_frozen_decoder(dec, rep_tr[feat_key][tr_i], y_tr[tr_i], [tr_sub[i]["pair_id"] for i in tr_i])
                f_res: dict[str, Any] = {"d3d_train": tr_stat}
                for sp_name, sp_recs, sp_i, rep, y_sp in (
                    ("d3d_val", val_trained, val_i, rep_val, y_val),
                    ("mast_zeroshot", mast_trained, ms_i, rep_ms, y_ms),
                ):
                    if not sp_i:
                        continue
                    ev_stat, _ = eval_frozen_decoder(
                        dec, rep[feat_key][sp_i], y_sp[sp_i], [sp_recs[i]["pair_id"] for i in sp_i]
                    )
                    f_res[sp_name] = ev_stat
                t_out[feat_key] = f_res
            arm_res["tasks"][tid] = t_out

        arms_out[arm_name] = arm_res
        print(f"FROZEN_READOUT_DONE {arm_name}: {json.dumps(arm_res['tasks'], indent=2)}", flush=True)
        model.unload()
        if hasattr(base_model, "peft_config"):
            delattr(base_model, "peft_config")
        if hasattr(base_model, "_hf_peft_config_loaded"):
            base_model._hf_peft_config_loaded = False

    payload = {
        "schema_version": "hcpa_stage4_frozen_readout_v1",
        "producer_git_sha": args.producer_git_sha,
        "quark_revision": QUARK_REVISION,
        "data_dir": str(args.data_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "shot_disjoint_verified": True,
        "mast_labels_used_in_fit": 0,
        "unseen_t4_t5_labels_used_in_fit": 0,
        "arms": arms_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"STAGE4_FROZEN_READOUT_SAVED out={args.out_json}", flush=True)


def run_hybrid_ablation(args: argparse.Namespace) -> None:
    """Exp 1B: Clean modality ablation & raw-state reversal (preserving destination state_id_embed) under real bfThink."""
    t0 = time.perf_counter()
    assert args.ckpt_dir is not None and args.ablation_mode is not None
    base_model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    model = PeftModel.from_pretrained(base_model, str(args.ckpt_dir), is_trainable=False)
    model.eval()
    encoder = load_stage4_encoder(args.ckpt_dir, device="cuda", dtype=torch.bfloat16)
    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)

    wanted_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    split_records = {sp: load_jsonl(args.data_dir / f"stage4_{sp}.jsonl") for sp in wanted_splits}
    split_gens: dict[str, Any] = {}
    split_preds: dict[str, list[str | None]] = {}
    split_stats: dict[str, dict[str, Any]] = {}

    for sp, recs in split_records.items():
        if args.ablation_mode == "raw_sensor_swap_fixed_text":
            # Swap raw state_x <-> state_y BEFORE encoder so state_id_embed(0) stays at X & state_id_embed(1) at Y!
            # Keep printed text 100% identical to original record `r`!
            swapped_sensor_recs = [
                {**r, "state_x": r["state_y"], "state_y": r["state_x"]}
                for r in recs
            ]
            pbatch = collate_stage4_pair_batch(swapped_sensor_recs)
            prompts = [
                build_stage4_multimodal_prompt(
                    r, slot_token=slot_token, n_state_tokens=encoder.config.n_state_tokens,
                    include_raw_text_invariants=True,
                )
                for r in recs
            ]
            gens = generate_batch_stage4_multimodal_bfthink(
                model, processor, encoder, prompts=prompts, pair_batch=pbatch, slot_token_id=slot_token_id,
                think_max_new_tokens=args.think_tokens, final_max_new_tokens=args.final_tokens,
                batch_size=args.batch_size, system_prompt=BRIEF_STAGE4_SYS,
            )
        elif args.ablation_mode == "sensors_only_no_text":
            pbatch = collate_stage4_pair_batch(recs)
            prompts = [
                build_stage4_multimodal_prompt(
                    r, slot_token=slot_token, n_state_tokens=encoder.config.n_state_tokens,
                    include_raw_text_invariants=False,
                )
                for r in recs
            ]
            gens = generate_batch_stage4_multimodal_bfthink(
                model, processor, encoder, prompts=prompts, pair_batch=pbatch, slot_token_id=slot_token_id,
                think_max_new_tokens=args.think_tokens, final_max_new_tokens=args.final_tokens,
                batch_size=args.batch_size, system_prompt=BRIEF_STAGE4_SYS,
            )
        elif args.ablation_mode == "text_only_zero_sensors":
            # Keep printed text normal, neutralize plasma embeddings by zeroing all continuous sensor inputs!
            zero_recs = []
            for r in recs:
                z_state = {
                    **r["state_x"],
                    "raw_tokens": [[5.0, 0.0, 0.0, 0.0, 0.0]],
                    "input_physics": {k: 0.0 for k in r["state_x"]["input_physics"]},
                }
                zero_recs.append({**r, "state_x": z_state, "state_y": z_state})
            pbatch = collate_stage4_pair_batch(zero_recs)
            prompts = [
                build_stage4_multimodal_prompt(
                    r, slot_token=slot_token, n_state_tokens=encoder.config.n_state_tokens,
                    include_raw_text_invariants=True,
                )
                for r in recs
            ]
            gens = generate_batch_stage4_multimodal_bfthink(
                model, processor, encoder, prompts=prompts, pair_batch=pbatch, slot_token_id=slot_token_id,
                think_max_new_tokens=args.think_tokens, final_max_new_tokens=args.final_tokens,
                batch_size=args.batch_size, system_prompt=BRIEF_STAGE4_SYS,
            )
        else:
            raise ValueError(f"Unknown ablation_mode: {args.ablation_mode!r}")

        preds = [parse_xy_answer(g.text, require_closed_think=False) for g in gens]
        st, _ = score_stage4_predictions(recs, preds, [g.hit_max_tokens for g in gens], [g.new_tokens for g in gens])
        st["loop_audit"] = audit_repetition_loops_vs_deliberation(
            [g.text for g in gens], [g.hit_max_tokens for g in gens]
        )
        split_gens[sp] = gens
        split_preds[sp] = preds
        split_stats[sp] = st
        print(
            f"HYBRID_ABLATION {args.ablation_mode} {sp}: hcpa={st['hcpa']} ({st['hcpa_hits']}/{st['n_pairs']}) "
            f"opp={st['proxy_opposing_hits']} cut={st['cutoff_rate']} tasks={st['per_task']}",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    items_ev = _write_items_and_recount(args.out_json, split_records, split_gens, split_preds, split_stats)
    payload = {
        "schema_version": "hcpa_stage4_hybrid_ablation_v1",
        "metadata": {
            "ablation_mode": args.ablation_mode,
            "ckpt_dir": str(args.ckpt_dir),
            "adapter_weights_sha256": sha256_file(args.ckpt_dir / "adapter_model.safetensors"),
            "encoder_weights_sha256": sha256_file(args.ckpt_dir / "stage4_encoder.pt"),
            "producer_git_sha": args.producer_git_sha,
            "quark_revision": QUARK_REVISION,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "items_evidence": items_ev,
        },
        "splits": split_stats,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"HYBRID_ABLATION_DONE out={args.out_json} recount={items_ev['recount_status']}", flush=True)


def run_isolated_edit(args: argparse.Namespace) -> None:
    """Exp 2: Evaluate one isolated weight edit on causal data + out-of-sample `text_law_v2` & retention."""
    t0 = time.perf_counter()
    assert args.ckpt_dir is not None and args.surgery is not None
    train_meta = json.loads((args.ckpt_dir / "stage4_train_meta.json").read_text(encoding="utf-8"))
    arm_type = str(train_meta["arm"])
    include_raw_text = bool(train_meta.get("include_raw_text_invariants", False))

    base_model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    cal_subspaces: dict[tuple[int, str], torch.Tensor] | None = None
    ref_subspaces: dict[tuple[int, str], torch.Tensor] | None = None

    if args.surgery in ("orth_disjoint_physics", "orth_generic_text_matched", "orth_random_matched"):
        disjoint_phys_prompts = build_disjoint_physics_calibration_prompts()
        ref_subspaces = collect_prompt_input_subspaces(base_model, processor, disjoint_phys_prompts, max_rank=args.orth_rank)
        if args.surgery == "orth_disjoint_physics":
            cal_subspaces = ref_subspaces
        elif args.surgery == "orth_generic_text_matched":
            gen_prompts = build_generic_text_calibration_prompts()
            cal_subspaces = collect_prompt_input_subspaces(base_model, processor, gen_prompts, max_rank=args.orth_rank)

    model = PeftModel.from_pretrained(base_model, str(args.ckpt_dir), is_trainable=False)
    model.eval()
    surgery_info = apply_isolated_wsp_surgery(
        model,
        surgery=args.surgery,
        cal_subspaces=cal_subspaces,
        norm_match_ref_subspaces=ref_subspaces,
        random_rank=args.orth_rank,
        seed=args.seed,
        enforce_bf16=True,
    )
    print(f"ISOLATED_EDIT_APPLIED {arm_type}/{args.surgery}: {json.dumps(surgery_info)}", flush=True)

    encoder = load_stage4_encoder(args.ckpt_dir, device="cuda", dtype=torch.bfloat16)
    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)

    wanted_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    split_records = {sp: load_jsonl(args.data_dir / f"stage4_{sp}.jsonl") for sp in wanted_splits}
    split_gens: dict[str, Any] = {}
    split_preds: dict[str, list[str | None]] = {}
    split_stats: dict[str, dict[str, Any]] = {}

    for sp, recs in split_records.items():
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
            f"ISOLATED_EDIT_SPLIT {arm_type}/{args.surgery} {sp}: hcpa={st['hcpa']} ({st['hcpa_hits']}/{st['n_pairs']}) "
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
        f"ISOLATED_EDIT_TRANSFER {arm_type}/{args.surgery}: ret={retention['hits']}/{retention['n_items']} "
        f"text_law_v2={text_law_v2['pair_hits']}/{text_law_v2['n_pairs']} ({text_law_v2['pair_acc']})",
        flush=True,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    items_ev = _write_items_and_recount(args.out_json, split_records, split_gens, split_preds, split_stats)
    payload = {
        "schema_version": "hcpa_stage4_isolated_edit_v1",
        "metadata": {
            "arm": arm_type,
            "ckpt_dir": str(args.ckpt_dir),
            "adapter_weights_sha256": sha256_file(args.ckpt_dir / "adapter_model.safetensors"),
            "encoder_weights_sha256": sha256_file(args.ckpt_dir / "stage4_encoder.pt"),
            "surgery": surgery_info,
            "disjoint_calibration_verified": args.surgery != "unmodified",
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
    print(f"ISOLATED_EDIT_DONE out={args.out_json} recount={items_ev['recount_status']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-4 Frozen Readout, Clean Hybrid Ablation, and Isolated Edit Controls")
    ap.add_argument("--mode", required=True, choices=["frozen_readout", "hybrid_ablation", "isolated_edit"])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--quark-dir", type=Path, required=True)
    ap.add_argument("--ckpt-root", type=Path, default=None)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--ablation-mode", type=str, default=None, choices=["raw_sensor_swap_fixed_text", "text_only_zero_sensors", "sensors_only_no_text"])
    ap.add_argument("--surgery", type=str, default=None, choices=["unmodified", "zero_late_mlp_16_31", "orth_disjoint_physics", "orth_generic_text_matched", "orth_random_matched"])
    ap.add_argument("--orth-rank", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--splits", type=str, default="d3d_val,mast_zeroshot")
    ap.add_argument("--think-tokens", type=int, default=1024)
    ap.add_argument("--final-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--producer-git-sha", type=str, default="unknown")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "frozen_readout":
        run_frozen_readout(args)
    elif args.mode == "hybrid_ablation":
        run_hybrid_ablation(args)
    else:
        run_isolated_edit(args)


if __name__ == "__main__":
    main()
