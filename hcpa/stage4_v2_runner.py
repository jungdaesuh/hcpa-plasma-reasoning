"""Stage-4 v2 Quark GPU runner: matched baselines, Path-B zero-FT bridges, and Path-A-Fixed native slots.

Owns all GPU training and evaluation for Stage-4 v2 (zero active WSP weight edits, zero TowerBridge,
zero OmniLearned, matched `enable_thinking=True` SFT/eval, exact `.items.jsonl` recounts, runtime
adapter/encoder SHA-256 provenance, and causal swap/shuffle/Spearman grounding checks).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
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
from PIL import Image
from scipy.stats import spearmanr

from hcpa.plasma_encoder import _rms_norm, resolve_slot_token, splice_plasma_embeddings
from hcpa.quark_runtime import (
    BUDGET_FORCE_CLOSE_SUFFIX,
    QUARK_REVISION,
    GenerationResult,
    apply_vision_linear_patch,
    clear_model_rope_deltas,
    generate_batch,
    generate_batch_budget_forced_think,
    get_stop_token_ids,
    is_unclosed_think as _rt_is_unclosed_think,
    load_quark,
    needs_think_finalization,
    normalize_thinking_decoded_text,
    resolve_quark_dir,
    seed_all_rngs,
    select_finalization_suffix,
    sha256_file,
    trim_generated_ids,
)
from hcpa.stage2_eval import (
    CONCISE_SYSTEM_PROMPT,
    load_jsonl,
    score_general_retention_suite,
    score_text_law_suite,
)
from hcpa.stage3b_data import MODALITY_IDS, encode_sensor_scalar
from hcpa.stage4_data import PAST_MODALITY_IDS
from hcpa.stage4_encoder import apply_chat_template_with_slots
from hcpa.stage4_eval import BRIEF_STAGE4_SYS, _generate_multimodal_images_bfthink
from hcpa.stage4_readout_and_controls import FORBIDDEN_OVERLAP_TERMS
from hcpa import stage4_v2_data, wordings
from hcpa.stage4_v2_data import (
    AXIS_REALEXP_TASKS,
    V2_OBSERVABLE_CHANNELS,
    V2_PHYS_INVARIANT_KEYS,
    ObservableBridgeModel,
    build_pair_preserving_shuffled_records,
    compute_true_observables,
    score_v2_predictions,
)
from hcpa.stage4_wsp import audit_repetition_loops_vs_deliberation
from hcpa.stage6_maxwell_physics import (
    MAXWELL_2D_FEATURE_DIM,
    MAXWELL_2D_V2_FEATURE_DIM,
    MAXWELL_2D_V3_FEATURE_DIM,
    compute_v3_physics_anchors,
    extract_combined_phys_vector,
    maxwell_feature_dim,
)
from hcpa.train_lora import discover_joint_lora_targets, parse_layer_spec
from hcpa.wordings import (
    build_general_retention_suite,
    build_text_law_knowledge_suite_v2,
    parse_xy_answer,
)

# Classical non-plasma comparative physics replay (0% overlap with text_law_v2; exact 50/50 X vs Y balance).
COMPARATIVE_PHYSICS_REPLAY: tuple[tuple[str, str, str], ...] = (
    (
        "Circuit X has voltage 16 V across resistance 4 ohms; Circuit Y has voltage 18 V across resistance 9 ohms. Which circuit dissipates higher electrical power? End with ANSWER: X or ANSWER: Y.",
        "Power P = V^2 / R. For X: P_X = 256 / 4 = 64 W. For Y: P_Y = 324 / 9 = 36 W. Thus X > Y.",
        "Circuit X dissipates higher power (64 W vs 36 W).\nANSWER: X",
    ),
    (
        "Gas cylinder X holds 3 moles at 350 K in 0.12 m^3; cylinder Y holds 2 moles at 300 K in 0.05 m^3. Which has higher ideal-gas pressure? End with ANSWER: X or ANSWER: Y.",
        "By P = n R T / V: P_X ~ 3*350/0.12 = 8750; P_Y ~ 2*300/0.05 = 12000. So Y > X.",
        "Cylinder Y has higher pressure.\nANSWER: Y",
    ),
    (
        "Blackbody surface X has area 1.0 m^2 at 600 K; surface Y has area 4.0 m^2 at 400 K. Which radiates more total Stefan-Boltzmann power? End with ANSWER: X or ANSWER: Y.",
        "Total power P ~ A * T^4. P_X ~ 1 * 600^4 = 1.296e11; P_Y ~ 4 * 400^4 = 1.024e11. Thus X > Y.",
        "Surface X radiates more total power.\nANSWER: X",
    ),
    (
        "Radiator X is at 600 K with emissivity 0.9; radiator Y is at 900 K with emissivity 0.5 (equal area). Which emits higher radiative flux? End with ANSWER: X or ANSWER: Y.",
        "Flux F ~ eps * T^4. F_Y/F_X = (0.5/0.9) * (900/600)^4 = 0.556 * 5.0625 = 2.81 > 1. So Y > X.",
        "Radiator Y emits higher flux.\nANSWER: Y",
    ),
    (
        "Pipe X carries density 1000 kg/m^3 at 4 m/s; pipe Y carries density 1.25 kg/m^3 at 40 m/s. Which stream has larger dynamic pressure 0.5*rho*v^2? End with ANSWER: X or ANSWER: Y.",
        "q_X = 0.5 * 1000 * 16 = 8000 Pa; q_Y = 0.5 * 1.25 * 1600 = 1000 Pa. Thus X > Y.",
        "Pipe X has larger dynamic pressure.\nANSWER: X",
    ),
    (
        "Wind tunnel X has density 1.2 kg/m^3 at 25 m/s; tunnel Y has density 0.6 kg/m^3 at 40 m/s. Which has higher Bernoulli dynamic pressure? End with ANSWER: X or ANSWER: Y.",
        "q_X = 0.5 * 1.2 * 625 = 375 Pa; q_Y = 0.5 * 0.6 * 1600 = 480 Pa. Thus Y > X.",
        "Tunnel Y has higher dynamic pressure.\nANSWER: Y",
    ),
    (
        "Point charges X: +2 uC and +2 uC at 0.1 m; pair Y: +4 uC and +4 uC at 0.3 m. Which pair feels stronger Coulomb force? End with ANSWER: X or ANSWER: Y.",
        "F ~ q1*q2 / r^2. F_X ~ 4 / 0.01 = 400; F_Y ~ 16 / 0.09 = 177.8. So X > Y.",
        "Pair X feels stronger Coulomb force.\nANSWER: X",
    ),
    (
        "Car X rounds a 100 m radius curve at 25 m/s; car Y rounds a 50 m curve at 20 m/s. Which has larger centripetal acceleration? End with ANSWER: X or ANSWER: Y.",
        "a_c = v^2 / r. a_X = 625 / 100 = 6.25 m/s^2; a_Y = 400 / 50 = 8 m/s^2. So Y > X.",
        "Car Y has larger centripetal acceleration.\nANSWER: Y",
    ),
    (
        "Spring X has k=200 N/m compressed 0.10 m; spring Y has k=800 N/m compressed 0.04 m. Which stores more Hookean elastic energy? End with ANSWER: X or ANSWER: Y.",
        "U = 0.5 * k * x^2. U_X = 0.5 * 200 * 0.01 = 1.0 J; U_Y = 0.5 * 800 * 0.0016 = 0.64 J. So X > Y.",
        "Spring X stores more elastic energy.\nANSWER: X",
    ),
    (
        "RC filter X has R=10 kOhm, C=2 uF; filter Y has R=2 kOhm, C=15 uF. Which has the longer RC decay time constant? End with ANSWER: X or ANSWER: Y.",
        "tau = R * C. tau_X = 10e3 * 2e-6 = 20 ms; tau_Y = 2e3 * 15e-6 = 30 ms. Thus Y > X.",
        "Filter Y has the longer RC time constant.\nANSWER: Y",
    ),
    (
        "Heat engine X operates between 900 K and 300 K; engine Y operates between 700 K and 250 K. Which has higher Carnot efficiency? End with ANSWER: X or ANSWER: Y.",
        "eta = 1 - T_c/T_h. eta_X = 1 - 300/900 = 0.667; eta_Y = 1 - 250/700 = 0.643. So X > Y.",
        "Engine X has higher Carnot efficiency.\nANSWER: X",
    ),
    (
        "Tube X has radius 1 mm and length 0.2 m; tube Y has radius 2 mm and length 1 m under equal pressure drop. Which carries larger Poiseuille laminar flow? End with ANSWER: X or ANSWER: Y.",
        "Q ~ r^4 / L. Q_X ~ 1 / 0.2 = 5; Q_Y ~ 16 / 1 = 16. Thus Y > X.",
        "Tube Y carries larger laminar flow.\nANSWER: Y",
    ),
    (
        "Stone X (2 kg) moves at 10 m/s; stone Y (6 kg) moves at 5 m/s. Which carries larger kinetic energy? End with ANSWER: X or ANSWER: Y.",
        "K = 0.5 * m * v^2. K_X = 0.5 * 2 * 100 = 100 J; K_Y = 0.5 * 6 * 25 = 75 J. So X > Y.",
        "Stone X carries larger kinetic energy.\nANSWER: X",
    ),
    (
        "Copper rod X has cross-section 4 cm^2 and length 1.5 m; copper rod Y has cross-section 2 cm^2 and length 0.5 m under equal temperature difference. Which conducts more steady heat? End with ANSWER: X or ANSWER: Y.",
        "By Fourier's law, heat rate H ~ k * A / L. For equal k: H_X ~ 4 / 1.5 = 2.67; H_Y ~ 2 / 0.5 = 4.0. Thus Y > X.",
        "Rod Y conducts more steady heat.\nANSWER: Y",
    ),
    (
        "Compute 17 * 24 - 18.",
        "17 * 24 = 408; 408 - 18 = 390.",
        "390",
    ),
    (
        "Two resistors of 6 ohms and 3 ohms are connected in parallel. What is their equivalent resistance?",
        "1/R_eq = 1/6 + 1/3 = 3/6 = 1/2, so R_eq = 2 ohms.",
        "2 ohms",
    ),
    (
        "What is the derivative of f(x) = 3x^4 - 2x^2 + 7 with respect to x?",
        "Applying the power rule term by term gives 12x^3 - 4x.",
        "12x^3 - 4x",
    ),
    (
        "Solve for x: 5x - 11 = 24.",
        "Add 11 to both sides: 5x = 35, divide by 5: x = 7.",
        "7",
    ),
)


def assert_replay_disjoint_from_text_law() -> None:
    joined = "\n".join(q + " " + th + " " + a for q, th, a in COMPARATIVE_PHYSICS_REPLAY).lower()
    for bad in FORBIDDEN_OVERLAP_TERMS:
        if bad in joined:
            raise AssertionError(f"Replay bank contains forbidden text_law term {bad!r}")


CONCISE_NO_LATEX_SYS = (
    "You are an expert tokamak plasma physicist. Reason carefully from MHD equilibrium, transport, "
    "and scaling physics inside thinking, then write 1-2 short plain sentences (no LaTeX display equations) "
    "ending with one exact final line: ANSWER: X or ANSWER: Y."
)

# Clear, unambiguous channel symbols for v2 prompts (`<n_e*T_e>_prof` replaces ambiguous `p_e_prof`).
V2_CHANNEL_DISPLAY_SYMS: dict[str, str] = {
    "pe_mean": "<n_e*T_e>_prof",
}

# v3 clean channel symbols: additionally replaces ambiguous `ped` with `T_e_edge/T_e_core`
# (prevents L-mode flatness from being misread as H-mode pedestal pressure on `T1_beta_n`).
V3_CHANNEL_DISPLAY_SYMS: dict[str, str] = {
    "pe_mean": "<n_e*T_e>_prof",
    "edge_pedestal_ratio": "T_e_edge/T_e_core",
}


def _v2_sym(key: str, default_sym: str, v3_clean_names: bool = False) -> str:
    table = V3_CHANNEL_DISPLAY_SYMS if v3_clean_names else V2_CHANNEL_DISPLAY_SYMS
    return table.get(key, default_sym)


def _resolve_record_question(rec: dict[str, Any], question_field: str = "question") -> str:
    """Resolve prompt question text from `question_field`; fail loudly if a U_eq record lacks requested recall text."""
    if question_field == "question":
        return str(rec["question"])
    val = rec.get(question_field)
    if val is not None and str(val).strip():
        return str(val)
    if rec.get("axis") == "U_eq":
        raise KeyError(
            f"U_eq record {rec.get('pair_id', '?')}/{rec.get('member_id', '?')} is missing requested {question_field!r}"
        )
    return str(rec["question"])


def format_path_b_text_v2_prompt(
    rec: dict[str, Any],
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    v3_clean_names: bool = False,
    question_field: str = "question",
) -> str:
    """Concise dimensionless Y/X ratio bridge prompt (2 decimals, `<n_e*T_e>_prof`, zero trailing `x`)."""
    lines = ["Decoded zero-EFIT physical plasma ratios (State Y divided by State X) and causal rates:"]
    for key, sym, is_signed in V2_OBSERVABLE_CHANNELS:
        dsym = _v2_sym(key, sym, v3_clean_names=v3_clean_names)
        vx, vy = float(obs_x[key]), float(obs_y[key])
        if is_signed:
            lines.append(f"{dsym}: X={vx:+.2f}/s | Y={vy:+.2f}/s")
        else:
            rat = vy / max(vx, 1e-4)
            lines.append(f"{dsym}(Y)/{dsym}(X) = {rat:.2f}")
    q_txt = _resolve_record_question(rec, question_field)
    return (
        "\n".join(lines)
        + f"\n\n{q_txt}\n\n"
        + "Reason concisely from plasma physics equations (no LaTeX display blocks), then finish with one exact final line: ANSWER: X or ANSWER: Y."
    )


def build_path_b_manifold_v2_prompt_and_embeds(
    rec: dict[str, Any],
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    slot_token: str,
    digits: torch.Tensor,
    plus_e: torch.Tensor,
    minus_e: torch.Tensor,
    v3_clean_names: bool = False,
    question_field: str = "question",
) -> tuple[str, torch.Tensor]:
    """Wave-C ZERO-PRINTED-DIGIT manifold v2 prompt: `<n_e*T_e>_prof`, no trailing `x`, 42 continuous embeddings."""
    slot_lines: list[str] = []
    emb_chunks: list[torch.Tensor] = []
    for key, sym, is_signed in V2_OBSERVABLE_CHANNELS:
        dsym = _v2_sym(key, sym, v3_clean_names=v3_clean_names)
        vx, vy = float(obs_x[key]), float(obs_y[key])
        if not is_signed:
            rat = vy / max(vx, 1e-4)
            slot_lines.append(f"{dsym}(Y)/{dsym}(X) = {slot_token}.{slot_token}{slot_token}")
            emb_chunks.append(_encode_positive_ratio_to_3_embeds(rat, digits))
        else:
            slot_lines.append(
                f"{dsym}: X={slot_token}{slot_token}.{slot_token}/s | Y={slot_token}{slot_token}.{slot_token}/s"
            )
            emb_chunks.append(_encode_signed_rate_to_3_embeds(vx, digits, plus_e, minus_e))
            emb_chunks.append(_encode_signed_rate_to_3_embeds(vy, digits, plus_e, minus_e))
    q_txt = _resolve_record_question(rec, question_field)
    prompt = (
        "Two unlabeled fusion plasma states (State X and State Y) are encoded directly as continuous "
        "dimensionless ratio (State Y divided by State X) and causal-rate embeddings (zero printed numbers):\n\n"
        + "\n".join(slot_lines)
        + f"\n\n{q_txt}\n\n"
        + "Reason concisely from plasma physics equations (no LaTeX display blocks), then finish with one exact final line: ANSWER: X or ANSWER: Y."
    )
    return prompt, torch.cat(emb_chunks, dim=0)


def format_path_b_text_prompt(
    rec: dict[str, Any],
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    question_field: str = "question",
) -> str:
    """Format Path-B zero-EFIT bridged physical observables cleanly for 100%-frozen Quark (zero machine IDs)."""
    lines = ["Decoded zero-EFIT physical plasma observables (State X vs State Y; ratios Y/X):"]
    for key, sym, is_signed in V2_OBSERVABLE_CHANNELS:
        vx, vy = float(obs_x[key]), float(obs_y[key])
        if is_signed:
            lines.append(f"- {sym}: X={vx:+.3f}/s | Y={vy:+.3f}/s (diff Y-X={vy - vx:+.3f}/s)")
        else:
            rat = vy / max(vx, 1e-4)
            lines.append(f"- {sym}: X={vx:.3f} | Y={vy:.3f} (Y/X={rat:.3f}x)")
    fx = float(obs_x.get("pe_profile_factor", obs_x["pe_mean"] / max(obs_x["ne_mean"] * obs_x["te_p90"], 0.05)))
    fy = float(obs_y.get("pe_profile_factor", obs_y["pe_mean"] / max(obs_y["ne_mean"] * obs_y["te_p90"], 0.05)))
    lines.append(f"- profile_factor <n_e*T_e>/(<n_e>*T_e,p90): X={fx:.3f} | Y={fy:.3f} (Y/X={fy / max(fx, 1e-4):.3f}x)")
    q_txt = _resolve_record_question(rec, question_field)
    return (
        "\n".join(lines)
        + f"\n\n{q_txt}\n\n"
        + "Reason carefully from plasma physics equations and finish with one exact final line: ANSWER: X or ANSWER: Y."
    )


def _digit_embedding_table(embed_layer: nn.Module, tokenizer: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract Quark's exact token embeddings for digits `'0'..'9'`, `'+'`, and `'-'`."""
    w = embed_layer.weight.detach().float()
    d_ids: list[int] = []
    for d in "0123456789":
        toks = tokenizer.encode(d, add_special_tokens=False)
        if not toks:
            raise RuntimeError(f"Tokenizer failed to encode digit {d!r}")
        d_ids.append(int(toks[-1]))
    plus_id = int(tokenizer.encode("+", add_special_tokens=False)[-1])
    minus_id = int(tokenizer.encode("-", add_special_tokens=False)[-1])
    digits = w.index_select(0, torch.tensor(d_ids, dtype=torch.long, device=w.device))  # (10, D)
    return digits, w[plus_id], w[minus_id]


def _encode_positive_ratio_to_3_embeds(ratio: float, digits: torch.Tensor) -> torch.Tensor:
    """Map positive ratio in `[0.01, 9.99]` into 3 continuous digit-manifold vectors `(3, D)`."""
    r = float(np.clip(ratio, 0.01, 9.99))
    scaled = r * 100.0
    d0 = min(9, int(scaled // 100))
    rem = scaled - d0 * 100.0
    d1 = min(9, int(rem // 10))
    rem2 = rem - d1 * 10.0
    d2_lo = min(9, max(0, int(math.floor(rem2))))
    d2_hi = min(9, d2_lo + 1)
    frac = float(np.clip(rem2 - d2_lo, 0.0, 1.0))
    e0 = digits[d0]
    e1 = digits[d1]
    e2 = (1.0 - frac) * digits[d2_lo] + frac * digits[d2_hi]
    return torch.stack([e0, e1, e2], dim=0)


def _encode_signed_rate_to_3_embeds(val: float, digits: torch.Tensor, plus_e: torch.Tensor, minus_e: torch.Tensor) -> torch.Tensor:
    """Map signed rate in `[-9.9, +9.9]` into 3 continuous vectors `[sign, d0, d1]` `(3, D)`."""
    v = float(np.clip(val, -9.9, 9.9))
    s_e = plus_e if v >= 0.0 else minus_e
    av = abs(v) * 10.0
    d0 = min(9, int(av // 10))
    rem = av - d0 * 10.0
    d1_lo = min(9, max(0, int(math.floor(rem))))
    d1_hi = min(9, d1_lo + 1)
    frac = float(np.clip(rem - d1_lo, 0.0, 1.0))
    e1 = (1.0 - frac) * digits[d1_lo] + frac * digits[d1_hi]
    return torch.stack([s_e, digits[d0], e1], dim=0)


def _encode_signed_rate_to_4_embeds(
    val: float,
    digits: torch.Tensor,
    plus_e: torch.Tensor,
    minus_e: torch.Tensor,
) -> torch.Tensor:
    """Map signed rate in `[-99.9, +99.9]` into 4 continuous vectors `[sign, d_tens, d_ones, d_tenths]` `(4, D)`."""
    v = float(np.clip(val, -99.9, 99.9))
    s_e = plus_e if v >= 0.0 else minus_e
    av = abs(v) * 10.0
    d_tens = min(9, int(av // 100))
    rem_ones = av - d_tens * 100.0
    d_ones = min(9, int(rem_ones // 10))
    rem_tenths = rem_ones - d_ones * 10.0
    d_lo = min(9, max(0, int(math.floor(rem_tenths))))
    d_hi = min(9, d_lo + 1)
    frac = float(np.clip(rem_tenths - d_lo, 0.0, 1.0))
    e_tenths = (1.0 - frac) * digits[d_lo] + frac * digits[d_hi]
    return torch.stack([s_e, digits[d_tens], digits[d_ones], e_tenths], dim=0)


def build_path_b_manifold_v3_prompt_and_embeds(
    rec: dict[str, Any],
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    slot_token: str,
    digits: torch.Tensor,
    plus_e: torch.Tensor,
    minus_e: torch.Tensor,
    v3_clean_names: bool = True,
    question_field: str = "question",
) -> tuple[str, torch.Tensor]:
    """ZERO-PRINTED-DIGIT manifold v3 prompt: `[-99.9, +99.9]` 4-embed signed rates + `T_e_edge/T_e_core`, 46 embeddings."""
    slot_lines: list[str] = []
    emb_chunks: list[torch.Tensor] = []
    for key, sym, is_signed in V2_OBSERVABLE_CHANNELS:
        dsym = _v2_sym(key, sym, v3_clean_names=v3_clean_names)
        vx, vy = float(obs_x[key]), float(obs_y[key])
        if not is_signed:
            rat = vy / max(vx, 1e-4)
            slot_lines.append(f"{dsym}(Y)/{dsym}(X) = {slot_token}.{slot_token}{slot_token}")
            emb_chunks.append(_encode_positive_ratio_to_3_embeds(rat, digits))
        else:
            slot_lines.append(
                f"{dsym}: X={slot_token}{slot_token}{slot_token}.{slot_token}/s | "
                f"Y={slot_token}{slot_token}{slot_token}.{slot_token}/s"
            )
            emb_chunks.append(_encode_signed_rate_to_4_embeds(vx, digits, plus_e, minus_e))
            emb_chunks.append(_encode_signed_rate_to_4_embeds(vy, digits, plus_e, minus_e))
    q_txt = _resolve_record_question(rec, question_field)
    prompt = (
        "Two unlabeled fusion plasma states (State X and State Y) are encoded directly as continuous "
        "dimensionless ratio (State Y divided by State X) and causal-rate embeddings (zero printed numbers):\n\n"
        + "\n".join(slot_lines)
        + f"\n\n{q_txt}\n\n"
        + "Reason concisely from plasma physics equations (no LaTeX display blocks), then finish with one exact final line: ANSWER: X or ANSWER: Y."
    )
    return prompt, torch.cat(emb_chunks, dim=0)


def build_path_b_manifold_prompt_and_embeds(
    rec: dict[str, Any],
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    slot_token: str,
    digits: torch.Tensor,
    plus_e: torch.Tensor,
    minus_e: torch.Tensor,
    question_field: str = "question",
) -> tuple[str, torch.Tensor]:
    """Build ZERO-PRINTED-DIGIT single-pass continuous digit-manifold prompt + `(K, D)` embeddings for Frozen Quark."""
    slot_lines: list[str] = []
    emb_chunks: list[torch.Tensor] = []
    for key, sym, is_signed in V2_OBSERVABLE_CHANNELS:
        vx, vy = float(obs_x[key]), float(obs_y[key])
        if not is_signed:
            rat = vy / max(vx, 1e-4)
            slot_lines.append(f"{sym}(Y)/{sym}(X) = {slot_token}.{slot_token}{slot_token}x")
            emb_chunks.append(_encode_positive_ratio_to_3_embeds(rat, digits))
        else:
            slot_lines.append(
                f"{sym}: X={slot_token}{slot_token}.{slot_token}/s | Y={slot_token}{slot_token}.{slot_token}/s"
            )
            emb_chunks.append(_encode_signed_rate_to_3_embeds(vx, digits, plus_e, minus_e))
            emb_chunks.append(_encode_signed_rate_to_3_embeds(vy, digits, plus_e, minus_e))
    q_txt = _resolve_record_question(rec, question_field)
    prompt = (
        "Two unlabeled fusion plasma states (State X and State Y) are encoded directly as continuous "
        "dimensionless ratio and causal-rate embeddings (zero printed numbers):\n\n"
        + "\n".join(slot_lines)
        + f"\n\n{q_txt}\n\n"
        + "Reason carefully from plasma physics equations and finish with one exact final line: ANSWER: X or ANSWER: Y."
    )
    return prompt, torch.cat(emb_chunks, dim=0)


# ---------------------------------------------------------------------------
# Path A-Fixed: Channel-Tagged Native Continuous Plasma Encoder (Zero WSP!)
# ---------------------------------------------------------------------------

_POS_CHANNEL_INDICES: tuple[int, ...] = tuple(
    i for i, (_k, _sym, is_s) in enumerate(V2_OBSERVABLE_CHANNELS) if not is_s
)
_SIGNED_CHANNEL_INDICES: tuple[int, ...] = tuple(
    i for i, (_k, _sym, is_s) in enumerate(V2_OBSERVABLE_CHANNELS) if is_s
)
assert _POS_CHANNEL_INDICES == tuple(range(len(_POS_CHANNEL_INDICES))), (
    "V2_OBSERVABLE_CHANNELS must list positive channels before signed-rate channels"
)

# Phase P2 14-channel schema: 11 positive channels (adding dimensionless `kappa`) + 3 signed channels (adding `delta_bot`)
V3_SHAPING_OBSERVABLE_CHANNELS: tuple[tuple[str, str, bool], ...] = (
    V2_OBSERVABLE_CHANNELS[:10]
    + (
        ("kappa", "kappa", False),
        ("delta", "delta_bot", True),
    )
    + V2_OBSERVABLE_CHANNELS[10:]
)
# Phase P5 16-channel schema: adds zero-EFIT Shafranov virial `li_virial` + normalized solenoid `sol_norm`
V4_VIRIAL_OBSERVABLE_CHANNELS: tuple[tuple[str, str, bool], ...] = (
    V2_OBSERVABLE_CHANNELS[:10]
    + (
        ("kappa", "kappa", False),
        ("delta", "delta_bot", True),
        ("li_virial", "li_vir", True),
        ("sol_norm", "sol_norm", True),
    )
    + V2_OBSERVABLE_CHANNELS[10:]
)
_SHAPING_CHANNEL_KEYS: frozenset[str] = frozenset({"kappa", "delta"})
_SIGNED_DIMLESS_KEYS: frozenset[str] = frozenset({"delta", "li_virial", "sol_norm"})


def get_observable_channels(
    include_shaping: bool = False,
    include_virial: bool = False,
) -> tuple[tuple[str, str, bool], ...]:
    """Return 12-ch (`V2`), 14-ch (`V3` shaping), or 16-ch (`V4` shaping+virial) schema."""
    if include_virial:
        return V4_VIRIAL_OBSERVABLE_CHANNELS
    return V3_SHAPING_OBSERVABLE_CHANNELS if include_shaping else V2_OBSERVABLE_CHANNELS


def _signed_unit_for_key(key: str) -> str:
    """Return display unit suffix (`''` for dimensionless `delta/li_vir/sol_norm`, `'/s'` for time rates)."""
    return "" if key in _SIGNED_DIMLESS_KEYS else "/s"


def compute_true_observables_ex(
    state: dict[str, Any],
    *,
    include_shaping: bool = False,
    mask_real_shaping: bool = False,
    include_virial: bool = False,
) -> dict[str, float]:
    """Compute true observables, optionally appending `kappa/delta` and zero-EFIT `li_virial/sol_norm`."""
    obs = dict(compute_true_observables(state))
    if include_shaping or include_virial:
        is_synth = str(state.get("machine", "")).startswith("SYNTH_")
        if mask_real_shaping and not is_synth:
            obs["kappa"] = float("nan")
            obs["delta"] = float("nan")
        else:
            tgts = state.get("targets") or {}
            kap_raw = tgts.get("kappa")
            del_raw = tgts.get("delta")
            if kap_raw is None or del_raw is None:
                raise ValueError(
                    f"Missing shaping target(s) on unmasked state {state.get('state_id', '?')}: "
                    f"kappa={kap_raw!r}, delta={del_raw!r}"
                )
            kap_v = float(kap_raw)
            del_v = float(del_raw)
            if not (math.isfinite(kap_v) and math.isfinite(del_v)):
                raise ValueError(
                    f"Non-finite shaping target(s) on unmasked state {state.get('state_id', '?')}: "
                    f"kappa={kap_v!r}, delta={del_v!r}"
                )
            obs["kappa"] = kap_v
            obs["delta"] = del_v
    if include_virial:
        anch = compute_v3_physics_anchors(state)
        obs["li_virial"] = float(anch["li_virial_est"])
        obs["sol_norm"] = float(anch["sol_norm"])
    return obs


@dataclass(frozen=True)
class V2EncoderConfig:
    """Clean continuous plasma encoder config (no vocab_anchors simplex choke; supports causal past modalities)."""

    d_hidden: int = 256
    n_heads: int = 8
    n_layers: int = 2
    n_channels: int = len(V2_OBSERVABLE_CHANNELS)  # 12, 14 (shaping), or 16 (shaping+virial)
    d_model: int = 4096
    n_modalities: int = 12  # 0..5 current + 6..11 causal past
    n_phys_invariants: int = len(V2_PHYS_INVARIANT_KEYS)
    slot_style: str = "channel_tagged"  # "channel_tagged" (interleaved) or "raw" (N0 ablation control)
    pair_ratio_mode: bool = False  # True for N3/N5: injects antisymmetric cross-state difference into slots
    equivariant_ratio_mode: bool = False  # True for N5: exact Buckingham-Pi scale-equivariant log-anchor + residual
    preserve_signed_mean: bool = False  # True: retain per-state signed rates (vx, vy) on signed channels
    use_maxwell_2d: bool = False  # Phase P2: append 58-dim Maxwell 2D Biot-Savart Legendre multipoles
    use_maxwell_2d_v2: bool = False  # Phase P4: append 60-dim chord-agnostic Maxwell 2D v2 multipoles
    use_maxwell_2d_v3: bool = False  # Phase P5: append 64-dim magnetic-frame separatrix Maxwell 2D v3 multipoles
    include_shaping_channels: bool = False  # Phase P2: extend 12 -> 14 channels (+kappa, +delta_bot)
    include_virial_channels: bool = False  # Phase P5: extend 14 -> 16 channels (+li_virial, +sol_norm)
    split_signed_slots: bool = False  # Phase P5: dedicated dimless signed projector + sid0/sid1 + symmetric delta
    mask_thomson_z_coords: bool = False  # Phase P5: map set_encoder Thomson coords to Te-isotherm rank (0.0 z_m)
    equivariant_embed_corrected: bool = False  # Phase P2: standardize phys_in + feed corrected `oy` into slot embeds
    target_embed_rms: float = 0.025
    dropout: float = 0.05

    def __post_init__(self) -> None:
        _ = maxwell_feature_dim(
            use_maxwell_2d=self.use_maxwell_2d,
            use_maxwell_2d_v2=self.use_maxwell_2d_v2,
            use_maxwell_2d_v3=self.use_maxwell_2d_v3,
        )
        if self.include_virial_channels and not self.include_shaping_channels:
            raise ValueError("include_virial_channels=True requires include_shaping_channels=True")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> V2EncoderConfig:
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


# Zero-parameter first-principles physics anchor (Ampere + Biot-Savart geometry + raw Thomson; 0 learned weights).
_PURE_PHYSICS_ANCHOR = ObservableBridgeModel(
    x_mu=[0.0, 0.0, 0.0],
    x_sd=[1.0, 1.0, 1.0],
    ridge_w=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    d3d_train_shots=0,
    d3d_train_states=0,
    mode="pure_physics_anchor",
)


def compute_zero_param_physics_anchor_vec(
    state: dict[str, Any],
    *,
    include_shaping: bool = False,
    include_virial: bool = False,
    use_maxwell_2d_v3: bool = False,
) -> list[float]:
    """Compute 12-, 14-, or 16-channel zero-parameter first-principles log/asinh anchor vector for `state`."""
    obs = dict(_PURE_PHYSICS_ANCHOR.predict_observables(state))
    anch: dict[str, float] | None = None
    if use_maxwell_2d_v3 or include_virial:
        anch = compute_v3_physics_anchors(state)
    if use_maxwell_2d_v3 and anch is not None:
        obs["r0_m"] = float(anch["r_mag"])
        obs["a_m"] = float(anch["a_mag"])
        obs["bt_T"] = float(anch["bt_mag"])
        obs["q95"] = float(anch["q95_phys"])
        kappa_anc = float(anch["kappa_nat"])
    else:
        kappa_anc = 1.70
    if include_shaping or include_virial:
        obs["kappa"] = kappa_anc
        obs["delta"] = 0.0
    if include_virial and anch is not None:
        obs["li_virial"] = float(anch["li_virial_est"])
        obs["sol_norm"] = float(anch["sol_norm"])
    return _encode_obs_target_vec(obs, include_shaping=include_shaping, include_virial=include_virial)


def sample_buckingham_dim_shift(
    rng: random.Random,
    include_time_scale: bool = False,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> list[float]:
    """Sample one Maxwell/MHD-consistent dimensional log-scale shift `(12,)`, `(14,)`, or `(16,)` (zero MAST constants)."""
    d_l = rng.uniform(-0.85, 0.85)
    d_a = rng.uniform(-0.35, 0.35)
    d_b = rng.uniform(-1.35, 1.35)
    d_i = rng.uniform(-1.00, 1.00)
    d_n = rng.uniform(-0.90, 0.90)
    d_t = rng.uniform(-0.90, 0.90)
    d_tau = rng.uniform(-1.5, 1.5) if include_time_scale else 0.0
    pos10 = [d_i, d_b, d_l, d_l + d_a, d_l + 2.0 * d_a + d_b - d_i, d_n, d_t, d_n + d_t, 0.0, 0.0]
    if include_virial:
        return pos10 + [0.0, 0.0, 0.0, 0.0, d_tau, d_tau]
    if include_shaping:
        return pos10 + [0.0, 0.0, d_tau, d_tau]
    return pos10 + [d_tau, d_tau]


def compute_equivariant_obs_targets(
    tx_obs: torch.Tensor,
    ty_obs: torch.Tensor,
    dim_shift: torch.Tensor | None = None,
    preserve_signed_mean: bool = False,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(oy_target[B,C], lm_obs_xy_target[B,2C])` consistent with `ChannelTaggedPlasmaEncoder`."""
    if not preserve_signed_mean:
        ratio_tgt = (ty_obs - tx_obs) + (dim_shift if dim_shift is not None else 0.0)
        tgt_xy = torch.stack([-0.5 * ratio_tgt, 0.5 * ratio_tgt], dim=2).reshape(tx_obs.shape[0], -1)
        return ratio_tgt, tgt_xy

    n_pos = 11 if (include_shaping or include_virial) else len(_POS_CHANNEL_INDICES)
    ratio_pos = ty_obs[:, :n_pos] - tx_obs[:, :n_pos]
    x_dl = tx_obs[:, n_pos:-2]
    y_dl = ty_obs[:, n_pos:-2]
    if dim_shift is not None:
        ratio_pos = ratio_pos + dim_shift[:, :n_pos]
        t_scale = torch.exp(dim_shift[:, -2:].float())
        x_rt = torch.asinh(torch.sinh(tx_obs[:, -2:].float()) * t_scale).to(dtype=tx_obs.dtype)
        y_rt = torch.asinh(torch.sinh(ty_obs[:, -2:].float()) * t_scale).to(dtype=ty_obs.dtype)
    else:
        x_rt = tx_obs[:, -2:]
        y_rt = ty_obs[:, -2:]
    x_u = torch.cat([x_dl, x_rt], dim=1)
    y_u = torch.cat([y_dl, y_rt], dim=1)

    ratio_tgt = torch.cat([ratio_pos, y_u - x_u], dim=1)
    x_slot_tgt = torch.cat([-0.5 * ratio_pos, x_u], dim=1)
    y_slot_tgt = torch.cat([0.5 * ratio_pos, y_u], dim=1)
    tgt_xy = torch.stack([x_slot_tgt, y_slot_tgt], dim=2).reshape(tx_obs.shape[0], -1)
    return ratio_tgt, tgt_xy


@dataclass(frozen=True)
class V2PairBatch:
    x_vals: torch.Tensor
    x_coords: torch.Tensor
    x_mods: torch.Tensor
    x_pad: torch.Tensor
    x_phys: torch.Tensor
    y_vals: torch.Tensor
    y_coords: torch.Tensor
    y_mods: torch.Tensor
    y_pad: torch.Tensor
    y_phys: torch.Tensor
    x_anc: torch.Tensor
    y_anc: torch.Tensor

    def to(self, device: torch.device | str) -> V2PairBatch:
        return V2PairBatch(
            self.x_vals.to(device), self.x_coords.to(device), self.x_mods.to(device), self.x_pad.to(device), self.x_phys.to(device),
            self.y_vals.to(device), self.y_coords.to(device), self.y_mods.to(device), self.y_pad.to(device), self.y_phys.to(device),
            self.x_anc.to(device), self.y_anc.to(device),
        )


def _thomson_te_rank_map(
    tok_list: list[list[float]],
    te_mod_id: int,
) -> dict[tuple[float, float], float]:
    """Map raw `(r_m, z_m)` chord coordinates to monotone `Te`-sorted percentile rank `[0, 1]`."""
    te_pts = [(float(tok[1]), float(tok[2]), float(tok[3])) for tok in tok_list if int(tok[0]) == te_mod_id]
    if not te_pts:
        return {}
    order = sorted(range(len(te_pts)), key=lambda idx: te_pts[idx][2])
    denom = float(max(len(te_pts) - 1, 1))
    ranks: dict[tuple[float, float], float] = {}
    for pos, idx in enumerate(order):
        ranks[(te_pts[idx][0], te_pts[idx][1])] = float(pos) / denom
    return ranks


def collate_v2_pair_batch(
    records: list[dict[str, Any]],
    *,
    use_maxwell_2d: bool = False,
    use_maxwell_2d_v2: bool = False,
    use_maxwell_2d_v3: bool = False,
    include_shaping_channels: bool = False,
    include_virial_channels: bool = False,
    mask_thomson_z_coords: bool = False,
) -> V2PairBatch:
    """Pack Stage-4 v2/P2/P4/P5 records (raw tokens + clean invariants [+ Maxwell 2D v1/v2/v3] + 0-param anchors)."""
    n_phys = len(V2_PHYS_INVARIANT_KEYS) + maxwell_feature_dim(
        use_maxwell_2d=use_maxwell_2d,
        use_maxwell_2d_v2=use_maxwell_2d_v2,
        use_maxwell_2d_v3=use_maxwell_2d_v3,
    )
    n_ch = len(get_observable_channels(include_shaping_channels, include_virial_channels))
    ts_cur_mods = frozenset({MODALITY_IDS["thomson_te"], MODALITY_IDS["thomson_ne"]})
    ts_past_mods = frozenset({PAST_MODALITY_IDS["prev_thomson_te"], PAST_MODALITY_IDS["prev_thomson_ne"]})

    def _pack(side_key: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tok_lists = [r[side_key]["raw_tokens"] for r in records]
        phys_dicts = [r[side_key]["input_physics"] for r in records]
        max_len = max(max(len(tl) for tl in tok_lists), 1)
        bsz = len(records)
        vals = torch.zeros((bsz, max_len), dtype=torch.float32)
        coords = torch.zeros((bsz, max_len, 2), dtype=torch.float32)
        mods = torch.zeros((bsz, max_len), dtype=torch.long)
        pad = torch.ones((bsz, max_len), dtype=torch.bool)
        phys_t = torch.zeros((bsz, n_phys), dtype=torch.float32)
        anc_t = torch.zeros((bsz, n_ch), dtype=torch.float32)
        for b, (rec, tl, pd) in enumerate(zip(records, tok_lists, phys_dicts)):
            state = rec[side_key]
            if use_maxwell_2d_v3 or include_virial_channels:
                anch = compute_v3_physics_anchors(state)
                r0 = max(float(anch["r_mag"]), 1e-4)
                a = max(float(anch["a_mag"]), 1e-4 * r0)
            else:
                r0 = max(float(pd.get("r0_phys", 1.5)), 0.25)
                a = max(float(pd.get("a_phys", 0.5)), 0.15)
            phys_t[b] = torch.from_numpy(
                extract_combined_phys_vector(
                    state,
                    use_maxwell_2d=use_maxwell_2d,
                    use_maxwell_2d_v2=use_maxwell_2d_v2,
                    use_maxwell_2d_v3=use_maxwell_2d_v3,
                )
            )
            anc_t[b] = torch.tensor(
                compute_zero_param_physics_anchor_vec(
                    state,
                    include_shaping=include_shaping_channels,
                    include_virial=include_virial_channels,
                    use_maxwell_2d_v3=use_maxwell_2d_v3,
                ),
                dtype=torch.float32,
            )
            cur_rank_map = _thomson_te_rank_map(tl, MODALITY_IDS["thomson_te"]) if mask_thomson_z_coords else {}
            past_rank_map = _thomson_te_rank_map(tl, PAST_MODALITY_IDS["prev_thomson_te"]) if mask_thomson_z_coords else {}
            for j, tok in enumerate(tl):
                mod_id = min(int(tok[0]), 11)
                r_m, z_m, v_si, is_signed = float(tok[1]), float(tok[2]), float(tok[3]), bool(tok[4] > 0.5)
                vals[b, j] = encode_sensor_scalar(v_si, signed=is_signed)
                if mask_thomson_z_coords and mod_id in ts_cur_mods:
                    coords[b, j, 0] = float(cur_rank_map.get((r_m, z_m), 0.5))
                    coords[b, j, 1] = 0.0
                elif mask_thomson_z_coords and mod_id in ts_past_mods:
                    coords[b, j, 0] = float(past_rank_map.get((r_m, z_m), 0.5))
                    coords[b, j, 1] = 0.0
                elif r_m > 0.0:
                    coords[b, j, 0] = float(np.clip((r_m - r0) / a, -4.0, 4.0))
                    coords[b, j, 1] = float(np.clip(z_m / a, -4.0, 4.0))
                mods[b, j] = mod_id
                pad[b, j] = False
        return vals, coords, mods, pad, phys_t, anc_t

    xv, xc, xm, xp, xph, xan = _pack("state_x")
    yv, yc, ym, yp, yph, yan = _pack("state_y")
    return V2PairBatch(xv, xc, xm, xp, xph, yv, yc, ym, yp, yph, xan, yan)


def _encode_obs_target_vec(
    obs: dict[str, float],
    *,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> list[float]:
    out: list[float] = []
    for key, _sym, is_signed in get_observable_channels(include_shaping, include_virial):
        v = float(obs.get(key, float("nan")))
        if not math.isfinite(v):
            out.append(0.0)
        else:
            out.append(float(math.asinh(v)) if is_signed else float(math.log(max(v, 1e-4))))
    return out


def _encode_obs_valid_mask(
    obs: dict[str, float],
    *,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> list[float]:
    """Return per-channel finite-label mask (`1.0` if finite, `0.0` if intentionally masked e.g. real shaping)."""
    return [
        1.0 if math.isfinite(float(obs.get(key, float("nan")))) else 0.0
        for key, _sym, _is_s in get_observable_channels(include_shaping, include_virial)
    ]


class ChannelTaggedPlasmaEncoder(nn.Module):
    """Per-channel physical Set-Transformer encoder without vocab-anchor simplex choke (fixes U1-1 & U1-5)."""

    def __init__(self, config: V2EncoderConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_hidden
        c = config.n_channels
        self.mod_embed = nn.Embedding(config.n_modalities, d)
        self.val_coord_proj = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.in_norm = nn.LayerNorm(d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=config.n_heads, dim_feedforward=2 * d,
            dropout=config.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(enc_layer, num_layers=config.n_layers, enable_nested_tensor=False)

        # 12 distinct per-channel Perceiver queries + per-channel physics-invariant modulation (NOT uniform broadcast!)
        self.channel_queries = nn.Parameter(torch.randn(1, c, d) * 0.02)
        self.q_norm = nn.LayerNorm(d)
        self.kv_norm = nn.LayerNorm(d)
        self.pool_attn = nn.MultiheadAttention(d, config.n_heads, dropout=config.dropout, batch_first=True)
        self.phys_channel_proj = nn.Sequential(
            nn.LayerNorm(config.n_phys_invariants),
            nn.Linear(config.n_phys_invariants, d),
            nn.GELU(),
            nn.Linear(d, c * d),
        )
        self.state_id_embed = nn.Embedding(2, d)

        # Direct per-channel observable head (supervises EACH named channel slot!) + antisymmetric RealExp aux head
        self.channel_obs_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.aux_realexp_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 3))
        if config.pair_ratio_mode or config.equivariant_ratio_mode:
            # Scale-invariant pairwise difference projector: cancels machine-scale offsets via (ly - lx)!
            self.pair_diff_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            self.ratio_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        else:
            self.pair_diff_proj = None
            self.ratio_head = None
        if config.equivariant_ratio_mode:
            # Per-channel independent scale-equivariant projection (zero cross-channel LayerNorm erasing scale!)
            self.anchor_channel_proj = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        else:
            self.anchor_channel_proj = None
        if config.preserve_signed_mean:
            # Independent per-state signed-rate projector (preserves full 2-DOF (vx, vy) & exact X<->Y equivariance!)
            self.signed_state_proj = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
            self.signed_dimless_proj = (
                nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
                if config.split_signed_slots
                else None
            )
        else:
            self.signed_state_proj = None
            self.signed_dimless_proj = None
        self._last_oy_single: torch.Tensor | None = None

        # Clean 2-layer MLP projector into Quark embedding space (NO 38-word simplex choke!)
        self.lm_proj = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, config.d_model),
        )
        # Bottleneck linear readout from projected Quark-space embeddings back to observables (fixes U1-1 grad decoupling!)
        self.lm_obs_probe = nn.Linear(config.d_model, 1)
        self.output_scale = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.register_buffer("target_embed_rms", torch.tensor(float(config.target_embed_rms), dtype=torch.float32))
        if config.equivariant_embed_corrected:
            self.register_buffer("phys_mu", torch.zeros(config.n_phys_invariants, dtype=torch.float32))
            self.register_buffer("phys_sd", torch.ones(config.n_phys_invariants, dtype=torch.float32))

    @property
    def n_total_tokens(self) -> int:
        return 2 * int(self.config.n_channels)

    @torch.no_grad()
    def init_embed_rms(self, embed_weight: torch.Tensor) -> None:
        w_rms = float(embed_weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-5).item())
        self.target_embed_rms.fill_(w_rms)

    @torch.no_grad()
    def fit_phys_scaler(self, train_states: list[dict[str, Any]]) -> None:
        """Fit per-feature `(phys_mu, phys_sd)` strictly on training states (zero val/MAST access)."""
        if not self.config.equivariant_embed_corrected or not train_states:
            return
        mat = np.stack(
            [
                extract_combined_phys_vector(
                    s,
                    use_maxwell_2d=self.config.use_maxwell_2d,
                    use_maxwell_2d_v2=self.config.use_maxwell_2d_v2,
                    use_maxwell_2d_v3=self.config.use_maxwell_2d_v3,
                )
                for s in train_states
            ],
            axis=0,
        )
        mu = torch.from_numpy(mat.mean(axis=0).astype(np.float32)).to(device=self.phys_mu.device)
        sd = torch.from_numpy(np.maximum(mat.std(axis=0), 1e-4).astype(np.float32)).to(device=self.phys_sd.device)
        self.phys_mu.copy_(mu)
        self.phys_sd.copy_(sd)

    def encode_single_state(
        self,
        vals: torch.Tensor,
        coords: torch.Tensor,
        mods: torch.Tensor,
        pad_mask: torch.Tensor,
        phys: torch.Tensor,
        state_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = int(vals.shape[0])
        c = int(self.config.n_channels)
        d = int(self.config.d_hidden)
        enc_dtype = self.val_coord_proj[0].weight.dtype
        inp = torch.cat([vals.unsqueeze(-1), coords], dim=-1).to(dtype=enc_dtype)
        h = self.in_norm(self.val_coord_proj(inp) + self.mod_embed(mods))
        h = self.set_encoder(h, src_key_padding_mask=pad_mask)

        q = self.q_norm(self.channel_queries.expand(bsz, -1, -1))
        kv = self.kv_norm(h)
        pooled, _ = self.pool_attn(q, kv, kv, key_padding_mask=pad_mask, need_weights=False)
        if self.config.equivariant_embed_corrected:
            phys_std = ((phys.float() - self.phys_mu.float()) / self.phys_sd.float()).clamp(-6.0, 6.0).to(dtype=enc_dtype)
        else:
            phys_std = phys.to(dtype=enc_dtype)
        p_mod = self.phys_channel_proj(phys_std).view(bsz, c, d)
        chan_lat = pooled + q + p_mod  # (B, C, d) — each channel slot gets distinct physics modulation!

        obs_pred = self.channel_obs_head(chan_lat).squeeze(-1)  # (B, C)
        global_vec = chan_lat.mean(dim=1)  # (B, d)
        sid = torch.full((bsz, 1), int(state_idx), dtype=torch.long, device=vals.device)
        chan_with_sid = chan_lat + self.state_id_embed(sid)
        return chan_with_sid, obs_pred, global_vec

    def forward(
        self,
        batch: V2PairBatch,
        dim_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(lm_embeds[B,2C,D], obs_x[B,C], obs_y[B,C], lm_obs_xy[B,2C], aux_realexp[B,3])`."""
        lx, ox, gx = self.encode_single_state(batch.x_vals, batch.x_coords, batch.x_mods, batch.x_pad, batch.x_phys, 0)
        ly, oy_single, gy = self.encode_single_state(batch.y_vals, batch.y_coords, batch.y_mods, batch.y_pad, batch.y_phys, 1)
        self._last_oy_single = oy_single
        oy = oy_single

        if self.config.equivariant_ratio_mode and self.pair_diff_proj is not None and self.anchor_channel_proj is not None:
            # Exact antisymmetric + Buckingham-Pi scale-equivariant representation (zero machine-absolute offset!):
            #   chan_diff(Y, X) == -chan_diff(X, Y), delta_anc(Y, X) == -delta_anc(X, Y), oy = delta_anc + bounded odd residual.
            inc_shaping = bool(self.config.include_shaping_channels or self.config.include_virial_channels)
            n_pos = 11 if inc_shaping else len(_POS_CHANNEL_INDICES)
            x_signed_anc = batch.x_anc[:, n_pos:].to(dtype=lx.dtype)
            y_signed_anc = batch.y_anc[:, n_pos:].to(dtype=lx.dtype)
            n_rt = 2
            n_dl = max(0, int(x_signed_anc.shape[1]) - n_rt)
            if dim_shift is not None:
                ds = dim_shift.to(device=lx.device, dtype=torch.float32)
                delta_pos = (batch.y_anc[:, :n_pos] - batch.x_anc[:, :n_pos]).float() + ds[:, :n_pos]
                t_scale = torch.exp(ds[:, -n_rt:])
                x_rt = torch.asinh(torch.sinh(batch.x_anc[:, -n_rt:].float()) * t_scale).to(dtype=lx.dtype)
                y_rt = torch.asinh(torch.sinh(batch.y_anc[:, -n_rt:].float()) * t_scale).to(dtype=lx.dtype)
                x_rate_asinh = torch.cat([x_signed_anc[:, :n_dl], x_rt], dim=1) if n_dl > 0 else x_rt
                y_rate_asinh = torch.cat([y_signed_anc[:, :n_dl], y_rt], dim=1) if n_dl > 0 else y_rt
                delta_signed = (y_rate_asinh - x_rate_asinh).to(dtype=lx.dtype)
                delta_anc = torch.cat([delta_pos.to(dtype=lx.dtype), delta_signed], dim=1)
            else:
                x_rate_asinh = x_signed_anc
                y_rate_asinh = y_signed_anc
                delta_anc = (batch.y_anc - batch.x_anc).to(dtype=lx.dtype)

            sid0 = self.state_id_embed.weight[0].to(dtype=lx.dtype).view(1, 1, -1)
            sid1 = self.state_id_embed.weight[1].to(dtype=lx.dtype).view(1, 1, -1)
            raw_diff = (ly - sid1) - (lx - sid0)
            res_yx = 0.5 * (self.pair_diff_proj(raw_diff) - self.pair_diff_proj(-raw_diff))
            assert self.ratio_head is not None
            res_scalar = 0.5 * (self.ratio_head(res_yx) - self.ratio_head(-res_yx)).squeeze(-1)

            if self.config.equivariant_embed_corrected:
                # Phase P2/P5: feed the CORRECTED equivariant ratio `oy` (not crude constant `delta_anc`!)
                # into `anchor_channel_proj` so Quark receives full Maxwell-2D corrected r0/a/q95/kappa/delta!
                oy_pos = delta_anc[:, :n_pos] + 0.8 * torch.tanh(res_scalar[:, :n_pos] / 0.8)
                if inc_shaping:
                    # Channel n_pos (index 11) is dimensionless signed `delta_bot`, predicted per-state via ox/oy_single;
                    # remaining indices are virial/solenoid dimless anchors (if enabled) + 2 causal signed time rates.
                    x_delta = 1.2 * torch.tanh(ox[:, n_pos : n_pos + 1] / 1.2)
                    y_delta = 1.2 * torch.tanh(oy_single[:, n_pos : n_pos + 1] / 1.2)
                    x_signed_eff = torch.cat([x_delta, x_rate_asinh[:, 1:]], dim=1)
                    y_signed_eff = torch.cat([y_delta, y_rate_asinh[:, 1:]], dim=1)
                    ox = torch.cat([ox[:, :n_pos], x_signed_eff], dim=1)
                else:
                    x_signed_eff = x_rate_asinh
                    y_signed_eff = y_rate_asinh
                delta_signed_eff = y_signed_eff - x_signed_eff
                oy = torch.cat([oy_pos, delta_signed_eff], dim=1)
                oy_u = oy.unsqueeze(-1)
                oy_emb = 0.5 * (self.anchor_channel_proj(oy_u) - self.anchor_channel_proj(-oy_u))
                diff_yx = oy_emb + 0.25 * res_yx
                if self.config.preserve_signed_mean and self.signed_state_proj is not None:
                    lx_pos = sid0 - 0.5 * diff_yx[:, :n_pos]
                    ly_pos = sid1 + 0.5 * diff_yx[:, :n_pos]
                    if self.config.split_signed_slots and self.signed_dimless_proj is not None and n_dl > 0:
                        sx_dl = self.signed_dimless_proj(x_signed_eff[:, :n_dl].unsqueeze(-1))
                        sy_dl = self.signed_dimless_proj(y_signed_eff[:, :n_dl].unsqueeze(-1))
                        sx_rt = self.signed_state_proj(x_signed_eff[:, n_dl:].unsqueeze(-1))
                        sy_rt = self.signed_state_proj(y_signed_eff[:, n_dl:].unsqueeze(-1))
                        sx_emb = torch.cat([sx_dl, sx_rt], dim=1)
                        sy_emb = torch.cat([sy_dl, sy_rt], dim=1)
                    else:
                        sx_emb = self.signed_state_proj(x_signed_eff.unsqueeze(-1))
                        sy_emb = self.signed_state_proj(y_signed_eff.unsqueeze(-1))
                    if self.config.split_signed_slots:
                        lx_signed = sid0 + sx_emb - 0.25 * res_yx[:, n_pos:]
                        ly_signed = sid1 + sy_emb + 0.25 * res_yx[:, n_pos:]
                    else:
                        lx_signed = sx_emb - 0.25 * res_yx[:, n_pos:]
                        ly_signed = sy_emb + 0.25 * res_yx[:, n_pos:]
                    lx_eff = torch.cat([lx_pos, lx_signed], dim=1)
                    ly_eff = torch.cat([ly_pos, ly_signed], dim=1)
                else:
                    lx_eff = sid0 - 0.5 * diff_yx
                    ly_eff = sid1 + 0.5 * diff_yx
            else:
                anc_u = delta_anc.unsqueeze(-1)
                anc_emb = 0.5 * (self.anchor_channel_proj(anc_u) - self.anchor_channel_proj(-anc_u))
                diff_yx = res_yx + anc_emb
                if self.config.preserve_signed_mean and self.signed_state_proj is not None:
                    lx_pos = sid0 - 0.5 * diff_yx[:, :n_pos]
                    ly_pos = sid1 + 0.5 * diff_yx[:, :n_pos]
                    sx_emb = self.signed_state_proj(x_rate_asinh.unsqueeze(-1))
                    sy_emb = self.signed_state_proj(y_rate_asinh.unsqueeze(-1))
                    if self.config.split_signed_slots:
                        lx_signed = sid0 + sx_emb - 0.5 * res_yx[:, n_pos:]
                        ly_signed = sid1 + sy_emb + 0.5 * res_yx[:, n_pos:]
                    else:
                        lx_signed = sx_emb - 0.5 * res_yx[:, n_pos:]
                        ly_signed = sy_emb + 0.5 * res_yx[:, n_pos:]
                    lx_eff = torch.cat([lx_pos, lx_signed], dim=1)
                    ly_eff = torch.cat([ly_pos, ly_signed], dim=1)
                else:
                    lx_eff = sid0 - 0.5 * diff_yx
                    ly_eff = sid1 + 0.5 * diff_yx
                oy = delta_anc + 0.5 * torch.tanh(res_scalar)
        elif self.pair_diff_proj is not None:
            # Antisymmetric cross-state difference cancels constant machine-scale offsets (R_0, B_T)!
            diff_yx = self.pair_diff_proj(ly - lx)
            lx_eff = lx - 0.5 * diff_yx
            ly_eff = ly + 0.5 * diff_yx
            if self.ratio_head is not None:
                # Predict pairwise log-ratio / rate-diff directly for scale-invariant supervision!
                oy = self.ratio_head(diff_yx).squeeze(-1)
        else:
            lx_eff, ly_eff = lx, ly

        if self.config.slot_style == "channel_tagged":
            # Interleave [X_0, Y_0, X_1, Y_1, ..., X_11, Y_11] to match `sym: X=<slot> Y=<slot>`!
            paired = torch.stack([lx_eff, ly_eff], dim=2).reshape(lx.shape[0], -1, lx.shape[-1])
        else:
            paired = torch.cat([lx_eff, ly_eff], dim=1)

        proj = self.lm_proj(paired)
        scale = self.target_embed_rms.to(device=proj.device, dtype=torch.float32) * self.output_scale.float().clamp(0.25, 8.0)
        lm_embeds = (_rms_norm(proj).float() * scale).to(dtype=proj.dtype)
        lm_obs_xy = self.lm_obs_probe(lm_embeds).squeeze(-1)  # (B, 2C) directly supervises lm_proj!
        aux_diff = self.aux_realexp_head(torch.cat([gx, gy], dim=-1)) - self.aux_realexp_head(torch.cat([gy, gx], dim=-1))
        return lm_embeds, ox, oy, lm_obs_xy, aux_diff


def save_v2_encoder(encoder: ChannelTaggedPlasmaEncoder, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    w_path = out_dir / "stage4_v2_encoder.pt"
    c_path = out_dir / "stage4_v2_encoder_config.json"
    torch.save({k: v.detach().cpu() for k, v in encoder.state_dict().items()}, w_path)
    meta = {
        "config": encoder.config.to_dict(),
        "weights_file": w_path.name,
        "weights_sha256": sha256_file(w_path),
        "n_params": int(sum(p.numel() for p in encoder.parameters())),
    }
    c_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def load_v2_encoder(ckpt_dir: Path, device: torch.device | str = "cpu", dtype: torch.dtype | None = None) -> ChannelTaggedPlasmaEncoder:
    meta = json.loads((ckpt_dir / "stage4_v2_encoder_config.json").read_text(encoding="utf-8"))
    w_path = ckpt_dir / "stage4_v2_encoder.pt"
    actual = sha256_file(w_path)
    if meta.get("weights_sha256") and actual != meta["weights_sha256"]:
        raise AssertionError(f"v2 encoder SHA-256 mismatch: {actual} vs {meta['weights_sha256']}")
    enc = ChannelTaggedPlasmaEncoder(V2EncoderConfig.from_dict(meta["config"]))
    enc.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True), strict=True)
    enc = enc.to(device=device, dtype=dtype if dtype is not None else torch.float32)
    enc.eval()
    return enc


def format_v2_slot_block(
    slot_token: str,
    slot_style: str,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> str:
    """Place continuous plasma slots at the END of the prompt (Stage-3A GDN decay fix)."""
    chans = get_observable_channels(include_shaping, include_virial)
    n_c = len(chans)
    if slot_style == "raw":
        return f"State X continuous plasma embeddings: {slot_token * n_c}\nState Y continuous plasma embeddings: {slot_token * n_c}"
    lines = ["Encoded continuous plasma channels (State X, State Y):"]
    for _k, sym, _is_s in chans:
        lines.append(f"{sym}: X={slot_token} Y={slot_token}")
    return "\n".join(lines)


def build_v2_native_qa_prompt(
    rec: dict[str, Any],
    slot_token: str,
    slot_style: str,
    question_field: str = "question",
    include_shaping: bool = False,
    include_virial: bool = False,
) -> str:
    """Zero-printed-measurement prompt placing channel-tagged continuous slots at the end."""
    q_txt = _resolve_record_question(rec, question_field)
    return (
        f"{q_txt}\n\n"
        "First read the key physical plasma observables (State X and State Y) from the encoded continuous "
        "channels below, reason carefully from tokamak physics, and finish with one exact final line: "
        "ANSWER: X or ANSWER: Y.\n\n"
        f"{format_v2_slot_block(slot_token, slot_style, include_shaping=include_shaping, include_virial=include_virial)}"
    )


def build_v2_native_readout_prompt(
    slot_token: str,
    slot_style: str,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> str:
    """Sensor-only observable readout prompt (zero printed numbers; used in SFT & decoupled_twopass Pass-1)."""
    chans = get_observable_channels(include_shaping, include_virial)
    syms = ", ".join(sym for _, sym, _ in chans)
    if include_virial:
        signed_line = "For signed quantities: delta_bot/li_vir/sol_norm: X=<val> | Y=<val> and rates: symbol: X=<val>/s | Y=<val>/s\n\n"
    elif include_shaping:
        signed_line = "For signed quantities: delta_bot: X=<val> | Y=<val> and rates: symbol: X=<val>/s | Y=<val>/s\n\n"
    else:
        signed_line = "For signed rates (dp_e/dt, dI_p/dt): symbol: X=<val>/s | Y=<val>/s\n\n"
    return (
        f"Read all {len(chans)} encoded physical plasma channels below (State X and State Y) and report their "
        f"approximate decoded values in this exact order ({syms}), one per line using the exact format:\n"
        "For positive quantities: symbol: X=<val> | Y=<val> (Y/X=<ratio>x)\n"
        f"{signed_line}"
        f"{format_v2_slot_block(slot_token, slot_style, include_shaping=include_shaping, include_virial=include_virial)}"
    )


def format_v2_readout_target(
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    with_think: bool = True,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> str:
    chans = get_observable_channels(include_shaping, include_virial)
    lines: list[str] = []
    for key, sym, is_signed in chans:
        vx, vy = float(obs_x[key]), float(obs_y[key])
        if is_signed:
            unit = _signed_unit_for_key(key)
            lines.append(f"{sym}: X={vx:+.2f}{unit} | Y={vy:+.2f}{unit}")
        else:
            rat = vy / max(vx, 1e-4)
            lines.append(f"{sym}: X={vx:.2f} | Y={vy:.2f} (Y/X={rat:.2f}x)")
    body = "\n".join(lines)
    if with_think:
        return f"Reading the {len(chans)} encoded physical plasma channels for State X and State Y directly.\n</think>\n\n{body}"
    return body


def build_v2_ratio_readout_prompt(
    slot_token: str,
    slot_style: str,
    v3_clean_names: bool = False,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> str:
    """Scale-invariant dimensionless ratio readout prompt (`N3/N5`: zero machine-absolute values!)."""
    chans = get_observable_channels(include_shaping, include_virial)
    syms = ", ".join(_v2_sym(k, sym, v3_clean_names=v3_clean_names) for k, sym, _ in chans)
    lines = ["Encoded continuous plasma channels (State X, State Y):"]
    for k, sym, _ in chans:
        lines.append(f"{_v2_sym(k, sym, v3_clean_names=v3_clean_names)}: X={slot_token} Y={slot_token}")
    slot_blk = (
        "\n".join(lines)
        if slot_style == "channel_tagged"
        else format_v2_slot_block(slot_token, slot_style, include_shaping=include_shaping, include_virial=include_virial)
    )
    if include_virial:
        signed_desc = "(and signed delta_bot, li_vir, sol_norm plus causal rates dp_e/dt, dI_p/dt)"
        signed_fmt = "For signed quantities: symbol: X=<val> | Y=<val> and rate: X=<val>/s | Y=<val>/s"
    elif include_shaping:
        signed_desc = "(and signed delta_bot plus causal rates dp_e/dt, dI_p/dt)"
        signed_fmt = "For signed quantities: delta_bot: X=<val> | Y=<val> and rate: X=<val>/s | Y=<val>/s"
    else:
        signed_desc = "(and signed rate differences Y-X for dp_e/dt, dI_p/dt)"
        signed_fmt = "For signed rates: symbol: X=<val>/s | Y=<val>/s"
    return (
        f"Read all {len(chans)} encoded physical plasma channels below and report ONLY their dimensionless State Y / State X "
        f"ratios {signed_desc} in this exact order ({syms}), one per line:\n"
        "For positive quantities: symbol(Y)/symbol(X) = <ratio>\n"
        f"{signed_fmt}\n\n"
        f"{slot_blk}"
    )


def build_decoupled_twopass_pass2_prompt(
    rec: dict[str, Any],
    p1_text: str,
    *,
    question_field: str = "question",
) -> str:
    """Build exact Pass-2 pure-text physics reasoning prompt from a Pass-1 readout trace."""
    if "</think>" in p1_text:
        post_think = p1_text.split("</think>")[-1].strip()
        dec_body = post_think if post_think else p1_text.strip()
    else:
        dec_body = p1_text.strip()
    return (
        f"Decoded physical plasma channels (State X vs State Y):\n{dec_body}\n\n"
        f"{_resolve_record_question(rec, question_field)}\n\n"
        "Reason concisely from tokamak physics equations (no LaTeX display blocks), then finish with one exact final line: ANSWER: X or ANSWER: Y."
    )


def validate_pass2_lora_eval_args(
    pass2_lora_dir: Path | None,
    *,
    is_text_only: bool,
    native_eval_mode: str,
) -> None:
    """Fail loudly on invalid `--pass2-lora-dir` eval combinations or missing adapter weights."""
    if pass2_lora_dir is None:
        return
    if is_text_only:
        raise ValueError("--pass2-lora-dir is not supported on text-only B2 arm")
    if native_eval_mode not in ("decoupled_twopass", "decoupled_twopass_swap", "decoupled_twopass_shuffled"):
        raise ValueError(
            f"--pass2-lora-dir requires decoupled_twopass* --native-eval-mode, got {native_eval_mode!r}"
        )
    adp_path = pass2_lora_dir / "adapter_model.safetensors"
    if not adp_path.exists():
        raise FileNotFoundError(f"Expected Pass-2 adapter weights at {adp_path}")


def format_v2_ratio_readout_target(
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    v3_clean_names: bool = False,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> str:
    lines: list[str] = []
    for key, sym, is_signed in get_observable_channels(include_shaping, include_virial):
        dsym = _v2_sym(key, sym, v3_clean_names=v3_clean_names)
        vx, vy = float(obs_x[key]), float(obs_y[key])
        if is_signed:
            unit = _signed_unit_for_key(key)
            lines.append(f"{dsym}: X={vx:+.2f}{unit} | Y={vy:+.2f}{unit}")
        else:
            rat = float(np.clip(vy / max(vx, 1e-4), 0.05, 20.0))
            lines.append(f"{dsym}(Y)/{dsym}(X) = {rat:.2f}")
    return "\n".join(lines)


def parse_v2_ratio_readout_text(
    text: str,
    v3_clean_names: bool = False,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> dict[str, float]:
    """Parse dimensionless Y/X ratios (and Y-X signed diffs) from Pass-1 output."""
    post = text.split("</think>")[-1] if "</think>" in text else text
    out: dict[str, float] = {}
    for key, sym, is_signed in get_observable_channels(include_shaping, include_virial):
        dsym = _v2_sym(key, sym, v3_clean_names=v3_clean_names)
        if is_signed:
            pat = re.escape(dsym) + r"\s*:\s*X\s*=\s*([+-]?\d+(?:\.\d+)?)\s*(?:/s)?\s*\|\s*Y\s*=\s*([+-]?\d+(?:\.\d+)?)"
            m = re.search(pat, post)
            if m:
                try:
                    out[key] = float(m.group(2)) - float(m.group(1))
                except ValueError:
                    pass
        else:
            pat = re.escape(dsym) + r"\(Y\)/" + re.escape(dsym) + r"\(X\)\s*=\s*([+-]?\d+(?:\.\d+)?)"
            m = re.search(pat, post)
            if m:
                try:
                    out[key] = float(m.group(1))
                except ValueError:
                    pass
    return out


def parse_v2_readout_text(
    text: str,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> dict[str, tuple[float, float]]:
    """Parse Pass-1 decoded `(X, Y)` observables from model output text for Spearman check & Pass-2."""
    post = text.split("</think>")[-1] if "</think>" in text else text
    out: dict[str, tuple[float, float]] = {}
    for key, sym, _is_s in get_observable_channels(include_shaping, include_virial):
        pat = re.escape(sym) + r"\s*:\s*X\s*=\s*([+-]?\d+(?:\.\d+)?)\s*(?:/s)?\s*\|\s*Y\s*=\s*([+-]?\d+(?:\.\d+)?)"
        m = re.search(pat, post)
        if m:
            try:
                out[key] = (float(m.group(1)), float(m.group(2)))
            except ValueError:
                pass
    return out


def _masked_smooth_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 loss masked cleanly by `mask` (`1.0` active, `0.0` masked e.g. real shaping labels)."""
    per_el = F.smooth_l1_loss(pred, target, reduction="none") * mask
    return per_el.sum() / mask.sum().clamp_min(1.0)


def _load_verified_synth_states(synth_path: Path | None) -> list[dict[str, Any]]:
    """Load optional synthetic Grad-Shafranov states and assert ZERO real MAST/DIII-D contamination."""
    if synth_path is None:
        return []
    states = load_jsonl(synth_path)
    if not states:
        raise ValueError(f"Synthetic states JSONL is empty: {synth_path}")
    for s in states:
        mach = str(s.get("machine", ""))
        if not mach.startswith("SYNTH_"):
            raise AssertionError(f"Non-synthetic state machine={mach!r} found in {synth_path}!")
    return states


def _sample_synth_pair_record(synth_states: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    """Sample a random distinct pair of synthetic equilibria for readout / prewarm supervision."""
    n = len(synth_states)
    i = rng.randrange(n)
    j = (i + 1 + rng.randrange(max(n - 1, 1))) % n
    return {
        "pair_id": f"synth_{i}_{j}",
        "task_id": "SYNTH_READOUT",
        "axis": "SYNTH",
        "answer": "X",
        "state_x": synth_states[i],
        "state_y": synth_states[j],
    }


def _fill_masked_shaping_context_from_encoder(
    encoder: ChannelTaggedPlasmaEncoder,
    pb: V2PairBatch,
    ox: dict[str, float],
    oy: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Fill NaN-masked real shaping channels strictly from detached encoder outputs (zero real EFIT access)."""
    ox_out, oy_out = dict(ox), dict(oy)
    if not encoder.config.include_shaping_channels:
        return ox_out, oy_out
    need_x_k = not math.isfinite(float(ox_out.get("kappa", float("nan"))))
    need_y_k = not math.isfinite(float(oy_out.get("kappa", float("nan"))))
    need_x_d = not math.isfinite(float(ox_out.get("delta", float("nan"))))
    need_y_d = not math.isfinite(float(oy_out.get("delta", float("nan"))))
    if not (need_x_k or need_y_k or need_x_d or need_y_d):
        return ox_out, oy_out
    was_training = encoder.training
    encoder.eval()
    with torch.no_grad():
        _, ox_hat, oy_hat, _, _ = encoder(pb)
        kap_rat = float(math.exp(float(np.clip(float(oy_hat[0, 10].item()), -0.8, 0.8))))
        ox_d_raw = float(np.clip(float(ox_hat[0, 11].item()), -1.2, 1.2))
        oy_d_raw = float(np.clip(ox_d_raw + float(oy_hat[0, 11].item()), -1.2, 1.2))
        dx = float(math.sinh(ox_d_raw))
        dy = float(math.sinh(oy_d_raw))
    if was_training:
        encoder.train()
    if need_x_k:
        ox_out["kappa"] = 1.70
    if need_y_k:
        oy_out["kappa"] = float(ox_out["kappa"]) * kap_rat
    if need_x_d:
        ox_out["delta"] = float(np.clip(dx, -0.4, 0.9))
    if need_y_d:
        oy_out["delta"] = float(np.clip(dy, -0.4, 0.9))
    return ox_out, oy_out


def _tokenize_with_line_masks(
    tokenizer: Any,
    text: str,
    mask_line_prefixes: tuple[str, ...],
) -> tuple[list[int], list[int]]:
    """Tokenize `text` preserving full-string BPE merges while setting labels on masked lines to `-100`."""
    if not mask_line_prefixes:
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        return ids, list(ids)

    masked_spans: list[tuple[int, int]] = []
    pos = 0
    for seg in text.splitlines(keepends=True):
        seg_end = pos + len(seg)
        if any(seg.strip().startswith(pref) for pref in mask_line_prefixes):
            masked_spans.append((pos, seg_end))
        pos = seg_end

    # Fast HF tokenizers (including Qwen3.5) support exact offset mapping in one unsplit BPE pass!
    if callable(tokenizer) and getattr(tokenizer, "is_fast", False):
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = [int(t) for t in enc["input_ids"]]
        offsets = enc["offset_mapping"]
        lbls: list[int] = []
        for tid, (c0, c1) in zip(ids, offsets):
            is_m = (c1 > c0) and any((c0 < m1 and c1 > m0) for m0, m1 in masked_spans)
            lbls.append(-100 if is_m else tid)
        return ids, lbls

    # Fallback for non-fast / mock tokenizers: group contiguous unmasked segments so `\n\n` stays merged!
    ids_out: list[int] = []
    lbls_out: list[int] = []
    cur_buf: list[str] = []
    cur_masked: bool | None = None

    def _flush() -> None:
        if not cur_buf:
            return
        chunk = "".join(cur_buf)
        c_ids = [int(t) for t in tokenizer.encode(chunk, add_special_tokens=False)]
        ids_out.extend(c_ids)
        lbls_out.extend([-100] * len(c_ids) if cur_masked else c_ids)
        cur_buf.clear()

    for seg in text.splitlines(keepends=True):
        is_m = any(seg.strip().startswith(pref) for pref in mask_line_prefixes)
        if cur_masked is not None and is_m != cur_masked:
            _flush()
        cur_masked = is_m
        cur_buf.append(seg)
    _flush()
    return ids_out, lbls_out


def _build_thinking_sft_example(
    processor: Any,
    prompt: str,
    think_body: str,
    final_body: str,
    system_prompt: str,
    *,
    mask_line_prefixes: tuple[str, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Matched `enable_thinking=True` SFT tokenization; optionally masks specified lines in `labels` to `-100`."""
    prompt_ids = apply_chat_template_with_slots(
        processor, prompt, system_prompt=system_prompt, enable_thinking=True
    )[0]
    eos_id = processor.tokenizer.eos_token_id
    target_text = f"{think_body.strip()}\n</think>\n\n{final_body.strip()}"
    resp_ids_list, resp_lbl_list = _tokenize_with_line_masks(processor.tokenizer, target_text, mask_line_prefixes)
    if eos_id is not None and (not resp_ids_list or resp_ids_list[-1] != int(eos_id)):
        resp_ids_list.append(int(eos_id))
        resp_lbl_list.append(int(eos_id))
    resp_t = torch.tensor(resp_ids_list, dtype=torch.long)
    lbl_t = torch.tensor(resp_lbl_list, dtype=torch.long)
    full_ids = torch.cat([prompt_ids, resp_t], dim=0).unsqueeze(0)
    labels = torch.cat([torch.full_like(prompt_ids, -100), lbl_t], dim=0).unsqueeze(0)
    return full_ids, labels


def _realexp_think_and_answer(rec: dict[str, Any], obs_x: dict[str, float], obs_y: dict[str, float]) -> tuple[str, str]:
    """Build grounded `<think>` trace + final answer strictly on DIII-D train RealExp records."""
    tid = str(rec["task_id"])
    ans = str(rec["answer"])
    hi = "State X" if ans == "X" else "State Y"
    tx, ty = float(rec["target_x"]), float(rec["target_y"])
    if tid == "T1_beta_n":
        th = (
            f"Decoded channels: p_e_prof X={obs_x['pe_mean']:.2f} vs Y={obs_y['pe_mean']:.2f}, "
            f"I_p={obs_x['ip_MA']:.2f} vs {obs_y['ip_MA']:.2f} MA, B_T={obs_x['bt_T']:.2f} vs {obs_y['bt_T']:.2f} T, "
            f"a={obs_x['a_m']:.2f} vs {obs_y['a_m']:.2f} m, T_peak={obs_x['te_peaking']:.2f} vs {obs_y['te_peaking']:.2f}, "
            f"ped={obs_x['edge_pedestal_ratio']:.2f} vs {obs_y['edge_pedestal_ratio']:.2f}. "
            f"Integrating total thermal + fast-ion pressure and shaped volume gives beta_N(X)={tx:.2f} vs beta_N(Y)={ty:.2f}, so {hi} is higher."
        )
    elif tid == "T2_li":
        th = (
            f"Decoded channels: T_peak X={obs_x['te_peaking']:.2f} vs Y={obs_y['te_peaking']:.2f} (Spitzer j ~ T_e^(3/2)), "
            f"dI_p/dt X={obs_x['dip_dt_rel']:+.2f}/s vs Y={obs_y['dip_dt_rel']:+.2f}/s (negative ramp peaks j), "
            f"ped X={obs_x['edge_pedestal_ratio']:.2f} vs Y={obs_y['edge_pedestal_ratio']:.2f}, q_95={obs_x['q95']:.2f} vs {obs_y['q95']:.2f}. "
            f"Combining resistivity peaking and ramp history yields l_i(X)={tx:.2f} vs l_i(Y)={ty:.2f}, so {hi} is higher."
        )
    else:  # T3_dbeta_dt
        th = (
            f"Decoded channels: dp_e/dt X={obs_x['dpe_dt_rel']:+.2f}/s vs Y={obs_y['dpe_dt_rel']:+.2f}/s, "
            f"dI_p/dt X={obs_x['dip_dt_rel']:+.2f}/s vs Y={obs_y['dip_dt_rel']:+.2f}/s, "
            f"p_e_prof X={obs_x['pe_mean']:.2f} vs Y={obs_y['pe_mean']:.2f}, ped={obs_x['edge_pedestal_ratio']:.2f} vs {obs_y['edge_pedestal_ratio']:.2f}. "
            f"Over the next ~85 ms, d(beta_N)/dt is {tx:+.2f}/s (X) vs {ty:+.2f}/s (Y), so {hi} evolves more positively."
        )
    return th, f"{hi} has the higher value.\nANSWER: {ans}"


@torch.no_grad()
def generate_batch_spliced_bfthink(
    model: Any,
    processor: Any,
    prompts: list[str],
    plasma_embeds_list: list[torch.Tensor],
    slot_token_id: int,
    think_max_new_tokens: int = 1024,
    final_max_new_tokens: int = 384,
    batch_size: int = 32,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    top_p: float = 0.9,
    seed: int | None = None,
    force_close_suffix: str = BUDGET_FORCE_CLOSE_SUFFIX,
    closed_fallback_suffix: str = "\nANSWER:",
    finalize_early_open_think: bool = True,
) -> list[GenerationResult]:
    """Generic continuous-embed `bfThink` generator supporting arbitrary spliced embeddings (Manifold OR Native)."""
    n = len(prompts)
    out: list[GenerationResult] = [GenerationResult("", 0, False, None, False) for _ in range(n)]
    stop_ids = get_stop_token_ids(model, processor)
    stop_ids_set = set(stop_ids)
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    embed_layer = model.get_input_embeddings()
    embed_dev = embed_layer.weight.device
    embed_dtype = embed_layer.weight.dtype

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        base_embeds_list: list[torch.Tensor] = []
        for idx in range(start, end):
            in_ids = apply_chat_template_with_slots(
                processor, prompts[idx], system_prompt=system_prompt, enable_thinking=True
            ).to(device=embed_dev)
            pe = plasma_embeds_list[idx].unsqueeze(0).to(device=embed_dev, dtype=embed_dtype)
            spliced = splice_plasma_embeddings(embed_layer, in_ids, pe, slot_token_id=slot_token_id)[0]
            base_embeds_list.append(spliced)

        def _gen(
            e_list: list[torch.Tensor],
            max_tok: int,
            cur_seed: int | None,
            *,
            normalize_think: bool = False,
        ) -> list[GenerationResult]:
            bs = len(e_list)
            max_len = max(int(t.shape[0]) for t in e_list)
            pad_vec = embed_layer(torch.tensor([pad_id], dtype=torch.long, device=embed_dev))[0]
            padded = pad_vec.view(1, 1, -1).expand(bs, max_len, -1).clone()
            mask = torch.zeros((bs, max_len), dtype=torch.long, device=embed_dev)
            for j, emb in enumerate(e_list):
                L = int(emb.shape[0])
                padded[j, max_len - L :, :] = emb
                mask[j, max_len - L :] = 1
            gen_kw: dict[str, Any] = {
                "max_new_tokens": int(max_tok),
                "pad_token_id": pad_id,
                "eos_token_id": stop_ids if len(stop_ids) > 1 else stop_ids[0],
                "use_cache": True,
            }
            if temperature > 0.0:
                gen_kw.update({"do_sample": True, "temperature": float(temperature), "top_p": float(top_p)})
            else:
                gen_kw["do_sample"] = False
            if cur_seed is not None:
                torch.manual_seed(int(cur_seed))
            clear_model_rope_deltas(model)
            try:
                out_ids = model.generate(inputs_embeds=padded, attention_mask=mask, **gen_kw)
            finally:
                clear_model_rope_deltas(model)
            gen_ids = out_ids[:, max_len:].cpu() if (int(out_ids.shape[1]) > max_tok and int(out_ids.shape[1]) >= max_len) else out_ids.cpu()
            res_c: list[GenerationResult] = []
            for row_ids in gen_ids:
                trimmed, hit_cap, matched_stop = trim_generated_ids(
                    row_ids.tolist(), stop_token_ids=stop_ids_set, max_new_tokens=max_tok, pad_token_id=pad_id
                )
                txt = processor.tokenizer.decode(trimmed, skip_special_tokens=True)
                if normalize_think:
                    txt = normalize_thinking_decoded_text(txt, enable_thinking=True)
                res_c.append(GenerationResult(txt, len(trimmed), hit_cap, matched_stop, False, tuple(trimmed)))
            return res_c

        st1 = _gen(base_embeds_list, think_max_new_tokens, seed, normalize_think=True)
        cont_idxs, cont_embeds, cont_sfxs = [], [], []
        for j, r1 in enumerate(st1):
            need_fin = needs_think_finalization(r1) if finalize_early_open_think else bool(r1.hit_max_tokens)
            if not need_fin:
                out[start + j] = r1
            else:
                sfx = select_finalization_suffix(
                    r1,
                    force_close_suffix=force_close_suffix,
                    closed_fallback_suffix=closed_fallback_suffix,
                )
                s1_ids = torch.tensor(list(r1.token_ids or ()), dtype=torch.long, device=embed_dev)
                sfx_ids = torch.tensor(processor.tokenizer.encode(sfx, add_special_tokens=False), dtype=torch.long, device=embed_dev)
                chunks = [base_embeds_list[j]]
                if s1_ids.numel() > 0:
                    chunks.append(embed_layer(s1_ids))
                if sfx_ids.numel() > 0:
                    chunks.append(embed_layer(sfx_ids))
                cont_idxs.append(j)
                cont_embeds.append(torch.cat(chunks, dim=0))
                cont_sfxs.append(sfx)
        if cont_idxs:
            st2 = _gen(cont_embeds, final_max_new_tokens, (seed + 997) if seed is not None else None)
            for j, sfx, r2 in zip(cont_idxs, cont_sfxs, st2):
                r1 = st1[j]
                out[start + j] = GenerationResult(
                    r1.text + sfx + r2.text,
                    r1.new_tokens + r2.new_tokens,
                    r2.hit_max_tokens,
                    r2.stop_token_id,
                    True,
                    (r1.token_ids or ()) + (r2.token_ids or ()),
                )
    return out


def is_unclosed_think(text: str) -> bool:
    """Return True if a thinking-mode response lacks a closing `</think>` or re-opens `<think>` after it."""
    return _rt_is_unclosed_think(text)


def _write_v2_items_and_recount(
    out_json: Path,
    split_records: dict[str, list[dict[str, Any]]],
    split_gens: dict[str, list[GenerationResult]],
    split_preds: dict[str, list[str | None]],
    split_stats: dict[str, dict[str, Any]],
    require_closed_think: bool = False,
) -> dict[str, Any]:
    items_path = out_json.with_suffix(".items.jsonl")
    rows: list[dict[str, Any]] = []
    for sp, recs in split_records.items():
        for rec, g, pr in zip(recs, split_gens[sp], split_preds[sp]):
            rows.append(
                {
                    "split": sp,
                    "axis": rec["axis"],
                    "cluster_id": rec["cluster_id"],
                    "member_id": rec["member_id"],
                    "pair_id": rec["pair_id"],
                    "task_id": rec["task_id"],
                    "answer": rec["answer"],
                    "pred": pr,
                    "correct": pr == rec["answer"],
                    "hit_max_tokens": bool(g.hit_max_tokens),
                    "budget_forced": bool(g.budget_forced),
                    "unclosed_think": is_unclosed_think(g.text),
                    "new_tokens": int(g.new_tokens),
                    "raw_text": g.text,
                }
            )
    items_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")

    reloaded = load_jsonl(items_path)
    recount_ok = True
    for sp, recs in split_records.items():
        sp_rows = [r for r in reloaded if r["split"] == sp]
        re_preds = [parse_xy_answer(r["raw_text"], require_closed_think=require_closed_think) for r in sp_rows]
        re_cuts = [bool(r["hit_max_tokens"]) for r in sp_rows]
        re_toks = [int(r["new_tokens"]) for r in sp_rows]
        re_st, _ = score_v2_predictions(recs, re_preds, re_cuts, re_toks)
        if re_st["hcpa_hits"] != split_stats[sp]["hcpa_hits"] or re_st["cutoff_count"] != split_stats[sp]["cutoff_count"]:
            recount_ok = False
    return {
        "path": str(items_path),
        "n_rows": len(rows),
        "sha256": sha256_file(items_path),
        "recount_status": "EXACT" if recount_ok else "MISMATCH",
    }


def _eval_retention_and_text_law(model: Any, processor: Any, batch_size: int) -> tuple[dict[str, Any], dict[str, Any]]:
    ret_suite = build_general_retention_suite()
    ret_gens = generate_batch(
        model, processor, prompts=[it.prompt for it in ret_suite],
        enable_thinking=False, max_new_tokens=256, batch_size=batch_size, system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    retention = score_general_retention_suite(
        ret_suite, [g.text for g in ret_gens], [g.hit_max_tokens for g in ret_gens], [g.new_tokens for g in ret_gens]
    )
    tl_suite = build_text_law_knowledge_suite_v2()
    tl_gens = generate_batch(
        model, processor, prompts=[it.prompt for it in tl_suite],
        enable_thinking=False, max_new_tokens=1280, batch_size=batch_size, system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    text_law_v2 = score_text_law_suite(
        tl_suite, [g.text for g in tl_gens], [g.hit_max_tokens for g in tl_gens], [g.new_tokens for g in tl_gens]
    )
    return retention, text_law_v2


def eval_transfer_suite_v3(
    model: Any,
    processor: Any,
    batch_size: int,
    *,
    think_max_new_tokens: int = 1536,
    final_max_new_tokens: int = 512,
) -> dict[str, Any]:
    """Run all 4 v3 transfer suites: retention (50), text_law_v2 (15), text_law_v3 nothink & think (60 pairs)."""
    retention, text_law_v2 = _eval_retention_and_text_law(model, processor, batch_size)
    tl3_suite = wordings.build_text_law_knowledge_suite_v3()
    tl3_nt_gens = generate_batch(
        model,
        processor,
        prompts=[it.prompt for it in tl3_suite],
        enable_thinking=False,
        max_new_tokens=1280,
        batch_size=batch_size,
        system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    text_law_v3_nothink = score_text_law_suite(
        tl3_suite,
        [g.text for g in tl3_nt_gens],
        [g.hit_max_tokens for g in tl3_nt_gens],
        [g.new_tokens for g in tl3_nt_gens],
    )
    tl3_th_gens = generate_batch_budget_forced_think(
        model,
        processor,
        prompts=[it.prompt for it in tl3_suite],
        think_max_new_tokens=int(think_max_new_tokens),
        final_max_new_tokens=int(final_max_new_tokens),
        batch_size=batch_size,
        system_prompt=CONCISE_NO_LATEX_SYS,
    )
    text_law_v3_think = score_text_law_suite(
        tl3_suite,
        [g.text for g in tl3_th_gens],
        [g.hit_max_tokens for g in tl3_th_gens],
        [g.new_tokens for g in tl3_th_gens],
    )
    text_law_v3_think["n_unclosed_think"] = sum(int(is_unclosed_think(g.text)) for g in tl3_th_gens)
    return {
        "general_retention": retention,
        "text_law_v2": text_law_v2,
        "text_law_v3_nothink": text_law_v3_nothink,
        "text_law_v3_think": text_law_v3_think,
    }


def _run_eval_base_or_path_b(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    wanted_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    stage4_v2_data.assert_locked_blind_allowed(wanted_splits, args.confirm_locked_blind)
    split_records: dict[str, list[dict[str, Any]]] = {}
    split_sha: dict[str, str] = {}
    for sp in wanted_splits:
        p = args.data_dir / f"stage4_v2_{sp}.jsonl"
        split_records[sp] = load_jsonl(p)
        split_sha[sp] = sha256_file(p)

    apply_vis = args.mode == "eval_base" and args.base_variant == "base_plot"
    model, processor = load_quark(args.quark_dir, apply_speed_fix=apply_vis)
    if apply_vis:
        apply_vision_linear_patch(model)

    bridge: ObservableBridgeModel | None = None
    bridge_sha: str | None = None
    if args.mode == "eval_path_b":
        bpath = args.bridge_json or (args.data_dir / "observable_bridge_d3d_only.json")
        bridge = ObservableBridgeModel.load(bpath)
        bridge_sha = sha256_file(bpath)

    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)
    digits, plus_e, minus_e = _digit_embedding_table(model.get_input_embeddings(), processor.tokenizer)

    obs_cache: dict[str, dict[str, float]] = {}

    def _obs(st: dict[str, Any]) -> dict[str, float]:
        assert bridge is not None
        sid = str(st["state_id"])
        if sid not in obs_cache:
            obs_cache[sid] = bridge.predict_observables(st)
        return obs_cache[sid]

    split_gens: dict[str, list[GenerationResult]] = {}
    split_preds: dict[str, list[str | None]] = {}
    split_stats: dict[str, dict[str, Any]] = {}
    shuffle_audit_by_split: dict[str, Any] = {}

    sys_prompt = CONCISE_NO_LATEX_SYS if args.concise_final else BRIEF_STAGE4_SYS
    q_field = str(args.question_field)
    for sp, recs in split_records.items():
        if args.mode == "eval_base":
            if args.base_variant == "base_plot":
                imgs = [Image.open(args.data_dir / r["image_rel"]).convert("RGB") for r in recs]
                prompts = [
                    f"Inspect the 3-panel tokamak raw diagnostic plot (State X blue solid vs State Y red dashed).\n\n"
                    f"{_resolve_record_question(r, q_field)}\n\nFinish with one exact final line: ANSWER: X or ANSWER: Y."
                    for r in recs
                ]
                gens = _generate_multimodal_images_bfthink(
                    model, processor, prompts, imgs, args.think_tokens, args.final_tokens, args.mm_batch_size, sys_prompt
                )
            else:
                use_full = args.base_variant == "base_raw_text"
                prompts = [
                    f"{r['text_full_raw'] if use_full else r['text_7scalar']}\n\n{_resolve_record_question(r, q_field)}\n\n"
                    "Reason carefully from tokamak physics equations and finish with one exact final line: ANSWER: X or ANSWER: Y."
                    for r in recs
                ]
                gens = generate_batch_budget_forced_think(
                    model, processor, prompts=prompts, think_max_new_tokens=args.think_tokens,
                    final_max_new_tokens=args.final_tokens, batch_size=args.batch_size, system_prompt=sys_prompt,
                )
        else:
            # eval_path_b (100% Frozen Quark!)
            obs_recs = recs
            if args.bridge_variant in ("manifold_v2_swap", "manifold_v3_swap"):
                obs_recs = [{**r, "state_x": r["state_y"], "state_y": r["state_x"]} for r in recs]
            elif args.bridge_variant in ("shuffled_control", "manifold_v2_shuffled", "manifold_v3_shuffled"):
                obs_recs, shuf_audit = build_pair_preserving_shuffled_records(recs, seed=args.seed + len(recs))
                shuffle_audit_by_split[sp] = shuf_audit
            ox_list = [_obs(r["state_x"]) for r in obs_recs]
            oy_list = [_obs(r["state_y"]) for r in obs_recs]

            if args.bridge_variant in ("text", "shuffled_control"):
                prompts = [
                    format_path_b_text_prompt(r, ox, oy, question_field=q_field)
                    for r, ox, oy in zip(recs, ox_list, oy_list)
                ]
                gens = generate_batch_budget_forced_think(
                    model, processor, prompts=prompts, think_max_new_tokens=args.think_tokens,
                    final_max_new_tokens=args.final_tokens, batch_size=args.batch_size, system_prompt=sys_prompt,
                )
            elif args.bridge_variant in ("text_v2", "text_v3"):
                prompts = [
                    format_path_b_text_v2_prompt(
                        r, ox, oy, v3_clean_names=(args.bridge_variant == "text_v3"), question_field=q_field
                    )
                    for r, ox, oy in zip(recs, ox_list, oy_list)
                ]
                gens = generate_batch_budget_forced_think(
                    model, processor, prompts=prompts, think_max_new_tokens=args.think_tokens,
                    final_max_new_tokens=args.final_tokens, batch_size=args.batch_size, system_prompt=sys_prompt,
                )
            elif args.bridge_variant in ("manifold_v2", "manifold_v2_shuffled", "manifold_v2_swap"):
                prompts_m, embeds_m = [], []
                for r, ox, oy in zip(recs, ox_list, oy_list):
                    pm, em = build_path_b_manifold_v2_prompt_and_embeds(
                        r, ox, oy, slot_token, digits, plus_e, minus_e, question_field=q_field
                    )
                    prompts_m.append(pm)
                    embeds_m.append(em)
                gens = generate_batch_spliced_bfthink(
                    model, processor, prompts_m, embeds_m, slot_token_id=slot_token_id,
                    think_max_new_tokens=args.think_tokens, final_max_new_tokens=args.final_tokens,
                    batch_size=args.batch_size, system_prompt=sys_prompt,
                )
            elif args.bridge_variant in ("manifold_v3", "manifold_v3_shuffled", "manifold_v3_swap"):
                prompts_m, embeds_m = [], []
                for r, ox, oy in zip(recs, ox_list, oy_list):
                    pm, em = build_path_b_manifold_v3_prompt_and_embeds(
                        r, ox, oy, slot_token, digits, plus_e, minus_e, question_field=q_field
                    )
                    prompts_m.append(pm)
                    embeds_m.append(em)
                gens = generate_batch_spliced_bfthink(
                    model, processor, prompts_m, embeds_m, slot_token_id=slot_token_id,
                    think_max_new_tokens=args.think_tokens, final_max_new_tokens=args.final_tokens,
                    batch_size=args.batch_size, system_prompt=sys_prompt,
                )
            else:
                prompts_m, embeds_m = [], []
                for r, ox, oy in zip(recs, ox_list, oy_list):
                    pm, em = build_path_b_manifold_prompt_and_embeds(
                        r, ox, oy, slot_token, digits, plus_e, minus_e, question_field=q_field
                    )
                    prompts_m.append(pm)
                    embeds_m.append(em)
                gens = generate_batch_spliced_bfthink(
                    model, processor, prompts_m, embeds_m, slot_token_id=slot_token_id,
                    think_max_new_tokens=args.think_tokens, final_max_new_tokens=args.final_tokens,
                    batch_size=args.batch_size, system_prompt=sys_prompt,
                )

        preds = [parse_xy_answer(g.text, require_closed_think=args.require_closed_think) for g in gens]
        st, _ = score_v2_predictions(recs, preds, [g.hit_max_tokens for g in gens], [g.new_tokens for g in gens])
        st["loop_audit"] = audit_repetition_loops_vs_deliberation([g.text for g in gens], [g.hit_max_tokens for g in gens])
        st["n_unclosed_think"] = sum(int(is_unclosed_think(g.text)) for g in gens)
        split_gens[sp], split_preds[sp], split_stats[sp] = gens, preds, st
        print(f"V2_EVAL {args.mode}/{args.base_variant or args.bridge_variant} {sp}: {json.dumps(st['per_axis'])} cut={st['cutoff_rate']} unclosed={st['n_unclosed_think']}", flush=True)

    tl3_nt: dict[str, Any] | None = None
    tl3_th: dict[str, Any] | None = None
    if args.skip_retention:
        ret, tl = None, None
    elif args.eval_transfer_v3:
        tr = eval_transfer_suite_v3(model, processor, args.batch_size)
        ret, tl = tr["general_retention"], tr["text_law_v2"]
        tl3_nt, tl3_th = tr["text_law_v3_nothink"], tr["text_law_v3_think"]
    else:
        ret, tl = _eval_retention_and_text_law(model, processor, args.batch_size)
    if ret is not None and tl is not None:
        msg = f"V2_TRANSFER: ret={ret['hits']}/{ret['n_items']} text_law_v2={tl['pair_hits']}/{tl['n_pairs']}"
        if tl3_nt is not None and tl3_th is not None:
            msg += (
                f" text_law_v3_nothink={tl3_nt['pair_hits']}/{tl3_nt['n_pairs']}"
                f" text_law_v3_think={tl3_th['pair_hits']}/{tl3_th['n_pairs']}"
            )
        print(msg, flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    items_ev = _write_v2_items_and_recount(
        args.out_json, split_records, split_gens, split_preds, split_stats,
        require_closed_think=args.require_closed_think,
    )
    n_unclosed_by_split = {sp: int(st["n_unclosed_think"]) for sp, st in split_stats.items()}
    payload = {
        "schema_version": "hcpa_stage4_v2_eval_v1",
        "metadata": {
            "mode": args.mode,
            "variant": args.base_variant if args.mode == "eval_base" else args.bridge_variant,
            "data_dir": str(args.data_dir),
            "split_sha256": split_sha,
            "bridge_sha256": bridge_sha,
            "question_field": q_field,
            "confirm_locked_blind": bool(args.confirm_locked_blind),
            "require_closed_think": bool(args.require_closed_think),
            "n_unclosed_think": int(sum(n_unclosed_by_split.values())),
            "n_unclosed_think_by_split": n_unclosed_by_split,
            "shuffle_audit_by_split": shuffle_audit_by_split or None,
            "producer_git_sha": args.producer_git_sha,
            "quark_revision": QUARK_REVISION,
            "think_tokens": args.think_tokens,
            "final_tokens": args.final_tokens,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "items_evidence": items_ev,
        },
        "splits": split_stats,
        "general_retention": ret,
        "text_law_v2": tl,
        "text_law_v3_nothink": tl3_nt,
        "text_law_v3_think": tl3_th,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"V2_EVAL_SAVED out={args.out_json} recount={items_ev['recount_status']}", flush=True)


def _run_train_native(args: argparse.Namespace) -> None:
    """Train Wave-B2 single-variable native arms (N0, N1, N2, B2) with ZERO active WSP and matched `<think>`."""
    assert_replay_disjoint_from_text_law()
    seed_all_rngs(int(args.seed))
    t0 = time.perf_counter()
    train_recs = load_jsonl(args.data_dir / "stage4_v2_train.jsonl")
    train_states = load_jsonl(args.data_dir / "states_d3d_train.jsonl")
    # Hard anti-leakage guard: strictly DIII-D RealExp only!
    for r in train_recs:
        if r["task_id"] not in AXIS_REALEXP_TASKS:
            raise AssertionError(f"Unseen task {r['task_id']} leaked into v2 training!")
        if r["state_x"]["machine"] != "DIII-D" or r["state_y"]["machine"] != "DIII-D":
            raise AssertionError("Non-DIII-D state leaked into v2 training!")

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

    # Single-variable LoRA placement: N2 restricts strictly to early attn/GDN 0..15 (zero MLP, layers 16..31 frozen!).
    early_only = args.arm == "N2_chtag_obsread_earlyattn"
    target_modules, _ = discover_joint_lora_targets(
        model,
        early_attn_layer_ids=parse_layer_spec("0..15" if early_only else "0..31"),
        target_vision_proj=False,
        target_mlp=(not early_only),
        target_vision_blocks=False,
        include_gdn_gates=True,
    )
    lora_cfg = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        bias="none", target_modules=target_modules, task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    embed_layer = model.get_input_embeddings()
    embed_dev = embed_layer.weight.device
    embed_dtype = embed_layer.weight.dtype
    d_model = int(embed_layer.weight.shape[1])

    is_text_only = args.arm == "B2_text_7scalar"
    slot_style = "raw" if args.arm == "N0_unlabeled_clean" else "channel_tagged"
    is_equiv_arm = args.arm == "N5_equivariant_ratio_twopass"
    is_ratio_arm = args.arm in ("N3_ratio_chtag_twopass", "N5_equivariant_ratio_twopass")
    use_obs_readout_sft = args.arm in (
        "N1_chtag_obsread_full",
        "N2_chtag_obsread_earlyattn",
        "N3_ratio_chtag_twopass",
        "N5_equivariant_ratio_twopass",
    )

    encoder: ChannelTaggedPlasmaEncoder | None = None
    slot_token, slot_token_id = "", -1
    prewarm_report: dict[str, Any] = {}

    use_maxwell = bool(getattr(args, "use_maxwell_2d", False))
    use_maxwell_v2 = bool(getattr(args, "use_maxwell_2d_v2", False))
    use_maxwell_v3 = bool(getattr(args, "use_maxwell_2d_v3", False))
    mx_dim = maxwell_feature_dim(
        use_maxwell_2d=use_maxwell,
        use_maxwell_2d_v2=use_maxwell_v2,
        use_maxwell_2d_v3=use_maxwell_v3,
    )
    inc_shaping = bool(getattr(args, "include_shaping_channels", False))
    inc_virial = bool(getattr(args, "include_virial_channels", False))
    split_signed = bool(getattr(args, "split_signed_slots", False))
    mask_ts_z = bool(getattr(args, "mask_thomson_z_coords", False))
    if inc_virial and not inc_shaping:
        raise ValueError("--include-virial-channels requires --include-shaping-channels")
    equiv_corr = bool(getattr(args, "equivariant_embed_corrected", False))
    mask_real_shaping = bool(getattr(args, "mask_real_shaping_labels", False))
    synth_path: Path | None = getattr(args, "synth_states_jsonl", None)
    if inc_shaping and mask_real_shaping and synth_path is None:
        raise ValueError("--mask-real-shaping-labels with --include-shaping-channels requires --synth-states-jsonl")
    if inc_shaping and is_equiv_arm and not equiv_corr:
        raise ValueError("--include-shaping-channels on equivariant arms requires --equivariant-embed-corrected")
    if mask_real_shaping and not is_ratio_arm:
        raise ValueError("--mask-real-shaping-labels is only supported on ratio arms (N3/N5)")
    synth_states = _load_verified_synth_states(synth_path)
    all_train_states = train_states + synth_states

    # Precompute DIII-D (+ optional verified synthetic GS) observables; mask real shaping labels if requested!
    obs_by_sid = {
        str(s["state_id"]): compute_true_observables_ex(
            s, include_shaping=inc_shaping, mask_real_shaping=mask_real_shaping, include_virial=inc_virial
        )
        for s in all_train_states
    }
    obs_vecs = np.array(
        [
            _encode_obs_target_vec(
                obs_by_sid[str(s["state_id"])], include_shaping=inc_shaping, include_virial=inc_virial
            )
            for s in train_states
        ],
        dtype=np.float32,
    )
    obs_mu = torch.tensor(obs_vecs.mean(axis=0), dtype=torch.float32, device=embed_dev)
    obs_sd = torch.tensor(np.maximum(obs_vecs.std(axis=0), 0.10), dtype=torch.float32, device=embed_dev)

    if not is_text_only:
        slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)
        n_phys_inv = len(V2_PHYS_INVARIANT_KEYS) + mx_dim
        n_ch_cfg = len(get_observable_channels(inc_shaping, inc_virial))
        enc_cfg = V2EncoderConfig(
            d_model=d_model,
            n_channels=n_ch_cfg,
            n_phys_invariants=n_phys_inv,
            slot_style=slot_style,
            pair_ratio_mode=is_ratio_arm,
            equivariant_ratio_mode=is_equiv_arm,
            preserve_signed_mean=(is_equiv_arm and args.preserve_signed_mean),
            use_maxwell_2d=use_maxwell,
            use_maxwell_2d_v2=use_maxwell_v2,
            use_maxwell_2d_v3=use_maxwell_v3,
            include_shaping_channels=inc_shaping,
            include_virial_channels=inc_virial,
            split_signed_slots=split_signed,
            mask_thomson_z_coords=mask_ts_z,
            equivariant_embed_corrected=equiv_corr,
        )
        encoder = ChannelTaggedPlasmaEncoder(enc_cfg).to(device=embed_dev, dtype=torch.float32)
        encoder.init_embed_rms(embed_layer.weight)
        if equiv_corr:
            encoder.fit_phys_scaler(all_train_states)

        # Clean supervised prewarm on BOTH per-channel latent observables AND lm_proj bottleneck probe (fixes U1-1!).
        # For N5_equivariant_ratio_twopass, applies Maxwell/MHD Buckingham-Pi dimensional augmentation (+ optional Synth-GS)!
        rng_p = random.Random(args.seed)
        t_idx_map = {t: i for i, t in enumerate(AXIS_REALEXP_TASKS)}
        p_opt = torch.optim.AdamW(encoder.parameters(), lr=1.5e-3, weight_decay=1e-2)
        encoder.train()
        last_obs_l1 = 0.0
        last_aux_acc = 0.0
        for step in range(1, args.prewarm_steps + 1):
            mb: list[dict[str, Any]] = []
            for _ in range(32):
                if synth_states and rng_p.random() < 0.50:
                    mb.append(_sample_synth_pair_record(synth_states, rng_p))
                else:
                    mb.append(train_recs[rng_p.randrange(len(train_recs))])
            pb = collate_v2_pair_batch(
                mb,
                use_maxwell_2d=use_maxwell,
                use_maxwell_2d_v2=use_maxwell_v2,
                use_maxwell_2d_v3=use_maxwell_v3,
                include_shaping_channels=inc_shaping,
                include_virial_channels=inc_virial,
                mask_thomson_z_coords=mask_ts_z,
            ).to(embed_dev)
            dim_shift_t: torch.Tensor | None = None
            if is_equiv_arm:
                shifts = [
                    sample_buckingham_dim_shift(
                        rng_p,
                        include_time_scale=enc_cfg.preserve_signed_mean,
                        include_shaping=inc_shaping,
                        include_virial=inc_virial,
                    )
                    if rng_p.random() < 0.65
                    else [0.0] * n_ch_cfg
                    for _ in mb
                ]
                dim_shift_t = torch.tensor(shifts, dtype=torch.float32, device=embed_dev)
            _, ox_hat, oy_hat, lm_obs_xy, aux_diff = encoder(pb, dim_shift=dim_shift_t)
            tx_obs = torch.tensor(
                [
                    _encode_obs_target_vec(obs_by_sid[r["state_x"]["state_id"]], include_shaping=inc_shaping, include_virial=inc_virial)
                    for r in mb
                ],
                dtype=torch.float32,
                device=embed_dev,
            )
            ty_obs = torch.tensor(
                [
                    _encode_obs_target_vec(obs_by_sid[r["state_y"]["state_id"]], include_shaping=inc_shaping, include_virial=inc_virial)
                    for r in mb
                ],
                dtype=torch.float32,
                device=embed_dev,
            )
            mx_obs = torch.tensor(
                [
                    _encode_obs_valid_mask(obs_by_sid[r["state_x"]["state_id"]], include_shaping=inc_shaping, include_virial=inc_virial)
                    for r in mb
                ],
                dtype=torch.float32,
                device=embed_dev,
            )
            my_obs = torch.tensor(
                [
                    _encode_obs_valid_mask(obs_by_sid[r["state_y"]["state_id"]], include_shaping=inc_shaping, include_virial=inc_virial)
                    for r in mb
                ],
                dtype=torch.float32,
                device=embed_dev,
            )
            m_pair = mx_obs * my_obs
            m_xy = torch.stack([m_pair, m_pair], dim=2).reshape(len(mb), -1)
            tx_z = (tx_obs - obs_mu) / obs_sd
            ty_z = (ty_obs - obs_mu) / obs_sd
            if is_equiv_arm:
                assert dim_shift_t is not None
                ratio_tgt, tgt_xy = compute_equivariant_obs_targets(
                    tx_obs,
                    ty_obs,
                    dim_shift=dim_shift_t,
                    preserve_signed_mean=enc_cfg.preserve_signed_mean,
                    include_shaping=inc_shaping,
                    include_virial=inc_virial,
                )
                obs_loss = _masked_smooth_l1(oy_hat, ratio_tgt, m_pair) + _masked_smooth_l1(lm_obs_xy, tgt_xy, m_xy)
                if inc_shaping and equiv_corr:
                    m_dx = mx_obs[:, 11:12]
                    if enc_cfg.split_signed_slots and encoder._last_oy_single is not None:
                        m_dy = my_obs[:, 11:12]
                        if float(m_dx.sum().item()) > 0.0:
                            obs_loss = obs_loss + 0.25 * _masked_smooth_l1(ox_hat[:, 11:12], tx_obs[:, 11:12], m_dx)
                        if float(m_dy.sum().item()) > 0.0:
                            obs_loss = obs_loss + 0.25 * _masked_smooth_l1(encoder._last_oy_single[:, 11:12], ty_obs[:, 11:12], m_dy)
                    elif float(m_dx.sum().item()) > 0.0:
                        obs_loss = obs_loss + 0.5 * _masked_smooth_l1(ox_hat[:, 11:12], tx_obs[:, 11:12], m_dx)
            elif is_ratio_arm:
                ratio_tgt = (ty_obs - tx_obs) / obs_sd
                tgt_xy = torch.stack([-0.5 * ratio_tgt, 0.5 * ratio_tgt], dim=2).reshape(len(mb), -1)
                obs_loss = _masked_smooth_l1(oy_hat, ratio_tgt, m_pair) + _masked_smooth_l1(lm_obs_xy, tgt_xy, m_xy)
            else:
                tgt_xy = torch.stack([tx_z, ty_z], dim=2).reshape(len(mb), -1) if slot_style == "channel_tagged" else torch.cat([tx_z, ty_z], dim=1)
                obs_loss = _masked_smooth_l1(ox_hat, tx_z, mx_obs) + _masked_smooth_l1(oy_hat, ty_z, my_obs) + _masked_smooth_l1(lm_obs_xy, tgt_xy, m_xy)
            real_rows = [idx_r for idx_r, r in enumerate(mb) if r["task_id"] in t_idx_map]
            if real_rows:
                rr_t = torch.tensor(real_rows, dtype=torch.long, device=embed_dev)
                t_idxs = torch.tensor([t_idx_map[mb[i]["task_id"]] for i in real_rows], dtype=torch.long, device=embed_dev)
                logits = aux_diff.index_select(0, rr_t).gather(1, t_idxs.unsqueeze(1)).squeeze(1)
                lbls = torch.tensor([1.0 if mb[i]["answer"] == "X" else 0.0 for i in real_rows], dtype=torch.float32, device=embed_dev)
                aux_loss = F.binary_cross_entropy_with_logits(logits, lbls)
                last_aux_acc_val = float(((logits > 0.0).float() == lbls).float().mean().item())
            else:
                aux_loss = torch.zeros((), dtype=torch.float32, device=embed_dev)
                last_aux_acc_val = last_aux_acc
            loss = obs_loss + 0.5 * aux_loss
            p_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            p_opt.step()
            if step == args.prewarm_steps or step % 50 == 0:
                last_obs_l1 = float(obs_loss.item())
                last_aux_acc = last_aux_acc_val
        prewarm_report = {
            "prewarm_steps": args.prewarm_steps,
            "use_maxwell_2d": use_maxwell,
            "use_maxwell_2d_v2": use_maxwell_v2,
            "use_maxwell_2d_v3": use_maxwell_v3,
            "include_shaping_channels": inc_shaping,
            "include_virial_channels": inc_virial,
            "split_signed_slots": split_signed,
            "mask_thomson_z_coords": mask_ts_z,
            "equivariant_embed_corrected": equiv_corr,
            "mask_real_shaping_labels": mask_real_shaping,
            "n_synth_states": len(synth_states),
            "final_obs_smooth_l1": round(last_obs_l1, 5),
            "final_aux_dir_acc": round(last_aux_acc, 4),
            "wsp_applied": False,
        }
        print(f"V2_PREWARM ({args.arm}): {json.dumps(prewarm_report)}", flush=True)

    param_groups: list[dict[str, Any]] = [
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lora_lr, "weight_decay": 0.01}
    ]
    if encoder is not None:
        param_groups.append({"params": list(encoder.parameters()), "lr": args.encoder_lr, "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups)
    all_params = [p for pg in param_groups for p in pg["params"]]

    rng = random.Random(args.seed)
    t_idx_map = {t: i for i, t in enumerate(AXIS_REALEXP_TASKS)}
    warmup = max(1, int(0.08 * args.max_steps))
    history: list[dict[str, Any]] = []

    for step in range(1, args.max_steps + 1):
        lr_mult = (step / float(warmup)) if step <= warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(float(args.max_steps - warmup), 1.0))))
        opt.param_groups[0]["lr"] = args.lora_lr * lr_mult
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = args.encoder_lr * lr_mult

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            u = rng.random()
            # 25% Comparative-Physics & General Replay (matched `<think>` format; protects text_law_v2 during training!)
            if u < args.replay_ratio:
                q_txt, th_txt, ans_txt = COMPARATIVE_PHYSICS_REPLAY[rng.randrange(len(COMPARATIVE_PHYSICS_REPLAY))]
                f_ids, lbls = _build_thinking_sft_example(processor, q_txt, th_txt, ans_txt, BRIEF_STAGE4_SYS)
                f_ids, lbls = f_ids.to(embed_dev), lbls.to(embed_dev)
                clear_model_rope_deltas(model)
                loss = model(input_ids=f_ids, labels=lbls).loss / float(args.grad_accum)
                loss.backward()
                step_loss += float(loss.item())
                continue

            is_synth_rec = bool(is_ratio_arm and synth_states and rng.random() < 0.50)
            rec = _sample_synth_pair_record(synth_states, rng) if is_synth_rec else train_recs[rng.randrange(len(train_recs))]
            ox = obs_by_sid[rec["state_x"]["state_id"]]
            oy = obs_by_sid[rec["state_y"]["state_id"]]

            if encoder is None:
                # Matched B2 text-only 7-scalar control with matched `<think>` training!
                prompt = (
                    f"{rec['text_7scalar']}\n\n{rec['question']}\n\n"
                    "Reason carefully from tokamak physics and finish with one exact final line: ANSWER: X or ANSWER: Y."
                )
                th_txt, ans_txt = _realexp_think_and_answer(rec, ox, oy)
                f_ids, lbls = _build_thinking_sft_example(processor, prompt, th_txt, ans_txt, BRIEF_STAGE4_SYS)
                f_ids, lbls = f_ids.to(embed_dev), lbls.to(embed_dev)
                clear_model_rope_deltas(model)
                loss = model(input_ids=f_ids, labels=lbls).loss / float(args.grad_accum)
                loss.backward()
                step_loss += float(loss.item())
                continue

            # Native continuous-slot arm: N3/N5 train 100% on scale-invariant Y/X ratio readout (zero absolute DIII-D scale!);
            # N5 additionally applies Buckingham-Pi dimensional shift (+ optional Synth-GS pairs & masked real shaping)!
            sft_dim_shift: torch.Tensor | None = None
            preserve_sm = bool(encoder.config.preserve_signed_mean)
            pb = collate_v2_pair_batch(
                [rec],
                use_maxwell_2d=use_maxwell,
                use_maxwell_2d_v2=use_maxwell_v2,
                use_maxwell_2d_v3=use_maxwell_v3,
                include_shaping_channels=inc_shaping,
                include_virial_channels=inc_virial,
                mask_thomson_z_coords=mask_ts_z,
            ).to(embed_dev)
            chans_sft = get_observable_channels(inc_shaping, inc_virial)
            mask_sh_toks = bool(inc_shaping and mask_real_shaping and not is_synth_rec)
            if is_ratio_arm:
                ox_ctx, oy_ctx = (
                    _fill_masked_shaping_context_from_encoder(encoder, pb, ox, oy) if mask_sh_toks else (dict(ox), dict(oy))
                )
                ox_for_tgt = dict(ox_ctx)
                oy_for_tgt = dict(oy_ctx)
                if is_equiv_arm and rng.random() < 0.65:
                    sh = sample_buckingham_dim_shift(
                        rng, include_time_scale=preserve_sm, include_shaping=inc_shaping, include_virial=inc_virial
                    )
                    sft_dim_shift = torch.tensor([sh], dtype=torch.float32, device=embed_dev)
                    for idx_c, (k_c, _sym_c, is_s_c) in enumerate(chans_sft):
                        if sh[idx_c] != 0.0:
                            scale_c = math.exp(float(sh[idx_c]))
                            if is_s_c:
                                ox_for_tgt[k_c] = float(ox_ctx[k_c]) * scale_c
                                oy_for_tgt[k_c] = float(oy_ctx[k_c]) * scale_c
                            else:
                                oy_for_tgt[k_c] = float(oy_ctx[k_c]) * scale_c
                prompt = build_v2_ratio_readout_prompt(
                    slot_token,
                    slot_style,
                    v3_clean_names=args.v3_clean_names,
                    include_shaping=inc_shaping,
                    include_virial=inc_virial,
                )
                body = format_v2_ratio_readout_target(
                    ox_for_tgt,
                    oy_for_tgt,
                    v3_clean_names=args.v3_clean_names,
                    include_shaping=inc_shaping,
                    include_virial=inc_virial,
                )
                f_ids, lbls = _build_thinking_sft_example(
                    processor,
                    prompt,
                    f"Reading the {len(chans_sft)} dimensionless plasma channel ratios State Y / State X.",
                    body,
                    BRIEF_STAGE4_SYS,
                    mask_line_prefixes=("kappa(", "delta_bot:") if mask_sh_toks else (),
                )
            else:
                do_readout = use_obs_readout_sft and (rng.random() < 0.53)  # 0.53 * 0.75 ~= 40% overall
                if do_readout:
                    prompt = build_v2_native_readout_prompt(
                        slot_token, slot_style, include_shaping=inc_shaping, include_virial=inc_virial
                    )
                    body = format_v2_readout_target(
                        ox, oy, with_think=False, include_shaping=inc_shaping, include_virial=inc_virial
                    )
                    f_ids, lbls = _build_thinking_sft_example(
                        processor,
                        prompt,
                        f"Reading the {len(chans_sft)} encoded physical channels directly from State X and State Y.",
                        body,
                        BRIEF_STAGE4_SYS,
                    )
                else:
                    prompt = build_v2_native_qa_prompt(
                        rec, slot_token, slot_style, include_shaping=inc_shaping, include_virial=inc_virial
                    )
                    th_txt, ans_txt = _realexp_think_and_answer(rec, ox, oy)
                    f_ids, lbls = _build_thinking_sft_example(processor, prompt, th_txt, ans_txt, BRIEF_STAGE4_SYS)

            f_ids, lbls = f_ids.to(embed_dev), lbls.to(embed_dev)
            lm_emb, ox_hat, oy_hat, lm_obs_xy, aux_diff = encoder(pb, dim_shift=sft_dim_shift)
            spliced = splice_plasma_embeddings(embed_layer, f_ids, lm_emb.to(dtype=embed_dtype), slot_token_id=slot_token_id)
            clear_model_rope_deltas(model)
            lm_loss = model(inputs_embeds=spliced, attention_mask=torch.ones_like(f_ids), labels=lbls).loss

            # Keep per-channel observables & lm_proj aligned during joint SFT (zero drift; masked for real shaping!)
            tx_obs = torch.tensor(
                [_encode_obs_target_vec(ox, include_shaping=inc_shaping, include_virial=inc_virial)],
                dtype=torch.float32,
                device=embed_dev,
            )
            ty_obs = torch.tensor(
                [_encode_obs_target_vec(oy, include_shaping=inc_shaping, include_virial=inc_virial)],
                dtype=torch.float32,
                device=embed_dev,
            )
            mx_obs = torch.tensor(
                [_encode_obs_valid_mask(ox, include_shaping=inc_shaping, include_virial=inc_virial)],
                dtype=torch.float32,
                device=embed_dev,
            )
            my_obs = torch.tensor(
                [_encode_obs_valid_mask(oy, include_shaping=inc_shaping, include_virial=inc_virial)],
                dtype=torch.float32,
                device=embed_dev,
            )
            m_pair = mx_obs * my_obs
            m_xy = torch.stack([m_pair, m_pair], dim=2).reshape(1, -1)
            if is_equiv_arm:
                ratio_tgt, tgt_xy = compute_equivariant_obs_targets(
                    tx_obs,
                    ty_obs,
                    dim_shift=sft_dim_shift,
                    preserve_signed_mean=preserve_sm,
                    include_shaping=inc_shaping,
                    include_virial=inc_virial,
                )
                obs_loss = _masked_smooth_l1(oy_hat, ratio_tgt, m_pair) + _masked_smooth_l1(lm_obs_xy, tgt_xy, m_xy)
                if inc_shaping and equiv_corr:
                    m_dx = mx_obs[:, 11:12]
                    if split_signed and encoder._last_oy_single is not None:
                        m_dy = my_obs[:, 11:12]
                        if float(m_dx.sum().item()) > 0.0:
                            obs_loss = obs_loss + 0.25 * _masked_smooth_l1(ox_hat[:, 11:12], tx_obs[:, 11:12], m_dx)
                        if float(m_dy.sum().item()) > 0.0:
                            obs_loss = obs_loss + 0.25 * _masked_smooth_l1(encoder._last_oy_single[:, 11:12], ty_obs[:, 11:12], m_dy)
                    elif float(m_dx.sum().item()) > 0.0:
                        obs_loss = obs_loss + 0.5 * _masked_smooth_l1(ox_hat[:, 11:12], tx_obs[:, 11:12], m_dx)
            elif is_ratio_arm:
                ratio_tgt = (ty_obs - tx_obs) / obs_sd
                tgt_xy = torch.stack([-0.5 * ratio_tgt, 0.5 * ratio_tgt], dim=2).reshape(1, -1)
                obs_loss = _masked_smooth_l1(oy_hat, ratio_tgt, m_pair) + _masked_smooth_l1(lm_obs_xy, tgt_xy, m_xy)
            else:
                tx_z = (tx_obs - obs_mu) / obs_sd
                ty_z = (ty_obs - obs_mu) / obs_sd
                tgt_xy = torch.stack([tx_z, ty_z], dim=2).reshape(1, -1) if slot_style == "channel_tagged" else torch.cat([tx_z, ty_z], dim=1)
                obs_loss = _masked_smooth_l1(ox_hat, tx_z, mx_obs) + _masked_smooth_l1(oy_hat, ty_z, my_obs) + _masked_smooth_l1(lm_obs_xy, tgt_xy, m_xy)
            if rec["task_id"] in t_idx_map:
                t_i = t_idx_map[rec["task_id"]]
                aux_lbl = torch.tensor([1.0 if rec["answer"] == "X" else 0.0], dtype=torch.float32, device=embed_dev)
                aux_loss = F.binary_cross_entropy_with_logits(aux_diff[:, t_i], aux_lbl)
            else:
                aux_loss = torch.zeros((), dtype=torch.float32, device=embed_dev)
            loss = (lm_loss + 0.25 * obs_loss + 0.15 * aux_loss) / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        gn = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
        opt.step()
        if step == 1 or step % 25 == 0 or step == args.max_steps:
            row = {"step": step, "loss": round(step_loss, 5), "grad_norm": round(gn, 4)}
            history.append(row)
            print(f"V2_SFT_STEP {args.arm} {step}/{args.max_steps}: {json.dumps(row)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out_dir))
    enc_meta = save_v2_encoder(encoder, args.out_dir) if encoder is not None else None
    meta = {
        "schema_version": "hcpa_stage4_v2_train_v1",
        "arm": args.arm,
        "slot_style": slot_style,
        "early_attn_only": early_only,
        "use_obs_readout_sft": use_obs_readout_sft,
        "preserve_signed_mean": bool(encoder is not None and encoder.config.preserve_signed_mean),
        "use_maxwell_2d": bool(encoder is not None and encoder.config.use_maxwell_2d),
        "use_maxwell_2d_v2": bool(encoder is not None and encoder.config.use_maxwell_2d_v2),
        "use_maxwell_2d_v3": bool(encoder is not None and encoder.config.use_maxwell_2d_v3),
        "include_shaping_channels": bool(encoder is not None and encoder.config.include_shaping_channels),
        "include_virial_channels": bool(encoder is not None and encoder.config.include_virial_channels),
        "split_signed_slots": bool(encoder is not None and encoder.config.split_signed_slots),
        "mask_thomson_z_coords": bool(encoder is not None and encoder.config.mask_thomson_z_coords),
        "equivariant_embed_corrected": bool(encoder is not None and encoder.config.equivariant_embed_corrected),
        "mask_real_shaping_labels": mask_real_shaping,
        "n_synth_states": len(synth_states),
        "synth_states_sha256": sha256_file(synth_path) if synth_path is not None else None,
        "v3_clean_names": bool(args.v3_clean_names),
        "matched_enable_thinking": True,
        "wsp_applied": False,
        "train_data_sha256": sha256_file(args.data_dir / "stage4_v2_train.jsonl"),
        "seed": args.seed,
        "max_steps": args.max_steps,
        "grad_accum": args.grad_accum,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_lr": args.lora_lr,
        "encoder_lr": args.encoder_lr,
        "replay_ratio": args.replay_ratio,
        "prewarm": prewarm_report,
        "encoder_meta": enc_meta,
        "adapter_weights_sha256": sha256_file(args.out_dir / "adapter_model.safetensors"),
        "quark_revision": QUARK_REVISION,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (args.out_dir / "stage4_v2_train_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"V2_TRAIN_DONE arm={args.arm} out={args.out_dir} elapsed_s={meta['elapsed_s']}", flush=True)


def _run_eval_native(args: argparse.Namespace) -> None:
    """Evaluate Wave-B2 native checkpoint (`singlepass`, `decoupled_twopass`, `raw_sensor_swap`, `shuffled_sensor`)."""
    t0 = time.perf_counter()
    wanted_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    stage4_v2_data.assert_locked_blind_allowed(wanted_splits, args.confirm_locked_blind)
    assert args.ckpt_dir is not None
    tmeta = json.loads((args.ckpt_dir / "stage4_v2_train_meta.json").read_text(encoding="utf-8"))
    arm = str(tmeta["arm"])
    slot_style = str(tmeta["slot_style"])
    v3_clean_names = bool(tmeta.get("v3_clean_names", False))
    is_text_only = arm == "B2_text_7scalar"
    pass2_lora_dir: Path | None = getattr(args, "pass2_lora_dir", None)
    validate_pass2_lora_eval_args(
        pass2_lora_dir, is_text_only=is_text_only, native_eval_mode=str(args.native_eval_mode)
    )

    split_records = {sp: load_jsonl(args.data_dir / f"stage4_v2_{sp}.jsonl") for sp in wanted_splits}
    split_sha = {sp: sha256_file(args.data_dir / f"stage4_v2_{sp}.jsonl") for sp in wanted_splits}

    base_model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    model = PeftModel.from_pretrained(base_model, str(args.ckpt_dir), adapter_name="default", is_trainable=False)
    pass2_adp_sha: str | None = None
    if pass2_lora_dir is not None:
        pass2_adp_sha = sha256_file(pass2_lora_dir / "adapter_model.safetensors")
        model.load_adapter(str(pass2_lora_dir), adapter_name="pass2_rlvr", is_trainable=False)
        model.set_adapter("default", inference_mode=True)
    model.eval()
    adp_sha = sha256_file(args.ckpt_dir / "adapter_model.safetensors")

    encoder: ChannelTaggedPlasmaEncoder | None = None
    enc_sha: str | None = None
    slot_token, slot_token_id = "", -1
    if not is_text_only:
        # Keep lightweight encoder in FP32 to prevent BF16 scaler-buffer drift; cast only lm_embeds to BF16!
        encoder = load_v2_encoder(args.ckpt_dir, device="cuda", dtype=torch.float32)
        enc_sha = sha256_file(args.ckpt_dir / "stage4_v2_encoder.pt")
        slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)

    split_gens: dict[str, list[GenerationResult]] = {}
    split_preds: dict[str, list[str | None]] = {}
    split_stats: dict[str, dict[str, Any]] = {}
    readout_spearman: dict[str, Any] = {}
    shuffle_audit_by_split: dict[str, Any] = {}
    q_field = str(args.question_field)

    for sp, recs in split_records.items():
        if is_text_only:
            prompts = [
                f"{r['text_7scalar']}\n\n{_resolve_record_question(r, q_field)}\n\n"
                "Reason carefully from tokamak physics and finish with one exact final line: ANSWER: X or ANSWER: Y."
                for r in recs
            ]
            gens = generate_batch_budget_forced_think(
                model, processor, prompts=prompts, think_max_new_tokens=args.think_tokens,
                final_max_new_tokens=args.final_tokens, batch_size=args.batch_size, system_prompt=BRIEF_STAGE4_SYS,
            )
        else:
            assert encoder is not None
            # Prepare sensor records according to eval mode (singlepass, decoupled_twopass, swap/shuffle causal controls)
            sensor_recs = recs
            if args.native_eval_mode in ("raw_sensor_swap", "decoupled_twopass_swap"):
                sensor_recs = [{**r, "state_x": r["state_y"], "state_y": r["state_x"]} for r in recs]
            elif args.native_eval_mode in ("shuffled_sensor", "decoupled_twopass_shuffled"):
                sensor_recs, shuf_audit = build_pair_preserving_shuffled_records(recs, seed=args.seed + len(recs))
                shuffle_audit_by_split[sp] = shuf_audit

            # Encode all continuous plasma embeddings in BF16 cleanly
            enc_use_mx = bool(encoder.config.use_maxwell_2d)
            enc_use_mx_v2 = bool(encoder.config.use_maxwell_2d_v2)
            enc_use_mx_v3 = bool(getattr(encoder.config, "use_maxwell_2d_v3", False))
            enc_inc_sh = bool(encoder.config.include_shaping_channels)
            enc_inc_vir = bool(getattr(encoder.config, "include_virial_channels", False))
            enc_mask_tsz = bool(getattr(encoder.config, "mask_thomson_z_coords", False))
            embeds_all: list[torch.Tensor] = []
            with torch.no_grad():
                for start in range(0, len(sensor_recs), 32):
                    pb = collate_v2_pair_batch(
                        sensor_recs[start : start + 32],
                        use_maxwell_2d=enc_use_mx,
                        use_maxwell_2d_v2=enc_use_mx_v2,
                        use_maxwell_2d_v3=enc_use_mx_v3,
                        include_shaping_channels=enc_inc_sh,
                        include_virial_channels=enc_inc_vir,
                        mask_thomson_z_coords=enc_mask_tsz,
                    ).to("cuda")
                    lm_emb, _, _, _, _ = encoder(pb)
                    lm_emb_bf16 = lm_emb.to(dtype=torch.bfloat16)
                    for b in range(lm_emb_bf16.shape[0]):
                        embeds_all.append(lm_emb_bf16[b].detach())

            if args.native_eval_mode in ("decoupled_twopass", "decoupled_twopass_swap", "decoupled_twopass_shuffled"):
                is_ratio_arm = arm in ("N3_ratio_chtag_twopass", "N5_equivariant_ratio_twopass")
                sys_p2 = CONCISE_NO_LATEX_SYS if args.concise_final else BRIEF_STAGE4_SYS
                # Pass 1: trained Pass-1 adapter transcribes the 12/14/16 continuous channels (zero printed inputs!)
                model.set_adapter("default", inference_mode=True)
                if is_ratio_arm:
                    p1_prompts = [
                        build_v2_ratio_readout_prompt(
                            slot_token,
                            slot_style,
                            v3_clean_names=v3_clean_names,
                            include_shaping=enc_inc_sh,
                            include_virial=enc_inc_vir,
                        )
                        for _ in recs
                    ]
                else:
                    p1_prompts = [
                        build_v2_native_readout_prompt(
                            slot_token, slot_style, include_shaping=enc_inc_sh, include_virial=enc_inc_vir
                        )
                        for _ in recs
                    ]
                p1_gens = generate_batch_spliced_bfthink(
                    model,
                    processor,
                    p1_prompts,
                    embeds_all,
                    slot_token_id=slot_token_id,
                    think_max_new_tokens=256,
                    final_max_new_tokens=256,
                    batch_size=args.batch_size,
                    system_prompt=BRIEF_STAGE4_SYS,
                    force_close_suffix="\n</think>\n",
                    closed_fallback_suffix="",
                    finalize_early_open_think=False,
                )
                # Compute exact Pass-1 decoded observable Spearman rho vs ground truth!
                ch_rho: dict[str, Any] = {}
                if is_ratio_arm:
                    parsed_r = [
                        parse_v2_ratio_readout_text(
                            g.text,
                            v3_clean_names=v3_clean_names,
                            include_shaping=enc_inc_sh,
                            include_virial=enc_inc_vir,
                        )
                        for g in p1_gens
                    ]
                    for key, _sym, is_signed in get_observable_channels(enc_inc_sh, enc_inc_vir):
                        pred_v, true_v = [], []
                        for r, pdict in zip(recs, parsed_r):
                            if key in pdict:
                                tx = compute_true_observables_ex(
                                    r["state_x"], include_shaping=enc_inc_sh, include_virial=enc_inc_vir
                                )[key]
                                ty = compute_true_observables_ex(
                                    r["state_y"], include_shaping=enc_inc_sh, include_virial=enc_inc_vir
                                )[key]
                                pred_v.append(pdict[key])
                                true_v.append((ty - tx) if is_signed else (ty / max(tx, 1e-4)))
                        if len(pred_v) >= 6:
                            rho_val = float(spearmanr(pred_v, true_v).statistic)
                            ch_rho[key] = {"n_parsed": len(pred_v), "spearman_rho": round(rho_val, 4) if math.isfinite(rho_val) else 0.0}
                else:
                    parsed_p1 = [
                        parse_v2_readout_text(g.text, include_shaping=enc_inc_sh, include_virial=enc_inc_vir)
                        for g in p1_gens
                    ]
                    for key, _sym, _is_s in get_observable_channels(enc_inc_sh, enc_inc_vir):
                        pred_v, true_v = [], []
                        for r, pdict in zip(recs, parsed_p1):
                            if key in pdict:
                                tx = compute_true_observables_ex(
                                    r["state_x"], include_shaping=enc_inc_sh, include_virial=enc_inc_vir
                                )[key]
                                ty = compute_true_observables_ex(
                                    r["state_y"], include_shaping=enc_inc_sh, include_virial=enc_inc_vir
                                )[key]
                                pred_v.extend([pdict[key][0], pdict[key][1]])
                                true_v.extend([tx, ty])
                        if len(pred_v) >= 6:
                            rho_val = float(spearmanr(pred_v, true_v).statistic)
                            ch_rho[key] = {"n_parsed": len(pred_v), "spearman_rho": round(rho_val, 4) if math.isfinite(rho_val) else 0.0}
                readout_spearman[sp] = ch_rho

                # Pass 2: either trained Pass-2 RLVR adapter or frozen base Quark (`disable_adapter()`) reasons over Pass-1 channels
                p2_prompts = [build_decoupled_twopass_pass2_prompt(r, g1.text, question_field=q_field) for r, g1 in zip(recs, p1_gens)]
                if pass2_lora_dir is not None:
                    try:
                        model.set_adapter("pass2_rlvr", inference_mode=True)
                        gens = generate_batch_budget_forced_think(
                            model, processor, prompts=p2_prompts, think_max_new_tokens=args.think_tokens,
                            final_max_new_tokens=args.final_tokens, batch_size=args.batch_size, system_prompt=sys_p2,
                        )
                    finally:
                        model.set_adapter("default", inference_mode=True)
                else:
                    with model.disable_adapter():
                        gens = generate_batch_budget_forced_think(
                            model, processor, prompts=p2_prompts, think_max_new_tokens=args.think_tokens,
                            final_max_new_tokens=args.final_tokens, batch_size=args.batch_size, system_prompt=sys_p2,
                        )
                    model.set_adapter("default", inference_mode=True)
            else:
                prompts = [
                    build_v2_native_qa_prompt(
                        r, slot_token, slot_style, question_field=q_field, include_shaping=enc_inc_sh, include_virial=enc_inc_vir
                    )
                    for r in recs
                ]
                gens = generate_batch_spliced_bfthink(
                    model, processor, prompts, embeds_all, slot_token_id=slot_token_id,
                    think_max_new_tokens=args.think_tokens, final_max_new_tokens=args.final_tokens,
                    batch_size=args.batch_size, system_prompt=(CONCISE_NO_LATEX_SYS if args.concise_final else BRIEF_STAGE4_SYS),
                )

        preds = [parse_xy_answer(g.text, require_closed_think=args.require_closed_think) for g in gens]
        st, _ = score_v2_predictions(recs, preds, [g.hit_max_tokens for g in gens], [g.new_tokens for g in gens])
        st["loop_audit"] = audit_repetition_loops_vs_deliberation([g.text for g in gens], [g.hit_max_tokens for g in gens])
        st["n_unclosed_think"] = sum(int(is_unclosed_think(g.text)) for g in gens)
        split_gens[sp], split_preds[sp], split_stats[sp] = gens, preds, st
        print(f"V2_NATIVE_EVAL {arm}/{args.native_eval_mode} {sp}: {json.dumps(st['per_axis'])} cut={st['cutoff_rate']} unclosed={st['n_unclosed_think']}", flush=True)

    tl3_nt: dict[str, Any] | None = None
    tl3_th: dict[str, Any] | None = None
    if args.skip_retention:
        ret, tl = None, None
    elif args.eval_transfer_v3:
        if args.native_eval_mode == "decoupled_twopass" and pass2_lora_dir is not None:
            try:
                model.set_adapter("pass2_rlvr", inference_mode=True)
                tr = eval_transfer_suite_v3(
                    model,
                    processor,
                    args.batch_size,
                    think_max_new_tokens=args.think_tokens,
                    final_max_new_tokens=args.final_tokens,
                )
            finally:
                model.set_adapter("default", inference_mode=True)
        elif args.native_eval_mode == "decoupled_twopass":
            with model.disable_adapter():
                tr = eval_transfer_suite_v3(
                    model,
                    processor,
                    args.batch_size,
                    think_max_new_tokens=args.think_tokens,
                    final_max_new_tokens=args.final_tokens,
                )
            model.set_adapter("default", inference_mode=True)
        else:
            tr = eval_transfer_suite_v3(
                model,
                processor,
                args.batch_size,
                think_max_new_tokens=args.think_tokens,
                final_max_new_tokens=args.final_tokens,
            )
        ret, tl = tr["general_retention"], tr["text_law_v2"]
        tl3_nt, tl3_th = tr["text_law_v3_nothink"], tr["text_law_v3_think"]
    elif args.native_eval_mode == "decoupled_twopass" and pass2_lora_dir is not None:
        try:
            model.set_adapter("pass2_rlvr", inference_mode=True)
            ret, tl = _eval_retention_and_text_law(model, processor, args.batch_size)
        finally:
            model.set_adapter("default", inference_mode=True)
    elif args.native_eval_mode == "decoupled_twopass":
        with model.disable_adapter():
            ret, tl = _eval_retention_and_text_law(model, processor, args.batch_size)
        model.set_adapter("default", inference_mode=True)
    else:
        ret, tl = _eval_retention_and_text_law(model, processor, args.batch_size)
    if ret is not None and tl is not None:
        msg = f"V2_TRANSFER {arm}/{args.native_eval_mode}: ret={ret['hits']}/{ret['n_items']} text_law_v2={tl['pair_hits']}/{tl['n_pairs']}"
        if tl3_nt is not None and tl3_th is not None:
            msg += (
                f" text_law_v3_nothink={tl3_nt['pair_hits']}/{tl3_nt['n_pairs']}"
                f" text_law_v3_think={tl3_th['pair_hits']}/{tl3_th['n_pairs']}"
            )
        print(msg, flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    items_ev = _write_v2_items_and_recount(
        args.out_json, split_records, split_gens, split_preds, split_stats,
        require_closed_think=args.require_closed_think,
    )
    n_unclosed_by_split = {sp: int(st["n_unclosed_think"]) for sp, st in split_stats.items()}
    payload = {
        "schema_version": "hcpa_stage4_v2_native_eval_v1",
        "metadata": {
            "arm": arm,
            "native_eval_mode": args.native_eval_mode,
            "ckpt_dir": str(args.ckpt_dir),
            "adapter_weights_sha256": adp_sha,
            "pass2_lora_dir": str(pass2_lora_dir) if pass2_lora_dir is not None else None,
            "pass2_lora_weights_sha256": pass2_adp_sha,
            "encoder_weights_sha256": enc_sha,
            "data_dir": str(args.data_dir),
            "split_sha256": split_sha,
            "question_field": q_field,
            "confirm_locked_blind": bool(args.confirm_locked_blind),
            "require_closed_think": bool(args.require_closed_think),
            "n_unclosed_think": int(sum(n_unclosed_by_split.values())),
            "n_unclosed_think_by_split": n_unclosed_by_split,
            "shuffle_audit_by_split": shuffle_audit_by_split or None,
            "producer_git_sha": args.producer_git_sha,
            "quark_revision": QUARK_REVISION,
            "use_maxwell_2d": bool(encoder.config.use_maxwell_2d) if encoder is not None else False,
            "use_maxwell_2d_v2": bool(encoder.config.use_maxwell_2d_v2) if encoder is not None else False,
            "use_maxwell_2d_v3": bool(getattr(encoder.config, "use_maxwell_2d_v3", False)) if encoder is not None else False,
            "include_shaping_channels": bool(encoder.config.include_shaping_channels) if encoder is not None else False,
            "include_virial_channels": bool(getattr(encoder.config, "include_virial_channels", False)) if encoder is not None else False,
            "split_signed_slots": bool(getattr(encoder.config, "split_signed_slots", False)) if encoder is not None else False,
            "mask_thomson_z_coords": bool(getattr(encoder.config, "mask_thomson_z_coords", False)) if encoder is not None else False,
            "equivariant_embed_corrected": bool(encoder.config.equivariant_embed_corrected) if encoder is not None else False,
            "mask_real_shaping_labels": bool(tmeta.get("mask_real_shaping_labels", False)),
            "synth_states_sha256": tmeta.get("synth_states_sha256"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "items_evidence": items_ev,
        },
        "readout_pass1_spearman": readout_spearman,
        "splits": split_stats,
        "general_retention": ret,
        "text_law_v2": tl,
        "text_law_v3_nothink": tl3_nt,
        "text_law_v3_think": tl3_th,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"V2_NATIVE_EVAL_SAVED out={args.out_json} recount={items_ev['recount_status']}", flush=True)


def _compute_v2_completion_logprobs(
    model: Any,
    embed_layer: nn.Module,
    prompt_ids: torch.Tensor,
    comp_ids: torch.Tensor,
    plasma_emb: torch.Tensor,
    slot_token_id: int,
) -> torch.Tensor:
    dev = embed_layer.weight.device
    full_ids = torch.cat([prompt_ids, comp_ids], dim=1).to(dev)
    p_len = int(prompt_ids.shape[1])
    c_len = int(comp_ids.shape[1])
    clear_model_rope_deltas(model)
    spliced = splice_plasma_embeddings(
        embed_layer, full_ids, plasma_emb.to(device=dev, dtype=embed_layer.weight.dtype), slot_token_id=slot_token_id
    )
    out = model(inputs_embeds=spliced, attention_mask=torch.ones_like(full_ids), use_cache=False)
    logits = out.logits[0, p_len - 1 : p_len + c_len - 1, :].float()
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(1, comp_ids[0].to(dev).unsqueeze(1)).squeeze(1)


def _run_train_grpo_v2(args: argparse.Namespace) -> None:
    """Isolated single-variable Counterfactual-Pair GRPO/RLVR from a verified v2 native SFT checkpoint."""
    assert args.init_ckpt is not None and args.out_dir is not None
    assert_replay_disjoint_from_text_law()
    t0 = time.perf_counter()
    train_recs = load_jsonl(args.data_dir / "stage4_v2_train.jsonl")
    for r in train_recs:
        if r["task_id"] not in AXIS_REALEXP_TASKS or r["state_x"]["machine"] != "DIII-D" or r["state_y"]["machine"] != "DIII-D":
            raise AssertionError("Non-DIII-D or unseen task leaked into GRPO training!")
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        by_pair[r["pair_id"]].append(r)
    pairs = [v for v in by_pair.values() if len(v) == 2]

    init_meta = json.loads((args.init_ckpt / "stage4_v2_train_meta.json").read_text(encoding="utf-8"))
    arm = str(init_meta["arm"])
    slot_style = str(init_meta["slot_style"])

    base_model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    model = PeftModel.from_pretrained(base_model, str(args.init_ckpt), adapter_name="default", is_trainable=True)
    model.load_adapter(str(args.init_ckpt), adapter_name="ref", is_trainable=False)
    model.set_adapter("default")
    embed_layer = model.get_input_embeddings()
    embed_dev = embed_layer.weight.device
    encoder = load_v2_encoder(args.init_ckpt, device=embed_dev, dtype=torch.float32)
    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad and "ref" not in n] + list(encoder.parameters())
    opt = torch.optim.AdamW(trainable_params, lr=args.grpo_lr, weight_decay=0.01)
    rng = random.Random(args.seed)
    g_size = int(args.group_size)
    base_inner = model.get_base_model()
    history: list[dict[str, Any]] = []

    for step in range(1, args.max_steps + 1):
        rec_a, rec_b = pairs[rng.randrange(len(pairs))]
        model.eval()
        encoder.eval()
        if hasattr(base_inner, "gradient_checkpointing_disable"):
            base_inner.gradient_checkpointing_disable()
        if hasattr(base_inner.config, "use_cache"):
            base_inner.config.use_cache = True
        if hasattr(base_inner.config, "text_config") and hasattr(base_inner.config.text_config, "use_cache"):
            base_inner.config.text_config.use_cache = True

        enc_use_mx = bool(encoder.config.use_maxwell_2d)
        enc_use_mx_v2 = bool(encoder.config.use_maxwell_2d_v2)
        enc_use_mx_v3 = bool(getattr(encoder.config, "use_maxwell_2d_v3", False))
        enc_inc_sh = bool(encoder.config.include_shaping_channels)
        enc_inc_vir = bool(getattr(encoder.config, "include_virial_channels", False))
        enc_mask_tsz = bool(getattr(encoder.config, "mask_thomson_z_coords", False))
        roll_recs = [rec_a] * g_size + [rec_b] * g_size
        roll_prompts = [
            build_v2_native_qa_prompt(r, slot_token, slot_style, include_shaping=enc_inc_sh, include_virial=enc_inc_vir)
            for r in roll_recs
        ]
        with torch.no_grad():
            emb_roll, _, _, _, _ = encoder(
                collate_v2_pair_batch(
                    roll_recs,
                    use_maxwell_2d=enc_use_mx,
                    use_maxwell_2d_v2=enc_use_mx_v2,
                    use_maxwell_2d_v3=enc_use_mx_v3,
                    include_shaping_channels=enc_inc_sh,
                    include_virial_channels=enc_inc_vir,
                    mask_thomson_z_coords=enc_mask_tsz,
                ).to(embed_dev)
            )
            emb_list = [emb_roll[i].detach() for i in range(len(roll_recs))]
        roll_gens = generate_batch_spliced_bfthink(
            model, processor, roll_prompts, emb_list, slot_token_id=slot_token_id,
            think_max_new_tokens=args.grpo_think_tokens, final_max_new_tokens=args.grpo_final_tokens,
            batch_size=len(roll_recs), system_prompt=BRIEF_STAGE4_SYS, temperature=0.7, top_p=0.92, seed=args.seed + step * 101,
        )

        ok_a = [1.0 if (parse_xy_answer(g.text, require_closed_think=False) == rec_a["answer"] and not g.hit_max_tokens) else 0.0 for g in roll_gens[:g_size]]
        ok_b = [1.0 if (parse_xy_answer(g.text, require_closed_think=False) == rec_b["answer"] and not g.hit_max_tokens) else 0.0 for g in roll_gens[g_size:]]
        ma, mb = float(np.mean(ok_a)), float(np.mean(ok_b))

        def _rews(gs: list[GenerationResult], oks: list[float], pmean: float) -> np.ndarray:
            return np.asarray([
                (0.5 if ok > 0.5 else (-0.25 if parse_xy_answer(g.text, require_closed_think=False) is None else 0.0))
                + (-0.25 if g.hit_max_tokens else 0.05) + 1.0 * ok * pmean
                for g, ok in zip(gs, oks)
            ], dtype=np.float64)

        rew_a, rew_b = _rews(roll_gens[:g_size], ok_a, mb), _rews(roll_gens[g_size:], ok_b, ma)
        advs, active = [], []
        for off, rw in ((0, rew_a), (g_size, rew_b)):
            sd = float(np.std(rw))
            if sd > 1e-6:
                na = (rw - float(np.mean(rw))) / (sd + 1e-6)
                for j in range(g_size):
                    advs.append(float(na[j]))
                    active.append(off + j)
            else:
                advs.extend([0.0] * g_size)

        if not active:
            history.append({"step": step, "skipped": True, "ok_a": round(ma, 3), "ok_b": round(mb, 3)})
            continue

        model.train()
        encoder.train()
        if hasattr(base_inner.config, "use_cache"):
            base_inner.config.use_cache = False
        if hasattr(base_inner.config, "text_config") and hasattr(base_inner.config.text_config, "use_cache"):
            base_inner.config.text_config.use_cache = False
        if hasattr(base_inner, "gradient_checkpointing_enable"):
            base_inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        opt.zero_grad(set_to_none=True)
        tot_pg = tot_kl = 0.0
        n_act = 0
        for idx in active:
            comp = list(roll_gens[idx].token_ids)[: args.grpo_think_tokens + args.grpo_final_tokens]
            if len(comp) < 2:
                continue
            r_i = roll_recs[idx]
            p_ids = apply_chat_template_with_slots(processor, roll_prompts[idx], system_prompt=BRIEF_STAGE4_SYS, enable_thinking=True)
            c_ids = torch.tensor([comp], dtype=torch.long)
            with torch.no_grad():
                model.set_adapter("ref")
                ref_e = encoder(
                    collate_v2_pair_batch(
                        [r_i],
                        use_maxwell_2d=enc_use_mx,
                        use_maxwell_2d_v2=enc_use_mx_v2,
                        use_maxwell_2d_v3=enc_use_mx_v3,
                        include_shaping_channels=enc_inc_sh,
                        include_virial_channels=enc_inc_vir,
                        mask_thomson_z_coords=enc_mask_tsz,
                    ).to(embed_dev)
                )[0]
                ref_lp = _compute_v2_completion_logprobs(model, embed_layer, p_ids, c_ids, ref_e, slot_token_id)
            model.set_adapter("default")
            cur_e = encoder(
                collate_v2_pair_batch(
                    [r_i],
                    use_maxwell_2d=enc_use_mx,
                    use_maxwell_2d_v2=enc_use_mx_v2,
                    use_maxwell_2d_v3=enc_use_mx_v3,
                    include_shaping_channels=enc_inc_sh,
                    include_virial_channels=enc_inc_vir,
                    mask_thomson_z_coords=enc_mask_tsz,
                ).to(embed_dev)
            )[0]
            cur_lp = _compute_v2_completion_logprobs(model, embed_layer, p_ids, c_ids, cur_e, slot_token_id)
            ratio = torch.exp((cur_lp - cur_lp.detach()).clamp(-5.0, 5.0))
            pg = -(ratio * float(advs[idx])).mean()
            lr_t = (ref_lp - cur_lp).clamp(-5.0, 5.0)
            kl = (torch.exp(lr_t) - lr_t - 1.0).mean()
            ((pg + args.kl_beta * kl) / float(max(len(active), 1))).backward()
            tot_pg += float(pg.item())
            tot_kl += float(kl.item())
            n_act += 1

        if step % 4 == 0:
            q_txt, th_txt, ans_txt = COMPARATIVE_PHYSICS_REPLAY[rng.randrange(len(COMPARATIVE_PHYSICS_REPLAY))]
            f_ids, lbls = _build_thinking_sft_example(processor, q_txt, th_txt, ans_txt, BRIEF_STAGE4_SYS)
            clear_model_rope_deltas(model)
            (0.25 * model(input_ids=f_ids.to(embed_dev), labels=lbls.to(embed_dev)).loss).backward()

        gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        opt.step()
        row = {"step": step, "ok_a": round(ma, 3), "ok_b": round(mb, 3), "pg": round(tot_pg / max(n_act, 1), 5), "kl": round(tot_kl / max(n_act, 1), 5), "gn": round(gn, 4)}
        history.append(row)
        if step == 1 or step % 5 == 0 or step == args.max_steps:
            print(f"V2_GRPO_STEP {step}/{args.max_steps}: {json.dumps(row)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("default")
    model.save_pretrained(str(args.out_dir), selected_adapters=["default"])
    enc_meta = save_v2_encoder(encoder, args.out_dir)
    meta = {
        "schema_version": "hcpa_stage4_v2_grpo_v1",
        "arm": arm,
        "slot_style": slot_style,
        "init_ckpt": str(args.init_ckpt),
        "seed": args.seed,
        "max_steps": args.max_steps,
        "group_size": g_size,
        "grpo_lr": args.grpo_lr,
        "kl_beta": args.kl_beta,
        "encoder_meta": enc_meta,
        "adapter_weights_sha256": sha256_file(args.out_dir / "adapter_model.safetensors"),
        "quark_revision": QUARK_REVISION,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (args.out_dir / "stage4_v2_train_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"V2_GRPO_DONE out={args.out_dir} elapsed_s={meta['elapsed_s']}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage-4 v2 Quark GPU baselines, Path-B bridges, and native trainer/eval.")
    p.add_argument("--mode", type=str, required=True, choices=["eval_base", "eval_path_b", "train_native", "eval_native", "train_grpo_v2"])
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--quark-dir", type=Path, default=resolve_quark_dir(None))
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--bridge-json", type=Path, default=None)
    p.add_argument("--base-variant", type=str, default=None, choices=["base_plot", "base_raw_text", "base_7scalar_text"])
    p.add_argument(
        "--bridge-variant",
        type=str,
        default=None,
        choices=[
            "text",
            "text_v2",
            "text_v3",
            "manifold",
            "manifold_v2",
            "manifold_v3",
            "shuffled_control",
            "manifold_v2_shuffled",
            "manifold_v2_swap",
            "manifold_v3_shuffled",
            "manifold_v3_swap",
        ],
    )
    p.add_argument(
        "--arm",
        type=str,
        default="N1_chtag_obsread_full",
        choices=[
            "N0_unlabeled_clean",
            "N1_chtag_obsread_full",
            "N2_chtag_obsread_earlyattn",
            "N3_ratio_chtag_twopass",
            "N5_equivariant_ratio_twopass",
            "B2_text_7scalar",
        ],
    )
    p.add_argument(
        "--native-eval-mode",
        type=str,
        default="singlepass",
        choices=[
            "singlepass",
            "decoupled_twopass",
            "decoupled_twopass_swap",
            "decoupled_twopass_shuffled",
            "raw_sensor_swap",
            "shuffled_sensor",
        ],
    )
    p.add_argument("--splits", type=str, default="d3d_val,mast_zeroshot,cross_val")
    p.add_argument("--confirm-locked-blind", action="store_true", default=False)
    p.add_argument("--question-field", type=str, default="question", choices=["question", "question_recall"])
    p.add_argument("--require-closed-think", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-transfer-v3", action="store_true", default=False)
    p.add_argument("--preserve-signed-mean", action="store_true", default=False)
    p.add_argument("--v3-clean-names", action="store_true", default=False)
    p.add_argument("--use-maxwell-2d", action="store_true", default=False)
    p.add_argument("--use-maxwell-2d-v2", action="store_true", default=False)
    p.add_argument("--use-maxwell-2d-v3", action="store_true", default=False)
    p.add_argument("--pass2-lora-dir", type=Path, default=None)
    p.add_argument("--include-shaping-channels", action="store_true", default=False)
    p.add_argument("--include-virial-channels", action="store_true", default=False)
    p.add_argument("--split-signed-slots", action="store_true", default=False)
    p.add_argument("--mask-thomson-z-coords", action="store_true", default=False)
    p.add_argument("--equivariant-embed-corrected", action="store_true", default=False)
    p.add_argument("--mask-real-shaping-labels", action="store_true", default=False)
    p.add_argument("--synth-states-jsonl", type=Path, default=None)
    p.add_argument("--think-tokens", type=int, default=1024)
    p.add_argument("--final-tokens", type=int, default=384)
    p.add_argument("--concise-final", action="store_true", default=False)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mm-batch-size", type=int, default=16)
    p.add_argument("--skip-retention", action="store_true", default=False)
    p.add_argument("--producer-git-sha", type=str, default="UNSET")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--max-steps", type=int, default=260)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--prewarm-steps", type=int, default=250)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-lr", type=float, default=1.2e-4)
    p.add_argument("--encoder-lr", type=float, default=5e-4)
    p.add_argument("--replay-ratio", type=float, default=0.25)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--grpo-lr", type=float, default=1.5e-5)
    p.add_argument("--kl-beta", type=float, default=0.05)
    p.add_argument("--grpo-think-tokens", type=int, default=224)
    p.add_argument("--grpo-final-tokens", type=int, default=64)
    args = p.parse_args()

    if args.mode in ("eval_base", "eval_path_b"):
        assert args.out_json is not None
        _run_eval_base_or_path_b(args)
    elif args.mode == "train_native":
        assert args.out_dir is not None
        _run_train_native(args)
    elif args.mode == "train_grpo_v2":
        _run_train_grpo_v2(args)
    else:
        assert args.out_json is not None
        _run_eval_native(args)


if __name__ == "__main__":
    main()
