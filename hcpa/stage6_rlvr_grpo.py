"""Phase P3: Zero-Forgetting Role-Aware Verifiable Physics RLVR/GRPO for Single-Pass Plasma Grounding.

Key scientific & architectural invariants:
  1. Bitwise Zero-Forgetting Guarantee (`TokenMaskState`):
     Starts from a verified Phase P2 `slot_convtail_lora` checkpoint, attaches frozen `"ref"` and
     trainable `"default"` PEFT adapters, and enforces `TokenMaskState` (`slot + conv_tail` prefill-only,
     0.0 delta on all pure-text prompts and all `L=1` decode steps) identically during BOTH rollout
     generation and teacher-forced policy-gradient log-prob evaluation (`mask = [slot_mask(prompt), zeros(comp)]`).
  2. Strict Anti-Leakage Firewalls (enforced even under `python -O`):
     - ZERO real MAST states anywhere in training (`machine == "DIII-D"` for real `RealExp` pairs ONLY).
     - ZERO held-out `U_eq` (`U1..U6`) or `ProfileMorph` (`P1`) equations in training prompts.
     - Optional synthetic verifiable physics pairs drawn strictly from `SYNTH_*` states using 3
       strictly disjoint scaling comparisons (`S1_poloidal_field`, `S2_aspect_ratio`,
       `S3_mag_pressure`) so ALL `U_eq`, `ProfileMorph`, and `U_pde` comparison tasks remain
       100% unseen during RLVR.
     - Fail-closed `--mask-real-shaping-labels`: when active, `R_readout` and auxiliary encoder
       calibration NEVER access real DIII-D/MAST `kappa` or `delta` labels (only `SYNTH_*` states!).
  3. Late-2026 Role-Aware Token Credit Assignment (SRPO / RLVP + Reciprocal Pair Consistency):
     - Splits every completion into Role A (internal `<think>` channel readout lines) and Role B
       (physics reasoning + `</think>` + `ANSWER: X/Y`).
     - Role A tokens receive `0.6 * A_readout + 0.4 * A_outcome` (dense per-channel continuous fidelity
       + downstream outcome signal); Role B tokens receive `1.0 * A_outcome` (strict closed-`</think>`
       verifiable accuracy + reciprocal `(X,Y)/(Y,X)` pair-agreement bonus, penalizing unclosed thoughts).
     - Difficulty-aware zero-std-safe group normalization + clipped PPO/GRPO ratio + KL penalty to
       frozen `"ref"` adapter & `ref_encoder` + auxiliary masked encoder calibration anchor.
  4. Seamless Eval Compatibility:
     Saves standard `adapter_model.safetensors`, `stage4_v2_encoder.pt`, and `stage5_train_meta.json`
     so checkpoints evaluate directly with `python -m hcpa.stage5_lora_null --mode eval` (including
     `singlepass`, `shuffled_sensor`, `question_recall`, and full transfer retention checks!).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel

from hcpa.plasma_encoder import resolve_slot_token, splice_plasma_embeddings
from hcpa.quark_runtime import (
    BUDGET_FORCE_CLOSE_SUFFIX,
    QUARK_REVISION,
    GenerationResult,
    clear_model_rope_deltas,
    generate_batch_budget_forced_think,
    is_unclosed_think,
    load_quark,
    resolve_quark_dir,
    seed_all_rngs,
    sha256_file,
)
from hcpa.stage2_eval import load_jsonl
from hcpa.stage4_encoder import apply_chat_template_with_slots
from hcpa.stage4_eval import BRIEF_STAGE4_SYS
from hcpa.stage4_v2_data import AXIS_REALEXP_TASKS
from hcpa.stage4_v2_runner import (
    CONCISE_NO_LATEX_SYS,
    ChannelTaggedPlasmaEncoder,
    _encode_obs_target_vec,
    _encode_obs_valid_mask,
    _load_verified_synth_states,
    _masked_smooth_l1,
    build_decoupled_twopass_pass2_prompt,
    build_v2_ratio_readout_prompt,
    collate_v2_pair_batch,
    compute_true_observables_ex,
    generate_batch_spliced_bfthink,
    get_observable_channels,
    load_v2_encoder,
    save_v2_encoder,
)
from hcpa.stage5_lora_null import (
    TokenMaskState,
    build_obs_supervision_masks,
    build_obs_supervision_targets,
    build_singlepass_internal_readout_prompt,
    build_slot_token_mask,
    generate_batch_spliced_bfthink_masked,
    parse_singlepass_think_ratios,
    patch_lora_modules_with_token_mask,
    swap_record_xy,
)
from hcpa.train_lora import discover_joint_lora_targets, parse_layer_spec
from hcpa.wordings import parse_xy_answer

# Strictly disjoint synthetic verifiable physics comparisons (ZERO overlap with U1..U6, P1_profile_Wth, or T4/T5 U_pde!).
SYNTH_RLVR_TASKS: tuple[tuple[str, str, float], ...] = (
    (
        "S1_poloidal_field",
        "Compare the characteristic edge poloidal magnetic field scale B_p ~ I_p / a of State X and State Y. "
        "Which state has the larger poloidal magnetic field scale B_p?",
        0.12,
    ),
    (
        "S2_aspect_ratio",
        "Compare the geometric tokamak aspect ratio A = R_0 / a of State X and State Y. "
        "Which state has the larger aspect ratio A?",
        0.08,
    ),
    (
        "S3_mag_pressure",
        "Compare the toroidal magnetic pressure p_B ~ B_T^2 of State X and State Y. "
        "Which state has the higher toroidal magnetic pressure?",
        0.12,
    ),
    (
        "S4_synth_li",
        "Compare the normalized internal inductance l_i (current-profile peaking & Shafranov inductive balance) "
        "of State X and State Y. Which state has the higher internal inductance l_i?",
        0.12,
    ),
    (
        "S5_synth_beta_n",
        "Compare the Troyon-normalized MHD plasma beta_N = beta_t[%] * a * B_T / I_p[MA] of State X and State Y. "
        "Which state has the higher normalized beta_N?",
        0.15,
    ),
    (
        "S6_poloidal_beta_proxy",
        "Compare the poloidal electron beta proxy beta_p_e ~ <n_e*T_e>_prof * a^2 / I_p^2 of State X and State Y. "
        "Which state has the higher poloidal beta proxy?",
        0.18,
    ),
)

_FORBIDDEN_RLVR_TASK_PREFIXES: tuple[str, ...] = (
    "U1_",
    "U2_",
    "U3_",
    "U4_",
    "U5_",
    "U6_",
    "P1_",
    "T4_",
    "T5_",
)

_READOUT_END_MARKERS: tuple[str, ...] = (
    "Now I will apply",
    "Physics comparison:",
    "</think>",
)


def _eval_synth_task_metric(
    task_id: str,
    obs: dict[str, float],
    state: dict[str, Any] | None = None,
) -> float:
    """Compute exact ground-truth scalar for one strictly disjoint synthetic RLVR task."""
    if task_id == "S1_poloidal_field":
        return math.log(max(float(obs["ip_MA"]), 1e-4) / max(float(obs["a_m"]), 1e-4))
    if task_id == "S2_aspect_ratio":
        return math.log(max(float(obs["r0_m"]), 1e-4) / max(float(obs["a_m"]), 1e-4))
    if task_id == "S3_mag_pressure":
        return 2.0 * math.log(max(float(obs["bt_T"]), 1e-4))
    if task_id == "S4_synth_li":
        tgts = (state or {}).get("targets") or {}
        li_val = float(tgts.get("li", obs.get("li_virial", 1.0)))
        return math.log(max(li_val, 1e-4))
    if task_id == "S5_synth_beta_n":
        tgts = (state or {}).get("targets") or {}
        bn_val = float(tgts.get("beta_n", 1.0))
        return math.log(max(bn_val, 1e-4))
    if task_id == "S6_poloidal_beta_proxy":
        ip_d = (state or {}).get("input_physics") or {}
        bp_e = float(ip_d.get("beta_p_e_proxy", 0.0))
        if bp_e <= 0.0:
            bp_e = max(float(obs["pe_mean"]) * (float(obs["a_m"]) ** 2) / max(float(obs["ip_MA"]) ** 2, 1e-4), 1e-4)
        return math.log(max(bp_e, 1e-4))
    raise ValueError(f"Unknown synthetic RLVR task_id={task_id!r}")


def _strip_normalized_think_prefix(text: str) -> str:
    """Strip a single leading `<think>\\n` or `<think>` prepended by `normalize_thinking_decoded_text`."""
    if text.startswith("<think>\n"):
        return text[len("<think>\n") :]
    if text.startswith("<think>"):
        return text[len("<think>") :]
    return text


def sample_disjoint_synth_rlvr_pair(
    synth_states: list[dict[str, Any]],
    rng: random.Random,
    *,
    include_shaping: bool = True,
    include_virial: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample a verified synthetic `(rec_xy, rec_yx)` reciprocal pair with clean margin (zero real tokamak data!)."""
    if len(synth_states) < 2:
        raise ValueError("Need at least 2 verified synthetic states for synthetic RLVR pairs")
    fbgs_idxs = [k for k, s in enumerate(synth_states) if str(s.get("machine", "")).startswith("SYNTH_FBGS")]
    allowed = SYNTH_RLVR_TASKS
    for _ in range(128):
        task_id, q_text, min_gap = allowed[rng.randrange(len(allowed))]
        if any(task_id.startswith(pref) for pref in _FORBIDDEN_RLVR_TASK_PREFIXES):
            raise RuntimeError(f"Forbidden eval task leaked into synthetic RLVR: {task_id!r}")
        if task_id == "S4_synth_li":
            if len(fbgs_idxs) < 2:
                continue
            p_i = rng.randrange(len(fbgs_idxs))
            p_j = (p_i + 1 + rng.randrange(len(fbgs_idxs) - 1)) % len(fbgs_idxs)
            i, j = fbgs_idxs[p_i], fbgs_idxs[p_j]
        else:
            i = rng.randrange(len(synth_states))
            j = (i + 1 + rng.randrange(len(synth_states) - 1)) % len(synth_states)
        sx, sy = synth_states[i], synth_states[j]
        if not (str(sx.get("machine", "")).startswith("SYNTH_") and str(sy.get("machine", "")).startswith("SYNTH_")):
            raise RuntimeError("Non-SYNTH state detected inside sample_disjoint_synth_rlvr_pair!")
        ox = compute_true_observables_ex(
            sx, include_shaping=include_shaping, mask_real_shaping=False, include_virial=include_virial
        )
        oy = compute_true_observables_ex(
            sy, include_shaping=include_shaping, mask_real_shaping=False, include_virial=include_virial
        )
        mx = _eval_synth_task_metric(task_id, ox, sx)
        my = _eval_synth_task_metric(task_id, oy, sy)
        if abs(my - mx) < min_gap:
            continue
        ans_xy = "Y" if my > mx else "X"
        pid = f"synth_rlvr_{task_id}_{i}_{j}"
        rec_xy = {
            "pair_id": pid,
            "member_id": f"{pid}_xy",
            "task_id": task_id,
            "axis": "SYNTH_RLVR",
            "question": q_text,
            "answer": ans_xy,
            "state_x": sx,
            "state_y": sy,
        }
        rec_yx = swap_record_xy(rec_xy)
        rec_yx["member_id"] = f"{pid}_yx"
        return rec_xy, rec_yx
    raise RuntimeError("Failed to sample synthetic RLVR pair with sufficient margin after 128 attempts")


def compute_readout_fidelity_reward(
    text: str,
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    *,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> float:
    """Compute continuous `[0, 1]` internal `<think>` readout fidelity across all unmasked channels."""
    parsed = parse_singlepass_think_ratios(text, include_shaping=include_shaping, include_virial=include_virial)
    chans = get_observable_channels(include_shaping, include_virial)
    scores: list[float] = []
    for key, _sym, is_signed in chans:
        vx = float(obs_x.get(key, float("nan")))
        vy = float(obs_y.get(key, float("nan")))
        if not (math.isfinite(vx) and math.isfinite(vy)):
            # Intentionally masked (e.g., real DIII-D kappa/delta under --mask-real-shaping-labels): zero access!
            continue
        if key not in parsed:
            scores.append(0.0)
            continue
        pv = float(parsed[key])
        if is_signed:
            # Score against exact 2-decimal formatted SFT target diff so canonical targets earn 1.0.
            true_diff = float(f"{vy:+.2f}") - float(f"{vx:+.2f}")
            err = abs(math.asinh(pv) - math.asinh(true_diff))
            scores.append(math.exp(-err / 0.25))
        else:
            if pv <= 0.0:
                scores.append(0.0)
            else:
                # Score against canonical [0.05, 20.0]-clipped .2f readout target so exact outputs earn 1.0.
                true_rat = float(f"{float(np.clip(vy / max(vx, 1e-4), 0.05, 20.0)):.2f}")
                err = abs(math.log(max(pv, 1e-6) / max(true_rat, 1e-6)))
                scores.append(math.exp(-err / 0.15))
    return float(np.mean(scores)) if scores else 0.0


def find_readout_split_token_index(
    tokenizer: Any,
    comp_ids: list[int],
    comp_text: str,
) -> int:
    """Locate the token boundary separating Role A (internal `<think>` channel readout) from Role B (reasoning+verdict)."""
    n_tok = len(comp_ids)
    if n_tok <= 1:
        return n_tok

    # Strip synthetic `<think>\n` prepended by `normalize_thinking_decoded_text` and strip budget-forced close suffix
    # so Role-A marker search stays strictly inside Stage-1 on-policy tokens (never overflowing into Stage 2).
    raw_text = _strip_normalized_think_prefix(comp_text)
    role_text = raw_text
    sfx_pos = -1
    for sfx_m in (BUDGET_FORCE_CLOSE_SUFFIX, _BUDGET_FORCE_CLOSE_PROSE):
        if sfx_m and sfx_m in role_text:
            pos_s = role_text.find(sfx_m)
            sfx_pos = pos_s if sfx_pos < 0 else min(sfx_pos, pos_s)
    if sfx_pos >= 0:
        role_text = role_text[:sfx_pos]

    # Prefer explicit readout-end marker (`Now I will apply`, `Physics comparison:`, `</think>`), else last virial/rate line
    split_char = -1
    for marker in _READOUT_END_MARKERS:
        pos = role_text.find(marker)
        if pos >= 0:
            split_char = pos
            break
    if split_char < 0:
        m_last = None
        for m in re.finditer(r"(?:dI_p/dt|sol_norm|li_vir|I_sol/I_p|l_i_vir)\s*[:(][^\n]*\n?", role_text):
            m_last = m
        if m_last is not None:
            split_char = m_last.end()
    if split_char <= 0:
        if sfx_pos >= 0:
            split_char = max(1, sfx_pos // 2)
        else:
            return min(max(n_tok // 3, 1), n_tok)

    # Exact prefix mapping when tokenizer supports decoding prefixes cleanly (fast binary search!)
    lo, hi = 1, n_tok
    while lo < hi:
        mid = (lo + hi) // 2
        dec = tokenizer.decode(comp_ids[:mid], skip_special_tokens=False)
        if len(dec) < split_char:
            lo = mid + 1
        else:
            hi = mid
    return max(1, min(lo, n_tok))


def load_firewalled_realexp_pairs(data_dir: Path) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Load DIII-D training `RealExp` reciprocal pairs, failing loudly on any task or machine leak."""
    train_recs = load_jsonl(data_dir / "stage4_v2_train.jsonl")
    for r in train_recs:
        if r.get("task_id") not in AXIS_REALEXP_TASKS:
            raise RuntimeError(f"Non-RealExp task leaked into RLVR train_recs: {r.get('task_id')!r}")
        if r["state_x"].get("machine") != "DIII-D" or r["state_y"].get("machine") != "DIII-D":
            raise RuntimeError("Non-DIII-D real state leaked into RLVR training!")
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        by_pair[str(r["pair_id"])].append(r)
    real_pairs = [(members[0], members[1]) for _pid, members in sorted(by_pair.items()) if len(members) == 2]
    if not real_pairs:
        raise RuntimeError("No complete reciprocal RealExp pairs found in stage4_v2_train.jsonl")
    return real_pairs


_BUDGET_FORCE_CLOSE_PROSE: str = BUDGET_FORCE_CLOSE_SUFFIX.split("</think>")[0]


def extract_on_policy_completion_ids(
    g_i: GenerationResult,
    tokenizer: Any,
    *,
    rl_think_tokens: int,
    rl_final_tokens: int,
) -> tuple[list[int], str]:
    """Extract strictly on-policy completion token IDs and text without synthetic harness suffixes."""
    max_comp = int(rl_think_tokens + rl_final_tokens)
    if not g_i.budget_forced and g_i.token_ids:
        return list(g_i.token_ids)[:max_comp], g_i.text

    raw_txt = _strip_normalized_think_prefix(g_i.text)
    if BUDGET_FORCE_CLOSE_SUFFIX in raw_txt:
        pre_txt = raw_txt[: raw_txt.find(BUDGET_FORCE_CLOSE_SUFFIX)]
        return list(tokenizer.encode(pre_txt, add_special_tokens=False))[:rl_think_tokens], pre_txt
    if _BUDGET_FORCE_CLOSE_PROSE and _BUDGET_FORCE_CLOSE_PROSE in raw_txt:
        pre_txt = raw_txt[: raw_txt.find(_BUDGET_FORCE_CLOSE_PROSE)]
        return list(tokenizer.encode(pre_txt, add_special_tokens=False))[:rl_think_tokens], pre_txt
    if g_i.stage1_token_ids is not None:
        s1_ids = list(g_i.stage1_token_ids)[:rl_think_tokens]
        return s1_ids, tokenizer.decode(s1_ids, skip_special_tokens=False)
    if g_i.token_ids:
        s1_ids = list(g_i.token_ids)[:rl_think_tokens]
        return s1_ids, tokenizer.decode(s1_ids, skip_special_tokens=False)
    return list(tokenizer.encode(raw_txt, add_special_tokens=False))[:max_comp], raw_txt


def extract_masked_trajectory_ids(
    g_i: GenerationResult,
    tokenizer: Any,
    *,
    rl_think_tokens: int,
    rl_final_tokens: int,
) -> tuple[list[int], list[float], str]:
    """Extract full `[s1, suffix, s2]` trajectory IDs with pg loss mask `[1..1, 0..0, 1..1]` (`0` on forced suffix)."""
    max_comp = int(rl_think_tokens + rl_final_tokens)
    if g_i.stage1_token_ids is not None:
        s1_ids = list(g_i.stage1_token_ids)[:rl_think_tokens]
        sfx_ids = list(g_i.suffix_token_ids or ())
        s2_ids = list(g_i.stage2_token_ids or ())[:rl_final_tokens]
        comp_ids = s1_ids + sfx_ids + s2_ids
        pg_mask = [1.0] * len(s1_ids) + [0.0] * len(sfx_ids) + [1.0] * len(s2_ids)
        return comp_ids, pg_mask, g_i.text

    if not g_i.budget_forced and g_i.token_ids:
        ids = list(g_i.token_ids)[:max_comp]
        return ids, [1.0] * len(ids), g_i.text

    raw_txt = _strip_normalized_think_prefix(g_i.text)
    for marker in (BUDGET_FORCE_CLOSE_SUFFIX, _BUDGET_FORCE_CLOSE_PROSE):
        if marker and marker in raw_txt:
            pos = raw_txt.find(marker)
            pre_txt = raw_txt[:pos]
            post_txt = raw_txt[pos + len(marker) :]
            s1_ids = list(tokenizer.encode(pre_txt, add_special_tokens=False))[:rl_think_tokens]
            sfx_ids = list(tokenizer.encode(marker, add_special_tokens=False))
            s2_ids = list(tokenizer.encode(post_txt, add_special_tokens=False))[:rl_final_tokens]
            comp_ids = s1_ids + sfx_ids + s2_ids
            pg_mask = [1.0] * len(s1_ids) + [0.0] * len(sfx_ids) + [1.0] * len(s2_ids)
            return comp_ids, pg_mask, g_i.text

    ids = list(g_i.token_ids)[:max_comp] if g_i.token_ids else list(tokenizer.encode(raw_txt, add_special_tokens=False))[:max_comp]
    return ids, [1.0] * len(ids), g_i.text


def compute_role_aware_group_advantages(
    rollouts_xy: list[GenerationResult],
    rollouts_yx: list[GenerationResult],
    rec_xy: dict[str, Any],
    rec_yx: dict[str, Any],
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    *,
    include_shaping: bool = False,
    include_virial: bool = False,
    w_read_self: float = 0.60,
    w_read_outcome: float = 0.40,
    pair_bonus: float = 0.35,
    skip_readout: bool = False,
    use_p5_budget_shaping: bool = False,
    rl_think_tokens: int = 1024,
) -> dict[str, Any]:
    """Compute SRPO/RLVP normalized advantages `(adv_read, adv_reason)` with smooth budget gating."""

    def _score_side(gens: list[GenerationResult], rec: dict[str, Any], ox: dict[str, float], oy: dict[str, float]):
        r_read: list[float] = []
        r_base: list[float] = []
        ok_nat_flags: list[float] = []
        ok_bf_flags: list[float] = []
        pair_w_flags: list[float] = []
        closed_flags: list[float] = []
        for g in gens:
            rr = (
                0.0
                if skip_readout
                else compute_readout_fidelity_reward(
                    g.text, ox, oy, include_shaping=include_shaping, include_virial=include_virial
                )
            )
            pred = parse_xy_answer(g.text, require_closed_think=True)
            naturally_closed = (not is_unclosed_think(g.text)) and (not g.hit_max_tokens) and (not g.budget_forced)
            budget_clean_closed = (not is_unclosed_think(g.text)) and bool(g.budget_forced) and (pred is not None)
            correct_nat = (pred == rec["answer"]) and naturally_closed
            correct_bf = (pred == rec["answer"]) and budget_clean_closed
            if use_p5_budget_shaping:
                n_s1 = (
                    len(g.stage1_token_ids)
                    if g.stage1_token_ids is not None
                    else min(int(g.new_tokens), max(int(rl_think_tokens), 1))
                )
                u_len = float(n_s1) / max(float(rl_think_tokens), 1.0)
                gate = 1.0 / (1.0 + math.exp(min(max(6.0 * (u_len - 0.85), -30.0), 30.0)))
                if correct_nat:
                    rb = 0.65 + 0.35 * gate
                elif correct_bf:
                    rb = 0.25
                elif naturally_closed and (pred is not None):
                    rb = -0.05
                elif budget_clean_closed:
                    rb = -0.35
                else:
                    rb = -0.65
                pw = 1.0 if correct_nat else (0.5 if correct_bf else 0.0)
            else:
                if correct_nat:
                    rb = 1.0
                elif correct_bf:
                    rb = 0.35
                elif naturally_closed and (pred is not None):
                    rb = 0.0
                elif budget_clean_closed:
                    rb = -0.25
                else:
                    rb = -0.60
                pw = 1.0 if correct_nat else 0.0
            r_read.append(rr)
            r_base.append(rb)
            ok_nat_flags.append(1.0 if correct_nat else 0.0)
            ok_bf_flags.append(1.0 if (correct_nat or correct_bf) else 0.0)
            pair_w_flags.append(pw)
            closed_flags.append(1.0 if naturally_closed else 0.0)
        return r_read, r_base, ok_nat_flags, ok_bf_flags, pair_w_flags, closed_flags

    rr_xy, rb_xy, ok_xy, any_xy, pw_xy, cl_xy = _score_side(rollouts_xy, rec_xy, obs_x, obs_y)
    rr_yx, rb_yx, ok_yx, any_yx, pw_yx, cl_yx = _score_side(rollouts_yx, rec_yx, obs_y, obs_x)

    p_xy = float(np.mean(ok_xy)) if ok_xy else 0.0
    p_yx = float(np.mean(ok_yx)) if ok_yx else 0.0
    if use_p5_budget_shaping:
        p_any_xy = float(np.mean(any_xy)) if any_xy else 0.0
        p_any_yx = float(np.mean(any_yx)) if any_yx else 0.0
        ro_xy = [rb + pair_bonus * pw * p_any_yx for rb, pw in zip(rb_xy, pw_xy)]
        ro_yx = [rb + pair_bonus * pw * p_any_xy for rb, pw in zip(rb_yx, pw_yx)]
    else:
        ro_xy = [rb + pair_bonus * ok * p_yx for rb, ok in zip(rb_xy, ok_xy)]
        ro_yx = [rb + pair_bonus * ok * p_xy for rb, ok in zip(rb_yx, ok_yx)]

    def _norm(vals: list[float], closed_f: list[float] | None = None) -> list[float]:
        arr = np.asarray(vals, dtype=np.float64)
        sd = float(np.std(arr))
        if not use_p5_budget_shaping or closed_f is None:
            if sd < 1e-5:
                return [0.0] * len(vals)
            return [float((v - float(np.mean(arr))) / (sd + 1e-4)) for v in arr]
        side_closed = float(np.mean(closed_f)) if closed_f else 0.0
        if side_closed <= 0.0:
            if sd < 1e-5 and float(np.max(np.abs(arr - 0.50))) < 1e-5:
                return [0.0] * len(vals)
            scale = max(sd, 0.50)
            return [float(min(max((v - 0.50) / scale, -0.60), 0.25)) for v in arr]
        if sd < 1e-5:
            return [0.0] * len(vals)
        mean_v = float(np.mean(arr))
        scale = max(sd, 0.35)
        return [float((v - mean_v) / scale) for v in arr]

    ao_xy = _norm(ro_xy, cl_xy)
    ao_yx = _norm(ro_yx, cl_yx)
    adv_reason = list(ao_xy + ao_yx)
    if skip_readout:
        adv_read = [0.0] * len(adv_reason)
    else:
        ar_xy = _norm(rr_xy)
        ar_yx = _norm(rr_yx)
        adv_read = [w_read_self * a_r + w_read_outcome * a_o for a_r, a_o in zip(ar_xy + ar_yx, ao_xy + ao_yx)]
    active_indices = [
        idx
        for idx, (a1, a2) in enumerate(zip(adv_read, adv_reason))
        if (abs(a1) > 1e-6 and not skip_readout) or abs(a2) > 1e-6
    ]
    return {
        "adv_read": adv_read,
        "adv_reason": adv_reason,
        "active_indices": active_indices,
        "mean_readout_reward": round(float(np.mean(rr_xy + rr_yx)), 4),
        "mean_outcome_reward": round(float(np.mean(ro_xy + ro_yx)), 4),
        "ok_xy": round(p_xy, 4),
        "ok_yx": round(p_yx, 4),
        "any_ok_xy": round(float(np.mean(any_xy)) if any_xy else 0.0, 4),
        "any_ok_yx": round(float(np.mean(any_yx)) if any_yx else 0.0, 4),
        "closed_rate": round(float(np.mean(cl_xy + cl_yx)), 4),
    }


def _sampler_matched_logprobs(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Compute exact sampler-matched `log P_{T, top_p}(target | context)` along a `(C, V)` logit tensor."""
    logits_f = logits.float()
    if temperature > 0.0 and abs(float(temperature) - 1.0) > 1e-6:
        logits_f = logits_f / max(float(temperature), 1e-5)
    if 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits_f, dim=-1, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_sorted = (cum_probs - probs) > float(top_p)
        remove_sorted[:, 0] = False
        remove_vocab = torch.zeros_like(remove_sorted, dtype=torch.bool)
        remove_vocab.scatter_(1, sorted_idx, remove_sorted)
        # Keep the sampled token itself in support so target logprobs remain finite under BF16 ties.
        remove_vocab.scatter_(1, target_ids.unsqueeze(1), False)
        logits_f = logits_f.masked_fill(remove_vocab, float("-inf"))
    logp = F.log_softmax(logits_f, dim=-1)
    return logp.gather(1, target_ids.unsqueeze(1)).squeeze(1)


def compute_text_completion_logprobs(
    model: Any,
    prompt_ids: torch.Tensor,
    comp_ids: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Compute per-token log-probabilities over pure-text `comp_ids` given `prompt_ids`."""
    dev = model.get_input_embeddings().weight.device
    p_ids = prompt_ids.to(dev)
    c_ids = comp_ids.to(dev)
    p_len = int(p_ids.shape[1])
    c_len = int(c_ids.shape[1])
    full_ids = torch.cat([p_ids, c_ids], dim=1)
    clear_model_rope_deltas(model)
    out = model(input_ids=full_ids, attention_mask=torch.ones_like(full_ids), use_cache=False)
    logits = out.logits[0, p_len - 1 : p_len + c_len - 1, :]
    return _sampler_matched_logprobs(logits, c_ids[0], temperature=temperature, top_p=top_p)


def _set_rollout_eval_mode(model: Any, base_inner: Any, adapter_name: str) -> None:
    """Switch PEFT adapter to inference mode with KV cache enabled and checkpointing disabled."""
    model.eval()
    model.set_adapter(adapter_name, inference_mode=True)
    if hasattr(base_inner, "gradient_checkpointing_disable"):
        base_inner.gradient_checkpointing_disable()
    if hasattr(base_inner, "disable_input_require_grads"):
        base_inner.disable_input_require_grads()
    if hasattr(base_inner.config, "use_cache"):
        base_inner.config.use_cache = True
    if hasattr(base_inner.config, "text_config") and hasattr(base_inner.config.text_config, "use_cache"):
        base_inner.config.text_config.use_cache = True


def _set_pg_train_mode(model: Any, base_inner: Any) -> None:
    """Enable gradient checkpointing with `use_cache=False` and all dropout modules in eval mode."""
    model.train()
    for mod_d in model.modules():
        if isinstance(mod_d, nn.Dropout):
            mod_d.eval()
    if hasattr(base_inner.config, "use_cache"):
        base_inner.config.use_cache = False
    if hasattr(base_inner.config, "text_config") and hasattr(base_inner.config.text_config, "use_cache"):
        base_inner.config.text_config.use_cache = False
    if hasattr(base_inner, "disable_input_require_grads"):
        base_inner.disable_input_require_grads()
    if hasattr(base_inner, "gradient_checkpointing_enable"):
        base_inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    has_hooks = bool(emb is not None and getattr(emb, "_forward_hooks", None))
    if hasattr(base_inner, "enable_input_require_grads") and not has_hooks:
        base_inner.enable_input_require_grads()


def compute_masked_completion_logprobs(
    model: Any,
    embed_layer: nn.Module,
    prompt_ids: torch.Tensor,
    comp_ids: torch.Tensor,
    plasma_emb: torch.Tensor,
    slot_token_id: int,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Compute per-token log-probabilities over `comp_ids` given spliced `plasma_emb`.

    Callers using `TokenMaskState` MUST wrap BOTH this call and `loss.backward()` inside
    `with mask_state.active_mask(tok_mask):` so prefill and gradient-checkpointing recomputation
    see identical `[slot_mask(prompt), zeros(comp)]` token masks.
    """
    dev = embed_layer.weight.device
    p_ids = prompt_ids.to(dev)
    c_ids = comp_ids.to(dev)
    p_len = int(p_ids.shape[1])
    c_len = int(c_ids.shape[1])
    full_ids = torch.cat([p_ids, c_ids], dim=1)

    spliced = splice_plasma_embeddings(
        embed_layer,
        full_ids,
        plasma_emb.to(device=dev, dtype=embed_layer.weight.dtype),
        slot_token_id=slot_token_id,
    )
    clear_model_rope_deltas(model)
    out = model(inputs_embeds=spliced, attention_mask=torch.ones_like(full_ids), use_cache=False)
    logits = out.logits[0, p_len - 1 : p_len + c_len - 1, :]
    return _sampler_matched_logprobs(logits, c_ids[0], temperature=temperature, top_p=top_p)


def run_train_rlvr_grpo(args: argparse.Namespace) -> dict[str, Any]:
    """Train Zero-Forgetting Role-Aware Physics RLVR/GRPO from a Phase P2 `slot_convtail_lora` checkpoint."""
    t0 = time.perf_counter()
    seed_all_rngs(args.seed)

    if args.init_ckpt is None or args.out_dir is None:
        raise ValueError("--init-ckpt and --out-dir are required")
    tmeta_path = args.init_ckpt / "stage5_train_meta.json"
    if not tmeta_path.exists():
        raise FileNotFoundError(f"Expected Stage-5/P2 metadata at {tmeta_path}")
    init_meta = json.loads(tmeta_path.read_text(encoding="utf-8"))
    null_mode = str(init_meta["null_mode"])
    if null_mode not in ("slot_only_lora", "slot_convtail_lora"):
        raise ValueError(
            f"Phase P3 Zero-Forgetting RLVR requires a token-masked checkpoint (slot_only_lora / slot_convtail_lora), "
            f"got null_mode={null_mode!r}"
        )
    if int(init_meta.get("n_cspd_tokens", 0)) != 0:
        raise ValueError(
            f"Phase P3 RLVR does not support CSPD steering tokens (init_ckpt has n_cspd_tokens={init_meta.get('n_cspd_tokens')})"
        )
    conv_tail = int(init_meta.get("conv_tail", 3 if null_mode == "slot_convtail_lora" else 0))

    # Load and strictly firewall DIII-D training RealExp pairs (zero MAST, zero U_eq/ProfileMorph/U_pde!)
    real_pairs = load_firewalled_realexp_pairs(args.data_dir)

    synth_states = _load_verified_synth_states(args.synth_states_jsonl)
    if args.synth_pair_prob > 0.0 and not synth_states:
        raise ValueError("--synth-pair-prob > 0 requires --synth-states-jsonl")

    base_model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    model = PeftModel.from_pretrained(base_model, str(args.init_ckpt), adapter_name="default", is_trainable=True)
    model.load_adapter(str(args.init_ckpt), adapter_name="ref", is_trainable=False)
    model.set_adapter("default")

    mask_state = TokenMaskState()
    n_masked_mods = patch_lora_modules_with_token_mask(model, mask_state)
    embed_layer = model.get_input_embeddings()
    embed_dev = embed_layer.weight.device
    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)

    encoder = load_v2_encoder(args.init_ckpt, device=embed_dev, dtype=torch.float32)
    ref_encoder = copy.deepcopy(encoder).to(device=embed_dev, dtype=torch.float32)
    ref_encoder.eval()
    for p in ref_encoder.parameters():
        p.requires_grad_(False)

    enc_use_mx = bool(encoder.config.use_maxwell_2d)
    enc_use_mx_v2 = bool(encoder.config.use_maxwell_2d_v2)
    enc_use_mx_v3 = bool(getattr(encoder.config, "use_maxwell_2d_v3", False))
    enc_inc_sh = bool(encoder.config.include_shaping_channels)
    enc_inc_vir = bool(getattr(encoder.config, "include_virial_channels", False))
    enc_mask_tsz = bool(getattr(encoder.config, "mask_thomson_z_coords", False))
    enc_split_sig = bool(getattr(encoder.config, "split_signed_slots", False))
    enc_equiv_corr = bool(encoder.config.equivariant_embed_corrected)
    enc_pres_sm = bool(encoder.config.preserve_signed_mean)
    use_p5_fixes = bool(getattr(args, "p5_rlvr_fixes", False))
    ppo_epochs = max(1, int(getattr(args, "ppo_epochs", 1))) if use_p5_fixes else 1
    eps_low = float(getattr(args, "clip_eps_low", 0.20))
    eps_high = float(getattr(args, "clip_eps_high", 0.28))
    b_norm = float(max(int(args.rl_think_tokens) + int(args.rl_final_tokens), 1))
    group_denom = float(max(2 * int(args.group_size), 1))
    init_mask_sh = bool(init_meta.get("mask_real_shaping_labels", False))
    if init_mask_sh and args.mask_real_shaping_labels is False:
        raise ValueError(
            "Refusing to downgrade mask_real_shaping_labels from True (in init_ckpt) to False!"
        )
    mask_real_shaping = bool(
        args.mask_real_shaping_labels if args.mask_real_shaping_labels is not None else init_mask_sh
    )
    if enc_inc_sh and mask_real_shaping and not synth_states:
        raise ValueError("14-ch checkpoint with mask_real_shaping_labels=True requires --synth-states-jsonl")

    lora_trainable = [
        p for n, p in model.named_parameters() if p.requires_grad and (".ref." not in n and not n.endswith(".ref"))
    ]
    enc_trainable = list(encoder.parameters())
    param_groups = [
        {"params": lora_trainable, "lr": float(args.rl_lora_lr), "weight_decay": 0.01, "base_lr": float(args.rl_lora_lr)},
        {"params": enc_trainable, "lr": float(args.rl_encoder_lr), "weight_decay": 0.01, "base_lr": float(args.rl_encoder_lr)},
    ]
    opt = torch.optim.AdamW(param_groups)
    all_params = lora_trainable + enc_trainable

    rng = random.Random(args.seed)
    base_inner = model.get_base_model()
    g_size = int(args.group_size)
    history: list[dict[str, Any]] = []
    n_updates = 0
    n_skipped = 0

    print(
        f"P3_RLVR_START null_mode={null_mode} conv_tail={conv_tail} masked_mods={n_masked_mods} "
        f"use_mx={enc_use_mx} use_mx_v3={enc_use_mx_v3} inc_sh={enc_inc_sh} inc_vir={enc_inc_vir} mask_real_sh={mask_real_shaping} "
        f"p5={use_p5_fixes} ppo_ep={ppo_epochs} real_pairs={len(real_pairs)} synth_states={len(synth_states)} steps={args.max_steps} G={g_size}",
        flush=True,
    )

    for step in range(1, args.max_steps + 1):
        lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * float(step - 1) / max(float(args.max_steps), 1.0)))
        for pg in opt.param_groups:
            pg["lr"] = float(pg["base_lr"]) * lr_mult

        use_synth = bool(synth_states and rng.random() < float(args.synth_pair_prob))
        if use_synth:
            rec_xy, rec_yx = sample_disjoint_synth_rlvr_pair(
                synth_states, rng, include_shaping=enc_inc_sh, include_virial=enc_inc_vir
            )
        else:
            rec_xy, rec_yx = real_pairs[rng.randrange(len(real_pairs))]

        ox = compute_true_observables_ex(
            rec_xy["state_x"], include_shaping=enc_inc_sh, mask_real_shaping=mask_real_shaping, include_virial=enc_inc_vir
        )
        oy = compute_true_observables_ex(
            rec_xy["state_y"], include_shaping=enc_inc_sh, mask_real_shaping=mask_real_shaping, include_virial=enc_inc_vir
        )

        # 1. Sample 2*G on-policy rollouts (G on (X,Y) + G on (Y,X)) with TokenMaskState prefill-only parity
        _set_rollout_eval_mode(model, base_inner, "default")
        encoder.eval()

        roll_recs = [rec_xy] * g_size + [rec_yx] * g_size
        roll_prompts = [
            build_singlepass_internal_readout_prompt(
                r, slot_token, n_cspd=0, question_field="question", include_shaping=enc_inc_sh, include_virial=enc_inc_vir
            )
            for r in roll_recs
        ]
        with torch.no_grad():
            pb_pair = collate_v2_pair_batch(
                [rec_xy, rec_yx],
                use_maxwell_2d=enc_use_mx,
                use_maxwell_2d_v2=enc_use_mx_v2,
                use_maxwell_2d_v3=enc_use_mx_v3,
                include_shaping_channels=enc_inc_sh,
                include_virial_channels=enc_inc_vir,
                mask_thomson_z_coords=enc_mask_tsz,
            ).to(embed_dev)
            emb_pair, _, _, _, _ = encoder(pb_pair)
            emb_pair_bf16 = emb_pair.to(dtype=torch.bfloat16)
            emb_list = [emb_pair_bf16[0].detach()] * g_size + [emb_pair_bf16[1].detach()] * g_size

        roll_gens = generate_batch_spliced_bfthink_masked(
            model,
            processor,
            roll_prompts,
            emb_list,
            slot_token_id=slot_token_id,
            mask_state=mask_state,
            conv_tail=conv_tail,
            think_max_new_tokens=args.rl_think_tokens,
            final_max_new_tokens=args.rl_final_tokens,
            batch_size=len(roll_recs),
            system_prompt=CONCISE_NO_LATEX_SYS,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed + step * 997,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2. Compute Role-Aware SRPO/RLVP group advantages + reciprocal pair bonus
        adv_info = compute_role_aware_group_advantages(
            roll_gens[:g_size],
            roll_gens[g_size:],
            rec_xy,
            rec_yx,
            ox,
            oy,
            include_shaping=enc_inc_sh,
            include_virial=enc_inc_vir,
            w_read_self=args.w_read_self,
            w_read_outcome=args.w_read_outcome,
            pair_bonus=args.pair_bonus,
            use_p5_budget_shaping=use_p5_fixes,
            rl_think_tokens=int(args.rl_think_tokens),
        )
        active = adv_info["active_indices"]
        if not active:
            n_skipped += 1
            if step == 1 or step % 10 == 0 or step == args.max_steps:
                row = {"step": step, "skipped": True, "task": rec_xy["task_id"], **{k: adv_info[k] for k in ("mean_readout_reward", "mean_outcome_reward", "ok_xy", "ok_yx", "any_ok_xy", "any_ok_yx", "closed_rate")}}
                history.append(row)
                print(f"P3_RLVR_STEP {step}/{args.max_steps}: {json.dumps(row)}", flush=True)
            continue

        # 3. Precompute reference & pi_old logprobs BEFORE PPO update epochs under TokenMaskState parity
        cached_trajs: list[tuple[int, dict[str, Any], dict[str, float], dict[str, float], torch.Tensor, torch.Tensor, torch.Tensor, int, Any, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
        encoder.eval()
        for idx in active:
            if use_p5_fixes:
                comp_list, pg_mask_list, comp_txt = extract_masked_trajectory_ids(
                    roll_gens[idx],
                    processor.tokenizer,
                    rl_think_tokens=int(args.rl_think_tokens),
                    rl_final_tokens=int(args.rl_final_tokens),
                )
            else:
                comp_list, comp_txt = extract_on_policy_completion_ids(
                    roll_gens[idx],
                    processor.tokenizer,
                    rl_think_tokens=int(args.rl_think_tokens),
                    rl_final_tokens=int(args.rl_final_tokens),
                )
                pg_mask_list = [1.0] * len(comp_list)
            if len(comp_list) < 2 or sum(pg_mask_list) < 1.0:
                continue
            r_i = roll_recs[idx]
            is_xy_side = idx < g_size
            ox_i, oy_i = (ox, oy) if is_xy_side else (oy, ox)
            p_ids = apply_chat_template_with_slots(
                processor, roll_prompts[idx], system_prompt=CONCISE_NO_LATEX_SYS, enable_thinking=True
            )
            c_ids = torch.tensor([comp_list], dtype=torch.long)
            split_k = find_readout_split_token_index(processor.tokenizer, comp_list, comp_txt)
            pb_i = collate_v2_pair_batch(
                [r_i],
                use_maxwell_2d=enc_use_mx,
                use_maxwell_2d_v2=enc_use_mx_v2,
                use_maxwell_2d_v3=enc_use_mx_v3,
                include_shaping_channels=enc_inc_sh,
                include_virial_channels=enc_inc_vir,
                mask_thomson_z_coords=enc_mask_tsz,
            ).to(embed_dev)
            slot_m_p = build_slot_token_mask(p_ids.to(embed_dev), slot_token_id=slot_token_id, conv_tail=conv_tail)
            tok_mask_i = torch.cat(
                [slot_m_p, torch.zeros((1, len(comp_list)), dtype=torch.bool, device=embed_dev)],
                dim=1,
            )
            pg_mask_cpu = torch.tensor(pg_mask_list, dtype=torch.float32)
            with torch.no_grad():
                model.set_adapter("ref", inference_mode=True)
                ref_emb = ref_encoder(pb_i)[0].to(dtype=torch.bfloat16)
                with mask_state.active_mask(tok_mask_i):
                    ref_lp_cpu = compute_masked_completion_logprobs(
                        model,
                        embed_layer,
                        p_ids,
                        c_ids,
                        ref_emb,
                        slot_token_id,
                        temperature=(args.temperature if use_p5_fixes else 1.0),
                        top_p=(args.top_p if use_p5_fixes else 1.0),
                    ).detach().cpu()
                old_lp_cpu: torch.Tensor | None = None
                if use_p5_fixes:
                    model.set_adapter("default", inference_mode=True)
                    cur_emb_0 = encoder(pb_i)[0].to(dtype=torch.bfloat16)
                    with mask_state.active_mask(tok_mask_i):
                        old_lp_cpu = compute_masked_completion_logprobs(
                            model,
                            embed_layer,
                            p_ids,
                            c_ids,
                            cur_emb_0,
                            slot_token_id,
                            temperature=args.temperature,
                            top_p=args.top_p,
                        ).detach().cpu()
            cached_trajs.append((idx, r_i, ox_i, oy_i, p_ids, c_ids, pg_mask_cpu, split_k, pb_i, tok_mask_i, ref_lp_cpu, old_lp_cpu))

        tot_pg = 0.0
        tot_kl = 0.0
        tot_obs = 0.0
        tot_clip = 0.0
        n_clip_toks = 0.0
        n_act_used = 0
        gn = 0.0
        step_updated = False
        for _ppo_ep in range(ppo_epochs):
            _set_pg_train_mode(model, base_inner)
            encoder.eval()
            model.set_adapter("default", inference_mode=False)
            opt.zero_grad(set_to_none=True)
            ep_used = 0
            for idx, r_i, ox_i, oy_i, p_ids, c_ids, pg_mask_cpu, split_k, pb_i, tok_mask_i, ref_lp_cpu, old_lp_cpu in cached_trajs:
                pg_mask = pg_mask_cpu.to(embed_dev)
                ref_lp = ref_lp_cpu.to(embed_dev)
                with mask_state.active_mask(tok_mask_i):
                    cur_emb, ox_hat, oy_hat, lm_obs_xy, _ = encoder(pb_i)
                    cur_lp = compute_masked_completion_logprobs(
                        model,
                        embed_layer,
                        p_ids,
                        c_ids,
                        cur_emb.to(dtype=torch.bfloat16),
                        slot_token_id,
                        temperature=(args.temperature if use_p5_fixes else 1.0),
                        top_p=(args.top_p if use_p5_fixes else 1.0),
                    )
                    comp_len = int(c_ids.shape[1])
                    adv_vec = torch.empty(comp_len, dtype=torch.float32, device=embed_dev)
                    adv_vec[:split_k].fill_(float(adv_info["adv_read"][idx]))
                    if split_k < comp_len:
                        adv_vec[split_k:].fill_(float(adv_info["adv_reason"][idx]))

                    if use_p5_fixes and old_lp_cpu is not None:
                        old_lp = old_lp_cpu.to(embed_dev)
                        ratio = torch.exp((cur_lp - old_lp).clamp(-5.0, 5.0))
                        clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
                        surr1 = ratio * adv_vec
                        surr2 = clipped_ratio * adv_vec
                        pg_loss = (-torch.minimum(surr1, surr2) * pg_mask).sum() / b_norm
                        log_r = (ref_lp - cur_lp).clamp(-5.0, 5.0)
                        kl_loss = ((torch.exp(log_r) - log_r - 1.0) * pg_mask).sum() / pg_mask.sum().clamp_min(1.0)
                        tot_clip += float((((ratio > 1.0 + eps_high) | (ratio < 1.0 - eps_low)).float() * pg_mask).sum().item())
                        n_clip_toks += float(pg_mask.sum().item())
                    else:
                        ratio = torch.exp((cur_lp - cur_lp.detach()).clamp(-5.0, 5.0))
                        pg_loss = -(ratio * adv_vec).mean()
                        log_r = (ref_lp - cur_lp).clamp(-5.0, 5.0)
                        kl_loss = (torch.exp(log_r) - log_r - 1.0).mean()

                    # Auxiliary calibration anchor so encoder never drifts (strictly masked for real shaping!)
                    ratio_tgt, tgt_xy = build_obs_supervision_targets(
                        [ox_i],
                        [oy_i],
                        None,
                        preserve_signed_mean=enc_pres_sm,
                        device=embed_dev,
                        include_shaping=enc_inc_sh,
                        include_virial=enc_inc_vir,
                    )
                    mx_obs, m_pair, m_xy = build_obs_supervision_masks(
                        [ox_i],
                        [oy_i],
                        device=embed_dev,
                        include_shaping=enc_inc_sh,
                        include_virial=enc_inc_vir,
                    )
                    obs_loss = _masked_smooth_l1(oy_hat, ratio_tgt, m_pair) + _masked_smooth_l1(lm_obs_xy, tgt_xy, m_xy)
                    if enc_inc_sh and enc_equiv_corr:
                        m_dx = mx_obs[:, 11:12]
                        if float(m_dx.sum().item()) > 0.0:
                            tx_d = torch.tensor(
                                [[_encode_obs_target_vec(ox_i, include_shaping=True, include_virial=enc_inc_vir)[11]]],
                                dtype=torch.float32,
                                device=embed_dev,
                            )
                            obs_loss = obs_loss + (0.25 if enc_split_sig else 0.5) * _masked_smooth_l1(ox_hat[:, 11:12], tx_d, m_dx)
                        if enc_split_sig and encoder._last_oy_single is not None:
                            my_obs_t = torch.tensor(
                                [_encode_obs_valid_mask(oy_i, include_shaping=True, include_virial=enc_inc_vir)],
                                dtype=torch.float32,
                                device=embed_dev,
                            )
                            m_dy = my_obs_t[:, 11:12]
                            if float(m_dy.sum().item()) > 0.0:
                                ty_d = torch.tensor(
                                    [[_encode_obs_target_vec(oy_i, include_shaping=True, include_virial=enc_inc_vir)[11]]],
                                    dtype=torch.float32,
                                    device=embed_dev,
                                )
                                obs_loss = obs_loss + 0.25 * _masked_smooth_l1(encoder._last_oy_single[:, 11:12], ty_d, m_dy)

                    denom_i = group_denom if use_p5_fixes else float(max(len(cached_trajs), 1))
                    loss_i = (pg_loss + float(args.kl_beta) * kl_loss + float(args.obs_anchor_weight) * obs_loss) / denom_i
                    loss_i.backward()

                tot_pg += float(pg_loss.item())
                tot_kl += float(kl_loss.item())
                tot_obs += float(obs_loss.item())
                n_act_used += 1
                ep_used += 1
            if ep_used > 0:
                gn = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
                opt.step()
                step_updated = True
        if step_updated:
            n_updates += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if step == 1 or step % 5 == 0 or step == args.max_steps:
            row = {
                "step": step,
                "task": rec_xy["task_id"],
                "pg": round(tot_pg / max(n_act_used, 1), 4),
                "kl": round(tot_kl / max(n_act_used, 1), 4),
                "obs": round(tot_obs / max(n_act_used, 1), 4),
                "gn": round(gn, 4),
                "clip_frac": round(tot_clip / max(n_clip_toks, 1.0), 4),
                "mean_read": adv_info["mean_readout_reward"],
                "mean_out": adv_info["mean_outcome_reward"],
                "ok_xy": adv_info["ok_xy"],
                "ok_yx": adv_info["ok_yx"],
                "any_ok_xy": adv_info["any_ok_xy"],
                "any_ok_yx": adv_info["any_ok_yx"],
                "closed": adv_info["closed_rate"],
            }
            history.append(row)
            print(f"P3_RLVR_STEP {step}/{args.max_steps}: {json.dumps(row)}", flush=True)

    # Save RLVR checkpoint compatible with `stage5_lora_null --mode eval` (default adapter only!)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("default")
    model.eval()
    encoder.eval()
    model.save_pretrained(str(args.out_dir), selected_adapters=["default"])
    enc_meta = save_v2_encoder(encoder, args.out_dir)
    adp_sha = sha256_file(args.out_dir / "adapter_model.safetensors")

    out_meta = {
        **init_meta,
        "schema_version": "hcpa_phase_p3_rlvr_v2",
        "rlvr_mode": "singlepass",
        "init_ckpt": str(args.init_ckpt),
        "rlvr_applied": True,
        "rlvr_steps": int(args.max_steps),
        "rlvr_updates": n_updates,
        "rlvr_skipped": n_skipped,
        "rl_think_tokens": int(args.rl_think_tokens),
        "rl_final_tokens": int(args.rl_final_tokens),
        "soft_budget_reward": True,
        "use_maxwell_2d_v2": enc_use_mx_v2,
        "use_maxwell_2d_v3": enc_use_mx_v3,
        "include_virial_channels": enc_inc_vir,
        "mask_thomson_z_coords": enc_mask_tsz,
        "p5_rlvr_fixes": use_p5_fixes,
        "ppo_epochs": ppo_epochs,
        "clip_eps_low": eps_low,
        "clip_eps_high": eps_high,
        "group_size": g_size,
        "kl_beta": float(args.kl_beta),
        "obs_anchor_weight": float(args.obs_anchor_weight),
        "synth_pair_prob": float(args.synth_pair_prob),
        "mask_real_shaping_labels": mask_real_shaping,
        "synth_states_sha256": sha256_file(args.synth_states_jsonl) if args.synth_states_jsonl is not None else init_meta.get("synth_states_sha256"),
        "adapter_weights_sha256": adp_sha,
        "encoder_meta": enc_meta,
        "seed": int(args.seed),
        "producer_git_sha": args.producer_git_sha,
        "quark_revision": QUARK_REVISION,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rlvr_history": history,
    }
    (args.out_dir / "stage5_train_meta.json").write_text(
        json.dumps(out_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"P3_RLVR_DONE out={args.out_dir} updates={n_updates}/{args.max_steps} "
        f"adp_sha={adp_sha[:12]} elapsed_s={out_meta['elapsed_s']}",
        flush=True,
    )
    return out_meta


def run_train_twopass_pass2_rlvr_grpo(args: argparse.Namespace) -> dict[str, Any]:
    """Train Pass-2 Reasoning Physics RLVR/GRPO on top of a frozen Pass-1 Two-Pass checkpoint."""
    t0 = time.perf_counter()
    seed_all_rngs(args.seed)
    if args.init_ckpt is None or args.out_dir is None:
        raise ValueError("--init-ckpt and --out-dir are required")

    meta_path = args.init_ckpt / "stage4_v2_train_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Expected Two-Pass training metadata at {meta_path}")
    init_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    arm = str(init_meta.get("arm", ""))
    if arm not in ("N3_ratio_chtag_twopass", "N5_equivariant_ratio_twopass"):
        raise ValueError(f"--rlvr-mode twopass_pass2 requires Two-Pass N3/N5 init_ckpt, got arm={arm!r}")
    slot_style = str(init_meta.get("slot_style", "channel_tagged"))
    v3_clean_names = bool(init_meta.get("v3_clean_names", False))

    real_pairs = load_firewalled_realexp_pairs(args.data_dir)
    synth_states = _load_verified_synth_states(args.synth_states_jsonl)
    if args.synth_pair_prob > 0.0 and not synth_states:
        raise ValueError("--synth-pair-prob > 0 requires --synth-states-jsonl")

    base_model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    target_modules, _ = discover_joint_lora_targets(
        base_model,
        early_attn_layer_ids=parse_layer_spec("0..31"),
        target_vision_proj=False,
        target_mlp=True,
        target_vision_blocks=False,
        include_gdn_gates=True,
    )
    model = PeftModel.from_pretrained(base_model, str(args.init_ckpt), adapter_name="pass1_frozen", is_trainable=False)
    p2_lora_cfg = LoraConfig(
        r=int(args.pass2_lora_rank),
        lora_alpha=int(args.pass2_lora_alpha),
        lora_dropout=0.0,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    model.add_adapter("default", p2_lora_cfg)
    model.set_adapter("default")
    for name, param in model.named_parameters():
        param.requires_grad_(".default." in name or name.endswith(".default"))

    embed_layer = model.get_input_embeddings()
    embed_dev = embed_layer.weight.device
    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)

    encoder = load_v2_encoder(args.init_ckpt, device=embed_dev, dtype=torch.float32)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    enc_use_mx = bool(encoder.config.use_maxwell_2d)
    enc_use_mx_v2 = bool(encoder.config.use_maxwell_2d_v2)
    enc_use_mx_v3 = bool(getattr(encoder.config, "use_maxwell_2d_v3", False))
    enc_inc_sh = bool(encoder.config.include_shaping_channels)
    enc_inc_vir = bool(getattr(encoder.config, "include_virial_channels", False))
    enc_mask_tsz = bool(getattr(encoder.config, "mask_thomson_z_coords", False))
    use_p5_fixes = bool(getattr(args, "p5_rlvr_fixes", False))
    ppo_epochs = max(1, int(getattr(args, "ppo_epochs", 1))) if use_p5_fixes else 1
    eps_low = float(getattr(args, "clip_eps_low", 0.20))
    eps_high = float(getattr(args, "clip_eps_high", 0.28))
    b_norm = float(max(int(args.rl_think_tokens) + int(args.rl_final_tokens), 1))
    group_denom = float(max(2 * int(args.group_size), 1))

    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad and (".default." in n or n.endswith(".default"))]
    if not trainable_params:
        raise RuntimeError("No trainable Pass-2 LoRA parameters found after attaching adapter 'default'!")
    opt = torch.optim.AdamW(
        [{"params": trainable_params, "lr": float(args.rl_lora_lr), "weight_decay": 0.01, "base_lr": float(args.rl_lora_lr)}]
    )

    rng = random.Random(args.seed)
    base_inner = model.get_base_model()
    g_size = int(args.group_size)
    p1_cache: dict[tuple[str, str], str] = {}
    history: list[dict[str, Any]] = []
    n_updates = 0
    n_opt_steps = 0
    n_skipped = 0

    print(
        f"P4_PASS2_RLVR_START arm={arm} use_mx={enc_use_mx} use_mx_v2={enc_use_mx_v2} use_mx_v3={enc_use_mx_v3} "
        f"inc_sh={enc_inc_sh} inc_vir={enc_inc_vir} p5={use_p5_fixes} ppo_ep={ppo_epochs} "
        f"real_pairs={len(real_pairs)} synth_states={len(synth_states)} steps={args.max_steps} G={g_size} "
        f"think={args.rl_think_tokens}+{args.rl_final_tokens}",
        flush=True,
    )

    for step in range(1, args.max_steps + 1):
        lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * float(step - 1) / max(float(args.max_steps), 1.0)))
        for pg in opt.param_groups:
            pg["lr"] = float(pg["base_lr"]) * lr_mult

        use_synth = bool(synth_states and rng.random() < float(args.synth_pair_prob))
        if use_synth:
            rec_xy, rec_yx = sample_disjoint_synth_rlvr_pair(
                synth_states, rng, include_shaping=enc_inc_sh, include_virial=enc_inc_vir
            )
        else:
            rec_xy, rec_yx = real_pairs[rng.randrange(len(real_pairs))]

        # 1. Decode Pass-1 ratio channels once per `(state_x, state_y)` pair under frozen `pass1_frozen` adapter
        missing_members: list[tuple[tuple[str, str], dict[str, Any]]] = []
        for r_m in (rec_xy, rec_yx):
            ck = (str(r_m["state_x"]["state_id"]), str(r_m["state_y"]["state_id"]))
            if ck not in p1_cache and all(k_prev != ck for k_prev, _ in missing_members):
                missing_members.append((ck, r_m))
        if missing_members:
            _set_rollout_eval_mode(model, base_inner, "pass1_frozen")
            p1_prompts = [
                build_v2_ratio_readout_prompt(
                    slot_token,
                    slot_style,
                    v3_clean_names=v3_clean_names,
                    include_shaping=enc_inc_sh,
                    include_virial=enc_inc_vir,
                )
                for _ in missing_members
            ]
            with torch.no_grad():
                pb_m = collate_v2_pair_batch(
                    [r_m for _, r_m in missing_members],
                    use_maxwell_2d=enc_use_mx,
                    use_maxwell_2d_v2=enc_use_mx_v2,
                    use_maxwell_2d_v3=enc_use_mx_v3,
                    include_shaping_channels=enc_inc_sh,
                    include_virial_channels=enc_inc_vir,
                    mask_thomson_z_coords=enc_mask_tsz,
                ).to(embed_dev)
                emb_m = encoder(pb_m)[0].to(dtype=torch.bfloat16)
                emb_m_list = [emb_m[i].detach() for i in range(len(missing_members))]
            p1_gens = generate_batch_spliced_bfthink(
                model,
                processor,
                p1_prompts,
                emb_m_list,
                slot_token_id=slot_token_id,
                think_max_new_tokens=256,
                final_max_new_tokens=256,
                batch_size=len(missing_members),
                system_prompt=BRIEF_STAGE4_SYS,
                force_close_suffix="\n</think>\n",
                closed_fallback_suffix="",
                finalize_early_open_think=False,
            )
            for (ck, _), g1 in zip(missing_members, p1_gens):
                p1_cache[ck] = g1.text

        p1_xy = p1_cache[(str(rec_xy["state_x"]["state_id"]), str(rec_xy["state_y"]["state_id"]))]
        p1_yx = p1_cache[(str(rec_yx["state_x"]["state_id"]), str(rec_yx["state_y"]["state_id"]))]
        p2_xy = build_decoupled_twopass_pass2_prompt(rec_xy, p1_xy, question_field="question")
        p2_yx = build_decoupled_twopass_pass2_prompt(rec_yx, p1_yx, question_field="question")

        # 2. Sample 2*G pure-text Pass-2 rollouts under trainable `default` adapter
        _set_rollout_eval_mode(model, base_inner, "default")
        roll_recs = [rec_xy] * g_size + [rec_yx] * g_size
        roll_prompts = [p2_xy] * g_size + [p2_yx] * g_size
        roll_gens = generate_batch_budget_forced_think(
            model,
            processor,
            prompts=roll_prompts,
            think_max_new_tokens=args.rl_think_tokens,
            final_max_new_tokens=args.rl_final_tokens,
            batch_size=len(roll_prompts),
            system_prompt=CONCISE_NO_LATEX_SYS,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed + step * 997,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        adv_info = compute_role_aware_group_advantages(
            roll_gens[:g_size],
            roll_gens[g_size:],
            rec_xy,
            rec_yx,
            {},
            {},
            include_shaping=enc_inc_sh,
            include_virial=enc_inc_vir,
            pair_bonus=args.pair_bonus,
            skip_readout=True,
            use_p5_budget_shaping=use_p5_fixes,
            rl_think_tokens=int(args.rl_think_tokens),
        )
        active = adv_info["active_indices"]
        if not active:
            n_skipped += 1
            if step == 1 or step % 10 == 0 or step == args.max_steps:
                row = {"step": step, "skipped": True, "task": rec_xy["task_id"], **{k: adv_info[k] for k in ("mean_outcome_reward", "ok_xy", "ok_yx", "any_ok_xy", "any_ok_yx", "closed_rate")}}
                history.append(row)
                print(f"P4_PASS2_RLVR_STEP {step}/{args.max_steps}: {json.dumps(row)}", flush=True)
            continue

        # 3. Precompute reference & old-policy logprobs cleanly BEFORE PPO epochs
        cached_trajs: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int]] = []
        s2_grad_tokens_step = 0
        for idx in active:
            g_i = roll_gens[idx]
            if use_p5_fixes:
                comp_list, pg_mask_list, _ = extract_masked_trajectory_ids(
                    g_i,
                    processor.tokenizer,
                    rl_think_tokens=int(args.rl_think_tokens),
                    rl_final_tokens=int(args.rl_final_tokens),
                )
            else:
                comp_list, _ = extract_on_policy_completion_ids(
                    g_i,
                    processor.tokenizer,
                    rl_think_tokens=int(args.rl_think_tokens),
                    rl_final_tokens=int(args.rl_final_tokens),
                )
                pg_mask_list = [1.0] * len(comp_list)
            if len(comp_list) < 2 or sum(pg_mask_list) < 1.0:
                continue
            p_ids = apply_chat_template_with_slots(
                processor, roll_prompts[idx], system_prompt=CONCISE_NO_LATEX_SYS, enable_thinking=True
            )
            c_ids = torch.tensor([comp_list], dtype=torch.long)
            pg_mask_cpu = torch.tensor(pg_mask_list, dtype=torch.float32)
            s1_l = len(g_i.stage1_token_ids) if g_i.stage1_token_ids is not None else len(comp_list)
            sfx_l = len(g_i.suffix_token_ids or ())
            s2_start = s1_l + sfx_l
            s2_grad_tokens_step += int(round(sum(pg_mask_list[s2_start:])))

            with torch.no_grad():
                with model.disable_adapter():
                    ref_lp_cpu = compute_text_completion_logprobs(
                        model,
                        p_ids,
                        c_ids,
                        temperature=(args.temperature if use_p5_fixes else 1.0),
                        top_p=(args.top_p if use_p5_fixes else 1.0),
                    ).detach().cpu()
                old_lp_cpu: torch.Tensor | None = None
                if use_p5_fixes:
                    model.set_adapter("default", inference_mode=True)
                    old_lp_cpu = compute_text_completion_logprobs(
                        model,
                        p_ids,
                        c_ids,
                        temperature=args.temperature,
                        top_p=args.top_p,
                    ).detach().cpu()
            cached_trajs.append((idx, p_ids, c_ids, pg_mask_cpu, ref_lp_cpu, old_lp_cpu, s2_start))

        tot_pg = 0.0
        tot_kl = 0.0
        tot_clip = 0.0
        n_clip_toks = 0.0
        n_act_used = 0
        gn = 0.0
        step_updated = False

        for _ppo_ep in range(ppo_epochs):
            _set_pg_train_mode(model, base_inner)
            model.set_adapter("default", inference_mode=False)
            for mod_d in model.modules():
                if isinstance(mod_d, nn.Dropout):
                    mod_d.eval()
            opt.zero_grad(set_to_none=True)
            ep_used = 0

            for idx, p_ids, c_ids, pg_mask_cpu, ref_lp_cpu, old_lp_cpu, _s2_start in cached_trajs:
                pg_mask = pg_mask_cpu.to(embed_dev)
                ref_lp = ref_lp_cpu.to(embed_dev)
                cur_lp = compute_text_completion_logprobs(
                    model,
                    p_ids,
                    c_ids,
                    temperature=(args.temperature if use_p5_fixes else 1.0),
                    top_p=(args.top_p if use_p5_fixes else 1.0),
                )
                adv_val = float(adv_info["adv_reason"][idx])
                if use_p5_fixes and old_lp_cpu is not None:
                    old_lp = old_lp_cpu.to(embed_dev)
                    ratio = torch.exp((cur_lp - old_lp).clamp(-5.0, 5.0))
                    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
                    surr1 = ratio * adv_val
                    surr2 = clipped_ratio * adv_val
                    pg_loss = (-torch.minimum(surr1, surr2) * pg_mask).sum() / b_norm
                    log_r = (ref_lp - cur_lp).clamp(-5.0, 5.0)
                    kl_loss = ((torch.exp(log_r) - log_r - 1.0) * pg_mask).sum() / pg_mask.sum().clamp_min(1.0)
                    tot_clip += float((((ratio > 1.0 + eps_high) | (ratio < 1.0 - eps_low)).float() * pg_mask).sum().item())
                    n_clip_toks += float(pg_mask.sum().item())
                    loss_i = (pg_loss + float(args.kl_beta) * kl_loss) / group_denom
                else:
                    ratio = torch.exp((cur_lp - cur_lp.detach()).clamp(-5.0, 5.0))
                    pg_loss = -(ratio * adv_val).mean()
                    log_r = (ref_lp - cur_lp).clamp(-5.0, 5.0)
                    kl_loss = (torch.exp(log_r) - log_r - 1.0).mean()
                    loss_i = (pg_loss + float(args.kl_beta) * kl_loss) / float(max(len(cached_trajs), 1))

                loss_i.backward()
                tot_pg += float(pg_loss.item())
                tot_kl += float(kl_loss.item())
                n_act_used += 1
                ep_used += 1

            if ep_used > 0:
                gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                opt.step()
                n_opt_steps += 1
                step_updated = True

        if step_updated:
            n_updates += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if step == 1 or step % 5 == 0 or step == args.max_steps:
            row = {
                "step": step,
                "task": rec_xy["task_id"],
                "pg": round(tot_pg / max(n_act_used, 1), 4),
                "kl": round(tot_kl / max(n_act_used, 1), 4),
                "gn": round(gn, 4),
                "clip_frac": round(tot_clip / max(n_clip_toks, 1.0), 4),
                "s2_grad_toks": s2_grad_tokens_step,
                "mean_out": adv_info["mean_outcome_reward"],
                "ok_xy": adv_info["ok_xy"],
                "ok_yx": adv_info["ok_yx"],
                "any_ok_xy": adv_info["any_ok_xy"],
                "any_ok_yx": adv_info["any_ok_yx"],
                "closed": adv_info["closed_rate"],
            }
            history.append(row)
            print(f"P4_PASS2_RLVR_STEP {step}/{args.max_steps}: {json.dumps(row)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("default")
    model.eval()
    model.save_pretrained(str(args.out_dir), selected_adapters=["default"])
    adp_path = args.out_dir / "adapter_model.safetensors"
    if not adp_path.exists():
        raise RuntimeError(f"Expected flat adapter weights at {adp_path} after selected_adapters=['default'] save!")
    adp_sha = sha256_file(adp_path)

    out_meta = {
        "schema_version": "hcpa_phase_p5_pass2_rlvr_v2" if use_p5_fixes else "hcpa_phase_p4_pass2_rlvr_v1",
        "rlvr_mode": "twopass_pass2",
        "init_ckpt": str(args.init_ckpt),
        "init_arm": arm,
        "pass2_lora_rank": int(args.pass2_lora_rank),
        "pass2_lora_alpha": int(args.pass2_lora_alpha),
        "rlvr_applied": True,
        "rlvr_steps": int(args.max_steps),
        "rlvr_updates": n_updates,
        "rlvr_opt_steps": n_opt_steps,
        "rlvr_skipped": n_skipped,
        "rl_think_tokens": int(args.rl_think_tokens),
        "rl_final_tokens": int(args.rl_final_tokens),
        "soft_budget_reward": True,
        "p5_rlvr_fixes": use_p5_fixes,
        "ppo_epochs": ppo_epochs,
        "clip_eps_low": eps_low,
        "clip_eps_high": eps_high,
        "group_size": g_size,
        "kl_beta": float(args.kl_beta),
        "synth_pair_prob": float(args.synth_pair_prob),
        "synth_states_sha256": sha256_file(args.synth_states_jsonl) if args.synth_states_jsonl is not None else None,
        "adapter_weights_sha256": adp_sha,
        "seed": int(args.seed),
        "producer_git_sha": args.producer_git_sha,
        "quark_revision": QUARK_REVISION,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rlvr_history": history,
    }
    (args.out_dir / "stage6_pass2_rlvr_meta.json").write_text(
        json.dumps(out_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"P4_PASS2_RLVR_DONE out={args.out_dir} updates={n_updates}/{args.max_steps} "
        f"adp_sha={adp_sha[:12]} elapsed_s={out_meta['elapsed_s']}",
        flush=True,
    )
    return out_meta


def validate_and_resolve_rlvr_cli_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser | None = None,
) -> argparse.Namespace:
    """Validate `--rlvr-mode`-specific CLI options (P420) and fill defaults cleanly."""
    def _fail(msg: str) -> None:
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg)

    args.p5_rlvr_fixes = bool(getattr(args, "p5_rlvr_fixes", False))
    raw_ppo_ep = getattr(args, "ppo_epochs", None)
    raw_c_lo = getattr(args, "clip_eps_low", None)
    raw_c_hi = getattr(args, "clip_eps_high", None)
    if not args.p5_rlvr_fixes:
        bad_p5 = [
            flag
            for flag, is_set in (
                ("--ppo-epochs", raw_ppo_ep is not None and int(raw_ppo_ep) != 1),
                ("--clip-eps-low", raw_c_lo is not None),
                ("--clip-eps-high", raw_c_hi is not None),
            )
            if is_set
        ]
        if bad_p5:
            _fail(f"Option(s) {', '.join(bad_p5)} require --p5-rlvr-fixes")
    args.ppo_epochs = (2 if args.p5_rlvr_fixes else 1) if raw_ppo_ep is None else int(raw_ppo_ep)
    if args.ppo_epochs < 1:
        _fail(f"--ppo-epochs must be >= 1, got {args.ppo_epochs}")
    args.clip_eps_low = 0.20 if raw_c_lo is None else float(raw_c_lo)
    args.clip_eps_high = 0.28 if raw_c_hi is None else float(raw_c_hi)
    if not (0.0 < args.clip_eps_low < 1.0 and 0.0 < args.clip_eps_high < 5.0):
        _fail(f"Invalid clip bounds: eps_low={args.clip_eps_low}, eps_high={args.clip_eps_high}")

    if args.rlvr_mode == "twopass_pass2":
        disallowed = [
            ("--mask-real-shaping-labels", args.mask_real_shaping_labels is not None),
            ("--rl-encoder-lr", args.rl_encoder_lr is not None),
            ("--obs-anchor-weight", args.obs_anchor_weight is not None),
            ("--w-read-self", args.w_read_self is not None),
            ("--w-read-outcome", args.w_read_outcome is not None),
        ]
        bad = [flag for flag, is_set in disallowed if is_set]
        if bad:
            _fail(f"Option(s) {', '.join(bad)} are inapplicable with --rlvr-mode twopass_pass2")
        args.pass2_lora_rank = 16 if args.pass2_lora_rank is None else int(args.pass2_lora_rank)
        args.pass2_lora_alpha = 32 if args.pass2_lora_alpha is None else int(args.pass2_lora_alpha)
        args.rl_encoder_lr = 0.0
        args.obs_anchor_weight = 0.0
        args.w_read_self = 0.0
        args.w_read_outcome = 1.0
    else:
        disallowed_sp = [
            ("--pass2-lora-rank", args.pass2_lora_rank is not None),
            ("--pass2-lora-alpha", args.pass2_lora_alpha is not None),
        ]
        bad_sp = [flag for flag, is_set in disallowed_sp if is_set]
        if bad_sp:
            _fail(f"Option(s) {', '.join(bad_sp)} are inapplicable with --rlvr-mode singlepass")
        args.pass2_lora_rank = 16
        args.pass2_lora_alpha = 32
        args.rl_encoder_lr = 6.0e-5 if args.rl_encoder_lr is None else float(args.rl_encoder_lr)
        args.obs_anchor_weight = 0.25 if args.obs_anchor_weight is None else float(args.obs_anchor_weight)
        args.w_read_self = 0.60 if args.w_read_self is None else float(args.w_read_self)
        args.w_read_outcome = 0.40 if args.w_read_outcome is None else float(args.w_read_outcome)
    return args


def main() -> None:
    p = argparse.ArgumentParser(description="Phase P3/P4/P5 Role-Aware Verifiable Physics RLVR/GRPO.")
    p.add_argument("--rlvr-mode", type=str, default="singlepass", choices=["singlepass", "twopass_pass2"])
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--quark-dir", type=Path, default=resolve_quark_dir(None))
    p.add_argument("--synth-states-jsonl", type=Path, default=None)
    p.add_argument("--mask-real-shaping-labels", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--pass2-lora-rank", type=int, default=None)
    p.add_argument("--pass2-lora-alpha", type=int, default=None)
    p.add_argument("--rl-lora-lr", type=float, default=2.0e-5)
    p.add_argument("--rl-encoder-lr", type=float, default=None)
    p.add_argument("--kl-beta", type=float, default=0.03)
    p.add_argument("--obs-anchor-weight", type=float, default=None)
    p.add_argument("--synth-pair-prob", type=float, default=0.45)
    p.add_argument("--w-read-self", type=float, default=None)
    p.add_argument("--w-read-outcome", type=float, default=None)
    p.add_argument("--pair-bonus", type=float, default=0.35)
    p.add_argument("--rl-think-tokens", type=int, default=1024)
    p.add_argument("--rl-final-tokens", type=int, default=192)
    p.add_argument("--temperature", type=float, default=0.70)
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--p5-rlvr-fixes", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--ppo-epochs", type=int, default=None)
    p.add_argument("--clip-eps-low", type=float, default=None)
    p.add_argument("--clip-eps-high", type=float, default=None)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--producer-git-sha", type=str, default="UNSET")
    args = p.parse_args()
    validate_and_resolve_rlvr_cli_args(args, parser=p)
    if args.rlvr_mode == "twopass_pass2":
        run_train_twopass_pass2_rlvr_grpo(args)
    else:
        run_train_rlvr_grpo(args)


if __name__ == "__main__":
    main()
