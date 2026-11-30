"""Unit & firewall tests for Phase P3 Zero-Forgetting Role-Aware Verifiable Physics RLVR/GRPO."""
from __future__ import annotations

import math
import random

import pytest
import torch

from hcpa.quark_runtime import GenerationResult
from hcpa.stage4_v2_data import AXIS_PROFILE_TASKS, AXIS_UEQ_TASKS, AXIS_UPDE_TASKS
from hcpa.stage4_v2_runner import compute_true_observables_ex, format_v2_ratio_readout_target
from hcpa.stage6_maxwell_physics import generate_tall_fbgs_corpus
from hcpa.stage6_rlvr_grpo import (
    SYNTH_RLVR_TASKS,
    compute_readout_fidelity_reward,
    compute_role_aware_group_advantages,
    find_readout_split_token_index,
    sample_disjoint_synth_rlvr_pair,
)


class _SimpleCharTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(i) for i in ids)


def test_synth_rlvr_tasks_strictly_disjoint_from_heldout_eval_tasks() -> None:
    """Synthetic RLVR task IDs must never overlap U_eq, ProfileMorph, or U_pde eval task IDs."""
    heldout = set(AXIS_UEQ_TASKS) | set(AXIS_PROFILE_TASKS) | set(AXIS_UPDE_TASKS)
    synth_ids = {t[0] for t in SYNTH_RLVR_TASKS}
    assert synth_ids.isdisjoint(heldout)

    states, _ = generate_tall_fbgs_corpus(n_states=8, seed=42)
    rng = random.Random(101)
    r_xy, r_yx = sample_disjoint_synth_rlvr_pair(states, rng, include_shaping=True)
    assert r_xy["pair_id"] == r_yx["pair_id"]
    assert r_xy["answer"] in ("X", "Y") and r_yx["answer"] in ("X", "Y")
    assert r_xy["answer"] != r_yx["answer"]
    assert r_xy["state_x"]["state_id"] == r_yx["state_y"]["state_id"]
    assert r_xy["state_y"]["state_id"] == r_yx["state_x"]["state_id"]

    # Must fail loudly if a real MAST/DIII-D state is injected
    bad_states = [{**states[0], "machine": "MAST"}, {**states[1], "machine": "DIII-D"}]
    with pytest.raises(RuntimeError, match="Non-SYNTH"):
        sample_disjoint_synth_rlvr_pair(bad_states, rng, include_shaping=True)


def test_readout_fidelity_respects_masked_real_shaping_firewall() -> None:
    """Mutating real kappa/delta or predicted kappa/delta must produce bitwise 0.0 change when masked."""
    states, _ = generate_tall_fbgs_corpus(n_states=2, seed=77)
    real_x = {**states[0], "machine": "DIII-D", "targets": {**states[0]["targets"], "kappa": 1.9, "delta": 0.6}}
    real_y = {**states[1], "machine": "DIII-D", "targets": {**states[1]["targets"], "kappa": 1.3, "delta": 0.1}}
    ox_m = compute_true_observables_ex(real_x, include_shaping=True, mask_real_shaping=True)
    oy_m = compute_true_observables_ex(real_y, include_shaping=True, mask_real_shaping=True)
    assert math.isnan(ox_m["kappa"]) and math.isnan(ox_m["delta"])

    ox_fake1 = {**ox_m, "kappa": 1.1, "delta": -0.2}
    oy_fake1 = {**oy_m, "kappa": 2.2, "delta": +0.8}
    ox_fake2 = {**ox_m, "kappa": 2.2, "delta": +0.8}
    oy_fake2 = {**oy_m, "kappa": 1.1, "delta": -0.2}
    txt1 = format_v2_ratio_readout_target(ox_fake1, oy_fake1, include_shaping=True)
    txt2 = format_v2_ratio_readout_target(ox_fake2, oy_fake2, include_shaping=True)

    r1 = compute_readout_fidelity_reward(txt1, ox_m, oy_m, include_shaping=True)
    r2 = compute_readout_fidelity_reward(txt2, ox_m, oy_m, include_shaping=True)
    assert r1 == r2
    assert r1 > 0.96  # all 12 unmasked channels match exact truth!


def test_role_aware_group_advantages_and_split_boundary() -> None:
    """SRPO role-aware rewards separate readout credit, outcome credit, reciprocal pair bonus, and unclosed penalty."""
    states, _ = generate_tall_fbgs_corpus(n_states=2, seed=88)
    ox = compute_true_observables_ex(states[0], include_shaping=True)
    oy = compute_true_observables_ex(states[1], include_shaping=True)
    good_ro = format_v2_ratio_readout_target(ox, oy, include_shaping=True)
    good_ro_yx = format_v2_ratio_readout_target(oy, ox, include_shaping=True)

    rec_xy = {"pair_id": "p1", "task_id": "S1_poloidal_field", "answer": "Y", "state_x": states[0], "state_y": states[1]}
    rec_yx = {"pair_id": "p1", "task_id": "S1_poloidal_field", "answer": "X", "state_x": states[1], "state_y": states[0]}

    # Rollout 0: perfect readout + correct closed answer; Rollout 1: good readout + wrong closed answer;
    # Rollout 2: empty readout + unclosed think (penalized -0.5)
    g_xy = [
        GenerationResult(f"{good_ro}\n\nNow I will apply:\nY > X.\n</think>\n\nANSWER: Y", 60, False, 2, False),
        GenerationResult(f"{good_ro}\n\nNow I will apply:\nX > Y.\n</think>\n\nANSWER: X", 60, False, 2, False),
        GenerationResult("No readout and never closes think ANSWER: Y", 60, True, None, False),
    ]
    g_yx = [
        GenerationResult(f"{good_ro_yx}\n\nNow I will apply:\nX > Y.\n</think>\n\nANSWER: X", 60, False, 2, False),
        GenerationResult(f"{good_ro_yx}\n\nNow I will apply:\nY > X.\n</think>\n\nANSWER: Y", 60, False, 2, False),
        GenerationResult(f"{good_ro_yx}\n\nNow I will apply:\nX > Y.\n</think>\n\nANSWER: X", 60, False, 2, False),
    ]

    info = compute_role_aware_group_advantages(g_xy, g_yx, rec_xy, rec_yx, ox, oy, include_shaping=True)
    assert info["ok_xy"] == pytest.approx(1.0 / 3.0, abs=1e-3)
    assert info["ok_yx"] == pytest.approx(2.0 / 3.0, abs=1e-3)
    assert len(info["active_indices"]) == 6
    # Rollout 0 must have highest reason advantage; Rollout 2 (unclosed) must have lowest!
    assert info["adv_reason"][0] > info["adv_reason"][1] > info["adv_reason"][2]
    # Rollout 1 had accurate readout despite wrong final answer -> strictly higher readout adv than Rollout 2!
    assert info["adv_read"][1] > info["adv_read"][2]

    # Split boundary separates readout prefix from reasoning tail cleanly EVEN WITH prepended `<think>\n`!
    tok = _SimpleCharTok()
    raw_comp = g_xy[0].text
    comp_ids = tok.encode(raw_comp)
    normalized_text = "<think>\n" + raw_comp
    k = find_readout_split_token_index(tok, comp_ids, normalized_text)
    assert "dI_p/dt:" in tok.decode(comp_ids[:k])
    assert tok.decode(comp_ids[k:]).startswith("Now I will apply")
