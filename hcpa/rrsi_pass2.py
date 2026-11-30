"""RRSI-style Regularized Recursive Self-Improvement for Pass-2 frozen-Quark reasoning harnesses.

Implements the core mechanisms of RRSI (`arXiv:2609.24972`, `google-research/rrsi`) with all
clean-room audit fixes (A2, A3, A6, A11):
  1. Strict out-of-domain evolve set: 12 non-plasma multi-variable classical physics scaling laws
     (3 to 5 competing variables including fractional and high exponents: Poiseuille, Rayleigh,
     Kepler, Stefan-Boltzmann, drag power, acoustic intensity, Reynolds, harmonic string,
     Grashof, Jeans mass, Helmholtz resonator, Ohnesorge) in the exact dimensionless `Y/X`
     interface — ZERO fusion plasma, tokamak, or `{D, E, F, G}` exposure.
  2. Hardened anti-leakage Critic (`critic_screen_harness`): blocks ANY candidate harness
     containing plasma/tokamak/`{D,E,F,G}` terms, physical aliases (resistivity, density limit,
     magnetic field, aspect ratio, minor/major radius, etc.), or hardcoded exponents/equations.
  3. Honest Regularized Selection (`rrsi_select`): enforces honest `per_sample_cutoff_rate`
     (never `p^K`-shrunk `all_cut`), paired-bootstrap noise band when per-pair hit maps are
     available, token-cost rule, and auditable history (`rrsi_history.jsonl`).
  4. Domain-blind Pass-2 breakthroughs (`--mode v3_breakthrough`):
     - **X↔Y symmetrized self-consistency**: evaluates original `(X, Y)` + inverted `(X↔Y)` with
       inverted `1/r` ratios and flips its verdict back to break prompt/label-order asymmetry.
     - **s1-style budget-forced native `<think>`**: enables Quark's native `<think>` circuit with
       `system_prompt=None` and forces a clean neutral `</think>` closing at the think cap.
  5. Explicit-only OOD confirmation (`--eval-ood-transfer` defaults to `False`), aligned with
     `build_pass2_decoupled_prompt` and supporting unpeeked confirmation splits (`--confirm-synth-jsonl`).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hcpa.eval_stage3 import run_length_sorted
from hcpa.physics_laws import HELDOUT_LAWS, OBSERVABLE_NAMES
from hcpa.quark_runtime import (
    GenerationResult,
    generate_batch,
    generate_batch_budget_forced_think,
    load_quark,
    resolve_quark_dir,
)
from hcpa.stage2_eval import (
    CONCISE_SYSTEM_PROMPT,
    build_pass2_decoupled_prompt,
    load_jsonl,
    paired_bootstrap_delta_ci95,
    resolve_default_dataset_dir,
    resolve_default_results_dir,
    score_opposing_and_invariance,
)
from hcpa.wordings import (
    VISUAL_CHANNEL_LEGEND,
    flip_xy_answer,
    format_readout_all7_trace,
    invert_ratio_text_xy,
    parse_xy_answer,
)

# Hardened RRSI Critic denylist (A11): zero plasma/tokamak/{D,E,F,G} terms, zero physical aliases,
# and zero hardcoded classical or plasma exponents/equations.
CRITIC_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    r"\bspitzer\b",
    r"\balfv[eé]n\b",
    r"\bgreenwald\b",
    r"\bcollisional",
    r"\bnu\*|\bν\*",
    r"\btokamak\b",
    r"\bplasma\b",
    r"\bfusion\b",
    r"\bdiii-?d\b",
    r"\bmast\b",
    r"\bbanana\b",
    r"\btrapped[-\s]?electron|\btrapped\b",
    r"\bresistivit|\bconductivit",
    r"\bdensity[\s_-]?limit|\bn_?g\b|\bf_?g\b|\bv_?a\b",
    r"\bmagnetic[\s_-]?field|\btoroidal\b|\bpoloidal\b|\bsafety[\s_-]?factor",
    r"\bminor[\s_-]?radius|\bmajor[\s_-]?radius|\baspect[\s_-]?ratio",
    r"\belectron[\s_-]?density|\belectron[\s_-]?temperature|\bion[\s_-]?mass",
    r"\bcoulomb\b|\bdeuterium\b|\blarmor\b|\bcyclotron\b|\bdebye\b",
    r"\bq_?95\b",
    r"\bn_?e\b",
    r"\bt_?e\b",
    r"\bb_?t\b",
    r"\bi_?p\b",
    r"\befit\b",
    r"\bpoiseuille\b",
    r"\brayleigh\b",
    r"\bgrashof\b",
    r"\bjeans\b",
    r"\bhelmholtz\b",
    r"\bohnesorge\b",
    r"\bstefan[-\s]?boltzmann\b",
    r"\bkepler\b",
    r"\breynolds\b",
    r"\br\^4\b|\bt\^4\b|\b\^\{?-?5/2\}?|\b\^\{?-?3/2\}?|\b\^\{?-?1/2\}?|\bt\^\{?-?2\}?",
)


@dataclass(frozen=True)
class ClassicalScalingLaw:
    """One strictly non-plasma multi-variable power-law for the RRSI evolve split."""

    law_id: str
    display_name: str
    domain: str
    variables: tuple[tuple[str, str, float], ...]  # (symbol, plain name, exact exponent)
    irrelevant_vars: tuple[tuple[str, str], ...]   # (symbol, plain name) distractors (exponent 0)


NON_PLASMA_EVOLVE_LAWS: tuple[ClassicalScalingLaw, ...] = (
    ClassicalScalingLaw(
        law_id="np_poiseuille_flow",
        display_name="laminar volumetric pipe flow rate (Poiseuille flow)",
        domain="fluid_mechanics",
        variables=(
            ("dP", "pressure drop", 1.0),
            ("r", "pipe inner radius", 4.0),
            ("eta", "dynamic viscosity", -1.0),
            ("L", "pipe length", -1.0),
        ),
        irrelevant_vars=(("rho", "fluid mass density"), ("T_wall", "outer wall temperature")),
    ),
    ClassicalScalingLaw(
        law_id="np_rayleigh_number",
        display_name="buoyancy-driven Rayleigh number",
        domain="heat_transfer",
        variables=(
            ("beta", "thermal expansion coefficient", 1.0),
            ("dT", "wall temperature difference", 1.0),
            ("L", "characteristic layer thickness", 3.0),
            ("nu", "kinematic viscosity", -1.0),
            ("alpha", "thermal diffusivity", -1.0),
        ),
        irrelevant_vars=(("P_amb", "ambient pressure"), ("W", "horizontal tank width")),
    ),
    ClassicalScalingLaw(
        law_id="np_kepler_period",
        display_name="Keplerian circular orbital period",
        domain="orbital_mechanics",
        variables=(
            ("R", "orbital semi-major axis", 1.5),
            ("M", "central body mass", -0.5),
        ),
        irrelevant_vars=(("m_sat", "satellite mass"), ("albedo", "surface albedo")),
    ),
    ClassicalScalingLaw(
        law_id="np_blackbody_power",
        display_name="total spherical blackbody radiated power (Stefan-Boltzmann)",
        domain="thermal_radiation",
        variables=(
            ("R", "sphere radius", 2.0),
            ("T", "absolute surface temperature", 4.0),
        ),
        irrelevant_vars=(("M", "sphere mass"), ("v_rot", "rotation speed")),
    ),
    ClassicalScalingLaw(
        law_id="np_drag_power",
        display_name="aerodynamic drag power at fixed drag coefficient",
        domain="aerodynamics",
        variables=(
            ("rho", "air density", 1.0),
            ("A", "frontal cross-sectional area", 1.0),
            ("v", "forward airspeed", 3.0),
        ),
        irrelevant_vars=(("m", "vehicle mass"), ("h", "wheelbase length")),
    ),
    ClassicalScalingLaw(
        law_id="np_acoustic_intensity",
        display_name="plane harmonic acoustic wave intensity",
        domain="acoustics",
        variables=(
            ("rho", "medium density", 1.0),
            ("c", "sound speed", 1.0),
            ("f", "wave frequency", 2.0),
            ("s0", "displacement amplitude", 2.0),
        ),
        irrelevant_vars=(("L_tube", "duct length"), ("P0", "static pressure")),
    ),
    ClassicalScalingLaw(
        law_id="np_reynolds_number",
        display_name="pipe flow Reynolds number",
        domain="fluid_mechanics",
        variables=(
            ("rho", "fluid density", 1.0),
            ("v", "mean flow speed", 1.0),
            ("D", "pipe diameter", 1.0),
            ("mu", "dynamic viscosity", -1.0),
        ),
        irrelevant_vars=(("L", "pipe length"), ("eps_w", "outer paint thickness")),
    ),
    ClassicalScalingLaw(
        law_id="np_harmonic_string_freq",
        display_name="fundamental vibration frequency of a taut uniform string",
        domain="mechanics",
        variables=(
            ("F_T", "string tension", 0.5),
            ("L", "string length", -1.0),
            ("mu_lin", "linear mass density", -0.5),
        ),
        irrelevant_vars=(("A_amp", "pluck amplitude"), ("T_room", "room temperature")),
    ),
    # A11 harder multi-variable & fractional-power dimensionless classical laws (unsaturates evolve suite).
    ClassicalScalingLaw(
        law_id="np_grashof_number",
        display_name="natural-convection Grashof number",
        domain="heat_transfer",
        variables=(
            ("g", "gravitational acceleration", 1.0),
            ("beta", "thermal expansion coefficient", 1.0),
            ("dT", "surface-ambient temperature difference", 1.0),
            ("L", "vertical plate height", 3.0),
            ("nu", "kinematic viscosity", -2.0),
        ),
        irrelevant_vars=(("k_th", "thermal conductivity"), ("W_plate", "plate width")),
    ),
    ClassicalScalingLaw(
        law_id="np_jeans_mass",
        display_name="isothermal gravitational Jeans mass of a neutral ideal gas cloud",
        domain="astrophysics",
        variables=(
            ("T", "gas temperature", 1.5),
            ("rho", "gas mass density", -0.5),
            ("mu_mol", "mean molecular weight", -2.0),
        ),
        irrelevant_vars=(("v_bulk", "bulk drift speed"), ("tau_opt", "optical depth")),
    ),
    ClassicalScalingLaw(
        law_id="np_helmholtz_freq",
        display_name="Helmholtz acoustic cavity resonant frequency",
        domain="acoustics",
        variables=(
            ("c", "sound speed", 1.0),
            ("A_neck", "neck cross-sectional area", 0.5),
            ("V_cav", "cavity volume", -0.5),
            ("L_eff", "effective neck length", -0.5),
        ),
        irrelevant_vars=(("P_ext", "ambient pressure"), ("m_wall", "cavity wall mass")),
    ),
    ClassicalScalingLaw(
        law_id="np_ohnesorge_number",
        display_name="droplet breakup Ohnesorge number",
        domain="fluid_mechanics",
        variables=(
            ("mu", "dynamic viscosity", 1.0),
            ("rho", "liquid density", -0.5),
            ("sigma", "surface tension", -0.5),
            ("L_d", "droplet diameter", -0.5),
        ),
        irrelevant_vars=(("v_drop", "droplet impact speed"), ("T_air", "ambient air temperature")),
    ),
)


@dataclass(frozen=True)
class Pass2Harness:
    """Declarative domain-blind Pass-2 reasoning harness (evolved strictly on non-plasma laws)."""

    harness_id: str
    component: str
    edit_budget: int
    hypothesis: str
    system_prompt: str
    wrapper_template: str
    max_new_tokens: int
    two_stage_formula_recall: bool = False
    formula_recall_prompt: str = ""
    n_samples: int = 1
    temperature: float = 0.0
    top_p: float = 0.9
    enable_thinking: bool = False
    budget_force_think_tokens: int = 0
    final_max_new_tokens: int = 256
    symmetrize_xy: bool = False


def critic_screen_harness(harness: Pass2Harness) -> tuple[bool, list[str]]:
    """RRSI leakage & overfitting Critic: reject any plasma/{D,E,F,G} or hardcoded-law leakage."""
    blob = "\n".join(
        [
            harness.system_prompt,
            harness.wrapper_template,
            harness.formula_recall_prompt,
        ]
    )
    violations: list[str] = []
    for pat in CRITIC_FORBIDDEN_PATTERNS:
        m = re.search(pat, blob, flags=re.IGNORECASE)
        if m:
            violations.append(f"Matched forbidden pattern {pat!r}: {m.group(0)!r}")
    if len(blob) > 3000:
        violations.append(f"Harness prompt bloat exceeds 3000 chars ({len(blob)})")
    return (len(violations) == 0), violations


_flip_xy = flip_xy_answer


def build_non_plasma_evolve_suite(pairs_per_law: int = 8, seed: int = 20261125) -> list[dict[str, Any]]:
    """Generate deterministic opposing multi-variable dimensionless-ratio pairs in non-plasma physics."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for law in NON_PLASMA_EVOLVE_LAWS:
        for k in range(pairs_per_law):
            for _attempt in range(300):
                ratios: dict[str, float] = {}
                signs = [1 if i % 2 == 0 else -1 for i in range(len(law.variables))]
                if k % 2 == 1:
                    signs = [-s for s in signs]
                rng.shuffle(signs)
                log_net = 0.0
                for (sym, _nm, exp), sgn in zip(law.variables, signs):
                    mag = rng.uniform(0.18, 0.72)
                    lr = mag if (sgn * exp > 0) else -mag
                    ratio_val = round(math.exp(lr), 2)
                    ratio_val = min(max(ratio_val, 0.25), 4.0)
                    ratios[sym] = ratio_val
                    log_net += exp * math.log(ratio_val)
                if 0.16 <= abs(log_net) <= 0.85:
                    break
            else:
                raise RuntimeError(f"Failed to sample balanced opposing pair for {law.law_id}")

            for sym, _nm in law.irrelevant_vars:
                ratios[sym] = round(math.exp(rng.uniform(-0.85, 0.85)), 2)

            pair_id = f"rrsi_{law.law_id}_{k:02d}"
            for suffix, flip in (("a", False), ("b", True)):
                cur_ratios = {s: round(1.0 / v, 2) if flip else v for s, v in ratios.items()}
                cur_log_net = sum(exp * math.log(cur_ratios[s]) for s, _nm, exp in law.variables)
                ans = "Y" if cur_log_net > 0.0 else "X"
                ratio_lines = "\n".join(
                    f"{sym}(Y)/{sym}(X) = {cur_ratios[sym]:.2f}x ({nm})"
                    for sym, nm in ([(s, n) for s, n, _ in law.variables] + list(law.irrelevant_vars))
                )
                question_stem = (
                    f"Compare State X and State Y. Which state has the larger {law.display_name}? "
                    "Finish on your final line with exactly: ANSWER: X or ANSWER: Y."
                )
                items.append(
                    {
                        "member_id": f"{pair_id}_{suffix}",
                        "pair_id": pair_id,
                        "pair_kind": "opposing_pair",
                        "law_id": law.law_id,
                        "domain": law.domain,
                        "display_name": law.display_name,
                        "ratio_text": ratio_lines,
                        "question_stem": question_stem,
                        "answer": ans,
                        "true_log_ratio": round(cur_log_net, 4),
                    }
                )
    return items


DEFAULT_PASS2_WRAPPER = (
    "Two unlabeled physical states (State X and State Y, all unmentioned constants equal) "
    "were measured, yielding the following estimated dimensionless magnitude ratios "
    "(State Y divided by State X):\n\n"
    "{ratio_text}\n\n"
    "Using standard textbook physics scaling laws on these ratios, answer the question below:\n"
    "{question_stem}"
)


def build_candidate_harnesses() -> list[Pass2Harness]:
    """Ordered RRSI-v1 candidate sequence."""
    return [
        Pass2Harness(
            harness_id="H0_baseline_768",
            component="baseline",
            edit_budget=0,
            hypothesis="Incumbent Stage-2 Pass-2 baseline (CONCISE_SYSTEM_PROMPT, 768 tokens).",
            system_prompt=CONCISE_SYSTEM_PROMPT,
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=768,
        ),
        Pass2Harness(
            harness_id="H1_budget_1280",
            component="budget",
            edit_budget=1,
            hypothesis="Raising token cap 768->1280 eliminates length cutoffs on 4-5 variable laws.",
            system_prompt=CONCISE_SYSTEM_PROMPT,
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=1280,
        ),
        Pass2Harness(
            harness_id="H2_exponent_table",
            component="system_prompt",
            edit_budget=1,
            hypothesis="Explicit complete exponent list + factor product prevents dropped powers.",
            system_prompt=(
                "Follow this exact 4-step physics scaling procedure concisely:\n"
                "1. Write the complete canonical textbook scaling law with ALL variables, geometric factors, and exact exponents.\n"
                "2. Discard any listed channels that do not appear in that canonical law.\n"
                "3. Compute each included variable's (Y/X)^exponent explicitly and multiply them to obtain the net Y/X ratio.\n"
                "4. If net Y/X > 1 output ANSWER: Y, else ANSWER: X on the final line."
            ),
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=1024,
        ),
        Pass2Harness(
            harness_id="H5_pruned_compact",
            component="pruner",
            edit_budget=1,
            hypothesis="Compact 4-line checklist tests token-cost pruning.",
            system_prompt=(
                "Write 4 short lines: (1) exact full textbook scaling law with all exponents and geometric factors, "
                "(2) relevant (Y/X)^exponent terms (ignore irrelevant channels), (3) numerical product compared to 1, "
                "(4) final line strictly ANSWER: X or ANSWER: Y."
            ),
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=768,
        ),
    ]


def build_self_consistency_candidates() -> list[Pass2Harness]:
    """Domain-general unscripted Pass-2 self-consistency candidates built on H1."""
    return [
        Pass2Harness(
            harness_id="H1_budget_1280",
            component="baseline_v2",
            edit_budget=0,
            hypothesis="RRSI-v1 winner incumbent (unscripted CONCISE_SYSTEM_PROMPT, greedy, 1280 tokens).",
            system_prompt=CONCISE_SYSTEM_PROMPT,
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=1280,
            n_samples=1,
            temperature=0.0,
        ),
        Pass2Harness(
            harness_id="H7_sc3_t035",
            component="self_consistency",
            edit_budget=1,
            hypothesis="MAP-anchored K=3 low-temp (0.35) majority vote suppresses stochastic multi-variable slips.",
            system_prompt=CONCISE_SYSTEM_PROMPT,
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=1280,
            n_samples=3,
            temperature=0.35,
            top_p=0.9,
        ),
        Pass2Harness(
            harness_id="H8_sc5_t045",
            component="self_consistency",
            edit_budget=1,
            hypothesis="MAP-anchored K=5 moderate-temp (0.45) majority vote.",
            system_prompt=CONCISE_SYSTEM_PROMPT,
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=1280,
            n_samples=5,
            temperature=0.45,
            top_p=0.9,
        ),
    ]


def build_native_thinking_candidates() -> list[Pass2Harness]:
    """RRSI-v3 domain-blind candidates: budget-forced native `<think>` + X↔Y symmetrization (A11)."""
    return [
        Pass2Harness(
            harness_id="H7_sc3_t035",
            component="baseline_v3",
            edit_budget=0,
            hypothesis="RRSI-v2 incumbent (MAP-anchored K=3 T=0.35 non-thinking, 1280 tokens).",
            system_prompt=CONCISE_SYSTEM_PROMPT,
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=1280,
            n_samples=3,
            temperature=0.35,
            top_p=0.9,
            enable_thinking=False,
        ),
        Pass2Harness(
            harness_id="H11_sym_sc3_t035",
            component="symmetrized_sc",
            edit_budget=1,
            hypothesis="Domain-blind X<->Y ratio-inversion symmetry voting (orig greedy + inverted greedy + T=0.35 draw) breaks phrasing/label-order ruts.",
            system_prompt=CONCISE_SYSTEM_PROMPT,
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=1280,
            n_samples=3,
            temperature=0.35,
            top_p=0.9,
            enable_thinking=False,
            symmetrize_xy=True,
        ),
        Pass2Harness(
            harness_id="H12_budget_think_1536",
            component="budget_forced_think",
            edit_budget=1,
            hypothesis="Native RL `<think>` with system_prompt=None and domain-blind s1-style </think> closing at 1536+256 tokens eliminates infinite-thought cutoffs while unlocking multi-variable derivations.",
            system_prompt="",
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=1792,
            n_samples=1,
            temperature=0.0,
            enable_thinking=True,
            budget_force_think_tokens=1536,
            final_max_new_tokens=256,
        ),
        Pass2Harness(
            harness_id="H13_budget_think_sym_sc3",
            component="budget_forced_think_sym",
            edit_budget=2,
            hypothesis="Combines budget-forced native `<think>` (1536+256) with domain-blind X<->Y symmetrized 3-pass voting.",
            system_prompt="",
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=1792,
            n_samples=3,
            temperature=0.35,
            top_p=0.9,
            enable_thinking=True,
            budget_force_think_tokens=1536,
            final_max_new_tokens=256,
            symmetrize_xy=True,
        ),
    ]


def build_bfthink512_candidates() -> list[Pass2Harness]:
    """RRSI-v4 candidates: fix H13's 25.5% Stage-2 cutoff by raising final budget to 512 + brief final cue."""
    return [
        Pass2Harness(
            harness_id="H7_sc3_t035",
            component="baseline_v4",
            edit_budget=0,
            hypothesis="RRSI-v2/v3 incumbent (MAP-anchored K=3 T=0.35 non-thinking, 1280 tokens).",
            system_prompt=CONCISE_SYSTEM_PROMPT,
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=1280,
            n_samples=3,
            temperature=0.35,
            top_p=0.9,
            enable_thinking=False,
        ),
        Pass2Harness(
            harness_id="H11_sym_sc3_t035",
            component="symmetrized_sc",
            edit_budget=1,
            hypothesis="Domain-blind X<->Y ratio-inversion symmetry voting (non-thinking, 1280t K=3).",
            system_prompt=CONCISE_SYSTEM_PROMPT,
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=1280,
            n_samples=3,
            temperature=0.35,
            top_p=0.9,
            enable_thinking=False,
            symmetrize_xy=True,
        ),
        Pass2Harness(
            harness_id="H15_bfthink_1536_512_sym_sc3",
            component="budget_forced_think_512",
            edit_budget=2,
            hypothesis="Budget-forced native `<think>` (1536+512) + late-close continuation + X<->Y sym K=3 cuts H13's 25.5% post-</think> cutoff below 5% while retaining 91.7% HCPA.",
            system_prompt="",
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=2048,
            n_samples=3,
            temperature=0.35,
            top_p=0.9,
            enable_thinking=True,
            budget_force_think_tokens=1536,
            final_max_new_tokens=512,
            symmetrize_xy=True,
        ),
        Pass2Harness(
            harness_id="H16_bfthink_concise_sym_sc3",
            component="budget_forced_think_concise",
            edit_budget=2,
            hypothesis="Domain-blind brief-final system prompt paired with 1536+512 budget-forced `<think>` + X<->Y sym K=3 eliminates verbose post-</think> recaps.",
            system_prompt="After thinking, write a concise summary of at most 4 short lines ending with the required final ANSWER line.",
            wrapper_template=DEFAULT_PASS2_WRAPPER,
            max_new_tokens=2048,
            n_samples=3,
            temperature=0.35,
            top_p=0.9,
            enable_thinking=True,
            budget_force_think_tokens=1536,
            final_max_new_tokens=512,
            symmetrize_xy=True,
        ),
    ]


def rrsi_select(
    incumbent_score: float,
    incumbent_tokens: float,
    candidate_score: float,
    candidate_tokens: float,
    candidate_cutoff: float,
    noise_band: float = 0.025,
    token_cost_per_1k: float = 0.015,
    max_cutoff: float = 0.05,
    incumbent_pair_hits: dict[str, int] | None = None,
    candidate_pair_hits: dict[str, int] | None = None,
) -> tuple[bool, str]:
    """Exact RRSI selection rule: non-compensatory per-sample cutoff guard + paired bootstrap + cost rule."""
    if candidate_cutoff > max_cutoff:
        return False, f"REJECTED_GUARD: per_sample_cutoff={candidate_cutoff:.3f} > {max_cutoff:.3f}"
    delta_score = candidate_score - incumbent_score
    delta_tok_k = (candidate_tokens - incumbent_tokens) / 1000.0
    cost_adjusted_gain = delta_score - token_cost_per_1k * max(0.0, delta_tok_k)

    # Optional paired-bootstrap significance check across opposing pairs (A11).
    boot_note = ""
    if incumbent_pair_hits is not None and candidate_pair_hits is not None:
        ci = paired_bootstrap_delta_ci95(candidate_pair_hits, incumbent_pair_hits, seed=20261125)
        boot_note = f", boot_ci95=[{ci['ci95_low']:+.4f}, {ci['ci95_high']:+.4f}]"
        if delta_score >= noise_band and ci["ci95_low"] <= -0.005:
            return False, (
                f"REJECTED_BOOT: delta_score={delta_score:+.4f} not robust under paired bootstrap{boot_note}"
            )

    if abs(delta_score) < noise_band:
        if candidate_tokens < incumbent_tokens * 0.85 and delta_score >= -0.005:
            return True, (
                f"ACCEPTED_PRUNE: within noise band ({delta_score:+.4f}), cut tokens "
                f"{incumbent_tokens:.1f} -> {candidate_tokens:.1f}{boot_note}"
            )
        return False, f"REJECTED_NOISE: delta_score={delta_score:+.4f} within noise_band={noise_band:.3f}{boot_note}"
    if cost_adjusted_gain >= noise_band:
        return True, (
            f"ACCEPTED_GAIN: delta_score={delta_score:+.4f}, cost_adj={cost_adjusted_gain:+.4f}, "
            f"tokens={incumbent_tokens:.1f}->{candidate_tokens:.1f}{boot_note}"
        )
    return False, (
        f"REJECTED_COST: delta_score={delta_score:+.4f}, cost_adj={cost_adjusted_gain:+.4f} < {noise_band:.3f}{boot_note}"
    )


def evaluate_harness_on_items(
    model: Any,
    processor: Any,
    harness: Pass2Harness,
    items: list[dict[str, Any]],
    batch_size: int = 72,
    use_canonical_ood_wrapper: bool = False,
) -> tuple[dict[str, Any], list[str], dict[str, int]]:
    """Run one frozen-Quark Pass-2 harness over dimensionless-ratio items with honest per-sample cutoffs."""
    if harness.n_samples > 1 and harness.temperature <= 0.0 and not harness.symmetrize_xy:
        raise ValueError(f"Harness {harness.harness_id}: n_samples={harness.n_samples} requires temperature > 0.0")

    t0 = time.perf_counter()
    use_bf_think = harness.budget_force_think_tokens > 0
    require_closed_think = bool(harness.enable_thinking or use_bf_think)
    sys_prompt = (harness.system_prompt or None) if not require_closed_think else (harness.system_prompt or None)
    sort_keys = [(str(it["law_id"]),) for it in items]

    def _format_prompts(invert: bool = False) -> list[str]:
        out_p: list[str] = []
        for it in items:
            rt = invert_ratio_text_xy(it["ratio_text"]) if invert else it["ratio_text"]
            if use_canonical_ood_wrapper and "prompt" in it:
                out_p.append(build_pass2_decoupled_prompt(it["prompt"], rt))
            else:
                out_p.append(
                    harness.wrapper_template.format(
                        ratio_text=rt,
                        question_stem=it["question_stem"],
                    )
                )
        return out_p

    def _decode(prompts: list[str], temperature: float, top_p: float, seed: int | None) -> list[GenerationResult]:
        def _inner(sp: list[str]) -> list[GenerationResult]:
            if use_bf_think:
                return generate_batch_budget_forced_think(
                    model,
                    processor,
                    sp,
                    think_max_new_tokens=harness.budget_force_think_tokens,
                    final_max_new_tokens=harness.final_max_new_tokens,
                    batch_size=batch_size,
                    system_prompt=sys_prompt,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                )
            return generate_batch(
                model,
                processor,
                sp,
                images=None,
                enable_thinking=harness.enable_thinking,
                max_new_tokens=harness.max_new_tokens,
                batch_size=batch_size,
                system_prompt=sys_prompt,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
            )

        return run_length_sorted(prompts, sort_keys, _inner)

    orig_prompts = _format_prompts(invert=False)
    inv_prompts = _format_prompts(invert=True) if harness.symmetrize_xy else []
    n_items = len(items)

    # Plan K passes cleanly:
    # - Sample 0: always greedy MAP on original prompts
    # - If symmetrize_xy and K >= 2: Sample 1 is greedy MAP on X<->Y inverted ratios (verdict flipped back)
    # - Remaining passes: seeded sampled draws (alternating orig / inverted when symmetrize_xy=True)
    votes: list[list[str | None]] = [[] for _ in range(n_items)]
    cut_lists: list[list[bool]] = [[] for _ in range(n_items)]
    text_lists: list[list[str]] = [[] for _ in range(n_items)]
    tok_counts = [0] * n_items
    total_cut_draws = 0
    bf_draws = 0

    for s_idx in range(harness.n_samples):
        if s_idx == 0:
            res_s = _decode(orig_prompts, temperature=0.0, top_p=1.0, seed=None)
            is_inv = False
        elif harness.symmetrize_xy and s_idx == 1:
            res_s = _decode(inv_prompts, temperature=0.0, top_p=1.0, seed=None)
            is_inv = True
        else:
            is_inv = bool(harness.symmetrize_xy and (s_idx % 2 == 1))
            use_p = inv_prompts if is_inv else orig_prompts
            res_s = _decode(use_p, temperature=harness.temperature, top_p=harness.top_p, seed=20261125 + s_idx * 997)
        for i, r in enumerate(res_s):
            raw_v = parse_xy_answer(r.text, require_closed_think=require_closed_think)
            v = _flip_xy(raw_v) if is_inv else raw_v
            c = bool(r.hit_max_tokens)
            votes[i].append(v)
            cut_lists[i].append(c)
            text_lists[i].append(r.text)
            tok_counts[i] += int(r.new_tokens)
            total_cut_draws += int(c)
            bf_draws += int(getattr(r, "budget_forced", False))

    preds: list[str | None] = []
    out_texts: list[str] = []
    any_cut: list[bool] = []
    all_cut: list[bool] = []
    for i in range(n_items):
        v_list = votes[i]
        nx = sum(1 for v in v_list if v == "X")
        ny = sum(1 for v in v_list if v == "Y")
        if nx > ny:
            pred: str | None = "X"
        elif ny > nx:
            pred = "Y"
        else:
            pred = next((v for v in v_list if v in ("X", "Y")), None)
        preds.append(pred)
        win_idx = next((j for j, v in enumerate(v_list) if v == pred), 0)
        out_texts.append(text_lists[i][win_idx])
        any_cut.append(any(cut_lists[i]))
        all_cut.append(all(cut_lists[i]))

    stats, gen_hits, _ = score_opposing_and_invariance(
        items,
        preds,
        any_cut,
        tok_counts,
        fc_results=None,
    )
    # A2: overwrite with honest per-sample cutoff rate (never p^K-shrunk all_cut).
    total_draws = n_items * harness.n_samples
    per_sample_cut = total_cut_draws / max(total_draws, 1)
    stats["cutoff_count"] = total_cut_draws
    stats["cutoff_denom"] = total_draws
    stats["cutoff_rate"] = round(per_sample_cut, 4)
    stats["completion_rate"] = round(1.0 - per_sample_cut, 4)
    stats["any_cutoff_rate"] = round(sum(int(c) for c in any_cut) / max(n_items, 1), 4)
    stats["all_cutoff_rate"] = round(sum(int(c) for c in all_cut) / max(n_items, 1), 4)
    if bf_draws > 0:
        stats["budget_forced_draws"] = bf_draws
        stats["budget_forced_rate"] = round(bf_draws / max(total_draws, 1), 4)

    law_pairs: dict[str, dict[str, list[bool]]] = {}
    for it, pred in zip(items, preds):
        if it.get("pair_kind") == "opposing_pair":
            lid = str(it["law_id"])
            pid = str(it["pair_id"])
            law_pairs.setdefault(lid, {}).setdefault(pid, []).append(pred == it["answer"])
    stats["evolve_per_law_hcpa"] = {
        lid: round(
            sum(int(all(flags)) for flags in pmap.values() if len(flags) >= 2)
            / max(sum(1 for flags in pmap.values() if len(flags) >= 2), 1),
            4,
        )
        for lid, pmap in sorted(law_pairs.items())
    }
    stats["effective_mean_tokens"] = round(float(stats["mean_new_tokens"] or 0.0), 2)
    stats["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return stats, out_texts, gen_hits


def _load_saved_pass1_items(
    records: list[dict[str, Any]],
    items_jsonl: Path,
    suite_name: str,
) -> list[dict[str, Any]]:
    p1_map: dict[str, str] = {}
    for ln in items_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if row.get("suite") == suite_name and row.get("condition") == "intact":
            p1_map[row["member_id"]] = str(row["pass1_text"])
    out: list[dict[str, Any]] = []
    for rec in records:
        q_stem = rec["prompt"].replace(VISUAL_CHANNEL_LEGEND, "").strip()
        row = dict(rec)
        row["ratio_text"] = p1_map[rec["member_id"]].strip()
        row["question_stem"] = q_stem
        out.append(row)
    return out


def _build_exact_ratio_items(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in records:
        x_p, y_p = rec["state_x_phys"], rec["state_y_phys"]
        ratios = {nm: float(y_p[i]) / max(float(x_p[i]), 1e-12) for i, nm in enumerate(OBSERVABLE_NAMES)}
        row = dict(rec)
        row["ratio_text"] = format_readout_all7_trace(ratios)
        row["question_stem"] = rec["prompt"].replace(VISUAL_CHANNEL_LEGEND, "").strip()
        out.append(row)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="RRSI Pass-2 harness evolution strictly on non-plasma classical ratios.")
    p.add_argument("--quark-dir", type=Path, default=resolve_quark_dir(None))
    p.add_argument("--data-dir", type=Path, default=resolve_default_dataset_dir())
    p.add_argument("--results-dir", type=Path, default=resolve_default_results_dir())
    p.add_argument("--confirm-synth-jsonl", type=Path, default=None, help="Fresh unpeeked synthetic {D,E,F,G} confirmation JSONL.")
    p.add_argument("--pairs-per-law", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=72)
    p.add_argument(
        "--mode",
        type=str,
        default="native_thinking",
        choices=["all", "self_consistency", "native_thinking", "v3_breakthrough", "v4_bfthink512"],
    )
    p.add_argument("--out-tag", type=str, default="rrsi_pass2_v3")
    p.add_argument("--token-cost-per-1k", type=float, default=0.012)
    p.add_argument("--eval-ood-transfer", action="store_true", default=False)
    args = p.parse_args()

    evolve_items = build_non_plasma_evolve_suite(pairs_per_law=args.pairs_per_law, seed=20261125)
    if args.mode == "self_consistency":
        candidates = build_self_consistency_candidates()
    elif args.mode in ("native_thinking", "v3_breakthrough"):
        candidates = build_native_thinking_candidates()
    elif args.mode == "v4_bfthink512":
        candidates = build_bfthink512_candidates()
    else:
        candidates = build_candidate_harnesses()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.results_dir / f"{args.out_tag}_results.json"
    hist_path = args.results_dir / f"{args.out_tag}_history.jsonl"

    def _save_progress(cur_inc: Pass2Harness | None, cur_stats: dict[str, Any] | None, cur_ood: dict[str, Any]) -> None:
        hist_tmp = hist_path.with_suffix(".jsonl.tmp")
        hist_tmp.write_text("\n".join(json.dumps(r, sort_keys=True) for r in history) + "\n", encoding="utf-8")
        os.replace(hist_tmp, hist_path)
        if cur_inc is not None and cur_stats is not None:
            payload = {
                "schema_version": "hcpa_rrsi_pass2_v2",
                "evolve_n_items": len(evolve_items),
                "evolve_n_laws": len(NON_PLASMA_EVOLVE_LAWS),
                "selected_winner": asdict(cur_inc),
                "selected_evolve_stats": cur_stats,
                "history": history,
                "zero_shot_ood_transfer": cur_ood,
            }
            out_tmp = out_path.with_suffix(".json.tmp")
            out_tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(out_tmp, out_path)

    model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    history: list[dict[str, Any]] = []
    incumbent: Pass2Harness | None = None
    incumbent_stats: dict[str, Any] | None = None
    incumbent_hits: dict[str, int] | None = None

    for idx, cand in enumerate(candidates):
        ok_critic, violations = critic_screen_harness(cand)
        if not ok_critic:
            rec = {
                "round": idx,
                "harness_id": cand.harness_id,
                "component": cand.component,
                "critic_passed": False,
                "critic_violations": violations,
                "verdict": "REJECTED_CRITIC",
            }
            history.append(rec)
            print(f"RRSI_ROUND {idx}: {json.dumps(rec)}", flush=True)
            continue

        stats, _texts, pair_hits = evaluate_harness_on_items(model, processor, cand, evolve_items, batch_size=args.batch_size)
        if incumbent is None or incumbent_stats is None:
            accepted = True
            reason = "BASELINE_INCUMBENT"
            incumbent = cand
            incumbent_stats = stats
            incumbent_hits = pair_hits
        else:
            accepted, reason = rrsi_select(
                incumbent_score=float(incumbent_stats["hcpa"]),
                incumbent_tokens=float(incumbent_stats["effective_mean_tokens"]),
                candidate_score=float(stats["hcpa"]),
                candidate_tokens=float(stats["effective_mean_tokens"]),
                candidate_cutoff=float(stats["cutoff_rate"]),
                token_cost_per_1k=float(args.token_cost_per_1k),
                incumbent_pair_hits=incumbent_hits,
                candidate_pair_hits=pair_hits,
            )
            if accepted:
                incumbent = cand
                incumbent_stats = stats
                incumbent_hits = pair_hits

        rec = {
            "round": idx,
            "harness_id": cand.harness_id,
            "component": cand.component,
            "edit_budget": cand.edit_budget,
            "hypothesis": cand.hypothesis,
            "critic_passed": True,
            "evolve_hcpa": stats["hcpa"],
            "evolve_item_acc": stats["item_acc"],
            "evolve_per_sample_cutoff_rate": stats["cutoff_rate"],
            "evolve_any_cutoff_rate": stats.get("any_cutoff_rate"),
            "effective_mean_tokens": stats["effective_mean_tokens"],
            "per_law_hcpa": stats.get("evolve_per_law_hcpa", {}),
            "accepted": accepted,
            "verdict": reason,
            "incumbent_after": incumbent.harness_id,
        }
        history.append(rec)
        _save_progress(incumbent, incumbent_stats, {})
        print(f"RRSI_ROUND {idx}: {json.dumps(rec)}", flush=True)

    assert incumbent is not None and incumbent_stats is not None

    ood_report: dict[str, Any] = {}
    if args.eval_ood_transfer:
        h0 = candidates[0]
        eval_pair = [(h0.harness_id, h0)]
        if incumbent.harness_id != h0.harness_id:
            eval_pair.append((incumbent.harness_id, incumbent))

        # Optional strictly one-shot confirmation on unpeeked synthetic {D,E,F,G} (seed=20261199)
        if args.confirm_synth_jsonl is not None and args.confirm_synth_jsonl.exists():
            conf_recs = load_jsonl(args.confirm_synth_jsonl)
            conf_items = _build_exact_ratio_items(conf_recs)
            ood_report["unpeeked_synth_confirm_exact_ratios"] = {}
            for tag, h in eval_pair:
                c_st, _, _ = evaluate_harness_on_items(
                    model, processor, h, conf_items, batch_size=args.batch_size, use_canonical_ood_wrapper=True
                )
                ood_report["unpeeked_synth_confirm_exact_ratios"][tag] = {
                    "synth_hcpa": c_st["hcpa"],
                    "per_sample_cutoff_rate": c_st["cutoff_rate"],
                    "effective_tokens": c_st["effective_mean_tokens"],
                    "invar_cons": c_st["invariance_consistency"],
                    "invar_both": c_st["invariance_both_correct"],
                    "per_law": {law: c_st["per_law_hcpa"][law]["acc"] for law in HELDOUT_LAWS},
                }

        synth_recs = load_jsonl(args.data_dir / "eval_defg_synth.jsonl")
        real_recs = load_jsonl(args.data_dir / "eval_defg_real_dev.jsonl")
        for seed_tag in ("s101", "s303"):
            items_file = args.results_dir / f"eval_w4_twopass_a7_{seed_tag}.items.jsonl"
            if not items_file.exists():
                continue
            syn_items = _load_saved_pass1_items(synth_recs, items_file, "synth")
            real_items = _load_saved_pass1_items(real_recs, items_file, "real_dev")
            ood_report[seed_tag] = {}
            for tag, h in eval_pair:
                # A6: use canonical build_pass2_decoupled_prompt so wrapper matches Stage-2/3A verbatim!
                s_st, _, _ = evaluate_harness_on_items(
                    model, processor, h, syn_items, batch_size=args.batch_size, use_canonical_ood_wrapper=True
                )
                r_st, _, _ = evaluate_harness_on_items(
                    model, processor, h, real_items, batch_size=args.batch_size, use_canonical_ood_wrapper=True
                )
                ood_report[seed_tag][tag] = {
                    "synth_hcpa": s_st["hcpa"],
                    "synth_per_sample_cutoff_rate": s_st["cutoff_rate"],
                    "synth_effective_tokens": s_st["effective_mean_tokens"],
                    "synth_invar_cons": s_st["invariance_consistency"],
                    "synth_invar_both": s_st["invariance_both_correct"],
                    "synth_per_law": {law: s_st["per_law_hcpa"][law]["acc"] for law in HELDOUT_LAWS},
                    "real_hcpa": r_st["hcpa"],
                    "real_per_sample_cutoff_rate": r_st["cutoff_rate"],
                    "real_per_law": {law: r_st["per_law_hcpa"][law]["acc"] for law in HELDOUT_LAWS},
                }

    _save_progress(incumbent, incumbent_stats, ood_report)
    print(f"RRSI_PASS2_DONE: winner={incumbent.harness_id} ood={json.dumps(ood_report)}", flush=True)


if __name__ == "__main__":
    main()
