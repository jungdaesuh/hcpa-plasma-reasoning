"""Track A Phase A1 / A1-v2: Single-pass non-forgetting plasma grounding on Quark.

Implements all Phase A1 and Phase A1-v2 single-pass adapter families on top of the
Buckingham-Pi scale-equivariant `ChannelTaggedPlasmaEncoder`:
  - `std_lora`, `lora_null_frozenA`, `lora_null_proj` (Phase A1 LoRA-Null / AlphaEdit baselines)
  - `zero_lora_cspd` (0 LoRA adapters + learnable CSPD soft-prompt steering tokens, arXiv:2611.27376)
  - `slot_only_lora` (Prefill-only Token-Masked LoRA, m_t=1 strictly on 24 plasma slots, 0.0 on text & decode)
  - `slot_convtail_lora` (Token-Masked LoRA on 24 slots + causal conv-tail covering Qwen3.5 GDN kernel=4)
  - `nb_lora` (Structural NB-LoRA Delta W = B C N_s^T inside bottom-k nullspace, arXiv:2609.25618)

Pairs adapters with Loss-Masked Prefix-Only SFT (`--sft-mode prefix_only`, 50/50 X<->Y swap,
optional `--preserve-signed-mean` time-scale equivariance) and Phase A1-v2 evaluation hygiene
(`assert_locked_blind_allowed`, `question_recall`, `require_closed_think=True`, `text_law_v3`).
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import random
import re
import time
from collections import defaultdict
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
from scipy.stats import spearmanr

from hcpa.plasma_encoder import resolve_slot_token, splice_plasma_embeddings
from hcpa.quark_runtime import (
    BUDGET_FORCE_CLOSE_SUFFIX,
    QUARK_REVISION,
    GenerationResult,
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
from hcpa.stage4_encoder import apply_chat_template_with_slots
from hcpa.stage4_readout_and_controls import FORBIDDEN_OVERLAP_TERMS
from hcpa.stage4_v2_data import (
    AXIS_PROFILE_TASKS,
    AXIS_REALEXP_TASKS,
    AXIS_UEQ_TASKS,
    V2_OBSERVABLE_CHANNELS,
    V2_PHYS_INVARIANT_KEYS,
    assert_locked_blind_allowed,
    build_pair_preserving_shuffled_records,
    compute_true_observables,
    score_v2_predictions,
)
from hcpa.stage4_v2_runner import (
    COMPARATIVE_PHYSICS_REPLAY,
    CONCISE_NO_LATEX_SYS,
    ChannelTaggedPlasmaEncoder,
    V2EncoderConfig,
    _build_thinking_sft_example,
    _encode_obs_target_vec,
    _encode_obs_valid_mask,
    _fill_masked_shaping_context_from_encoder,
    _load_verified_synth_states,
    _masked_smooth_l1,
    _resolve_record_question,
    _sample_synth_pair_record,
    _tokenize_with_line_masks,
    _v2_sym,
    assert_replay_disjoint_from_text_law,
    build_v2_ratio_readout_prompt,
    collate_v2_pair_batch,
    compute_true_observables_ex,
    format_v2_ratio_readout_target,
    get_observable_channels,
    load_v2_encoder,
    sample_buckingham_dim_shift,
    save_v2_encoder,
)
from hcpa.stage4_wsp import audit_repetition_loops_vs_deliberation
from hcpa.stage6_maxwell_physics import maxwell_feature_dim
from hcpa.train_lora import discover_joint_lora_targets, parse_layer_spec
from hcpa.wordings import (
    build_general_retention_suite,
    build_text_law_knowledge_suite_v2,
    build_text_law_knowledge_suite_v3,
    parse_xy_answer,
)

VALID_NULL_MODES: tuple[str, ...] = (
    "std_lora",
    "lora_null_frozenA",
    "lora_null_proj",
    "zero_lora_cspd",
    "slot_only_lora",
    "slot_convtail_lora",
    "nb_lora",
)

# Exact dimensionless power-law exponents for analytical U_eq / ProfileMorph readout-ceiling verification.
_ANALYTICAL_LAW_EXPONENTS: dict[str, dict[str, float]] = {
    "U1_tau_R": {"a_m": 2.0, "te_p90": 1.5},
    "U2_alfven": {"bt_T": 1.0, "ne_mean": -0.5},
    "U3_greenwald": {"ne_mean": 1.0, "a_m": 2.0, "ip_MA": -1.0},
    "U4_beta_te": {"pe_mean": 1.0, "bt_T": -2.0},
    "U5_collisionality": {"q95": 1.0, "r0_m": 2.5, "a_m": -1.5, "ne_mean": 1.0, "te_p90": -2.0},
    "U6_lundquist": {"a_m": 1.0, "bt_T": 1.0, "te_p90": 1.5, "ne_mean": -0.5},
    "P1_profile_Wth": {"pe_mean": 1.0, "r0_m": 1.0, "a_m": 2.0},
}
if set(_ANALYTICAL_LAW_EXPONENTS.keys()) != set(AXIS_UEQ_TASKS) | set(AXIS_PROFILE_TASKS):
    raise AssertionError("_ANALYTICAL_LAW_EXPONENTS keys must match AXIS_UEQ_TASKS | AXIS_PROFILE_TASKS")

# Strictly disjoint general physics, math, thermodynamics, optics, fluids, circuits, and reasoning calibration corpus.
# Each entry is `(prompt, worked_think_derivation, concise_final_answer)` so activation Gram matrices cover BOTH
# user prompts AND assistant `<think>` reasoning + direct factual recall tokens, with ZERO plasma/tokamak vocabulary
# and ZERO overlap with `text_law_v2` or `general_retention`.
DISJOINT_PRESERVATION_CORPUS: tuple[tuple[str, str, str], ...] = (
    (
        "Derive the escape velocity from a spherical planet of mass M and radius R by setting kinetic energy equal to gravitational potential energy, then evaluate how escape velocity scales when both mass and radius double.",
        "Set (1/2) m v_e^2 = G M m / R, giving v_e = sqrt(2 G M / R). If M -> 2M and R -> 2R, the ratio M/R is unchanged, so v_e scales by sqrt(2/2) = 1.",
        "v_e = sqrt(2GM/R); doubling both M and R leaves escape velocity unchanged (factor 1).",
    ),
    (
        "Compare two adiabatic monatomic ideal gases compressed quasi-statically from volume V_1 to V_2: show using P V^(5/3) = const how temperature and pressure ratios depend on the compression factor.",
        "With gamma = 5/3, P_2/P_1 = (V_1/V_2)^(5/3). Using P V = n R T, T V^(2/3) = const, so T_2/T_1 = (V_1/V_2)^(2/3).",
        "For compression factor c = V_1/V_2, P_2/P_1 = c^(5/3) and T_2/T_1 = c^(2/3).",
    ),
    (
        "A thin biconvex glass lens of refractive index 1.52 has radii of curvature 24 cm and 36 cm. Compute its focal length using the lensmaker formula and find the image distance for an object placed 40 cm away.",
        "1/f = (n - 1)(1/R_1 + 1/R_2) = 0.52 * (1/24 + 1/36) = 0.52 * (5/72) = 0.03611/cm, so f = 27.69 cm. Then 1/d_i = 1/27.69 - 1/40 = 0.01111/cm, giving d_i = 90.0 cm.",
        "Focal length f = 27.7 cm; real image distance d_i = 90.0 cm.",
    ),
    (
        "Analyze an underdamped RLC series circuit driven by a sinusoidal source. Express the resonant angular frequency omega_0 = 1/sqrt(LC), the quality factor Q = (1/R)*sqrt(L/C), and the bandwidth.",
        "Impedance is Z = R + j(omega L - 1/(omega C)). Reactance vanishes at omega_0 = 1/sqrt(LC). Half-power points occur at |omega L - 1/(omega C)| = R, yielding bandwidth Delta_omega = R/L = omega_0 / Q.",
        "omega_0 = 1/sqrt(LC), Q = (1/R)*sqrt(L/C), and half-power bandwidth Delta_omega = R/L = omega_0/Q.",
    ),
    (
        "Two cylindrical copper rods have lengths L_A = 1.2 m, L_B = 2.4 m and diameters d_A = 4 mm, d_B = 8 mm. Using R = rho * L / A, determine which rod carries lower electrical resistance and by what factor.",
        "Cross-sectional area scales as d^2. Rod B has 2x length and 4x area, so R_B / R_A = (L_B/L_A) * (d_A/d_B)^2 = 2 * (1/2)^2 = 0.5.",
        "Rod B has lower resistance by a factor of 2 (R_B = 0.5 R_A).",
    ),
    (
        "Compute the definite integral of x^2 * exp(-x) from 0 to infinity via repeated integration by parts, showing each boundary term explicitly and confirming the Gamma(3) = 2! identity.",
        "Integrate by parts with u = x^2, dv = exp(-x) dx: [-x^2 exp(-x)]_0^inf + 2 integral x exp(-x) dx = 0 + 2([-x exp(-x)]_0^inf + integral exp(-x) dx) = 2 * 1 = 2 = 2!.",
        "The integral equals 2, confirming Gamma(3) = 2! = 2.",
    ),
    (
        "Using Bernoulli's equation and continuity for steady incompressible inviscid flow through a horizontal Venturi tube, derive the pressure drop between cross-sectional areas A_1 and A_2 for volume flow rate Q.",
        "Continuity gives v_1 = Q/A_1 and v_2 = Q/A_2. Horizontal Bernoulli gives P_1 - P_2 = (1/2) rho (v_2^2 - v_1^2) = (1/2) rho Q^2 (1/A_2^2 - 1/A_1^2).",
        "Delta P = P_1 - P_2 = (1/2) rho Q^2 (A_2^(-2) - A_1^(-2)).",
    ),
    (
        "A solid cylinder and a hollow thin-walled cylinder of equal mass M and radius R roll without slipping down an inclined plane of angle theta. Compare their translational accelerations via moment of inertia.",
        "For rolling without slipping, a = g sin(theta) / (1 + I/(M R^2)). Solid cylinder has I/(MR^2) = 1/2 -> a_solid = (2/3) g sin(theta); hollow has I/(MR^2) = 1 -> a_hollow = (1/2) g sin(theta). Ratio is 4/3.",
        "Solid cylinder accelerates faster: a_solid = (2/3)g sin(theta) vs a_hollow = (1/2)g sin(theta), ratio 4/3.",
    ),
    (
        "Evaluate the eigenvalues and normalized eigenvectors of the 2x2 symmetric matrix [[5, 2], [2, 2]] and verify that the eigenvectors are mutually orthogonal.",
        "Characteristic polynomial: (5-lambda)(2-lambda) - 4 = lambda^2 - 7 lambda + 6 = (lambda-6)(lambda-1) = 0. For lambda=6: (-1,2) -> v_1=(2,1)/sqrt(5). For lambda=1: (4,2) -> v_2=(1,-2)/sqrt(5). Dot product v_1.v_2 = (2-2)/5 = 0.",
        "Eigenvalues 6 and 1; orthonormal eigenvectors (2,1)/sqrt(5) and (1,-2)/sqrt(5), dot product 0.",
    ),
    (
        "State Carnot's theorem for a reversible heat engine operating between hot reservoir T_H = 750 K and cold reservoir T_C = 300 K, calculate maximum efficiency, and find heat rejected for 900 J of work.",
        "Maximum efficiency is eta = 1 - T_C/T_H = 1 - 300/750 = 0.60. Work W = eta * Q_H -> Q_H = 900 / 0.60 = 1500 J. Rejected heat Q_C = Q_H - W = 1500 - 900 = 600 J.",
        "Carnot efficiency is 60%, input heat is 1500 J, and rejected heat is 600 J.",
    ),
    (
        "Use Gauss's law to derive the electric field magnitude both inside (r < R) and outside (r > R) a uniformly charged non-conducting sphere of total charge Q and radius R.",
        "By spherical symmetry, E(r) * 4 pi r^2 = Q_enc / eps_0. Outside (r > R), Q_enc = Q -> E = Q / (4 pi eps_0 r^2). Inside (r < R), Q_enc = Q (r/R)^3 -> E = Q r / (4 pi eps_0 R^3).",
        "Inside: E(r) = Q r / (4 pi eps_0 R^3); outside: E(r) = Q / (4 pi eps_0 r^2).",
    ),
    (
        "Compare the terminal velocity of two spherical raindrops falling in laminar Stokes drag (v_t proportional to r^2 * rho / mu): if drop Y has 1.8 times the radius of drop X, compute the velocity ratio.",
        "Because v_t scales as r^2 with equal density and air viscosity, v_t(Y)/v_t(X) = (r_Y/r_X)^2 = 1.8^2 = 3.24.",
        "Drop Y falls 3.24 times faster than drop X.",
    ),
    (
        "A spring-mass oscillator has mass 0.45 kg and spring constant 180 N/m. Find its angular frequency, oscillation period, and maximum speed when released from rest at amplitude 0.08 m.",
        "omega = sqrt(k/m) = sqrt(180/0.45) = sqrt(400) = 20 rad/s. Period T = 2 pi / 20 = 0.3142 s. Maximum speed v_max = omega * A = 20 * 0.08 = 1.60 m/s.",
        "omega = 20 rad/s, period T = 0.314 s, and maximum speed v_max = 1.60 m/s.",
    ),
    (
        "Solve the first-order linear ODE dy/dx + 3y = 6*exp(-x) with initial condition y(0) = 4 using an integrating factor and check the solution by substitution.",
        "Integrating factor mu(x) = exp(3x). Then d/dx[y exp(3x)] = 6 exp(2x), so y exp(3x) = 3 exp(2x) + C -> y = 3 exp(-x) + C exp(-3x). Using y(0)=4 gives C = 1. Check: y' + 3y = (-3e^-x - 3e^-3x) + (9e^-x + 3e^-3x) = 6e^-x.",
        "y(x) = 3 exp(-x) + exp(-3x).",
    ),
    (
        "Explain Snell's law and calculate the critical angle for total internal reflection at a diamond-water interface where n_diamond = 2.42 and n_water = 1.33.",
        "Snell's law is n_1 sin(theta_1) = n_2 sin(theta_2). Total internal reflection starts when sin(theta_2) = 1, so sin(theta_c) = 1.33 / 2.42 = 0.5496 -> theta_c = arcsin(0.5496) = 33.34 deg.",
        "The critical angle is theta_c = 33.3 degrees.",
    ),
    (
        "Compare the buoyant force and submerged fraction of two homogeneous rectangular blocks floating in seawater (density 1025 kg/m^3), with densities 620 kg/m^3 and 810 kg/m^3.",
        "For floating blocks, submerged volume fraction equals rho_block / rho_water. Block 1: 620/1025 = 0.605 (60.5%). Block 2: 810/1025 = 0.790 (79.0%). Each buoyant force equals its own weight.",
        "Submerged fractions are 60.5% and 79.0%; the denser block sits deeper and displaces 1.306x more seawater per unit volume.",
    ),
    (
        "Derive the period of a simple pendulum for small angles from torque tau = -m g L sin(theta) and explain how doubling gravitational acceleration while quadrupling length changes the period.",
        "For small theta, I theta'' = -m g L theta with I = m L^2 -> theta'' + (g/L) theta = 0, so T = 2 pi sqrt(L/g). Replacing L->4L and g->2g multiplies T by sqrt(4/2) = sqrt(2) = 1.414.",
        "T = 2 pi sqrt(L/g); quadrupling L and doubling g increases the period by sqrt(2) (about 1.414x).",
    ),
    (
        "Using Poiseuille's law for laminar viscous flow in a circular pipe (Q proportional to delta_P * r^4 / (mu * L)), compare two pipes where pipe Y has 1.5x radius and 3.0x length under identical pressure drop.",
        "Q_Y / Q_X = (r_Y/r_X)^4 / (L_Y/L_X) = 1.5^4 / 3.0 = 5.0625 / 3.0 = 1.6875.",
        "Pipe Y carries 1.688 times higher volume flow rate than pipe X.",
    ),
    (
        "Compute the work done by a force field F(x, y) = (2xy, x^2 + 3y^2) along any smooth path from (0, 0) to (2, 3) by finding a scalar potential function phi(x, y).",
        "Check curl: dF_y/dx = 2x = dF_x/dy, so F is conservative. Integrating gives phi(x,y) = x^2 y + y^3. Work W = phi(2,3) - phi(0,0) = 4*3 + 27 = 39.",
        "Potential phi(x,y) = x^2 y + y^3; total work W = 39.",
    ),
    (
        "Calculate the de Broglie wavelength of an electron accelerated from rest through a potential difference of 150 V and compare it to typical atomic lattice spacing of 0.2 nm.",
        "Kinetic energy K = 150 eV = 2.403e-17 J. Momentum p = sqrt(2 m_e K) = sqrt(2 * 9.109e-31 * 2.403e-17) = 6.617e-24 kg m/s. Wavelength lambda = h/p = 6.626e-34 / 6.617e-24 = 0.100 nm, half the 0.2 nm lattice spacing.",
        "lambda = 0.100 nm, comparable to (half of) the 0.2 nm crystal lattice spacing, enabling electron diffraction.",
    ),
    (
        "Two acoustic waves in air travel at 343 m/s. An ambulance emitting 680 Hz approaches a stationary observer at 28 m/s. Compute the observed Doppler-shifted frequency.",
        "For an approaching source, f_obs = f_s * v / (v - v_s) = 680 * 343 / (343 - 28) = 680 * 343 / 315 = 740.4 Hz.",
        "The stationary observer hears 740.4 Hz.",
    ),
    (
        "Apply Kirchhoff's loop and junction rules to a bridge circuit containing two voltage sources (12 V and 9 V) and three resistors (4, 6, and 12 ohms) to find each branch current.",
        "Let center node voltage be V relative to ground with 12V through 4 ohm, 9V through 6 ohm, and ground through 12 ohm: (V-12)/4 + (V-9)/6 + V/12 = 0 -> 3V - 36 + 2V - 18 + V = 0 -> 6V = 54 -> V = 9 V. Currents: I_1 = (12-9)/4 = 0.75 A, I_2 = (9-9)/6 = 0 A, I_3 = 9/12 = 0.75 A.",
        "Node voltage is 9 V; branch currents are 0.75 A (4 ohm), 0 A (6 ohm), and 0.75 A (12 ohm).",
    ),
    (
        "Show how the Stefan-Boltzmann law P = epsilon * sigma * A * T^4 determines the equilibrium temperature of a grey planet orbiting a star at distance d, scaling as d^(-1/2).",
        "Absorbed flux scales as L_star / (4 pi d^2) * pi R_p^2; radiated power scales as 4 pi R_p^2 sigma T^4. Equating gives T^4 proportional to d^(-2), so T proportional to d^(-1/2).",
        "Equilibrium temperature satisfies T^4 ~ d^(-2), yielding T proportional to d^(-1/2).",
    ),
    (
        "Compare the elastic strain energy stored per unit volume U = sigma^2 / (2E) in steel (E = 200 GPa) vs aluminum (E = 70 GPa) rods carrying identical tensile stress sigma.",
        "At equal stress sigma, U is inversely proportional to Young's modulus E. Therefore U_Al / U_steel = E_steel / E_Al = 200 / 70 = 2.857.",
        "Aluminum stores 2.86 times more elastic strain energy per unit volume than steel under equal stress.",
    ),
    (
        "Use Bayes' theorem to compute the posterior probability of a sensor fault given a 2% base rate, 95% true positive alarm rate, and 4% false alarm rate.",
        "P(fault | alarm) = (0.02 * 0.95) / (0.02 * 0.95 + 0.98 * 0.04) = 0.019 / (0.019 + 0.0392) = 0.019 / 0.0582 = 0.3265.",
        "The posterior fault probability is 32.6%.",
    ),
    (
        "Find the Taylor series expansion of ln(1 + x) up to the x^5 term and estimate ln(1.2) to four decimal places, bounding the alternating-series remainder.",
        "ln(1+x) = x - x^2/2 + x^3/3 - x^4/4 + x^5/5. At x=0.2: 0.2 - 0.02 + 0.002667 - 0.0004 + 0.000064 = 0.182331. Next term magnitude is 0.2^6/6 = 1.07e-5.",
        "ln(1.2) ≈ 0.1823 with alternating-series error bound <= 1.1e-5.",
    ),
    (
        "Compare the natural fundamental frequency f_1 = (1/(2L))*sqrt(T/mu) of two vibrating guitar strings: string Y has 1.4x tension, 1.2x length, and 0.9x linear mass density compared to string X.",
        "f_Y / f_X = (1/1.2) * sqrt(1.4 / 0.9) = 0.8333 * sqrt(1.5556) = 0.8333 * 1.2472 = 1.0393.",
        "String Y vibrates at 1.039 times the fundamental frequency of string X.",
    ),
    (
        "Derive the magnetic field on the axis of a circular current loop of radius a carrying steady current I at axial distance z using the Biot-Savart law, and verify the z >> a dipole limit.",
        "Each arc element dl gives dB_z = (mu_0 I / 4 pi) * (a dl) / (a^2 + z^2)^(3/2). Integrating dl = 2 pi a yields B_z = mu_0 I a^2 / [2 (a^2 + z^2)^(3/2)]. For z >> a, B_z -> mu_0 (I pi a^2) / (2 pi z^3) = mu_0 m / (2 pi z^3).",
        "B_z = mu_0 I a^2 / [2(a^2+z^2)^(3/2)], reducing to the axial dipole field mu_0 m / (2 pi z^3) for z >> a.",
    ),
    (
        "A projectile is launched over level ground at 42 m/s at 35 degrees above horizontal. Find flight time, peak altitude, and horizontal range neglecting air resistance.",
        "v_x = 42 cos(35) = 34.40 m/s, v_y = 42 sin(35) = 24.09 m/s. With g=9.81 m/s^2: T = 2 v_y / g = 4.91 s; H = v_y^2 / (2g) = 29.58 m; Range = v_x * T = 169.0 m.",
        "Flight time 4.91 s, peak height 29.6 m, and horizontal range 169.0 m.",
    ),
    (
        "Analyze heat conduction through a composite wall made of brick (thickness 0.20 m, k = 0.72 W/mK) and fiberglass insulation (thickness 0.08 m, k = 0.04 W/mK) using thermal resistance in series.",
        "Per unit area, R_brick = 0.20/0.72 = 0.278 m^2 K/W and R_ins = 0.08/0.04 = 2.000 m^2 K/W. Total R = 2.278 m^2 K/W; insulation provides 87.8% of the thermal resistance.",
        "Total thermal resistance is 2.28 m^2 K/W (brick 0.28, fiberglass 2.00).",
    ),
    (
        "Compare the centripetal acceleration a_c = v^2 / r of two satellites in circular orbits around Earth: satellite Y orbits at 2.5 times the orbital radius of satellite X; use v proportional to r^(-1/2).",
        "Since v^2 ~ 1/r, centripetal acceleration a_c = v^2/r ~ 1/r^2 (matching GM/r^2). Thus a_c(Y)/a_c(X) = 2.5^(-2) = 1/6.25 = 0.16.",
        "Satellite Y experiences 0.16 times the centripetal acceleration of satellite X.",
    ),
    (
        "Compute the determinant and inverse of the 3x3 upper-triangular matrix [[2, 1, 3], [0, 4, -2], [0, 0, 5]] and verify A * A^(-1) = I.",
        "Determinant is diagonal product 2*4*5 = 40. Back-substitution gives diagonal entries 1/2, 1/4, 1/5; upper entries: a_12' = -1/8, a_23' = 1/10, a_13' = (-3/5 + 1/10)/2 = -7/20. Check row 1 * col 3: 2(-7/20)+1(1/10)+3(1/5) = (-7+1+6)/10 = 0.",
        "det(A) = 40; A^(-1) = [[0.5, -0.125, -0.35], [0, 0.25, 0.1], [0, 0, 0.2]].",
    ),
    (
        "Derive the rocket equation delta_v = v_e * ln(m_0 / m_f) from conservation of momentum in free space and compute the mass ratio needed for delta_v = 2.5 * v_e.",
        "Momentum balance gives m dv = -v_e dm -> dv = -v_e dm/m. Integrating from m_0 to m_f gives delta_v = v_e ln(m_0/m_f). For delta_v/v_e = 2.5, m_0/m_f = exp(2.5) = 12.18.",
        "m_0 / m_f = exp(2.5) ≈ 12.18.",
    ),
    (
        "Compare the diffraction angular resolution theta = 1.22 * lambda / D of two optical telescopes: telescope Y has 3.0x mirror diameter observing at 1.6x longer wavelength than telescope X.",
        "theta_Y / theta_X = (lambda_Y/lambda_X) / (D_Y/D_X) = 1.6 / 3.0 = 0.5333. Smaller angle means finer resolution.",
        "Telescope Y has a 0.533x smaller angular resolution limit (1.875x sharper).",
    ),
    (
        "Explain why entropy increases during the free Joule expansion of an ideal gas into vacuum, and compute delta_S = n R ln(V_f / V_i) for 2 moles expanding to triple volume.",
        "Free expansion is irreversible at constant T and U, opening more accessible microstates. Replacing with a reversible isothermal path gives delta_S = 2 * 8.314 * ln(3) = 16.628 * 1.0986 = 18.27 J/K.",
        "delta_S = 18.3 J/K; entropy rises because the irreversible expansion increases accessible phase-space volume.",
    ),
    (
        "Solve the closed form for a damped geometric series sum_{k=0}^{infty} k * r^k for |r| < 1 by differentiating 1/(1 - r).",
        "Since sum_{k=0}^inf r^k = 1/(1-r), differentiating gives sum_{k=1}^inf k r^(k-1) = 1/(1-r)^2. Multiplying by r yields sum_{k=0}^inf k r^k = r / (1 - r)^2.",
        "The series converges to r / (1 - r)^2 for |r| < 1.",
    ),
    (
        "Compare two parallel-plate capacitors filled with dielectrics: capacitor Y has 2.0x plate area, 1.5x dielectric constant, and 1.2x plate separation; determine its capacitance ratio C_Y / C_X.",
        "C = kappa eps_0 A / d, so C_Y / C_X = (1.5 * 2.0) / 1.2 = 3.0 / 1.2 = 2.50.",
        "Capacitor Y has 2.50 times the capacitance of capacitor X.",
    ),
    (
        "Use the work-energy theorem to determine the stopping distance of a 1400 kg car braking from 25 m/s on a 5-degree downhill slope with kinetic friction coefficient mu_k = 0.65.",
        "Net decelerating acceleration along slope is a_dec = g(mu_k cos 5 - sin 5) = 9.81*(0.65*0.9962 - 0.0872) = 9.81*0.5604 = 5.50 m/s^2. Distance d = v^2 / (2 a_dec) = 625 / 11.00 = 56.8 m.",
        "Stopping distance is 56.8 m (independent of car mass).",
    ),
    (
        "Compute the Fourier cosine coefficient a_1 of the even square wave f(x) = 1 on [-pi/2, pi/2] and -1 elsewhere on [-pi, pi], checking Parseval's identity.",
        "a_1 = (2/pi) integral_0^pi f(x) cos(x) dx = (2/pi)([sin x]_0^(pi/2) - [sin x]_(pi/2)^pi) = (2/pi)(1 - (-1)) = 4/pi. First harmonic carries (1/2)(4/pi)^2 = 8/pi^2 = 81.1% of mean-square power 1.",
        "a_1 = 4/pi ≈ 1.273, accounting for 8/pi^2 ≈ 81.1% of the wave's total power.",
    ),
    (
        "Compare the Reynolds number Re = rho * v * D / mu of water flowing in pipe X versus oil (viscosity 15x water, density 0.88x water) flowing at 3x speed in a 2x wider pipe Y.",
        "Re_Y / Re_X = (0.88 * 3 * 2) / 15 = 5.28 / 15 = 0.352.",
        "Pipe Y has a lower Reynolds number: Re_Y = 0.352 * Re_X.",
    ),
    # Held-out audit subset (last 8 entries, NEVER used in SVD calibration!)
    (
        "A radioactive isotope has half-life 6.5 hours. Derive the decay constant lambda = ln(2)/t_(1/2) and find the remaining fraction after 20 hours.",
        "lambda = 0.6931 / 6.5 = 0.1066 /hr. Remaining fraction = 2^(-20/6.5) = exp(-20 * 0.1066) = 0.1185.",
        "lambda = 0.107 hr^(-1); 11.8% of the isotope remains after 20 hours.",
    ),
    (
        "Use Lagrange's equations for a bead sliding without friction on a rotating vertical hoop of radius R spinning at angular speed omega to find the equilibrium angle and critical omega.",
        "L = (1/2)m R^2 (theta_dot^2 + omega^2 sin^2 theta) + m g R cos theta. Stationary points satisfy sin(theta)(R omega^2 cos theta - g) = 0, giving cos(theta_eq) = g / (R omega^2) above critical omega_c = sqrt(g/R).",
        "Critical speed omega_c = sqrt(g/R); for omega > omega_c, stable equilibrium sits at cos(theta) = g/(R omega^2).",
    ),
    (
        "Compare the RMS thermal speed v_rms = sqrt(3 k_B T / m) of helium-4 atoms at 600 K versus nitrogen N_2 molecules (mass 7x He-4) at 900 K.",
        "v_rms(N2) / v_rms(He) = sqrt((900/600) / 7) = sqrt(1.5 / 7) = sqrt(0.2143) = 0.463.",
        "Nitrogen molecules move at 0.463x the RMS speed of helium atoms (He is 2.16x faster).",
    ),
    (
        "Determine the maximum shear stress in a circular drive shaft transmitting power P at angular velocity omega using tau_max = T * r / J with polar moment J = pi * r^4 / 2.",
        "Torque is T = P / omega. Substituting J = pi r^4 / 2 yields tau_max = (P / omega) * r / (pi r^4 / 2) = 2 P / (pi omega r^3).",
        "tau_max = 2 P / (pi omega r^3).",
    ),
    (
        "Compute the mutual inductance M of a long solenoid of n turns per unit length and cross-section A surrounded by a coaxial secondary coil of N_2 turns.",
        "Flux inside solenoid is Phi_1 = B A = mu_0 n I_1 A. Total linked flux in secondary is N_2 Phi_1 = mu_0 n N_2 A I_1, so M = mu_0 n N_2 A.",
        "Mutual inductance is M = mu_0 n N_2 A.",
    ),
    (
        "Compare the hydraulic pressure at the base of two open tanks: tank X holds 4.0 m of freshwater and tank Y holds 3.2 m of brine with density 1.20x freshwater.",
        "Gauge pressure P = rho g h. Ratio P_Y / P_X = (1.20 * 3.2) / 4.0 = 3.84 / 4.0 = 0.96.",
        "Tank X has slightly higher gauge pressure at the base (P_Y = 0.96 P_X).",
    ),
    (
        "Prove that the gradient vector grad(f) points in the direction of steepest ascent of a differentiable scalar field f(x, y, z) using the Cauchy-Schwarz inequality on directional derivatives.",
        "For unit vector u, directional derivative is D_u f = grad(f) . u <= ||grad(f)|| * ||u|| = ||grad(f)|| by Cauchy-Schwarz, with equality strictly when u = grad(f) / ||grad(f)||.",
        "D_u f = grad(f).u is maximized over ||u||=1 when u aligns with grad(f).",
    ),
    (
        "Find the probability that the sum of two fair six-sided dice is strictly greater than 8, then compute the conditional probability that at least one die shows 6.",
        "Sums > 8 are 9(4), 10(3), 11(2), 12(1) -> 10/36 = 5/18. Among those 10 outcomes, pairs containing a 6 are (3,6),(6,3),(4,6),(6,4),(5,6),(6,5),(6,6) -> 7 outcomes. Conditional probability = 7/10 = 0.70.",
        "P(sum > 8) = 5/18 (27.8%); given sum > 8, P(at least one 6) = 7/10 (70%).",
    ),
)

# Extra tokamak/plasma tokens strictly forbidden from the preservation calibration corpus.
_PRESERVATION_FORBIDDEN_EXTRA: tuple[str, ...] = (
    "tokamak",
    "plasma",
    "diii-d",
    "diiid",
    "mast",
    "efit",
    "q95",
    "q_95",
    "beta_n",
    "betan",
    "thomson",
    "pedestal",
    "shafranov",
    "divertor",
    "troyon",
    "spitzer",
    "alfven",
    "greenwald",
    "collisionality",
    "lundquist",
)


def assert_preservation_corpus_disjoint() -> None:
    """Hard anti-leakage guard: preservation prompts, think traces, and answers must have 0% overlap with eval/plasma."""
    joined = "\n".join(f"{q}\n{th}\n{ans}" for q, th, ans in DISJOINT_PRESERVATION_CORPUS).lower()
    for term in tuple(FORBIDDEN_OVERLAP_TERMS) + _PRESERVATION_FORBIDDEN_EXTRA:
        if term.lower() in joined:
            raise AssertionError(f"Preservation corpus contains forbidden term {term!r}")
    ret_prompts = {it.prompt.strip().lower() for it in build_general_retention_suite()}
    law_prompts = {it.prompt.strip().lower() for it in build_text_law_knowledge_suite_v2()} | {
        it.prompt.strip().lower() for it in build_text_law_knowledge_suite_v3()
    }
    for q, _th, _ans in DISJOINT_PRESERVATION_CORPUS:
        low = q.strip().lower()
        if low in ret_prompts or low in law_prompts:
            raise AssertionError(f"Preservation corpus overlaps eval prompt: {q[:80]!r}")


def _realexp_ratio_think_and_answer(rec: dict[str, Any], obs_x: dict[str, float], obs_y: dict[str, float]) -> tuple[str, str]:
    """Build Buckingham-Pi ratio-only `<think>` trace strictly on DIII-D train RealExp records (zero absolute scales)."""
    tid = str(rec["task_id"])
    ans = str(rec["answer"])
    hi = "State X" if ans == "X" else "State Y"
    r_pe = float(obs_y["pe_mean"]) / max(float(obs_x["pe_mean"]), 1e-4)
    r_ip = float(obs_y["ip_MA"]) / max(float(obs_x["ip_MA"]), 1e-4)
    r_bt = float(obs_y["bt_T"]) / max(float(obs_x["bt_T"]), 1e-4)
    r_a = float(obs_y["a_m"]) / max(float(obs_x["a_m"]), 1e-4)
    r_tp = float(obs_y["te_peaking"]) / max(float(obs_x["te_peaking"]), 1e-4)
    r_ped = float(obs_y["edge_pedestal_ratio"]) / max(float(obs_x["edge_pedestal_ratio"]), 1e-4)
    r_q95 = float(obs_y["q95"]) / max(float(obs_x["q95"]), 1e-4)
    d_dpe = float(obs_y["dpe_dt_rel"]) - float(obs_x["dpe_dt_rel"])
    d_dip = float(obs_y["dip_dt_rel"]) - float(obs_x["dip_dt_rel"])
    if tid == "T1_beta_n":
        th = (
            f"From decoded dimensionless ratios: <n_e*T_e>_prof(Y/X)={r_pe:.3f}x, "
            f"I_p(Y/X)={r_ip:.3f}x, B_T(Y/X)={r_bt:.3f}x, a(Y/X)={r_a:.3f}x, "
            f"T_peak(Y/X)={r_tp:.3f}x, ped(Y/X)={r_ped:.3f}x. "
            f"Because normalized beta scales with thermal+fast-ion pressure divided by (I_p*B_T/a) and shaping, "
            f"{hi} achieves the higher normalized beta_N."
        )
    elif tid == "T2_li":
        th = (
            f"From decoded dimensionless ratios: T_peak(Y/X)={r_tp:.3f}x (Spitzer j ~ T_e^(3/2)), "
            f"ped(Y/X)={r_ped:.3f}x, q_95(Y/X)={r_q95:.3f}x, and dI_p/dt diff (Y-X)={d_dip:+.3f}/s "
            f"(negative current ramp peaks core current density). "
            f"Combining resistivity peaking, edge pedestal, and inductive ramp history yields higher internal inductance l_i in {hi}."
        )
    else:  # T3_dbeta_dt
        th = (
            f"From decoded causal trends and ratios: dp_e/dt diff (Y-X)={d_dpe:+.3f}/s, "
            f"dI_p/dt diff (Y-X)={d_dip:+.3f}/s, <n_e*T_e>_prof(Y/X)={r_pe:.3f}x, ped(Y/X)={r_ped:.3f}x. "
            f"Over the next ~85 ms, stored-energy vs magnetic-pressure evolution gives a more positive d(beta_N)/dt in {hi}."
        )
    return th, f"{hi} has the higher value.\nANSWER: {ans}"


def format_v2_ratio_slot_block(
    slot_token: str,
    n_cspd: int = 0,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> str:
    """Channel-tagged slot block using unambiguous `<n_e*T_e>_prof` naming, optionally prefixed by CSPD slots."""
    if n_cspd < 0:
        raise ValueError(f"n_cspd must be >= 0, got {n_cspd}")
    lines = ["Encoded continuous plasma channels (State X, State Y):"]
    if n_cspd > 0:
        lines.append(f"Steering prefix: {slot_token * int(n_cspd)}")
    for k, sym, _ in get_observable_channels(include_shaping, include_virial):
        lines.append(f"{_v2_sym(k, sym)}: X={slot_token} Y={slot_token}")
    return "\n".join(lines)


def build_singlepass_internal_readout_prompt(
    rec: dict[str, Any],
    slot_token: str,
    n_cspd: int = 0,
    question_field: str = "question",
    include_shaping: bool = False,
    include_virial: bool = False,
) -> str:
    """Single-pass QA prompt: decode 12/14/16 dimensionless ratios inside `<think>`, then solve the physics question."""
    q_text = _resolve_record_question(rec, question_field)
    chans = get_observable_channels(include_shaping, include_virial)
    if include_virial:
        signed_note = "(and signed delta_bot, li_vir, sol_norm plus causal rates)"
    elif include_shaping:
        signed_note = "(and signed delta_bot plus causal rates)"
    else:
        signed_note = "(and signed causal rates)"
    return (
        f"{q_text}\n\n"
        f"Inside your thinking, first decode all {len(chans)} dimensionless State Y / State X physical channel ratios "
        f"{signed_note} from the encoded continuous channels below in exact symbol(Y)/symbol(X) = <ratio> "
        "format, then apply tokamak physics equations concisely (no LaTeX display blocks), and end with one exact "
        "final line: ANSWER: X or ANSWER: Y.\n\n"
        f"{format_v2_ratio_slot_block(slot_token, n_cspd=n_cspd, include_shaping=include_shaping, include_virial=include_virial)}"
    )


def swap_record_xy(rec: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of `rec` with `(state_x, state_y)`, binary `answer`, and side scalars swapped."""
    swapped = dict(rec)
    swapped["state_x"] = rec["state_y"]
    swapped["state_y"] = rec["state_x"]
    if rec.get("answer") == "X":
        swapped["answer"] = "Y"
    elif rec.get("answer") == "Y":
        swapped["answer"] = "X"
    if "target_x" in rec and "target_y" in rec:
        swapped["target_x"] = rec["target_y"]
        swapped["target_y"] = rec["target_x"]
    if "proxy_x" in rec and "proxy_y" in rec:
        swapped["proxy_x"] = rec["proxy_y"]
        swapped["proxy_y"] = rec["proxy_x"]
    return swapped


def apply_buckingham_shift_to_observables(
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    dim_shift: list[float] | None,
    preserve_signed_mean: bool = False,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Apply Buckingham-Pi log-scale shift to `(obs_x, obs_y)`.

    Positive channels shift `obs_y` by `exp(sh[c])`. When `preserve_signed_mean=True`, signed rate
    channels scale BOTH `obs_x` and `obs_y` by `exp(sh[c])` (time-scale equivariance).
    """
    ox_out = dict(obs_x)
    oy_out = dict(obs_y)
    if dim_shift is None:
        return ox_out, oy_out
    for idx_c, (k_c, _sym_c, is_s_c) in enumerate(get_observable_channels(include_shaping, include_virial)):
        sh_v = float(dim_shift[idx_c])
        if sh_v == 0.0:
            continue
        mult = math.exp(sh_v)
        if not is_s_c:
            oy_out[k_c] = float(obs_y[k_c]) * mult
        elif preserve_signed_mean:
            ox_out[k_c] = float(obs_x[k_c]) * mult
            oy_out[k_c] = float(obs_y[k_c]) * mult
    return ox_out, oy_out


def build_obs_supervision_targets(
    ox_list: list[dict[str, float]],
    oy_list: list[dict[str, float]],
    dim_shift: list[list[float]] | None,
    preserve_signed_mean: bool,
    device: torch.device | str,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct `(ratio_tgt[B, C], tgt_xy[B, 2C])` for encoder prewarm and SFT supervision."""
    tx_rows: list[list[float]] = []
    ty_rows: list[list[float]] = []
    for idx, (ox, oy) in enumerate(zip(ox_list, oy_list)):
        sh = dim_shift[idx] if dim_shift is not None else None
        ox_s, oy_s = apply_buckingham_shift_to_observables(
            ox,
            oy,
            sh,
            preserve_signed_mean=preserve_signed_mean,
            include_shaping=include_shaping,
            include_virial=include_virial,
        )
        tx_rows.append(_encode_obs_target_vec(ox_s, include_shaping=include_shaping, include_virial=include_virial))
        ty_rows.append(_encode_obs_target_vec(oy_s, include_shaping=include_shaping, include_virial=include_virial))
    tx_t = torch.tensor(tx_rows, dtype=torch.float32, device=device)
    ty_t = torch.tensor(ty_rows, dtype=torch.float32, device=device)
    ratio_tgt = ty_t - tx_t
    x_slot = -0.5 * ratio_tgt
    y_slot = 0.5 * ratio_tgt
    if preserve_signed_mean:
        signed_idxs = [i for i, (_k, _s, is_s) in enumerate(get_observable_channels(include_shaping, include_virial)) if is_s]
        x_slot = x_slot.clone()
        y_slot = y_slot.clone()
        x_slot[:, signed_idxs] = tx_t[:, signed_idxs]
        y_slot[:, signed_idxs] = ty_t[:, signed_idxs]
    tgt_xy = torch.stack([x_slot, y_slot], dim=2).reshape(len(ox_list), -1)
    return ratio_tgt, tgt_xy


def build_obs_supervision_masks(
    ox_list: list[dict[str, float]],
    oy_list: list[dict[str, float]],
    device: torch.device | str,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(mx[B, C], m_pair[B, C], m_xy[B, 2C])` valid-label masks (`0.0` where intentionally masked)."""
    mx = torch.tensor(
        [_encode_obs_valid_mask(ox, include_shaping=include_shaping, include_virial=include_virial) for ox in ox_list],
        dtype=torch.float32,
        device=device,
    )
    my = torch.tensor(
        [_encode_obs_valid_mask(oy, include_shaping=include_shaping, include_virial=include_virial) for oy in oy_list],
        dtype=torch.float32,
        device=device,
    )
    m_pair = mx * my
    m_xy = torch.stack([m_pair, m_pair], dim=2).reshape(len(ox_list), -1)
    return mx, m_pair, m_xy


def build_prefix_only_readout_target(
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    *,
    include_shaping: bool = False,
    include_virial: bool = False,
    tail_mode: str = "legacy",
) -> str:
    """Build Loss-Masked Prefix-Only readout target inside `<think>` (zero `</think>`, zero prose, zero `ANSWER:`)."""
    ratio_lines = format_v2_ratio_readout_target(
        obs_x, obs_y, include_shaping=include_shaping, include_virial=include_virial
    )
    if tail_mode == "think_cue":
        tail = "\n\nNow I will apply the relevant tokamak physics equations step by step before closing my thinking and giving the final verdict:\n"
    else:
        tail = "\n\nPhysics comparison:\n"
    return f"Decoded dimensionless ratios State Y / State X:\n{ratio_lines}{tail}"


def build_prefix_only_sft_example(
    processor: Any,
    prompt: str,
    obs_x: dict[str, float],
    obs_y: dict[str, float],
    system_prompt: str = CONCISE_NO_LATEX_SYS,
    *,
    include_shaping: bool = False,
    include_virial: bool = False,
    tail_mode: str = "legacy",
    mask_line_prefixes: tuple[str, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize a Loss-Masked Prefix-Only SFT example supervising ONLY the ratio readout inside `<think>`."""
    prompt_ids = apply_chat_template_with_slots(
        processor, prompt, system_prompt=system_prompt, enable_thinking=True
    )[0]
    target_text = build_prefix_only_readout_target(
        obs_x, obs_y, include_shaping=include_shaping, include_virial=include_virial, tail_mode=tail_mode
    )
    if "</think>" in target_text or "ANSWER:" in target_text:
        raise AssertionError("prefix_only readout target must never contain </think> or ANSWER:")
    eos_id = processor.tokenizer.eos_token_id
    resp_ids_list, resp_lbl_list = _tokenize_with_line_masks(processor.tokenizer, target_text, mask_line_prefixes)
    if eos_id is not None and int(eos_id) in resp_ids_list:
        raise AssertionError(f"EOS token id {eos_id} must not appear in prefix_only target!")
    resp_t = torch.tensor(resp_ids_list, dtype=torch.long)
    lbl_t = torch.tensor(resp_lbl_list, dtype=torch.long)
    full_ids = torch.cat([prompt_ids, resp_t], dim=0).unsqueeze(0)
    labels = torch.cat([torch.full_like(prompt_ids, -100), lbl_t], dim=0).unsqueeze(0)
    return full_ids, labels


def init_cspd_tokens(
    n_tokens: int,
    embed_weight: torch.Tensor,
    seed: int | None = None,
) -> nn.Parameter:
    """Create `(n_tokens, d_model)` FP32 learnable CSPD soft-prompt steering tokens scaled to embed RMS."""
    if n_tokens <= 0:
        raise ValueError(f"n_tokens must be positive, got {n_tokens}")
    d_model = int(embed_weight.shape[1])
    w_rms = float(embed_weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-5).item())
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed) + 1337)
    init_t = torch.randn((int(n_tokens), d_model), generator=gen, dtype=torch.float32) * w_rms
    return nn.Parameter(init_t.to(device=embed_weight.device))


def prepend_cspd_embeddings(
    lm_emb: torch.Tensor,
    cspd_tokens: torch.Tensor | None,
) -> torch.Tensor:
    """Prepend `(n_cspd, D)` CSPD steering tokens right before `(B, K, D)` plasma slot embeddings."""
    if cspd_tokens is None or int(cspd_tokens.shape[0]) == 0:
        return lm_emb
    bsz = int(lm_emb.shape[0])
    prefix = cspd_tokens.to(device=lm_emb.device, dtype=lm_emb.dtype).unsqueeze(0).expand(bsz, -1, -1)
    return torch.cat([prefix, lm_emb], dim=1)


def save_cspd_tokens(cspd_tokens: torch.Tensor, out_dir: Path) -> dict[str, Any]:
    """Save CSPD steering tokens to `cspd_tokens.pt` inside `out_dir` with SHA-256 provenance."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "cspd_tokens.pt"
    t_cpu = cspd_tokens.detach().cpu().float()
    torch.save(
        {"cspd_tokens": t_cpu, "n_cspd_tokens": int(t_cpu.shape[0]), "d_model": int(t_cpu.shape[1])},
        path,
    )
    return {
        "file": path.name,
        "n_cspd_tokens": int(t_cpu.shape[0]),
        "d_model": int(t_cpu.shape[1]),
        "sha256": sha256_file(path),
    }


def load_cspd_tokens(
    ckpt_dir: Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    expected_sha256: str | None = None,
) -> torch.Tensor:
    """Load and verify `cspd_tokens.pt` from `ckpt_dir`."""
    path = ckpt_dir / "cspd_tokens.pt"
    actual = sha256_file(path)
    if expected_sha256 and actual != expected_sha256:
        raise AssertionError(f"cspd_tokens.pt SHA-256 mismatch: {actual} vs {expected_sha256}")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    t = obj["cspd_tokens"] if isinstance(obj, dict) else obj
    return t.to(device=device, dtype=dtype if dtype is not None else t.dtype)


class TokenMaskState:
    """Shared prefill-only token-mask controller for Token-Masked LoRA layers.

    Holds an optional `(B, L)` boolean/float mask aligned to the current prefill batch.
    Whenever `mask is None`, on any `L=1` autoregressive decode step, or on shape mismatch,
    patched PEFT LoRA layers skip adapter computation and return `base_layer(x)` bitwise identically.
    """

    def __init__(self) -> None:
        self.mask: torch.Tensor | None = None

    @contextlib.contextmanager
    def active_mask(self, mask: torch.Tensor | None):
        prev = self.mask
        self.mask = mask
        try:
            yield
        finally:
            self.mask = prev


def build_slot_token_mask(
    input_ids: torch.Tensor,
    slot_token_id: int,
    conv_tail: int = 0,
) -> torch.Tensor:
    """Build causal boolean mask marking every `slot_token_id` plus `conv_tail` trailing positions."""
    if conv_tail < 0:
        raise ValueError(f"conv_tail must be >= 0, got {conv_tail}")
    base = input_ids == int(slot_token_id)
    if conv_tail == 0:
        return base
    out = base.clone()
    seq_len = int(base.shape[-1])
    for shift in range(1, int(conv_tail) + 1):
        if shift < seq_len:
            out[..., shift:] |= base[..., :-shift]
    return out


def patch_lora_modules_with_token_mask(
    peft_model: nn.Module,
    mask_state: TokenMaskState,
) -> int:
    """Patch every PEFT `lora.Linear` module in `peft_model` to gate its LoRA delta by `mask_state`.

    Returns the exact number of patched LoRA modules. Pure text (`mask is None`), all `L=1`
    decode steps, and mismatched sequence lengths bypass LoRA completely (bitwise base identity).
    """
    lora_mods = _find_lora_modules(peft_model)

    def _make_forward(mod_ref: nn.Module):
        def _masked_forward(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            kwargs.pop("adapter_names", None)
            if getattr(mod_ref, "disable_adapters", False) or getattr(mod_ref, "merged", False):
                return mod_ref.base_layer(x, *args, **kwargs)
            m = mask_state.mask
            if (
                m is None
                or x.ndim != 3
                or int(x.shape[1]) == 1
                or tuple(x.shape[:2]) != tuple(m.shape[:2])
            ):
                return mod_ref.base_layer(x, *args, **kwargs)

            result = mod_ref.base_layer(x, *args, **kwargs)
            result_dtype = result.dtype
            active_adapters = getattr(mod_ref, "active_adapters", ["default"])
            lora_dropout_dict = getattr(mod_ref, "lora_dropout", None)
            total_delta: torch.Tensor | None = None
            for active_adapter in active_adapters:
                if active_adapter not in mod_ref.lora_A:
                    continue
                lora_a = mod_ref.lora_A[active_adapter]
                lora_b = mod_ref.lora_B[active_adapter]
                drop = (
                    lora_dropout_dict[active_adapter]
                    if (lora_dropout_dict is not None and active_adapter in lora_dropout_dict)
                    else None
                )
                sc = mod_ref.scaling[active_adapter]
                x_cast = (
                    mod_ref._cast_input_dtype(x, lora_a.weight.dtype)
                    if hasattr(mod_ref, "_cast_input_dtype")
                    else x.to(dtype=lora_a.weight.dtype)
                )
                x_drop = drop(x_cast) if drop is not None else x_cast
                delta = (lora_b(lora_a(x_drop)) * sc).to(dtype=result_dtype)
                total_delta = delta if total_delta is None else (total_delta + delta)

            if total_delta is None:
                return result
            m_dev = m.to(device=result.device)
            m_bool = m_dev.bool().unsqueeze(-1)
            if m_dev.dtype == torch.bool:
                return torch.where(m_bool, result + total_delta, result)
            m_scale = m_dev.to(dtype=result_dtype).unsqueeze(-1)
            return torch.where(m_bool, result + m_scale * total_delta, result)

        return _masked_forward

    for mod in lora_mods.values():
        if not hasattr(mod, "_orig_forward_before_token_mask"):
            mod._had_instance_forward_before_token_mask = "forward" in mod.__dict__
            mod._orig_forward_before_token_mask = mod.__dict__.get("forward")
        mod._token_mask_state = mask_state
        mod.forward = _make_forward(mod)
    return len(lora_mods)


def parse_singlepass_think_ratios(
    text: str,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> dict[str, float]:
    """Parse internal `<think>` decoded dimensionless Y/X ratios (and signed diffs) from single-pass output."""
    think_part = text.split("</think>")[0] if "</think>" in text else text
    out: dict[str, float] = {}
    for key, sym, is_signed in get_observable_channels(include_shaping, include_virial):
        cand_syms = list(dict.fromkeys((_v2_sym(key, sym, v3_clean_names=False), _v2_sym(key, sym, v3_clean_names=True))))
        for dsym in cand_syms:
            if is_signed:
                pat = re.escape(dsym) + r"\s*:\s*X\s*=\s*([+-]?\d+(?:\.\d+)?)\s*(?:/s)?\s*\|\s*Y\s*=\s*([+-]?\d+(?:\.\d+)?)"
                m = re.search(pat, think_part)
                if m:
                    try:
                        out[key] = float(m.group(2)) - float(m.group(1))
                        break
                    except ValueError:
                        pass
            else:
                pat = re.escape(dsym) + r"\(Y\)/" + re.escape(dsym) + r"\(X\)\s*=\s*([+-]?\d+(?:\.\d+)?)"
                m = re.search(pat, think_part)
                if m:
                    try:
                        out[key] = float(m.group(1))
                        break
                    except ValueError:
                        pass
    return out


def _find_lora_modules(peft_model: nn.Module) -> dict[str, nn.Module]:
    """Return `{module_name: lora_layer}` for every PEFT LoRA Linear module with `default` adapter."""
    found: dict[str, nn.Module] = {}
    for name, mod in peft_model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in getattr(mod, "lora_A", {}):
            found[name] = mod
    if not found:
        raise RuntimeError("No PEFT LoRA modules found in model!")
    return found


@torch.no_grad()
def compute_nullspace_bases_chunked(
    base_model: nn.Module,
    lora_module_names: list[str],
    tokenized_batches: list[dict[str, torch.Tensor]],
    basis_dim: int,
    chunk_size: int = 24,
    store_device: torch.device | str = "cpu",
    store_dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Collect input-activation Gram matrices `K = X^T X / N` in chunks and extract bottom-`k` eigenvectors.

    Returns:
      - `bases`: `{lora_module_name: U_null}` with shape `(d_in, k)` where columns are orthonormal bottom-`k`
        eigenvectors of `K` (smallest eigenvalues = minimum energy on preserved activations!).
      - `summary`: aggregate spectral diagnostics (`n_modules`, `mean_null_energy_ratio`, `max_null_energy_ratio`,
        `n_tokens_calibrated`).
    """
    mod_by_name = dict(base_model.named_modules())
    bases: dict[str, torch.Tensor] = {}
    energy_ratios: list[float] = []
    total_tokens = 0
    t0 = time.perf_counter()

    # Process modules in chunks so peak Gram VRAM stays bounded (< 5 GB even on 12288-wide MLPs!)
    for start in range(0, len(lora_module_names), chunk_size):
        chunk_names = lora_module_names[start : start + chunk_size]
        grams: dict[str, torch.Tensor] = {}
        counts: dict[str, int] = defaultdict(int)
        cur_attn_mask: list[torch.Tensor | None] = [None]
        hooks = []

        def _make_hook(mname: str):
            def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                x = inp[0].detach()
                msk = cur_attn_mask[0]
                if msk is not None and x.ndim == 3 and msk.shape[:2] == x.shape[:2]:
                    x2 = x[msk.to(device=x.device).bool()].float()
                else:
                    x2 = x.reshape(-1, x.shape[-1]).float()
                if x2.numel() == 0:
                    return
                g = x2.T @ x2  # (d_in, d_in) in FP32 on module device
                if mname not in grams:
                    grams[mname] = g
                else:
                    grams[mname].add_(g)
                counts[mname] += int(x2.shape[0])

            return _hook

        for nm in chunk_names:
            target = mod_by_name[nm]
            # Hook the underlying base_layer when wrapped by PEFT, or the Linear itself
            hook_target = getattr(target, "base_layer", target)
            hooks.append(hook_target.register_forward_pre_hook(_make_hook(nm)))

        try:
            for batch in tokenized_batches:
                cur_attn_mask[0] = batch.get("attention_mask")
                clear_model_rope_deltas(base_model)
                _ = base_model(**batch, use_cache=False)
        finally:
            cur_attn_mask[0] = None
            for h in hooks:
                h.remove()

        for nm in chunk_names:
            if nm not in grams:
                raise RuntimeError(f"Calibration forward pass never activated module {nm!r}")
            n_tok = max(counts[nm], 1)
            total_tokens = max(total_tokens, n_tok)
            k_mat = grams.pop(nm) / float(n_tok)
            # Symmetrize for numerical hygiene before eigh
            k_mat = 0.5 * (k_mat + k_mat.T)
            evals, evecs = torch.linalg.eigh(k_mat)  # ascending eigenvalues!
            d_in = int(evals.shape[0])
            k_eff = min(int(basis_dim), max(d_in - 1, 1))
            u_null = evecs[:, :k_eff].contiguous()  # (d_in, k_eff), exact orthonormal columns
            tot_e = float(evals.clamp_min(0.0).sum().item())
            null_e = float(evals[:k_eff].clamp_min(0.0).sum().item())
            # Normalized relative per-direction energy ratio: (mean null eigenvalue) / (mean total eigenvalue)
            rel_dir_energy = (null_e / max(k_eff, 1)) / max(tot_e / max(d_in, 1), 1e-12)
            energy_ratios.append(rel_dir_energy)
            bases[nm] = u_null.to(device=store_device, dtype=store_dtype)
            del k_mat, evals, evecs

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        "n_modules": len(bases),
        "basis_dim": int(basis_dim),
        "n_tokens_calibrated": int(total_tokens),
        "mean_rel_dir_energy": round(float(np.mean(energy_ratios)), 6),
        "median_rel_dir_energy": round(float(np.median(energy_ratios)), 6),
        "max_rel_dir_energy": round(float(np.max(energy_ratios)), 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return bases, summary


@torch.no_grad()
def apply_lora_null_init(
    peft_model: nn.Module,
    null_bases: dict[str, torch.Tensor],
    freeze_a: bool = True,
    row_norm_scale: float = 1.0 / math.sqrt(3.0),
) -> dict[str, Any]:
    """Initialize every PEFT `lora_A.default.weight` from the smallest-`r` null-space eigenvectors.

    Sets `lora_B.default.weight = 0` (zero initial perturbation) and optionally freezes `lora_A`
    (`requires_grad = False`, exact `LoRA-Null` Tang et al. arXiv:2503.02659).
    """
    lora_mods = _find_lora_modules(peft_model)
    n_init = 0
    n_frozen_params = 0
    for nm, mod in lora_mods.items():
        if nm not in null_bases:
            raise KeyError(f"Missing null-space basis for LoRA module {nm!r}")
        a_lin = mod.lora_A["default"]
        b_lin = mod.lora_B["default"]
        r, d_in = int(a_lin.weight.shape[0]), int(a_lin.weight.shape[1])
        u = null_bases[nm]
        if u.shape[0] != d_in or u.shape[1] < r:
            raise ValueError(f"Basis shape {tuple(u.shape)} incompatible with lora_A {(r, d_in)} for {nm}")
        # Rows of lora_A are the r smallest-eigenvalue unit eigenvectors scaled to Kaiming row-norm parity.
        a_init = (u[:, :r].T * float(row_norm_scale)).to(device=a_lin.weight.device, dtype=a_lin.weight.dtype)
        a_lin.weight.copy_(a_init)
        b_lin.weight.zero_()
        if freeze_a:
            a_lin.weight.requires_grad_(False)
            n_frozen_params += int(a_lin.weight.numel())
        n_init += 1
    return {
        "n_lora_modules_initialized": n_init,
        "freeze_a": bool(freeze_a),
        "n_frozen_a_params": n_frozen_params,
        "row_norm_scale": round(float(row_norm_scale), 6),
    }


@torch.no_grad()
def project_lora_a_to_nullspace(
    peft_model: nn.Module,
    null_bases: dict[str, torch.Tensor],
) -> None:
    """Factorized projection `A <- (A @ U_null) @ U_null^T` enforcing `lora_A` stays strictly in `span(U_null)`."""
    lora_mods = _find_lora_modules(peft_model)
    for nm, mod in lora_mods.items():
        a_w = mod.lora_A["default"].weight
        if not a_w.requires_grad:
            continue
        u = null_bases[nm].to(device=a_w.device, dtype=torch.float32)
        af = a_w.float()
        a_proj = (af @ u) @ u.T
        a_w.copy_(a_proj.to(dtype=a_w.dtype))


@torch.no_grad()
def apply_nb_lora_parameterization(
    peft_model: nn.Module,
    null_bases: dict[str, torch.Tensor],
    row_norm_scale: float = 1.0 / math.sqrt(3.0),
    basis_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Parameterize every PEFT LoRA module as structural NB-LoRA: `Delta W = (alpha/r) * B @ C @ N_s^T`.

    Stores frozen orthonormal basis `nb_basis` `(d_in, k)` as a non-persistent device buffer,
    freezes `lora_A.default.weight`, trains only `nb_coeff` `(r, k)` and `lora_B`, and guarantees
    AdamW updates never drift out of `span(N_s)` with zero per-step CPU<->GPU projections.
    """
    lora_mods = _find_lora_modules(peft_model)
    n_init = 0
    n_frozen_a = 0
    n_coeff_params = 0
    basis_bytes = 0

    def _make_nb_methods(mod_ref: nn.Module):
        def _compute_delta(x_in: torch.Tensor, apply_dropout: bool = True) -> torch.Tensor:
            lora_b = mod_ref.lora_B["default"]
            sc = float(mod_ref.scaling["default"])
            nb_c = mod_ref.nb_coeff
            nb_u = mod_ref.nb_basis
            lora_dropout_dict = getattr(mod_ref, "lora_dropout", None)
            drop = (
                lora_dropout_dict["default"]
                if (apply_dropout and lora_dropout_dict is not None and "default" in lora_dropout_dict)
                else None
            )
            x_cast = (
                mod_ref._cast_input_dtype(x_in, nb_c.dtype)
                if hasattr(mod_ref, "_cast_input_dtype")
                else x_in.to(dtype=nb_c.dtype)
            )
            x_drop = drop(x_cast) if drop is not None else x_cast
            a_eff = torch.matmul(nb_c.float(), nb_u.float().T).to(dtype=nb_c.dtype)
            h = F.linear(x_drop, a_eff)
            return lora_b(h) * sc

        def _nb_forward(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            kwargs.pop("adapter_names", None)
            if getattr(mod_ref, "disable_adapters", False) or getattr(mod_ref, "merged", False):
                return mod_ref.base_layer(x, *args, **kwargs)
            result = mod_ref.base_layer(x, *args, **kwargs)
            delta = _compute_delta(x, apply_dropout=True).to(dtype=result.dtype)
            return result + delta

        return _compute_delta, _nb_forward

    for nm, mod in lora_mods.items():
        if nm not in null_bases:
            raise KeyError(f"Missing null-space basis for NB-LoRA module {nm!r}")
        a_lin = mod.lora_A["default"]
        b_lin = mod.lora_B["default"]
        r, d_in = int(a_lin.weight.shape[0]), int(a_lin.weight.shape[1])
        u = null_bases[nm]
        if u.shape[0] != d_in or u.shape[1] < r:
            raise ValueError(f"Basis shape {tuple(u.shape)} incompatible with lora_A {(r, d_in)} for {nm}")
        k_dim = int(u.shape[1])
        target_basis_dtype = basis_dtype if basis_dtype is not None else u.dtype
        u_dev = u.to(device=a_lin.weight.device, dtype=target_basis_dtype).contiguous()
        mod.register_buffer("nb_basis", u_dev, persistent=False)
        basis_bytes += int(u_dev.numel() * u_dev.element_size())

        c_init = torch.zeros((r, k_dim), device=a_lin.weight.device, dtype=a_lin.weight.dtype)
        c_init[:, :r] = torch.eye(r, device=a_lin.weight.device, dtype=a_lin.weight.dtype) * float(row_norm_scale)
        mod.nb_coeff = nn.Parameter(c_init)
        n_coeff_params += int(c_init.numel())

        a_init = torch.matmul(c_init.float(), u_dev.float().T).to(device=a_lin.weight.device, dtype=a_lin.weight.dtype)
        a_lin.weight.copy_(a_init)
        a_lin.weight.requires_grad_(False)
        n_frozen_a += int(a_lin.weight.numel())
        b_lin.weight.zero_()
        b_lin.weight.requires_grad_(True)

        if not hasattr(mod, "_had_instance_forward_before_nb_lora"):
            mod._had_instance_forward_before_nb_lora = "forward" in mod.__dict__
            mod._orig_forward_before_nb_lora = mod.__dict__.get("forward")
        compute_fn, nb_fwd = _make_nb_methods(mod)
        mod.nb_lora_compute_delta = compute_fn
        mod.forward = nb_fwd
        n_init += 1

    return {
        "n_nb_lora_modules_initialized": n_init,
        "n_nb_coeff_params": n_coeff_params,
        "n_frozen_a_params": n_frozen_a,
        "basis_buffer_mb": round(basis_bytes / (1024.0 * 1024.0), 2),
        "row_norm_scale": round(float(row_norm_scale), 6),
    }


@torch.no_grad()
def fold_nb_lora_into_peft(peft_model: nn.Module) -> dict[str, Any]:
    """Fold structural NB-LoRA `A = C @ N_s^T` into standard PEFT `lora_A.default.weight` and restore vanilla forward."""
    lora_mods = _find_lora_modules(peft_model)
    n_folded = 0
    for mod in lora_mods.values():
        if not (hasattr(mod, "nb_coeff") and hasattr(mod, "nb_basis")):
            continue
        a_lin = mod.lora_A["default"]
        a_folded = torch.matmul(mod.nb_coeff.detach().float(), mod.nb_basis.detach().float().T)
        a_lin.weight.copy_(a_folded.to(device=a_lin.weight.device, dtype=a_lin.weight.dtype))
        if getattr(mod, "_had_instance_forward_before_nb_lora", False):
            mod.forward = mod._orig_forward_before_nb_lora
        elif "forward" in mod.__dict__:
            del mod.__dict__["forward"]
        for attr in ("_had_instance_forward_before_nb_lora", "_orig_forward_before_nb_lora", "nb_lora_compute_delta"):
            if hasattr(mod, attr):
                delattr(mod, attr)
        if "nb_coeff" in mod._parameters:
            del mod._parameters["nb_coeff"]
        if "nb_basis" in mod._buffers:
            del mod._buffers["nb_basis"]
        n_folded += 1
    return {"n_nb_lora_modules_folded": n_folded}


@torch.no_grad()
def audit_nullspace_separation(
    peft_model: nn.Module,
    pres_batches: list[dict[str, torch.Tensor]],
    plasma_inputs_embeds: list[tuple[torch.Tensor, torch.Tensor]],
    max_modules_sample: int = 32,
) -> dict[str, Any]:
    """Measure relative perturbation `||ΔW x|| / ||W x||` on preserved text vs spliced plasma slot tokens.

    Automatically respects `TokenMaskState` (reporting exact 0.0 on preserved text for token-masked LoRA)
    and unfolded `NB-LoRA` layers.
    """
    lora_mods = _find_lora_modules(peft_model)
    all_names = sorted(lora_mods.keys())
    step = max(1, len(all_names) // max_modules_sample)
    sampled = all_names[::step][:max_modules_sample]
    tm_state: TokenMaskState | None = next(
        (getattr(lora_mods[nm], "_token_mask_state", None) for nm in sampled if getattr(lora_mods[nm], "_token_mask_state", None) is not None),
        None,
    )

    def _collect_ratios(mode: str) -> list[float]:
        num_sq: dict[str, float] = defaultdict(float)
        den_sq: dict[str, float] = defaultdict(float)
        cur_mask: list[torch.Tensor | None] = [None]
        hooks = []

        def _make_hook(mname: str, mod_ref: nn.Module):
            def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                x = inp[0].detach()
                msk = cur_mask[0]
                has_3d_sel = msk is not None and x.ndim == 3 and tuple(msk.shape[:2]) == tuple(x.shape[:2])
                x_sel = x[msk.to(device=x.device).bool()] if has_3d_sel else x.reshape(-1, x.shape[-1])
                if x_sel.numel() == 0:
                    return
                base_out = mod_ref.base_layer(x_sel).float()
                mod_tm_state = getattr(mod_ref, "_token_mask_state", None)
                if mod_tm_state is not None:
                    tm = mod_tm_state.mask
                    if tm is None or x.ndim != 3 or int(x.shape[1]) == 1 or tuple(x.shape[:2]) != tuple(tm.shape[:2]):
                        delta_out = torch.zeros_like(base_out)
                    else:
                        tm_b = tm.to(device=x.device).bool()
                        tm_sel = tm_b[msk.to(device=x.device).bool()] if has_3d_sel else tm_b.reshape(-1)
                        a_out = mod_ref.lora_A["default"](x_sel.to(dtype=mod_ref.lora_A["default"].weight.dtype))
                        raw_delta = float(mod_ref.scaling["default"]) * mod_ref.lora_B["default"](a_out).float()
                        delta_out = torch.where(tm_sel.unsqueeze(-1), raw_delta, torch.zeros_like(raw_delta))
                elif hasattr(mod_ref, "nb_lora_compute_delta"):
                    delta_out = mod_ref.nb_lora_compute_delta(x_sel, apply_dropout=False).float()
                else:
                    a_out = mod_ref.lora_A["default"](x_sel.to(dtype=mod_ref.lora_A["default"].weight.dtype))
                    b_out = mod_ref.lora_B["default"](a_out).float()
                    sc = float(mod_ref.scaling["default"])
                    delta_out = sc * b_out
                num_sq[mname] += float(delta_out.pow(2).sum().item())
                den_sq[mname] += float(base_out.pow(2).sum().item())

            return _hook

        for nm in sampled:
            hooks.append(lora_mods[nm].register_forward_pre_hook(_make_hook(nm, lora_mods[nm])))

        try:
            if mode == "pres":
                ctx = tm_state.active_mask(None) if tm_state is not None else contextlib.nullcontext()
                with ctx:
                    for b in pres_batches:
                        am = b.get("attention_mask")
                        cur_mask[0] = am.bool() if am is not None else None
                        clear_model_rope_deltas(peft_model)
                        _ = peft_model(**b, use_cache=False)
            elif mode == "plasma_slots":
                for emb, msk in plasma_inputs_embeds:
                    cur_mask[0] = msk.bool()
                    ctx = tm_state.active_mask(msk.bool()) if tm_state is not None else contextlib.nullcontext()
                    with ctx:
                        clear_model_rope_deltas(peft_model)
                        _ = peft_model(
                            inputs_embeds=emb,
                            attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=emb.device),
                            use_cache=False,
                        )
            else:
                cur_mask[0] = None
                for emb, msk in plasma_inputs_embeds:
                    ctx = tm_state.active_mask(msk.bool()) if tm_state is not None else contextlib.nullcontext()
                    with ctx:
                        clear_model_rope_deltas(peft_model)
                        _ = peft_model(
                            inputs_embeds=emb,
                            attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=emb.device),
                            use_cache=False,
                        )
        finally:
            cur_mask[0] = None
            for h in hooks:
                h.remove()

        return [math.sqrt(num_sq[nm] / max(den_sq[nm], 1e-12)) for nm in sampled if den_sq[nm] > 0.0]

    pres_r = _collect_ratios("pres")
    plas_slot_r = _collect_ratios("plasma_slots")
    plas_full_r = _collect_ratios("plasma_full")
    pres_mean = float(np.mean(pres_r)) if pres_r else 0.0
    plas_slot_mean = float(np.mean(plas_slot_r)) if plas_slot_r else 0.0
    plas_full_mean = float(np.mean(plas_full_r)) if plas_full_r else 0.0
    return {
        "n_modules_audited": len(sampled),
        "pres_delta_rel_norm": round(pres_mean, 6),
        "plasma_delta_rel_norm": round(plas_slot_mean, 6),
        "plasma_full_seq_delta_rel_norm": round(plas_full_mean, 6),
        "selectivity_ratio_plasma_over_pres": round(plas_slot_mean / max(pres_mean, 1e-8), 3),
    }


@torch.no_grad()
def generate_batch_spliced_bfthink_masked(
    model: Any,
    processor: Any,
    prompts: list[str],
    plasma_embeds_list: list[torch.Tensor],
    slot_token_id: int,
    mask_state: TokenMaskState | None = None,
    conv_tail: int = 0,
    think_max_new_tokens: int = 1536,
    final_max_new_tokens: int = 512,
    batch_size: int = 32,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    top_p: float = 0.9,
    seed: int | None = None,
) -> list[GenerationResult]:
    """Batched spliced `bfThink` generation with exact left-padded prefill `TokenMaskState` alignment.

    Activates `mask_state.mask` of shape `(B, max_len)` aligned to each sequence's left-padded
    spliced slot positions (+ `conv_tail` trailing causal tokens) during BOTH Stage-1 prefill and
    Stage-2 budget-forced continuation prefill, while all `L=1` decode steps stay exact 0.0 delta.
    """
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
        base_mask_list: list[torch.Tensor] = []
        for idx in range(start, end):
            in_ids = apply_chat_template_with_slots(
                processor, prompts[idx], system_prompt=system_prompt, enable_thinking=True
            ).to(device=embed_dev)
            pe = plasma_embeds_list[idx].unsqueeze(0).to(device=embed_dev, dtype=embed_dtype)
            spliced = splice_plasma_embeddings(embed_layer, in_ids, pe, slot_token_id=slot_token_id)[0]
            base_embeds_list.append(spliced)
            slot_m = build_slot_token_mask(in_ids, slot_token_id=slot_token_id, conv_tail=conv_tail)[0]
            base_mask_list.append(slot_m)

        def _gen(
            e_list: list[torch.Tensor],
            m_list: list[torch.Tensor],
            max_tok: int,
            cur_seed: int | None,
            *,
            normalize_think: bool = False,
        ) -> list[GenerationResult]:
            bs = len(e_list)
            max_len = max(int(t.shape[0]) for t in e_list)
            pad_vec = embed_layer(torch.tensor([pad_id], dtype=torch.long, device=embed_dev))[0]
            padded = pad_vec.view(1, 1, -1).expand(bs, max_len, -1).clone()
            attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=embed_dev)
            tok_mask = torch.zeros((bs, max_len), dtype=torch.bool, device=embed_dev) if mask_state is not None else None
            for j, emb in enumerate(e_list):
                seq_l = int(emb.shape[0])
                offset = max_len - seq_l
                padded[j, offset:, :] = emb
                attn_mask[j, offset:] = 1
                if tok_mask is not None:
                    tok_mask[j, offset:] = m_list[j].to(device=embed_dev, dtype=torch.bool)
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
            ctx = mask_state.active_mask(tok_mask) if mask_state is not None else contextlib.nullcontext()
            try:
                with ctx:
                    out_ids = model.generate(inputs_embeds=padded, attention_mask=attn_mask, **gen_kw)
            finally:
                clear_model_rope_deltas(model)
            gen_ids = (
                out_ids[:, max_len:].cpu()
                if (int(out_ids.shape[1]) > max_tok and int(out_ids.shape[1]) >= max_len)
                else out_ids.cpu()
            )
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

        st1 = _gen(base_embeds_list, base_mask_list, think_max_new_tokens, seed, normalize_think=True)
        for r1_i in st1:
            if r1_i.token_ids is not None and r1_i.stage1_token_ids is None:
                r1_i.stage1_token_ids = tuple(r1_i.token_ids)
                r1_i.suffix_token_ids = ()
                r1_i.stage2_token_ids = ()
        cont_idxs: list[int] = []
        cont_embeds: list[torch.Tensor] = []
        cont_masks: list[torch.Tensor] = []
        cont_sfxs: list[str] = []
        cont_sfx_tuples: list[tuple[int, ...]] = []
        for j, r1 in enumerate(st1):
            if not needs_think_finalization(r1):
                out[start + j] = r1
            else:
                sfx = select_finalization_suffix(r1, closed_fallback_suffix="\nANSWER:")
                s1_t = tuple(int(x) for x in (r1.token_ids or ()))
                sfx_t = tuple(int(x) for x in processor.tokenizer.encode(sfx, add_special_tokens=False)) if sfx else ()
                s1_ids = torch.tensor(list(s1_t), dtype=torch.long, device=embed_dev)
                sfx_ids = torch.tensor(list(sfx_t), dtype=torch.long, device=embed_dev)
                chunks = [base_embeds_list[j]]
                if s1_ids.numel() > 0:
                    chunks.append(embed_layer(s1_ids))
                if sfx_ids.numel() > 0:
                    chunks.append(embed_layer(sfx_ids))
                cont_idxs.append(j)
                cont_embeds.append(torch.cat(chunks, dim=0))
                tail_len = int(s1_ids.numel()) + int(sfx_ids.numel())
                cont_masks.append(
                    torch.cat([base_mask_list[j], torch.zeros(tail_len, dtype=torch.bool, device=embed_dev)], dim=0)
                )
                cont_sfxs.append(sfx)
                cont_sfx_tuples.append(sfx_t)
        if cont_idxs:
            st2 = _gen(cont_embeds, cont_masks, final_max_new_tokens, (seed + 997) if seed is not None else None)
            for j, sfx, sfx_t, r2 in zip(cont_idxs, cont_sfxs, cont_sfx_tuples, st2):
                r1 = st1[j]
                s1_t = tuple(int(x) for x in (r1.token_ids or ()))
                s2_t = tuple(int(x) for x in (r2.token_ids or ()))
                out[start + j] = GenerationResult(
                    r1.text + sfx + r2.text,
                    r1.new_tokens + r2.new_tokens,
                    r2.hit_max_tokens,
                    r2.stop_token_id,
                    True,
                    s1_t + sfx_t + s2_t,
                    stage1_token_ids=s1_t,
                    suffix_token_ids=sfx_t,
                    stage2_token_ids=s2_t,
                )
    return out


def _is_unclosed_think(text: str) -> bool:
    """Return True if `text` lacks a closing `</think>` tag or opens `<think>` after the last `</think>`."""
    return _rt_is_unclosed_think(text)


def compute_eval_hygiene_diagnostics(
    recs: list[dict[str, Any]],
    gens: list[GenerationResult],
    preds: list[str | None],
    parsed_th: list[dict[str, float]],
    *,
    include_shaping: bool = False,
    include_virial: bool = False,
) -> dict[str, Any]:
    """Compute Phase A1-v2/P2/P5 eval hygiene telemetry: unclosed thinks, P(pred=Y), order_flip_rate, readout_ceiling."""
    n_unclosed = sum(1 for g in gens if _is_unclosed_think(g.text))
    n_pred_x = sum(1 for p in preds if p == "X")
    n_pred_y = sum(1 for p in preds if p == "Y")
    n_parsed = n_pred_x + n_pred_y
    pred_y_rate = round(n_pred_y / n_parsed, 4) if n_parsed > 0 else None

    ax_x: dict[str, int] = defaultdict(int)
    ax_y: dict[str, int] = defaultdict(int)
    by_pair: dict[str, list[tuple[dict[str, Any], str | None, str | None]]] = defaultdict(list)

    pos_log_errs: list[float] = []
    read_ok_reason_fail = 0
    ceil_ax_hits: dict[str, int] = defaultdict(int)
    ceil_ax_tot: dict[str, int] = defaultdict(int)
    chans = get_observable_channels(include_shaping, include_virial)

    for rec, pred, pd in zip(recs, preds, parsed_th):
        ax = str(rec["axis"])
        tid = str(rec["task_id"])
        if pred == "X":
            ax_x[ax] += 1
        elif pred == "Y":
            ax_y[ax] += 1

        if "state_x" in rec and "state_y" in rec:
            tx_all = compute_true_observables_ex(
                rec["state_x"], include_shaping=include_shaping, include_virial=include_virial
            )
            ty_all = compute_true_observables_ex(
                rec["state_y"], include_shaping=include_shaping, include_virial=include_virial
            )
            for key, _sym, is_signed in chans:
                if (not is_signed) and key in pd and pd[key] > 0.0:
                    true_r = float(ty_all[key]) / max(float(tx_all[key]), 1e-4)
                    pos_log_errs.append(abs(math.log(max(pd[key], 1e-6) / max(true_r, 1e-6))))

        ceil_pred: str | None = None
        if tid in _ANALYTICAL_LAW_EXPONENTS:
            exps = _ANALYTICAL_LAW_EXPONENTS[tid]
            if all(k in pd and pd[k] > 0.0 for k in exps):
                log_r = sum(exp * math.log(pd[k]) for k, exp in exps.items())
                ceil_pred = "Y" if log_r > 0.0 else "X"
            if ceil_pred == rec["answer"] and pred != rec["answer"]:
                read_ok_reason_fail += 1
        elif (include_shaping or include_virial) and tid == "T4_kappa_unseen":
            if "kappa" in pd and pd["kappa"] > 0.0:
                ceil_pred = "Y" if pd["kappa"] > 1.0 else "X"
            if ceil_pred == rec["answer"] and pred != rec["answer"]:
                read_ok_reason_fail += 1
        elif include_shaping and tid == "T5_delta_unseen":
            if "delta" in pd:
                ceil_pred = "Y" if pd["delta"] > 0.0 else "X"
            if ceil_pred == rec["answer"] and pred != rec["answer"]:
                read_ok_reason_fail += 1

        by_pair[str(rec["pair_id"])].append((rec, pred, ceil_pred))

    n_both_parsed = 0
    n_flipped = 0
    ax_both_parsed: dict[str, int] = defaultdict(int)
    ax_flipped: dict[str, int] = defaultdict(int)
    shaping_tids = ("T4_kappa_unseen", "T5_delta_unseen") if include_shaping else ()
    for _pid, members in by_pair.items():
        if len(members) != 2:
            continue
        r0, p0, c0 = members[0]
        r1, p1, c1 = members[1]
        ax = str(r0["axis"])
        if p0 in ("X", "Y") and p1 in ("X", "Y"):
            n_both_parsed += 1
            ax_both_parsed[ax] += 1
            if p0 != p1:
                n_flipped += 1
                ax_flipped[ax] += 1
        tid0 = str(r0["task_id"])
        if tid0 in _ANALYTICAL_LAW_EXPONENTS or tid0 in shaping_tids:
            ceil_ax_tot[ax] += 1
            if c0 == r0["answer"] and c1 == r1["answer"]:
                ceil_ax_hits[ax] += 1

    per_axis_pred_y = {
        ax: round(ax_y[ax] / (ax_x[ax] + ax_y[ax]), 4)
        for ax in sorted(set(ax_x.keys()) | set(ax_y.keys()))
        if (ax_x[ax] + ax_y[ax]) > 0
    }
    per_axis_order_flip = {
        ax: round(ax_flipped[ax] / ax_both_parsed[ax], 4)
        for ax in sorted(ax_both_parsed.keys())
        if ax_both_parsed[ax] > 0
    }
    readout_ceiling = {
        ax: {
            "hits": ceil_ax_hits[ax],
            "total": ceil_ax_tot[ax],
            "hcpa": round(ceil_ax_hits[ax] / max(ceil_ax_tot[ax], 1), 4),
        }
        for ax in sorted(ceil_ax_tot.keys())
    }
    return {
        "n_unclosed_think": n_unclosed,
        "unclosed_think_rate": round(n_unclosed / max(len(gens), 1), 4),
        "pred_x_count": n_pred_x,
        "pred_y_count": n_pred_y,
        "pred_y_rate": pred_y_rate,
        "per_axis_pred_y_rate": per_axis_pred_y,
        "n_both_parsed_pairs": n_both_parsed,
        "n_order_flipped_pairs": n_flipped,
        "order_flip_rate": round(n_flipped / n_both_parsed, 4) if n_both_parsed > 0 else None,
        "per_axis_order_flip_rate": per_axis_order_flip,
        "readout_ceiling": readout_ceiling,
        "read_ok_reason_fail_items": read_ok_reason_fail,
        "pos10_log_mae": round(float(np.mean(pos_log_errs)), 4) if pos_log_errs else None,
    }


def _write_stage5_items_and_recount(
    out_json: Path,
    split_records: dict[str, list[dict[str, Any]]],
    split_gens: dict[str, list[GenerationResult]],
    split_preds: dict[str, list[str | None]],
    split_stats: dict[str, dict[str, Any]],
    require_closed_think: bool = True,
) -> dict[str, Any]:
    """Write `.items.jsonl` and independently recount using matching `require_closed_think` parsing."""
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
                    "unclosed_think": _is_unclosed_think(g.text),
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
        "require_closed_think": bool(require_closed_think),
        "recount_status": "EXACT" if recount_ok else "MISMATCH",
    }


def _eval_transfer_suites_a1v2(
    model: Any,
    processor: Any,
    batch_size: int,
    think_tokens: int = 1536,
    final_tokens: int = 512,
    mask_state: TokenMaskState | None = None,
    has_lora: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run pure-text transfer/non-forgetting suites.

    When `mask_state` is provided (token-masked LoRA), `mask_state.active_mask(None)` explicitly zeros all
    masked LoRA adapters so pure-text transfer runs on base Quark weights (`lora_active_on_eval=False`);
    for base-only (`has_lora=False`) `lora_active_on_eval` is likewise `False`; otherwise the active adapter
    remains ON (`lora_active_on_eval=True`).
    """
    lora_active = bool(has_lora) and (mask_state is None)
    ctx = mask_state.active_mask(None) if mask_state is not None else contextlib.nullcontext()
    with ctx:
        ret_suite = build_general_retention_suite()
        ret_gens = generate_batch(
            model,
            processor,
            prompts=[it.prompt for it in ret_suite],
            enable_thinking=False,
            max_new_tokens=256,
            batch_size=batch_size,
            system_prompt=CONCISE_SYSTEM_PROMPT,
        )
        retention = score_general_retention_suite(
            ret_suite,
            [g.text for g in ret_gens],
            [g.hit_max_tokens for g in ret_gens],
            [g.new_tokens for g in ret_gens],
        )

        tl2_suite = build_text_law_knowledge_suite_v2()
        tl2_gens = generate_batch(
            model,
            processor,
            prompts=[it.prompt for it in tl2_suite],
            enable_thinking=False,
            max_new_tokens=1280,
            batch_size=batch_size,
            system_prompt=CONCISE_SYSTEM_PROMPT,
        )
        text_law_v2 = score_text_law_suite(
            tl2_suite,
            [g.text for g in tl2_gens],
            [g.hit_max_tokens for g in tl2_gens],
            [g.new_tokens for g in tl2_gens],
        )

        tl3_suite = build_text_law_knowledge_suite_v3()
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
            think_max_new_tokens=think_tokens,
            final_max_new_tokens=final_tokens,
            batch_size=batch_size,
            system_prompt=CONCISE_NO_LATEX_SYS,
        )
        text_law_v3_think = score_text_law_suite(
            tl3_suite,
            [g.text for g in tl3_th_gens],
            [g.hit_max_tokens for g in tl3_th_gens],
            [g.new_tokens for g in tl3_th_gens],
        )
        text_law_v3_think["n_unclosed_think"] = sum(1 for g in tl3_th_gens if _is_unclosed_think(g.text))
    for suite_d in (retention, text_law_v2, text_law_v3_nothink, text_law_v3_think):
        suite_d["lora_active_on_eval"] = bool(lora_active)
    return {
        "general_retention": retention,
        "text_law_v2": text_law_v2,
        "text_law_v3_nothink": text_law_v3_nothink,
        "text_law_v3_think": text_law_v3_think,
    }


def _tokenize_preservation_batches(
    processor: Any,
    items: tuple[tuple[str, str, str], ...],
    device: torch.device | str,
    include_non_thinking: bool = True,
) -> list[dict[str, torch.Tensor]]:
    """Build ZERO-padding calibration sequences covering BOTH `<think>` derivations AND non-thinking answers."""
    tok = processor.tokenizer
    eos_id = tok.eos_token_id
    out: list[dict[str, torch.Tensor]] = []
    for q, th, ans in items:
        # 1. Full thinking trajectory (`enable_thinking=True`, CONCISE_NO_LATEX_SYS) — matches U_eq / ProfileMorph / RealExp!
        full_ids, _ = _build_thinking_sft_example(processor, q, th, ans, CONCISE_NO_LATEX_SYS)
        out.append({"input_ids": full_ids.to(device), "attention_mask": torch.ones_like(full_ids, device=device)})
        # 2. Direct concise non-thinking trajectory (`enable_thinking=False`, CONCISE_SYSTEM_PROMPT) — matches retention / text_law_v2!
        if include_non_thinking:
            p_ids = apply_chat_template_with_slots(
                processor, q, system_prompt=CONCISE_SYSTEM_PROMPT, enable_thinking=False
            )[0]
            a_ids = tok.encode(ans.strip(), add_special_tokens=False)
            if eos_id is not None and (not a_ids or a_ids[-1] != int(eos_id)):
                a_ids.append(int(eos_id))
            nt_ids = torch.cat([p_ids, torch.tensor(a_ids, dtype=torch.long)], dim=0).unsqueeze(0)
            out.append({"input_ids": nt_ids.to(device), "attention_mask": torch.ones_like(nt_ids, device=device)})
    return out


def _run_train_lora_null(args: argparse.Namespace) -> None:
    """Train Track A Phase A1 / A1-v2 single-pass arm across all 7 adapter modes."""
    assert_replay_disjoint_from_text_law()
    assert_preservation_corpus_disjoint()
    seed_all_rngs(int(args.seed))
    t0 = time.perf_counter()

    is_zero_lora = args.null_mode == "zero_lora_cspd"
    is_token_masked = args.null_mode in ("slot_only_lora", "slot_convtail_lora")
    is_nb_lora = args.null_mode == "nb_lora"
    conv_tail = int(args.conv_tail) if args.null_mode == "slot_convtail_lora" else 0
    n_cspd = int(args.n_cspd_tokens) if is_zero_lora else 0
    use_preserve_signed = bool(args.preserve_signed_mean)

    train_recs = load_jsonl(args.data_dir / "stage4_v2_train.jsonl")
    train_states = load_jsonl(args.data_dir / "states_d3d_train.jsonl")
    for r in train_recs:
        if r["task_id"] not in AXIS_REALEXP_TASKS or r["state_x"]["machine"] != "DIII-D" or r["state_y"]["machine"] != "DIII-D":
            raise AssertionError("Non-DIII-D or unseen task leaked into Track A training!")

    model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base.config, "use_cache"):
        base.config.use_cache = False
    if hasattr(base.config, "text_config") and hasattr(base.config.text_config, "use_cache"):
        base.config.text_config.use_cache = False

    if is_zero_lora:
        for p in model.parameters():
            p.requires_grad_(False)
    else:
        target_modules, _ = discover_joint_lora_targets(
            model,
            early_attn_layer_ids=parse_layer_spec("0..31"),
            target_vision_proj=False,
            target_mlp=True,
            target_vision_blocks=False,
            include_gdn_gates=True,
        )
        lora_cfg = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    embed_layer = model.get_input_embeddings()
    embed_dev = embed_layer.weight.device
    embed_dtype = embed_layer.weight.dtype
    d_model = int(embed_layer.weight.shape[1])

    # Reserve first 40 disjoint tuples for Gram calibration, last 8 for held-out separation audit.
    calib_items = DISJOINT_PRESERVATION_CORPUS[:40]
    audit_items = DISJOINT_PRESERVATION_CORPUS[40:]
    audit_batches = _tokenize_preservation_batches(processor, audit_items, embed_dev, include_non_thinking=True)

    null_bases: dict[str, torch.Tensor] = {}
    null_calib_summary: dict[str, Any] = {"mode": args.null_mode}
    null_init_summary: dict[str, Any] = {}
    mask_state: TokenMaskState | None = None
    cspd_tokens: nn.Parameter | None = None

    if args.null_mode in ("lora_null_frozenA", "lora_null_proj", "nb_lora"):
        calib_batches = _tokenize_preservation_batches(processor, calib_items, embed_dev, include_non_thinking=True)
        lora_names = sorted(_find_lora_modules(model).keys())
        basis_dim = (
            int(args.lora_rank)
            if args.null_mode == "lora_null_frozenA"
            else max(int(args.proj_basis_dim), int(args.lora_rank))
        )
        model.eval()
        with model.disable_adapter():
            null_bases, null_calib_summary = compute_nullspace_bases_chunked(
                model,
                lora_names,
                calib_batches,
                basis_dim=basis_dim,
                chunk_size=24,
                store_device="cpu",
                store_dtype=torch.float32,
            )
        if is_nb_lora:
            null_init_summary = apply_nb_lora_parameterization(
                model,
                null_bases,
                basis_dtype=torch.float32,
            )
            null_bases.clear()
            gc.collect()
        else:
            null_init_summary = apply_lora_null_init(
                model,
                null_bases,
                freeze_a=(args.null_mode == "lora_null_frozenA"),
            )
            if args.null_mode == "lora_null_frozenA":
                null_bases.clear()
                gc.collect()
        print(f"A1_LORA_NULL_CALIB ({args.null_mode}): {json.dumps(null_calib_summary)}", flush=True)
        print(f"A1_LORA_NULL_INIT ({args.null_mode}): {json.dumps(null_init_summary)}", flush=True)
    elif is_token_masked:
        mask_state = TokenMaskState()
        n_patched = patch_lora_modules_with_token_mask(model, mask_state)
        null_init_summary = {"n_token_masked_modules": n_patched, "conv_tail": conv_tail}
        print(f"A1_TOKEN_MASK_INIT ({args.null_mode}): {json.dumps(null_init_summary)}", flush=True)
    elif is_zero_lora:
        cspd_tokens = init_cspd_tokens(n_cspd, embed_layer.weight, seed=args.seed)
        null_init_summary = {
            "zero_lora": True,
            "n_cspd_tokens": n_cspd,
            "n_cspd_params": int(cspd_tokens.numel()),
        }
        print(f"A1_CSPD_INIT ({args.null_mode}): {json.dumps(null_init_summary)}", flush=True)

    # Enable gradient checkpointing AFTER calibration forward passes.
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    model.train()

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
    tail_mode = str(getattr(args, "prefix_tail_mode", "legacy"))
    synth_path: Path | None = getattr(args, "synth_states_jsonl", None)
    if (inc_shaping or mask_real_shaping) and args.sft_mode != "prefix_only":
        raise ValueError(
            "--include-shaping-channels and --mask-real-shaping-labels require --sft-mode prefix_only "
            f"(got {args.sft_mode!r})"
        )
    if inc_shaping and mask_real_shaping and synth_path is None:
        raise ValueError("--mask-real-shaping-labels with --include-shaping-channels requires --synth-states-jsonl")
    if inc_shaping and not equiv_corr:
        raise ValueError("--include-shaping-channels requires --equivariant-embed-corrected")
    synth_states = _load_verified_synth_states(synth_path)
    all_train_states = train_states + synth_states

    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)
    n_phys_inv = len(V2_PHYS_INVARIANT_KEYS) + mx_dim
    n_ch_cfg = len(get_observable_channels(inc_shaping, inc_virial))
    enc_cfg = V2EncoderConfig(
        d_model=d_model,
        n_channels=n_ch_cfg,
        n_phys_invariants=n_phys_inv,
        slot_style="channel_tagged",
        pair_ratio_mode=True,
        equivariant_ratio_mode=True,
        preserve_signed_mean=use_preserve_signed,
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

    obs_by_sid = {
        str(s["state_id"]): compute_true_observables_ex(
            s, include_shaping=inc_shaping, mask_real_shaping=mask_real_shaping, include_virial=inc_virial
        )
        for s in all_train_states
    }

    # Identical Buckingham-Pi prewarm across ALL arms (DIII-D + optional verified synthetic GS; zero MAST!).
    rng_p = random.Random(args.seed)
    t_idx_map = {t: i for i, t in enumerate(AXIS_REALEXP_TASKS)}
    p_opt = torch.optim.AdamW(encoder.parameters(), lr=1.5e-3, weight_decay=1e-2)
    encoder.train()
    last_obs_l1 = 0.0
    last_aux_acc = 0.0
    for step in range(1, args.prewarm_steps + 1):
        mb = []
        for _ in range(32):
            if synth_states and rng_p.random() < 0.50:
                rec_i = _sample_synth_pair_record(synth_states, rng_p)
            else:
                rec_i = train_recs[rng_p.randrange(len(train_recs))]
                if args.sft_mode == "prefix_only" and rng_p.random() < 0.50:
                    rec_i = swap_record_xy(rec_i)
            mb.append(rec_i)
        pb = collate_v2_pair_batch(
            mb,
            use_maxwell_2d=use_maxwell,
            use_maxwell_2d_v2=use_maxwell_v2,
            use_maxwell_2d_v3=use_maxwell_v3,
            include_shaping_channels=inc_shaping,
            include_virial_channels=inc_virial,
            mask_thomson_z_coords=mask_ts_z,
        ).to(embed_dev)
        shifts = [
            sample_buckingham_dim_shift(
                rng_p, include_time_scale=use_preserve_signed, include_shaping=inc_shaping, include_virial=inc_virial
            )
            if rng_p.random() < 0.65
            else [0.0] * n_ch_cfg
            for _ in mb
        ]
        dim_shift_t = torch.tensor(shifts, dtype=torch.float32, device=embed_dev)
        _, ox_hat, oy_hat, lm_obs_xy, aux_diff = encoder(pb, dim_shift=dim_shift_t)
        ox_mb = [obs_by_sid[r["state_x"]["state_id"]] for r in mb]
        oy_mb = [obs_by_sid[r["state_y"]["state_id"]] for r in mb]
        ratio_tgt, tgt_xy = build_obs_supervision_targets(
            ox_mb,
            oy_mb,
            shifts,
            preserve_signed_mean=use_preserve_signed,
            device=embed_dev,
            include_shaping=inc_shaping,
            include_virial=inc_virial,
        )
        mx_obs, m_pair, m_xy = build_obs_supervision_masks(
            ox_mb, oy_mb, device=embed_dev, include_shaping=inc_shaping, include_virial=inc_virial
        )
        obs_loss = _masked_smooth_l1(oy_hat, ratio_tgt, m_pair) + _masked_smooth_l1(lm_obs_xy, tgt_xy, m_xy)
        if inc_shaping and equiv_corr:
            m_dx = mx_obs[:, 11:12]
            if float(m_dx.sum().item()) > 0.0:
                tx_d = torch.tensor(
                    [[_encode_obs_target_vec(o, include_shaping=True, include_virial=inc_virial)[11]] for o in ox_mb],
                    dtype=torch.float32,
                    device=embed_dev,
                )
                w_d = 0.25 if split_signed else 0.5
                obs_loss = obs_loss + w_d * _masked_smooth_l1(ox_hat[:, 11:12], tx_d, m_dx)
            if split_signed and encoder._last_oy_single is not None:
                my_obs_t = torch.tensor(
                    [_encode_obs_valid_mask(o, include_shaping=True, include_virial=inc_virial) for o in oy_mb],
                    dtype=torch.float32,
                    device=embed_dev,
                )
                m_dy = my_obs_t[:, 11:12]
                if float(m_dy.sum().item()) > 0.0:
                    ty_d = torch.tensor(
                        [[_encode_obs_target_vec(o, include_shaping=True, include_virial=inc_virial)[11]] for o in oy_mb],
                        dtype=torch.float32,
                        device=embed_dev,
                    )
                    obs_loss = obs_loss + 0.25 * _masked_smooth_l1(encoder._last_oy_single[:, 11:12], ty_d, m_dy)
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
        "preserve_signed_mean": use_preserve_signed,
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
    }
    print(f"A1_PREWARM ({args.null_mode}): {json.dumps(prewarm_report)}", flush=True)

    lora_trainable = [p for p in model.parameters() if p.requires_grad]
    enc_and_cspd: list[nn.Parameter] = list(encoder.parameters())
    if cspd_tokens is not None:
        enc_and_cspd.append(cspd_tokens)
    param_groups: list[dict[str, Any]] = []
    if lora_trainable:
        param_groups.append({"params": lora_trainable, "lr": args.lora_lr, "weight_decay": 0.01, "base_lr": args.lora_lr})
    param_groups.append({"params": enc_and_cspd, "lr": args.encoder_lr, "weight_decay": 0.01, "base_lr": args.encoder_lr})
    opt = torch.optim.AdamW(param_groups)
    all_params = lora_trainable + enc_and_cspd

    if is_zero_lora or is_token_masked:
        if args.replay_ratio is not None and float(args.replay_ratio) > 0.0:
            raise ValueError(
                f"--replay-ratio={args.replay_ratio} is inapplicable for null_mode={args.null_mode!r} "
                "(pure-text replay receives zero masked-LoRA / CSPD gradient); omit --replay-ratio or pass 0.0."
            )
        effective_replay_ratio = 0.0
    elif args.replay_ratio is not None:
        effective_replay_ratio = float(args.replay_ratio)
    else:
        effective_replay_ratio = 0.0 if args.sft_mode == "prefix_only" else 0.20

    rng = random.Random(args.seed)
    warmup = max(1, int(0.08 * args.max_steps))
    history: list[dict[str, Any]] = []

    for step in range(1, args.max_steps + 1):
        lr_mult = (step / float(warmup)) if step <= warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(float(args.max_steps - warmup), 1.0))))
        for pg in opt.param_groups:
            pg["lr"] = float(pg["base_lr"]) * lr_mult

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            if effective_replay_ratio > 0.0 and rng.random() < effective_replay_ratio:
                q_txt, th_txt, ans_txt = COMPARATIVE_PHYSICS_REPLAY[rng.randrange(len(COMPARATIVE_PHYSICS_REPLAY))]
                f_ids, lbls = _build_thinking_sft_example(processor, q_txt, th_txt, ans_txt, CONCISE_NO_LATEX_SYS)
                f_ids, lbls = f_ids.to(embed_dev), lbls.to(embed_dev)
                clear_model_rope_deltas(model)
                loss = model(input_ids=f_ids, labels=lbls).loss / float(args.grad_accum)
                loss.backward()
                step_loss += float(loss.item())
                continue

            is_synth_rec = bool(args.sft_mode == "prefix_only" and synth_states and rng.random() < 0.50)
            if is_synth_rec:
                rec = _sample_synth_pair_record(synth_states, rng)
                tmpl_rec = train_recs[rng.randrange(len(train_recs))]
                rec["question"] = tmpl_rec["question"]
                if "question_recall" in tmpl_rec:
                    rec["question_recall"] = tmpl_rec["question_recall"]
            else:
                rec = train_recs[rng.randrange(len(train_recs))]
            sh: list[float] | None = None
            sft_dim_shift: torch.Tensor | None = None
            pb = collate_v2_pair_batch(
                [rec],
                use_maxwell_2d=use_maxwell,
                use_maxwell_2d_v2=use_maxwell_v2,
                use_maxwell_2d_v3=use_maxwell_v3,
                include_shaping_channels=inc_shaping,
                include_virial_channels=inc_virial,
                mask_thomson_z_coords=mask_ts_z,
            ).to(embed_dev)
            mask_sh_toks = bool(inc_shaping and mask_real_shaping and not is_synth_rec)

            if args.sft_mode == "prefix_only":
                if (not is_synth_rec) and rng.random() < 0.50:
                    rec = swap_record_xy(rec)
                    pb = collate_v2_pair_batch(
                        [rec],
                        use_maxwell_2d=use_maxwell,
                        use_maxwell_2d_v2=use_maxwell_v2,
                        use_maxwell_2d_v3=use_maxwell_v3,
                        include_shaping_channels=inc_shaping,
                        include_virial_channels=inc_virial,
                        mask_thomson_z_coords=mask_ts_z,
                    ).to(embed_dev)
                ox = obs_by_sid[rec["state_x"]["state_id"]]
                oy = obs_by_sid[rec["state_y"]["state_id"]]
                ox_ctx, oy_ctx = (
                    _fill_masked_shaping_context_from_encoder(encoder, pb, ox, oy) if mask_sh_toks else (dict(ox), dict(oy))
                )
                if rng.random() < 0.65:
                    sh = sample_buckingham_dim_shift(
                        rng, include_time_scale=use_preserve_signed, include_shaping=inc_shaping, include_virial=inc_virial
                    )
                    sft_dim_shift = torch.tensor([sh], dtype=torch.float32, device=embed_dev)
                ox_for_tgt, oy_for_tgt = apply_buckingham_shift_to_observables(
                    ox_ctx,
                    oy_ctx,
                    sh,
                    preserve_signed_mean=use_preserve_signed,
                    include_shaping=inc_shaping,
                    include_virial=inc_virial,
                )
                prompt = build_singlepass_internal_readout_prompt(
                    rec,
                    slot_token,
                    n_cspd=n_cspd,
                    question_field=args.question_field,
                    include_shaping=inc_shaping,
                    include_virial=inc_virial,
                )
                f_ids, lbls = build_prefix_only_sft_example(
                    processor,
                    prompt,
                    ox_for_tgt,
                    oy_for_tgt,
                    CONCISE_NO_LATEX_SYS,
                    include_shaping=inc_shaping,
                    include_virial=inc_virial,
                    tail_mode=tail_mode,
                    mask_line_prefixes=("kappa(", "delta_bot:") if mask_sh_toks else (),
                )
            else:
                ox = obs_by_sid[rec["state_x"]["state_id"]]
                oy = obs_by_sid[rec["state_y"]["state_id"]]
                do_pure_readout = rng.random() < 0.50
                if do_pure_readout:
                    if rng.random() < 0.65:
                        sh = sample_buckingham_dim_shift(
                            rng, include_time_scale=use_preserve_signed, include_shaping=inc_shaping, include_virial=inc_virial
                        )
                        sft_dim_shift = torch.tensor([sh], dtype=torch.float32, device=embed_dev)
                    ox_for_tgt, oy_for_tgt = apply_buckingham_shift_to_observables(
                        ox,
                        oy,
                        sh,
                        preserve_signed_mean=use_preserve_signed,
                        include_shaping=inc_shaping,
                        include_virial=inc_virial,
                    )
                    if n_cspd > 0:
                        syms = ", ".join(_v2_sym(k, sym) for k, sym, _ in get_observable_channels(inc_shaping, inc_virial))
                        prompt = (
                            f"Read all {n_ch_cfg} encoded physical plasma channels below and report ONLY their dimensionless State Y / State X "
                            f"ratios (and signed rate differences Y-X for dp_e/dt, dI_p/dt) in this exact order ({syms}), one per line:\n"
                            "For positive quantities: symbol(Y)/symbol(X) = <ratio>\n"
                            "For signed rates: symbol: X=<val>/s | Y=<val>/s\n\n"
                            f"{format_v2_ratio_slot_block(slot_token, n_cspd=n_cspd, include_shaping=inc_shaping, include_virial=inc_virial)}"
                        )
                    else:
                        prompt = build_v2_ratio_readout_prompt(
                            slot_token, "channel_tagged", include_shaping=inc_shaping, include_virial=inc_virial
                        )
                    body = format_v2_ratio_readout_target(
                        ox_for_tgt, oy_for_tgt, include_shaping=inc_shaping, include_virial=inc_virial
                    )
                    f_ids, lbls = _build_thinking_sft_example(
                        processor, prompt, f"Reading the {n_ch_cfg} dimensionless plasma channel ratios State Y / State X.", body, CONCISE_NO_LATEX_SYS
                    )
                else:
                    prompt = build_singlepass_internal_readout_prompt(
                        rec,
                        slot_token,
                        n_cspd=n_cspd,
                        question_field=args.question_field,
                        include_shaping=inc_shaping,
                        include_virial=inc_virial,
                    )
                    ratio_lines = format_v2_ratio_readout_target(
                        ox, oy, include_shaping=inc_shaping, include_virial=inc_virial
                    )
                    th_reason, ans_txt = _realexp_ratio_think_and_answer(rec, ox, oy)
                    full_think = f"Decoded dimensionless ratios State Y / State X:\n{ratio_lines}\n\nPhysics comparison:\n{th_reason}"
                    f_ids, lbls = _build_thinking_sft_example(processor, prompt, full_think, ans_txt, CONCISE_NO_LATEX_SYS)

            f_ids, lbls = f_ids.to(embed_dev), lbls.to(embed_dev)
            lm_emb, ox_hat, oy_hat, lm_obs_xy, aux_diff = encoder(pb, dim_shift=sft_dim_shift)
            lm_emb_in = prepend_cspd_embeddings(lm_emb, cspd_tokens)
            spliced = splice_plasma_embeddings(embed_layer, f_ids, lm_emb_in.to(dtype=embed_dtype), slot_token_id=slot_token_id)

            tok_mask = (
                build_slot_token_mask(f_ids, slot_token_id=slot_token_id, conv_tail=conv_tail)
                if mask_state is not None
                else None
            )
            # Keep loss.backward() inside active_mask so gradient-checkpointing recomputation sees identical tok_mask!
            mask_ctx = mask_state.active_mask(tok_mask) if mask_state is not None else contextlib.nullcontext()
            with mask_ctx:
                clear_model_rope_deltas(model)
                lm_loss = model(inputs_embeds=spliced, attention_mask=torch.ones_like(f_ids), labels=lbls).loss
                ratio_tgt, tgt_xy = build_obs_supervision_targets(
                    [ox],
                    [oy],
                    [sh] if sh is not None else None,
                    preserve_signed_mean=use_preserve_signed,
                    device=embed_dev,
                    include_shaping=inc_shaping,
                    include_virial=inc_virial,
                )
                mx_obs, m_pair, m_xy = build_obs_supervision_masks(
                    [ox], [oy], device=embed_dev, include_shaping=inc_shaping, include_virial=inc_virial
                )
                obs_loss = _masked_smooth_l1(oy_hat, ratio_tgt, m_pair) + _masked_smooth_l1(lm_obs_xy, tgt_xy, m_xy)
                if inc_shaping and equiv_corr:
                    m_dx = mx_obs[:, 11:12]
                    if float(m_dx.sum().item()) > 0.0:
                        tx_d = torch.tensor(
                            [[_encode_obs_target_vec(ox, include_shaping=True, include_virial=inc_virial)[11]]],
                            dtype=torch.float32,
                            device=embed_dev,
                        )
                        w_d = 0.25 if split_signed else 0.5
                        obs_loss = obs_loss + w_d * _masked_smooth_l1(ox_hat[:, 11:12], tx_d, m_dx)
                    if split_signed and encoder._last_oy_single is not None:
                        my_obs_t = torch.tensor(
                            [_encode_obs_valid_mask(oy, include_shaping=True, include_virial=inc_virial)],
                            dtype=torch.float32,
                            device=embed_dev,
                        )
                        m_dy = my_obs_t[:, 11:12]
                        if float(m_dy.sum().item()) > 0.0:
                            ty_d = torch.tensor(
                                [[_encode_obs_target_vec(oy, include_shaping=True, include_virial=inc_virial)[11]]],
                                dtype=torch.float32,
                                device=embed_dev,
                            )
                            obs_loss = obs_loss + 0.25 * _masked_smooth_l1(encoder._last_oy_single[:, 11:12], ty_d, m_dy)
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
        if args.null_mode == "lora_null_proj":
            project_lora_a_to_nullspace(model, null_bases)

        if step == 1 or step % 25 == 0 or step == args.max_steps:
            row = {"step": step, "loss": round(step_loss, 5), "grad_norm": round(gn, 4)}
            history.append(row)
            print(f"A1_SFT_STEP {args.null_mode} {step}/{args.max_steps}: {json.dumps(row)}", flush=True)

    # Fold NB-LoRA into standard PEFT `lora_A.default.weight` before auditing & saving so eval uses vanilla PEFT!
    model.eval()
    encoder.eval()
    if hasattr(base, "gradient_checkpointing_disable"):
        base.gradient_checkpointing_disable()

    nb_fold_summary: dict[str, Any] | None = None
    if is_nb_lora:
        nb_fold_summary = fold_nb_lora_into_peft(model)
        print(f"A1_NB_LORA_FOLDED: {json.dumps(nb_fold_summary)}", flush=True)

    if is_zero_lora:
        sep_audit: dict[str, Any] = {
            "n_modules_audited": 0,
            "pres_delta_rel_norm": 0.0,
            "plasma_delta_rel_norm": 0.0,
            "plasma_full_seq_delta_rel_norm": 0.0,
            "selectivity_ratio_plasma_over_pres": None,
            "zero_lora": True,
        }
    else:
        plasma_audit_embs: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for rec in train_recs[:8]:
                p_str = build_singlepass_internal_readout_prompt(
                    rec,
                    slot_token,
                    n_cspd=n_cspd,
                    question_field=args.question_field,
                    include_shaping=inc_shaping,
                    include_virial=inc_virial,
                )
                f_ids = apply_chat_template_with_slots(
                    processor, p_str, system_prompt=CONCISE_NO_LATEX_SYS, enable_thinking=True
                ).to(embed_dev)
                lm_emb, _, _, _, _ = encoder(
                    collate_v2_pair_batch(
                        [rec],
                        use_maxwell_2d=use_maxwell,
                        use_maxwell_2d_v2=use_maxwell_v2,
                        use_maxwell_2d_v3=use_maxwell_v3,
                        include_shaping_channels=inc_shaping,
                        include_virial_channels=inc_virial,
                        mask_thomson_z_coords=mask_ts_z,
                    ).to(embed_dev)
                )
                lm_emb_in = prepend_cspd_embeddings(lm_emb, cspd_tokens)
                spliced = splice_plasma_embeddings(embed_layer, f_ids, lm_emb_in.to(dtype=embed_dtype), slot_token_id=slot_token_id)
                slot_mask = build_slot_token_mask(f_ids, slot_token_id=slot_token_id, conv_tail=conv_tail)
                plasma_audit_embs.append((spliced, slot_mask))
        sep_audit = audit_nullspace_separation(model, audit_batches, plasma_audit_embs, max_modules_sample=32)
    print(f"A1_NULLSPACE_SEPARATION ({args.null_mode}): {json.dumps(sep_audit)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    adp_sha: str | None = None
    cspd_meta: dict[str, Any] | None = None
    if is_zero_lora:
        if cspd_tokens is None:
            raise AssertionError("zero_lora_cspd mode requires initialized cspd_tokens before save")
        cspd_meta = save_cspd_tokens(cspd_tokens, args.out_dir)
    else:
        model.save_pretrained(str(args.out_dir))
        adp_sha = sha256_file(args.out_dir / "adapter_model.safetensors")
    enc_meta = save_v2_encoder(encoder, args.out_dir)
    meta = {
        "schema_version": "hcpa_trackA_lora_null_train_v2",
        "null_mode": args.null_mode,
        "sft_mode": args.sft_mode,
        "preserve_signed_mean": use_preserve_signed,
        "use_maxwell_2d": use_maxwell,
        "use_maxwell_2d_v2": use_maxwell_v2,
        "use_maxwell_2d_v3": use_maxwell_v3,
        "include_shaping_channels": inc_shaping,
        "include_virial_channels": inc_virial,
        "split_signed_slots": split_signed,
        "mask_thomson_z_coords": mask_ts_z,
        "equivariant_embed_corrected": equiv_corr,
        "mask_real_shaping_labels": mask_real_shaping,
        "prefix_tail_mode": tail_mode,
        "n_synth_states": len(synth_states),
        "synth_states_sha256": sha256_file(synth_path) if synth_path is not None else None,
        "n_cspd_tokens": n_cspd,
        "conv_tail": conv_tail,
        "lora_rank": None if is_zero_lora else args.lora_rank,
        "lora_alpha": None if is_zero_lora else args.lora_alpha,
        "proj_basis_dim": args.proj_basis_dim if args.null_mode in ("lora_null_proj", "nb_lora") else None,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "grad_accum": args.grad_accum,
        "lora_lr": None if is_zero_lora else args.lora_lr,
        "encoder_lr": args.encoder_lr,
        "replay_ratio": effective_replay_ratio,
        "train_data_sha256": sha256_file(args.data_dir / "stage4_v2_train.jsonl"),
        "null_calib_summary": null_calib_summary,
        "null_init_summary": null_init_summary,
        "nb_fold_summary": nb_fold_summary,
        "nullspace_separation_audit": sep_audit,
        "prewarm": prewarm_report,
        "encoder_meta": enc_meta,
        "cspd_meta": cspd_meta,
        "adapter_weights_sha256": adp_sha,
        "quark_revision": QUARK_REVISION,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    (args.out_dir / "stage5_train_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"A1_TRAIN_DONE mode={args.null_mode} sft={args.sft_mode} out={args.out_dir} elapsed_s={meta['elapsed_s']}", flush=True)


def _run_eval_lora_null(args: argparse.Namespace) -> None:
    """Evaluate Track A Phase A1 / A1-v2 single-pass checkpoint (adapter ALWAYS ON — zero `disable_adapter()`!)."""
    t0 = time.perf_counter()
    if args.ckpt_dir is None or args.out_json is None:
        raise ValueError("--ckpt-dir and --out-json are required for --mode eval")

    wanted_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    assert_locked_blind_allowed(wanted_splits, bool(args.confirm_locked_blind))

    tmeta = json.loads((args.ckpt_dir / "stage5_train_meta.json").read_text(encoding="utf-8"))
    null_mode = str(tmeta["null_mode"])
    is_zero_lora = null_mode == "zero_lora_cspd"
    is_token_masked = null_mode in ("slot_only_lora", "slot_convtail_lora")
    conv_tail = int(tmeta.get("conv_tail", 3 if null_mode == "slot_convtail_lora" else 0))

    split_records = {sp: load_jsonl(args.data_dir / f"stage4_v2_{sp}.jsonl") for sp in wanted_splits}
    split_sha = {sp: sha256_file(args.data_dir / f"stage4_v2_{sp}.jsonl") for sp in wanted_splits}

    base_model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    mask_state: TokenMaskState | None = None
    cspd_tokens: torch.Tensor | None = None
    n_cspd = 0
    adp_sha: str | None = None
    cspd_sha: str | None = None

    if is_zero_lora:
        model = base_model
        model.eval()
        cspd_meta = tmeta.get("cspd_meta") or {}
        cspd_tokens = load_cspd_tokens(
            args.ckpt_dir,
            device="cuda",
            dtype=torch.bfloat16,
            expected_sha256=cspd_meta.get("sha256"),
        )
        cspd_sha = sha256_file(args.ckpt_dir / "cspd_tokens.pt")
        n_cspd = int(cspd_tokens.shape[0])
    else:
        model = PeftModel.from_pretrained(base_model, str(args.ckpt_dir), is_trainable=False)
        model.eval()
        adp_sha = sha256_file(args.ckpt_dir / "adapter_model.safetensors")
        if is_token_masked:
            mask_state = TokenMaskState()
            patch_lora_modules_with_token_mask(model, mask_state)

    # Keep lightweight encoder in FP32 to prevent BF16 scaler-buffer drift; cast only lm_embeds to BF16!
    encoder = load_v2_encoder(args.ckpt_dir, device="cuda", dtype=torch.float32)
    enc_sha = sha256_file(args.ckpt_dir / "stage4_v2_encoder.pt")
    slot_token, slot_token_id = resolve_slot_token(processor.tokenizer, model)

    split_gens: dict[str, list[GenerationResult]] = {}
    split_preds: dict[str, list[str | None]] = {}
    split_stats: dict[str, dict[str, Any]] = {}
    think_spearman: dict[str, Any] = {}
    shuffle_audit_by_split: dict[str, Any] = {}

    for sp, recs in split_records.items():
        sensor_recs = recs
        if args.eval_mode == "raw_sensor_swap":
            sensor_recs = [{**r, "state_x": r["state_y"], "state_y": r["state_x"]} for r in recs]
        elif args.eval_mode == "shuffled_sensor":
            sensor_recs, shuf_audit = build_pair_preserving_shuffled_records(recs, seed=args.seed + len(recs))
            shuffle_audit_by_split[sp] = shuf_audit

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
                lm_emb_in = prepend_cspd_embeddings(lm_emb.to(dtype=torch.bfloat16), cspd_tokens)
                for b in range(lm_emb_in.shape[0]):
                    embeds_all.append(lm_emb_in[b].detach())

        prompts = [
            build_singlepass_internal_readout_prompt(
                r,
                slot_token,
                n_cspd=n_cspd,
                question_field=args.question_field,
                include_shaping=enc_inc_sh,
                include_virial=enc_inc_vir,
            )
            for r in recs
        ]
        # TRUE SINGLE PASS: adapter stays ON throughout thinking & final answer (ZERO disable_adapter()!).
        gens = generate_batch_spliced_bfthink_masked(
            model,
            processor,
            prompts,
            embeds_all,
            slot_token_id=slot_token_id,
            mask_state=mask_state,
            conv_tail=conv_tail,
            think_max_new_tokens=args.think_tokens,
            final_max_new_tokens=args.final_tokens,
            batch_size=args.batch_size,
            system_prompt=CONCISE_NO_LATEX_SYS,
        )

        # Measure internal `<think>` decoded ratio Spearman rho vs ground truth.
        parsed_th = [
            parse_singlepass_think_ratios(g.text, include_shaping=enc_inc_sh, include_virial=enc_inc_vir)
            for g in gens
        ]
        ch_rho: dict[str, Any] = {}
        for key, _sym, is_signed in get_observable_channels(enc_inc_sh, enc_inc_vir):
            pv, tv = [], []
            for r, pd in zip(recs, parsed_th):
                if key in pd:
                    tx = compute_true_observables_ex(
                        r["state_x"], include_shaping=enc_inc_sh, include_virial=enc_inc_vir
                    )[key]
                    ty = compute_true_observables_ex(
                        r["state_y"], include_shaping=enc_inc_sh, include_virial=enc_inc_vir
                    )[key]
                    pv.append(pd[key])
                    tv.append((ty - tx) if is_signed else (ty / max(tx, 1e-4)))
            if len(pv) >= 6:
                rv = float(spearmanr(pv, tv).statistic)
                ch_rho[key] = {"n_parsed": len(pv), "spearman_rho": round(rv, 4) if math.isfinite(rv) else 0.0}
        think_spearman[sp] = ch_rho

        preds = [parse_xy_answer(g.text, require_closed_think=True) for g in gens]
        st, _ = score_v2_predictions(recs, preds, [g.hit_max_tokens for g in gens], [g.new_tokens for g in gens])
        st["loop_audit"] = audit_repetition_loops_vs_deliberation([g.text for g in gens], [g.hit_max_tokens for g in gens])
        hygiene = compute_eval_hygiene_diagnostics(
            recs, gens, preds, parsed_th, include_shaping=enc_inc_sh, include_virial=enc_inc_vir
        )
        st["hygiene"] = hygiene
        st["n_unclosed_think"] = hygiene["n_unclosed_think"]
        st["pred_y_rate"] = hygiene["pred_y_rate"]
        st["order_flip_rate"] = hygiene["order_flip_rate"]
        st["readout_ceiling"] = hygiene["readout_ceiling"]
        st["pos10_log_mae"] = hygiene["pos10_log_mae"]
        st["read_ok_reason_fail_items"] = hygiene["read_ok_reason_fail_items"]

        split_gens[sp], split_preds[sp], split_stats[sp] = gens, preds, st
        print(
            f"A1_EVAL {null_mode}/{args.eval_mode}/{args.question_field} {sp}: "
            f"{json.dumps(st['per_axis'])} cut={st['cutoff_rate']} "
            f"unclosed={hygiene['n_unclosed_think']} pY={hygiene['pred_y_rate']} "
            f"flip={hygiene['order_flip_rate']} ceil={json.dumps(hygiene['readout_ceiling'])}",
            flush=True,
        )

    # Evaluate general_retention, text_law_v2, AND text_law_v3 (nothink + bfThink) with explicit adapter honesty!
    transfer: dict[str, dict[str, Any]] | None = None
    if not args.skip_retention:
        transfer = _eval_transfer_suites_a1v2(
            model,
            processor,
            args.batch_size,
            think_tokens=args.think_tokens,
            final_tokens=args.final_tokens,
            mask_state=mask_state,
            has_lora=not is_zero_lora,
        )
        ret = transfer["general_retention"]
        tl2 = transfer["text_law_v2"]
        tl3_nt = transfer["text_law_v3_nothink"]
        tl3_th = transfer["text_law_v3_think"]
        lora_tag = "ON" if (not is_zero_lora and mask_state is None) else "OFF"
        print(
            f"A1_TRANSFER_LORA_{lora_tag} {null_mode}: ret={ret['hits']}/{ret['n_items']} "
            f"text_law_v2={tl2['pair_hits']}/{tl2['n_pairs']} "
            f"text_law_v3_nothink={tl3_nt['pair_hits']}/{tl3_nt['n_pairs']} "
            f"text_law_v3_think={tl3_th['pair_hits']}/{tl3_th['n_pairs']}",
            flush=True,
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    items_ev = _write_stage5_items_and_recount(
        args.out_json, split_records, split_gens, split_preds, split_stats, require_closed_think=True
    )
    adapter_mask_policy = (
        "zero_lora"
        if is_zero_lora
        else ("token_masked_prefill_only" if is_token_masked else "always_active_dense")
    )
    payload = {
        "schema_version": "hcpa_trackA_lora_null_eval_v2",
        "metadata": {
            "null_mode": null_mode,
            "sft_mode": tmeta.get("sft_mode", "legacy"),
            "eval_mode": args.eval_mode,
            "question_field": args.question_field,
            "confirm_locked_blind": bool(args.confirm_locked_blind),
            "require_closed_think": True,
            "adapter_mask_policy": adapter_mask_policy,
            "lora_attached_unmerged": not is_zero_lora,
            "adapter_active_on_pure_text_and_decode": bool(not is_zero_lora and not is_token_masked),
            "pure_text_and_decode_bypass_masked_lora": bool(is_token_masked),
            "lora_always_on": bool(not is_zero_lora and not is_token_masked),
            "zero_lora": is_zero_lora,
            "n_cspd_tokens": n_cspd,
            "conv_tail": conv_tail,
            "shuffle_audit_by_split": shuffle_audit_by_split or None,
            "ckpt_dir": str(args.ckpt_dir),
            "adapter_weights_sha256": adp_sha,
            "cspd_weights_sha256": cspd_sha,
            "encoder_weights_sha256": enc_sha,
            "null_calib_summary": tmeta.get("null_calib_summary"),
            "nullspace_separation_audit": tmeta.get("nullspace_separation_audit"),
            "data_dir": str(args.data_dir),
            "split_sha256": split_sha,
            "producer_git_sha": args.producer_git_sha,
            "quark_revision": QUARK_REVISION,
            "use_maxwell_2d": bool(encoder.config.use_maxwell_2d),
            "use_maxwell_2d_v2": bool(encoder.config.use_maxwell_2d_v2),
            "use_maxwell_2d_v3": bool(getattr(encoder.config, "use_maxwell_2d_v3", False)),
            "include_shaping_channels": bool(encoder.config.include_shaping_channels),
            "include_virial_channels": bool(getattr(encoder.config, "include_virial_channels", False)),
            "split_signed_slots": bool(getattr(encoder.config, "split_signed_slots", False)),
            "mask_thomson_z_coords": bool(getattr(encoder.config, "mask_thomson_z_coords", False)),
            "equivariant_embed_corrected": bool(encoder.config.equivariant_embed_corrected),
            "mask_real_shaping_labels": bool(tmeta.get("mask_real_shaping_labels", False)),
            "prefix_tail_mode": str(tmeta.get("prefix_tail_mode", "legacy")),
            "synth_states_sha256": tmeta.get("synth_states_sha256"),
            "think_tokens": args.think_tokens,
            "final_tokens": args.final_tokens,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "items_evidence": items_ev,
        },
        "internal_think_spearman": think_spearman,
        "splits": split_stats,
        "general_retention": transfer["general_retention"] if transfer is not None else None,
        "text_law_v2": transfer["text_law_v2"] if transfer is not None else None,
        "text_law_v3_nothink": transfer["text_law_v3_nothink"] if transfer is not None else None,
        "text_law_v3_think": transfer["text_law_v3_think"] if transfer is not None else None,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"A1_EVAL_SAVED out={args.out_json} recount={items_ev['recount_status']}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Track A Phase A1 / A1-v2: Single-pass non-forgetting plasma grounding.")
    p.add_argument("--mode", type=str, required=True, choices=["train", "eval"])
    p.add_argument("--null-mode", type=str, default="lora_null_frozenA", choices=list(VALID_NULL_MODES))
    p.add_argument("--sft-mode", type=str, default="prefix_only", choices=["legacy", "prefix_only"])
    p.add_argument("--preserve-signed-mean", action="store_true", default=False)
    p.add_argument("--use-maxwell-2d", action="store_true", default=False)
    p.add_argument("--use-maxwell-2d-v2", action="store_true", default=False)
    p.add_argument("--use-maxwell-2d-v3", action="store_true", default=False)
    p.add_argument("--include-shaping-channels", action="store_true", default=False)
    p.add_argument("--include-virial-channels", action="store_true", default=False)
    p.add_argument("--split-signed-slots", action="store_true", default=False)
    p.add_argument("--mask-thomson-z-coords", action="store_true", default=False)
    p.add_argument("--equivariant-embed-corrected", action="store_true", default=False)
    p.add_argument("--mask-real-shaping-labels", action="store_true", default=False)
    p.add_argument("--synth-states-jsonl", type=Path, default=None)
    p.add_argument("--prefix-tail-mode", type=str, default="legacy", choices=["legacy", "think_cue"])
    p.add_argument("--n-cspd-tokens", type=int, default=8)
    p.add_argument("--conv-tail", type=int, default=3)
    p.add_argument("--eval-mode", type=str, default="singlepass", choices=["singlepass", "raw_sensor_swap", "shuffled_sensor"])
    p.add_argument("--question-field", type=str, default="question", choices=["question", "question_recall"])
    p.add_argument("--confirm-locked-blind", action="store_true", default=False)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--quark-dir", type=Path, default=resolve_quark_dir(None))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--splits", type=str, default="d3d_val,mast_zeroshot,cross_val")
    p.add_argument("--think-tokens", type=int, default=1536)
    p.add_argument("--final-tokens", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--skip-retention", action="store_true", default=False)
    p.add_argument("--producer-git-sha", type=str, default="UNSET")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--max-steps", type=int, default=260)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--prewarm-steps", type=int, default=250)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--proj-basis-dim", type=int, default=256)
    p.add_argument("--lora-lr", type=float, default=1.2e-4)
    p.add_argument("--encoder-lr", type=float, default=5e-4)
    p.add_argument("--replay-ratio", type=float, default=None)
    args = p.parse_args()
    if args.mode == "train":
        if args.out_dir is None:
            raise ValueError("--out-dir is required for --mode train")
        _run_train_lora_null(args)
    else:
        _run_eval_lora_null(args)


if __name__ == "__main__":
    main()
