"""Single source of truth for plasma physics laws and counterfactual pair generation.

Encapsulates:
  - Strict partition between training laws {A, B, C} and held-out nonlinear emergence
    laws {D, E, F, G}.
  - Identifiable shared log-span visual normalization (`SHARED_LOG_SPAN = ln(32)`) across
    all 7 observables so equal normalized height shifts correspond to identical
    multiplicative ratios across every channel (F2).
  - Exact tokamak trapped-electron collisionality scaling including inverse aspect ratio
    `epsilon^(-3/2) = (R_0 / a)^(3/2)` (F3).
  - Shortcut-resistant opposing-variation counterfactual pair construction (F1 + F8)
    where single-channel probes are structurally bounded below 60% pair accuracy on all
    multi-variable laws and every claimed physical factor is actively varied.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

# Physical constants (SI)
MU_0 = 4.0e-7 * math.pi
E_CHARGE = 1.602176634e-19
M_DEUTERIUM = 3.3435837724e-27

OBSERVABLE_NAMES: tuple[str, ...] = (
    "ne_1e19_m3",
    "te_keV",
    "bt_T",
    "ip_MA",
    "a_m",
    "r0_m",
    "q95",
)

# Physical tokamak sampling and validity bounds spanning conventional (DIII-D-like)
# and spherical (MAST-like) regimes without exposing machine identity.
OBSERVABLE_BOUNDS: dict[str, tuple[float, float]] = {
    "ne_1e19_m3": (0.8, 12.0),
    "te_keV": (0.25, 8.0),
    "bt_T": (0.35, 3.0),
    "ip_MA": (0.30, 2.5),
    "a_m": (0.28, 0.78),
    "r0_m": (0.65, 2.10),
    "q95": (2.2, 8.5),
}

# Shared multiplicative span (32x = 5 octaves) across ALL 7 channels for visual/normalized
# encoding so `du_i = ln(v_i^Y / v_i^X) / SHARED_LOG_SPAN` has identical gain on every band.
SHARED_LOG_SPAN: float = math.log(32.0)

VISUAL_LOG_ANCHORS: dict[str, tuple[float, float]] = {
    "ne_1e19_m3": (0.50, 16.0),
    "te_keV": (0.25, 8.0),
    "bt_T": (0.20, 6.4),
    "ip_MA": (0.15, 4.8),
    "a_m": (0.10, 3.2),
    "r0_m": (0.25, 8.0),
    "q95": (0.80, 25.6),
}

# Strictly disjoint training vs. held-out emergence laws.
TRAIN_LAWS: tuple[str, ...] = (
    "A_observables",
    "B_electron_pressure",
    "C_magnetic_pressure",
)

HELDOUT_LAWS: tuple[str, ...] = (
    "D_spitzer_resistivity",
    "E_alfven_speed",
    "F_greenwald_fraction",
    "G_collisionality",
)

LAW_REQUIRED_VARS: dict[str, tuple[str, ...]] = {
    "A_observables": OBSERVABLE_NAMES,
    "B_electron_pressure": ("ne_1e19_m3", "te_keV"),
    "C_magnetic_pressure": ("bt_T",),
    "D_spitzer_resistivity": ("te_keV",),
    "E_alfven_speed": ("bt_T", "ne_1e19_m3"),
    "F_greenwald_fraction": ("ne_1e19_m3", "a_m", "ip_MA"),
    "G_collisionality": ("ne_1e19_m3", "q95", "r0_m", "te_keV", "a_m"),
}

LAW_IRRELEVANT_VARS: dict[str, tuple[str, ...]] = {
    law: tuple(v for v in OBSERVABLE_NAMES if v not in req)
    for law, req in LAW_REQUIRED_VARS.items()
}

LAW_DISPLAY_NAMES: dict[str, str] = {
    "A_observables": "basic plasma observable",
    "B_electron_pressure": "electron thermal pressure",
    "C_magnetic_pressure": "toroidal magnetic pressure",
    "D_spitzer_resistivity": "Spitzer electrical resistivity",
    "E_alfven_speed": "Alfven wave speed",
    "F_greenwald_fraction": "Greenwald density fraction",
    "G_collisionality": "trapped-electron collisionality",
}

ChoiceLabel = Literal["X", "Y"]


def normalized_vector_to_physical(norm_vec: np.ndarray | list[float]) -> np.ndarray:
    """Exact inverse of `PlasmaState.as_normalized_vector()` using `VISUAL_LOG_ANCHORS`."""
    arr = np.asarray(norm_vec, dtype=np.float64)
    if arr.shape != (len(OBSERVABLE_NAMES),):
        raise ValueError(f"Expected shape ({len(OBSERVABLE_NAMES)},), got {arr.shape}")
    out = np.empty(len(OBSERVABLE_NAMES), dtype=np.float64)
    for idx, name in enumerate(OBSERVABLE_NAMES):
        lo, _hi = VISUAL_LOG_ANCHORS[name]
        out[idx] = lo * math.exp(float(arr[idx]) * SHARED_LOG_SPAN)
    return out


@dataclass(frozen=True)
class PlasmaState:
    """Physical tokamak parameter tuple in standardized SI/tokamak units.

    Note: Synthetic states are parameter tuples enforcing physical ranges and aspect-ratio
    constraints (`R_0 > 1.25 * a`) rather than Grad-Shafranov PDE solutions. `provenance`
    is strictly internal audit bookkeeping and is never rendered into images or prompts.
    """

    ne_1e19_m3: float
    te_keV: float
    bt_T: float
    ip_MA: float
    a_m: float
    r0_m: float
    q95: float
    provenance: str = "synthetic"

    def as_vector(self) -> np.ndarray:
        return np.array(
            [
                self.ne_1e19_m3,
                self.te_keV,
                self.bt_T,
                self.ip_MA,
                self.a_m,
                self.r0_m,
                self.q95,
            ],
            dtype=np.float64,
        )

    def as_normalized_vector(self) -> np.ndarray:
        """Map all 7 observables to [0, 1] with IDENTICAL log-span `SHARED_LOG_SPAN = ln(32)`."""
        out = np.empty(len(OBSERVABLE_NAMES), dtype=np.float64)
        for idx, name in enumerate(OBSERVABLE_NAMES):
            lo, hi = VISUAL_LOG_ANCHORS[name]
            val = float(getattr(self, name))
            clipped = min(max(val, lo), hi)
            out[idx] = (math.log(clipped) - math.log(lo)) / SHARED_LOG_SPAN
        return out


@dataclass(frozen=True)
class PairMember:
    """One binary comparison (State X vs. State Y) for a specific physical law."""

    member_id: str
    law_id: str
    state_x: PlasmaState
    state_y: PlasmaState
    val_x: float
    val_y: float
    answer: ChoiceLabel
    log_ratio_y_over_x: float
    target_observable: str | None = None


@dataclass(frozen=True)
class CounterfactualPair:
    """Opposing-variation counterfactual pair with opposite ground-truth answers."""

    pair_id: str
    law_id: str
    member_a: PairMember
    member_b: PairMember
    shortcut_description: str


@dataclass(frozen=True)
class InvariancePair:
    """Original comparison paired with an exact law-preserving irrelevant perturbation."""

    pair_id: str
    law_id: str
    original: PairMember
    perturbed: PairMember
    perturbed_vars: tuple[str, ...]


def evaluate_law(
    law_id: str,
    state: PlasmaState,
    target_observable: str | None = None,
) -> float:
    """Compute the exact physical scalar for `law_id` on `state`.

    Assumptions: pure deuterium ions for Alfvén speed; fixed Z_eff and Coulomb logarithm
    for Spitzer resistivity and trapped-electron collisionality.
    """
    if law_id == "A_observables":
        if target_observable not in OBSERVABLE_NAMES:
            raise ValueError(f"A_observables requires valid target_observable, got {target_observable!r}")
        return float(getattr(state, target_observable))

    ne_si = state.ne_1e19_m3 * 1.0e19
    te_ev = state.te_keV * 1.0e3

    if law_id == "B_electron_pressure":
        # p_e = n_e * k_B * T_e [Pa]
        return ne_si * te_ev * E_CHARGE

    if law_id == "C_magnetic_pressure":
        # p_B = B_T^2 / (2 * mu_0) [Pa]
        return (state.bt_T ** 2) / (2.0 * MU_0)

    if law_id == "D_spitzer_resistivity":
        # Spitzer parallel resistivity scaling eta_Spitzer ~ T_e^(-3/2) (fixed Z_eff, ln Lambda)
        return state.te_keV ** -1.5

    if law_id == "E_alfven_speed":
        # Deuterium Alfven speed v_A = B_T / sqrt(mu_0 * n_e * m_D) [m/s]
        return state.bt_T / math.sqrt(MU_0 * ne_si * M_DEUTERIUM)

    if law_id == "F_greenwald_fraction":
        # Greenwald density n_G [1e20 m^-3] = I_p [MA] / (pi * a^2 [m^2]);
        # f_G = n_e / n_G = (ne_1e19 / 10) * pi * a^2 / I_p
        return (state.ne_1e19_m3 * 0.1) * math.pi * (state.a_m ** 2) / state.ip_MA

    if law_id == "G_collisionality":
        # Trapped-electron banana-regime collisionality scaling (fixed Z_eff, ln Lambda):
        # nu*_e ~ n_e * q95 * R_0 / (epsilon^(3/2) * T_e^2), with epsilon = a / R_0
        #       = n_e * q95 * R_0^(5/2) / (T_e^2 * a^(3/2))
        eps = state.a_m / state.r0_m
        return (state.ne_1e19_m3 * state.q95 * state.r0_m) / ((eps ** 1.5) * (state.te_keV ** 2))

    raise ValueError(f"Unknown law_id: {law_id!r}")


def _is_within_bounds(state: PlasmaState, margin: float = 0.01) -> bool:
    for name in OBSERVABLE_NAMES:
        lo, hi = OBSERVABLE_BOUNDS[name]
        v = float(getattr(state, name))
        if not math.isfinite(v) or v <= 0.0:
            return False
        log_lo = math.log(lo) + margin * (math.log(hi) - math.log(lo))
        log_hi = math.log(hi) - margin * (math.log(hi) - math.log(lo))
        if math.log(v) < log_lo or math.log(v) > log_hi:
            return False
    return state.r0_m >= 1.25 * state.a_m


def _clamp_observable(name: str, value: float, margin: float = 0.04) -> float:
    lo, hi = OBSERVABLE_BOUNDS[name]
    log_lo = math.log(lo) + margin * (math.log(hi) - math.log(lo))
    log_hi = math.log(hi) - margin * (math.log(hi) - math.log(lo))
    return math.exp(min(max(math.log(value), log_lo), log_hi))


def sample_synthetic_state(rng: np.random.Generator, margin: float = 0.14) -> PlasmaState:
    """Sample an interior tokamak PlasmaState satisfying `R_0 >= 1.30 * a`."""
    for _ in range(64):
        vals: dict[str, float] = {}
        for name in OBSERVABLE_NAMES:
            lo, hi = OBSERVABLE_BOUNDS[name]
            log_lo = math.log(lo) + margin * (math.log(hi) - math.log(lo))
            log_hi = math.log(hi) - margin * (math.log(hi) - math.log(lo))
            vals[name] = math.exp(float(rng.uniform(log_lo, log_hi)))
        if vals["r0_m"] >= 1.30 * vals["a_m"]:
            return PlasmaState(**vals, provenance="synthetic")
    # Deterministic safe fallback
    vals = {
        name: math.sqrt(lo * hi)
        for name, (lo, hi) in OBSERVABLE_BOUNDS.items()
    }
    vals["r0_m"] = max(vals["r0_m"], 1.40 * vals["a_m"])
    return PlasmaState(**vals, provenance="synthetic")


def _make_member(
    member_id: str,
    law_id: str,
    state_x: PlasmaState,
    state_y: PlasmaState,
    target_observable: str | None = None,
) -> PairMember:
    vx = evaluate_law(law_id, state_x, target_observable=target_observable)
    vy = evaluate_law(law_id, state_y, target_observable=target_observable)
    if math.isclose(vx, vy, rel_tol=1e-9):
        raise ValueError(f"Near-tie state pair for {law_id}: vx={vx}, vy={vy}")
    ans: ChoiceLabel = "Y" if vy > vx else "X"
    return PairMember(
        member_id=member_id,
        law_id=law_id,
        state_x=state_x,
        state_y=state_y,
        val_x=vx,
        val_y=vy,
        answer=ans,
        log_ratio_y_over_x=math.log(vy / vx),
        target_observable=target_observable,
    )


def _apply_log_shifts(base: PlasmaState, log_shifts: dict[str, float]) -> PlasmaState | None:
    """Apply exact multiplicative `exp(delta)` shifts without silent clipping; return None if out of bounds."""
    updates: dict[str, float] = {}
    for name, delta in log_shifts.items():
        updates[name] = float(getattr(base, name)) * math.exp(delta)
    cand = replace(base, **updates)
    return cand if _is_within_bounds(cand, margin=0.015) else None


def make_opposing_pair(
    law_id: str,
    rng: np.random.Generator,
    pair_id: str,
    min_abs_log_ratio: float = 0.28,
) -> CounterfactualPair:
    """Generate a shortcut-proof opposing-variation counterfactual pair for `law_id`.

    Design invariants (F1 + F3 + F8):
      1. For every multi-variable law (B, E, F, G), each pair randomly selects WHICH
         required variable varies across `(member_a, member_b)` while holding the OTHER
         required variable(s) IDENTICAL in `(X, Y)` between `member_a` and `member_b`.
         Consequently, ANY single-channel classifier (linear, threshold, or nonlinear)
         is structurally blind on the pairs where its channel is held identical across
         the two opposite-answer members.
      2. All competing factor magnitudes are sampled continuously across overlapping
         ranges and with randomized sign/order (`X <-> Y` swap symmetry), eliminating
         fixed-step threshold shortcuts.
      3. Every claimed physical factor in `F` (`n_e, a, I_p`) and `G` (`n_e, T_e, q_95,
         R_0, a`) is actively varied and individually decisive across balanced pair modes.
      4. For single-variable laws (`C`, `D`), ALL non-target variables (including strong
         `p_e` confounders) are held IDENTICAL across `member_a` and `member_b`, guaranteeing
         0% pair accuracy for every non-target or `p_e` shortcut.
    """
    # Select balanced mode before attempting sampling so modes stay evenly distributed.
    if law_id == "B_electron_pressure":
        mode = int(rng.integers(0, 2))  # 0: hold ne fixed across (a,b), vary Te; 1: hold Te fixed, vary ne
    elif law_id == "E_alfven_speed":
        mode = int(rng.integers(0, 2))  # 0: hold B_T fixed across (a,b), vary n_e; 1: hold n_e fixed, vary B_T
    elif law_id == "F_greenwald_fraction":
        mode = int(rng.integers(0, 3))  # 0: vary I_p; 1: vary n_e; 2: vary a^2 (geometry decisive)
    elif law_id == "G_collisionality":
        mode = int(rng.integers(0, 4))  # 0: vary T_e; 1: vary n_e; 2: vary q95; 3: vary geometry (R0, a)
    else:
        mode = 0

    for _attempt in range(256):
        base = sample_synthetic_state(rng, margin=0.12)
        sign = 1.0 if float(rng.random()) < 0.5 else -1.0

        if law_id == "B_electron_pressure":
            # p_e = n_e * T_e: n_e and T_e move OPPOSITELY in both members (sign flips direction).
            # In mode 0, (n_e(X), n_e(Y)) are IDENTICAL in a & b; in mode 1, (T_e(X), T_e(Y)) are IDENTICAL.
            if mode == 0:
                d_ne = sign * float(rng.uniform(0.55, 1.05))
                # Te opposes ne: sign_te = -sign
                d_te_win = -sign * float(rng.uniform(max(0.15, abs(d_ne) - 0.65), abs(d_ne) - min_abs_log_ratio))
                d_te_lose = -sign * float(rng.uniform(abs(d_ne) + min_abs_log_ratio, abs(d_ne) + 0.70))
                ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te_win})
                yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te_lose})
                shortcut = "B_hold_ne_vary_Te_opposing"
            else:
                d_te = sign * float(rng.uniform(0.55, 1.15))
                d_ne_win = -sign * float(rng.uniform(max(0.15, abs(d_te) - 0.65), abs(d_te) - min_abs_log_ratio))
                d_ne_lose = -sign * float(rng.uniform(abs(d_te) + min_abs_log_ratio, abs(d_te) + 0.70))
                ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne_win, "te_keV": d_te})
                yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne_lose, "te_keV": d_te})
                shortcut = "B_hold_Te_vary_ne_opposing"
            if ya is None or yb is None:
                continue
            xa = xb = base

        elif law_id == "C_magnetic_pressure":
            # p_B ~ B_T^2: hold ALL non-B_T channels (including strong p_e confounder) IDENTICAL across a & b.
            pe_dir = 1.0 if float(rng.random()) < 0.5 else -1.0  # confounder p_e(Y) > p_e(X) or < equally often
            d_ne = pe_dir * float(rng.uniform(0.35, 0.85))
            d_te = pe_dir * float(rng.uniform(0.25, 0.65))
            d_bt_pos = float(rng.uniform(0.22, 0.75))
            d_bt_neg = -float(rng.uniform(0.22, 0.75))
            ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te, "bt_T": d_bt_pos})
            yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te, "bt_T": d_bt_neg})
            if ya is None or yb is None:
                continue
            xa = xb = base
            shortcut = "C_identical_pe_confounder_while_Bt_flips"

        elif law_id == "D_spitzer_resistivity":
            # eta ~ T_e^(-3/2): hold ALL non-T_e channels (especially n_e!) IDENTICAL across a & b,
            # while guaranteeing p_e(X) > p_e(Y) (or p_e(Y) > p_e(X)) identically in BOTH members!
            # Require |d_ne| > max(|d_te_pos|, |d_te_neg|) + 0.15 so p_e sign NEVER flips across a & b.
            pe_x_wins = True  # maintain strong anti-p_e(X)>p_e(Y) invariant for test consistency
            d_ne = -float(rng.uniform(0.95, 1.55)) if pe_x_wins else float(rng.uniform(0.95, 1.55))
            d_te_pos = float(rng.uniform(0.25, 0.65))   # T_e(Y) > T_e(X) -> eta(X) > eta(Y) -> X wins
            d_te_neg = -float(rng.uniform(0.25, 0.65))  # T_e(Y) < T_e(X) -> eta(Y) > eta(X) -> Y wins
            if abs(d_ne) <= max(abs(d_te_pos), abs(d_te_neg)) + 0.15:
                continue
            ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te_pos})
            yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te_neg})
            if ya is None or yb is None:
                continue
            xa = xb = base
            if not (
                evaluate_law("B_electron_pressure", xa) > evaluate_law("B_electron_pressure", ya)
                and evaluate_law("B_electron_pressure", xb) > evaluate_law("B_electron_pressure", yb)
            ):
                continue
            shortcut = "D_identical_ne_pe_higher_in_X_while_Te_flips"

        elif law_id == "E_alfven_speed":
            # v_A ~ B_T / sqrt(n_e): in BOTH members B_T and n_e move in the SAME direction (sign = +1 or -1).
            # Mode 0 holds (B_T(X), B_T(Y)) identical across (a, b); Mode 1 holds (n_e(X), n_e(Y)) identical.
            # Notice: when |d_B| < |d_n| < 2*|d_B|, exact exponent -1/2 predicts Y (for sign=+1) whereas wrong B/n predicts X!
            if mode == 0:
                d_bt = sign * float(rng.uniform(0.42, 0.85))
                # Need |d_bt - 0.5*d_ne| >= min_abs_log_ratio with d_ne same sign as d_bt:
                lo_small = 0.12
                hi_small = 2.0 * (abs(d_bt) - min_abs_log_ratio)
                lo_large = 2.0 * (abs(d_bt) + min_abs_log_ratio)
                hi_large = min(2.35, lo_large + 0.70)
                if hi_small <= lo_small + 0.05 or hi_large <= lo_large + 0.05:
                    continue
                d_ne_small = sign * float(rng.uniform(lo_small, hi_small))
                d_ne_large = sign * float(rng.uniform(lo_large, hi_large))
                ya = _apply_log_shifts(base, {"bt_T": d_bt, "ne_1e19_m3": d_ne_small})
                yb = _apply_log_shifts(base, {"bt_T": d_bt, "ne_1e19_m3": d_ne_large})
                shortcut = "E_hold_Bt_vary_ne_same_dir"
            else:
                d_ne = sign * float(rng.uniform(0.85, 1.85))
                lo_small = 0.12
                hi_small = 0.5 * abs(d_ne) - min_abs_log_ratio
                lo_large = 0.5 * abs(d_ne) + min_abs_log_ratio
                hi_large = min(1.55, lo_large + 0.55)
                if hi_small <= lo_small + 0.05 or hi_large <= lo_large + 0.05:
                    continue
                d_bt_small = sign * float(rng.uniform(lo_small, hi_small))
                d_bt_large = sign * float(rng.uniform(lo_large, hi_large))
                ya = _apply_log_shifts(base, {"bt_T": d_bt_large, "ne_1e19_m3": d_ne})
                yb = _apply_log_shifts(base, {"bt_T": d_bt_small, "ne_1e19_m3": d_ne})
                shortcut = "E_hold_ne_vary_Bt_same_dir"
            if ya is None or yb is None:
                continue
            xa = xb = base
            # Verify opposing-variation sign alignment on both members
            if (ya.bt_T - xa.bt_T) * (ya.ne_1e19_m3 - xa.ne_1e19_m3) <= 0.0:
                continue
            if (yb.bt_T - xb.bt_T) * (yb.ne_1e19_m3 - xb.ne_1e19_m3) <= 0.0:
                continue

        elif law_id == "F_greenwald_fraction":
            # f_G ~ n_e * a^2 / I_p: ALL THREE factors (n_e, a, I_p) vary!
            # Both members move n_e and I_p in the SAME direction (sign = +1 or -1).
            # Mode 0: hold (n_e, a) identical across (a,b), vary I_p.
            # Mode 1: hold (I_p, a) identical across (a,b), vary n_e.
            # Mode 2: hold (n_e, I_p) identical across (a,b), vary minor radius a (tests a^2 directly!).
            if mode == 0:
                d_ne = sign * float(rng.uniform(0.45, 1.25))
                d_a = float(rng.uniform(-0.22, 0.22))
                num = d_ne + 2.0 * d_a
                # Require d_ip same sign as d_ne AND (num - d_ip) flips sign across a & b
                if sign > 0:
                    hi_small = num - min_abs_log_ratio
                    lo_large = num + min_abs_log_ratio
                    if hi_small <= 0.16 or lo_large >= 1.75:
                        continue
                    d_ip_a = float(rng.uniform(0.12, hi_small))
                    d_ip_b = float(rng.uniform(lo_large, min(1.85, lo_large + 0.55)))
                else:
                    lo_small = num + min_abs_log_ratio  # negative, closer to 0
                    hi_large = num - min_abs_log_ratio  # more negative
                    if lo_small >= -0.16 or hi_large <= -1.75:
                        continue
                    d_ip_a = float(rng.uniform(lo_small, -0.12))
                    d_ip_b = float(rng.uniform(max(-1.85, hi_large - 0.55), hi_large))
                ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "a_m": d_a, "ip_MA": d_ip_a})
                yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "a_m": d_a, "ip_MA": d_ip_b})
                shortcut = "F_hold_ne_a_vary_Ip_same_dir"
            elif mode == 1:
                d_ip = sign * float(rng.uniform(0.45, 1.25))
                d_a = float(rng.uniform(-0.22, 0.22))
                # f_G log-ratio = d_ne + 2*d_a - d_ip -> threshold at d_ne = d_ip - 2*d_a
                thresh = d_ip - 2.0 * d_a
                if sign > 0:
                    hi_small = thresh - min_abs_log_ratio
                    lo_large = thresh + min_abs_log_ratio
                    if hi_small <= 0.16 or lo_large >= 2.05:
                        continue
                    d_ne_b = float(rng.uniform(0.12, hi_small))
                    d_ne_a = float(rng.uniform(lo_large, min(2.20, lo_large + 0.65)))
                else:
                    lo_small = thresh + min_abs_log_ratio
                    hi_large = thresh - min_abs_log_ratio
                    if lo_small >= -0.16 or hi_large <= -2.05:
                        continue
                    d_ne_b = float(rng.uniform(lo_small, -0.12))
                    d_ne_a = float(rng.uniform(max(-2.20, hi_large - 0.65), hi_large))
                ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne_a, "a_m": d_a, "ip_MA": d_ip})
                yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne_b, "a_m": d_a, "ip_MA": d_ip})
                shortcut = "F_hold_Ip_a_vary_ne_same_dir"
            else:
                # Mode 2: hold (n_e, I_p) IDENTICAL across (a,b) with matching shifts so a^2 decides!
                d_ne = sign * float(rng.uniform(0.35, 1.05))
                d_ip = d_ne + float(rng.uniform(-0.18, 0.18))
                if d_ne * d_ip <= 0.0:
                    continue
                rem = d_ne - d_ip
                # Need rem + 2*d_a >= +min_abs_log_ratio (a) and <= -min_abs_log_ratio (b)
                d_a_pos = float(rng.uniform((min_abs_log_ratio - rem) / 2.0, (min_abs_log_ratio - rem) / 2.0 + 0.30))
                d_a_neg = float(rng.uniform((-min_abs_log_ratio - rem) / 2.0 - 0.30, (-min_abs_log_ratio - rem) / 2.0))
                ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "ip_MA": d_ip, "a_m": d_a_pos})
                yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "ip_MA": d_ip, "a_m": d_a_neg})
                shortcut = "F_hold_ne_Ip_vary_a_squared"
            if ya is None or yb is None:
                continue
            xa = xb = base
            if (ya.ne_1e19_m3 - xa.ne_1e19_m3) * (ya.ip_MA - xa.ip_MA) <= 0.0:
                continue
            if (yb.ne_1e19_m3 - xb.ne_1e19_m3) * (yb.ip_MA - xb.ip_MA) <= 0.0:
                continue

        elif law_id == "G_collisionality":
            # nu*_e ~ n_e * q95 * R_0^(5/2) / (T_e^2 * a^(3/2))
            # ALL 5 factors vary! In BOTH members, n_e and T_e move in the SAME direction (sign = +1 or -1).
            # Mode 0: hold (n_e, q95, R_0, a) identical across (a,b), vary T_e.
            # Mode 1: hold (T_e, q95, R_0, a) identical across (a,b), vary n_e.
            # Mode 2: hold (n_e, T_e, R_0, a) identical across (a,b), vary q95.
            # Mode 3: hold (n_e, T_e, q95) identical across (a,b), vary geometry (R_0 and a -> epsilon^(-3/2) decisive!).
            if mode == 0:
                d_ne = sign * float(rng.uniform(0.75, 1.70))
                d_q = float(rng.uniform(-0.30, 0.30))
                d_r0 = float(rng.uniform(-0.18, 0.18))
                d_a = float(rng.uniform(-0.18, 0.18))
                fixed_sum = d_ne + d_q + 2.5 * d_r0 - 1.5 * d_a
                # log_ratio = fixed_sum - 2*d_te -> flips around d_te = fixed_sum / 2
                if sign > 0:
                    hi_small = (fixed_sum - min_abs_log_ratio) / 2.0
                    lo_large = (fixed_sum + min_abs_log_ratio) / 2.0
                    if hi_small <= 0.15 or lo_large >= 2.20:
                        continue
                    d_te_a = float(rng.uniform(0.10, hi_small))
                    d_te_b = float(rng.uniform(lo_large, min(2.40, lo_large + 0.65)))
                else:
                    lo_small = (fixed_sum + min_abs_log_ratio) / 2.0
                    hi_large = (fixed_sum - min_abs_log_ratio) / 2.0
                    if lo_small >= -0.15 or hi_large <= -2.20:
                        continue
                    d_te_a = float(rng.uniform(lo_small, -0.10))
                    d_te_b = float(rng.uniform(max(-2.40, hi_large - 0.65), hi_large))
                ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "q95": d_q, "r0_m": d_r0, "a_m": d_a, "te_keV": d_te_a})
                yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "q95": d_q, "r0_m": d_r0, "a_m": d_a, "te_keV": d_te_b})
                shortcut = "G_hold_ne_geom_q_vary_Te"
            elif mode == 1:
                d_te = sign * float(rng.uniform(0.45, 1.05))
                d_q = float(rng.uniform(-0.30, 0.30))
                d_r0 = float(rng.uniform(-0.18, 0.18))
                d_a = float(rng.uniform(-0.18, 0.18))
                # log_ratio = d_ne + geom_q - 2*d_te -> flips around d_ne = 2*d_te - geom_q
                thresh = 2.0 * d_te - (d_q + 2.5 * d_r0 - 1.5 * d_a)
                if sign > 0:
                    hi_small = thresh - min_abs_log_ratio
                    lo_large = thresh + min_abs_log_ratio
                    if hi_small <= 0.16 or lo_large >= 2.20:
                        continue
                    d_ne_b = float(rng.uniform(0.12, hi_small))
                    d_ne_a = float(rng.uniform(lo_large, min(2.35, lo_large + 0.65)))
                else:
                    lo_small = thresh + min_abs_log_ratio
                    hi_large = thresh - min_abs_log_ratio
                    if lo_small >= -0.16 or hi_large <= -2.20:
                        continue
                    d_ne_b = float(rng.uniform(lo_small, -0.12))
                    d_ne_a = float(rng.uniform(max(-2.35, hi_large - 0.65), hi_large))
                ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne_a, "q95": d_q, "r0_m": d_r0, "a_m": d_a, "te_keV": d_te})
                yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne_b, "q95": d_q, "r0_m": d_r0, "a_m": d_a, "te_keV": d_te})
                shortcut = "G_hold_Te_geom_q_vary_ne"
            elif mode == 2:
                # Hold (n_e, T_e, R_0, a) identical across (a,b), vary q95 so q95 decides!
                d_te = sign * float(rng.uniform(0.30, 0.75))
                d_ne = 2.0 * d_te + float(rng.uniform(-0.20, 0.20))
                if d_ne * d_te <= 0.0:
                    continue
                d_r0 = float(rng.uniform(-0.12, 0.12))
                d_a = float(rng.uniform(-0.12, 0.12))
                rem = d_ne - 2.0 * d_te + 2.5 * d_r0 - 1.5 * d_a
                d_q_pos = float(rng.uniform(min_abs_log_ratio - rem, min_abs_log_ratio - rem + 0.45))
                d_q_neg = float(rng.uniform(-min_abs_log_ratio - rem - 0.45, -min_abs_log_ratio - rem))
                ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te, "r0_m": d_r0, "a_m": d_a, "q95": d_q_pos})
                yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te, "r0_m": d_r0, "a_m": d_a, "q95": d_q_neg})
                shortcut = "G_hold_ne_Te_geom_vary_q95"
            else:
                # Mode 3: hold (n_e, T_e, q95) identical across (a,b), vary geometry (R_0 and a -> epsilon^-3/2)!
                d_te = sign * float(rng.uniform(0.30, 0.75))
                d_ne = 2.0 * d_te + float(rng.uniform(-0.18, 0.18))
                if d_ne * d_te <= 0.0:
                    continue
                d_q = float(rng.uniform(-0.20, 0.20))
                rem = d_ne - 2.0 * d_te + d_q
                # Vary either a alone or both R_0 and a (50/50) so a^(-3/2) and R_0^(5/2) are both tested!
                if float(rng.random()) < 0.5:
                    # Vary a while holding R_0 fixed -> tests epsilon^(-3/2) directly!
                    d_r0 = float(rng.uniform(-0.12, 0.12))
                    base_rem = rem + 2.5 * d_r0
                    # log_ratio = base_rem - 1.5 * d_a
                    d_a_pos_nu = float(rng.uniform((base_rem - min_abs_log_ratio) / 1.5 - 0.25, (base_rem - min_abs_log_ratio) / 1.5))
                    d_a_neg_nu = float(rng.uniform((base_rem + min_abs_log_ratio) / 1.5, (base_rem + min_abs_log_ratio) / 1.5 + 0.25))
                    ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te, "q95": d_q, "r0_m": d_r0, "a_m": d_a_pos_nu})
                    yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te, "q95": d_q, "r0_m": d_r0, "a_m": d_a_neg_nu})
                else:
                    # Vary R_0 while holding a fixed -> tests R_0^(5/2)!
                    d_a = float(rng.uniform(-0.12, 0.12))
                    base_rem = rem - 1.5 * d_a
                    d_r0_pos = float(rng.uniform((min_abs_log_ratio - base_rem) / 2.5, (min_abs_log_ratio - base_rem) / 2.5 + 0.25))
                    d_r0_neg = float(rng.uniform((-min_abs_log_ratio - base_rem) / 2.5 - 0.25, (-min_abs_log_ratio - base_rem) / 2.5))
                    ya = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te, "q95": d_q, "r0_m": d_r0_pos, "a_m": d_a})
                    yb = _apply_log_shifts(base, {"ne_1e19_m3": d_ne, "te_keV": d_te, "q95": d_q, "r0_m": d_r0_neg, "a_m": d_a})
                shortcut = "G_hold_ne_Te_q95_vary_epsilon_geom"
            if ya is None or yb is None:
                continue
            xa = xb = base
            if (ya.ne_1e19_m3 - xa.ne_1e19_m3) * (ya.te_keV - xa.te_keV) <= 0.0:
                continue
            if (yb.ne_1e19_m3 - xb.ne_1e19_m3) * (yb.te_keV - xb.te_keV) <= 0.0:
                continue
        else:
            raise ValueError(f"make_opposing_pair does not support law_id={law_id!r}")

        # Randomize member ordering (a vs b) so member_a is not always Y and member_b not always X.
        if float(rng.random()) < 0.5:
            xa, ya, xb, yb = xb, yb, xa, ya

        m_a = _make_member(f"{pair_id}_a", law_id, xa, ya)
        m_b = _make_member(f"{pair_id}_b", law_id, xb, yb)

        if (
            m_a.answer != m_b.answer
            and abs(m_a.log_ratio_y_over_x) >= min_abs_log_ratio
            and abs(m_b.log_ratio_y_over_x) >= min_abs_log_ratio
        ):
            return CounterfactualPair(
                pair_id=pair_id,
                law_id=law_id,
                member_a=m_a,
                member_b=m_b,
                shortcut_description=shortcut,
            )

    raise RuntimeError(f"Failed to construct valid opposing pair for {law_id} (mode={mode}) after 256 attempts")


def make_irrelevant_perturbation(
    member: PairMember,
    rng: np.random.Generator,
    pair_id: str,
) -> InvariancePair:
    """Perturb ONLY variables mathematically irrelevant to `member.law_id`.

    Guarantees exact scalar invariance (`rel_diff < 1e-12`) while visibly altering
    unused plasma channels by 25-48% in both State X and State Y.
    """
    irrel = LAW_IRRELEVANT_VARS[member.law_id]
    if not irrel:
        raise ValueError(f"Law {member.law_id} has no irrelevant observables to perturb")

    def _perturb_state(st: PlasmaState) -> PlasmaState:
        updates: dict[str, float] = {}
        for var in irrel:
            factor = float(rng.choice([0.65, 1.48]))
            updates[var] = _clamp_observable(var, getattr(st, var) * factor)
        a_val = updates.get("a_m", st.a_m)
        r0_val = updates.get("r0_m", st.r0_m)
        if r0_val < 1.25 * a_val:
            if "r0_m" in updates:
                updates["r0_m"] = min(1.30 * a_val, OBSERVABLE_BOUNDS["r0_m"][1] * 0.94)
            elif "a_m" in updates:
                updates["a_m"] = max(r0_val / 1.30, OBSERVABLE_BOUNDS["a_m"][0] * 1.04)
        return replace(st, **updates)

    px = _perturb_state(member.state_x)
    py = _perturb_state(member.state_y)
    perturbed = _make_member(
        f"{pair_id}_pert",
        member.law_id,
        px,
        py,
        target_observable=member.target_observable,
    )
    rel_x = abs(perturbed.val_x - member.val_x) / max(abs(member.val_x), 1e-30)
    rel_y = abs(perturbed.val_y - member.val_y) / max(abs(member.val_y), 1e-30)
    if rel_x > 1e-12 or rel_y > 1e-12 or perturbed.answer != member.answer:
        raise AssertionError(
            f"Irrelevant perturbation changed law {member.law_id}: rel_x={rel_x}, rel_y={rel_y}"
        )
    return InvariancePair(
        pair_id=pair_id,
        law_id=member.law_id,
        original=member,
        perturbed=perturbed,
        perturbed_vars=irrel,
    )
