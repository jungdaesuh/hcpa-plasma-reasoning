"""Stage-4 v2 multi-axis benchmark builder, zero-EFIT observable bridge, and matched CPU baselines.

Owns: (1) disjoint shot-block pair generation across four clean axes (`U_eq` unseen physics equations,
`RealExp` natural unfiltered experimental outcomes, `ProfileMorph` full-profile thermal energy opposing
7-scalar estimates, `U_pde` equilibrium shaping); (2) DIII-D-only zero-EFIT `ObservableBridgeModel`;
and (3) matched CPU baselines (`B3`, `B4`, `B5_7scalar`, `Equilibrium_Blind_Twin`) with cluster-aware scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hcpa.data_builder import (
    DEFAULT_DATASET_DIR,
    load_dev_allowlists,
    verify_shots_against_sealed_registries,
)
from hcpa.stage2_eval import load_jsonl
from hcpa.stage3b_data import (
    MODALITY_IDS,
    RawDiagnosticSnapshot,
    RawSensorMeasurement,
    load_eval_defg_real_dev_shots,
)
from hcpa.stage3b_encoder import (
    EQUIL_TARGETS,
    STRICT_DIMLESS_LOMO_COLS,
    extract_physics_summary_features,
)
from hcpa.stage4_data import (
    Stage4StateRecord,
    extract_stage4_d3d_states,
    extract_stage4_mast_states,
    format_7scalar_text_summary,
    format_full_raw_diagnostic_text,
)

# Clean chord-agnostic zero-EFIT feature keys (shafranov_rel excluded per R1 audit!).
V2_PHYS_INVARIANT_KEYS: tuple[str, ...] = (
    "aspect_ratio_phys",
    "q95_phys",
    "te_peaking",
    "ne_peaking",
    "pe_peaking",
    "edge_pedestal_ratio",
    "pe_profile_factor",
    "te_p50_over_p90",
    "te_ne_corr",
    "beta_e_proxy",
    "beta_p_e_proxy",
    "pf_quadrupole_norm",
    "pf_hexapole_norm",
    "pf_in_out_asym",
    "pf_divertor_norm",
    "sol_norm",
    "dip_dt_rel",
    "dte_dt_rel",
    "dne_dt_rel",
    "dpe_dt_rel",
    "dte_peak_dt",
    "anchor_bz_ratio",
    "anchor_aspect_log",
    "anchor_pe_ratio",
)

# 12 canonical physical observable channels shared by Path B & Path A-Fixed channel-tagged slots.
# Zero machine IDs; zero EFIT inputs at inference.
V2_OBSERVABLE_CHANNELS: tuple[tuple[str, str, bool], ...] = (
    # (key, symbol, is_signed_rate)
    ("ip_MA", "I_p", False),
    ("bt_T", "B_T", False),
    ("r0_m", "R_0", False),
    ("a_m", "a", False),
    ("q95", "q_95", False),
    ("ne_mean", "n_e", False),
    ("te_p90", "T_e", False),
    ("pe_mean", "p_e_prof", False),
    ("te_peaking", "T_peak", False),
    ("edge_pedestal_ratio", "ped", False),
    ("dpe_dt_rel", "dp_e/dt", True),
    ("dip_dt_rel", "dI_p/dt", True),
)

AXIS_UEQ_TASKS: tuple[str, ...] = (
    "U1_tau_R",
    "U2_alfven",
    "U3_greenwald",
    "U4_beta_te",
    "U5_collisionality",
    "U6_lundquist",
)
AXIS_REALEXP_TASKS: tuple[str, ...] = ("T1_beta_n", "T2_li", "T3_dbeta_dt")
AXIS_PROFILE_TASKS: tuple[str, ...] = ("P1_profile_Wth",)
AXIS_UPDE_TASKS: tuple[str, ...] = ("T4_kappa_unseen", "T5_delta_unseen")

TASK_TO_AXIS: dict[str, str] = {
    **{t: "U_eq" for t in AXIS_UEQ_TASKS},
    **{t: "RealExp" for t in AXIS_REALEXP_TASKS},
    **{t: "ProfileMorph" for t in AXIS_PROFILE_TASKS},
    **{t: "U_pde" for t in AXIS_UPDE_TASKS},
}

MAST_V3_SPLIT_PROVENANCE: str = (
    "dev_repartitioned_for_stage4_tasks_valid_task_blind_for_new_tasks_100_sealed_shots_untouched"
)

V2_TASK_META: dict[str, dict[str, str]] = {
    "U1_tau_R": {
        "axis": "U_eq",
        "name": "Spitzer resistive diffusion time (tau_R ~ a^2 T_e^(3/2))",
        "question": (
            "Assuming pure deuterium plasma with equal Z_eff and Coulomb logarithm, which plasma state "
            "(State X or State Y) has the LONGER global Spitzer resistive magnetic diffusion time "
            "(tau_R proportional to a^2 * T_e^(3/2))?"
        ),
        "question_recall": (
            "Assuming pure deuterium plasma with equal Z_eff and Coulomb logarithm, which plasma state "
            "(State X or State Y) has the LONGER global Spitzer resistive magnetic diffusion time?"
        ),
    },
    "U2_alfven": {
        "axis": "U_eq",
        "name": "Alfven wave velocity (v_A ~ B_T / sqrt(n_e))",
        "question": (
            "Assuming pure deuterium plasma, which plasma state (State X or State Y) has the HIGHER "
            "Alfven wave speed (v_A = B_T / sqrt(mu_0 * rho), scaling as B_T / sqrt(n_e))?"
        ),
        "question_recall": (
            "Assuming pure deuterium plasma, which plasma state (State X or State Y) has the HIGHER "
            "Alfven wave speed?"
        ),
    },
    "U3_greenwald": {
        "axis": "U_eq",
        "name": "Greenwald density fraction (f_G = n_e / (I_p / (pi a^2)))",
        "question": (
            "Which tokamak plasma state (State X or State Y) operates at the HIGHER Greenwald density "
            "fraction (f_G = n_e / n_G, where n_G = I_p / (pi * a^2))?"
        ),
        "question_recall": (
            "Which tokamak plasma state (State X or State Y) operates at the HIGHER Greenwald density fraction?"
        ),
    },
    "U4_beta_te": {
        "axis": "U_eq",
        "name": "Thermal electron toroidal beta (beta_T,e ~ <n_e T_e> / B_T^2)",
        "question": (
            "Which tokamak plasma state (State X or State Y) has the HIGHER profile-averaged thermal "
            "electron toroidal beta (beta_T,e proportional to <n_e * T_e>_profile / B_T^2)?"
        ),
        "question_recall": (
            "Which tokamak plasma state (State X or State Y) has the HIGHER profile-averaged thermal "
            "electron toroidal beta?"
        ),
    },
    "U5_collisionality": {
        "axis": "U_eq",
        "name": "Neoclassical collisionality (nu* ~ q_95 R_0^(5/2) a^(-3/2) n_e / T_e^2)",
        "question": (
            "Assuming pure deuterium plasma with equal Z_eff and Coulomb logarithm, which tokamak plasma "
            "state (State X or State Y) has the HIGHER trapped-particle neoclassical collisionality "
            "(nu* proportional to q_95 * R_0^(5/2) * a^(-3/2) * n_e / T_e^2)?"
        ),
        "question_recall": (
            "Assuming pure deuterium plasma with equal Z_eff and Coulomb logarithm, which tokamak plasma "
            "state (State X or State Y) has the HIGHER neoclassical banana-regime electron collisionality parameter (nu*_e)?"
        ),
    },
    "U6_lundquist": {
        "axis": "U_eq",
        "name": "Lundquist number (S = tau_R / tau_A ~ a B_T T_e^(3/2) / sqrt(n_e))",
        "question": (
            "Assuming pure deuterium plasma with equal Z_eff and Coulomb logarithm, which plasma state "
            "(State X or State Y) has the HIGHER Lundquist number S = tau_R / tau_A, combining Spitzer "
            "resistive diffusion time (tau_R ~ a^2 T_e^(3/2)) and Alfven transit time (tau_A ~ a / v_A)?"
        ),
        "question_recall": (
            "Assuming pure deuterium plasma with equal Z_eff and Coulomb logarithm, which plasma state "
            "(State X or State Y) has the HIGHER dimensionless Lundquist number S?"
        ),
    },
    "T1_beta_n": {
        "axis": "RealExp",
        "name": "Experimental normalized Troyon beta (beta_N)",
        "question": (
            "Which real tokamak discharge state (State X or State Y) achieves the HIGHER experimental "
            "normalized Troyon beta (beta_N = beta_T / (I_p / (a B_T))), accounting for full radial "
            "thermal + fast-ion pressure integration, pedestal height, and equilibrium volume?"
        ),
    },
    "T2_li": {
        "axis": "RealExp",
        "name": "Experimental internal inductance (l_i)",
        "question": (
            "Which real tokamak discharge state (State X or State Y) has the HIGHER experimental "
            "internal inductance (l_i, indicating a more centrally peaked toroidal current density profile), "
            "combining Spitzer temperature peaking, inductive current ramp (dI_p/dt), and profile shape?"
        ),
    },
    "T3_dbeta_dt": {
        "axis": "RealExp",
        "name": "Future experimental normalized beta rate (d beta_N / dt over next ~85 ms)",
        "question": (
            "Given ONLY causal raw diagnostics measured up to time t (current profiles, coil currents, "
            "and recent causal rates of change), which discharge (State X or State Y) experiences the "
            "MORE POSITIVE rate of change in normalized beta (d beta_N / dt over the next ~85 ms)?"
        ),
    },
    "P1_profile_Wth": {
        "axis": "ProfileMorph",
        "name": "Profile-integrated electron thermal energy (W_e ~ <n_e(s) T_e(s)> * R_0 a^2)",
        "question": (
            "Accounting for the FULL measured Thomson profile shape (broad H-mode pedestal vs peaked "
            "core profile, where pointwise <n_e(s) * T_e(s)> differs from naive <n_e> * T_e,p90), which "
            "plasma state (State X or State Y) stores HIGHER total electron thermal energy "
            "(W_e proportional to <n_e * T_e>_profile * R_0 * a^2)?"
        ),
        "question_recall": (
            "Accounting for the FULL measured Thomson radial profile shape (broad pedestal versus peaked "
            "core) and plasma volume, which plasma state (State X or State Y) stores HIGHER total "
            "profile-integrated electron thermal energy?"
        ),
    },
    "T4_kappa_unseen": {
        "axis": "U_pde",
        "name": "Experimental vertical elongation (kappa)",
        "question": (
            "Which tokamak discharge state (State X or State Y) has the HIGHER experimental vertical "
            "elongation (kappa = (Z_max - Z_min) / (2 a)) determined by free-boundary coil shaping?"
        ),
    },
    "T5_delta_unseen": {
        "axis": "U_pde",
        "name": "Experimental lower triangularity (delta_bot)",
        "question": (
            "Which tokamak discharge state (State X or State Y) has the HIGHER experimental lower "
            "triangularity (delta_bot = (R_geo - R(Z_min)) / a)?"
        ),
    },
}


def assert_locked_blind_allowed(
    split_names: list[str] | tuple[str, ...],
    confirm_locked_blind: bool,
) -> None:
    """Fail loudly with PermissionError if any requested split is a locked blind split without explicit confirmation."""
    locked = [str(sp) for sp in split_names if "blind" in str(sp).lower()]
    if locked and not confirm_locked_blind:
        raise PermissionError(
            f"Refusing to access locked blind split(s) {locked} without explicit --confirm-locked-blind confirmation."
        )


def assert_states_physical_sanity(
    states: list[dict[str, Any]] | list[Stage4StateRecord],
    split_label: str,
) -> dict[str, float]:
    """Fail loudly if a state split violates physical anchor sanity bounds on `(r0_phys, a_phys, q95_phys)`.

    Enforces non-empty finite values, `a_phys < r0_phys` on every state, `std(a_phys) > 0.01`,
    `std(q95_phys) > 0.5`, and `1.2 <= median(q95_phys) <= 16.0`.
    """
    if not states:
        raise AssertionError(f"Physical sanity check failed on {split_label}: empty state list")
    r0_list: list[float] = []
    a_list: list[float] = []
    q95_list: list[float] = []
    for st in states:
        ip = st.input_physics if isinstance(st, Stage4StateRecord) else st["input_physics"]
        r0_list.append(float(ip["r0_phys"]))
        a_list.append(float(ip["a_phys"]))
        q95_list.append(float(ip["q95_phys"]))
    r0_arr = np.asarray(r0_list, dtype=np.float64)
    a_arr = np.asarray(a_list, dtype=np.float64)
    q95_arr = np.asarray(q95_list, dtype=np.float64)
    if not (np.isfinite(r0_arr).all() and np.isfinite(a_arr).all() and np.isfinite(q95_arr).all()):
        raise AssertionError(f"Physical sanity check failed on {split_label}: non-finite r0_phys/a_phys/q95_phys")
    bad_torus = int(np.sum(a_arr >= r0_arr))
    if bad_torus > 0:
        raise AssertionError(
            f"Physical sanity check failed on {split_label}: {bad_torus}/{len(states)} states violate a_phys < r0_phys "
            f"(min(r0-a)={float(np.min(r0_arr - a_arr)):.4f})"
        )
    a_std = float(np.std(a_arr))
    q95_std = float(np.std(q95_arr))
    q95_med = float(np.median(q95_arr))
    if not (a_std > 0.01):
        raise AssertionError(
            f"Physical sanity check failed on {split_label}: degenerate std(a_phys)={a_std:.6f} <= 0.01"
        )
    if not (q95_std > 0.5):
        raise AssertionError(
            f"Physical sanity check failed on {split_label}: degenerate std(q95_phys)={q95_std:.6f} <= 0.5"
        )
    if not (1.2 <= q95_med <= 16.0):
        raise AssertionError(
            f"Physical sanity check failed on {split_label}: median(q95_phys)={q95_med:.4f} outside [1.2, 16.0]"
        )
    return {
        "n_states": float(len(states)),
        "a_phys_std": round(a_std, 5),
        "a_phys_median": round(float(np.median(a_arr)), 5),
        "q95_phys_std": round(q95_std, 5),
        "q95_phys_median": round(q95_med, 5),
        "min_aspect_ratio_phys": round(float(np.min(r0_arr / np.maximum(a_arr, 1e-6))), 5),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tf_ma_from_state(st: dict[str, Any]) -> float:
    for tok in st["raw_tokens"]:
        if int(tok[0]) == MODALITY_IDS["tf_coil_ma_turns"]:
            return max(abs(float(tok[3])), 0.1)
    ip = st["input_physics"]
    return max(float(ip["bt_phys"]) * float(ip["r0_phys"]) / 0.2, 0.1)


def _state_to_current_snapshot(st: dict[str, Any]) -> RawDiagnosticSnapshot:
    """Reconstruct current-frame `RawDiagnosticSnapshot` (modalities 0..5 only) for Biot-Savart anchors."""
    meas = tuple(
        RawSensorMeasurement(
            modality_id=int(t[0]),
            r_m=float(t[1]),
            z_m=float(t[2]),
            value_si=float(t[3]),
            signed=bool(t[4] > 0.5),
        )
        for t in st["raw_tokens"]
        if int(t[0]) <= 5
    )
    return RawDiagnosticSnapshot(
        machine="UNKNOWN",
        shot_id="x",
        time_s=0.0,
        provenance="v2",
        measurements=meas,
        target_observables={},
    )


def compute_true_observables(st: dict[str, Any]) -> dict[str, float]:
    """Compute ground-truth offline physical observables (uses EFIT r0/a/q95 for OFFLINE labels only!)."""
    t = st["targets"]
    p = st["input_physics"]
    r0 = float(t["r0_m"])
    a = float(t["a_m"])
    q95 = float(t["q95"])
    tf_ma = _tf_ma_from_state(st)
    bt = 0.2 * tf_ma / max(r0, 0.2)
    return {
        "ip_MA": float(p["ip_MA"]),
        "bt_T": float(bt),
        "r0_m": r0,
        "a_m": a,
        "q95": q95,
        "ne_mean": float(p["ne_mean_1e19"]),
        "te_p90": float(p["te_p90_keV"]),
        "pe_mean": float(p["pe_mean"]),
        "pe_profile_factor": float(p.get("pe_profile_factor", p["pe_mean"] / max(p["ne_mean_1e19"] * p["te_p90_keV"], 0.05))),
        "te_peaking": float(p["te_peaking"]),
        "edge_pedestal_ratio": float(p["edge_pedestal_ratio"]),
        "dpe_dt_rel": float(p["dpe_dt_rel"]),
        "dip_dt_rel": float(p["dip_dt_rel"]),
    }


def evaluate_physics_law(task_id: str, obs: dict[str, float], blind_equil: bool = False) -> tuple[float, float, float]:
    """Evaluate exact analytical law `(value, factor1, factor2)` on an observable dict.

    When `blind_equil=True` (Equilibrium-Blind Twin check for R-01), sets `r0=a=q95=1.0` and replaces
    `B_T` with raw `bt_T * r0` (proportional to `TF_MA_turns`), testing whether geometry truly matters.
    """
    r0 = 1.0 if blind_equil else max(float(obs["r0_m"]), 0.15)
    a = 1.0 if blind_equil else max(float(obs["a_m"]), 0.10)
    q95 = 1.0 if blind_equil else max(float(obs["q95"]), 0.5)
    bt = (float(obs["bt_T"]) * max(float(obs["r0_m"]), 0.15)) if blind_equil else max(float(obs["bt_T"]), 0.05)
    ip = max(float(obs["ip_MA"]), 0.05)
    ne = max(float(obs["ne_mean"]), 0.05)
    te = max(float(obs["te_p90"]), 0.05)
    pe = max(float(obs["pe_mean"]), 0.05)

    if task_id == "U1_tau_R":
        f1, f2 = a ** 2, te ** 1.5
        return f1 * f2, f1, f2
    if task_id == "U2_alfven":
        f1, f2 = bt, 1.0 / math.sqrt(ne)
        return f1 * f2, f1, f2
    if task_id == "U3_greenwald":
        f1, f2 = ne, (math.pi * (a ** 2)) / ip
        return f1 * f2, f1, f2
    if task_id == "U4_beta_te":
        f1, f2 = pe, 1.0 / (bt ** 2)
        return f1 * f2, f1, f2
    if task_id == "U5_collisionality":
        f1 = q95 * (r0 ** 2.5) * (a ** -1.5)
        f2 = ne / (te ** 2)
        return f1 * f2, f1, f2
    if task_id == "U6_lundquist":
        f1 = a * bt
        f2 = (te ** 1.5) / math.sqrt(ne)
        return f1 * f2, f1, f2
    if task_id == "P1_profile_Wth":
        # True profile-integrated electron thermal energy W_e ~ <n_e(s) * T_e(s)> * R_0 * a^2
        f1 = pe
        f2 = r0 * (a ** 2)
        return f1 * f2, f1, f2
    raise ValueError(f"Not an analytical/profile law task: {task_id!r}")


def evaluate_7scalar_formula(task_id: str, obs: dict[str, float]) -> float | None:
    """Evaluate honest 7-scalar Python script (`B5_7scalar`) using ONLY `{ip, bt, r0, a, q95, ne_mean, te_p90}`."""
    r0 = max(float(obs["r0_m"]), 0.15)
    a = max(float(obs["a_m"]), 0.10)
    q95 = max(float(obs["q95"]), 0.5)
    bt = max(float(obs["bt_T"]), 0.05)
    ip = max(float(obs["ip_MA"]), 0.05)
    ne = max(float(obs["ne_mean"]), 0.05)
    te = max(float(obs["te_p90"]), 0.05)
    if task_id == "U1_tau_R":
        return (a ** 2) * (te ** 1.5)
    if task_id == "U2_alfven":
        return bt / math.sqrt(ne)
    if task_id == "U3_greenwald":
        return ne / (ip / (math.pi * (a ** 2)))
    if task_id == "U4_beta_te":
        # 7-scalar script lacks pointwise <n_e*T_e>, so it must approximate with ne_mean * te_p90!
        return (ne * te) / (bt ** 2)
    if task_id == "U5_collisionality":
        return q95 * (r0 ** 2.5) * (a ** -1.5) * ne / (te ** 2)
    if task_id == "U6_lundquist":
        return a * bt * (te ** 1.5) / math.sqrt(ne)
    if task_id == "P1_profile_Wth":
        # 7-scalar approximation (blind to profile shape factor!)
        return ne * te * r0 * (a ** 2)
    return None


def _proxy_value_for_task(task_id: str, st: dict[str, Any]) -> float:
    """Naive 1-variable textbook proxy (`B3`) strictly from zero-EFIT inputs."""
    p = st["input_physics"]
    if task_id == "U1_tau_R":
        return float(p["te_p90_keV"])
    if task_id == "U2_alfven":
        return float(p["bt_phys"])
    if task_id == "U3_greenwald":
        return float(p["ne_mean_1e19"])
    if task_id == "U4_beta_te":
        return float(p["pe_mean"])
    if task_id == "U5_collisionality":
        return float(p["ne_mean_1e19"]) / max(float(p["te_p90_keV"]) ** 2, 0.01)
    if task_id == "U6_lundquist":
        return float(p["te_p90_keV"])
    if task_id == "T1_beta_n":
        return float(p["beta_e_proxy"])
    if task_id == "T2_li":
        return float(p["te_peaking"])
    if task_id == "T3_dbeta_dt":
        return float(p["dpe_dt_rel"])
    if task_id == "P1_profile_Wth":
        return float(p["ne_mean_1e19"]) * float(p["te_p90_keV"]) * float(p["r0_phys"]) * (float(p["a_phys"]) ** 2)
    if task_id == "T4_kappa_unseen":
        return float(p["pf_quadrupole_norm"])
    if task_id == "T5_delta_unseen":
        return float(p["pf_hexapole_norm"])
    raise ValueError(f"Unknown task_id: {task_id!r}")


def _target_value_for_task(task_id: str, st: dict[str, Any]) -> float | None:
    if task_id in AXIS_UEQ_TASKS or task_id in AXIS_PROFILE_TASKS:
        obs = compute_true_observables(st)
        val, _, _ = evaluate_physics_law(task_id, obs, blind_equil=False)
        return float(val)
    t = st["targets"]
    if task_id == "T1_beta_n":
        v = t.get("beta_n")
        return float(v) if v is not None and math.isfinite(float(v)) else None
    if task_id == "T2_li":
        v = t.get("li")
        return float(v) if v is not None and math.isfinite(float(v)) else None
    if task_id == "T3_dbeta_dt":
        if float(st["input_physics"].get("has_causal_past", 0.0)) < 0.5:
            return None
        v = t.get("future_dbeta_n_rate")
        return float(v) if v is not None and math.isfinite(float(v)) else None
    if task_id == "T4_kappa_unseen":
        v = t.get("kappa")
        return float(v) if v is not None and math.isfinite(float(v)) else None
    if task_id == "T5_delta_unseen":
        v = t.get("delta")
        return float(v) if v is not None and math.isfinite(float(v)) else None
    raise ValueError(f"Unknown task_id: {task_id!r}")


def render_v2_pair_plot(sx: dict[str, Any], sy: dict[str, Any], out_path: Path) -> None:
    """Render honest, chord-aware 3-panel raw-diagnostic comparison plot for B1a (fixes R1 vertical-chord collapse)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6), dpi=100)

    def _extract_prof(st: dict[str, Any], mod: int) -> tuple[np.ndarray, np.ndarray, str]:
        r0 = max(float(st["input_physics"]["r0_phys"]), 0.2)
        a = max(float(st["input_physics"]["a_phys"]), 0.15)
        raw = [t for t in st["raw_tokens"] if int(t[0]) == mod]
        if not raw:
            return np.array([0.0]), np.array([0.0]), "(R-R0)/a"
        r_span = max(t[1] for t in raw) - min(t[1] for t in raw)
        z_span = max(t[2] for t in raw) - min(t[2] for t in raw)
        if r_span >= z_span and r_span > 0.15:
            pts = [((t[1] - r0) / a, t[3]) for t in raw]
            lbl = "(R-R0)/a"
        else:
            pts = [(t[2] / a, t[3]) for t in raw]
            lbl = "Z/a"
        pts.sort(key=lambda p: p[0])
        return np.asarray([p[0] for p in pts]), np.asarray([p[1] for p in pts]), lbl

    rx_te, vx_te, ax_x = _extract_prof(sx, MODALITY_IDS["thomson_te"])
    ry_te, vy_te, ax_y = _extract_prof(sy, MODALITY_IDS["thomson_te"])
    x_lbl = ax_x if ax_x == ax_y else "chord s/a"
    axes[0].plot(rx_te, vx_te, "o-", color="#1f77b4", label=f"X ({ax_x})", markersize=3)
    axes[0].plot(ry_te, vy_te, "s--", color="#d62728", label=f"Y ({ax_y})", markersize=3)
    axes[0].set_title(f"T_e vs {x_lbl} [keV]", fontsize=9)
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)

    rx_ne, vx_ne, _ = _extract_prof(sx, MODALITY_IDS["thomson_ne"])
    ry_ne, vy_ne, _ = _extract_prof(sy, MODALITY_IDS["thomson_ne"])
    axes[1].plot(rx_ne, vx_ne, "o-", color="#1f77b4", label="X", markersize=3)
    axes[1].plot(ry_ne, vy_ne, "s--", color="#d62728", label="Y", markersize=3)
    axes[1].set_title(f"n_e vs {x_lbl} [1e19 m^-3]", fontsize=9)
    axes[1].grid(alpha=0.3)

    # Panel 3: Zero-EFIT global & causal diagnostics (log-ratio Y/X bars + printed axis legend so B1a sees full inputs!)
    px, py = sx["input_physics"], sy["input_physics"]
    bar_specs = [
        ("Ip", px["ip_MA"], py["ip_MA"]),
        ("BT", px["bt_phys"], py["bt_phys"]),
        ("R0", px["r0_phys"], py["r0_phys"]),
        ("a", px["a_phys"], py["a_phys"]),
        ("q95", px["q95_phys"], py["q95_phys"]),
        ("pe", px["pe_mean"], py["pe_mean"]),
        ("f_pr", px.get("pe_profile_factor", 0.5), py.get("pe_profile_factor", 0.5)),
    ]
    ratios = [float(np.clip(math.log(max(vy, 1e-4) / max(vx, 1e-4)), -2.0, 2.0)) for _, vx, vy in bar_specs]
    xpos = np.arange(len(bar_specs))
    colors = ["#d62728" if r >= 0 else "#1f77b4" for r in ratios]
    axes[2].bar(xpos, ratios, color=colors, width=0.6)
    axes[2].axhline(0.0, color="black", linewidth=0.8)
    axes[2].set_xticks(xpos)
    axes[2].set_xticklabels([b[0] for b in bar_specs], fontsize=7)
    axes[2].set_ylabel("ln(Y / X)", fontsize=8)
    axes[2].set_title(
        f"dpe/dt X:{px['dpe_dt_rel']:+.1f} Y:{py['dpe_dt_rel']:+.1f} | dIp X:{px['dip_dt_rel']:+.1f} Y:{py['dip_dt_rel']:+.1f}",
        fontsize=7.5,
    )
    axes[2].grid(alpha=0.3, axis="y")

    fig.suptitle(
        f"X: Ip={px['ip_MA']:.2f}MA BT={px['bt_phys']:.2f}T R0={px['r0_phys']:.2f}m a={px['a_phys']:.2f}m q95={px['q95_phys']:.1f} <pe>={px['pe_mean']:.1f}  |  "
        f"Y: Ip={py['ip_MA']:.2f}MA BT={py['bt_phys']:.2f}T R0={py['r0_phys']:.2f}m a={py['a_phys']:.2f}m q95={py['q95_phys']:.1f} <pe>={py['pe_mean']:.1f}",
        fontsize=7.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def partition_shots_into_disjoint_blocks(
    states: list[dict[str, Any]],
    n_blocks: int,
    rng: np.random.Generator,
) -> list[list[dict[str, Any]]]:
    """Partition unique shots into `n_blocks` balanced disjoint clusters so pairs never percolate across clusters (R2)."""
    by_shot: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for st in states:
        by_shot[str(st["shot_id"])].append(st)
    shots = sorted(by_shot.keys())
    rng.shuffle(shots)
    n_b = min(int(n_blocks), max(1, len(shots) // 2))
    blocks: list[list[dict[str, Any]]] = [[] for _ in range(n_b)]
    for idx, sh in enumerate(shots):
        blocks[idx % n_b].extend(by_shot[sh])
    return blocks


def partition_shots_into_geometry_diverse_blocks(
    states: list[dict[str, Any]],
    n_blocks: int,
    rng: np.random.Generator,
) -> list[list[dict[str, Any]]]:
    """Partition unique shots into `n_blocks` 100% shot-disjoint blocks stratified across minor radius `a_m`.

    Stratification within quantile strata (randomized inside each stratum) guarantees every disjoint
    shot block spans equilibrium geometry contrast while preserving zero shot overlap across blocks.
    """
    by_shot: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for st in states:
        by_shot[str(st["shot_id"])].append(st)
    shots = sorted(by_shot.keys())
    n_b = min(int(n_blocks), max(1, len(shots) // 2))
    shot_ranked = sorted(
        (float(np.mean([float(s["targets"]["a_m"]) for s in by_shot[sh]])), sh)
        for sh in shots
    )
    blocks: list[list[dict[str, Any]]] = [[] for _ in range(n_b)]
    for start in range(0, len(shot_ranked), n_b):
        chunk = [sh for _, sh in shot_ranked[start : start + n_b]]
        rng.shuffle(chunk)
        for idx, sh in enumerate(chunk):
            blocks[idx].extend(by_shot[sh])
    return blocks


def _make_pair_records(
    sx: dict[str, Any],
    sy: dict[str, Any],
    pair_id: str,
    split_name: str,
    task_id: str,
    is_opp: bool,
    cluster_id: str,
    render_img_dir: Path | None,
    is_geom_opposing: bool = False,
) -> list[dict[str, Any]]:
    meta = V2_TASK_META[task_id]
    q_recall = meta.get("question_recall", meta["question"])
    recs: list[dict[str, Any]] = []
    for branch, (a_st, b_st) in (("A", (sx, sy)), ("B", (sy, sx))):
        va = float(_target_value_for_task(task_id, a_st))  # type: ignore[arg-type]
        vb = float(_target_value_for_task(task_id, b_st))  # type: ignore[arg-type]
        ans = "X" if va > vb else "Y"
        member_id = f"{pair_id}_{branch}"
        img_rel: str | None = None
        if render_img_dir is not None:
            img_file = render_img_dir / f"{member_id}.png"
            render_v2_pair_plot(a_st, b_st, img_file)
            img_rel = f"images/{member_id}.png"
        sa_obj = Stage4StateRecord(**a_st)
        sb_obj = Stage4StateRecord(**b_st)
        recs.append(
            {
                "member_id": member_id,
                "pair_id": pair_id,
                "cluster_id": cluster_id,
                "branch": branch,
                "split": split_name,
                "axis": meta["axis"],
                "task_id": task_id,
                "is_proxy_opposing": bool(is_opp),
                "is_geom_opposing": bool(is_geom_opposing),
                "question": meta["question"],
                "question_recall": q_recall,
                "answer": ans,
                "target_x": round(va, 6),
                "target_y": round(vb, 6),
                "proxy_x": round(_proxy_value_for_task(task_id, a_st), 6),
                "proxy_y": round(_proxy_value_for_task(task_id, b_st), 6),
                "state_x": a_st,
                "state_y": b_st,
                "text_7scalar": format_7scalar_text_summary(sa_obj, sb_obj),
                "text_full_raw": format_full_raw_diagnostic_text(sa_obj, sb_obj),
                "image_rel": img_rel,
            }
        )
    return recs


def _pick_pair_in_block(
    block_a: list[dict[str, Any]],
    block_b: list[dict[str, Any]] | None,
    task_id: str,
    rng: np.random.Generator,
    prefer_opposing_factors: bool,
    want_proxy_opposing: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Any], bool] | None:
    """Select one valid cross-shot pair strictly inside `(block_a, block_b or block_a)`."""
    same_block = block_b is None
    va_list = [(s, _target_value_for_task(task_id, s)) for s in block_a]
    va_list = [(s, v) for s, v in va_list if v is not None]
    vb_list = va_list if same_block else [(s, _target_value_for_task(task_id, s)) for s in block_b]  # type: ignore[arg-type]
    vb_list = [(s, v) for s, v in vb_list if v is not None]
    if len(va_list) < (2 if same_block else 1) or len(vb_list) < 1:
        return None

    proxy_opp_geom: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    proxy_opp_cands: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    proxy_aln_opp_f: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    reg_cands: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    is_log_law = task_id in AXIS_UEQ_TASKS or task_id in AXIS_PROFILE_TASKS

    for i, (si, vi) in enumerate(va_list):
        j_start = (i + 1) if same_block else 0
        for j in range(j_start, len(vb_list)):
            sj, vj = vb_list[j]
            if si["shot_id"] == sj["shot_id"]:
                continue
            if is_log_law:
                dt = math.log(max(vj, 1e-9) / max(vi, 1e-9))
                if abs(dt) < 0.25:
                    continue
                if task_id in AXIS_UEQ_TASKS:
                    oi, oj = compute_true_observables(si), compute_true_observables(sj)
                    _, f1i, f2i = evaluate_physics_law(task_id, oi)
                    _, f1j, f2j = evaluate_physics_law(task_id, oj)
                    d1 = math.log(max(f1j, 1e-9) / max(f1i, 1e-9))
                    d2 = math.log(max(f2j, 1e-9) / max(f2i, 1e-9))
                    dp = _proxy_value_for_task(task_id, sj) - _proxy_value_for_task(task_id, si)
                    bi, _, _ = evaluate_physics_law(task_id, oi, blind_equil=True)
                    bj, _, _ = evaluate_physics_law(task_id, oj, blind_equil=True)
                    db = math.log(max(bj, 1e-9) / max(bi, 1e-9))
                    is_p_opp = bool(dt * dp < 0.0)
                    is_g_opp = bool(dt * db < 0.0)
                    is_f_opp = bool(d1 * d2 < 0 and abs(d1) >= 0.12 and abs(d2) >= 0.12)
                    if is_p_opp and is_g_opp:
                        proxy_opp_geom.append((si, sj, True))
                    elif is_p_opp or is_g_opp:
                        proxy_opp_cands.append((si, sj, True))
                    elif is_f_opp:
                        proxy_aln_opp_f.append((si, sj, False))
                    else:
                        reg_cands.append((si, sj, False))
                    continue
                else:
                    w7i = float(evaluate_7scalar_formula(task_id, compute_true_observables(si)))  # type: ignore[arg-type]
                    w7j = float(evaluate_7scalar_formula(task_id, compute_true_observables(sj)))  # type: ignore[arg-type]
                    d7 = math.log(max(w7j, 1e-9) / max(w7i, 1e-9))
                    is_opp = bool(dt * d7 < 0)
            else:
                dt = float(vj - vi)
                min_gap = 1.2 if task_id == "T3_dbeta_dt" else (0.30 if task_id == "T1_beta_n" else 0.12)
                if abs(dt) < min_gap:
                    continue
                if task_id == "T3_dbeta_dt":
                    if not ((vi > 0.5 and vj < -0.5) or (vj > 0.5 and vi < -0.5)):
                        continue
                dp = _proxy_value_for_task(task_id, sj) - _proxy_value_for_task(task_id, si)
                is_opp = bool(dt * dp < 0.0)

            if is_opp:
                proxy_opp_cands.append((si, sj, True))
            else:
                reg_cands.append((si, sj, False))

    if want_proxy_opposing is True:
        for pool in (proxy_opp_geom, proxy_opp_cands, proxy_aln_opp_f, reg_cands):
            if pool:
                return pool[int(rng.integers(0, len(pool)))]
        return None
    if want_proxy_opposing is False:
        for pool in (proxy_aln_opp_f, reg_cands, proxy_opp_cands, proxy_opp_geom):
            if pool:
                return pool[int(rng.integers(0, len(pool)))]
        return None
    if prefer_opposing_factors:
        for pool in (proxy_opp_geom, proxy_opp_cands, proxy_aln_opp_f, reg_cands):
            if pool:
                return pool[int(rng.integers(0, len(pool)))]
        return None
    all_c = proxy_opp_geom + proxy_opp_cands + proxy_aln_opp_f + reg_cands
    if not all_c:
        return None
    return all_c[int(rng.integers(0, len(all_c)))]


def _build_profile_morph_disjoint_pairs(
    states: list[dict[str, Any]],
    split_name: str,
    n_opposing: int,
    n_aligned: int,
    rng: np.random.Generator,
    render_img_dir: Path | None,
    prefer_geom_opposing: bool = False,
) -> list[dict[str, Any]]:
    """Build shot-disjoint (`max_reuse=1`) 50/50 opposing/aligned `P1_profile_Wth` pairs (caps B5_7scalar at 50%)."""
    valid = []
    for s in states:
        obs = compute_true_observables(s)
        wt, _, _ = evaluate_physics_law("P1_profile_Wth", obs)
        wb, _, _ = evaluate_physics_law("P1_profile_Wth", obs, blind_equil=True)
        w7 = float(evaluate_7scalar_formula("P1_profile_Wth", obs))  # type: ignore[arg-type]
        valid.append((s, wt, wb, w7))

    opp_pool: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    aln_pool: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    for i in range(len(valid)):
        si, wti, wbi, w7i = valid[i]
        for j in range(i + 1, len(valid)):
            sj, wtj, wbj, w7j = valid[j]
            if si["shot_id"] == sj["shot_id"]:
                continue
            dt = math.log(max(wtj, 1e-9) / max(wti, 1e-9))
            db = math.log(max(wbj, 1e-9) / max(wbi, 1e-9))
            d7 = math.log(max(w7j, 1e-9) / max(w7i, 1e-9))
            if abs(dt) < 0.22:
                continue
            is_g_opp = bool(dt * db < 0.0 and abs(db) >= 0.02)
            if dt * d7 < 0.0 and abs(d7) >= 0.06:
                opp_pool.append((si, sj, is_g_opp))
            elif dt * d7 > 0.0 and abs(d7) >= 0.15:
                aln_pool.append((si, sj, is_g_opp))

    rng.shuffle(opp_pool)
    rng.shuffle(aln_pool)
    if prefer_geom_opposing:
        opp_pool.sort(key=lambda item: not item[2])
        aln_pool.sort(key=lambda item: not item[2])
    used_shots: set[str] = set()
    chosen: list[tuple[dict[str, Any], dict[str, Any], bool, bool]] = []

    for pool, limit, is_opp in ((opp_pool, n_opposing, True), (aln_pool, n_aligned, False)):
        got = 0
        for si, sj, is_g_opp in pool:
            if got >= limit:
                break
            if si["shot_id"] in used_shots or sj["shot_id"] in used_shots:
                continue
            used_shots.add(si["shot_id"])
            used_shots.add(sj["shot_id"])
            chosen.append((si, sj, is_opp, is_g_opp))
            got += 1

    recs: list[dict[str, Any]] = []
    for pidx, (si, sj, is_opp, is_g_opp) in enumerate(chosen):
        pid = f"{split_name}_P1_profile_Wth_p{pidx:04d}"
        recs.extend(
            _make_pair_records(
                si, sj, pid, split_name, "P1_profile_Wth", is_opp,
                cluster_id=f"{split_name}_prof_c{pidx:02d}", render_img_dir=render_img_dir,
                is_geom_opposing=is_g_opp,
            )
        )
    return recs


def count_shot_clusters(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify exact connected-component cluster count & max cluster size on a list of pair records."""
    parent: dict[str, str] = {}
    pair_shots: dict[str, tuple[str, str]] = {}
    for r in records:
        pid = str(r["pair_id"])
        if pid not in pair_shots:
            pair_shots[pid] = (str(r["state_x"]["shot_id"]), str(r["state_y"]["shot_id"]))

    def _find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for s1, s2 in pair_shots.values():
        r1, r2 = _find(s1), _find(s2)
        if r1 != r2:
            parent[r1] = r2
    comp_sizes: dict[str, int] = defaultdict(int)
    for s1, _ in pair_shots.values():
        comp_sizes[_find(s1)] += 1
    sizes = sorted(comp_sizes.values(), reverse=True)
    return {
        "n_pairs": len(pair_shots),
        "n_unique_shots": len({s for p in pair_shots.values() for s in p}),
        "n_shot_clusters": len(sizes),
        "max_cluster_pairs": sizes[0] if sizes else 0,
        "cluster_sizes_top5": sizes[:5],
    }


def build_stage4_v2_dataset(
    out_dir: Path,
    seed: int = 20261128,
    render_eval_images: bool = True,
) -> dict[str, Any]:
    """Build and SHA-256-lock the Stage-4 v2 multi-axis benchmark with disjoint shot-block clustering."""
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed_d3d, allowed_mast = load_dev_allowlists()
    eval_d3d, eval_mast = load_eval_defg_real_dev_shots(DEFAULT_DATASET_DIR, strict=True)
    d3d_pool = sorted(allowed_d3d - eval_d3d)
    mast_pool = sorted(allowed_mast - eval_mast)
    reg_check = verify_shots_against_sealed_registries(d3d_shots=set(d3d_pool), mast_shots=set(mast_pool))

    rng = np.random.default_rng(seed)
    d3d_perm = list(d3d_pool)
    rng.shuffle(d3d_perm)
    n_d3d = len(d3d_perm)
    n_train = int(round(0.64 * n_d3d))
    n_val = int(round(0.17 * n_d3d))
    d3d_train_files = sorted(d3d_perm[:n_train])
    d3d_val_files = sorted(d3d_perm[n_train : n_train + n_val])
    d3d_blind_files = sorted(d3d_perm[n_train + n_val :])
    if not set(d3d_train_files).isdisjoint(d3d_val_files):
        raise AssertionError("DIII-D train/val shot overlap!")
    if not set(d3d_train_files).isdisjoint(d3d_blind_files):
        raise AssertionError("DIII-D train/blind shot overlap!")
    if not set(d3d_val_files).isdisjoint(d3d_blind_files):
        raise AssertionError("DIII-D val/blind shot overlap!")

    train_st = [asdict(s) for s in extract_stage4_d3d_states(d3d_train_files, frames_per_shot=4)]
    val_st = [asdict(s) for s in extract_stage4_d3d_states(d3d_val_files, frames_per_shot=3)]
    blind_st = [asdict(s) for s in extract_stage4_d3d_states(d3d_blind_files, frames_per_shot=3)]
    mast_st = [asdict(s) for s in extract_stage4_mast_states(frames_per_shot=3)]

    verified_sha256: dict[str, str] = {}
    for bname, sbank in (
        ("states_d3d_train.jsonl", train_st),
        ("states_d3d_val.jsonl", val_st),
        ("states_d3d_blind.jsonl", blind_st),
        ("states_mast_zeroshot.jsonl", mast_st),
    ):
        p = out_dir / bname
        p.write_text("\n".join(json.dumps(s, sort_keys=True) for s in sbank) + "\n", encoding="utf-8")
        verified_sha256[bname] = _sha256_file(p)

    # Disjoint shot-block partitioning (R2 fix: ZERO giant component percolation!).
    val_blocks = partition_shots_into_disjoint_blocks(val_st, n_blocks=20, rng=rng)
    blind_blocks = partition_shots_into_disjoint_blocks(blind_st, n_blocks=20, rng=rng)
    mast_blocks = partition_shots_into_disjoint_blocks(mast_st, n_blocks=15, rng=rng)

    img_dir = (out_dir / "images") if render_eval_images else None

    def _build_blocked_eval_split(
        split_name: str,
        blocks: list[list[dict[str, Any]]],
        raw_states: list[dict[str, Any]],
        real_tasks: tuple[str, ...],
        n_prof_each: int,
    ) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        n_b = len(blocks)
        p_cnt: dict[str, int] = defaultdict(int)
        # 1. Axis U_eq: 60 pairs across blocks (3 laws/block on 20 D3D blocks -> 10/law; 4 laws/block on 15 MAST -> 10/law)
        laws_per_blk = 60 // n_b
        for b_idx, blk in enumerate(blocks):
            cid = f"{split_name}_blk{b_idx:02d}"
            # Rotate across the 6 unseen laws evenly
            start_k = (b_idx * laws_per_blk) % len(AXIS_UEQ_TASKS)
            blk_laws = [AXIS_UEQ_TASKS[(start_k + k) % len(AXIS_UEQ_TASKS)] for k in range(laws_per_blk)]
            for tid in blk_laws:
                # Strict 50/50 balanced proxy/geometry-opposing vs aligned per law (caps BOTH B3 & inverter at ~50%!)
                want_opp = (p_cnt[tid] % 2 == 0)
                picked = _pick_pair_in_block(blk, None, tid, rng, prefer_opposing_factors=True, want_proxy_opposing=want_opp)
                if picked is not None:
                    si, sj, is_opp = picked
                    pid = f"{split_name}_{tid}_p{p_cnt[tid]:04d}"
                    p_cnt[tid] += 1
                    recs.extend(_make_pair_records(si, sj, pid, split_name, tid, is_opp, cid, img_dir))
            # 2. Axis RealExp: 1 natural unfiltered pair per task per block (ZERO 55% inverter trap!)
            for tid in real_tasks:
                picked = _pick_pair_in_block(blk, None, tid, rng, prefer_opposing_factors=False)
                if picked is not None:
                    si, sj, is_opp = picked
                    pid = f"{split_name}_{tid}_p{p_cnt[tid]:04d}"
                    p_cnt[tid] += 1
                    recs.extend(_make_pair_records(si, sj, pid, split_name, tid, is_opp, cid, img_dir))
            # 3. Axis U_pde: 1 natural pair per block alternating T4/T5 (10 each on D3D, ~8 each on MAST)
            pde_tid = AXIS_UPDE_TASKS[b_idx % 2]
            picked = _pick_pair_in_block(blk, None, pde_tid, rng, prefer_opposing_factors=False)
            if picked is not None:
                si, sj, is_opp = picked
                pid = f"{split_name}_{pde_tid}_p{p_cnt[pde_tid]:04d}"
                p_cnt[pde_tid] += 1
                recs.extend(_make_pair_records(si, sj, pid, split_name, pde_tid, is_opp, cid, img_dir))
        # 4. Axis ProfileMorph: shot-disjoint 50/50 opposing/aligned P1_profile_Wth (evaluated on its own axis!)
        recs.extend(_build_profile_morph_disjoint_pairs(raw_states, split_name, n_prof_each, n_prof_each, rng, img_dir))
        return recs

    def _build_cross_machine_split(
        split_name: str,
        d3d_blks: list[list[dict[str, Any]]],
        mast_blks: list[list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        n_b = len(mast_blks)  # 15 independent (D3D_blk, MAST_blk) clusters!
        laws_per_blk = 60 // n_b  # 4 laws per cluster -> 60 pairs (10 per law!)
        p_cnt: dict[str, int] = defaultdict(int)
        for b_idx in range(n_b):
            cid = f"{split_name}_xblk{b_idx:02d}"
            start_k = (b_idx * laws_per_blk) % len(AXIS_UEQ_TASKS)
            blk_laws = [AXIS_UEQ_TASKS[(start_k + k) % len(AXIS_UEQ_TASKS)] for k in range(laws_per_blk)]
            for tid in blk_laws:
                # Strict 50/50 balanced proxy/geometry-opposing vs aligned on cross-machine U_eq!
                want_opp = (p_cnt[tid] % 2 == 0)
                picked = _pick_pair_in_block(d3d_blks[b_idx], mast_blks[b_idx], tid, rng, prefer_opposing_factors=True, want_proxy_opposing=want_opp)
                if picked is not None:
                    si, sj, is_opp = picked
                    pid = f"{split_name}_{tid}_p{p_cnt[tid]:04d}"
                    p_cnt[tid] += 1
                    recs.extend(_make_pair_records(si, sj, pid, split_name, tid, is_opp, cid, img_dir))
        return recs

    # Build DIII-D-only training pairs (STRICTLY RealExp T1/T2/T3, natural unfiltered, ZERO unseen laws or MAST!)
    train_blocks = partition_shots_into_disjoint_blocks(train_st, n_blocks=60, rng=rng)
    train_recs: list[dict[str, Any]] = []
    t_cnt: dict[str, int] = defaultdict(int)
    for rep in range(4):
        for b_idx, blk in enumerate(train_blocks):
            for tid in AXIS_REALEXP_TASKS:
                picked = _pick_pair_in_block(blk, None, tid, rng, prefer_opposing_factors=False)
                if picked is not None:
                    si, sj, is_opp = picked
                    pid = f"train_{tid}_p{t_cnt[tid]:04d}"
                    t_cnt[tid] += 1
                    train_recs.extend(_make_pair_records(si, sj, pid, "train", tid, is_opp, f"tr_b{b_idx:02d}", None))

    splits_map: dict[str, list[dict[str, Any]]] = {
        "stage4_v2_train.jsonl": train_recs,
        "stage4_v2_d3d_val.jsonl": _build_blocked_eval_split("d3d_val", val_blocks, val_st, AXIS_REALEXP_TASKS, n_prof_each=10),
        "stage4_v2_d3d_blind.jsonl": _build_blocked_eval_split("d3d_blind", blind_blocks, blind_st, AXIS_REALEXP_TASKS, n_prof_each=10),
        "stage4_v2_mast_zeroshot.jsonl": _build_blocked_eval_split("mast_zeroshot", mast_blocks, mast_st, ("T1_beta_n", "T3_dbeta_dt"), n_prof_each=8),
        "stage4_v2_cross_val.jsonl": _build_cross_machine_split("cross_val", val_blocks, mast_blocks),
        "stage4_v2_cross_blind.jsonl": _build_cross_machine_split("cross_blind", blind_blocks, mast_blocks),
    }

    split_summaries: dict[str, Any] = {}
    for fname, recs in splits_map.items():
        p = out_dir / fname
        p.write_text("\n".join(json.dumps(r, sort_keys=True) for r in recs) + "\n", encoding="utf-8")
        verified_sha256[fname] = _sha256_file(p)
        by_axis: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_axis[r["axis"]].append(r)
        axis_clusters = {ax: count_shot_clusters(rs) for ax, rs in sorted(by_axis.items())}
        split_summaries[fname] = {
            "n_items": len(recs),
            "n_pairs": len(recs) // 2,
            "per_axis": axis_clusters,
        }
        # Hard structural assertion on eval splits: no giant-component collapse on U_eq or RealExp!
        if fname != "stage4_v2_train.jsonl":
            for ax in ("U_eq", "RealExp"):
                if ax in axis_clusters:
                    c_info = axis_clusters[ax]
                    if c_info["n_shot_clusters"] < 14:
                        raise AssertionError(f"Cluster collapse detected in {fname}/{ax}: {c_info}")

    manifest = {
        "schema_version": "hcpa_stage4_v2_multiaxis_v1",
        "seed": seed,
        "registry_verification": reg_check,
        "sealed_mast_touched": False,
        "mast_shots_in_training": 0,
        "train_tasks": list(AXIS_REALEXP_TASKS),
        "unseen_eq_tasks": list(AXIS_UEQ_TASKS),
        "profile_morph_tasks": list(AXIS_PROFILE_TASKS),
        "unseen_pde_tasks": list(AXIS_UPDE_TASKS),
        "actual_state_shot_counts": {
            "d3d_train_shots": len({s["shot_id"] for s in train_st}),
            "d3d_val_shots": len({s["shot_id"] for s in val_st}),
            "d3d_blind_shots": len({s["shot_id"] for s in blind_st}),
            "mast_zeroshot_shots": len({s["shot_id"] for s in mast_st}),
        },
        "state_counts": {
            "d3d_train": len(train_st),
            "d3d_val": len(val_st),
            "d3d_blind": len(blind_st),
            "mast_zeroshot": len(mast_st),
        },
        "splits": split_summaries,
        "verified_sha256": verified_sha256,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _best_ueq_gopp_margin(
    block_a: list[dict[str, Any]],
    block_b: list[dict[str, Any]] | None,
    task_id: str,
) -> float:
    """Return the largest `|ln(val_j/val_i)|` among geometry-decisive (`dt * db < 0`, `|db| >= 0.02`) cross-shot pairs."""
    same_block = block_b is None
    la = [(s, compute_true_observables(s)) for s in block_a]
    lb = la if same_block else [(s, compute_true_observables(s)) for s in block_b]  # type: ignore[arg-type]
    best = 0.0
    for i, (si, oi) in enumerate(la):
        vi, _, _ = evaluate_physics_law(task_id, oi, blind_equil=False)
        bi, _, _ = evaluate_physics_law(task_id, oi, blind_equil=True)
        j_start = (i + 1) if same_block else 0
        for j in range(j_start, len(lb)):
            sj, oj = lb[j]
            if si["shot_id"] == sj["shot_id"]:
                continue
            vj, _, _ = evaluate_physics_law(task_id, oj, blind_equil=False)
            bj, _, _ = evaluate_physics_law(task_id, oj, blind_equil=True)
            dt = math.log(max(vj, 1e-9) / max(vi, 1e-9))
            db = math.log(max(bj, 1e-9) / max(bi, 1e-9))
            if dt * db < 0.0 and abs(db) >= 0.02 and abs(dt) > best:
                best = abs(dt)
    return best


def _pick_ueq_v3_pair_in_block(
    block_a: list[dict[str, Any]],
    block_b: list[dict[str, Any]] | None,
    task_id: str,
    rng: np.random.Generator,
    want_geom_opposing: bool,
    want_proxy_opposing: bool,
) -> tuple[dict[str, Any], dict[str, Any], bool, bool] | None:
    """Select one cross-shot `U_eq` pair strictly respecting `want_geom_opposing` (NEVER OR'd with `is_p_opp`).

    Returns `(sx, sy, is_proxy_opposing, is_geom_opposing)` or `None`.
    """
    same_block = block_b is None
    la = [(s, compute_true_observables(s)) for s in block_a]
    lb = la if same_block else [(s, compute_true_observables(s)) for s in block_b]  # type: ignore[arg-type]
    if len(la) < (2 if same_block else 1) or len(lb) < 1:
        return None

    tiers = (0.25, 0.15, 0.08, 0.05) if want_geom_opposing else (0.25, 0.15, 0.08)
    for min_dt in tiers:
        matched_proxy: list[tuple[dict[str, Any], dict[str, Any], bool, bool]] = []
        fallback_proxy: list[tuple[dict[str, Any], dict[str, Any], bool, bool]] = []
        for i, (si, oi) in enumerate(la):
            vi, f1i, f2i = evaluate_physics_law(task_id, oi, blind_equil=False)
            bi, _, _ = evaluate_physics_law(task_id, oi, blind_equil=True)
            pi = _proxy_value_for_task(task_id, si)
            j_start = (i + 1) if same_block else 0
            for j in range(j_start, len(lb)):
                sj, oj = lb[j]
                if si["shot_id"] == sj["shot_id"]:
                    continue
                vj, f1j, f2j = evaluate_physics_law(task_id, oj, blind_equil=False)
                dt = math.log(max(vj, 1e-9) / max(vi, 1e-9))
                if abs(dt) < min_dt:
                    continue
                bj, _, _ = evaluate_physics_law(task_id, oj, blind_equil=True)
                db = math.log(max(bj, 1e-9) / max(bi, 1e-9))
                if want_geom_opposing:
                    if not (dt * db < 0.0 and abs(db) >= 0.02):
                        continue
                    is_g_opp = True
                else:
                    if not (dt * db > 0.0):
                        continue
                    is_g_opp = False
                dp = _proxy_value_for_task(task_id, sj) - pi
                is_p_opp = bool(dt * dp < 0.0)
                if is_p_opp == want_proxy_opposing:
                    matched_proxy.append((si, sj, is_p_opp, is_g_opp))
                else:
                    fallback_proxy.append((si, sj, is_p_opp, is_g_opp))
        if matched_proxy:
            return matched_proxy[int(rng.integers(0, len(matched_proxy)))]
        if fallback_proxy:
            return fallback_proxy[int(rng.integers(0, len(fallback_proxy)))]
    return None


def _schedule_ueq_v3_block_laws(
    blocks_a: list[list[dict[str, Any]]],
    blocks_b: list[list[dict[str, Any]]] | None,
    target_total_pairs: int = 60,
) -> list[tuple[int, str, float]]:
    """Assign `U_eq` laws evenly across disjoint blocks using Gale-Ryser packing to maximize `is_g_opp` coverage."""
    n_b = len(blocks_a)
    n_laws = len(AXIS_UEQ_TASKS)
    laws_per_blk = max(1, min(n_laws, target_total_pairs // max(n_b, 1)))
    if (n_b * laws_per_blk) % n_laws != 0:
        laws_per_blk = n_laws
    target_per_law = (n_b * laws_per_blk) // n_laws
    b_list = [None] * n_b if blocks_b is None else blocks_b

    margins: dict[tuple[int, str], float] = {
        (b_idx, tid): _best_ueq_gopp_margin(blocks_a[b_idx], b_list[b_idx], tid)
        for b_idx in range(n_b)
        for tid in AXIS_UEQ_TASKS
    }
    if laws_per_blk == n_laws:
        return [(b_idx, tid, margins[(b_idx, tid)]) for b_idx in range(n_b) for tid in AXIS_UEQ_TASKS]

    # Order laws from scarcest g_opp block availability to richest so scarce laws claim their g_opp blocks first.
    gopp_counts = {
        tid: sum(1 for b_idx in range(n_b) if margins[(b_idx, tid)] >= 0.05)
        for tid in AXIS_UEQ_TASKS
    }
    law_order = sorted(AXIS_UEQ_TASKS, key=lambda t: (gopp_counts[t], t))
    rem_cap = [laws_per_blk] * n_b
    scheduled: list[tuple[int, str, float]] = []
    for k, tid in enumerate(law_order):
        laws_left = n_laws - k
        # Gale-Ryser invariant: mandatory blocks (`rem_cap == laws_left`) MUST be picked so `rem_cap <= laws_left - 1`.
        mandatory = [b for b in range(n_b) if rem_cap[b] == laws_left]
        optional = [b for b in range(n_b) if 0 < rem_cap[b] < laws_left]
        optional.sort(key=lambda b: (margins[(b, tid)] >= 0.05, margins[(b, tid)], rem_cap[b]), reverse=True)
        chosen_blks = mandatory + optional[: max(0, target_per_law - len(mandatory))]
        for b in chosen_blks[:target_per_law]:
            rem_cap[b] -= 1
            scheduled.append((b, tid, margins[(b, tid)]))
    scheduled.sort(key=lambda x: (x[0], AXIS_UEQ_TASKS.index(x[1])))
    return scheduled


def compute_equilibrium_blind_twin_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact `Equilibrium-Blind Twin (R0=a=q95=1)` HCPA on `U_eq` & `ProfileMorph` records."""
    eval_recs = [r for r in records if r["axis"] in ("U_eq", "ProfileMorph")]
    if not eval_recs:
        return {
            "ueq_hits": 0,
            "ueq_total": 0,
            "ueq_hcpa": None,
            "ueq_g_opp_pairs": 0,
            "ueq_g_opp_fraction": None,
            "profile_morph_hits": 0,
            "profile_morph_total": 0,
            "profile_morph_hcpa": None,
            "per_ueq_task": {},
        }
    preds: list[str | None] = []
    for r in eval_recs:
        tid = str(r["task_id"])
        ox = compute_true_observables(r["state_x"])
        oy = compute_true_observables(r["state_y"])
        vx, _, _ = evaluate_physics_law(tid, ox, blind_equil=True)
        vy, _, _ = evaluate_physics_law(tid, oy, blind_equil=True)
        preds.append("X" if vx > vy else "Y")
    scored, _ = score_v2_predictions(eval_recs, preds, [False] * len(eval_recs), [0] * len(eval_recs))
    ueq_ax = scored["per_axis"].get("U_eq", {"hits": 0, "total": 0, "hcpa": None})
    pm_ax = scored["per_axis"].get("ProfileMorph", {"hits": 0, "total": 0, "hcpa": None})

    # Independently recount geometry-decisive `U_eq` pairs (`dt * db < 0`) directly from observables.
    seen_ueq_pairs: dict[str, bool] = {}
    for r in eval_recs:
        if r["axis"] != "U_eq":
            continue
        pid = str(r["pair_id"])
        if pid in seen_ueq_pairs:
            continue
        tid = str(r["task_id"])
        ox, oy = compute_true_observables(r["state_x"]), compute_true_observables(r["state_y"])
        vtx, _, _ = evaluate_physics_law(tid, ox, blind_equil=False)
        vty, _, _ = evaluate_physics_law(tid, oy, blind_equil=False)
        vbx, _, _ = evaluate_physics_law(tid, ox, blind_equil=True)
        vby, _, _ = evaluate_physics_law(tid, oy, blind_equil=True)
        dt = math.log(max(vty, 1e-9) / max(vtx, 1e-9))
        db = math.log(max(vby, 1e-9) / max(vbx, 1e-9))
        seen_ueq_pairs[pid] = bool(dt * db < 0.0)
    n_gopp = sum(1 for v in seen_ueq_pairs.values() if v)
    n_ueq = len(seen_ueq_pairs)
    return {
        "ueq_hits": int(ueq_ax["hits"]),
        "ueq_total": int(ueq_ax["total"]),
        "ueq_hcpa": ueq_ax["hcpa"],
        "ueq_g_opp_pairs": n_gopp,
        "ueq_g_opp_fraction": round(n_gopp / max(n_ueq, 1), 4) if n_ueq else None,
        "profile_morph_hits": int(pm_ax["hits"]),
        "profile_morph_total": int(pm_ax["total"]),
        "profile_morph_hcpa": pm_ax["hcpa"],
        "per_ueq_task": {
            tid: scored["per_task"][tid] for tid in AXIS_UEQ_TASKS if tid in scored["per_task"]
        },
    }


def _build_stage4_v3_from_state_banks(
    out_dir: Path,
    train_st: list[dict[str, Any]],
    val_st: list[dict[str, Any]],
    blind_st: list[dict[str, Any]],
    mast_all_st: list[dict[str, Any]],
    reg_check: dict[str, Any],
    seed: int = 20261129,
    render_eval_images: bool = True,
) -> dict[str, Any]:
    """Build and SHA-256-lock Stage-4 v3 multi-axis benchmark from extracted state banks.

    Enforces: (1) hard physical sanity on every state bank; (2) 0%-overlap MAST split into
    `mast_val` (30 shots, 10 disjoint blocks) and `mast_blind` (31 shots, 10 disjoint blocks),
    pairing `cross_val` strictly with `mast_val` and `cross_blind` strictly with `mast_blind`;
    (3) geometry-decisive `U_eq` pairing (`is_g_opp >= 50%`, NEVER OR'd with `is_p_opp`) with
    hard `Equilibrium-Blind Twin <= 0.60` assertion; and (4) formula-free `question_recall`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Disjoint MAST dev-repartitioned split: 30 shots `mast_val` / 31 shots `mast_blind` (0% overlap).
    mast_shots_all = sorted({str(s["shot_id"]) for s in mast_all_st})
    mast_perm = list(mast_shots_all)
    rng.shuffle(mast_perm)
    n_mast_val = min(30, len(mast_perm) // 2)
    mast_val_shots = sorted(mast_perm[:n_mast_val])
    mast_blind_shots = sorted(mast_perm[n_mast_val:])
    if not set(mast_val_shots).isdisjoint(set(mast_blind_shots)):
        raise AssertionError("MAST val/blind shot overlap!")
    if len(mast_shots_all) == 61 and not (len(mast_val_shots) == 30 and len(mast_blind_shots) == 31):
        raise AssertionError(
            f"Expected 30/31 MAST val/blind split on 61 shots, got {len(mast_val_shots)}/{len(mast_blind_shots)}"
        )
    mast_val_set = set(mast_val_shots)
    mast_blind_set = set(mast_blind_shots)
    mast_val_st = [s for s in mast_all_st if str(s["shot_id"]) in mast_val_set]
    mast_blind_st = [s for s in mast_all_st if str(s["shot_id"]) in mast_blind_set]

    # Hard physical sanity assertions on EVERY state bank before writing any files!
    physical_sanity: dict[str, dict[str, float]] = {}
    state_banks = (
        ("d3d_train", "states_d3d_train.jsonl", train_st),
        ("d3d_val", "states_d3d_val.jsonl", val_st),
        ("d3d_blind", "states_d3d_blind.jsonl", blind_st),
        ("mast_val", "states_mast_val.jsonl", mast_val_st),
        ("mast_blind", "states_mast_blind.jsonl", mast_blind_st),
    )
    verified_sha256: dict[str, str] = {}
    for slabel, bname, sbank in state_banks:
        physical_sanity[slabel] = assert_states_physical_sanity(sbank, slabel)
        p = out_dir / bname
        p.write_text("\n".join(json.dumps(s, sort_keys=True) for s in sbank) + "\n", encoding="utf-8")
        verified_sha256[bname] = _sha256_file(p)

    # Disjoint geometry-diverse shot blocks: 20 blocks D3D val/blind; 10 blocks MAST val/blind.
    # Evaluate up to 12 stratified disjoint candidate partitions (stopping early once >= 34/60
    # geometry-opposing U_eq slots are eligible) so every seed deterministically satisfies g_opp >= 50%.
    def _pick_geometry_diverse_blocks_v3(
        states: list[dict[str, Any]],
        n_blocks: int,
        n_candidates: int = 12,
        early_stop_elig: int = 34,
    ) -> list[list[dict[str, Any]]]:
        best_blks: list[list[dict[str, Any]]] | None = None
        best_elig = -1
        for _ in range(max(1, n_candidates)):
            cand = partition_shots_into_geometry_diverse_blocks(states, n_blocks=n_blocks, rng=rng)
            sched = _schedule_ueq_v3_block_laws(cand, None, target_total_pairs=60)
            elig = sum(1 for _, _, m in sched if m >= 0.05)
            if elig > best_elig:
                best_elig = elig
                best_blks = cand
            if best_elig >= early_stop_elig:
                break
        if best_blks is None:
            raise AssertionError("Failed to partition states into geometry-diverse blocks")
        return best_blks

    val_blocks = _pick_geometry_diverse_blocks_v3(val_st, n_blocks=20)
    blind_blocks = _pick_geometry_diverse_blocks_v3(blind_st, n_blocks=20)
    mast_val_blocks = _pick_geometry_diverse_blocks_v3(mast_val_st, n_blocks=10)
    mast_blind_blocks = _pick_geometry_diverse_blocks_v3(mast_blind_st, n_blocks=10)
    if len(mast_val_blocks) != min(10, len(mast_val_shots) // 2):
        raise AssertionError(f"Unexpected mast_val_blocks count: {len(mast_val_blocks)}")
    if len(mast_blind_blocks) != min(10, len(mast_blind_shots) // 2):
        raise AssertionError(f"Unexpected mast_blind_blocks count: {len(mast_blind_blocks)}")

    # Merge disjoint D3D block pairs into 10 disjoint clusters for 1-to-1 pairing with 10 MAST blocks.
    def _merge_to_n_blocks(blks: list[list[dict[str, Any]]], target_n: int) -> list[list[dict[str, Any]]]:
        merged: list[list[dict[str, Any]]] = [[] for _ in range(target_n)]
        for i, blk in enumerate(blks):
            merged[i % target_n].extend(blk)
        return merged

    val_cross_blocks = _merge_to_n_blocks(val_blocks, len(mast_val_blocks))
    blind_cross_blocks = _merge_to_n_blocks(blind_blocks, len(mast_blind_blocks))

    img_dir = (out_dir / "images") if render_eval_images else None

    def _build_ueq_v3_pairs(
        split_name: str,
        blocks_a: list[list[dict[str, Any]]],
        blocks_b: list[list[dict[str, Any]]] | None,
        cluster_prefix: str,
    ) -> list[dict[str, Any]]:
        scheduled = _schedule_ueq_v3_block_laws(blocks_a, blocks_b, target_total_pairs=60)
        # Allocate `want_geom_opposing=True` across >= 50% (target ~53%) of scheduled slots,
        # spreading across laws in round-robin ordered by largest |dt| margin first.
        by_law_elig: dict[str, list[tuple[int, str, float]]] = defaultdict(list)
        for slot in scheduled:
            if slot[2] >= 0.05:
                by_law_elig[slot[1]].append(slot)
        for tid in by_law_elig:
            by_law_elig[tid].sort(key=lambda x: x[2], reverse=True)
        n_total = len(scheduled)
        n_elig = sum(len(v) for v in by_law_elig.values())
        n_gopp_target = min(n_elig, max(int(math.ceil(0.50 * n_total)), int(round(0.53 * n_total))))
        gopp_chosen: set[tuple[int, str]] = set()
        law_idx = {tid: 0 for tid in AXIS_UEQ_TASKS}
        while len(gopp_chosen) < n_gopp_target:
            progressed = False
            for tid in AXIS_UEQ_TASKS:
                if len(gopp_chosen) >= n_gopp_target:
                    break
                elig = by_law_elig.get(tid, [])
                if law_idx[tid] < len(elig):
                    b_i, t_i, _ = elig[law_idx[tid]]
                    law_idx[tid] += 1
                    gopp_chosen.add((b_i, t_i))
                    progressed = True
            if not progressed:
                break

        recs: list[dict[str, Any]] = []
        p_cnt: dict[str, int] = defaultdict(int)
        for b_idx, tid, _margin in scheduled:
            cid = f"{split_name}_{cluster_prefix}{b_idx:02d}"
            want_g = (b_idx, tid) in gopp_chosen
            want_p = (p_cnt[tid] % 2 == 0)
            blk_b = None if blocks_b is None else blocks_b[b_idx]
            picked = _pick_ueq_v3_pair_in_block(
                blocks_a[b_idx], blk_b, tid, rng,
                want_geom_opposing=want_g, want_proxy_opposing=want_p,
            )
            if picked is None and want_g:
                picked = _pick_ueq_v3_pair_in_block(
                    blocks_a[b_idx], blk_b, tid, rng,
                    want_geom_opposing=False, want_proxy_opposing=want_p,
                )
            if picked is not None:
                si, sj, is_p_opp, is_g_opp = picked
                pid = f"{split_name}_{tid}_p{p_cnt[tid]:04d}"
                p_cnt[tid] += 1
                recs.extend(
                    _make_pair_records(
                        si, sj, pid, split_name, tid, is_p_opp, cid, img_dir,
                        is_geom_opposing=is_g_opp,
                    )
                )
        return recs

    def _build_blocked_eval_split_v3(
        split_name: str,
        blocks: list[list[dict[str, Any]]],
        raw_states: list[dict[str, Any]],
        real_tasks: tuple[str, ...],
        n_prof_each: int,
    ) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = _build_ueq_v3_pairs(split_name, blocks, None, "blk")
        p_cnt: dict[str, int] = defaultdict(int)
        for b_idx, blk in enumerate(blocks):
            cid = f"{split_name}_blk{b_idx:02d}"
            for tid in real_tasks:
                picked = _pick_pair_in_block(blk, None, tid, rng, prefer_opposing_factors=False)
                if picked is not None:
                    si, sj, is_opp = picked
                    pid = f"{split_name}_{tid}_p{p_cnt[tid]:04d}"
                    p_cnt[tid] += 1
                    recs.extend(_make_pair_records(si, sj, pid, split_name, tid, is_opp, cid, img_dir))
            pde_tid = AXIS_UPDE_TASKS[b_idx % 2]
            picked = _pick_pair_in_block(blk, None, pde_tid, rng, prefer_opposing_factors=False)
            if picked is not None:
                si, sj, is_opp = picked
                pid = f"{split_name}_{pde_tid}_p{p_cnt[pde_tid]:04d}"
                p_cnt[pde_tid] += 1
                recs.extend(_make_pair_records(si, sj, pid, split_name, pde_tid, is_opp, cid, img_dir))
        recs.extend(
            _build_profile_morph_disjoint_pairs(
                raw_states, split_name, n_prof_each, n_prof_each, rng, img_dir, prefer_geom_opposing=True
            )
        )
        return recs

    # Build DIII-D-only training pairs (STRICTLY RealExp T1/T2/T3, zero unseen laws or MAST!)
    train_blocks = partition_shots_into_disjoint_blocks(train_st, n_blocks=60, rng=rng)
    train_recs: list[dict[str, Any]] = []
    t_cnt: dict[str, int] = defaultdict(int)
    for _rep in range(4):
        for b_idx, blk in enumerate(train_blocks):
            for tid in AXIS_REALEXP_TASKS:
                picked = _pick_pair_in_block(blk, None, tid, rng, prefer_opposing_factors=False)
                if picked is not None:
                    si, sj, is_opp = picked
                    pid = f"train_{tid}_p{t_cnt[tid]:04d}"
                    t_cnt[tid] += 1
                    train_recs.extend(_make_pair_records(si, sj, pid, "train", tid, is_opp, f"tr_b{b_idx:02d}", None))

    splits_map: dict[str, list[dict[str, Any]]] = {
        "stage4_v2_train.jsonl": train_recs,
        "stage4_v2_d3d_val.jsonl": _build_blocked_eval_split_v3("d3d_val", val_blocks, val_st, AXIS_REALEXP_TASKS, n_prof_each=10),
        "stage4_v2_d3d_blind.jsonl": _build_blocked_eval_split_v3("d3d_blind", blind_blocks, blind_st, AXIS_REALEXP_TASKS, n_prof_each=10),
        "stage4_v2_mast_val.jsonl": _build_blocked_eval_split_v3("mast_val", mast_val_blocks, mast_val_st, ("T1_beta_n", "T3_dbeta_dt"), n_prof_each=7),
        "stage4_v2_mast_blind.jsonl": _build_blocked_eval_split_v3("mast_blind", mast_blind_blocks, mast_blind_st, ("T1_beta_n", "T3_dbeta_dt"), n_prof_each=7),
        "stage4_v2_cross_val.jsonl": _build_ueq_v3_pairs("cross_val", val_cross_blocks, mast_val_blocks, "xblk"),
        "stage4_v2_cross_blind.jsonl": _build_ueq_v3_pairs("cross_blind", blind_cross_blocks, mast_blind_blocks, "xblk"),
    }

    # Verify strict 0% MAST shot overlap between val and blind splits (both mast_* and cross_*).
    def _extract_machine_shots(recs: list[dict[str, Any]], machine: str) -> set[str]:
        out: set[str] = set()
        for r in recs:
            for side in ("state_x", "state_y"):
                if r[side]["machine"] == machine:
                    out.add(str(r[side]["shot_id"]))
        return out

    mv_used = _extract_machine_shots(splits_map["stage4_v2_mast_val.jsonl"], "MAST")
    mb_used = _extract_machine_shots(splits_map["stage4_v2_mast_blind.jsonl"], "MAST")
    xv_mast_used = _extract_machine_shots(splits_map["stage4_v2_cross_val.jsonl"], "MAST")
    xb_mast_used = _extract_machine_shots(splits_map["stage4_v2_cross_blind.jsonl"], "MAST")
    if not mv_used.isdisjoint(mb_used):
        raise AssertionError(f"MAST shot overlap between mast_val and mast_blind: {mv_used & mb_used}")
    if not xv_mast_used.issubset(mast_val_set):
        raise AssertionError("cross_val leaked non-mast_val MAST shots!")
    if not xb_mast_used.issubset(mast_blind_set):
        raise AssertionError("cross_blind leaked non-mast_blind MAST shots!")
    if not xv_mast_used.isdisjoint(xb_mast_used):
        raise AssertionError(f"MAST shot overlap between cross_val and cross_blind: {xv_mast_used & xb_mast_used}")
    if _extract_machine_shots(splits_map["stage4_v2_train.jsonl"], "MAST") != set():
        raise AssertionError("MAST shot leaked into train!")

    split_summaries: dict[str, Any] = {}
    blind_twin_summary: dict[str, Any] = {}
    for fname, recs in splits_map.items():
        # Verify physical sanity on the actual unique states present in every generated split!
        uniq_states: dict[str, dict[str, Any]] = {}
        for r in recs:
            uniq_states[str(r["state_x"]["state_id"])] = r["state_x"]
            uniq_states[str(r["state_y"]["state_id"])] = r["state_y"]
        assert_states_physical_sanity(list(uniq_states.values()), fname)

        p = out_dir / fname
        p.write_text("\n".join(json.dumps(r, sort_keys=True) for r in recs) + "\n", encoding="utf-8")
        verified_sha256[fname] = _sha256_file(p)
        by_axis: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_axis[r["axis"]].append(r)
        axis_clusters = {ax: count_shot_clusters(rs) for ax, rs in sorted(by_axis.items())}
        split_summaries[fname] = {
            "n_items": len(recs),
            "n_pairs": len(recs) // 2,
            "per_axis": axis_clusters,
        }
        if fname != "stage4_v2_train.jsonl":
            bt = compute_equilibrium_blind_twin_summary(recs)
            blind_twin_summary[fname] = bt
            print(
                f"[Stage4-v3] {fname}: BlindTwin U_eq={bt['ueq_hits']}/{bt['ueq_total']} ({bt['ueq_hcpa']}), "
                f"g_opp={bt['ueq_g_opp_pairs']}/{bt['ueq_total']} ({bt['ueq_g_opp_fraction']}), "
                f"ProfileMorph={bt['profile_morph_hits']}/{bt['profile_morph_total']} ({bt['profile_morph_hcpa']})",
                flush=True,
            )
            if bt["ueq_total"] > 0:
                if bt["ueq_g_opp_fraction"] is None or bt["ueq_g_opp_fraction"] < 0.50:
                    raise AssertionError(
                        f"Geometry-decisive pairing invariant failed on {fname}: g_opp_fraction={bt['ueq_g_opp_fraction']} < 0.50"
                    )
                if bt["ueq_hcpa"] is None or bt["ueq_hcpa"] > 0.60:
                    raise AssertionError(
                        f"Equilibrium-Blind Twin invariant failed on {fname}: blind_twin_ueq_hcpa={bt['ueq_hcpa']} > 0.60"
                    )
            min_clusters = 10 if ("mast_" in fname or "cross_" in fname) else 14
            for ax in ("U_eq", "RealExp"):
                if ax in axis_clusters:
                    c_info = axis_clusters[ax]
                    if c_info["n_shot_clusters"] < min(min_clusters, c_info["n_pairs"]):
                        raise AssertionError(f"Cluster collapse detected in {fname}/{ax}: {c_info}")

    manifest = {
        "schema_version": "hcpa_stage4_v3_multiaxis_v1",
        "seed": seed,
        "registry_verification": reg_check,
        "sealed_mast_touched": False,
        "mast_shots_in_training": 0,
        "mast_split_provenance": MAST_V3_SPLIT_PROVENANCE,
        "mast_shot_overlap_val_vs_blind": len(mv_used & mb_used),
        "cross_mast_shot_overlap_val_vs_blind": len(xv_mast_used & xb_mast_used),
        "train_tasks": list(AXIS_REALEXP_TASKS),
        "unseen_eq_tasks": list(AXIS_UEQ_TASKS),
        "profile_morph_tasks": list(AXIS_PROFILE_TASKS),
        "unseen_pde_tasks": list(AXIS_UPDE_TASKS),
        "actual_state_shot_counts": {
            "d3d_train_shots": len({s["shot_id"] for s in train_st}),
            "d3d_val_shots": len({s["shot_id"] for s in val_st}),
            "d3d_blind_shots": len({s["shot_id"] for s in blind_st}),
            "mast_val_shots": len(mast_val_shots),
            "mast_blind_shots": len(mast_blind_shots),
        },
        "state_counts": {
            "d3d_train": len(train_st),
            "d3d_val": len(val_st),
            "d3d_blind": len(blind_st),
            "mast_val": len(mast_val_st),
            "mast_blind": len(mast_blind_st),
        },
        "physical_sanity": physical_sanity,
        "equilibrium_blind_twin": blind_twin_summary,
        "splits": split_summaries,
        "verified_sha256": verified_sha256,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def build_stage4_v3_dataset(
    out_dir: Path,
    seed: int = 20261129,
    render_eval_images: bool = True,
) -> dict[str, Any]:
    """Build and SHA-256-lock the Stage-4 v3 hygiene-hardened multi-axis benchmark."""
    allowed_d3d, allowed_mast = load_dev_allowlists()
    eval_d3d, eval_mast = load_eval_defg_real_dev_shots(DEFAULT_DATASET_DIR, strict=True)
    d3d_pool = sorted(allowed_d3d - eval_d3d)
    mast_pool = sorted(allowed_mast - eval_mast)
    reg_check = verify_shots_against_sealed_registries(d3d_shots=set(d3d_pool), mast_shots=set(mast_pool))

    rng = np.random.default_rng(seed)
    d3d_perm = list(d3d_pool)
    rng.shuffle(d3d_perm)
    n_d3d = len(d3d_perm)
    n_train = int(round(0.64 * n_d3d))
    n_val = int(round(0.17 * n_d3d))
    d3d_train_files = sorted(d3d_perm[:n_train])
    d3d_val_files = sorted(d3d_perm[n_train : n_train + n_val])
    d3d_blind_files = sorted(d3d_perm[n_train + n_val :])
    if not set(d3d_train_files).isdisjoint(d3d_val_files):
        raise AssertionError("DIII-D train/val shot overlap!")
    if not set(d3d_train_files).isdisjoint(d3d_blind_files):
        raise AssertionError("DIII-D train/blind shot overlap!")
    if not set(d3d_val_files).isdisjoint(d3d_blind_files):
        raise AssertionError("DIII-D val/blind shot overlap!")

    train_st = [asdict(s) for s in extract_stage4_d3d_states(d3d_train_files, frames_per_shot=4)]
    val_st = [asdict(s) for s in extract_stage4_d3d_states(d3d_val_files, frames_per_shot=3)]
    blind_st = [asdict(s) for s in extract_stage4_d3d_states(d3d_blind_files, frames_per_shot=3)]
    mast_all_st = [asdict(s) for s in extract_stage4_mast_states(frames_per_shot=3)]
    return _build_stage4_v3_from_state_banks(
        out_dir=out_dir,
        train_st=train_st,
        val_st=val_st,
        blind_st=blind_st,
        mast_all_st=mast_all_st,
        reg_check=reg_check,
        seed=seed,
        render_eval_images=render_eval_images,
    )


@dataclass(frozen=True)
class ObservableBridgeModel:
    """Strictly DIII-D-only zero-EFIT equilibrium + raw-profile observable bridge (Path B).

    Predicts the 3 unmeasured equilibrium log-scalars `ln([r0_m, a_m, q95])` as regularized
    dimensionless residuals over universal Biot-Savart physics anchors `[ln(r_ref), ln(a_est), ln(qcyl)]`,
    derives `B_T = 0.2 * TF_MA / r0_hat` by Ampere's law, and passes directly measured Thomson/coil
    observables untouched (zero MAST labels, zero EFIT inputs at inference).
    """

    x_mu: list[float]
    x_sd: list[float]
    ridge_w: list[list[float]]  # shape (4, 3): 3 STRICT_DIMLESS_LOMO_COLS + bias -> 3 equilibrium residuals
    d3d_train_shots: int
    d3d_train_states: int
    mode: str  # "lomo_ridge_residual" or "pure_physics_anchor"

    def predict_observables(self, st: dict[str, Any]) -> dict[str, float]:
        snap = _state_to_current_snapshot(st)
        feats = extract_physics_summary_features(snap)
        anc = np.array([feats[0], feats[3], feats[10]], dtype=np.float64)  # ln(r_ref), ln(a_est), ln(qcyl)
        if self.mode == "pure_physics_anchor":
            pred_log = anc
        else:
            x = feats[list(STRICT_DIMLESS_LOMO_COLS)].astype(np.float64)
            mu = np.asarray(self.x_mu, dtype=np.float64)
            sd = np.asarray(self.x_sd, dtype=np.float64)
            xs = np.clip((x - mu) / sd, -4.0, 4.0)
            xa = np.concatenate([xs, np.array([1.0], dtype=np.float64)])
            w = np.asarray(self.ridge_w, dtype=np.float64)
            pred_log = anc + (xa @ w)

        r0_hat = float(np.clip(math.exp(float(pred_log[0])), 0.35, 3.0))
        a_hat = float(np.clip(math.exp(float(pred_log[1])), 0.15, 1.2))
        q95_hat = float(np.clip(math.exp(float(pred_log[2])), 1.2, 16.0))
        tf_ma = _tf_ma_from_state(st)
        bt_hat = float(0.2 * tf_ma / r0_hat)
        p = st["input_physics"]
        return {
            "ip_MA": float(p["ip_MA"]),
            "bt_T": bt_hat,
            "r0_m": r0_hat,
            "a_m": a_hat,
            "q95": q95_hat,
            "ne_mean": float(p["ne_mean_1e19"]),
            "te_p90": float(p["te_p90_keV"]),
            "pe_mean": float(p["pe_mean"]),
            "pe_profile_factor": float(p.get("pe_profile_factor", p["pe_mean"] / max(p["ne_mean_1e19"] * p["te_p90_keV"], 0.05))),
            "te_peaking": float(p["te_peaking"]),
            "edge_pedestal_ratio": float(p["edge_pedestal_ratio"]),
            "dpe_dt_rel": float(p["dpe_dt_rel"]),
            "dip_dt_rel": float(p["dip_dt_rel"]),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ObservableBridgeModel:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def fit_d3d_only_observable_bridge(
    train_states: list[dict[str, Any]],
    val_states: list[dict[str, Any]],
    alpha: float = 25.0,
) -> tuple[ObservableBridgeModel, dict[str, Any]]:
    """Fit zero-EFIT `ObservableBridgeModel` strictly on DIII-D train states; select mode on DIII-D val ONLY."""
    if not all(s["machine"] == "DIII-D" for s in train_states):
        raise AssertionError("MAST state leaked into ObservableBridge training!")
    feats_tr = np.vstack([extract_physics_summary_features(_state_to_current_snapshot(s)) for s in train_states])
    anc_tr = feats_tr[:, [0, 3, 10]].astype(np.float64)
    y_tr = np.array(
        [[math.log(float(s["targets"][k])) for k in EQUIL_TARGETS] for s in train_states],
        dtype=np.float64,
    )
    res_tr = y_tr - anc_tr
    x_tr = feats_tr[:, list(STRICT_DIMLESS_LOMO_COLS)].astype(np.float64)
    mu = x_tr.mean(axis=0)
    sd = np.maximum(x_tr.std(axis=0), 0.15)
    xs = np.clip((x_tr - mu) / sd, -4.0, 4.0)
    xa = np.hstack([xs, np.ones((xs.shape[0], 1), dtype=np.float64)])
    reg = float(alpha) * np.eye(xa.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    w = np.linalg.solve(xa.T @ xa + reg, xa.T @ res_tr)

    cand_ridge = ObservableBridgeModel(
        x_mu=mu.tolist(),
        x_sd=sd.tolist(),
        ridge_w=w.tolist(),
        d3d_train_shots=len({s["shot_id"] for s in train_states}),
        d3d_train_states=len(train_states),
        mode="lomo_ridge_residual",
    )
    cand_anchor = ObservableBridgeModel(
        x_mu=mu.tolist(),
        x_sd=sd.tolist(),
        ridge_w=np.zeros_like(w).tolist(),
        d3d_train_shots=len({s["shot_id"] for s in train_states}),
        d3d_train_states=len(train_states),
        mode="pure_physics_anchor",
    )

    def _eval_obs_mae(mdl: ObservableBridgeModel, sts: list[dict[str, Any]]) -> dict[str, Any]:
        errs: dict[str, list[float]] = defaultdict(list)
        for s in sts:
            pred = mdl.predict_observables(s)
            true = compute_true_observables(s)
            for k in ("r0_m", "a_m", "q95", "bt_T"):
                errs[k].append(abs(math.log(max(pred[k], 1e-6) / max(true[k], 1e-6))))
        per = {k: round(float(np.mean(v)), 4) for k, v in errs.items()}
        equil3 = round(float(np.mean([per["r0_m"], per["a_m"], per["q95"]])), 4)
        return {"equil3_mean_log_mae": equil3, "per_target_log_mae": per}

    val_ridge = _eval_obs_mae(cand_ridge, val_states)
    val_anchor = _eval_obs_mae(cand_anchor, val_states)
    # Selection strictly on DIII-D val (ZERO MAST peeking!)
    chosen = cand_ridge if val_ridge["equil3_mean_log_mae"] <= val_anchor["equil3_mean_log_mae"] else cand_anchor
    return chosen, {
        "selected_mode": chosen.mode,
        "d3d_val_lomo_ridge": val_ridge,
        "d3d_val_pure_anchor": val_anchor,
        "eval_fn_note": "Selected strictly on d3d_val; zero MAST labels or stats used.",
    }


def build_pair_preserving_shuffled_records(
    records: list[dict[str, Any]],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Shuffle sensor states by whole reciprocal `(X, Y)/(Y, X)` donor pairs within each axis.

    Unlike row-level shuffling (which breaks both-order pairing and depresses the ungrounded pair
    floor to ~25%), this maps each recipient pair to a distinct within-axis donor pair (derangement
    when `n_pairs >= 2`) and assigns exact reciprocal states `(donor_x, donor_y)` to branch `"A"`
    and `(donor_y, donor_x)` to branch `"B"`. Raises `RuntimeError` if any 2-branch pair fails
    exact reciprocal preservation or self-maps when `n_pairs >= 2`.
    """
    if not records:
        return [], {
            "mode": "pair_preserving_within_axis_derangement",
            "n_pairs_total": 0,
            "n_two_branch_pairs": 0,
            "n_reciprocal_preserved": 0,
            "n_self_mapped": 0,
        }

    rng = random.Random(int(seed))
    pair_indices: dict[str, list[int]] = defaultdict(list)
    axis_pairs: dict[str, list[str]] = defaultdict(list)
    seen_pid: set[str] = set()
    for idx, rec in enumerate(records):
        pid = str(rec["pair_id"])
        ax = str(rec["axis"])
        pair_indices[pid].append(idx)
        if pid not in seen_pid:
            seen_pid.add(pid)
            axis_pairs[ax].append(pid)

    # Canonical forward states `(sx, sy)` per pair_id (preferring branch "A" if present)
    pair_canon: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    pair_first_idx: dict[str, int] = {}
    for pid, idxs in pair_indices.items():
        first_idx = next((i for i in idxs if str(records[i].get("branch", "")) == "A"), idxs[0])
        pair_first_idx[pid] = first_idx
        pair_canon[pid] = (records[first_idx]["state_x"], records[first_idx]["state_y"])

    # Within-axis derangement of donor pairs + independent random polarity flip per recipient pair
    donor_map: dict[str, str] = {}
    flip_map: dict[str, bool] = {}
    n_single_pair_axes = 0
    for ax in sorted(axis_pairs.keys()):
        pids = list(axis_pairs[ax])
        n_p = len(pids)
        if n_p == 1:
            n_single_pair_axes += 1
            donor_map[pids[0]] = pids[0]
            flip_map[pids[0]] = bool(rng.getrandbits(1))
            continue
        donors = list(pids)
        rng.shuffle(donors)
        # Resolve any fixed points deterministically via single-pass swap
        for i in range(n_p):
            if donors[i] == pids[i]:
                swap_j = (i + 1) % n_p
                donors[i], donors[swap_j] = donors[swap_j], donors[i]
        for pid, d_pid in zip(pids, donors):
            donor_map[pid] = d_pid
            flip_map[pid] = bool(rng.getrandbits(1))

    out: list[dict[str, Any]] = [{} for _ in range(len(records))]
    for pid, idxs in pair_indices.items():
        d_sx, d_sy = pair_canon[donor_map[pid]]
        if flip_map[pid]:
            d_sx, d_sy = d_sy, d_sx
        # Preserve exact orientation of each member relative to its pair's canonical forward member
        ref_x, ref_y = pair_canon[pid]
        first_idx = pair_first_idx[pid]
        for idx in idxs:
            rec = records[idx]
            br = str(rec.get("branch", ""))
            is_rev = (br == "B") or (
                br != "A"
                and idx != first_idx
                and rec["state_x"] == ref_y
                and rec["state_y"] == ref_x
            )
            sx_new, sy_new = (d_sy, d_sx) if is_rev else (d_sx, d_sy)
            out[idx] = {**rec, "state_x": sx_new, "state_y": sy_new}

    # Explicit runtime invariant check (active even under `python -O`)
    n_two_branch = 0
    n_recip_ok = 0
    n_self = 0
    for ax, pids in axis_pairs.items():
        for pid in pids:
            if len(pids) >= 2 and donor_map[pid] == pid:
                n_self += 1
            idxs = pair_indices[pid]
            if len(idxs) == 2:
                n_two_branch += 1
                ra, rb = out[idxs[0]], out[idxs[1]]
                if ra["state_x"] == rb["state_y"] and ra["state_y"] == rb["state_x"]:
                    n_recip_ok += 1
    if n_recip_ok != n_two_branch:
        raise RuntimeError(
            f"Pair-preserving shuffle violated reciprocity: {n_recip_ok}/{n_two_branch} reciprocal pairs preserved"
        )
    if n_self != 0:
        raise RuntimeError(f"Pair-preserving shuffle produced {n_self} self-mapped donor pairs")

    audit = {
        "mode": "pair_preserving_within_axis_derangement",
        "seed": int(seed),
        "n_pairs_total": len(pair_indices),
        "n_two_branch_pairs": n_two_branch,
        "n_reciprocal_preserved": n_recip_ok,
        "reciprocal_preservation_rate": round(n_recip_ok / max(n_two_branch, 1), 4),
        "n_self_mapped": n_self,
        "n_single_pair_axes": n_single_pair_axes,
    }
    return out, audit


def score_v2_predictions(
    records: list[dict[str, Any]],
    preds: list[str | None],
    hit_max_flags: list[bool],
    tok_counts: list[int],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Score Stage-4 v2/v3 predictions per axis & task, including `item_acc`, `pred_y_rate`, and `order_flip_rate`."""
    if not (len(records) == len(preds) == len(hit_max_flags) == len(tok_counts)):
        raise ValueError("Mismatched lengths in score_v2_predictions")

    by_pair: dict[str, list[tuple[dict[str, Any], str | None, bool]]] = defaultdict(list)
    n_parsed = 0
    n_pred_y = 0
    item_hits = 0
    n_cut = 0
    ax_parsed: dict[str, int] = defaultdict(int)
    ax_pred_y: dict[str, int] = defaultdict(int)
    ax_item_hits: dict[str, int] = defaultdict(int)
    ax_item_tot: dict[str, int] = defaultdict(int)
    for rec, pr, cut in zip(records, preds, hit_max_flags):
        ax = str(rec["axis"])
        ax_item_tot[ax] += 1
        if pr is not None:
            n_parsed += 1
            ax_parsed[ax] += 1
            if pr == "Y":
                n_pred_y += 1
                ax_pred_y[ax] += 1
        if pr == rec["answer"]:
            item_hits += 1
            ax_item_hits[ax] += 1
        if cut:
            n_cut += 1
        by_pair[rec["pair_id"]].append((rec, pr, cut))

    pair_hits: dict[str, int] = {}
    ax_hits: dict[str, int] = defaultdict(int)
    ax_tot: dict[str, int] = defaultdict(int)
    ax_opp_hits: dict[str, int] = defaultdict(int)
    ax_opp_tot: dict[str, int] = defaultdict(int)
    ax_valid_pairs: dict[str, int] = defaultdict(int)
    ax_flipped_pairs: dict[str, int] = defaultdict(int)
    task_hits: dict[str, int] = defaultdict(int)
    task_tot: dict[str, int] = defaultdict(int)
    valid_pairs = 0
    flipped_pairs = 0

    for pid, members in sorted(by_pair.items()):
        r0 = members[0][0]
        ax = str(r0["axis"])
        tid = str(r0["task_id"])
        is_opp = bool(r0.get("is_proxy_opposing", False))
        ok = len(members) == 2 and all(pr == rec["answer"] for rec, pr, _ in members)
        pair_hits[pid] = 1 if ok else 0
        ax_tot[ax] += 1
        task_tot[tid] += 1
        if ok:
            ax_hits[ax] += 1
            task_hits[tid] += 1
        if is_opp:
            ax_opp_tot[ax] += 1
            if ok:
                ax_opp_hits[ax] += 1
        if len(members) == 2 and members[0][1] is not None and members[1][1] is not None:
            valid_pairs += 1
            ax_valid_pairs[ax] += 1
            if members[0][1] != members[1][1]:
                flipped_pairs += 1
                ax_flipped_pairs[ax] += 1

    per_axis: dict[str, Any] = {}
    for ax in sorted(ax_tot.keys()):
        h, t = ax_hits[ax], ax_tot[ax]
        ih, it = ax_item_hits[ax], ax_item_tot[ax]
        oh, ot = ax_opp_hits[ax], ax_opp_tot[ax]
        ap, ay = ax_parsed[ax], ax_pred_y[ax]
        avp, afp = ax_valid_pairs[ax], ax_flipped_pairs[ax]
        per_axis[ax] = {
            "hits": h,
            "total": t,
            "hcpa": round(h / max(t, 1), 4),
            "item_hits": ih,
            "item_total": it,
            "item_acc": round(ih / max(it, 1), 4),
            "opposing_hits": f"{oh}/{ot}",
            "opposing_hcpa": round(oh / max(ot, 1), 4) if ot else None,
            "pred_y_rate": round(ay / ap, 4) if ap > 0 else None,
            "order_flip_rate": round(afp / avp, 4) if avp > 0 else None,
        }
    per_task = {
        tid: {"hits": task_hits[tid], "total": task_tot[tid], "hcpa": round(task_hits[tid] / max(task_tot[tid], 1), 4)}
        for tid in sorted(task_tot.keys())
    }
    n_pairs = len(by_pair)
    tot_h = sum(pair_hits.values())
    return {
        "n_items": len(records),
        "n_pairs": n_pairs,
        "hcpa_hits": tot_h,
        "hcpa": round(tot_h / max(n_pairs, 1), 4),
        "item_acc": round(item_hits / max(len(records), 1), 4),
        "parse_rate": round(n_parsed / max(len(records), 1), 4),
        "pred_y_rate": round(n_pred_y / n_parsed, 4) if n_parsed > 0 else None,
        "order_flip_rate": round(flipped_pairs / valid_pairs, 4) if valid_pairs > 0 else None,
        "cutoff_count": n_cut,
        "cutoff_rate": round(n_cut / max(len(records), 1), 4),
        "mean_new_tokens": round(float(np.mean(tok_counts)) if tok_counts else 0.0, 2),
        "per_axis": per_axis,
        "per_task": per_task,
    }, pair_hits


def _v2_state_feat_vec(st: dict[str, Any]) -> np.ndarray:
    ip = st["input_physics"]
    return np.asarray([math.asinh(float(ip.get(k, 0.0))) for k in V2_PHYS_INVARIANT_KEYS], dtype=np.float64)


def run_v2_cpu_baselines(
    data_dir: Path,
    out_json: Path,
    bridge_out: Path,
    seed: int = 20261128,
    splits_to_eval: list[str] | tuple[str, ...] | None = None,
    confirm_locked_blind: bool = False,
) -> dict[str, Any]:
    """Fit DIII-D-only ObservableBridgeModel + run matched CPU baselines (B3, B4, B5, Blind Twin) with blind guard."""
    is_v3_layout = (data_dir / "stage4_v2_mast_val.jsonl").exists()
    if splits_to_eval is None:
        if is_v3_layout:
            chosen_splits: tuple[str, ...] = (
                ("d3d_val", "d3d_blind", "mast_val", "mast_blind", "cross_val", "cross_blind")
                if confirm_locked_blind
                else ("d3d_val", "mast_val", "cross_val")
            )
        else:
            chosen_splits = (
                ("d3d_val", "d3d_blind", "mast_zeroshot", "cross_val", "cross_blind")
                if confirm_locked_blind
                else ("d3d_val", "mast_zeroshot", "cross_val")
            )
    else:
        chosen_splits = tuple(splits_to_eval)
    assert_locked_blind_allowed(list(chosen_splits), confirm_locked_blind=confirm_locked_blind)

    train_states = load_jsonl(data_dir / "states_d3d_train.jsonl")
    val_states = load_jsonl(data_dir / "states_d3d_val.jsonl")
    mast_states_path = (
        data_dir / "states_mast_val.jsonl"
        if (data_dir / "states_mast_val.jsonl").exists()
        else data_dir / "states_mast_zeroshot.jsonl"
    )
    mast_states = load_jsonl(mast_states_path)
    bridge, bridge_sel = fit_d3d_only_observable_bridge(train_states, val_states)
    bridge.save(bridge_out)

    # Audit zero-shot MAST observable MAE transparently (post-selection, never used for tuning!).
    mast_errs: dict[str, list[float]] = defaultdict(list)
    for s in mast_states:
        pred = bridge.predict_observables(s)
        true = compute_true_observables(s)
        for k in ("r0_m", "a_m", "q95", "bt_T"):
            mast_errs[k].append(abs(math.log(max(pred[k], 1e-6) / max(true[k], 1e-6))))
    bridge_mast_audit = {
        "audit_states_file": mast_states_path.name,
        "equil3_mean_log_mae": round(float(np.mean([np.mean(mast_errs[k]) for k in ("r0_m", "a_m", "q95")])), 4),
        "per_target_log_mae": {k: round(float(np.mean(v)), 4) for k, v in mast_errs.items()},
    }

    splits = {
        sp: load_jsonl(data_dir / f"stage4_v2_{sp}.jsonl")
        for sp in chosen_splits
    }

    # Train B4 (Ridge + MLP) strictly on DIII-D train RealExp tasks ONLY (zero unseen law / MAST labels!).
    x_tr_all = np.vstack([_v2_state_feat_vec(s) for s in train_states])
    mu = x_tr_all.mean(axis=0, keepdims=True)
    sd = np.maximum(x_tr_all.std(axis=0, keepdims=True), 1e-5)
    ridge_m: dict[str, tuple[np.ndarray, float]] = {}
    mlp_m: dict[str, nn.Module] = {}
    torch.manual_seed(seed)
    for tid in AXIS_REALEXP_TASKS:
        valid_s = [(s, _target_value_for_task(tid, s)) for s in train_states]
        valid_s = [(s, v) for s, v in valid_s if v is not None]
        x_m = (np.vstack([_v2_state_feat_vec(s) for s, _ in valid_s]) - mu) / sd
        y_m = np.asarray([float(v) for _, v in valid_s], dtype=np.float64)
        n_m, d_m = x_m.shape
        x_aug = np.hstack([x_m, np.ones((n_m, 1))])
        reg = 10.0 * np.eye(d_m + 1)
        reg[-1, -1] = 0.0
        w_r = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_m)
        ridge_m[tid] = (w_r[:-1], float(w_r[-1]))

        net = nn.Sequential(nn.Linear(d_m, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        xt = torch.tensor(x_m, dtype=torch.float32)
        yt = torch.tensor((y_m - y_m.mean()) / max(float(y_m.std()), 1e-4), dtype=torch.float32).unsqueeze(-1)
        net.train()
        for _ in range(250):
            opt.zero_grad()
            loss = F.smooth_l1_loss(net(xt), yt)
            loss.backward()
            opt.step()
        net.eval()
        mlp_m[tid] = net

    # Precompute zero-EFIT bridge observables per unique state_id for speed
    obs_cache: dict[str, dict[str, float]] = {}

    def _get_bridge_obs(st: dict[str, Any]) -> dict[str, float]:
        sid = str(st["state_id"])
        if sid not in obs_cache:
            obs_cache[sid] = bridge.predict_observables(st)
        return obs_cache[sid]

    results: dict[str, dict[str, Any]] = defaultdict(dict)
    for sp, recs in splits.items():
        p_b3, p_r, p_m, p_b5_ze, p_b5_or, p_b5_full_ze, p_blind_tw = [], [], [], [], [], [], []
        for r in recs:
            tid = str(r["task_id"])
            # B3: single-proxy textbook formula
            p_b3.append("X" if float(r["proxy_x"]) > float(r["proxy_y"]) else "Y")
            # B4: DIII-D-only supervised ML (trained ONLY on RealExp T1-T3 -> abstains on unseen laws/Profile/PDE)
            if tid in ridge_m:
                fx = (_v2_state_feat_vec(r["state_x"]) - mu[0]) / sd[0]
                fy = (_v2_state_feat_vec(r["state_y"]) - mu[0]) / sd[0]
                wr, br = ridge_m[tid]
                p_r.append("X" if float(fx @ wr + br) > float(fy @ wr + br) else "Y")
                with torch.no_grad():
                    mx = float(mlp_m[tid](torch.tensor(fx, dtype=torch.float32).unsqueeze(0)).item())
                    my = float(mlp_m[tid](torch.tensor(fy, dtype=torch.float32).unsqueeze(0)).item())
                p_m.append("X" if mx > my else "Y")
            else:
                p_r.append(None)
                p_m.append(None)
            # B5 scripts & Equilibrium-Blind Twin (evaluated on analytical/profile laws)
            if tid in AXIS_UEQ_TASKS or tid in AXIS_PROFILE_TASKS:
                ox_ze, oy_ze = _get_bridge_obs(r["state_x"]), _get_bridge_obs(r["state_y"])
                ox_or, oy_or = compute_true_observables(r["state_x"]), compute_true_observables(r["state_y"])
                v7x_ze, v7y_ze = evaluate_7scalar_formula(tid, ox_ze), evaluate_7scalar_formula(tid, oy_ze)
                v7x_or, v7y_or = evaluate_7scalar_formula(tid, ox_or), evaluate_7scalar_formula(tid, oy_or)
                p_b5_ze.append("X" if float(v7x_ze) > float(v7y_ze) else "Y")  # type: ignore[arg-type]
                p_b5_or.append("X" if float(v7x_or) > float(v7y_or) else "Y")  # type: ignore[arg-type]
                vfx_ze, _, _ = evaluate_physics_law(tid, ox_ze, blind_equil=False)
                vfy_ze, _, _ = evaluate_physics_law(tid, oy_ze, blind_equil=False)
                p_b5_full_ze.append("X" if vfx_ze > vfy_ze else "Y")
                vbx, _, _ = evaluate_physics_law(tid, ox_ze, blind_equil=True)
                vby, _, _ = evaluate_physics_law(tid, oy_ze, blind_equil=True)
                p_blind_tw.append("X" if vbx > vby else "Y")
            else:
                p_b5_ze.append(None)
                p_b5_or.append(None)
                p_b5_full_ze.append(None)
                p_blind_tw.append(None)

        zeros = [False] * len(recs)
        z_tok = [0] * len(recs)
        for name, pr in (
            ("B3_single_proxy", p_b3),
            ("B4_ridge_d3d_only", p_r),
            ("B4_mlp_d3d_only", p_m),
            ("B5_7scalar_script_zeroefit", p_b5_ze),
            ("B5_7scalar_script_oracle", p_b5_or),
            ("B5_full_profile_script_zeroefit", p_b5_full_ze),
            ("Equilibrium_Blind_Twin_zeroefit", p_blind_tw),
        ):
            results[name][sp], _ = score_v2_predictions(recs, pr, zeros, z_tok)

    payload = {
        "schema_version": "hcpa_stage4_v2_cpu_baselines_v1",
        "data_dir": str(data_dir),
        "bridge_file": str(bridge_out),
        "bridge_sha256": _sha256_file(bridge_out),
        "bridge_selection_d3d_only": bridge_sel,
        "bridge_mast_zeroshot_mae_audit": bridge_mast_audit,
        "mast_shots_in_training": 0,
        "baselines": dict(results),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Stage-4 v2/v3 multi-axis dataset builder & CPU baselines.")
    p.add_argument("--mode", type=str, required=True, choices=["build_data", "baselines_cpu"])
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--bridge-out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=20261128)
    p.add_argument("--no-images", action="store_true", default=False)
    p.add_argument("--v3", action="store_true", default=False, help="Build Stage-4 v3 hygiene-hardened dataset.")
    p.add_argument("--splits", type=str, default=None, help="Comma-separated splits for baselines_cpu.")
    p.add_argument(
        "--confirm-locked-blind",
        action="store_true",
        default=False,
        help="Explicitly unlock evaluation on *blind* splits.",
    )
    args = p.parse_args()

    if args.mode == "build_data":
        if args.v3:
            man = build_stage4_v3_dataset(args.data_dir, seed=args.seed, render_eval_images=not args.no_images)
            print(
                json.dumps(
                    {
                        k: man[k]
                        for k in (
                            "actual_state_shot_counts",
                            "state_counts",
                            "mast_split_provenance",
                            "physical_sanity",
                            "equilibrium_blind_twin",
                            "splits",
                        )
                    },
                    indent=2,
                )
            )
        else:
            man = build_stage4_v2_dataset(args.data_dir, seed=args.seed, render_eval_images=not args.no_images)
            print(json.dumps({k: man[k] for k in ("actual_state_shot_counts", "state_counts", "splits")}, indent=2))
    else:
        out_j = args.out_json or (args.data_dir / "v2_cpu_baselines.json")
        br_o = args.bridge_out or (args.data_dir / "observable_bridge_d3d_only.json")
        req_splits = [s.strip() for s in args.splits.split(",") if s.strip()] if args.splits else None
        res = run_v2_cpu_baselines(
            args.data_dir,
            out_j,
            br_o,
            seed=args.seed,
            splits_to_eval=req_splits,
            confirm_locked_blind=args.confirm_locked_blind,
        )
        mast_key = "mast_val" if any("mast_val" in v for v in res["baselines"].values()) else "mast_zeroshot"
        summary: dict[str, Any] = {
            "bridge_selection": res["bridge_selection_d3d_only"],
            "bridge_mast_mae": res["bridge_mast_zeroshot_mae_audit"],
        }
        for sp_key, label in (("d3d_val", "val_summary"), (mast_key, "mast_summary"), ("cross_val", "cross_val_summary")):
            if any(sp_key in v for v in res["baselines"].values()):
                summary[label] = {k: v[sp_key]["per_axis"] for k, v in res["baselines"].items() if sp_key in v}
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
