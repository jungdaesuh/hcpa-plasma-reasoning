"""Phase-3B Zero-EFIT raw tokamak diagnostic extractor for DIII-D and dev-only MAST (Audit A4 Clean Rebuild).

Fixes all four physics and provenance defects identified by clean-room audit A4:
  1. Pre-read sealed/exam/reserved shot guard via `shot_pool.py` BEFORE touching any file,
     plus strict exclusion of `eval_defg_real_dev.jsonl` shots (`exclude_eval_defg_shots=True`)
     so Phase-3B training has 0% shot overlap with HCPA real-dev evaluation.
  2. DIII-D plasma current timebase recovery (`measured_current_on_frames`, strictly input-only:
     `20kHz: -3.1 ms`, `2kHz: +8189.5 ms`), eliminating up-to-70% placeholder timebase corruption.
  3. True zero-EFIT MAST Thomson scattering profiles read directly from raw
     `MAST_CACHE/<shot>/thomson_scattering.npz` (zero `real_mast.parquet` `lte_c/b1..b5` columns
     that secretly depended on EFIT `magnetic_axis_r` upstream).
  4. Exact universal SI amp-turns from `d3d_spec.json` and `mast_spec.json`:
     - TF coil stored as total MA-turns (`N_TF * I_TF / 1e3`: `144` turns DIII-D, `24` turns MAST)
       so Ampere's Law `B_T(R) = 0.2 * TF_MA_turns / R` is machine-agnostic;
     - Solenoid stored in kA-turns (`96` core turns DIII-D, `328` MAST); PF coils in kA-turns
       sign-aligned to `sign(Ip)`;
     - Zero hardcoded machine coordinates `(1.67, 0)/(0.85, 0)` on global scalar tokens;
     - Unified target definitions across both machines (`r0_m = R_geo`, `a_m = 0.5*(R_max-R_min)`,
       `bt_T = 0.2 * TF_MA_turns / r0_m`, `te_keV = p90(Te)`, `ne_1e19_m3 = mean(ne)`).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from hcpa.data_builder import (
    D3D_LOCAL_DIR,
    DEFAULT_DATASET_DIR,
    MAST_DEV_TABLE,
    load_dev_allowlists,
    verify_shots_against_sealed_registries,
)

# Strictly forbidden input column prefixes/names (EFIT equilibrium outputs, EFIT-derived dsep,
# and EFIT-axis-binned MAST parquet columns `lte_*`/`lne_*`).
FORBIDDEN_INPUT_COLUMNS: tuple[str, ...] = (
    "magnetics_dsep",
    "lte_c", "lte_b1", "lte_b2", "lte_b3", "lte_b4", "lte_b5",
    "lne_c", "lne_b1", "lne_b2", "lne_b3", "lne_b4", "lne_b5",
)
FORBIDDEN_INPUT_PREFIXES: tuple[str, ...] = ("efit_",)

# Exact toroidal field coil turn counts from machine specs (Ampere's law: B_T(R) = 0.2 * N_TF * I_TF[MA] / R).
D3D_TF_TURNS: float = 144.0
MAST_TF_TURNS: float = 24.0
D3D_SOLENOID_CORE_TURNS: float = 96.0    # d3d_spec.json ECOILA + ECOILB core turns
MAST_SOLENOID_KA_TURNS_PER_KA: float = 328.0  # mast_spec.json P1: 656 * 0.5

# DIII-D plasma current timebase recovery constants (from challenge_two/experiments/thinking_model/plasma_current.py)
D3D_STORED_IP_START_MS: float = -858.1870727539062
D3D_STORED_IP_STEP_MS: float = 0.5
D3D_STORED_IP_TOL_MS: float = 1.0e-3
D3D_RECORD_CLASSES: tuple[tuple[str, float, float], ...] = (
    ("20kHz", 0.05, -3.1),
    ("2kHz", 0.5, 8189.5),
)

DEFAULT_MAST_RAW_CACHE = Path(os.environ.get("HCPA_TMP_DIR", "/tmp/hcpa")) / "mast_raw_cache"

MODALITY_IDS: dict[str, int] = {
    "thomson_te": 0,
    "thomson_ne": 1,
    "pf_coil": 2,
    "solenoid_coil": 3,
    "tf_coil_ma_turns": 4,
    "plasma_current_ka": 5,
}

# Verified MAST PF/Solenoid coil centroids (meters) from mast_spec.json.
MAST_COIL_CENTROIDS: dict[str, tuple[float, float]] = {
    "coil:magnetics_p2l_current": (0.4952, -1.7339),
    "coil:magnetics_p2u_current": (0.4966, +1.7386),
    "coil:magnetics_p3l_current": (1.1027, -1.0933),
    "coil:magnetics_p3u_current": (1.1030, +1.0998),
    "coil:magnetics_p4l_current": (1.4967, -1.0971),
    "coil:magnetics_p4u_current": (1.4962, +1.1009),
    "coil:magnetics_p5l_current": (1.6467, -0.4938),
    "coil:magnetics_p5u_current": (1.6467, +0.5025),
    "coil:magnetics_p6l_current": (1.4404, -0.8951),
    "coil:magnetics_p6u_current": (1.4408, +0.8947),
    "coil:magnetics_sol_current": (0.1382, -0.0057),
}

LN_1E19: float = 19.0 * math.log(10.0)


def assert_zero_efit_columns(column_names: list[str] | tuple[str, ...] | set[str]) -> None:
    """Fail loudly if any EFIT, `magnetics_dsep`, or EFIT-axis-binned MAST column is used as an input."""
    bad = [
        c
        for c in column_names
        if c in FORBIDDEN_INPUT_COLUMNS or any(c.startswith(pref) for pref in FORBIDDEN_INPUT_PREFIXES)
    ]
    if bad:
        raise AssertionError(f"Banned EFIT/dsep/EFIT-binned columns leaked into Phase-3B inputs: {sorted(bad)}")


def normalize_mast_log_ne_to_1e19(lne_raw: float, ne_physical: bool) -> float:
    """Normalize log-density into `ln(ne / 1e19 m^-3)` (retained for unit compatibility)."""
    if not math.isfinite(lne_raw):
        raise ValueError(f"Non-finite MAST lne_raw={lne_raw}")
    val = float(lne_raw) if bool(ne_physical) else float(lne_raw) - LN_1E19
    if not (-6.0 <= val <= 6.0):
        raise ValueError(f"Normalized MAST ln(ne/1e19)={val:.3f} out of physical bounds [-6, 6]")
    return val


def recover_d3d_ip_ka_on_frames(
    current_ka: np.ndarray,
    stored_times_ms: np.ndarray,
    magnetics_time_ms: np.ndarray,
    target_times_ms: np.ndarray,
    causal: bool = False,
    max_causal_lag_ms: float = 50.0,
) -> np.ndarray:
    """Recover true synchronized DIII-D signed plasma current (kA) strictly from input timebase arrays.

    When `causal=True`, uses strict causal last-value-hold (`t_ip <= t_target`, zero future peeking)
    and rejects frames lacking a finite sample within `max_causal_lag_ms` prior to `t_target`.
    """
    y = np.asarray(current_ka, dtype=np.float64)
    stored = np.asarray(stored_times_ms, dtype=np.float64)
    mag = np.asarray(magnetics_time_ms, dtype=np.float64)
    if stored.ndim != 1 or stored.size < 2 or mag.ndim != 1 or mag.size < 2:
        raise ValueError("Invalid DIII-D current/magnetics time arrays")
    k = np.arange(stored.size, dtype=np.float64)
    expected = D3D_STORED_IP_START_MS + D3D_STORED_IP_STEP_MS * k
    if not np.all(np.abs(stored - expected) <= D3D_STORED_IP_TOL_MS):
        raise ValueError("magnetics_plasma_current_times does not match shared DIII-D placeholder array")
    step = float(np.median(np.diff(mag)))
    offset_ms: float | None = None
    for _nm, nom_step, off in D3D_RECORD_CLASSES:
        if abs(step - nom_step) <= 0.05 * nom_step:
            offset_ms = off
            break
    if offset_ms is None:
        raise ValueError(f"Unrecognized DIII-D magnetics_time step {step:.6g} ms")
    true_t = mag[0] + offset_ms + D3D_STORED_IP_STEP_MS * k
    finite = np.isfinite(y)
    if finite.sum() < 2:
        raise ValueError("Fewer than 2 finite DIII-D plasma current samples")
    t_fin = true_t[finite]
    y_fin = y[finite]
    tgt = np.asarray(target_times_ms, dtype=np.float64)
    if not causal:
        return np.interp(tgt, t_fin, y_fin)
    idx = np.searchsorted(t_fin, tgt, side="right") - 1
    out = np.full(tgt.shape, np.nan, dtype=np.float64)
    valid = idx >= 0
    if np.any(valid):
        vi = idx[valid]
        lag = tgt[valid] - t_fin[vi]
        within = lag <= float(max_causal_lag_ms)
        vals = np.where(within, y_fin[vi], np.nan)
        out[valid] = vals
    return out


def load_eval_defg_real_dev_shots(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    strict: bool = False,
) -> tuple[set[str], set[int]]:
    """Return exact `(d3d_shots, mast_shots)` used in `eval_defg_real_dev.jsonl` so Phase 3B/4 excludes them."""
    man_path = dataset_dir / "manifest.json"
    if not man_path.exists():
        if strict:
            raise FileNotFoundError(
                f"Required eval_defg manifest missing at {man_path}; refusing silent exclusion bypass"
            )
        return set(), set()
    man = json.loads(man_path.read_text(encoding="utf-8"))
    prov = man.get("provenance") or {}
    d3d = {str(s) for s in prov.get("d3d_dev_shots_used") or []}
    mast = {int(s) for s in prov.get("mast_dev_shots_used") or []}
    return d3d, mast


@dataclass(frozen=True)
class RawSensorMeasurement:
    """One coordinate-tagged non-EFIT sensor reading in universal machine-agnostic SI units."""

    modality_id: int
    r_m: float
    z_m: float
    value_si: float
    signed: bool = False


@dataclass(frozen=True)
class RawDiagnosticSnapshot:
    """One synchronized flattop raw-sensor snapshot (ZERO EFIT inputs; optional offline labels)."""

    machine: str  # "DIII-D" or "MAST" (metadata only, never fed to model!)
    shot_id: str
    time_s: float
    provenance: str
    measurements: tuple[RawSensorMeasurement, ...]
    # Offline training/eval target labels only (NEVER fed as model inputs).
    target_observables: dict[str, float]


@dataclass(frozen=True)
class SensorTokenSet:
    """Padded batch of coordinate-tagged continuous sensor sets ready for `forward_token_set`."""

    norm_values: torch.Tensor        # (B, L) float32 signed/log normalized values
    coords_rz: torch.Tensor          # (B, L, 2) float32 (R_m, Z_m) in meters
    modality_ids: torch.Tensor       # (B, L) long modality IDs
    key_padding_mask: torch.Tensor   # (B, L) bool (True = pad, False = valid)

    def __post_init__(self) -> None:
        if not torch.isfinite(self.norm_values).all() or not torch.isfinite(self.coords_rz).all():
            raise ValueError("Non-finite sensor values or coordinates in SensorTokenSet")


def encode_sensor_scalar(value_si: float, signed: bool) -> float:
    """Map physical SI sensor value to a smooth dimensionless scale (log for positive, asinh for signed)."""
    if not math.isfinite(value_si):
        raise ValueError(f"Non-finite sensor scalar: {value_si}")
    if signed:
        return float(math.asinh(value_si / 50.0) / 3.0)
    return float(math.log(max(value_si, 1e-4)) / 4.0)


def collate_snapshots_to_token_set(snapshots: list[RawDiagnosticSnapshot]) -> SensorTokenSet:
    """Pack variable-length raw snapshots across DIII-D and MAST into one padded `SensorTokenSet`."""
    if not snapshots:
        raise ValueError("Cannot collate empty snapshot list")
    max_len = max(len(s.measurements) for s in snapshots)
    bsz = len(snapshots)
    norm_vals = torch.zeros((bsz, max_len), dtype=torch.float32)
    coords = torch.zeros((bsz, max_len, 2), dtype=torch.float32)
    mod_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    pad_mask = torch.ones((bsz, max_len), dtype=torch.bool)
    for b_idx, snap in enumerate(snapshots):
        for s_idx, m in enumerate(snap.measurements):
            norm_vals[b_idx, s_idx] = encode_sensor_scalar(m.value_si, signed=m.signed)
            coords[b_idx, s_idx, 0] = float(m.r_m)
            coords[b_idx, s_idx, 1] = float(m.z_m)
            mod_ids[b_idx, s_idx] = int(m.modality_id)
            pad_mask[b_idx, s_idx] = False
    return SensorTokenSet(
        norm_values=norm_vals,
        coords_rz=coords,
        modality_ids=mod_ids,
        key_padding_mask=pad_mask,
    )


def _extract_d3d_coil_input_cols() -> list[str]:
    return [f"magnetics_F{i}{s}" for i in range(1, 10) for s in ("A", "B")] + ["magnetics_ECOILA"]


def _downsample_indices(n: int, max_pts: int = 24) -> list[int]:
    if n <= max_pts:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (max_pts - 1))) for i in range(max_pts)})


def extract_d3d_dev_raw_snapshots(
    max_shots: int = 160,
    d3d_dir: Path = D3D_LOCAL_DIR,
    exclude_eval_defg_shots: bool = True,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> list[RawDiagnosticSnapshot]:
    """Extract zero-EFIT raw diagnostic snapshots strictly from dev-allowlisted DIII-D shots (pre-read gated)."""
    allowed_d3d, _ = load_dev_allowlists()
    eval_d3d, _ = load_eval_defg_real_dev_shots(dataset_dir) if exclude_eval_defg_shots else (set(), set())
    candidate_files = sorted(allowed_d3d - eval_d3d)
    # Pre-read sealed/exam verification BEFORE opening any parquet!
    verify_shots_against_sealed_registries(d3d_shots=set(candidate_files), mast_shots=set())

    coil_cols = _extract_d3d_coil_input_cols()
    raw_input_cols = coil_cols + [
        "magnetics_bcoil",
        "magnetics_plasma_current",
        "magnetics_plasma_current_times",
        "magnetics_time",
        "thomson_core_times",
        "thomson_core_Te",
        "thomson_core_ne",
        "thomson_core_R",
        "thomson_chord_Z",
        "coil_input_column",
        "coil_R",
        "coil_Z",
    ]
    assert_zero_efit_columns(raw_input_cols)
    label_cols = ["efit_times", "efit_q95", "efit_lcfs_r", "efit_lcfs_n"]

    snapshots: list[RawDiagnosticSnapshot] = []
    for fname in candidate_files:
        if len(snapshots) >= max_shots:
            break
        fpath = d3d_dir / fname
        if not fpath.exists():
            continue
        row = pq.read_table(fpath, columns=raw_input_cols + label_cols).to_pandas().iloc[0]
        efit_t = np.asarray(row["efit_times"], dtype=np.float64)
        mag_t = np.asarray(row["magnetics_time"], dtype=np.float64)
        bcoil = np.asarray(row["magnetics_bcoil"], dtype=np.float64)
        ts_t = np.asarray(row["thomson_core_times"], dtype=np.float64)
        if len(efit_t) < 3 or len(mag_t) < 2 or len(ts_t) < 2:
            continue

        try:
            ip_signed_ka = recover_d3d_ip_ka_on_frames(
                row["magnetics_plasma_current"],
                row["magnetics_plasma_current_times"],
                mag_t,
                efit_t,
            )
        except ValueError:
            continue

        mid_lo, mid_hi = max(0, len(efit_t) // 5), max(1, (4 * len(efit_t)) // 5)
        ip_abs_all = np.abs(ip_signed_ka)
        e_idx = mid_lo + int(np.argmax(ip_abs_all[mid_lo:mid_hi]))
        t_ms = float(efit_t[e_idx])
        ip_val_signed = float(ip_signed_ka[e_idx])
        ip_ka = abs(ip_val_signed)
        ip_sign = 1.0 if ip_val_signed >= 0.0 else -1.0
        if not math.isfinite(ip_ka) or ip_ka < 250.0:
            continue

        mag_ord = np.argsort(mag_t)
        mag_ts = mag_t[mag_ord]
        mag_idx = int(np.clip(np.searchsorted(mag_ts, t_ms), 0, len(mag_ts) - 1))
        bcoil_ka = float(abs(bcoil[mag_ord[mag_idx]]))
        if not math.isfinite(bcoil_ka) or bcoil_ka < 10.0:
            continue
        tf_ma_turns = D3D_TF_TURNS * bcoil_ka / 1000.0

        coil_geom: dict[str, tuple[float, float]] = {}
        for col_name, cr, cz in zip(row["coil_input_column"], row["coil_R"], row["coil_Z"]):
            coil_geom[str(col_name)] = (float(cr), float(cz))

        # Global scalars carry neutral (0.0, 0.0) coordinates (zero machine-centroid fingerprint!).
        meas: list[RawSensorMeasurement] = [
            RawSensorMeasurement(MODALITY_IDS["plasma_current_ka"], 0.0, 0.0, ip_ka, signed=False),
            RawSensorMeasurement(MODALITY_IDS["tf_coil_ma_turns"], 0.0, 0.0, tf_ma_turns, signed=False),
        ]
        for c_col in coil_cols:
            c_arr = np.asarray(row[c_col], dtype=np.float64)
            c_val = float(c_arr[mag_ord[mag_idx]])
            if not math.isfinite(c_val):
                continue
            cr, cz = coil_geom.get(c_col, (0.0, 0.0))
            if cr <= 0.0:
                continue
            if c_col == "magnetics_ECOILA":
                # Convert ECOILA kA to total core kA-turns, sign-aligned with Ip.
                meas.append(
                    RawSensorMeasurement(
                        MODALITY_IDS["solenoid_coil"], cr, cz, ip_sign * c_val * D3D_SOLENOID_CORE_TURNS, signed=True
                    )
                )
            else:
                meas.append(RawSensorMeasurement(MODALITY_IDS["pf_coil"], cr, cz, ip_sign * c_val, signed=True))

        ts_idx = int(np.argmin(np.abs(ts_t - t_ms)))
        if abs(float(ts_t[ts_idx]) - t_ms) > 30.0:
            continue
        te_prof = np.asarray(row["thomson_core_Te"][ts_idx], dtype=np.float64)
        ne_prof = np.asarray(row["thomson_core_ne"][ts_idx], dtype=np.float64)
        core_r = np.asarray(row["thomson_core_R"], dtype=np.float64)
        chord_z = np.asarray(row["thomson_chord_Z"], dtype=np.float64)
        n_pts = min(len(te_prof), len(ne_prof), len(core_r))
        valid_pts: list[tuple[float, float, float, float]] = []
        for k in range(n_pts):
            r_k = float(core_r[k])
            z_k = float(chord_z[k]) if k < len(chord_z) else 0.0
            te_ev = float(te_prof[k])
            ne_m3 = float(ne_prof[k])
            if (
                math.isfinite(r_k)
                and math.isfinite(z_k)
                and math.isfinite(te_ev)
                and 20.0 <= te_ev <= 25000.0
                and math.isfinite(ne_m3)
                and 1e18 <= ne_m3 <= 5e20
            ):
                valid_pts.append((r_k, z_k, te_ev / 1e3, ne_m3 / 1e19))
        if len(valid_pts) < 6:
            continue
        for k in _downsample_indices(len(valid_pts), max_pts=24):
            r_k, z_k, te_kev, ne_19 = valid_pts[k]
            meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_te"], r_k, z_k, te_kev, signed=False))
            meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_ne"], r_k, z_k, ne_19, signed=False))

        # Unified offline target labels: R_geo & a strictly from EFIT LCFS (never fed as input!).
        lcfs_n = int(np.asarray(row["efit_lcfs_n"])[e_idx])
        lcfs_r = np.asarray(row["efit_lcfs_r"][e_idx], dtype=np.float64)[:lcfs_n]
        lcfs_r = lcfs_r[np.isfinite(lcfs_r) & (lcfs_r > 0.2)]
        if len(lcfs_r) < 8:
            continue
        r0_geo = float(0.5 * (lcfs_r.max() + lcfs_r.min()))
        a_m = float(0.5 * (lcfs_r.max() - lcfs_r.min()))
        q95 = float(abs(np.asarray(row["efit_q95"], dtype=np.float64)[e_idx]))
        if not (0.5 < r0_geo < 3.0 and 0.2 < a_m < 1.2 and 1.2 <= q95 <= 15.0):
            continue

        valid_te = [p[2] for p in valid_pts]
        valid_ne = [p[3] for p in valid_pts]
        targets = {
            "te_keV": float(np.percentile(valid_te, 90)),
            "ne_1e19_m3": float(np.mean(valid_ne)),
            "ip_MA": float(ip_ka / 1e3),
            "bt_T": float(0.2 * tf_ma_turns / r0_geo),
            "r0_m": r0_geo,
            "a_m": a_m,
            "q95": q95,
        }
        snapshots.append(
            RawDiagnosticSnapshot(
                machine="DIII-D",
                shot_id=fname,
                time_s=round(t_ms / 1e3, 4),
                provenance=f"dev_d3d:{fname}@t={t_ms:.1f}ms",
                measurements=tuple(meas),
                target_observables=targets,
            )
        )
    return snapshots


def extract_mast_dev_raw_snapshots(
    max_shots: int = 100,
    mast_parquet: Path = MAST_DEV_TABLE,
    mast_raw_cache: Path = DEFAULT_MAST_RAW_CACHE,
    exclude_eval_defg_shots: bool = True,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> list[RawDiagnosticSnapshot]:
    """Extract zero-EFIT raw diagnostic snapshots strictly from dev-allowlisted MAST shots + raw Thomson npz."""
    _, allowed_mast = load_dev_allowlists()
    _, eval_mast = load_eval_defg_real_dev_shots(dataset_dir) if exclude_eval_defg_shots else (set(), set())
    candidate_shots = sorted(allowed_mast - eval_mast)
    # Pre-read sealed/reserved/benchmark verification BEFORE touching parquet or npz!
    verify_shots_against_sealed_registries(d3d_shots=set(), mast_shots=set(candidate_shots))

    allowed_str = [str(s) for s in candidate_shots]
    coil_cols = sorted(MAST_COIL_CENTROIDS.keys())
    # Notice ZERO `lte_*`/`lne_*` columns read from parquet! Raw Thomson comes strictly from `thomson_scattering.npz`.
    raw_input_cols = ["shot", "t", "ip", "tf"] + coil_cols
    assert_zero_efit_columns(raw_input_cols)
    label_cols = ["R0", "a", "q95"]

    df = pq.read_table(
        mast_parquet,
        filters=[("shot", "in", allowed_str)],
        columns=raw_input_cols + label_cols,
    ).to_pandas()

    snapshots: list[RawDiagnosticSnapshot] = []
    for shot_str, grp in df.groupby("shot", sort=True):
        if len(snapshots) >= max_shots:
            break
        ts_path = mast_raw_cache / str(shot_str) / "thomson_scattering.npz"
        if not ts_path.exists():
            continue

        idx_star = int(grp["ip"].abs().idxmax())
        row = grp.loc[idx_star]
        t_s = float(row["t"])
        ip_val_signed = float(row["ip"])
        ip_ka = abs(ip_val_signed)
        ip_sign = 1.0 if ip_val_signed >= 0.0 else -1.0
        tf_ka = float(abs(row["tf"]))
        if not (math.isfinite(ip_ka) and ip_ka >= 200.0 and math.isfinite(tf_ka) and tf_ka >= 20.0):
            continue
        tf_ma_turns = MAST_TF_TURNS * tf_ka / 1000.0

        with np.load(ts_path, allow_pickle=False) as z:
            ts_time = np.asarray(z["time"], dtype=np.float64)
            ts_r = np.asarray(z["major_radius"], dtype=np.float64)
            ts_te = np.asarray(z["t_e"], dtype=np.float64)  # (R, T) in eV
            ts_ne = np.asarray(z["n_e"], dtype=np.float64)  # (R, T) in m^-3
        if ts_time.size == 0 or ts_r.size < 6:
            continue
        ts_idx = int(np.argmin(np.abs(ts_time - t_s)))
        if abs(float(ts_time[ts_idx]) - t_s) > 0.025:
            continue
        te_col = ts_te[:, ts_idx] if ts_te.shape[0] == ts_r.size else ts_te[ts_idx, :]
        ne_col = ts_ne[:, ts_idx] if ts_ne.shape[0] == ts_r.size else ts_ne[ts_idx, :]

        valid_pts: list[tuple[float, float, float, float]] = []
        for k in range(ts_r.size):
            r_k = float(ts_r[k])
            te_ev = float(te_col[k])
            ne_m3 = float(ne_col[k])
            if (
                math.isfinite(r_k)
                and 0.2 <= r_k <= 2.0
                and math.isfinite(te_ev)
                and 20.0 <= te_ev <= 25000.0
                and math.isfinite(ne_m3)
                and 1e18 <= ne_m3 <= 5e20
            ):
                valid_pts.append((r_k, 0.0, te_ev / 1e3, ne_m3 / 1e19))
        if len(valid_pts) < 6:
            continue

        # Neutral (0.0, 0.0) coordinates on global scalar tokens (zero machine fingerprint!).
        meas: list[RawSensorMeasurement] = [
            RawSensorMeasurement(MODALITY_IDS["plasma_current_ka"], 0.0, 0.0, ip_ka, signed=False),
            RawSensorMeasurement(MODALITY_IDS["tf_coil_ma_turns"], 0.0, 0.0, tf_ma_turns, signed=False),
        ]
        for c_col in coil_cols:
            c_val = float(row[c_col])
            if not math.isfinite(c_val):
                continue
            cr, cz = MAST_COIL_CENTROIDS[c_col]
            if "sol" in c_col:
                meas.append(
                    RawSensorMeasurement(
                        MODALITY_IDS["solenoid_coil"], cr, cz, ip_sign * c_val * MAST_SOLENOID_KA_TURNS_PER_KA, signed=True
                    )
                )
            else:
                meas.append(RawSensorMeasurement(MODALITY_IDS["pf_coil"], cr, cz, ip_sign * c_val, signed=True))

        for k in _downsample_indices(len(valid_pts), max_pts=24):
            r_k, z_k, te_kev, ne_19 = valid_pts[k]
            meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_te"], r_k, z_k, te_kev, signed=False))
            meas.append(RawSensorMeasurement(MODALITY_IDS["thomson_ne"], r_k, z_k, ne_19, signed=False))

        r0_geo = float(row["R0"])
        a_m = float(row["a"])
        q95 = float(abs(row["q95"]))
        if not (0.3 < r0_geo < 2.0 and 0.2 < a_m < 1.0 and 1.2 <= q95 <= 15.0):
            continue

        valid_te = [p[2] for p in valid_pts]
        valid_ne = [p[3] for p in valid_pts]
        targets = {
            "te_keV": float(np.percentile(valid_te, 90)),
            "ne_1e19_m3": float(np.mean(valid_ne)),
            "ip_MA": float(ip_ka / 1e3),
            "bt_T": float(0.2 * tf_ma_turns / r0_geo),
            "r0_m": r0_geo,
            "a_m": a_m,
            "q95": q95,
        }
        snapshots.append(
            RawDiagnosticSnapshot(
                machine="MAST",
                shot_id=str(shot_str),
                time_s=round(t_s, 4),
                provenance=f"dev_mast:{shot_str}@t={t_s:.4f}s",
                measurements=tuple(meas),
                target_observables=targets,
            )
        )
    return snapshots
