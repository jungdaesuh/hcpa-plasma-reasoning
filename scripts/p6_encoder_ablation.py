#!/usr/bin/env python3
"""Self-contained Phase 6 encoder-only ablation sweep for Colab L4 (<= 1h).

Tests exact hypothesis: P5's mast_val r0_m/a_m/bt_T collapse and cross_val U4/U6
drop came from replacing (r0_phys, a_phys, bt_phys) with biased (r_mag, a_mag, bt_mag)
in compute_zero_param_physics_anchor_vec / extract_combined_phys_vector / token
normalization and/or masking Thomson spatial coordinates (`te_rank`).

Dev splits only (`d3d_val`, `mast_val`, `cross_val`). Zero blind splits, zero LM
weights, zero repo edits.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

# Resolve repository root cleanly so the script runs from any working directory.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "hcpa").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hcpa.quark_runtime import seed_all_rngs  # noqa: E402
from hcpa.stage3b_data import MODALITY_IDS, encode_sensor_scalar  # noqa: E402
from hcpa.stage4_data import PAST_MODALITY_IDS  # noqa: E402
from hcpa.stage4_v2_data import (  # noqa: E402
    AXIS_REALEXP_TASKS,
    V2_PHYS_INVARIANT_KEYS,
    load_jsonl,
    score_v2_predictions,
)
from hcpa.stage4_v2_runner import (  # noqa: E402
    _PURE_PHYSICS_ANCHOR,
    ChannelTaggedPlasmaEncoder,
    V2EncoderConfig,
    V2PairBatch,
    _encode_obs_target_vec,
    _encode_obs_valid_mask,
    _load_verified_synth_states,
    _masked_smooth_l1,
    _sample_synth_pair_record,
    _thomson_te_rank_map,
    compute_equivariant_obs_targets,
    compute_true_observables_ex,
    compute_zero_param_physics_anchor_vec,
    get_observable_channels,
    sample_buckingham_dim_shift,
)
from hcpa.stage6_maxwell_physics import (  # noqa: E402
    compute_maxwell_2d_legendre_features,
    compute_maxwell_2d_v3_features,
    compute_v3_physics_anchors,
    extract_combined_phys_vector,
    maxwell_feature_dim,
)

DEV_SPLITS: tuple[str, ...] = ("d3d_val", "mast_val", "cross_val")
TS_CUR_MODS = frozenset({MODALITY_IDS["thomson_te"], MODALITY_IDS["thomson_ne"]})
TS_PAST_MODS = frozenset({PAST_MODALITY_IDS["prev_thomson_te"], PAST_MODALITY_IDS["prev_thomson_ne"]})
ORACLE_EVAL_AXES = frozenset({"U_eq", "ProfileMorph", "U_pde"})
GEOM_LOSS_KEYS = frozenset({"r0_m", "a_m", "kappa", "delta"})


@dataclass(frozen=True)
class SweepArmConfig:
    name: str
    maxwell_mode: str  # "v1" | "v3"
    anchor_mode: str   # "p5_rmag" | "phys_decoupled"
    ts_coord_mode: str # "raw" | "te_rank" | "radial_te_rank"
    include_virial: bool
    split_signed_slots: bool
    mask_real_shaping: bool
    synth_file: str
    prewarm_steps: int
    geom_weight: float
    use_cosine: bool

    def feature_key(self) -> tuple[str, str, str, bool]:
        return (self.maxwell_mode, self.anchor_mode, self.ts_coord_mode, self.include_virial)


ARMS: tuple[SweepArmConfig, ...] = (
    SweepArmConfig("A0a_p2b2_v1_14ch_h2400", "v1", "phys_decoupled", "raw", False, False, False, "synth_hybrid_2400.jsonl", 400, 1.0, False),
    SweepArmConfig("A0b_v1_14ch_stv2", "v1", "phys_decoupled", "raw", False, False, False, "synth_hybrid_st_v2_3600.jsonl", 400, 1.0, False),
    SweepArmConfig("A1_p5_v3_16ch_bug", "v3", "p5_rmag", "te_rank", True, True, False, "synth_hybrid_st_v2_3600.jsonl", 400, 1.0, False),
    SweepArmConfig("A2_v3_16ch_decoupled_terank", "v3", "phys_decoupled", "te_rank", True, True, False, "synth_hybrid_st_v2_3600.jsonl", 400, 1.0, False),
    SweepArmConfig("A3_v3_16ch_decoupled_rawts", "v3", "phys_decoupled", "raw", True, True, False, "synth_hybrid_st_v2_3600.jsonl", 400, 1.0, False),
    SweepArmConfig("A4_v3_16ch_decoupled_radialts", "v3", "phys_decoupled", "radial_te_rank", True, True, False, "synth_hybrid_st_v2_3600.jsonl", 400, 1.0, False),
    SweepArmConfig("A5_v1_16ch_virial_rawts", "v1", "phys_decoupled", "raw", True, True, False, "synth_hybrid_st_v2_3600.jsonl", 400, 1.0, False),
    SweepArmConfig("A6_v3_16ch_rawts_800w2", "v3", "phys_decoupled", "raw", True, True, False, "synth_hybrid_st_v2_3600.jsonl", 800, 2.0, True),
    SweepArmConfig("A7_v3_16ch_rawts_zeroshape", "v3", "phys_decoupled", "raw", True, True, True, "synth_hybrid_st_v2_3600.jsonl", 400, 1.0, False),
)


def compute_state_features(
    state: dict[str, Any],
    *,
    maxwell_mode: str,
    anchor_mode: str,
    ts_coord_mode: str,
    include_virial: bool,
) -> dict[str, Any]:
    """Compute per-state cached tensors `(vals, coords, mods, phys, anc)` for any P6 arm config."""
    use_v1 = maxwell_mode == "v1"
    use_v3 = maxwell_mode == "v3"
    pd = state["input_physics"]

    if anchor_mode == "p5_rmag":
        anch = compute_v3_physics_anchors(state) if (use_v3 or include_virial) else None
        r0 = max(float(anch["r_mag"]), 1e-4) if anch is not None else max(float(pd.get("r0_phys", 1.5)), 0.25)
        a = max(float(anch["a_mag"]), 1e-4 * r0) if anch is not None else max(float(pd.get("a_phys", 0.5)), 0.15)
        phys_vec = extract_combined_phys_vector(state, use_maxwell_2d=use_v1, use_maxwell_2d_v3=use_v3)
        anc_list = compute_zero_param_physics_anchor_vec(
            state, include_shaping=True, include_virial=include_virial, use_maxwell_2d_v3=use_v3
        )
    elif anchor_mode == "phys_decoupled":
        # Keep pure-physics (r0_phys, a_phys, bt_phys, q95_phys) & unmutated input_physics!
        r0 = max(float(pd.get("r0_phys", 1.5)), 0.25)
        a = max(float(pd.get("a_phys", 0.5)), 0.15)
        base = np.array(
            [
                float(math.asinh(float(pd.get(k, 0.0)))) if math.isfinite(float(pd.get(k, 0.0))) else 0.0
                for k in V2_PHYS_INVARIANT_KEYS
            ],
            dtype=np.float32,
        )
        if use_v3:
            mx_vec = compute_maxwell_2d_v3_features(state)
        elif use_v1:
            mx_vec = compute_maxwell_2d_legendre_features(state)
        else:
            mx_vec = np.zeros((0,), dtype=np.float32)
        phys_vec = np.concatenate([base, mx_vec], axis=0)

        # Build 14/16 anchor keeping pure_physics (r0, a, bt, q95) + optional v3 kappa_nat & virial/sol_norm.
        obs_anc = dict(_PURE_PHYSICS_ANCHOR.predict_observables(state))
        anch_v3 = compute_v3_physics_anchors(state) if (use_v3 or include_virial) else None
        obs_anc["kappa"] = float(anch_v3["kappa_nat"]) if (use_v3 and anch_v3 is not None) else 1.70
        obs_anc["delta"] = 0.0
        if include_virial and anch_v3 is not None:
            obs_anc["li_virial"] = float(anch_v3["li_virial_est"])
            obs_anc["sol_norm"] = float(anch_v3["sol_norm"])
        chans = get_observable_channels(include_shaping=True, include_virial=include_virial)
        anc_list = [
            float(math.asinh(float(obs_anc[k]))) if is_s else float(math.log(max(float(obs_anc[k]), 1e-4)))
            for k, _sym, is_s in chans
        ]
    else:
        raise ValueError(f"Unknown anchor_mode={anchor_mode!r}")

    tl = state["raw_tokens"]
    L = max(len(tl), 1)
    vals = torch.zeros((L,), dtype=torch.float32)
    coords = torch.zeros((L, 2), dtype=torch.float32)
    mods = torch.zeros((L,), dtype=torch.long)

    use_ranks = ts_coord_mode in ("te_rank", "radial_te_rank")
    cur_ranks = _thomson_te_rank_map(tl, MODALITY_IDS["thomson_te"]) if use_ranks else {}
    past_ranks = _thomson_te_rank_map(tl, PAST_MODALITY_IDS["prev_thomson_te"]) if use_ranks else {}

    for j, tok in enumerate(tl):
        mod_id = min(int(tok[0]), 11)
        r_m, z_m, v_si, is_signed = float(tok[1]), float(tok[2]), float(tok[3]), bool(tok[4] > 0.5)
        vals[j] = encode_sensor_scalar(v_si, signed=is_signed)
        is_ts_cur = mod_id in TS_CUR_MODS
        is_ts_past = mod_id in TS_PAST_MODS
        if ts_coord_mode == "te_rank" and (is_ts_cur or is_ts_past):
            rmap = cur_ranks if is_ts_cur else past_ranks
            coords[j, 0] = float(rmap.get((r_m, z_m), 0.5))
            coords[j, 1] = 0.0
        elif ts_coord_mode == "radial_te_rank" and (is_ts_cur or is_ts_past):
            rmap = cur_ranks if is_ts_cur else past_ranks
            rho_geom = math.hypot(r_m - r0, z_m) / max(a, 1e-6) if r_m > 0.0 else 0.0
            coords[j, 0] = float(np.clip(rho_geom, 0.0, 4.0))
            coords[j, 1] = float(rmap.get((r_m, z_m), 0.5))
        elif r_m > 0.0:
            coords[j, 0] = float(np.clip((r_m - r0) / max(a, 1e-6), -4.0, 4.0))
            coords[j, 1] = float(np.clip(z_m / max(a, 1e-6), -4.0, 4.0))
        mods[j] = mod_id

    return {
        "n_tok": len(tl),
        "vals": vals,
        "coords": coords,
        "mods": mods,
        "phys": torch.from_numpy(phys_vec.astype(np.float32)),
        "anc": torch.tensor(anc_list, dtype=torch.float32),
    }


def collate_from_cache(
    records: list[dict[str, Any]],
    feat_cache: dict[str, dict[str, Any]],
) -> V2PairBatch:
    """Collate `(x, y)` pair batch directly from precomputed state features."""
    def _pack(side_key: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sids = [str(r[side_key]["state_id"]) for r in records]
        fs = [feat_cache[sid] for sid in sids]
        bsz = len(fs)
        max_len = max(max(f["vals"].shape[0] for f in fs), 1)
        vals = torch.zeros((bsz, max_len), dtype=torch.float32)
        coords = torch.zeros((bsz, max_len, 2), dtype=torch.float32)
        mods = torch.zeros((bsz, max_len), dtype=torch.long)
        pad = torch.ones((bsz, max_len), dtype=torch.bool)
        for b, f in enumerate(fs):
            n = f["vals"].shape[0]
            vals[b, :n] = f["vals"]
            coords[b, :n] = f["coords"]
            mods[b, :n] = f["mods"]
            pad[b, :f["n_tok"]] = False
        phys = torch.stack([f["phys"] for f in fs], dim=0)
        anc = torch.stack([f["anc"] for f in fs], dim=0)
        return vals, coords, mods, pad, phys, anc

    xv, xc, xm, xp, xph, xan = _pack("state_x")
    yv, yc, ym, yp, yph, yan = _pack("state_y")
    return V2PairBatch(xv, xc, xm, xp, xph, yv, yc, ym, yp, yph, xan, yan)


def oracle_predict_analytical_ratio(
    task_id: str,
    ratios_yx: dict[str, float],
    signed_x: dict[str, float],
    signed_y: dict[str, float],
) -> str:
    """Exact Oracle-Role-B analytical decision from dimensionless `Y/X` ratios & signed channels."""
    def r(k: str) -> float:
        return max(float(ratios_yx[k]), 1e-6)

    if task_id == "U1_tau_R":
        score_yx = (r("a_m") ** 2.0) * (r("te_p90") ** 1.5)
    elif task_id == "U2_alfven":
        score_yx = r("bt_T") / math.sqrt(r("ne_mean"))
    elif task_id == "U3_greenwald":
        score_yx = r("ne_mean") * (r("a_m") ** 2.0) / r("ip_MA")
    elif task_id == "U4_beta_te":
        score_yx = r("pe_mean") / (r("bt_T") ** 2.0)
    elif task_id == "U5_collisionality":
        score_yx = r("q95") * (r("r0_m") ** 2.5) * (r("a_m") ** -1.5) * r("ne_mean") / (r("te_p90") ** 2.0)
    elif task_id == "U6_lundquist":
        score_yx = r("a_m") * r("bt_T") * (r("te_p90") ** 1.5) / math.sqrt(r("ne_mean"))
    elif task_id == "P1_profile_Wth":
        score_yx = r("pe_mean") * r("r0_m") * (r("a_m") ** 2.0)
    elif task_id == "T4_kappa_unseen":
        score_yx = r("kappa")
    elif task_id == "T5_delta_unseen":
        return "Y" if float(signed_y["delta"]) > float(signed_x["delta"]) else "X"
    else:
        raise ValueError(f"Unsupported oracle task {task_id!r}")
    return "Y" if score_yx > 1.0 else "X"


def verify_oracle_on_ground_truth(dev_records: dict[str, list[dict[str, Any]]]) -> None:
    """Self-test: assert Oracle-Role-B analytical formulas score 100.0% HCPA given true observables."""
    for sp, recs in dev_records.items():
        sub_recs = [r for r in recs if r["axis"] in ORACLE_EVAL_AXES]
        preds = []
        for rec in sub_recs:
            tx = compute_true_observables_ex(rec["state_x"], include_shaping=True, include_virial=False)
            ty = compute_true_observables_ex(rec["state_y"], include_shaping=True, include_virial=False)
            ratios = {k: ty[k] / max(tx[k], 1e-6) for k in tx}
            preds.append(oracle_predict_analytical_ratio(rec["task_id"], ratios, tx, ty))
        st, _ = score_v2_predictions(sub_recs, preds, [False] * len(sub_recs), [1] * len(sub_recs))
        if st["hcpa_hits"] != st["n_pairs"]:
            raise AssertionError(f"Oracle ground-truth self-check FAILED on {sp}: {st['per_axis']}")
    print("ORACLE_SELF_CHECK: PASS (100.0% HCPA on d3d_val, mast_val, cross_val U_eq/ProfileMorph/U_pde)", flush=True)


def run_arm_seed(
    cfg: SweepArmConfig,
    seed: int,
    train_recs: list[dict[str, Any]],
    train_states: list[dict[str, Any]],
    synth_states: list[dict[str, Any]],
    dev_records: dict[str, list[dict[str, Any]]],
    feat_cache: dict[str, dict[str, Any]],
    obs_by_sid: dict[str, dict[str, float]],
    device: torch.device,
) -> dict[str, Any]:
    """Train encoder-only prewarm for `(cfg, seed)` and run full dev evaluation."""
    t0 = time.perf_counter()
    seed_all_rngs(seed)

    mx_dim = maxwell_feature_dim(
        use_maxwell_2d=(cfg.maxwell_mode == "v1"),
        use_maxwell_2d_v3=(cfg.maxwell_mode == "v3"),
    )
    chans = get_observable_channels(include_shaping=True, include_virial=cfg.include_virial)
    n_ch = len(chans)
    n_phys = len(V2_PHYS_INVARIANT_KEYS) + mx_dim

    obs_vecs = np.array(
        [
            _encode_obs_target_vec(obs_by_sid[str(s["state_id"])], include_shaping=True, include_virial=cfg.include_virial)
            for s in train_states
        ],
        dtype=np.float32,
    )
    obs_mu = torch.tensor(obs_vecs.mean(axis=0), dtype=torch.float32, device=device)
    obs_sd = torch.tensor(np.maximum(obs_vecs.std(axis=0), 0.10), dtype=torch.float32, device=device)

    enc_cfg = V2EncoderConfig(
        d_model=4096,
        n_channels=n_ch,
        n_phys_invariants=n_phys,
        slot_style="channel_tagged",
        pair_ratio_mode=True,
        equivariant_ratio_mode=True,
        preserve_signed_mean=True,
        use_maxwell_2d=(cfg.maxwell_mode == "v1"),
        use_maxwell_2d_v3=(cfg.maxwell_mode == "v3"),
        include_shaping_channels=True,
        include_virial_channels=cfg.include_virial,
        split_signed_slots=cfg.split_signed_slots,
        mask_thomson_z_coords=(cfg.ts_coord_mode == "te_rank"),
        equivariant_embed_corrected=True,
    )
    encoder = ChannelTaggedPlasmaEncoder(enc_cfg).to(device=device, dtype=torch.float32)
    # Encoder normalizes lm_embeds RMS to target_embed_rms (default 0.025, matched to Quark).
    # Fit phys_mu / phys_sd directly from our decoupled/p5 cached train + synth features.
    all_train_states = train_states + synth_states
    phys_mat = torch.stack([feat_cache[str(s["state_id"])]["phys"] for s in all_train_states], dim=0).to(device)
    encoder.phys_mu.copy_(phys_mat.mean(dim=0))
    encoder.phys_sd.copy_(phys_mat.std(dim=0, unbiased=False).clamp_min(1e-4))

    ch_weights = torch.tensor(
        [float(cfg.geom_weight) if key in GEOM_LOSS_KEYS else 1.0 for key, _s, _is_s in chans],
        dtype=torch.float32,
        device=device,
    )
    ch_w_xy = torch.stack([ch_weights, ch_weights], dim=1).reshape(-1)  # (2C,)

    rng_p = random.Random(seed)
    t_idx_map = {t: i for i, t in enumerate(AXIS_REALEXP_TASKS)}
    opt = torch.optim.AdamW(encoder.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.prewarm_steps, eta_min=1.5e-4)
        if cfg.use_cosine
        else None
    )

    encoder.train()
    last_obs_l1 = 0.0
    last_aux_acc = 0.0
    for step in range(1, cfg.prewarm_steps + 1):
        mb: list[dict[str, Any]] = []
        for _ in range(32):
            if synth_states and rng_p.random() < 0.50:
                mb.append(_sample_synth_pair_record(synth_states, rng_p))
            else:
                mb.append(train_recs[rng_p.randrange(len(train_recs))])
        pb = collate_from_cache(mb, feat_cache).to(device)
        shifts = [
            sample_buckingham_dim_shift(
                rng_p,
                include_time_scale=True,
                include_shaping=True,
                include_virial=cfg.include_virial,
            )
            if rng_p.random() < 0.65
            else [0.0] * n_ch
            for _ in mb
        ]
        dim_shift_t = torch.tensor(shifts, dtype=torch.float32, device=device)
        _, ox_hat, oy_hat, lm_obs_xy, aux_diff = encoder(pb, dim_shift=dim_shift_t)

        tx_obs = torch.tensor(
            [_encode_obs_target_vec(obs_by_sid[r["state_x"]["state_id"]], include_shaping=True, include_virial=cfg.include_virial) for r in mb],
            dtype=torch.float32,
            device=device,
        )
        ty_obs = torch.tensor(
            [_encode_obs_target_vec(obs_by_sid[r["state_y"]["state_id"]], include_shaping=True, include_virial=cfg.include_virial) for r in mb],
            dtype=torch.float32,
            device=device,
        )
        mx_obs = torch.tensor(
            [_encode_obs_valid_mask(obs_by_sid[r["state_x"]["state_id"]], include_shaping=True, include_virial=cfg.include_virial) for r in mb],
            dtype=torch.float32,
            device=device,
        )
        my_obs = torch.tensor(
            [_encode_obs_valid_mask(obs_by_sid[r["state_y"]["state_id"]], include_shaping=True, include_virial=cfg.include_virial) for r in mb],
            dtype=torch.float32,
            device=device,
        )
        m_pair = mx_obs * my_obs * ch_weights.unsqueeze(0)
        m_xy = torch.stack([mx_obs * my_obs, mx_obs * my_obs], dim=2).reshape(len(mb), -1) * ch_w_xy.unsqueeze(0)
        ratio_tgt, tgt_xy = compute_equivariant_obs_targets(
            tx_obs,
            ty_obs,
            dim_shift=dim_shift_t,
            preserve_signed_mean=True,
            include_shaping=True,
            include_virial=cfg.include_virial,
        )
        obs_loss = _masked_smooth_l1(oy_hat, ratio_tgt, m_pair) + _masked_smooth_l1(lm_obs_xy, tgt_xy, m_xy)
        dw = float(ch_weights[11].item())
        m_dx = mx_obs[:, 11:12] * dw
        if cfg.split_signed_slots and encoder._last_oy_single is not None:
            m_dy = my_obs[:, 11:12] * dw
            if float(m_dx.sum().item()) > 0.0:
                obs_loss = obs_loss + 0.25 * _masked_smooth_l1(ox_hat[:, 11:12], tx_obs[:, 11:12], m_dx)
            if float(m_dy.sum().item()) > 0.0:
                obs_loss = obs_loss + 0.25 * _masked_smooth_l1(encoder._last_oy_single[:, 11:12], ty_obs[:, 11:12], m_dy)
        elif float(m_dx.sum().item()) > 0.0:
            obs_loss = obs_loss + 0.5 * _masked_smooth_l1(ox_hat[:, 11:12], tx_obs[:, 11:12], m_dx)

        real_rows = [idx_r for idx_r, r in enumerate(mb) if r["task_id"] in t_idx_map]
        if real_rows:
            rr_t = torch.tensor(real_rows, dtype=torch.long, device=device)
            t_idxs = torch.tensor([t_idx_map[mb[i]["task_id"]] for i in real_rows], dtype=torch.long, device=device)
            logits = aux_diff.index_select(0, rr_t).gather(1, t_idxs.unsqueeze(1)).squeeze(1)
            lbls = torch.tensor([1.0 if mb[i]["answer"] == "X" else 0.0 for i in real_rows], dtype=torch.float32, device=device)
            aux_loss = F.binary_cross_entropy_with_logits(logits, lbls)
            last_aux_acc_val = float(((logits > 0.0).float() == lbls).float().mean().item())
        else:
            aux_loss = torch.zeros((), dtype=torch.float32, device=device)
            last_aux_acc_val = last_aux_acc

        loss = obs_loss + 0.5 * aux_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()
        if step == cfg.prewarm_steps or step % 50 == 0:
            last_obs_l1 = float(obs_loss.item())
            last_aux_acc = last_aux_acc_val

    # Evaluation on all dev splits (no grad).
    encoder.eval()
    max_equiv_err = 0.0
    split_metrics: dict[str, Any] = {}
    t_idx_eval = {t: i for i, t in enumerate(AXIS_REALEXP_TASKS)}

    with torch.no_grad():
        for sp in DEV_SPLITS:
            recs = dev_records[sp]
            oy_list, lm_list, aux_list = [], [], []
            oy_rev_list = []
            for start in range(0, len(recs), 64):
                chunk = recs[start : start + 64]
                pb = collate_from_cache(chunk, feat_cache).to(device)
                _, _ox, oy, lm_obs_xy, aux_diff = encoder(pb)
                oy_list.append(oy.cpu())
                lm_list.append(lm_obs_xy.cpu())
                aux_list.append(aux_diff.cpu())
                rev_chunk = [{"state_x": r["state_y"], "state_y": r["state_x"]} for r in chunk]
                pb_rev = collate_from_cache(rev_chunk, feat_cache).to(device)
                _, _ox_r, oy_r, _lm_r, _aux_r = encoder(pb_rev)
                oy_rev_list.append(oy_r.cpu())
                err = float((oy.cpu() + oy_r.cpu()).abs().max().item())
                if err > max_equiv_err:
                    max_equiv_err = err

            oy_all = torch.cat(oy_list, dim=0).numpy()
            lm_all = torch.cat(lm_list, dim=0).numpy()
            aux_all = torch.cat(aux_list, dim=0).numpy()

            # Per-channel Spearman & MAE (and cross-machine log-ratio bias)
            chan_stats: dict[str, Any] = {}
            pred_ratios_per_item: list[dict[str, float]] = [{} for _ in recs]
            pred_sx_per_item: list[dict[str, float]] = [{} for _ in recs]
            pred_sy_per_item: list[dict[str, float]] = [{} for _ in recs]
            true_obs_x = [compute_true_observables_ex(r["state_x"], include_shaping=True, include_virial=cfg.include_virial) for r in recs]
            true_obs_y = [compute_true_observables_ex(r["state_y"], include_shaping=True, include_virial=cfg.include_virial) for r in recs]

            for ci, (key, _sym, is_s) in enumerate(chans):
                pv, tv, maes, dlogs = [], [], [], []
                for idx_r, (tx, ty) in enumerate(zip(true_obs_x, true_obs_y)):
                    if is_s:
                        # Signed channel: read continuous X/Y slot values from lm_obs_xy (sinh^-1 space).
                        px = math.sinh(float(lm_all[idx_r, 2 * ci]))
                        py = math.sinh(float(lm_all[idx_r, 2 * ci + 1]))
                        pred_sx_per_item[idx_r][key] = px
                        pred_sy_per_item[idx_r][key] = py
                        pd_val = py - px
                        td_val = float(ty[key]) - float(tx[key])
                        pv.append(pd_val)
                        tv.append(td_val)
                        maes.append(abs(pd_val - td_val))
                    else:
                        pr = math.exp(float(oy_all[idx_r, ci]))
                        tr = float(ty[key]) / max(float(tx[key]), 1e-4)
                        pred_ratios_per_item[idx_r][key] = pr
                        pv.append(pr)
                        tv.append(tr)
                        dlog = math.log(max(pr, 1e-6)) - math.log(max(tr, 1e-6))
                        maes.append(abs(dlog))
                        dlogs.append(dlog)
                rho = float(spearmanr(pv, tv).statistic) if len(pv) >= 6 else 0.0
                if not math.isfinite(rho):
                    rho = 0.0
                entry = {
                    "spearman": round(rho, 4),
                    "mae": round(float(np.mean(maes)), 4),
                }
                if not is_s and sp == "cross_val":
                    # Order-signed machine-A-vs-B log bias: flip sign when item B has MAST on left vs DIII-D.
                    # Here we also store unsigned median |dlog| AND machine-oriented Y/X median on item A (`_A`).
                    dlog_a = [
                        dlogs[idx_r] for idx_r, r in enumerate(recs) if r["member_id"].endswith("_A")
                    ]
                    entry["med_abs_dlog"] = round(float(np.median(np.abs(dlogs))), 4)
                    entry["med_signed_dlog_A"] = round(float(np.median(dlog_a)), 4) if dlog_a else 0.0
                chan_stats[key] = entry

            # Also check virial `li_virial` correlation against ground-truth EFIT `li` on DIII-D!
            li_vir_vs_efit = None
            if cfg.include_virial and sp == "d3d_val":
                lidx = next(i for i, (k, _, _) in enumerate(chans) if k == "li_virial")
                p_lvs, t_lis = [], []
                for idx_r, r in enumerate(recs):
                    lx_t = r["state_x"]["targets"].get("li")
                    ly_t = r["state_y"]["targets"].get("li")
                    if lx_t is not None and ly_t is not None:
                        px = math.sinh(float(lm_all[idx_r, 2 * lidx]))
                        py = math.sinh(float(lm_all[idx_r, 2 * lidx + 1]))
                        p_lvs.append(py - px)
                        t_lis.append(float(ly_t) - float(lx_t))
                if len(p_lvs) >= 6:
                    li_vir_vs_efit = round(float(spearmanr(p_lvs, t_lis).statistic), 4)

            # Deterministic Oracle Role-B accuracy on U_eq / ProfileMorph / U_pde
            ora_recs, ora_preds = [], []
            for idx_r, r in enumerate(recs):
                if r["axis"] in ORACLE_EVAL_AXES:
                    ora_recs.append(r)
                    ora_preds.append(
                        oracle_predict_analytical_ratio(
                            r["task_id"],
                            pred_ratios_per_item[idx_r],
                            pred_sx_per_item[idx_r],
                            pred_sy_per_item[idx_r],
                        )
                    )
            ora_st, _ = score_v2_predictions(ora_recs, ora_preds, [False] * len(ora_recs), [1] * len(ora_recs))

            # Aux RealExp head accuracy on RealExp tasks
            re_recs, re_preds = [], []
            for idx_r, r in enumerate(recs):
                if r["axis"] == "RealExp" and r["task_id"] in t_idx_eval:
                    re_recs.append(r)
                    lg = float(aux_all[idx_r, t_idx_eval[r["task_id"]]])
                    re_preds.append("X" if lg > 0.0 else "Y")
            re_st = (
                score_v2_predictions(re_recs, re_preds, [False] * len(re_recs), [1] * len(re_recs))[0]
                if re_recs
                else None
            )

            split_metrics[sp] = {
                "channels": chan_stats,
                "li_virial_vs_efit_li_spearman": li_vir_vs_efit,
                "oracle_per_axis": ora_st["per_axis"],
                "oracle_per_task": ora_st["per_task"],
                "aux_realexp_per_axis": re_st["per_axis"] if re_st else None,
                "aux_realexp_per_task": re_st["per_task"] if re_st else None,
            }

    return {
        "arm": cfg.name,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "final_obs_l1": round(last_obs_l1, 5),
        "final_aux_acc": round(last_aux_acc, 4),
        "max_equiv_err": round(max_equiv_err, 6),
        "splits": split_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--arms", type=str, nargs="+", default=[])
    parser.add_argument("--smoke", action="store_true", help="Fast 2-step smoke check on subset of arms.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DEVICE={device} CUDA_AVAILABLE={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU_NAME={torch.cuda.get_device_name(0)}", flush=True)

    # Load dev-only datasets (assert zero blind files touched).
    train_recs = load_jsonl(args.data_dir / "stage4_v2_train.jsonl")
    train_states = load_jsonl(args.data_dir / "states_d3d_train.jsonl")
    dev_records = {sp: load_jsonl(args.data_dir / f"stage4_v2_{sp}.jsonl") for sp in DEV_SPLITS}
    verify_oracle_on_ground_truth(dev_records)

    selected_arms = [a for a in ARMS if (not args.arms or a.name in args.arms)]
    if args.smoke:
        smoke_names = {"A0a_p2b2_v1_14ch_h2400", "A1_p5_v3_16ch_bug", "A3_v3_16ch_decoupled_rawts", "A4_v3_16ch_decoupled_radialts"}
        selected_arms = [a for a in selected_arms if a.name in smoke_names]
        args.seeds = [101]

    # Load synthetic state pools cleanly (each corpus has its own state_id namespace!).
    synth_pools: dict[str, list[dict[str, Any]]] = {}
    for arm in selected_arms:
        if arm.synth_file not in synth_pools:
            synth_pools[arm.synth_file] = _load_verified_synth_states(args.data_dir / arm.synth_file)

    real_states: dict[str, dict[str, Any]] = {}
    for s in train_states:
        real_states[str(s["state_id"])] = s
    for recs in dev_records.values():
        for r in recs:
            real_states[str(r["state_x"]["state_id"])] = r["state_x"]
            real_states[str(r["state_y"]["state_id"])] = r["state_y"]
    real_sids = set(real_states.keys())
    synth_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for sf, pool in synth_pools.items():
        sm = {str(s["state_id"]): s for s in pool}
        assert not (real_sids & set(sm.keys())), f"Real/synth state_id collision in {sf}"
        assert len(sm) == len(pool), f"Duplicate state_ids inside {sf}"
        synth_maps[sf] = sm
    print(f"REAL_STATES={len(real_states)} SYNTH_POOLS={ {k: len(v) for k, v in synth_pools.items()} }", flush=True)

    # Precompute obs_by_sid per (synth_file, include_virial, mask_real_shaping).
    obs_cache: dict[tuple[str, bool, bool], dict[str, dict[str, float]]] = {}
    real_obs_cache: dict[tuple[bool, bool], dict[str, dict[str, float]]] = {}
    synth_obs_cache: dict[tuple[str, bool], dict[str, dict[str, float]]] = {}
    for arm in selected_arms:
        ok = (arm.synth_file, arm.include_virial, arm.mask_real_shaping)
        if ok in obs_cache:
            continue
        rk = (arm.include_virial, arm.mask_real_shaping)
        if rk not in real_obs_cache:
            real_obs_cache[rk] = {
                sid: compute_true_observables_ex(
                    st, include_shaping=True, mask_real_shaping=arm.mask_real_shaping, include_virial=arm.include_virial
                )
                for sid, st in real_states.items()
            }
        sk = (arm.synth_file, arm.include_virial)
        if sk not in synth_obs_cache:
            synth_obs_cache[sk] = {
                sid: compute_true_observables_ex(
                    st, include_shaping=True, mask_real_shaping=False, include_virial=arm.include_virial
                )
                for sid, st in synth_maps[arm.synth_file].items()
            }
        merged_obs = dict(real_obs_cache[rk])
        merged_obs.update(synth_obs_cache[sk])
        obs_cache[ok] = merged_obs

    # Precompute feature cache per (synth_file, feature_key), reusing real_feat per feature_key.
    real_feat_cache: dict[tuple[str, str, str, bool], dict[str, dict[str, Any]]] = {}
    feat_caches: dict[tuple[str, tuple[str, str, str, bool]], dict[str, dict[str, Any]]] = {}
    for arm in selected_arms:
        fk = arm.feature_key()
        ck = (arm.synth_file, fk)
        if ck not in feat_caches:
            tf0 = time.perf_counter()
            if fk not in real_feat_cache:
                real_feat_cache[fk] = {
                    sid: compute_state_features(
                        st, maxwell_mode=fk[0], anchor_mode=fk[1], ts_coord_mode=fk[2], include_virial=fk[3]
                    )
                    for sid, st in real_states.items()
                }
            sfeats = {
                sid: compute_state_features(
                    st, maxwell_mode=fk[0], anchor_mode=fk[1], ts_coord_mode=fk[2], include_virial=fk[3]
                )
                for sid, st in synth_maps[arm.synth_file].items()
            }
            merged_feats = dict(real_feat_cache[fk])
            merged_feats.update(sfeats)
            feat_caches[ck] = merged_feats
            print(f"CACHED {arm.synth_file} {fk} ({len(merged_feats)} states) in {time.perf_counter()-tf0:.1f}s", flush=True)

    results: list[dict[str, Any]] = []
    for arm in selected_arms:
        eff_arm = (
            SweepArmConfig(**{**asdict(arm), "prewarm_steps": 2})
            if args.smoke
            else arm
        )
        obs_map = obs_cache[(eff_arm.synth_file, eff_arm.include_virial, eff_arm.mask_real_shaping)]
        fcache = feat_caches[(eff_arm.synth_file, eff_arm.feature_key())]
        spool = synth_pools[eff_arm.synth_file]
        for seed in args.seeds:
            res = run_arm_seed(
                eff_arm,
                seed,
                train_recs,
                train_states,
                spool,
                dev_records,
                fcache,
                obs_map,
                device,
            )
            results.append(res)
            d3 = res["splits"]["d3d_val"]
            ma = res["splits"]["mast_val"]
            cr = res["splits"]["cross_val"]
            print(
                f"RUN {arm.name:<28} s={seed} t={res['elapsed_s']:>5.1f}s eq_err={res['max_equiv_err']:.1e} "
                f"| D3D(r0={d3['channels']['r0_m']['spearman']:.3f},a={d3['channels']['a_m']['spearman']:.3f},bt={d3['channels']['bt_T']['spearman']:.3f},kap={d3['channels']['kappa']['spearman']:.3f},del={d3['channels']['delta']['spearman']:.3f},Ueq={d3['oracle_per_axis']['U_eq']['hits']}/60,Upde={d3['oracle_per_axis']['U_pde']['hits']}/20,PM={d3['oracle_per_axis']['ProfileMorph']['hits']}/20,RealAux={d3['aux_realexp_per_axis']['RealExp']['hits']}/59) "
                f"| MAST(r0={ma['channels']['r0_m']['spearman']:.3f},a={ma['channels']['a_m']['spearman']:.3f},bt={ma['channels']['bt_T']['spearman']:.3f},kap={ma['channels']['kappa']['spearman']:.3f},del={ma['channels']['delta']['spearman']:.3f},Ueq={ma['oracle_per_axis']['U_eq']['hits']}/60,Upde={ma['oracle_per_axis']['U_pde']['hits']}/9,PM={ma['oracle_per_axis']['ProfileMorph']['hits']}/9,RealAux={ma['aux_realexp_per_axis']['RealExp']['hits']}/19) "
                f"| CROSS(Ueq={cr['oracle_per_axis']['U_eq']['hits']}/60,U4={cr['oracle_per_task']['U4_beta_te']['hits']}/10,U6={cr['oracle_per_task']['U6_lundquist']['hits']}/10)",
                flush=True,
            )

    payload = {
        "schema": "p6_l4_encoder_sweep_v1",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "seeds": args.seeds,
        "arms": [asdict(a) for a in selected_arms],
        "runs": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED {args.out_json} total_elapsed_s={payload['total_elapsed_s']}", flush=True)


if __name__ == "__main__":
    main()
