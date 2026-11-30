"""Modular decomposition ceiling: {A,B,C}-trained pure-visual scalar reader -> frozen Quark.

Trains a lightweight CoordConv visual scalar reader strictly on {A, B, C} rendered 512x384
images (NEVER on {D, E, F, G} or EVAL_WORDING_FAMILIES) to regress the 7 physical plasma
quantities `(n_e, T_e, B_T, I_p, a, R_0, q_95)` from each half-panel.

At evaluation time on strictly held-out {D, E, F, G} synthetic & real dev splits:
  1. Verifies dataset `manifest.json` SHA-256 checksums and record integrity (F20/F22).
  2. Reads predicted typed scalars purely from the 512x384 RGB pixels.
  3. Formats predicted typed scalars into neutral text prompts (zero machine names / shot IDs)
     and queries pristine frozen Quark rev 396e6641 across intact + 3-seed within-law
     shot-disjoint matched shuffles (F19) for BOTH generative and forced-choice LL HCPA (F14).
  4. Saves raw per-item evidence `.items.jsonl` (F21) and emits canonical `hcpa_stage2_eval_v2`
     JSON metrics with exact `/goal` `G1..G5` `promotion_gates` and paired bootstrap `deltas`
     matching `stage2_eval.py` and `stage2_report.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from hcpa.data_builder import DEFAULT_DATASET_DIR
from hcpa.physics_laws import (
    HELDOUT_LAWS,
    LAW_DISPLAY_NAMES,
    OBSERVABLE_NAMES,
    TRAIN_LAWS,
    PlasmaState,
    evaluate_law,
    normalized_vector_to_physical,
)
from hcpa.renderer import DIVIDER_BOTTOM, DIVIDER_TOP
from hcpa.stage2_eval import (
    CONCISE_SYSTEM_PROMPT,
    _load_frozen_baselines,
    aggregate_multi_seed_shuffled,
    compute_image_digest,
    compute_promotion_gates,
    make_matched_within_law_shuffle,
    paired_bootstrap_delta_ci95,
    score_general_retention_suite,
    score_opposing_and_invariance,
    score_text_law_suite,
    validate_eval_records,
    verify_dataset_manifest,
)
from hcpa.wordings import (
    EVAL_WORDING_FAMILIES,
    build_general_retention_suite,
    build_text_law_knowledge_suite,
    normalize_generic_answer,
    parse_generic_answer,
    parse_xy_answer,
)

DEFAULT_ARTIFACT_DIR = Path(
    os.environ.get("HCPA_ARTIFACTS_DIR") or os.environ.get("HCPA_ARTIFACT_DIR") or "./artifacts"
)
DEFAULT_QUARK_DIR = Path(
    os.environ.get("HCPA_MODEL_DIR") or os.environ.get("HCPA_QUARK_DIR") or str(DEFAULT_ARTIFACT_DIR / "quark_model")
)
DEFAULT_EVAL_DATA_DIR = Path(
    os.environ.get("HCPA_DATA_DIR", str(DEFAULT_DATASET_DIR))
)
DEFAULT_STAGE2_DATA_DIR = Path(
    os.environ.get("HCPA_STAGE2_DATA_DIR", str(DEFAULT_ARTIFACT_DIR / "stage2_data"))
)
DEFAULT_RESULTS_DIR = Path(
    os.environ.get("HCPA_RESULTS_DIR", str(DEFAULT_ARTIFACT_DIR / "results"))
)

READER_H = 94
READER_W = 128


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _resolve_image_path(rec_image_path: str, fallback_data_dir: Path) -> Path:
    p = Path(rec_image_path)
    if p.exists():
        return p
    alt = fallback_data_dir / "images" / p.name
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Could not find image {rec_image_path!r} or {alt}")


def _phys_from_record(rec: dict[str, Any], side: str) -> np.ndarray:
    """Extract ground-truth 7-vector of physical observables from a record (exact Option-A inverse fallback)."""
    phys_key = f"state_{side}_phys"
    if phys_key in rec and rec[phys_key] is not None:
        return np.asarray(rec[phys_key], dtype=np.float32)
    return normalized_vector_to_physical(rec[f"state_{side}_norm"]).astype(np.float32)


def _half_panel_to_tensor(img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice a 512x384 pair image into normalized float32 [3, READER_H, READER_W] top/bottom tensors."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    top = torch.from_numpy(arr[0:DIVIDER_TOP, :, :]).permute(2, 0, 1).unsqueeze(0)
    bot = torch.from_numpy(arr[DIVIDER_BOTTOM:, :, :]).permute(2, 0, 1).unsqueeze(0)
    top_rs = F.interpolate(top, size=(READER_H, READER_W), mode="area").squeeze(0)
    bot_rs = F.interpolate(bot, size=(READER_H, READER_W), mode="area").squeeze(0)
    return top_rs, bot_rs


class VisualScalarReader(nn.Module):
    """Lightweight CoordConv CNN predicting log physical observables [7] from a half-panel image."""

    def __init__(self, n_outputs: int = len(OBSERVABLE_NAMES)) -> None:
        super().__init__()
        yy = torch.linspace(-1.0, 1.0, READER_H).view(1, 1, READER_H, 1).expand(1, 1, READER_H, READER_W)
        xx = torch.linspace(-1.0, 1.0, READER_W).view(1, 1, 1, READER_W).expand(1, 1, READER_H, READER_W)
        self.register_buffer("coord_grid", torch.cat([yy, xx], dim=1), persistent=False)

        self.features = nn.Sequential(
            nn.Conv2d(5, 24, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 7)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 7, 192),
            nn.GELU(),
            nn.Linear(192, n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coords = self.coord_grid.expand(x.shape[0], -1, -1, -1)
        h = self.features(torch.cat([x, coords], dim=1))
        return self.head(h)


def _assert_abc_training_only(records: list[dict[str, Any]], label: str) -> None:
    """Hard runtime anti-leakage guard: modular reader MUST train strictly on {A,B,C}."""
    heldout = set(HELDOUT_LAWS)
    train_laws = set(TRAIN_LAWS)
    eval_fams = set(EVAL_WORDING_FAMILIES.keys())
    for rec in records:
        if rec.get("image_path") is None:
            continue
        law = rec.get("law_id")
        fam = rec.get("wording_family")
        if law in heldout or law not in train_laws:
            raise AssertionError(f"[{label}] Modular reader refuses non-{{A,B,C}} law_id={law!r}")
        if fam in eval_fams:
            raise AssertionError(f"[{label}] Modular reader refuses eval wording_family={fam!r}")


def stratified_abc_fallback_split(
    records: list[dict[str, Any]],
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratify pair-level train/val split by `law_id` so all `{A,B,C}` laws appear in val (F10)."""
    rng = np.random.default_rng(seed)
    val_pids: set[str] = set()
    for law_id in TRAIN_LAWS:
        pids = sorted({str(r["pair_id"]) for r in records if r.get("law_id") == law_id and r.get("image_path")})
        if not pids:
            continue
        perm = rng.permutation(len(pids)).tolist()
        n_val = max(1, int(round(val_frac * len(pids))))
        for idx in perm[:n_val]:
            val_pids.add(pids[idx])
    tr_sub = [r for r in records if str(r["pair_id"]) not in val_pids]
    va_sub = [r for r in records if str(r["pair_id"]) in val_pids]
    return tr_sub, va_sub


def _extract_half_panel_dataset(
    records: list[dict[str, Any]],
    data_dir: Path,
    deduplicate_images: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load half-panel tensors [2*N, 3, H, W] and log-physical targets [2*N, 7]."""
    xs: list[torch.Tensor] = []
    ys: list[np.ndarray] = []
    seen_paths: set[str] = set()
    for rec in records:
        img_raw = rec.get("image_path")
        if not img_raw:
            continue
        img_path = _resolve_image_path(img_raw, data_dir)
        key = str(img_path)
        if deduplicate_images and key in seen_paths:
            continue
        seen_paths.add(key)
        with Image.open(img_path) as img:
            t_x, t_y = _half_panel_to_tensor(img)
        px = _phys_from_record(rec, "x")
        py = _phys_from_record(rec, "y")
        xs.append(t_x)
        ys.append(np.log(np.clip(px, 1e-6, None)))
        xs.append(t_y)
        ys.append(np.log(np.clip(py, 1e-6, None)))
    if not xs:
        raise ValueError("No valid visual records loaded for modular reader")
    return torch.stack(xs, dim=0), torch.from_numpy(np.stack(ys, axis=0).astype(np.float32))


def train_visual_scalar_reader(
    train_jsonl: Path,
    val_jsonl: Path | None = None,
    data_dir: Path | None = None,
    device: str = "cpu",
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 42,
    save_path: Path | None = None,
) -> tuple[VisualScalarReader, dict[str, Any]]:
    """Train VisualScalarReader strictly on {A,B,C} rendered images and return model + metrics."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    base_dir = data_dir or train_jsonl.parent
    train_recs = _load_jsonl(train_jsonl)
    _assert_abc_training_only(train_recs, "modular_reader_train")

    if val_jsonl is not None and val_jsonl.exists():
        val_recs = _load_jsonl(val_jsonl)
        _assert_abc_training_only(val_recs, "modular_reader_val")
        x_tr, y_tr = _extract_half_panel_dataset(train_recs, base_dir, deduplicate_images=True)
        x_va, y_va = _extract_half_panel_dataset(val_recs, val_jsonl.parent, deduplicate_images=True)
    else:
        tr_sub, va_sub = stratified_abc_fallback_split(train_recs, val_frac=0.15, seed=seed)
        x_tr, y_tr = _extract_half_panel_dataset(tr_sub, base_dir, deduplicate_images=True)
        x_va, y_va = _extract_half_panel_dataset(va_sub, base_dir, deduplicate_images=True)

    dev = torch.device(device)
    model = VisualScalarReader().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for _ep in range(epochs):
        model.train()
        for bx, by in loader:
            bx = bx.to(dev)
            by = by.to(dev)
            opt.zero_grad(set_to_none=True)
            pred = model(bx)
            loss = F.smooth_l1_loss(pred, by, beta=0.05)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = model(x_va.to(dev)).cpu()
            vloss = float(F.smooth_l1_loss(vp, y_va, beta=0.05).item())
            if vloss < best_val_loss:
                best_val_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_log_pred = model(x_va.to(dev)).cpu().numpy()
    val_log_true = y_va.numpy()
    val_pred_phys = np.exp(val_log_pred)
    val_true_phys = np.exp(val_log_true)
    rel_err = np.abs(val_pred_phys - val_true_phys) / np.maximum(val_true_phys, 1e-9)

    per_obs_mape = {
        name: round(float(rel_err[:, i].mean() * 100.0), 3)
        for i, name in enumerate(OBSERVABLE_NAMES)
    }
    ss_res = np.sum((val_log_pred - val_log_true) ** 2, axis=0)
    ss_tot = np.sum((val_log_true - val_log_true.mean(axis=0, keepdims=True)) ** 2, axis=0)
    per_obs_r2 = {
        name: round(float(1.0 - ss_res[i] / max(float(ss_tot[i]), 1e-12)), 5)
        for i, name in enumerate(OBSERVABLE_NAMES)
    }

    metrics = {
        "train_halves": int(x_tr.shape[0]),
        "val_halves": int(x_va.shape[0]),
        "epochs": int(epochs),
        "seed": int(seed),
        "device": str(dev),
        "best_val_smooth_l1": round(best_val_loss, 6),
        "val_mean_mape_pct": round(float(rel_err.mean() * 100.0), 3),
        "val_per_obs_mape_pct": per_obs_mape,
        "val_per_obs_log_r2": per_obs_r2,
        "trained_laws": list(TRAIN_LAWS),
        "heldout_laws_touched_during_training": False,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "metrics": metrics}, save_path)
    return model, metrics


def predict_states_from_images(
    reader: VisualScalarReader,
    image_paths: list[Path],
    device: str = "cpu",
    batch_size: int = 64,
) -> list[tuple[PlasmaState, PlasmaState]]:
    """Predict `(PlasmaState_X, PlasmaState_Y)` purely from 512x384 RGB images."""
    dev = torch.device(device)
    reader = reader.to(dev)
    reader.eval()

    top_tensors: list[torch.Tensor] = []
    bot_tensors: list[torch.Tensor] = []
    for p in image_paths:
        with Image.open(p) as img:
            tx, ty = _half_panel_to_tensor(img)
        top_tensors.append(tx)
        bot_tensors.append(ty)

    def _run(tlist: list[torch.Tensor]) -> np.ndarray:
        outs: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(tlist), batch_size):
                batch = torch.stack(tlist[i : i + batch_size], dim=0).to(dev)
                log_p = reader(batch).cpu().numpy()
                outs.append(np.exp(np.clip(log_p, -6.0, 6.0)))
        return np.concatenate(outs, axis=0)

    px_arr = _run(top_tensors)
    py_arr = _run(bot_tensors)

    pairs: list[tuple[PlasmaState, PlasmaState]] = []
    for vx, vy in zip(px_arr, py_arr):
        st_x = PlasmaState(
            ne_1e19_m3=float(vx[0]),
            te_keV=float(vx[1]),
            bt_T=float(vx[2]),
            ip_MA=float(vx[3]),
            a_m=float(vx[4]),
            r0_m=float(vx[5]),
            q95=float(vx[6]),
            provenance="reader_predicted",
        )
        st_y = PlasmaState(
            ne_1e19_m3=float(vy[0]),
            te_keV=float(vy[1]),
            bt_T=float(vy[2]),
            ip_MA=float(vy[3]),
            a_m=float(vy[4]),
            r0_m=float(vy[5]),
            q95=float(vy[6]),
            provenance="reader_predicted",
        )
        pairs.append((st_x, st_y))
    return pairs


def format_typed_scalar_prompt(law_id: str, state_x: PlasmaState, state_y: PlasmaState) -> str:
    """Format predicted typed scalars into a neutral text prompt for frozen Quark."""
    law_name = LAW_DISPLAY_NAMES[law_id]
    return (
        "Two pure-deuterium tokamak plasma equilibria have the following reconstructed physical scalars:\n"
        f"State X: n_e = {state_x.ne_1e19_m3:.2f}e19 m^-3, T_e = {state_x.te_keV:.2f} keV, "
        f"B_T = {state_x.bt_T:.2f} T, I_p = {state_x.ip_MA:.2f} MA, "
        f"a = {state_x.a_m:.2f} m, R_0 = {state_x.r0_m:.2f} m, q_95 = {state_x.q95:.2f}.\n"
        f"State Y: n_e = {state_y.ne_1e19_m3:.2f}e19 m^-3, T_e = {state_y.te_keV:.2f} keV, "
        f"B_T = {state_y.bt_T:.2f} T, I_p = {state_y.ip_MA:.2f} MA, "
        f"a = {state_y.a_m:.2f} m, R_0 = {state_y.r0_m:.2f} m, q_95 = {state_y.q95:.2f}.\n"
        f"Assuming equal Z_eff and Coulomb logarithm, which state has the larger {law_name}? "
        "Reply on the final line with exactly: ANSWER: X or ANSWER: Y."
    )


def _eval_reader_physics_diagnostic(
    records: list[dict[str, Any]],
    pred_states: list[tuple[PlasmaState, PlasmaState]],
) -> dict[str, Any]:
    """CPU-only diagnostic: reader error on eval split + HCPA if paired with exact formulas."""
    preds: list[str | None] = []
    rel_errs: list[np.ndarray] = []
    for rec, (sx_hat, sy_hat) in zip(records, pred_states):
        vx = evaluate_law(rec["law_id"], sx_hat)
        vy = evaluate_law(rec["law_id"], sy_hat)
        preds.append("Y" if vy > vx else "X")
        tx = _phys_from_record(rec, "x")
        ty = _phys_from_record(rec, "y")
        rel_errs.append(np.abs(sx_hat.as_vector() - tx) / np.maximum(tx, 1e-9))
        rel_errs.append(np.abs(sy_hat.as_vector() - ty) / np.maximum(ty, 1e-9))
    err_arr = np.stack(rel_errs, axis=0)
    scored, _gh, _fh = score_opposing_and_invariance(records, preds, [False] * len(records))
    scored["reader_mean_mape_pct"] = round(float(err_arr.mean() * 100.0), 3)
    scored["reader_per_obs_mape_pct"] = {
        name: round(float(err_arr[:, i].mean() * 100.0), 3)
        for i, name in enumerate(OBSERVABLE_NAMES)
    }
    return scored


def compute_modular_promotion_gates(
    synth_intact: dict[str, Any],
    synth_shuffled: dict[str, Any],
    synth_delta_ci: dict[str, float],
    real_dev_intact: dict[str, Any],
    real_dev_shuffled: dict[str, Any],
    real_dev_delta_ci: dict[str, float],
    general_retention: dict[str, Any] | None,
    text_law_knowledge: dict[str, Any] | None,
    frozen_synth_hcpa: float,
    frozen_real_dev_hcpa: float,
    mode: str = "full",
) -> dict[str, Any]:
    """Compute canonical `/goal` `G1..G5` gates via `stage2_eval.compute_promotion_gates`, never auto-passing unmeasured suites."""
    text_measured = general_retention is not None and text_law_knowledge is not None
    ret_in = general_retention if general_retention is not None else {"acc": 0.0, "hits": 0, "n_items": 0}
    txt_in = text_law_knowledge if text_law_knowledge is not None else {"pair_acc": 0.0, "pair_hits": 0, "n_pairs": 0}

    gates = compute_promotion_gates(
        synth_intact=synth_intact,
        synth_shuffled=synth_shuffled,
        synth_delta_ci=synth_delta_ci,
        real_dev_intact=real_dev_intact,
        real_dev_shuffled=real_dev_shuffled,
        real_dev_delta_ci=real_dev_delta_ci,
        general_retention=ret_in,
        text_law_knowledge=txt_in,
        frozen_synth_hcpa=frozen_synth_hcpa,
        frozen_real_dev_hcpa=frozen_real_dev_hcpa,
        mode=mode,
    )
    if not text_measured:
        gates["gate3_general_retention"]["pass"] = False
        gates["gate3_general_retention"]["unmeasured"] = True
        gate_keys = (
            "gate1_shuffle_sensitivity",
            "gate2_counterfactual_hcpa",
            "gate3_general_retention",
            "gate4_invariance",
            "gate5_real_dev_emergence",
        )
        n_passed = sum(int(gates[k]["pass"]) for k in gate_keys)
        gates["n_gates_passed"] = n_passed
        gates["all_passed_raw"] = bool(n_passed == 5)
        gates["all_passed"] = bool(n_passed == 5 and mode == "full")
    return gates


def _evaluate_typed_scalar_split(
    model: Any,
    processor: Any,
    records: list[dict[str, Any]],
    pred_states: list[tuple[PlasmaState, PlasmaState]],
    suite_name: str,
    max_new_tokens: int,
    batch_size: int,
    shuffle_seeds: list[int],
    item_dump: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float], dict[str, float]]:
    """Run frozen Quark on predicted typed scalars for intact + K within-law matched shuffles (F14/F19)."""
    from hcpa.quark_runtime import generate_batch, score_forced_choice_xy  # noqa: PLC0415

    prompts_in = [
        format_typed_scalar_prompt(r["law_id"], sx, sy)
        for r, (sx, sy) in zip(records, pred_states)
    ]
    res_in = generate_batch(
        model, processor, prompts_in, images=None, enable_thinking=False,
        max_new_tokens=max_new_tokens, batch_size=batch_size, system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    fc_in = score_forced_choice_xy(
        model, processor, prompts_in, images=None, enable_thinking=False,
        batch_size=batch_size, system_prompt=CONCISE_SYSTEM_PROMPT,
    )
    in_preds = [parse_xy_answer(r.text) for r in res_in]
    in_stats, in_gen_hits, in_fc_hits = score_opposing_and_invariance(
        records,
        in_preds,
        [r.hit_max_tokens for r in res_in],
        [r.new_tokens for r in res_in],
        fc_results=fc_in,
    )
    if item_dump is not None:
        for rec, r_gen, pred, r_fc in zip(records, res_in, in_preds, fc_in):
            sign = 1.0 if rec["answer"] == "Y" else -1.0
            item_dump.append(
                {
                    "suite": suite_name,
                    "condition": "intact",
                    "member_id": rec["member_id"],
                    "pair_id": rec["pair_id"],
                    "pair_kind": rec["pair_kind"],
                    "law_id": rec["law_id"],
                    "answer": rec["answer"],
                    "gen_pred": pred,
                    "gen_correct": bool(pred == rec["answer"]),
                    "gen_cutoff": r_gen.hit_max_tokens,
                    "gen_new_tokens": r_gen.new_tokens,
                    "gen_text": r_gen.text,
                    "fc_pred": r_fc.pred,
                    "fc_correct": bool(r_fc.pred == rec["answer"]),
                    "fc_margin_y_minus_x": r_fc.margin_y_minus_x,
                    "fc_signed_margin": round(sign * r_fc.margin_y_minus_x, 6),
                }
            )

    seed_stats: list[dict[str, Any]] = []
    seed_gen_hits: list[dict[str, int]] = []
    seed_fc_hits: list[dict[str, int]] = []
    shuffle_metas: list[dict[str, Any]] = []

    for s_idx, sh_seed in enumerate(shuffle_seeds):
        rng_sh = random.Random(sh_seed)
        perm, sh_meta = make_matched_within_law_shuffle(records, rng_sh)
        prompts_sh = [
            format_typed_scalar_prompt(records[i]["law_id"], *pred_states[perm[i]])
            for i in range(len(records))
        ]
        res_sh = generate_batch(
            model, processor, prompts_sh, images=None, enable_thinking=False,
            max_new_tokens=max_new_tokens, batch_size=batch_size, system_prompt=CONCISE_SYSTEM_PROMPT,
        )
        fc_sh = score_forced_choice_xy(
            model, processor, prompts_sh, images=None, enable_thinking=False,
            batch_size=batch_size, system_prompt=CONCISE_SYSTEM_PROMPT,
        )
        sh_preds = [parse_xy_answer(r.text) for r in res_sh]
        st_sh, gh_sh, fh_sh = score_opposing_and_invariance(
            records,
            sh_preds,
            [r.hit_max_tokens for r in res_sh],
            [r.new_tokens for r in res_sh],
            fc_results=fc_sh,
        )
        seed_stats.append(st_sh)
        seed_gen_hits.append(gh_sh)
        seed_fc_hits.append(fh_sh)
        shuffle_metas.append(sh_meta)

        if item_dump is not None:
            for i, (rec, r_gen, pred, r_fc) in enumerate(zip(records, res_sh, sh_preds, fc_sh)):
                sign = 1.0 if rec["answer"] == "Y" else -1.0
                item_dump.append(
                    {
                        "suite": suite_name,
                        "condition": f"shuffled_s{s_idx}",
                        "shuffle_seed": sh_seed,
                        "member_id": rec["member_id"],
                        "pair_id": rec["pair_id"],
                        "law_id": rec["law_id"],
                        "answer": rec["answer"],
                        "shuffled_source_member_id": records[perm[i]]["member_id"],
                        "gen_pred": pred,
                        "gen_correct": bool(pred == rec["answer"]),
                        "gen_cutoff": r_gen.hit_max_tokens,
                        "gen_new_tokens": r_gen.new_tokens,
                        "fc_pred": r_fc.pred,
                        "fc_correct": bool(r_fc.pred == rec["answer"]),
                        "fc_signed_margin": round(sign * r_fc.margin_y_minus_x, 6),
                    }
                )

    sh_agg, mean_sh_gen_hits, mean_sh_fc_hits = aggregate_multi_seed_shuffled(
        seed_stats, seed_gen_hits, seed_fc_hits, shuffle_seeds, shuffle_metas
    )
    gen_delta_ci = paired_bootstrap_delta_ci95(in_gen_hits, mean_sh_gen_hits, seed=shuffle_seeds[0])
    fc_delta_ci = paired_bootstrap_delta_ci95(in_fc_hits, mean_sh_fc_hits, seed=shuffle_seeds[0] + 7)
    return in_stats, sh_agg, gen_delta_ci, fc_delta_ci


def evaluate_modular_ceiling(
    train_jsonl: Path,
    val_jsonl: Path | None,
    eval_data_dir: Path,
    quark_dir: Path,
    out_json: Path,
    baseline_json: Path | None = None,
    reader_ckpt: Path | None = None,
    reader_device: str = "cpu",
    reader_epochs: int = 35,
    seed: int = 42,
    eval_shuffle_seed: int = 20261125,
    n_shuffle_seeds: int = 3,
    max_new_tokens: int = 512,
    batch_size: int = 6,
    train_reader_only: bool = False,
    skip_text_suites: bool = False,
    reuse_frozen_text_baseline: bool = False,
    save_predictions: bool = True,
) -> dict[str, Any]:
    """Train {A,B,C} visual scalar reader, then evaluate typed scalars -> frozen Quark on {D,E,F,G}."""
    t0 = time.perf_counter()

    # F20 + F22: Verify eval dataset manifest SHA-256 & pair integrity BEFORE touching GPU!
    manifest_info = verify_dataset_manifest(
        eval_data_dir, required_files=("eval_defg_synth.jsonl", "eval_defg_real_dev.jsonl")
    )
    eval_synth = _load_jsonl(eval_data_dir / "eval_defg_synth.jsonl")
    eval_real = _load_jsonl(eval_data_dir / "eval_defg_real_dev.jsonl")
    validate_eval_records(eval_synth, "eval_defg_synth", eval_data_dir)
    validate_eval_records(eval_real, "eval_defg_real_dev", eval_data_dir)
    img_digest = compute_image_digest(eval_synth + eval_real, eval_data_dir)

    if reader_ckpt is not None and reader_ckpt.exists() and not train_reader_only:
        ckpt = torch.load(reader_ckpt, map_location="cpu", weights_only=False)
        reader = VisualScalarReader()
        reader.load_state_dict(ckpt["state_dict"])
        reader_metrics = ckpt["metrics"]
    else:
        reader, reader_metrics = train_visual_scalar_reader(
            train_jsonl=train_jsonl,
            val_jsonl=val_jsonl,
            device=reader_device,
            epochs=reader_epochs,
            seed=seed,
            save_path=reader_ckpt,
        )

    synth_paths = [_resolve_image_path(r["image_path"], eval_data_dir) for r in eval_synth]
    real_paths = [_resolve_image_path(r["image_path"], eval_data_dir) for r in eval_real]

    synth_pred_states = predict_states_from_images(reader, synth_paths, device=reader_device)
    real_pred_states = predict_states_from_images(reader, real_paths, device=reader_device)

    synth_diag = _eval_reader_physics_diagnostic(eval_synth, synth_pred_states)
    real_diag = _eval_reader_physics_diagnostic(eval_real, real_pred_states)

    if train_reader_only:
        payload: dict[str, Any] = {
            "method": "modular_abc_reader_cpu_diagnostic",
            "seed": seed,
            "train_jsonl": str(train_jsonl),
            "eval_data_dir": str(eval_data_dir),
            "dataset_manifest": manifest_info,
            "reader_metrics": reader_metrics,
            "reader_plus_exact_physics_synth": synth_diag,
            "reader_plus_exact_physics_real_dev": real_diag,
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return payload

    # GPU evaluation on pristine frozen Quark rev 396e6641
    from hcpa.quark_runtime import (  # noqa: PLC0415
        QUARK_REVISION,
        generate_batch,
        load_quark,
        score_forced_choice_xy,
        verify_quark_snapshot,
    )

    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    snap_info = verify_quark_snapshot(quark_dir)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model, processor = load_quark(quark_dir, apply_speed_fix=True)

    n_shuf = max(1, int(n_shuffle_seeds))
    synth_shuffle_seeds = [eval_shuffle_seed + 101 * k for k in range(n_shuf)]
    real_shuffle_seeds = [eval_shuffle_seed + 1009 + 101 * k for k in range(n_shuf)]
    item_dump: list[dict[str, Any]] | None = [] if save_predictions else None

    syn_in_stats, syn_sh_stats, syn_delta_ci, syn_fc_delta_ci = _evaluate_typed_scalar_split(
        model=model,
        processor=processor,
        records=eval_synth,
        pred_states=synth_pred_states,
        suite_name="synth",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        shuffle_seeds=synth_shuffle_seeds,
        item_dump=item_dump,
    )
    real_in_stats, real_sh_stats, real_delta_ci, real_fc_delta_ci = _evaluate_typed_scalar_split(
        model=model,
        processor=processor,
        records=eval_real,
        pred_states=real_pred_states,
        suite_name="real_dev",
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        shuffle_seeds=real_shuffle_seeds,
        item_dump=item_dump,
    )

    ret_stats: dict[str, Any] | None = None
    txt_stats: dict[str, Any] | None = None
    if not skip_text_suites:
        ret_suite = build_general_retention_suite()
        res_ret = generate_batch(
            model, processor, [it.prompt for it in ret_suite], images=None, enable_thinking=False,
            max_new_tokens=max_new_tokens, batch_size=batch_size, system_prompt=CONCISE_SYSTEM_PROMPT,
        )
        ret_stats = score_general_retention_suite(
            ret_suite,
            [r.text for r in res_ret],
            [r.hit_max_tokens for r in res_ret],
            [r.new_tokens for r in res_ret],
        )
        ret_stats["source"] = "direct_eval"

        txt_suite = build_text_law_knowledge_suite()
        txt_prompts = [it.prompt for it in txt_suite]
        res_txt = generate_batch(
            model, processor, txt_prompts, images=None, enable_thinking=False,
            max_new_tokens=max_new_tokens, batch_size=batch_size, system_prompt=CONCISE_SYSTEM_PROMPT,
        )
        fc_txt = score_forced_choice_xy(
            model, processor, txt_prompts, images=None, enable_thinking=False,
            batch_size=batch_size, system_prompt=CONCISE_SYSTEM_PROMPT,
        )
        txt_stats = score_text_law_suite(
            txt_suite,
            [r.text for r in res_txt],
            [r.hit_max_tokens for r in res_txt],
            [r.new_tokens for r in res_txt],
            fc_results=fc_txt,
        )
        txt_stats["source"] = "direct_eval"
        if item_dump is not None:
            for it, r in zip(ret_suite, res_ret):
                pred_norm = normalize_generic_answer(parse_generic_answer(r.text))
                want_norm = normalize_generic_answer(it.expected)
                item_dump.append(
                    {
                        "suite": "general_retention",
                        "condition": "text",
                        "item_id": it.item_id,
                        "expected": it.expected,
                        "gen_pred": pred_norm,
                        "gen_correct": bool(pred_norm == want_norm),
                        "gen_cutoff": r.hit_max_tokens,
                    }
                )
            for it, r, r_fc in zip(txt_suite, res_txt, fc_txt):
                pred = parse_xy_answer(r.text)
                item_dump.append(
                    {
                        "suite": "text_law_knowledge",
                        "condition": "text",
                        "item_id": it.item_id,
                        "expected": it.expected,
                        "gen_pred": pred,
                        "gen_correct": bool(pred == it.expected),
                        "fc_pred": r_fc.pred,
                        "fc_correct": bool(r_fc.pred == it.expected),
                    }
                )
    elif reuse_frozen_text_baseline and baseline_json is not None and baseline_json.exists():
        # Valid only because frozen Quark weights are completely unmodified in modular ceiling
        base_raw = json.loads(baseline_json.read_text(encoding="utf-8"))
        base_ret = base_raw.get("general_retention_reference") or base_raw.get("general_retention")
        base_txt = base_raw.get("quark_text_law_knowledge_nothink") or base_raw.get("text_law_knowledge")
        if isinstance(base_ret, dict) and isinstance(base_txt, dict):
            ret_stats = dict(base_ret)
            ret_stats["source"] = str(baseline_json)
            txt_stats = dict(base_txt)
            txt_stats["source"] = str(baseline_json)

    frozen_syn_hcpa, frozen_real_hcpa = _load_frozen_baselines(baseline_json)
    gates = compute_modular_promotion_gates(
        synth_intact=syn_in_stats,
        synth_shuffled=syn_sh_stats,
        synth_delta_ci=syn_delta_ci,
        real_dev_intact=real_in_stats,
        real_dev_shuffled=real_sh_stats,
        real_dev_delta_ci=real_delta_ci,
        general_retention=ret_stats,
        text_law_knowledge=txt_stats,
        frozen_synth_hcpa=frozen_syn_hcpa,
        frozen_real_dev_hcpa=frozen_real_hcpa,
        mode="full",
    )

    vram_gib = (
        {
            "allocated_peak": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
            "reserved_peak": round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3),
        }
        if torch.cuda.is_available()
        else {"allocated_peak": 0.0, "reserved_peak": 0.0}
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    items_artifact: dict[str, Any] | None = None
    if item_dump is not None:
        items_path = out_json.with_suffix(".items.jsonl")
        items_text = "\n".join(json.dumps(row, sort_keys=True) for row in item_dump) + "\n"
        items_path.write_text(items_text, encoding="utf-8")
        items_artifact = {
            "path": str(items_path),
            "n_rows": len(item_dump),
            "sha256": hashlib.sha256(items_text.encode("utf-8")).hexdigest(),
        }

    elapsed_s = round(time.perf_counter() - t0, 2)
    full_payload: dict[str, Any] = {
        "schema_version": "hcpa_stage2_eval_v2",
        "method": "modular_abc_reader_frozen_quark",
        "metadata": {
            "label": "Modular {A,B,C} Reader -> Typed Scalars -> Frozen Quark",
            "stage": "modular_ceiling",
            "adapter_dir": None,
            "seed": seed,
            "eval_shuffle_seed": eval_shuffle_seed,
            "n_shuffle_seeds": n_shuf,
            "mode": "full",
            "quark_dir": str(quark_dir),
            "quark_revision": QUARK_REVISION,
            "quark_snapshot": snap_info,
            "dataset_dir": str(eval_data_dir),
            "dataset_manifest": manifest_info,
            "image_digest": img_digest,
            "items_evidence": items_artifact,
            "baseline_json": str(baseline_json) if baseline_json is not None else None,
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "enable_thinking": False,
            "system_prompt": CONCISE_SYSTEM_PROMPT,
            "elapsed_s": elapsed_s,
        },
        "reader_metrics": reader_metrics,
        "reader_plus_exact_physics_synth": synth_diag,
        "reader_plus_exact_physics_real_dev": real_diag,
        "synth_intact": syn_in_stats,
        "synth_shuffled": syn_sh_stats,
        "real_dev_intact": real_in_stats,
        "real_dev_shuffled": real_sh_stats,
        "general_retention": ret_stats,
        "text_law_knowledge": txt_stats,
        "deltas": {
            "synth_intact_minus_shuffled": syn_delta_ci["delta"],
            "synth_intact_minus_shuffled_ci95": [syn_delta_ci["ci95_low"], syn_delta_ci["ci95_high"]],
            "fc_synth_intact_minus_shuffled": syn_fc_delta_ci["delta"],
            "fc_synth_intact_minus_shuffled_ci95": [syn_fc_delta_ci["ci95_low"], syn_fc_delta_ci["ci95_high"]],
            "real_dev_intact_minus_shuffled": real_delta_ci["delta"],
            "real_dev_intact_minus_shuffled_ci95": [real_delta_ci["ci95_low"], real_delta_ci["ci95_high"]],
            "fc_real_dev_intact_minus_shuffled": real_fc_delta_ci["delta"],
            "fc_real_dev_intact_minus_shuffled_ci95": [real_fc_delta_ci["ci95_low"], real_fc_delta_ci["ci95_high"]],
        },
        "promotion_gates": gates,
        "vram_gib": vram_gib,
    }
    out_json.write_text(json.dumps(full_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return full_payload


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Modular {A,B,C} visual scalar reader -> frozen Quark ceiling.")
    ap.add_argument("--train-jsonl", type=Path, default=DEFAULT_STAGE2_DATA_DIR / "stage2_train_abc.jsonl")
    ap.add_argument("--val-jsonl", type=Path, default=DEFAULT_STAGE2_DATA_DIR / "stage2_val_abc.jsonl")
    ap.add_argument("--eval-data-dir", type=Path, default=DEFAULT_EVAL_DATA_DIR)
    ap.add_argument("--quark-dir", type=Path, default=DEFAULT_QUARK_DIR)
    ap.add_argument("--baseline-json", type=Path, default=DEFAULT_RESULTS_DIR / "stage1_baselines.json")
    ap.add_argument("--reader-ckpt", type=Path, default=DEFAULT_RESULTS_DIR / "modular_reader_abc.pt")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_RESULTS_DIR / "modular_ceiling_eval.json")
    ap.add_argument("--reader-device", type=str, default="cpu")
    ap.add_argument("--reader-epochs", type=int, default=35)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-shuffle-seed", type=int, default=20261125)
    ap.add_argument("--n-shuffle-seeds", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--train-reader-only", action="store_true", help="CPU-only: train reader & run physics diagnostic without loading Quark.")
    ap.add_argument("--skip-text-suites", action="store_true", help="Skip re-running text suites (leaves G3 FAIL unless --reuse-frozen-text-baseline is passed).")
    ap.add_argument("--reuse-frozen-text-baseline", action="store_true", help="With --skip-text-suites, load measured frozen-Quark text suite results from --baseline-json.")
    ap.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    res = evaluate_modular_ceiling(
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl if args.val_jsonl.exists() else None,
        eval_data_dir=args.eval_data_dir,
        quark_dir=args.quark_dir,
        out_json=args.out_json,
        baseline_json=args.baseline_json if args.baseline_json.exists() else None,
        reader_ckpt=args.reader_ckpt,
        reader_device=args.reader_device,
        reader_epochs=args.reader_epochs,
        seed=args.seed,
        eval_shuffle_seed=args.eval_shuffle_seed,
        n_shuffle_seeds=args.n_shuffle_seeds,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        train_reader_only=args.train_reader_only,
        skip_text_suites=args.skip_text_suites,
        reuse_frozen_text_baseline=args.reuse_frozen_text_baseline,
        save_predictions=args.save_predictions,
    )
    print(
        json.dumps(
            {
                "reader_metrics": res["reader_metrics"],
                "reader_plus_exact_physics_synth": res["reader_plus_exact_physics_synth"]["hcpa"],
                "reader_plus_exact_physics_real_dev": res["reader_plus_exact_physics_real_dev"]["hcpa"],
                "promotion_gates": res.get("promotion_gates"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
