"""End-to-End Phase-3B Zero-EFIT Raw-Tokamak -> Frozen Quark `{D, E, F, G}` Evaluation Harness.

Connects the Audit-A4 clean Phase-3B Zero-EFIT raw diagnostic encoder (`phase3b_v3_oof_snapshots.json`,
5-fold shot-disjoint out-of-fold predictions with 0% EFIT inputs, 0% sealed/exam MAST shots, and
0% overlap with `eval_defg_real_dev.jsonl`) directly into pristine frozen Multimodal Quark:
  1. `--build-only` (CPU): constructs balanced opposing-variation real-tokamak pairs across all
     four held-out nonlinear scaling laws `{D, E, F, G}` on DIII-D and MAST, assigning ground-truth
     physical labels from true equilibria while supplying ONLY Zero-EFIT out-of-fold raw-sensor
     ratios (`ne, Te, Ip` directly measured + `r0, a, q95` from Zero-EFIT Set-Attention + `BT`
     from universal Ampere's Law `0.2 * N_TF * I_TF / r0_pred`).
  2. `--eval-gpu` (A100): evaluates pristine frozen Quark on BOTH `zero_efit_raw_sensors` and the
     matched-pair `efit_oracle_ceiling` (intact + 3 within-law shot-disjoint shuffles each),
     measuring true zero-shot physical emergence strictly from raw tokamak sensors!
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
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hcpa.data_builder import _find_real_opposing_pairs
from hcpa.eval_stage3 import (
    _apply_honest_cutoff_stats,
    _generate_with_majority_vote,
    run_length_sorted,
)
from hcpa.physics_laws import (
    HELDOUT_LAWS,
    OBSERVABLE_NAMES,
    CounterfactualPair,
    PairMember,
    PlasmaState,
    evaluate_law,
)
from hcpa.quark_runtime import (
    QUARK_REVISION,
    GenerationResult,
    compute_processor_fingerprint,
    generate_batch,
    generate_batch_budget_forced_think,
    load_quark,
    resolve_quark_dir,
    sha256_file,
    verify_quark_snapshot,
)
from hcpa.stage2_eval import (
    CONCISE_SYSTEM_PROMPT,
    aggregate_multi_seed_shuffled,
    build_pass2_decoupled_prompt,
    load_jsonl,
    make_matched_within_law_shuffle,
    paired_bootstrap_delta_ci95,
    score_opposing_and_invariance,
)
from hcpa.wordings import (
    EVAL_WORDING_FAMILIES,
    format_readout_all7_trace,
    invert_ratio_text_xy,
    render_prompt,
)


PHASE3B_BFTHINK_SYSTEM_PROMPT = (
    "You are a plasma physicist. Using the provided dimensionless plasma parameter ratios, "
    "state the exact textbook scaling law concisely in under 350 words, compute the ratio "
    "cleanly, and finish immediately with ANSWER: X or ANSWER: Y."
)


def _obs_dict_to_state(obs: dict[str, float], provenance: str) -> PlasmaState:
    return PlasmaState(
        ne_1e19_m3=float(obs["ne_1e19_m3"]),
        te_keV=float(obs["te_keV"]),
        bt_T=float(obs["bt_T"]),
        ip_MA=float(obs["ip_MA"]),
        a_m=float(obs["a_m"]),
        r0_m=float(obs["r0_m"]),
        q95=float(obs["q95"]),
        provenance=provenance,
    )


def _ratios_between(x_obs: dict[str, float], y_obs: dict[str, float]) -> dict[str, float]:
    return {
        k: float(y_obs[k]) / max(float(x_obs[k]), 1e-12)
        for k in OBSERVABLE_NAMES
    }


def _blind_twin_obs(true_obs: dict[str, float]) -> dict[str, float]:
    """Equilibrium-Blind Twin (R-01): sets R_0=a=q95=1.0 and B_T = B_T_true * R_0_true (= 0.2 * TF_MA_turns)."""
    return {
        "ne_1e19_m3": float(true_obs["ne_1e19_m3"]),
        "te_keV": float(true_obs["te_keV"]),
        "bt_T": float(true_obs["bt_T"]) * float(true_obs["r0_m"]),
        "ip_MA": float(true_obs["ip_MA"]),
        "a_m": 1.0,
        "r0_m": 1.0,
        "q95": 1.0,
    }


def evaluate_equilibrium_blind_twin(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate the R-01 Equilibrium-Blind Twin (`R_0=a=q95=1.0`, `B_T ~ I_TF`) on `records`.

    Computes both unrounded and 2-decimal-rounded textbook HCPA to verify whether equilibrium
    geometry (`R_0, a, q95`) is genuinely required to solve the suite.
    """
    unrounded_preds: list[str | None] = []
    rounded_preds: list[str | None] = []
    for rec in records:
        tx = dict(zip(OBSERVABLE_NAMES, rec["state_x_phys"]))
        ty = dict(zip(OBSERVABLE_NAMES, rec["state_y_phys"]))
        bx = _blind_twin_obs(tx)
        by = _blind_twin_obs(ty)
        st_x = _obs_dict_to_state(bx, "blind_x")
        st_y = _obs_dict_to_state(by, "blind_y")
        unrounded_preds.append("Y" if evaluate_law(rec["law_id"], st_y) > evaluate_law(rec["law_id"], st_x) else "X")
        r_map = _ratios_between(bx, by)
        r_round = {k: max(round(v, 2), 0.01) for k, v in r_map.items()}
        st_rx = PlasmaState(**{k: 1.0 for k in OBSERVABLE_NAMES})
        st_ry = PlasmaState(**r_round)
        rounded_preds.append("Y" if evaluate_law(rec["law_id"], st_ry) > evaluate_law(rec["law_id"], st_rx) else "X")
    n = len(records)
    st_u, _, _ = score_opposing_and_invariance(records, unrounded_preds, [False] * n, [0] * n, fc_results=None)
    st_r, _, _ = score_opposing_and_invariance(records, rounded_preds, [False] * n, [0] * n, fc_results=None)
    return {
        "unrounded_hcpa": st_u["hcpa"],
        "unrounded_hits": st_u["hcpa_hits"],
        "rounded_2dec_hcpa": st_r["hcpa"],
        "rounded_2dec_hits": st_r["hcpa_hits"],
        "n_opposing_pairs": st_u["n_opposing_pairs"],
        "per_law_unrounded": {
            law: f"{st_u['per_law_hcpa'][law]['hits']}/{st_u['per_law_hcpa'][law]['total']}" for law in HELDOUT_LAWS
        },
        "per_law_rounded_2dec": {
            law: f"{st_r['per_law_hcpa'][law]['hits']}/{st_r['per_law_hcpa'][law]['total']}" for law in HELDOUT_LAWS
        },
    }


def _find_cross_machine_geometry_pairs(
    d3d_states: list[PlasmaState],
    mast_states: list[PlasmaState],
    law_id: str,
    n_pairs: int,
    prefix: str,
    min_abs_log_ratio: float = 0.22,
    require_geometry_flip: bool = True,
    rng: np.random.Generator | None = None,
) -> list[Any]:
    """Select cross-machine `DIII-D <-> MAST` opposing pairs where geometry (`R_0, a, q95`) decides the verdict (R-01)."""
    if not d3d_states or not mast_states or n_pairs <= 0:
        return []
    gen = rng if rng is not None else np.random.default_rng(20261126)
    pos_cands: list[tuple[str, str, PairMember]] = []
    neg_cands: list[tuple[str, str, PairMember]] = []

    def _blind_pred(sx: PlasmaState, sy: PlasmaState) -> str:
        tx = {k: float(getattr(sx, k)) for k in OBSERVABLE_NAMES}
        ty = {k: float(getattr(sy, k)) for k in OBSERVABLE_NAMES}
        bx = _obs_dict_to_state(_blind_twin_obs(tx), "bx")
        by = _obs_dict_to_state(_blind_twin_obs(ty), "by")
        return "Y" if evaluate_law(law_id, by) > evaluate_law(law_id, bx) else "X"

    # Build directed cross-machine candidates (both DIII-D->MAST and MAST->DIII-D).
    for i, s_d in enumerate(d3d_states):
        kd = s_d.provenance.split("@", 1)[0]
        for j, s_m in enumerate(mast_states):
            km = s_m.provenance.split("@", 1)[0]
            for tag, sx, sy, kx, ky in (("dm", s_d, s_m, kd, km), ("md", s_m, s_d, km, kd)):
                vx = evaluate_law(law_id, sx)
                vy = evaluate_law(law_id, sy)
                lr = math.log(vy / vx)
                if abs(lr) < min_abs_log_ratio:
                    continue
                ans = "Y" if vy > vx else "X"
                if require_geometry_flip and law_id in ("F_greenwald_fraction", "G_collisionality"):
                    # Equilibrium geometry (`r0_m`, `a_m`, `q95`) MUST flip the answer relative to the Equilibrium-Blind Twin!
                    if _blind_pred(sx, sy) == ans:
                        continue
                elif law_id == "E_alfven_speed":
                    # Opposing B_T vs n_e variation across machines (and prefer R_0-flipped when available).
                    if (sy.bt_T - sx.bt_T) * (sy.ne_1e19_m3 - sx.ne_1e19_m3) <= 0.0:
                        continue
                elif law_id == "D_spitzer_resistivity":
                    if evaluate_law("B_electron_pressure", sx) <= evaluate_law("B_electron_pressure", sy):
                        continue
                mem = PairMember(
                    member_id=f"{prefix}_{law_id}_{tag}_{i}_{j}",
                    law_id=law_id,
                    state_x=sx,
                    state_y=sy,
                    val_x=vx,
                    val_y=vy,
                    answer=ans,
                    log_ratio_y_over_x=lr,
                )
                (pos_cands if ans == "Y" else neg_cands).append((kx, ky, mem))

    if not pos_cands or not neg_cands:
        return []
    pos_perm = [pos_cands[idx] for idx in gen.permutation(len(pos_cands)).tolist()]
    neg_perm = [neg_cands[idx] for idx in gen.permutation(len(neg_cands)).tolist()]
    usage: dict[str, int] = {}
    pairs: list[CounterfactualPair] = []
    for k in range(n_pairs):
        best_a = min(
            pos_perm,
            key=lambda it: (max(usage.get(it[0], 0), usage.get(it[1], 0)), usage.get(it[0], 0) + usage.get(it[1], 0)),
        )
        kxa, kya, ma = best_a
        avoid = {kxa, kya}
        best_b = min(
            neg_perm,
            key=lambda it: (
                int(it[0] in avoid) + int(it[1] in avoid),
                max(usage.get(it[0], 0), usage.get(it[1], 0)),
                usage.get(it[0], 0) + usage.get(it[1], 0),
            ),
        )
        kxb, kyb, mb = best_b
        for ks in (kxa, kya, kxb, kyb):
            usage[ks] = usage.get(ks, 0) + 1
        pid = f"{prefix}_{law_id}_p{k:02d}"
        pairs.append(
            CounterfactualPair(
                pair_id=pid,
                law_id=law_id,
                member_a=PairMember(
                    member_id=f"{pid}_a",
                    law_id=ma.law_id,
                    state_x=ma.state_x,
                    state_y=ma.state_y,
                    val_x=ma.val_x,
                    val_y=ma.val_y,
                    answer=ma.answer,
                    log_ratio_y_over_x=ma.log_ratio_y_over_x,
                ),
                member_b=PairMember(
                    member_id=f"{pid}_b",
                    law_id=mb.law_id,
                    state_x=mb.state_x,
                    state_y=mb.state_y,
                    val_x=mb.val_x,
                    val_y=mb.val_y,
                    answer=mb.answer,
                    log_ratio_y_over_x=mb.log_ratio_y_over_x,
                ),
                shortcut_description="cross_machine_geometry_decisive",
            )
        )
    return pairs


def build_zero_efit_real_dev_suite(
    oof_json_path: Path,
    out_jsonl_path: Path,
    n_d3d_pairs_per_law: int = 10,
    n_mast_pairs_per_law: int = 4,
    n_cross_machine_pairs_per_law: int = 0,
    require_geometry_flip_cross: bool = True,
    seed: int = 20261126,
) -> dict[str, Any]:
    """Build opposing real-tokamak `{D,E,F,G}` pairs pairing true labels with OOF Zero-EFIT ratios."""
    oof_rows = json.loads(oof_json_path.read_text(encoding="utf-8"))
    if not oof_rows:
        raise ValueError(f"Empty OOF snapshot file: {oof_json_path}")

    by_prov_pred: dict[str, dict[str, float]] = {}
    by_prov_true: dict[str, dict[str, float]] = {}
    by_prov_fold: dict[str, int] = {}
    d3d_states: list[PlasmaState] = []
    mast_states: list[PlasmaState] = []

    for row in oof_rows:
        prov = str(row["provenance"])
        by_prov_pred[prov] = {k: float(v) for k, v in row["zero_efit_pred_observables"].items()}
        by_prov_true[prov] = {k: float(v) for k, v in row["true_observables"].items()}
        by_prov_fold[prov] = int(row["cv_fold"])
        st = _obs_dict_to_state(by_prov_true[prov], provenance=prov)
        if row["machine"] == "DIII-D":
            d3d_states.append(st)
        elif row["machine"] == "MAST":
            mast_states.append(st)

    rng = np.random.default_rng(seed)
    eval_families = sorted(EVAL_WORDING_FAMILIES.keys())
    records: list[dict[str, Any]] = []
    per_ch_errs: dict[str, list[float]] = {k: [] for k in OBSERVABLE_NAMES}
    law_agree_items: dict[str, list[int]] = {law: [] for law in HELDOUT_LAWS}
    law_agree_pairs: dict[str, dict[str, list[int]]] = {law: {} for law in HELDOUT_LAWS}

    machine_specs: list[tuple[str, str, Any]] = [
        ("DIII-D", "p3b_d3d", ("within", d3d_states, n_d3d_pairs_per_law)),
        ("MAST", "p3b_mast", ("within", mast_states, n_mast_pairs_per_law)),
    ]
    if n_cross_machine_pairs_per_law > 0:
        machine_specs.append(("CROSS_D3D_MAST", "p3b_cross", ("cross", None, n_cross_machine_pairs_per_law)))

    for machine_tag, pref, spec in machine_specs:
        mode_k, states_or_none, n_pairs = spec
        if n_pairs <= 0:
            continue
        for law_idx, law_id in enumerate(HELDOUT_LAWS):
            if mode_k == "cross":
                pairs = _find_cross_machine_geometry_pairs(
                    d3d_states,
                    mast_states,
                    law_id=law_id,
                    n_pairs=n_pairs,
                    prefix=pref,
                    min_abs_log_ratio=0.22,
                    require_geometry_flip=require_geometry_flip_cross,
                    rng=rng,
                )
            else:
                min_lr = 0.16 if machine_tag == "MAST" else 0.22
                pairs = _find_real_opposing_pairs(
                    states_or_none,
                    law_id=law_id,
                    n_pairs=n_pairs,
                    prefix=pref,
                    min_abs_log_ratio=min_lr,
                    rng=rng,
                )
            for p_idx, pair in enumerate(pairs):
                fam = eval_families[(law_idx + p_idx) % len(eval_families)]
                for mem in (pair.member_a, pair.member_b):
                    px, py = mem.state_x.provenance, mem.state_y.provenance
                    true_x, true_y = by_prov_true[px], by_prov_true[py]
                    pred_x, pred_y = by_prov_pred[px], by_prov_pred[py]
                    true_r = _ratios_between(true_x, true_y)
                    pred_r = _ratios_between(pred_x, pred_y)
                    for k in OBSERVABLE_NAMES:
                        per_ch_errs[k].append(abs(math.log(pred_r[k]) - math.log(true_r[k])))

                    # Exact textbook law evaluated on Zero-EFIT predicted observables = analytical perception ceiling!
                    pred_st_x = _obs_dict_to_state(pred_x, provenance=px)
                    pred_st_y = _obs_dict_to_state(pred_y, provenance=py)
                    pred_ans = "Y" if evaluate_law(law_id, pred_st_y) > evaluate_law(law_id, pred_st_x) else "X"
                    hit = int(pred_ans == mem.answer)
                    law_agree_items[law_id].append(hit)
                    law_agree_pairs[law_id].setdefault(pair.pair_id, []).append(hit)

                    prompt_txt = render_prompt(law_id=law_id, family_name=fam, split="eval")
                    records.append(
                        {
                            "member_id": mem.member_id,
                            "pair_id": pair.pair_id,
                            "pair_kind": f"phase3b_zero_efit_{pref}_opposing",
                            "law_id": law_id,
                            "machine": machine_tag,
                            "wording_family": fam,
                            "split": "eval",
                            "answer": mem.answer,
                            "log_ratio_y_over_x": round(float(mem.log_ratio_y_over_x), 6),
                            "image_path": f"phase3b_zero_efit/{mem.member_id}.png",
                            "prompt": prompt_txt,
                            "zero_efit_ratio_text": format_readout_all7_trace(pred_r),
                            "efit_oracle_ratio_text": format_readout_all7_trace(true_r),
                            "zero_efit_analytical_pred": pred_ans,
                            "state_x_phys": [true_x[k] for k in OBSERVABLE_NAMES],
                            "state_y_phys": [true_y[k] for k in OBSERVABLE_NAMES],
                            "state_x_zero_efit_pred": [pred_x[k] for k in OBSERVABLE_NAMES],
                            "state_y_zero_efit_pred": [pred_y[k] for k in OBSERVABLE_NAMES],
                            "source_shots": [px.split("@", 1)[0], py.split("@", 1)[0]],
                            "cv_folds": [by_prov_fold[px], by_prov_fold[py]],
                        }
                    )

    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = out_jsonl_path.with_suffix(".jsonl.tmp")
    tmp_jsonl.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_jsonl, out_jsonl_path)

    blind_twin_summary = evaluate_equilibrium_blind_twin(records)

    per_law_analytical: dict[str, dict[str, Any]] = {}
    all_pair_hits: list[int] = []
    for law_id in HELDOUT_LAWS:
        pmap = law_agree_pairs[law_id]
        phits = [int(all(v)) for v in pmap.values() if len(v) >= 2]
        all_pair_hits.extend(phits)
        per_law_analytical[law_id] = {
            "n_pairs": len(phits),
            "item_agreement": round(float(np.mean(law_agree_items[law_id])), 4) if law_agree_items[law_id] else None,
            "pair_agreement_hcpa_ceiling": round(float(np.mean(phits)), 4) if phits else None,
        }

    summary = {
        "schema_version": "hcpa_phase3b_zero_efit_suite_v1",
        "zero_efit_inputs": True,
        "strict_oof_disjoint": True,
        "sealed_mast_touched": False,
        "eval_defg_shots_excluded": True,
        "source_oof_json": str(oof_json_path),
        "source_oof_sha256": sha256_file(oof_json_path),
        "out_jsonl": str(out_jsonl_path),
        "out_jsonl_sha256": sha256_file(out_jsonl_path),
        "n_items": len(records),
        "n_pairs": len(all_pair_hits),
        "n_d3d_items": sum(int(r["machine"] == "DIII-D") for r in records),
        "n_mast_items": sum(int(r["machine"] == "MAST") for r in records),
        "n_cross_machine_items": sum(int(r["machine"] == "CROSS_D3D_MAST") for r in records),
        "equilibrium_blind_twin": blind_twin_summary,
        "zero_efit_ratio_log_mae": {
            k: round(float(np.mean(v)), 4) for k, v in per_ch_errs.items()
        },
        "zero_efit_mean_all7_log_mae": round(
            float(np.mean([e for v in per_ch_errs.values() for e in v])), 4
        ),
        "zero_efit_analytical_hcpa_ceiling": round(float(np.mean(all_pair_hits)), 4) if all_pair_hits else None,
        "per_law_analytical_ceiling": per_law_analytical,
    }
    return summary


def build_paired_prediction_table(
    records: list[dict[str, Any]],
    zero_efit_items: list[dict[str, Any]],
    efit_oracle_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pair item-level predictions from sensor-estimated and reference-equilibrium runs on identical `records`.

    Returns flat per-item JSONL rows (recoverable answer-by-answer audit log) plus exact pair-level
    agreement counts (`both_correct`, `zero_efit_only`, `efit_oracle_only`, `both_wrong`).
    """
    if not (len(records) == len(zero_efit_items) == len(efit_oracle_items)):
        raise ValueError(
            f"Length mismatch pairing Phase-3B predictions: records={len(records)} "
            f"zero_efit={len(zero_efit_items)} efit_oracle={len(efit_oracle_items)}"
        )

    rows: list[dict[str, Any]] = []
    pair_ze: dict[str, list[bool]] = {}
    pair_ef: dict[str, list[bool]] = {}
    for rec, z_it, e_it in zip(records, zero_efit_items, efit_oracle_items):
        ans = str(rec["answer"])
        z_pred = z_it.get("pred")
        e_pred = e_it.get("pred")
        z_ok = bool(z_pred == ans)
        e_ok = bool(e_pred == ans)
        pid = str(rec["pair_id"])
        pair_ze.setdefault(pid, []).append(z_ok)
        pair_ef.setdefault(pid, []).append(e_ok)
        rows.append(
            {
                "member_id": rec["member_id"],
                "pair_id": pid,
                "law_id": rec["law_id"],
                "machine": rec.get("machine"),
                "wording_family": rec.get("wording_family"),
                "answer": ans,
                "zero_efit_pred": z_pred,
                "zero_efit_correct": z_ok,
                "zero_efit_cutoff": bool(z_it.get("cutoff", False)),
                "zero_efit_new_tokens": int(z_it.get("new_tokens", 0)),
                "zero_efit_text": str(z_it.get("text", "")),
                "efit_oracle_pred": e_pred,
                "efit_oracle_correct": e_ok,
                "efit_oracle_cutoff": bool(e_it.get("cutoff", False)),
                "efit_oracle_new_tokens": int(e_it.get("new_tokens", 0)),
                "efit_oracle_text": str(e_it.get("text", "")),
                "item_preds_agree": bool(z_pred == e_pred),
                "item_outcomes_agree": bool(z_ok == e_ok),
            }
        )

    both_correct = 0
    ze_only = 0
    ef_only = 0
    both_wrong = 0
    n_pairs = 0
    for pid in sorted(pair_ze):
        if len(pair_ze[pid]) < 2 or len(pair_ef[pid]) < 2:
            continue
        n_pairs += 1
        z_hit = all(pair_ze[pid])
        e_hit = all(pair_ef[pid])
        if z_hit and e_hit:
            both_correct += 1
        elif z_hit and not e_hit:
            ze_only += 1
        elif e_hit and not z_hit:
            ef_only += 1
        else:
            both_wrong += 1

    agreement = {
        "n_pairs": n_pairs,
        "both_correct": both_correct,
        "zero_efit_only": ze_only,
        "efit_oracle_only": ef_only,
        "both_wrong": both_wrong,
        "n_pairs_differ": ze_only + ef_only,
        "exact_pair_agreement_rate": round((both_correct + both_wrong) / n_pairs, 4) if n_pairs else None,
        "item_outcome_agreement_rate": (
            round(sum(int(r["item_outcomes_agree"]) for r in rows) / len(rows), 4) if rows else None
        ),
    }
    return rows, agreement


def _eval_ratio_field(
    model: Any,
    processor: Any,
    records: list[dict[str, Any]],
    ratio_field: str,
    max_new_tokens: int,
    batch_size: int,
    system_prompt: str | None,
    budget_force_think: int,
    final_tokens: int,
    n_samples: int,
    temperature: float,
    top_p: float,
    symmetrize_xy: bool,
    shuffle_seeds: list[int],
    prompt_version: str = "v1",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate Frozen Quark on `ratio_field` (intact + K within-law shuffles) with per-machine breakdown and intact item details."""
    n = len(records)
    use_bf_think = budget_force_think > 0
    require_closed_think = use_bf_think
    sort_keys = [(str(r["law_id"]),) for r in records]
    raw_ratios = [str(r[ratio_field]) for r in records]

    def _run_cond(
        perm: list[int] | None,
    ) -> tuple[dict[str, Any], dict[str, int], list[str | None], list[dict[str, Any]]]:
        r_texts = raw_ratios if perm is None else [raw_ratios[j] for j in perm]
        prompts = [
            build_pass2_decoupled_prompt(rec["prompt"], rt, prompt_version=prompt_version)
            for rec, rt in zip(records, r_texts)
        ]
        inv_prompts = (
            [
                build_pass2_decoupled_prompt(
                    rec["prompt"], invert_ratio_text_xy(rt), prompt_version=prompt_version
                )
                for rec, rt in zip(records, r_texts)
            ]
            if symmetrize_xy
            else None
        )

        def _make_call(target_prompts: list[str]):
            def _call(temperature: float, top_p: float, seed: int | None) -> list[GenerationResult]:
                def _inner(sp: list[str]) -> list[GenerationResult]:
                    if use_bf_think:
                        return generate_batch_budget_forced_think(
                            model,
                            processor,
                            sp,
                            think_max_new_tokens=budget_force_think,
                            final_max_new_tokens=final_tokens,
                            batch_size=batch_size,
                            system_prompt=system_prompt,
                            temperature=temperature,
                            top_p=top_p,
                            seed=seed,
                        )
                    return generate_batch(
                        model,
                        processor,
                        sp,
                        images=None,
                        enable_thinking=False,
                        max_new_tokens=max_new_tokens,
                        batch_size=batch_size,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                    )

                return run_length_sorted(target_prompts, sort_keys, _inner)

            return _call

        mv = _generate_with_majority_vote(
            _make_call(prompts),
            n_items=n,
            n_samples=n_samples,
            temperature=temperature,
            top_p=top_p,
            require_closed_think=require_closed_think,
            inv_gen_fn=(_make_call(inv_prompts) if inv_prompts is not None else None),
            symmetrize_xy=symmetrize_xy,
        )
        stats, hits, _ = score_opposing_and_invariance(
            records, mv.preds, mv.per_item_any_cut, mv.tok_counts, fc_results=None
        )
        _apply_honest_cutoff_stats(stats, mv)
        item_details = [
            {
                "pred": mv.preds[i],
                "cutoff": bool(mv.per_item_any_cut[i]),
                "new_tokens": int(mv.tok_counts[i]),
                "text": str(mv.winning_texts[i]),
            }
            for i in range(n)
        ]
        return stats, hits, mv.preds, item_details

    in_stats, in_hits, in_preds, in_item_details = _run_cond(None)
    # Per-machine breakdown (DIII-D, MAST, and optional CROSS_D3D_MAST) on intact
    per_machine: dict[str, dict[str, Any]] = {}
    for m_name in ("DIII-D", "MAST", "CROSS_D3D_MAST"):
        idxs = [i for i, r in enumerate(records) if r.get("machine") == m_name]
        if not idxs:
            continue
        sub_recs = [records[i] for i in idxs]
        sub_preds = [in_preds[i] for i in idxs]
        m_stats, _, _ = score_opposing_and_invariance(
            sub_recs, sub_preds, [False] * len(idxs), [0] * len(idxs), fc_results=None
        )
        per_machine[m_name] = {
            "n_pairs": m_stats["n_opposing_pairs"],
            "hcpa": m_stats["hcpa"],
            "per_law": {law: m_stats["per_law_hcpa"][law]["acc"] for law in HELDOUT_LAWS},
        }

    sh_stats_list: list[dict[str, Any]] = []
    sh_hits_list: list[dict[str, int]] = []
    sh_metas: list[dict[str, Any]] = []
    for sh_seed in shuffle_seeds:
        perm, sh_meta = make_matched_within_law_shuffle(records, random.Random(sh_seed))
        st_sh, gh_sh, _, _ = _run_cond(perm)
        sh_stats_list.append(st_sh)
        sh_hits_list.append(gh_sh)
        sh_metas.append(sh_meta)

    sh_agg, mean_sh_hits, _ = aggregate_multi_seed_shuffled(
        sh_stats_list, sh_hits_list, [{}] * len(shuffle_seeds), shuffle_seeds, sh_metas
    )
    delta_ci = paired_bootstrap_delta_ci95(in_hits, mean_sh_hits, seed=shuffle_seeds[0])
    return (
        {
            "intact": in_stats,
            "intact_by_machine": per_machine,
            "shuffled": sh_agg,
            "intact_minus_shuffled": round(in_stats["hcpa"] - sh_agg["hcpa"], 4),
            "intact_minus_shuffled_ci95": [delta_ci["ci95_low"], delta_ci["ci95_high"]],
        },
        in_item_details,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="End-to-end Phase-3B Zero-EFIT -> Frozen Quark evaluation.")
    _res_dir = Path(os.environ.get("HCPA_RESULTS_DIR", "./artifacts/results"))
    p.add_argument("--oof-json", type=Path, default=_res_dir / "phase3b_v3_oof_snapshots.json")
    p.add_argument("--suite-jsonl", type=Path, default=_res_dir / "phase3b_v3_zero_efit_real_dev.jsonl")
    p.add_argument("--out-json", type=Path, default=_res_dir / "phase3b_v3_zero_efit_quark_eval.json")
    p.add_argument("--build-only", action="store_true", default=False)
    p.add_argument("--n-d3d-pairs-per-law", type=int, default=10)
    p.add_argument("--n-mast-pairs-per-law", type=int, default=4)
    p.add_argument("--n-cross-machine-pairs-per-law", type=int, default=0, help="Cross-machine DIII-D<->MAST geometry-decisive pairs per law (R-01).")
    p.add_argument("--prompt-version", type=str, default="v1", choices=["v1", "v2"])
    p.add_argument("--expected-suite-sha256", type=str, default=None, help="Optional SHA-256 integrity pin for --suite-jsonl (R-16).")
    p.add_argument("--quark-dir", type=Path, default=resolve_quark_dir(None))
    p.add_argument("--max-new-tokens", type=int, default=1280)
    p.add_argument("--batch-size", type=int, default=56)
    p.add_argument("--pass2-budget-force-think", type=int, default=0)
    p.add_argument("--pass2-final-tokens", type=int, default=256)
    p.add_argument("--pass2-n-samples", type=int, default=1)
    p.add_argument("--pass2-temperature", type=float, default=0.0)
    p.add_argument("--pass2-top-p", type=float, default=0.9)
    p.add_argument("--pass2-symmetrize-xy", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--skip-verify-shards", action="store_true", default=False)
    args = p.parse_args()

    t0 = time.perf_counter()
    build_summary: dict[str, Any] | None = None
    if args.build_only or not args.suite_jsonl.exists():
        build_summary = build_zero_efit_real_dev_suite(
            args.oof_json,
            args.suite_jsonl,
            n_d3d_pairs_per_law=args.n_d3d_pairs_per_law,
            n_mast_pairs_per_law=args.n_mast_pairs_per_law,
            n_cross_machine_pairs_per_law=args.n_cross_machine_pairs_per_law,
            seed=args.seed,
        )
        print(f"PHASE3B_SUITE_BUILT: {json.dumps(build_summary)}", flush=True)
        if args.build_only:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(build_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return

    actual_suite_sha = sha256_file(args.suite_jsonl)
    if args.expected_suite_sha256 and actual_suite_sha != args.expected_suite_sha256:
        raise AssertionError(
            f"Phase-3B suite SHA-256 mismatch: got {actual_suite_sha}, want {args.expected_suite_sha256}"
        )
    records = load_jsonl(args.suite_jsonl)
    if args.skip_verify_shards:
        snap_info: dict[str, Any] = {
            "revision": QUARK_REVISION,
            "shards_verified": 0,
            "skipped": True,
            "processor_fingerprint": compute_processor_fingerprint(args.quark_dir)["combined_sha256"],
        }
    else:
        snap_info = verify_quark_snapshot(args.quark_dir)

    if args.pass2_budget_force_think > 0:
        sys_prompt = PHASE3B_BFTHINK_SYSTEM_PROMPT if args.prompt_version == "v2" else None
    else:
        sys_prompt = CONCISE_SYSTEM_PROMPT
    sh_seeds = [args.seed + 101 * k for k in range(3)]
    model, processor = load_quark(args.quark_dir, apply_speed_fix=False)
    torch.cuda.reset_peak_memory_stats()

    ze_res, ze_intact_items = _eval_ratio_field(
        model, processor, records, "zero_efit_ratio_text",
        args.max_new_tokens, args.batch_size, sys_prompt,
        args.pass2_budget_force_think, args.pass2_final_tokens,
        args.pass2_n_samples, args.pass2_temperature, args.pass2_top_p,
        args.pass2_symmetrize_xy, sh_seeds, prompt_version=args.prompt_version,
    )
    efit_res, efit_intact_items = _eval_ratio_field(
        model, processor, records, "efit_oracle_ratio_text",
        args.max_new_tokens, args.batch_size, sys_prompt,
        args.pass2_budget_force_think, args.pass2_final_tokens,
        args.pass2_n_samples, args.pass2_temperature, args.pass2_top_p,
        args.pass2_symmetrize_xy, sh_seeds, prompt_version=args.prompt_version,
    )

    paired_rows, paired_agreement = build_paired_prediction_table(
        records, ze_intact_items, efit_intact_items
    )
    items_jsonl_path = args.out_json.with_suffix(".items.jsonl")
    items_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    items_jsonl_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in paired_rows) + "\n",
        encoding="utf-8",
    )

    payload = {
        "schema_version": "hcpa_phase3b_zero_efit_quark_eval_v1",
        "metadata": {
            "zero_efit_inputs": True,
            "strict_oof_disjoint": True,
            "sealed_mast_touched": False,
            "eval_defg_shots_excluded": True,
            "suite_jsonl": str(args.suite_jsonl),
            "suite_sha256": sha256_file(args.suite_jsonl),
            "items_jsonl": str(items_jsonl_path),
            "items_jsonl_sha256": sha256_file(items_jsonl_path),
            "quark_snapshot": snap_info,
            "max_new_tokens": args.max_new_tokens,
            "pass2_budget_force_think": args.pass2_budget_force_think,
            "pass2_final_tokens": args.pass2_final_tokens,
            "pass2_n_samples": args.pass2_n_samples,
            "pass2_temperature": args.pass2_temperature,
            "pass2_symmetrize_xy": args.pass2_symmetrize_xy,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "build_summary": build_summary,
        "zero_efit_raw_sensors": ze_res,
        "efit_oracle_ceiling": efit_res,
        "paired_agreement": paired_agreement,
        "zero_efit_minus_efit_oracle": round(
            ze_res["intact"]["hcpa"] - efit_res["intact"]["hcpa"], 4
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"PHASE3B_QUARK_EVAL_DONE: zero_efit_hcpa={ze_res['intact']['hcpa']:.4f} "
        f"(delta={ze_res['intact_minus_shuffled']:+.4f}, ci95={ze_res['intact_minus_shuffled_ci95']}) "
        f"efit_oracle_hcpa={efit_res['intact']['hcpa']:.4f} "
        f"machines={json.dumps(ze_res['intact_by_machine'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
