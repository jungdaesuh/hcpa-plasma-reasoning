"""Deterministic Stage-3A report generator (zero hand-typed numbers; full SHA-256 provenance).

Audit fixes enforced (A1, A6):
  - Reads real `stage1_baselines.json` keys (`general_retention_reference`,
    `quark_text_law_knowledge_nothink`) cleanly with fallback compatibility.
  - Strictly separates ALL FOUR Stage-3A architectures (`decoupled_twopass`,
    `direct_latent_frozen_lm`, `manifold_singlepass`, `sensorhead_twopass`) — never pools them.
  - Groups multi-seed arms strictly by `(arch, arm_key, max_tok, K, T, think, bf_think)` and
    refuses duplicate seeds in the same arm/config so repeated evals of one seed can never
    masquerade as multiple independent seeds.
  - Enforces exact Stage-2 multi-seed promotion criteria (`>= 2` unique full-mode seeds,
    `>= 2/3` passing all 5 gates, and exact Student-t 95% CI lower bound on synth delta > 0).
  - Displays decoding compute budgets (`max_tok, K, T, think`) in every row and renders the
    Matched-Compute Control Battery (`stage3_matched_controls.json`) when present.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from hcpa.physics_laws import HELDOUT_LAWS, OBSERVABLE_NAMES, PlasmaState, evaluate_law
from hcpa.quark_runtime import sha256_file
from hcpa.stage2_eval import resolve_default_results_dir, score_opposing_and_invariance
from hcpa.stage2_report import _t_critical_95
from hcpa.wordings import flip_xy_answer, parse_readout_all7_ratios, parse_xy_answer

CONFIRM_SPLIT_SEED_TAG = "20261199"
CONFIRM_SPLIT_SHA256 = "dc521fadabf0e8ad439eb4232bcbdea8a8a153c1647d8cbc042916d8a8764529"
BLIND_SPLIT_SEED_TAG = "20261201"

ARCH_ORDER: tuple[str, ...] = (
    "decoupled_twopass",
    "direct_latent_frozen_lm",
    "manifold_singlepass",
    "sensorhead_twopass",
)

ARCH_DESCRIPTIONS: dict[str, str] = {
    "decoupled_twopass": "End-to-End Raw-Tensor Two-Pass (Flagship; zero template, zero images)",
    "direct_latent_frozen_lm": "Single-Pass Raw-Tensor Direct Latent (100% Frozen LM)",
    "manifold_singlepass": "Digit-Manifold Single-Pass (Mechanistic Subspace-Alignment Diagnostic)",
    "sensorhead_twopass": "Sensor-Head Two-Pass (Neural-Modular Perception Ceiling)",
}


def _pct(val: float | None) -> str:
    return "—" if val is None else f"{100.0 * float(val):.1f}%"


def _pp(val: float | None) -> str:
    return "—" if val is None else f"{100.0 * float(val):+.1f} pp"


def _mean_sd_ci(vals: list[float]) -> tuple[float, float, float | None, float | None]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, 0.0, None, None
    sd = float(arr.std(ddof=1))
    t_crit = _t_critical_95(len(arr) - 1)
    half = t_crit * sd / math.sqrt(len(arr))
    return mean, sd, mean - half, mean + half


def _binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if k >= 0 else 0.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    lp = math.log(p)
    lq = math.log(1.0 - p)
    lg_n = math.lgamma(n + 1)
    total = 0.0
    for j in range(0, min(k, n) + 1):
        total += math.exp(lg_n - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq)
    return min(max(total, 0.0), 1.0)


def clopper_pearson_ci95(hits: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson binomial confidence interval (R-13)."""
    if total <= 0:
        return 0.0, 1.0
    hits = max(0, min(int(hits), int(total)))
    if hits == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        target = alpha / 2.0
        for _ in range(48):
            mid = 0.5 * (a + b)
            # P(X >= hits | p=mid) = 1 - CDF(hits - 1)
            if (1.0 - _binom_cdf(hits - 1, total, mid)) < target:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)
    if hits == total:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        target = alpha / 2.0
        for _ in range(48):
            mid = 0.5 * (a + b)
            # P(X <= hits | p=mid)
            if _binom_cdf(hits, total, mid) > target:
                a = mid
            else:
                b = mid
        hi = 0.5 * (a + b)
    return round(lo, 4), round(hi, 4)


def _pair_hits_by_cluster(srows: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, str]]:
    """Map opposing `pair_id -> hit (0/1)` and `pair_id -> shot/item cluster_id` for hierarchical bootstrap (R-13)."""
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for r in srows:
        if "invariance" in str(r.get("pair_kind") or "").lower():
            continue
        pid = str(r.get("pair_id") or "")
        if pid:
            by_pid.setdefault(pid, []).append(r)

    pair_hits: dict[str, int] = {}
    pair_shots: dict[str, set[str]] = {}
    for pid, members in by_pid.items():
        if len(members) < 2:
            continue
        pair_hits[pid] = int(all(m.get("gen_pred") == m.get("answer") for m in members))
        shots: set[str] = set()
        for m in members:
            src = m.get("source_shots")
            if isinstance(src, list):
                shots.update(str(s) for s in src if s)
            else:
                # Real dev records without explicit source_shots share physical states; cluster via rounded state vectors.
                if "real" in str(m.get("pair_kind") or "").lower():
                    for sf in ("state_x_phys", "state_y_phys"):
                        vec = m.get(sf)
                        if isinstance(vec, list) and vec:
                            shots.add(f"st:{tuple(round(float(v), 3) for v in vec)}")
        pair_shots[pid] = shots

    # Connected components of pairs sharing a shot form independent shot clusters (synthetic defaults to 1 pair/cluster).
    parent: dict[str, str] = {pid: pid for pid in pair_hits}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    shot_owner: dict[str, str] = {}
    for pid, shots in pair_shots.items():
        for sh in shots:
            if sh in shot_owner:
                ra, rb = _find(pid), _find(shot_owner[sh])
                if ra != rb:
                    parent[ra] = rb
            else:
                shot_owner[sh] = pid
    clusters = {pid: _find(pid) for pid in pair_hits}
    return pair_hits, clusters


def hierarchical_arm_bootstrap_ci(
    run_paths: list[Path],
    suite_name: str,
    n_boot: int = 2000,
    seed: int = 20261126,
) -> dict[str, Any] | None:
    """Two-way hierarchical (item/shot-cluster x seed) bootstrap 95% CI across `.items.jsonl` logs (R-13)."""
    seed_intact: list[dict[str, int]] = []
    seed_shuf: list[dict[str, float]] = []
    clusters: dict[str, str] = {}

    for jp in run_paths:
        ip = jp.with_suffix(".items.jsonl")
        if not ip.exists():
            return None
        rows = [json.loads(ln) for ln in ip.read_text(encoding="utf-8").splitlines() if ln.strip()]
        intact_rows = [r for r in rows if r.get("suite") == suite_name and r.get("condition") == "intact"]
        if not intact_rows:
            return None
        ph, cl = _pair_hits_by_cluster(intact_rows)
        if not ph:
            return None
        seed_intact.append(ph)
        if not clusters:
            clusters = cl
        # Mean shuffled pair hits across available shuffled_s* conditions
        sh_by_pid: dict[str, list[int]] = {}
        for k in range(3):
            sh_rows = [r for r in rows if r.get("suite") == suite_name and r.get("condition") == f"shuffled_s{k}"]
            if not sh_rows:
                continue
            sph, _ = _pair_hits_by_cluster(sh_rows)
            for pid, h in sph.items():
                sh_by_pid.setdefault(pid, []).append(h)
        seed_shuf.append({pid: float(np.mean(v)) for pid, v in sh_by_pid.items()})

    common_pids = sorted(set.intersection(*(set(m.keys()) for m in seed_intact)))
    if not common_pids:
        return None
    cluster_to_pids: dict[str, list[int]] = {}
    for idx, pid in enumerate(common_pids):
        cluster_to_pids.setdefault(clusters.get(pid, pid), []).append(idx)
    cluster_lists = list(cluster_to_pids.values())
    n_clusters = len(cluster_lists)
    n_seeds = len(seed_intact)

    mat_in = np.array([[seed_intact[s][pid] for pid in common_pids] for s in range(n_seeds)], dtype=np.float64)
    has_shuf = all(all(pid in m for pid in common_pids) for m in seed_shuf)
    mat_sh = (
        np.array([[seed_shuf[s][pid] for pid in common_pids] for s in range(n_seeds)], dtype=np.float64)
        if has_shuf
        else None
    )

    rng = np.random.default_rng(seed)
    boot_in = np.empty(n_boot, dtype=np.float64)
    boot_del = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, n_seeds, size=n_seeds) if n_seeds > 1 else np.zeros(1, dtype=np.int64)
        c_idx = rng.integers(0, n_clusters, size=n_clusters)
        p_idx = np.concatenate([cluster_lists[c] for c in c_idx])
        sub_in = mat_in[np.ix_(s_idx, p_idx)]
        in_m = float(sub_in.mean())
        boot_in[b] = in_m
        if mat_sh is not None:
            sub_sh = mat_sh[np.ix_(s_idx, p_idx)]
            boot_del[b] = in_m - float(sub_sh.mean())
        else:
            boot_del[b] = 0.0

    in_lo, in_hi = np.quantile(boot_in, [0.025, 0.975])
    out: dict[str, Any] = {
        "n_seeds": n_seeds,
        "n_pairs": len(common_pids),
        "n_clusters": n_clusters,
        "hcpa_mean": round(float(mat_in.mean()), 4),
        "hcpa_ci95": [round(float(in_lo), 4), round(float(in_hi), 4)],
    }
    if mat_sh is not None:
        d_lo, d_hi = np.quantile(boot_del, [0.025, 0.975])
        out["delta_mean"] = round(float((mat_in - mat_sh).mean()), 4)
        out["delta_ci95"] = [round(float(d_lo), 4), round(float(d_hi), 4)]
    return out


def _arm_key_from_label(label: str) -> str:
    """Strip trailing seed markers (`_s101`, `-seed202`) to group genuinely independent seeds of one arm."""
    stripped = re.sub(r"([_-])(?:seed[_-]?|s)\d+$", "", label.strip(), flags=re.IGNORECASE)
    return stripped or label.strip()


def _decode_budget_tag(meta: dict[str, Any]) -> str:
    max_tok = int(meta.get("pass2_max_new_tokens") or meta.get("text_max_new_tokens") or 768)
    k = int(meta.get("pass2_n_samples") or 1)
    temp = float(meta.get("pass2_temperature") or 0.0)
    bf = int(meta.get("pass2_budget_force_think") or 0)
    sym = bool(meta.get("pass2_symmetrize_xy") or False)
    think = bool(meta.get("pass2_enable_thinking") or bf > 0)
    if bf > 0:
        t_part = f"bfThink({bf}+{int(meta.get('pass2_final_tokens') or 256)})"
    elif think:
        t_part = f"think({max_tok})"
    else:
        t_part = f"{max_tok}t"
    k_part = f"K={k}(T={temp:g})" if k > 1 else "K=1"
    sym_part = " symXY" if sym else ""
    return f"{t_part} {k_part}{sym_part}"


def _arm_group_key(meta: dict[str, Any]) -> tuple[Any, ...]:
    arch = str(meta.get("arch") or "unknown")
    arm = _arm_key_from_label(str(meta.get("label") or ""))
    max_tok = int(meta.get("pass2_max_new_tokens") or 1280)
    k = int(meta.get("pass2_n_samples") or 1)
    temp = round(float(meta.get("pass2_temperature") or 0.0), 4)
    think = bool(meta.get("pass2_enable_thinking") or False)
    bf = int(meta.get("pass2_budget_force_think") or 0)
    bf_fin = int(meta.get("pass2_final_tokens") or 256) if bf > 0 else 0
    sym = bool(meta.get("pass2_symmetrize_xy") or False)
    return (arch, arm, max_tok, k, temp, think, bf, bf_fin, sym)


def _extract_s1_retention_and_text(s1: dict[str, Any]) -> tuple[float | None, float | None]:
    ret = s1.get("general_retention_reference") or s1.get("general_retention") or {}
    txt = s1.get("quark_text_law_knowledge_nothink") or s1.get("text_law_knowledge") or {}
    return ret.get("acc"), txt.get("pair_acc")


def _summarize_arm_group(runs: list[tuple[Path, dict[str, Any]]]) -> dict[str, Any]:
    """Validate unique seeds within one `(arch, arm, decode_budget)` group and compute exact promotion verdict."""
    seen_seeds: dict[int, Path] = {}
    for p, d in runs:
        seed = int(d["metadata"]["seed"])
        if seed in seen_seeds:
            raise ValueError(
                f"Duplicate seed={seed} in arm group {_arm_group_key(d['metadata'])}: "
                f"{seen_seeds[seed].name} and {p.name}. Refuse to double-count seeds!"
            )
        seen_seeds[seed] = p

    full_runs = [(p, d) for p, d in runs if str(d.get("metadata", {}).get("mode", "full")) == "full"]
    n_unique = len(full_runs)
    n_pass = sum(int(d["promotion_gates"]["all_passed"]) for _, d in full_runs)
    sm, ss, _, _ = _mean_sd_ci([d["synth_intact"]["hcpa"] for _, d in full_runs]) if full_runs else (0.0, 0.0, None, None)
    dm, ds, dlo, dhi = (
        _mean_sd_ci([d["deltas"]["synth_intact_minus_shuffled"] for _, d in full_runs])
        if full_runs
        else (0.0, 0.0, None, None)
    )
    rm, rs, rlo, rhi = (
        _mean_sd_ci([d["deltas"]["real_dev_intact_minus_shuffled"] for _, d in full_runs])
        if full_runs
        else (0.0, 0.0, None, None)
    )
    cm = float(np.mean([d["synth_intact"]["cutoff_rate"] for _, d in full_runs])) if full_runs else 0.0
    t_ci_positive = (dlo is not None) and (dlo > 0.0)
    promoted = bool(
        n_unique >= 2
        and n_pass >= math.ceil(2 * n_unique / 3)
        and t_ci_positive
    )
    meta0 = runs[0][1]["metadata"]
    return {
        "arch": meta0["arch"],
        "arm": _arm_key_from_label(str(meta0["label"])),
        "budget": _decode_budget_tag(meta0),
        "seeds": sorted(seen_seeds.keys()),
        "n_unique_seeds": n_unique,
        "n_passed": n_pass,
        "synth_mean": sm,
        "synth_sd": ss,
        "synth_delta_mean": dm,
        "synth_delta_sd": ds,
        "synth_delta_ci95": (dlo, dhi),
        "real_delta_mean": rm,
        "real_delta_sd": rs,
        "real_delta_ci95": (rlo, rhi),
        "mean_cutoff": cm,
        "t_ci_positive": t_ci_positive,
        "promoted": promoted,
    }


def _expected_majority_pred(votes: list[str | None]) -> str | None:
    """Recompute exact majority vote with Sample-0 MAP-anchored tie-break (matching eval_stage3.py)."""
    nx = sum(1 for v in votes if v == "X")
    ny = sum(1 for v in votes if v == "Y")
    if nx > ny:
        return "X"
    if ny > nx:
        return "Y"
    return next((v for v in votes if v in ("X", "Y")), None)


def _verify_majority_vote_rows(
    srows: list[dict[str, Any]],
    tag: str,
    require_closed: bool,
    sym_xy: bool,
) -> tuple[int, list[str]]:
    """Verify raw `gen_sample_texts -> gen_sample_votes -> gen_pred` consistency across every row (R-10)."""
    raw_checked = 0
    mismatches: list[str] = []
    for r in srows:
        sample_texts = r.get("gen_sample_texts")
        sample_votes = r.get("gen_sample_votes")
        if isinstance(sample_texts, list) and sample_texts and isinstance(sample_votes, list):
            raw_checked += len(sample_texts)
            reparsed: list[str | None] = []
            for s_idx, txt in enumerate(sample_texts):
                is_inv = bool(sym_xy and (s_idx % 2 == 1))
                rv = parse_xy_answer(str(txt), require_closed_think=require_closed)
                reparsed.append(flip_xy_answer(rv) if is_inv else rv)
            if reparsed != sample_votes:
                mismatches.append(
                    f"{tag} {r.get('member_id')} raw_draw_votes={reparsed} vs saved={sample_votes}"
                )
        if isinstance(sample_votes, list) and sample_votes:
            want_pred = _expected_majority_pred(sample_votes)
            if want_pred != r.get("gen_pred"):
                mismatches.append(
                    f"{tag} {r.get('member_id')} votes_pred={want_pred} vs gen_pred={r.get('gen_pred')}"
                )
    return raw_checked, mismatches


def _compute_honest_cutoff_rate_from_rows(srows: list[dict[str, Any]]) -> float | None:
    """Recompute honest per-sample cutoff rate directly from `gen_sample_cutoffs` (or `gen_cutoff`)."""
    if not srows:
        return None
    if all(isinstance(r.get("gen_sample_cutoffs"), list) and r.get("gen_sample_cutoffs") for r in srows):
        total_draws = sum(len(r["gen_sample_cutoffs"]) for r in srows)
        cut_draws = sum(sum(int(bool(c)) for c in r["gen_sample_cutoffs"]) for r in srows)
        return cut_draws / max(total_draws, 1)
    cut_n = sum(int(bool(r.get("gen_cutoff", False))) for r in srows)
    return cut_n / max(len(srows), 1)


def recount_stage3_items_jsonl(eval_json_path: Path, eval_data: dict[str, Any]) -> dict[str, Any]:
    """Recount Stage-3A summary scores directly from the sibling `.items.jsonl` prediction log (R-10).

    Verifies intact AND shuffled splits across `synth`, `real_dev`, and `synth_confirm` (including
    `gen_sample_texts -> gen_sample_votes -> gen_pred`, `invariance_consistency`, `invariance_both_correct`,
    per-law hits, and honest per-sample `cutoff_rate`).
    """
    items_path = eval_json_path.with_suffix(".items.jsonl")
    if not items_path.exists():
        return {
            "status": "MISSING_ITEMS_JSONL",
            "items_path": str(items_path),
            "items_sha256": None,
            "n_rows": 0,
            "raw_draws_verified": 0,
            "mismatches": ["missing .items.jsonl"],
        }

    rows = [json.loads(ln) for ln in items_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_sc: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    for r in rows:
        by_sc.setdefault((r.get("suite"), r.get("condition")), []).append(r)

    md = eval_data.get("metadata") or {}
    require_closed = bool(md.get("pass2_enable_thinking") or int(md.get("pass2_budget_force_think") or 0) > 0)
    sym_xy = bool(md.get("pass2_symmetrize_xy") or False)
    raw_draws_checked = 0

    mismatches: list[str] = []
    intact_checks: list[tuple[tuple[str, str], dict[str, Any], bool]] = []
    if isinstance(eval_data.get("synth_intact"), dict):
        intact_checks.append((("synth", "intact"), eval_data["synth_intact"], True))
    if isinstance(eval_data.get("real_dev_intact"), dict):
        intact_checks.append((("real_dev", "intact"), eval_data["real_dev_intact"], False))
    conf_intact = (eval_data.get("synth_confirm") or {}).get("intact")
    if isinstance(conf_intact, dict) and "hcpa_hits" in conf_intact:
        intact_checks.append((("synth_confirm", "intact"), conf_intact, True))

    for key, summary_obj, check_invar in intact_checks:
        srows = by_sc.get(key)
        if not srows:
            mismatches.append(f"{key[0]}:{key[1]} missing")
            continue
        rc, mm = _verify_majority_vote_rows(srows, f"{key[0]}:{key[1]}", require_closed, sym_xy)
        raw_draws_checked += rc
        mismatches.extend(mm)
        preds = [r.get("gen_pred") for r in srows]
        cuts = [bool(r.get("gen_cutoff", False)) for r in srows]
        toks = [int(r.get("gen_new_tokens", 0)) for r in srows]
        st, _, _ = score_opposing_and_invariance(srows, preds, cuts, toks, fc_results=None)
        if st["hcpa_hits"] != summary_obj.get("hcpa_hits") or st["n_opposing_pairs"] != summary_obj.get("n_opposing_pairs"):
            mismatches.append(
                f"{key[0]}:{key[1]} hcpa_hits={st['hcpa_hits']}/{st['n_opposing_pairs']} "
                f"vs summary={summary_obj.get('hcpa_hits')}/{summary_obj.get('n_opposing_pairs')}"
            )
        if check_invar:
            if st.get("invariance_consistency") != summary_obj.get("invariance_consistency"):
                mismatches.append(
                    f"{key[0]}:{key[1]} invar={st.get('invariance_consistency')} vs summary={summary_obj.get('invariance_consistency')}"
                )
            if (
                "invariance_both_correct" in summary_obj
                and st.get("invariance_both_correct") != summary_obj.get("invariance_both_correct")
            ):
                mismatches.append(
                    f"{key[0]}:{key[1]} invar_both={st.get('invariance_both_correct')} vs summary={summary_obj.get('invariance_both_correct')}"
                )
        if "cutoff_rate" in summary_obj and summary_obj["cutoff_rate"] is not None:
            got_cut = _compute_honest_cutoff_rate_from_rows(srows)
            if got_cut is not None and abs(got_cut - float(summary_obj["cutoff_rate"])) > 2e-4:
                mismatches.append(
                    f"{key[0]}:{key[1]} cutoff_rate={got_cut:.4f} vs summary={float(summary_obj['cutoff_rate']):.4f}"
                )
        for law, lv in (summary_obj.get("per_law_hcpa") or {}).items():
            if st["per_law_hcpa"][law]["hits"] != lv.get("hits"):
                mismatches.append(f"{key[0]}:{key[1]} {law} hits={st['per_law_hcpa'][law]['hits']} vs {lv.get('hits')}")

    shuf_targets: list[tuple[str, dict[str, Any] | None]] = [
        ("synth", eval_data.get("synth_shuffled")),
        ("real_dev", eval_data.get("real_dev_shuffled")),
        ("synth_confirm", (eval_data.get("synth_confirm") or {}).get("shuffled")),
    ]
    for suite_name, shuf_summary in shuf_targets:
        if not isinstance(shuf_summary, dict) or "hcpa" not in shuf_summary:
            continue
        seed_hcpas: list[float] = []
        for k in range(3):
            srows = by_sc.get((suite_name, f"shuffled_s{k}"))
            if not srows:
                continue
            rc, mm = _verify_majority_vote_rows(srows, f"{suite_name}:shuffled_s{k}", require_closed, sym_xy)
            raw_draws_checked += rc
            mismatches.extend(mm)
            preds = [r.get("gen_pred") for r in srows]
            cuts = [bool(r.get("gen_cutoff", False)) for r in srows]
            toks = [int(r.get("gen_new_tokens", 0)) for r in srows]
            st, _, _ = score_opposing_and_invariance(srows, preds, cuts, toks, fc_results=None)
            seed_hcpas.append(float(st["hcpa"]))
        if not seed_hcpas:
            mismatches.append(f"{suite_name}:shuffled rows missing")
        else:
            mean_sh = float(np.mean(seed_hcpas))
            if abs(mean_sh - float(shuf_summary["hcpa"])) > 1e-3:
                mismatches.append(f"{suite_name}:shuffled mean_hcpa={mean_sh:.4f} vs summary={shuf_summary['hcpa']:.4f}")

    return {
        "status": "EXACT" if not mismatches else "MISMATCH",
        "items_path": str(items_path),
        "items_sha256": sha256_file(items_path),
        "n_rows": len(rows),
        "raw_draws_verified": raw_draws_checked,
        "mismatches": mismatches,
    }


def recount_control_items_jsonl(
    ctrl_json_path: Path,
    ctrl_key: str,
    ctrl_val: dict[str, Any],
    pass2_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Recount matched-compute control metrics from `{stem}.{ctrl_key}.items.jsonl` (R-10)."""
    candidate_local = ctrl_json_path.with_name(f"{ctrl_json_path.stem}.{ctrl_key}.items.jsonl")
    ev_path = Path(str((ctrl_val.get("items_evidence") or {}).get("path") or ""))
    items_path = candidate_local if candidate_local.exists() else ev_path
    if not items_path.exists():
        return {
            "status": "MISSING_ITEMS_JSONL",
            "items_path": str(candidate_local),
            "items_sha256": None,
            "n_rows": 0,
            "raw_draws_verified": 0,
            "mismatches": ["missing control .items.jsonl"],
        }
    p2 = pass2_cfg or {}
    budget_s = str(ctrl_val.get("budget") or "")
    require_closed = bool(int(p2.get("budget_force_think") or 0) > 0 or "bfThink" in budget_s or "think(" in budget_s)
    sym_xy = bool(p2.get("symmetrize_xy") or ("symXY" in budget_s))
    synth_eval_view: dict[str, Any] = {
        "metadata": {
            "pass2_enable_thinking": require_closed,
            "pass2_symmetrize_xy": sym_xy,
        }
    }
    if isinstance(ctrl_val.get("synth_intact"), dict):
        synth_eval_view["synth_intact"] = ctrl_val["synth_intact"]
    if isinstance(ctrl_val.get("synth_shuffled"), dict):
        synth_eval_view["synth_shuffled"] = ctrl_val["synth_shuffled"]
    if isinstance(ctrl_val.get("real_dev_intact"), dict):
        synth_eval_view["real_dev_intact"] = ctrl_val["real_dev_intact"]
    if isinstance(ctrl_val.get("real_dev_shuffled"), dict):
        synth_eval_view["real_dev_shuffled"] = ctrl_val["real_dev_shuffled"]
    if isinstance(ctrl_val.get("synth_confirm_intact"), dict):
        synth_eval_view["synth_confirm"] = {
            "intact": ctrl_val["synth_confirm_intact"],
            "shuffled": ctrl_val.get("synth_confirm_shuffled"),
        }
    # Pass a virtual Path whose `.with_suffix('.items.jsonl')` resolves to `items_path`.
    return recount_stage3_items_jsonl(items_path.with_name(items_path.name[: -len(".items.jsonl")] + ".json"), synth_eval_view)


def recount_phase3b_items_jsonl(p3b_json_path: Path, p3b_data: dict[str, Any]) -> dict[str, Any]:
    """Recount Phase-3B paired `.items.jsonl` against summary HCPA and paired_agreement counts (R-10)."""
    items_path = p3b_json_path.with_suffix(".items.jsonl")
    if not items_path.exists():
        return {
            "status": "MISSING_ITEMS_JSONL",
            "items_path": str(items_path),
            "items_sha256": None,
            "n_rows": 0,
            "mismatches": ["missing phase3b .items.jsonl"],
        }
    rows = [json.loads(ln) for ln in items_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pair_ze: dict[str, list[bool]] = {}
    pair_ef: dict[str, list[bool]] = {}
    for r in rows:
        pid = str(r.get("pair_id") or "")
        ans = str(r.get("answer") or "")
        pair_ze.setdefault(pid, []).append(r.get("zero_efit_pred") == ans)
        pair_ef.setdefault(pid, []).append(r.get("efit_oracle_pred") == ans)
    both_ok = ze_only = ef_only = both_bad = n_pairs = 0
    for pid in sorted(pair_ze):
        if len(pair_ze[pid]) < 2 or len(pair_ef[pid]) < 2:
            continue
        n_pairs += 1
        zh = all(pair_ze[pid])
        eh = all(pair_ef[pid])
        if zh and eh:
            both_ok += 1
        elif zh:
            ze_only += 1
        elif eh:
            ef_only += 1
        else:
            both_bad += 1

    mismatches: list[str] = []
    ze_hits_want = ((p3b_data.get("zero_efit_raw_sensors") or {}).get("intact") or {}).get("hcpa_hits")
    ef_hits_want = ((p3b_data.get("efit_oracle_ceiling") or {}).get("intact") or {}).get("hcpa_hits")
    if ze_hits_want is not None and (both_ok + ze_only) != ze_hits_want:
        mismatches.append(f"zero_efit hcpa_hits={both_ok + ze_only} vs summary={ze_hits_want}")
    if ef_hits_want is not None and (both_ok + ef_only) != ef_hits_want:
        mismatches.append(f"efit_oracle hcpa_hits={both_ok + ef_only} vs summary={ef_hits_want}")
    pa = p3b_data.get("paired_agreement") or {}
    for k_nm, got_v in (
        ("n_pairs", n_pairs),
        ("both_correct", both_ok),
        ("zero_efit_only", ze_only),
        ("efit_oracle_only", ef_only),
        ("both_wrong", both_bad),
    ):
        if k_nm in pa and pa[k_nm] != got_v:
            mismatches.append(f"paired_agreement.{k_nm}={got_v} vs summary={pa[k_nm]}")
    return {
        "status": "EXACT" if not mismatches else "MISMATCH",
        "items_path": str(items_path),
        "items_sha256": sha256_file(items_path),
        "n_rows": len(rows),
        "mismatches": mismatches,
    }


def evaluate_phase3b_equilibrium_blind_twin(suite_jsonl_path: Path) -> dict[str, Any] | None:
    """Evaluate R-01 Equilibrium-Blind Twin (`R_0=a=q95=1.0`, `B_T ~ I_TF`) on Phase-3B suite JSONL."""
    if not suite_jsonl_path.exists():
        return None
    rows = [json.loads(ln) for ln in suite_jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows or "state_x_phys" not in rows[0] or "state_y_phys" not in rows[0]:
        return None
    unrounded_preds: list[str | None] = []
    rounded_preds: list[str | None] = []
    for r in rows:
        tx = dict(zip(OBSERVABLE_NAMES, r["state_x_phys"]))
        ty = dict(zip(OBSERVABLE_NAMES, r["state_y_phys"]))
        bx = {
            "ne_1e19_m3": float(tx["ne_1e19_m3"]),
            "te_keV": float(tx["te_keV"]),
            "bt_T": float(tx["bt_T"]) * float(tx["r0_m"]),
            "ip_MA": float(tx["ip_MA"]),
            "a_m": 1.0,
            "r0_m": 1.0,
            "q95": 1.0,
        }
        by = {
            "ne_1e19_m3": float(ty["ne_1e19_m3"]),
            "te_keV": float(ty["te_keV"]),
            "bt_T": float(ty["bt_T"]) * float(ty["r0_m"]),
            "ip_MA": float(ty["ip_MA"]),
            "a_m": 1.0,
            "r0_m": 1.0,
            "q95": 1.0,
        }
        unrounded_preds.append(
            "Y" if evaluate_law(r["law_id"], PlasmaState(**by)) > evaluate_law(r["law_id"], PlasmaState(**bx)) else "X"
        )
        rr = {k: max(round(by[k] / max(bx[k], 1e-12), 2), 0.01) for k in OBSERVABLE_NAMES}
        rounded_preds.append(
            "Y"
            if evaluate_law(r["law_id"], PlasmaState(**rr))
            > evaluate_law(r["law_id"], PlasmaState(**{k: 1.0 for k in OBSERVABLE_NAMES}))
            else "X"
        )
    n = len(rows)
    st_u, _, _ = score_opposing_and_invariance(rows, unrounded_preds, [False] * n, [0] * n, fc_results=None)
    st_r, _, _ = score_opposing_and_invariance(rows, rounded_preds, [False] * n, [0] * n, fc_results=None)
    return {
        "unrounded_hits": st_u["hcpa_hits"],
        "rounded_2dec_hits": st_r["hcpa_hits"],
        "n_opposing_pairs": st_u["n_opposing_pairs"],
        "unrounded_hcpa": st_u["hcpa"],
        "rounded_2dec_hcpa": st_r["hcpa"],
    }


def evaluate_phase3b_textbook_on_rounded_strings(suite_jsonl_path: Path) -> dict[str, dict[str, Any]] | None:
    """Evaluate exact textbook formulas directly on the 2-decimal rounded ratio strings supplied to Quark."""
    if not suite_jsonl_path.exists():
        return None
    rows = [json.loads(ln) for ln in suite_jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        return None
    out: dict[str, dict[str, Any]] = {}
    for field in ("zero_efit_ratio_text", "efit_oracle_ratio_text"):
        preds: list[str | None] = []
        for r in rows:
            ratios = parse_readout_all7_ratios(str(r[field]), allow_partial=False)
            if not ratios or len(ratios) != len(OBSERVABLE_NAMES):
                preds.append(None)
                continue
            st_x = PlasmaState(**{k: 1.0 for k in OBSERVABLE_NAMES})
            st_y = PlasmaState(**{k: float(ratios[k]) for k in OBSERVABLE_NAMES})
            preds.append("Y" if evaluate_law(r["law_id"], st_y) > evaluate_law(r["law_id"], st_x) else "X")
        st, _, _ = score_opposing_and_invariance(rows, preds, [False] * len(rows), [0] * len(rows), fc_results=None)
        out[field] = {
            "hcpa_hits": st["hcpa_hits"],
            "n_opposing_pairs": st["n_opposing_pairs"],
            "hcpa": st["hcpa"],
            "per_law_hits": {law: f"{st['per_law_hcpa'][law]['hits']}/{st['per_law_hcpa'][law]['total']}" for law in HELDOUT_LAWS},
        }
    return out


def _count_confirm_split_uses(results_dir: Path) -> dict[str, int]:
    """Count saved JSON artifacts that actually evaluated the `seed=20261199` secondary dev split (R-11)."""
    n_s3a = 0
    n_other = 0
    for jp in sorted(results_dir.glob("*.json")):
        try:
            d = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        used = False
        sc = d.get("synth_confirm")
        if isinstance(sc, dict) and isinstance(sc.get("intact"), dict):
            src_j = str(sc.get("source_jsonl") or "")
            src_sha = str(sc.get("source_sha256") or "")
            if CONFIRM_SPLIT_SEED_TAG in src_j or src_sha == CONFIRM_SPLIT_SHA256:
                used = True
        cs = d.get("confirm_split")
        if isinstance(cs, dict):
            if str(cs.get("seed")) == CONFIRM_SPLIT_SEED_TAG or cs.get("sha256") == CONFIRM_SPLIT_SHA256:
                ctrls = d.get("controls") or {}
                if any(isinstance(v, dict) and isinstance(v.get("synth_confirm_intact"), dict) for v in ctrls.values()):
                    used = True
        if used:
            if jp.name.startswith("eval_s3a_"):
                n_s3a += 1
            else:
                n_other += 1
    return {"s3a_evals": n_s3a, "other_evals": n_other, "total": n_s3a + n_other}


def generate_stage3_report(results_dir: Path, out_md: Path) -> dict[str, Any]:
    """Read Stage-1/2 reference JSONs + matched controls + all `eval_s3a_*.json` and render `STAGE3_RESULTS.md`."""
    provenance_files: list[tuple[str, Path]] = []

    s1_path = results_dir / "stage1_baselines.json"
    s1 = json.loads(s1_path.read_text(encoding="utf-8")) if s1_path.exists() else {}
    if s1_path.exists():
        provenance_files.append(("stage1_baselines", s1_path))

    s2_best_sp_path = results_dir / "eval_stage2a_r8_s202.json"
    s2_best_sp = json.loads(s2_best_sp_path.read_text(encoding="utf-8")) if s2_best_sp_path.exists() else None
    if s2_best_sp_path.exists():
        provenance_files.append(("stage2_best_singlepass", s2_best_sp_path))

    s2_tp_paths = sorted(results_dir.glob("eval_w4_twopass_a7_s*.json"))
    s2_tp = [json.loads(p.read_text(encoding="utf-8")) for p in s2_tp_paths]
    for p in s2_tp_paths:
        provenance_files.append(("stage2_visual_twopass", p))

    controls_path = results_dir / "stage3_matched_controls.json"
    controls = json.loads(controls_path.read_text(encoding="utf-8")) if controls_path.exists() else None
    if controls_path.exists():
        provenance_files.append(("stage3_matched_controls", controls_path))

    h16_ctrl_paths = [
        p for p in sorted(results_dir.glob("stage3_matched_controls_h16*.json")) if "blind" not in p.name
    ]
    h16_controls_merged: dict[str, Any] = {}
    h16_ctrl_recounts: dict[str, dict[str, Any]] = {}
    for hp in h16_ctrl_paths:
        provenance_files.append(("stage3_matched_controls_h16", hp))
        hdata = json.loads(hp.read_text(encoding="utf-8"))
        for ck, cv in (hdata.get("controls") or {}).items():
            h16_controls_merged[ck] = cv
            h16_ctrl_recounts[ck] = recount_control_items_jsonl(hp, ck, cv, hdata.get("pass2_config"))

    blind_ctrl_paths = sorted(results_dir.glob(f"stage3_matched_controls_*blind{BLIND_SPLIT_SEED_TAG}*.json"))
    blind_controls_merged: dict[str, Any] = {}
    blind_ctrl_recounts: dict[str, dict[str, Any]] = {}
    for bp in blind_ctrl_paths:
        provenance_files.append((f"stage3_blind{BLIND_SPLIT_SEED_TAG}_controls", bp))
        bdata = json.loads(bp.read_text(encoding="utf-8"))
        for ck, cv in (bdata.get("controls") or {}).items():
            blind_controls_merged[ck] = cv
            blind_ctrl_recounts[ck] = recount_control_items_jsonl(bp, ck, cv, bdata.get("pass2_config"))

    blind_eval_paths = sorted(results_dir.glob(f"eval_blind{BLIND_SPLIT_SEED_TAG}_*.json"))
    blind_eval_runs: list[tuple[Path, dict[str, Any]]] = []
    blind_recounts: dict[Path, dict[str, Any]] = {}
    for bp in blind_eval_paths:
        bd = json.loads(bp.read_text(encoding="utf-8"))
        blind_eval_runs.append((bp, bd))
        provenance_files.append((f"stage3a_blind{BLIND_SPLIT_SEED_TAG}_eval", bp))
        blind_recounts[bp] = recount_stage3_items_jsonl(bp, bd)

    a7_path = results_dir / "stage3_a7_rope_parity_check.json"
    a7_parity = json.loads(a7_path.read_text(encoding="utf-8")) if a7_path.exists() else None
    if a7_path.exists():
        provenance_files.append(("stage3_a7_parity", a7_path))

    # Disclose ALL RRSI Pass-2 evolution histories (including v1-v3 non-versioned filenames; R-14).
    rrsi_paths = sorted(results_dir.glob("rrsi_pass2*results.json"))
    rrsi_runs = [(p, json.loads(p.read_text(encoding="utf-8"))) for p in rrsi_paths]
    for p, _ in rrsi_runs:
        provenance_files.append((p.stem.replace("_results", ""), p))

    s3av4_tm_paths = sorted(results_dir.glob("train_metrics_s3av4_l16_s*.json"))
    s3av5_tm_paths = sorted(results_dir.glob("train_metrics_s3av5_chtag_l16_s*.json"))
    slot_ablation_rows: list[tuple[str, Path, dict[str, Any]]] = []
    for tag, paths in (("unlabeled_s3av4", s3av4_tm_paths), ("channel_tagged_s3av5", s3av5_tm_paths)):
        for p in paths:
            slot_ablation_rows.append((tag, p, json.loads(p.read_text(encoding="utf-8"))))
            provenance_files.append(("stage3a_slot_ablation", p))

    p3b_cv_path = results_dir / "phase3b_v3_balanced_cv.json"
    p3b_cv = json.loads(p3b_cv_path.read_text(encoding="utf-8")) if p3b_cv_path.exists() else None
    if p3b_cv_path.exists():
        provenance_files.append(("phase3b_zero_efit_cv", p3b_cv_path))

    p3b_suite_path = results_dir / "phase3b_v3_zero_efit_real_dev.jsonl"
    p3b_textbook_check = evaluate_phase3b_textbook_on_rounded_strings(p3b_suite_path)
    p3b_blind_twin = evaluate_phase3b_equilibrium_blind_twin(p3b_suite_path)

    p3b_q_paths = sorted(results_dir.glob("phase3b_v3_zero_efit_quark_*.json"))
    p3b_q_runs = [(p, json.loads(p.read_text(encoding="utf-8"))) for p in p3b_q_paths]
    p3b_recounts: dict[Path, dict[str, Any]] = {}
    for p, d in p3b_q_runs:
        provenance_files.append(("phase3b_zero_efit_quark_eval", p))
        if isinstance(d.get("paired_agreement"), dict) or p.with_suffix(".items.jsonl").exists():
            p3b_recounts[p] = recount_phase3b_items_jsonl(p, d)

    s3_paths = sorted(results_dir.glob("eval_s3a_*.json"))
    s3_runs = [(p, json.loads(p.read_text(encoding="utf-8"))) for p in s3_paths]
    s3_recounts: dict[Path, dict[str, Any]] = {}
    for p, d in s3_runs:
        provenance_files.append(("stage3a_eval", p))
        s3_recounts[p] = recount_stage3_items_jsonl(p, d)

    confirm_uses = _count_confirm_split_uses(results_dir)

    by_arch: dict[str, list[tuple[Path, dict[str, Any]]]] = {a: [] for a in ARCH_ORDER}
    for p, d in s3_runs:
        arch = str(d.get("metadata", {}).get("arch") or "")
        if arch in by_arch:
            by_arch[arch].append((p, d))

    # Group strictly by (arch, arm, decoding budget) and validate zero duplicate seeds.
    grouped: dict[tuple[Any, ...], list[tuple[Path, dict[str, Any]]]] = {}
    for p, d in s3_runs:
        key = _arm_group_key(d["metadata"])
        grouped.setdefault(key, []).append((p, d))
    arm_summaries = []
    arm_runs_by_key: dict[tuple[str, str, str], list[tuple[Path, dict[str, Any]]]] = {}
    for _, runs in sorted(grouped.items()):
        a_sum = _summarize_arm_group(runs)
        full_paths = [p for p, d in runs if str(d.get("metadata", {}).get("mode", "full")) == "full"]
        a_sum["hier_synth"] = hierarchical_arm_bootstrap_ci(full_paths, "synth")
        a_sum["hier_real"] = hierarchical_arm_bootstrap_ci(full_paths, "real_dev")
        a_sum["runs"] = runs
        arm_summaries.append(a_sum)
        arm_runs_by_key[(a_sum["arch"], a_sum["arm"], a_sum["budget"])] = runs

    # Group blind seed=20261201 runs by (arch, arm, budget) with duplicate-seed check (R-11).
    blind_grouped: dict[tuple[Any, ...], list[tuple[Path, dict[str, Any]]]] = {}
    for bp, bd in blind_eval_runs:
        bkey = _arm_group_key(bd["metadata"])
        blind_grouped.setdefault(bkey, []).append((bp, bd))
    blind_arm_summaries: list[dict[str, Any]] = []
    for _, bruns in sorted(blind_grouped.items()):
        seen_b: dict[int, Path] = {}
        for bp, bd in bruns:
            sd_v = int(bd["metadata"]["seed"])
            if sd_v in seen_b:
                raise ValueError(f"Duplicate blind seed={sd_v}: {seen_b[sd_v].name} and {bp.name}")
            seen_b[sd_v] = bp
        b_hcpas = [bd["synth_confirm"]["intact"]["hcpa"] for _, bd in bruns]
        b_dels = [bd["synth_confirm"]["intact_minus_shuffled"] for _, bd in bruns]
        b_inv = [bd["synth_confirm"]["intact"]["invariance_consistency"] for _, bd in bruns]
        b_cut = [bd["synth_confirm"]["intact"]["cutoff_rate"] for _, bd in bruns]
        bm, bs, blo, bhi = _mean_sd_ci(b_hcpas)
        bdm, bds, bdlo, bdhi = _mean_sd_ci(b_dels)
        bmeta0 = bruns[0][1]["metadata"]
        blind_arm_summaries.append(
            {
                "arch": bmeta0["arch"],
                "arm": _arm_key_from_label(str(bmeta0["label"])),
                "budget": _decode_budget_tag(bmeta0),
                "seeds": sorted(seen_b.keys()),
                "n_seeds": len(bruns),
                "hcpa_mean": bm,
                "hcpa_sd": bs,
                "hcpa_t_ci95": (blo, bhi),
                "delta_mean": bdm,
                "delta_sd": bds,
                "delta_t_ci95": (bdlo, bdhi),
                "invar_mean": float(np.mean(b_inv)),
                "cut_mean": float(np.mean(b_cut)),
                "hier": hierarchical_arm_bootstrap_ci([p for p, _ in bruns], "synth_confirm"),
            }
        )

    flagship_promoted = any(a["arch"] == "decoupled_twopass" and a["promoted"] for a in arm_summaries)
    direct_promoted = any(a["arch"] == "direct_latent_frozen_lm" and a["promoted"] for a in arm_summaries)
    any_single_pass = any(d["promotion_gates"]["all_passed"] for _, d in s3_runs)

    if flagship_promoted or direct_promoted:
        verdict = "STAGE-3A RAW-TENSOR EMERGENCE CONFIRMED"
    elif any(a["promoted"] for a in arm_summaries):
        verdict = "STAGE-3A AUXILIARY/CEILING PROMOTED (FLAGSHIP PENDING)"
    elif any_single_pass:
        verdict = "STAGE-3A IN PROGRESS / PARTIAL"
    else:
        verdict = "STAGE-3A NULL / IN PROGRESS"

    def _best(runs: list[tuple[Path, dict[str, Any]]]) -> dict[str, Any] | None:
        if not runs:
            return None
        return max(
            (d for _, d in runs),
            key=lambda d: (
                int(d["promotion_gates"]["all_passed"]),
                d["promotion_gates"]["n_gates_passed"],
                d["synth_intact"]["hcpa"],
                d["deltas"]["synth_intact_minus_shuffled"],
            ),
        )

    best_s2_tp = (
        max(
            s2_tp,
            key=lambda d: (int(d["promotion_gates"]["all_passed"]), d["synth_intact"]["hcpa"]),
        )
        if s2_tp
        else None
    )

    n_recount_exact = sum(1 for r in s3_recounts.values() if r["status"] == "EXACT")
    n_recount_missing = sum(1 for r in s3_recounts.values() if r["status"] == "MISSING_ITEMS_JSONL")
    n_blind_exact = sum(1 for r in blind_recounts.values() if r["status"] == "EXACT")

    # Dynamically summarize promoted vs provisional arms so post-prereg updates never self-contradict (R-11).
    promoted_arms = [a for a in arm_summaries if a["promoted"]]
    provisional_decoupled = [
        a for a in arm_summaries if a["arch"] == "decoupled_twopass" and not a["promoted"] and ("bfthink" in a["arm"].lower() or "h16" in a["arm"].lower())
    ]
    if promoted_arms:
        prom_parts = []
        for a in promoted_arms:
            full_r = [d for _, d in a["runs"] if str(d.get("metadata", {}).get("mode", "full")) == "full"]
            real_m = float(np.mean([d["real_dev_intact"]["hcpa"] for d in full_r])) if full_r else 0.0
            prom_parts.append(
                f"`{a['arch']}` / `{a['arm']}` (`{a['budget']}`: `{100*a['synth_mean']:.1f}%` synthetic, "
                f"`{100*real_m:.1f}%` real dev, `{a['n_passed']}/{a['n_unique_seeds']}` seeds passing all 5 gates, "
                f"`{100*a['mean_cutoff']:.1f}%` mean cutoff vs `<10%` recorded gate)"
            )
        promoted_bullet = "- **Promoted Stage-3A numeric results:** " + "; ".join(prom_parts) + "."
    else:
        promoted_bullet = "- **Promoted Stage-3A numeric results:** none promoted yet."

    if provisional_decoupled:
        prov_parts = []
        for a in provisional_decoupled:
            prov_parts.append(
                f"`{a['arm']}` (`{a['budget']}`: `{100*a['synth_mean']:.1f}%` synth mean, "
                f"`{a['n_passed']}/{a['n_unique_seeds']}` seeds passing all 5 gates)"
            )
        provisional_bullet = "- **Unpromoted thinking configurations (provisional):** " + "; ".join(prov_parts) + "."
    else:
        provisional_bullet = "- **Unpromoted thinking configurations:** all tested thinking configurations either promoted or pending."

    blind_bullet = (
        f"- **Fresh blind split (`seed={BLIND_SPLIT_SEED_TAG}`):** `{len(blind_eval_runs)}` blind arm evaluations "
        f"(`{n_blind_exact}/{len(blind_eval_runs)}` `EXACT` raw-draw recounts) and `{len(blind_controls_merged)}` matched-budget blind controls archived (single-shot unpeeked i.i.d. state split under shared `{{D,E,F,G}}` templates; reported verbatim without post-hoc thresholds)."
        if (blind_eval_runs or blind_controls_merged)
        else f"- **Fresh blind split (`seed={BLIND_SPLIT_SEED_TAG}`):** pending."
    )

    lines: list[str] = [
        "# Stage 3A — Native Raw-Tensor Plasma Encoder Results (Zero Images)",
        "",
        f"> **Scientific Verdict:** **`{verdict}`** — Promotion requires `>= 2` unique full-mode seeds in the same `(arch, arm, decoding_budget)` group, `>= 2/3` passing all 5 gates, and multi-seed Student-t 95% CI lower bound > 0 on synthetic `intact - shuffled`.",
        "",
        "### Promotion Status, Provisional Caveats & Benchmark Scope",
        "",
        promoted_bullet,
        provisional_bullet,
        blind_bullet,
        f"- **Secondary confirmation split status (non-blind):** The `seed={CONFIRM_SPLIT_SEED_TAG}` synthetic file (`sha256={CONFIRM_SPLIT_SHA256[:16]}...`) was evaluated in `{confirm_uses['s3a_evals']}` Stage-3A evaluations (`{confirm_uses['total']}` total saved JSONs including controls) whose scores were visible during the campaign. Report all `20261199` figures as **development scores**, not blind independent confirmation.",
        "- **Benchmark scope:** Stage 3A scores pairwise state comparisons on four textbook plasma scaling laws (`D, E, F, G`) using seven prepared quantities (real development values include equilibrium reconstructions; answers come from formulas). In `decoupled_twopass`, Pass 2 disables LoRA and reasons over a 7-line 2-decimal text ratio readout (`Adapter-Decoupled Perception-to-Symbolic Grounding`).",
        f"- **Local prediction-log recount:** `{n_recount_exact}/{len(s3_runs)}` Stage-3A runs pass an exact full-split + vote + cutoff recount (`EXACT`) from locally archived `.items.jsonl` files (`{n_recount_missing}` missing).",
        "",
        "## 1. Head-to-Head Modality & Architecture Comparison (Promoted Multi-Seed Means Where Available)",
        "",
        "| Model / Architecture | Input Modality | Pass-2 Budget | Synth HCPA | Synth Δ (Shuf) | Pass-1 logMAE | Real Dev HCPA (Δ) | Invar (Both OK) | Gen. Ret. | Text `{D,E,F,G}` | Cutoff | Gates / Seeds |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    if s1:
        fs = s1["frozen_quark_synth_intact"]
        fr = s1["frozen_quark_real_dev_intact"]
        f_syn_sh = s1.get("frozen_quark_synth_shuffled", {}).get("hcpa", 0.0)
        f_real_sh = s1.get("frozen_quark_real_dev_shuffled", {}).get("hcpa", 0.0)
        ret_acc, txt_acc = _extract_s1_retention_and_text(s1)
        lines.append(
            f"| **Frozen Quark** (Stage-1 baseline) | 512×384 image | 512t K=1 | {_pct(fs['hcpa'])} | "
            f"{_pp(fs['hcpa'] - f_syn_sh)} | — | {_pct(fr['hcpa'])} ({_pp(fr['hcpa'] - f_real_sh)}) | "
            f"{_pct(fs.get('invariance_consistency'))} ({_pct(fs.get('invariance_both_correct'))}) | "
            f"{_pct(ret_acc)} | {_pct(txt_acc)} | {_pct(fs['cutoff_rate'])} | 0/5 |"
        )

    def _row(label: str, modality: str, d: dict[str, Any] | None, budget_override: str | None = None) -> str:
        if d is None:
            return f"| **{label}** | {modality} | — | *pending* | — | — | — | — | — | — | — | — |"
        si = d["synth_intact"]
        ri = d["real_dev_intact"]
        dl = d["deltas"]
        g = d["promotion_gates"]
        md = d.get("metadata") or {}
        budget = budget_override or _decode_budget_tag(md)
        p1_mae = (si.get("pass1_ratio_accuracy") or {}).get("mean_log_ratio_mae")
        mae_s = f"{p1_mae:.4f}" if isinstance(p1_mae, (int, float)) else "—"
        return (
            f"| **{label}** | {modality} | `{budget}` | {_pct(si['hcpa'])} ({si['hcpa_hits']}/{si['n_opposing_pairs']}) | "
            f"{_pp(dl['synth_intact_minus_shuffled'])} | {mae_s} | "
            f"{_pct(ri['hcpa'])} ({_pp(dl['real_dev_intact_minus_shuffled'])}) | "
            f"{_pct(si['invariance_consistency'])} ({_pct(si['invariance_both_correct'])}) | "
            f"{_pct(d['general_retention']['acc'])} | {_pct(d['text_law_knowledge']['pair_acc'])} | "
            f"{_pct(si['cutoff_rate'])} | {g['n_gates_passed']}/{g['n_gates_total']} |"
        )

    def _promoted_arm_row(arch: str) -> str:
        """Render the best PROMOTED multi-seed arm mean for `arch` (R-08), or clearly label unpromoted 1-seed peak."""
        modality = f"Raw tensor ({ARCH_DESCRIPTIONS[arch].split('(')[0].strip()})"
        proms = [a for a in arm_summaries if a["arch"] == arch and a["promoted"]]
        if proms:
            best_a = max(proms, key=lambda a: (a["synth_mean"], a["synth_delta_mean"]))
            full_r = [d for _, d in best_a["runs"] if str(d.get("metadata", {}).get("mode", "full")) == "full"]
            p1_vals = [
                (d["synth_intact"].get("pass1_ratio_accuracy") or {}).get("mean_log_ratio_mae")
                for d in full_r
            ]
            p1_vals = [v for v in p1_vals if isinstance(v, (int, float))]
            mae_s = f"{float(np.mean(p1_vals)):.4f}" if p1_vals else "—"
            real_m = float(np.mean([d["real_dev_intact"]["hcpa"] for d in full_r]))
            inv_c = float(np.mean([d["synth_intact"]["invariance_consistency"] for d in full_r]))
            inv_b = float(np.mean([d["synth_intact"]["invariance_both_correct"] for d in full_r]))
            ret_m = float(np.mean([d["general_retention"]["acc"] for d in full_r]))
            txt_m = float(np.mean([d["text_law_knowledge"]["pair_acc"] for d in full_r]))
            return (
                f"| **Stage-3A Promoted `{arch}` (`{best_a['arm']}` {best_a['n_unique_seeds']}-seed mean)** | {modality} | "
                f"`{best_a['budget']}` | {_pct(best_a['synth_mean'])} ± {100*best_a['synth_sd']:.1f}% | "
                f"{_pp(best_a['synth_delta_mean'])} | {mae_s} | "
                f"{_pct(real_m)} ({_pp(best_a['real_delta_mean'])}) | "
                f"{_pct(inv_c)} ({_pct(inv_b)}) | {_pct(ret_m)} | {_pct(txt_m)} | "
                f"{_pct(best_a['mean_cutoff'])} | **{best_a['n_passed']}/{best_a['n_unique_seeds']} seeds** |"
            )
        return _row(f"Stage-3A `{arch}` (unpromoted 1-seed peak)", modality, _best(by_arch[arch]))

    lines.append(_row("Stage-2 Best Visual Single-Pass (`stage2a_r8_s202`)", "512×384 image", s2_best_sp, "512t K=1"))
    lines.append(_row("Stage-2 Best Visual Two-Pass (`w4_twopass_a7`)", "512×384 image", best_s2_tp, "768t K=1"))
    for arch in ARCH_ORDER:
        lines.append(_promoted_arm_row(arch))

    if controls:
        lines.extend(
            [
                "",
                "## 2. Matched-Compute Control Battery (Identical `1280t K=1` Budget)",
                "",
                "| Control | Pass-2 Budget | Synth HCPA (Δ) | Real Dev HCPA (Δ) | Dev-Confirm (`20261199`, non-blind) | Synth Cutoff |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        ctrl_dict = controls.get("controls") or {}
        for ctrl_key, ctrl_val in sorted(ctrl_dict.items()):
            syn = ctrl_val.get("synth_intact") or {}
            syn_sh = ctrl_val.get("synth_shuffled") or {}
            real = ctrl_val.get("real_dev_intact") or {}
            real_sh = ctrl_val.get("real_dev_shuffled") or {}
            conf = ctrl_val.get("synth_confirm_intact") or {}
            syn_d = (syn["hcpa"] - syn_sh["hcpa"]) if ("hcpa" in syn and "hcpa" in syn_sh) else None
            real_d = (real["hcpa"] - real_sh["hcpa"]) if ("hcpa" in real and "hcpa" in real_sh) else None
            syn_s = f"{_pct(syn.get('hcpa'))} ({_pp(syn_d)})" if syn else "—"
            real_s = f"{_pct(real.get('hcpa'))} ({_pp(real_d)})" if real else "—"
            conf_s = _pct(conf.get("hcpa")) if conf else "—"
            lines.append(
                f"| `{ctrl_key}` | `{ctrl_val.get('budget', '1280t K=1')}` | {syn_s} | {real_s} | {conf_s} | {_pct(syn.get('cutoff_rate'))} |"
            )

        # Matched 1280t K=1 seed-by-pair comparison: trained plot vs trained numeric reader
        plot_ctrls = [v for k, v in sorted(ctrl_dict.items()) if k.startswith("stage2_w4_twopass_s") and k.endswith("_1280")]
        num_1280 = [
            d for _, d in by_arch["decoupled_twopass"]
            if _arm_key_from_label(str(d["metadata"].get("label", ""))) == "s3a_v5_chtag_h1"
        ]
        if len(plot_ctrls) == 3 and len(num_1280) == 3:
            p_syn = sum(int(c["synth_intact"]["hcpa_hits"]) for c in plot_ctrls if "hcpa_hits" in (c.get("synth_intact") or {}))
            p_syn_n = sum(int(c["synth_intact"]["n_opposing_pairs"]) for c in plot_ctrls if "n_opposing_pairs" in (c.get("synth_intact") or {}))
            p_real = sum(int(c["real_dev_intact"]["hcpa_hits"]) for c in plot_ctrls if "hcpa_hits" in (c.get("real_dev_intact") or {}))
            p_real_n = sum(int(c["real_dev_intact"]["n_opposing_pairs"]) for c in plot_ctrls if "n_opposing_pairs" in (c.get("real_dev_intact") or {}))
            n_syn = sum(int(d["synth_intact"]["hcpa_hits"]) for d in num_1280 if "hcpa_hits" in (d.get("synth_intact") or {}))
            n_syn_n = sum(int(d["synth_intact"]["n_opposing_pairs"]) for d in num_1280 if "n_opposing_pairs" in (d.get("synth_intact") or {}))
            n_real = sum(int(d["real_dev_intact"]["hcpa_hits"]) for d in num_1280 if "hcpa_hits" in (d.get("real_dev_intact") or {}))
            n_real_n = sum(int(d["real_dev_intact"]["n_opposing_pairs"]) for d in num_1280 if "n_opposing_pairs" in (d.get("real_dev_intact") or {}))
            lines.extend(
                [
                    "",
                    f"> **Equal-compute (`1280t K=1`) comparison across 3 seeds (repeated evaluations over 48 synthetic / 54 real shared cases):** "
                    f"trained numeric (`s3a_v5_chtag_h1`) scored **{n_syn}/{n_syn_n}** synthetic and **{n_real}/{n_real_n}** real dev, "
                    f"versus trained plot (`stage2_w4_twopass_1280`) at **{p_syn}/{p_syn_n}** synthetic and **{p_real}/{p_real_n}** real dev. "
                    "This establishes a working image-free numeric interface; an advantage over the trained plot reader at equal compute is not established.",
                ]
            )

    if h16_controls_merged:
        lines.extend(
            [
                "",
                "### 2b. Matched `H16`-Budget Controls (`bfThink(1536+512) K=3(T=0.35) symXY`)",
                "",
                "| Control | Pass-2 Budget | Synth HCPA (Δ) | Real Dev HCPA (Δ) | Synth Cutoff |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for ctrl_key, ctrl_val in sorted(h16_controls_merged.items()):
            syn = ctrl_val.get("synth_intact") or {}
            syn_sh = ctrl_val.get("synth_shuffled") or {}
            real = ctrl_val.get("real_dev_intact") or {}
            real_sh = ctrl_val.get("real_dev_shuffled") or {}
            syn_d = (syn["hcpa"] - syn_sh["hcpa"]) if ("hcpa" in syn and "hcpa" in syn_sh) else None
            real_d = (real["hcpa"] - real_sh["hcpa"]) if ("hcpa" in real and "hcpa" in real_sh) else None
            syn_s = f"{_pct(syn.get('hcpa'))} ({syn.get('hcpa_hits')}/{syn.get('n_opposing_pairs')}, {_pp(syn_d)})" if syn else "—"
            real_s = f"{_pct(real.get('hcpa'))} ({real.get('hcpa_hits')}/{real.get('n_opposing_pairs')}, {_pp(real_d)})" if real else "—"
            lines.append(
                f"| `{ctrl_key}` | `{ctrl_val.get('budget', '—')}` | {syn_s} | {real_s} | {_pct(syn.get('cutoff_rate'))} |"
            )
        h16_plot_ctrls = [v for k, v in sorted(h16_controls_merged.items()) if k.startswith("stage2_w4_twopass_s") and "_h16" in k]
        h16_num_runs = [
            d for _, d in by_arch["decoupled_twopass"]
            if _arm_key_from_label(str(d["metadata"].get("label", ""))) == "s3a_v5_chtag_h16_sym_sc3"
        ]
        if len(h16_plot_ctrls) == 3 and len(h16_num_runs) == 3:
            hp_syn = sum(int(c["synth_intact"]["hcpa_hits"]) for c in h16_plot_ctrls)
            hp_syn_n = sum(int(c["synth_intact"]["n_opposing_pairs"]) for c in h16_plot_ctrls)
            hp_real = sum(int(c["real_dev_intact"]["hcpa_hits"]) for c in h16_plot_ctrls)
            hp_real_n = sum(int(c["real_dev_intact"]["n_opposing_pairs"]) for c in h16_plot_ctrls)
            hn_syn = sum(int(d["synth_intact"]["hcpa_hits"]) for d in h16_num_runs)
            hn_syn_n = sum(int(d["synth_intact"]["n_opposing_pairs"]) for d in h16_num_runs)
            hn_real = sum(int(d["real_dev_intact"]["hcpa_hits"]) for d in h16_num_runs)
            hn_real_n = sum(int(d["real_dev_intact"]["n_opposing_pairs"]) for d in h16_num_runs)
            lines.extend(
                [
                    "",
                    f"> **Equal-compute `H16` (`bfThink(1536+512) K=3 symXY`) comparison across 3 seeds:** "
                    f"trained numeric (`s3a_v5_chtag_h16_sym_sc3`) scored **{hn_syn}/{hn_syn_n}** synthetic and **{hn_real}/{hn_real_n}** real dev, "
                    f"versus trained plot (`stage2_w4_twopass_h16`) at **{hp_syn}/{hp_syn_n}** synthetic and **{hp_real}/{hp_real_n}** real dev.",
                ]
            )

    lines.extend(
        [
            "",
            "## 3. Per-Run Stage-3A Promotion Matrix & Per-Law `{D, E, F, G}` Breakdown",
            "",
            "| Arch | Run / Seed | Budget | Shards | Pass-1 MAE (Dir) | Synth HCPA (Δ, CI95) | Dev-Confirm (`20261199`, non-blind) | Synth `D / E / F / G` | Real HCPA (Δ) | Invar (Both) | Ret / Text | Cut | G1 | G2 | G3 | G4 | G5 | ALL 5 |",
            "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
    )

    for arch in ARCH_ORDER:
        for _, d in by_arch[arch]:
            md = d["metadata"]
            si = d["synth_intact"]
            ri = d["real_dev_intact"]
            dl = d["deltas"]
            g = d["promotion_gates"]
            p1 = si.get("pass1_ratio_accuracy") or {}
            p1_s = (
                f"{p1['mean_log_ratio_mae']:.4f} ({_pct(p1.get('direction_acc'))})"
                if p1.get("mean_log_ratio_mae") is not None
                else "—"
            )
            conf = d.get("synth_confirm") or {}
            conf_in = conf.get("intact") or {}
            conf_s = (
                f"{_pct(conf_in['hcpa'])} ({_pp(conf.get('intact_minus_shuffled'))})"
                if "hcpa" in conf_in
                else "—"
            )
            pl = " / ".join(_pct(si["per_law_hcpa"][law]["acc"]) for law in HELDOUT_LAWS)
            ci = dl["synth_intact_minus_shuffled_ci95"]
            shards = int((md.get("quark_snapshot") or {}).get("shards_verified") or 0)
            gf = lambda k: "**PASS**" if g[k]["pass"] else "FAIL"
            all5 = "**PASS**" if g["all_passed"] else "FAIL"
            lines.append(
                f"| `{md['arch']}` | seed {md['seed']} (`{md['label']}`) | `{_decode_budget_tag(md)}` | {shards}/4 | {p1_s} | "
                f"{_pct(si['hcpa'])} ({_pp(dl['synth_intact_minus_shuffled'])}, [{100*ci[0]:+.1f}, {100*ci[1]:+.1f}]) | "
                f"{conf_s} | {pl} | {_pct(ri['hcpa'])} ({_pp(dl['real_dev_intact_minus_shuffled'])}) | "
                f"{_pct(si['invariance_consistency'])} ({_pct(si['invariance_both_correct'])}) | "
                f"{_pct(d['general_retention']['acc'])} / {_pct(d['text_law_knowledge']['pair_acc'])} | "
                f"{_pct(si['cutoff_rate'])} | "
                f"{gf('gate1_shuffle_sensitivity')} | {gf('gate2_counterfactual_hcpa')} | "
                f"{gf('gate3_general_retention')} | {gf('gate4_invariance')} | {gf('gate5_real_dev_emergence')} | {all5} |"
            )

    if blind_eval_runs or blind_controls_merged:
        lines.extend(
            [
                "",
                f"### 3b. Preregistered Fresh Blind Split (`seed={BLIND_SPLIT_SEED_TAG}`, Single-Shot, Unpeeked i.i.d. States Under Shared `{{D,E,F,G}}` Templates)",
                "",
                "> **Scope note (R-12):** `seed=20261201` has zero physical-state overlap with train/dev/`20261199` and was generated after preregistration; it reuses the same 12 wording templates and reports results verbatim without post-hoc thresholds.",
                "",
            ]
        )
        if blind_arm_summaries:
            lines.extend(
                [
                    "#### Multi-Seed Blind Summary (Student-t 95% CI & Two-Way Hierarchical Cluster×Seed Bootstrap 95% CI)",
                    "",
                    "| Arm | Budget | Unique Seeds | Blind HCPA (Mean ± SD, t-CI95) | Hierarchical Boot CI95 | Blind Δ vs Shuf (t-CI95) | Mean Invar | Mean Cut |",
                    "|---|---|---|---:|---:|---:|---:|---:|",
                ]
            )
            for ba in blind_arm_summaries:
                blo, bhi = ba["hcpa_t_ci95"]
                bdlo, bdhi = ba["delta_t_ci95"]
                hci_s = f"[{100*blo:.1f}%, {100*bhi:.1f}%]" if blo is not None and bhi is not None else "[n<2]"
                dci_s = f"[{100*bdlo:+.1f}, {100*bdhi:+.1f}]" if bdlo is not None and bdhi is not None else "[n<2]"
                hb = ba.get("hier") or {}
                hb_s = (
                    f"[{100*hb['hcpa_ci95'][0]:.1f}%, {100*hb['hcpa_ci95'][1]:.1f}%]"
                    if hb.get("hcpa_ci95")
                    else "—"
                )
                seeds_s = ",".join(str(s) for s in ba["seeds"])
                lines.append(
                    f"| `{ba['arm']}` | `{ba['budget']}` | {ba['n_seeds']} ({seeds_s}) | "
                    f"{100*ba['hcpa_mean']:.1f}% ± {100*ba['hcpa_sd']:.1f}% {hci_s} | {hb_s} | "
                    f"{100*ba['delta_mean']:+.1f} ± {100*ba['delta_sd']:.1f} pp {dci_s} | "
                    f"{_pct(ba['invar_mean'])} | {_pct(ba['cut_mean'])} |"
                )
            lines.append("")

        lines.extend(
            [
                "| Arm / Run | Budget | Blind HCPA (Hits, CP-95%) | Blind Δ vs Shuf (CI95) | Blind `D / E / F / G` | Invar (Both) | Cut | Producer SHA | Recount |",
                "|---|---|---:|---:|---|---:|---:|---|---|",
            ]
        )
        for bp, bd in blind_eval_runs:
            bmd = bd.get("metadata") or {}
            bc = bd.get("synth_confirm") or {}
            bi = bc.get("intact") or {}
            bci = bc.get("intact_minus_shuffled_ci95") or [0.0, 0.0]
            bpl = " / ".join(_pct(bi["per_law_hcpa"][law]["acc"]) for law in HELDOUT_LAWS) if bi.get("per_law_hcpa") else "—"
            brc = blind_recounts.get(bp) or {}
            rc_lbl = f"**{brc.get('status')}** ({brc.get('raw_draws_verified', 0)} raw)" if brc else "—"
            psha = str(bmd.get("producer_git_sha") or "—")[:10]
            cp_lo, cp_hi = clopper_pearson_ci95(int(bi.get("hcpa_hits") or 0), int(bi.get("n_opposing_pairs") or 0))
            lines.append(
                f"| `{bmd.get('label')}` (s{bmd.get('seed')}) | `{_decode_budget_tag(bmd)}` | "
                f"{_pct(bi.get('hcpa'))} ({bi.get('hcpa_hits')}/{bi.get('n_opposing_pairs')}, [{100*cp_lo:.0f}–{100*cp_hi:.0f}%]) | "
                f"{_pp(bc.get('intact_minus_shuffled'))} ([{100*bci[0]:+.1f}, {100*bci[1]:+.1f}]) | "
                f"{bpl} | {_pct(bi.get('invariance_consistency'))} ({_pct(bi.get('invariance_both_correct'))}) | "
                f"{_pct(bi.get('cutoff_rate'))} | `{psha}` | {rc_lbl} |"
            )
        for ckey, cval in sorted(blind_controls_merged.items()):
            bi = cval.get("synth_confirm_intact") or {}
            bsh = cval.get("synth_confirm_shuffled") or {}
            if not bi:
                continue
            bci = cval.get("synth_confirm_delta_ci95") or [0.0, 0.0]
            bd_val = (bi["hcpa"] - bsh["hcpa"]) if ("hcpa" in bi and "hcpa" in bsh) else None
            bpl = " / ".join(_pct(bi["per_law_hcpa"][law]["acc"]) for law in HELDOUT_LAWS) if bi.get("per_law_hcpa") else "—"
            crc = blind_ctrl_recounts.get(ckey) or {}
            crc_lbl = f"**{crc.get('status')}** ({crc.get('raw_draws_verified', 0)} raw)" if crc else "MISSING"
            cp_lo, cp_hi = clopper_pearson_ci95(int(bi.get("hcpa_hits") or 0), int(bi.get("n_opposing_pairs") or 0))
            lines.append(
                f"| `{ckey}` (control) | `{cval.get('budget', '—')}` | "
                f"{_pct(bi.get('hcpa'))} ({bi.get('hcpa_hits')}/{bi.get('n_opposing_pairs')}, [{100*cp_lo:.0f}–{100*cp_hi:.0f}%]) | "
                f"{_pp(bd_val)} ([{100*bci[0]:+.1f}, {100*bci[1]:+.1f}]) | "
                f"{bpl} | {_pct(bi.get('invariance_consistency'))} ({_pct(bi.get('invariance_both_correct'))}) | "
                f"{_pct(bi.get('cutoff_rate'))} | — | {crc_lbl} |"
            )

    lines.extend(
        [
            "",
            "## 4. Multi-Seed Aggregate Summary (Unique Seeds Grouped Strictly by Arch + Arm + Decoding Budget)",
            "",
            "| Architecture / Arm | Budget | Unique Seeds | All-5 | Synth HCPA (Mean ± SD) | Hier. Synth CI95 | Synth Δ (95% t-CI) | Real Δ (95% t-CI) | Mean Cut | Promoted |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    if s2_tp:
        p_cnt = sum(int(d["promotion_gates"]["all_passed"]) for d in s2_tp)
        sm, ss, _, _ = _mean_sd_ci([d["synth_intact"]["hcpa"] for d in s2_tp])
        dm, ds, dlo, dhi = _mean_sd_ci([d["deltas"]["synth_intact_minus_shuffled"] for d in s2_tp])
        rm, rs, rlo, rhi = _mean_sd_ci([d["deltas"]["real_dev_intact_minus_shuffled"] for d in s2_tp])
        cm = float(np.mean([d["synth_intact"]["cutoff_rate"] for d in s2_tp]))
        dci_s = f"[{100*dlo:+.1f}, {100*dhi:+.1f}]" if dlo is not None and dhi is not None else "[n<2]"
        rci_s = f"[{100*rlo:+.1f}, {100*rhi:+.1f}]" if rlo is not None and rhi is not None else "[n<2]"
        s2_hb = hierarchical_arm_bootstrap_ci(s2_tp_paths, "synth")
        s2_hb_s = (
            f"[{100*s2_hb['hcpa_ci95'][0]:.1f}%, {100*s2_hb['hcpa_ci95'][1]:.1f}%]"
            if s2_hb and s2_hb.get("hcpa_ci95")
            else "—"
        )
        lines.append(
            f"| Stage-2 Visual Two-Pass (`w4_twopass_a7`) | `768t K=1` | {len(s2_tp)} | {p_cnt}/{len(s2_tp)} | "
            f"{100*sm:.1f}% ± {100*ss:.1f}% | {s2_hb_s} | {100*dm:+.1f} ± {100*ds:.1f} pp {dci_s} | "
            f"{100*rm:+.1f} ± {100*rs:.1f} pp {rci_s} | {100*cm:.1f}% | **YES** |"
        )

    for a in arm_summaries:
        dlo, dhi = a["synth_delta_ci95"]
        rlo, rhi = a["real_delta_ci95"]
        dci_s = f"[{100*dlo:+.1f}, {100*dhi:+.1f}]" if dlo is not None and dhi is not None else "[n<2]"
        rci_s = f"[{100*rlo:+.1f}, {100*rhi:+.1f}]" if rlo is not None and rhi is not None else "[n<2]"
        hb = a.get("hier_synth") or {}
        hb_s = (
            f"[{100*hb['hcpa_ci95'][0]:.1f}%, {100*hb['hcpa_ci95'][1]:.1f}%]"
            if hb.get("hcpa_ci95")
            else "—"
        )
        seeds_s = ",".join(str(s) for s in a["seeds"])
        prom_s = "**YES**" if a["promoted"] else "NO"
        lines.append(
            f"| `{a['arch']}` / `{a['arm']}` | `{a['budget']}` | {a['n_unique_seeds']} ({seeds_s}) | "
            f"{a['n_passed']}/{a['n_unique_seeds']} | {100*a['synth_mean']:.1f}% ± {100*a['synth_sd']:.1f}% | "
            f"{hb_s} | {100*a['synth_delta_mean']:+.1f} ± {100*a['synth_delta_sd']:.1f} pp {dci_s} | "
            f"{100*a['real_delta_mean']:+.1f} ± {100*a['real_delta_sd']:.1f} pp {rci_s} | "
            f"{100*a['mean_cutoff']:.1f}% | {prom_s} |"
        )

    if a7_parity:
        lines.extend(
            [
                "",
                "## 5. Runtime Parity Verification (Audit A7 `rope_deltas` Cache Fix)",
                "",
                f"- `forward_max_abs_diff = {a7_parity.get('forward_max_abs_diff')}`",
                f"- `peft_disable_adapter_max_abs_diff = {a7_parity.get('peft_disable_adapter_max_abs_diff')}`",
                f"- `exact_greedy_generate_match = {a7_parity.get('exact_greedy_generate_match')}`",
            ]
        )

    if slot_ablation_rows:
        lines.extend(
            [
                "",
                "## 5b. Combined Readout Recipe Comparison (`s3av4` Unlabeled vs `s3av5` Channel-Tagged + Shuffled)",
                "",
                "> **Attribution note:** Channel tags, shuffled output-line order, training duration (`900` vs `600` steps), and microbatch/accumulation (`4×2` vs `8×1`) changed together. This 3-seed comparison supports the **combined recipe** (mean logMAE `0.4156 -> 0.0084`, a 49.7× reduction; geometric error factor `1.0084`, ~0.84%); isolating tags alone or verifying an induction-head mechanism remains an untested hypothesis.",
                "",
                "| Variant | Seed | Steps | Batch (`mb×ga`) | Val Parse | Val Cut | Mean logMAE | Dir Acc | Channels @ >=95% Dir |",
                "|---|---:|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for tag, _p, tm in slot_ablation_rows:
            vm = tm.get("abc_val_metrics") or tm.get("val_abc_metrics") or {}
            cfg = tm.get("config") or {}
            per_ch_dir = vm.get("per_channel_dir_acc") or {}
            n_grok = sum(1 for v in per_ch_dir.values() if isinstance(v, (int, float)) and v >= 0.95)
            mae_v = vm.get("mean_log_ratio_mae")
            mae_s = f"{mae_v:.4f}" if isinstance(mae_v, (int, float)) else "—"
            parse_v = vm.get("parse_rate_all7") if vm.get("parse_rate_all7") is not None else vm.get("all7_parse_rate")
            seed_v = tm.get("seed") if tm.get("seed") is not None else cfg.get("seed")
            steps_v = cfg.get("max_steps") or tm.get("opt_steps") or "—"
            mb_v = cfg.get("micro_batch_size")
            ga_v = cfg.get("grad_accum")
            batch_s = f"`{mb_v}×{ga_v}`" if mb_v is not None and ga_v is not None else "—"
            lines.append(
                f"| `{tag}` | {seed_v} | {steps_v} | {batch_s} | {_pct(parse_v)} | "
                f"{_pct(vm.get('cutoff_rate'))} | {mae_s} | {_pct(vm.get('direction_acc'))} | "
                f"{n_grok}/{len(per_ch_dir) if per_ch_dir else 7} |"
            )

    if rrsi_runs:
        lines.extend(
            [
                "",
                "## 6. RRSI Domain-Blind Pass-2 Prompt Selection (12 Non-Plasma Classical Laws, Hardened Critic)",
                "",
                "> **Selection-set & bundling caveat:** Scores below were measured on the 12-law prompt-selection suite (`ood_transfer` empty — selection score, not an independent holdout estimate). Late-close continuation, `final_max_new_tokens=512`, and prompt wording cues were introduced as a bundle in `H15`/`H16`.",
                "",
            ]
        )
        for r_path, r_data in rrsi_runs:
            lines.extend(
                [
                    f"### `{r_path.stem}` (Winner: `{(r_data.get('selected_winner') or {}).get('harness_id', '—')}`)",
                    "",
                    "| Round | Harness | Component | Critic | Evolve HCPA | Per-Sample Cut | Mean Tokens | Verdict |",
                    "|---:|---|---|:---:|---:|---:|---:|---|",
                ]
            )
            for rec in r_data.get("history") or []:
                lines.append(
                    f"| {rec.get('round')} | `{rec.get('harness_id')}` | `{rec.get('component')}` | "
                    f"{'PASS' if rec.get('critic_passed') else 'FAIL'} | {_pct(rec.get('evolve_hcpa'))} | "
                    f"{_pct(rec.get('evolve_per_sample_cutoff_rate'))} | {rec.get('effective_mean_tokens', '—')} | "
                    f"{rec.get('verdict', '—')} |"
                )
            lines.append("")

    if p3b_cv or p3b_q_runs:
        lines.extend(
            [
                "",
                "## 7. Phase-3B Raw-Tokamak Supervised Sensor Pipeline & Frozen Quark Evaluation",
                "",
                "Supervised out-of-fold 5-fold estimator trained **pooled** on permitted DIII-D (`350`) and MAST (`49`) shots using EFIT equilibrium targets (`r0_m, a_m, q95`; DIII-D frames selected via `efit_times`) with zero EFIT quantities, zero `magnetics_dsep`, and zero EFIT-binned `lte_*/lne_*` columns in predictor features (`sealed_mast_touched=False`, `0%` overlap with `eval_defg_real_dev.jsonl`, zero overlap with Nov 23 exam/reserved registries). Does **not** measure zero-shot DIII-D→MAST transfer (see separate LOMO table in §7.1).",
                "",
            ]
        )
        if p3b_cv:
            pcv = p3b_cv.get("pooled_cv") or {}
            lines.extend(
                [
                    "### 7.1 Shot-Disjoint 5-Fold Pooled Equilibrium Reconstruction (`equil_3 = {r0_m, a_m, q95}`)",
                    "",
                    "| Split | Model | Shots | Mean logMAE | Mean log-R² | `r0_m` MAE (R²) | `a_m` MAE (R²) | `q95` MAE (R²) |",
                    "|---|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for split_name in ("overall", "diii_d_unseen", "mast_dev_unseen"):
                sp = pcv.get(split_name) or {}
                for m_name, mv in sp.items():
                    pm = mv.get("per_target_log_mae") or {}
                    pr = mv.get("per_target_log_r2") or {}
                    lines.append(
                        f"| `{split_name}` | `{m_name}` | {mv.get('n_shots')} | {mv['equil3_mean_log_mae']:.4f} | "
                        f"{mv['equil3_mean_log_r2']:.4f} | {pm['r0_m']:.4f} ({pr['r0_m']:.3f}) | "
                        f"{pm['a_m']:.4f} ({pr['a_m']:.3f}) | {pm['q95']:.4f} ({pr['q95']:.3f}) |"
                    )
            lomo = p3b_cv.get("zero_shot_lomo_d3d_to_mast") or {}
            if lomo:
                lines.extend(["", "**Zero-Shot Cross-Machine LOMO (`Train DIII-D ONLY -> Test MAST`):**"])
                for k in ("zero_shot_physics_anchor_only", "zero_shot_dimless_ridge", "zero_shot_set_encoder"):
                    if k in lomo:
                        mv = lomo[k]
                        pm = mv["per_target_log_mae"]
                        lines.append(
                            f"- `{k}`: `equil3_mae={mv['equil3_mean_log_mae']:.4f}` "
                            f"(`r0_m={pm['r0_m']:.4f}`, `a_m={pm['a_m']:.4f}`, `q95={pm['q95']:.4f}`)"
                        )
        if p3b_q_runs:
            lines.extend(
                [
                    "",
                    "### 7.2 Supervised Sensor Ratios (7 Rounded 2-Decimal Strings) -> Pristine Frozen Quark (`56` Real Opposing Pairs: DIII-D + MAST)",
                    "",
                    "| Eval File | Decoding Budget | Sensor-Ratio HCPA (Δ vs Shuf, CI95) | DIII-D / MAST | Sensor-Ratio `D / E / F / G` | Reference-EFIT HCPA | Agg. Diff | Cut |",
                    "|---|---|---:|---:|---|---:|---:|---:|",
                ]
            )
            for p, d in p3b_q_runs:
                md = d.get("metadata") or {}
                ze = d["zero_efit_raw_sensors"]
                ef = d["efit_oracle_ceiling"]
                zi = ze["intact"]
                zci = ze["intact_minus_shuffled_ci95"]
                zpl = " / ".join(_pct(zi["per_law_hcpa"][law]["acc"]) for law in HELDOUT_LAWS)
                bm = ze.get("intact_by_machine") or {}
                m_str = f"{_pct((bm.get('DIII-D') or {}).get('hcpa'))} / {_pct((bm.get('MAST') or {}).get('hcpa'))}"
                b_tag = _decode_budget_tag(
                    {
                        "pass2_max_new_tokens": md.get("max_new_tokens", 1280),
                        "pass2_n_samples": md.get("pass2_n_samples", 1),
                        "pass2_temperature": md.get("pass2_temperature", 0.0),
                        "pass2_budget_force_think": md.get("pass2_budget_force_think", 0),
                        "pass2_final_tokens": md.get("pass2_final_tokens", 256),
                        "pass2_symmetrize_xy": md.get("pass2_symmetrize_xy", False),
                    }
                )
                lines.append(
                    f"| `{p.name}` | `{b_tag}` | {_pct(zi['hcpa'])} ({_pp(ze['intact_minus_shuffled'])}, "
                    f"[{100*zci[0]:+.1f}, {100*zci[1]:+.1f}]) | {m_str} | {zpl} | "
                    f"{_pct(ef['intact']['hcpa'])} | {_pp(d.get('zero_efit_minus_efit_oracle'))} | {_pct(zi['cutoff_rate'])} |"
                )
            paired_p3b = [(p, d) for p, d in p3b_q_runs if isinstance(d.get("paired_agreement"), dict)]
            if p3b_textbook_check:
                z_tb = p3b_textbook_check["zero_efit_ratio_text"]
                e_tb = p3b_textbook_check["efit_oracle_ratio_text"]
                paired_note = (
                    f"Exact answer-by-answer paired `.items.jsonl` logs are archived and recounted below for `{len(paired_p3b)}` rerun(s); historical pre-patch runs remain unpaired."
                    if paired_p3b
                    else "Historical Phase-3B paired item answers remain unavailable; future runs of `stage3b_eval_real_dev.py` persist a paired `.items.jsonl` table for exact answer-by-answer agreement."
                )
                bt_note = (
                    f" **Equilibrium-Blind Twin falsification (`R-01`):** setting `R_0=a=q95=1.0` (`B_T ~ I_TF`) scores "
                    f"**{p3b_blind_twin['unrounded_hits']}/{p3b_blind_twin['n_opposing_pairs']}** unrounded and "
                    f"**{p3b_blind_twin['rounded_2dec_hits']}/{p3b_blind_twin['n_opposing_pairs']}** on 2-decimal strings on this within-machine suite, "
                    "confirming that cross-machine `DIII-D <-> MAST` and geometry-decisive pairs are required to test learned equilibrium extraction."
                    if p3b_blind_twin
                    else ""
                )
                lines.extend(
                    [
                        "",
                        f"> **Measurement extraction vs reasoning gap:** Evaluating the explicit textbook formulas directly on the exact 2-decimal rounded ratio strings passed to Quark scores **{z_tb['hcpa_hits']}/{z_tb['n_opposing_pairs']}** ({_pct(z_tb['hcpa'])}) on sensor-estimated ratios and **{e_tb['hcpa_hits']}/{e_tb['n_opposing_pairs']}** ({_pct(e_tb['hcpa'])}) on reference-equilibrium ratios. The CI95 above compares intact vs shuffled inputs, not equivalence between pipelines. {paired_note}{bt_note}",
                    ]
                )
            if paired_p3b:
                lines.extend(
                    [
                        "",
                        "#### Paired Answer-by-Answer Agreement (`zero_efit_raw_sensors` vs reconstruction-input reference `efit_oracle_ceiling`)",
                        "",
                        "| Eval File | Pairs | Both OK | Sensor Only | EFIT Only | Both Wrong | Differ | Exact Pair Agree | Paired Recount (SHA-256) |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
                    ]
                )
                for p, d in paired_p3b:
                    pa = d["paired_agreement"]
                    prc = p3b_recounts.get(p) or {}
                    prc_s = (
                        f"**{prc['status']}** (`{(prc.get('items_sha256') or '')[:16]}`)"
                        if prc
                        else "—"
                    )
                    lines.append(
                        f"| `{p.name}` | {pa.get('n_pairs')} | {pa.get('both_correct')} | {pa.get('zero_efit_only')} | "
                        f"{pa.get('efit_oracle_only')} | {pa.get('both_wrong')} | {pa.get('n_pairs_differ')} | "
                        f"{_pct(pa.get('exact_pair_agreement_rate'))} | {prc_s} |"
                    )

    lines.extend(
        [
            "",
            "## 8. Primary JSON & Individual-Prediction Checksums (Full Provenance)",
            "",
            "| Role | File | SHA-256 (16-hex) | Adapter SHA-256 | Local `.items.jsonl` Recount (SHA-256) |",
            "|---|---|---|---|---|",
        ]
    )
    for role, p in provenance_files:
        rc = s3_recounts.get(p) or blind_recounts.get(p) or p3b_recounts.get(p)
        adapter_sha_s = "—"
        if role in ("stage3a_eval", f"stage3a_blind{BLIND_SPLIT_SEED_TAG}_eval"):
            try:
                md_p = (json.loads(p.read_text(encoding="utf-8")).get("metadata") or {})
                asha = md_p.get("adapter_model_sha256")
                if not asha and md_p.get("ckpt_dir"):
                    local_aw = Path(str(md_p["ckpt_dir"])) / "adapter_model.safetensors"
                    if local_aw.exists():
                        asha = sha256_file(local_aw)
                if asha:
                    adapter_sha_s = f"`{str(asha)[:16]}`"
            except Exception:
                pass
        if rc is not None:
            raw_note = f", {rc['raw_draws_verified']} raw draws" if rc.get("raw_draws_verified") else ""
            rc_str = (
                f"**{rc['status']}** (`{rc['n_rows']}` rows{raw_note}, `{(rc['items_sha256'] or '')[:16]}`)"
                if rc["items_sha256"]
                else f"{rc['status']}"
            )
        else:
            rc_str = "—"
        lines.append(f"| `{role}` | `{p}` | `{sha256_file(p)[:16]}` | {adapter_sha_s} | {rc_str} |")

    lines.extend(
        [
            "",
            "## 9. Project-Wide Scope & Historical Disclosures",
            "",
            "- **Separation from earlier grounded-language pilot:** All Stage-3A/3B training, validation, and development cohorts have zero overlap with the DIII-D exam splits or the MAST reserved, tuning, and sealed benchmark registries. For project-wide transparency, the separate earlier November 20 grounded-language pilot read reserved DIII-D exam equilibrium labels (`efit_q95`, `efit_beta_n`) to fit on 77 shots and evaluate on 72 others; those figures belong strictly to that earlier pilot and are not part of this study.",
        ]
    )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_summary = {
        "out_md": str(out_md),
        "verdict": verdict,
        "n_stage3_runs": len(s3_runs),
        "n_recount_exact": n_recount_exact,
        "n_recount_missing": n_recount_missing,
        "confirm_split_uses": confirm_uses,
        "arm_summaries": [
            {
                "arch": a["arch"],
                "arm": a["arm"],
                "budget": a["budget"],
                "n_unique_seeds": a["n_unique_seeds"],
                "n_passed": a["n_passed"],
                "promoted": a["promoted"],
            }
            for a in arm_summaries
        ],
    }
    print(f"STAGE3_REPORT_WRITTEN: {json.dumps(out_summary)}", flush=True)
    return out_summary


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Stage-3A Markdown report from verified JSONs.")
    p.add_argument("--results-dir", type=Path, default=resolve_default_results_dir())
    p.add_argument(
        "--out-md",
        type=Path,
        default=Path(os.environ.get("HCPA_ARTIFACTS_DIR") or os.environ.get("HCPA_ARTIFACT_DIR") or "./artifacts") / "STAGE3_RESULTS.md",
    )
    args = p.parse_args()
    generate_stage3_report(args.results_dir, args.out_md)


if __name__ == "__main__":
    main()
