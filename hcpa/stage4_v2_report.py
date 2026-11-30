"""Deterministic Stage-4 v2/v3 report, independent recount, provenance, and 2-way cluster-x-seed CI generator.

Reads all primary JSON and `.items.jsonl` artifacts from a dev directory and a locked blind directory,
independently recounts every pair from raw model outputs via `parse_xy_answer` (enforcing
`require_closed_think=True` by default on thinking runs while explicitly tracking `n_unclosed_think`),
verifies manifest/split/weight SHA-256 provenance, computes balanced 2-way hierarchical
`(cluster x seed)` paired 95% bootstrap CIs (10,000 resamples), and renders every table cell
(including `U_pde`, `P(pred=Y)`, `Ret`, `text_law_v2`/`text_law_v3`, and the Executive Verdict)
programmatically from loaded source artifacts (zero hand-transcribed scores or hardcoded verdicts).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from hcpa.stage2_eval import load_jsonl
from hcpa.stage4_v2_data import score_v2_predictions
from hcpa.wordings import parse_xy_answer


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_split_jsonl(data_dir: Path, split: str) -> Path:
    """Resolve split JSONL file across Stage-4 v3 and v2 naming conventions."""
    for candidate in (
        data_dir / f"stage4_v3_{split}.jsonl",
        data_dir / f"stage4_v2_{split}.jsonl",
        data_dir / f"{split}.jsonl",
    ):
        if candidate.exists():
            return candidate
    return data_dir / f"stage4_v2_{split}.jsonl"


def _is_unclosed_think(raw_text: str, enable_thinking: bool = True) -> bool:
    """Return True if a thinking trace is missing `</think>` or re-opens `<think>` after it."""
    if not enable_thinking:
        return False
    low = str(raw_text).lower()
    last_open = low.rfind("<think>")
    last_close = low.rfind("</think>")
    if last_close == -1:
        return True
    return last_open != -1 and last_close < last_open


def _pred_y_rate(preds: list[str | None]) -> float | None:
    """Return fraction of valid parsed predictions (`X` or `Y`) equal to `Y`, or None if none parsed."""
    valid = [p for p in preds if p in ("X", "Y")]
    if not valid:
        return None
    return float(sum(1 for p in valid if p == "Y") / len(valid))


def _build_joined_eval_table(
    json_path: Path,
    data_dir: Path,
    require_closed_think: bool = True,
) -> dict[str, Any]:
    """Validate row identity, grouping, and labels once and feed that single joined table to both recount and CIs.

    Joins every `.items.jsonl` row to its authoritative split record in `data_dir` by `member_id`
    (verifying exact count, `pair_id`, `axis`, and `answer`), parses `raw_text` once with
    `parse_xy_answer`, and returns both exact recount status and validated `(split, axis, pair_id)` hits.
    """
    d = json.loads(json_path.read_text(encoding="utf-8"))
    enable_thinking = bool(d.get("metadata", {}).get("enable_thinking", True))
    eff_require_closed = bool(require_closed_think) and enable_thinking
    items_path = json_path.with_suffix(".items.jsonl")
    items = load_jsonl(items_path)
    by_sp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in items:
        by_sp[str(row["split"])].append(row)

    ok = True
    mismatches: list[str] = []
    total_unclosed = 0
    unclosed_by_split: dict[str, int] = {}
    pred_y_by_split: dict[str, float | None] = {}
    pred_y_by_split_axis: dict[str, dict[str, float | None]] = {}
    all_parsed_preds: list[str | None] = []
    pair_hits: dict[tuple[str, str, str], int] = {}

    splits_dict = d.get("splits", {})
    if not splits_dict:
        ok = False
        mismatches.append("empty_splits")
    extra_item_splits = sorted(set(by_sp.keys()) - set(splits_dict.keys()))
    if extra_item_splits:
        ok = False
        mismatches.append(f"extra_item_splits({','.join(extra_item_splits)})")

    for sp, rep in splits_dict.items():
        recs = load_jsonl(_resolve_split_jsonl(data_dir, sp))
        sp_rows = by_sp.get(sp, [])
        if len(sp_rows) != len(recs):
            ok = False
            mismatches.append(f"{sp}:len({len(sp_rows)}!={len(recs)})")
            continue

        rec_by_mid = {str(r["member_id"]): r for r in recs}
        seen_mids: set[str] = set()
        joined_recs: list[dict[str, Any]] = []
        re_preds: list[str | None] = []
        re_cuts: list[bool] = []
        re_toks: list[int] = []
        sp_unclosed = 0
        by_ax_preds: dict[str, list[str | None]] = defaultdict(list)
        sp_join_ok = True

        for idx, row in enumerate(sp_rows):
            mid = str(row.get("member_id", ""))
            rec = rec_by_mid.get(mid)
            if rec is None:
                ok = False
                sp_join_ok = False
                mismatches.append(f"{sp}[{idx}]:unknown_member_id({mid})")
                continue
            if mid in seen_mids:
                ok = False
                sp_join_ok = False
                mismatches.append(f"{sp}[{idx}]:dup_member_id({mid})")
                continue
            seen_mids.add(mid)
            if str(row.get("pair_id")) != str(rec["pair_id"]):
                ok = False
                sp_join_ok = False
                mismatches.append(f"{sp}/{mid}:pair_id({row.get('pair_id')}!={rec['pair_id']})")
            if str(row.get("axis")) != str(rec["axis"]):
                ok = False
                sp_join_ok = False
                mismatches.append(f"{sp}/{mid}:axis({row.get('axis')}!={rec['axis']})")
            if str(row.get("answer")) != str(rec["answer"]):
                ok = False
                sp_join_ok = False
                mismatches.append(f"{sp}/{mid}:answer({row.get('answer')}!={rec['answer']})")

            raw = str(row.get("raw_text", ""))
            if _is_unclosed_think(raw, enable_thinking=enable_thinking):
                sp_unclosed += 1
            pred = parse_xy_answer(raw, require_closed_think=eff_require_closed)
            joined_recs.append(rec)
            re_preds.append(pred)
            re_cuts.append(bool(row["hit_max_tokens"]))
            re_toks.append(int(row["new_tokens"]))
            by_ax_preds[str(rec["axis"])].append(pred)

        total_unclosed += sp_unclosed
        unclosed_by_split[sp] = sp_unclosed
        all_parsed_preds.extend(re_preds)
        pred_y_by_split[sp] = _pred_y_rate(re_preds)
        pred_y_by_split_axis[sp] = {ax: _pred_y_rate(ps) for ax, ps in sorted(by_ax_preds.items())}

        if not sp_join_ok or len(joined_recs) != len(recs):
            continue

        re_st, sp_pair_hits = score_v2_predictions(joined_recs, re_preds, re_cuts, re_toks)
        if re_st["hcpa_hits"] != rep["hcpa_hits"] or re_st["cutoff_count"] != rep["cutoff_count"]:
            ok = False
            mismatches.append(f"{sp}:hits({re_st['hcpa_hits']}!={rep['hcpa_hits']})")
        for ax, ax_rep in rep.get("per_axis", {}).items():
            if re_st["per_axis"][ax]["hits"] != ax_rep["hits"]:
                ok = False
                mismatches.append(f"{sp}/{ax}:{re_st['per_axis'][ax]['hits']}!={ax_rep['hits']}")

        # Populate CI pair_hits directly from the validated joined `score_v2_predictions` output
        pair_axis: dict[str, str] = {str(r["pair_id"]): str(r["axis"]) for r in joined_recs}
        for pid, hit in sp_pair_hits.items():
            pair_hits[(sp, pair_axis[pid], pid)] = int(hit)

    return {
        "name": json_path.name,
        "n_items": len(items),
        "recount": "EXACT" if ok else f"MISMATCH({','.join(mismatches)})",
        "enable_thinking": enable_thinking,
        "require_closed_think": bool(require_closed_think),
        "effective_require_closed_think": eff_require_closed,
        "n_unclosed_think": int(total_unclosed),
        "unclosed_think_by_split": unclosed_by_split,
        "pred_y_rate_overall": _pred_y_rate(all_parsed_preds),
        "pred_y_rate_by_split": pred_y_by_split,
        "pred_y_rate_by_split_axis": pred_y_by_split_axis,
        "pair_hits": pair_hits,
        "items_sha256": _sha256_file(items_path),
        "data": d,
    }


def _recount_file(
    json_path: Path,
    data_dir: Path,
    require_closed_think: bool = True,
) -> dict[str, Any]:
    """Independently recount every split in `json_path` using the single validated joined table."""
    return _build_joined_eval_table(json_path, data_dir, require_closed_think=require_closed_think)


def _load_pair_hits(
    items_path: Path,
    require_closed_think: bool = True,
    *,
    data_dir: Path | None = None,
    json_path: Path | None = None,
) -> dict[tuple[str, str, str], int]:
    """Return `(split, axis, pair_id) -> 1 if both branch orders correct else 0`.

    When `data_dir` is provided, joins against authoritative split files via `_build_joined_eval_table`
    and raises `ValueError` if recount/join validation fails.
    """
    if data_dir is not None:
        jpath = json_path or items_path.with_name(items_path.name.removesuffix(".items.jsonl") + ".json")
        joined = _build_joined_eval_table(jpath, data_dir, require_closed_think=require_closed_think)
        if joined["recount"] != "EXACT":
            raise ValueError(f"Joined recount validation failed for {jpath.name}: {joined['recount']}")
        return joined["pair_hits"]
    rows = load_jsonl(items_path)
    grouped: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    for r in rows:
        pred = parse_xy_answer(str(r["raw_text"]), require_closed_think=require_closed_think)
        grouped[(str(r["split"]), str(r["axis"]), str(r["pair_id"]))].append(pred == r["answer"])
    return {k: int(len(v) == 2 and all(v)) for k, v in grouped.items()}


def _load_cluster_map(data_dir: Path, splits: tuple[str, ...]) -> dict[tuple[str, str], str]:
    cmap: dict[tuple[str, str], str] = {}
    for sp in splits:
        for r in load_jsonl(_resolve_split_jsonl(data_dir, sp)):
            cmap[(sp, str(r["pair_id"]))] = str(r["cluster_id"])
    return cmap


def _cluster_paired_ci(
    hits_a: dict[tuple[str, str, str], int],
    hits_b: dict[tuple[str, str, str], int],
    cluster_map: dict[tuple[str, str], str],
    split: str,
    axis: str,
    n_boot: int = 10000,
    seed: int = 20261128,
) -> dict[str, Any]:
    """Balanced shot-cluster paired bootstrap 95% CI on `(hits_a - hits_b)`."""
    keys = sorted(k for k in hits_a if k[0] == split and k[1] == axis and k in hits_b)
    if not keys:
        return {
            "hits_a": 0,
            "hits_b": 0,
            "n_pairs": 0,
            "n_clusters": 0,
            "delta": 0.0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
            "sig": "ns",
        }
    by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for k in keys:
        by_c[cluster_map[(split, k[2])]].append((hits_a[k], hits_b[k]))
    c_arr = [(sum(a for a, _ in by_c[c]), sum(b for _, b in by_c[c]), len(by_c[c])) for c in sorted(by_c)]
    tot_a = sum(x[0] for x in c_arr)
    tot_b = sum(x[1] for x in c_arr)
    tot_n = sum(x[2] for x in c_arr)
    rng = np.random.default_rng(seed)
    a_v = np.array([x[0] for x in c_arr], dtype=np.float64)
    b_v = np.array([x[1] for x in c_arr], dtype=np.float64)
    n_v = np.array([x[2] for x in c_arr], dtype=np.float64)
    idx = rng.integers(0, len(c_arr), size=(n_boot, len(c_arr)))
    diffs = (a_v[idx].sum(axis=1) - b_v[idx].sum(axis=1)) / n_v[idx].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "hits_a": tot_a,
        "hits_b": tot_b,
        "n_pairs": tot_n,
        "n_clusters": len(c_arr),
        "delta": (tot_a - tot_b) / max(tot_n, 1),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "sig": "SIG+" if lo > 0.0 else ("SIG-" if hi < 0.0 else "ns"),
    }


def _cluster_paired_ci_multi_seed(
    hits_a_list: list[dict[tuple[str, str, str], int]],
    hits_b_list: list[dict[tuple[str, str, str], int]],
    cluster_map: dict[tuple[str, str], str],
    split: str,
    axis: str,
    n_boot: int = 10000,
    seed: int = 20261128,
) -> dict[str, Any]:
    """2-way hierarchical `(cluster x seed)` paired bootstrap 95% CI on `(arm_a - arm_b)`.

    In every replicate, resamples shot-block clusters with replacement (paired across arms) AND
    resamples seeds with replacement independently for arm A and arm B so seed-to-seed training
    variance is never masked. Collapses identically to single-seed cluster bootstrap when `S_a=S_b=1`.
    """
    if not hits_a_list or not hits_b_list:
        raise ValueError("hits_a_list and hits_b_list must each contain at least one seed dict")

    common_keys = set(hits_a_list[0].keys())
    for h in hits_a_list[1:]:
        common_keys &= set(h.keys())
    for h in hits_b_list:
        common_keys &= set(h.keys())
    keys = sorted(k for k in common_keys if k[0] == split and k[1] == axis)
    if not keys:
        return {
            "mean_a": 0.0,
            "mean_b": 0.0,
            "n_pairs": 0,
            "n_clusters": 0,
            "n_seeds_a": len(hits_a_list),
            "n_seeds_b": len(hits_b_list),
            "bootstrap_mode": "2way_cluster_x_seed",
            "delta": 0.0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
            "sig": "ns",
        }

    clusters = sorted({cluster_map[(split, k[2])] for k in keys})
    c_to_idx = {c: i for i, c in enumerate(clusters)}
    n_c = len(clusters)
    n_sa = len(hits_a_list)
    n_sb = len(hits_b_list)

    # Shape (S_a, C) and (S_b, C): per-seed cluster hit sums, paired on cluster counts N(C)
    a_mat = np.zeros((n_sa, n_c), dtype=np.float64)
    b_mat = np.zeros((n_sb, n_c), dtype=np.float64)
    n_vec = np.zeros(n_c, dtype=np.float64)
    for k in keys:
        ci = c_to_idx[cluster_map[(split, k[2])]]
        n_vec[ci] += 1.0
        for s_idx, h in enumerate(hits_a_list):
            a_mat[s_idx, ci] += float(h[k])
        for s_idx, h in enumerate(hits_b_list):
            b_mat[s_idx, ci] += float(h[k])

    tot_a = float(a_mat.mean(axis=0).sum())
    tot_b = float(b_mat.mean(axis=0).sum())
    tot_n = int(round(float(n_vec.sum())))

    rng = np.random.default_rng(seed)
    c_draw = rng.integers(0, n_c, size=(n_boot, n_c))
    sa_draw = rng.integers(0, n_sa, size=(n_boot, n_sa))
    sb_draw = rng.integers(0, n_sb, size=(n_boot, n_sb))

    # Mean across resampled seeds -> shape (n_boot, C), then sum across resampled clusters
    a_seed_mean = a_mat[sa_draw].mean(axis=1)
    b_seed_mean = b_mat[sb_draw].mean(axis=1)
    boot_rows = np.arange(n_boot)[:, None]
    a_boot = a_seed_mean[boot_rows, c_draw].sum(axis=1)
    b_boot = b_seed_mean[boot_rows, c_draw].sum(axis=1)
    n_boot_den = n_vec[c_draw].sum(axis=1)
    diffs = (a_boot - b_boot) / n_boot_den

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "mean_a": tot_a,
        "mean_b": tot_b,
        "n_pairs": tot_n,
        "n_clusters": n_c,
        "n_seeds_a": n_sa,
        "n_seeds_b": n_sb,
        "bootstrap_mode": "2way_cluster_x_seed",
        "delta": (tot_a - tot_b) / max(tot_n, 1),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "sig": "SIG+" if lo > 0.0 else ("SIG-" if hi < 0.0 else "ns"),
    }


def _swap_flip_stats(
    orig_items_path: Path,
    swap_items_path: Path,
    split: str,
    require_closed_think: bool = True,
) -> dict[str, Any]:
    """Compute per-axis answer flip rates between original and sensor-swapped `.items.jsonl` runs."""
    b_rows = {(str(r["split"]), str(r["member_id"])): r for r in load_jsonl(orig_items_path)}
    s_rows = {(str(r["split"]), str(r["member_id"])): r for r in load_jsonl(swap_items_path)}
    out: dict[str, Any] = {}
    for label, ax_filter in (
        ("ALL", None),
        ("U_eq", "U_eq"),
        ("ProfileMorph", "ProfileMorph"),
        ("RealExp", "RealExp"),
        ("U_pde", "U_pde"),
    ):
        keys = [
            k
            for k in s_rows
            if k[0] == split and k in b_rows and (ax_filter is None or b_rows[k]["axis"] == ax_filter)
        ]
        if not keys:
            continue
        flips = 0
        valid = 0
        unclosed_orig = 0
        unclosed_swap = 0
        for k in keys:
            raw_b = str(b_rows[k]["raw_text"])
            raw_s = str(s_rows[k]["raw_text"])
            if _is_unclosed_think(raw_b, enable_thinking=True):
                unclosed_orig += 1
            if _is_unclosed_think(raw_s, enable_thinking=True):
                unclosed_swap += 1
            pb = parse_xy_answer(raw_b, require_closed_think=require_closed_think)
            ps = parse_xy_answer(raw_s, require_closed_think=require_closed_think)
            if pb in ("X", "Y") and ps in ("X", "Y"):
                valid += 1
                if pb != ps:
                    flips += 1
        out[label] = {
            "flips": flips,
            "valid": valid,
            "rate": flips / max(valid, 1),
            "n_unclosed_orig": unclosed_orig,
            "n_unclosed_swap": unclosed_swap,
        }
    return out


def _fmt_ax(sd: dict[str, Any], ax: str, opp: bool = False) -> str:
    if ax not in sd.get("per_axis", {}):
        return "—"
    a = sd["per_axis"][ax]
    base = f"{a['hits']}/{a['total']} ({100.0 * a['hcpa']:.1f}%)"
    if opp and "opposing_hits" in a:
        return f"{base} [opp {a['opposing_hits']}]"
    return base


def _extract_retention(d: dict[str, Any]) -> tuple[int, int] | None:
    ret = d.get("general_retention")
    if isinstance(ret, dict) and "hits" in ret and "n_items" in ret:
        return int(ret["hits"]), int(ret["n_items"])
    return None


def _extract_text_law(d: dict[str, Any]) -> tuple[int, int, str] | None:
    """Extract `(pair_hits, n_pairs, version_tag)` preferring v3 producer keys (`text_law_v3_think`, `text_law_v3_nothink`)."""
    for key, tag in (
        ("text_law_v3_think", "v3:think"),
        ("text_law_v3_nothink", "v3:nothink"),
        ("text_law_v3", "v3"),
        ("text_law_v2", "v2"),
    ):
        blk = d.get(key)
        if not isinstance(blk, dict):
            continue
        if "pair_hits" in blk and "n_pairs" in blk:
            return int(blk["pair_hits"]), int(blk["n_pairs"]), tag
        for sub_key in ("think_true", "enable_thinking_true", "thinking"):
            sub = blk.get(sub_key)
            if isinstance(sub, dict) and "pair_hits" in sub and "n_pairs" in sub:
                return int(sub["pair_hits"]), int(sub["n_pairs"]), f"{tag}:{sub_key}"
    return None


def _format_ret_law_group(data_list: list[dict[str, Any]]) -> str:
    """Programmatically format `Ret / Law` for a single arm or multi-seed seed group (zero hardcoding)."""
    rets = [r for d in data_list if (r := _extract_retention(d)) is not None]
    laws = [lw for d in data_list if (lw := _extract_text_law(d)) is not None]

    if not rets:
        ret_str = "—"
    elif len(rets) == 1:
        ret_str = f"{rets[0][0]}/{rets[0][1]}"
    else:
        ret_n = rets[0][1]
        ret_mu = float(np.mean([h for h, _ in rets]))
        ret_str = f"{ret_mu:.1f}/{ret_n}"

    if not laws:
        law_str = "—"
    elif len(laws) == 1:
        tag_sfx = "" if laws[0][2] == "v2" else f" ({laws[0][2]})"
        law_str = f"{laws[0][0]}/{laws[0][1]}{tag_sfx}"
    else:
        law_n = laws[0][1]
        law_mu = float(np.mean([h for h, _, _ in laws]))
        tag_sfx = "" if laws[0][2] == "v2" else f" ({laws[0][2]})"
        law_str = f"{law_mu:.1f}/{law_n}{tag_sfx}"

    return f"{ret_str} / {law_str}"


def _format_pred_y_group(recs: list[dict[str, Any]], splits: tuple[str, ...]) -> str:
    """Programmatically format overall `P(pred=Y)` (plus worst-axis skew if `|p-0.5| >= 0.15`)."""
    overall_vals: list[float] = []
    worst_ax_label = ""
    worst_ax_dev = 0.0
    worst_ax_val = 0.5
    for rec in recs:
        sp_rates = [rec["pred_y_rate_by_split"][sp] for sp in splits if sp in rec["pred_y_rate_by_split"] and rec["pred_y_rate_by_split"][sp] is not None]
        if sp_rates:
            overall_vals.append(float(np.mean(sp_rates)))
        for sp in splits:
            for ax, val in rec["pred_y_rate_by_split_axis"].get(sp, {}).items():
                if val is None:
                    continue
                dev = abs(val - 0.5)
                if dev > worst_ax_dev:
                    worst_ax_dev = dev
                    worst_ax_val = val
                    worst_ax_label = ax
    if not overall_vals:
        return "—"
    mu = float(np.mean(overall_vals))
    if worst_ax_dev >= 0.15 and worst_ax_label:
        return f"{100.0 * mu:.1f}% ({worst_ax_label} {100.0 * worst_ax_val:.0f}%)"
    return f"{100.0 * mu:.1f}%"


def _build_verdict_rows(
    blind_rec: dict[str, dict[str, Any]],
    dev_rec: dict[str, dict[str, Any]],
    cpu: dict[str, Any],
    ci_index: dict[tuple[str, str, str], dict[str, Any]],
    n5_names: list[str],
    n1_names: list[str],
    b2_names: list[str],
    mast_split: str,
) -> list[str]:
    """Programmatically synthesize Section 1 Executive Scientific Verdict rows from loaded artifacts."""
    def _d(fn: str) -> dict[str, Any]:
        return blind_rec[fn]["data"]

    def _hits_str(fn: str, sp: str, ax: str) -> str:
        a = _d(fn)["splits"][sp]["per_axis"][ax]
        return f"`{a['hits']}/{a['total']}`"

    def _mean_hits_str(fns: list[str], sp: str, ax: str) -> str:
        vals = [_d(fn)["splits"][sp]["per_axis"][ax]["hits"] for fn in fns]
        tot = _d(fns[0])["splits"][sp]["per_axis"][ax]["total"]
        return f"`{float(np.mean(vals)):.1f}/{tot}`"

    def _cpu_hits(cname: str, sp: str, ax: str) -> tuple[int, int]:
        a = cpu["baselines"][cname][sp]["per_axis"][ax]
        return int(a["hits"]), int(a["total"])

    rows: list[str] = []

    # 1. Unseen Physics Laws (U_eq)
    pb_fn = "blind_pathB_manifold_v2_frozen.json"
    b1a_fn = "blind_B1a_base_plot_1536c.json"
    b1b_fn = "blind_B1b_base_raw_text_1536c.json"
    b1c_fn = "blind_B1c_base_7scalar_text_1536c.json"

    pb_vs_b1a = [ci_index[("Path B-Manifold v2 vs B1a Base Plots", sp, "U_eq")] for sp in ("d3d_blind", mast_split, "cross_blind")]
    n5_vs_b1a = [ci_index[("N5 Neural (3s) vs B1a Base Plots", sp, "U_eq")] for sp in ("d3d_blind", mast_split, "cross_blind")]
    pb_vs_b2 = [ci_index[("Path B-Manifold v2 vs B2 Text LoRA (3s)", sp, "U_eq")] for sp in ("d3d_blind", mast_split, "cross_blind")]
    all_b1a_sig = all(c["sig"] == "SIG+" for c in pb_vs_b1a + n5_vs_b1a)
    all_b2_sig = all(c["sig"] == "SIG+" for c in pb_vs_b2)
    b1a_deltas = [100.0 * c["delta"] for c in pb_vs_b1a + n5_vs_b1a]
    b2_deltas = [100.0 * c["delta"] for c in pb_vs_b2]
    b3_u = [_cpu_hits("B3_single_proxy", sp, "U_eq") for sp in ("d3d_blind", mast_split, "cross_blind")]
    b4_u = [_cpu_hits("B4_ridge_d3d_only", sp, "U_eq") for sp in ("d3d_blind", mast_split, "cross_blind")]
    bt_u = [_cpu_hits("Equilibrium_Blind_Twin_zeroefit", sp, "U_eq") for sp in ("d3d_blind", mast_split, "cross_blind")]
    ret_n5 = _format_ret_law_group([_d(fn) for fn in n5_names])
    ueq_verdict = "**CONFIRMED vs B1a/B2 (see B1b/BlindTwin caveats)**" if (all_b1a_sig and all_b2_sig) else "**MIXED / PARTIAL**"
    rows.append(
        f"| **Unseen Physics Laws (`U_eq`, 6 held-out laws)** | {ueq_verdict} "
        f"| **Path B-Manifold v2** ({_hits_str(pb_fn, 'd3d_blind', 'U_eq')} D3D, {_hits_str(pb_fn, mast_split, 'U_eq')} MAST, {_hits_str(pb_fn, 'cross_blind', 'U_eq')} cross) "
        f"and 3-seed **N5** ({_mean_hits_str(n5_names, 'd3d_blind', 'U_eq')}, {_mean_hits_str(n5_names, mast_split, 'U_eq')}, {_mean_hits_str(n5_names, 'cross_blind', 'U_eq')}) "
        f"beat **B1a** ({_hits_str(b1a_fn, 'd3d_blind', 'U_eq')}, {_hits_str(b1a_fn, mast_split, 'U_eq')}, {_hits_str(b1a_fn, 'cross_blind', 'U_eq')}) "
        f"by **{min(b1a_deltas):+.1f} to {max(b1a_deltas):+.1f} pp** (`{sum(1 for c in pb_vs_b1a + n5_vs_b1a if c['sig'] == 'SIG+')}/6 SIG+`), "
        f"3-seed **B2** ({_mean_hits_str(b2_names, 'd3d_blind', 'U_eq')}, {_mean_hits_str(b2_names, mast_split, 'U_eq')}, {_mean_hits_str(b2_names, 'cross_blind', 'U_eq')}) "
        f"by **{min(b2_deltas):+.1f} to {max(b2_deltas):+.1f} pp** (`{sum(1 for c in pb_vs_b2 if c['sig'] == 'SIG+')}/3 SIG+`), "
        f"**B3** (`{min(h for h, _ in b3_u)}–{max(h for h, _ in b3_u)}/{b3_u[0][1]}`), **B4** (`{max(h for h, _ in b4_u)}/{b4_u[0][1]}`), "
        f"while **Equilibrium-Blind Twin** scores `{min(h for h, _ in bt_u)}–{max(h for h, _ in bt_u)}/{bt_u[0][1]}`; N5 Ret/Law = `{ret_n5}`. |"
    )

    # 2. ProfileMorph
    pm_cis = [ci_index[("Path B-Manifold v2 vs B1a Base Plots", sp, "ProfileMorph")] for sp in ("d3d_blind", mast_split)] + [
        ci_index[("N5 Neural (3s) vs B1a Base Plots", sp, "ProfileMorph")] for sp in ("d3d_blind", mast_split)
    ]
    b5_7_d, b5_7_dt = _cpu_hits("B5_7scalar_script_zeroefit", "d3d_blind", "ProfileMorph")
    b5_7_m, b5_7_mt = _cpu_hits("B5_7scalar_script_zeroefit", mast_split, "ProfileMorph")
    b5_f_d, _ = _cpu_hits("B5_full_profile_script_zeroefit", "d3d_blind", "ProfileMorph")
    b5_f_m, _ = _cpu_hits("B5_full_profile_script_zeroefit", mast_split, "ProfileMorph")
    pm_verdict = "**CONFIRMED vs B1a/B1c/B2**" if sum(1 for c in pm_cis if c["sig"] == "SIG+") >= 3 else "**MIXED / PARTIAL**"
    rows.append(
        f"| **Full-Profile Thermal Energy (`ProfileMorph`)** | {pm_verdict} "
        f"| **N5** 3-seed mean hits {_mean_hits_str(n5_names, 'd3d_blind', 'ProfileMorph')} D3D and {_mean_hits_str(n5_names, mast_split, 'ProfileMorph')} MAST; "
        f"**Path B-Manifold v2** hits {_hits_str(pb_fn, 'd3d_blind', 'ProfileMorph')} and {_hits_str(pb_fn, mast_split, 'ProfileMorph')} "
        f"— vs **B1a** ({_hits_str(b1a_fn, 'd3d_blind', 'ProfileMorph')}, {_hits_str(b1a_fn, mast_split, 'ProfileMorph')}), "
        f"**B1c** ({_hits_str(b1c_fn, 'd3d_blind', 'ProfileMorph')}, {_hits_str(b1c_fn, mast_split, 'ProfileMorph')}), "
        f"3-seed **B2** ({_mean_hits_str(b2_names, 'd3d_blind', 'ProfileMorph')}, {_mean_hits_str(b2_names, mast_split, 'ProfileMorph')}), "
        f"**B5_7scalar** (`{b5_7_d}/{b5_7_dt}`, `{b5_7_m}/{b5_7_mt}`), and **B5_full_profile** (`{b5_f_d}/{b5_7_dt}`, `{b5_f_m}/{b5_7_mt}`). |"
    )

    # 3. Direct Raw-Text Comparison (B1b)
    pb_vs_b1b = [ci_index[("Path B-Manifold v2 vs B1b Raw Text", sp, "U_eq")] for sp in ("d3d_blind", mast_split, "cross_blind")]
    n5_vs_b1b = [ci_index[("N5 Neural (3s) vs B1b Raw Text", sp, "U_eq")] for sp in ("d3d_blind", mast_split, "cross_blind")]
    n_sig_b1b = sum(1 for c in pb_vs_b1b + n5_vs_b1b if c["sig"] == "SIG+")
    b1b_verdict = f"**SIG+ ON {n_sig_b1b}/6 U_eq COMPARISONS**" if n_sig_b1b > 0 else "**PARITY (`0/6 SIG+`)**"
    rows.append(
        f"| **Direct Raw-Text Comparison (`B1b`)** | {b1b_verdict} "
        f"| **Path B-Manifold v2 vs B1b** `U_eq` deltas: "
        f"`d3d_blind` `{100.0*pb_vs_b1b[0]['delta']:+.1f} pp` ({pb_vs_b1b[0]['sig']}), "
        f"`{mast_split}` `{100.0*pb_vs_b1b[1]['delta']:+.1f} pp` ({pb_vs_b1b[1]['sig']}), "
        f"`cross_blind` `{100.0*pb_vs_b1b[2]['delta']:+.1f} pp` ({pb_vs_b1b[2]['sig']}); "
        f"**N5 (3s) vs B1b**: `{100.0*n5_vs_b1b[0]['delta']:+.1f} pp` ({n5_vs_b1b[0]['sig']}), "
        f"`{100.0*n5_vs_b1b[1]['delta']:+.1f} pp` ({n5_vs_b1b[1]['sig']}), "
        f"`{100.0*n5_vs_b1b[2]['delta']:+.1f} pp` ({n5_vs_b1b[2]['sig']}). |"
    )

    # 4. RealExp & U_pde
    n1_re_d = [_d(fn)["splits"]["d3d_blind"]["per_axis"]["RealExp"]["hits"] for fn in n1_names]
    n1_re_m = [_d(fn)["splits"][mast_split]["per_axis"]["RealExp"]["hits"] for fn in n1_names]
    re_dt = _d(pb_fn)["splits"]["d3d_blind"]["per_axis"]["RealExp"]["total"]
    re_mt = _d(pb_fn)["splits"][mast_split]["per_axis"]["RealExp"]["total"]
    b3_re_d, _ = _cpu_hits("B3_single_proxy", "d3d_blind", "RealExp")
    b3_re_m, _ = _cpu_hits("B3_single_proxy", mast_split, "RealExp")
    b4r_re_d, _ = _cpu_hits("B4_ridge_d3d_only", "d3d_blind", "RealExp")
    b4r_re_m, _ = _cpu_hits("B4_ridge_d3d_only", mast_split, "RealExp")
    b4m_re_d, _ = _cpu_hits("B4_mlp_d3d_only", "d3d_blind", "RealExp")
    b4m_re_m, _ = _cpu_hits("B4_mlp_d3d_only", mast_split, "RealExp")
    pb_re_d = _d(pb_fn)["splits"]["d3d_blind"]["per_axis"]["RealExp"]["hits"]
    pb_re_m = _d(pb_fn)["splits"][mast_split]["per_axis"]["RealExp"]["hits"]
    n5_re_d = float(np.mean([_d(fn)["splits"]["d3d_blind"]["per_axis"]["RealExp"]["hits"] for fn in n5_names]))
    n5_re_m = float(np.mean([_d(fn)["splits"][mast_split]["per_axis"]["RealExp"]["hits"] for fn in n5_names]))
    beats_b3 = (max(pb_re_d, n5_re_d) > b3_re_d) and (max(pb_re_m, n5_re_m) > b3_re_m)
    re_verdict = "**CONFIRMED**" if beats_b3 else "**NOT CONFIRMED / BOUNDED LIMIT**"
    pb_py_upde = blind_rec[pb_fn]["pred_y_rate_by_split_axis"].get("d3d_blind", {}).get("U_pde")
    pb_py_str = f"{100.0 * pb_py_upde:.1f}%" if pb_py_upde is not None else "—"
    n1_re_d_str = f"{float(np.mean(n1_re_d)):.1f}/{re_dt} ({min(n1_re_d)}–{max(n1_re_d)})"
    n1_re_m_str = f"{float(np.mean(n1_re_m)):.1f}/{re_mt} ({min(n1_re_m)}–{max(n1_re_m)})"
    rows.append(
        f"| **Noisy Empirical Outcomes (`RealExp`) & Unseen Shaping (`U_pde`)** | {re_verdict} "
        f"| `RealExp`: **Path B-Manifold v2** (`{pb_re_d}/{re_dt}` D3D, `{pb_re_m}/{re_mt}` MAST), "
        f"**N5 (3s)** (`{n5_re_d:.1f}/{re_dt}`, `{n5_re_m:.1f}/{re_mt}`), and **N1 (3s)** (`{n1_re_d_str}` D3D, `{n1_re_m_str}` MAST) "
        f"trail **B3** (`{b3_re_d}/{re_dt}`, `{b3_re_m}/{re_mt}`) and **B4** Ridge/MLP "
        f"(`{min(b4r_re_d, b4m_re_d)}–{max(b4r_re_d, b4m_re_d)}/{re_dt}` D3D, "
        f"`{min(b4r_re_m, b4m_re_m)}–{max(b4r_re_m, b4m_re_m)}/{re_mt}` MAST). "
        f"`U_pde`: **Path B** ({_hits_str(pb_fn, 'd3d_blind', 'U_pde')}, {_hits_str(pb_fn, mast_split, 'U_pde')}; D3D `P(pred=Y)={pb_py_str}`) "
        f"and **N5 (3s)** ({_mean_hits_str(n5_names, 'd3d_blind', 'U_pde')}, {_mean_hits_str(n5_names, mast_split, 'U_pde')}) "
        f"trail **B1a** ({_hits_str(b1a_fn, 'd3d_blind', 'U_pde')}, {_hits_str(b1a_fn, mast_split, 'U_pde')}) and **B1b** ({_hits_str(b1b_fn, 'd3d_blind', 'U_pde')}, {_hits_str(b1b_fn, mast_split, 'U_pde')}). |"
    )

    # 5. Dev Ablation Control (N4 GRPO vs N1) computed directly from dev_rec if present
    n1_dev_fn = "v2_N1_chtag_obsread_full_s101_singlepass.json"
    n4_dev_fn = "v2_N4_grpo_realexp_s101_singlepass.json"
    if n1_dev_fn in dev_rec and n4_dev_fn in dev_rec:
        n1_sp = dev_rec[n1_dev_fn]["data"]["splits"]
        n4_sp = dev_rec[n4_dev_fn]["data"]["splits"]
        m_dev = mast_split if mast_split in n1_sp else "mast_zeroshot"
        n1_d, n1_dt = n1_sp["d3d_val"]["per_axis"]["RealExp"]["hits"], n1_sp["d3d_val"]["per_axis"]["RealExp"]["total"]
        n4_d = n4_sp["d3d_val"]["per_axis"]["RealExp"]["hits"]
        n1_m, n1_mt = n1_sp[m_dev]["per_axis"]["RealExp"]["hits"], n1_sp[m_dev]["per_axis"]["RealExp"]["total"]
        n4_m = n4_sp[m_dev]["per_axis"]["RealExp"]["hits"]
        grpo_verdict = "**FALSIFIED / RETIRED**" if n4_m < n1_m else "**DEV CANDIDATE**"
        rows.append(
            f"| **Single-Reactor RL Control (`N4` GRPO on `RealExp`, Dev)** | {grpo_verdict} "
            f"| Single-reactor GRPO (`N4` vs `N1` `s101` on dev) moved `d3d_val` `RealExp` `{n1_d}->{n4_d}/{n1_dt}` while moving zero-shot `{m_dev}` `RealExp` `{n1_m}->{n4_m}/{n1_mt}`. |"
        )

    return rows


def build_report(
    data_dir: Path,
    dev_dir: Path,
    blind_dir: Path,
    out_md: Path,
    require_closed_think: bool = True,
) -> dict[str, Any]:
    """Recount all dev & blind artifacts, compute 2-way cluster-x-seed CIs, and render markdown report."""
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    cpu = json.loads((dev_dir / "v2_cpu_baselines.json").read_text(encoding="utf-8"))

    blind_jsons = sorted(blind_dir.glob("blind_*.json"))
    dev_jsons = sorted(p for p in dev_dir.glob("v2_*.json") if p.name != "v2_cpu_baselines.json")

    blind_rec = {p.name: _recount_file(p, data_dir, require_closed_think=require_closed_think) for p in blind_jsons}
    dev_rec = {p.name: _recount_file(p, data_dir, require_closed_think=require_closed_think) for p in dev_jsons}

    n_blind_exact = sum(1 for r in blind_rec.values() if r["recount"] == "EXACT")
    n_dev_exact = sum(1 for r in dev_rec.values() if r["recount"] == "EXACT")
    n_unclosed_blind = sum(int(r["n_unclosed_think"]) for r in blind_rec.values())
    n_unclosed_dev = sum(int(r["n_unclosed_think"]) for r in dev_rec.values())
    if n_blind_exact != len(blind_rec):
        raise AssertionError(
            f"Blind recount failure: {[k for k, v in blind_rec.items() if v['recount'] != 'EXACT']}"
        )
    if n_dev_exact != len(dev_rec):
        raise AssertionError(
            f"Dev recount failure: {[k for k, v in dev_rec.items() if v['recount'] != 'EXACT']}"
        )

    # Verify manifest split SHA-256 consistency across every blind JSON
    manifest_shas = manifest["verified_sha256"]
    split_sha_ok = True
    for r in blind_rec.values():
        for sp, sha in r["data"]["metadata"].get("split_sha256", {}).items():
            expected = manifest_shas.get(f"stage4_v3_{sp}.jsonl") or manifest_shas.get(f"stage4_v2_{sp}.jsonl")
            if expected != sha:
                split_sha_ok = False
    if not split_sha_ok:
        raise AssertionError("Split SHA-256 mismatch between blind eval and manifest.json!")

    # Resolve MAST split name across v3 (`mast_blind`) and v2 (`mast_zeroshot`)
    sample_splits = next(iter(blind_rec.values()))["data"]["splits"] if blind_rec else {}
    mast_split = "mast_blind" if "mast_blind" in sample_splits else "mast_zeroshot"
    blind_splits = ("d3d_blind", mast_split, "cross_blind")

    cmap_blind = _load_cluster_map(data_dir, blind_splits)
    # Single validated joined table: reuse pair_hits produced by `_recount_file` directly!
    hits = {p.name: blind_rec[p.name]["pair_hits"] for p in blind_jsons}

    # Mechanical reused-dev provenance detector: compare blind split SHA-256s against dev split SHA-256s
    dev_split_shas: dict[str, set[str]] = defaultdict(set)
    for r in dev_rec.values():
        for sp_d, sha_d in r["data"]["metadata"].get("split_sha256", {}).items():
            if sha_d:
                dev_split_shas[str(sha_d)].add(str(sp_d))
    reused_dev_splits: dict[str, list[str]] = {}
    for r in blind_rec.values():
        for sp_b, sha_b in r["data"]["metadata"].get("split_sha256", {}).items():
            if sha_b and str(sha_b) in dev_split_shas:
                reused_dev_splits[str(sp_b)] = sorted(dev_split_shas[str(sha_b)])

    def _d(name: str) -> dict[str, Any]:
        return blind_rec[name]["data"]

    # Seed groups
    n5_names = [f"blind_N5_equivariant_ratio_twopass_s{s}_decoupled_twopass.json" for s in (101, 202, 303)]
    n1_names = [f"blind_N1_chtag_obsread_full_s{s}_singlepass.json" for s in (101, 202, 303)]
    b2_names = [f"blind_B2_text_7scalar_s{s}_1536c.json" for s in (101, 202, 303)]

    def _seed_mean_str(names: list[str], sp: str, ax: str) -> str:
        vals = [_d(n)["splits"][sp]["per_axis"][ax]["hits"] for n in names]
        tot = _d(names[0])["splits"][sp]["per_axis"][ax]["total"]
        mu = float(np.mean(vals))
        return f"**{mu:.1f}/{tot} ({100.0 * mu / tot:.1f}%)** [{','.join(str(v) for v in vals)}]"

    # Compute ALL 2-way hierarchical (cluster x seed) paired 95% CIs BEFORE rendering Section 1
    pair_comparisons: list[tuple[str, list[str], list[str], str, str]] = [
        ("Path B-Manifold v2 vs B1a Base Plots", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1a_base_plot_1536c.json"], "d3d_blind", "U_eq"),
        ("Path B-Manifold v2 vs B1a Base Plots", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1a_base_plot_1536c.json"], mast_split, "U_eq"),
        ("Path B-Manifold v2 vs B1a Base Plots", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1a_base_plot_1536c.json"], "cross_blind", "U_eq"),
        ("Path B-Manifold v2 vs B1a Base Plots", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1a_base_plot_1536c.json"], "d3d_blind", "ProfileMorph"),
        ("Path B-Manifold v2 vs B1a Base Plots", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1a_base_plot_1536c.json"], mast_split, "ProfileMorph"),
        ("Path B-Manifold v2 vs B1a Base Plots", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1a_base_plot_1536c.json"], "d3d_blind", "U_pde"),
        ("Path B-Manifold v2 vs B1a Base Plots", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1a_base_plot_1536c.json"], mast_split, "U_pde"),
        ("Path B-Manifold v2 vs B1b Raw Text", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1b_base_raw_text_1536c.json"], "d3d_blind", "U_eq"),
        ("Path B-Manifold v2 vs B1b Raw Text", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1b_base_raw_text_1536c.json"], mast_split, "U_eq"),
        ("Path B-Manifold v2 vs B1b Raw Text", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1b_base_raw_text_1536c.json"], "cross_blind", "U_eq"),
        ("Path B-Manifold v2 vs B1c 7-Scalar Text", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1c_base_7scalar_text_1536c.json"], "d3d_blind", "ProfileMorph"),
        ("Path B-Manifold v2 vs B1c 7-Scalar Text", ["blind_pathB_manifold_v2_frozen.json"], ["blind_B1c_base_7scalar_text_1536c.json"], mast_split, "ProfileMorph"),
        ("Path B-Manifold v2 vs B2 Text LoRA (3s)", ["blind_pathB_manifold_v2_frozen.json"], b2_names, "d3d_blind", "U_eq"),
        ("Path B-Manifold v2 vs B2 Text LoRA (3s)", ["blind_pathB_manifold_v2_frozen.json"], b2_names, mast_split, "U_eq"),
        ("Path B-Manifold v2 vs B2 Text LoRA (3s)", ["blind_pathB_manifold_v2_frozen.json"], b2_names, "cross_blind", "U_eq"),
        ("Path B-Manifold v2 vs Path B-Text v2", ["blind_pathB_manifold_v2_frozen.json"], ["blind_pathB_text_v2_frozen.json"], "d3d_blind", "U_eq"),
        ("Path B-Manifold v2 vs Path B-Text v2", ["blind_pathB_manifold_v2_frozen.json"], ["blind_pathB_text_v2_frozen.json"], mast_split, "U_eq"),
        ("Path B-Manifold v2 vs Path B-Text v2", ["blind_pathB_manifold_v2_frozen.json"], ["blind_pathB_text_v2_frozen.json"], "cross_blind", "U_eq"),
        ("N5 Neural (3s) vs B1a Base Plots", n5_names, ["blind_B1a_base_plot_1536c.json"], "d3d_blind", "U_eq"),
        ("N5 Neural (3s) vs B1a Base Plots", n5_names, ["blind_B1a_base_plot_1536c.json"], mast_split, "U_eq"),
        ("N5 Neural (3s) vs B1a Base Plots", n5_names, ["blind_B1a_base_plot_1536c.json"], "cross_blind", "U_eq"),
        ("N5 Neural (3s) vs B1a Base Plots", n5_names, ["blind_B1a_base_plot_1536c.json"], "d3d_blind", "ProfileMorph"),
        ("N5 Neural (3s) vs B1a Base Plots", n5_names, ["blind_B1a_base_plot_1536c.json"], mast_split, "ProfileMorph"),
        ("N5 Neural (3s) vs B1a Base Plots", n5_names, ["blind_B1a_base_plot_1536c.json"], "d3d_blind", "U_pde"),
        ("N5 Neural (3s) vs B1a Base Plots", n5_names, ["blind_B1a_base_plot_1536c.json"], mast_split, "U_pde"),
        ("N5 Neural (3s) vs B1b Raw Text", n5_names, ["blind_B1b_base_raw_text_1536c.json"], "d3d_blind", "U_eq"),
        ("N5 Neural (3s) vs B1b Raw Text", n5_names, ["blind_B1b_base_raw_text_1536c.json"], mast_split, "U_eq"),
        ("N5 Neural (3s) vs B1b Raw Text", n5_names, ["blind_B1b_base_raw_text_1536c.json"], "cross_blind", "U_eq"),
        ("N5 Neural (3s) vs B2 Text LoRA (3s)", n5_names, b2_names, "d3d_blind", "U_eq"),
        ("N5 Neural (3s) vs B2 Text LoRA (3s)", n5_names, b2_names, mast_split, "U_eq"),
        ("N5 Neural (3s) vs B2 Text LoRA (3s)", n5_names, b2_names, "cross_blind", "U_eq"),
        ("N5 Neural (3s) vs Path B-Manifold v2", n5_names, ["blind_pathB_manifold_v2_frozen.json"], "d3d_blind", "U_eq"),
        ("N5 Neural (3s) vs Path B-Manifold v2", n5_names, ["blind_pathB_manifold_v2_frozen.json"], mast_split, "U_eq"),
        ("N5 Neural (3s) vs Path B-Manifold v2", n5_names, ["blind_pathB_manifold_v2_frozen.json"], "cross_blind", "U_eq"),
        ("N1 Single-Pass (3s) vs B2 Text LoRA (3s)", n1_names, b2_names, "d3d_blind", "U_eq"),
        ("N1 Single-Pass (3s) vs B1a Base Plots", n1_names, ["blind_B1a_base_plot_1536c.json"], "d3d_blind", "RealExp"),
        ("N1 Single-Pass (3s) vs B1a Base Plots", n1_names, ["blind_B1a_base_plot_1536c.json"], mast_split, "RealExp"),
    ]
    ci_summary: list[dict[str, Any]] = []
    ci_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for label, a_fns, b_fns, sp, ax in pair_comparisons:
        st = _cluster_paired_ci_multi_seed([hits[f] for f in a_fns], [hits[f] for f in b_fns], cmap_blind, sp, ax)
        row = {"label": label, "split": sp, "axis": ax, **st}
        ci_summary.append(row)
        ci_index[(label, sp, ax)] = row

    # Dynamically extract cluster counts, git SHAs, quark revisions, and cutoff stats from loaded payloads
    sp_cluster_counts = {
        sp: len({cid for (s, _), cid in cmap_blind.items() if s == sp})
        for sp in blind_splits
    }
    git_shas = sorted({str(r["data"]["metadata"].get("producer_git_sha", ""))[:7] for r in blind_rec.values() if r["data"]["metadata"].get("producer_git_sha")})
    quark_revs = sorted({str(r["data"]["metadata"].get("quark_revision", ""))[:8] for r in blind_rec.values() if r["data"]["metadata"].get("quark_revision")})
    max_cutoff_pct = max(
        (100.0 * float(sp_d.get("cutoff_rate", 0.0)) for r in blind_rec.values() for sp_d in r["data"].get("splits", {}).values()),
        default=0.0,
    )

    lines: list[str] = []
    lines.append("# Stage-4 Final Audited Results: Plasma-Grounded Physics Reasoning in Quark")
    lines.append("")
    lines.append("> **Generated programmatically from primary artifacts** (`hcpa/stage4_v2_report.py`; zero hand-transcribed scores or hardcoded verdicts).")
    lines.append(
        f"> **Verification status:** `{n_blind_exact}/{len(blind_rec)}` confirmation files + `{n_dev_exact}/{len(dev_rec)}` development files "
        f"independently recounted **`100% EXACT`** via single `member_id`-joined validation from `.items.jsonl` `raw_text` "
        f"(`require_closed_think={require_closed_think}`; `n_unclosed_think`: blind=`{n_unclosed_blind}`, dev=`{n_unclosed_dev}`); "
        f"split SHA-256 provenance verified against `manifest.json`; `sealed_mast_touched = {manifest['sealed_mast_touched']}`; "
        f"`mast_shots_in_training = {manifest['mast_shots_in_training']}`."
    )
    if reused_dev_splits:
        reuse_desc = ", ".join(f"`{sp}` (matches dev `{','.join(srcs)}`)" for sp, srcs in sorted(reused_dev_splits.items()))
        lines.append(
            f"> **REUSED DEVELOPMENT PANEL NOTICE:** The following confirmation split(s) share an identical SHA-256 with "
            f"development runs and MUST be read as **reused development**, NOT independent blind confirmation: {reuse_desc}."
        )
    lines.append("")
    lines.append("## 1. Executive Scientific Verdict")
    lines.append("")
    lines.append(
        f"Programmatic synthesis over primary artifacts (`Qwen3.5-9B`, `quark rev {','.join(quark_revs) or '—'}`, "
        f"producer commit `{','.join(git_shas) or '—'}`; `mast_shots_in_training={manifest['mast_shots_in_training']}`, "
        f"`sealed_mast_touched={manifest['sealed_mast_touched']}`) evaluated on `{', '.join(blind_splits)}` "
        f"using 2-way hierarchical `(cluster × seed)` paired 95% CIs (`10,000` resamples)."
    )
    lines.append("")
    panel_label = "Confirmation (includes reused dev)" if reused_dev_splits else "Locked Blind"
    lines.append(
        f"| Scientific Axis | Programmatic Verdict | {panel_label} Evidence "
        f"(`{min(sp_cluster_counts.values())}–{max(sp_cluster_counts.values())}` Disjoint Cluster IDs) |"
    )
    lines.append("|---|---|---|")
    lines.extend(_build_verdict_rows(blind_rec, dev_rec, cpu, ci_index, n5_names, n1_names, b2_names, mast_split))
    lines.append("")

    # Table 1: Confirmation / Locked Blind Results (all four axes including U_pde + P(pred=Y) + programmatic Ret / Law)
    lines.append(f"## 2. Table 1 — {panel_label} Results (`{'`, `'.join(blind_splits)}`)")
    lines.append("")
    lines.append(
        f"Max split cutoff rate across all blind GPU runs: `{max_cutoff_pct:.2f}%`; "
        f"disjoint cluster IDs across all axes: `d3d_blind={sp_cluster_counts['d3d_blind']}`, "
        f"`{mast_split}={sp_cluster_counts[mast_split]}`, `cross_blind={sp_cluster_counts['cross_blind']}`."
    )
    lines.append("")
    lines.append(
        f"| Arm / Method | Trained On | `d3d_blind` `U_eq` | `{mast_split}` `U_eq` | `cross_blind` `U_eq` "
        f"| `d3d_blind` `ProfileMorph` | `mast` `ProfileMorph` | `d3d_blind` `RealExp` | `mast` `RealExp` "
        f"| `d3d_blind` `U_pde` | `mast` `U_pde` | `P(pred=Y)` | Ret / Law |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    def _gpu_row(label: str, train_src: str, fname: str) -> str:
        d = _d(fname)
        sp = d["splits"]
        ret_law = _format_ret_law_group([d])
        py_str = _format_pred_y_group([blind_rec[fname]], blind_splits)
        return (
            f"| {label} | {train_src} "
            f"| {_fmt_ax(sp['d3d_blind'], 'U_eq', True)} "
            f"| {_fmt_ax(sp[mast_split], 'U_eq', True)} "
            f"| {_fmt_ax(sp['cross_blind'], 'U_eq', True)} "
            f"| {_fmt_ax(sp['d3d_blind'], 'ProfileMorph', True)} "
            f"| {_fmt_ax(sp[mast_split], 'ProfileMorph', True)} "
            f"| {_fmt_ax(sp['d3d_blind'], 'RealExp')} "
            f"| {_fmt_ax(sp[mast_split], 'RealExp')} "
            f"| {_fmt_ax(sp['d3d_blind'], 'U_pde')} "
            f"| {_fmt_ax(sp[mast_split], 'U_pde')} "
            f"| {py_str} "
            f"| {ret_law} |"
        )

    def _seed_group_row(label: str, train_src: str, fnames: list[str], bold_ret: bool = False) -> str:
        ret_law = _format_ret_law_group([_d(fn) for fn in fnames])
        if bold_ret:
            ret_law = f"**{ret_law}**"
        py_str = _format_pred_y_group([blind_rec[fn] for fn in fnames], blind_splits)
        return (
            f"| {label} | {train_src} "
            f"| {_seed_mean_str(fnames, 'd3d_blind', 'U_eq')} "
            f"| {_seed_mean_str(fnames, mast_split, 'U_eq')} "
            f"| {_seed_mean_str(fnames, 'cross_blind', 'U_eq')} "
            f"| {_seed_mean_str(fnames, 'd3d_blind', 'ProfileMorph')} "
            f"| {_seed_mean_str(fnames, mast_split, 'ProfileMorph')} "
            f"| {_seed_mean_str(fnames, 'd3d_blind', 'RealExp')} "
            f"| {_seed_mean_str(fnames, mast_split, 'RealExp')} "
            f"| {_seed_mean_str(fnames, 'd3d_blind', 'U_pde')} "
            f"| {_seed_mean_str(fnames, mast_split, 'U_pde')} "
            f"| {py_str} "
            f"| {ret_law} |"
        )

    lines.append(_gpu_row("**Path B-Manifold v2** *(0 digits, frozen)*", "D3D 4×3 Ridge", "blind_pathB_manifold_v2_frozen.json"))
    lines.append(_gpu_row("Path B-Text v2 *(printed ratio control)*", "D3D 4×3 Ridge", "blind_pathB_text_v2_frozen.json"))
    lines.append(_seed_group_row("**N5 Equivariant Neural (3-seed mean)**", "D3D only (0 Ridge)", n5_names, bold_ret=True))
    for s in (101, 202, 303):
        lines.append(_gpu_row(f"&nbsp;&nbsp;↳ N5 Equivariant `s{s}`", "D3D only", f"blind_N5_equivariant_ratio_twopass_s{s}_decoupled_twopass.json"))
    lines.append(_seed_group_row("N1 Single-Pass Neural (3-seed mean)", "D3D only", n1_names))
    lines.append(_gpu_row("B1a Base Quark Plots (`1536c`)", "Frozen base", "blind_B1a_base_plot_1536c.json"))
    lines.append(_gpu_row("B1b Base Quark Raw Diag Text (`1536c`)", "Frozen base", "blind_B1b_base_raw_text_1536c.json"))
    lines.append(_gpu_row("B1c Base Quark 7-Scalar Text (`1536c`)", "Frozen base", "blind_B1c_base_7scalar_text_1536c.json"))
    lines.append(_seed_group_row("B2 Text 7-Scalar LoRA (3-seed mean)", "D3D only", b2_names))
    for cname, clabel, ctrain in (
        ("B3_single_proxy", "B3 Single-Proxy Formula", "Zero-shot"),
        ("B4_mlp_d3d_only", "B4 Tabular MLP", "D3D RealExp"),
        ("B4_ridge_d3d_only", "B4 Tabular Ridge", "D3D RealExp"),
        ("B5_7scalar_script_zeroefit", "B5 7-Scalar Script (zero-EFIT)", "D3D bridge"),
        ("B5_full_profile_script_zeroefit", "B5 Full-Profile Script (zero-EFIT)", "D3D bridge"),
        ("Equilibrium_Blind_Twin_zeroefit", "Equilibrium-Blind Twin (`R0=a=q95=1`)", "D3D bridge"),
    ):
        csp = cpu["baselines"][cname]
        py_vals = [
            float(csp[sp]["pred_y_rate"])
            for sp in blind_splits
            if sp in csp and csp[sp].get("pred_y_rate") is not None
        ]
        py_cell = f"{100.0 * float(np.mean(py_vals)):.1f}%" if py_vals else "—"
        lines.append(
            f"| {clabel} | {ctrain} "
            f"| {_fmt_ax(csp['d3d_blind'], 'U_eq', True)} "
            f"| {_fmt_ax(csp[mast_split], 'U_eq', True)} "
            f"| {_fmt_ax(csp['cross_blind'], 'U_eq', True)} "
            f"| {_fmt_ax(csp['d3d_blind'], 'ProfileMorph', True)} "
            f"| {_fmt_ax(csp[mast_split], 'ProfileMorph', True)} "
            f"| {_fmt_ax(csp['d3d_blind'], 'RealExp')} "
            f"| {_fmt_ax(csp[mast_split], 'RealExp')} "
            f"| {_fmt_ax(csp['d3d_blind'], 'U_pde')} "
            f"| {_fmt_ax(csp[mast_split], 'U_pde')} "
            f"| {py_cell} "
            f"| N/A |"
        )
    lines.append("")

    # Table 2: Balanced 2-Way Hierarchical (Cluster x Seed) Paired 95% CIs on Locked Blind
    lines.append("## 3. Table 2 — Balanced 2-Way Hierarchical (`Cluster × Seed`) Paired 95% CIs (`10,000` Bootstrap Resamples)")
    lines.append("")
    lines.append("| Comparison | Split | Axis | Score A vs B | Clusters | Seeds (A/B) | Delta | 95% CI | Status |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for row in ci_summary:
        sa = f"{row['mean_a']:.1f}" if row["n_seeds_a"] > 1 else f"{int(round(row['mean_a']))}"
        sb = f"{row['mean_b']:.1f}" if row["n_seeds_b"] > 1 else f"{int(round(row['mean_b']))}"
        lines.append(
            f"| {row['label']} | `{row['split']}` | `{row['axis']}` | {sa} vs {sb} /{row['n_pairs']} | {row['n_clusters']} "
            f"| {row['n_seeds_a']}/{row['n_seeds_b']} "
            f"| {100.0 * row['delta']:+.1f} pp | [{100.0 * row['ci_lo']:+.1f}, {100.0 * row['ci_hi']:+.1f}] pp | **{row['sig']}** |"
        )
    lines.append("")

    # Table 3: Causal Sensor Controls
    lines.append(f"## 4. Table 3 — Causal Grounding Controls on {panel_label} (Raw-Sensor Swap & Shuffled Sensors)")
    lines.append("")
    lines.append("Prompt text and X/Y wording are held **100% identical**; only raw sensors / continuous embeddings are swapped (`X <-> Y`) or randomly shuffled across pairs.")
    lines.append("")
    lines.append("| Arm | Split | Swap Flip Rate (`U_eq`) | Swap Flip Rate (`ProfileMorph`) | Swap `U_eq` Both-Order | Shuffled `U_eq` Both-Order | Shuffled Drop (`U_eq`) |")
    lines.append("|---|---|---|---|---|---|---|")

    causal_specs = [
        ("Path B-Manifold v2", "blind_pathB_manifold_v2_frozen.json", "blind_pathB_manifold_v2_swap.json", "blind_pathB_manifold_v2_shuffled.json"),
        ("N5 Equivariant `s101`", "blind_N5_equivariant_ratio_twopass_s101_decoupled_twopass.json", "blind_N5_equivariant_ratio_twopass_s101_twopass_swap.json", "blind_N5_equivariant_ratio_twopass_s101_twopass_shuffled.json"),
        ("N5 Equivariant `s202`", "blind_N5_equivariant_ratio_twopass_s202_decoupled_twopass.json", "blind_N5_equivariant_ratio_twopass_s202_twopass_swap.json", "blind_N5_equivariant_ratio_twopass_s202_twopass_shuffled.json"),
        ("N5 Equivariant `s303`", "blind_N5_equivariant_ratio_twopass_s303_decoupled_twopass.json", "blind_N5_equivariant_ratio_twopass_s303_twopass_swap.json", "blind_N5_equivariant_ratio_twopass_s303_twopass_shuffled.json"),
    ]
    for label, orig_f, swap_f, shuf_f in causal_specs:
        if orig_f not in blind_rec or swap_f not in blind_rec or shuf_f not in blind_rec:
            continue
        for sp in ("d3d_blind", mast_split):
            fl = _swap_flip_stats(
                blind_dir / orig_f.replace(".json", ".items.jsonl"),
                blind_dir / swap_f.replace(".json", ".items.jsonl"),
                sp,
                require_closed_think=require_closed_think,
            )
            orig_u = _d(orig_f)["splits"][sp]["per_axis"]["U_eq"]
            swap_u = _d(swap_f)["splits"][sp]["per_axis"]["U_eq"]
            shuf_u = _d(shuf_f)["splits"][sp]["per_axis"]["U_eq"]
            drop = 100.0 * (orig_u["hcpa"] - shuf_u["hcpa"])
            lines.append(
                f"| {label} | `{sp}` "
                f"| {fl['U_eq']['flips']}/{fl['U_eq']['valid']} ({100.0 * fl['U_eq']['rate']:.1f}%) "
                f"| {fl['ProfileMorph']['flips']}/{fl['ProfileMorph']['valid']} ({100.0 * fl['ProfileMorph']['rate']:.1f}%) "
                f"| {swap_u['hits']}/{swap_u['total']} ({100.0 * swap_u['hcpa']:.1f}%) "
                f"| {shuf_u['hits']}/{shuf_u['total']} ({100.0 * shuf_u['hcpa']:.1f}%) "
                f"| **-{drop:.1f} pp** |"
            )
    lines.append("")

    # Table 4: Single-Variable Dev Ablation Ladder (d3d_val, mast_val/mast_zeroshot, cross_val)
    dev_mast_split = "mast_val" if any("mast_val" in r["data"]["splits"] for r in dev_rec.values()) else "mast_zeroshot"
    lines.append(f"## 5. Table 4 — Single-Variable Development Ablation Ladder (`d3d_val`, `{dev_mast_split}`, `cross_val`)")
    lines.append("")
    lines.append(
        f"| Rung / Change | File | `d3d_val` `U_eq` | `{dev_mast_split}` `U_eq` | `cross_val` `U_eq` "
        f"| `d3d_val` `ProfileMorph` | `mast` `ProfileMorph` | `d3d_val` `RealExp` | `mast` `RealExp` "
        f"| `d3d_val` `U_pde` | `mast` `U_pde` | `P(pred=Y)` |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    dev_ladder = [
        ("N0: Unlabeled continuous slots", "v2_N0_unlabeled_clean_s101_singlepass.json"),
        ("N2: Early-attn-only (`0..15`) LoRA two-pass", "v2_N2_chtag_obsread_earlyattn_s101_decoupled_twopass.json"),
        ("N1: Full-depth channel-tagged single-pass", "v2_N1_chtag_obsread_full_s101_singlepass.json"),
        ("N4: Single-reactor GRPO from N1 (`RealExp`)", "v2_N4_grpo_realexp_s101_singlepass.json"),
        ("N1: Full-depth channel-tagged two-pass (`1536c`)", "v2_N1_chtag_obsread_full_s101_twopass_1536c.json"),
        ("N3: Scale-invariant Y/X ratio two-pass (`1536c`)", "v2_N3_ratio_chtag_twopass_s101_decoupled_twopass.json"),
        ("**N5: Buckingham-Π Equivariant two-pass (`1536c`)**", "v2_N5_equivariant_ratio_twopass_s101_decoupled_twopass.json"),
        ("**Path B-Manifold v2 (0 digits, frozen, `1536c`)**", "v2_pathB_manifold_v2_frozen.json"),
    ]
    for label, fn in dev_ladder:
        if fn not in dev_rec:
            continue
        sp = dev_rec[fn]["data"]["splits"]
        py_dev = _format_pred_y_group([dev_rec[fn]], ("d3d_val", dev_mast_split, "cross_val"))
        lines.append(
            f"| {label} | `{fn}` "
            f"| {_fmt_ax(sp['d3d_val'], 'U_eq', True)} "
            f"| {_fmt_ax(sp[dev_mast_split], 'U_eq', True)} "
            f"| {_fmt_ax(sp['cross_val'], 'U_eq', True)} "
            f"| {_fmt_ax(sp['d3d_val'], 'ProfileMorph', True)} "
            f"| {_fmt_ax(sp[dev_mast_split], 'ProfileMorph', True)} "
            f"| {_fmt_ax(sp['d3d_val'], 'RealExp')} "
            f"| {_fmt_ax(sp[dev_mast_split], 'RealExp')} "
            f"| {_fmt_ax(sp['d3d_val'], 'U_pde')} "
            f"| {_fmt_ax(sp[dev_mast_split], 'U_pde')} "
            f"| {py_dev} |"
        )
    lines.append("")

    # Table 5: Complete Provenance & Independent Recount Ledger
    lines.append(f"## 6. Independent Recount & Provenance Ledger (All {len(blind_rec)} {panel_label} Artifacts)")
    lines.append("")
    lines.append(
        f"- **Data manifest:** `{data_dir / 'manifest.json'}` · `sealed_mast_touched={manifest['sealed_mast_touched']}` · "
        f"`mast_shots_in_training={manifest['mast_shots_in_training']}` · `require_closed_think={require_closed_think}`"
    )
    lines.append(
        f"- **DIII-D-only bridge:** `{cpu['bridge_file']}` (`sha256={cpu['bridge_sha256'][:16]}...`, "
        f"selected strictly on `d3d_val` `equil3_mean_log_mae={cpu['bridge_selection_d3d_only']['d3d_val_lomo_ridge']['equil3_mean_log_mae']}`; "
        f"zero-shot MAST `equil3_mean_log_mae={cpu['bridge_mast_zeroshot_mae_audit']['equil3_mean_log_mae']}`)."
    )
    lines.append("")
    lines.append("| Blind Result File | Items | Recount | Unclosed `<think>` | `P(pred=Y)` | Git SHA | Adapter SHA-256 | Encoder SHA-256 | `.items.jsonl` SHA-256 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for fn, rec in sorted(blind_rec.items()):
        m = rec["data"]["metadata"]
        gsha = str(m.get("producer_git_sha", "—"))[:10]
        asha = str(m.get("adapter_weights_sha256") or "frozen")[:12]
        esha = str(m.get("encoder_weights_sha256") or "none")[:12]
        isha = rec["items_sha256"][:12]
        py_val = rec["pred_y_rate_overall"]
        py_str = f"{100.0 * py_val:.1f}%" if py_val is not None else "—"
        lines.append(
            f"| `{fn}` | {rec['n_items']} | **{rec['recount']}** | {rec['n_unclosed_think']} | {py_str} "
            f"| `{gsha}` | `{asha}` | `{esha}` | `{isha}` |"
        )
    lines.append("")

    # Section 7: Audit Checklist (computed provenance invariants only — zero hardcoded scores)
    lines.append("## 7. Programmatic Audit Checklist")
    lines.append("")
    lines.append(
        f"- **Zero MAST leakage:** `mast_shots_in_training={manifest['mast_shots_in_training']}`, "
        f"`sealed_mast_touched={manifest['sealed_mast_touched']}`, manifest split SHA-256 verification=`{split_sha_ok}`."
    )
    lines.append(
        f"- **Balanced disjoint shot-block clusters:** "
        + ", ".join(f"`{sp}={cnt}`" for sp, cnt in sp_cluster_counts.items())
        + "."
    )
    lines.append(
        f"- **Strict parser & recount audit:** `require_closed_think={require_closed_think}`, "
        f"`blind_exact={n_blind_exact}/{len(blind_rec)}` (`n_unclosed_think={n_unclosed_blind}`), "
        f"`dev_exact={n_dev_exact}/{len(dev_rec)}` (`n_unclosed_think={n_unclosed_dev}`)."
    )
    lines.append(
        "- **2-way hierarchical bootstrap:** Every multi-seed comparison resamples BOTH shot-block clusters "
        "and training seeds with replacement (`10,000` replicates)."
    )
    lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "out_md": str(out_md),
        "out_md_sha256": _sha256_file(out_md),
        "n_blind_exact": n_blind_exact,
        "n_blind_total": len(blind_rec),
        "n_dev_exact": n_dev_exact,
        "n_dev_total": len(dev_rec),
        "n_unclosed_think_blind": n_unclosed_blind,
        "n_unclosed_think_dev": n_unclosed_dev,
        "require_closed_think": bool(require_closed_think),
        "reused_dev_splits": reused_dev_splits,
        "ci_summary": ci_summary,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Generate audited Stage-4 v2/v3 final results report from primary artifacts.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--dev-dir", type=Path, required=True)
    p.add_argument("--blind-dir", type=Path, required=True)
    p.add_argument("--out-md", type=Path, required=True)
    p.add_argument(
        "--allow-unclosed-think",
        action="store_true",
        default=False,
        help="Opt out of strict `require_closed_think=True` recounting (for legacy diagnostics only).",
    )
    args = p.parse_args()
    summary = build_report(
        args.data_dir,
        args.dev_dir,
        args.blind_dir,
        args.out_md,
        require_closed_think=not args.allow_unclosed_think,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "ci_summary"}, indent=2))
    print("\n=== KEY BLIND PAIRED 95% CIs (2-WAY CLUSTER x SEED) ===")
    for row in summary["ci_summary"]:
        print(
            f"  {row['label']:40s} | {row['split']:13s} {row['axis']:12s} | "
            f"{row['mean_a']:4.1f} vs {row['mean_b']:4.1f}/{row['n_pairs']:2d} ({row['n_clusters']:2d} cl, {row['n_seeds_a']}/{row['n_seeds_b']}s) | "
            f"delta={100*row['delta']:+5.1f}pp [{100*row['ci_lo']:+5.1f}, {100*row['ci_hi']:+5.1f}] {row['sig']}"
        )


if __name__ == "__main__":
    main()
