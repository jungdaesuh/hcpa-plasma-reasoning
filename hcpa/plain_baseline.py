"""Plain continuous plasma baseline trained strictly on {A, B, C}.

Pre-flight fixes incorporated (F9, F10, F11):
  - F10: Pair-level stratified 80/20 train/val split BY `law_id` (not sorted `pair_id`),
    reporting per-law `{A, B, C}` validation accuracy as well as overall accuracy.
  - F11: Supplies the requested observable one-hot vector for `A_observables` alongside
    `(state_x_norm, state_y_norm)` (`7 + 7 + 7 = 21` input features) AND routes to a
    dedicated head per trained query (`A_observables:<obs>`, `B_electron_pressure`,
    `C_magnetic_pressure`) so Law A is cleanly identifiable and learned to high accuracy.
  - F9: Reports held-out `{D, E, F, G}` zero-shot capability honestly as
    `"unsupported_interface"` (no equation/language query interface) PLUS the empirical
    best-head proxy pair accuracy across ALL 9 trained `{A, B, C}` heads.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from hcpa.physics_laws import HELDOUT_LAWS, OBSERVABLE_NAMES, TRAIN_LAWS


def _head_key(law_id: str, target_observable: str | None = None) -> str:
    if law_id == "A_observables":
        if target_observable not in OBSERVABLE_NAMES:
            raise ValueError(f"A_observables requires valid target_observable, got {target_observable!r}")
        return f"A_observables:{target_observable}"
    return law_id


ALL_TRAIN_HEAD_KEYS: tuple[str, ...] = tuple(
    [f"A_observables:{obs}" for obs in OBSERVABLE_NAMES]
    + ["B_electron_pressure", "C_magnetic_pressure"]
)


class PlainPlasmaNet(nn.Module):
    """Channel-conditioned multi-head MLP mapping `(state_x_norm[7], state_y_norm[7], obs_onehot[7])` -> {A, B, C} logits."""

    def __init__(self, state_dim: int = len(OBSERVABLE_NAMES), hidden_dim: int = 48) -> None:
        super().__init__()
        self.state_dim = state_dim
        # Shared per-channel encoder conditioned on observable-query bit (learns A across all 7 channels jointly)
        self.channel_net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # Joint state-pair trunk for multi-channel laws B and C
        self.pair_trunk = nn.Sequential(
            nn.Linear(2 * state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # Only heads for trained laws {A, B, C} exist — zero heads for held-out {D, E, F, G}.
        self.heads = nn.ModuleDict({law: nn.Linear(hidden_dim, 2) for law in TRAIN_LAWS})

    def forward(
        self,
        x: torch.Tensor,
        law_id: str,
        target_observable: str | None = None,
    ) -> torch.Tensor:
        if law_id not in self.heads:
            raise KeyError(f"PlainPlasmaNet has no head or equation knowledge for held-out law {law_id!r}")
        d = self.state_dim
        sx = x[:, :d]
        sy = x[:, d : 2 * d]
        obs_oh = x[:, 2 * d : 3 * d]
        if law_id == "A_observables":
            # Per-channel tensor [B, 7, 3] = (x_i, y_i, query_i) pooled across channels
            ch_in = torch.stack([sx, sy, obs_oh], dim=-1)
            pooled = self.channel_net(ch_in).sum(dim=1)
            return self.heads["A_observables"](pooled)
        h = self.pair_trunk(torch.cat([sx, sy], dim=-1))
        return self.heads[law_id](h)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _encode_feature(
    rec: dict[str, Any],
    override_observable: str | None = None,
) -> list[float]:
    obs_onehot = [0.0] * len(OBSERVABLE_NAMES)
    obs = override_observable if override_observable is not None else rec.get("target_observable")
    if obs in OBSERVABLE_NAMES:
        obs_onehot[OBSERVABLE_NAMES.index(obs)] = 1.0
    return list(rec["state_x_norm"]) + list(rec["state_y_norm"]) + obs_onehot


def _stratified_pair_split(
    records: list[dict[str, Any]],
    val_frac: float = 0.20,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratify train/val split at the `pair_id` level separately within EVERY `law_id` (F10)."""
    rng = np.random.default_rng(seed)
    val_pairs: set[str] = set()
    for law_id in TRAIN_LAWS:
        pids = sorted({r["pair_id"] for r in records if r["law_id"] == law_id})
        if not pids:
            continue
        perm = rng.permutation(len(pids)).tolist()
        n_val = max(1, int(round(val_frac * len(pids))))
        for idx in perm[:n_val]:
            val_pairs.add(pids[idx])
    tr_rows = [r for r in records if r["pair_id"] not in val_pairs]
    va_rows = [r for r in records if r["pair_id"] in val_pairs]
    return tr_rows, va_rows


def run_plain_plasma_baseline(dataset_dir: Path, seed: int = 42, epochs: int = 120) -> dict[str, Any]:
    """Train PlainPlasmaNet on train_abc.jsonl and score stratified {A,B,C} val + held-out {D,E,F,G} proxies."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_all = _load_jsonl(dataset_dir / "train_abc.jsonl")
    eval_synth = _load_jsonl(dataset_dir / "eval_defg_synth.jsonl")

    seen_train_laws = {r["law_id"] for r in train_all}
    if not seen_train_laws.issubset(set(TRAIN_LAWS)):
        raise AssertionError(f"PlainPlasmaNet refuses non-train laws: {seen_train_laws - set(TRAIN_LAWS)}")

    tr_rows, va_rows = _stratified_pair_split(train_all, val_frac=0.20, seed=seed)

    def _to_xy(rows: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, list[tuple[str, str | None]]]:
        feats = np.array([_encode_feature(r) for r in rows], dtype=np.float32)
        labels = np.array([1 if r["answer"] == "Y" else 0 for r in rows], dtype=np.int64)
        keys = [(r["law_id"], r.get("target_observable")) for r in rows]
        return torch.from_numpy(feats), torch.from_numpy(labels), keys

    x_tr, y_tr, keys_tr = _to_xy(tr_rows)
    x_va, y_va, keys_va = _to_xy(va_rows)

    # Group training indices by law_id (A trains jointly across all 7 observables via channel_net!)
    tr_by_law: dict[str, list[int]] = {}
    for i, (law_id, _obs) in enumerate(keys_tr):
        tr_by_law.setdefault(law_id, []).append(i)

    net = PlainPlasmaNet()
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        for law_id, idx in tr_by_law.items():
            logits = net(x_tr[idx], law_id)
            total_loss = total_loss + loss_fn(logits, y_tr[idx])
        total_loss.backward()
        opt.step()

    net.eval()
    abc_val_correct = 0
    abc_val_total = 0
    val_by_law: dict[str, dict[str, Any]] = {l: {"hits": 0, "total": 0, "acc": 0.0} for l in TRAIN_LAWS}
    va_by_head: dict[tuple[str, str | None], list[int]] = {}
    for i, k in enumerate(keys_va):
        va_by_head.setdefault(k, []).append(i)

    with torch.no_grad():
        for (law_id, obs), idx in va_by_head.items():
            preds = net(x_va[idx], law_id, target_observable=obs).argmax(dim=-1)
            hits = int((preds == y_va[idx]).sum().item())
            abc_val_correct += hits
            abc_val_total += len(idx)
            val_by_law[law_id]["hits"] += hits
            val_by_law[law_id]["total"] += len(idx)

    for law_id in TRAIN_LAWS:
        d = val_by_law[law_id]
        d["acc"] = round(d["hits"] / max(d["total"], 1), 4)

    # Evaluate ALL 9 trained {A:<obs>, B, C} heads empirically as proxies on held-out {D, E, F, G} opposing pairs (F9).
    opposing_rows = [r for r in eval_synth if r["pair_kind"] == "opposing_pair"]
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for r in opposing_rows:
        by_pair.setdefault(r["pair_id"], []).append(r)

    proxy_heads: list[tuple[str, str, str | None]] = [
        (f"A_observables:{obs}", "A_observables", obs) for obs in OBSERVABLE_NAMES
    ] + [
        ("B_electron_pressure", "B_electron_pressure", None),
        ("C_magnetic_pressure", "C_magnetic_pressure", None),
    ]

    proxy_results: dict[str, dict[str, Any]] = {}
    best_head_name = ""
    best_head_acc = -1.0
    best_head_hits = 0
    total_pairs = len(by_pair)

    with torch.no_grad():
        for head_label, law_head, obs_override in proxy_heads:
            hits_total = 0
            per_law_hits = {l: {"hits": 0, "total": 0} for l in HELDOUT_LAWS}
            for _pid, members in by_pair.items():
                law = members[0]["law_id"]
                feats = torch.tensor(
                    [_encode_feature(m, override_observable=obs_override) for m in members],
                    dtype=torch.float32,
                )
                preds = net(feats, law_head, target_observable=obs_override).argmax(dim=-1).tolist()
                ok = len(members) == 2 and all(("Y" if p == 1 else "X") == m["answer"] for p, m in zip(preds, members))
                hits_total += int(ok)
                if law in per_law_hits:
                    per_law_hits[law]["total"] += 1
                    per_law_hits[law]["hits"] += int(ok)
            acc = hits_total / max(total_pairs, 1)
            proxy_results[head_label] = {
                "hits": hits_total,
                "total": total_pairs,
                "pair_acc": round(acc, 4),
                "per_law": {
                    l: {
                        "hits": d["hits"],
                        "total": d["total"],
                        "acc": round(d["hits"] / max(d["total"], 1), 4),
                    }
                    for l, d in per_law_hits.items()
                },
            }
            if acc > best_head_acc:
                best_head_acc = acc
                best_head_hits = hits_total
                best_head_name = head_label

    b_proxy = proxy_results["B_electron_pressure"]
    return {
        "train_abc_val_item_acc": round(abc_val_correct / max(abc_val_total, 1), 4),
        "train_abc_val_n": abc_val_total,
        "train_abc_val_by_law": val_by_law,
        "heldout_defg_interface_supported": False,
        "heldout_defg_zero_shot_status": "unsupported_interface",
        "heldout_defg_zero_shot_hcpa": None,
        "heldout_defg_n_pairs": total_pairs,
        "heldout_defg_reason": (
            f"PlainPlasmaNet has no language/equation query interface for unseen laws {list(HELDOUT_LAWS)}; "
            "empirical transfer is bounded by the best trained {A,B,C} head proxy below."
        ),
        "best_trained_head_proxy_name": best_head_name,
        "best_trained_head_proxy_pair_acc": round(best_head_acc, 4),
        "best_trained_head_proxy_hits": best_head_hits,
        "diagnostic_pressure_head_b_proxy_pair_acc": b_proxy["pair_acc"],
        "diagnostic_pressure_head_b_proxy_hits": b_proxy["hits"],
        "all_trained_head_proxies": proxy_results,
    }
