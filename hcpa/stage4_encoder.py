"""Full-profile dimensionless Set-Transformer plasma encoder for Stage-4 PGMR on Quark.

Ingests variable-length raw diagnostic sets (up to 72 tokens per state: Thomson `T_e(R,Z)`
and `n_e(R,Z)` profiles + 19/11 PF/solenoid coils + `I_p` + `TF` MA-turns) normalized in
dimensionless machine-agnostic coordinates `((R - R0_phys)/a_phys, Z/a_phys)` plus optional
physics-anchor invariants (Arm C), and projects a pair of plasma states `(X, Y)` into
`K=24` continuous Quark token embeddings with:
  - Auxiliary physics head predicting dimensionless state invariants & targets (for prewarm
    and `OmniLearned` WSP shortcut excision),
  - RMS-normalized vocabulary-anchor projection (supporting `TowerBridge` Procrustes
    warm-start and BF16-verified `OmniLearned` shortcut excision on `lm_proj`),
  - Clean save/load with SHA-256 verification.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hcpa.plasma_encoder import (
    _rms_norm,
    splice_plasma_embeddings,
)
from hcpa.quark_runtime import (
    GenerationResult,
    clear_model_rope_deltas,
    get_stop_token_ids,
    trim_generated_ids,
)
from hcpa.stage3b_data import MODALITY_IDS, encode_sensor_scalar

PHYS_INVARIANT_KEYS: tuple[str, ...] = (
    "aspect_ratio_phys",
    "q95_phys",
    "te_peaking",
    "ne_peaking",
    "pe_peaking",
    "edge_pedestal_ratio",
    "beta_e_proxy",
    "beta_p_e_proxy",
    "shafranov_rel",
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

SPURIOUS_SCALE_KEYS: tuple[str, ...] = (
    "r0_phys",
    "a_phys",
    "bt_phys",
    "ip_MA",
)


@dataclass(frozen=True)
class FullProfileEncoderConfig:
    """Architecture specification for `FullProfilePlasmaEncoder`."""

    d_hidden: int = 256
    n_heads: int = 8
    n_layers: int = 2
    n_state_tokens: int = 12  # 12 tokens per state -> 24 total tokens for (X, Y) pair
    d_model: int = 4096
    n_modalities: int = 8
    n_phys_invariants: int = len(PHYS_INVARIANT_KEYS)
    use_physics_anchors: bool = True
    use_vocab_anchors: bool = True
    n_vocab_anchors: int = 64
    target_embed_rms: float = 0.025
    dropout: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FullProfileEncoderConfig:
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass(frozen=True)
class FullProfilePairBatch:
    """Collated batch of raw diagnostic token sets + dimensionless physics anchors for `(X, Y)`."""

    x_vals: torch.Tensor       # (B, Lx) float32
    x_coords: torch.Tensor     # (B, Lx, 2) float32 dimensionless ((R-R0)/a, Z/a)
    x_mods: torch.Tensor       # (B, Lx) long
    x_pad: torch.Tensor        # (B, Lx) bool (True = pad)
    x_phys: torch.Tensor       # (B, P) float32 normalized dimensionless invariants
    y_vals: torch.Tensor       # (B, Ly) float32
    y_coords: torch.Tensor     # (B, Ly, 2) float32
    y_mods: torch.Tensor       # (B, Ly) long
    y_pad: torch.Tensor        # (B, Ly) bool
    y_phys: torch.Tensor       # (B, P) float32

    def to(self, device: torch.device | str) -> FullProfilePairBatch:
        return FullProfilePairBatch(
            x_vals=self.x_vals.to(device),
            x_coords=self.x_coords.to(device),
            x_mods=self.x_mods.to(device),
            x_pad=self.x_pad.to(device),
            x_phys=self.x_phys.to(device),
            y_vals=self.y_vals.to(device),
            y_coords=self.y_coords.to(device),
            y_mods=self.y_mods.to(device),
            y_pad=self.y_pad.to(device),
            y_phys=self.y_phys.to(device),
        )


def _extract_phys_vec(in_phys: dict[str, float]) -> list[float]:
    out: list[float] = []
    for k in PHYS_INVARIANT_KEYS:
        v = float(in_phys.get(k, 0.0))
        if not math.isfinite(v):
            v = 0.0
        out.append(float(math.asinh(v)))
    return out


def collate_stage4_pair_batch(records: list[dict[str, Any]]) -> FullProfilePairBatch:
    """Pack Stage-4 pair records into dimensionless coordinate-normalized `FullProfilePairBatch`."""
    if not records:
        raise ValueError("Cannot collate empty Stage-4 record list")

    def _pack_side(side_key: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tok_lists = [r[side_key]["raw_tokens"] for r in records]
        phys_dicts = [r[side_key]["input_physics"] for r in records]
        max_len = max(max(len(tl) for tl in tok_lists), 1)
        bsz = len(records)
        vals = torch.zeros((bsz, max_len), dtype=torch.float32)
        coords = torch.zeros((bsz, max_len, 2), dtype=torch.float32)
        mods = torch.zeros((bsz, max_len), dtype=torch.long)
        pad = torch.ones((bsz, max_len), dtype=torch.bool)
        phys_t = torch.zeros((bsz, len(PHYS_INVARIANT_KEYS)), dtype=torch.float32)
        for b, (tl, pd) in enumerate(zip(tok_lists, phys_dicts)):
            r0 = max(float(pd.get("r0_phys", 1.5)), 0.25)
            a = max(float(pd.get("a_phys", 0.5)), 0.15)
            phys_t[b] = torch.tensor(_extract_phys_vec(pd), dtype=torch.float32)
            for j, tok in enumerate(tl):
                mod_id = int(tok[0])
                r_m, z_m, v_si, is_signed = float(tok[1]), float(tok[2]), float(tok[3]), bool(tok[4] > 0.5)
                vals[b, j] = encode_sensor_scalar(v_si, signed=is_signed)
                # Dimensionless machine-agnostic coordinates: global scalars stay (0, 0)
                if r_m > 0.0:
                    coords[b, j, 0] = float(np.clip((r_m - r0) / a, -4.0, 4.0))
                    coords[b, j, 1] = float(np.clip(z_m / a, -4.0, 4.0))
                mods[b, j] = mod_id
                pad[b, j] = False
        return vals, coords, mods, pad, phys_t

    xv, xc, xm, xp, xph = _pack_side("state_x")
    yv, yc, ym, yp, yph = _pack_side("state_y")
    return FullProfilePairBatch(xv, xc, xm, xp, xph, yv, yc, ym, yp, yph)


class FullProfilePlasmaEncoder(nn.Module):
    """Dimensionless Set-Transformer + Perceiver pooler projecting raw `(X, Y)` plasma states to Quark."""

    def __init__(self, config: FullProfileEncoderConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_hidden
        self.mod_embed = nn.Embedding(config.n_modalities, d)
        self.val_coord_proj = nn.Sequential(
            nn.Linear(3, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.in_norm = nn.LayerNorm(d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=config.n_heads,
            dim_feedforward=2 * d,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(enc_layer, num_layers=config.n_layers)

        # Learned per-state Perceiver queries (K_s tokens per state)
        self.state_queries = nn.Parameter(torch.randn(1, config.n_state_tokens, d) * 0.02)
        self.q_norm = nn.LayerNorm(d)
        self.kv_norm = nn.LayerNorm(d)
        self.pool_attn = nn.MultiheadAttention(d, config.n_heads, dropout=config.dropout, batch_first=True)
        self.state_id_embed = nn.Embedding(2, d)  # 0=State X, 1=State Y

        if config.use_physics_anchors:
            self.phys_proj = nn.Sequential(
                nn.Linear(config.n_phys_invariants, d),
                nn.GELU(),
                nn.Linear(d, d),
            )
        else:
            self.phys_proj = None

        # Auxiliary regression head predicting 3 primary DIII-D training targets (beta_n, li, future_dbeta_n)
        # per state for encoder prewarm & OmniLearned shortcut excision (zero held-out task labels!).
        self.aux_head = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 3),
        )

        # Direct linear projection into Quark embedding space (target of TowerBridge + OmniLearned WSP!)
        self.pre_lm_norm = nn.LayerNorm(d)
        self.lm_proj = nn.Linear(d, config.d_model)
        self.output_scale = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.register_buffer("target_embed_rms", torch.tensor(float(config.target_embed_rms), dtype=torch.float32))

        if config.use_vocab_anchors:
            self.anchor_head = nn.Linear(d, config.n_vocab_anchors)
            self.residual_gate = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
            self.register_buffer("vocab_anchors", torch.zeros(config.n_vocab_anchors, config.d_model))
        else:
            self.anchor_head = None
            self.residual_gate = None
            self.register_buffer("vocab_anchors", None)

    @property
    def n_total_tokens(self) -> int:
        return 2 * int(self.config.n_state_tokens)

    @torch.no_grad()
    def init_vocab_anchors(self, embed_weight: torch.Tensor, anchor_token_ids: list[int]) -> None:
        w_rms = float(embed_weight.detach().float().pow(2).mean().sqrt().clamp_min(1e-5).item())
        self.target_embed_rms.fill_(w_rms)
        if self.config.use_vocab_anchors and self.vocab_anchors is not None and anchor_token_ids:
            m = int(self.config.n_vocab_anchors)
            ids = (anchor_token_ids * ((m // len(anchor_token_ids)) + 1))[:m]
            idx_t = torch.tensor(ids, dtype=torch.long, device=embed_weight.device)
            anchors = embed_weight.detach().float().index_select(0, idx_t).to(device=self.vocab_anchors.device)
            self.vocab_anchors.copy_(anchors)

    def encode_single_state_latent(
        self,
        vals: torch.Tensor,
        coords: torch.Tensor,
        mods: torch.Tensor,
        pad_mask: torch.Tensor,
        phys: torch.Tensor,
        state_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one raw diagnostic state into `(K_s, d_hidden)` latent tokens + `(d_hidden,)` global vector."""
        bsz = int(vals.shape[0])
        enc_dtype = self.val_coord_proj[0].weight.dtype
        inp = torch.cat([vals.unsqueeze(-1), coords], dim=-1).to(dtype=enc_dtype)  # (B, L, 3)
        h = self.val_coord_proj(inp) + self.mod_embed(mods)
        h = self.in_norm(h)
        h = self.set_encoder(h, src_key_padding_mask=pad_mask)

        q = self.q_norm(self.state_queries.expand(bsz, -1, -1))
        kv = self.kv_norm(h)
        pooled, _ = self.pool_attn(q, kv, kv, key_padding_mask=pad_mask, need_weights=False)
        pooled = pooled + q

        if self.phys_proj is not None:
            p_emb = self.phys_proj(phys.to(dtype=enc_dtype)).unsqueeze(1)  # (B, 1, d)
            pooled = pooled + p_emb

        # Compute slot-invariant global_vec BEFORE adding state_id_embed so aux(Y, X) == -aux(X, Y) exactly!
        global_vec = pooled.mean(dim=1)  # (B, d)
        sid = torch.full((bsz, 1), int(state_idx), dtype=torch.long, device=vals.device)
        pooled = pooled + self.state_id_embed(sid)
        return pooled, global_vec

    def forward_latent(self, batch: FullProfilePairBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(latent_tokens[B, 2*K_s, d_hidden], pair_aux_diff[B, 3])`."""
        lx, gx = self.encode_single_state_latent(
            batch.x_vals, batch.x_coords, batch.x_mods, batch.x_pad, batch.x_phys, state_idx=0
        )
        ly, gy = self.encode_single_state_latent(
            batch.y_vals, batch.y_coords, batch.y_mods, batch.y_pad, batch.y_phys, state_idx=1
        )
        latent_toks = torch.cat([lx, ly], dim=1)  # (B, 2*K_s, d)
        # Antisymmetric pair difference head: aux(Y, X) = -aux(X, Y) by construction!
        diff_xy = self.aux_head(torch.cat([gx, gy], dim=-1)) - self.aux_head(torch.cat([gy, gx], dim=-1))
        return self.pre_lm_norm(latent_toks), diff_xy

    def project_latent_to_lm(self, latent_toks: torch.Tensor) -> torch.Tensor:
        """Project normalized `(B, 2*K_s, d_hidden)` latent tokens into Quark `(B, 2*K_s, d_model)`."""
        proj = self.lm_proj(latent_toks)
        scale = self.target_embed_rms.to(device=proj.device, dtype=torch.float32) * self.output_scale.float().clamp(
            0.25, 8.0
        )
        res_embed = _rms_norm(proj).float() * scale
        if (
            self.config.use_vocab_anchors
            and self.anchor_head is not None
            and self.vocab_anchors is not None
            and float(self.vocab_anchors.abs().sum().item()) > 0.0
        ):
            w = F.softmax(self.anchor_head(latent_toks).float(), dim=-1)
            anchor_mix = torch.matmul(w, self.vocab_anchors.to(device=proj.device, dtype=torch.float32))
            gate = self.residual_gate.float().clamp(-2.0, 2.0) if self.residual_gate is not None else 0.35
            out_f = _rms_norm(anchor_mix).float() * scale + gate * res_embed
            return out_f.to(dtype=proj.dtype)
        return res_embed.to(dtype=proj.dtype)

    def forward(self, batch: FullProfilePairBatch) -> tuple[torch.Tensor, torch.Tensor]:
        latent_toks, aux_diff = self.forward_latent(batch)
        return self.project_latent_to_lm(latent_toks), aux_diff


def build_stage4_multimodal_prompt(
    rec: dict[str, Any],
    slot_token: str,
    n_state_tokens: int,
    include_raw_text_invariants: bool = False,
) -> str:
    """Format Stage-4 continuous-plasma prompt with zero machine IDs or shot numbers."""
    x_slots = slot_token * int(n_state_tokens)
    y_slots = slot_token * int(n_state_tokens)
    blocks = [
        "Encoded full raw tokamak diagnostic profiles (Thomson T_e/n_e profiles, magnetic coils, SI amp-turns, and causal temporal trends):",
        f"State X continuous plasma embeddings: {x_slots}",
        f"State Y continuous plasma embeddings: {y_slots}",
    ]
    if include_raw_text_invariants:
        blocks.append(rec["text_full_raw"])
    blocks.append(rec["question"])
    blocks.append("Reason carefully from tokamak MHD and equilibrium physics, then finish with exactly one final line: ANSWER: X or ANSWER: Y.")
    return "\n\n".join(blocks)


def apply_chat_template_with_slots(
    processor: Any,
    prompt: str,
    system_prompt: str | None = None,
    enable_thinking: bool = False,
) -> torch.Tensor:
    """Apply Quark chat template for one text+slot prompt and return `input_ids` `(1, L)`."""
    msgs: list[dict[str, Any]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    msgs.append({"role": "user", "content": [{"type": "text", "text": prompt}]})
    enc = processor.apply_chat_template(
        [msgs],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=enable_thinking,
    )
    return enc["input_ids"]


def build_stage4_text_only_prompt(rec: dict[str, Any], full_raw_text: bool = False) -> str:
    """Format Stage-4 text-only prompt (7-scalar Arm D ablation OR full-raw text baseline)."""
    body = rec["text_full_raw"] if full_raw_text else rec["text_7scalar"]
    return (
        f"{body}\n\n"
        f"{rec['question']}\n\n"
        "Reason carefully from tokamak MHD and equilibrium physics, then finish with exactly one final line: ANSWER: X or ANSWER: Y."
    )


@torch.no_grad()
def generate_batch_stage4_multimodal_bfthink(
    model: Any,
    processor: Any,
    encoder: FullProfilePlasmaEncoder,
    prompts: list[str],
    pair_batch: FullProfilePairBatch,
    slot_token_id: int,
    think_max_new_tokens: int = 1024,
    final_max_new_tokens: int = 384,
    batch_size: int = 32,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    top_p: float = 0.9,
    seed: int | None = None,
) -> list[GenerationResult]:
    """Generate continuous-plasma `<think>` responses with exact token-ID continuation (zero BPE drift)."""
    was_training = encoder.training
    encoder.eval()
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
    enc_dev = next(encoder.parameters()).device

    try:
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            sub_prompts = prompts[start:end]
            sub_batch = FullProfilePairBatch(
                x_vals=pair_batch.x_vals[start:end].to(enc_dev),
                x_coords=pair_batch.x_coords[start:end].to(enc_dev),
                x_mods=pair_batch.x_mods[start:end].to(enc_dev),
                x_pad=pair_batch.x_pad[start:end].to(enc_dev),
                x_phys=pair_batch.x_phys[start:end].to(enc_dev),
                y_vals=pair_batch.y_vals[start:end].to(enc_dev),
                y_coords=pair_batch.y_coords[start:end].to(enc_dev),
                y_mods=pair_batch.y_mods[start:end].to(enc_dev),
                y_pad=pair_batch.y_pad[start:end].to(enc_dev),
                y_phys=pair_batch.y_phys[start:end].to(enc_dev),
            )
            plasma_embeds, _ = encoder(sub_batch)
            plasma_embeds = plasma_embeds.to(device=embed_dev, dtype=embed_dtype)

            # Build spliced base prompt embeddings once per chunk (reused by Stage 2!)
            base_embeds_list: list[torch.Tensor] = []
            for bi, pr in enumerate(sub_prompts):
                in_ids = apply_chat_template_with_slots(
                    processor, pr, system_prompt=system_prompt, enable_thinking=True
                ).to(device=embed_dev)
                spliced = splice_plasma_embeddings(
                    embed_layer, in_ids, plasma_embeds[bi : bi + 1], slot_token_id=slot_token_id
                )[0]
                base_embeds_list.append(spliced)

            def _gen_from_embed_list(
                e_list: list[torch.Tensor],
                max_tok: int,
                cur_seed: int | None,
            ) -> list[GenerationResult]:
                bs = len(e_list)
                max_len = max(int(t.shape[0]) for t in e_list)
                pad_vec = embed_layer(torch.tensor([pad_id], dtype=torch.long, device=embed_dev))[0]
                padded = pad_vec.view(1, 1, -1).expand(bs, max_len, -1).clone()
                mask = torch.zeros((bs, max_len), dtype=torch.long, device=embed_dev)
                for j, emb in enumerate(e_list):
                    L = int(emb.shape[0])
                    padded[j, max_len - L :, :] = emb
                    mask[j, max_len - L :] = 1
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
                try:
                    out_ids = model.generate(inputs_embeds=padded, attention_mask=mask, **gen_kw)
                finally:
                    clear_model_rope_deltas(model)
                if int(out_ids.shape[1]) > max_tok and int(out_ids.shape[1]) >= max_len:
                    gen_ids = out_ids[:, max_len:].cpu()
                else:
                    gen_ids = out_ids.cpu()
                res_chunk: list[GenerationResult] = []
                for row_ids in gen_ids:
                    trimmed, hit_cap, matched_stop = trim_generated_ids(
                        row_ids.tolist(),
                        stop_token_ids=stop_ids_set,
                        max_new_tokens=max_tok,
                        pad_token_id=pad_id,
                    )
                    txt = processor.tokenizer.decode(trimmed, skip_special_tokens=True)
                    res_chunk.append(
                        GenerationResult(
                            text=txt,
                            new_tokens=len(trimmed),
                            hit_max_tokens=hit_cap,
                            stop_token_id=matched_stop,
                            budget_forced=False,
                            token_ids=tuple(trimmed),
                        )
                    )
                return res_chunk

            st1 = _gen_from_embed_list(base_embeds_list, think_max_new_tokens, seed)
            cont_idxs: list[int] = []
            cont_embeds: list[torch.Tensor] = []
            cont_suffixes: list[str] = []
            for j, r1 in enumerate(st1):
                if not r1.hit_max_tokens:
                    out[start + j] = r1
                else:
                    sfx = "\n</think>\nFinal concise physics verdict:\n" if "</think>" not in r1.text else "\nANSWER:"
                    s1_ids = torch.tensor(list(r1.token_ids), dtype=torch.long, device=embed_dev)
                    sfx_ids = torch.tensor(
                        processor.tokenizer.encode(sfx, add_special_tokens=False),
                        dtype=torch.long,
                        device=embed_dev,
                    )
                    full_e = torch.cat(
                        [base_embeds_list[j], embed_layer(s1_ids), embed_layer(sfx_ids)], dim=0
                    )
                    cont_idxs.append(j)
                    cont_embeds.append(full_e)
                    cont_suffixes.append(sfx)
            if cont_idxs:
                st2 = _gen_from_embed_list(cont_embeds, final_max_new_tokens, (seed + 997) if seed is not None else None)
                for j, sfx, r2 in zip(cont_idxs, cont_suffixes, st2):
                    r1 = st1[j]
                    out[start + j] = GenerationResult(
                        text=r1.text + sfx + r2.text,
                        new_tokens=r1.new_tokens + r2.new_tokens,
                        hit_max_tokens=r2.hit_max_tokens,
                        stop_token_id=r2.stop_token_id,
                        budget_forced=True,
                        token_ids=r1.token_ids + r2.token_ids,
                    )
    finally:
        if was_training:
            encoder.train()
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_stage4_encoder(encoder: FullProfilePlasmaEncoder, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    w_path = out_dir / "stage4_encoder.pt"
    c_path = out_dir / "stage4_encoder_config.json"
    torch.save({k: v.detach().cpu() for k, v in encoder.state_dict().items()}, w_path)
    meta = {
        "config": encoder.config.to_dict(),
        "weights_file": w_path.name,
        "weights_sha256": _sha256_file(w_path),
        "n_params": int(sum(p.numel() for p in encoder.parameters())),
    }
    c_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def load_stage4_encoder(
    ckpt_dir: Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> FullProfilePlasmaEncoder:
    c_path = ckpt_dir / "stage4_encoder_config.json"
    w_path = ckpt_dir / "stage4_encoder.pt"
    meta = json.loads(c_path.read_text(encoding="utf-8"))
    actual = _sha256_file(w_path)
    if meta.get("weights_sha256") and actual != meta["weights_sha256"]:
        raise AssertionError(f"Stage-4 encoder SHA-256 mismatch: {actual} vs {meta['weights_sha256']}")
    enc = FullProfilePlasmaEncoder(FullProfileEncoderConfig.from_dict(meta["config"]))
    enc.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True), strict=True)
    enc = enc.to(device=device, dtype=dtype if dtype is not None else torch.float32)
    enc.eval()
    return enc
