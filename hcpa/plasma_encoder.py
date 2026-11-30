"""Native continuous raw-tensor plasma encoder and `inputs_embeds` bridge for Quark.

Encapsulates all Stage-3 continuous plasma representation logic behind one boundary:
  - Validates physical/normalized `(state_x, state_y)` plasma tensors loudly (zero silent NaNs).
  - Encodes raw continuous plasma states via a shared-weight Siamese Fourier channel encoder +
    cross-channel Transformer + learned K-query Perceiver pooler directly into Quark's native
    `4096`-dim embedding space (zero images, zero renderer, zero ViT).
  - Splices continuous plasma tokens into left-padded text batches via autograd-safe out-of-place
    `index_put` on `inputs_embeds` and handles `generate(inputs_embeds=...)` cleanly.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hcpa.physics_laws import (
    OBSERVABLE_BOUNDS,
    OBSERVABLE_NAMES,
    SHARED_LOG_SPAN,
    VISUAL_LOG_ANCHORS,
)
from hcpa.quark_runtime import (
    BUDGET_FORCE_CLOSE_SUFFIX,
    GenerationResult,
    clear_model_rope_deltas,
    get_stop_token_ids,
    normalize_thinking_decoded_text,
    seeded_rng_context,
    trim_generated_ids,
)
from hcpa.wordings import (
    FORBIDDEN_SUBSTRINGS,
    READOUT_ALL7_CHANNELS,
    VISUAL_CHANNEL_LEGEND,
    disambiguate_v2_prompt,
)

# Purely qualitative tensor-slot legend (zero printed physical digits, machine names, or image wording).
TENSOR_CHANNEL_LEGEND = (
    "Two unlabeled pure-deuterium fusion plasma states (equal Z_eff and Coulomb logarithm) "
    "are provided directly as continuous diagnostic tensor embeddings below: State X and State Y. "
    "Seven continuous physical channels are encoded per state on a shared logarithmic scale: "
    "electron density n_e, electron temperature T_e, toroidal magnetic field B_T, "
    "plasma current I_p, minor radius a, major radius R_0, and edge safety factor q_95."
)

# Priority list of existing non-vision, non-EOS single-token sentinels in Qwen3.5 / Quark's tokenizer.
# The sentinel ID is ONLY used as a positional placeholder before replacement by `plasma_tokens`
# inside `inputs_embeds`; `input_ids` is NEVER passed alongside `inputs_embeds` to Quark.
CANDIDATE_SLOT_TOKENS: tuple[str, ...] = (
    "<|fim_pad|>",
    "<|fim_middle|>",
    "<|repo_name|>",
    "<|file_sep|>",
)


@dataclass(frozen=True)
class PlasmaEncoderConfig:
    """Architecture and normalization hyperparameters for `ContinuousPlasmaEncoder`."""

    n_channels: int = len(OBSERVABLE_NAMES)
    n_states: int = 2
    n_fourier_freqs: int = 4
    d_hidden: int = 512
    n_heads: int = 8
    n_transformer_layers: int = 2
    n_plasma_tokens: int = 16
    d_model: int = 4096
    target_embed_rms: float = 0.025
    dropout: float = 0.0
    max_modalities: int = 32  # Room for Phase 3B raw diagnostic channel/modality IDs.
    slot_layout: str = "grouped"  # "grouped" ([X0..X6, Y0..Y6]) or "interleaved" ([X0,Y0..X6,Y6])
    prompt_slot_style: str = "raw"  # "raw" (contiguous K slots) or "channel_tagged" (`sym: X=<slot> Y=<slot>`)
    use_vocab_anchors: bool = False
    n_vocab_anchors: int = 64
    normalize_anchor_mix: bool = False
    channel_separable_encoder: bool = False
    use_digit_manifold: bool = False
    digit_temp: float = 0.25
    digit_manifold_mode: str = "independent_ce"  # "independent_ce" (legacy) or "joint_gaussian"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlasmaEncoderConfig":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass(frozen=True)
class PlasmaPairBatch:
    """Validated batch of continuous plasma state pairs `(state_x_norm, state_y_norm)` of shape `(B, 7)`.

    Every entry must be finite and normalized on the shared `SHARED_LOG_SPAN = ln(32)` scale.
    Construct via `from_records` or `from_physical` so validation runs loudly at the boundary.
    """

    state_x_norm: torch.Tensor
    state_y_norm: torch.Tensor

    def __post_init__(self) -> None:
        if self.state_x_norm.ndim != 2 or self.state_y_norm.ndim != 2:
            raise ValueError(
                f"Expected 2D tensors (B, C), got {tuple(self.state_x_norm.shape)} and {tuple(self.state_y_norm.shape)}"
            )
        if self.state_x_norm.shape != self.state_y_norm.shape:
            raise ValueError(
                f"State X/Y shape mismatch: {tuple(self.state_x_norm.shape)} vs {tuple(self.state_y_norm.shape)}"
            )
        if self.state_x_norm.shape[1] != len(OBSERVABLE_NAMES):
            raise ValueError(
                f"Expected {len(OBSERVABLE_NAMES)} plasma channels, got {self.state_x_norm.shape[1]}"
            )
        if not torch.isfinite(self.state_x_norm).all() or not torch.isfinite(self.state_y_norm).all():
            raise ValueError("Non-finite (NaN/Inf) value detected in PlasmaPairBatch")

    @property
    def batch_size(self) -> int:
        return int(self.state_x_norm.shape[0])

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "PlasmaPairBatch":
        return PlasmaPairBatch(
            state_x_norm=self.state_x_norm.to(device=device, dtype=dtype or self.state_x_norm.dtype),
            state_y_norm=self.state_y_norm.to(device=device, dtype=dtype or self.state_y_norm.dtype),
        )

    @classmethod
    def from_physical(
        cls,
        state_x_phys: np.ndarray | list[list[float]] | torch.Tensor,
        state_y_phys: np.ndarray | list[list[float]] | torch.Tensor,
        enforce_bounds: bool = True,
    ) -> "PlasmaPairBatch":
        """Convert raw SI/tokamak physical state arrays `(B, 7)` into shared log-span `[0, 1]` tensors."""
        x_np = np.asarray(state_x_phys, dtype=np.float64)
        y_np = np.asarray(state_y_phys, dtype=np.float64)
        if x_np.ndim == 1:
            x_np = x_np[None, :]
            y_np = y_np[None, :]
        if x_np.shape != y_np.shape or x_np.ndim != 2 or x_np.shape[1] != len(OBSERVABLE_NAMES):
            raise ValueError(f"Expected (B, 7) physical arrays, got {x_np.shape} and {y_np.shape}")
        if not np.isfinite(x_np).all() or not np.isfinite(y_np).all():
            raise ValueError("Non-finite physical plasma values rejected at boundary")
        if (x_np <= 0.0).any() or (y_np <= 0.0).any():
            raise ValueError("Non-positive physical plasma values rejected at log-scale boundary")

        x_norm = np.empty_like(x_np, dtype=np.float32)
        y_norm = np.empty_like(y_np, dtype=np.float32)
        for idx, name in enumerate(OBSERVABLE_NAMES):
            lo_a, hi_a = VISUAL_LOG_ANCHORS[name]
            if enforce_bounds:
                lo_b, hi_b = OBSERVABLE_BOUNDS[name]
                if (x_np[:, idx] < lo_b * 0.999).any() or (x_np[:, idx] > hi_b * 1.001).any():
                    raise ValueError(f"State X channel {name} outside physical bounds [{lo_b}, {hi_b}]")
                if (y_np[:, idx] < lo_b * 0.999).any() or (y_np[:, idx] > hi_b * 1.001).any():
                    raise ValueError(f"State Y channel {name} outside physical bounds [{lo_b}, {hi_b}]")
            x_c = np.clip(x_np[:, idx], lo_a, hi_a)
            y_c = np.clip(y_np[:, idx], lo_a, hi_a)
            x_norm[:, idx] = ((np.log(x_c) - math.log(lo_a)) / SHARED_LOG_SPAN).astype(np.float32)
            y_norm[:, idx] = ((np.log(y_c) - math.log(lo_a)) / SHARED_LOG_SPAN).astype(np.float32)
        return cls(
            state_x_norm=torch.from_numpy(x_norm),
            state_y_norm=torch.from_numpy(y_norm),
        )

    @classmethod
    def from_records(cls, records: list[dict[str, Any]]) -> "PlasmaPairBatch":
        """Extract exact `(state_x_norm, state_y_norm)` continuous tensors from HCPA JSONL records."""
        if not records:
            raise ValueError("Cannot build PlasmaPairBatch from empty record list")
        xs: list[list[float]] = []
        ys: list[list[float]] = []
        for idx, rec in enumerate(records):
            if "state_x_norm" in rec and "state_y_norm" in rec:
                xs.append([float(v) for v in rec["state_x_norm"]])
                ys.append([float(v) for v in rec["state_y_norm"]])
            elif "state_x_phys" in rec and "state_y_phys" in rec:
                sub = cls.from_physical([rec["state_x_phys"]], [rec["state_y_phys"]], enforce_bounds=False)
                xs.append(sub.state_x_norm[0].tolist())
                ys.append(sub.state_y_norm[0].tolist())
            else:
                raise KeyError(
                    f"Record {rec.get('member_id', idx)} lacks both state_x_norm/state_y_norm and state_x_phys/state_y_phys"
                )
        return cls(
            state_x_norm=torch.tensor(xs, dtype=torch.float32),
            state_y_norm=torch.tensor(ys, dtype=torch.float32),
        )


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMS normalization along the last dimension in FP32 for numerical stability."""
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f * inv_rms).to(x.dtype)


class ContinuousPlasmaEncoder(nn.Module):
    """Project raw continuous plasma state pairs `(B, 7) x 2` directly into `(B, K, d_model)` Quark embeddings.

    Uses a shared-weight Siamese Fourier channel embedder (no hardcoded `y - x` shortcut) +
    cross-channel Transformer encoder. For fixed 7-channel pairs, emits structured direct tokens
    (14 channel tokens + global tokens, preventing Perceiver attention collapse) alongside an
    `{A_observables}`-only auxiliary log-ratio head `predict_aux_log_ratios` (`ln(v_Y / v_X)`).
    Retains `forward_token_set` Perceiver pooling for Phase-3B variable-length diagnostic sets.
    """

    def __init__(self, config: PlasmaEncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or PlasmaEncoderConfig()
        cfg = self.config

        # Dyadic Fourier frequencies 2^0 .. 2^(F-1) * pi for sub-0.1% continuous resolution over [0, 1].
        freqs = (2.0 ** torch.arange(cfg.n_fourier_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("fourier_freqs", freqs, persistent=True)

        in_scalar_dim = 1 + 2 * cfg.n_fourier_freqs
        self.scalar_proj = nn.Sequential(
            nn.Linear(in_scalar_dim, cfg.d_hidden),
            nn.GELU(),
            nn.Linear(cfg.d_hidden, cfg.d_hidden),
        )
        self.channel_embed = nn.Embedding(cfg.max_modalities, cfg.d_hidden)
        self.state_embed = nn.Embedding(cfg.n_states, cfg.d_hidden)
        # Keep static channel/state ID embeddings modest at init so continuous scalar Fourier features
        # dominate token variance from step 0 (eliminates cold-start constant-token collapse).
        nn.init.normal_(self.channel_embed.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.state_embed.weight, mean=0.0, std=0.1)
        self.input_norm = nn.LayerNorm(cfg.d_hidden)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_hidden,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_hidden * 4,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=cfg.n_transformer_layers,
            enable_nested_tensor=False,
        )

        # Direct structured channel-pair residual blocks (used in Phase 3A fixed 7-channel mode;
        # prevents Perceiver collapse by binding every output slot directly to channel representations).
        n_direct = 2 * cfg.n_channels
        n_extra = max(0, cfg.n_plasma_tokens - n_direct)
        self.n_extra_global_tokens = n_extra
        if n_extra > 0:
            self.global_tokens = nn.Parameter(torch.randn(1, n_extra, cfg.d_hidden) * 0.02)
        else:
            self.register_parameter("global_tokens", None)

        # Auxiliary {A_observables}-only log-ratio head: [h_X(c), h_Y(c)] -> predicted ln(v_Y / v_X).
        self.aux_ratio_head = nn.Sequential(
            nn.LayerNorm(2 * cfg.d_hidden),
            nn.Linear(2 * cfg.d_hidden, cfg.d_hidden),
            nn.GELU(),
            nn.Linear(cfg.d_hidden, 1),
        )

        # Learned Perceiver/Q-Former query bank for Phase-3B variable-length diagnostic token sets.
        self.query_tokens = nn.Parameter(torch.randn(1, cfg.n_plasma_tokens, cfg.d_hidden) * 0.02)
        self.query_norm = nn.LayerNorm(cfg.d_hidden)
        self.kv_norm = nn.LayerNorm(cfg.d_hidden)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=cfg.d_hidden,
            num_heads=cfg.n_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.pool_ffn = nn.Sequential(
            nn.LayerNorm(cfg.d_hidden),
            nn.Linear(cfg.d_hidden, cfg.d_hidden * 2),
            nn.GELU(),
            nn.Linear(cfg.d_hidden * 2, cfg.d_model),
        )
        # Optional in-manifold vocabulary-anchored projection (Stage-3A v3): projects continuous
        # channel representations onto a soft convex mixture of Quark's own frozen numeric/symbol
        # embeddings + a gated continuous residual so frozen attention heads read them from step 0.
        if cfg.use_vocab_anchors:
            self.anchor_head = nn.Sequential(
                nn.LayerNorm(cfg.d_hidden),
                nn.Linear(cfg.d_hidden, cfg.d_hidden),
                nn.GELU(),
                nn.Linear(cfg.d_hidden, cfg.n_vocab_anchors),
            )
            self.register_buffer(
                "vocab_anchors",
                torch.zeros((cfg.n_vocab_anchors, cfg.d_model), dtype=torch.float32),
                persistent=True,
            )
            self.residual_gate = nn.Parameter(torch.full((1,), 0.15, dtype=torch.float32))
        else:
            self.anchor_head = None
            self.register_buffer("vocab_anchors", None, persistent=False)
            self.register_parameter("residual_gate", None)

        # Optional Manifold-Aligned Continuous Digit Projector (Stage-3A single-pass frozen-LM bridge):
        # maps each channel pair [h_X(c), h_Y(c)] into 3 continuous soft-mixture embeddings over
        # Quark's frozen "0".."9" token embeddings (21 continuous tokens total; zero discrete argmax,
        # zero Pass-1 text generation, end-to-end differentiable through `inputs_embeds`).
        if cfg.use_digit_manifold:
            self.digit_head = nn.Sequential(
                nn.LayerNorm(2 * cfg.d_hidden),
                nn.Linear(2 * cfg.d_hidden, cfg.d_hidden),
                nn.GELU(),
                nn.Linear(cfg.d_hidden, 30),  # 3 decimal digits (d0, d1, d2) x 10 classes (legacy mode)
            )
            self.register_buffer(
                "digit_vocab_embeds",
                torch.zeros((10, cfg.d_model), dtype=torch.float32),
                persistent=True,
            )
            # Non-persistent math constants for joint-999-grid soft-decimal marginalization (0.01..9.99).
            grid_vals = torch.arange(1, 1000, dtype=torch.long)
            grid_log_r = torch.log(grid_vals.float() / 100.0)
            grid_marg = torch.zeros((3, 999, 10), dtype=torch.float32)
            idx999 = torch.arange(999, dtype=torch.long)
            grid_marg[0, idx999, grid_vals // 100] = 1.0
            grid_marg[1, idx999, (grid_vals // 10) % 10] = 1.0
            grid_marg[2, idx999, grid_vals % 10] = 1.0
            self.register_buffer("_digit_grid_log_r", grid_log_r, persistent=False)
            self.register_buffer("_digit_grid_marg", grid_marg, persistent=False)
        else:
            self.digit_head = None
            self.register_buffer("digit_vocab_embeds", None, persistent=False)
            self.register_buffer("_digit_grid_log_r", None, persistent=False)
            self.register_buffer("_digit_grid_marg", None, persistent=False)

        self.register_buffer(
            "target_embed_rms",
            torch.tensor(float(cfg.target_embed_rms), dtype=torch.float32),
            persistent=True,
        )
        # Learnable amplitude multiplier initialized at 2.0 (free up to 16x native embed RMS so
        # frozen Quark attention cleanly separates plasma tokens from prompt boilerplate).
        self.output_scale = nn.Parameter(torch.full((1,), 2.0, dtype=torch.float32))

    def set_target_embed_rms_from_model(self, model: Any) -> float:
        """Calibrate output RMS buffer to match the host LM's exact `embed_tokens` RMS scale."""
        embed_w = model.get_input_embeddings().weight.detach().float()
        rms = float(embed_w.pow(2).mean(dim=-1).sqrt().mean().item())
        self.target_embed_rms.fill_(rms)
        return rms

    def init_vocab_anchors_from_model(self, model: Any, tokenizer: Any) -> int:
        """Populate frozen `vocab_anchors` buffer with Quark's exact numeric/symbol input embeddings.

        Uses strictly generic digits, punctuation, comparison words, and basic observable symbols
        (zero physics formulas or held-out `{D,E,F,G}` terms). Returns number of anchors loaded.
        """
        if not self.config.use_vocab_anchors or self.vocab_anchors is None:
            return 0
        seed_strings = [
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            ".", "x", "=", "/", "(", ")", "+", "-", ",", ":", " ", "\n",
            "0.", "1.", "2.", "3.", "4.", "5.", "0.5", "1.0", "1.5", "2.0",
            "X", "Y", "State", "ratio", "higher", "lower", "greater", "smaller",
            "equal", "larger", "less", "more", "approx", "factor",
            "n", "T", "B", "I", "a", "R", "q", "e", "p", "95",
            "density", "temperature", "magnetic", "field", "current", "radius", "safety", "channel",
        ]
        embed_w = model.get_input_embeddings().weight.detach().float()
        vocab_size = int(embed_w.shape[0])
        chosen_ids: list[int] = []
        seen: set[int] = set()
        for s in seed_strings:
            toks = tokenizer.encode(s, add_special_tokens=False)
            if len(toks) == 1 and 0 <= toks[0] < vocab_size and toks[0] not in seen:
                chosen_ids.append(int(toks[0]))
                seen.add(int(toks[0]))
            if len(chosen_ids) >= self.config.n_vocab_anchors:
                break
        # Pad deterministically from low-index standard ASCII/digit tokens if fewer than M single-token hits.
        tid = 15
        while len(chosen_ids) < self.config.n_vocab_anchors and tid < vocab_size:
            if tid not in seen:
                chosen_ids.append(tid)
                seen.add(tid)
            tid += 1
        idx_t = torch.tensor(chosen_ids[: self.config.n_vocab_anchors], device=embed_w.device, dtype=torch.long)
        anchors = embed_w.index_select(0, idx_t).to(device=self.vocab_anchors.device, dtype=torch.float32)
        self.vocab_anchors.copy_(anchors)
        return len(chosen_ids)

    def init_digit_manifold_from_model(self, model: Any, tokenizer: Any) -> int:
        """Populate frozen `digit_vocab_embeds` (10, d_model) from Quark's exact `'0'..'9'` embeddings."""
        if not self.config.use_digit_manifold or self.digit_vocab_embeds is None:
            return 0
        embed_w = model.get_input_embeddings().weight.detach().float()
        digit_ids: list[int] = []
        for d in range(10):
            toks = tokenizer.encode(str(d), add_special_tokens=False)
            if len(toks) != 1:
                raise RuntimeError(f"Expected single token for digit '{d}', got {toks}")
            digit_ids.append(int(toks[0]))
        idx_t = torch.tensor(digit_ids, device=embed_w.device, dtype=torch.long)
        emb = embed_w.index_select(0, idx_t).to(device=self.digit_vocab_embeds.device, dtype=torch.float32)
        self.digit_vocab_embeds.copy_(emb)
        return 10

    @staticmethod
    def log_ratios_to_digit_targets(log_ratios: torch.Tensor) -> torch.Tensor:
        """Convert physical log-ratios `(B, 7)` into `{A}`-only decimal digit classes `(B, 7, 3)` in `0.01..9.99`."""
        ratios = torch.exp(log_ratios.detach().float()).clamp(0.01, 9.99)
        scaled = torch.round(ratios * 100.0).long().clamp(1, 999)
        d0 = scaled // 100
        d1 = (scaled // 10) % 10
        d2 = scaled % 10
        return torch.stack([d0, d1, d2], dim=-1)

    def forward_digit_manifold(
        self,
        batch: PlasmaPairBatch,
        temperature: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `(B, 7) x 2` into `(continuous_embeds[B, 21, d_model], digit_logits[B, 7, 3, 10], aux_lr[B, 7])`.

        Produces 21 continuous soft-mixture embeddings aligned to Quark's frozen numeric manifold.
        In `joint_gaussian` mode, marginalizes a smooth log-space Gaussian kernel over the 999-point
        `0.01..9.99` grid directly from `aux_lr`, eliminating independent-digit carry catastrophes.
        """
        if not self.config.use_digit_manifold or self.digit_head is None or self.digit_vocab_embeds is None:
            raise RuntimeError("ContinuousPlasmaEncoder was initialized with use_digit_manifold=False")
        device = self.query_tokens.device
        x_norm = batch.state_x_norm.to(device=device)
        y_norm = batch.state_y_norm.to(device=device)
        bsz, n_ch = x_norm.shape
        if n_ch != self.config.n_channels:
            raise ValueError(f"Expected {self.config.n_channels} channels, got {n_ch}")

        norm_values = torch.cat([x_norm, y_norm], dim=1)
        ch_range = torch.arange(n_ch, device=device, dtype=torch.long)
        channel_ids = torch.cat([ch_range, ch_range], dim=0).unsqueeze(0).expand(bsz, -1)
        state_ids = torch.cat(
            [
                torch.zeros(n_ch, device=device, dtype=torch.long),
                torch.ones(n_ch, device=device, dtype=torch.long),
            ],
            dim=0,
        ).unsqueeze(0).expand(bsz, -1)

        feats = self._encode_scalars(norm_values)
        h_in = self.scalar_proj(feats) + self.channel_embed(channel_ids) + self.state_embed(state_ids)
        if self.n_extra_global_tokens > 0 and self.global_tokens is not None:
            g_tok = self.global_tokens.expand(bsz, -1, -1).to(dtype=h_in.dtype)
            h_seq = torch.cat([h_in, g_tok], dim=1)
        else:
            h_seq = h_in
        h_seq = self.encoder(self.input_norm(h_seq))
        pair_h = torch.cat([h_seq[:, :n_ch, :], h_seq[:, n_ch : 2 * n_ch, :]], dim=-1)  # (B, 7, 2*d_h)
        aux_lr = self.aux_ratio_head(pair_h).squeeze(-1)  # (B, 7)

        # Reorder channels into canonical READOUT_ALL7_CHANNELS order so inline slots match 1-to-1.
        ch_order = [OBSERVABLE_NAMES.index(obs_key) for obs_key, _ in READOUT_ALL7_CHANNELS]
        tau = float(temperature if temperature is not None else self.config.digit_temp)
        if tau <= 0.0:
            raise ValueError(f"digit_temp must be > 0, got {tau}")

        if self.config.digit_manifold_mode == "joint_gaussian":
            if self._digit_grid_log_r is None or self._digit_grid_marg is None:
                raise RuntimeError("Missing joint-gaussian digit grid buffers")
            log_r = aux_lr[:, ch_order].float().clamp(math.log(0.01), math.log(9.99))
            sigma = max(tau * 0.02, 1e-3)
            grid_lr = self._digit_grid_log_r.to(device=device, dtype=torch.float32)
            grid_marg = self._digit_grid_marg.to(device=device, dtype=torch.float32)
            log_w = -0.5 * ((log_r.unsqueeze(-1) - grid_lr) / sigma).pow(2)
            p_grid = F.softmax(log_w, dim=-1)  # (B, 7, 999)
            probs = torch.einsum("bcg,dgo->bcdo", p_grid, grid_marg)  # (B, 7, 3, 10)
            digit_logits = torch.log(probs.clamp_min(1e-9))
        else:
            pair_ordered = pair_h[:, ch_order, :]
            digit_logits = self.digit_head(pair_ordered).reshape(bsz, n_ch, 3, 10)  # (B, 7, 3, 10)
            probs = F.softmax(digit_logits.float() / tau, dim=-1)  # (B, 7, 3, 10)

        embeds = torch.matmul(
            probs.reshape(bsz, n_ch * 3, 10),
            self.digit_vocab_embeds.to(device=device, dtype=torch.float32),
        )  # (B, 21, d_model)
        return embeds.to(dtype=pair_h.dtype), digit_logits, aux_lr

    def compute_digit_manifold_prewarm_loss(
        self,
        batch: PlasmaPairBatch,
    ) -> tuple[torch.Tensor, float, float]:
        """Compute `{A_observables}`-only prewarm loss (`(total_loss, aux_log_mae, exact_digit_acc)`)."""
        device = self.query_tokens.device
        true_lr = (batch.state_y_norm - batch.state_x_norm).to(device=device, dtype=torch.float32) * float(
            SHARED_LOG_SPAN
        )
        if self.config.use_digit_manifold:
            _, digit_logits, aux_lr = self.forward_digit_manifold(batch)
            ch_order = [OBSERVABLE_NAMES.index(obs_key) for obs_key, _ in READOUT_ALL7_CHANNELS]
            targets = self.log_ratios_to_digit_targets(true_lr[:, ch_order])  # (B, 7, 3)
            digit_acc = float((digit_logits.detach().argmax(dim=-1) == targets).float().mean().item())
            aux_mae = float((aux_lr.detach().float() - true_lr).abs().mean().item())
            if self.config.digit_manifold_mode == "joint_gaussian":
                aux = F.smooth_l1_loss(aux_lr.float(), true_lr, beta=0.02)
                return aux, aux_mae, digit_acc
            ce = F.cross_entropy(digit_logits.float().reshape(-1, 10), targets.reshape(-1))
            aux = F.smooth_l1_loss(aux_lr.float(), true_lr, beta=0.05)
            return aux + 0.5 * ce, aux_mae, digit_acc
        _, aux_lr = self.forward_with_aux(batch)
        aux = F.smooth_l1_loss(aux_lr.float(), true_lr, beta=0.05)
        aux_mae = float((aux_lr.detach().float() - true_lr).abs().mean().item())
        return aux, aux_mae, 0.0

    @torch.no_grad()
    def predict_digit_manifold_ratio_texts(
        self,
        batch: PlasmaPairBatch,
        temperature: float | None = None,
    ) -> list[str]:
        """Decode the ACTUAL argmax decimal digits injected by `forward_digit_manifold` for honest error auditing."""
        was_training = self.training
        self.eval()
        try:
            _, digit_logits, _ = self.forward_digit_manifold(batch, temperature=temperature)
            digits_np = digit_logits.detach().argmax(dim=-1).cpu().numpy()  # (B, 7, 3)
        finally:
            if was_training:
                self.train()
        texts: list[str] = []
        for i in range(digits_np.shape[0]):
            lines = []
            for ch_idx, (_obs_key, sym) in enumerate(READOUT_ALL7_CHANNELS):
                d0, d1, d2 = (int(digits_np[i, ch_idx, 0]), int(digits_np[i, ch_idx, 1]), int(digits_np[i, ch_idx, 2]))
                val = max(d0 + 0.1 * d1 + 0.01 * d2, 0.01)
                lines.append(f"{sym}(Y)/{sym}(X) = {val:.2f}x")
            texts.append("\n".join(lines))
        return texts

    @torch.no_grad()
    def predict_ratio_table_texts(self, batch: PlasmaPairBatch) -> list[str]:
        """Decode raw continuous tensors via `{A}`-only `aux_ratio_head` into 7-channel ratio tables."""
        was_training = self.training
        self.eval()
        try:
            _, aux_lr = self.forward_with_aux(batch)
            aux_np = aux_lr.detach().float().cpu().numpy()
        finally:
            if was_training:
                self.train()
        texts: list[str] = []
        for i in range(aux_np.shape[0]):
            lines = []
            for obs_key, sym in READOUT_ALL7_CHANNELS:
                j = OBSERVABLE_NAMES.index(obs_key)
                val = math.exp(float(aux_np[i, j]))
                lines.append(f"{sym}(Y)/{sym}(X) = {val:.2f}x")
            texts.append("\n".join(lines))
        return texts

    def _encode_scalars(self, norm_values: torch.Tensor) -> torch.Tensor:
        """Map normalized scalars `(B, L)` into `[u, sin(w*u), cos(w*u)]` of shape `(B, L, 1 + 2F)`."""
        u = norm_values.float().unsqueeze(-1)  # (B, L, 1)
        angles = u * self.fourier_freqs.to(device=u.device, dtype=torch.float32)  # (B, L, F)
        feats = torch.cat([u, torch.sin(angles), torch.cos(angles)], dim=-1)
        target_dtype = self.scalar_proj[0].weight.dtype
        return feats.to(dtype=target_dtype)

    def _project_to_lm(self, h_tokens: torch.Tensor) -> torch.Tensor:
        proj = self.pool_ffn(h_tokens)
        scale = self.target_embed_rms.to(device=proj.device, dtype=torch.float32) * self.output_scale.float().clamp(
            0.25, 16.0
        )
        res_embed = _rms_norm(proj).float() * scale
        if self.config.use_vocab_anchors and self.anchor_head is not None and self.vocab_anchors is not None:
            weights = F.softmax(self.anchor_head(h_tokens).float(), dim=-1)  # (B, K, M)
            anchor_mix = torch.matmul(weights, self.vocab_anchors.to(device=proj.device, dtype=torch.float32))
            gate = self.residual_gate.float().clamp(-2.0, 2.0) if self.residual_gate is not None else 0.15
            if self.config.normalize_anchor_mix:
                # RMS-normalize convex mixture so anchor averaging cannot collapse token variance (R-07).
                out_f = _rms_norm(anchor_mix).float() * scale + gate * res_embed
            else:
                # Keep legacy scaling bit-exact for saved Stage-3A v5 checkpoints.
                out_f = anchor_mix * self.output_scale.float().clamp(0.25, 16.0) + gate * res_embed
            return out_f.to(dtype=proj.dtype)
        return res_embed.to(dtype=proj.dtype)

    def forward_token_set(
        self,
        norm_values: torch.Tensor,
        channel_ids: torch.Tensor,
        state_ids: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a variable-length diagnostic token set `(B, L)` into `(B, K, d_model)` embeddings."""
        if not torch.isfinite(norm_values).all():
            raise ValueError("Non-finite norm_values passed to ContinuousPlasmaEncoder.forward_token_set")
        feats = self._encode_scalars(norm_values)
        h = self.scalar_proj(feats) + self.channel_embed(channel_ids) + self.state_embed(state_ids)
        h = self.input_norm(h)
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)

        bsz = h.shape[0]
        q = self.query_norm(self.query_tokens.expand(bsz, -1, -1))
        kv = self.kv_norm(h)
        pooled, _ = self.cross_attn(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        pooled = pooled + q
        return self._project_to_lm(pooled)

    def forward_with_aux(self, batch: PlasmaPairBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode fixed `(B, 7) x 2` pair into `(plasma_tokens[B, K, d_model], aux_log_ratios[B, 7])`.

        When `n_plasma_tokens >= 2 * n_channels` (default K=16, 2*C=14), tokens 0..13 are direct
        residual channel states (State X c=0..6, State Y c=0..6) plus K-14 global summary tokens
        participating in the same cross-channel Transformer — eliminating Perceiver collapse.
        """
        device = self.query_tokens.device
        x_norm = batch.state_x_norm.to(device=device)
        y_norm = batch.state_y_norm.to(device=device)
        bsz, n_ch = x_norm.shape
        if n_ch != self.config.n_channels:
            raise ValueError(f"Expected {self.config.n_channels} channels, got {n_ch}")

        norm_values = torch.cat([x_norm, y_norm], dim=1)  # (B, 14)
        ch_range = torch.arange(n_ch, device=device, dtype=torch.long)
        channel_ids = torch.cat([ch_range, ch_range], dim=0).unsqueeze(0).expand(bsz, -1)
        state_ids = torch.cat(
            [
                torch.zeros(n_ch, device=device, dtype=torch.long),
                torch.ones(n_ch, device=device, dtype=torch.long),
            ],
            dim=0,
        ).unsqueeze(0).expand(bsz, -1)

        feats = self._encode_scalars(norm_values)
        h_in = self.scalar_proj(feats) + self.channel_embed(channel_ids) + self.state_embed(state_ids)
        if self.n_extra_global_tokens > 0 and self.global_tokens is not None:
            g_tok = self.global_tokens.expand(bsz, -1, -1).to(dtype=h_in.dtype)
            h_seq = torch.cat([h_in, g_tok], dim=1)  # (B, 14 + n_extra, d_hidden)
        else:
            h_seq = h_in
        attn_mask: torch.Tensor | None = None
        if self.config.channel_separable_encoder:
            # Block cross-channel attention for pair tokens (X_c, Y_c) so irrelevant perturbations
            # produce mathematically zero crosstalk across channels (R-07); global tokens see all.
            seq_len = int(h_seq.shape[1])
            attn_mask = torch.ones((seq_len, seq_len), device=device, dtype=torch.bool)
            for c in range(n_ch):
                attn_mask[c, c] = False
                attn_mask[c, n_ch + c] = False
                attn_mask[n_ch + c, c] = False
                attn_mask[n_ch + c, n_ch + c] = False
            if seq_len > 2 * n_ch:
                attn_mask[2 * n_ch :, :] = False
        h_seq = self.encoder(self.input_norm(h_seq), mask=attn_mask)

        # Per-channel auxiliary {A_observables} log-ratio prediction from [h_X(c), h_Y(c)].
        h_x = h_seq[:, :n_ch, :]
        h_y = h_seq[:, n_ch : 2 * n_ch, :]
        aux_log_ratios = self.aux_ratio_head(torch.cat([h_x, h_y], dim=-1)).squeeze(-1)  # (B, 7)

        if self.config.n_plasma_tokens >= 2 * n_ch:
            # Direct structured tokens: preserves strong per-channel input variance directly.
            # Interleaved layout places paired (X_c, Y_c) at distance 1 inside GatedDeltaNet's conv kernel.
            if self.config.slot_layout == "interleaved":
                interleaved = torch.stack([h_x, h_y], dim=2).reshape(bsz, 2 * n_ch, -1)
                if self.config.n_plasma_tokens > 2 * n_ch:
                    extra_h = h_seq[:, 2 * n_ch : self.config.n_plasma_tokens, :]
                    out_h = torch.cat([interleaved, extra_h], dim=1)
                else:
                    out_h = interleaved
            else:
                out_h = h_seq[:, : self.config.n_plasma_tokens, :]
            return self._project_to_lm(out_h), aux_log_ratios

        # Fallback when K < 2*C (e.g., tiny unit test configs): use Perceiver pooler over encoded h_seq.
        q = self.query_norm(self.query_tokens.expand(bsz, -1, -1))
        kv = self.kv_norm(h_seq)
        pooled, _ = self.cross_attn(q, kv, kv, need_weights=False)
        return self._project_to_lm(pooled + q), aux_log_ratios

    def forward(self, batch: PlasmaPairBatch) -> torch.Tensor:
        """Encode a validated `PlasmaPairBatch` into `(B, K, d_model)` Quark token embeddings."""
        tokens, _aux = self.forward_with_aux(batch)
        return tokens


def resolve_slot_token(tokenizer: Any, model: Any | None = None) -> tuple[str, int]:
    """Select one deterministic non-vision, non-EOS single-token sentinel for plasma embedding slots."""
    stop_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    if tokenizer.pad_token_id is not None:
        stop_ids.add(int(tokenizer.pad_token_id))
    image_tok_id = None
    if model is not None:
        cfg = model.get_base_model().config if hasattr(model, "get_base_model") else model.config
        image_tok_id = getattr(cfg, "image_token_id", None)
        stop_ids.update(get_stop_token_ids(model, type("_P", (), {"tokenizer": tokenizer})()))

    for cand in CANDIDATE_SLOT_TOKENS:
        tid = tokenizer.convert_tokens_to_ids(cand)
        if not isinstance(tid, int) or tid < 0:
            continue
        if tid in stop_ids or (image_tok_id is not None and tid == int(image_tok_id)):
            continue
        roundtrip = tokenizer.encode(cand, add_special_tokens=False)
        if roundtrip == [tid]:
            return cand, int(tid)
    raise RuntimeError(
        f"Could not find a valid single-token plasma slot sentinel among {CANDIDATE_SLOT_TOKENS}"
    )


def format_slot_prefix(
    slot_token: str,
    n_plasma_tokens: int,
    slot_style: str = "raw",
) -> str:
    """Build exact K-token continuous plasma slot block (`raw` contiguous or `channel_tagged`).

    In `channel_tagged` mode (requires `slot_layout="interleaved"` and `n_plasma_tokens >= 14`),
    each channel's `[X_c, Y_c]` continuous embeddings sit immediately after its exact symbol key
    (`n_e: X=<slot> Y=<slot>`, ..., `q_95: X=<slot> Y=<slot>`) so pretrained Key-Value induction
    heads resolve all 7 channels symmetrically in parallel (zero printed measurements or digits).
    """
    if n_plasma_tokens < 1:
        raise ValueError(f"n_plasma_tokens must be >= 1, got {n_plasma_tokens}")
    if slot_style == "raw":
        return slot_token * n_plasma_tokens
    if slot_style != "channel_tagged":
        raise ValueError(f"Unknown prompt_slot_style={slot_style!r}; expected 'raw' or 'channel_tagged'")
    n_pair_slots = 2 * len(READOUT_ALL7_CHANNELS)
    if n_plasma_tokens < n_pair_slots:
        raise ValueError(
            f"channel_tagged slot style requires n_plasma_tokens >= {n_pair_slots}, got {n_plasma_tokens}"
        )
    lines = ["Encoded continuous plasma channels (State X, State Y):"]
    for _obs_key, sym in READOUT_ALL7_CHANNELS:
        lines.append(f"{sym}: X={slot_token} Y={slot_token}")
    n_extra = n_plasma_tokens - n_pair_slots
    if n_extra > 0:
        lines.append(f"global: {slot_token * n_extra}")
    return "\n".join(lines)


def assert_tensor_prompt_leak_free(prompt: str) -> None:
    """Verify raw-tensor prompt contains zero machine names, shot IDs, or embedded numeric measurements."""
    lower = prompt.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in lower:
            raise AssertionError(f"Forbidden leakage token {bad!r} found in tensor prompt")
    body = prompt.replace(TENSOR_CHANNEL_LEGEND, "")
    # Allow static channel symbol names (`R_0`, `q_95`) while rejecting ANY embedded numeric measurement.
    body = re.sub(r"\bR_0\b|\bq_95\b", "", body)
    if re.search(r"\d", body):
        raise AssertionError(f"Numeric digit leaked into raw-tensor prompt body: {body!r}")


def adapt_prompt_for_raw_tensor(
    prompt: str,
    slot_token: str,
    n_plasma_tokens: int,
    verify_leak_free: bool = True,
    slot_style: str = "raw",
) -> str:
    """Replace visual bar-chart wording with pure continuous tensor-slot wording (zero printed digits).

    Places continuous plasma token slots at the END of the user prompt (adjacent to the assistant
    generation boundary) so hybrid linear-attention (`GatedDeltaNet`) layers do not decay the
    continuous embeddings across 150 tokens of prompt boilerplate before generation starts.
    """
    cleaned = prompt.replace(VISUAL_CHANNEL_LEGEND, TENSOR_CHANNEL_LEGEND)
    cleaned = cleaned.replace(
        "Read all seven continuous plasma bands from left to right on the shared logarithmic "
        "vertical scale and report each approximate dimensionless ratio State Y / State X",
        "Read all seven continuous plasma channels from the encoded plasma tensor below "
        "and report each approximate dimensionless ratio State Y / State X",
    )
    cleaned = cleaned.replace("upper plasma (X) and lower plasma (Y)", "State X and State Y")
    cleaned = cleaned.replace("top state (X) and bottom state (Y)", "State X and State Y")
    cleaned = cleaned.replace("continuous channel display above", "continuous plasma tensor below")
    cleaned = cleaned.replace("shown vertically (X on top, Y on bottom)", "encoded below (State X and State Y)")
    cleaned = cleaned.replace("visual channels", "continuous physical channels")
    cleaned = cleaned.replace("upper (X) versus lower (Y)", "State X versus State Y")
    cleaned = cleaned.replace("upper (X) and lower (Y) panels", "encoded State X and State Y tensors")
    if verify_leak_free:
        assert_tensor_prompt_leak_free(cleaned)
    return f"{cleaned}\n{format_slot_prefix(slot_token, n_plasma_tokens, slot_style=slot_style)}"


def render_tensor_readout_all7_prompt(
    slot_token: str,
    n_plasma_tokens: int,
    slot_style: str = "raw",
    channel_order: tuple[str, ...] | list[str] | None = None,
) -> str:
    """Canonical Stage-3 Pass-1 raw-tensor 7-channel dimensionless ratio readout prompt."""
    base = (
        f"{TENSOR_CHANNEL_LEGEND}\n\n"
        "Read all seven continuous plasma channels from the encoded plasma tensor below "
        "and report each approximate dimensionless ratio State Y / State X "
        "(electron density, electron temperature, toroidal magnetic field, plasma current, "
        "minor radius, major radius, and edge safety factor), one per line using the channel "
        "symbols from the legend in the format symbol(Y)/symbol(X) = <ratio>x."
    )
    if channel_order is not None or slot_style == "channel_tagged":
        order_syms = (
            list(channel_order)
            if channel_order is not None
            else [sym for _, sym in READOUT_ALL7_CHANNELS]
        )
        base = f"{base}\nReport the seven ratios in this exact order: {', '.join(order_syms)}."
    assert_tensor_prompt_leak_free(base)
    return f"{base}\n{format_slot_prefix(slot_token, n_plasma_tokens, slot_style=slot_style)}"


def build_manifold_singlepass_prompt(
    question_prompt: str,
    slot_token: str,
    *,
    prompt_version: str = "v1",
) -> str:
    """Build single-pass continuous-embedding prompt with 21 inline manifold slots (zero digits in prompt).

    Each channel displays `symbol(Y)/symbol(X) = <slot>.<slot><slot>x` whose 21 `<slot>` positions
    are replaced in-place by continuous `inputs_embeds` vectors from `forward_digit_manifold` — zero
    Pass-1 text generation, zero printed measurements, and 100%-frozen Quark reasoning in one pass.
    """
    stem = question_prompt.replace(VISUAL_CHANNEL_LEGEND, "").strip()
    stem = stem.replace(
        "Inspect the two continuous plasma snapshots shown vertically (State X on top, State Y on bottom)",
        "Compare the two fusion plasma states encoded above (State X and State Y)",
    )
    stem = stem.replace(
        "Inspect the two continuous plasma snapshots shown vertically (X on top, Y on bottom)",
        "Compare the two fusion plasma states encoded above (State X and State Y)",
    )
    stem = stem.replace("upper plasma (X) and lower plasma (Y)", "State X and State Y")
    stem = stem.replace("top state (X) and bottom state (Y)", "State X and State Y")
    stem = stem.replace("continuous channel display above", "continuous plasma ratios above")
    stem = stem.replace("shown vertically (X on top, Y on bottom)", "encoded above (State X and State Y)")
    stem = stem.replace("visual channels", "continuous physical channels")
    stem = stem.replace("upper (X) versus lower (Y)", "State X versus State Y")
    stem = stem.replace("upper (X) and lower (Y) panels", "encoded State X and State Y tensors above")
    stem = stem.replace("two continuous plasma snapshots", "two plasma states")
    if prompt_version == "v2":
        stem = disambiguate_v2_prompt(stem)
    assert_tensor_prompt_leak_free(stem)
    if prompt_version == "v2":
        slot_lines = [
            f"{sym}(Y)/{sym}(X) = {slot_token}.{slot_token}{slot_token}" for _, sym in READOUT_ALL7_CHANNELS
        ]
    else:
        slot_lines = [
            f"{sym}(Y)/{sym}(X) = {slot_token}.{slot_token}{slot_token}x" for _, sym in READOUT_ALL7_CHANNELS
        ]
    return (
        "Two unlabeled pure-deuterium fusion plasma states (State X and State Y; equal Z_eff and "
        "Coulomb logarithm) were encoded directly as continuous dimensionless magnitude ratio "
        "embeddings (State Y divided by State X):\n\n"
        + "\n".join(slot_lines)
        + "\n\nUsing standard textbook plasma physics scaling laws on these continuous ratios, "
        + "answer the question below:\n"
        + stem
    )


def splice_plasma_embeddings(
    embed_layer: nn.Module,
    input_ids: torch.Tensor,
    plasma_tokens: torch.Tensor,
    slot_token_id: int,
) -> torch.Tensor:
    """Replace exactly K sentinel slots per sequence in `embed_layer(input_ids)` with `plasma_tokens`.

    Vectorized, left-padding safe, and strictly out-of-place (`index_put`) so gradients flow cleanly
    into `plasma_tokens` even when `embed_layer` is frozen.
    """
    bsz, seq_len = input_ids.shape
    p_bsz, k_tok, d_model = plasma_tokens.shape
    if p_bsz != bsz:
        raise AssertionError(f"Batch size mismatch: input_ids={bsz}, plasma_tokens={p_bsz}")

    slot_mask = input_ids == int(slot_token_id)
    counts_per_row = slot_mask.sum(dim=1)
    if not bool((counts_per_row == k_tok).all().item()):
        raise AssertionError(
            f"Expected exactly {k_tok} plasma slot tokens (id={slot_token_id}) per row, "
            f"got counts={counts_per_row.tolist()}"
        )

    base_embeds = embed_layer(input_ids)  # (B, T, D)
    if base_embeds.shape[-1] != d_model:
        raise AssertionError(
            f"Embedding dim mismatch: LM={base_embeds.shape[-1]} vs plasma_tokens={d_model}"
        )

    flat_base = base_embeds.reshape(-1, d_model)
    flat_idx = torch.nonzero(slot_mask.reshape(-1), as_tuple=False).squeeze(-1)
    flat_plasma = plasma_tokens.reshape(-1, d_model).to(device=flat_base.device, dtype=flat_base.dtype)
    spliced = flat_base.index_put((flat_idx,), flat_plasma).reshape(bsz, seq_len, d_model)
    return spliced


def generate_batch_with_plasma(
    model: Any,
    processor: Any,
    encoder: ContinuousPlasmaEncoder,
    prompts: list[str],
    plasma_batch: PlasmaPairBatch,
    slot_token_id: int,
    enable_thinking: bool = False,
    max_new_tokens: int = 192,
    batch_size: int = 16,
    system_prompt: str | None = None,
    use_digit_manifold: bool = False,
    temperature: float = 0.0,
    top_p: float = 0.9,
    seed: int | None = None,
) -> list[GenerationResult]:
    """Generation injecting continuous `plasma_batch` tokens via `inputs_embeds` (greedy or seeded sampling)."""
    if len(prompts) != plasma_batch.batch_size:
        raise ValueError(f"prompts ({len(prompts)}) != plasma_batch ({plasma_batch.batch_size})")

    processor.tokenizer.padding_side = "left"
    stop_ids_list = get_stop_token_ids(model, processor)
    stop_ids_set = set(stop_ids_list)
    pad_id = processor.tokenizer.pad_token_id
    embed_layer = model.get_input_embeddings()
    device = embed_layer.weight.device

    was_training = encoder.training
    encoder.eval()
    results: list[GenerationResult] = []
    n = len(prompts)
    try:
        with seeded_rng_context(seed, enabled=temperature > 0.0):
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                convs = []
                for idx in range(start, end):
                    msgs: list[dict[str, Any]] = []
                    if system_prompt:
                        msgs.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
                    msgs.append({"role": "user", "content": [{"type": "text", "text": prompts[idx]}]})
                    convs.append(msgs)

                enc = processor.apply_chat_template(
                    convs,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    padding=True,
                    enable_thinking=enable_thinking,
                )
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)
                sub_batch = PlasmaPairBatch(
                    state_x_norm=plasma_batch.state_x_norm[start:end],
                    state_y_norm=plasma_batch.state_y_norm[start:end],
                )

                gen_kwargs: dict[str, Any] = {
                    "do_sample": bool(temperature > 0.0),
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": pad_id,
                }
                if temperature > 0.0:
                    gen_kwargs["temperature"] = float(temperature)
                    gen_kwargs["top_p"] = float(top_p)
                if stop_ids_list:
                    gen_kwargs["eos_token_id"] = stop_ids_list

                clear_model_rope_deltas(model)
                try:
                    with torch.no_grad():
                        if use_digit_manifold:
                            plasma_tokens, _, _ = encoder.forward_digit_manifold(sub_batch)
                        else:
                            plasma_tokens = encoder(sub_batch)
                        inputs_embeds = splice_plasma_embeddings(embed_layer, input_ids, plasma_tokens, slot_token_id)
                        out_ids = model.generate(
                            inputs_embeds=inputs_embeds,
                            attention_mask=attention_mask,
                            **gen_kwargs,
                        )
                finally:
                    clear_model_rope_deltas(model)

                # `generate(inputs_embeds=...)` returns generated tokens only in transformers 5.x;
                # guard explicitly in case a backend ever echoes prompt-length dummy prefix tokens.
                in_len = int(input_ids.shape[1])
                if int(out_ids.shape[1]) > max_new_tokens and int(out_ids.shape[1]) >= in_len:
                    gen_ids = out_ids[:, in_len:].cpu()
                else:
                    gen_ids = out_ids.cpu()

                del input_ids, attention_mask, plasma_tokens, inputs_embeds, out_ids

                for row_ids in gen_ids:
                    trimmed, hit_cap, matched_stop = trim_generated_ids(
                        row_ids.tolist(),
                        stop_token_ids=stop_ids_set,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=pad_id,
                    )
                    text = processor.tokenizer.decode(trimmed, skip_special_tokens=True)
                    text = normalize_thinking_decoded_text(text, enable_thinking=enable_thinking)
                    results.append(
                        GenerationResult(
                            text=text,
                            new_tokens=len(trimmed),
                            hit_max_tokens=hit_cap,
                            stop_token_id=matched_stop,
                            token_ids=tuple(trimmed),
                        )
                    )
    finally:
        if was_training:
            encoder.train()
    if len(results) != n:
        raise AssertionError(f"generate_batch_with_plasma returned {len(results)} items for {n} prompts")
    return results


def generate_batch_with_plasma_budget_forced_think(
    model: Any,
    processor: Any,
    encoder: ContinuousPlasmaEncoder,
    prompts: list[str],
    plasma_batch: PlasmaPairBatch,
    slot_token_id: int,
    think_max_new_tokens: int = 1536,
    final_max_new_tokens: int = 512,
    batch_size: int = 24,
    system_prompt: str | None = None,
    use_digit_manifold: bool = False,
    temperature: float = 0.0,
    top_p: float = 0.9,
    seed: int | None = None,
) -> list[GenerationResult]:
    """Single-pass continuous-embedding `<think>` with exact token-ID budget-forced `</think>` continuation (R-15).

    Preserves 100%-frozen Quark and continuous `inputs_embeds` (zero Pass-1 text serialization) across
    Stage-1 thinking and Stage-2 final-answer continuation.
    """
    think_bs = max(1, min(batch_size, 16 if think_max_new_tokens >= 1024 else 24))
    final_bs = max(1, min(batch_size, 8 if think_max_new_tokens >= 1024 else 16))
    stage1 = generate_batch_with_plasma(
        model,
        processor,
        encoder,
        prompts=prompts,
        plasma_batch=plasma_batch,
        slot_token_id=slot_token_id,
        enable_thinking=True,
        max_new_tokens=think_max_new_tokens,
        batch_size=think_bs,
        system_prompt=system_prompt,
        use_digit_manifold=use_digit_manifold,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    needs_cont_idxs = [i for i, r in enumerate(stage1) if r.hit_max_tokens]
    if not needs_cont_idxs:
        return stage1

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    processor.tokenizer.padding_side = "left"
    stop_ids_list = get_stop_token_ids(model, processor)
    stop_ids_set = set(stop_ids_list)
    pad_id = processor.tokenizer.pad_token_id
    embed_layer = model.get_input_embeddings()
    device = embed_layer.weight.device
    out = list(stage1)
    was_training = encoder.training
    encoder.eval()
    try:
        with seeded_rng_context(None if seed is None else int(seed) + 4099, enabled=temperature > 0.0):
            for start in range(0, len(needs_cont_idxs), final_bs):
                chunk_idxs = needs_cont_idxs[start : start + final_bs]
                chunk_suffixes: list[str] = []
                seq_embeds_list: list[torch.Tensor] = []
                with torch.no_grad():
                    for idx in chunk_idxs:
                        msgs: list[dict[str, Any]] = []
                        if system_prompt:
                            msgs.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
                        msgs.append({"role": "user", "content": [{"type": "text", "text": prompts[idx]}]})
                        base_enc = processor.apply_chat_template(
                            [msgs],
                            add_generation_prompt=True,
                            tokenize=True,
                            return_dict=True,
                            return_tensors="pt",
                            padding=False,
                            enable_thinking=True,
                        )
                        base_ids = base_enc["input_ids"].to(device)
                        sub_b = PlasmaPairBatch(
                            state_x_norm=plasma_batch.state_x_norm[idx : idx + 1],
                            state_y_norm=plasma_batch.state_y_norm[idx : idx + 1],
                        )
                        if use_digit_manifold:
                            p_toks, _, _ = encoder.forward_digit_manifold(sub_b)
                        else:
                            p_toks = encoder(sub_b)
                        base_emb = splice_plasma_embeddings(embed_layer, base_ids, p_toks, slot_token_id)[0]
                        suffix = BUDGET_FORCE_CLOSE_SUFFIX if ("</think>" not in stage1[idx].text.lower()) else ""
                        chunk_suffixes.append(suffix)
                        if stage1[idx].token_ids is not None:
                            cont_ids = list(stage1[idx].token_ids or ())
                        else:
                            tb = stage1[idx].text
                            if tb.lower().startswith("<think>\n"):
                                tb = tb[len("<think>\n") :]
                            elif tb.lower().startswith("<think>"):
                                tb = tb[len("<think>") :]
                            cont_ids = processor.tokenizer.encode(tb, add_special_tokens=False)
                        if suffix:
                            cont_ids = cont_ids + processor.tokenizer.encode(suffix, add_special_tokens=False)
                        if cont_ids:
                            cont_t = torch.tensor(cont_ids, dtype=torch.long, device=device)
                            seq_emb = torch.cat([base_emb, embed_layer(cont_t)], dim=0)
                        else:
                            seq_emb = base_emb
                        seq_embeds_list.append(seq_emb)

                    max_len = max(int(e.shape[0]) for e in seq_embeds_list)
                    d_model = int(seq_embeds_list[0].shape[1])
                    dtype = seq_embeds_list[0].dtype
                    pad_vec = embed_layer(
                        torch.tensor([int(pad_id) if pad_id is not None else 0], dtype=torch.long, device=device)
                    )[0]
                    padded_embeds = pad_vec.view(1, 1, d_model).expand(len(chunk_idxs), max_len, d_model).clone()
                    padded_mask = torch.zeros((len(chunk_idxs), max_len), dtype=torch.long, device=device)
                    for row_i, emb in enumerate(seq_embeds_list):
                        L = int(emb.shape[0])
                        padded_embeds[row_i, max_len - L :, :] = emb
                        padded_mask[row_i, max_len - L :] = 1

                    gen_kwargs: dict[str, Any] = {
                        "do_sample": bool(temperature > 0.0),
                        "max_new_tokens": final_max_new_tokens,
                        "pad_token_id": pad_id,
                    }
                    if temperature > 0.0:
                        gen_kwargs["temperature"] = float(temperature)
                        gen_kwargs["top_p"] = float(top_p)
                    if stop_ids_list:
                        gen_kwargs["eos_token_id"] = stop_ids_list

                    clear_model_rope_deltas(model)
                    try:
                        out_ids = model.generate(
                            inputs_embeds=padded_embeds,
                            attention_mask=padded_mask,
                            **gen_kwargs,
                        )
                    finally:
                        clear_model_rope_deltas(model)

                if int(out_ids.shape[1]) > final_max_new_tokens and int(out_ids.shape[1]) >= max_len:
                    gen_ids = out_ids[:, max_len:].cpu()
                else:
                    gen_ids = out_ids.cpu()
                del padded_embeds, padded_mask, out_ids
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                for idx, suffix, row_ids in zip(chunk_idxs, chunk_suffixes, gen_ids):
                    trimmed, hit_cap, matched_stop = trim_generated_ids(
                        row_ids.tolist(),
                        stop_token_ids=stop_ids_set,
                        max_new_tokens=final_max_new_tokens,
                        pad_token_id=pad_id,
                    )
                    final_txt = processor.tokenizer.decode(trimmed, skip_special_tokens=True)
                    out[idx] = GenerationResult(
                        text=stage1[idx].text + suffix + final_txt,
                        new_tokens=stage1[idx].new_tokens + len(trimmed),
                        hit_max_tokens=hit_cap,
                        stop_token_id=matched_stop,
                        budget_forced=True,
                        token_ids=tuple(trimmed),
                    )
    finally:
        if was_training:
            encoder.train()
    return out


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_plasma_encoder(encoder: ContinuousPlasmaEncoder, out_dir: Path) -> dict[str, Any]:
    """Save `plasma_encoder.pt` + config JSON + SHA-256 checksum for exact reload verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "plasma_encoder.pt"
    cfg_path = out_dir / "plasma_encoder_config.json"
    state_dict = {k: v.detach().cpu() for k, v in encoder.state_dict().items()}
    torch.save(state_dict, weights_path)
    digest = _sha256_bytes(weights_path)
    meta = {
        "config": encoder.config.to_dict(),
        "weights_file": weights_path.name,
        "weights_sha256": digest,
        "target_embed_rms": float(encoder.target_embed_rms.item()),
        "output_scale": float(encoder.output_scale.detach().item()),
        "n_params": int(sum(p.numel() for p in encoder.parameters())),
    }
    cfg_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def load_plasma_encoder(
    ckpt_dir: Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> ContinuousPlasmaEncoder:
    """Verify SHA-256 checksum and load a saved `ContinuousPlasmaEncoder` bit-exactly."""
    cfg_path = ckpt_dir / "plasma_encoder_config.json"
    weights_path = ckpt_dir / "plasma_encoder.pt"
    if not cfg_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Missing plasma encoder checkpoint files in {ckpt_dir}")
    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    actual = _sha256_bytes(weights_path)
    want = meta.get("weights_sha256")
    if want and actual != want:
        raise AssertionError(f"Plasma encoder SHA-256 mismatch: got {actual}, want {want}")
    cfg = PlasmaEncoderConfig.from_dict(meta["config"])
    enc = ContinuousPlasmaEncoder(cfg)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    enc.load_state_dict(state, strict=True)
    enc = enc.to(device=device, dtype=dtype if dtype is not None else torch.float32)
    enc.eval()
    return enc
