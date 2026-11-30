# HCPA: Physics-Grounded Post-Training for Zero-Shot Cross-Tokamak Plasma Reasoning

Code, physics solvers, post-training pipelines, and verification tests for the **White Circle Halo** competition (`https://whitecircle.com/halo/competition#rules`), studying physics-grounded post-training of a 9B thinking vision-language model (`Qwen/Qwen3.5-9B` family) for zero-shot cross-tokamak plasma equilibrium reasoning.

## Overview

Tokamak equilibrium inference must generalize across machines with very different aspect ratios and coil geometries—specifically training on **DIII-D** discharges plus **self-generated synthetic equilibria**, and generalizing **zero-shot** to the **MAST** spherical tokamak without magnetic probe diagnostics or EFIT equilibrium reconstructions at inference time.

This repository packages the standalone **HCPA** (Hypothesis-Consistent Pairwise Accuracy) framework: continuous Buckingham-Pi equivariant diagnostic encoding, free-boundary Grad-Shafranov synthetic equilibrium generation, decoupled two-pass thinking post-training with clipped multi-epoch Dr. GRPO / RLVR, and an anti-shortcut causal evaluation suite.

## Key Technical Contributions

1. **Buckingham-Pi Scale-Equivariant & Swap-Antisymmetric Continuous Encoder** ([`hcpa/stage4_v2_runner.py`](hcpa/stage4_v2_runner.py), [`hcpa/stage6_maxwell_physics.py`](hcpa/stage6_maxwell_physics.py)):
   - `ChannelTaggedPlasmaEncoder` achieves exact antisymmetric invariance (`max |f(X,Y) + f(Y,X)| = 0.0` measured across 18 runs).
   - Combines 64-dim separatrix Biot-Savart `Maxwell-2D v3` multipoles with 16-channel physical observables, including zero-EFIT `li_virial` and `sol_norm`.
2. **Diverted Free-Boundary Grad-Shafranov Synthetic Equilibrium Generator** ([`hcpa/stage6_synth_equilibria.py`](hcpa/stage6_synth_equilibria.py), [`hcpa/stage6_maxwell_physics.py`](hcpa/stage6_maxwell_physics.py)):
   - Generates self-consistent diverted equilibria across conventional and spherical tokamak aspect ratios (`3,600`-state hybrid corpus).
3. **Decoupled Two-Pass Thinking Post-Training + Clipped Multi-Epoch Dr. GRPO / RLVR** ([`hcpa/stage6_rlvr_grpo.py`](hcpa/stage6_rlvr_grpo.py), [`hcpa/quark_runtime.py`](hcpa/quark_runtime.py)):
   - Asymmetric PPO clipping `[0.20, 0.28]` and exact Stage-1 + Stage-2 on-policy token-ID continuation without length collapse.
   - Preserves `49/50` general retention with LoRA active.
4. **Anti-Shortcut Causal Evaluation Suite** ([`hcpa/stage4_v2_data.py`](hcpa/stage4_v2_data.py), [`hcpa/stage5_lora_null.py`](hcpa/stage5_lora_null.py)):
   - Evaluates reciprocal-pair consistency (`HCPA`), opposing-proxy slices, whole-pair shuffled causal controls (`Δ_shuf`), and exact `.items.jsonl` recount verification.

## Verified Development-Split Results

> **Note:** All figures below are measured strictly on **development splits** (`d3d_val`, `mast_val`, `cross_val`); no held-out blind evaluation splits are included or reported.

### Phase P5 Full 9B VLM Development Evaluation

Evaluated on `d3d_val`, `mast_val`, and `cross_val` with `1536+512` thinking budget and `0` recount mismatches:

- **`P2_B2` (14ch v1 baseline):**
  - `d3d_val`: `U_eq 44/60 (73.3%)`, `U_pde 11/20 (55.0%)`, `ProfileMorph 20/20 (100%)`, `RealExp 22/59 (37.3%)`
  - `mast_val`: `U_eq 43/60 (71.7%)`, `U_pde 5/9 (55.6%)`, `ProfileMorph 7/9 (77.8%)`, `RealExp 12/19 (63.2%)`
  - `cross_val`: `U_eq 49/60 (81.7%)`; general retention `48/50`
- **`P5_B2_16ch` (16ch virial/SOL + Maxwell v3):**
  - Lifted `d3d_val RealExp` from `22/59 -> 33/59 (55.9%, p=0.027)` (`T2_li 2/20 -> 9/20`, `Δ_shuf=+30.5 pp`) and `mast_val U_pde` to `6/9 (66.7%)` (`49/50` retention), while diagnosing an anchor overwrite (`r_mag/a_mag`) regression on MAST size/field decoding.
- **`P5_RLVR_2Pass` (clipped Dr. GRPO on `P2_B2`, `78/80` updates):**
  - `d3d_val`: `U_eq 45/60`, `U_pde 13/20`, `ProfileMorph 20/20`, `RealExp 28/59` (`+6` vs `P2_B2`, `Δ_shuf=+32.2 pp`)
  - `mast_val`: `U_eq 42/60`, `ProfileMorph 7/9`; `cross_val`: `48/60`
  - Median response length `1340` tokens (no collapse); `49/50` LoRA-active retention.

### Phase P6 Encoder Ablation (`9 arms × 2 seeds: 101, 202`)

Evaluated via [`scripts/p6_encoder_ablation.py`](scripts/p6_encoder_ablation.py) (Oracle Role-B evaluation, `max |oy(X,Y) + oy(Y,X)| = 0.0`):

- **Decoupled Physics Anchor (`A3`: `Maxwell v3` + `16ch` virial/SOL + decoupled anchor)** cured the P5 anchor regression:
  - `mast_val`: `U_pde = 7.0/9 (77.8%)`, `ProfileMorph = 7.0/9`, `U_eq = 51.0/60`
  - `cross_val`: `U_eq = 55.0/60` (`U4_beta_te = 10/10`, `U6_lundquist = 10/10`)
  - Restored `mast_val` Spearman correlations for `(r0_m, a_m, bt_T)` from `(-0.212, -0.170, +0.250)` to `(+0.592, +0.559, +0.584)`.
- **Extended Cosine Schedule (`A6`: `800` cosine steps + `2×` geometry weight):**
  - Reached `d3d_val U_pde = 18.0/20 (90%)` and `d3d_val U_eq = 52.5/60`.

## Quickstart

### Installation & Tests

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run unit and physics-solver tests (CPU-only, no external artifacts required)
CUDA_VISIBLE_DEVICES="" pytest -v tests
```

Tests that cross-check optional external dataset artifacts or model snapshots skip cleanly when `HCPA_ARTIFACTS_DIR` / `HCPA_DATA_DIR` are not populated.

### Running the Phase P6 Encoder Ablation

```bash
python scripts/p6_encoder_ablation.py \
  --data-dir /path/to/hcpa_stage4_data \
  --out-json ./artifacts/p6_ablation.json
```

### Environment Variables

| Variable | Purpose | Default |
|---|---|---|
| `HCPA_ARTIFACTS_DIR` | Root directory for generated artifacts/results | `./artifacts` |
| `HCPA_DATA_DIR` | Prepared dataset directory | `./data` |
| `HCPA_MODEL_DIR` | Local base VLM snapshot directory | `./models/qwen3.5-9b` |
| `HCPA_TMP_DIR` | Scratch/cache directory | `/tmp/hcpa` |

## Provenance

- **Public Dataset:** `Sophelio/fusion-equilibrium-challenge` (Hugging Face)
- **Base Model Family:** `Qwen/Qwen3.5-9B` (Hugging Face)
- **Repository Scope:** This repository ships Python source code, physics solvers, post-training/evaluation harnesses, and tests only. No datasets, model weights, checkpoints, or private credentials are bundled.

## License

MIT License — see [`LICENSE`](LICENSE).
