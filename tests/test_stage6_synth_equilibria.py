"""Physics and schema verification tests for Phase P2 synthetic multi-geometry equilibria."""
from __future__ import annotations

import numpy as np

from hcpa.stage4_v2_data import compute_true_observables
from hcpa.stage4_v2_runner import collate_v2_pair_batch
from hcpa.stage6_synth_equilibria import (
    _cf_basis_and_derivs,
    _cf_particular_and_derivs,
    generate_synthetic_multigeom_corpus,
)


def test_cerfon_freidberg_basis_satisfies_exact_grad_shafranov_pde() -> None:
    """All 7 homogeneous basis functions satisfy Delta* psi_j == 0 and psi_p satisfies Delta* psi_p == (1-A)x^2 + A."""
    x = np.linspace(0.45, 1.55, 21)
    y = np.linspace(-0.8, 0.8, 21)
    xx, yy = np.meshgrid(x, y)
    _, bx, _, bxx, byy = _cf_basis_and_derivs(xx, yy)
    gs_hom = bxx - bx / xx[..., None] + byy
    assert float(np.max(np.abs(gs_hom))) < 1e-11
    for a_param in (-0.2, 0.0, 0.45):
        _, px, _, pxx, pyy = _cf_particular_and_derivs(xx, yy, a_param)
        res = (pxx - px / xx + pyy) - ((1.0 - a_param) * (xx**2) + a_param)
        assert float(np.max(np.abs(res))) < 1e-12


def test_synthetic_multigeom_corpus_schema_physics_and_zero_mast() -> None:
    """Generated states span wide tokamak aspect ratios, satisfy LCFS Biot-Savart closure, and collate cleanly."""
    states, summary = generate_synthetic_multigeom_corpus(20, seed=20261129)
    assert len(states) == 20
    assert summary["mast_shots_in_training"] == 0
    assert summary["median_lcfs_bc_rel_err"] < 0.08
    for st in states:
        assert st["machine"] == "SYNTH_GS"
        assert "MAST" not in st["state_id"].upper()
        obs = compute_true_observables(st)
        assert obs["r0_m"] > 0.5 and obs["a_m"] > 0.2 and obs["q95"] >= 1.5
        assert st["targets"]["kappa"] >= 1.0
        assert -0.4 <= st["targets"]["delta"] <= 1.0
    pb = collate_v2_pair_batch([{"state_x": states[0], "state_y": states[1]}])
    assert pb.x_anc.shape == (1, 12)
    assert np.isfinite(pb.x_phys.numpy()).all()
    assert np.isfinite(pb.x_anc.numpy()).all()
