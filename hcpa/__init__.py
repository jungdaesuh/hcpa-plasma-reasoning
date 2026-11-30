"""HCPA (Held-Out Law Counterfactual Pair Accuracy) benchmark package.

Measures whether aligning continuous plasma observations into a pretrained physics LLM
unlocks zero-shot counterfactual reasoning on strictly held-out nonlinear plasma laws.
"""
from __future__ import annotations

from hcpa.physics_laws import (
    HELDOUT_LAWS,
    OBSERVABLE_BOUNDS,
    OBSERVABLE_NAMES,
    TRAIN_LAWS,
    CounterfactualPair,
    InvariancePair,
    PlasmaState,
    evaluate_law,
    make_irrelevant_perturbation,
    make_opposing_pair,
    sample_synthetic_state,
)

__all__ = [
    "CounterfactualPair",
    "HELDOUT_LAWS",
    "InvariancePair",
    "OBSERVABLE_BOUNDS",
    "OBSERVABLE_NAMES",
    "PlasmaState",
    "TRAIN_LAWS",
    "evaluate_law",
    "make_irrelevant_perturbation",
    "make_opposing_pair",
    "sample_synthetic_state",
]
