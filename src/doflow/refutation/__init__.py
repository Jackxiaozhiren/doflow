"""Refutation gates and omission-bias sensitivity analysis."""

from __future__ import annotations

from doflow.refutation.gates import RefutationResult, run_refutations
from doflow.refutation.scorecard import Rating, Scorecard, build_scorecard
from doflow.refutation.sensitivity import (
    LinearAdjustmentFit,
    RobustnessValues,
    SensitivityPoint,
    fit_linear_adjustment,
    robustness_values,
    sensitivity_grid,
    sensitivity_point,
)

__all__ = [
    "LinearAdjustmentFit",
    "Rating",
    "RefutationResult",
    "RobustnessValues",
    "Scorecard",
    "SensitivityPoint",
    "build_scorecard",
    "fit_linear_adjustment",
    "robustness_values",
    "run_refutations",
    "sensitivity_grid",
    "sensitivity_point",
]
