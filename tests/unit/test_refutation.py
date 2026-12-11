"""Refutation gates, sensitivity grid and deterministic scorecard behaviour."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from doflow.dgp.synthetic import linear_confounded
from doflow.inference.estimators import EffectEstimate, estimate_effect
from doflow.refutation.gates import RefutationResult, run_refutations
from doflow.refutation.scorecard import build_scorecard
from doflow.refutation.sensitivity import (
    LinearAdjustmentFit,
    fit_linear_adjustment,
    robustness_values,
    sensitivity_grid,
    sensitivity_point,
)


def _estimator(covariates: tuple[str, ...]) -> Callable[[pd.DataFrame], EffectEstimate]:
    def fit(frame: pd.DataFrame) -> EffectEstimate:
        return estimate_effect(
            frame,
            treatment="t",
            outcome="y",
            covariates=covariates,
            method="linear_dml",
            nuisance="linear",
            random_state=7,
        )

    return fit


def test_all_three_refutation_gates_pass_on_clean_dgp() -> None:
    data = linear_confounded(n=1200, seed=61)
    frame = data.frame.rename(columns={"treatment": "t", "outcome": "y", "c1": "x1", "c2": "x2"})
    estimate = _estimator(("x1", "x2"))(frame)
    results = run_refutations(
        frame,
        _estimator(("x1", "x2")),
        treatment="t",
        reference=estimate.ate,
        random_state=3,
    )

    assert [result.name for result in results] == [
        "placebo_treatment",
        "random_common_cause",
        "data_subset",
    ]
    assert all(isinstance(result, RefutationResult) for result in results)
    assert all(result.passed for result in results)


def test_sensitivity_grid_is_a_real_two_dimensional_contour() -> None:
    data = linear_confounded(n=1200, seed=67)
    fit = fit_linear_adjustment(
        data.frame, treatment="treatment", outcome="outcome", covariates=("c1", "c2")
    )
    # Above RV_q (~0.83) the contour stays inside [0, 1]; below it the extreme
    # confounder bound saturates at R2_yz = 1 by definition.
    values = (0.90, 0.93, 0.96, 0.99)
    grid = sensitivity_grid(fit, r2_dz_values=values, alpha=0.05)

    assert len(grid) == 4
    assert [point.r2_dz for point in grid] == list(values)
    assert all(0.0 <= point.r2_yz <= 1.0 for point in grid)
    assert grid[0].r2_yz > grid[-1].r2_yz
    # All points solve the same analytic critical-t contour; only ULP-level
    # rounding differs across architectures, so strict equality is inappropriate.
    for point in grid[1:]:
        assert point.adjusted_t == pytest.approx(grid[0].adjusted_t, rel=1e-6, abs=1e-9)


def test_scorecard_downgrades_when_latent_confounder_is_masked() -> None:
    rng = np.random.default_rng(5)
    n = 1200
    latent = rng.normal(size=n)
    treatment = latent + rng.normal(size=n)
    outcome = 2.0 * treatment - 3.6 * latent + rng.normal(scale=2.0, size=n)
    frame = pd.DataFrame({"u": latent, "t": treatment, "y": outcome})

    observed_fit = fit_linear_adjustment(frame, treatment="t", outcome="y", covariates=("u",))
    hidden_fit = fit_linear_adjustment(frame, treatment="t", outcome="y")
    observed_rv = robustness_values(observed_fit, q=1.0, alpha=1.0)
    hidden_rv = robustness_values(hidden_fit, q=1.0, alpha=1.0)

    observed_refutations = run_refutations(
        frame, _estimator(("u",)), treatment="t", reference=observed_fit.coef, random_state=7
    )
    hidden_refutations = run_refutations(
        frame, _estimator(()), treatment="t", reference=hidden_fit.coef, random_state=7
    )

    observed_card = build_scorecard(observed_refutations, observed_rv)
    hidden_card = build_scorecard(hidden_refutations, hidden_rv)

    assert observed_card.rating == "GREEN"
    assert hidden_card.rating in {"YELLOW", "RED"}
    assert hidden_card.actionable is False
    assert hidden_rv.rv_q < observed_rv.rv_q


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"q": 0.0}, "q must be"),
        ({"alpha": 1.5}, "alpha must be"),
    ],
)
def test_robustness_values_validate_inputs(kwargs: dict, message: str) -> None:
    data = linear_confounded(n=400, seed=71)
    fit = fit_linear_adjustment(
        data.frame, treatment="treatment", outcome="outcome", covariates=("c1", "c2")
    )
    with pytest.raises(ValueError, match=message):
        robustness_values(fit, **kwargs)


def test_sensitivity_point_rejects_degenerate_r2() -> None:
    data = linear_confounded(n=400, seed=73)
    fit = fit_linear_adjustment(
        data.frame, treatment="treatment", outcome="outcome", covariates=("c1", "c2")
    )
    with pytest.raises(ValueError, match="r2_dz"):
        sensitivity_point(fit, 1.0)


def test_dr_learner_rejects_continuous_treatment() -> None:
    data = linear_confounded(n=300, seed=79)
    with pytest.raises(ValueError, match="binary treatment"):
        estimate_effect(
            data.frame,
            treatment="treatment",
            outcome="outcome",
            covariates=("c1", "c2"),
            method="dr_learner",
        )


def test_robustness_values_reject_non_finite_fit() -> None:
    fit = LinearAdjustmentFit(
        coef=1.0, se=float("nan"), dof=10, t_stat=float("nan"), partial_f2=0.1
    )
    with pytest.raises(ValueError, match="finite SE"):
        robustness_values(fit)
