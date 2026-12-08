"""Phase 3 prerequisites: nonlinear doses, discrete DRLearner, hard RED triggers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from doflow.dgp.scenarios import build_scenario
from doflow.inference.counterfactual import dose_response_grid
from doflow.inference.estimators import estimate_effect
from doflow.refutation.gates import RefutationResult
from doflow.refutation.scorecard import build_scorecard
from doflow.refutation.sensitivity import RobustnessValues


def test_polynomial_featurizer_recovers_nonlinear_dose_response() -> None:
    rng = np.random.default_rng(0)
    size = 4000
    latent = rng.normal(size=size)
    dose = np.clip(0.5 + 0.6 * latent + rng.uniform(0, 2.5, size), 0.0, 3.0)
    outcome = 2.0 * dose - 0.3 * dose**2 + 0.8 * latent + rng.normal(size=size)
    frame = pd.DataFrame({"dose": dose, "outcome": outcome, "latent": latent})

    estimate = estimate_effect(
        frame,
        treatment="dose",
        outcome="outcome",
        covariates=("latent",),
        method="linear_dml",
        nuisance="linear",
        treatment_featurizer="polynomial2",
        random_state=1,
    )
    grid = dose_response_grid(estimate, baseline_dose=0.0, doses=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0))
    measured = np.array([point.effect for point in grid])
    truth = np.array([2.0 * d - 0.3 * d**2 for d in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)])

    assert np.max(np.abs(measured - truth)) < 0.25
    assert measured[3] > measured[2]  # still increasing before the true optimum at 3.33
    assert np.all(np.diff(measured, 2) < 0)  # genuine concavity, not a straight line
    assert all(point.ci_low <= point.effect <= point.ci_high for point in grid)


@pytest.mark.parametrize(
    ("scenario", "modifiers", "covariates", "tolerance", "min_corr"),
    [
        ("coupon", ("segment_code", "coupon_amount"), ("coupon_amount",), 1.2, 0.4),
        ("retention", ("risk_score", "seats"), ("seats", "mrr"), 0.03, 0.5),
    ],
)
def test_dr_learner_on_discrete_scenarios(
    scenario: str,
    modifiers: tuple[str, ...],
    covariates: tuple[str, ...],
    tolerance: float,
    min_corr: float,
) -> None:
    truth = build_scenario(scenario, seed=5).dataset
    frame = truth.frame.copy()
    if "segment" in frame.columns:
        frame["segment_code"] = (
            frame["segment"].map({"loyal": 0, "at_risk": 1, "new": 2}).astype(float)
        )

    estimate = estimate_effect(
        frame,
        treatment=truth.treatment,
        outcome=truth.outcome,
        covariates=covariates,
        effect_modifiers=modifiers,
        method="dr_learner",
        nuisance="forest",
        random_state=3,
    )
    correlation = float(spearmanr(estimate.cate, truth.cate).statistic)

    assert estimate.discrete_treatment
    assert abs(estimate.ate - float(truth.ate)) < tolerance
    assert correlation > min_corr


def _rv(rv_q: float = 0.5, rv_alpha: float = 0.3) -> RobustnessValues:
    return RobustnessValues(rv_q, rv_alpha, 1.0, 0.05, 0.8, 0.2)


def test_failed_placebo_and_zero_rv_alpha_force_red() -> None:
    gates = (
        RefutationResult("placebo_treatment", False, 0.80, 0.25, "安慰剂效应过强"),
        RefutationResult("random_common_cause", True, 0.02, 0.10, "通过"),
        RefutationResult("data_subset", True, 0.03, 0.15, "通过"),
    )
    card = build_scorecard(gates, _rv(rv_alpha=0.0))
    assert card.rating == "RED"
    assert card.actionable is False
    assert any("反驳" in reason for reason in card.reasons)


def test_unidentifiable_effect_forces_red() -> None:
    gates = (
        RefutationResult("placebo_treatment", True, 0.01, 0.25, "通过"),
        RefutationResult("random_common_cause", True, 0.02, 0.10, "通过"),
        RefutationResult("data_subset", True, 0.03, 0.15, "通过"),
    )
    card = build_scorecard(gates, _rv(), identifiable=False)
    assert card.rating == "RED"
    assert "不可识别" in card.reasons[0]


def test_all_three_refutations_are_wired_into_scorecard() -> None:
    gates = (
        RefutationResult("placebo_treatment", False, 0.20, 0.25, "边缘失败"),
        RefutationResult("random_common_cause", True, 0.02, 0.10, "通过"),
        RefutationResult("data_subset", True, 0.03, 0.15, "通过"),
    )
    card = build_scorecard(gates, _rv())
    assert card.rating == "YELLOW"
    assert any("placebo_treatment" in reason for reason in card.reasons)
