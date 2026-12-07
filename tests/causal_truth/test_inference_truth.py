"""Phase 2 mathematical acceptance: ATE, CI coverage, PEHE, panel and sensitivity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from doflow.dgp.synthetic import (
    linear_confounded,
    nonlinear_heterogeneous,
    panel_did,
    synthetic_control,
)
from doflow.discovery.hybrid_merger import merge
from doflow.discovery.llm_prior import DomainPrior
from doflow.discovery.statistical import DiscoveryResult
from doflow.inference.counterfactual import dose_response_grid
from doflow.inference.estimators import estimate_effect
from doflow.inference.identification import identify_effect
from doflow.inference.panel import did_event_study
from doflow.inference.panel import synthetic_control as sc_fit
from doflow.refutation.sensitivity import (
    fit_linear_adjustment,
    robustness_values,
    sensitivity_point,
)


def test_ate_error_and_95_percent_ci_coverage_across_seeds() -> None:
    covered = 0
    errors: list[float] = []
    for seed in range(12):
        data = linear_confounded(n=1500, seed=100 + seed)
        estimate = estimate_effect(
            data.frame,
            treatment="treatment",
            outcome="outcome",
            covariates=("c1", "c2"),
            effect_modifiers=("c1", "c2"),
            method="linear_dml",
            nuisance="linear",
            random_state=seed,
        )
        covered += int(estimate.ci_low <= data.ate <= estimate.ci_high)
        errors.append(abs(estimate.ate - data.ate))
    assert covered >= 11
    assert max(errors) < 0.10


def test_causal_forest_cate_correlation_and_pehe() -> None:
    data = nonlinear_heterogeneous(n=1500, seed=23)
    estimate = estimate_effect(
        data.frame,
        treatment="treatment",
        outcome="outcome",
        covariates=("z_age", "z_income"),
        effect_modifiers=("z_age", "z_income"),
        method="causal_forest",
        random_state=1,
    )
    pehe = float(np.sqrt(np.mean((estimate.cate - data.cate) ** 2)))
    correlation = float(np.corrcoef(estimate.cate, data.cate)[0, 1])

    assert abs(estimate.ate - data.ate) < 0.15
    assert pehe < 0.45
    assert correlation > 0.85
    assert np.all(estimate.cate_ci_low <= estimate.cate + 1e-6)
    assert np.all(estimate.cate <= estimate.cate_ci_high + 1e-6)


def test_dose_response_grid_queries_the_fitted_estimator() -> None:
    data = linear_confounded(n=2000, seed=31)
    estimate = estimate_effect(
        data.frame,
        treatment="treatment",
        outcome="outcome",
        covariates=("c1", "c2"),
        effect_modifiers=("c1", "c2"),
        method="linear_dml",
        nuisance="linear",
    )
    grid = dose_response_grid(estimate, baseline_dose=0.0, doses=(0.5, 1.0, 1.5))

    assert len(grid) == 3
    assert [point.dose for point in grid] == [0.5, 1.0, 1.5]
    assert grid[0].effect < grid[1].effect < grid[2].effect
    for point in grid:
        query = estimate.model.effect_inference(X=estimate.modifiers, T0=0.0, T1=point.dose)
        expected = float(np.mean(np.asarray(query.point_estimate, dtype=np.float64)))
        assert point.effect == pytest.approx(expected, abs=1e-8)
        assert point.ci_low <= point.effect <= point.ci_high


def test_did_event_study_recovers_att_and_passes_parallel_trends() -> None:
    data = panel_did(n_units=120, n_periods=8, first_treat_period=5, effect=2.5, seed=17)
    result = did_event_study(
        data.frame,
        unit_col="unit",
        time_col="period",
        outcome_col="outcome",
        treated_col="treated_group",
        first_treat_period=5,
    )
    assert abs(result.att - 2.5) < 0.20
    assert result.pre_trend_p > 0.05
    assert result.parallel_trends_pass
    leads = [point.effect for point in result.points if point.relative_period < 0]
    assert max(abs(value) for value in leads) < 0.25


def test_synthetic_control_recovers_effect_with_placebo_test() -> None:
    data = synthetic_control(n_donors=12, n_pre=16, n_post=8, effect=3.0, seed=19)
    result = sc_fit(
        data.frame,
        unit_col="unit",
        time_col="period",
        outcome_col="outcome",
        treated_unit=0,
        n_pre=16,
    )
    assert abs(result.effect - 3.0) < 0.25
    assert result.pre_rmspe < 0.05
    assert abs(sum(result.weights.values()) - 1.0) < 1e-6
    assert 0 < result.placebo_p < 0.15
    assert len(result.placebo_ratios) == 12


def test_robustness_value_matches_analytic_contour_fixed_point() -> None:
    data = linear_confounded(n=2000, seed=41)
    fit = fit_linear_adjustment(
        data.frame, treatment="treatment", outcome="outcome", covariates=("c1", "c2")
    )
    values = robustness_values(fit, q=1.0, alpha=1.0)
    significance = robustness_values(fit, q=1.0, alpha=0.05)

    assert 0.0 < values.rv_q <= 1.0
    assert 0.0 <= significance.rv_q_alpha <= values.rv_q
    # On the point-estimate contour, RV must be a fixed point: R2_yz == R2_dz == RV.
    contour = sensitivity_point(fit, values.rv_q, alpha=1.0)
    assert contour.r2_yz == pytest.approx(values.rv_q, abs=1e-6)
    assert contour.adjusted_estimate == pytest.approx(0.0, abs=1e-6)


def test_masked_confounder_collapses_rv_and_downgrades_rating() -> None:
    rng = np.random.default_rng(5)
    n = 1200
    latent = rng.normal(size=n)
    treatment = latent + rng.normal(size=n)
    # The latent confounder masks most of a genuinely positive effect.
    outcome = 2.0 * treatment - 3.6 * latent + rng.normal(scale=2.0, size=n)
    frame = pd.DataFrame({"u": latent, "t": treatment, "y": outcome})

    observed = fit_linear_adjustment(frame, treatment="t", outcome="y", covariates=("u",))
    hidden = fit_linear_adjustment(frame, treatment="t", outcome="y")
    rv_observed = robustness_values(observed, q=1.0, alpha=1.0)
    rv_hidden = robustness_values(hidden, q=1.0, alpha=1.0)

    assert rv_observed.rv_q > 0.5
    assert rv_hidden.rv_q < 0.15
    assert rv_hidden.rv_q < rv_observed.rv_q


def test_identification_finds_minimal_backdoor_set() -> None:
    data = linear_confounded(n=800, seed=3)
    # Use the analytic DAG: LiNGAM is not identifiable on Gaussian noise (see ADR 0003).
    columns = ("c1", "c2", "treatment", "outcome")
    position = {name: index for index, name in enumerate(columns)}
    adjacency = np.zeros((4, 4), dtype=np.float64)
    for source, target in data.true_edges:
        adjacency[position[source], position[target]] = 1.0
    discovery = DiscoveryResult(columns, adjacency, np.maximum(adjacency, adjacency.T), "lingam")
    graph = merge(discovery, DomainPrior())
    result = identify_effect(data.frame, graph, "treatment", "outcome")

    assert result.identifiable
    assert set(result.adjustment_set) == {"c1", "c2"}
    assert "treatment -> outcome" in result.graph
