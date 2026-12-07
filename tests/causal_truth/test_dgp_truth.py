"""Ground-truth acceptance suite: does the data actually encode the claimed truth?

Each test either re-derives the structural estimand from the sampled data using the
*correct* functional form, or confirms that a deliberately wrong adjustment strategy
reproduces the analytic bias stored in the dataset metadata.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from doflow.dgp.scenarios import SCENARIO_KEYS, build_scenario
from doflow.dgp.synthetic import (
    hidden_confounding,
    linear_confounded,
    nonlinear_heterogeneous,
    panel_did,
    synthetic_control,
)


def _ols(design: pd.DataFrame, outcome: pd.Series) -> dict[str, float]:
    matrix = np.column_stack([np.ones(len(design)), design.to_numpy()])
    coefficients, *_ = np.linalg.lstsq(matrix, outcome.to_numpy(), rcond=None)
    names = ["const", *design.columns]
    return {name: float(value) for name, value in zip(names, coefficients, strict=True)}


def _did_estimate(frame: pd.DataFrame) -> float:
    """Two-way within transformation; exact for the balanced panel generated here."""
    outcome = frame["outcome"]
    demeaned = (
        outcome
        - outcome.groupby(frame["unit"]).transform("mean")
        - outcome.groupby(frame["period"]).transform("mean")
        + outcome.mean()
    )
    treatment = frame["treatment"]
    treatment_centered = (
        treatment
        - treatment.groupby(frame["unit"]).transform("mean")
        - treatment.groupby(frame["period"]).transform("mean")
        + treatment.mean()
    )
    numerator = float(np.dot(treatment_centered, demeaned))
    denominator = float(np.dot(treatment_centered, treatment_centered))
    return numerator / denominator


def test_linear_confounded_adjusted_estimate_hits_true_ate() -> None:
    data = linear_confounded(n=40_000, seed=11, effect=2.0)
    frame = data.frame

    adjusted = _ols(frame[["treatment", "c1", "c2"]], frame["outcome"])
    assert adjusted["treatment"] == pytest.approx(2.0, abs=0.03)
    assert adjusted["c1"] == pytest.approx(1.2, abs=0.03)
    assert adjusted["c2"] == pytest.approx(-0.6, abs=0.03)

    naive = _ols(frame[["treatment"]], frame["outcome"])
    assert naive["treatment"] > 2.2  # upward bias from the observed confounders
    assert naive["treatment"] == pytest.approx(data.meta["naive_plim"], abs=0.03)
    assert data.meta["population_ate"] == pytest.approx(2.0)
    assert data.ate == pytest.approx(2.0)


def test_nonlinear_heterogeneous_recovers_effect_modification() -> None:
    data = nonlinear_heterogeneous(n=40_000, seed=12, base_effect=1.5)
    frame = data.frame

    design = pd.DataFrame(
        {
            "treatment": frame["treatment"],
            "z_age": frame["z_age"],
            "z_income": frame["z_income"],
            "z_age_sq": frame["z_age"] ** 2,
            "z_age_x_income": frame["z_age"] * frame["z_income"],
            "t_x_age": frame["treatment"] * frame["z_age"],
            "t_x_income": frame["treatment"] * frame["z_income"],
        }
    )
    fitted = _ols(design, frame["outcome"])

    assert fitted["treatment"] == pytest.approx(1.5, abs=0.02)
    assert fitted["t_x_age"] == pytest.approx(0.9, abs=0.02)
    assert fitted["t_x_income"] == pytest.approx(-0.5, abs=0.02)
    assert data.ate == pytest.approx(float(data.cate.mean()), abs=1e-12)  # sample-average truth
    assert data.meta["population_ate"] == pytest.approx(
        1.5, abs=1e-12
    )  # closed-form population ATE
    assert float(data.cate.std()) > 0.5  # genuine heterogeneity, not a constant effect


def test_hidden_confounding_reproduces_analytic_bias() -> None:
    data = hidden_confounding(n=80_000, seed=13, effect=1.5)
    frame = data.frame

    naive = _ols(frame[["treatment"]], frame["outcome"])["treatment"]
    adjusted = _ols(frame[["treatment", "x"]], frame["outcome"])["treatment"]

    assert naive == pytest.approx(data.meta["naive_plim"], abs=0.02)
    assert adjusted == pytest.approx(data.meta["adjusted_plim"], abs=0.02)
    assert data.meta["naive_bias"] > 0.5
    assert data.meta["residual_bias"] > 0.3
    # Even the best observable adjustment stays materially above the truth.
    assert adjusted > data.ate + 0.3


def test_panel_did_recovers_att_and_shows_no_pre_trend() -> None:
    data = panel_did(n_units=400, n_periods=10, first_treat_period=6, effect=2.5, seed=14)
    frame = data.frame

    assert _did_estimate(frame) == pytest.approx(2.5, abs=0.05)

    pre = frame[frame["period"] < 6].copy()
    pre["treatment"] = pre["treated_group"] * (pre["period"] >= 4).astype(float)
    assert abs(_did_estimate(pre)) < 0.08


def test_synthetic_control_recovers_effect_and_weights() -> None:
    data = synthetic_control(n_donors=20, n_pre=24, n_post=12, effect=3.0, seed=15)
    frame = data.frame
    wide = frame.pivot_table(index="unit", columns="period", values="outcome")

    treated = wide.loc[0]
    donors = wide.drop(index=0)
    pre_periods = list(range(1, 25))
    post_periods = list(range(25, 37))

    donor_pre = donors[pre_periods].to_numpy().T
    treated_pre = treated[pre_periods].to_numpy()

    def objective(w: np.ndarray) -> float:
        return float(np.mean((treated_pre - donor_pre @ w) ** 2))

    result = minimize(
        objective,
        x0=np.full(donor_pre.shape[1], 1.0 / donor_pre.shape[1]),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * donor_pre.shape[1],
        constraints=({"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},),
        options={"maxiter": 500, "ftol": 1e-12},
    )

    weights = result.x
    assert result.success
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert float(np.sqrt(np.mean((treated_pre - donor_pre @ weights) ** 2))) < 0.15

    gap = treated[post_periods].to_numpy() - donors[post_periods].to_numpy().T @ weights
    assert float(np.mean(gap)) == pytest.approx(3.0, abs=0.15)
    assert data.meta["weights"] is not None


@pytest.mark.parametrize("key", SCENARIO_KEYS)
def test_scenarios_are_self_consistent(key: str) -> None:
    scenario = build_scenario(key, seed=21)
    dataset = scenario.dataset

    assert dataset.is_dag()
    assert dataset.treatment in dataset.frame.columns
    assert dataset.outcome in dataset.frame.columns
    assert not dataset.frame.isna().any().any()
    # Cross-sectional designs have a constant-ATE interpretation; panel designs
    # report the ATT while ``cate`` is the per-row realised effect (0 when untreated).
    if dataset.meta["design"] in {"panel_did", "synthetic_control"}:
        assert float(dataset.cate.max()) == pytest.approx(dataset.ate, abs=1e-9)
    else:
        assert dataset.ate == pytest.approx(float(dataset.cate.mean()), rel=1e-9, abs=1e-9)
    assert scenario.n_rows == len(dataset.frame)
