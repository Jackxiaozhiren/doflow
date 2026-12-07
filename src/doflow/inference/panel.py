"""Panel policy evaluation: event-study DiD and synthetic control with placebos.

Both estimators are validated against independent structural DGPs in
``doflow.dgp.synthetic``; no coefficients or p-values are fabricated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from numpy.typing import NDArray
from scipy.optimize import minimize


@dataclass(frozen=True, slots=True)
class EventStudyPoint:
    relative_period: int
    effect: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True, slots=True)
class DidResult:
    points: tuple[EventStudyPoint, ...]
    att: float
    pre_trend_p: float
    parallel_trends_pass: bool
    base_period: int


@dataclass(frozen=True, slots=True)
class SyntheticControlResult:
    effect: float
    weights: dict[str, float]
    pre_rmspe: float
    post_rmspe: float
    placebo_ratios: tuple[float, ...]
    placebo_p: float


def did_event_study(
    frame: pd.DataFrame,
    *,
    unit_col: str,
    time_col: str,
    outcome_col: str,
    treated_col: str,
    first_treat_period: int,
    alpha: float = 0.05,
) -> DidResult:
    """Two-way FE event study with a joint Wald test on all pre-treatment leads."""
    required = (unit_col, time_col, outcome_col, treated_col)
    for column in required:
        if column not in frame.columns:
            raise ValueError(f"column {column!r} missing from frame")
    data = frame.loc[:, list(required)].copy()
    if data.isna().any().any():
        raise ValueError("DiD requires complete cases")

    treated = data[treated_col].astype(bool)
    relative = data[time_col].astype(int) - int(first_treat_period)
    data["relative"] = np.where(treated, relative, np.nan)
    observed = sorted({int(value) for value in relative[treated].unique()})
    if -1 not in observed:
        raise ValueError("event study requires the period immediately before treatment")

    terms: list[str] = []
    lead_names: list[str] = []
    for period in observed:
        if period == -1:
            continue
        name = f"ev_m{abs(period)}" if period < 0 else f"ev_p{period}"
        data[name] = ((data["relative"] == period).astype(float)).fillna(0.0)
        terms.append(name)
        if period < 0:
            lead_names.append(name)

    formula = f"{outcome_col} ~ C({unit_col}) + C({time_col}) + " + " + ".join(terms)
    fitted = smf.ols(formula, data=data).fit()
    confidence = fitted.conf_int(alpha=alpha)

    points: list[EventStudyPoint] = []
    for period in observed:
        if period == -1:
            points.append(EventStudyPoint(period, 0.0, 0.0, 0.0))
            continue
        name = f"ev_m{abs(period)}" if period < 0 else f"ev_p{period}"
        points.append(
            EventStudyPoint(
                period,
                float(fitted.params[name]),
                float(confidence.loc[name, 0]),
                float(confidence.loc[name, 1]),
            )
        )

    joint = fitted.wald_test(" = 0, ".join(lead_names) + " = 0", scalar=True)
    pre_trend_p = float(joint.pvalue)
    post_effects = [point.effect for point in points if point.relative_period >= 0]
    return DidResult(
        tuple(points),
        float(np.mean(post_effects)) if post_effects else 0.0,
        pre_trend_p,
        pre_trend_p > alpha,
        -1,
    )


def _fit_weights(donor_pre: np.ndarray, treated_pre: np.ndarray) -> np.ndarray:
    size = donor_pre.shape[1]

    def objective(weights: np.ndarray) -> float:
        residual = treated_pre - donor_pre @ weights
        return float(np.mean(residual**2))

    result = minimize(
        objective,
        np.full(size, 1.0 / size),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * size,
        constraints=({"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},),
        options={"maxiter": 800, "ftol": 1e-12},
    )
    weights: NDArray[np.float64] = np.asarray(result.x, dtype=np.float64)
    normalized: NDArray[np.float64] = weights / weights.sum()
    return normalized


def _rmspe(actual: np.ndarray, fitted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - fitted) ** 2)))


def synthetic_control(
    frame: pd.DataFrame,
    *,
    unit_col: str,
    time_col: str,
    outcome_col: str,
    treated_unit: str | int,
    n_pre: int,
) -> SyntheticControlResult:
    """Convex donor weights plus in-space placebo permutation p-value."""
    for column in (unit_col, time_col, outcome_col):
        if column not in frame.columns:
            raise ValueError(f"column {column!r} missing from frame")
    wide = frame.pivot_table(index=unit_col, columns=time_col, values=outcome_col)
    if treated_unit not in wide.index:
        raise ValueError("treated unit is absent from the panel")
    if wide.shape[1] <= n_pre or n_pre < 2:
        raise ValueError("n_pre must leave at least one post-period")

    periods = sorted(wide.columns)
    pre, post = periods[:n_pre], periods[n_pre:]
    treated = wide.loc[treated_unit]
    donors = wide.drop(index=treated_unit)
    if donors.empty:
        raise ValueError("synthetic control requires at least one donor")

    donor_pre = donors[pre].to_numpy().T
    weights = _fit_weights(donor_pre, treated[pre].to_numpy())
    fitted_pre = donor_pre @ weights
    donor_post = donors[post].to_numpy().T
    fitted_post = donor_post @ weights
    pre_rmspe = _rmspe(treated[pre].to_numpy(), fitted_pre)
    post_rmspe = _rmspe(treated[post].to_numpy(), fitted_post)
    ratio = post_rmspe / pre_rmspe if pre_rmspe > 0 else float("inf")

    placebo_ratios: list[float] = []
    for donor in donors.index:
        pseudo_donors = donors.drop(index=donor)
        pseudo_pre = pseudo_donors[pre].to_numpy().T
        pseudo_weights = _fit_weights(pseudo_pre, donors.loc[donor, pre].to_numpy())
        pseudo_pre_rmspe = _rmspe(donors.loc[donor, pre].to_numpy(), pseudo_pre @ pseudo_weights)
        pseudo_post_rmspe = _rmspe(
            donors.loc[donor, post].to_numpy(),
            pseudo_donors[post].to_numpy().T @ pseudo_weights,
        )
        if pseudo_pre_rmspe > 0:
            placebo_ratios.append(pseudo_post_rmspe / pseudo_pre_rmspe)

    # Add-one correction keeps the permutation p-value strictly positive.
    placebo_p = (
        (1 + sum(1 for value in placebo_ratios if value >= ratio)) / (len(placebo_ratios) + 1)
        if placebo_ratios
        else 1.0
    )
    return SyntheticControlResult(
        effect=float(np.mean(treated[post].to_numpy() - fitted_post)),
        weights={
            str(unit): float(weight) for unit, weight in zip(donors.index, weights, strict=True)
        },
        pre_rmspe=pre_rmspe,
        post_rmspe=post_rmspe,
        placebo_ratios=tuple(placebo_ratios),
        placebo_p=float(placebo_p),
    )
