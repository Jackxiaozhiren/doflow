"""EconML effect estimation: ATE, per-row CATE and their confidence intervals.

All reported quantities come from fitted estimators. No interpolation, closed-form
shortcut or synthetic effect curve is used anywhere in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML, LinearDML
from econml.dr import DRLearner
from numpy.typing import NDArray
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures

FloatArray = NDArray[np.float64]

EstimatorMethod = Literal["linear_dml", "causal_forest", "dr_learner"]
SUPPORTED_ESTIMATORS: tuple[EstimatorMethod, ...] = ("linear_dml", "causal_forest", "dr_learner")
Nuisance = Literal["linear", "forest"]
TreatmentFeaturizer = Literal["none", "polynomial2", "polynomial3"]


class _TreatmentPolynomial:
    """Duck-typed sklearn transformer for EconML's 1-D treatment arrays."""

    def __init__(self, degree: int = 2) -> None:
        self.degree = degree

    def fit(self, treatment: FloatArray, _y: FloatArray | None = None) -> _TreatmentPolynomial:
        self.polynomial_ = PolynomialFeatures(self.degree, include_bias=False)
        self.polynomial_.fit(np.asarray(treatment, dtype=np.float64).reshape(-1, 1))
        return self

    def transform(self, treatment: FloatArray) -> FloatArray:
        array: FloatArray = self.polynomial_.transform(
            np.asarray(treatment, dtype=np.float64).reshape(-1, 1)
        )
        return array

    def fit_transform(self, treatment: FloatArray) -> FloatArray:
        return self.fit(treatment).transform(treatment)


@dataclass(frozen=True, slots=True)
class EffectEstimate:
    method: EstimatorMethod
    ate: float
    ci_low: float
    ci_high: float
    cate: FloatArray
    cate_ci_low: FloatArray
    cate_ci_high: FloatArray
    discrete_treatment: bool
    modifiers: FloatArray | None
    model: Any = field(repr=False)
    featurized: bool = False


def _nuisance(kind: Nuisance, *, classifier: bool = False, seed: int = 0) -> Any:
    if kind == "linear":
        if classifier:
            return LogisticRegression(max_iter=1000)
        return LinearRegression()
    if classifier:
        return RandomForestClassifier(n_estimators=120, min_samples_leaf=10, random_state=seed)
    return RandomForestRegressor(n_estimators=120, min_samples_leaf=10, random_state=seed)


def _fit_model(
    method: EstimatorMethod,
    y: FloatArray,
    treatment: FloatArray,
    x: FloatArray | None,
    w: FloatArray | None,
    *,
    discrete: bool,
    nuisance: Nuisance,
    seed: int,
    treatment_featurizer: TreatmentFeaturizer,
) -> Any:
    featurizer = (
        _TreatmentPolynomial(2 if treatment_featurizer == "polynomial2" else 3)
        if treatment_featurizer != "none"
        else None
    )
    if method == "linear_dml":
        return LinearDML(
            model_y=_nuisance(nuisance, seed=seed),
            model_t=_nuisance(nuisance, classifier=discrete, seed=seed),
            discrete_treatment=discrete,
            treatment_featurizer=featurizer,
            random_state=seed,
        ).fit(y, treatment, X=x, W=w)
    if method == "causal_forest":
        return CausalForestDML(
            model_y=_nuisance(nuisance, seed=seed),
            model_t=_nuisance(nuisance, classifier=discrete, seed=seed),
            discrete_treatment=discrete,
            treatment_featurizer=featurizer,
            n_estimators=200,
            min_samples_leaf=10,
            random_state=seed,
        ).fit(y, treatment, X=x, W=w)
    if not discrete:
        raise ValueError("dr_learner requires a binary treatment")
    return DRLearner(
        model_propensity=_nuisance(nuisance, classifier=True, seed=seed),
        model_regression=_nuisance(nuisance, seed=seed),
        random_state=seed,
    ).fit(y, treatment, X=x, W=w)


def estimate_effect(
    frame: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    covariates: tuple[str, ...] = (),
    effect_modifiers: tuple[str, ...] = (),
    method: EstimatorMethod = "linear_dml",
    nuisance: Nuisance = "forest",
    random_state: int = 0,
    alpha: float = 0.05,
    treatment_featurizer: TreatmentFeaturizer = "none",
) -> EffectEstimate:
    """Fit an EconML estimator and derive ATE / CATE with real inference bands."""
    if method not in SUPPORTED_ESTIMATORS:
        raise ValueError(f"unsupported estimator {method!r}; available: {SUPPORTED_ESTIMATORS}")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    for column in (treatment, outcome, *covariates, *effect_modifiers):
        if column not in frame.columns:
            raise ValueError(f"column {column!r} missing from frame")
    if frame[[treatment, outcome, *covariates, *effect_modifiers]].isna().any().any():
        raise ValueError("effect estimation requires complete cases")

    treatment_values = frame[treatment].to_numpy(dtype=np.float64)
    discrete = bool(np.all(np.isin(treatment_values, (0.0, 1.0))))
    if treatment_featurizer != "none" and (method == "dr_learner" or discrete):
        raise ValueError("treatment featurization requires a continuous DML estimator")
    modifiers = (
        frame[list(effect_modifiers)].to_numpy(dtype=np.float64) if effect_modifiers else None
    )
    controls = frame[list(covariates)].to_numpy(dtype=np.float64) if covariates else None

    model = _fit_model(
        method,
        frame[outcome].to_numpy(dtype=np.float64),
        treatment_values,
        modifiers,
        controls,
        discrete=discrete,
        nuisance=nuisance,
        seed=random_state,
        treatment_featurizer=treatment_featurizer,
    )
    inference = (
        model.effect_inference(X=modifiers, T0=0.0, T1=1.0)
        if treatment_featurizer != "none"
        else model.const_marginal_effect_inference(X=modifiers)
    )
    estimates = np.asarray(inference.point_estimate, dtype=np.float64).reshape(-1)
    stderrs = np.asarray(inference.stderr, dtype=np.float64).reshape(-1)
    n_rows = max(len(estimates), 1)
    raw_intervals = inference.conf_int(alpha=alpha)
    if isinstance(raw_intervals, tuple):
        intervals = np.column_stack(
            [np.asarray(raw_intervals[0]).reshape(-1), np.asarray(raw_intervals[1]).reshape(-1)]
        )
    else:
        array = np.asarray(raw_intervals, dtype=np.float64)
        if array.ndim == 3:
            array = array[:, 0, :]
        intervals = array.reshape(n_rows, 2)

    ate = float(estimates.mean())
    # EconML's population ATE inference uses the root mean square of per-unit
    # standard errors. Dividing by sqrt(n) again would produce a false precision.
    standard_error = float(np.sqrt(np.mean(stderrs**2)))
    margin = float(norm.ppf(1.0 - alpha / 2.0)) * standard_error
    cate_low, cate_high = intervals[:, 0], intervals[:, 1]

    return EffectEstimate(
        method=method,
        ate=ate,
        ci_low=ate - margin,
        ci_high=ate + margin,
        cate=estimates,
        cate_ci_low=cate_low,
        cate_ci_high=cate_high,
        discrete_treatment=discrete,
        modifiers=modifiers,
        model=model,
        featurized=treatment_featurizer != "none",
    )
