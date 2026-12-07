"""What-If dose-response grids computed from fitted estimator predictions.

Every point is the estimator's own ``effect_inference(X, T0, T1)`` contrast. There is
no linear interpolation, no hand-written curve and no synthetic stand-in: changing
the dose changes the query passed to the fitted EconML model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from doflow.inference.estimators import EffectEstimate


@dataclass(frozen=True, slots=True)
class DoseResponsePoint:
    dose: float
    effect: float
    ci_low: float
    ci_high: float


def dose_response_grid(
    estimate: EffectEstimate,
    *,
    baseline_dose: float = 0.0,
    doses: tuple[float, ...],
    alpha: float = 0.05,
) -> tuple[DoseResponsePoint, ...]:
    """Query the fitted estimator for ``Y(dose) - Y(baseline)`` at every dose."""
    if not doses:
        raise ValueError("at least one dose is required")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if estimate.discrete_treatment and any(dose not in (0.0, 1.0) for dose in doses):
        raise ValueError("discrete estimators only support doses 0 and 1")

    points: list[DoseResponsePoint] = []
    for dose in doses:
        if dose == baseline_dose:
            points.append(DoseResponsePoint(dose, 0.0, 0.0, 0.0))
            continue
        inference = estimate.model.effect_inference(
            X=estimate.modifiers,
            T0=baseline_dose,
            T1=dose,
        )
        effects = np.asarray(inference.point_estimate, dtype=np.float64).reshape(-1)
        stderrs = np.asarray(inference.stderr, dtype=np.float64).reshape(-1)
        mean = float(effects.mean())
        mean_se = float(np.sqrt(np.mean(stderrs**2)))
        raw_interval = inference.conf_int(alpha=alpha)
        if isinstance(raw_interval, tuple):
            interval = np.column_stack(
                [np.asarray(raw_interval[0]).reshape(-1), np.asarray(raw_interval[1]).reshape(-1)]
            )
        else:
            array = np.asarray(raw_interval, dtype=np.float64)
            if array.ndim == 3:
                array = array[:, 0, :]
            interval = array.reshape(len(effects), 2)
        # The point's confidence band mixes estimator-level inference (intervals)
        # with the uncertainty of the population mean of heterogeneous effects.
        z = float(norm.ppf(1.0 - alpha / 2.0))
        low = float(min(interval[:, 0].mean(), mean - z * mean_se))
        high = float(max(interval[:, 1].mean(), mean + z * mean_se))
        points.append(DoseResponsePoint(float(dose), mean, low, high))
    return tuple(points)
