"""Cinelli-Hazlett omitted-variable-bias sensitivity analysis.

Implements the exact normal-linear results of Cinelli & Hazlett (2020, JRSS-B):
partial Cohen's f, robustness values for the point estimate and for the
significance test, and the analytic OVB contour in the
``(R²_{D~Z|X}, R²_{Y~Z|D,X})`` plane. No simplified surrogate formula is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


@dataclass(frozen=True, slots=True)
class LinearAdjustmentFit:
    coef: float
    se: float
    dof: int
    t_stat: float
    partial_f2: float

    @property
    def partial_r2_treatment(self) -> float:
        """Extreme-confounder threshold: f² = t² / dof."""
        return self.partial_f2


@dataclass(frozen=True, slots=True)
class SensitivityPoint:
    r2_dz: float
    r2_yz: float
    adjusted_estimate: float
    adjusted_se: float
    adjusted_t: float


@dataclass(frozen=True, slots=True)
class RobustnessValues:
    rv_q: float
    rv_q_alpha: float
    q: float
    alpha: float
    f_q: float
    f_star: float


def fit_linear_adjustment(
    frame: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    covariates: tuple[str, ...] = (),
) -> LinearAdjustmentFit:
    """OLS of ``Y ~ D + X`` with exact residual degrees of freedom."""
    for column in (treatment, outcome, *covariates):
        if column not in frame.columns:
            raise ValueError(f"column {column!r} missing from frame")
    if frame[[treatment, outcome, *covariates]].isna().any().any():
        raise ValueError("sensitivity fit requires complete cases")

    columns = [treatment, *covariates]
    design = np.column_stack(
        [np.ones(len(frame)), *[frame[name].to_numpy(dtype=np.float64) for name in columns]]
    )
    response = frame[outcome].to_numpy(dtype=np.float64)
    coefficients, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    residual = response - design @ coefficients
    dof = int(len(frame) - rank)
    if dof < 2:
        raise ValueError("insufficient residual degrees of freedom")

    sigma2 = float(residual @ residual) / dof
    gram_inverse = np.linalg.inv(design.T @ design)
    se = float(np.sqrt(sigma2 * gram_inverse[1, 1]))
    if se <= 0:
        raise ValueError("zero standard error: cannot compute sensitivity")
    coef = float(coefficients[1])
    t_stat = coef / se
    return LinearAdjustmentFit(coef, se, dof, t_stat, float(t_stat**2 / dof))


def robustness_values(
    fit: LinearAdjustmentFit,
    *,
    q: float = 1.0,
    alpha: float = 1.0,
) -> RobustnessValues:
    """Exact RV_q and RV_{q,alpha} per sensemakr equations (4)-(5)."""
    if not 0.0 < q <= 1.0:
        raise ValueError("q must be in (0, 1]")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")

    f_q = q * abs(fit.t_stat) / np.sqrt(fit.dof)
    if not np.isfinite(f_q) or fit.se <= 0.0:
        raise ValueError("robustness values require a finite SE; check collinear covariates")
    if alpha == 1.0:
        f_star = 0.0
    else:
        f_star = float(student_t.ppf(1.0 - alpha / 2.0, fit.dof - 1)) / np.sqrt(fit.dof - 1)

    if alpha == 1.0:
        rv_q_alpha = 0.5 * (np.sqrt(f_q**4 + 4.0 * f_q**2) - f_q**2)
    else:
        f_q_alpha = f_q - f_star
        if f_q_alpha < 0.0:
            rv_q_alpha = 0.0
        elif f_star <= f_q < 1.0 / f_star:
            rv_q_alpha = 0.5 * (np.sqrt(f_q_alpha**4 + 4.0 * f_q_alpha**2) - f_q_alpha**2)
        else:
            rv_q_alpha = (f_q**2 - f_star**2) / (1.0 + f_q**2)

    rv_q = 0.5 * (np.sqrt(f_q**4 + 4.0 * f_q**2) - f_q**2)
    values = RobustnessValues(
        float(rv_q),
        float(rv_q_alpha),
        q,
        alpha,
        float(f_q),
        float(f_star),
    )
    if not 0.0 <= values.rv_q_alpha <= values.rv_q + 1e-9:
        raise ArithmeticError("robustness values violate RV_q,alpha <= RV_q")
    return values


def sensitivity_point(
    fit: LinearAdjustmentFit,
    r2_dz: float,
    *,
    alpha: float = 0.05,
) -> SensitivityPoint:
    """One point on the analytic contour solving OVB bias = critical t * new se."""
    if not 0.0 <= r2_dz < 1.0:
        raise ValueError("r2_dz must be in [0, 1)")

    t_critical = float(student_t.ppf(1.0 - alpha / 2.0, fit.dof - 1))
    residual_factor = np.sqrt(fit.dof / (fit.dof - 1))
    amplitude = fit.se * np.sqrt(fit.dof) * np.sqrt(r2_dz / (1.0 - r2_dz))
    critical = t_critical * fit.se * np.sqrt(1.0 / (1.0 - r2_dz)) * residual_factor

    quadratic_a = amplitude**2 + critical**2
    quadratic_b = -2.0 * fit.coef * amplitude
    quadratic_c = fit.coef**2 - critical**2
    discriminant = quadratic_b**2 - 4.0 * quadratic_a * quadratic_c
    if discriminant < 0.0 or quadratic_a == 0.0:
        r2_yz = 1.0
    else:
        root = (-quadratic_b - np.sqrt(discriminant)) / (2.0 * quadratic_a)
        r2_yz = float(np.clip(root**2, 0.0, 1.0))

    return _point_at(fit, r2_dz, r2_yz, residual_factor)


def _point_at(
    fit: LinearAdjustmentFit,
    r2_dz: float,
    r2_yz: float,
    residual_factor: float,
) -> SensitivityPoint:
    """Adjusted estimate / SE at an arbitrary (R2_dz, R2_yz) coordinate."""
    bias = np.sign(fit.coef) * fit.se * np.sqrt(fit.dof) * np.sqrt(r2_yz * r2_dz / (1.0 - r2_dz))
    adjusted = fit.coef - bias
    adjusted_se = max(
        fit.se * np.sqrt((1.0 - r2_yz) / (1.0 - r2_dz)) * residual_factor,
        1e-12,
    )
    return SensitivityPoint(
        float(r2_dz),
        float(r2_yz),
        float(adjusted),
        float(adjusted_se),
        float(adjusted / adjusted_se),
    )


def sensitivity_grid(
    fit: LinearAdjustmentFit,
    *,
    r2_dz_values: tuple[float, ...] = tuple(np.linspace(0.0, 0.95, 20)),
    alpha: float = 0.05,
) -> tuple[SensitivityPoint, ...]:
    """Real two-dimensional contour grid over latent confounding strength."""
    return tuple(sensitivity_point(fit, value, alpha=alpha) for value in r2_dz_values)


def sensitivity_surface(
    fit: LinearAdjustmentFit,
    *,
    r2_dz_values: tuple[float, ...],
    r2_yz_values: tuple[float, ...],
) -> tuple[tuple[SensitivityPoint, ...], ...]:
    """Full OVB surface: real adjusted estimates at every grid coordinate."""
    factor = float(np.sqrt(fit.dof / (fit.dof - 1)))
    return tuple(
        tuple(_point_at(fit, r2_dz, r2_yz, factor) for r2_yz in r2_yz_values)
        for r2_dz in r2_dz_values
    )
