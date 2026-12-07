"""Three automated refutation gates around a fitted estimator.

Each gate refits the real estimator on perturbed data; none of them look at a
hard-coded effect curve or a simulated statistic.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from doflow.inference.estimators import EffectEstimate

Estimator = Callable[[pd.DataFrame], EffectEstimate]


@dataclass(frozen=True, slots=True)
class RefutationResult:
    name: str
    passed: bool
    statistic: float
    threshold: float
    detail: str


def _relative_change(estimate: EffectEstimate, reference: float) -> float:
    return abs(estimate.ate - reference) / max(abs(reference), 1e-9)


def run_refutations(
    frame: pd.DataFrame,
    estimate_fn: Estimator,
    *,
    treatment: str,
    reference: float,
    random_state: int = 0,
    subsets: int = 5,
) -> tuple[RefutationResult, ...]:
    """Placebo treatment, random common cause and 80% data-subset refuters."""
    rng = np.random.default_rng(random_state)

    placebo = frame.copy()
    placebo[treatment] = rng.permutation(placebo[treatment].to_numpy())
    placebo_estimate = estimate_fn(placebo)
    placebo_ratio = abs(placebo_estimate.ate) / max(abs(reference), 1e-9)
    placebo_pass = (
        placebo_ratio < 0.25 and placebo_estimate.ci_low <= 0.0 <= placebo_estimate.ci_high
    )

    augmented = frame.copy()
    augmented["random_common_cause"] = rng.normal(size=len(augmented))
    augmented_estimate = estimate_fn(augmented)
    change = _relative_change(augmented_estimate, reference)
    common_cause_pass = change < 0.10

    subset_changes: list[float] = []
    for _ in range(subsets):
        size = max(2, int(0.8 * len(frame)))
        index = rng.choice(len(frame), size=size, replace=False)
        subset_estimate = estimate_fn(frame.iloc[index].reset_index(drop=True))
        subset_changes.append(_relative_change(subset_estimate, reference))
    subset_statistic = float(np.mean(subset_changes))
    subset_pass = subset_statistic < 0.15

    return (
        RefutationResult(
            "placebo_treatment",
            placebo_pass,
            placebo_ratio,
            0.25,
            f"安慰剂 ATE={placebo_estimate.ate:+.4f}，相对原估计 {placebo_ratio:.3f}",
        ),
        RefutationResult(
            "random_common_cause",
            common_cause_pass,
            change,
            0.10,
            f"注入独立共同原因后相对变化 {change:.3f}",
        ),
        RefutationResult(
            "data_subset",
            subset_pass,
            subset_statistic,
            0.15,
            f"{subsets} 次 80% 子样本重抽样的平均相对变化 {subset_statistic:.3f}",
        ),
    )
