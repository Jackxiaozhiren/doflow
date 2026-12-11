"""Academic metrics for DoFlow benchmarks: structure, effects and runtime."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from doflow.discovery.metrics import directed_shd, skeleton_shd, structural_f1


@dataclass(frozen=True, slots=True)
class Metrics:
    skeleton_shd: int
    directed_shd: int
    structural_f1: float
    ate_abs_error: float
    ci95_coverage: float
    pehe: float
    uplift_spearman: float
    rv_q1: float
    runtime_sec: float


@dataclass(frozen=True, slots=True)
class EffectValues:
    ate: float
    ci_low: float
    ci_high: float
    cate: np.ndarray


def structure_metrics(estimated: np.ndarray, truth: np.ndarray) -> tuple[int, int, float]:
    """Return (skeleton SHD, directed SHD, structural F1)."""
    return (
        skeleton_shd(estimated, truth),
        directed_shd(estimated, truth),
        structural_f1(estimated, truth),
    )


def ate_abs_error(estimated: float, truth: float) -> float:
    return float(abs(float(estimated) - float(truth)))


def ci95_coverage(covered: int, total: int) -> float:
    if total <= 0:
        raise ValueError("coverage requires at least one trial")
    return float(covered) / float(total)


def pehe(estimated_cate: np.ndarray, true_cate: np.ndarray) -> float:
    predicted = np.asarray(estimated_cate, dtype=np.float64).reshape(-1)
    actual = np.asarray(true_cate, dtype=np.float64).reshape(-1)
    if predicted.shape != actual.shape:
        raise ValueError("CATE arrays must have identical shapes")
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


def uplift_spearman(estimated_cate: np.ndarray, true_cate: np.ndarray) -> float:
    predicted = np.asarray(estimated_cate, dtype=np.float64).reshape(-1)
    actual = np.asarray(true_cate, dtype=np.float64).reshape(-1)
    if predicted.shape != actual.shape or predicted.size < 2:
        raise ValueError("uplift ranking requires at least two aligned CATE values")
    if np.allclose(predicted, predicted[0]) or np.allclose(actual, actual[0]):
        return 0.0
    return float(spearmanr(predicted, actual).statistic)


def timed(func: Callable[[], Any]) -> tuple[Any, float]:
    """Run a callable and return (result, wall-clock seconds)."""
    started = time.perf_counter()
    result = func()
    return result, time.perf_counter() - started
