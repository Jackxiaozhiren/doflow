"""Shared end-to-end analysis pipeline used by the REST API and the CLI.

The same function backs both entry points so the API and the command line cannot
drift into producing different numbers from the same data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from doflow.discovery.hybrid_merger import HybridGraph, merge
from doflow.discovery.llm_prior import DomainPrior
from doflow.discovery.statistical import run_discovery
from doflow.inference.counterfactual import dose_response_grid
from doflow.inference.estimators import (
    EffectEstimate,
    EstimatorMethod,
    Nuisance,
    TreatmentFeaturizer,
    estimate_effect,
)
from doflow.inference.identification import IdentificationResult, identify_effect
from doflow.refutation.gates import RefutationResult, run_refutations
from doflow.refutation.scorecard import DecisionBrief, Scorecard, build_scorecard
from doflow.refutation.sensitivity import (
    LinearAdjustmentFit,
    RobustnessValues,
    fit_linear_adjustment,
    robustness_values,
    sensitivity_grid,
    sensitivity_surface,
)


@dataclass(slots=True)
class AnalysisBundle:
    """Serializable summary plus the live estimator used for What-If queries."""

    result: dict[str, Any]
    estimate: EffectEstimate
    brief: DecisionBrief
    graph: HybridGraph
    identification: IdentificationResult
    gates: tuple[RefutationResult, ...]
    robustness: RobustnessValues
    scorecard: Scorecard
    fit: LinearAdjustmentFit


def _encode(frame: pd.DataFrame) -> pd.DataFrame:
    encoded = frame.copy()
    for column in encoded.columns:
        if not pd.api.types.is_numeric_dtype(encoded[column]):
            encoded[column] = pd.factorize(encoded[column])[0].astype(np.float64)
    return encoded


def _as_float(value: float) -> float:
    return round(float(value), 6)


def run_analysis(
    frame: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    covariates: tuple[str, ...] = (),
    effect_modifiers: tuple[str, ...] = (),
    method: EstimatorMethod = "linear_dml",
    nuisance: Nuisance = "linear",
    treatment_featurizer: TreatmentFeaturizer = "none",
    doses: tuple[float, ...] = (),
    baseline_dose: float = 0.0,
    scenario: str = "custom",
    decision: str = "基于当前数据与先验的综合判断",
    alpha: float = 0.05,
    random_state: int = 7,
    subsets: int = 5,
) -> AnalysisBundle:
    """Run discovery → identification → estimation → refutation → sensitivity."""
    for column in (treatment, outcome, *covariates, *effect_modifiers):
        if column not in frame.columns:
            raise ValueError(f"column {column!r} missing from frame")
    if frame[[treatment, outcome, *covariates, *effect_modifiers]].isna().any().any():
        raise ValueError("analysis requires complete cases")

    encoded = _encode(frame)
    selected = list(dict.fromkeys([treatment, outcome, *covariates, *effect_modifiers]))
    discovery = run_discovery(encoded[selected], "pc", alpha=alpha)
    graph = merge(discovery, DomainPrior())
    identification = identify_effect(frame, graph, treatment, outcome)

    estimate = estimate_effect(
        encoded,
        treatment=treatment,
        outcome=outcome,
        covariates=covariates,
        effect_modifiers=effect_modifiers,
        method=method,
        nuisance=nuisance,
        treatment_featurizer=treatment_featurizer,
        alpha=alpha,
        random_state=random_state,
    )

    def estimate_fn(sample: pd.DataFrame) -> EffectEstimate:
        return estimate_effect(
            _encode(sample),
            treatment=treatment,
            outcome=outcome,
            covariates=covariates,
            effect_modifiers=effect_modifiers,
            method=method,
            nuisance=nuisance,
            treatment_featurizer=treatment_featurizer,
            alpha=alpha,
            random_state=random_state,
        )

    gates = run_refutations(
        encoded,
        estimate_fn,
        treatment=treatment,
        reference=estimate.ate,
        random_state=random_state,
        subsets=subsets,
    )
    fit = fit_linear_adjustment(
        encoded, treatment=treatment, outcome=outcome, covariates=covariates
    )
    rv = robustness_values(fit, q=1.0, alpha=1.0)
    rv_alpha = robustness_values(fit, q=1.0, alpha=0.05)
    r2_dz_values = tuple(np.linspace(0.0, 0.95, 11))
    r2_yz_values = tuple(np.linspace(0.0, 1.0, 11))
    contour = sensitivity_grid(fit, r2_dz_values=tuple(np.linspace(0.0, 0.95, 16)))
    surface = sensitivity_surface(fit, r2_dz_values=r2_dz_values, r2_yz_values=r2_yz_values)
    scorecard = build_scorecard(gates, rv_alpha, identifiable=identification.identifiable)

    grid = dose_response_grid(estimate, baseline_dose=baseline_dose, doses=doses, alpha=alpha)
    dose_rows = tuple((point.dose, point.effect, point.ci_low, point.ci_high) for point in grid)

    brief = DecisionBrief(
        scenario=scenario,
        decision=decision,
        graph_edges=tuple((edge.source, edge.target, edge.provenance) for edge in graph.edges),
        treatment=treatment,
        outcome=outcome,
        method=method,
        ate=estimate.ate,
        ci_low=estimate.ci_low,
        ci_high=estimate.ci_high,
        doses=dose_rows,
        refutations=gates,
        robustness=rv_alpha,
        scorecard=scorecard,
    )

    result: dict[str, Any] = {
        "scenario": scenario,
        "rows": len(frame),
        "graph": {
            "edges": [
                {"source": edge.source, "target": edge.target, "provenance": edge.provenance}
                for edge in graph.edges
            ],
            "undirected_edges": [list(pair) for pair in graph.undirected_edges],
        },
        "identification": {
            "identifiable": identification.identifiable,
            "adjustment_set": list(identification.adjustment_set),
        },
        "estimate": {
            "method": method,
            "ate": _as_float(estimate.ate),
            "ci_low": _as_float(estimate.ci_low),
            "ci_high": _as_float(estimate.ci_high),
        },
        "whatif": [
            {
                "dose": _as_float(point.dose),
                "effect": _as_float(point.effect),
                "ci_low": _as_float(point.ci_low),
                "ci_high": _as_float(point.ci_high),
            }
            for point in grid
        ],
        "refutations": [
            {
                "name": gate.name,
                "passed": gate.passed,
                "statistic": _as_float(gate.statistic),
                "threshold": _as_float(gate.threshold),
                "detail": gate.detail,
            }
            for gate in gates
        ],
        "sensitivity": {
            "rv_q": _as_float(rv.rv_q),
            "rv_q_alpha": _as_float(rv_alpha.rv_q_alpha),
            "partial_r2_treatment": _as_float(fit.partial_r2_treatment),
            "contour": [
                {
                    "r2_dz": _as_float(point.r2_dz),
                    "r2_yz": _as_float(point.r2_yz),
                }
                for point in contour
            ],
            "surface": {
                "r2_dz": [_as_float(value) for value in r2_dz_values],
                "r2_yz": [_as_float(value) for value in r2_yz_values],
                "adjusted_t": [[_as_float(point.adjusted_t) for point in row] for row in surface],
            },
        },
        "scorecard": {"rating": scorecard.rating, "reasons": list(scorecard.reasons)},
    }
    return AnalysisBundle(
        result, estimate, brief, graph, identification, gates, rv_alpha, scorecard, fit
    )
