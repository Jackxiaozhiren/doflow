"""Graph-based causal identification via DoWhy.

Only the identification step is delegated to DoWhy; effect estimation deliberately
uses the EconML wrappers in :mod:`doflow.inference.estimators` so every phase of the
pipeline can be validated against its own ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from dowhy import CausalModel

from doflow.discovery.hybrid_merger import HybridGraph


@dataclass(frozen=True, slots=True)
class IdentificationResult:
    identifiable: bool
    estimand_type: str
    adjustment_set: tuple[str, ...]
    reason: str
    graph: str


def _graph_string(graph: HybridGraph) -> str:
    isolated = "; ".join(node for node in graph.nodes)
    edges = "; ".join(f"{edge.source} -> {edge.target}" for edge in graph.edges)
    body = "; ".join(part for part in (isolated, edges) if part)
    return f"digraph {{ {body}; }}"


def identify_effect(
    frame: pd.DataFrame,
    graph: HybridGraph,
    treatment: str,
    outcome: str,
) -> IdentificationResult:
    """Find a minimal backdoor adjustment set; report unidentifiability explicitly."""
    for column in (treatment, outcome):
        if column not in frame.columns:
            raise ValueError(f"column {column!r} missing from frame")
    graph_text = _graph_string(graph)

    model = CausalModel(data=frame, treatment=treatment, outcome=outcome, graph=graph_text)
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    identifiable = type(estimand).__name__ == "IdentifiedEstimand"
    adjustment = tuple(estimand.get_adjustment_set() or []) if identifiable else ()

    return IdentificationResult(
        identifiable=identifiable,
        estimand_type=type(estimand).__name__,
        adjustment_set=adjustment,
        reason=str(estimand)[:400],
        graph=graph_text,
    )
