"""Hybrid causal discovery: statistical algorithms, auditable priors, DAG merging."""

from __future__ import annotations

from doflow.discovery.hybrid_merger import (
    SUPPORTED_PROVENANCE,
    CycleError,
    HybridGraph,
    LockedEdge,
    Provenance,
    ProvenanceEdge,
    has_cycle,
    merge,
)
from doflow.discovery.llm_prior import (
    DomainPrior,
    EdgeConstraint,
    PriorExtractionError,
    TierConstraint,
    build_prior_prompt,
    extract_prior,
)
from doflow.discovery.metrics import directed_shd, skeleton_shd, structural_f1
from doflow.discovery.statistical import (
    SUPPORTED_ALGORITHMS,
    Algorithm,
    DiscoveryResult,
    notears,
    run_discovery,
)

__all__ = [
    "SUPPORTED_ALGORITHMS",
    "SUPPORTED_PROVENANCE",
    "Algorithm",
    "CycleError",
    "DiscoveryResult",
    "DomainPrior",
    "EdgeConstraint",
    "HybridGraph",
    "LockedEdge",
    "PriorExtractionError",
    "Provenance",
    "ProvenanceEdge",
    "TierConstraint",
    "build_prior_prompt",
    "directed_shd",
    "extract_prior",
    "has_cycle",
    "merge",
    "notears",
    "run_discovery",
    "skeleton_shd",
    "structural_f1",
]
