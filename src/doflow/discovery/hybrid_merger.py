"""Hybrid merger: statistical skeleton + auditable priors + user locks.

Precedence is ``user_locked > llm_prior > statistical``. Every retained edge carries
a provenance label, and every rejected edge carries a machine-readable reason.
Cycle detection uses Kahn topological sorting, O(V + E) per candidate edge.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from doflow.discovery.llm_prior import DomainPrior
from doflow.discovery.statistical import DiscoveryResult

FloatArray = NDArray[np.float64]
Provenance = Literal["statistical", "llm_prior", "user_locked"]
SUPPORTED_PROVENANCE: Final[tuple[Provenance, ...]] = (
    "statistical",
    "llm_prior",
    "user_locked",
)


class CycleError(ValueError):
    """Raised when a user-locked edge would make the merged graph cyclic."""


@dataclass(frozen=True, slots=True)
class ProvenanceEdge:
    source: str
    target: str
    provenance: Provenance
    rationale: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.target)


@dataclass(frozen=True, slots=True)
class LockedEdge:
    source: str
    target: str
    rationale: str = "人工锁定"


@dataclass(frozen=True, slots=True)
class HybridGraph:
    nodes: tuple[str, ...]
    edges: tuple[ProvenanceEdge, ...]
    rejected: tuple[tuple[ProvenanceEdge, str], ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)
    undirected_edges: tuple[tuple[str, str], ...] = ()

    def adjacency(self) -> FloatArray:
        position = {node: index for index, node in enumerate(self.nodes)}
        matrix = np.zeros((len(self.nodes), len(self.nodes)), dtype=np.float64)
        for edge in self.edges:
            matrix[position[edge.source], position[edge.target]] = 1.0
        return matrix

    def provenance_of(self, source: str, target: str) -> Provenance | None:
        for edge in self.edges:
            if edge.source == source and edge.target == target:
                return edge.provenance
        return None


def has_cycle(nodes: tuple[str, ...], edges: tuple[tuple[str, str], ...]) -> bool:
    """Kahn topological sort; returns True if the directed graph contains a cycle."""
    outgoing: dict[str, list[str]] = {node: [] for node in nodes}
    indegree: dict[str, int] = {node: 0 for node in nodes}
    for source, target in edges:
        if source not in indegree or target not in indegree:
            raise ValueError(f"edge ({source}, {target}) references an unknown node")
        outgoing[source].append(target)
        indegree[target] += 1

    queue = deque(node for node in nodes if indegree[node] == 0)
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for child in outgoing[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    return visited != len(nodes)


def _creates_cycle(
    nodes: tuple[str, ...],
    kept: list[ProvenanceEdge],
    source: str,
    target: str,
) -> bool:
    candidate = (*tuple(edge.key for edge in kept), (source, target))
    return has_cycle(nodes, candidate)


def _discard_undirected(undirected: list[tuple[str, str]], source: str, target: str) -> None:
    """Remove the unordered pair once a direction has been committed."""
    pair = frozenset((source, target))
    undirected[:] = [item for item in undirected if frozenset(item) != pair]


def _install_locks(
    nodes: tuple[str, ...],
    locked_edges: tuple[LockedEdge, ...],
    kept: list[ProvenanceEdge],
    undirected: list[tuple[str, str]],
) -> None:
    """Install explicit user locks first; a hostile lock is a fatal error."""
    for lock in locked_edges:
        if _creates_cycle(nodes, kept, lock.source, lock.target):
            message = f"locked edge {lock.source} -> {lock.target} would create a cycle"
            raise CycleError(f"{message}; refusing to merge")
        kept.append(ProvenanceEdge(lock.source, lock.target, "user_locked", lock.rationale))
        _discard_undirected(undirected, lock.source, lock.target)


def _merge_statistical(
    nodes: tuple[str, ...],
    statistical: DiscoveryResult,
    *,
    prior: DomainPrior,
    locked_keys: set[tuple[str, str]],
    kept: list[ProvenanceEdge],
    rejected: list[tuple[ProvenanceEdge, str]],
) -> None:
    forbidden = {(edge.source, edge.target) for edge in prior.forbidden_edges}
    tiers = {item.node: item.tier for item in prior.temporal_tiers}
    sources, targets = np.nonzero(statistical.adjacency)

    for i, j in zip(sources, targets, strict=True):
        source, target = nodes[int(i)], nodes[int(j)]
        key = (source, target)
        if key in locked_keys:
            continue
        edge = ProvenanceEdge(source, target, "statistical", "统计发现边")
        if key in forbidden:
            rejected.append((edge, "forbidden_by_llm_prior"))
            continue
        if source in tiers and target in tiers and tiers[source] > tiers[target]:
            rejected.append((edge, "violates_temporal_tier"))
            continue
        if _creates_cycle(nodes, kept, source, target):
            rejected.append((edge, "would_create_cycle"))
            continue
        kept.append(edge)


def _add_required(
    nodes: tuple[str, ...],
    prior: DomainPrior,
    *,
    locked_keys: set[tuple[str, str]],
    kept: list[ProvenanceEdge],
    rejected: list[tuple[ProvenanceEdge, str]],
    undirected: list[tuple[str, str]],
) -> None:
    kept_keys = {edge.key for edge in kept}
    for constraint in prior.required_edges:
        key = (constraint.source, constraint.target)
        if key in kept_keys or key in locked_keys:
            _discard_undirected(undirected, constraint.source, constraint.target)
            continue
        edge = ProvenanceEdge(
            constraint.source, constraint.target, "llm_prior", constraint.rationale
        )
        if _creates_cycle(nodes, kept, constraint.source, constraint.target):
            rejected.append((edge, "would_create_cycle"))
            _discard_undirected(undirected, constraint.source, constraint.target)
            continue
        kept.append(edge)
        kept_keys.add(key)
        _discard_undirected(undirected, constraint.source, constraint.target)


def _orient_by_tiers(
    nodes: tuple[str, ...],
    prior: DomainPrior,
    kept: list[ProvenanceEdge],
    rejected: list[tuple[ProvenanceEdge, str]],
    undirected: list[tuple[str, str]],
) -> None:
    """Give CPDAG undirected edges a direction when temporal tiers decide it."""
    for source, target in list(undirected):
        first, second = prior.tier_of(source), prior.tier_of(target)
        if first is None or second is None or first == second:
            continue
        parent, child = (source, target) if first < second else (target, source)
        rationale = (
            f"temporal_tiers: {parent}(tier={min(first, second)}) "
            f"< {child}(tier={max(first, second)})"
        )
        edge = ProvenanceEdge(parent, child, "llm_prior", rationale)
        if prior.is_forbidden(parent, child):
            rejected.append((edge, "forbidden_by_llm_prior"))
            _discard_undirected(undirected, parent, child)
            continue
        if _creates_cycle(nodes, kept, parent, child):
            rejected.append((edge, "would_create_cycle"))
            _discard_undirected(undirected, parent, child)
            continue
        kept.append(edge)
        _discard_undirected(undirected, parent, child)


def merge(
    statistical: DiscoveryResult,
    prior: DomainPrior,
    locked_edges: tuple[LockedEdge, ...] = (),
) -> HybridGraph:
    """Merge discovery output with priors and locks, rejecting every cycle."""
    nodes = statistical.columns
    known_nodes = set(nodes)
    for lock in locked_edges:
        if lock.source not in known_nodes or lock.target not in known_nodes:
            raise ValueError(f"locked edge references an unknown node: {lock}")
        if lock.source == lock.target:
            raise ValueError(f"self-loop cannot be locked: {lock.source}")

    kept: list[ProvenanceEdge] = []
    rejected: list[tuple[ProvenanceEdge, str]] = []
    locked_keys = {(lock.source, lock.target) for lock in locked_edges}
    remaining_undirected = list(statistical.undirected_edges)
    original_undirected = len(remaining_undirected)

    _install_locks(nodes, locked_edges, kept, remaining_undirected)
    _merge_statistical(
        nodes,
        statistical,
        prior=prior,
        locked_keys=locked_keys,
        kept=kept,
        rejected=rejected,
    )
    _add_required(
        nodes,
        prior,
        locked_keys=locked_keys,
        kept=kept,
        rejected=rejected,
        undirected=remaining_undirected,
    )
    _orient_by_tiers(nodes, prior, kept, rejected, remaining_undirected)

    metadata: dict[str, object] = {
        "locked": len(locked_edges),
        "statistical": sum(1 for edge in kept if edge.provenance == "statistical"),
        "llm_prior": sum(1 for edge in kept if edge.provenance == "llm_prior"),
        "rejected": len(rejected),
        "cpdag_undirected_skipped": original_undirected,
        "undirected_resolved": original_undirected - len(remaining_undirected),
        "undirected_remaining": len(remaining_undirected),
        "is_dag": not has_cycle(nodes, tuple(edge.key for edge in kept)),
    }
    return HybridGraph(
        nodes,
        tuple(kept),
        tuple(rejected),
        metadata,
        tuple(remaining_undirected),
    )
