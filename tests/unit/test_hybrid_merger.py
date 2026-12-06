"""Hybrid merger: provenance, precedence, and hard cycle rejection."""

from __future__ import annotations

import numpy as np
import pytest

from doflow.discovery.hybrid_merger import (
    CycleError,
    LockedEdge,
    has_cycle,
    merge,
)
from doflow.discovery.llm_prior import DomainPrior, EdgeConstraint, TierConstraint
from doflow.discovery.statistical import DiscoveryResult

COLUMNS = ("a", "b", "c")


def make_result(edges: tuple[tuple[str, str], ...], *, undirected: int = 0) -> DiscoveryResult:
    position = {node: index for index, node in enumerate(COLUMNS)}
    adjacency = np.zeros((3, 3), dtype=np.float64)
    for source, target in edges:
        adjacency[position[source], position[target]] = 1.0
    return DiscoveryResult(
        COLUMNS,
        adjacency,
        np.maximum(adjacency, adjacency.T),
        "pc",
        {"cpdag_undirected_edges": undirected},
    )


def constraint(source: str, target: str) -> EdgeConstraint:
    return EdgeConstraint(source=source, target=target, rationale="业务上该方向成立")


def test_required_prior_edge_strictly_reduces_shd() -> None:
    truth = {("a", "b"), ("b", "c")}
    statistical = make_result((("a", "b"),))
    prior = DomainPrior(required_edges=[constraint("b", "c")])

    before = set(statistical.edges())
    graph = merge(statistical, prior)

    assert len(truth - before) == 1
    assert {(edge.source, edge.target) for edge in graph.edges} == truth
    assert graph.provenance_of("a", "b") == "statistical"
    assert graph.provenance_of("b", "c") == "llm_prior"
    assert not has_cycle(COLUMNS, tuple(edge.key for edge in graph.edges))


def test_forbidden_edge_is_removed_with_machine_readable_reason() -> None:
    graph = merge(
        make_result((("a", "b"), ("c", "a"))),
        DomainPrior(forbidden_edges=[constraint("c", "a")]),
    )
    assert {(edge.source, edge.target) for edge in graph.edges} == {("a", "b")}
    assert graph.rejected[0][1] == "forbidden_by_llm_prior"


def test_temporal_tier_reversals_are_rejected() -> None:
    prior = DomainPrior(
        temporal_tiers=[
            TierConstraint(node="a", tier=0, rationale="该节点在时间顺序上发生最早"),
            TierConstraint(node="b", tier=2, rationale="该节点在时间顺序上发生最晚"),
        ]
    )
    graph = merge(make_result((("b", "a"),)), prior)
    assert graph.edges == ()
    assert graph.rejected[0][1] == "violates_temporal_tier"


def test_user_lock_overrides_a_forbidden_prior() -> None:
    prior = DomainPrior(forbidden_edges=[constraint("a", "b")])
    graph = merge(make_result(()), prior, (LockedEdge("a", "b", "人工确认该方向"),))
    assert graph.provenance_of("a", "b") == "user_locked"
    assert graph.metadata["locked"] == 1


def test_hostile_user_lock_raises_cycle_error() -> None:
    with pytest.raises(CycleError, match="would create a cycle"):
        merge(
            make_result(()),
            DomainPrior(),
            (LockedEdge("a", "b"), LockedEdge("b", "a")),
        )


def test_statistical_cycle_is_rejected_without_aborting_the_merge() -> None:
    graph = merge(make_result((("a", "b"), ("b", "a"))), DomainPrior())
    assert len(graph.edges) == 1
    assert graph.rejected[0][1] == "would_create_cycle"
    assert graph.metadata["is_dag"] is True


def test_unknown_lock_node_fails_fast() -> None:
    with pytest.raises(ValueError, match="unknown node"):
        merge(make_result(()), DomainPrior(), (LockedEdge("ghost", "a"),))


def test_metadata_records_undirected_edges_left_unoriented() -> None:
    graph = merge(make_result((("a", "b"),), undirected=3), DomainPrior())
    assert graph.metadata["cpdag_undirected_skipped"] == 3
    assert graph.metadata["statistical"] == 1
    assert graph.adjacency().shape == (3, 3)


def test_has_cycle_directly() -> None:
    assert not has_cycle(("a", "b", "c"), (("a", "b"), ("b", "c")))
    assert has_cycle(("a", "b"), (("a", "b"), ("b", "a")))
    with pytest.raises(ValueError, match="unknown node"):
        has_cycle(("a", "b"), (("a", "ghost"),))
