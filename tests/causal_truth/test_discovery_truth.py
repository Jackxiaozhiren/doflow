"""Discovery truth gates: real SHD / structural-F1 on known DAGs."""

from __future__ import annotations

import numpy as np
import pytest

from doflow.dgp.synthetic import CausalDAGDataset, linear_confounded, lingam_non_gaussian
from doflow.discovery.hybrid_merger import has_cycle, merge
from doflow.discovery.llm_prior import DomainPrior, EdgeConstraint
from doflow.discovery.metrics import directed_shd, skeleton_shd, structural_f1
from doflow.discovery.statistical import SUPPORTED_ALGORITHMS, DiscoveryResult, run_discovery

LINEAR = linear_confounded(n=4000, seed=7)
LINEAR_DAG = CausalDAGDataset(
    frame=LINEAR.frame[["c1", "c2", "treatment", "outcome"]],
    true_edges=LINEAR.true_edges,
    coefficients={},
    noise_family="gaussian",
    seed=7,
)
LINGAM_DAG = lingam_non_gaussian(n=4000, seed=7)


@pytest.mark.parametrize("algorithm", ["pc", "ges"])
def test_cpdag_algorithms_recover_linear_skeleton(algorithm: str) -> None:
    result = run_discovery(LINEAR_DAG.frame, algorithm)  # type: ignore[arg-type]
    shd = skeleton_shd(result.skeleton, LINEAR_DAG.skeleton_matrix())
    assert shd <= 1
    assert len(result.skeleton_edges()) >= 4
    assert result.metadata["note"].startswith("CPDAG")


@pytest.mark.parametrize("algorithm", ["pc", "ges"])
def test_cpdag_algorithms_recover_identifiable_non_gaussian_dag(algorithm: str) -> None:
    result = run_discovery(LINGAM_DAG.frame, algorithm)  # type: ignore[arg-type]
    assert skeleton_shd(result.skeleton, LINGAM_DAG.skeleton_matrix()) == 0


def test_direct_lingam_recovers_non_gaussian_dag_exactly() -> None:
    result = run_discovery(LINGAM_DAG.frame, "lingam")
    assert skeleton_shd(result.skeleton, LINGAM_DAG.skeleton_matrix()) == 0
    assert structural_f1(result.adjacency, LINGAM_DAG.adjacency_matrix()) == pytest.approx(1.0)
    assert set(result.edges()) == set(LINGAM_DAG.true_edges)


def test_direct_lingam_is_not_claimed_identifiable_on_gaussian_data() -> None:
    result = run_discovery(LINEAR_DAG.frame, "lingam")
    # Gaussian noise makes the LiNGAM ordering non-identifiable; we quantify the
    # resulting error instead of hiding it.
    assert skeleton_shd(result.skeleton, LINEAR_DAG.skeleton_matrix()) <= 1


@pytest.mark.parametrize("dag", [LINEAR_DAG, LINGAM_DAG], ids=["linear", "non_gaussian"])
def test_notears_returns_an_acyclic_graph_with_bounded_shd(dag: CausalDAGDataset) -> None:
    result = run_discovery(dag.frame, "notears")
    shd = skeleton_shd(result.skeleton, dag.skeleton_matrix())
    assert shd <= 2
    assert not has_cycle(dag.nodes, result.edges())
    assert abs(result.metadata["acyclicity_violation"]) < 1e-2
    assert result.metadata["use_mu"] is True


def test_prior_injection_strictly_reduces_shd_on_real_discovery_output() -> None:
    """Simulate a small-sample miss by deleting one recovered edge, then repair it."""
    result = run_discovery(LINGAM_DAG.frame, "lingam")
    degraded = result.adjacency.copy()
    degraded[0, 2] = 0.0  # x0 -> x2 was missed
    statistical = DiscoveryResult(
        result.columns,
        degraded,
        np.maximum(degraded, degraded.T),
        "lingam",
        {},
    )
    prior = DomainPrior(
        required_edges=[
            EdgeConstraint(source="x0", target="x2", rationale="价格层级先于转化结果变量")
        ]
    )

    merged = merge(statistical, prior)
    before = skeleton_shd(statistical.skeleton, LINGAM_DAG.skeleton_matrix())
    after = skeleton_shd(
        np.maximum(merged.adjacency(), merged.adjacency().T),
        LINGAM_DAG.skeleton_matrix(),
    )

    assert before == 1
    assert after == 0
    assert merged.provenance_of("x0", "x2") == "llm_prior"


def test_all_algorithms_share_the_same_contract() -> None:
    for algorithm in SUPPORTED_ALGORITHMS:
        result = run_discovery(LINEAR_DAG.frame, algorithm)
        assert result.columns == LINEAR_DAG.nodes
        assert result.adjacency.shape == (4, 4)
        assert np.array_equal(result.skeleton, result.skeleton.T)
        assert result.algorithm == algorithm


@pytest.mark.parametrize(
    ("frame", "kwargs", "message"),
    [
        (LINEAR_DAG.frame, {"algorithm": "unknown"}, "unsupported algorithm"),
        (LINEAR_DAG.frame, {"alpha": 0.0}, "alpha must be"),
        (LINEAR_DAG.frame.assign(c1="text"), {}, "numeric"),
        (LINEAR_DAG.frame.assign(c1=np.nan), {}, "complete-case"),
        (LINEAR_DAG.frame[["c1"]], {}, "at least two columns"),
    ],
)
def test_discovery_rejects_invalid_inputs(frame, kwargs, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        run_discovery(frame, **kwargs)


def test_directed_shd_counts_insertions_deletions_and_reversals() -> None:
    truth = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    assert directed_shd(truth, truth) == 0

    deletion = truth.copy()
    deletion[0, 1] = 0.0
    assert directed_shd(deletion, truth) == 1

    insertion = truth.copy()
    insertion[2, 0] = 1.0
    assert directed_shd(insertion, truth) == 1

    reversal = truth.copy()
    reversal[0, 1], reversal[1, 0] = 0.0, 1.0
    assert directed_shd(reversal, truth) == 1
    assert skeleton_shd(reversal, truth) == 0  # skeleton ignores direction
    assert directed_shd(np.eye(3), truth) > 0  # diagonal errors are counted


@pytest.mark.parametrize("algorithm", ["pc", "ges"])
def test_cpdag_partitions_skeleton_into_directed_and_undirected(algorithm: str) -> None:
    result = run_discovery(LINEAR_DAG.frame, algorithm)  # type: ignore[arg-type]
    directed_pairs = {frozenset(edge) for edge in result.edges()}
    undirected_pairs = {frozenset(edge) for edge in result.undirected_edges}
    skeleton_pairs = {frozenset(edge) for edge in result.skeleton_edges()}
    assert directed_pairs.isdisjoint(undirected_pairs)
    assert directed_pairs | undirected_pairs == skeleton_pairs
    assert result.metadata["cpdag_undirected_edges"] == len(result.undirected_edges)


def test_notears_standardize_switch_is_explicit_and_recorded() -> None:
    frame = LINEAR_DAG.frame
    standardized = run_discovery(frame, "notears", standardize=True)
    raw_units = run_discovery(frame, "notears", standardize=False)
    assert standardized.metadata["standardize"] is True
    assert raw_units.metadata["standardize"] is False
    assert not np.array_equal(standardized.adjacency, raw_units.adjacency)


def test_structural_f1_handles_disjoint_nonempty_graphs() -> None:
    size = 3
    predicted = np.zeros((size, size), dtype=np.float64)
    truth = np.zeros((size, size), dtype=np.float64)
    predicted[0, 1] = 1.0
    truth[1, 2] = 1.0
    assert structural_f1(predicted, truth) == 0.0
