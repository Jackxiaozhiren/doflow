"""Statistical causal discovery: PC, GES, DirectLiNGAM and pure-SciPy NOTEARS.

All algorithms are reduced to one canonical representation:

* ``adjacency[i, j] = 1`` means ``i -> j``; CPDAG algorithms leave unoriented
  edges out of ``adjacency`` but keep them in ``skeleton``;
* ``skeleton`` is symmetric and is the correct object for SHD comparison against
  a CPDAG-producing algorithm;
* ``metadata`` records algorithm parameters and diagnostic counts so results are
  auditable rather than opaque.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc as cl_pc
from causallearn.search.FCMBased.lingam.direct_lingam import DirectLiNGAM
from causallearn.search.ScoreBased.GES import ges as cl_ges
from numpy.typing import NDArray
from scipy.linalg import expm
from scipy.optimize import minimize

FloatArray = NDArray[np.float64]

Algorithm = Literal["pc", "ges", "lingam", "notears"]
SUPPORTED_ALGORITHMS: Final[tuple[Algorithm, ...]] = ("pc", "ges", "lingam", "notears")


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Adjacency, skeleton and provenance-neutral metadata for one discovery run."""

    columns: tuple[str, ...]
    adjacency: FloatArray
    skeleton: FloatArray
    algorithm: Algorithm
    metadata: dict[str, Any] = field(default_factory=dict)
    undirected_edges: tuple[tuple[str, str], ...] = ()

    def edges(self) -> tuple[tuple[str, str], ...]:
        sources, targets = np.nonzero(self.adjacency)
        return tuple(
            (self.columns[int(i)], self.columns[int(j)])
            for i, j in zip(sources, targets, strict=True)
        )

    def skeleton_edges(self) -> tuple[tuple[str, str], ...]:
        pairs = []
        for i in range(len(self.columns)):
            for j in range(i + 1, len(self.columns)):
                if self.skeleton[i, j] != 0:
                    pairs.append((self.columns[i], self.columns[j]))
        return tuple(pairs)


def _cpdag_matrices(
    graph: FloatArray, columns: tuple[str, ...]
) -> tuple[FloatArray, FloatArray, tuple[tuple[str, str], ...]]:
    """Convert a causal-learn CPDAG matrix to directed / skeleton / undirected edges.

    causal-learn convention: ``-1`` = tail, ``1`` = arrow, ``0`` = missing,
    ``2`` = circle. A directed edge ``i -> j`` is recorded as ``(i,j)=(-1),(j,i)=(1)``.
    Undirected edges are kept explicitly instead of being silently discarded, so
    priors and manual edits can orient them later and the UI can prompt the user.
    """
    size = graph.shape[0]
    directed = np.zeros((size, size), dtype=np.float64)
    skeleton = np.zeros((size, size), dtype=np.float64)
    undirected: list[tuple[str, str]] = []
    for i in range(size):
        for j in range(i + 1, size):
            first, second = int(graph[i, j]), int(graph[j, i])
            if first == 0 and second == 0:
                continue
            skeleton[i, j] = 1.0
            skeleton[j, i] = 1.0
            if first == -1 and second == 1:
                directed[i, j] = 1.0
            elif first == 1 and second == -1:
                directed[j, i] = 1.0
            else:
                undirected.append((columns[i], columns[j]))
    return directed, skeleton, tuple(undirected)


def _matrix_input(frame: pd.DataFrame) -> FloatArray:
    if frame.empty or frame.shape[1] < 2:
        raise ValueError("discovery requires at least two columns and at least one row")
    numeric = frame.select_dtypes(include=[np.number])
    if numeric.shape[1] != frame.shape[1]:
        raise ValueError("discovery requires all columns to be numeric")
    if numeric.isna().any().any():
        raise ValueError("discovery requires a complete-case numeric frame")
    matrix = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("discovery requires finite values only")
    return matrix


def notears(
    matrix: FloatArray,
    *,
    lambda1: float = 0.02,
    lambda2: float = 0.0,
    threshold: float = 0.15,
    max_outer: int = 30,
    max_inner: int = 600,
    use_mu: bool = True,
    standardize: bool = True,
) -> tuple[FloatArray, dict[str, Any]]:
    """Smooth-ACONOTEARS: L-BFGS-B with an augmented Lagrangian acyclicity penalty.

    The equality constraint ``h(W) = tr(exp(W o W)) - d = 0`` penalises cycles;
    ``rho`` and ``mu`` are increased until ``|h|`` falls below ``1e-8``. ``W[i, j]``
    is the coefficient of ``j -> i``, matching the DirectLiNGAM convention.
    ``standardize=False`` keeps business units intact (see ADR 0003).
    """
    n_rows, n_nodes = matrix.shape
    if standardize:
        scaled = matrix - matrix.mean(axis=0)
        scales = scaled.std(axis=0)
        scaled = scaled / np.where(scales > 0, scales, 1.0)
    else:
        scaled = matrix

    state: dict[str, float] = {"rho": 1e-4, "mu": 0.0}
    weight = np.zeros((n_nodes, n_nodes), dtype=np.float64)

    def objective(flat: FloatArray) -> tuple[float, FloatArray]:
        candidate = flat.reshape(n_nodes, n_nodes)
        np.fill_diagonal(candidate, 0.0)
        residual = scaled - scaled @ candidate
        score = float(
            np.sum(residual**2) / (2.0 * n_rows)
            + lambda1 * np.sum(np.abs(candidate))
            + lambda2 * np.sum(candidate**2)
        )

        exponential = expm(candidate * candidate)
        acyclic = float(np.trace(exponential) - n_nodes)
        gradient_w = (
            -(scaled.T @ residual) / n_rows
            + lambda1 * np.sign(candidate)
            + 2.0 * lambda2 * candidate
        )
        gradient_h = 2.0 * candidate * exponential.T
        penalty_gradient = state["rho"] * acyclic * gradient_h + state["mu"] * gradient_h
        total = gradient_w + penalty_gradient
        penalty = state["rho"] * acyclic * acyclic / 2.0 + state["mu"] * acyclic
        return score + penalty, total.reshape(-1)

    outer_iterations = 0
    final_acyclicity = float("inf")
    for step in range(1, max_outer + 1):
        outer_iterations = step
        result = minimize(
            objective,
            weight.reshape(-1),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-5.0, 5.0)] * (n_nodes * n_nodes),
            options={"maxiter": max_inner, "ftol": 1e-14},
        )
        weight = np.asarray(result.x, dtype=np.float64).reshape(n_nodes, n_nodes)
        np.fill_diagonal(weight, 0.0)
        final_acyclicity = float(np.trace(expm(weight * weight)) - n_nodes)
        if not np.isfinite(final_acyclicity) or abs(final_acyclicity) < 1e-8:
            break
        if use_mu:
            state["mu"] = float(np.clip(state["mu"] + state["rho"] * final_acyclicity, -1e5, 1e5))
        state["rho"] = min(state["rho"] * 2.0, 1e6)

    # W[i, j] != 0 means j -> i, so transpose to obtain the canonical adjacency.
    directed = (np.abs(weight) > threshold).astype(np.float64).T
    metadata: dict[str, Any] = {
        "lambda1": lambda1,
        "lambda2": lambda2,
        "use_mu": use_mu,
        "standardize": standardize,
        "threshold": threshold,
        "outer_iterations": outer_iterations,
        "acyclicity_violation": final_acyclicity,
        "coefficients": {str(i): float(v) for i, v in enumerate(weight.reshape(-1))},
    }
    return directed, metadata


def run_discovery(
    frame: pd.DataFrame,
    algorithm: Algorithm = "pc",
    *,
    alpha: float = 0.05,
    lambda1: float = 0.02,
    lambda2: float = 0.0,
    random_state: int = 0,
    standardize: bool = True,
) -> DiscoveryResult:
    """Run one discovery algorithm on a numeric frame."""
    if algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"unsupported algorithm {algorithm!r}; available: {SUPPORTED_ALGORITHMS}")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    matrix = _matrix_input(frame)
    columns = tuple(str(name) for name in frame.columns)

    if algorithm in ("pc", "ges"):
        if algorithm == "pc":
            graph = np.asarray(cl_pc(matrix, alpha, show_progress=False).G.graph, dtype=np.float64)
        else:
            graph = np.asarray(cl_ges(matrix)["G"].graph, dtype=np.float64)
        directed, skeleton, undirected = _cpdag_matrices(graph, columns)
        metadata: dict[str, Any] = {
            "alpha": alpha,
            "cpdag_undirected_edges": len(undirected),
            "note": "CPDAG：无向边保留在 skeleton 与 undirected_edges 中，不强行定向",
        }
        return DiscoveryResult(columns, directed, skeleton, algorithm, metadata, undirected)

    if algorithm == "lingam":
        model = DirectLiNGAM(random_state=random_state)
        model.fit(matrix)
        coefficients = np.asarray(model.adjacency_matrix_, dtype=np.float64)
        present = (np.abs(coefficients) > 1e-8).astype(np.float64)
        directed = present.T
        skeleton = np.maximum(directed, directed.T)
        return DiscoveryResult(
            columns,
            directed,
            skeleton,
            algorithm,
            {"random_state": random_state, "coefficient_l1": float(np.abs(coefficients).sum())},
        )

    directed, metadata = notears(matrix, lambda1=lambda1, lambda2=lambda2, standardize=standardize)
    skeleton = np.maximum(directed, directed.T)
    return DiscoveryResult(columns, directed, skeleton, algorithm, metadata)
