"""Synthetic data generators with exact analytic ground truth.

Every generator returns a :class:`SyntheticDataset` that couples the sampled data
with its structural truth: DAG edges, population average treatment effect (ATE),
and the per-row individual treatment effect (CATE). Ground truth is always derived
from the structural equations themselves, never from an estimator.

Semantic contract:

* ``cate`` — per-row structural individual treatment effect: the potential-outcome
  difference ``Y(1) - Y(0)`` for cross-sectional designs; the *realized* effect
  ``tau * D`` for panel / synthetic-control designs (0 on untreated rows).
* ``ate`` — the exact average structural effect **on the generated sample**, i.e.
  ``mean(cate)`` for cross-sectional designs and the constant ATT for panel designs.
  Where a closed-form population ATE exists it is additionally exposed as
  ``meta["population_ate"]``; the finite-sample mean differs from it by Monte Carlo
  error only.

All generators are reproducible for a fixed ``seed`` and never touch the global
NumPy random state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

import networkx as nx
import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

DEFAULT_SEED: Final[int] = 20261206


@dataclass(frozen=True, slots=True)
class SyntheticDataset:
    """Sampled data plus the structural truth that produced it."""

    frame: pd.DataFrame
    treatment: str
    outcome: str
    covariates: tuple[str, ...]
    true_edges: tuple[tuple[str, str], ...]
    ate: float
    cate: FloatArray
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n_rows = len(self.frame)
        if self.cate.shape != (n_rows,):
            raise ValueError(f"cate must have shape ({n_rows},), got {self.cate.shape}")
        for name in (self.treatment, self.outcome, *self.covariates):
            if name not in self.frame.columns:
                raise ValueError(f"column {name!r} missing from frame")

    @property
    def n_rows(self) -> int:
        return len(self.frame)

    @property
    def nodes(self) -> tuple[str, ...]:
        """All structural nodes, ordered so that parents precede children."""
        seen: list[str] = []
        for parent, child in self.true_edges:
            for node in (parent, child):
                if node not in seen:
                    seen.append(node)
        return tuple(seen)

    def adjacency(self) -> dict[str, tuple[str, ...]]:
        """Map each node to the ordered tuple of its children."""
        children: dict[str, list[str]] = {node: [] for node in self.nodes}
        for parent, child in self.true_edges:
            children[parent].append(child)
        return {node: tuple(sorted(kids)) for node, kids in children.items()}

    def to_digraph(self) -> nx.DiGraph[str]:
        graph: nx.DiGraph[str] = nx.DiGraph()
        graph.add_edges_from(self.true_edges)
        return graph

    def is_dag(self) -> bool:
        return bool(nx.is_directed_acyclic_graph(self.to_digraph()))


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------------------
# Linear structural-equation-moments helpers (used to derive exact analytic estimands)
# --------------------------------------------------------------------------------------


def sem_covariance(
    structural: dict[str, dict[str, float]],
    noise_var: dict[str, float],
    order: tuple[str, ...],
) -> FloatArray:
    """Exact covariance of a linear Gaussian SEM.

    ``structural[child][parent] = coefficient``; each endogenous node has an
    independent Gaussian error with variance ``noise_var[node]``. Returns the
    population covariance matrix ordered by ``order``.
    """
    size = len(order)
    position = {name: index for index, name in enumerate(order)}
    coefficients = np.zeros((size, size), dtype=np.float64)
    for child, parents in structural.items():
        for parent, coef in parents.items():
            coefficients[position[child], position[parent]] = coef

    noise = np.diag(np.array([noise_var[name] for name in order], dtype=np.float64))
    inverse = np.linalg.inv(np.eye(size) - coefficients)
    covariance: FloatArray = inverse @ noise @ inverse.T
    return covariance


def ols_plim(
    covariance: FloatArray, order: tuple[str, ...], target: str, regressors: tuple[str, ...]
) -> float:
    """Probability limit of the first regressor's OLS coefficient.

    Regresses ``target`` on ``regressors`` (+ intercept) using population moments,
    and returns the coefficient attached to ``regressors[0]``.
    """
    position = {name: index for index, name in enumerate(order)}
    rows = [position[name] for name in regressors]
    block = covariance[np.ix_(rows, rows)]
    cross = covariance[rows, position[target]]
    coefficients = np.linalg.solve(block, cross)
    return float(coefficients[0])


# --------------------------------------------------------------------------------------
# 1. Linearly confounded cross-section (fully observed adjustment set)
# --------------------------------------------------------------------------------------


def linear_confounded(
    *,
    n: int = 8000,
    seed: int = DEFAULT_SEED,
    effect: float = 2.0,
    confounder_strength: float = 1.2,
) -> SyntheticDataset:
    """``C1, C2 -> T -> Y`` with observed confounding on both sides.

    ``true ATE == effect`` exactly; backdoor adjustment on ``(C1, C2)`` is unbiased.
    """
    rng = _rng(seed)

    c1 = rng.normal(size=n)
    c2 = rng.normal(size=n)
    treatment = 0.7 * c1 + 0.3 * c2 + rng.normal(scale=1.0, size=n)
    outcome = (
        effect * treatment + confounder_strength * c1 - 0.6 * c2 + rng.normal(scale=1.0, size=n)
    )

    frame = pd.DataFrame({"c1": c1, "c2": c2, "treatment": treatment, "outcome": outcome})
    edges = (
        ("c1", "treatment"),
        ("c2", "treatment"),
        ("treatment", "outcome"),
        ("c1", "outcome"),
        ("c2", "outcome"),
    )
    covariance = sem_covariance(
        {
            "treatment": {"c1": 0.7, "c2": 0.3},
            "outcome": {"treatment": effect, "c1": confounder_strength, "c2": -0.6},
        },
        {"c1": 1.0, "c2": 1.0, "treatment": 1.0, "outcome": 1.0},
        ("c1", "c2", "treatment", "outcome"),
    )
    naive_plim = ols_plim(
        covariance, ("c1", "c2", "treatment", "outcome"), "outcome", ("treatment",)
    )
    return SyntheticDataset(
        frame=frame,
        treatment="treatment",
        outcome="outcome",
        covariates=("c1", "c2"),
        true_edges=edges,
        ate=effect,
        cate=np.full(n, effect, dtype=np.float64),
        meta={
            "design": "linear_confounded",
            "seed": seed,
            "n": n,
            "population_ate": effect,
            "naive_plim": naive_plim,
        },
    )


# --------------------------------------------------------------------------------------
# 2. Nonlinear, heterogeneous treatment effect with confounded assignment
# --------------------------------------------------------------------------------------


def nonlinear_heterogeneous(
    *,
    n: int = 8000,
    seed: int = DEFAULT_SEED,
    base_effect: float = 1.5,
) -> SyntheticDataset:
    """Effect modification: ``tau(x) = base + 0.9 * z_age - 0.5 * z_income``.

    Treatment assignment depends on the same covariates (confounded propensity),
    so a naive difference in means is biased while ``E[tau(X)] == base_effect``.
    """
    rng = _rng(seed)

    age = rng.uniform(20.0, 60.0, size=n)
    z_age = (age - 40.0) / 10.0
    z_income = rng.normal(size=n)

    propensity = 1.0 / (1.0 + np.exp(-(0.8 * z_age - 0.6 * z_income)))
    treatment = (rng.uniform(size=n) < propensity).astype(np.float64)

    tau = base_effect + 0.9 * z_age - 0.5 * z_income
    baseline = 2.0 * z_age + 1.5 * z_income + 0.7 * z_age**2 - 0.4 * z_age * z_income
    outcome = baseline + tau * treatment + rng.normal(scale=0.8, size=n)

    frame = pd.DataFrame(
        {
            "age": age,
            "z_age": z_age,
            "z_income": z_income,
            "treatment": treatment,
            "outcome": outcome,
        }
    )
    edges = (
        ("age", "treatment"),
        ("z_income", "treatment"),
        ("treatment", "outcome"),
        ("age", "outcome"),
        ("z_income", "outcome"),
    )
    return SyntheticDataset(
        frame=frame,
        treatment="treatment",
        outcome="outcome",
        covariates=("z_age", "z_income"),
        true_edges=edges,
        ate=float(tau.mean()),
        cate=tau,
        meta={
            "design": "nonlinear_heterogeneous",
            "seed": seed,
            "n": n,
            "population_ate": base_effect,
            "true_propensity_mean": float(propensity.mean()),
            "cate_sd": float(tau.std()),
        },
    )


# --------------------------------------------------------------------------------------
# 3. Unobserved confounding (analytic naive and partially-adjusted bias)
# --------------------------------------------------------------------------------------


def hidden_confounding(
    *,
    n: int = 12000,
    seed: int = DEFAULT_SEED,
    effect: float = 1.5,
) -> SyntheticDataset:
    """Latent ``U`` drives both ``T`` and ``Y``; ``X`` is a noisy proxy of ``U``.

    The structural system is linear Gaussian, so the probability limits of both the
    naive estimator and the estimator adjusted on the observed ``x`` are computed in
    closed form and stored under ``meta["naive_plim"]`` / ``meta["adjusted_plim"]``.
    """
    rng = _rng(seed)

    latent = rng.normal(size=n)
    x = 0.5 * latent + rng.normal(size=n)
    treatment = 1.0 * latent + 0.4 * x + rng.normal(scale=0.8, size=n)
    outcome = effect * treatment + 1.0 * latent + 0.5 * x + rng.normal(scale=0.8, size=n)

    structural: dict[str, dict[str, float]] = {
        "x": {"u": 0.5},
        "treatment": {"u": 1.0, "x": 0.4},
        "outcome": {"treatment": effect, "u": 1.0, "x": 0.5},
    }
    noise_var = {"u": 1.0, "x": 1.0, "treatment": 0.64, "outcome": 0.64}
    order = ("u", "x", "treatment", "outcome")
    covariance = sem_covariance(structural, noise_var, order)
    naive = ols_plim(covariance, order, "outcome", ("treatment",))
    adjusted = ols_plim(covariance, order, "outcome", ("treatment", "x"))

    frame = pd.DataFrame({"x": x, "treatment": treatment, "outcome": outcome})
    edges = (("x", "treatment"), ("treatment", "outcome"), ("x", "outcome"))
    return SyntheticDataset(
        frame=frame,
        treatment="treatment",
        outcome="outcome",
        covariates=("x",),
        true_edges=edges,
        ate=effect,
        cate=np.full(n, effect, dtype=np.float64),
        meta={
            "design": "hidden_confounding",
            "seed": seed,
            "n": n,
            "population_ate": effect,
            "naive_plim": naive,
            "adjusted_plim": adjusted,
            "naive_bias": naive - effect,
            "residual_bias": adjusted - effect,
        },
    )


# --------------------------------------------------------------------------------------
# 4. Panel difference-in-differences with exact parallel trends
# --------------------------------------------------------------------------------------


def panel_did(
    *,
    n_units: int = 400,
    n_periods: int = 10,
    first_treat_period: int = 6,
    treated_share: float = 0.4,
    effect: float = 2.5,
    seed: int = DEFAULT_SEED,
) -> SyntheticDataset:
    """Two-way fixed-effects panel; treatment switches on once and stays on.

    Parallel trends hold *exactly* in expectation because group assignment is
    independent of the idiosyncratic shocks. ``true ATT == effect``.
    """
    if not 0 < first_treat_period <= n_periods:
        raise ValueError("first_treat_period must be within the observed window")
    rng = _rng(seed)

    unit_fe = rng.normal(scale=0.8, size=n_units)
    periods = np.arange(1, n_periods + 1)
    time_fe = 0.15 * periods + 0.25 * np.sin(periods * np.pi / 3.0)

    unit = np.repeat(np.arange(n_units), n_periods)
    period = np.tile(periods, n_units)
    group = (unit < round(n_units * treated_share)).astype(np.int64)
    post = (period >= first_treat_period).astype(np.int64)
    indicator = group * post

    outcome = (
        unit_fe[unit]
        + time_fe[period - 1]
        + effect * indicator
        + rng.normal(scale=0.5, size=n_units * n_periods)
    )

    frame = pd.DataFrame(
        {
            "unit": unit.astype(np.int64),
            "period": period.astype(np.int64),
            "treated_group": group.astype(np.int64),
            "post": post.astype(np.int64),
            "treatment": indicator.astype(np.float64),
            "outcome": outcome,
        }
    )
    edges = (("treated_group", "treatment"), ("post", "treatment"), ("treatment", "outcome"))
    return SyntheticDataset(
        frame=frame,
        treatment="treatment",
        outcome="outcome",
        covariates=("treated_group", "post"),
        true_edges=edges,
        ate=effect,
        cate=(effect * indicator).astype(np.float64),
        meta={
            "design": "panel_did",
            "seed": seed,
            "n_units": n_units,
            "n_periods": n_periods,
            "first_treat_period": first_treat_period,
            "treated_share": treated_share,
            "att": effect,
            "parallel_trends": True,
        },
    )


# --------------------------------------------------------------------------------------
# 5. Synthetic control with known donor weights
# --------------------------------------------------------------------------------------


def synthetic_control(
    *,
    n_donors: int = 20,
    n_pre: int = 24,
    n_post: int = 12,
    effect: float = 3.0,
    seed: int = DEFAULT_SEED,
) -> SyntheticDataset:
    """One treated unit generated as a convex combination of donors plus a shock.

    Two latent common factors drive all units. The true donor weights are a sparse
    convex combination, so the pre-period fit is (near) exact and the post-period gap
    identifies ``effect``. True weights live in ``meta["weights"]``.
    """
    rng = _rng(seed)

    n_periods = n_pre + n_post
    loadings = rng.normal(scale=0.7, size=(n_donors, 2))
    factors = np.vstack(
        [
            np.cumsum(rng.normal(scale=0.12, size=n_periods)),
            np.sin(np.linspace(0.0, 3.0 * np.pi, n_periods))
            + rng.normal(scale=0.05, size=n_periods),
        ]
    )
    donor_fe = rng.normal(scale=0.5, size=n_donors)
    donor_outcome = (
        donor_fe[:, None] + loadings @ factors + rng.normal(scale=0.05, size=(n_donors, n_periods))
    )

    weights = rng.dirichlet(np.ones(n_donors))
    weights[weights < 0.02] = 0.0
    weights = weights / weights.sum()
    treated_path = weights @ donor_outcome + rng.normal(scale=0.02, size=n_periods)
    treated_path[n_pre:] += effect

    all_outcome = np.vstack([treated_path[None, :], donor_outcome])
    n_units = n_donors + 1
    unit = np.repeat(np.arange(n_units), n_periods)
    period = np.tile(np.arange(1, n_periods + 1), n_units)
    post = (period > n_pre).astype(np.int64)
    is_treated_unit = (unit == 0).astype(np.int64)

    frame = pd.DataFrame(
        {
            "unit": unit,
            "period": period,
            "is_treated_unit": is_treated_unit,
            "post": post,
            "treatment": (is_treated_unit * post).astype(np.float64),
            "outcome": all_outcome.reshape(-1),
        }
    )
    edges = (("is_treated_unit", "treatment"), ("post", "treatment"), ("treatment", "outcome"))
    realized = effect * (is_treated_unit * post)
    return SyntheticDataset(
        frame=frame,
        treatment="treatment",
        outcome="outcome",
        covariates=("is_treated_unit", "post"),
        true_edges=edges,
        ate=effect,
        cate=realized.astype(np.float64),
        meta={
            "design": "synthetic_control",
            "seed": seed,
            "n_donors": n_donors,
            "n_pre": n_pre,
            "n_post": n_post,
            "weights": {f"donor_{index}": float(w) for index, w in enumerate(weights)},
        },
    )


@dataclass(frozen=True, slots=True)
class CausalDAGDataset:
    """A structure-only benchmark: known DAG, no intervention semantics.

    Used to validate causal discovery (SHD / structural F1). Unlike
    :class:`SyntheticDataset`, no ATE is asserted because this benchmark makes no
    claim about any treatment contrast.
    """

    frame: pd.DataFrame
    true_edges: tuple[tuple[str, str], ...]
    coefficients: dict[tuple[str, str], float]
    noise_family: str
    seed: int

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(self.frame.columns)

    def adjacency_matrix(self) -> FloatArray:
        """Binary matrix ``A[i, j] = 1`` iff ``i -> j``."""
        size = len(self.nodes)
        position = {node: index for index, node in enumerate(self.nodes)}
        matrix = np.zeros((size, size), dtype=np.float64)
        for parent, child in self.true_edges:
            matrix[position[parent], position[child]] = 1.0
        return matrix

    def skeleton_matrix(self) -> FloatArray:
        matrix = self.adjacency_matrix()
        return np.maximum(matrix, matrix.T)


def lingam_non_gaussian(*, n: int = 4000, seed: int = DEFAULT_SEED) -> CausalDAGDataset:
    """Four-node DAG with non-Gaussian noises, identifiable by DirectLiNGAM.

    Structure: ``x0 -> x1``, ``x0 -> x2``, ``x1 -> x3``, ``x2 -> x3``.
    Noise terms are exponential / uniform with zero mean, satisfying the
    non-Gaussian equal-variance-free identifiability conditions of DirectLiNGAM.
    """
    rng = _rng(seed)

    x0 = rng.exponential(scale=1.0, size=n) - 1.0
    x1 = 1.2 * x0 + rng.uniform(-1.0, 1.0, size=n)
    x2 = 0.8 * x0 + rng.exponential(scale=0.5, size=n) - 0.5
    x3 = 1.5 * x1 + 0.7 * x2 + rng.uniform(-1.5, 1.5, size=n)

    frame = pd.DataFrame({"x0": x0, "x1": x1, "x2": x2, "x3": x3})
    edges = (("x0", "x1"), ("x0", "x2"), ("x1", "x3"), ("x2", "x3"))
    coefficients = {
        ("x0", "x1"): 1.2,
        ("x0", "x2"): 0.8,
        ("x1", "x3"): 1.5,
        ("x2", "x3"): 0.7,
    }
    return CausalDAGDataset(
        frame=frame,
        true_edges=edges,
        coefficients=coefficients,
        noise_family="zero-mean exponential/uniform",
        seed=seed,
    )
