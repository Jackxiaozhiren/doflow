"""Fully deterministic offline benchmark suite (no download, no network, no mock data)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from doflow.dgp.scenarios import build_scenario
from doflow.dgp.synthetic import (
    SyntheticDataset,
    hidden_confounding,
    linear_confounded,
    nonlinear_heterogeneous,
)


@dataclass(frozen=True, slots=True)
class BenchmarkDataset:
    name: str
    family: str
    group: str
    frame: pd.DataFrame
    columns: tuple[str, ...]
    treatment: str
    outcome: str
    true_adjacency: np.ndarray
    true_edges: tuple[tuple[str, str], ...]
    true_ate: float
    true_cate: np.ndarray
    discrete_treatment: bool
    note: str

    @property
    def n_rows(self) -> int:
        return len(self.frame)


def _adjacency(columns: tuple[str, ...], edges: tuple[tuple[str, str], ...]) -> np.ndarray:
    position = {name: index for index, name in enumerate(columns)}
    matrix = np.zeros((len(columns), len(columns)), dtype=np.float64)
    for parent, child in edges:
        matrix[position[parent], position[child]] = 1.0
    return matrix


def _linear_sem(
    name: str,
    family: str,
    columns: tuple[str, ...],
    edges: tuple[tuple[str, str, float], ...],
    *,
    n: int,
    seed: int,
    treatment: str,
    outcome: str,
    noise: float = 0.35,
) -> BenchmarkDataset:
    """Generate a sparse linear SEM and compute its exact total effect."""
    rng = np.random.default_rng(seed)
    position = {column: index for index, column in enumerate(columns)}
    values = np.zeros((n, len(columns)), dtype=np.float64)
    coefficients = np.zeros((len(columns), len(columns)), dtype=np.float64)
    for parent, child, weight in edges:
        coefficients[position[parent], position[child]] = weight
    identity = np.eye(len(columns))
    children: dict[str, list[str]] = {column: [] for column in columns}
    indegree = dict.fromkeys(columns, 0)
    for source, target, _ in edges:
        children[source].append(target)
        indegree[target] += 1
    queue = [column for column in columns if indegree[column] == 0]
    order: list[str] = []
    while queue:
        node = queue.pop(0)
        order.append(node)
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if len(order) != len(columns):
        raise ValueError(f"{name}: structural equations are not acyclic")
    for node in order:
        index = position[node]
        values[:, index] = sum(
            weight * values[:, position[source]]
            for source, target, weight in edges
            if target == node
        ) + rng.normal(0.0, noise, n)
    total_effect = np.linalg.inv(identity - coefficients)[position[treatment], position[outcome]]
    frame = pd.DataFrame(values, columns=list(columns))
    return BenchmarkDataset(
        name=name,
        family=family,
        group="Unconfounded Continuous",
        frame=frame,
        columns=columns,
        treatment=treatment,
        outcome=outcome,
        true_adjacency=_adjacency(columns, tuple((source, target) for source, target, _ in edges)),
        true_edges=tuple((source, target) for source, target, _ in edges),
        true_ate=float(total_effect),
        true_cate=np.full(n, float(total_effect)),
        discrete_treatment=False,
        note=f"Linear SEM with exact total effect from (I-B)^-1; seed={seed}",
    )


def _from_synthetic(
    name: str,
    family: str,
    dataset: SyntheticDataset,
    note: str,
    group: str = "Unconfounded Continuous",
    *,
    drop_columns: tuple[str, ...] = (),
) -> BenchmarkDataset:
    """Wrap an analytic DGP with its known ATE / CATE / DAG."""
    dropped = set(drop_columns)
    nodes = tuple(str(node) for node in dataset.nodes if str(node) not in dropped)
    edges = tuple(
        (str(parent), str(child))
        for parent, child in dataset.true_edges
        if str(parent) in nodes and str(child) in nodes
    )
    columns = tuple(dict.fromkeys([*nodes, dataset.treatment, dataset.outcome]))
    frame = dataset.frame[list(columns)].copy()
    for column in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = pd.factorize(frame[column])[0].astype(np.float64)
    treatment = str(dataset.treatment)
    outcome = str(dataset.outcome)
    return BenchmarkDataset(
        name=name,
        family=family,
        group=group,
        frame=frame,
        columns=columns,
        treatment=treatment,
        outcome=outcome,
        true_adjacency=_adjacency(columns, edges),
        true_edges=edges,
        true_ate=float(dataset.ate),
        true_cate=np.asarray(dataset.cate, dtype=np.float64),
        discrete_treatment=bool(
            np.all(np.isin(frame[treatment].to_numpy(dtype=np.float64), (0.0, 1.0)))
        ),
        note=note,
    )


def build_benchmark_datasets(
    *, n: int = 1500, seed: int = 20261211, quick: bool = False
) -> tuple[BenchmarkDataset, ...]:
    """Return the deterministic paper benchmark suite."""
    asia_like = _linear_sem(
        "asia_like",
        "sparse_network",
        ("smoking", "asthma", "lung_cancer", "xray", "dyspnea", "bronchitis"),
        (
            ("smoking", "lung_cancer", 1.1),
            ("smoking", "bronchitis", 0.8),
            ("asthma", "dyspnea", 0.7),
            ("lung_cancer", "xray", 1.2),
            ("lung_cancer", "dyspnea", 0.6),
            ("bronchitis", "dyspnea", 0.9),
        ),
        n=n,
        seed=seed + 1,
        treatment="smoking",
        outcome="dyspnea",
    )
    sachs_like = _linear_sem(
        "sachs_like",
        "sparse_network",
        ("raf", "mek", "erk", "akt", "pka", "pkc", "ip3", "ca", "jnk", "p38"),
        (
            ("raf", "mek", 1.0),
            ("mek", "erk", 0.9),
            ("pka", "raf", 0.5),
            ("pka", "mek", 0.4),
            ("pkc", "raf", 0.6),
            ("ip3", "ca", 1.1),
            ("ca", "pkc", 0.7),
            ("akt", "pka", 0.5),
            ("akt", "jnk", 0.8),
            ("jnk", "p38", 0.7),
        ),
        n=n,
        seed=seed + 2,
        treatment="mek",
        outcome="p38",
    )
    nonlinear = _from_synthetic(
        "nonlinear_cate",
        "nonlinear_heterogeneity",
        nonlinear_heterogeneous(n=n, seed=seed + 3),
        "Analytic nonlinear CATE; PEHE and Spearman use per-row truth",
        group="Unconfounded Binary",
    )
    lalonde_like = _from_synthetic(
        "lalonde_like",
        "observed_confounding",
        linear_confounded(n=n, seed=seed + 4),
        "Strong observed confounders c1/c2 with analytic ATE",
    )
    hidden = _from_synthetic(
        "hidden_confounding",
        "sensitivity",
        hidden_confounding(n=n, seed=seed + 5),
        "Latent confounder U; RV_q1 audits robustness",
        group="Hidden-Confounded Stress Test",
    )
    pricing = build_scenario("pricing", seed=seed + 6).dataset
    marketing = build_scenario("marketing", seed=seed + 7).dataset
    datasets = (
        asia_like,
        sachs_like,
        nonlinear,
        lalonde_like,
        hidden,
        _from_synthetic(
            "pricing_scm",
            "business_scm",
            pricing,
            "Nonlinear price elasticity with exact structural ATE",
        ),
        _from_synthetic(
            "marketing_scm",
            "business_scm",
            marketing,
            "Diminishing-return budget response with exact structural ATE",
            # Derived spend columns and the last share are exact linear combinations
            # of the retained covariates; dropping them avoids a singular Gram matrix.
            drop_columns=(
                "search_spend",
                "social_spend",
                "display_spend",
                "affiliate_spend",
                "affiliate_share",
            ),
        ),
    )
    if quick:
        return (asia_like, nonlinear, lalonde_like)
    return datasets
