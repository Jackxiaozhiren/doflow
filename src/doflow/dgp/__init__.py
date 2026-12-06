"""Synthetic data generators with exact analytic ground truth."""

from __future__ import annotations

from doflow.dgp.scenarios import (
    SCENARIO_KEYS,
    Scenario,
    ScenarioSummary,
    build_all,
    build_scenario,
    catalog,
    coupon_uplift,
    hidden_confounding_scenario,
    marketing_mix,
    pricing_elasticity,
    regional_policy,
    retention_intervention,
)
from doflow.dgp.synthetic import (
    DEFAULT_SEED,
    CausalDAGDataset,
    SyntheticDataset,
    hidden_confounding,
    linear_confounded,
    lingam_non_gaussian,
    nonlinear_heterogeneous,
    ols_plim,
    panel_did,
    sem_covariance,
    synthetic_control,
)

__all__ = [
    "DEFAULT_SEED",
    "SCENARIO_KEYS",
    "CausalDAGDataset",
    "Scenario",
    "ScenarioSummary",
    "SyntheticDataset",
    "build_all",
    "build_scenario",
    "catalog",
    "coupon_uplift",
    "hidden_confounding",
    "hidden_confounding_scenario",
    "linear_confounded",
    "lingam_non_gaussian",
    "marketing_mix",
    "nonlinear_heterogeneous",
    "ols_plim",
    "panel_did",
    "pricing_elasticity",
    "regional_policy",
    "retention_intervention",
    "sem_covariance",
    "synthetic_control",
]
