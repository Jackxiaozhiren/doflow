"""Scenario registry API: enumeration, lookup failures, catalogue summaries."""

from __future__ import annotations

import pytest

from doflow.dgp.scenarios import (
    SCENARIO_KEYS,
    build_all,
    build_scenario,
    catalog,
    hidden_confounding_scenario,
)


def test_build_all_covers_every_declared_key() -> None:
    scenarios = build_all(seed=3)
    assert tuple(scenario.key for scenario in scenarios) == SCENARIO_KEYS


def test_unknown_key_raises_with_actionable_message() -> None:
    with pytest.raises(KeyError, match="unknown scenario"):
        build_scenario("does_not_exist")


def test_catalogue_matches_scenario_truth() -> None:
    summaries = catalog(seed=5)
    assert len(summaries) == len(SCENARIO_KEYS)
    for summary in summaries:
        scenario = build_scenario(summary.key, seed=5)
        assert summary.n_rows == scenario.n_rows
        assert summary.ate == pytest.approx(scenario.dataset.ate)
        assert summary.outcome_unit == scenario.outcome_unit


def test_policy_scenario_ships_a_synthetic_control_companion() -> None:
    scenario = build_scenario("policy")
    assert scenario.aux_dataset is not None
    assert scenario.aux_dataset.meta["design"] == "synthetic_control"
    assert scenario.aux_dataset.is_dag()


def test_hidden_confounder_scenario_is_available_for_refutation_demos() -> None:
    scenario = hidden_confounding_scenario(seed=7)
    assert scenario.dataset.meta["design"] == "hidden_confounding"
    assert scenario.dataset.meta["naive_bias"] > 0.5
