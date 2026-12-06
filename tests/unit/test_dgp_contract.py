"""Contract tests: reproducibility, purity of randomness, and fail-fast validation."""

from __future__ import annotations

import numpy as np
import pytest

from doflow.dgp.synthetic import (
    SyntheticDataset,
    hidden_confounding,
    linear_confounded,
    nonlinear_heterogeneous,
    panel_did,
    synthetic_control,
)


def test_same_seed_is_bitwise_reproducible() -> None:
    first = linear_confounded(n=500, seed=99)
    second = linear_confounded(n=500, seed=99)
    assert first.frame.equals(second.frame)
    assert np.array_equal(first.cate, second.cate)


def test_different_seed_changes_the_sample() -> None:
    first = linear_confounded(n=500, seed=99)
    second = linear_confounded(n=500, seed=100)
    assert not first.frame.equals(second.frame)


def test_generators_do_not_touch_global_random_state() -> None:
    np.random.seed(4242)
    before = np.random.get_state()[1].copy()

    linear_confounded(n=200, seed=1)
    nonlinear_heterogeneous(n=200, seed=1)
    hidden_confounding(n=200, seed=1)
    panel_did(n_units=30, n_periods=6, first_treat_period=4, seed=1)
    synthetic_control(n_donors=6, n_pre=8, n_post=4, seed=1)

    after = np.random.get_state()[1]
    assert np.array_equal(before, after)


@pytest.mark.parametrize(
    ("builder", "expected_treatment", "expected_outcome"),
    [
        (lambda: linear_confounded(n=50), "treatment", "outcome"),
        (lambda: nonlinear_heterogeneous(n=50), "treatment", "outcome"),
        (lambda: hidden_confounding(n=50), "treatment", "outcome"),
        (lambda: panel_did(n_units=10, n_periods=5, first_treat_period=3), "treatment", "outcome"),
        (lambda: synthetic_control(n_donors=4, n_pre=6, n_post=3), "treatment", "outcome"),
    ],
)
def test_dataset_contract(builder, expected_treatment: str, expected_outcome: str) -> None:
    data = builder()
    assert data.treatment == expected_treatment
    assert data.outcome == expected_outcome
    assert data.cate.shape == (data.n_rows,)
    assert data.is_dag()
    assert data.adjacency().keys() == set(data.nodes)


def test_missing_column_fails_fast() -> None:
    data = linear_confounded(n=50)
    with pytest.raises(ValueError, match="missing from frame"):
        SyntheticDataset(
            frame=data.frame,
            treatment="not_a_column",
            outcome=data.outcome,
            covariates=data.covariates,
            true_edges=data.true_edges,
            ate=data.ate,
            cate=data.cate,
        )


def test_mismatched_cate_length_fails_fast() -> None:
    data = linear_confounded(n=50)
    with pytest.raises(ValueError, match="cate must have shape"):
        SyntheticDataset(
            frame=data.frame,
            treatment=data.treatment,
            outcome=data.outcome,
            covariates=data.covariates,
            true_edges=data.true_edges,
            ate=data.ate,
            cate=np.zeros(7, dtype=np.float64),
        )


def test_hidden_confounder_column_is_not_leaked() -> None:
    data = hidden_confounding(n=100)
    assert "u" not in data.frame.columns
    assert "latent" not in data.frame.columns


def test_panel_requires_valid_treatment_period() -> None:
    with pytest.raises(ValueError, match="first_treat_period"):
        panel_did(n_units=20, n_periods=6, first_treat_period=9)
