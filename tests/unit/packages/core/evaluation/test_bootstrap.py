"""Unit tests for the percentile bootstrap (plain and paired)."""

import numpy as np
import pytest

from packages.core.evaluation.bootstrap import bootstrap_ci, paired_bootstrap_ci

VALUES = [1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0]


def test_deterministic_with_seed():
    assert bootstrap_ci(VALUES, 2000, seed=3) == bootstrap_ci(VALUES, 2000, seed=3)
    cont = list(np.random.default_rng(0).random(30))
    assert bootstrap_ci(cont, 2000, seed=3) != bootstrap_ci(cont, 2000, seed=4)


def test_ci_contains_point_estimate_and_mean_is_exact():
    mean, low, high = bootstrap_ci(VALUES, 2000)
    assert mean == pytest.approx(np.mean(VALUES))
    assert low <= mean <= high


def test_constant_values_have_zero_width_interval():
    assert bootstrap_ci([0.5] * 10, 500) == (0.5, 0.5, 0.5)


def test_paired_difference_of_identical_inputs_is_exactly_zero():
    assert paired_bootstrap_ci(VALUES, VALUES, 2000) == (0.0, 0.0, 0.0)


def test_paired_interval_is_narrower_than_unpaired_for_correlated_inputs():
    rng = np.random.default_rng(1)
    base = rng.random(34)
    better = base + 0.05 + rng.normal(0, 0.01, 34)  # same queries, small consistent gain
    mean, low, high = paired_bootstrap_ci(better, base, 2000)
    assert low > 0 and low <= mean <= high  # paired: clearly positive
    _, ulow, uhigh = bootstrap_ci(better, 2000)
    _, blow, bhigh = bootstrap_ci(base, 2000)
    assert ulow < bhigh  # unpaired intervals overlap: the pairing is what separates them


def test_empty_input_raises():
    with pytest.raises(ValueError):
        bootstrap_ci([])
