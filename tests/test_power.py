"""Power analysis: closed-form checks and Monte-Carlo validation of the planning formulas."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from readmit_ab.stats.power import (
    expected_rates,
    mde_two_proportions,
    n_per_arm_two_proportions,
    power_two_proportions,
)


def test_expected_rates_follow_the_outcome_model() -> None:
    rate_a, rate_b = expected_rates(base_rate=0.09, p_avoid=0.30, recall_a=0.19, recall_b=0.34)
    assert rate_a == pytest.approx(0.09 * (1 - 0.30 * 0.19))
    assert rate_b == pytest.approx(0.09 * (1 - 0.30 * 0.34))
    assert rate_b < rate_a < 0.09


def test_expected_rates_without_intervention_equal_the_base_rate() -> None:
    assert expected_rates(0.09, 0.0, 0.2, 0.9) == (0.09, 0.09)


def test_expected_rates_reject_impossible_inputs() -> None:
    with pytest.raises(ValueError, match="recall_b"):
        expected_rates(0.09, 0.3, 0.2, 1.2)


def test_sample_size_matches_the_textbook_formula() -> None:
    # (1.959964 + 0.841621)^2 * (0.10 * 0.90 + 0.08 * 0.92) / 0.02^2
    expected = (norm.isf(0.025) + norm.ppf(0.8)) ** 2 * (0.09 + 0.0736) / 0.0004
    assert n_per_arm_two_proportions(0.10, 0.08) == pytest.approx(expected)
    assert n_per_arm_two_proportions(0.10, 0.08) == pytest.approx(3210.2, abs=0.5)


def test_sample_size_is_symmetric_and_infinite_for_a_null_effect() -> None:
    assert n_per_arm_two_proportions(0.08, 0.10) == pytest.approx(n_per_arm_two_proportions(0.10, 0.08))
    assert math.isinf(n_per_arm_two_proportions(0.09, 0.09))


def test_sample_size_grows_with_power_and_shrinks_one_sided() -> None:
    n80 = n_per_arm_two_proportions(0.0899, 0.0859, power=0.80)
    n90 = n_per_arm_two_proportions(0.0899, 0.0859, power=0.90)
    one_sided = n_per_arm_two_proportions(0.0899, 0.0859, power=0.80, two_sided=False)
    assert n90 > n80 > one_sided > 0


def test_halving_the_effect_quadruples_the_sample_size_approximately() -> None:
    big = n_per_arm_two_proportions(0.09, 0.086)
    small = n_per_arm_two_proportions(0.09, 0.088)
    assert small / big == pytest.approx(4.0, rel=0.02)


@pytest.mark.parametrize("target", [0.5, 0.8, 0.9, 0.95])
def test_power_at_the_computed_sample_size_is_the_target(target: float) -> None:
    n = n_per_arm_two_proportions(0.09, 0.086, power=target)
    # The two-sided power also counts the (negligible) wrong-direction tail.
    assert power_two_proportions(0.09, 0.086, n) == pytest.approx(target, abs=2e-3)
    one_sided_n = n_per_arm_two_proportions(0.09, 0.086, power=target, two_sided=False)
    assert power_two_proportions(0.09, 0.086, one_sided_n, two_sided=False) == pytest.approx(target, abs=1e-9)


def test_power_equals_alpha_under_the_null_and_increases_with_n() -> None:
    assert power_two_proportions(0.09, 0.09, 50_000, alpha=0.05) == pytest.approx(0.05)
    powers = [power_two_proportions(0.09, 0.087, n) for n in (1_000, 10_000, 100_000, 1_000_000)]
    assert powers == sorted(powers)
    assert powers[-1] > 0.999


def test_power_formula_agrees_with_monte_carlo() -> None:
    rng = np.random.default_rng(20261207)
    p_a, p_b, n, reps = 0.0899, 0.0859, 60_000, 40_000
    x_a = rng.binomial(n, p_a, size=reps)
    x_b = rng.binomial(n, p_b, size=reps)
    r_a, r_b = x_a / n, x_b / n
    z = (r_b - r_a) / np.sqrt(r_a * (1 - r_a) / n + r_b * (1 - r_b) / n)
    empirical = float(np.mean(np.abs(z) > norm.isf(0.025)))
    analytic = power_two_proportions(p_a, p_b, n)
    monte_carlo_se = math.sqrt(analytic * (1 - analytic) / reps)
    assert abs(empirical - analytic) < 4 * monte_carlo_se + 1e-3


@pytest.mark.parametrize("direction", ["decrease", "increase"])
def test_mde_round_trips_through_the_power_function(direction: str) -> None:
    p_a, n = 0.09, 180_000
    mde = mde_two_proportions(p_a, n, alpha=0.05, power=0.9, direction=direction)
    p_b = p_a - mde if direction == "decrease" else p_a + mde
    assert mde > 0
    assert power_two_proportions(p_a, p_b, n) == pytest.approx(0.9, abs=1e-8)


def test_mde_shrinks_like_one_over_root_n() -> None:
    small = mde_two_proportions(0.09, 50_000)
    large = mde_two_proportions(0.09, 200_000)
    assert large < small
    assert small / large == pytest.approx(2.0, rel=0.02)


def test_mde_and_sample_size_are_inverse_of_each_other() -> None:
    n = n_per_arm_two_proportions(0.09, 0.087, power=0.9)
    assert mde_two_proportions(0.09, n, power=0.9) == pytest.approx(0.003, rel=1e-3)


def test_invalid_arguments_are_rejected() -> None:
    with pytest.raises(ValueError):
        n_per_arm_two_proportions(0.0, 0.1)
    with pytest.raises(ValueError):
        power_two_proportions(0.1, 0.08, 0)
    with pytest.raises(ValueError):
        mde_two_proportions(0.09, 1000, direction="sideways")
    with pytest.raises(ValueError, match="detectable"):
        mde_two_proportions(0.09, 20, power=0.9)
