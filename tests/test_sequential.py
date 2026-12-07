"""Sequential inference: published boundaries, type-I control by simulation, mixture SPRT."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from readmit_ab.stats.sequential import (
    always_valid_ci,
    always_valid_p,
    group_sequential_boundaries,
    group_sequential_decision,
    look_days,
    msprt_log_lr,
    obf_spending,
    pocock_spending,
)

# Lan-DeMets boundaries for five equally spaced looks, two-sided alpha = 0.05
# (Jennison & Turnbull 2000; identical to gsDesign / rpact output).
OBF_5 = [4.877, 3.357, 2.680, 2.290, 2.031]
POCOCK_5 = [2.438, 2.427, 2.410, 2.397, 2.386]
OBF_4 = [4.333, 2.963, 2.359, 2.014]


def brownian_z(info_fracs: np.ndarray, reps: int, rng: np.random.Generator) -> np.ndarray:
    """z statistics of a null experiment observed at the given information fractions."""
    steps = np.diff(np.concatenate(([0.0], info_fracs)))
    path = np.cumsum(rng.standard_normal((reps, info_fracs.size)) * np.sqrt(steps), axis=1)
    return path / np.sqrt(info_fracs)


def test_spending_functions_start_at_zero_end_at_alpha_and_increase() -> None:
    grid = np.linspace(0.01, 1.0, 100)
    for spend in (obf_spending, pocock_spending):
        values = np.array([spend(t, 0.05) for t in grid])
        assert spend(0.0, 0.05) == 0.0
        assert spend(1.0, 0.05) == pytest.approx(0.05)
        assert spend(1.7, 0.05) == pytest.approx(0.05)
        assert np.all(np.diff(values) > 0)


def test_spending_function_formulas() -> None:
    assert obf_spending(0.5, 0.05) == pytest.approx(2 - 2 * norm.cdf(norm.isf(0.025) / math.sqrt(0.5)))
    assert pocock_spending(0.5, 0.05) == pytest.approx(0.05 * math.log(1 + (math.e - 1) * 0.5))
    # O'Brien-Fleming is far more conservative early on than Pocock.
    assert obf_spending(0.25, 0.05) < 0.01 * pocock_spending(0.25, 0.05)


def test_obf_boundaries_reproduce_published_values() -> None:
    bounds = group_sequential_boundaries(np.arange(1, 6) / 5, alpha=0.05, spending="obf")
    assert bounds == pytest.approx(OBF_5, abs=0.01)
    assert np.all(np.diff(bounds) < 0)


def test_pocock_and_four_look_boundaries_reproduce_published_values() -> None:
    pocock = group_sequential_boundaries(np.arange(1, 6) / 5, spending="pocock")
    assert pocock == pytest.approx(POCOCK_5, abs=0.01)
    assert group_sequential_boundaries([0.25, 0.5, 0.75, 1.0]) == pytest.approx(OBF_4, abs=0.01)


def test_single_look_is_the_fixed_horizon_test() -> None:
    assert group_sequential_boundaries([1.0], alpha=0.05)[0] == pytest.approx(norm.isf(0.025))
    assert group_sequential_boundaries([1.0], alpha=0.01)[0] == pytest.approx(norm.isf(0.005))


def test_first_boundary_spends_exactly_the_first_increment() -> None:
    bounds = group_sequential_boundaries([0.3, 0.7, 1.0], alpha=0.05)
    assert 2 * norm.sf(bounds[0]) == pytest.approx(2 * obf_spending(0.3, 0.025), rel=1e-9)


def test_custom_spending_callable_and_unequal_looks() -> None:
    linear = group_sequential_boundaries([0.2, 0.5, 1.0], alpha=0.05, spending=lambda t, a: a * t)
    assert linear[0] == pytest.approx(norm.isf(0.05 * 0.2 / 2))
    assert np.all(np.isfinite(linear))


def test_daily_looks_remain_solvable_and_end_close_to_the_fixed_critical_value() -> None:
    bounds = group_sequential_boundaries(np.arange(1, 29) / 28, alpha=0.05)
    assert bounds.shape == (28,)
    assert np.all(np.isfinite(bounds))
    assert np.all(np.diff(bounds) < 0)
    assert 1.96 < bounds[-1] < 2.25


def test_invalid_designs_are_rejected() -> None:
    with pytest.raises(ValueError):
        group_sequential_boundaries([0.5, 0.5, 1.0])
    with pytest.raises(ValueError):
        group_sequential_boundaries([0.5, 1.2])
    with pytest.raises(ValueError):
        group_sequential_boundaries([])
    with pytest.raises(ValueError, match="unknown spending"):
        group_sequential_boundaries([0.5, 1.0], spending="haybittle")


@pytest.mark.parametrize("spending", ["obf", "pocock"])
@pytest.mark.parametrize("looks", [4, 5, 28])
def test_group_sequential_type_one_error_by_simulation(spending: str, looks: int) -> None:
    rng = np.random.default_rng(1000 + looks)
    fracs = np.arange(1, looks + 1) / looks
    bounds = group_sequential_boundaries(fracs, alpha=0.05, spending=spending)
    reps = 200_000
    crossed = np.abs(brownian_z(fracs, reps, rng)) >= bounds
    assert abs(crossed.any(axis=1).mean() - 0.05) < 4 * math.sqrt(0.05 * 0.95 / reps)


def test_cumulative_crossing_probability_follows_the_spending_function() -> None:
    rng = np.random.default_rng(5)
    fracs = np.array([0.4, 0.6, 0.8, 1.0])
    bounds = group_sequential_boundaries(fracs, alpha=0.05, spending="pocock")
    reps = 400_000
    crossed_by = np.maximum.accumulate(np.abs(brownian_z(fracs, reps, rng)) >= bounds, axis=1).mean(axis=0)
    for observed, t in zip(crossed_by, fracs, strict=True):
        expected = pocock_spending(t, 0.05)
        assert abs(observed - expected) < 4 * math.sqrt(expected * (1 - expected) / reps)


def test_naive_peeking_inflates_the_false_positive_rate() -> None:
    rng = np.random.default_rng(11)
    fracs = np.arange(1, 29) / 28
    z = brownian_z(fracs, 100_000, rng)
    naive = (np.abs(z) > norm.isf(0.025)).any(axis=1).mean()
    assert naive > 0.25  # five times the nominal level with 28 daily looks


def test_msprt_log_likelihood_ratio_formula() -> None:
    diff, var, tau2 = -0.004, 1e-6, 9e-6
    expected = 0.5 * math.log(var / (var + tau2)) + tau2 * diff**2 / (2 * var * (var + tau2))
    assert msprt_log_lr(diff, var, tau2) == pytest.approx(expected)
    assert isinstance(msprt_log_lr(diff, var, tau2), float)
    # With no observed difference the evidence favours the null.
    assert msprt_log_lr(0.0, var, tau2) < 0
    vectorised = msprt_log_lr(np.array([diff, 0.0]), np.array([var, var]), tau2)
    assert vectorised == pytest.approx([expected, 0.5 * math.log(var / (var + tau2))])


def test_msprt_is_the_gaussian_mixture_likelihood_ratio() -> None:
    # Direct numerical integration of the likelihood ratio over the N(0, tau2) prior.
    diff, var, tau2 = 0.7, 0.3, 0.5
    theta = np.linspace(-12, 12, 200_001)
    ratio = norm.pdf(diff, loc=theta, scale=math.sqrt(var)) / norm.pdf(diff, loc=0.0, scale=math.sqrt(var))
    integrand = ratio * norm.pdf(theta, scale=math.sqrt(tau2))
    mixture = float(np.sum(integrand) * (theta[1] - theta[0]))
    assert math.exp(msprt_log_lr(diff, var, tau2)) == pytest.approx(mixture, rel=1e-6)


def test_uninformative_looks_carry_no_evidence() -> None:
    log_lr = msprt_log_lr(np.array([np.nan, 0.1, 0.1]), np.array([1.0, 0.0, np.inf]), 1.0)
    assert np.array_equal(log_lr, np.zeros(3))
    with pytest.raises(ValueError):
        msprt_log_lr(0.1, 1.0, 0.0)


def test_always_valid_p_is_a_running_minimum_bounded_by_one() -> None:
    diffs = np.array([0.0, 0.5, 0.1, 0.9, 0.0])
    variances = np.array([1.0, 0.5, 0.25, 0.1, 0.05])
    p = always_valid_p(diffs, variances, tau2=1.0)
    lam = np.exp(msprt_log_lr(diffs, variances, 1.0))
    assert p.shape == (5,)
    assert np.all((p > 0) & (p <= 1))
    assert np.all(np.diff(p) <= 0)
    assert p == pytest.approx(np.minimum.accumulate(np.minimum(1.0, 1.0 / lam)))
    assert p[0] == 1.0


def test_always_valid_p_controls_type_one_error_under_continuous_monitoring() -> None:
    rng = np.random.default_rng(2026)
    reps, n_obs, alpha = 3_000, 2_000, 0.05
    stream = rng.standard_normal((reps, n_obs))
    counts = np.arange(1, n_obs + 1)
    means = np.cumsum(stream, axis=1) / counts
    variances = np.broadcast_to(1.0 / counts, means.shape)
    for tau2 in (0.01, 0.1):
        p = always_valid_p(means, variances, tau2)
        rejected = float(np.mean(p[:, -1] < alpha))
        assert rejected <= alpha
        assert rejected > 0.002  # the test is not vacuous
    # The fixed-horizon z-test monitored after every observation rejects far too often.
    naive = np.mean((np.abs(means) / np.sqrt(variances) > norm.isf(alpha / 2)).any(axis=1))
    assert naive > 0.4


def test_always_valid_p_has_power_under_the_alternative() -> None:
    rng = np.random.default_rng(8)
    reps, n_obs = 500, 3_000
    stream = 0.1 + rng.standard_normal((reps, n_obs))
    counts = np.arange(1, n_obs + 1)
    p = always_valid_p(np.cumsum(stream, axis=1) / counts, np.broadcast_to(1.0 / counts, stream.shape), 0.01)
    assert np.mean(p[:, -1] < 0.05) > 0.95


def test_always_valid_ci_formula_and_duality_with_the_p_value() -> None:
    diff, var, tau2, alpha = 0.004, 1e-6, 9e-6, 0.05
    low, high = always_valid_ci(diff, var, tau2, alpha)
    log_term = math.log(1 / alpha) + 0.5 * math.log((var + tau2) / var)
    half = math.sqrt((2 * var * (var + tau2) / tau2) * log_term)
    assert (low, high) == pytest.approx((diff - half, diff + half))
    assert half > norm.isf(alpha / 2) * math.sqrt(var)  # the price of being valid at any time
    # Zero sits exactly on the edge of the interval when 1 / Lambda equals alpha.
    edge = always_valid_ci(half, var, tau2, alpha)
    assert edge[0] == pytest.approx(0.0, abs=1e-12)
    assert always_valid_p(np.array([half]), np.array([var]), tau2)[0] == pytest.approx(alpha)
    assert always_valid_ci(0.1, 0.0, 1.0) == (-math.inf, math.inf)


def test_confidence_sequence_covers_the_truth_at_all_times_simultaneously() -> None:
    rng = np.random.default_rng(99)
    reps, n_obs, truth, tau2, alpha = 4_000, 2_000, 0.3, 0.05, 0.05
    counts = np.arange(1, n_obs + 1)
    means = np.cumsum(truth + rng.standard_normal((reps, n_obs)), axis=1) / counts
    var = 1.0 / counts
    half = np.sqrt((2 * var * (var + tau2) / tau2) * (math.log(1 / alpha) + 0.5 * np.log((var + tau2) / var)))
    always_covered = (np.abs(means - truth) <= half).all(axis=1)
    assert np.mean(always_covered) >= 1 - alpha
    first_low, first_high = always_valid_ci(float(means[0, 0]), 1.0, tau2, alpha)
    assert first_high - first_low == pytest.approx(2 * half[0])


# --------------------------------------------------------------------------------------------------
# The pre-registered decision shared by the offline analysis and the live analyzer
# --------------------------------------------------------------------------------------------------
DESIGN = {"planned_days": 28, "n_looks": 4, "planned_n_per_arm": 14_000, "alpha": 0.05}


def daily_path(z_at_looks: list[float], n_days: int = 28) -> tuple[np.ndarray, ...]:
    """Days, cumulative sample (1,000 a day), z and effect; z is constant between two looks."""
    days = np.arange(n_days)
    cum_n = 1_000.0 * (days + 1)
    z = np.repeat(np.asarray(z_at_looks, dtype=float), 7)[:n_days]
    return days, cum_n, z, z / 100.0


def test_look_days_are_equally_spaced_and_end_on_the_last_day() -> None:
    assert list(look_days(28, 4)) == [7, 14, 21, 28]
    assert list(look_days(28, 1)) == [28]
    assert list(look_days(3, 4)) == [1, 2, 3]  # never more looks than days


def test_decision_uses_the_boundaries_of_the_planned_looks() -> None:
    result = group_sequential_decision(*daily_path([-2.2, -1.7, -2.5, -3.8]), **DESIGN)
    assert list(result) == [
        "design",
        "complete",
        "information_vs_plan",
        "looks",
        "stopped_at_look",
        "decision",
    ]
    assert result["design"] == "O'Brien-Fleming alpha spending, 4 equally spaced looks"
    assert [look["day_index"] for look in result["looks"]] == [7, 14, 21, 28]
    assert [look["day"] for look in result["looks"]] == [6, 13, 20, 27]
    assert [look["information_fraction"] for look in result["looks"]] == [0.25, 0.5, 0.75, 1.0]
    assert [look["boundary_z"] for look in result["looks"]] == pytest.approx(OBF_4, abs=2e-3)
    assert [look["crossed"] for look in result["looks"]] == [False, False, True, True]
    assert (result["complete"], result["stopped_at_look"], result["decision"]) == (True, 3, "ship_b")
    assert result["information_vs_plan"] == 1.0


@pytest.mark.parametrize(
    ("z_at_looks", "stopped_at", "decision"),
    [
        ([-1.0, -1.5, -2.0, -1.963], None, "keep_a"),  # below alpha for one z-test, short of 2.014
        ([-1.0, -1.5, -2.0, -2.02], 4, "ship_b"),
        ([1.0, 3.0, 0.0, 0.0], 2, "keep_a"),  # crossed against B; the first crossing is final
        ([-1.0, -3.0, 0.5, 0.5], 2, "ship_b"),  # later looks back inside the boundaries do not undo it
        ([-4.2, 0.0, 0.0, 0.0], None, "keep_a"),  # 4.2 is not enough at the first look (4.33)
    ],
)
def test_first_crossing_decides_and_no_crossing_keeps_the_champion(
    z_at_looks: list[float], stopped_at: int | None, decision: str
) -> None:
    result = group_sequential_decision(*daily_path(z_at_looks), **DESIGN)
    assert (result["stopped_at_look"], result["decision"]) == (stopped_at, decision)


def test_an_unfinished_experiment_uses_the_planned_sample_and_keeps_running() -> None:
    result = group_sequential_decision(*daily_path([-1.0, -1.5, -2.0], n_days=20), **DESIGN)
    assert result["complete"] is False and result["decision"] == "running"
    assert [look["information_fraction"] for look in result["looks"]] == [0.25, 0.5]
    assert result["information_vs_plan"] == pytest.approx(20 / 28)
    crossed = group_sequential_decision(*daily_path([-1.0, -3.2, -3.0], n_days=20), **DESIGN)
    assert (crossed["stopped_at_look"], crossed["decision"]) == (2, "ship_b")


def test_a_final_sample_different_from_the_plan_gives_the_last_look_all_the_alpha() -> None:
    """Complete with half the planned sample: fractions are shares of the realised sample."""
    half = {**DESIGN, "planned_n_per_arm": 28_000}
    result = group_sequential_decision(*daily_path([-1.0, -1.5, -2.0, -1.9]), **half)
    assert result["information_vs_plan"] == 0.5
    assert [look["information_fraction"] for look in result["looks"]] == [0.25, 0.5, 0.75, 1.0]
    longer = group_sequential_decision(*daily_path([-1.0, -1.5, -2.0, -1.9, -1.9], n_days=30), **DESIGN)
    assert [look["day_index"] for look in longer["looks"]] == [7, 14, 21, 30]  # final look on the last day
    assert longer["looks"][-1]["information_fraction"] == 1.0


def test_immature_days_stop_the_evaluation_and_an_empty_log_is_running() -> None:
    path = daily_path([-5.0, -5.0, -5.0, -5.0])
    mature = np.arange(28) < 13  # the 14th day is not final yet
    result = group_sequential_decision(*path, **DESIGN, complete=False, mature=mature)
    assert [look["day_index"] for look in result["looks"]] == [7]
    assert (result["stopped_at_look"], result["decision"]) == (1, "ship_b")
    nothing = group_sequential_decision(*path, **DESIGN, complete=False, mature=np.zeros(28, dtype=bool))
    assert nothing["looks"] == [] and nothing["decision"] == "running"
    # Same days observed but the caller says the experiment is not complete: no final analysis.
    open_ended = group_sequential_decision(*daily_path([-1.0, -1.0, -1.0, -1.0]), **DESIGN, complete=False)
    assert open_ended["decision"] == "running" and len(open_ended["looks"]) == 4
    empty = group_sequential_decision([], [], [], [], **DESIGN)
    assert empty == {
        "design": "O'Brien-Fleming alpha spending, 4 equally spaced looks",
        "complete": False,
        "information_vs_plan": 0.0,
        "looks": [],
        "stopped_at_look": None,
        "decision": "running",
    }
