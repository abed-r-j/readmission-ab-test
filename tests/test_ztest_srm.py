"""Fixed-horizon tests: z-test calibration, SRM detection, Welch's t-test."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sps

from readmit_ab.stats.tests import (
    SRMResult,
    ZTestResult,
    normal_approx_ok,
    srm_test,
    two_proportion_ztest,
    welch_ttest,
)


def test_ztest_hand_computed_example() -> None:
    res = two_proportion_ztest(x_a=900, n_a=10_000, x_b=820, n_b=10_000)
    se = math.sqrt(0.09 * 0.91 / 10_000 + 0.082 * 0.918 / 10_000)
    assert isinstance(res, ZTestResult)
    assert res.rate_a == pytest.approx(0.09)
    assert res.rate_b == pytest.approx(0.082)
    assert res.diff == pytest.approx(-0.008)
    assert res.se == pytest.approx(se)
    assert res.z == pytest.approx(-0.008 / se)
    assert res.p_value == pytest.approx(2 * sps.norm.sf(0.008 / se))
    assert res.ci_low == pytest.approx(-0.008 - 1.959964 * se, abs=1e-8)
    assert res.ci_high == pytest.approx(-0.008 + 1.959964 * se, abs=1e-8)
    assert res.alpha == 0.05
    assert all(isinstance(v, int | float) for v in (res.diff, res.se, res.z, res.p_value, res.n_a, res.x_b))


def test_pooled_statistic_uses_the_pooled_variance_but_the_interval_stays_unpooled() -> None:
    unpooled = two_proportion_ztest(900, 10_000, 820, 12_000)
    pooled = two_proportion_ztest(900, 10_000, 820, 12_000, pooled=True)
    p = 1720 / 22_000
    assert pooled.se == pytest.approx(math.sqrt(p * (1 - p) * (1 / 10_000 + 1 / 12_000)))
    assert pooled.z == pytest.approx(pooled.diff / pooled.se)
    assert pooled.z != pytest.approx(unpooled.z)
    assert (pooled.ci_low, pooled.ci_high) == pytest.approx((unpooled.ci_low, unpooled.ci_high))


def test_pooled_test_agrees_with_the_chi_square_test_of_independence() -> None:
    res = two_proportion_ztest(900, 10_000, 820, 10_000, pooled=True)
    chi2 = sps.chi2_contingency([[900, 9_100], [820, 9_180]], correction=False)
    assert res.z**2 == pytest.approx(chi2.statistic)
    assert res.p_value == pytest.approx(chi2.pvalue)


def test_confidence_interval_and_test_are_dual() -> None:
    rng = np.random.default_rng(1)
    x_a = rng.binomial(20_000, 0.09, size=2_000)
    x_b = rng.binomial(20_000, 0.086, size=2_000)
    res = two_proportion_ztest(x_a, 20_000, x_b, 20_000)
    excludes_zero = (res.ci_low > 0) | (res.ci_high < 0)
    assert np.array_equal(excludes_zero, res.p_value < 0.05)


def test_ztest_swapping_arms_flips_the_sign() -> None:
    forward = two_proportion_ztest(900, 10_000, 820, 11_000)
    backward = two_proportion_ztest(820, 11_000, 900, 10_000)
    assert forward.diff == pytest.approx(-backward.diff)
    assert forward.z == pytest.approx(-backward.z)
    assert forward.p_value == pytest.approx(backward.p_value)


def test_ztest_type_one_error_and_coverage_by_simulation() -> None:
    rng = np.random.default_rng(42)
    reps, n = 40_000, 30_000
    tolerance = 4 * math.sqrt(0.05 * 0.95 / reps)

    null = two_proportion_ztest(rng.binomial(n, 0.09, reps), n, rng.binomial(n, 0.09, reps), n)
    assert abs(np.mean(null.p_value < 0.05) - 0.05) < tolerance
    pooled = two_proportion_ztest(rng.binomial(n, 0.09, reps), n, rng.binomial(n, 0.09, reps), n, pooled=True)
    assert abs(np.mean(pooled.p_value < 0.05) - 0.05) < tolerance

    alt = two_proportion_ztest(rng.binomial(n, 0.09, reps), n, rng.binomial(n, 0.086, reps), n)
    covered = (alt.ci_low <= -0.004) & (alt.ci_high >= -0.004)
    assert abs(np.mean(covered) - 0.95) < tolerance
    assert abs(np.mean(alt.diff) + 0.004) < 4 * np.std(alt.diff) / math.sqrt(reps)


def test_ztest_degenerate_inputs() -> None:
    no_events = two_proportion_ztest(0, 100, 0, 100)
    assert no_events.z == 0.0
    assert no_events.p_value == 1.0
    empty = two_proportion_ztest(0, 0, 5, 100)
    assert math.isnan(empty.diff)
    assert math.isnan(empty.p_value)
    with pytest.raises(ValueError):
        two_proportion_ztest(1, 10, 1, 10, alpha=1.5)


def test_srm_balanced_split_is_not_flagged() -> None:
    res = srm_test(50_000, 50_000)
    assert isinstance(res, SRMResult)
    assert res.chi2 == 0.0
    assert res.p_value == 1.0
    assert res.flagged is False
    assert (res.expected_a, res.expected_b) == (50_000.0, 50_000.0)


def test_srm_statistic_and_threshold() -> None:
    mild = srm_test(50_000, 51_000)
    assert mild.chi2 == pytest.approx(2 * 500**2 / 50_500)
    assert mild.p_value == pytest.approx(sps.chisquare([50_000, 51_000]).pvalue)
    assert not mild.flagged  # p is about 0.0017: suspicious but above the strict 0.001 threshold
    assert srm_test(50_000, 51_000, threshold=0.01).flagged
    assert srm_test(50_000, 51_500).flagged


def test_srm_respects_the_designed_share() -> None:
    assert not srm_test(90_000, 10_000, share_b=0.1).flagged
    assert srm_test(90_000, 10_000, share_b=0.5).flagged
    res = srm_test(900, 100, share_b=0.1)
    assert (res.expected_a, res.expected_b) == pytest.approx((900.0, 100.0))


def test_srm_false_alarm_rate_under_correct_randomisation() -> None:
    rng = np.random.default_rng(7)
    n_b = rng.binomial(100_000, 0.5, size=8_000)
    p_values = np.array([srm_test(100_000 - int(b), int(b)).p_value for b in n_b])
    assert abs(np.mean(p_values < 0.05) - 0.05) < 4 * math.sqrt(0.05 * 0.95 / 8_000)
    assert np.mean(p_values < 0.001) < 0.004


def test_srm_edge_cases() -> None:
    assert srm_test(0, 0).p_value == 1.0
    with pytest.raises(ValueError):
        srm_test(10, 10, share_b=1.0)
    with pytest.raises(ValueError):
        srm_test(-1, 10)


def test_welch_matches_scipy() -> None:
    rng = np.random.default_rng(3)
    a = rng.gamma(2.0, 6.0, size=400)
    b = rng.gamma(2.0, 9.0, size=650)
    res = welch_ttest(a.mean(), a.var(ddof=1), a.size, b.mean(), b.var(ddof=1), b.size)
    ref = sps.ttest_ind(b, a, equal_var=False)
    ci = ref.confidence_interval(0.95)
    assert res["diff"] == pytest.approx(b.mean() - a.mean())
    assert res["t"] == pytest.approx(ref.statistic)
    assert res["df"] == pytest.approx(ref.df)
    assert res["p_value"] == pytest.approx(ref.pvalue)
    assert (res["ci_low"], res["ci_high"]) == pytest.approx((ci.low, ci.high))
    assert set(res) == {"diff", "se", "t", "df", "p_value", "ci_low", "ci_high"}


def test_welch_degenerate_and_invalid_inputs() -> None:
    same = welch_ttest(1.0, 0.0, 10, 1.0, 0.0, 10)
    assert same["t"] == 0.0
    assert same["p_value"] == 1.0
    with pytest.raises(ValueError):
        welch_ttest(1.0, 1.0, 1, 2.0, 1.0, 10)
    with pytest.raises(ValueError):
        welch_ttest(1.0, -1.0, 10, 2.0, 1.0, 10)


@pytest.mark.parametrize(
    ("x", "n", "expected"),
    [(10, 20, True), (9, 1_000, False), (995, 1_000, False), (90, 1_000, True), (0, 0, False)],
)
def test_normal_approximation_rule(x: int, n: int, expected: bool) -> None:
    assert normal_approx_ok(x, n) is expected
