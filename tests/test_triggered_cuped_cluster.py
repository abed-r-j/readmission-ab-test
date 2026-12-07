"""Variance-reduction and robust estimators, validated against the twin's ground truth."""

from __future__ import annotations

import math

import numpy as np
import pytest

from readmit_ab.stats.cluster import as_b_mask, cluster_robust_diff
from readmit_ab.stats.cuped import cuped_adjust
from readmit_ab.stats.tests import two_proportion_ztest
from readmit_ab.stats.triggered import TriggeredResult, triggered_effect
from readmit_ab.stats.twin import Twin

COUNT_KEYS = ("n_a", "n_b", "n_disc_a", "x_disc_a", "n_disc_b", "x_disc_b")


@pytest.fixture(scope="module")
def twin() -> Twin:
    return Twin.synthetic(n_patients=10_000, base_rate=0.09, seed=7)


def final_counts(sim: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key: value[:, -1] for key, value in sim.items()}


# --------------------------------------------------------------------------- triggered


def test_triggered_hand_computed_example() -> None:
    res = triggered_effect(n_a=10_000, n_b=10_000, n_disc_a=2_000, x_disc_a=300, n_disc_b=2_000, x_disc_b=240)
    var_effect = 0.15 * 0.85 / 2_000 + 0.12 * 0.88 / 2_000
    variance = 0.2**2 * var_effect + 0.03**2 * 0.2 * 0.8 / 20_000
    assert isinstance(res, TriggeredResult)
    assert res.share == pytest.approx(0.2)
    assert (res.rate_disc_a, res.rate_disc_b) == pytest.approx((0.15, 0.12))
    assert res.effect_disc == pytest.approx(-0.03)
    assert res.itt_effect == pytest.approx(-0.006)
    assert res.se == pytest.approx(math.sqrt(variance))
    assert res.z == pytest.approx(-0.006 / math.sqrt(variance))
    assert res.ci_low < res.itt_effect < res.ci_high < 0
    assert math.isnan(res.variance_reduction)
    assert isinstance(res.itt_effect, float)


def test_triggered_variance_reduction_is_relative_to_the_supplied_naive_variance() -> None:
    naive = two_proportion_ztest(900, 10_000, 840, 10_000)
    res = triggered_effect(10_000, 10_000, 2_000, 300, 2_000, 240, naive_var=naive.se**2)
    assert res.variance_reduction == pytest.approx(naive.se**2 / res.se**2)
    assert res.variance_reduction > 1


def test_triggered_without_discordant_patients_is_undefined() -> None:
    res = triggered_effect(100, 100, 0, 0, 10, 1)
    assert math.isnan(res.itt_effect)
    assert math.isnan(res.p_value)


def test_triggered_estimator_is_unbiased_for_the_simulator_ground_truth(twin: Twin) -> None:
    rng = np.random.default_rng(123)
    reps = 4_000
    sim = final_counts(twin.simulate_ab_many(200_000, reps, rng))
    res = triggered_effect(**{key: sim[key] for key in COUNT_KEYS})
    naive = two_proportion_ztest(sim["x_a"], sim["n_a"], sim["x_b"], sim["n_b"])
    truth = twin.true_effect()
    assert truth < 0

    # Unbiasedness of both estimators (within four Monte-Carlo standard errors).
    assert abs(res.itt_effect.mean() - truth) < 4 * res.itt_effect.std() / math.sqrt(reps)
    assert abs(naive.diff.mean() - truth) < 4 * naive.diff.std() / math.sqrt(reps)
    # The delta-method standard error describes the actual sampling variability.
    assert res.se.mean() == pytest.approx(res.itt_effect.std(ddof=1), rel=0.05)
    # Nominal coverage of the 95% interval.
    covered = (res.ci_low <= truth) & (truth <= res.ci_high)
    assert abs(covered.mean() - 0.95) < 4 * math.sqrt(0.05 * 0.95 / reps)
    # The identity ITT = share * effect among discordant holds: same target, far less noise.
    empirical_reduction = naive.diff.var() / res.itt_effect.var()
    assert empirical_reduction > 2.5
    assert np.mean(res.p_value < 0.05) > np.mean(naive.p_value < 0.05) + 0.1
    assert res.share.mean() == pytest.approx(twin.discordant_share(), abs=1e-3)


def test_triggered_test_keeps_its_level_under_the_null(twin: Twin) -> None:
    rng = np.random.default_rng(321)
    reps = 4_000
    sim = final_counts(twin.simulate_ab_many(200_000, reps, rng, null=True))
    res = triggered_effect(**{key: sim[key] for key in COUNT_KEYS})
    assert abs(np.mean(res.p_value < 0.05) - 0.05) < 4 * math.sqrt(0.05 * 0.95 / reps)
    assert abs(res.itt_effect.mean()) < 4 * res.itt_effect.std() / math.sqrt(reps)


# --------------------------------------------------------------------------- CUPED


def gaussian_arms(rng: np.random.Generator, n: int, rho: float, effect: float) -> tuple[np.ndarray, ...]:
    x_a, x_b = rng.standard_normal(n), rng.standard_normal(n)
    noise = math.sqrt(1 - rho**2)
    y_a = rho * x_a + noise * rng.standard_normal(n)
    y_b = effect + rho * x_b + noise * rng.standard_normal(n)
    return y_a, x_a, y_b, x_b


def test_cuped_recovers_the_slope_and_the_theoretical_variance_reduction() -> None:
    rng = np.random.default_rng(0)
    res = cuped_adjust(*gaussian_arms(rng, 200_000, rho=0.8, effect=0.05))
    assert res["theta"] == pytest.approx(0.8, abs=0.01)
    assert res["rho"] == pytest.approx(0.8, abs=0.01)
    assert res["variance_reduction"] == pytest.approx(1 / (1 - 0.8**2), rel=0.03)
    assert res["diff"] == pytest.approx(0.05, abs=4 * res["se"])
    assert res["se"] < res["se_naive"]
    assert res["ci_low"] < res["diff"] < res["ci_high"]
    expected_keys = {"theta", "diff", "se", "z", "p_value", "ci_low", "ci_high", "variance_reduction", "rho"}
    assert expected_keys <= set(res)


def test_cuped_adjustment_identity() -> None:
    rng = np.random.default_rng(1)
    y_a, x_a, y_b, x_b = gaussian_arms(rng, 5_000, rho=0.5, effect=0.1)
    res = cuped_adjust(y_a, x_a, y_b, x_b)
    raw = y_b.mean() - y_a.mean()
    assert res["diff_naive"] == pytest.approx(raw)
    assert res["diff"] == pytest.approx(raw - res["theta"] * (x_b.mean() - x_a.mean()))


def test_cuped_is_unbiased_with_calibrated_inference() -> None:
    rng = np.random.default_rng(2)
    reps, effect = 2_000, 0.1
    results = [cuped_adjust(*gaussian_arms(rng, 400, rho=0.7, effect=effect)) for _ in range(reps)]
    diffs = np.array([r["diff"] for r in results])
    naive = np.array([r["diff_naive"] for r in results])
    covered = np.array([r["ci_low"] <= effect <= r["ci_high"] for r in results])
    assert abs(diffs.mean() - effect) < 4 * diffs.std() / math.sqrt(reps)
    assert np.mean([r["se"] for r in results]) == pytest.approx(diffs.std(ddof=1), rel=0.06)
    assert abs(covered.mean() - 0.95) < 4 * math.sqrt(0.05 * 0.95 / reps)
    assert naive.var() / diffs.var() == pytest.approx(1 / (1 - 0.7**2), rel=0.15)


def test_cuped_with_a_useless_covariate_changes_nothing() -> None:
    rng = np.random.default_rng(3)
    y_a, y_b = rng.random(500), rng.random(500) + 0.1
    constant = cuped_adjust(y_a, np.ones(500), y_b, np.ones(500))
    assert constant["theta"] == 0.0
    assert constant["diff"] == pytest.approx(constant["diff_naive"])
    assert constant["variance_reduction"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cuped_adjust(y_a, np.ones(499), y_b, np.ones(500))


def test_cuped_with_the_champion_score_on_twin_data(twin: Twin) -> None:
    rng = np.random.default_rng(4)
    sim = twin.simulate_ab(120_000, rng, return_units=True)
    is_b = sim["arm"] == 1
    score = twin.score_a[sim["idx"]]
    res = cuped_adjust(sim["y_obs"][~is_b], score[~is_b], sim["y_obs"][is_b], score[is_b])
    naive = two_proportion_ztest(sim["x_a"][-1], sim["n_a"][-1], sim["x_b"][-1], sim["n_b"][-1])
    assert res["diff_naive"] == pytest.approx(naive.diff)
    assert res["rho"] > 0  # a risk score is positively correlated with readmission
    assert res["variance_reduction"] == pytest.approx(1 / (1 - res["rho"] ** 2), rel=1e-3)
    assert res["se"] <= naive.se * 1.0001
    assert abs(res["diff"] - twin.true_effect()) < 4 * res["se"]


# --------------------------------------------------------------------------- cluster-robust


def test_arm_labels_accept_strings_and_integers_only() -> None:
    assert as_b_mask(["a", "B", "b"]).tolist() == [False, True, True]
    assert as_b_mask(np.array([0, 1, 1])).tolist() == [False, True, True]
    assert as_b_mask(np.array([False, True])).tolist() == [False, True]
    with pytest.raises(ValueError):
        as_b_mask(["a", "c"])
    with pytest.raises(ValueError):
        as_b_mask([0, 2])


def test_cluster_robust_with_singleton_clusters_matches_the_naive_analysis() -> None:
    rng = np.random.default_rng(5)
    n = 20_000
    y = rng.binomial(1, 0.09, n)
    arm = rng.integers(0, 2, n)
    res = cluster_robust_diff(y, np.arange(n), arm)
    assert res["diff"] == pytest.approx(y[arm == 1].mean() - y[arm == 0].mean())
    assert res["se_cluster"] == pytest.approx(res["se_naive"], rel=0.01)
    assert res["design_effect"] == pytest.approx(1.0, abs=0.02)
    assert res["n_clusters_a"] + res["n_clusters_b"] == n


def test_duplicating_rows_does_not_create_information() -> None:
    rng = np.random.default_rng(6)
    n, copies = 4_000, 9
    y = rng.binomial(1, 0.2, n)
    arm = np.where(rng.random(n) < 0.5, "b", "a")
    ids = np.array([f"patient-{i}" for i in range(n)])
    base = cluster_robust_diff(y, ids, arm)
    repeated = cluster_robust_diff(np.tile(y, copies), np.tile(ids, copies), np.tile(arm, copies))
    assert repeated["diff"] == pytest.approx(base["diff"])
    assert repeated["se_cluster"] == pytest.approx(base["se_cluster"], rel=1e-9)
    assert repeated["se_naive"] == pytest.approx(base["se_naive"] / math.sqrt(copies), rel=0.01)
    assert repeated["design_effect"] == pytest.approx(copies, rel=0.02)
    assert repeated["n_clusters_a"] == base["n_clusters_a"]
    assert repeated["n_clusters_b"] == base["n_clusters_b"]


def test_cluster_identifiers_may_be_strings_or_integer_codes() -> None:
    rng = np.random.default_rng(8)
    codes = rng.integers(0, 300, 3_000)
    arm_of_cluster = rng.integers(0, 2, 300)
    y = rng.binomial(1, 0.3, 3_000)
    from_codes = cluster_robust_diff(y, codes, arm_of_cluster[codes])
    labels = np.where(arm_of_cluster[codes] == 1, "b", "a")
    from_strings = cluster_robust_diff(y, np.array([f"id{c}" for c in codes]), labels)
    sparse = cluster_robust_diff(y, codes.astype(np.int64) * 10_000_019, arm_of_cluster[codes])
    for key in ("diff", "se_cluster", "se_naive", "p_value"):
        assert from_codes[key] == pytest.approx(from_strings[key])
        assert from_codes[key] == pytest.approx(sparse[key])


def test_cluster_robust_inference_restores_the_level_in_the_replacement_trap(twin: Twin) -> None:
    # 60,000 visits drawn from 10,000 patients and randomised BY PATIENT: an A/A test.
    rng = np.random.default_rng(9)
    reps = 600
    naive_p, robust_p, design = np.empty(reps), np.empty(reps), np.empty(reps)
    for r in range(reps):
        sim = twin.simulate_ab(60_000, rng, null=True, unit="patient", return_units=True)
        naive = two_proportion_ztest(sim["x_a"][-1], sim["n_a"][-1], sim["x_b"][-1], sim["n_b"][-1])
        naive_p[r] = naive.p_value
        res = cluster_robust_diff(sim["y_obs"], sim["cluster"], sim["arm"])
        robust_p[r] = res["p_value"]
        design[r] = res["design_effect"]
    assert np.mean(naive_p < 0.05) > 0.35  # the naive z-test is badly anti-conservative
    assert abs(np.mean(robust_p < 0.05) - 0.05) < 4 * math.sqrt(0.05 * 0.95 / reps)
    # Each patient is drawn 6 times on average (Poisson), so the variance inflation is about 1 + 6.
    assert design.mean() == pytest.approx(7.0, rel=0.1)


def test_clone_randomisation_needs_no_correction(twin: Twin) -> None:
    rng = np.random.default_rng(10)
    sim = twin.simulate_ab(100_000, rng, null=True, unit="clone", return_units=True)
    visit_level = cluster_robust_diff(sim["y_obs"], np.arange(sim["y_obs"].size), sim["arm"])
    assert visit_level["design_effect"] == pytest.approx(1.0, abs=0.02)


def test_cluster_robust_rejects_degenerate_input() -> None:
    with pytest.raises(ValueError):
        cluster_robust_diff([1, 0, 1], [1, 2, 3], ["a", "a", "b"])
    with pytest.raises(ValueError):
        cluster_robust_diff([1, 0, 1, 0], [1, 1, 1, 1], ["a", "a", "b", "b"])
