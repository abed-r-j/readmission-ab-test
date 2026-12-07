"""Offline twin: ground truth, accounting identities, calibration and speed."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy.stats import norm

from readmit_ab.stats.sequential import always_valid_p, group_sequential_boundaries
from readmit_ab.stats.tests import srm_test, two_proportion_ztest
from readmit_ab.stats.twin import Twin

COUNT_KEYS = ("n_a", "n_b", "x_a", "x_b", "n_disc_a", "x_disc_a", "n_disc_b", "x_disc_b")


@pytest.fixture(scope="module")
def twin() -> Twin:
    return Twin.synthetic(n_patients=10_000, base_rate=0.09, seed=7)


@pytest.fixture(scope="module")
def null_experiments(twin: Twin) -> dict[str, np.ndarray]:
    """4,000 A/A tests at the planned size with 28 daily cumulative snapshots."""
    return twin.simulate_ab_many(360_000, 4_000, np.random.default_rng(2026), days=28, null=True)


def test_synthetic_population_resembles_the_real_test_split(twin: Twin) -> None:
    assert twin.n_patients == 10_000
    assert twin.y.mean() == pytest.approx(0.09)
    assert twin.flag_a.mean() == pytest.approx(0.15)
    assert twin.flag_b.mean() == pytest.approx(0.15)
    assert 0.12 < twin.discordant_share() < 0.28
    recall_a, recall_b = twin.flag_a[twin.y].mean(), twin.flag_b[twin.y].mean()
    assert 0.15 < recall_a < recall_b < 0.45  # both beat random ranking; the challenger is better
    assert np.all((twin.score_a > 0) & (twin.score_a < 1))
    assert np.unique(twin.patient_ids).size == 10_000


def test_synthetic_population_is_reproducible() -> None:
    first, second = Twin.synthetic(500, seed=3), Twin.synthetic(500, seed=3)
    other = Twin.synthetic(500, seed=4)
    assert np.array_equal(first.flag_b, second.flag_b)
    assert not np.array_equal(first.flag_b, other.flag_b)


def test_ground_truth_matches_the_outcome_model(twin: Twin) -> None:
    rate_a, rate_b = twin.true_rates()
    base = twin.y.mean()
    recall_a, recall_b = twin.flag_a[twin.y].mean(), twin.flag_b[twin.y].mean()
    assert rate_a == pytest.approx(base * (1 - twin.p_avoid * recall_a))
    assert rate_b == pytest.approx(base * (1 - twin.p_avoid * recall_b))
    assert twin.true_effect() == pytest.approx(rate_b - rate_a)
    assert twin.true_effect() < 0
    # Identity behind the triggered analysis: only discordant patients contribute to the effect.
    disc = twin.flag_a != twin.flag_b
    effect_disc = np.mean(twin.y[disc] * twin.p_avoid * (twin.flag_a[disc].astype(float) - twin.flag_b[disc]))
    assert twin.true_effect() == pytest.approx(twin.discordant_share() * effect_disc)


def test_twin_from_a_scored_frame() -> None:
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {
            "patient_nbr": ["11", "12", "13", "14"],
            "y": [1, 0, 1, 0],
            "score_a": [0.2, 0.1, 0.05, 0.3],
            "score_b": [0.4, 0.1, 0.3, 0.05],
            "flag_a": [True, False, False, True],
            "flag_b": [True, False, True, False],
        }
    )
    built = Twin.from_scored(frame, p_avoid=0.5)
    assert built.n_patients == 4
    assert built.discordant_share() == 0.5
    assert built.true_rates() == pytest.approx((0.375, 0.25))
    assert built.true_effect() == pytest.approx(-0.125)
    with pytest.raises(ValueError, match="missing columns"):
        Twin.from_scored(frame.drop(columns=["flag_b"]))


def test_twin_rejects_inconsistent_input() -> None:
    with pytest.raises(ValueError):
        Twin(y=[1, 0], flag_a=[1], flag_b=[1, 0], score_a=[0.1, 0.2], patient_ids=["a", "b"])
    with pytest.raises(ValueError):
        Twin(y=[1, 0], flag_a=[1, 0], flag_b=[1, 0], score_a=[0.1, 0.2], patient_ids=["a", "b"], p_avoid=1.5)


def test_simulate_ab_returns_cumulative_consistent_counts(twin: Twin) -> None:
    sim = twin.simulate_ab(50_001, np.random.default_rng(0), days=28)
    assert set(sim) == set(COUNT_KEYS)
    for key in COUNT_KEYS:
        assert sim[key].shape == (28,)
        assert np.all(np.diff(sim[key]) >= 0)
    total = sim["n_a"] + sim["n_b"]
    assert total[-1] == 50_001
    assert set(np.diff(total)) <= {1785, 1786}  # visits are spread evenly over the days
    for arm in ("a", "b"):
        assert np.all(sim[f"x_{arm}"] <= sim[f"n_{arm}"])
        assert np.all(sim[f"n_disc_{arm}"] <= sim[f"n_{arm}"])
        assert np.all(sim[f"x_disc_{arm}"] <= sim[f"n_disc_{arm}"])
        assert np.all(sim[f"x_disc_{arm}"] <= sim[f"x_{arm}"])


def test_simulation_is_reproducible_and_validates_arguments(twin: Twin) -> None:
    first = twin.simulate_ab(10_000, np.random.default_rng(5))
    second = twin.simulate_ab(10_000, np.random.default_rng(5))
    assert all(np.array_equal(first[key], second[key]) for key in COUNT_KEYS)
    with pytest.raises(ValueError):
        twin.simulate_ab(1_000, np.random.default_rng(0), unit="hospital")
    with pytest.raises(ValueError):
        twin.simulate_ab(1_000, np.random.default_rng(0), share_b=1.2)
    with pytest.raises(ValueError):
        twin.simulate_ab_many(1_000, 0, np.random.default_rng(0))


def test_batched_simulation_shapes_and_speed(twin: Twin) -> None:
    start = time.perf_counter()
    sims = twin.simulate_ab_many(360_000, 2_000, np.random.default_rng(1), days=28)
    elapsed = time.perf_counter() - start
    assert set(sims) == set(COUNT_KEYS)
    assert all(value.shape == (2_000, 28) for value in sims.values())
    assert np.all(sims["n_a"][:, -1] + sims["n_b"][:, -1] == 360_000)
    assert elapsed < 15.0  # about 0.3 s on a laptop; the bound only guards against per-visit loops


def test_simulated_rates_converge_to_the_ground_truth(twin: Twin) -> None:
    reps = 3_000
    sims = twin.simulate_ab_many(200_000, reps, np.random.default_rng(2), days=7)
    rate_a = sims["x_a"][:, -1] / sims["n_a"][:, -1]
    rate_b = sims["x_b"][:, -1] / sims["n_b"][:, -1]
    true_a, true_b = twin.true_rates()
    assert abs(rate_a.mean() - true_a) < 4 * rate_a.std() / math.sqrt(reps)
    assert abs(rate_b.mean() - true_b) < 4 * rate_b.std() / math.sqrt(reps)
    diff = rate_b - rate_a
    assert abs(diff.mean() - twin.true_effect()) < 4 * diff.std() / math.sqrt(reps)
    share = (sims["n_disc_a"][:, -1] + sims["n_disc_b"][:, -1]) / 200_000
    assert share.mean() == pytest.approx(twin.discordant_share(), abs=5e-4)
    # The binomial standard error of the z-test describes the simulated variability.
    res = two_proportion_ztest(sims["x_a"][:, -1], sims["n_a"][:, -1], sims["x_b"][:, -1], sims["n_b"][:, -1])
    assert res.se.mean() == pytest.approx(diff.std(ddof=1), rel=0.05)


def test_allocation_share_is_respected(twin: Twin) -> None:
    sims = twin.simulate_ab_many(100_000, 500, np.random.default_rng(3), days=4, share_b=0.2)
    assert (sims["n_b"][:, -1] / 100_000).mean() == pytest.approx(0.2, abs=5e-4)
    arms = zip(sims["n_a"][:, -1], sims["n_b"][:, -1], strict=True)
    flagged = sum(srm_test(int(a), int(b), share_b=0.2).flagged for a, b in arms)
    assert flagged <= 3


def test_aa_test_is_calibrated_at_the_final_look(null_experiments: dict[str, np.ndarray]) -> None:
    sims = null_experiments
    reps = sims["n_a"].shape[0]
    res = two_proportion_ztest(sims["x_a"][:, -1], sims["n_a"][:, -1], sims["x_b"][:, -1], sims["n_b"][:, -1])
    assert abs(np.mean(res.p_value < 0.05) - 0.05) < 4 * math.sqrt(0.05 * 0.95 / reps)
    assert abs(res.diff.mean()) < 4 * res.diff.std() / math.sqrt(reps)
    assert abs(res.z.std() - 1.0) < 0.05


def test_peeking_obf_and_always_valid_on_aa_trajectories(null_experiments: dict[str, np.ndarray]) -> None:
    sims = null_experiments
    reps, days = sims["n_a"].shape
    res = two_proportion_ztest(sims["x_a"], sims["n_a"], sims["x_b"], sims["n_b"])
    tolerance = 4 * math.sqrt(0.05 * 0.95 / reps)

    # Stopping at the first daily p < 0.05 multiplies the false-positive rate.
    assert np.mean((np.abs(res.z) > norm.isf(0.025)).any(axis=1)) > 0.25

    # Pre-registered weekly looks with O'Brien-Fleming boundaries keep the level.
    weekly = np.array([6, 13, 20, 27])
    info = (sims["n_a"] + sims["n_b"])[0, weekly] / 360_000
    bounds = group_sequential_boundaries(info, alpha=0.05)
    assert abs(np.mean((np.abs(res.z[:, weekly]) >= bounds).any(axis=1)) - 0.05) < tolerance

    # So do daily looks, with boundaries computed for 28 looks.
    daily_bounds = group_sequential_boundaries((np.arange(days) + 1) / days, alpha=0.05)
    assert abs(np.mean((np.abs(res.z) >= daily_bounds).any(axis=1)) - 0.05) < tolerance

    # The always-valid p-value may be watched continuously; it is conservative at 28 looks.
    p = always_valid_p(res.diff, res.se**2, tau2=0.003**2)
    assert p.shape == (reps, days)
    assert np.all(np.diff(p, axis=1) <= 0)
    assert np.mean(p[:, -1] < 0.05) <= 0.05


def test_unit_level_arrays_agree_with_the_counts(twin: Twin) -> None:
    sim = twin.simulate_ab(30_000, np.random.default_rng(6), days=10, return_units=True)
    arm, y_obs, idx, day = sim["arm"], sim["y_obs"], sim["idx"], sim["day"]
    assert arm.shape == y_obs.shape == idx.shape == day.shape == (30_000,)
    assert set(np.unique(arm)) == {0, 1}
    assert sim["n_b"][-1] == arm.sum()
    assert sim["x_a"][-1] == y_obs[arm == 0].sum()
    assert sim["x_b"][-1] == y_obs[arm == 1].sum()
    assert sim["n_a"][3] == np.sum((arm == 0) & (day <= 3))
    disc = twin.flag_a[idx] != twin.flag_b[idx]
    assert np.array_equal(disc, sim["discordant"])
    assert sim["n_disc_b"][-1] == np.sum(disc & (arm == 1))
    assert sim["x_disc_a"][-1] == np.sum(y_obs[disc & (arm == 0)])
    # An observed readmission requires a true readmission; an unflagged true readmission is always observed.
    assert np.all(y_obs <= twin.y[idx])
    called = np.where(arm == 1, twin.flag_b[idx], twin.flag_a[idx])
    assert np.array_equal(y_obs[~called], twin.y[idx][~called].astype(np.int8))
    avoided = 1 - y_obs[called & twin.y[idx]].mean()
    assert avoided == pytest.approx(twin.p_avoid, abs=0.06)


def test_unit_level_and_count_engines_have_the_same_distribution(twin: Twin) -> None:
    rng = np.random.default_rng(7)
    reps, n_total = 400, 20_000
    unit_runs = (twin.simulate_ab(n_total, rng, days=2, return_units=True) for _ in range(reps))
    from_units = np.array([run["x_b"][-1] for run in unit_runs])
    from_counts = twin.simulate_ab_many(n_total, reps, rng, days=2)["x_b"][:, -1]
    pooled_se = math.sqrt((from_units.var(ddof=1) + from_counts.var(ddof=1)) / reps)
    assert abs(from_units.mean() - from_counts.mean()) < 4 * pooled_se
    assert from_units.std(ddof=1) == pytest.approx(from_counts.std(ddof=1), rel=0.2)


def test_patient_level_randomisation_gives_one_arm_and_one_outcome_per_patient(twin: Twin) -> None:
    sim = twin.simulate_ab(80_000, np.random.default_rng(8), unit="patient", return_units=True)
    cluster, arm, y_obs = sim["cluster"], sim["arm"], sim["y_obs"]
    n_clusters = int(cluster.max()) + 1
    visits = np.bincount(cluster, minlength=n_clusters)
    in_b = np.bincount(cluster, weights=arm, minlength=n_clusters)
    events = np.bincount(cluster, weights=y_obs, minlength=n_clusters)
    assert np.all((in_b == 0) | (in_b == visits))
    assert np.all((events == 0) | (events == visits))
    assert visits.max() > 1  # the same real patient really is drawn several times
    assert 0.45 < arm.mean() < 0.55


def test_duplicate_patient_rows_share_an_arm_under_patient_randomisation() -> None:
    twin = Twin(
        y=[1, 0, 1, 0, 1, 0],
        flag_a=[1, 0, 0, 1, 0, 0],
        flag_b=[1, 1, 0, 0, 1, 0],
        score_a=[0.3, 0.1, 0.1, 0.4, 0.1, 0.05],
        patient_ids=["p1", "p1", "p2", "p2", "p3", "p3"],
    )
    sim = twin.simulate_ab(3_000, np.random.default_rng(9), unit="patient", return_units=True)
    for code in np.unique(sim["cluster"]):
        assert np.unique(sim["arm"][sim["cluster"] == code]).size == 1
    assert int(sim["cluster"].max()) == 2


def test_null_simulation_uses_the_champion_in_both_arms(twin: Twin) -> None:
    sim = twin.simulate_ab(40_000, np.random.default_rng(10), null=True, return_units=True)
    idx, y_obs = sim["idx"], sim["y_obs"]
    not_called_by_a = ~twin.flag_a[idx]
    assert np.array_equal(y_obs[not_called_by_a], twin.y[idx][not_called_by_a].astype(np.int8))
