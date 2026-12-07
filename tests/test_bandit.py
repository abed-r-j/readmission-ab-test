"""Thompson sampling: posterior probabilities, allocation, IPW estimation and regret."""

from __future__ import annotations

import math

import numpy as np
import pytest

from readmit_ab.stats.bandit import ipw_rates, prob_b_better, prob_b_better_exact, thompson_share
from readmit_ab.stats.twin import Twin


@pytest.fixture(scope="module")
def twin() -> Twin:
    return Twin.synthetic(n_patients=10_000, base_rate=0.09, seed=7)


def test_identical_evidence_gives_an_even_chance() -> None:
    rng = np.random.default_rng(0)
    assert prob_b_better(90, 910, 90, 910, rng) == pytest.approx(0.5, abs=0.015)
    assert prob_b_better(0, 0, 0, 0, rng) == pytest.approx(0.5, abs=0.015)
    assert prob_b_better_exact(90, 910, 90, 910) == pytest.approx(0.5, abs=1e-6)
    assert prob_b_better_exact(0, 0, 0, 0) == pytest.approx(0.5, abs=1e-4)


def test_lower_readmission_rate_wins_by_default() -> None:
    rng = np.random.default_rng(1)
    assert prob_b_better(900, 9_100, 700, 9_300, rng) > 0.999
    assert prob_b_better(700, 9_300, 900, 9_100, rng) < 0.001
    assert prob_b_better(900, 9_100, 700, 9_300, rng, lower_is_better=False) < 0.001


def test_monte_carlo_probability_matches_the_exact_integral() -> None:
    rng = np.random.default_rng(2)
    exact = prob_b_better_exact(900, 9_100, 850, 9_150)
    estimate = prob_b_better(900, 9_100, 850, 9_150, rng, n_draws=200_000)
    assert 0.8 < exact < 0.95
    assert abs(estimate - exact) < 4 * math.sqrt(exact * (1 - exact) / 200_000)
    assert prob_b_better_exact(900, 9_100, 850, 9_150, lower_is_better=False) == pytest.approx(1 - exact)


def test_probability_is_reproducible_for_a_given_generator_state() -> None:
    first = prob_b_better(10, 90, 12, 88, np.random.default_rng(3))
    second = prob_b_better(10, 90, 12, 88, np.random.default_rng(3))
    assert first == second


def test_one_readmission_against_one_recovery_has_a_closed_form() -> None:
    # theta_a ~ Beta(2, 1), theta_b ~ Beta(1, 2): P(theta_b < theta_a) = 5/6.
    assert prob_b_better_exact(1, 0, 0, 1) == pytest.approx(5 / 6, abs=1e-4)
    estimate = prob_b_better(1, 0, 0, 1, np.random.default_rng(4), n_draws=200_000)
    assert estimate == pytest.approx(5 / 6, abs=0.004)


def test_thompson_share_is_clipped_to_keep_both_arms_alive() -> None:
    rng = np.random.default_rng(5)
    assert thompson_share(900, 9_100, 600, 9_400, rng) == 0.95
    assert thompson_share(600, 9_400, 900, 9_100, rng) == 0.05
    assert thompson_share(600, 9_400, 900, 9_100, rng, min_share=0.2) == 0.2
    middle = thompson_share(90, 910, 88, 912, rng)
    assert 0.05 < middle < 0.95
    with pytest.raises(ValueError):
        thompson_share(1, 1, 1, 1, rng, min_share=0.7)
    with pytest.raises(ValueError):
        prob_b_better(-1, 1, 1, 1, rng)


def test_ipw_with_constant_propensity_equals_the_arm_means() -> None:
    rng = np.random.default_rng(6)
    y = rng.binomial(1, 0.1, 5_000)
    arm = np.where(rng.random(5_000) < 0.5, "b", "a")
    res = ipw_rates(y, arm, np.full(5_000, 0.5))
    assert res["rate_a"] == pytest.approx(y[arm == "a"].mean())
    assert res["rate_b"] == pytest.approx(y[arm == "b"].mean())
    assert res["diff"] == pytest.approx(res["rate_b"] - res["rate_a"])
    assert res["ess_a"] == pytest.approx(np.sum(arm == "a"))
    assert {"rate_a", "rate_b", "diff", "rate_a_ht", "rate_b_ht", "diff_ht"} <= set(res)


def test_ipw_removes_the_bias_of_time_varying_allocation() -> None:
    # Two periods with different base rates and different allocation shares (Simpson's paradox):
    # arm B is truly 2 points better in both periods but receives most of its traffic when the
    # base rate is high, so its raw average looks worse.
    rng = np.random.default_rng(7)
    n = 200_000
    period = np.repeat([0, 1], n)
    share_b = np.where(period == 0, 0.1, 0.9)
    base = np.where(period == 0, 0.05, 0.20)
    is_b = rng.random(2 * n) < share_b
    y = rng.random(2 * n) < base - 0.02 * is_b
    propensity = np.where(is_b, share_b, 1 - share_b)

    naive = y[is_b].mean() - y[~is_b].mean()
    res = ipw_rates(y, is_b.astype(int), propensity)
    assert naive > 0.05  # wrong sign
    assert res["diff"] == pytest.approx(-0.02, abs=0.004)
    assert res["diff_ht"] == pytest.approx(-0.02, abs=0.006)
    assert res["rate_a"] == pytest.approx(0.125, abs=0.003)
    assert res["ess_b"] < is_b.sum()


def test_ipw_validates_its_inputs() -> None:
    with pytest.raises(ValueError):
        ipw_rates([1, 0], ["a", "b"], [0.5, 0.0])
    with pytest.raises(ValueError):
        ipw_rates([1, 0], ["a", "b"], [0.5])
    with pytest.raises(ValueError):
        ipw_rates([], [], [])


def test_bandit_output_structure_and_accounting(twin: Twin) -> None:
    rng = np.random.default_rng(8)
    days, n_total = 20, 40_000
    out = twin.simulate_bandit(n_total, rng, days=days, policy="thompson", label_delay_days=2)
    for key in ("share_b", "n_a", "n_b", "x_a", "x_b", "cumulative_regret", "regret_daily", "propensity_b"):
        assert out[key].shape == (days,)
    assert np.all(out["share_b"][:3] == 0.5)  # nothing is labelled before day label_delay + 1
    assert np.all((out["share_b"] >= 0.05) & (out["share_b"] <= 0.95))
    assert out["n_a"][-1] + out["n_b"][-1] == n_total
    assert np.all(np.diff(out["n_a"]) >= 0)
    assert np.all(out["x_a"] <= out["n_a"])
    assert np.array_equal(np.cumsum(out["n_b_daily"]), out["n_b"])
    # Unit-level arrays are consistent with the daily counts.
    assert out["arm"].shape == out["y_obs"].shape == out["propensity"].shape == out["day"].shape == (n_total,)
    assert out["arm"].sum() == out["n_b"][-1]
    assert out["y_obs"][out["arm"] == 0].sum() == out["x_a"][-1]
    assert out["y_obs"][out["arm"] == 1].sum() == out["x_b"][-1]
    in_b = out["arm"] == 1
    assert np.allclose(out["propensity"][in_b], out["share_b"][out["day"][in_b]])
    assert np.allclose(out["propensity"][~in_b], 1 - out["share_b"][out["day"][~in_b]])
    # Regret: every visit served by A costs p_avoid * (flag_b - flag_a) * y in expectation.
    assert out["cumulative_regret"][-1] == pytest.approx(out["regret_daily"].sum())
    assert "arm" not in twin.simulate_bandit(5_000, rng, days=5, return_units=False)


def test_bandit_policies_validate_arguments(twin: Twin) -> None:
    rng = np.random.default_rng(9)
    with pytest.raises(ValueError):
        twin.simulate_bandit(1_000, rng, policy="epsilon")
    with pytest.raises(ValueError):
        twin.simulate_bandit(1_000, rng, policy="thompson", commit_after=3)
    with pytest.raises(ValueError):
        twin.simulate_bandit(1_000, rng, days=10, policy="fixed", commit_after=11)


def test_fixed_split_regret_matches_its_expectation(twin: Twin) -> None:
    rng = np.random.default_rng(10)
    n_total = 400_000
    out = twin.simulate_bandit(n_total, rng, days=28, policy="fixed")
    assert np.all(out["share_b"] == 0.5)
    # Each visit served by A costs p_avoid * y * (flag_b - flag_a) in expectation: the mean of that
    # quantity over patients is minus the true effect, and its spread gives the Monte-Carlo error.
    per_visit = twin.p_avoid * twin.y * (twin.flag_b.astype(float) - twin.flag_a)
    assert per_visit.mean() == pytest.approx(-twin.true_effect())
    n_a = out["n_a"][-1]
    assert abs(out["cumulative_regret"][-1] - n_a * per_visit.mean()) < 4 * per_visit.std() * math.sqrt(n_a)
    assert out["cumulative_regret"][-1] == pytest.approx(0.5 * n_total * -twin.true_effect(), rel=0.15)
    assert np.all(np.diff(out["cumulative_regret"]) > 0)


def test_oracle_has_no_regret_and_commit_stops_exploring(twin: Twin) -> None:
    rng = np.random.default_rng(11)
    oracle = twin.simulate_bandit(100_000, rng, days=28, policy="oracle")
    assert np.all(oracle["share_b"] == 1.0)
    assert oracle["cumulative_regret"][-1] == 0.0
    assert oracle["n_a"][-1] == 0

    commit = twin.simulate_bandit(800_000, rng, days=56, policy="fixed", commit_after=28)
    assert np.all(commit["share_b"][:28] == 0.5)
    assert np.all(commit["share_b"][28:] == commit["share_b"][28])
    assert commit["share_b"][28] in (0.0, 1.0)
    if commit["share_b"][28] == 1.0:
        assert commit["cumulative_regret"][-1] == pytest.approx(commit["cumulative_regret"][27])


def test_thompson_sampling_reduces_regret_and_ipw_stays_consistent(twin: Twin) -> None:
    rng = np.random.default_rng(12)
    reps, n_total, days = 30, 600_000, 56
    truth = twin.true_effect()
    regret = {"fixed": [], "thompson": [], "thompson_triggered": []}
    final_share = {"thompson": [], "thompson_triggered": []}
    ipw_diff = []
    for _ in range(reps):
        for policy in regret:
            units = policy == "thompson"
            out = twin.simulate_bandit(n_total, rng, days=days, policy=policy, return_units=units)
            regret[policy].append(out["cumulative_regret"][-1])
            if policy in final_share:
                final_share[policy].append(out["final_share_b"])
            if policy == "thompson":
                ipw_diff.append(ipw_rates(out["y_obs"], out["arm"], out["propensity"])["diff"])
    mean_regret = {policy: float(np.mean(values)) for policy, values in regret.items()}
    assert mean_regret["thompson"] < 0.7 * mean_regret["fixed"]
    assert mean_regret["thompson_triggered"] < 0.7 * mean_regret["fixed"]
    # Discordant-only posteriors learn at least as fast as posteriors diluted by concordant patients.
    assert mean_regret["thompson_triggered"] < mean_regret["thompson"] * 1.1
    assert np.mean(final_share["thompson"]) > 0.7
    assert np.mean(final_share["thompson_triggered"]) > 0.8
    # The self-normalised IPW estimate stays centred on the true effect despite adaptivity.
    ipw_diff = np.asarray(ipw_diff)
    assert abs(ipw_diff.mean() - truth) < 4 * ipw_diff.std(ddof=1) / math.sqrt(reps) + 2e-4
