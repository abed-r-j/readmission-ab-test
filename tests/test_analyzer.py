"""Tests of the live analyzer: the pure snapshot computation on synthetic aggregates, the SQL
aggregation on a temporary SQLite file built with the spec schema, and the Prometheus / JSON export."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from prometheus_client import CollectorRegistry

pytest.importorskip("readmit_ab.stats.tests", reason="statistics library (STATS) not available yet")
pytest.importorskip("readmit_ab.stats.sequential", reason="statistics library (STATS) not available yet")
pytest.importorskip("readmit_ab.stats.triggered", reason="statistics library (STATS) not available yet")

from readmit_ab import analyzer as an

SCHEMA = """
CREATE TABLE exposures(user_id TEXT PRIMARY KEY, patient_nbr TEXT, variant TEXT, bucket INTEGER,
    propensity REAL, sim_day INTEGER, score REAL, flagged INTEGER, score_shadow REAL,
    flagged_shadow INTEGER, model_version TEXT, latency_ms REAL, served INTEGER, ts REAL);
CREATE TABLE outcomes(user_id TEXT PRIMARY KEY, readmitted INTEGER, sim_day INTEGER, ts REAL);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
"""


def settings(**overrides: Any) -> SimpleNamespace:
    """Only the attributes the analyzer reads, so these tests do not depend on environment variables."""
    base: dict[str, Any] = {
        "experiment_id": "test-exp",
        "alpha": 0.05,
        "mde_abs": 0.003,
        "planned_n_per_arm": 100_000,
        "planned_days": 28,
        "n_looks": 4,
        "treatment_share": 0.5,
        "state_dir": "/state",
        "exposure_db": "/state/exposure.db",
        "analyzer_interval_s": 5,
        "analyzer_port": 9105,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def arm(
    exposed: int,
    readmissions: int,
    *,
    outcomes: int | None = None,
    flag_share: float = 0.15,
    disc_share: float = 0.2,
    disc_readmissions: int | None = None,
    latency: float | None = 12.0,
) -> dict[str, Any]:
    n_out = exposed if outcomes is None else outcomes
    disc_n = round(disc_share * n_out)
    return {
        "exposed": exposed,
        "served": exposed,
        "flagged": round(flag_share * exposed),
        "outcomes": n_out,
        "readmissions": readmissions,
        "latency_mean_ms": latency,
        "trig_n": n_out,
        "trig_disc_n": disc_n,
        "trig_disc_readmissions": round(0.12 * disc_n) if disc_readmissions is None else disc_readmissions,
    }


def latency(p95_a: float = 20.0, p95_b: float = 25.0, *, batch: bool = False) -> dict[str, Any]:
    """Latency block of an aggregate, as :func:`an.latency_summary` returns it (budget 100 ms)."""
    guarded = p95_b - p95_a if batch else p95_b
    return {
        "mode": "batch" if batch else "single",
        "rule": "p95(B) - p95(A) <= budget (batch calls)" if batch else "p95(B) <= budget",
        "budget_ms": 100.0,
        "n_calls": {"a": 400, "b": 400},
        "p95_ms": {"a": p95_a, "b": p95_b},
        "guarded_ms": guarded,
        "ok": guarded <= 100.0,
    }


_HEALTHY = latency()


def spread(total: int, n_days: int) -> list[int]:
    """``total`` split over ``n_days`` as evenly as integers allow (the first days get the remainder)."""
    base, extra = divmod(total, n_days)
    return [base + (i < extra) for i in range(n_days)]


def per_day(value: int | list[int], n_days: int) -> list[int]:
    return [value] * n_days if isinstance(value, int) else list(value)


def daily_rows(
    n_days: int,
    n_a: int | list[int],
    n_b: int | list[int],
    x_a: int | list[int],
    x_b: int | list[int],
    *,
    outcome_days: int | None = None,
) -> list[dict[str, Any]]:
    """Rows of ``aggregate["daily"]``: exposures and readmissions per day (one number = same every day).

    Outcomes have arrived for the first ``outcome_days`` exposure days only (all of them by default);
    the later days are still inside the label delay and count as exposures without outcome.
    """
    received = n_days if outcome_days is None else outcome_days
    rows = []
    for variant, exposed, readmitted in (("a", n_a, x_a), ("b", n_b, x_b)):
        for day, (n, x) in enumerate(zip(per_day(exposed, n_days), per_day(readmitted, n_days), strict=True)):
            if n == 0:
                continue  # GROUP BY returns no row for a day on which the arm saw nobody
            arrived = day < received
            rows.append(
                {
                    "day": day,
                    "variant": variant,
                    "exposed": n,
                    "outcomes": n if arrived else 0,
                    "readmissions": x if arrived else 0,
                }
            )
    return sorted(rows, key=lambda row: (row["day"], row["variant"]))


def aggregate_of_daily(rows: list[dict[str, Any]], **arm_options: Any) -> dict[str, Any]:
    """Aggregate whose totals are the sums of the per-day rows, with a healthy latency block."""
    arms = {}
    for variant in ("a", "b"):
        mine = [row for row in rows if row["variant"] == variant]
        arms[variant] = arm(
            sum(row["exposed"] for row in mine),
            sum(row["readmissions"] for row in mine),
            outcomes=sum(row["outcomes"] for row in mine),
            **arm_options,
        )
    return {
        "variants": arms,
        "expected_share_b": arms["b"]["exposed"] / max(1, arms["a"]["exposed"] + arms["b"]["exposed"]),
        "current_day": max(row["day"] for row in rows),
        "latency": _HEALTHY,
        "daily": rows,
    }


def aggregate_of(
    a: dict[str, Any],
    b: dict[str, Any],
    day: int | None = 27,
    latency: dict[str, Any] | None = _HEALTHY,
) -> dict[str, Any]:
    """Aggregate with a healthy latency block by default, so outcome tests are not about guardrails.

    The per-day rows spread the totals of each arm evenly over the days 0 to ``day``, so with the
    default (28 days, every outcome received) the experiment is complete and the cumulative rates are
    the same at every look.  Outcomes an arm is still waiting for belong to its latest exposures.
    """
    daily: list[dict[str, Any]] = []
    n_days = 0 if day is None else day + 1
    for variant, counts in (("a", a), ("b", b)):
        waiting = counts["exposed"] - counts["outcomes"]
        exposed = spread(counts["exposed"], n_days) if n_days else []
        with_outcome = [d for d in range(n_days) if sum(exposed[d:]) > waiting]
        readmitted = iter(spread(counts["readmissions"], len(with_outcome)) if with_outcome else [])
        for d in range(n_days):
            outcomes = max(0, min(exposed[d], sum(exposed[d:]) - waiting))
            row = {"day": d, "variant": variant, "exposed": exposed[d], "outcomes": outcomes}
            daily.append({**row, "readmissions": next(readmitted) if outcomes else 0})
    return {
        "variants": {"a": a, "b": b},
        "expected_share_b": 0.5,
        "current_day": day,
        "latency": latency,
        "daily": [row for row in daily if row["exposed"]],
    }


# --------------------------------------------------------------------------------------------------
# compute_snapshot
# --------------------------------------------------------------------------------------------------
def test_null_case_at_full_information_keeps_the_champion() -> None:
    snap = an.compute_snapshot(aggregate_of(arm(100_000, 9_000), arm(100_000, 9_010)), settings())
    assert snap["variants"]["a"]["readmission_rate"] == pytest.approx(0.09)
    assert snap["variants"]["b"]["flag_rate"] == pytest.approx(0.15)
    assert snap["effect_pp"] == pytest.approx(0.01)
    assert snap["effect_ci_low_pp"] < 0.0 < snap["effect_ci_high_pp"]
    assert abs(snap["z"]) < 1.0 and snap["p_value"] > 0.5
    assert snap["always_valid_p"] == pytest.approx(1.0)
    assert snap["always_valid_ci_low_pp"] < snap["effect_ci_low_pp"]  # anytime validity costs width
    assert snap["always_valid_ci_high_pp"] > snap["effect_ci_high_pp"]
    assert snap["information_fraction"] == 1.0
    assert snap["obf_boundary_z"] == pytest.approx(1.96, abs=0.001)
    assert snap["srm_flagged"] is False and snap["srm_p_value"] == pytest.approx(1.0)
    assert snap["decision"] == an.DECISION_KEEP_A
    assert "day 28 reached without crossing" in snap["decision_reason"]
    assert snap["sequential"]["complete"] is True and snap["seq_looks_done"] == 4
    assert math.isnan(snap["seq_stopped_at_look"])
    assert snap["planned_n_per_arm"] == 100_000 and snap["current_day"] == 27


def test_effect_case_at_full_information_ships_the_challenger() -> None:
    a = arm(100_000, 9_000, disc_readmissions=2_400)
    b = arm(100_000, 8_400, disc_readmissions=1_800)
    snap = an.compute_snapshot(aggregate_of(a, b), settings())
    assert snap["effect_pp"] == pytest.approx(-0.6)
    assert snap["effect_ci_high_pp"] < 0.0
    assert snap["z"] < -3.0 and snap["p_value"] < 0.001
    assert snap["always_valid_p"] < 0.05
    assert snap["always_valid_ci_high_pp"] < 0.0
    assert snap["decision"] == an.DECISION_SHIP_B
    # The rule of record: z = -2.5 at look 1 (boundary 4.33), -3.43 at look 2 (boundary 2.96).
    assert snap["seq_stopped_at_look"] == 2
    assert "look 2 (day 14): z = -3.43, O'Brien-Fleming boundary 2.96" in snap["decision_reason"]
    assert "B reduces readmissions" in snap["decision_reason"]
    # Triggered analysis: 20% discordant, effect among them (9% - 12%), ITT = share * effect.
    assert snap["triggered_share"] == pytest.approx(0.2)
    assert snap["triggered_effect_pp"] == pytest.approx(0.2 * (1_800 / 20_000 - 2_400 / 20_000) * 100)
    assert snap["triggered_ci_low_pp"] < snap["triggered_effect_pp"] < snap["triggered_ci_high_pp"]
    triggered_width = snap["triggered_ci_high_pp"] - snap["triggered_ci_low_pp"]
    assert triggered_width < snap["effect_ci_high_pp"] - snap["effect_ci_low_pp"]  # variance reduction


def test_a_harmful_challenger_is_not_shipped() -> None:
    snap = an.compute_snapshot(aggregate_of(arm(100_000, 9_000), arm(100_000, 9_700)), settings())
    assert snap["effect_pp"] > 0 and snap["p_value"] < 0.05
    assert snap["decision"] == an.DECISION_KEEP_A
    assert snap["seq_stopped_at_look"] == 2  # a boundary crossed against B stops the test as well
    assert "boundary crossed at look 2 (day 14)" in snap["decision_reason"]
    assert "increases" in snap["decision_reason"]


def test_fixed_horizon_significance_does_not_stop_the_test_early() -> None:
    """p < 0.05 at 10% information is exactly what peeking produces; no look has been reached yet."""
    snap = an.compute_snapshot(aggregate_of(arm(10_000, 900), arm(10_000, 815), day=2), settings())
    assert snap["information_fraction"] == pytest.approx(0.1)
    assert snap["p_value"] < 0.05
    assert snap["always_valid_p"] > 0.05
    assert abs(snap["z"]) < snap["obf_boundary_z"]
    assert snap["seq_looks_done"] == 0 and snap["sequential"]["looks"] == []
    assert snap["decision"] == an.DECISION_RUNNING
    assert "0 of 4 looks evaluated" in snap["decision_reason"]
    assert "next is look 1, evaluated once day 7 is over" in snap["decision_reason"]


def test_an_always_valid_rejection_between_looks_does_not_stop_the_test() -> None:
    """Section 5 of the design: between looks the always-valid p-value is evidence, not a stopping rule.

    Day 11 of 28 with 40% of the planned sample: the mixture SPRT rejects (p about 0.03), look 1 was
    taken at day 7 with z = -2.8 against a boundary of 4.3, and look 2 is three days away.
    """
    snap = an.compute_snapshot(aggregate_of(arm(40_000, 3_600), arm(40_000, 3_320), day=10), settings())
    assert snap["information_fraction"] == pytest.approx(0.4)
    assert snap["always_valid_p"] < 0.05 and snap["p_value"] < 0.001
    (look,) = snap["sequential"]["looks"]
    assert look["look"] == 1 and look["day_index"] == 7 and look["crossed"] is False
    assert look["z"] == pytest.approx(-2.81, abs=0.02) and look["boundary_z"] == pytest.approx(4.29, abs=0.02)
    assert snap["decision"] == an.DECISION_RUNNING
    assert "1 of 4 looks evaluated, no boundary crossed; next is look 2" in snap["decision_reason"]


def test_always_valid_p_is_a_running_minimum_across_polls_and_never_decides() -> None:
    agg = aggregate_of(arm(10_000, 900), arm(10_000, 890), day=2)
    fresh = an.compute_snapshot(agg, settings())
    carried = an.compute_snapshot(agg, settings(), prior_always_valid_p=0.01)
    assert fresh["always_valid_p"] > 0.5
    assert carried["always_valid_p"] == pytest.approx(0.01)  # still published as evidence
    assert carried["decision"] == fresh["decision"] == an.DECISION_RUNNING
    assert carried["decision_reason"] == fresh["decision_reason"]


def test_z_just_under_the_final_boundary_keeps_the_champion() -> None:
    """z = -1.97 at the full sample: below alpha for a single z-test, short of the final boundary 2.014.

    The former live rule shipped B here (plain z-test at the planned sample), and also whenever an
    earlier always-valid rejection had been carried over; the pre-registered rule keeps A in both cases.
    """
    agg = aggregate_of(arm(100_000, 9_000), arm(100_000, 8_750))
    for prior in (1.0, 0.01):
        snap = an.compute_snapshot(agg, settings(), prior_always_valid_p=prior)
        assert snap["information_fraction"] == 1.0 and snap["p_value"] < 0.05
        final = snap["sequential"]["looks"][-1]
        assert final["look"] == 4 and final["information_fraction"] == 1.0
        assert final["z"] == pytest.approx(snap["z"]) and 1.96 < abs(final["z"]) < final["boundary_z"]
        assert final["boundary_z"] == pytest.approx(2.014, abs=0.001)
        assert not any(look["crossed"] for look in snap["sequential"]["looks"])
        assert snap["decision"] == an.DECISION_KEEP_A
        assert snap["decision_reason"] == "day 28 reached without crossing a boundary (4 looks)"
    assert snap["always_valid_p"] == pytest.approx(0.01)


# --------------------------------------------------------------------------------------------------
# Pre-registered looks on a log that is still being written
# --------------------------------------------------------------------------------------------------
#: 3,571 patients per arm and per day is the plan of ``settings()``: 100,000 per arm over 28 days.
PER_DAY = 3_571


def looks_of(rows: list[dict[str, Any]], **overrides: Any) -> dict[str, Any]:
    return an.sequential_looks(rows, settings(**overrides))


def test_a_look_waits_for_its_outcomes_and_for_the_next_day() -> None:
    """Label delay: day 14 is in the log long before the look of day 14 can be evaluated."""
    steady = {"n_a": PER_DAY, "n_b": PER_DAY, "x_a": 321, "x_b": 300}
    # Day 16 is being served, outcomes have arrived up to day 12: only the look of day 7 is mature.
    waiting = looks_of(daily_rows(16, **steady, outcome_days=12))
    assert [look["day_index"] for look in waiting["looks"]] == [7]
    assert waiting["decision"] == "running" and waiting["complete"] is False
    # Two days later the outcomes of day 14 are in: the second look is evaluated, with the counts of
    # the first 14 days only (z does not include the outcomes of days 15 and 16).
    arrived = looks_of(daily_rows(18, **steady, outcome_days=16))
    assert [look["day_index"] for look in arrived["looks"]] == [7, 14]
    assert arrived["looks"][0] == waiting["looks"][0]  # a mature look never changes
    assert arrived["looks"][1]["information_fraction"] == pytest.approx(14 * 2 * PER_DAY / 200_000)
    exactly_14_days = looks_of(daily_rows(15, **steady))
    assert arrived["looks"][1] == exactly_14_days["looks"][1]
    # One outcome of day 3 never arrived: nothing from day 3 on is final, so no look is evaluated.
    rows = daily_rows(18, **steady, outcome_days=16)
    next(row for row in rows if row["day"] == 2 and row["variant"] == "b")["outcomes"] -= 1
    assert looks_of(rows)["looks"] == []


def test_the_last_day_in_the_log_is_not_mature_until_another_day_follows() -> None:
    """Day 14 with every outcome received but no day 15 yet: more patients of day 14 may still come."""
    steady = {"n_a": PER_DAY, "n_b": PER_DAY, "x_a": 321, "x_b": 300}
    assert [look["day_index"] for look in looks_of(daily_rows(14, **steady))["looks"]] == [7]
    assert [look["day_index"] for look in looks_of(daily_rows(15, **steady))["looks"]] == [7, 14]


def test_fewer_days_than_planned_never_completes() -> None:
    """A run that ends at day 20 with every outcome in: two looks, no final analysis, still running."""
    rows = daily_rows(20, PER_DAY, PER_DAY, 321, 318)
    snap = an.compute_snapshot(aggregate_of_daily(rows), settings())
    assert snap["sequential"]["complete"] is False
    assert [look["day_index"] for look in snap["sequential"]["looks"]] == [7, 14]
    assert snap["decision"] == an.DECISION_RUNNING
    assert "2 of 4 looks evaluated" in snap["decision_reason"] and "next is look 3" in snap["decision_reason"]


def test_the_last_look_waits_for_the_last_outcomes() -> None:
    """All 28 days served, the outcomes of the last two still inside the label delay."""
    counts = {"n_a": PER_DAY, "n_b": PER_DAY, "x_a": 321, "x_b": 318}
    pending = an.compute_snapshot(aggregate_of_daily(daily_rows(28, **counts, outcome_days=26)), settings())
    assert pending["sequential"]["complete"] is False and pending["seq_looks_done"] == 3
    assert pending["decision"] == an.DECISION_RUNNING and "next is look 4" in pending["decision_reason"]
    done = an.compute_snapshot(aggregate_of_daily(daily_rows(28, **counts)), settings())
    assert done["sequential"]["complete"] is True and done["seq_looks_done"] == 4
    assert done["decision"] == an.DECISION_KEEP_A and "without crossing" in done["decision_reason"]
    # A run longer than planned with outcomes pending: day 28 is mature, but the last look is the
    # final analysis and waits for the end of the log.
    longer = an.compute_snapshot(aggregate_of_daily(daily_rows(31, **counts, outcome_days=29)), settings())
    assert longer["seq_looks_done"] == 3 and longer["decision"] == an.DECISION_RUNNING
    assert "next is look 4, the final analysis" in longer["decision_reason"]


def test_the_final_look_is_not_taken_on_day_28_of_a_longer_log() -> None:
    """31 days served.  B is far ahead on the first 28 and loses it on the last 3.

    While the outcomes of days 30 and 31 are pending, day 28 is mature and its z is beyond any
    boundary.  Offline, the final look of this log is on day 31, where nothing is crossed.  The live
    rule must not report "ship B" from day 28 and withdraw it two days later.
    """
    x_b = [300] * 28 + [1_000] * 3  # 8.4% for 28 days, 28% on the last three; A stays at 9.0%
    rows = daily_rows(31, PER_DAY, PER_DAY, 321, x_b, outcome_days=29)
    cfg = settings(n_looks=1)  # a single look: the final analysis
    pending = an.compute_snapshot(aggregate_of_daily(rows), cfg)
    assert pending["sequential"]["looks"] == [] and pending["decision"] == an.DECISION_RUNNING
    done = an.compute_snapshot(aggregate_of_daily(daily_rows(31, PER_DAY, PER_DAY, 321, x_b)), cfg)
    (final,) = done["sequential"]["looks"]
    assert final["day_index"] == 31 and final["information_fraction"] == 1.0
    assert final["z"] > 0 and final["crossed"] is True and done["decision"] == an.DECISION_KEEP_A
    # With the four planned looks the interim looks of days 7, 14 and 21 are still evaluated.
    four = an.compute_snapshot(aggregate_of_daily(rows), settings())
    assert [look["day_index"] for look in four["sequential"]["looks"]] == [7, 14, 21]


def test_a_crossing_is_final() -> None:
    """B is ahead for two weeks (crosses at look 2), then loses all of it: the stop of look 2 stands."""
    x_b = [300] * 14 + [342] * 14  # 8.4% for two weeks, 9.6% afterwards; A stays at 9.0%
    rows = daily_rows(28, PER_DAY, PER_DAY, 321, x_b)
    at_look_2 = an.compute_snapshot(aggregate_of_daily(rows[: 2 * 15]), settings())  # days 1 to 15
    assert at_look_2["seq_stopped_at_look"] == 2 and at_look_2["decision"] == an.DECISION_SHIP_B
    final = an.compute_snapshot(aggregate_of_daily(rows), settings())
    crossed = [look["crossed"] for look in final["sequential"]["looks"]]
    assert crossed == [False, True, False, False]
    assert abs(final["z"]) < 0.1 and final["sequential"]["complete"] is True
    assert final["seq_stopped_at_look"] == 2 and final["decision"] == an.DECISION_SHIP_B
    assert "boundary crossed at look 2 (day 14): z = -3.30" in final["decision_reason"]
    assert final["decision_reason"].split(";")[0] == at_look_2["decision_reason"].split(";")[0]


def test_an_interim_crossing_is_withdrawn_when_the_realised_sample_is_twice_the_plan() -> None:
    """Known limit of the rule, pinned here: the boundaries are recomputed at completion.

    The plan says 50,000 per arm, the log ends with 100,000.  After day 7 the look holds half of the
    planned sample (boundary 2.96) and z = -3.5 crosses it.  At completion the same look is a quarter
    of the realised sample (boundary 4.33), not crossed, and no later look crosses: the final live
    decision is the offline one, "keep A", and the earlier "ship B" is withdrawn.
    """
    cfg = settings(planned_n_per_arm=50_000)
    x_b = [289] * 7 + [333] * 21  # 8.1% for a week, 9.3% afterwards; A stays at 9.0%
    rows = daily_rows(28, PER_DAY, PER_DAY, 321, x_b)
    running = an.compute_snapshot(aggregate_of_daily(rows[: 2 * 8]), cfg)  # days 1 to 8
    (look,) = running["sequential"]["looks"]
    assert look["information_fraction"] == pytest.approx(0.5, abs=0.001)
    assert look["boundary_z"] < abs(look["z"]) < 4.33 and running["decision"] == an.DECISION_SHIP_B
    final = an.compute_snapshot(aggregate_of_daily(rows), cfg)
    first = final["sequential"]["looks"][0]
    assert first["z"] == look["z"] and first["information_fraction"] == pytest.approx(0.25)
    assert first["boundary_z"] == pytest.approx(4.33, abs=0.01) and first["crossed"] is False
    assert final["sequential"]["stopped_at_look"] is None and final["decision"] == an.DECISION_KEEP_A


@pytest.mark.parametrize("seed", range(40))
def test_random_logs_complete_equals_offline_and_unfinished_never_looks_too_early(seed: int) -> None:
    """Random plans and logs: day labels starting at 0 or 1 with gaps, days with a single arm or with
    nobody, fewer or more days than planned, a sample on, under or over the plan.

    Complete log: the live looks are the dictionary the offline analysis builds from the same counts.
    Unfinished log (label delay, sometimes one late outcome): every evaluated look sits on a day whose
    outcomes are all in and which is followed by a later day, never on the last planned look, and its
    z is the z the complete log gives at that position.
    """
    import random

    import numpy as np

    from readmit_ab.stats.sequential import group_sequential_decision
    from readmit_ab.stats.tests import z_from_counts

    rng = random.Random(seed)
    planned_days, n_looks = rng.choice([4, 7, 10, 28]), rng.choice([1, 2, 4, 5])
    n_days = rng.choice([planned_days, planned_days, rng.randint(1, 35), planned_days + rng.randint(1, 5)])
    labels, label = [], rng.choice([0, 1])
    for _ in range(n_days):
        label += rng.choice([1, 1, 1, 1, 3])
        labels.append(label)
    scale = rng.choice([3, 40, 400])
    counts = []  # per day: n_a, n_b, x_a, x_b
    for _ in labels:
        n_a, n_b = (rng.choice([0, rng.randint(0, scale), rng.randint(1, scale)]) for _ in "ab")
        counts.append((n_a, n_b, rng.randint(0, n_a), rng.randint(0, n_b) // rng.choice([1, 2])))
    total = sum(n_a + n_b for n_a, n_b, _, _ in counts)
    cfg = settings(
        planned_days=planned_days,
        n_looks=n_looks,
        planned_n_per_arm=max(1, round(total / 2 * rng.choice([0.5, 1.0, 1.0, 2.0]))),
    )

    def rows_of(n_seen: int, n_arrived: int) -> list[dict[str, Any]]:
        rows = []
        for i, (n_a, n_b, x_a, x_b) in enumerate(counts[:n_seen]):
            for variant, n, x in (("a", n_a, x_a), ("b", n_b, x_b)):
                if n:
                    arrived = i < n_arrived
                    row = {"day": labels[i], "variant": variant, "exposed": n}
                    rows.append({**row, "outcomes": n * arrived, "readmissions": x * arrived})
        return rows

    full = an.sequential_looks(rows_of(n_days, n_days), cfg)
    kept = [i for i, (n_a, n_b, _, _) in enumerate(counts) if n_a + n_b]  # days absent from the log
    cum = np.cumsum([counts[i] for i in kept], axis=0).reshape(-1, 4)
    effect, _, z = z_from_counts(cum[:, 2], cum[:, 0], cum[:, 3], cum[:, 1])
    offline = group_sequential_decision(
        [labels[i] for i in kept],
        cum[:, 0] + cum[:, 1],
        z,
        effect,
        planned_days=planned_days,
        n_looks=n_looks,
        planned_n_per_arm=cfg.planned_n_per_arm,
        alpha=cfg.alpha,
    )
    if len(kept) >= planned_days:
        assert full == offline
    else:
        assert full["complete"] is False and full["decision"] in {"running", offline["decision"]}
        assert full["looks"] == offline["looks"][: len(full["looks"])]

    n_seen = rng.randint(1, n_days)
    n_arrived = max(0, n_seen - rng.choice([0, 1, 2]))
    rows = rows_of(n_seen, n_arrived)
    if rows and rng.random() < 0.3:
        late = rng.choice(rows)
        late["outcomes"], late["readmissions"] = max(0, late["outcomes"] - 1), 0
    part = an.sequential_looks(rows, cfg)
    seen_days = sorted({row["day"] for row in rows})
    all_in = bool(rows) and all(row["outcomes"] == row["exposed"] for row in rows)
    assert part["complete"] is (all_in and len(seen_days) >= planned_days)
    for look in part["looks"]:
        day = seen_days[look["day_index"] - 1]
        assert look["day"] == day
        assert all(row["outcomes"] == row["exposed"] for row in rows if row["day"] <= day)
        if not part["complete"]:
            assert day != seen_days[-1] and look["day_index"] < planned_days
            assert look["z"] == full["looks"][look["look"] - 1]["z"]


def test_unequal_and_empty_arms_do_not_break_the_looks() -> None:
    """Thompson-like allocation: the share of B moves every day and B sees nobody on some days."""
    n_b = [3_000, 2_000, 0, 500, 0, 4_000, 6_000] * 4
    n_a = [7_142 - n for n in n_b]
    x_a = [round(0.09 * n) for n in n_a]
    x_b = [round(0.08 * n) for n in n_b]
    rows = daily_rows(28, n_a, n_b, x_a, x_b)
    agg = aggregate_of_daily(rows)
    snap = an.compute_snapshot(agg, settings())
    assert snap["srm_flagged"] is False  # judged against the logged propensities
    assert snap["seq_looks_done"] == 4 and snap["sequential"]["complete"] is True
    for look in snap["sequential"]["looks"]:
        assert math.isfinite(look["z"]) and math.isfinite(look["boundary_z"])
    assert snap["sequential"]["looks"][-1]["z"] == pytest.approx(snap["z"])
    assert snap["decision"] in {an.DECISION_SHIP_B, an.DECISION_KEEP_A}
    # An arm with no outcome at all: z is 0 at every look (no evidence), nothing crashes.
    only_a = looks_of(daily_rows(28, PER_DAY, 0, 321, 0))
    assert [look["z"] for look in only_a["looks"]] == [0.0] * 4 and only_a["decision"] == "keep_a"
    # Rows the query cannot produce are ignored instead of raising.
    odd = [{"day": None, "variant": "a", "exposed": 5}, {"day": 0, "variant": "c", "exposed": 5}, {}]
    assert looks_of(odd) == looks_of([]) == looks_of(None)
    assert looks_of([])["looks"] == [] and looks_of([])["information_vs_plan"] == 0.0


def test_sample_ratio_mismatch_wins_over_a_crossed_boundary() -> None:
    agg = aggregate_of(arm(52_000, 4_680), arm(48_000, 3_360))  # 9.0% against 7.0%
    snap = an.compute_snapshot(agg, settings())
    assert snap["seq_stopped_at_look"] == 1 and snap["sequential"]["decision"] == "ship_b"
    assert snap["srm_flagged"] is True
    assert snap["decision"] == an.DECISION_INVALID and "sample ratio mismatch" in snap["decision_reason"]


def test_sample_ratio_mismatch_invalidates_the_experiment() -> None:
    agg = aggregate_of(arm(52_000, 4_680), arm(48_000, 3_900))
    snap = an.compute_snapshot(agg, settings())
    assert snap["srm_chi2"] == pytest.approx((2_000**2) / 50_000 * 2)
    assert snap["srm_p_value"] < 0.001 and snap["srm_flagged"] is True
    assert snap["decision"] == an.DECISION_INVALID
    assert math.isfinite(snap["effect_pp"])  # still reported, but flagged as untrustworthy


def test_srm_uses_the_logged_propensities_not_the_configured_share() -> None:
    """Under Thompson sampling a 30/70 split is expected when the logged propensities say so."""
    agg = aggregate_of(arm(30_000, 2_700), arm(70_000, 6_000))
    agg["expected_share_b"] = 0.7
    assert an.compute_snapshot(agg, settings())["srm_flagged"] is False
    agg["expected_share_b"] = None  # falls back to the configured 50/50
    assert an.compute_snapshot(agg, settings())["srm_flagged"] is True


@pytest.mark.parametrize("agg", [{}, {"variants": {}}, an.empty_aggregate(), {"variants": {"a": None}}])
def test_missing_data_yields_nan_and_a_running_decision(agg: dict[str, Any]) -> None:
    snap = an.compute_snapshot(agg, settings())
    nan_keys = ("effect_pp", "z", "p_value", "srm_p_value", "triggered_effect_pp", "obf_boundary_z")
    for key in (*nan_keys, "current_day"):
        assert math.isnan(snap[key]), key
    assert snap["always_valid_p"] == 1.0 and snap["information_fraction"] == 0.0
    assert snap["variants"]["a"]["exposed"] == 0
    assert math.isnan(snap["variants"]["b"]["readmission_rate"])
    assert math.isnan(snap["variants"]["a"]["latency_mean_ms"])
    assert snap["sequential"]["looks"] == [] and snap["sequential"]["complete"] is False
    assert snap["seq_looks_done"] == 0 and math.isnan(snap["seq_stopped_at_look"])
    assert snap["seq_planned_look_days"] == [7, 14, 21, 28]
    assert snap["decision"] == an.DECISION_RUNNING
    assert snap["decision_reason"] == "waiting for outcomes in both arms"


def test_exposures_without_outcomes_and_a_single_arm() -> None:
    waiting = an.compute_snapshot(
        aggregate_of(arm(500, 0, outcomes=0), arm(510, 0, outcomes=0), day=1), settings()
    )
    assert waiting["variants"]["a"]["exposed"] == 500
    assert math.isnan(waiting["effect_pp"]) and math.isnan(waiting["triggered_share"])
    assert math.isfinite(waiting["srm_p_value"]) and waiting["srm_flagged"] is False
    assert waiting["decision"] == an.DECISION_RUNNING

    one_arm = an.compute_snapshot({"variants": {"a": arm(40, 4)}, "current_day": 0}, settings())
    assert one_arm["variants"]["a"]["readmission_rate"] == pytest.approx(0.1)
    assert math.isnan(one_arm["effect_pp"])
    assert one_arm["srm_flagged"] is True  # 40 vs 0 cannot come from a 50/50 split
    assert one_arm["decision"] == an.DECISION_INVALID


def test_zero_readmissions_do_not_break_the_statistics() -> None:
    snap = an.compute_snapshot(aggregate_of(arm(50, 0), arm(50, 0), day=9), settings())
    assert snap["effect_pp"] == 0.0
    assert math.isnan(snap["z"]) and math.isnan(snap["p_value"])
    assert snap["always_valid_p"] == 1.0 and snap["decision"] == an.DECISION_RUNNING
    (look,) = snap["sequential"]["looks"]  # zero variance: z = 0 at the look, no evidence
    assert look["z"] == 0.0 and look["crossed"] is False


def test_information_fraction_is_capped_and_the_boundary_decreases() -> None:
    over = an.compute_snapshot(aggregate_of(arm(150_000, 13_500), arm(150_000, 13_500)), settings())
    assert over["information_fraction"] == 1.0
    boundaries = [an.obf_boundary(t, 0.05) for t in (0.001, 0.01, 0.25, 0.5, 0.75, 1.0)]
    assert all(math.isfinite(z) for z in boundaries)
    assert boundaries == sorted(boundaries, reverse=True)
    assert boundaries[0] == pytest.approx(
        2.241403 / math.sqrt(0.001), rel=1e-3
    )  # z_{alpha/4} bound on underflow
    assert boundaries[-1] == pytest.approx(1.959964, abs=1e-4)
    # Same convention as the offline design: the curve equals the exact boundary of a first look.
    from readmit_ab.stats.sequential import group_sequential_boundaries

    first_look = float(group_sequential_boundaries([0.2, 0.4, 0.6, 0.8, 1.0], 0.05)[0])
    assert an.obf_boundary(0.2, 0.05) == pytest.approx(first_look, abs=0.01)
    assert an.obf_boundary(0.2, 0.05) == pytest.approx(4.877, abs=0.01)
    assert math.isnan(an.obf_boundary(0.0, 0.05)) and math.isnan(an.obf_boundary(float("nan"), 0.05))


def test_snapshot_works_with_the_real_settings_object() -> None:
    config = pytest.importorskip("readmit_ab.config")
    real = config.Settings()
    snap = an.compute_snapshot(aggregate_of(arm(2_000, 180), arm(2_000, 170)), real)
    assert snap["experiment_id"] == real.experiment_id
    assert snap["planned_n_per_arm"] == real.planned_n_per_arm
    assert snap["information_fraction"] == pytest.approx(4_000 / (2 * real.planned_n_per_arm))


# --------------------------------------------------------------------------------------------------
# Guardrails in the live decision
# --------------------------------------------------------------------------------------------------
def shipping_arms() -> tuple[dict[str, Any], dict[str, Any]]:
    """Counts on which the outcome rule alone says "ship B" (-0.6 point, boundary crossed at look 2)."""
    return arm(100_000, 9_000), arm(100_000, 8_400)


def test_ship_with_healthy_guardrails_stays_ship() -> None:
    snap = an.compute_snapshot(aggregate_of(*shipping_arms()), settings())
    assert snap["guardrails"] == {"latency": True, "capacity": True}
    assert snap["decision"] == an.DECISION_SHIP_B
    assert "guardrail" not in snap["decision_reason"]


@pytest.mark.parametrize(
    ("block", "value_ms", "words"),
    [
        (latency(20.0, 140.0), 140.0, "p95(B) <= budget: 140 ms against 100 ms"),
        (latency(310.0, 447.0, batch=True), 137.0, "p95(B) - p95(A) <= budget (batch calls): 137 ms"),
    ],
)
def test_ship_with_a_failed_latency_guardrail_keeps_the_champion(
    block: dict[str, Any], value_ms: float, words: str
) -> None:
    snap = an.compute_snapshot(aggregate_of(*shipping_arms(), latency=block), settings())
    assert snap["effect_pp"] == pytest.approx(-0.6) and snap["p_value"] < 0.001  # the outcome still favours B
    assert snap["guardrails"] == {"latency": False, "capacity": True}
    assert snap["latency_guardrail_value_ms"] == pytest.approx(value_ms)
    assert snap["decision"] == an.DECISION_KEEP_A_GUARDRAIL == 3
    assert "guardrail failed: latency" in snap["decision_reason"] and words in snap["decision_reason"]
    assert "capacity" not in snap["decision_reason"]


def test_batch_latency_is_judged_on_what_the_challenger_adds() -> None:
    """Whole-batch calls exceed 100 ms for both variants; only the difference is held to the budget."""
    block = latency(310.0, 380.0, batch=True)
    snap = an.compute_snapshot(aggregate_of(*shipping_arms(), latency=block), settings())
    assert snap["variants"]["b"]["latency_p95_ms"] == pytest.approx(380.0)
    assert snap["latency_guardrail_value_ms"] == pytest.approx(70.0)
    assert snap["decision"] == an.DECISION_SHIP_B


def test_ship_with_a_capacity_mismatch_keeps_the_champion() -> None:
    a, _ = shipping_arms()
    b = arm(100_000, 8_400, flag_share=0.17)  # B calls 2 points more patients than A
    snap = an.compute_snapshot(aggregate_of(a, b), settings())
    assert snap["guardrails"] == {"latency": True, "capacity": False}
    assert snap["decision"] == an.DECISION_KEEP_A_GUARDRAIL
    assert "capacity (flag rates differ by 2.0 points, tolerance 1.5)" in snap["decision_reason"]
    within = an.compute_snapshot(aggregate_of(a, arm(100_000, 8_400, flag_share=0.16)), settings())
    assert within["guardrails"]["capacity"] is True and within["decision"] == an.DECISION_SHIP_B


def test_a_guardrail_that_cannot_be_evaluated_does_not_let_b_ship() -> None:
    """The rule asks that every guardrail holds; without latency data that has not been shown."""
    snap = an.compute_snapshot(aggregate_of(*shipping_arms(), latency=None), settings())
    assert snap["guardrails"]["latency"] is None
    assert snap["decision"] == an.DECISION_KEEP_A_GUARDRAIL
    assert "latency (not evaluable yet)" in snap["decision_reason"]


@pytest.mark.parametrize(
    ("a", "b", "day", "expected"),
    [
        (arm(100_000, 9_000), arm(100_000, 9_010, flag_share=0.30), 27, an.DECISION_KEEP_A),  # no effect
        (arm(100_000, 9_000), arm(100_000, 9_700, flag_share=0.30), 27, an.DECISION_KEEP_A),  # harmful
        (arm(10_000, 900), arm(10_000, 890, flag_share=0.30), 2, an.DECISION_RUNNING),
        (arm(52_000, 4_680), arm(48_000, 3_900, flag_share=0.30), 27, an.DECISION_INVALID),
    ],
)
def test_guardrails_never_change_a_decision_other_than_ship(
    a: dict[str, Any], b: dict[str, Any], day: int, expected: int
) -> None:
    """Both guardrails fail here, yet keep / running / invalid are reported exactly as without them."""
    healthy_b = {**b, "flagged": a["flagged"] * b["exposed"] // a["exposed"]}
    reference = an.compute_snapshot(aggregate_of(a, healthy_b, day=day), settings())
    failing = an.compute_snapshot(aggregate_of(a, b, day=day, latency=latency(20.0, 900.0)), settings())
    assert failing["guardrails"] == {"latency": False, "capacity": False}
    assert failing["decision"] == reference["decision"] == expected
    assert failing["decision_reason"] == reference["decision_reason"]


def _served_frame(rows_a: Any, rows_b: Any) -> Any:
    """Exposure frame with only the columns the offline latency guardrail reads."""
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(
        {
            "variant": ["a"] * len(rows_a) + ["b"] * len(rows_b),
            "latency_ms": [*rows_a, *rows_b],
            "served": 1,
        }
    )
    unserved = pd.DataFrame({"variant": ["a", "b"], "latency_ms": [None, 5_000.0], "served": [0, 0]})
    return pd.concat([frame, unserved], ignore_index=True)


@pytest.mark.parametrize(
    ("mode", "shift_b", "passes"),
    [("single", 5.0, True), ("single", 95.0, False), ("batch", 60.0, True), ("batch", 140.0, False)],
)
def test_live_latency_guardrail_matches_the_offline_analysis(
    tmp_path, mode: str, shift_b: float, passes: bool
) -> None:
    """Same log, same verdict: mode detection, p95 per arm, guarded quantity and pass / fail."""
    np = pytest.importorskip("numpy")
    ab_analysis = pytest.importorskip("readmit_ab.analysis.ab_analysis")
    rng = np.random.default_rng(7)
    if mode == "batch":  # 40 calls of 50 patients per arm: every patient of a call logs its duration
        rows_a = np.repeat(np.round(rng.uniform(250.0, 320.0, 40), 3), 50)
        rows_b = np.repeat(np.round(rng.uniform(250.0, 320.0, 40), 3) + shift_b, 50)
    else:
        rows_a = np.round(rng.uniform(8.0, 20.0, 2_000), 3)
        rows_b = np.round(rng.uniform(8.0, 20.0, 2_000), 3) + shift_b
    frame = _served_frame(rows_a.tolist(), rows_b.tolist())
    offline = ab_analysis._latency(frame, 20, 0.05, np.random.default_rng(0))

    db = tmp_path / "exposure.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA)
    conn.executemany(
        "INSERT INTO exposures(user_id, variant, propensity, sim_day, flagged, latency_ms, served) "
        "VALUES (?,?,0.5,0,0,?,?)",
        [(str(i), r.variant, r.latency_ms, int(r.served)) for i, r in enumerate(frame.itertuples())],
    )
    conn.commit()
    conn.close()
    live = an.aggregate_db(db)["latency"]

    assert live["mode"] == offline["mode"] == mode
    assert live["rule"] == offline["guardrail_rule"]
    assert live["budget_ms"] == offline["guardrail_p95_ms"] == 100.0
    for variant in ("a", "b"):
        assert live["p95_ms"][variant] == pytest.approx(offline[variant]["p95_ms"])
        assert live["n_calls"][variant] == offline[variant]["n_calls"]
    expected_value = offline["p95_diff_ms"] if mode == "batch" else offline["b"]["p95_ms"]
    assert live["guarded_ms"] == pytest.approx(expected_value)
    assert live["ok"] is offline["guardrail_pass"] is passes


def test_latency_summary_needs_two_durations_per_arm() -> None:
    assert an.latency_summary({}) is None
    assert an.latency_summary({"a": ([], []), "b": ([], [])}) is None
    lonely = an.latency_summary({"a": ([10.0, 12.0], [1, 1]), "b": ([11.0], [1])})
    assert lonely is not None and lonely["ok"] is None and math.isnan(lonely["guarded_ms"])
    assert lonely["p95_ms"]["b"] == pytest.approx(11.0)
    grouped = an.latency_summary({"a": ([10.0, 20.0], [3, 1]), "b": ([30.0, 40.0], [1, 3])})
    assert grouped["mode"] == "single" and grouped["ok"] is True  # counts expand back to rows
    assert grouped["p95_ms"] == {"a": pytest.approx(18.5), "b": pytest.approx(40.0)}


def _log_rows(variant: str, durations: list[float | None], *, served: int = 1, flag_every: int = 5) -> list:
    """Exposure rows ``(variant, propensity, flagged, latency_ms, served)``; one in ``flag_every`` flagged."""
    return [
        (variant, 0.5, (int(i % flag_every == 0) if served else None), (ms if served else None), served)
        for i, ms in enumerate(durations)
    ]


_SINGLES = [8.0 + 0.01 * i for i in range(60)]  # 60 distinct durations, p95 = 8.56 ms

#: name -> (rows, live guardrail verdicts).  Degenerate logs on which a guardrail must never pass by
#: accident: a missing verdict (None) blocks a promotion exactly like a failed one.
_DEGENERATE_LOGS: dict[str, tuple[list, dict[str, bool | None]]] = {
    "no_served_row": (
        _log_rows("a", _SINGLES, served=0) + _log_rows("b", _SINGLES, served=0),
        {"latency": None, "capacity": None},
    ),
    "challenger_never_served": (
        _log_rows("a", _SINGLES) + _log_rows("b", _SINGLES, served=0),
        {"latency": None, "capacity": None},
    ),
    "champion_arm_empty": (_log_rows("b", _SINGLES), {"latency": None, "capacity": None}),
    "all_latencies_null": (
        _log_rows("a", [None] * 60) + _log_rows("b", [None] * 60),
        {"latency": None, "capacity": True},
    ),
    "one_duration_per_arm": (
        _log_rows("a", [10.0]) + _log_rows("b", [12.0]),
        {"latency": None, "capacity": True},
    ),
    "one_batch_call_per_arm": (  # 60 patients share the duration of the only call: one observation
        _log_rows("a", [300.0] * 60) + _log_rows("b", [310.0] * 60),
        {"latency": None, "capacity": True},
    ),
    "small_slow_challenger_arm": (  # Thompson-like split: 3 patients on B, one very slow call
        _log_rows("a", _SINGLES) + _log_rows("b", [10.0, 20.0, 400.0]),
        {"latency": False, "capacity": False},  # 1 of 3 flagged against 12 of 60
    ),
    "small_fast_challenger_arm": (
        _log_rows("a", _SINGLES) + _log_rows("b", [10.0, 20.0, 30.0, 40.0, 50.0]),
        {"latency": True, "capacity": True},
    ),
    "capacity_gap_only": (
        _log_rows("a", _SINGLES) + _log_rows("b", _SINGLES, flag_every=4),  # 20% against 25% flagged
        {"latency": True, "capacity": False},
    ),
    "rows_of_an_unknown_variant": (
        _log_rows("a", _SINGLES) + _log_rows("b", _SINGLES) + _log_rows("c", [9_000.0] * 60, flag_every=1),
        {"latency": True, "capacity": True},
    ),
}


@pytest.mark.parametrize("name", sorted(_DEGENERATE_LOGS))
def test_guardrails_on_degenerate_logs_match_offline_and_never_ship_by_default(tmp_path, name: str) -> None:
    """Empty arms, missing durations and tiny samples: same verdict live and offline, never a free pass."""
    np = pytest.importorskip("numpy")
    ab_analysis = pytest.importorskip("readmit_ab.analysis.ab_analysis")
    from readmit_ab.serving.exposure_log import read_frame

    rows, expected = _DEGENERATE_LOGS[name]
    db = tmp_path / "exposure.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA)
    conn.executemany(
        "INSERT INTO exposures(user_id, patient_nbr, variant, propensity, sim_day, flagged, latency_ms, served)"
        " VALUES (?,?,?,?,0,?,?,?)",
        [(f"{i}:0", str(i), *row) for i, row in enumerate(rows)],
    )
    conn.commit()
    conn.close()

    snap = an.compute_snapshot(an.aggregate_db(db), settings())
    assert snap["guardrails"] == expected

    # Offline, on the same file: the latency function of the report and its capacity expression.
    frame = read_frame(db)
    offline = ab_analysis._latency(frame, 10, 0.05, np.random.default_rng(0))
    assert bool(offline["guardrail_pass"]) is (expected["latency"] is True)
    flagged = frame["flagged"].to_numpy(dtype=float)
    scored, is_b = np.isfinite(flagged), (frame["variant"] == "b").to_numpy()
    rates = [
        flagged[scored & mask].sum() / (scored & mask).sum() if (scored & mask).any() else math.nan
        for mask in ((frame["variant"] == "a").to_numpy(), is_b)
    ]
    offline_capacity = bool(abs(rates[1] - rates[0]) <= an.CAPACITY_TOLERANCE)
    assert offline_capacity is (expected["capacity"] is True)

    # Whatever the outcome says, these guardrail states let B ship only when both hold.
    ship = an.compute_snapshot(aggregate_of(*shipping_arms()), settings())
    decision, reason = an.decide({**ship, "guardrails": snap["guardrails"]}, 0.05)
    if all(state is True for state in expected.values()):
        assert decision == an.DECISION_SHIP_B
    else:
        assert decision == an.DECISION_KEEP_A_GUARDRAIL
        for guardrail, state in expected.items():
            assert (guardrail in reason) is (state is not True)


@pytest.mark.parametrize("latency_state", [True, False, None, "absent"])
@pytest.mark.parametrize("capacity_state", [True, False, None, "absent"])
def test_ship_requires_every_guardrail_to_hold(latency_state: Any, capacity_state: Any) -> None:
    """Exhaustive: of the 16 guardrail states only (True, True) leaves a "ship B" in place."""
    ship = an.compute_snapshot(aggregate_of(*shipping_arms()), settings())
    states = {"latency": latency_state, "capacity": capacity_state}
    guardrails = {name: state for name, state in states.items() if state != "absent"}
    for snapshot in ({**ship, "guardrails": guardrails}, {**ship, "guardrails": guardrails or None}):
        decision, _ = an.decide(snapshot, 0.05)
        expected = an.DECISION_SHIP_B if (latency_state is True and capacity_state is True) else 3
        assert decision == expected
    without_key = {key: value for key, value in ship.items() if key != "guardrails"}
    assert an.decide(without_key, 0.05)[0] == an.DECISION_KEEP_A_GUARDRAIL


# --------------------------------------------------------------------------------------------------
# SQL aggregation
# --------------------------------------------------------------------------------------------------
def build_db(path: Path) -> None:
    """Six exposures per arm, including an unserved one, one without shadow score and pending outcomes."""
    exposures = [
        # user, patient, variant, bucket, propensity, day, score, flag, score_sh, flag_sh, ver, ms, served
        ("1:0", "1", "a", 10, 0.5, 0, 0.30, 1, 0.10, 0, "1", 10.0, 1),  # discordant, readmitted
        ("2:1", "2", "a", 11, 0.5, 0, 0.05, 0, 0.40, 1, "1", 20.0, 1),  # discordant, not readmitted
        ("3:2", "3", "a", 12, 0.5, 1, 0.31, 1, 0.50, 1, "1", 30.0, 1),  # concordant, readmitted
        ("4:3", "4", "a", 13, 0.5, 1, 0.02, 0, None, None, "1", 40.0, 1),  # no shadow score
        ("5:4", "5", "a", 14, 0.5, 2, None, 0, None, None, "1", None, 0),  # variant errored
        ("6:5", "6", "a", 15, 0.5, 3, 0.04, 0, 0.03, 0, "1", 50.0, 1),  # outcome still pending
        ("7:6", "7", "b", 9000, 0.5, 0, 0.45, 1, 0.10, 0, "2", 100.0, 1),  # discordant, readmitted
        ("8:7", "8", "b", 9001, 0.5, 0, 0.47, 1, 0.12, 0, "2", 110.0, 1),  # discordant, not readmitted
        ("9:8", "9", "b", 9002, 0.5, 1, 0.05, 0, 0.33, 1, "2", 120.0, 1),  # discordant, not readmitted
        ("10:9", "10", "b", 9003, 0.5, 2, 0.06, 0, 0.02, 0, "2", 130.0, 1),  # concordant
        ("11:10", "11", "b", 9004, 0.5, 4, 0.50, 1, 0.60, 1, "2", 140.0, 1),  # outcome pending
        ("12:11", "12", "b", 9005, 0.5, 5, 0.07, 0, 0.01, 0, "2", 150.0, 1),  # outcome pending
    ]
    outcomes = [
        ("1:0", 1, 2),
        ("2:1", 0, 2),
        ("3:2", 1, 3),
        ("4:3", 0, 3),
        ("5:4", 1, 4),
        ("7:6", 1, 2),
        ("8:7", 0, 2),
        ("9:8", 0, 3),
        ("10:9", 0, 4),
    ]
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO exposures VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,0.0)", exposures)
    conn.executemany("INSERT INTO outcomes VALUES (?,?,?,0.0)", outcomes)
    conn.commit()
    conn.close()


def test_sql_aggregation_matches_hand_counts(tmp_path) -> None:
    db = tmp_path / "exposure.db"
    build_db(db)
    agg = an.aggregate_db(db)
    assert agg is not None
    assert agg["variants"]["a"] == {
        "exposed": 6,
        "served": 5,
        "flagged": 2,
        "outcomes": 5,
        "readmissions": 3,
        "trig_n": 3,
        "trig_disc_n": 2,
        "trig_disc_readmissions": 1,
        "latency_mean_ms": pytest.approx(30.0),
    }
    assert agg["variants"]["b"] == {
        "exposed": 6,
        "served": 6,
        "flagged": 3,
        "outcomes": 4,
        "readmissions": 1,
        "trig_n": 4,
        "trig_disc_n": 3,
        "trig_disc_readmissions": 1,
        "latency_mean_ms": pytest.approx(125.0),
    }
    assert agg["expected_share_b"] == pytest.approx(0.5)
    assert agg["current_day"] == 5

    snap = an.compute_snapshot(agg, settings(planned_n_per_arm=6))
    assert snap["variants"]["a"]["flag_rate"] == pytest.approx(2 / 5)  # unserved users cannot be flagged
    assert snap["variants"]["a"]["readmission_rate"] == pytest.approx(3 / 5)
    assert snap["effect_pp"] == pytest.approx((1 / 4 - 3 / 5) * 100)
    assert snap["triggered_share"] == pytest.approx(5 / 7)
    assert snap["information_fraction"] == pytest.approx(9 / 12)

    # Latency: single requests (no repeated duration), unserved and NULL rows excluded.
    assert agg["latency"]["mode"] == "single"
    assert agg["latency"]["n_calls"] == {"a": 5, "b": 6}
    assert agg["latency"]["p95_ms"] == {"a": pytest.approx(48.0), "b": pytest.approx(147.5)}
    assert agg["latency"]["ok"] is False
    assert snap["variants"]["b"]["latency_p95_ms"] == pytest.approx(147.5)
    assert snap["latency_guardrail_value_ms"] == pytest.approx(147.5)
    assert snap["guardrails"] == {"latency": False, "capacity": False}  # flag rates 2/5 vs 3/6


def test_daily_aggregation_and_the_looks_it_allows(tmp_path) -> None:
    """Per-day counts by EXPOSURE day; pending outcomes show up as exposures without outcome."""
    db = tmp_path / "exposure.db"
    build_db(db)
    conn = sqlite3.connect(db)  # rows the looks must ignore: unknown variant, exposure without a day
    conn.execute("INSERT INTO exposures(user_id, variant, propensity, sim_day) VALUES ('x:0','c',0.5,1)")
    conn.execute("INSERT INTO exposures(user_id, variant, propensity, sim_day) VALUES ('y:0','a',0.5,NULL)")
    conn.commit()
    conn.close()
    agg = an.aggregate_db(db)
    assert agg is not None
    as_tuples = [tuple(row[key] for key in an.DAILY_KEYS) for row in agg["daily"]]
    assert as_tuples == [
        # day, variant, exposed, outcomes, readmissions
        (0, "a", 2, 2, 1),
        (0, "b", 2, 2, 1),
        (1, "a", 2, 2, 1),
        (1, "b", 1, 1, 0),
        (2, "a", 1, 1, 1),
        (2, "b", 1, 1, 0),
        (3, "a", 1, 0, 0),  # outcome pending
        (4, "b", 1, 0, 0),
        (5, "b", 1, 0, 0),
    ]
    # Six planned days, looks after days 2, 4 and 6.  Days 1 to 3 have every outcome and a later day
    # exists; the fourth day does not, so only the first look is evaluated.
    cfg = settings(planned_n_per_arm=6, planned_days=6, n_looks=3)
    snap = an.compute_snapshot(agg, cfg)
    assert snap["seq_planned_look_days"] == [2, 4, 6]
    (look,) = snap["sequential"]["looks"]
    assert (look["look"], look["day"], look["day_index"]) == (1, 1, 2)
    assert look["information_fraction"] == pytest.approx(7 / 12)
    assert look["effect"] == pytest.approx(1 / 3 - 2 / 4)
    assert snap["sequential"]["complete"] is False and snap["decision"] == an.DECISION_RUNNING

    conn = sqlite3.connect(db)  # the three pending outcomes arrive: complete, final look on day 6
    conn.executemany(
        "INSERT INTO outcomes VALUES (?,?,?,0.0)", [("6:5", 0, 5), ("11:10", 0, 6), ("12:11", 1, 7)]
    )
    conn.execute("DELETE FROM exposures WHERE user_id IN ('x:0', 'y:0')")
    conn.commit()
    conn.close()
    done = an.compute_snapshot(an.aggregate_db(db), cfg)
    assert done["sequential"]["complete"] is True
    assert [look["day_index"] for look in done["sequential"]["looks"]] == [2, 4, 6]
    assert done["sequential"]["looks"][-1]["information_fraction"] == 1.0
    assert done["sequential"]["looks"][0]["information_fraction"] == pytest.approx(7 / 12)
    assert (
        done["decision"] == an.DECISION_KEEP_A and "day 6 reached without crossing" in done["decision_reason"]
    )


def synthetic_log(path: Path, n_days: int, per_day: int, *, outcome_days: int, seed: int = 11) -> None:
    """A random log: ``per_day`` patients a day, 50 / 50 split, outcomes for the first ``outcome_days``."""
    import random

    rng = random.Random(seed)
    exposures, outcomes = [], []
    for day in range(n_days):
        for i in range(per_day):
            user = f"{day}-{i}:0"
            variant = "b" if rng.random() < 0.5 else "a"
            exposures.append((user, user, variant, 0, 0.5, day, 0.1, 0, 0.1, 0, "1", 10.0 + rng.random(), 1))
            if day < outcome_days:
                rate = 0.14 if variant == "a" else 0.10
                outcomes.append((user, int(rng.random() < rate), day + 2))
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO exposures VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,0.0)", exposures)
    conn.executemany("INSERT INTO outcomes VALUES (?,?,?,0.0)", outcomes)
    conn.commit()
    conn.close()


def offline_sequential(db: Path, cfg: SimpleNamespace) -> dict[str, Any]:
    """What ``ab_analysis`` reports for the same file: its frame, its daily counts, its looks."""
    ab_analysis = pytest.importorskip("readmit_ab.analysis.ab_analysis")
    from readmit_ab.serving.exposure_log import read_frame

    frame = read_frame(db)
    outcomes = frame[frame["variant"].isin(["a", "b"]) & frame["readmitted"].notna()]
    return ab_analysis._sequential(ab_analysis._daily(outcomes, cfg.alpha, cfg.mde_abs**2), cfg)


@pytest.mark.parametrize("planned_n_per_arm", [5_600, 4_000, 9_000])
def test_live_looks_equal_the_offline_looks_on_a_complete_log(tmp_path, planned_n_per_arm: int) -> None:
    """Same file, same dictionary: z, fractions, boundaries and decision, whatever the planned sample."""
    pytest.importorskip("pandas")
    db = tmp_path / "exposure.db"
    synthetic_log(db, 28, 400, outcome_days=28)  # 11,200 patients: on, above and below the plan
    cfg = settings(planned_n_per_arm=planned_n_per_arm)
    offline = offline_sequential(db, cfg)
    live = an.compute_snapshot(an.aggregate_db(db), cfg)
    assert offline["complete"] is True and len(offline["looks"]) == 4
    assert live["sequential"] == offline  # exact equality, not approx: one function, same inputs
    assert offline["stopped_at_look"] is not None and offline["decision"] == "ship_b"
    assert live["seq_stopped_at_look"] == offline["stopped_at_look"]
    assert live["decision"] == an.DECISION_SHIP_B
    assert f"look {offline['stopped_at_look']} (day" in live["decision_reason"]


def test_live_looks_on_an_unfinished_log_are_the_mature_prefix(tmp_path) -> None:
    """Day 24 of 28, outcomes two days late: three looks, each computed on the first 7 / 14 / 21 days."""
    pytest.importorskip("pandas")
    db = tmp_path / "exposure.db"
    synthetic_log(db, 24, 400, outcome_days=22)
    cfg = settings(planned_n_per_arm=5_600)
    live = an.compute_snapshot(an.aggregate_db(db), cfg)["sequential"]
    assert live["complete"] is False and [look["day_index"] for look in live["looks"]] == [7, 14, 21]

    # Offline has no notion of maturity: it also evaluates nothing beyond day 21 here, and agrees.
    offline = offline_sequential(db, cfg)
    assert offline["looks"] == live["looks"]
    assert (live["stopped_at_look"], live["decision"]) == (offline["stopped_at_look"], offline["decision"])

    # Two days earlier day 21 has no outcome yet: the third look is not evaluated.
    early = tmp_path / "early.db"
    synthetic_log(early, 22, 400, outcome_days=20)
    held = an.compute_snapshot(an.aggregate_db(early), cfg)["sequential"]
    assert [look["day_index"] for look in held["looks"]] == [7, 14]
    assert held["looks"] == live["looks"][:2]


def test_aggregation_reflects_propensities_and_ignores_unknown_variants(tmp_path) -> None:
    db = tmp_path / "exposure.db"
    build_db(db)
    conn = sqlite3.connect(db)
    conn.execute("UPDATE exposures SET propensity = 0.8 WHERE variant = 'b'")
    conn.execute("UPDATE exposures SET propensity = 0.2 WHERE variant = 'a'")
    conn.execute(
        "INSERT INTO exposures(user_id, variant, propensity, sim_day, flagged, served) "
        "VALUES ('x:0','c',0.8,9,0,1)"
    )
    conn.commit()
    conn.close()
    agg = an.aggregate_db(db)
    assert agg is not None
    assert set(agg["variants"]) == {"a", "b"}
    assert agg["variants"]["a"]["exposed"] == 6
    assert agg["expected_share_b"] == pytest.approx((12 * 0.8 + 0.2) / 13)


def test_aggregation_tolerates_missing_empty_and_uninitialised_databases(tmp_path) -> None:
    assert an.aggregate_db(tmp_path / "absent.db") is None

    blank = tmp_path / "blank.db"
    sqlite3.connect(blank).close()  # file exists, tables not created yet
    assert an.aggregate_db(blank) is None

    empty = tmp_path / "empty.db"
    conn = sqlite3.connect(empty)
    conn.executescript(SCHEMA)
    conn.close()
    agg = an.aggregate_db(empty)
    assert agg == an.empty_aggregate()
    assert an.compute_snapshot(agg, settings())["decision"] == an.DECISION_RUNNING


def test_database_is_opened_read_only(tmp_path) -> None:
    db = tmp_path / "exposure.db"
    build_db(db)
    conn = an.open_readonly(db)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM exposures")
    finally:
        conn.close()


# --------------------------------------------------------------------------------------------------
# Export and service loop
# --------------------------------------------------------------------------------------------------
def test_gauges_expose_every_spec_metric() -> None:
    metrics = an.AnalyzerMetrics.create(CollectorRegistry())
    a = arm(100_000, 9_000, disc_readmissions=2_400)
    b = arm(100_000, 8_400, disc_readmissions=1_800, latency=14.5)
    snap = an.compute_snapshot(aggregate_of(a, b), settings())
    metrics.update(snap)
    value = metrics.registry.get_sample_value

    expected_scalars = {
        "ab_effect_pp", "ab_effect_ci_low_pp", "ab_effect_ci_high_pp", "ab_z", "ab_p_value", "ab_srm_chi2",
        "ab_srm_p_value", "ab_information_fraction", "ab_obf_boundary_z", "ab_always_valid_p",
        "ab_always_valid_ci_low_pp", "ab_always_valid_ci_high_pp", "ab_triggered_share",
        "ab_triggered_effect_pp", "ab_triggered_ci_low_pp", "ab_triggered_ci_high_pp", "ab_planned_n_per_arm",
        "ab_current_day", "ab_decision", "ab_latency_guardrail_value_ms", "ab_seq_looks_done",
        "ab_seq_stopped_at_look",
    }  # fmt: skip
    expected_by_variant = {
        "ab_exposed", "ab_outcomes", "ab_readmissions", "ab_readmission_rate", "ab_flag_rate",
        "ab_latency_mean_ms", "ab_latency_p95_ms",
    }  # fmt: skip
    assert set(an.SCALAR_GAUGES) == expected_scalars
    assert set(an.VARIANT_GAUGES) == expected_by_variant
    for name in expected_scalars:
        assert value(name) is not None, name
    for name in expected_by_variant:
        for variant in ("a", "b"):
            assert value(name, {"variant": variant}) is not None, name

    assert value("ab_effect_pp") == pytest.approx(-0.6)
    assert value("ab_decision") == an.DECISION_SHIP_B
    assert value("ab_exposed", {"variant": "b"}) == 100_000
    assert value("ab_readmission_rate", {"variant": "a"}) == pytest.approx(0.09)
    assert value("ab_latency_mean_ms", {"variant": "b"}) == pytest.approx(14.5)
    assert value("ab_planned_n_per_arm") == 100_000
    assert value("ab_latency_p95_ms", {"variant": "b"}) == pytest.approx(25.0)
    assert value("ab_latency_guardrail_value_ms") == pytest.approx(25.0)
    assert value("ab_guardrail_ok", {"guardrail": "latency"}) == 1.0
    assert value("ab_guardrail_ok", {"guardrail": "capacity"}) == 1.0

    # Pre-registered looks: one sample per planned look, labelled "1" to "4".
    assert set(an.LOOK_GAUGES) == {"ab_seq_look_z", "ab_seq_look_boundary_z"}
    assert value("ab_seq_looks_done") == 4 and value("ab_seq_stopped_at_look") == 2
    for look in snap["sequential"]["looks"]:
        labels = {"look": str(look["look"])}
        assert value("ab_seq_look_z", labels) == pytest.approx(look["z"])
        assert value("ab_seq_look_boundary_z", labels) == pytest.approx(look["boundary_z"])
    assert value("ab_seq_look_boundary_z", {"look": "1"}) == pytest.approx(4.333, abs=0.001)
    assert value("ab_seq_look_boundary_z", {"look": "4"}) == pytest.approx(2.014, abs=0.001)

    between = an.compute_snapshot(aggregate_of(arm(40_000, 3_600), arm(40_000, 3_320), day=10), settings())
    metrics.update(between)  # look 1 evaluated, looks 2 to 4 not yet: their previous values must go
    assert value("ab_seq_looks_done") == 1 and math.isnan(value("ab_seq_stopped_at_look"))
    assert value("ab_seq_look_z", {"look": "1"}) == pytest.approx(between["sequential"]["looks"][0]["z"])
    for number in ("2", "3", "4"):
        assert math.isnan(value("ab_seq_look_z", {"look": number}))
        assert math.isnan(value("ab_seq_look_boundary_z", {"look": number}))
    assert value("ab_always_valid_p") < 0.05 and value("ab_decision") == an.DECISION_RUNNING

    slow = an.compute_snapshot(aggregate_of(a, b, latency=latency(310.0, 447.0, batch=True)), settings())
    metrics.update(slow)
    assert value("ab_decision") == an.DECISION_KEEP_A_GUARDRAIL == 3
    assert value("ab_latency_guardrail_value_ms") == pytest.approx(137.0)
    assert value("ab_guardrail_ok", {"guardrail": "latency"}) == 0.0
    assert value("ab_guardrail_ok", {"guardrail": "capacity"}) == 1.0

    metrics.update(an.compute_snapshot(an.empty_aggregate(), settings()))
    assert math.isnan(value("ab_effect_pp")) and value("ab_decision") == an.DECISION_RUNNING
    for name in an.GUARDRAILS:  # nothing to judge yet: "no data", not a failure and not a pass
        assert math.isnan(value("ab_guardrail_ok", {"guardrail": name}))
    assert math.isnan(value("ab_latency_guardrail_value_ms"))
    assert value("ab_seq_looks_done") == 0 and math.isnan(value("ab_seq_stopped_at_look"))
    for number in ("1", "2", "3", "4"):
        assert math.isnan(value("ab_seq_look_z", {"look": number}))


def test_snapshot_file_is_strict_json(tmp_path) -> None:
    target = tmp_path / "nested" / "analysis_snapshot.json"
    an.write_snapshot(target, an.compute_snapshot(an.empty_aggregate(), settings()))
    text = target.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    loaded = json.loads(text)
    assert loaded["effect_pp"] is None and loaded["decision"] == 0
    assert loaded["variants"]["a"]["readmission_rate"] is None
    assert loaded["sequential"]["looks"] == [] and loaded["seq_stopped_at_look"] is None
    full = an.compute_snapshot(aggregate_of(arm(100_000, 9_000), arm(100_000, 8_400)), settings())
    an.write_snapshot(target, full)
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert [look["look"] for look in loaded["sequential"]["looks"]] == [1, 2, 3, 4]
    assert loaded["sequential"]["stopped_at_look"] == 2 and loaded["seq_stopped_at_look"] == 2
    assert not target.with_suffix(".json.tmp").exists()


def test_analyzer_poll_publishes_persists_and_keeps_state(tmp_path) -> None:
    db = tmp_path / "exposure.db"
    cfg = settings(state_dir=str(tmp_path), exposure_db=str(db), planned_n_per_arm=6)
    analyzer = an.Analyzer(cfg, an.AnalyzerMetrics.create(CollectorRegistry()))
    value = analyzer.metrics.registry.get_sample_value

    first = analyzer.poll()  # database not created yet: gauges must exist anyway
    assert first is not None and first["decision"] == an.DECISION_RUNNING
    assert value("ab_exposed", {"variant": "a"}) == 0
    assert analyzer.poll() is None  # still unreadable: the previous snapshot stays published

    build_db(db)
    snap = analyzer.poll()
    assert snap is not None and "timestamp" in snap
    assert value("ab_exposed", {"variant": "a"}) == 6
    assert value("ab_current_day") == 5
    on_disk = json.loads((tmp_path / "analysis_snapshot.json").read_text(encoding="utf-8"))
    assert on_disk["variants"]["b"]["outcomes"] == 4

    analyzer._always_valid_p = 0.02  # evidence accumulated on earlier polls is carried forward
    assert analyzer.poll()["always_valid_p"] == pytest.approx(0.02)

    conn = sqlite3.connect(db)  # a new experiment replaces the log: the evidence must be dropped
    conn.execute("DELETE FROM outcomes")
    conn.commit()
    conn.close()
    assert analyzer.poll()["always_valid_p"] == 1.0
