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


def aggregate_of(a: dict[str, Any], b: dict[str, Any], day: int | None = 27) -> dict[str, Any]:
    return {"variants": {"a": a, "b": b}, "expected_share_b": 0.5, "current_day": day}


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
    assert "no effect" in snap["decision_reason"]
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
    assert "increases" in snap["decision_reason"]


def test_fixed_horizon_significance_does_not_stop_the_test_early() -> None:
    """p < 0.05 at 10% information is exactly what peeking produces; only the mSPRT may stop early."""
    snap = an.compute_snapshot(aggregate_of(arm(10_000, 900), arm(10_000, 815)), settings())
    assert snap["information_fraction"] == pytest.approx(0.1)
    assert snap["p_value"] < 0.05
    assert snap["always_valid_p"] > 0.05
    assert abs(snap["z"]) < snap["obf_boundary_z"]
    assert snap["decision"] == an.DECISION_RUNNING


def test_overwhelming_early_evidence_stops_through_the_always_valid_p() -> None:
    snap = an.compute_snapshot(aggregate_of(arm(40_000, 3_600), arm(40_000, 2_800)), settings())
    assert snap["information_fraction"] == pytest.approx(0.4)
    assert snap["always_valid_p"] < 0.05
    assert snap["decision"] == an.DECISION_SHIP_B and "early stop" in snap["decision_reason"]


def test_always_valid_p_is_a_running_minimum_across_polls() -> None:
    agg = aggregate_of(arm(10_000, 900), arm(10_000, 890))
    fresh = an.compute_snapshot(agg, settings())
    carried = an.compute_snapshot(agg, settings(), prior_always_valid_p=0.01)
    assert fresh["always_valid_p"] > 0.5
    assert carried["always_valid_p"] == pytest.approx(0.01)
    assert carried["decision"] == an.DECISION_SHIP_B  # the evidence already gathered is not forgotten


def test_an_early_always_valid_rejection_is_not_undone_at_the_planned_sample() -> None:
    """A stop already signalled must not flip to "no effect" when the fixed-horizon p drifts back."""
    agg = aggregate_of(arm(100_000, 9_000), arm(100_000, 8_800))
    fresh = an.compute_snapshot(agg, settings())
    assert fresh["information_fraction"] == 1.0 and fresh["p_value"] > 0.05
    assert fresh["decision"] == an.DECISION_KEEP_A and "no effect" in fresh["decision_reason"]
    carried = an.compute_snapshot(agg, settings(), prior_always_valid_p=0.01)
    assert carried["decision"] == an.DECISION_SHIP_B
    assert "early stop confirmed" in carried["decision_reason"]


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
    assert snap["decision"] == an.DECISION_RUNNING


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
    snap = an.compute_snapshot(aggregate_of(arm(50, 0), arm(50, 0)), settings())
    assert snap["effect_pp"] == 0.0
    assert math.isnan(snap["z"]) and math.isnan(snap["p_value"])
    assert snap["always_valid_p"] == 1.0 and snap["decision"] == an.DECISION_RUNNING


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
        "ab_current_day", "ab_decision",
    }  # fmt: skip
    expected_by_variant = {
        "ab_exposed", "ab_outcomes", "ab_readmissions", "ab_readmission_rate", "ab_flag_rate",
        "ab_latency_mean_ms",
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

    metrics.update(an.compute_snapshot(an.empty_aggregate(), settings()))
    assert math.isnan(value("ab_effect_pp")) and value("ab_decision") == an.DECISION_RUNNING


def test_snapshot_file_is_strict_json(tmp_path) -> None:
    target = tmp_path / "nested" / "analysis_snapshot.json"
    an.write_snapshot(target, an.compute_snapshot(an.empty_aggregate(), settings()))
    text = target.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    loaded = json.loads(text)
    assert loaded["effect_pp"] is None and loaded["decision"] == 0
    assert loaded["variants"]["a"]["readmission_rate"] is None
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
