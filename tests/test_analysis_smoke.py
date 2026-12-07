"""Smoke tests of the offline studies on a tiny synthetic twin (``fast=True`` replication counts).

Each study must return and write the keys the report generator reads. The numerical part runs without
matplotlib; the figures are exercised in a separate test that is skipped when matplotlib is missing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from readmit_ab import analysis
from readmit_ab.analysis import (
    ab_analysis,
    bandit,
    decision,
    peeking,
    population_uncertainty,
    power_analysis,
    replacement_trap,
    run_all,
)
from readmit_ab.assignment import assign, bucket
from readmit_ab.config import Settings
from readmit_ab.serving.exposure_log import ExposureLog
from readmit_ab.stats.tests import two_proportion_ztest
from readmit_ab.stats.twin import Twin

N_USERS = 12_000
DAYS = 28


def _write_exposure_db(path: Path, twin: Twin, settings: Settings) -> None:
    """Replay a small experiment into a real exposure log, with the simulator's outcome model."""
    rng = np.random.default_rng(11)
    idx = rng.integers(0, twin.y.size, N_USERS)
    responder = rng.random(N_USERS) < twin.p_avoid
    score_b = rng.random(twin.y.size)
    exposures, outcomes = [], []
    for k, i in enumerate(idx):
        user_id = f"{twin.patient_ids[i]}:{k}"
        variant = assign(user_id, settings.experiment_salt, settings.treatment_share, settings.n_buckets)
        own, other = (twin.flag_b, twin.flag_a) if variant == "b" else (twin.flag_a, twin.flag_b)
        own_score, other_score = (score_b, twin.score_a) if variant == "b" else (twin.score_a, score_b)
        day = k * DAYS // N_USERS
        exposures.append(
            {
                "user_id": user_id,
                "patient_nbr": str(twin.patient_ids[i]),
                "variant": variant,
                "bucket": bucket(user_id, settings.experiment_salt, settings.n_buckets),
                "propensity": 0.5,
                "sim_day": day,
                "score": float(own_score[i]),
                "flagged": bool(own[i]),
                "score_shadow": float(other_score[i]),
                "flagged_shadow": bool(other[i]),
                "model_version": "2" if variant == "b" else "1",
                "latency_ms": float(rng.gamma(4.0, 2.0) + (1.5 if variant == "b" else 0.0)),
                "served": True,
            }
        )
        readmitted = bool(twin.y[i]) and not (bool(own[i]) and bool(responder[k]))
        outcomes.append({"user_id": user_id, "readmitted": readmitted, "sim_day": day + 2})
    log = ExposureLog(path)
    try:
        log.add_exposures(exposures)
        log.add_outcomes(outcomes[: N_USERS - 50])  # the last outcomes have not arrived yet
    finally:
        log.close()


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> tuple[Settings, analysis.StudyInputs]:
    root = tmp_path_factory.mktemp("analysis")
    settings = Settings(
        data_dir=str(root / "data"),
        reports_dir=str(root / "reports"),
        state_dir=str(root / "state"),
        exposure_db=str(root / "state" / "exposure.db"),
        planned_n_per_arm=N_USERS // 2,
        planned_days=DAYS,
    )
    inputs = analysis.StudyInputs(
        test=Twin.synthetic(n_patients=3000, seed=1),
        val=Twin.synthetic(n_patients=3000, seed=2),
        planning={"source": "synthetic"},
        offline_metrics={},
    )
    _write_exposure_db(Path(settings.exposure_db), inputs.test, settings)
    return settings, inputs


def _stored(settings: Settings, study: str) -> dict:
    path = Path(settings.reports_dir) / "results" / f"{study}.json"
    assert path.exists(), f"{study}.json was not written"
    return json.loads(path.read_text(encoding="utf-8"))


def _check_common(result: dict, settings: Settings, study: str, keys: set[str]) -> None:
    assert result["study"] == study
    assert isinstance(result["headline"], str) and result["headline"]
    assert keys <= set(result), f"missing keys: {sorted(keys - set(result))}"
    assert _stored(settings, study) == result
    json.dumps(result, allow_nan=False)


def test_to_plain_rounds_and_removes_non_finite() -> None:
    plain = analysis.to_plain(
        {"a": np.float64(0.123456789), "b": np.arange(3), "c": math.nan, "d": np.bool_(True)}
    )
    assert plain == {"a": 0.123457, "b": [0, 1, 2], "c": None, "d": True}


def test_vectorised_z_matches_library() -> None:
    diff, se, z = analysis.z_from_counts(
        np.array([90.0]), np.array([1000.0]), np.array([70.0]), np.array([1100.0])
    )
    reference = two_proportion_ztest(90, 1000, 70, 1100)
    assert diff[0] == pytest.approx(reference.diff)
    assert se[0] == pytest.approx(reference.se)
    assert z[0] == pytest.approx(reference.z)
    assert (
        analysis.z_from_counts(np.array([0.0]), np.array([0.0]), np.array([1.0]), np.array([5.0]))[2][0]
        == 0.0
    )


def test_planning_quantities_match_twin_truth(env: tuple[Settings, analysis.StudyInputs]) -> None:
    settings, inputs = env
    plan = analysis.planning_quantities(inputs.val, settings.p_avoid)
    rate_a, rate_b = inputs.val.true_rates()
    assert plan["rate_a"] == pytest.approx(rate_a)
    assert plan["rate_b"] == pytest.approx(rate_b)
    assert plan["effect"] < 0 < plan["recall_gap"]


def test_missing_inputs_raise_a_clear_error(tmp_path: Path) -> None:
    settings = Settings(data_dir=str(tmp_path / "data"), reports_dir=str(tmp_path / "reports"))
    with pytest.raises(analysis.MissingInputError, match=r"readmit_ab\.train"):
        analysis.load_inputs(settings)
    with pytest.raises(analysis.MissingInputError, match="ab_analysis"):
        decision.run(settings)
    report = run_all.run_all(settings, only=["power_analysis"], fast=True, plots=False)
    assert report["power_analysis"]["status"] == "missing_input"


def test_power_analysis(env: tuple[Settings, analysis.StudyInputs]) -> None:
    settings, inputs = env
    result = power_analysis.run(settings, fast=True, plots=False, inputs=inputs)
    _check_common(
        result, settings, "power_analysis",
        {"planning", "reference", "scenarios", "curves", "monte_carlo", "n_table", "planned", "heatmap", "figures"},
    )  # fmt: skip
    assert [s["p_avoid"] for s in result["scenarios"]] == [0.2, 0.3, 0.4]
    n80 = [s["n_per_arm_power80"] for s in result["scenarios"]]
    assert n80[0] > n80[1] > n80[2] > 0
    assert result["reference"]["n_per_arm_power90"] > result["reference"]["n_per_arm_power80"]
    assert result["monte_carlo_max_abs_error"] < 0.12
    assert np.array(result["heatmap"]["n_per_arm"]).shape == (5, 6)
    assert 0 < result["planned"]["power_for_expected_effect"] < 1


def test_replacement_trap(env: tuple[Settings, analysis.StudyInputs]) -> None:
    settings, inputs = env
    result = replacement_trap.run(settings, fast=True, plots=False, inputs=inputs)
    _check_common(
        result,
        settings,
        "replacement_trap",
        {"rows", "mde_plateau_pp", "library_check", "n_patients", "figures"},
    )
    small, large = result["rows"]
    assert large["fpr_patient_naive"] > 0.15 > large["fpr_patient_cluster"]
    assert large["fpr_clone_naive"] < 0.15
    assert large["design_effect"] > small["design_effect"] > 1.0
    assert large["mde_patient_cluster_pp"] > large["mde_clone_pp"]
    assert large["mde_patient_cluster_pp"] > result["mde_plateau_pp"] * 0.8
    assert result["library_check"]["relative_difference"] < 1e-9


def test_peeking(env: tuple[Settings, analysis.StudyInputs]) -> None:
    settings, inputs = env
    result = peeking.run(settings, fast=True, plots=False, inputs=inputs)
    _check_common(
        result, settings, "peeking",
        {"naive_by_looks", "naive_daily_cumulative", "boundaries", "rules", "example", "figures"},
    )  # fmt: skip
    rules = {rule["rule"]: rule for rule in result["rules"]}
    assert set(rules) == {
        "fixed_horizon", "naive_weekly", "naive_daily", "obf_weekly", "pocock_weekly", "obf_daily", "always_valid_daily",
    }  # fmt: skip
    assert rules["naive_daily"]["false_positive_rate"] > 0.15
    assert rules["naive_daily"]["false_positive_rate"] >= rules["naive_weekly"]["false_positive_rate"]
    for name in ("fixed_horizon", "obf_weekly", "obf_daily", "always_valid_daily"):
        assert rules[name]["false_positive_rate"] < 0.11, name
    assert rules["fixed_horizon"]["expected_sample_fraction"] == pytest.approx(1.0)
    assert rules["obf_weekly"]["expected_sample_fraction"] <= 1.0
    fpr = [row["false_positive_rate"] for row in result["naive_by_looks"]]
    assert fpr[-1] > fpr[0]
    bounds = result["boundaries"]["obf_weekly_z"]
    assert len(bounds) == settings.n_looks and bounds[0] > bounds[-1] > 1.96
    assert len(result["example"]["z"]) == DAYS
    assert list(peeking.look_days(28, 4)) == [7, 14, 21, 28]


def test_ab_analysis_and_decision(env: tuple[Settings, analysis.StudyInputs]) -> None:
    settings, inputs = env
    result = ab_analysis.run(settings, fast=True, plots=False, inputs=inputs)
    _check_common(
        result, settings, "ab_analysis",
        {"decision", "verdict", "validity", "primary", "capacity", "latency", "sequential", "always_valid", "triggered",
         "cuped", "cluster", "ground_truth", "estimators", "heterogeneity", "stickiness", "daily", "summary_path"},
    )  # fmt: skip
    validity = result["validity"]
    assert validity["exposed"]["a"] + validity["exposed"]["b"] == N_USERS
    assert validity["outcomes"]["a"] + validity["outcomes"]["b"] == N_USERS - 50
    assert not validity["srm"]["flagged"]
    assert result["stickiness"]["ok"] and result["stickiness"]["hash_mismatches"] == 0
    assert result["stickiness"]["fixed_allocation"]
    primary = result["primary"]
    assert primary["ci_low"] < primary["diff"] < primary["ci_high"]
    names = [row["name"] for row in result["estimators"]]
    assert names == ["naive", "cluster", "always_valid", "cuped", "triggered"]
    by_name = {row["name"]: row for row in result["estimators"]}
    assert by_name["triggered"]["half_width_pp"] < by_name["naive"]["half_width_pp"]
    assert by_name["always_valid"]["half_width_pp"] > by_name["naive"]["half_width_pp"]
    assert by_name["naive"]["covers_truth"] and by_name["triggered"]["covers_truth"]
    assert result["triggered"]["variance_reduction"] > 1.0
    looks = result["sequential"]["looks"]
    assert [look["look"] for look in looks] == [1, 2, 3, 4]
    assert looks[-1]["information_fraction"] == pytest.approx(1.0)
    assert result["sequential"]["complete"]
    assert result["decision"] in {"ship_b", "keep_a", "keep_a_guardrail"}
    assert len(result["daily"]["day"]) == DAYS
    assert result["latency"]["b"]["p95_ms"] > result["latency"]["a"]["p50_ms"] > 0
    assert result["latency"]["guardrail_pass"]
    assert result["heterogeneity"]["available"] is False
    summary = Path(result["summary_path"]).read_text(encoding="utf-8")
    assert "Sample-ratio mismatch" in summary and "Triggered" in summary

    population_uncertainty.run(settings, fast=True, plots=False, inputs=inputs)
    final = decision.run(settings, fast=True, plots=False)
    _check_common(
        final,
        settings,
        "decision",
        {"decision", "action", "guardrails", "rule", "benefit", "costs", "net", "assumptions"},
    )
    assert final["decision"] == result["decision"]
    observed = final["benefit"]["observed"]
    assert observed["per_10k_discharges"] == pytest.approx(-10_000 * primary["diff"], rel=1e-4)
    assert observed["ci_low"] < observed["per_10k_discharges"] < observed["ci_high"]
    assert observed["value_usd_per_10k"] == pytest.approx(observed["per_10k_discharges"] * 15_200, rel=1e-4)
    assert final["costs"]["incremental_call_cost_usd"] == 0.0
    assert all(final["guardrails"].values())
    assert "real_world_uncertainty" in final["benefit"]


def test_ab_analysis_heterogeneity_and_srm(env: tuple[Settings, analysis.StudyInputs]) -> None:
    import pandas as pd

    from readmit_ab.serving.exposure_log import read_frame

    settings, inputs = env
    twin = inputs.test
    rng = np.random.default_rng(3)
    audit = pd.DataFrame(
        {
            "patient_nbr": twin.patient_ids,
            "race": rng.choice(["Caucasian", "AfricanAmerican", "Other"], twin.y.size, p=[0.7, 0.2, 0.1]),
            "gender": rng.choice(["Female", "Male"], twin.y.size),
            "age": rng.choice(["[40-50)", "[60-70)", "[70-80)"], twin.y.size),
        }
    )
    frame = read_frame(settings.exposure_db)
    result = ab_analysis.analyse_frame(
        frame, settings, analysis.StudyInputs(twin, inputs.val, {}, {}, audit), fast=True
    )
    hetero = result["heterogeneity"]
    assert hetero["available"] and hetero["match_rate"] == pytest.approx(1.0)
    assert {row["attribute"] for row in hetero["groups"]} == {"gender", "age_band", "race"}
    assert {row["group"] for row in hetero["groups"] if row["attribute"] == "age_band"} == {
        "<50",
        "50-69",
        "70+",
    }
    assert hetero["bonferroni_alpha"] == pytest.approx(settings.alpha / hetero["n_tests"])

    skewed = frame[(frame["variant"] == "a") | (frame["bucket"] % 3 == 0)]
    assert ab_analysis.analyse_frame(skewed, settings, inputs, fast=True)["decision"] == "invalid_srm"


def test_ab_analysis_failed_calls_batch_latency_and_adaptive_allocation(
    env: tuple[Settings, analysis.StudyInputs],
) -> None:
    from readmit_ab.serving.exposure_log import read_frame

    settings, inputs = env
    frame = read_frame(settings.exposure_db)
    for column in ("score", "flagged", "latency_ms"):
        frame[column] = frame[column].astype(float)
    base = ab_analysis.analyse_frame(frame, settings, inputs, fast=True)
    assert base["latency"]["mode"] == "single"
    assert base["validity"]["designed_share_b"] == pytest.approx(0.5)

    # Failed variant calls (served = 0) log no score and no flag: they stay in the ITT population but
    # must neither break the capacity check nor be counted as discordant.
    failed = frame.copy()
    rows = failed.index[::40]
    failed.loc[rows, "served"] = 0
    failed.loc[rows, ["score", "flagged", "latency_ms"]] = np.nan
    result = ab_analysis.analyse_frame(failed, settings, inputs, fast=True)
    assert result["validity"]["exposed"] == base["validity"]["exposed"]
    assert result["primary"]["n_a"] == base["primary"]["n_a"]
    assert result["capacity"]["parity_ok"]
    assert result["capacity"]["rate_a"] == pytest.approx(base["capacity"]["rate_a"], abs=0.01)
    assert result["capacity"]["n_a"] + result["capacity"]["n_b"] == N_USERS - len(rows)
    discordant = result["triggered"]["n_disc_a"] + result["triggered"]["n_disc_b"]
    assert discordant <= base["triggered"]["n_disc_a"] + base["triggered"]["n_disc_b"]
    assert result["triggered"]["share"] == pytest.approx(base["triggered"]["share"], abs=0.01)
    assert result["validity"]["served_share"]["a"] < 1.0

    # Batch traffic: every patient of a batch logs the duration of the whole call, far above a
    # per-request budget for both variants. The guardrail then bounds what B adds to a call.
    batch = frame.copy()
    call = np.arange(len(batch)) // 128
    batch["latency_ms"] = 250.0 + 0.01 * call + np.where(batch["variant"] == "b", 10.0, 0.0)
    latency = ab_analysis.analyse_frame(batch, settings, inputs, fast=True)["latency"]
    assert latency["mode"] == "batch"
    assert latency["b"]["n_calls"] < latency["b"]["n"] / 10
    assert latency["p95_diff_ms"] == pytest.approx(10.0, abs=0.5)
    assert latency["guardrail_pass"]
    batch["latency_ms"] += np.where(batch["variant"] == "b", 400.0, 0.0)
    assert not ab_analysis.analyse_frame(batch, settings, inputs, fast=True)["latency"]["guardrail_pass"]

    # Adaptive allocation: 80% of the traffic was sent to B with logged propensities. The split is
    # tested against the logged design, not against the configured 50/50.
    adaptive = frame[(frame["variant"] == "b") | (frame["bucket"] % 4 == 0)].copy()
    adaptive["propensity"] = np.where(adaptive["variant"] == "b", 0.8, 0.2)
    result = ab_analysis.analyse_frame(adaptive, settings, inputs, fast=True)
    assert result["validity"]["designed_share_b"] == pytest.approx(0.8)
    assert not result["validity"]["srm"]["flagged"]
    assert result["decision"] != "invalid_srm"
    assert result["stickiness"]["fixed_allocation"] is False
    assert result["stickiness"]["hash_mismatches"] is None


def test_replacement_trap_copies_of_a_patient_share_one_outcome() -> None:
    # 2,000 patients drawn 200,000 times: with one outcome per patient the difference between two
    # random halves keeps the variance 4 p (1 - p) / n_patients however many copies are drawn.
    rng = np.random.default_rng(12)
    p_event = np.full(2_000, 0.1)
    sim = replacement_trap.simulate_patient_unit(p_event, 200_000, 400, rng)
    plateau = math.sqrt(4 * 0.1 * 0.9 / 2_000)
    assert sim["diff"].std(ddof=1) == pytest.approx(plateau, rel=0.15)
    assert sim["se_cluster"].mean() == pytest.approx(sim["diff"].std(ddof=1), rel=0.15)
    assert sim["se_naive"].mean() < 0.15 * plateau
    z = sim["diff"] / sim["se_cluster"]
    assert abs(np.mean(np.abs(z) > 1.96) - 0.05) < 4 * math.sqrt(0.05 * 0.95 / 400)


def test_bandit(env: tuple[Settings, analysis.StudyInputs]) -> None:
    settings, inputs = env
    result = bandit.run(settings, fast=True, plots=False, inputs=inputs)
    _check_common(
        result, settings, "bandit", {"policies", "day", "days", "n_total", "true_effect_pp", "figures"}
    )
    policies = result["policies"]
    assert set(policies) == {"fixed", "explore_then_commit", "thompson", "thompson_triggered", "oracle"}
    assert len(result["day"]) == 2 * DAYS == len(policies["thompson"]["cumulative_regret"]["mean"])
    assert policies["oracle"]["final_regret_mean"] == pytest.approx(0.0, abs=1e-9)
    assert policies["fixed"]["final_regret_mean"] > 0
    assert policies["fixed"]["prob_wrong_arm"] == 0.0
    assert policies["explore_then_commit"]["regret_at_ab_end_mean"] == pytest.approx(
        policies["fixed"]["regret_at_ab_end_mean"], rel=0.2
    )
    assert set(policies["thompson"]["estimation"]) == {"naive", "ipw_hajek", "ipw_horvitz_thompson"}
    assert "estimation" not in policies["fixed"]
    assert 0.0 <= policies["thompson"]["prob_wrong_arm"] <= 1.0


def test_population_uncertainty(env: tuple[Settings, analysis.StudyInputs]) -> None:
    settings, inputs = env
    result = population_uncertainty.run(settings, fast=True, plots=False, inputs=inputs)
    _check_common(
        result, settings, "population_uncertainty",
        {"population", "ab_at_planned_n", "width_ratio_population_over_ab", "true_effect_pp", "histogram", "figures"},
    )  # fmt: skip
    population = result["population"]
    assert population["ci_low_pp"] < result["true_effect_pp"] < population["ci_high_pp"]
    assert population["se_pp"] == pytest.approx(population["se_analytic_pp"], rel=0.15)
    assert sum(result["histogram"]["counts"]) == result["n_bootstrap"]


def test_run_all_subset(env: tuple[Settings, analysis.StudyInputs]) -> None:
    settings, inputs = env
    report = run_all.run_all(
        settings, only=["population_uncertainty", "decision"], fast=True, plots=False, inputs=inputs
    )
    assert list(report) == ["population_uncertainty", "decision"]
    assert all(entry["status"] == "ok" for entry in report.values())
    with pytest.raises(ValueError, match="Unknown studies"):
        run_all.run_all(settings, only=["nope"], fast=True, plots=False, inputs=inputs)


def test_figures_are_written(env: tuple[Settings, analysis.StudyInputs], tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    settings, inputs = env
    settings = settings.model_copy(update={"reports_dir": str(tmp_path / "reports")})
    report = run_all.run_all(settings, fast=True, plots=True, inputs=inputs)
    assert all(entry["status"] == "ok" for entry in report.values()), report
    expected = {
        "power_curves", "power_heatmap", "replacement_trap", "peeking_fpr", "sequential_tradeoff", "peeking_example",
        "ab_cumulative_effect", "ab_estimators_forest", "ab_latency", "ab_daily_rates", "bandit_regret",
        "bandit_allocation", "population_uncertainty",
    }  # fmt: skip
    figures = Path(settings.reports_dir) / "figures"
    for name in expected:
        for suffix in ("png", "svg"):
            assert (figures / f"{name}.{suffix}").stat().st_size > 0, f"{name}.{suffix}"
