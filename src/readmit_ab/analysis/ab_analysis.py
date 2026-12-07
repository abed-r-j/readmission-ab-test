"""Study 4 - analysis of the live experiment, read from the router's exposure log.

The order of the analysis is the order in which a careful analyst reads an A/B test:

1. validity first (sample-ratio mismatch, stickiness, completeness of the outcome feed, capacity
   parity between the arms) - an invalid experiment has no result worth reading;
2. the pre-registered primary test (two-proportion z-test, O'Brien-Fleming boundaries at the weekly
   looks) and the service guardrail (latency);
3. more precise estimators of the same quantity (triggered analysis, CUPED), all compared with the
   simulator's ground truth, which a real experiment never has;
4. exploratory heterogeneity, labelled as such and Bonferroni-corrected.

The population is intention-to-treat: every exposed user counts in the arm they were assigned to,
including users whose variant call failed (``served = 0``).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import norm

from readmit_ab.analysis import (
    MissingInputError,
    StudyInputs,
    resolve_inputs,
    resolve_settings,
    results_dir,
    study_cli,
    want_plots,
    write_results,
    z_from_counts,
)
from readmit_ab.analysis.peeking import look_days

if TYPE_CHECKING:
    import pandas as pd

    from readmit_ab.config import Settings

STUDY = "ab_analysis"
#: Guardrail thresholds, identical to the Prometheus alert rules (ABLatencyGuardrail, ABCapacityMismatch).
LATENCY_GUARDRAIL_P95_MS = 100.0
CAPACITY_TOLERANCE = 0.015
MIN_SUBGROUP_PER_ARM = 200


def _load_frame(db: str | Path) -> pd.DataFrame:
    """Read ``exposures LEFT JOIN outcomes`` from the exposure database (read-only)."""
    from readmit_ab.serving.exposure_log import read_frame

    path = Path(db)
    if not path.exists():
        raise MissingInputError(
            f"Exposure database not found: {path}. Run the experiment first (router + simulator), "
            "or pass --db with the path of an exposure log."
        )
    frame = read_frame(path)
    if frame.empty:
        raise MissingInputError(f"The exposure database {path} contains no exposure yet.")
    return frame


def _ztest_dict(x_a: float, n_a: float, x_b: float, n_b: float, alpha: float) -> dict[str, Any]:
    """Two-proportion z-test as a plain dictionary (plus the course's normal-approximation check)."""
    from readmit_ab.stats.tests import normal_approx_ok, two_proportion_ztest

    out = dataclasses.asdict(two_proportion_ztest(x_a, n_a, x_b, n_b, alpha=alpha))
    out["normal_approx_ok"] = bool(normal_approx_ok(x_a, n_a) and normal_approx_ok(x_b, n_b))
    return out


def _latency(frame: pd.DataFrame, n_boot: int, alpha: float, rng: np.random.Generator) -> dict[str, Any]:
    """Latency guardrail: quantiles per variant and a bootstrap interval for the p95 difference.

    The router logs, for every patient, the duration of the variant call that served them. When the
    traffic arrives through ``/predict/batch`` all the patients of a batch share one duration, which is
    the cost of scoring the whole batch: the rows are then not independent observations and the
    duration is not comparable with a per-request budget (the Prometheus rule ABLatencyGuardrail
    excludes batch calls for the same reason). Batch traffic is detected from the repeated values; the
    statistics are then computed over distinct calls and the guardrail bounds what the challenger
    adds to a call (p95 of B minus p95 of A) instead of the absolute p95 of B.
    """
    served = frame[(frame["served"] == 1) & frame["latency_ms"].notna()]
    rows = {
        arm: served.loc[served["variant"] == arm, "latency_ms"].to_numpy(dtype=float) for arm in ("a", "b")
    }
    calls = {arm: np.unique(lat) for arm, lat in rows.items()}
    batch = any(lat.size >= 20 and calls[arm].size < 0.5 * lat.size for arm, lat in rows.items())
    values = calls if batch else rows
    out: dict[str, Any] = {
        "guardrail_p95_ms": LATENCY_GUARDRAIL_P95_MS,
        "n_bootstrap": n_boot,
        "mode": "batch" if batch else "single",
        "guardrail_rule": "p95(B) - p95(A) <= budget (batch calls)" if batch else "p95(B) <= budget",
    }
    for arm, lat in values.items():
        if lat.size == 0:
            out[arm] = {
                "n": 0,
                "n_calls": 0,
                "mean_ms": math.nan,
                "p50_ms": math.nan,
                "p95_ms": math.nan,
                "p99_ms": math.nan,
            }
            continue
        p50, p95, p99 = np.percentile(lat, [50, 95, 99])
        out[arm] = {
            "n": int(rows[arm].size),
            "n_calls": int(calls[arm].size),
            "mean_ms": float(lat.mean()),
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
        }
    if values["a"].size < 2 or values["b"].size < 2:
        out.update(
            {
                "p95_diff_ms": math.nan,
                "p95_diff_ci_low_ms": math.nan,
                "p95_diff_ci_high_ms": math.nan,
                "guardrail_pass": False,
            }
        )
        return out
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        sample_a = values["a"][rng.integers(0, values["a"].size, values["a"].size)]
        sample_b = values["b"][rng.integers(0, values["b"].size, values["b"].size)]
        diffs[i] = np.percentile(sample_b, 95) - np.percentile(sample_a, 95)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    p95_diff = float(out["b"]["p95_ms"] - out["a"]["p95_ms"])
    guarded = p95_diff if batch else float(out["b"]["p95_ms"])
    out.update(
        {
            "p95_diff_ms": p95_diff,
            "p95_diff_ci_low_ms": float(lo),
            "p95_diff_ci_high_ms": float(hi),
            "guardrail_pass": bool(guarded <= LATENCY_GUARDRAIL_P95_MS),
        }
    )
    return out


def _daily(outcomes: pd.DataFrame, alpha: float, tau2: float) -> dict[str, np.ndarray]:
    """Per-day and cumulative counts by exposure day, with naive and always-valid intervals."""
    from readmit_ab.stats.sequential import always_valid_ci, always_valid_p

    days = np.sort(outcomes["sim_day"].unique())
    position = np.searchsorted(days, outcomes["sim_day"].to_numpy())
    is_b = (outcomes["variant"] == "b").to_numpy()
    y = outcomes["readmitted"].to_numpy(dtype=float)
    size = days.size
    n_b = np.bincount(position, weights=is_b.astype(float), minlength=size)
    n_a = np.bincount(position, minlength=size) - n_b
    x_b = np.bincount(position, weights=y * is_b, minlength=size)
    x_a = np.bincount(position, weights=y, minlength=size) - x_b
    cum = {key: np.cumsum(value) for key, value in (("n_a", n_a), ("n_b", n_b), ("x_a", x_a), ("x_b", x_b))}
    diff, se, z = z_from_counts(cum["x_a"], cum["n_a"], cum["x_b"], cum["n_b"])
    crit = float(norm.ppf(1 - alpha / 2))
    av_ci = np.array(
        [always_valid_ci(float(d), float(s) ** 2, tau2, alpha) for d, s in zip(diff, se, strict=True)]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        daily_rate_a = np.where(n_a > 0, x_a / n_a, np.nan)
        daily_rate_b = np.where(n_b > 0, x_b / n_b, np.nan)
        cum_rate_a = np.where(cum["n_a"] > 0, cum["x_a"] / cum["n_a"], np.nan)
        cum_rate_b = np.where(cum["n_b"] > 0, cum["x_b"] / cum["n_b"], np.nan)
    return {
        "day": days,
        "n_a": n_a, "n_b": n_b, "x_a": x_a, "x_b": x_b,
        "cum_n_a": cum["n_a"], "cum_n_b": cum["n_b"], "cum_x_a": cum["x_a"], "cum_x_b": cum["x_b"],
        "daily_rate_a": daily_rate_a, "daily_rate_b": daily_rate_b,
        "cum_rate_a": cum_rate_a, "cum_rate_b": cum_rate_b,
        "effect": diff, "se": se, "z": z,
        "ci_low": diff - crit * se, "ci_high": diff + crit * se,
        "always_valid_ci_low": av_ci[:, 0], "always_valid_ci_high": av_ci[:, 1],
        "always_valid_p": always_valid_p(diff, se**2, tau2),
    }  # fmt: skip


def _sequential(daily: dict[str, np.ndarray], settings: Settings) -> dict[str, Any]:
    """Pre-registered group-sequential analysis: O'Brien-Fleming boundaries at the weekly looks.

    While the experiment runs, the information fraction of a look is its share of the planned sample.
    Once every planned day has been observed the last look is the final analysis and receives all the
    remaining alpha (information fraction 1), whatever the realised sample size - the standard
    treatment of a final sample that differs from the plan.
    """
    from readmit_ab.stats.sequential import group_sequential_boundaries

    n_days = daily["day"].size
    planned_days = int(settings.planned_days)
    complete = n_days >= planned_days
    cum_n = daily["cum_n_a"] + daily["cum_n_b"]
    positions = [int(p) for p in look_days(planned_days, int(settings.n_looks)) if p <= n_days]
    if complete and positions:
        positions[-1] = n_days
    denominator = float(cum_n[-1]) if complete else float(2 * settings.planned_n_per_arm)
    looks: list[dict[str, Any]] = []
    fractions: list[float] = []
    for position in positions:
        fraction = min(float(cum_n[position - 1]) / denominator, 1.0)
        if fraction <= 0 or (fractions and fraction <= fractions[-1]):
            continue
        fractions.append(fraction)
        looks.append(
            {
                "look": len(fractions),
                "day": int(daily["day"][position - 1]),
                "day_index": position,
                "information_fraction": fraction,
                "z": float(daily["z"][position - 1]),
                "effect": float(daily["effect"][position - 1]),
            }
        )
    decision, stopped_at = "running", None
    if looks:
        bounds = group_sequential_boundaries(fractions, alpha=settings.alpha, spending="obf")
        for look, bound in zip(looks, bounds, strict=True):
            look["boundary_z"] = float(bound)
            look["crossed"] = bool(abs(look["z"]) > bound)
            if look["crossed"] and stopped_at is None:
                stopped_at = look["look"]
                decision = "ship_b" if look["z"] < 0 else "keep_a"
    if stopped_at is None and complete:
        decision = "keep_a"
    return {
        "design": f"O'Brien-Fleming alpha spending, {settings.n_looks} equally spaced looks",
        "complete": complete,
        "information_vs_plan": float(cum_n[-1]) / float(2 * settings.planned_n_per_arm),
        "looks": looks,
        "stopped_at_look": stopped_at,
        "decision": decision,
    }


def _triggered(outcomes: pd.DataFrame, naive_var: float, alpha: float) -> dict[str, Any]:
    """Triggered estimator on the users for whom the other model's flag was logged (shadow scoring)."""
    from readmit_ab.stats.triggered import triggered_effect

    # Both flags must be known: a failed variant call (served = 0) logs no flag, and NaN != x would
    # otherwise count that user as discordant.
    shadow = outcomes[outcomes["flagged_shadow"].notna() & outcomes["flagged"].notna()]
    if shadow.empty:
        return {"available": False, "reason": "shadow scoring was off: the discordant set is unknown"}
    is_b = (shadow["variant"] == "b").to_numpy()
    discordant = shadow["flagged"].to_numpy(dtype=float) != shadow["flagged_shadow"].to_numpy(dtype=float)
    y = shadow["readmitted"].to_numpy(dtype=float)
    result = triggered_effect(
        int((~is_b).sum()), int(is_b.sum()),
        int((discordant & ~is_b).sum()), float(y[discordant & ~is_b].sum()),
        int((discordant & is_b).sum()), float(y[discordant & is_b].sum()),
        naive_var=naive_var, alpha=alpha,
    )  # fmt: skip
    out = dataclasses.asdict(result)
    out.update(
        {"available": True, "n_with_shadow": len(shadow), "shadow_coverage": len(shadow) / len(outcomes)}
    )
    return out


def _cuped(outcomes: pd.DataFrame, alpha: float) -> dict[str, Any]:
    """CUPED with the champion score as covariate (pre-treatment, known for both arms via shadow scoring)."""
    from readmit_ab.stats.cuped import cuped_adjust

    is_b = (outcomes["variant"] == "b").to_numpy()
    champion = np.where(
        is_b, outcomes["score_shadow"].to_numpy(dtype=float), outcomes["score"].to_numpy(dtype=float)
    )
    keep = np.isfinite(champion)
    y = outcomes["readmitted"].to_numpy(dtype=float)
    if (keep & is_b).sum() < 2 or (keep & ~is_b).sum() < 2:
        return {
            "available": False,
            "reason": "the champion score is not logged for arm B (shadow scoring off)",
        }
    out = dict(
        cuped_adjust(y[keep & ~is_b], champion[keep & ~is_b], y[keep & is_b], champion[keep & is_b], alpha)
    )
    out.update({"available": True, "covariate": "champion score", "n_used": int(keep.sum())})
    return out


def _age_band(age: Any) -> str:
    """Collapse the ten-year age brackets of the dataset (``[70-80)``) into three bands."""
    match = re.search(r"\d+", str(age))
    if match is None:
        return "missing"
    lower = int(match.group())
    if lower < 50:
        return "<50"
    return "50-69" if lower < 70 else "70+"


def _heterogeneity(outcomes: pd.DataFrame, test_frame: pd.DataFrame | None, alpha: float) -> dict[str, Any]:
    """Exploratory subgroup effects (gender, age band, race), Bonferroni-corrected.

    Not pre-registered: the purpose is to check that no group is visibly harmed, not to claim subgroup
    effects. Subgroups too small for the normal approximation are reported without a test.
    """
    if test_frame is None:
        return {"available": False, "reason": "no audit columns available", "groups": []}
    audit = test_frame[["patient_nbr", "race", "gender", "age"]].copy()
    audit["patient_nbr"] = audit["patient_nbr"].astype(str)
    audit = audit.drop_duplicates("patient_nbr")
    audit["age_band"] = audit["age"].map(_age_band)
    merged = outcomes[["patient_nbr", "variant", "readmitted"]].copy()
    merged["patient_nbr"] = merged["patient_nbr"].astype(str)
    merged = merged.merge(audit, on="patient_nbr", how="left")
    groups: list[dict[str, Any]] = []
    for attribute in ("gender", "age_band", "race"):
        for level, part in merged.groupby(attribute, dropna=True):
            is_b = (part["variant"] == "b").to_numpy()
            y = part["readmitted"].to_numpy(dtype=float)
            n_a, n_b = int((~is_b).sum()), int(is_b.sum())
            row: dict[str, Any] = {
                "attribute": attribute,
                "group": str(level),
                "n_a": n_a,
                "n_b": n_b,
                "tested": False,
            }
            if min(n_a, n_b) >= MIN_SUBGROUP_PER_ARM:
                test = _ztest_dict(float(y[~is_b].sum()), n_a, float(y[is_b].sum()), n_b, alpha)
                row.update({key: test[key] for key in ("rate_a", "rate_b", "diff", "se", "z", "p_value")})
                row["tested"] = bool(test["normal_approx_ok"])
            groups.append(row)
    n_tests = sum(1 for row in groups if row["tested"])
    bonferroni = alpha / n_tests if n_tests else math.nan
    crit = float(norm.ppf(1 - bonferroni / 2)) if n_tests else math.nan
    for row in groups:
        if row["tested"]:
            row["ci_low_bonferroni"] = row["diff"] - crit * row["se"]
            row["ci_high_bonferroni"] = row["diff"] + crit * row["se"]
            row["significant_bonferroni"] = bool(row["p_value"] < bonferroni)
    return {
        "available": True,
        "exploratory": True,
        "n_tests": n_tests,
        "bonferroni_alpha": bonferroni,
        "any_significant": any(row.get("significant_bonferroni", False) for row in groups),
        "match_rate": float(merged["gender"].notna().mean()),
        "groups": groups,
    }


def _stickiness(frame: pd.DataFrame, settings: Settings) -> dict[str, Any]:
    """Audit of the sticky assignment: one variant per user, and the logged arm equals the hash.

    The hash check is only meaningful in fixed mode (in Thompson mode the arm depends on the allocation
    share at the time of first exposure), which is detected from the logged propensities.
    """
    from readmit_ab.assignment import assign

    variants_per_user = frame.groupby("user_id")["variant"].nunique()
    share_b = settings.treatment_share
    expected = np.where(frame["variant"] == "b", share_b, 1 - share_b)
    # The router logs the realised share round(share * n_buckets) / n_buckets, hence the tolerance.
    tolerance = 1.0 / max(int(settings.n_buckets), 1) + 1e-9
    fixed_mode = bool(
        np.allclose(frame["propensity"].to_numpy(dtype=float), expected, rtol=0.0, atol=tolerance)
    )
    out: dict[str, Any] = {
        "n_users": int(variants_per_user.size),
        "max_variants_per_user": int(variants_per_user.max()),
        "users_with_several_variants": int((variants_per_user > 1).sum()),
        "duplicate_exposure_rows": int(frame["user_id"].duplicated().sum()),
        "fixed_allocation": fixed_mode,
        "hash_mismatches": None,
    }
    if fixed_mode:
        rehashed = [
            assign(str(user), settings.experiment_salt, share_b, settings.n_buckets)
            for user in frame["user_id"]
        ]
        out["hash_mismatches"] = int((np.asarray(rehashed) != frame["variant"].to_numpy(dtype=str)).sum())
    per_patient = frame.groupby("patient_nbr")["variant"].nunique()
    out["real_patients"] = int(per_patient.size)
    out["real_patients_in_both_arms_share"] = float((per_patient > 1).mean())
    out["ok"] = bool(out["users_with_several_variants"] == 0 and not out["hash_mismatches"])
    return out


def _estimator_row(
    name: str, label: str, diff: float, low: float, high: float, truth: float
) -> dict[str, Any]:
    return {
        "name": name,
        "label": label,
        "estimate_pp": 100 * diff,
        "ci_low_pp": 100 * low,
        "ci_high_pp": 100 * high,
        "half_width_pp": 100 * (high - low) / 2,
        "covers_truth": bool(low <= truth <= high),
        "excludes_zero": bool(low > 0 or high < 0),
    }


def analyse_frame(
    frame: pd.DataFrame, settings: Settings, inputs: StudyInputs, *, fast: bool = False
) -> dict[str, Any]:
    """Every number of the live analysis, computed from the joined exposure / outcome frame."""
    from readmit_ab.stats.cluster import cluster_robust_diff
    from readmit_ab.stats.sequential import always_valid_ci
    from readmit_ab.stats.tests import srm_test

    rng = np.random.default_rng([settings.seed, 4])
    alpha = settings.alpha
    tau2 = settings.mde_abs**2
    frame = frame[frame["variant"].isin(["a", "b"])].copy()
    is_b_all = (frame["variant"] == "b").to_numpy()
    outcomes = frame[frame["readmitted"].notna()]
    if outcomes.empty or outcomes["variant"].nunique() < 2:
        raise MissingInputError("The exposure log has no outcome in both arms yet: nothing to analyse.")
    is_b = (outcomes["variant"] == "b").to_numpy()
    y = outcomes["readmitted"].to_numpy(dtype=float)

    exposed = {"a": int((~is_b_all).sum()), "b": int(is_b_all.sum())}
    with_outcome = {"a": int((~is_b).sum()), "b": int(is_b.sum())}
    served = frame["served"].to_numpy(dtype=float)
    # Designed share of B = average logged probability of being sent to B. It equals the configured
    # share in fixed mode and follows the allocation in Thompson mode, where testing the split against
    # the configured share would flag a healthy adaptive experiment (the live analyzer does the same).
    propensity = frame["propensity"].to_numpy(dtype=float)
    prob_b = np.where(is_b_all, propensity, 1.0 - propensity)
    designed_share = float(np.nanmean(prob_b)) if np.isfinite(prob_b).any() else math.nan
    if not 0.0 < designed_share < 1.0:
        designed_share = float(settings.treatment_share)
    validity = {
        "exposed": exposed,
        "outcomes": with_outcome,
        "outcome_completeness": {
            arm: with_outcome[arm] / exposed[arm] if exposed[arm] else math.nan for arm in exposed
        },
        "served_share": {"a": float(served[~is_b_all].mean()), "b": float(served[is_b_all].mean())},
        "designed_share_b": designed_share,
        "srm": dataclasses.asdict(srm_test(exposed["a"], exposed["b"], share_b=designed_share)),
    }

    primary = _ztest_dict(
        float(y[~is_b].sum()), with_outcome["a"], float(y[is_b].sum()), with_outcome["b"], alpha
    )
    # Flag rate among the users whose variant answered: a failed call (served = 0) logs no flag.
    flagged = frame["flagged"].to_numpy(dtype=float)
    scored = np.isfinite(flagged)
    capacity = _ztest_dict(
        float(flagged[scored & ~is_b_all].sum()), int((scored & ~is_b_all).sum()),
        float(flagged[scored & is_b_all].sum()), int((scored & is_b_all).sum()), alpha,
    )  # fmt: skip
    capacity.update(
        {
            "target": settings.capacity_share,
            "tolerance": CAPACITY_TOLERANCE,
            "parity_ok": bool(abs(capacity["diff"]) <= CAPACITY_TOLERANCE),
        }
    )

    daily = _daily(outcomes, alpha, tau2)
    sequential = _sequential(daily, settings)
    av_low, av_high = always_valid_ci(primary["diff"], primary["se"] ** 2, tau2, alpha)
    always_valid = {
        "tau_pp": 100 * settings.mde_abs,
        "p_value": float(daily["always_valid_p"][-1]),
        "ci_low": av_low,
        "ci_high": av_high,
    }
    triggered = _triggered(outcomes, primary["se"] ** 2, alpha)
    cuped = _cuped(outcomes, alpha)
    cluster = cluster_robust_diff(
        y, outcomes["patient_nbr"].to_numpy(dtype=str), outcomes["variant"].to_numpy(dtype=str), alpha
    )

    twin = inputs.test
    true_rate_a, true_rate_b = twin.true_rates()
    truth = float(twin.true_effect())
    estimators = [
        _estimator_row(
            "naive",
            "Two-proportion z-test (primary)",
            primary["diff"],
            primary["ci_low"],
            primary["ci_high"],
            truth,
        ),
        _estimator_row(
            "cluster",
            "Cluster-robust (real patient)",
            cluster["diff"],
            cluster["ci_low"],
            cluster["ci_high"],
            truth,
        ),
        _estimator_row("always_valid", "Always-valid (mSPRT)", primary["diff"], av_low, av_high, truth),
    ]
    if cuped["available"]:
        estimators.append(
            _estimator_row(
                "cuped", "CUPED (champion score)", cuped["diff"], cuped["ci_low"], cuped["ci_high"], truth
            )
        )
    if triggered["available"] and math.isfinite(triggered["se"]):
        estimators.append(
            _estimator_row(
                "triggered",
                "Triggered (discordant patients)",
                triggered["itt_effect"],
                triggered["ci_low"],
                triggered["ci_high"],
                truth,
            )
        )

    latency = _latency(frame, 100 if fast else 1000, alpha, rng)
    stickiness = _stickiness(frame, settings)
    guardrails_ok = bool(latency["guardrail_pass"] and capacity["parity_ok"] and stickiness["ok"])
    if validity["srm"]["flagged"]:
        decision = "invalid_srm"
    elif sequential["decision"] == "ship_b" and not guardrails_ok:
        decision = "keep_a_guardrail"
    else:
        decision = sequential["decision"]

    verdict = {
        "ship_b": "B wins: ship the challenger",
        "keep_a": "no detectable benefit: keep the champion",
        "keep_a_guardrail": "B reduces readmissions but fails a guardrail: keep the champion",
        "running": "experiment still running",
        "invalid_srm": "invalid: sample-ratio mismatch",
    }[decision]
    headline = (
        f"B - A = {100 * primary['diff']:.2f} pt (95% CI {100 * primary['ci_low']:.2f} to "
        f"{100 * primary['ci_high']:.2f}, p = {primary['p_value']:.3g}) on "
        f"{with_outcome['a'] + with_outcome['b']:,} patients; {verdict}."
    )
    return {
        "study": STUDY,
        "headline": headline,
        "fast": fast,
        "alpha": alpha,
        "decision": decision,
        "verdict": verdict,
        "guardrails_ok": guardrails_ok,
        "validity": validity,
        "primary": primary,
        "capacity": capacity,
        "latency": latency,
        "sequential": sequential,
        "always_valid": always_valid,
        "triggered": triggered,
        "cuped": cuped,
        "cluster": cluster,
        "ground_truth": {"rate_a": true_rate_a, "rate_b": true_rate_b, "effect": truth, "effect_pp": 100 * truth,
                         "p_avoid": twin.p_avoid, "estimate_error_pp": 100 * (primary["diff"] - truth)},
        "estimators": estimators,
        "heterogeneity": _heterogeneity(outcomes, inputs.test_frame, alpha),
        "stickiness": stickiness,
        "daily": daily,
        "figures": [],
    }  # fmt: skip


def _summary_markdown(result: dict[str, Any]) -> str:
    """Human-readable summary table (``reports/results/summary.md``), generated from the results."""
    primary, validity, latency = result["primary"], result["validity"], result["latency"]
    lines = [
        "# Readmission A/B test - summary",
        "",
        f"**Decision:** {result['verdict']}.",
        "",
        "## Validity checks",
        "",
        "| Check | Value | Status |",
        "|---|---|---|",
        f"| Sample-ratio mismatch | {validity['exposed']['a']:,} vs {validity['exposed']['b']:,} exposed, "
        f"p = {validity['srm']['p_value']:.3g} | {'FAIL' if validity['srm']['flagged'] else 'ok'} |",
        f"| Outcome completeness | A {100 * validity['outcome_completeness']['a']:.1f}%, "
        f"B {100 * validity['outcome_completeness']['b']:.1f}% | - |",
        f"| Capacity parity (flag rate) | A {100 * result['capacity']['rate_a']:.2f}%, "
        f"B {100 * result['capacity']['rate_b']:.2f}% | {'ok' if result['capacity']['parity_ok'] else 'FAIL'} |",
        f"| Latency p95 | A {latency['a']['p95_ms']:.1f} ms, B {latency['b']['p95_ms']:.1f} ms "
        f"(guardrail {latency['guardrail_p95_ms']:.0f} ms) | {'ok' if latency['guardrail_pass'] else 'FAIL'} |",
        f"| Sticky assignment | {result['stickiness']['users_with_several_variants']} users with several variants, "
        f"{result['stickiness']['hash_mismatches']} hash mismatches | {'ok' if result['stickiness']['ok'] else 'FAIL'} |",
        "",
        "## Primary result",
        "",
        f"Readmission rate A {100 * primary['rate_a']:.2f}% (n = {int(primary['n_a']):,}), "
        f"B {100 * primary['rate_b']:.2f}% (n = {int(primary['n_b']):,}); z = {primary['z']:.2f}, "
        f"p = {primary['p_value']:.3g}.",
        "",
        f"## Estimators against the simulator's ground truth ({result['ground_truth']['effect_pp']:.3f} pt)",
        "",
        "| Estimator | Effect (pt) | 95% CI (pt) | Half-width (pt) | Covers truth |",
        "|---|---|---|---|---|",
    ]
    for row in result["estimators"]:
        lines.append(
            f"| {row['label']} | {row['estimate_pp']:.3f} | {row['ci_low_pp']:.3f} to {row['ci_high_pp']:.3f} | "
            f"{row['half_width_pp']:.3f} | {'yes' if row['covers_truth'] else 'no'} |"
        )
    lines += [
        "",
        "## Pre-registered looks (O'Brien-Fleming)",
        "",
        "| Look | Day | Information | z | Boundary | Crossed |",
        "|---|---|---|---|---|---|",
    ]
    for look in result["sequential"]["looks"]:
        lines.append(
            f"| {look['look']} | {look['day']} | {100 * look['information_fraction']:.0f}% | {look['z']:.2f} | "
            f"+/-{look['boundary_z']:.2f} | {'yes' if look['crossed'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def run(
    settings: Settings | None = None,
    *,
    fast: bool = False,
    plots: bool = True,
    inputs: StudyInputs | None = None,
    db: str | Path | None = None,
    frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Analyse the live experiment; ``frame`` (tests) or ``db`` override the configured exposure log."""
    settings = resolve_settings(settings)
    inputs = resolve_inputs(settings, inputs)
    source = "injected frame" if frame is not None else str(db or settings.exposure_db)
    if frame is None:
        frame = _load_frame(source)
    result = analyse_frame(frame, settings, inputs, fast=fast)
    result["source"] = source
    if want_plots(plots):
        result["figures"] = (
            _plot_cumulative(result, settings.reports_dir)
            + _plot_forest(result, settings.reports_dir)
            + _plot_latency(result, settings.reports_dir)
            + _plot_daily(result, settings.reports_dir)
        )
    summary_path = results_dir(settings) / "summary.md"
    summary_path.write_text(_summary_markdown(result), encoding="utf-8")
    result["summary_path"] = str(summary_path)
    return write_results(settings, STUDY, result)


def _effect_title(result: dict[str, Any]) -> str:
    primary = result["primary"]
    if primary["ci_high"] < 0:
        return (
            f"The challenger lowers 30-day readmissions by {abs(100 * primary['diff']):.2f} points "
            f"(95% CI {abs(100 * primary['ci_high']):.2f} to {abs(100 * primary['ci_low']):.2f})"
        )
    if primary["ci_low"] > 0:
        return f"The challenger raises 30-day readmissions by {100 * primary['diff']:.2f} points"
    return (
        f"No detectable difference yet: {100 * primary['diff']:+.2f} points "
        f"(95% CI {100 * primary['ci_low']:+.2f} to {100 * primary['ci_high']:+.2f})"
    )


def _plot_cumulative(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``ab_cumulative_effect``: cumulative effect with naive and always-valid intervals."""
    from readmit_ab.analysis import style

    daily = result["daily"]
    day = np.asarray(daily["day"], dtype=float)

    def series(key: str) -> np.ndarray:
        values = np.array([v if v is not None else np.nan for v in daily[key]], dtype=float)
        # The always-valid interval is unbounded on days without information: leave a gap in the band.
        return 100 * np.where(np.isfinite(values), values, np.nan)

    effect, low, high = series("effect"), series("ci_low"), series("ci_high")
    av_low, av_high = series("always_valid_ci_low"), series("always_valid_ci_high")
    fig, ax = style.new_figure()
    ax.fill_between(day, av_low, av_high, color=style.COLOR_ACCENT, alpha=0.16, linewidth=0)
    ax.fill_between(day, low, high, color=style.COLOR_B, alpha=0.28, linewidth=0)
    ax.plot(day, effect, color=style.COLOR_B, linewidth=2.6)
    ax.axhline(0, color=style.COLOR_INK, linewidth=0.9)
    truth = result["ground_truth"]["effect_pp"]
    style.reference_line(ax, truth, f"simulator ground truth {truth:.2f} pt", color=style.COLOR_INK)
    for look in result["sequential"]["looks"]:
        idx = look["day_index"] - 1
        ax.plot(
            [day[idx]],
            [effect[idx]],
            marker="s",
            markersize=8,
            linestyle="none",
            color=style.COLOR_BAD if look["crossed"] else style.COLOR_INK,
            markeredgecolor="white",
            zorder=5,
        )
    style.direct_label(ax, day[-1], effect[-1], "estimate", style.COLOR_B)
    style.direct_label(ax, day[-1], high[-1], "95% CI", style.COLOR_B, fontweight="normal", va="bottom")
    style.direct_label(
        ax, day[-1], av_high[-1], "always-valid CI", style.COLOR_ACCENT, fontweight="normal", va="bottom"
    )
    span = (
        float(np.nanmax(np.abs(np.concatenate([low[len(low) // 4 :], high[len(high) // 4 :], [truth]]))))
        * 1.6
    )
    ax.set_ylim(-span, span)
    ax.set_xlim(day[0], day[-1] + 0.14 * max(day[-1] - day[0], 1))
    ax.set_xlabel("Simulated day of exposure")
    ax.set_ylabel("Cumulative effect on the readmission rate (points, B - A)")
    style.heading(
        fig,
        _effect_title(result),
        "Squares: the four pre-registered looks (red = O'Brien-Fleming boundary crossed). The always-valid "
        "band may be read on any day.",
    )
    style.footnote(
        fig,
        f"Intention-to-treat, {int(result['primary']['n_a'] + result['primary']['n_b']):,} patients with a 30-day outcome.",
    )
    return style.save(fig, "ab_cumulative_effect", reports_dir)


def _plot_forest(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``ab_estimators_forest``: every estimator against the ground truth."""
    from readmit_ab.analysis import style

    rows = result["estimators"][::-1]
    fig, ax = style.new_figure()
    fig.subplots_adjust(left=0.30)
    truth = result["ground_truth"]["effect_pp"]
    for i, row in enumerate(rows):
        color = style.COLOR_B if row["name"] in ("triggered", "cuped") else style.COLOR_A
        ax.plot(
            [row["ci_low_pp"], row["ci_high_pp"]], [i, i], color=color, linewidth=3.2, solid_capstyle="butt"
        )
        ax.plot(
            [row["estimate_pp"]],
            [i],
            marker="o",
            markersize=10,
            color=color,
            markeredgecolor="white",
            zorder=4,
        )
        ax.annotate(
            f"+/-{row['half_width_pp']:.2f} pt",
            xy=(row["ci_high_pp"], i),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=color,
            annotation_clip=False,
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row["label"] for row in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=style.COLOR_INK, linewidth=0.9)
    style.reference_line(ax, truth, "ground truth", axis="x", color=style.COLOR_BAD)
    ax.set_xlabel("Estimated effect on the readmission rate (points, B - A) with 95% interval")
    widths = {row["name"]: row["half_width_pp"] for row in rows}
    if "triggered" in widths and widths["triggered"] > 0:
        gain = (widths["naive"] / widths["triggered"]) ** 2
        title = f"Analysing only the patients the two models rank differently is worth {gain:.1f}x the sample"
    else:
        title = "All estimators agree with the simulator's ground truth"
    style.heading(
        fig,
        title,
        "Same experiment, same data: the triggered and CUPED estimators remove noise that "
        "cannot contain the effect.",
    )
    style.footnote(
        fig,
        "The ground truth exists only because the outcome is simulated; a real experiment has the intervals alone.",
    )
    return style.save(fig, "ab_estimators_forest", reports_dir)


def _plot_latency(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``ab_latency``: latency quantiles per variant against the guardrail."""
    from readmit_ab.analysis import style

    latency = result["latency"]
    fig, ax = style.new_figure()
    quantiles = [("p50_ms", "median"), ("p95_ms", "p95"), ("p99_ms", "p99")]
    width = 0.36
    for offset, arm, color in ((-width / 2, "a", style.COLOR_A), (width / 2, "b", style.COLOR_B)):
        values = [latency[arm][key] or 0.0 for key, _ in quantiles]
        bars = ax.bar(np.arange(len(quantiles)) + offset, values, width=width, color=color)
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                f"{value:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                color=color,
                fontweight="bold",
            )
        ax.annotate(
            f"variant {arm.upper()}",
            xy=(offset, values[0]),
            xytext=(0, 18),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
            color=color,
        )
    style.reference_line(
        ax,
        latency["guardrail_p95_ms"],
        f"p95 guardrail {latency['guardrail_p95_ms']:.0f} ms",
        color=style.COLOR_BAD,
    )
    ax.set_xticks(np.arange(len(quantiles)))
    ax.set_xticklabels([label for _, label in quantiles])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Variant call latency measured by the router (ms)")
    ax.set_ylim(
        0, max(latency["guardrail_p95_ms"], latency["a"]["p99_ms"] or 0, latency["b"]["p99_ms"] or 0) * 1.2
    )
    status = "stays within" if latency["guardrail_pass"] else "breaks"
    style.heading(
        fig,
        f"The challenger {status} the latency guardrail: p95 {latency['b']['p95_ms']:.1f} ms vs "
        f"{latency['a']['p95_ms']:.1f} ms for the champion",
        f"p95 difference B - A = {latency['p95_diff_ms']:.1f} ms (bootstrap 95% CI "
        f"{latency['p95_diff_ci_low_ms']:.1f} to {latency['p95_diff_ci_high_ms']:.1f} ms).",
    )
    style.footnote(
        fig,
        f"{latency['a']['n']:,} and {latency['b']['n']:,} served requests; latency of the assigned variant's own call.",
    )
    return style.save(fig, "ab_latency", reports_dir)


def _plot_daily(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``ab_daily_rates``: daily and cumulative readmission rate per variant."""
    from readmit_ab.analysis import style

    daily = result["daily"]
    day = np.asarray(daily["day"], dtype=float)
    fig, ax = style.new_figure()
    last = {}
    for arm, color in (("a", style.COLOR_A), ("b", style.COLOR_B)):
        per_day = 100 * np.array(
            [v if v is not None else np.nan for v in daily[f"daily_rate_{arm}"]], dtype=float
        )
        cumulative = 100 * np.array(
            [v if v is not None else np.nan for v in daily[f"cum_rate_{arm}"]], dtype=float
        )
        ax.plot(day, per_day, color=color, linewidth=1.0, alpha=0.45, marker="o", markersize=3)
        ax.plot(day, cumulative, color=color, linewidth=2.8)
        last[arm] = cumulative[-1]
    gap = (4, 9) if last["a"] >= last["b"] else (4, -9)
    style.direct_label(ax, day[-1], last["a"], f"A (champion) {last['a']:.2f}%", style.COLOR_A, xytext=gap)
    style.direct_label(
        ax, day[-1], last["b"], f"B (challenger) {last['b']:.2f}%", style.COLOR_B, xytext=(gap[0], -gap[1])
    )
    ax.set_xlim(day[0], day[-1] + 0.2 * max(day[-1] - day[0], 1))
    ax.set_xlabel("Simulated day of exposure")
    ax.set_ylabel("30-day readmission rate (%)")
    style.heading(
        fig,
        "Daily rates are too noisy to read; the cumulative rates separate slowly"
        if result["primary"]["ci_high"] < 0
        else "Daily rates overlap; the cumulative rates of the two variants stay close",
        "Thin lines: readmission rate of the patients exposed each day. Thick lines: cumulative rate.",
    )
    style.footnote(
        fig,
        "A daily difference is dominated by sampling noise: this is why the decision uses cumulative data at pre-registered looks.",
    )
    return style.save(fig, "ab_daily_rates", reports_dir)


def _extra_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db", default=None, help="path of the exposure database (default: settings.exposure_db)"
    )


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    return study_cli(run, __doc__.splitlines()[0], argv, extra=_extra_args)


if __name__ == "__main__":
    raise SystemExit(main())
