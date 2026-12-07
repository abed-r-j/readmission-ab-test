"""Live analyzer: turns the exposure log into experiment statistics exported as Prometheus gauges.

Why a separate service
----------------------
The router must stay fast and dumb: it assigns, forwards and logs.  Statistics belong to a process
that can fail or restart without touching traffic.  Every ``analyzer_interval_s`` this service opens
the exposure database READ-ONLY, lets SQLite aggregate (the counts are one linear scan of the log and
no exposure row is loaded into Python; the latency guardrail needs quantiles, which SQLite does not
have, so a second query returns the call durations grouped by value: a few hundred rows for batch
traffic, at most one small row per patient for single-request traffic; a third query returns the
counts per exposure day and variant, two rows per day, for the sequential looks), runs the
pre-registered statistics from :mod:`readmit_ab.stats`, and publishes them for Grafana and the alert
rules.

How the live decision is taken
------------------------------
The live decision is the pre-registered rule of ``docs/experiment_design.md`` (sections 5 and 6),
computed by the function the offline analysis calls
(:func:`readmit_ab.stats.sequential.group_sequential_decision`):

1. sample-ratio mismatch -> ``-1`` (the randomisation is broken, no effect estimate is trustworthy);
2. an O'Brien-Fleming boundary is crossed at one of the pre-registered looks -> ``1`` (ship B) when
   ``z < 0``, ``2`` (keep A) when ``z > 0``.  The first crossing decides and the z of later looks
   cannot undo it (see below for the one way it can still change: the boundaries at completion);
   the reason names the look, its day, z and the boundary;
3. every planned day observed, every outcome received and no boundary crossed -> ``2`` (keep A);
4. otherwise ``0`` (running); the reason says which look comes next;
5. when rule 2 says "ship B", the service guardrails are checked: if one fails the decision becomes
   ``3`` (keep A, a guardrail failed) and the reason names the guardrail.

When a look is evaluated
------------------------
Outcomes arrive after the exposures (label delay), so the counts of a day keep changing for a while.
A look placed on day ``d`` is evaluated only once it is MATURE: every exposure of the days up to ``d``
has its outcome, and the log already contains a later day (or the experiment is complete, which means
all planned days are in the log and no outcome is pending).  Until then the look is not evaluated:
its gauges are NaN and the decision cannot use it.  The counts of a mature look are final, so its z
does not change between polls and a restart of this service reproduces the same decision from the log.
The last planned look is the final analysis: it is evaluated only when the experiment is complete,
on the last day of the log, also when the log holds more days than planned.
Once the experiment is complete the looks (z, information fractions, boundaries, decision) are the
ones the offline analysis reports for the same log.

What can still change after a look was evaluated
------------------------------------------------
The z of an evaluated look does not change, but its boundary can.  While the experiment runs, the
information fraction of a look is its share of the planned sample; at completion the offline rule,
which this service follows, recomputes every fraction against the realised sample.  If the realised
sample equals the plan, nothing moves.  If it is larger, the boundaries of the interim looks rise at
completion, and a "ship B" or "keep A" reported from an interim crossing can be withdrawn; if it is
smaller, they fall, and an interim look reported as not crossed can count as crossed.  The service
keeps no memory of an earlier crossing, so that its final decision is always the offline one.  The
same holds if the log keeps growing after it was complete: the log has no end marker, so "complete"
is inferred from its content, and new patients (on the last day, or on days beyond the plan) arriving
after every earlier outcome was received reopen the experiment and move the final look.

What is shown but does not decide
---------------------------------
The always-valid p-value (mixture SPRT) and its confidence sequence are still computed and exported.
Section 5 of the design allows reading them as evidence between looks; they are not a stopping rule
and never change ``ab_decision``.  The same holds for the fixed-horizon p-value and for
``ab_obf_boundary_z``, the O'Brien-Fleming spending curve at the current information fraction, which
is drawn as a visual guide next to the running z.

Why rule 5 exists
-----------------
The pre-registered rule ships the challenger only if the outcome favours it AND every guardrail holds.
In the first experiment the dashboard showed "Ship B" while the offline analysis kept the champion
because the latency guardrail had failed.  The guardrails only ever downgrade a "ship B": they cannot
turn "running", "keep A" or "invalid" into anything else.

* Latency: :func:`readmit_ab.stats.guardrails.latency_guardrail`, the same function the offline
  analysis calls (p95 of B within the budget for single requests; p95 of B minus p95 of A within the
  budget, over distinct calls, for batch traffic).
* Capacity parity: the flag rates of the two variants differ by at most the shared tolerance.
* A guardrail that cannot be evaluated yet (no latency logged, no served user) does not hold.

The only difference from the offline decision: the offline analysis also checks sticky assignment.
That guardrail has no live counterpart on purpose: ``user_id`` is the primary key of the exposure log,
so a user with two variants cannot appear in it, and re-hashing every user on every poll is the job of
the offline audit.
"""

from __future__ import annotations

import json
import logging
import math
import os
import signal
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from prometheus_client import CollectorRegistry, Gauge, start_http_server
from scipy.stats import norm

from readmit_ab.stats.guardrails import CAPACITY_TOLERANCE, capacity_parity_ok, latency_guardrail
from readmit_ab.stats.sequential import (
    always_valid_ci,
    always_valid_p,
    group_sequential_decision,
    look_days,
    obf_spending,
)
from readmit_ab.stats.tests import srm_test, two_proportion_ztest, z_from_counts
from readmit_ab.stats.triggered import triggered_effect

logger = logging.getLogger("readmit_ab.analyzer")

VARIANTS: tuple[str, str] = ("a", "b")
NAN = float("nan")

DECISION_RUNNING = 0
DECISION_SHIP_B = 1
DECISION_KEEP_A = 2
DECISION_KEEP_A_GUARDRAIL = 3
DECISION_INVALID = -1

#: Guardrails evaluated live, in the order they are named in a decision reason.
GUARDRAILS: tuple[str, ...] = ("latency", "capacity")

#: Columns produced per variant by :data:`AGGREGATE_SQL` (all default to 0 / NaN when absent).
COUNT_KEYS = (
    "exposed",
    "served",
    "flagged",
    "outcomes",
    "readmissions",
    "trig_n",
    "trig_disc_n",
    "trig_disc_readmissions",
)

#: One pass over the log.  The triggered columns only use rows that were actually served and shadow
#: scored: without both flags we cannot know whether the two models disagreed on that patient.
AGGREGATE_SQL = """
SELECT
    e.variant AS variant,
    COUNT(*) AS exposed,
    COALESCE(SUM(e.served), 0) AS served,
    COALESCE(SUM(CASE WHEN e.served = 1 THEN e.flagged ELSE 0 END), 0) AS flagged,
    COUNT(o.user_id) AS outcomes,
    COALESCE(SUM(o.readmitted), 0) AS readmissions,
    AVG(CASE WHEN e.served = 1 THEN e.latency_ms END) AS latency_mean_ms,
    COALESCE(SUM(CASE WHEN e.variant = 'b' THEN e.propensity ELSE 1.0 - e.propensity END), 0.0)
        AS expected_b,
    COALESCE(SUM(CASE WHEN o.user_id IS NOT NULL AND e.served = 1 AND e.flagged_shadow IS NOT NULL
             THEN 1 ELSE 0 END), 0) AS trig_n,
    COALESCE(SUM(CASE WHEN o.user_id IS NOT NULL AND e.served = 1 AND e.flagged_shadow IS NOT NULL
             AND e.flagged != e.flagged_shadow THEN 1 ELSE 0 END), 0) AS trig_disc_n,
    COALESCE(SUM(CASE WHEN o.user_id IS NOT NULL AND e.served = 1 AND e.flagged_shadow IS NOT NULL
             AND e.flagged != e.flagged_shadow THEN o.readmitted ELSE 0 END), 0) AS trig_disc_readmissions
FROM exposures AS e
LEFT JOIN outcomes AS o ON o.user_id = e.user_id
GROUP BY e.variant
"""

#: Call durations of the served users, grouped by value.  SQLite has no quantile function, so the p95
#: of the latency guardrail is computed in numpy; grouping keeps what crosses into Python small when
#: the traffic is batched (every patient of a batch shares the duration of the batch call).
LATENCY_SQL = """
SELECT variant, latency_ms, COUNT(*) AS n
FROM exposures
WHERE served = 1 AND latency_ms IS NOT NULL AND variant IN ('a', 'b')
GROUP BY variant, latency_ms
"""

#: Counts per exposure day and variant for the sequential looks: two rows per day.  An exposure
#: without an outcome yet counts in ``exposed`` only, which is how a look is known to be immature.
DAILY_SQL = """
SELECT
    e.sim_day AS day,
    e.variant AS variant,
    COUNT(*) AS exposed,
    COUNT(o.user_id) AS outcomes,
    COALESCE(SUM(o.readmitted), 0) AS readmissions
FROM exposures AS e
LEFT JOIN outcomes AS o ON o.user_id = e.user_id
WHERE e.variant IN ('a', 'b') AND e.sim_day IS NOT NULL
GROUP BY e.sim_day, e.variant
"""

#: Page cache of the read-only connection, in KiB (64 MB: about the size of a 360,000-patient log).
READ_CACHE_KIB = 65536

#: Keys of one row of ``aggregate["daily"]``, in the column order of :data:`DAILY_SQL`.
DAILY_KEYS = ("day", "variant", "exposed", "outcomes", "readmissions")


# --------------------------------------------------------------------------------------------------
# Aggregation (SQL only)
# --------------------------------------------------------------------------------------------------
def empty_aggregate() -> dict[str, Any]:
    """Aggregate of an experiment that has not received any traffic yet."""
    return {
        "variants": {v: {**dict.fromkeys(COUNT_KEYS, 0), "latency_mean_ms": None} for v in VARIANTS},
        "expected_share_b": None,
        "current_day": None,
        "latency": None,
        "daily": [],
    }


def latency_summary(durations: dict[str, tuple[Any, Any]]) -> dict[str, Any] | None:
    """Evaluate the latency guardrail from ``{variant: (durations, how many rows share each)}``.

    The grouped durations are expanded back to one value per logged row and handed to the function the
    offline analysis uses, so both apply the same batch detection, the same guarded quantity and the
    same threshold.  No bootstrap here: the dashboard needs the point estimate every few seconds, the
    interval belongs to the offline report.  ``None`` when no duration has been logged yet; ``ok`` is
    ``None`` while an arm has fewer than two durations (not evaluable).
    """
    rows = {}
    for variant in VARIANTS:
        values, counts = durations.get(variant, ((), ()))
        rows[variant] = np.repeat(np.asarray(values, dtype=float), np.asarray(counts, dtype=np.int64))
    if rows["a"].size + rows["b"].size == 0:
        return None
    check = latency_guardrail(rows["a"], rows["b"])
    return {
        "mode": check.mode,
        "rule": check.rule,
        "budget_ms": check.budget_ms,
        "n_calls": dict(check.n_calls),
        "p95_ms": dict(check.p95_ms),
        "guarded_ms": check.guarded_ms,
        "ok": check.passed if check.evaluable else None,
    }


def aggregate_latency(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """Run :data:`LATENCY_SQL` and evaluate the latency guardrail on its result."""
    grouped: dict[str, tuple[list[float], list[int]]] = {v: ([], []) for v in VARIANTS}
    for variant, latency_ms, n in conn.execute(LATENCY_SQL):
        values, counts = grouped[str(variant)]
        values.append(float(latency_ms))
        counts.append(int(n))
    return latency_summary(grouped)


def aggregate_daily(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Run :data:`DAILY_SQL`: one row per exposure day and variant, ordered by day then variant."""
    rows = [
        {
            key: str(value) if key == "variant" else int(value or 0)
            for key, value in zip(DAILY_KEYS, raw, strict=True)
        }
        for raw in conn.execute(DAILY_SQL)
    ]
    return sorted(rows, key=lambda row: (row["day"], row["variant"]))


def aggregate(conn: sqlite3.Connection) -> dict[str, Any]:
    """Aggregate the exposure log into the handful of counts the statistics need.

    ``expected_share_b`` is the mean probability with which the logged users were due to be sent to B
    (``propensity`` for B users, ``1 - propensity`` for A users).  Using the logged propensities instead
    of the configured share keeps the sample-ratio check meaningful under Thompson sampling, where the
    target share changes every day.
    """
    agg = empty_aggregate()
    cursor = conn.execute(AGGREGATE_SQL)
    columns = [c[0] for c in cursor.description]
    total = 0
    expected_b = 0.0
    for raw in cursor.fetchall():
        row = dict(zip(columns, raw, strict=True))
        variant = str(row["variant"])
        total += int(row["exposed"])
        expected_b += float(row["expected_b"] or 0.0)
        if variant not in agg["variants"]:
            logger.warning("ignoring %d exposures with unknown variant %r", row["exposed"], variant)
            continue
        stats = {key: int(row[key] or 0) for key in COUNT_KEYS}
        stats["latency_mean_ms"] = None if row["latency_mean_ms"] is None else float(row["latency_mean_ms"])
        agg["variants"][variant] = stats
    if total > 0:
        agg["expected_share_b"] = expected_b / total
    day = conn.execute("SELECT MAX(sim_day) FROM exposures").fetchone()[0]
    agg["current_day"] = None if day is None else int(day)
    agg["latency"] = aggregate_latency(conn)
    agg["daily"] = aggregate_daily(conn)
    return agg


def open_readonly(path: str | Path) -> sqlite3.Connection:
    """Open the exposure database read-only so the analyzer can never corrupt the router's log.

    The page cache of the connection is raised to :data:`READ_CACHE_KIB`.  Two of the three queries
    join every exposure to its outcome through the primary-key index; with SQLite's default 2 MB
    cache those lookups read the same pages from disk again and again.  The setting lives in this
    process only (nothing is written to the database file) and ends with the connection.
    """
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    conn.execute(f"PRAGMA cache_size = -{READ_CACHE_KIB}")
    return conn


def aggregate_db(path: str | Path) -> dict[str, Any] | None:
    """Aggregate the database at ``path``; ``None`` when it cannot be read right now.

    A missing file (router not started), missing tables (router still initialising) or a writer holding
    the lock are all normal transient states for a sidecar, so they are reported, not raised: the caller
    keeps publishing the previous snapshot and tries again on the next cycle.
    """
    if not Path(path).exists():
        logger.debug("exposure database %s does not exist yet", path)
        return None
    try:
        conn = open_readonly(path)
    except sqlite3.Error as exc:
        logger.warning("cannot open %s read-only: %s", path, exc)
        return None
    try:
        return aggregate(conn)
    except sqlite3.Error as exc:
        logger.warning("cannot aggregate %s: %s", path, exc)
        return None
    finally:
        conn.close()


# --------------------------------------------------------------------------------------------------
# Statistics (pure)
# --------------------------------------------------------------------------------------------------
def _finite(value: Any) -> float:
    """Coerce to float, mapping ``None`` and non-finite values to NaN (Prometheus' "no data")."""
    if value is None:
        return NAN
    number = float(value)
    return number if math.isfinite(number) else NAN


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else NAN


def _variant_counts(agg: dict[str, Any], variant: str) -> dict[str, Any]:
    raw = (agg.get("variants") or {}).get(variant) or {}
    counts: dict[str, Any] = {key: int(raw.get(key) or 0) for key in COUNT_KEYS}
    counts["latency_mean_ms"] = _finite(raw.get("latency_mean_ms"))
    return counts


def obf_boundary(information_fraction: float, alpha: float) -> float:
    """Two-sided z boundary whose tail areas equal the O'Brien-Fleming alpha spent at fraction ``t``.

    Each tail of the two-sided test spends ``obf_spending(t, alpha / 2)``, the convention of
    :func:`readmit_ab.stats.sequential.group_sequential_boundaries`, so the curve solves
    ``1 - Phi(z) = obf_spending(t, alpha / 2)``.  It therefore coincides with the exact boundary of a
    first look taken at ``t`` (4.88 at t = 0.2) and ends at 1.96; the exact boundaries of later
    pre-registered looks are slightly higher (2.03 at the last of five), which is why this curve is a
    visual guide and never a stopping rule: the decision uses the exact boundaries computed by
    :func:`sequential_looks`.  Very early the spent alpha underflows to zero; the upper
    bound ``z_{alpha/4} / sqrt(t)`` takes over there so the dashboard shows a finite, very high bar
    instead of a gap.
    """
    if not information_fraction > 0.0:
        return NAN
    t = min(information_fraction, 1.0)
    tail = float(obf_spending(t, alpha / 2.0))
    if tail > 0.0:
        z = float(norm.isf(tail))
        if math.isfinite(z):
            return z
    return float(norm.isf(alpha / 4.0)) / math.sqrt(t)


def sequential_looks(daily: Any, settings: Any) -> dict[str, Any]:
    """Pre-registered looks of the running experiment, from the per-day counts of :data:`DAILY_SQL`.

    ``daily`` is a list of rows ``{day, variant, exposed, outcomes, readmissions}``.  The rows are
    turned into cumulative counts per exposure day and handed to
    :func:`readmit_ab.stats.sequential.group_sequential_decision`, the function the offline analysis
    calls, whose result is returned unchanged (``design``, ``complete``, ``information_vs_plan``,
    ``looks``, ``stopped_at_look``, ``decision``).

    Two things are decided here because only a log that is still being written needs them:

    * a day is mature when every exposure of that day and of the days before it has its outcome, and
      the log contains a later day or the experiment is complete.  A look on a day that is not mature
      is not evaluated;
    * the experiment is complete when at least ``planned_days`` days have exposures and every exposure
      has its outcome;
    * the last planned look is the final analysis and is evaluated only when the experiment is
      complete, also when the log already holds more than ``planned_days`` days.

    The z of a look uses the outcomes of the exposures up to its day, as offline.  On a complete log
    every exposure day has outcomes, so the days, counts and therefore the looks are those of the
    offline analysis of the same log.
    """
    per_day: dict[int, dict[str, list[int]]] = {}
    for row in daily or ():
        variant = row.get("variant")
        if variant not in VARIANTS or row.get("day") is None:
            continue
        cell = per_day.setdefault(int(row["day"]), {v: [0, 0, 0] for v in VARIANTS})[variant]
        for i, key in enumerate(("exposed", "outcomes", "readmissions")):
            cell[i] += int(row.get(key) or 0)
    days = np.array(sorted(per_day), dtype=np.int64)
    n_days = int(days.size)

    def cumulative(variant: str, column: int) -> np.ndarray:
        return np.cumsum([per_day[int(day)][variant][column] for day in days], dtype=np.int64)

    exposed = cumulative("a", 0) + cumulative("b", 0)
    n_a, n_b = cumulative("a", 1), cumulative("b", 1)
    x_a, x_b = cumulative("a", 2), cumulative("b", 2)
    outcomes_in = (n_a + n_b) == exposed
    complete = n_days > 0 and n_days >= int(settings.planned_days) and bool(outcomes_in[-1])
    followed_by_a_later_day = np.arange(n_days) < n_days - 1
    mature = outcomes_in & (followed_by_a_later_day | complete)
    if not complete:
        # The last planned look is the final analysis.  Offline it is taken on the last observed day
        # with every outcome in, so a log that runs past ``planned_days`` must not have it evaluated
        # on day ``planned_days`` as if it were an interim look.
        mature[int(settings.planned_days) - 1 :] = False
    effect, _, z = z_from_counts(x_a, n_a, x_b, n_b)
    return group_sequential_decision(
        days,
        n_a + n_b,
        z,
        effect,
        planned_days=int(settings.planned_days),
        n_looks=int(settings.n_looks),
        planned_n_per_arm=int(settings.planned_n_per_arm),
        alpha=float(settings.alpha),
        complete=complete,
        mature=mature,
    )


def compute_snapshot(
    agg: dict[str, Any], settings: Any, *, prior_always_valid_p: float = 1.0
) -> dict[str, Any]:
    """Compute every live statistic of the experiment from aggregated counts.

    Pure function: no clock, no database, no Prometheus.  ``agg`` has the shape returned by
    :func:`aggregate`; missing pieces are treated as "no data yet" and yield NaN, never an exception,
    because the analyzer starts before the first patient arrives.  Effects are B - A in percentage
    points, so a NEGATIVE effect means the challenger reduces readmissions.

    ``prior_always_valid_p`` is the always-valid p-value published at the previous poll.  The mixture
    SPRT p-value is by definition a running minimum over looks; carrying it across polls keeps the
    published value valid as evidence under continuous monitoring.  It is evidence only: the decision
    comes from the pre-registered looks (:func:`sequential_looks`) and the guardrails.
    """
    alpha = float(settings.alpha)
    counts = {v: _variant_counts(agg, v) for v in VARIANTS}
    a, b = counts["a"], counts["b"]
    latency = agg.get("latency") or {}
    latency_p95 = latency.get("p95_ms") or {}

    variants: dict[str, dict[str, float]] = {}
    for v in VARIANTS:
        c = counts[v]
        variants[v] = {
            "exposed": c["exposed"],
            "served": c["served"],
            "outcomes": c["outcomes"],
            "readmissions": c["readmissions"],
            "readmission_rate": _ratio(c["readmissions"], c["outcomes"]),
            "flag_rate": _ratio(c["flagged"], c["served"]),
            "latency_mean_ms": c["latency_mean_ms"],
            "latency_p95_ms": _finite(latency_p95.get(v)),
        }

    # Service guardrails: True / False, or None while there is not enough data to evaluate one.
    latency_ok = latency.get("ok")
    flag_rates = (variants["a"]["flag_rate"], variants["b"]["flag_rate"])
    capacity_known = all(rate == rate for rate in flag_rates)
    guardrails: dict[str, bool | None] = {
        "latency": None if latency_ok is None else bool(latency_ok),
        "capacity": capacity_parity_ok(*flag_rates) if capacity_known else None,
    }

    snapshot: dict[str, Any] = {
        "guardrails": guardrails,
        "latency_mode": latency.get("mode"),
        "latency_guardrail_rule": latency.get("rule"),
        "latency_guardrail_value_ms": _finite(latency.get("guarded_ms")),
        "latency_guardrail_budget_ms": _finite(latency.get("budget_ms")),
        "capacity_diff": flag_rates[1] - flag_rates[0] if capacity_known else NAN,
        "capacity_tolerance": CAPACITY_TOLERANCE,
        "experiment_id": str(getattr(settings, "experiment_id", "")),
        "variants": variants,
        "effect_pp": NAN,
        "effect_ci_low_pp": NAN,
        "effect_ci_high_pp": NAN,
        "z": NAN,
        "p_value": NAN,
        "srm_chi2": NAN,
        "srm_p_value": NAN,
        "srm_flagged": False,
        "always_valid_p": min(1.0, float(prior_always_valid_p)),
        "always_valid_ci_low_pp": NAN,
        "always_valid_ci_high_pp": NAN,
        "triggered_share": NAN,
        "triggered_effect_pp": NAN,
        "triggered_ci_low_pp": NAN,
        "triggered_ci_high_pp": NAN,
        "planned_n_per_arm": int(settings.planned_n_per_arm),
        "current_day": _finite(agg.get("current_day")),
    }

    # Pre-registered group-sequential looks: the outcome half of the decision rule.
    sequential = sequential_looks(agg.get("daily"), settings)
    planned_days, n_looks = int(settings.planned_days), int(settings.n_looks)
    snapshot["sequential"] = sequential
    snapshot["planned_days"] = planned_days
    snapshot["n_looks"] = n_looks
    snapshot["seq_planned_look_days"] = [int(day) for day in look_days(planned_days, n_looks)]
    snapshot["seq_looks_done"] = len(sequential["looks"])
    snapshot["seq_stopped_at_look"] = _finite(sequential["stopped_at_look"])

    # Information: outcomes are the unit of information for a difference of proportions.
    planned_total = 2.0 * float(settings.planned_n_per_arm)
    total_outcomes = a["outcomes"] + b["outcomes"]
    information = min(1.0, total_outcomes / planned_total) if planned_total > 0 else NAN
    snapshot["information_fraction"] = information
    snapshot["obf_boundary_z"] = obf_boundary(information, alpha) if information == information else NAN

    # Sample-ratio mismatch on EXPOSURES (intention to treat), against the logged target share.
    if a["exposed"] + b["exposed"] > 0:
        share_b = agg.get("expected_share_b")
        if share_b is None or not 0.0 < float(share_b) < 1.0:
            share_b = float(settings.treatment_share)
        if 0.0 < float(share_b) < 1.0:
            srm = srm_test(a["exposed"], b["exposed"], share_b=float(share_b))
            snapshot["srm_chi2"] = _finite(srm.chi2)
            snapshot["srm_p_value"] = _finite(srm.p_value)
            snapshot["srm_flagged"] = bool(srm.flagged)

    # Primary analysis: unpooled two-proportion z-test on the outcomes received so far.
    variance = NAN
    diff = NAN
    if a["outcomes"] > 0 and b["outcomes"] > 0:
        test = two_proportion_ztest(
            a["readmissions"], a["outcomes"], b["readmissions"], b["outcomes"], alpha=alpha
        )
        diff = _finite(test.diff)
        se = _finite(test.se)
        snapshot["effect_pp"] = 100.0 * diff
        if se > 0.0:
            variance = se * se
            snapshot["effect_ci_low_pp"] = 100.0 * _finite(test.ci_low)
            snapshot["effect_ci_high_pp"] = 100.0 * _finite(test.ci_high)
            snapshot["z"] = _finite(test.z)
            snapshot["p_value"] = _finite(test.p_value)

    # Always-valid inference (mixture SPRT, mixing variance tau^2 with tau = the pre-registered MDE).
    tau2 = float(settings.mde_abs) ** 2
    if variance == variance and tau2 > 0.0:
        current = _finite(always_valid_p([diff], [variance], tau2)[-1])
        if current == current:
            snapshot["always_valid_p"] = min(snapshot["always_valid_p"], current)
        low, high = always_valid_ci(diff, variance, tau2, alpha=alpha)
        snapshot["always_valid_ci_low_pp"] = 100.0 * _finite(low)
        snapshot["always_valid_ci_high_pp"] = 100.0 * _finite(high)

    # Triggered analysis: only patients flagged by exactly one model can differ between the arms.
    if a["trig_n"] > 0 and b["trig_n"] > 0:
        snapshot["triggered_share"] = (a["trig_disc_n"] + b["trig_disc_n"]) / (a["trig_n"] + b["trig_n"])
        if a["trig_disc_n"] > 0 and b["trig_disc_n"] > 0:
            trig = triggered_effect(
                a["trig_n"],
                b["trig_n"],
                a["trig_disc_n"],
                a["trig_disc_readmissions"],
                b["trig_disc_n"],
                b["trig_disc_readmissions"],
                naive_var=variance if variance == variance else None,
                alpha=alpha,
            )
            snapshot["triggered_share"] = _finite(trig.share)
            snapshot["triggered_effect_pp"] = 100.0 * _finite(trig.itt_effect)
            snapshot["triggered_ci_low_pp"] = 100.0 * _finite(trig.ci_low)
            snapshot["triggered_ci_high_pp"] = 100.0 * _finite(trig.ci_high)

    snapshot["decision"], snapshot["decision_reason"] = decide(snapshot, alpha)
    return snapshot


def failed_guardrails(snapshot: dict[str, Any]) -> list[str]:
    """Describe every guardrail that does not hold, in plain words for the decision reason.

    A guardrail without a verdict (``None`` or absent) counts as failed: the pre-registered rule asks
    that every guardrail HOLDS, and one that could not be checked has not been shown to hold.
    """
    states = snapshot.get("guardrails") or {}
    failed: list[str] = []
    for name in GUARDRAILS:
        state = states.get(name)
        if state is True:
            continue
        if state is None:
            failed.append(f"{name} (not evaluable yet)")
        elif name == "latency":
            value = snapshot.get("latency_guardrail_value_ms", NAN)
            budget = snapshot.get("latency_guardrail_budget_ms", NAN)
            rule = snapshot.get("latency_guardrail_rule") or "p95"
            failed.append(f"latency ({rule}: {value:.0f} ms against {budget:.0f} ms)")
        else:
            gap = 100.0 * abs(snapshot.get("capacity_diff", NAN))
            tolerance = 100.0 * snapshot.get("capacity_tolerance", CAPACITY_TOLERANCE)
            failed.append(f"capacity (flag rates differ by {gap:.1f} points, tolerance {tolerance:.1f})")
    return failed


def decide(snapshot: dict[str, Any], alpha: float) -> tuple[int, str]:
    """Apply the live decision rule described in the module docstring to a snapshot.

    The outcome rule runs first; the guardrails are consulted only when it says "ship B", so they can
    hold back a promotion but can never change any other decision.
    """
    decision, reason = _outcome_decision(snapshot, alpha)
    if decision != DECISION_SHIP_B:
        return decision, reason
    failed = failed_guardrails(snapshot)
    if not failed:
        return decision, reason
    return (
        DECISION_KEEP_A_GUARDRAIL,
        f"keep A: the outcome favours B ({reason}) but a guardrail failed: {'; '.join(failed)}",
    )


def _outcome_decision(snapshot: dict[str, Any], alpha: float) -> tuple[int, str]:
    """Rules 1 to 4 of the module docstring: validity, then the pre-registered looks alone.

    ``alpha`` is not read here: it is already inside the boundaries of ``snapshot["sequential"]``.
    The always-valid and fixed-horizon p-values of the snapshot are deliberately ignored.
    """
    if snapshot["srm_flagged"]:
        return DECISION_INVALID, "sample ratio mismatch: assignment is broken, results are not interpretable"
    sequential = snapshot.get("sequential") or {}
    looks = sequential.get("looks") or []
    stopped_at = sequential.get("stopped_at_look")
    if stopped_at is not None:
        # First crossing wins: looks after it are reported but cannot undo the stop.
        look = next(item for item in looks if item["look"] == stopped_at)
        where = (
            f"look {look['look']} (day {look['day_index']}): z = {look['z']:+.2f}, "
            f"O'Brien-Fleming boundary {look['boundary_z']:.2f}"
        )
        if look["z"] < 0:
            return DECISION_SHIP_B, f"boundary crossed at {where}; B reduces readmissions"
        return DECISION_KEEP_A, f"boundary crossed at {where}; B increases readmissions"
    planned_days = snapshot.get("planned_days")
    if sequential.get("complete"):
        return DECISION_KEEP_A, f"day {planned_days} reached without crossing a boundary ({len(looks)} looks)"
    effect = snapshot["effect_pp"]
    if effect != effect:
        return DECISION_RUNNING, "waiting for outcomes in both arms"
    planned = snapshot.get("seq_planned_look_days") or []
    last_done = max((int(item["day_index"]) for item in looks), default=0)
    pending = [(number, day) for number, day in enumerate(planned, start=1) if day > last_done]
    done = f"{len(looks)} of {len(planned)} looks evaluated, no boundary crossed"
    if not pending:
        return DECISION_RUNNING, f"{done}; waiting for the last outcomes before the final analysis"
    number, day = pending[0]
    if day == planned[-1]:
        return (
            DECISION_RUNNING,
            f"{done}; next is look {number}, the final analysis, evaluated once day {day} is over "
            f"and every outcome of the experiment has arrived",
        )
    return (
        DECISION_RUNNING,
        f"{done}; next is look {number}, evaluated once day {day} is over and every outcome "
        f"of days 1 to {day} has arrived",
    )


# --------------------------------------------------------------------------------------------------
# Prometheus export
# --------------------------------------------------------------------------------------------------
#: gauge name -> (snapshot key, help text) for the experiment-level statistics.
SCALAR_GAUGES: dict[str, tuple[str, str]] = {
    "ab_effect_pp": ("effect_pp", "Readmission rate of B minus A, in percentage points"),
    "ab_effect_ci_low_pp": ("effect_ci_low_pp", "Lower bound of the fixed-horizon CI of the effect (pp)"),
    "ab_effect_ci_high_pp": ("effect_ci_high_pp", "Upper bound of the fixed-horizon CI of the effect (pp)"),
    "ab_z": ("z", "Two-proportion z statistic (unpooled)"),
    "ab_p_value": ("p_value", "Fixed-horizon two-sided p-value (valid only at the planned sample)"),
    "ab_srm_chi2": ("srm_chi2", "Sample ratio mismatch chi-square statistic"),
    "ab_srm_p_value": ("srm_p_value", "Sample ratio mismatch p-value"),
    "ab_information_fraction": ("information_fraction", "Outcomes received / planned outcomes, capped at 1"),
    "ab_obf_boundary_z": (
        "obf_boundary_z",
        "O'Brien-Fleming spending curve at the current information fraction (visual guide; the "
        "decision uses ab_seq_look_boundary_z)",
    ),
    "ab_always_valid_p": (
        "always_valid_p",
        "Always-valid (mixture SPRT) p-value, running minimum (evidence between looks, not a stopping rule)",
    ),
    "ab_always_valid_ci_low_pp": ("always_valid_ci_low_pp", "Lower bound of the always-valid CI (pp)"),
    "ab_always_valid_ci_high_pp": ("always_valid_ci_high_pp", "Upper bound of the always-valid CI (pp)"),
    "ab_triggered_share": ("triggered_share", "Share of patients flagged by exactly one model"),
    "ab_triggered_effect_pp": ("triggered_effect_pp", "Triggered (discordant-only) effect estimate (pp)"),
    "ab_triggered_ci_low_pp": ("triggered_ci_low_pp", "Lower bound of the triggered CI (pp)"),
    "ab_triggered_ci_high_pp": ("triggered_ci_high_pp", "Upper bound of the triggered CI (pp)"),
    "ab_planned_n_per_arm": ("planned_n_per_arm", "Pre-registered sample size per arm"),
    "ab_current_day": ("current_day", "Latest simulated day seen in the exposure log"),
    "ab_decision": (
        "decision",
        "Pre-registered rule: 0 running, 1 ship B (boundary crossed at a look, guardrails hold), "
        "2 keep A (boundary crossed against B, or last day reached without crossing), "
        "3 keep A because a guardrail failed, -1 invalid (SRM)",
    ),
    "ab_seq_looks_done": ("seq_looks_done", "Pre-registered looks evaluated so far (mature looks)"),
    "ab_seq_stopped_at_look": (
        "seq_stopped_at_look",
        "First pre-registered look whose boundary was crossed; NaN if none",
    ),
    "ab_latency_guardrail_value_ms": (
        "latency_guardrail_value_ms",
        "Quantity bounded by the latency guardrail (ms): p95 of B for single requests, "
        "p95 of B minus p95 of A over distinct calls for batch traffic",
    ),
}

#: Help text of ``ab_guardrail_ok{guardrail=...}``; its values come from ``snapshot["guardrails"]``.
GUARDRAIL_GAUGE = "ab_guardrail_ok"
GUARDRAIL_GAUGE_DOC = "1 if the guardrail holds, 0 if it fails, NaN while it cannot be evaluated"

#: gauge name -> (key of a look in ``snapshot["sequential"]["looks"]``, help text); label ``look``.
LOOK_GAUGES: dict[str, tuple[str, str]] = {
    "ab_seq_look_z": ("z", "z statistic at a pre-registered look; NaN until the look is evaluated"),
    "ab_seq_look_boundary_z": (
        "boundary_z",
        "O'Brien-Fleming |z| boundary of a pre-registered look; NaN until the look is evaluated",
    ),
}

#: gauge name -> (per-variant snapshot key, help text).
VARIANT_GAUGES: dict[str, tuple[str, str]] = {
    "ab_exposed": ("exposed", "Users exposed (intention to treat)"),
    "ab_outcomes": ("outcomes", "Outcomes received"),
    "ab_readmissions": ("readmissions", "30-day readmissions observed"),
    "ab_readmission_rate": ("readmission_rate", "Observed 30-day readmission rate"),
    "ab_flag_rate": ("flag_rate", "Share of served users flagged for a call (capacity check)"),
    "ab_latency_mean_ms": (
        "latency_mean_ms",
        "Mean duration of the assigned variant's call (ms); for batch traffic, of the whole batch call",
    ),
    "ab_latency_p95_ms": (
        "latency_p95_ms",
        "p95 duration of the assigned variant's call (ms) as used by the latency guardrail; "
        "for batch traffic, over distinct whole-batch calls",
    ),
}


@dataclass
class AnalyzerMetrics:
    """The analyzer's gauges, bound to one registry so tests never touch the global default one."""

    registry: CollectorRegistry
    scalars: dict[str, Gauge]
    by_variant: dict[str, Gauge]
    guardrails: Gauge
    by_look: dict[str, Gauge]

    @classmethod
    def create(cls, registry: CollectorRegistry | None = None) -> AnalyzerMetrics:
        reg = registry if registry is not None else CollectorRegistry()
        scalars = {name: Gauge(name, doc, registry=reg) for name, (_, doc) in SCALAR_GAUGES.items()}
        by_variant = {
            name: Gauge(name, doc, ["variant"], registry=reg) for name, (_, doc) in VARIANT_GAUGES.items()
        }
        guardrails = Gauge(GUARDRAIL_GAUGE, GUARDRAIL_GAUGE_DOC, ["guardrail"], registry=reg)
        by_look = {name: Gauge(name, doc, ["look"], registry=reg) for name, (_, doc) in LOOK_GAUGES.items()}
        return cls(
            registry=reg, scalars=scalars, by_variant=by_variant, guardrails=guardrails, by_look=by_look
        )

    def update(self, snapshot: dict[str, Any]) -> None:
        """Publish a snapshot.  Unknown quantities are exported as NaN so panels show "no data"."""
        for name, (key, _) in SCALAR_GAUGES.items():
            self.scalars[name].set(_finite(snapshot.get(key)))
        for name, (key, _) in VARIANT_GAUGES.items():
            for variant in VARIANTS:
                value = _finite(snapshot["variants"][variant].get(key))
                self.by_variant[name].labels(variant=variant).set(value)
        states = snapshot.get("guardrails") or {}
        for name in GUARDRAILS:
            self.guardrails.labels(guardrail=name).set(_finite(states.get(name)))
        # Every planned look is written on every update, so a look that is no longer evaluated
        # (new experiment, log reset) goes back to NaN instead of keeping its previous value.
        looks = {int(look["look"]): look for look in (snapshot.get("sequential") or {}).get("looks") or []}
        for number in range(1, int(snapshot.get("n_looks") or 0) + 1):
            for name, (key, _) in LOOK_GAUGES.items():
                self.by_look[name].labels(look=str(number)).set(_finite(looks.get(number, {}).get(key)))


# --------------------------------------------------------------------------------------------------
# Service loop
# --------------------------------------------------------------------------------------------------
def _json_safe(value: Any) -> Any:
    """Replace NaN / infinities by ``None``: strict JSON has no representation for them."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_snapshot(path: str | Path, snapshot: dict[str, Any]) -> None:
    """Write the snapshot atomically (temp file + rename) so readers never see a partial file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(_json_safe(snapshot), indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, target)


class Analyzer:
    """Holds the state that must survive between polls: the running minimum of the always-valid p."""

    def __init__(self, settings: Any, metrics: AnalyzerMetrics | None = None) -> None:
        self.settings = settings
        self.metrics = metrics if metrics is not None else AnalyzerMetrics.create()
        self.snapshot_path = Path(settings.state_dir) / "analysis_snapshot.json"
        self._always_valid_p = 1.0
        self._last_total_outcomes = 0
        self.last_snapshot: dict[str, Any] | None = None

    def poll(self) -> dict[str, Any] | None:
        """Run one cycle: aggregate, compute, publish, persist.  Returns the snapshot, if any.

        When the database is unreadable the previous gauges stay in place - except before the very first
        successful read, where an all-empty snapshot is published so that the gauges exist for Grafana.
        """
        agg = aggregate_db(self.settings.exposure_db)
        if agg is None:
            if self.last_snapshot is not None:
                return None
            agg = empty_aggregate()
        total_outcomes = sum(int(agg["variants"][v].get("outcomes") or 0) for v in VARIANTS)
        if total_outcomes < self._last_total_outcomes:
            # Outcomes are append-only: fewer than before means a new experiment replaced the log,
            # and evidence accumulated against the old one must not leak into the new one.
            logger.info("exposure log was reset; restarting the always-valid p-value")
            self._always_valid_p = 1.0
        self._last_total_outcomes = total_outcomes

        snapshot = compute_snapshot(agg, self.settings, prior_always_valid_p=self._always_valid_p)
        self._always_valid_p = snapshot["always_valid_p"]
        snapshot["timestamp"] = time.time()
        self.metrics.update(snapshot)
        try:
            write_snapshot(self.snapshot_path, snapshot)
        except OSError as exc:
            logger.warning("cannot write %s: %s", self.snapshot_path, exc)
        self.last_snapshot = snapshot
        return snapshot

    def run_forever(self, stop: threading.Event) -> None:
        """Poll until ``stop`` is set; a failing cycle is logged and never kills the exporter."""
        interval = float(self.settings.analyzer_interval_s)
        while not stop.is_set():
            try:
                self.poll()
            except Exception:
                logger.exception("analysis cycle failed; keeping the previous gauges")
            stop.wait(interval)


def main() -> int:
    """Service entry point: expose the gauges and poll until SIGTERM / SIGINT."""
    from readmit_ab.config import get_settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    analyzer = Analyzer(settings)
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    start_http_server(int(settings.analyzer_port), registry=analyzer.metrics.registry)
    logger.info(
        "analyzer started: db=%s port=%s interval=%ss planned_n_per_arm=%s",
        settings.exposure_db,
        settings.analyzer_port,
        settings.analyzer_interval_s,
        settings.planned_n_per_arm,
    )
    analyzer.run_forever(stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
