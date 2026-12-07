"""Live analyzer: turns the exposure log into experiment statistics exported as Prometheus gauges.

Why a separate service
----------------------
The router must stay fast and dumb: it assigns, forwards and logs.  Statistics belong to a process
that can fail or restart without touching traffic.  Every ``analyzer_interval_s`` this service opens
the exposure database READ-ONLY, lets SQLite aggregate (it never loads rows into Python, so memory stays
constant; the aggregation itself is one linear scan of the log), runs the pre-registered statistics from
:mod:`readmit_ab.stats`, and publishes them for Grafana and the alert rules.

How the live decision is taken
------------------------------
A dashboard that refreshes every few seconds is the most extreme form of peeking, so the fixed-horizon
p-value must not be allowed to stop the experiment early.  The live rule is therefore:

1. sample-ratio mismatch -> ``-1`` (the randomisation is broken, no effect estimate is trustworthy);
2. before the planned sample is reached, stop only if the *always-valid* p-value (mixture SPRT) is
   below alpha - that guarantee holds under continuous monitoring;
3. at the planned sample, the pre-registered two-proportion z-test decides.

Rules 2 and 3 together are bounded by 2 * alpha in the worst case (union bound); the exact
group-sequential boundaries at the four pre-registered looks live in the offline analysis.  The
O'Brien-Fleming curve exported here is a visual guide evaluated at the current information fraction.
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

from prometheus_client import CollectorRegistry, Gauge, start_http_server
from scipy.stats import norm

from readmit_ab.stats.sequential import always_valid_ci, always_valid_p, obf_spending
from readmit_ab.stats.tests import srm_test, two_proportion_ztest
from readmit_ab.stats.triggered import triggered_effect

logger = logging.getLogger("readmit_ab.analyzer")

VARIANTS: tuple[str, str] = ("a", "b")
NAN = float("nan")

DECISION_RUNNING = 0
DECISION_SHIP_B = 1
DECISION_KEEP_A = 2
DECISION_INVALID = -1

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


# --------------------------------------------------------------------------------------------------
# Aggregation (SQL only)
# --------------------------------------------------------------------------------------------------
def empty_aggregate() -> dict[str, Any]:
    """Aggregate of an experiment that has not received any traffic yet."""
    return {
        "variants": {v: {**dict.fromkeys(COUNT_KEYS, 0), "latency_mean_ms": None} for v in VARIANTS},
        "expected_share_b": None,
        "current_day": None,
    }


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
    return agg


def open_readonly(path: str | Path) -> sqlite3.Connection:
    """Open the exposure database read-only so the analyzer can never corrupt the router's log."""
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=2.0)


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
    visual guide and never a stopping rule.  Very early the spent alpha underflows to zero; the upper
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


def compute_snapshot(
    agg: dict[str, Any], settings: Any, *, prior_always_valid_p: float = 1.0
) -> dict[str, Any]:
    """Compute every live statistic of the experiment from aggregated counts.

    Pure function: no clock, no database, no Prometheus.  ``agg`` has the shape returned by
    :func:`aggregate`; missing pieces are treated as "no data yet" and yield NaN, never an exception,
    because the analyzer starts before the first patient arrives.  Effects are B - A in percentage
    points, so a NEGATIVE effect means the challenger reduces readmissions.

    ``prior_always_valid_p`` is the always-valid p-value published at the previous poll.  The mixture
    SPRT p-value is by definition a running minimum over looks; carrying it across polls is what makes
    "stop the first time it drops below alpha" a valid rule.
    """
    alpha = float(settings.alpha)
    counts = {v: _variant_counts(agg, v) for v in VARIANTS}
    a, b = counts["a"], counts["b"]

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
        }

    snapshot: dict[str, Any] = {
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


def decide(snapshot: dict[str, Any], alpha: float) -> tuple[int, str]:
    """Apply the live decision rule described in the module docstring to a snapshot."""
    if snapshot["srm_flagged"]:
        return DECISION_INVALID, "sample ratio mismatch: assignment is broken, results are not interpretable"
    effect = snapshot["effect_pp"]
    if effect != effect:
        return DECISION_RUNNING, "waiting for outcomes in both arms"
    direction = DECISION_SHIP_B if effect < 0 else DECISION_KEEP_A
    if snapshot["information_fraction"] >= 1.0:
        p_value = snapshot["p_value"]
        if p_value == p_value and p_value < alpha:
            if direction == DECISION_SHIP_B:
                return DECISION_SHIP_B, "planned sample reached: B significantly reduces readmissions"
            return DECISION_KEEP_A, "planned sample reached: B significantly increases readmissions"
        if snapshot["always_valid_p"] < alpha:
            # The always-valid test already rejected before the planned sample. A rejection is
            # final (that is what makes the rule valid), so it must not be undone by a later look.
            if direction == DECISION_SHIP_B:
                return DECISION_SHIP_B, "early stop confirmed at the planned sample: B reduces readmissions"
            return DECISION_KEEP_A, "early stop confirmed at the planned sample: B increases readmissions"
        return DECISION_KEEP_A, "planned sample reached: no effect detected"
    if snapshot["always_valid_p"] < alpha:
        if direction == DECISION_SHIP_B:
            return DECISION_SHIP_B, "early stop: always-valid p below alpha, B reduces readmissions"
        return DECISION_KEEP_A, "early stop: always-valid p below alpha, B increases readmissions"
    return DECISION_RUNNING, "collecting data"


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
    "ab_obf_boundary_z": ("obf_boundary_z", "O'Brien-Fleming spending boundary at the current information"),
    "ab_always_valid_p": ("always_valid_p", "Always-valid (mixture SPRT) p-value, running minimum"),
    "ab_always_valid_ci_low_pp": ("always_valid_ci_low_pp", "Lower bound of the always-valid CI (pp)"),
    "ab_always_valid_ci_high_pp": ("always_valid_ci_high_pp", "Upper bound of the always-valid CI (pp)"),
    "ab_triggered_share": ("triggered_share", "Share of patients flagged by exactly one model"),
    "ab_triggered_effect_pp": ("triggered_effect_pp", "Triggered (discordant-only) effect estimate (pp)"),
    "ab_triggered_ci_low_pp": ("triggered_ci_low_pp", "Lower bound of the triggered CI (pp)"),
    "ab_triggered_ci_high_pp": ("triggered_ci_high_pp", "Upper bound of the triggered CI (pp)"),
    "ab_planned_n_per_arm": ("planned_n_per_arm", "Pre-registered sample size per arm"),
    "ab_current_day": ("current_day", "Latest simulated day seen in the exposure log"),
    "ab_decision": ("decision", "0 running, 1 ship B, 2 keep A / no effect detected, -1 invalid (SRM)"),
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
}


@dataclass
class AnalyzerMetrics:
    """The analyzer's gauges, bound to one registry so tests never touch the global default one."""

    registry: CollectorRegistry
    scalars: dict[str, Gauge]
    by_variant: dict[str, Gauge]

    @classmethod
    def create(cls, registry: CollectorRegistry | None = None) -> AnalyzerMetrics:
        reg = registry if registry is not None else CollectorRegistry()
        scalars = {name: Gauge(name, doc, registry=reg) for name, (_, doc) in SCALAR_GAUGES.items()}
        by_variant = {
            name: Gauge(name, doc, ["variant"], registry=reg) for name, (_, doc) in VARIANT_GAUGES.items()
        }
        return cls(registry=reg, scalars=scalars, by_variant=by_variant)

    def update(self, snapshot: dict[str, Any]) -> None:
        """Publish a snapshot.  Unknown quantities are exported as NaN so panels show "no data"."""
        for name, (key, _) in SCALAR_GAUGES.items():
            self.scalars[name].set(_finite(snapshot.get(key)))
        for name, (key, _) in VARIANT_GAUGES.items():
            for variant in VARIANTS:
                value = _finite(snapshot["variants"][variant].get(key))
                self.by_variant[name].labels(variant=variant).set(value)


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
