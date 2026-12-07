"""Service guardrails of the experiment: the point-estimate rules, written once.

The pre-registered decision ships the challenger only if every guardrail holds.  Two processes apply
that rule: the offline analysis (with bootstrap intervals around it) and the live analyzer (every few
seconds, for the dashboard).  If each had its own copy of the rule they could disagree, and a dashboard
that says "ship" while the report says "keep" is worse than no dashboard.  Both therefore call the
functions below, and both read the thresholds from here.

The thresholds are the ones of the Prometheus alert rules ``ABLatencyGuardrail`` and
``ABCapacityMismatch`` (``monitoring/prometheus/rules.yml``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Latency budget in milliseconds for the guarded p95 quantity (see :func:`latency_guardrail`).
LATENCY_GUARDRAIL_P95_MS = 100.0
#: Largest tolerated absolute gap between the flag rates of the two variants (1.5 points).
CAPACITY_TOLERANCE = 0.015
#: Batch detection: an arm with at least this many rows ...
BATCH_MIN_ROWS = 20
#: ... of which fewer than this share are distinct durations was served through batch calls.
BATCH_MAX_DISTINCT_SHARE = 0.5

ARMS: tuple[str, str] = ("a", "b")


@dataclass(frozen=True)
class LatencyGuardrail:
    """Outcome of the latency guardrail on one exposure log.

    ``values`` holds, per arm, the durations the statistics are computed on (one per logged row for
    single-request traffic, one per distinct call for batch traffic), so that a caller can add its own
    statistics (other quantiles, a bootstrap interval) on exactly the same sample.
    """

    mode: str
    rule: str
    budget_ms: float
    n_rows: dict[str, int]
    n_calls: dict[str, int]
    p95_ms: dict[str, float]
    p95_diff_ms: float
    guarded_ms: float
    passed: bool
    values: dict[str, np.ndarray]

    @property
    def evaluable(self) -> bool:
        """False while an arm has fewer than two durations: there is no p95 to compare yet."""
        return math.isfinite(self.guarded_ms)


def _durations(rows: Any) -> np.ndarray:
    lat = np.asarray(rows, dtype=float).ravel()
    return lat[np.isfinite(lat)]


def latency_guardrail(
    rows_a: Any, rows_b: Any, budget_ms: float = LATENCY_GUARDRAIL_P95_MS
) -> LatencyGuardrail:
    """Apply the latency guardrail to the logged call durations of the two arms.

    ``rows_a`` and ``rows_b`` are the ``latency_ms`` values of the served rows of each arm, one per
    patient.  The router logs for every patient the duration of the variant call that served them.
    When the traffic arrives through ``/predict/batch`` all the patients of a batch share one duration,
    the cost of scoring the whole batch: the rows are then not independent observations and the
    duration is not comparable with a per-request budget.  Batch traffic is recognised from the
    repeated values; the p95 is then taken over distinct calls and the guardrail bounds what the
    challenger adds to a call (p95 of B minus p95 of A) instead of the absolute p95 of B.

    With fewer than two durations in an arm the guardrail cannot be evaluated: ``passed`` is False (a
    guardrail that was not checked does not hold) and ``guarded_ms`` is NaN.
    """
    rows = {"a": _durations(rows_a), "b": _durations(rows_b)}
    calls = {arm: np.unique(lat) for arm, lat in rows.items()}
    batch = any(
        lat.size >= BATCH_MIN_ROWS and calls[arm].size < BATCH_MAX_DISTINCT_SHARE * lat.size
        for arm, lat in rows.items()
    )
    values = calls if batch else rows
    p95 = {arm: float(np.percentile(lat, 95)) if lat.size else math.nan for arm, lat in values.items()}
    p95_diff = math.nan
    guarded = math.nan
    if values["a"].size >= 2 and values["b"].size >= 2:
        p95_diff = p95["b"] - p95["a"]
        guarded = p95_diff if batch else p95["b"]
    return LatencyGuardrail(
        mode="batch" if batch else "single",
        rule="p95(B) - p95(A) <= budget (batch calls)" if batch else "p95(B) <= budget",
        budget_ms=float(budget_ms),
        n_rows={arm: int(rows[arm].size) for arm in ARMS},
        n_calls={arm: int(calls[arm].size) for arm in ARMS},
        p95_ms=p95,
        p95_diff_ms=p95_diff,
        guarded_ms=guarded,
        passed=bool(guarded <= budget_ms),
        values=values,
    )


def capacity_parity_ok(flag_rate_a: float, flag_rate_b: float, tolerance: float = CAPACITY_TOLERANCE) -> bool:
    """Capacity parity: the two variants flag the same share of patients, within ``tolerance``.

    The care team can call a fixed share of patients.  A challenger that flags more would win by
    spending more calls, not by ranking patients better, so the comparison is only fair at equal flag
    rates.  Unknown rates (NaN) do not pass.
    """
    return bool(abs(float(flag_rate_b) - float(flag_rate_a)) <= tolerance)
