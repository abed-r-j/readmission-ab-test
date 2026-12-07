"""Fixed-horizon hypothesis tests used by the pre-registered analysis and the live analyzer.

This module is the statistical test library of the package (it is named after what it
contains; the unit tests of the project live in the top-level ``tests/`` directory).

All functions work on sufficient statistics (counts, means, variances) rather than on raw
rows, because the analyzer aggregates the exposure log in SQL and never materialises it.
``two_proportion_ztest`` also broadcasts over numpy arrays so that Monte-Carlo studies can
test thousands of simulated experiments in a single call; with scalar inputs every field of
the result is a plain Python number.

References
----------
Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*, ch. 17 and 21 (SRM).
Fabijan et al. (2019), "Diagnosing Sample Ratio Mismatch in Online Controlled Experiments", KDD.
Welch (1947), "The generalization of Student's problem when several different population
variances are involved", Biometrika 34.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm
from scipy.stats import t as t_dist

__all__ = [
    "SRMResult",
    "ZTestResult",
    "normal_approx_ok",
    "srm_test",
    "two_proportion_ztest",
    "welch_ttest",
    "z_from_counts",
]


def _unwrap(value: Any) -> Any:
    """Return a Python scalar for 0-d results and leave genuine arrays untouched."""
    arr = np.asarray(value)
    return arr.item() if arr.ndim == 0 else arr


@dataclass(frozen=True)
class ZTestResult:
    """Outcome of a two-proportion z-test; ``diff`` is always ``rate_b - rate_a``.

    ``se`` is the standard error used for the test statistic (unpooled unless ``pooled=True``
    was requested); the confidence interval is always built from the unpooled standard error.
    """

    n_a: Any
    n_b: Any
    x_a: Any
    x_b: Any
    rate_a: Any
    rate_b: Any
    diff: Any
    se: Any
    z: Any
    p_value: Any
    ci_low: Any
    ci_high: Any
    alpha: float


def two_proportion_ztest(
    x_a: Any, n_a: Any, x_b: Any, n_b: Any, alpha: float = 0.05, pooled: bool = False
) -> ZTestResult:
    """Two-sided z-test for the difference of two independent proportions (B minus A).

    The default is the unpooled (Wald) statistic, so the test and the confidence interval are
    dual: the interval excludes zero exactly when ``p_value < alpha``. That duality is what the
    pre-registered decision rule relies on. ``pooled=True`` switches the test statistic to the
    pooled variance (the score test, slightly better calibrated under the null for very rare
    events) while the interval stays unpooled, because an interval must be valid away from the
    null.

    Degenerate inputs are reported honestly: an empty arm gives NaN; two arms with identical
    degenerate rates (for example zero events in both) give ``z = 0`` and ``p_value = 1``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    xa, na, xb, nb = (np.asarray(v, dtype=float) for v in (x_a, n_a, x_b, n_b))
    with np.errstate(divide="ignore", invalid="ignore"):
        rate_a = xa / na
        rate_b = xb / nb
        diff = rate_b - rate_a
        se_unpooled = np.sqrt(rate_a * (1.0 - rate_a) / na + rate_b * (1.0 - rate_b) / nb)
        if pooled:
            p_pool = (xa + xb) / (na + nb)
            se_test = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / na + 1.0 / nb))
        else:
            se_test = se_unpooled
        z = np.where((se_test == 0.0) & (diff == 0.0), 0.0, diff / se_test)
    p_value = 2.0 * norm.sf(np.abs(z))
    half_width = norm.isf(alpha / 2.0) * se_unpooled
    return ZTestResult(
        n_a=_unwrap(n_a),
        n_b=_unwrap(n_b),
        x_a=_unwrap(x_a),
        x_b=_unwrap(x_b),
        rate_a=_unwrap(rate_a),
        rate_b=_unwrap(rate_b),
        diff=_unwrap(diff),
        se=_unwrap(se_test),
        z=_unwrap(z),
        p_value=_unwrap(p_value),
        ci_low=_unwrap(diff - half_width),
        ci_high=_unwrap(diff + half_width),
        alpha=alpha,
    )


@dataclass(frozen=True)
class SRMResult:
    """Sample-ratio-mismatch check; ``flagged`` means the experiment must not be interpreted."""

    n_a: int
    n_b: int
    expected_a: float
    expected_b: float
    chi2: float
    p_value: float
    flagged: bool


def srm_test(n_a: int, n_b: int, share_b: float = 0.5, threshold: float = 0.001) -> SRMResult:
    """Chi-square goodness-of-fit test of the observed split against the designed split.

    A sample ratio mismatch means the randomisation or the logging is broken (lost exposures,
    a variant failing more often, bots), in which case every downstream estimate is biased in
    an unknown direction. The threshold is deliberately strict (0.001, the industry convention)
    because the check is run at every look and a false alarm invalidates a healthy experiment.
    """
    if not 0.0 < share_b < 1.0:
        raise ValueError(f"share_b must be in (0, 1), got {share_b!r}")
    if n_a < 0 or n_b < 0:
        raise ValueError("counts must be non-negative")
    total = n_a + n_b
    expected_a = total * (1.0 - share_b)
    expected_b = total * share_b
    if total == 0:
        return SRMResult(int(n_a), int(n_b), 0.0, 0.0, 0.0, 1.0, False)
    stat = (n_a - expected_a) ** 2 / expected_a + (n_b - expected_b) ** 2 / expected_b
    p_value = float(chi2_dist.sf(stat, df=1))
    flagged = bool(p_value < threshold)
    return SRMResult(int(n_a), int(n_b), expected_a, expected_b, float(stat), p_value, flagged)


def welch_ttest(
    mean_a: float, var_a: float, n_a: float, mean_b: float, var_b: float, n_b: float, alpha: float = 0.05
) -> dict[str, float]:
    """Welch's unequal-variance t-test from summary statistics (B minus A, two-sided).

    Used for continuous guardrails such as latency, where the two variants have no reason to
    share a variance (a heavier model has a longer and more dispersed latency). ``var_a`` and
    ``var_b`` are sample variances (``ddof=1``); the degrees of freedom follow the
    Welch-Satterthwaite approximation.
    """
    if n_a < 2 or n_b < 2:
        raise ValueError("Welch's test needs at least two observations per arm")
    if var_a < 0 or var_b < 0:
        raise ValueError("variances must be non-negative")
    diff = mean_b - mean_a
    term_a = var_a / n_a
    term_b = var_b / n_b
    se = math.sqrt(term_a + term_b)
    if se == 0.0:
        t_stat = 0.0 if diff == 0.0 else math.copysign(math.inf, diff)
        df = float(n_a + n_b - 2)
    else:
        t_stat = diff / se
        df = (term_a + term_b) ** 2 / (term_a**2 / (n_a - 1) + term_b**2 / (n_b - 1))
    p_value = float(2.0 * t_dist.sf(abs(t_stat), df))
    half_width = float(t_dist.isf(alpha / 2.0, df)) * se
    return {
        "diff": float(diff),
        "se": float(se),
        "t": float(t_stat),
        "df": float(df),
        "p_value": p_value,
        "ci_low": float(diff - half_width),
        "ci_high": float(diff + half_width),
    }


def normal_approx_ok(x: float, n: float) -> bool:
    """Course rule of thumb: the z-test is trustworthy with at least 10 successes and 10 failures.

    With a readmission rate near 9% this is reached after roughly 110 outcomes per arm. It is a
    helper for callers that want to hold back a z statistic on very small counts; the live
    analyzer does not gate on it (its decision rule never acts on the first outcomes anyway).
    """
    return bool(x >= 10 and (n - x) >= 10)


def z_from_counts(x_a: Any, n_a: Any, x_b: Any, n_b: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised unpooled two-proportion statistic: returns ``(diff, se, z)`` with diff = B - A.

    Same formula as :func:`two_proportion_ztest` (course convention: unpooled variance for A/B
    tests), applied to whole arrays at once: Monte-Carlo replications in the offline studies, the
    cumulative counts of each day in the sequential analysis (offline and live). Cells with no data
    or zero variance get z = 0: no evidence, hence no rejection.
    """
    x_a, n_a, x_b, n_b = (np.asarray(v, dtype=float) for v in (x_a, n_a, x_b, n_b))
    with np.errstate(divide="ignore", invalid="ignore"):
        rate_a = np.where(n_a > 0, x_a / n_a, 0.0)
        rate_b = np.where(n_b > 0, x_b / n_b, 0.0)
        var = np.where((n_a > 0) & (n_b > 0), rate_a * (1 - rate_a) / n_a + rate_b * (1 - rate_b) / n_b, 0.0)
        se = np.sqrt(var)
        diff = rate_b - rate_a
        z = np.where(se > 0, diff / se, 0.0)
    return diff, se, z
