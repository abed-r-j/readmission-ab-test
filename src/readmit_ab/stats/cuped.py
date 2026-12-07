"""CUPED: variance reduction with a pre-experiment covariate.

The outcome of each unit is replaced by ``y - theta * (x - mean(x))`` where ``x`` is a covariate
that cannot be affected by the treatment. The difference in means of the adjusted outcome has
the same expectation as the raw difference (the adjustment has mean zero in both arms because
of randomisation) and a variance multiplied by ``1 - rho^2``, where ``rho`` is the correlation
between ``y`` and ``x``.

In this project the covariate is the champion's risk score: it is computed from admission-time
features, it is available for every patient in both arms thanks to shadow scoring, and it is by
design the best available predictor of readmission that the control model offers.

Reference
---------
Deng, Xu, Kohavi & Walker (2013), "Improving the sensitivity of online controlled experiments
by utilizing pre-experiment data", WSDM.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm

from readmit_ab.stats.cluster import z_score

__all__ = ["cuped_adjust"]


def cuped_adjust(y_a: Any, x_a: Any, y_b: Any, x_b: Any, alpha: float = 0.05) -> dict[str, float]:
    """CUPED-adjusted difference in means (B minus A) with its z-test and confidence interval.

    ``theta`` is the pooled within-arm regression slope ``cov(y, x) / var(x)``: the deviations
    are taken around each arm's own means before pooling, so that a treatment effect on ``y``
    cannot leak into the slope. Because ``x`` is centred on the grand mean of both arms, the
    adjusted difference equals ``(mean_y_b - mean_y_a) - theta * (mean_x_b - mean_x_a)``: the raw
    difference corrected for the chance imbalance of the covariate between the arms.

    Returns ``theta``, ``diff``, ``se``, ``z``, ``p_value``, ``ci_low``, ``ci_high``,
    ``variance_reduction`` (naive variance divided by adjusted variance, at least about one),
    ``rho`` (pooled within-arm correlation) and, for reference, the unadjusted ``diff_naive``
    and ``se_naive``. A constant covariate carries no information: ``theta`` is then zero and
    the result coincides with the naive comparison.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    ya, xa, yb, xb = (np.asarray(v, dtype=float).ravel() for v in (y_a, x_a, y_b, x_b))
    if ya.size != xa.size or yb.size != xb.size:
        raise ValueError("outcome and covariate must have the same length within each arm")
    if ya.size < 2 or yb.size < 2:
        raise ValueError("CUPED needs at least two units per arm")

    dya, dxa = ya - ya.mean(), xa - xa.mean()
    dyb, dxb = yb - yb.mean(), xb - xb.mean()
    sxx = float(dxa @ dxa + dxb @ dxb)
    sxy = float(dxa @ dya + dxb @ dyb)
    syy = float(dya @ dya + dyb @ dyb)
    theta = sxy / sxx if sxx > 0.0 else 0.0
    rho = sxy / math.sqrt(sxx * syy) if sxx > 0.0 and syy > 0.0 else 0.0

    grand_mean_x = (xa.sum() + xb.sum()) / (xa.size + xb.size)
    adj_a = ya - theta * (xa - grand_mean_x)
    adj_b = yb - theta * (xb - grand_mean_x)
    diff = float(adj_b.mean() - adj_a.mean())
    var_adj = float(adj_a.var(ddof=1) / adj_a.size + adj_b.var(ddof=1) / adj_b.size)
    var_naive = float(ya.var(ddof=1) / ya.size + yb.var(ddof=1) / yb.size)
    se = math.sqrt(var_adj)
    z = z_score(diff, se)
    half_width = float(norm.isf(alpha / 2.0)) * se
    return {
        "theta": float(theta),
        "diff": diff,
        "se": se,
        "z": float(z),
        "p_value": float(2.0 * norm.sf(abs(z))),
        "ci_low": diff - half_width,
        "ci_high": diff + half_width,
        "variance_reduction": var_naive / var_adj if var_adj > 0.0 else math.nan,
        "rho": float(rho),
        "diff_naive": float(yb.mean() - ya.mean()),
        "se_naive": math.sqrt(var_naive),
    }
