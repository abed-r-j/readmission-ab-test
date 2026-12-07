"""Cluster-robust inference for the difference of two rates.

The simulator draws visits WITH replacement from about 10,500 real patients. If the arm is a
function of the real patient (hash on ``patient_nbr``), every visit of the same patient lands in
the same arm and shares the same true outcome: the visits are not independent, the unit of
randomisation is the patient, and a z-test that counts visits as independent units understates
the variance by roughly the average number of visits per patient. The false-positive rate of an
A/A test then grows with the sample size instead of staying at 5% ("the with-replacement trap").

The remedy is to compute the variance at the level of the randomisation unit. Each arm's rate
is a ratio of cluster totals, ``r = sum_c Y_c / sum_c N_c``, whose first-order (linearisation)
variance is the variance of the cluster residual totals ``Y_c - r N_c``.

References
----------
Cochran (1977), *Sampling Techniques*, ch. 6 (ratio estimators).
Liang & Zeger (1986), "Longitudinal data analysis using generalized linear models", Biometrika.
Deng, Lu & Litz (2017), "Trustworthy analysis of online A/B tests: pitfalls, challenges and
solutions", WSDM (randomisation unit versus analysis unit).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm

__all__ = ["as_b_mask", "cluster_robust_diff", "z_score"]


def z_score(estimate: float, se: float) -> float:
    """``estimate / se`` with the degenerate cases made explicit instead of raising or giving NaN.

    A zero standard error with a zero estimate carries no evidence (z = 0); a zero standard
    error with a non-zero estimate is a deterministic difference (z = +/- infinity).
    """
    if se > 0.0:
        return estimate / se
    if estimate == 0.0:
        return 0.0
    return math.copysign(math.inf, estimate)


def as_b_mask(arm: Any) -> np.ndarray:
    """Boolean mask of the units assigned to variant B.

    The exposure log stores the arm as ``"a"`` / ``"b"`` while the vectorised twin uses 0 / 1
    (1 = B) to keep arrays small; accepting both in one place keeps every estimator agnostic of
    where its data comes from, and rejecting anything else avoids silently treating an
    unexpected label as the control arm.
    """
    arr = np.asarray(arm)
    if arr.dtype.kind == "b":
        return arr
    if arr.dtype.kind in "iuf":
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError("numeric arm labels must be 0 (variant A) or 1 (variant B)")
        return arr == 1
    labels = np.char.lower(arr.astype(str))
    is_b = labels == "b"
    if not np.all(is_b | (labels == "a")):
        raise ValueError("arm labels must be 'a' or 'b'")
    return is_b


def _cluster_codes(cluster: Any, n_units: int) -> np.ndarray:
    """Map cluster identifiers to small non-negative integers usable by ``np.bincount``.

    Dense integer identifiers (the twin returns patient codes) are used as they are, which
    avoids sorting a million identifiers per Monte-Carlo replication; anything else (patient
    numbers stored as strings, sparse integers) goes through ``np.unique``.
    """
    arr = np.asarray(cluster)
    if arr.shape != (n_units,):
        raise ValueError("cluster must be one-dimensional with one entry per unit")
    if arr.dtype.kind in "iu" and arr.size and arr.min() >= 0 and arr.max() < 4 * n_units + 1024:
        return arr.astype(np.intp, copy=False)
    if arr.dtype.kind not in "iuUS":
        arr = arr.astype(str)
    return np.unique(arr, return_inverse=True)[1].astype(np.intp, copy=False)


def cluster_robust_diff(y: Any, cluster: Any, arm: Any, alpha: float = 0.05) -> dict[str, float]:
    """Difference of arm means (B minus A) with a cluster-robust standard error.

    With ``N_k`` units in arm ``k`` and cluster totals ``(Y_ck, N_ck)``, the linearised
    contribution of cluster ``c`` to the difference is

    ``e_c = (Y_cb - r_b N_cb) / N_b - (Y_ca - r_a N_ca) / N_a``

    and ``Var(diff) = G / (G - 1) * sum_c e_c^2`` over the ``G`` clusters. When every cluster lies
    entirely in one arm (patient-level randomisation) this is the sum of the two ratio-estimator
    variances; when a cluster straddles both arms the formula also accounts for the induced
    covariance between the arm means, so it stays valid for unit-level randomisation of repeated
    patients.

    Returns ``diff``, ``se_naive`` (units treated as independent), ``se_cluster``, ``z``,
    ``p_value`` and the confidence interval (all based on ``se_cluster``), ``design_effect``
    (``(se_cluster / se_naive)^2``, the factor by which the naive analysis overstates the
    information) and the number of distinct clusters observed in each arm.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    values = np.asarray(y, dtype=float).ravel()
    is_b = as_b_mask(arm).ravel()
    if is_b.size != values.size:
        raise ValueError("y and arm must have the same length")
    codes = _cluster_codes(cluster, values.size)
    n_b_units = int(is_b.sum())
    n_a_units = values.size - n_b_units
    if n_a_units < 2 or n_b_units < 2:
        raise ValueError("each arm needs at least two units")

    size = int(codes.max()) + 1
    b_weight = is_b.astype(float)
    count_b = np.bincount(codes, weights=b_weight, minlength=size)
    count_all = np.bincount(codes, minlength=size).astype(float)
    count_a = count_all - count_b
    total_b = np.bincount(codes, weights=values * b_weight, minlength=size)
    total_a = np.bincount(codes, weights=values, minlength=size) - total_b

    rate_a = total_a.sum() / n_a_units
    rate_b = total_b.sum() / n_b_units
    diff = float(rate_b - rate_a)
    influence = (total_b - rate_b * count_b) / n_b_units - (total_a - rate_a * count_a) / n_a_units
    n_clusters = int(np.count_nonzero(count_all))
    if n_clusters < 2:
        raise ValueError("cluster-robust inference needs at least two clusters")
    var_cluster = n_clusters / (n_clusters - 1) * float(influence @ influence)
    se_cluster = math.sqrt(var_cluster)

    var_naive = float(values[~is_b].var(ddof=1) / n_a_units + values[is_b].var(ddof=1) / n_b_units)
    se_naive = math.sqrt(var_naive)
    z = z_score(diff, se_cluster)
    half_width = float(norm.isf(alpha / 2.0)) * se_cluster
    return {
        "diff": diff,
        "se_naive": se_naive,
        "se_cluster": se_cluster,
        "z": float(z),
        "p_value": float(2.0 * norm.sf(abs(z))),
        "ci_low": diff - half_width,
        "ci_high": diff + half_width,
        "design_effect": var_cluster / var_naive if var_naive > 0.0 else math.nan,
        "n_clusters_a": int(np.count_nonzero(count_a)),
        "n_clusters_b": int(np.count_nonzero(count_b)),
    }
