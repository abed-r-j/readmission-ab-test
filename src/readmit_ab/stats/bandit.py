"""Thompson sampling allocation and inverse-propensity estimation for adaptive experiments.

A fixed 50/50 split keeps sending half of the patients to the worse model until the test ends.
Thompson sampling instead allocates traffic to each arm in proportion to the posterior
probability that it is the best one, which trades a little statistical efficiency for fewer
readmissions during the experiment. With a Beta(1, 1) prior and binary outcomes the posterior
of each arm's readmission rate is ``Beta(1 + readmissions, 1 + non-readmissions)``.

Adaptive allocation breaks the naive comparison of arm means: the allocation share changes over
time with the data, so the two arms are no longer exchangeable samples of the same population.
Because the router logs the probability with which each patient was assigned to their arm,
inverse-propensity weighting restores a consistent comparison.

References
----------
Thompson (1933), "On the likelihood that one unknown probability exceeds another in view of
the evidence of two samples", Biometrika 25.
Russo, Van Roy, Kazerouni, Osband & Wen (2018), "A tutorial on Thompson sampling", Foundations
and Trends in Machine Learning 11.
Horvitz & Thompson (1952), "A generalization of sampling without replacement from a finite
universe", JASA 47; Hajek (1971), comment on Basu, in *Foundations of Statistical Inference*.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.integrate import trapezoid
from scipy.stats import beta as beta_dist

from readmit_ab.stats.cluster import as_b_mask

__all__ = ["ipw_rates", "prob_b_better", "prob_b_better_exact", "thompson_share"]


def _check_counts(*counts: float) -> None:
    if any(c < 0 for c in counts):
        raise ValueError("success and failure counts must be non-negative")


def prob_b_better(
    succ_a: float,
    fail_a: float,
    succ_b: float,
    fail_b: float,
    rng: np.random.Generator,
    n_draws: int = 20000,
    lower_is_better: bool = True,
) -> float:
    """Monte-Carlo posterior probability that variant B has the better rate.

    "Success" counts the tracked event, here a readmission, so ``lower_is_better=True`` (the
    default) returns ``P(theta_b < theta_a | data)``. Sampling both posteriors is exactly what
    Thompson sampling does: assigning the next patient to B when a posterior draw of B beats a
    draw of A sends a share ``P(B better)`` of the traffic to B. The generator is passed in so
    that the router's allocation is reproducible.
    """
    _check_counts(succ_a, fail_a, succ_b, fail_b)
    if n_draws <= 0:
        raise ValueError("n_draws must be positive")
    theta_a = rng.beta(1.0 + succ_a, 1.0 + fail_a, size=n_draws)
    theta_b = rng.beta(1.0 + succ_b, 1.0 + fail_b, size=n_draws)
    wins = theta_b < theta_a if lower_is_better else theta_b > theta_a
    return float(np.mean(wins))


def prob_b_better_exact(
    succ_a: float,
    fail_a: float,
    succ_b: float,
    fail_b: float,
    lower_is_better: bool = True,
    n_grid: int = 4001,
) -> float:
    """Deterministic value of the same posterior probability by numerical integration.

    ``P(theta_b < theta_a) = integral of f_a(t) F_b(t) dt``, integrated on a grid that covers
    essentially all of both posteriors. It serves as the reference against which the
    Monte-Carlo estimate is validated and as a noise-free alternative for offline studies.
    """
    _check_counts(succ_a, fail_a, succ_b, fail_b)
    post_a = beta_dist(1.0 + succ_a, 1.0 + fail_a)
    post_b = beta_dist(1.0 + succ_b, 1.0 + fail_b)
    low = min(post_a.ppf(1e-12), post_b.ppf(1e-12))
    high = max(post_a.isf(1e-12), post_b.isf(1e-12))
    grid = np.linspace(low, high, n_grid)
    p_b_lower = float(trapezoid(post_a.pdf(grid) * post_b.cdf(grid), grid))
    p_b_lower = min(max(p_b_lower, 0.0), 1.0)
    return p_b_lower if lower_is_better else 1.0 - p_b_lower


def thompson_share(
    succ_a: float,
    fail_a: float,
    succ_b: float,
    fail_b: float,
    rng: np.random.Generator,
    n_draws: int = 20000,
    lower_is_better: bool = True,
    min_share: float = 0.05,
) -> float:
    """Traffic share of variant B under Thompson sampling, clipped to ``[min_share, 1 - min_share]``.

    The floor keeps both arms alive: without it the losing arm would stop receiving traffic,
    its posterior would stop updating, an early unlucky streak could never be corrected, and the
    propensities would approach zero, which makes inverse-propensity weights explode.
    """
    if not 0.0 <= min_share <= 0.5:
        raise ValueError(f"min_share must be in [0, 0.5], got {min_share!r}")
    prob = prob_b_better(succ_a, fail_a, succ_b, fail_b, rng, n_draws, lower_is_better)
    return float(min(max(prob, min_share), 1.0 - min_share))


def ipw_rates(y: Any, arm: Any, propensity: Any) -> dict[str, float]:
    """Inverse-propensity-weighted outcome rate of each arm and their difference (B minus A).

    ``propensity`` is, for each unit, the probability with which that unit was assigned to the
    arm it actually received (the convention of the exposure log), so the weight is simply
    ``1 / propensity``.

    Two estimators are returned. The Hajek (self-normalised) estimator
    ``sum(w y) / sum(w)`` within each arm is reported under ``rate_a``, ``rate_b`` and ``diff``:
    it is a proper weighted mean, always lies in [0, 1] and has a much smaller variance. The
    Horvitz-Thompson estimator ``sum(w y) / N`` (``N`` = all units of both arms) is exactly
    unbiased under known propensities and is reported under ``rate_a_ht``, ``rate_b_ht`` and
    ``diff_ht``. ``ess_a`` / ``ess_b`` are Kish effective sample sizes ``(sum w)^2 / sum w^2``,
    a quick diagnostic of how much information the weighting costs.
    """
    values = np.asarray(y, dtype=float).ravel()
    is_b = as_b_mask(arm).ravel()
    prop = np.asarray(propensity, dtype=float).ravel()
    if not (values.size == is_b.size == prop.size):
        raise ValueError("y, arm and propensity must have the same length")
    if values.size == 0:
        raise ValueError("ipw_rates needs at least one unit")
    if np.any(prop <= 0.0) or np.any(prop > 1.0):
        raise ValueError("propensities must lie in (0, 1]")
    weights = 1.0 / prop
    n_units = values.size

    def arm_summary(mask: np.ndarray) -> tuple[float, float, float]:
        w = weights[mask]
        weight_sum = float(w.sum())
        weighted_events = float(w @ values[mask])
        hajek = weighted_events / weight_sum if weight_sum > 0.0 else float("nan")
        ess = weight_sum**2 / float(w @ w) if weight_sum > 0.0 else 0.0
        return hajek, weighted_events / n_units, ess

    rate_a, rate_a_ht, ess_a = arm_summary(~is_b)
    rate_b, rate_b_ht, ess_b = arm_summary(is_b)
    return {
        "rate_a": rate_a,
        "rate_b": rate_b,
        "diff": rate_b - rate_a,
        "rate_a_ht": rate_a_ht,
        "rate_b_ht": rate_b_ht,
        "diff_ht": rate_b_ht - rate_a_ht,
        "ess_a": ess_a,
        "ess_b": ess_b,
    }
