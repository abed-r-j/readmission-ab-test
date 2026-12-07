"""Triggered (counterfactual) analysis of the A/B test.

Both models rank every patient (shadow scoring), so for each patient we know whether the two
variants would have taken a different action: a patient is *discordant* when exactly one model
flags them. A concordant patient receives the same call decision in both arms and therefore
has the same outcome distribution in both arms by construction. All of the treatment effect
lives in the discordant stratum:

``ITT effect = P(discordant) * (rate_B - rate_A among discordant patients)``.

Estimating the right-hand side removes the outcome noise of the roughly 80% of patients who
cannot be affected, which shrinks the variance several-fold without any modelling assumption.
The discordant indicator is a function of pre-treatment features only, so it is independent of
the arm and conditioning on it does not break the randomisation.

References
----------
Deng & Hu (2015), "Diluted treatment effect estimation for trigger analysis in online
controlled experiments", WSDM.
Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*, ch. 20 (triggering).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

__all__ = ["TriggeredResult", "triggered_effect"]


def _unwrap(value: Any) -> Any:
    arr = np.asarray(value)
    return arr.item() if arr.ndim == 0 else arr


@dataclass(frozen=True)
class TriggeredResult:
    """Triggered estimate of the intention-to-treat effect (B minus A) and its inference.

    ``se``, ``z``, ``p_value`` and the confidence interval all refer to ``itt_effect``.
    ``variance_reduction`` is the naive variance divided by the triggered variance (NaN when no
    naive variance was supplied); values above one mean the triggered estimator is more precise.
    """

    share: Any
    n_disc_a: Any
    n_disc_b: Any
    rate_disc_a: Any
    rate_disc_b: Any
    effect_disc: Any
    itt_effect: Any
    se: Any
    z: Any
    p_value: Any
    ci_low: Any
    ci_high: Any
    variance_reduction: Any


def triggered_effect(
    n_a: Any,
    n_b: Any,
    n_disc_a: Any,
    x_disc_a: Any,
    n_disc_b: Any,
    x_disc_b: Any,
    naive_var: Any = None,
    alpha: float = 0.05,
) -> TriggeredResult:
    """Diluted triggered estimator ``share * (rate_disc_b - rate_disc_a)`` with a delta-method SE.

    Parameters are sufficient statistics: ``n_a`` / ``n_b`` units with an outcome in each arm,
    of which ``n_disc_k`` are discordant with ``x_disc_k`` readmissions.

    The share of discordant patients does not depend on the arm, so it is estimated from both
    arms pooled, ``share = (n_disc_a + n_disc_b) / (n_a + n_b)``. It is nevertheless an estimate,
    and ignoring its sampling variability would understate the uncertainty. With
    ``delta = rate_disc_b - rate_disc_a`` the delta method gives

    ``Var(share * delta) = share^2 * Var(delta) + delta^2 * share (1 - share) / (n_a + n_b)``,

    where ``Var(delta)`` is the unpooled binomial variance within the discordant stratum. The
    cross term vanishes because, conditionally on the stratum sizes, the stratum rates are
    unbiased whatever those sizes are.

    Inputs broadcast over numpy arrays (one entry per simulated experiment); with scalars the
    result holds plain Python numbers. An arm without discordant patients yields NaN.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    na, nb, nda, xda, ndb, xdb = (
        np.asarray(v, dtype=float) for v in (n_a, n_b, n_disc_a, x_disc_a, n_disc_b, x_disc_b)
    )
    total = na + nb
    with np.errstate(divide="ignore", invalid="ignore"):
        share = (nda + ndb) / total
        rate_a = xda / nda
        rate_b = xdb / ndb
        effect_disc = rate_b - rate_a
        var_effect = rate_a * (1.0 - rate_a) / nda + rate_b * (1.0 - rate_b) / ndb
        var_share = share * (1.0 - share) / total
        itt = share * effect_disc
        variance = share**2 * var_effect + effect_disc**2 * var_share
        se = np.sqrt(variance)
        z = np.where((se == 0.0) & (itt == 0.0), 0.0, itt / se)
        if naive_var is None:
            reduction = np.full(np.shape(variance), np.nan)
        else:
            reduction = np.asarray(naive_var, dtype=float) / variance
    p_value = 2.0 * norm.sf(np.abs(z))
    half_width = norm.isf(alpha / 2.0) * se
    return TriggeredResult(
        share=_unwrap(share),
        n_disc_a=_unwrap(n_disc_a),
        n_disc_b=_unwrap(n_disc_b),
        rate_disc_a=_unwrap(rate_a),
        rate_disc_b=_unwrap(rate_b),
        effect_disc=_unwrap(effect_disc),
        itt_effect=_unwrap(itt),
        se=_unwrap(se),
        z=_unwrap(z),
        p_value=_unwrap(p_value),
        ci_low=_unwrap(itt - half_width),
        ci_high=_unwrap(itt + half_width),
        variance_reduction=_unwrap(reduction),
    )
