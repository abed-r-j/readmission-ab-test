"""Sequential inference: alpha-spending group-sequential boundaries and the mixture SPRT.

Looking at a fixed-horizon p-value every day and stopping at the first ``p < 0.05`` inflates
the false-positive rate far above 5%. Two remedies are implemented:

* **Group-sequential design** (pre-registered interim looks). The type-I error is spent over
  the looks with a Lan-DeMets spending function, and the critical values are obtained by the
  exact recursive numerical integration of Armitage, McPherson & Rowe, as described by
  Jennison & Turnbull (ch. 19). The O'Brien-Fleming-type function spends almost nothing early,
  so the final critical value stays close to 1.96 and almost no power is lost.
* **Always-valid inference** (continuous monitoring). The mixture sequential probability ratio
  test with a normal prior on the effect gives a p-value and a confidence sequence that remain
  valid at every sample size, at the price of wider intervals.

``group_sequential_decision`` applies the pre-registered rule (boundaries at the planned looks,
first crossing wins, no crossing at the end keeps the champion) to per-day cumulative statistics.
The offline analysis and the live analyzer both call it, so they cannot disagree on the rule.

References
----------
Armitage, McPherson & Rowe (1969), "Repeated significance tests on accumulating data", JRSS A.
O'Brien & Fleming (1979), "A multiple testing procedure for clinical trials", Biometrics.
Lan & DeMets (1983), "Discrete sequential boundaries for clinical trials", Biometrika 70.
Jennison & Turnbull (2000), *Group Sequential Methods with Applications to Clinical Trials*.
Robbins (1970), "Statistical methods related to the law of the iterated logarithm", AMS.
Johari, Koomen, Pekelis & Walsh (2017), "Peeking at A/B tests", KDD; (2022), "Always valid
inference: continuous monitoring of A/B tests", Operations Research 70.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

__all__ = [
    "always_valid_ci",
    "always_valid_p",
    "group_sequential_boundaries",
    "group_sequential_decision",
    "look_days",
    "msprt_log_lr",
    "obf_spending",
    "pocock_spending",
]

SpendingFunction = Callable[[float, float], float]

# Standard-normal quantiles are numerically meaningless beyond this point (the tail mass is
# below the smallest positive double), so integration grids never extend further.
_Z_CAP = 38.0
_MIN_NODES = 256
_MAX_NODES = 8192


def obf_spending(t: float, alpha: float = 0.05) -> float:
    """Lan-DeMets O'Brien-Fleming-type spending: cumulative type-I error spent at fraction ``t``.

    ``alpha*(t) = 2 - 2 * Phi(z_{alpha/2} / sqrt(t))``, with ``alpha*(1) = alpha``. By the
    reflection principle it is the probability that a Brownian motion exceeds the level
    ``z_{alpha/2}`` before information time ``t``, i.e. the error spent by one tail of a
    continuously monitored O'Brien-Fleming boundary, which is why it reproduces the
    O'Brien-Fleming design at equally spaced looks. ``group_sequential_boundaries`` applies it to
    each tail of the two-sided test at level ``alpha / 2``.
    """
    if t <= 0.0:
        return 0.0
    t = min(float(t), 1.0)
    return float(2.0 * norm.sf(norm.isf(alpha / 2.0) / math.sqrt(t)))


def pocock_spending(t: float, alpha: float = 0.05) -> float:
    """Lan-DeMets Pocock-type spending ``alpha * ln(1 + (e - 1) t)``: spends alpha almost linearly.

    Provided as a contrast to O'Brien-Fleming: it makes early stopping easier and pays for it
    with a visibly larger final critical value.
    """
    if t <= 0.0:
        return 0.0
    t = min(float(t), 1.0)
    return float(alpha * math.log(1.0 + (math.e - 1.0) * t))


def _resolve_spending(spending: str | SpendingFunction) -> SpendingFunction:
    if callable(spending):
        return spending
    functions: dict[str, SpendingFunction] = {"obf": obf_spending, "pocock": pocock_spending}
    try:
        return functions[spending.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown spending function {spending!r}; use 'obf' or 'pocock'") from exc


def _legendre_grid(half_width: float, kernel_sd: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on ``[-half_width, half_width]``.

    The number of nodes grows with the ratio of the interval to the standard deviation of the
    Gaussian transition kernel of the next step, so that the kernel is always resolved by many
    nodes even with dozens of closely spaced looks.
    """
    n_nodes = min(max(math.ceil(16.0 * half_width / kernel_sd), _MIN_NODES), _MAX_NODES)
    nodes, weights = _unit_legendre(n_nodes)
    return half_width * nodes, half_width * weights


@lru_cache(maxsize=16)
def _unit_legendre(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached Gauss-Legendre rule on [-1, 1]: computing it costs more than using it at every look."""
    return np.polynomial.legendre.leggauss(n_nodes)


def _solve_critical_value(
    x: np.ndarray, mass: np.ndarray, step_sd: float, sqrt_t: float, target: float
) -> float:
    """Critical value whose first-exit probability at the current look equals ``target``.

    ``x`` and ``mass`` discretise the sub-density of the score process at the previous look
    (quadrature nodes and weight times density). The exit probability is a sum of positive
    Gaussian tail terms, so it keeps full relative precision even when it is astronomically
    small; matching it on the log scale lets Brent's method use that precision.
    """
    if target <= 1e-300:
        return math.inf
    log_target = math.log(target)

    def log_gap(c: float) -> float:
        edge = c * sqrt_t
        tails = norm.sf((edge - x) / step_sd) + norm.cdf((-edge - x) / step_sd)
        return math.log(max(float(np.dot(mass, tails)), 1e-320)) - log_target

    if log_gap(0.0) <= 0.0:
        # The surviving probability mass is already below the alpha allotted to this look.
        return 0.0
    return float(brentq(log_gap, 0.0, _Z_CAP, xtol=1e-10, rtol=1e-12))


def group_sequential_boundaries(
    info_fracs: Sequence[float] | np.ndarray, alpha: float = 0.05, spending: str | SpendingFunction = "obf"
) -> np.ndarray:
    """Two-sided critical values ``c_k`` for the z statistic at each look of a group-sequential test.

    Under the null hypothesis the score process ``B(t_k) = Z_k sqrt(t_k)`` observed at the
    information fractions ``t_1 < ... < t_K`` is a Brownian motion: its increments are independent
    ``N(0, t_k - t_{k-1})``. The boundaries are defined recursively by the requirement that the
    probability of first crossing at look ``k`` equals the alpha allotted to that look,

    ``P(|Z_1| < c_1, ..., |Z_{k-1}| < c_{k-1}, |Z_k| >= c_k) = alpha*(t_k) - alpha*(t_{k-1})``.

    The sub-density ``g_k`` of ``B(t_k)`` on the continuation region is propagated with

    ``g_k(y) = integral over |x| < c_{k-1} sqrt(t_{k-1}) of g_{k-1}(x) phi((y - x) / sd) / sd dx``,

    evaluated by Gauss-Legendre quadrature, and each ``c_k`` is the root of the exit-probability
    equation.

    The test is two-sided and symmetric, so, following the standard convention (Lan & DeMets;
    Jennison & Turnbull, section 7.2), the spending function is applied to each tail at level
    ``alpha / 2``: the cumulative two-sided error spent at ``t`` is ``2 * spending(t, alpha / 2)``,
    i.e. ``4 - 4 * Phi(z_{alpha/4} / sqrt(t))`` for the O'Brien-Fleming type. For five equally
    spaced looks at ``alpha = 0.05`` this reproduces the published critical values 4.877, 3.357,
    2.680, 2.290, 2.031 (and 2.438, 2.427, 2.410, 2.397, 2.386 for the Pocock type). ``spending``
    may also be a callable ``f(t, alpha)`` giving the cumulative error of one tail.

    The exit probability is matched on the log scale so that the extremely small amounts of alpha
    spent at very early looks (for instance daily looks over four weeks) are still solved with
    full relative precision. A look that is allotted no alpha at all gets an infinite boundary.
    """
    t = np.asarray(info_fracs, dtype=float)
    if t.ndim != 1 or t.size == 0:
        raise ValueError("info_fracs must be a non-empty one-dimensional sequence")
    if np.any(t <= 0.0) or np.any(t > 1.0 + 1e-12) or np.any(np.diff(t) <= 0.0):
        raise ValueError("info_fracs must be strictly increasing and lie in (0, 1]")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    spend = _resolve_spending(spending)
    # Symmetric two-sided test: each tail spends alpha / 2 according to the spending function.
    cumulative = np.array([2.0 * spend(float(min(ti, 1.0)), alpha / 2.0) for ti in t])
    increments = np.diff(np.concatenate(([0.0], cumulative)))
    if np.any(increments < -1e-15):
        raise ValueError("the spending function must be non-decreasing")

    bounds = np.full(t.size, np.inf)
    x = weights = density = None
    for k in range(t.size):
        target = float(increments[k])
        sqrt_t = math.sqrt(t[k])
        if k == 0:
            critical = float(norm.isf(target / 2.0)) if target > 0.0 else math.inf
        else:
            step_sd = math.sqrt(t[k] - t[k - 1])
            critical = _solve_critical_value(x, weights * density, step_sd, sqrt_t, target)
        bounds[k] = critical
        if k == t.size - 1:
            break

        # Propagate the sub-density of B(t_k) restricted to the new continuation region.
        half_width = min(critical, _Z_CAP) * sqrt_t
        next_sd = math.sqrt(t[k + 1] - t[k])
        new_x, new_weights = _legendre_grid(half_width, next_sd)
        if k == 0:
            new_density = norm.pdf(new_x, scale=sqrt_t)
        else:
            kernel = norm.pdf((new_x[:, None] - x[None, :]) / step_sd) / step_sd
            new_density = kernel @ (weights * density)
        x, weights, density = new_x, new_weights, new_density
    return bounds


def look_days(days: int, n_looks: int) -> np.ndarray:
    """1-based days of ``n_looks`` equally spaced looks, the last one on the final day."""
    n_looks = min(n_looks, days)
    return np.unique(np.round(np.linspace(days / n_looks, days, n_looks)).astype(int))


def group_sequential_decision(
    days: Sequence[int] | np.ndarray,
    cum_n: Sequence[float] | np.ndarray,
    z: Sequence[float] | np.ndarray,
    effect: Sequence[float] | np.ndarray,
    *,
    planned_days: int,
    n_looks: int,
    planned_n_per_arm: int,
    alpha: float = 0.05,
    complete: bool | None = None,
    mature: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Pre-registered group-sequential decision: O'Brien-Fleming boundaries at the planned looks.

    The four leading arguments are aligned arrays with one entry per observed day, in day order:
    the day label, the cumulative number of outcomes of both arms up to and including that day,
    and the z statistic and effect (B - A) computed on those cumulative counts. Look ``k`` is taken
    at the ``look_days(planned_days, n_looks)[k - 1]``-th observed day.

    While the experiment runs, the information fraction of a look is its share of the planned
    sample (``2 * planned_n_per_arm``). Once the experiment is complete the last look is the final
    analysis: it is taken on the last observed day and receives all the remaining alpha
    (information fraction 1), and the fractions of the earlier looks are their shares of the
    realised sample - the standard treatment of a final sample that differs from the plan.

    ``complete`` defaults to "at least ``planned_days`` days were observed", which is right for a
    log that is read after the experiment. A caller that reads a log still being written passes its
    own value (all planned days observed and no outcome pending) and ``mature``, one flag per day
    telling whether the cumulative counts of that day are final. A look whose day is not mature is
    not evaluated, and neither is any later look: the boundary of a look depends on the
    information fractions of the looks before it.

    Decision: the first look with ``|z|`` above its boundary stops the experiment, ``"ship_b"``
    when ``z < 0`` (B has fewer readmissions) and ``"keep_a"`` otherwise; later looks are still
    reported but cannot change it. Complete without a crossing is ``"keep_a"``. Anything else is
    ``"running"``. A look that carries no new information (fraction not above the previous one)
    is skipped and the following looks are renumbered.
    """
    days = np.asarray(days)
    cum_n = np.asarray(cum_n, dtype=float)
    n_days = int(days.size)
    planned_days = int(planned_days)
    planned_total = float(2 * planned_n_per_arm)
    if complete is None:
        complete = n_days >= planned_days
    complete = bool(complete)
    positions = [int(p) for p in look_days(planned_days, int(n_looks)) if p <= n_days]
    if complete and positions:
        positions[-1] = n_days
    denominator = float(cum_n[-1]) if complete and n_days else planned_total
    looks: list[dict[str, Any]] = []
    fractions: list[float] = []
    for position in positions:
        if mature is not None and not bool(mature[position - 1]):
            break
        fraction = min(float(cum_n[position - 1]) / denominator, 1.0) if denominator > 0 else 0.0
        if fraction <= 0 or (fractions and fraction <= fractions[-1]):
            continue
        fractions.append(fraction)
        looks.append(
            {
                "look": len(fractions),
                "day": int(days[position - 1]),
                "day_index": position,
                "information_fraction": fraction,
                "z": float(z[position - 1]),
                "effect": float(effect[position - 1]),
            }
        )
    decision, stopped_at = "running", None
    if looks:
        bounds = group_sequential_boundaries(fractions, alpha=alpha, spending="obf")
        for look, bound in zip(looks, bounds, strict=True):
            look["boundary_z"] = float(bound)
            look["crossed"] = bool(abs(look["z"]) > bound)
            if look["crossed"] and stopped_at is None:
                stopped_at = look["look"]
                decision = "ship_b" if look["z"] < 0 else "keep_a"
    if stopped_at is None and complete:
        decision = "keep_a"
    return {
        "design": f"O'Brien-Fleming alpha spending, {n_looks} equally spaced looks",
        "complete": complete,
        "information_vs_plan": float(cum_n[-1]) / planned_total if n_days else 0.0,
        "looks": looks,
        "stopped_at_look": stopped_at,
        "decision": decision,
    }


def msprt_log_lr(diff_hat: Any, var: Any, tau2: float) -> Any:
    """Log mixture likelihood ratio of the normal-mixture SPRT against ``H0: effect = 0``.

    With an estimate ``diff_hat ~ N(theta, V)`` and a ``N(0, tau2)`` mixing prior on ``theta``,

    ``log Lambda = 0.5 * ln(V / (V + tau2)) + tau2 * diff_hat^2 / (2 V (V + tau2))``.

    ``Lambda`` is a non-negative martingale with mean one under the null, so by Ville's
    inequality ``P(sup_n Lambda_n >= 1 / alpha) <= alpha``: the test may be evaluated after
    every observation. ``tau2`` only affects efficiency, not validity; choosing ``tau`` close to
    the effect one hopes to detect (the pre-registered MDE) is near optimal.

    Broadcasts over arrays. A look with no information (``V`` not finite or not positive) has a
    likelihood ratio of one, i.e. a log ratio of zero.
    """
    if tau2 <= 0.0:
        raise ValueError(f"tau2 must be positive, got {tau2!r}")
    d = np.asarray(diff_hat, dtype=float)
    v = np.asarray(var, dtype=float)
    informative = np.isfinite(v) & (v > 0.0) & np.isfinite(d)
    v_safe = np.where(informative, v, 1.0)
    d_safe = np.where(informative, d, 0.0)
    log_lr = 0.5 * np.log(v_safe / (v_safe + tau2)) + tau2 * d_safe**2 / (2.0 * v_safe * (v_safe + tau2))
    log_lr = np.where(informative, log_lr, 0.0)
    return float(log_lr) if log_lr.ndim == 0 else log_lr


def always_valid_p(diff_hats: Any, variances: Any, tau2: float) -> np.ndarray:
    """Always-valid p-values over a sequence of looks: ``p_n = min(p_{n-1}, 1 / Lambda_n)``, ``p_0 = 1``.

    The running minimum makes the sequence monotone, so "stop the first time ``p_n < alpha``"
    has a type-I error of at most ``alpha`` whatever the number or timing of the looks. The
    looks are taken along the last axis, so a ``(n_replications, n_looks)`` array is processed
    in one call.
    """
    log_lr = np.atleast_1d(np.asarray(msprt_log_lr(diff_hats, variances, tau2), dtype=float))
    p = np.exp(-np.maximum(log_lr, 0.0))
    return np.minimum.accumulate(p, axis=-1)


def always_valid_ci(diff_hat: float, var: float, tau2: float, alpha: float = 0.05) -> tuple[float, float]:
    """Confidence sequence at the current look: every ``theta_0`` the mixture SPRT does not reject.

    Inverting ``Lambda(theta_0) >= 1 / alpha`` gives the half-width

    ``sqrt((2 V (V + tau2) / tau2) * (ln(1 / alpha) + 0.5 * ln((V + tau2) / V)))``.

    The intervals of all looks cover the true effect simultaneously with probability at least
    ``1 - alpha``, which is what allows the dashboard to show them continuously.
    """
    if tau2 <= 0.0:
        raise ValueError(f"tau2 must be positive, got {tau2!r}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not (math.isfinite(var) and var > 0.0 and math.isfinite(diff_hat)):
        return (-math.inf, math.inf)
    radius2 = (2.0 * var * (var + tau2) / tau2) * (math.log(1.0 / alpha) + 0.5 * math.log((var + tau2) / var))
    half_width = math.sqrt(radius2)
    return (diff_hat - half_width, diff_hat + half_width)
