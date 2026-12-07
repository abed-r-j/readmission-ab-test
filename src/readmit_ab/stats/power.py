"""Sample-size, power and minimum-detectable-effect calculations for two proportions.

The experiment compares two readmission rates, so every planning quantity here is the
classical normal approximation for a difference of two independent binomial proportions.
The unpooled variance ``p_a (1 - p_a) + p_b (1 - p_b)`` is used throughout because it is
the variance of the estimator under the alternative, which is what drives power, and it
matches the unpooled confidence interval reported by the analysis (course convention).

References
----------
Fleiss, Levin & Paik (2003), *Statistical Methods for Rates and Proportions*, ch. 4.
Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*, ch. 17.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.stats import norm

__all__ = [
    "expected_rates",
    "mde_two_proportions",
    "n_per_arm_two_proportions",
    "power_two_proportions",
]


def _check_probability(value: float, name: str, *, open_interval: bool = True) -> None:
    """Fail early on impossible inputs instead of returning a silently meaningless number."""
    ok = 0.0 < value < 1.0 if open_interval else 0.0 <= value <= 1.0
    if not ok:
        bounds = "(0, 1)" if open_interval else "[0, 1]"
        raise ValueError(f"{name} must be in {bounds}, got {value!r}")


def _critical_value(alpha: float, two_sided: bool) -> float:
    return float(norm.isf(alpha / 2.0 if two_sided else alpha))


def expected_rates(base_rate: float, p_avoid: float, recall_a: float, recall_b: float) -> tuple[float, float]:
    """Expected observed readmission rate of each arm under the simulated outcome model.

    A would-be readmission is avoided only if the patient is flagged (probability = the model's
    recall at capacity among readmitted patients) AND responds to the call (probability
    ``p_avoid``), hence ``rate_k = base_rate * (1 - p_avoid * recall_k)``. This is what links an
    offline ranking metric to the online effect the A/B test has to detect.
    """
    named = {"base_rate": base_rate, "p_avoid": p_avoid, "recall_a": recall_a, "recall_b": recall_b}
    for name, value in named.items():
        _check_probability(value, name, open_interval=False)
    return base_rate * (1.0 - p_avoid * recall_a), base_rate * (1.0 - p_avoid * recall_b)


def n_per_arm_two_proportions(
    p_a: float, p_b: float, alpha: float = 0.05, power: float = 0.8, two_sided: bool = True
) -> float:
    """Sample size per arm (equal allocation) to detect ``p_b`` versus ``p_a``.

    ``n = (z_{1-alpha/2} + z_{power})^2 * (p_a (1 - p_a) + p_b (1 - p_b)) / (p_a - p_b)^2``.

    Returned as a float (not rounded up) so that callers can report the exact planning number
    and decide on their own rounding; ``inf`` when the two rates are equal because no finite
    sample can detect a null effect.
    """
    _check_probability(p_a, "p_a")
    _check_probability(p_b, "p_b")
    _check_probability(alpha, "alpha")
    _check_probability(power, "power")
    delta = abs(p_b - p_a)
    if delta == 0.0:
        return math.inf
    z_alpha = _critical_value(alpha, two_sided)
    z_beta = float(norm.ppf(power))
    variance = p_a * (1.0 - p_a) + p_b * (1.0 - p_b)
    return (z_alpha + z_beta) ** 2 * variance / delta**2


def power_two_proportions(
    p_a: float, p_b: float, n_per_arm: float, alpha: float = 0.05, two_sided: bool = True
) -> float:
    """Power of the unpooled two-proportion z-test with ``n_per_arm`` units in each arm.

    Two-sided power counts both rejection regions (the wrong-direction tail is negligible for
    any realistic effect but is included so that the function returns exactly ``alpha`` at a
    zero effect). The one-sided test is taken in the direction of the true difference.
    """
    _check_probability(p_a, "p_a")
    _check_probability(p_b, "p_b")
    _check_probability(alpha, "alpha")
    if n_per_arm <= 0:
        raise ValueError(f"n_per_arm must be positive, got {n_per_arm!r}")
    se = math.sqrt((p_a * (1.0 - p_a) + p_b * (1.0 - p_b)) / n_per_arm)
    shift = abs(p_b - p_a) / se
    z_alpha = _critical_value(alpha, two_sided)
    if two_sided:
        return float(norm.sf(z_alpha - shift) + norm.cdf(-z_alpha - shift))
    return float(norm.sf(z_alpha - shift))


def mde_two_proportions(
    p_a: float,
    n_per_arm: float,
    alpha: float = 0.05,
    power: float = 0.8,
    *,
    two_sided: bool = True,
    direction: str = "decrease",
) -> float:
    """Minimum detectable absolute effect at the given sample size (always returned positive).

    There is no closed form because the variance of arm B depends on the effect itself, so the
    equation ``power_two_proportions(p_a, p_a -/+ d, n) = power`` is solved for ``d`` with Brent's
    method. ``direction="decrease"`` (the default) looks for a reduction of the rate, which is
    the hypothesis of this project (the challenger should lower readmissions); the variance of a
    lower rate is smaller, so the two directions do not give exactly the same answer.
    """
    _check_probability(p_a, "p_a")
    _check_probability(alpha, "alpha")
    _check_probability(power, "power")
    if direction not in ("decrease", "increase"):
        raise ValueError(f"direction must be 'decrease' or 'increase', got {direction!r}")
    if power <= alpha:
        raise ValueError("power must exceed alpha: a null effect is already rejected with probability alpha")
    sign = -1.0 if direction == "decrease" else 1.0
    room = p_a if direction == "decrease" else 1.0 - p_a
    upper = room * (1.0 - 1e-9)

    def gap(effect: float) -> float:
        return power_two_proportions(p_a, p_a + sign * effect, n_per_arm, alpha, two_sided) - power

    if gap(upper) < 0.0:
        raise ValueError(
            f"no {direction} of a rate of {p_a} is detectable with power {power} at n_per_arm={n_per_arm}"
        )
    return float(brentq(gap, 1e-12, upper, xtol=1e-14, rtol=1e-12))
