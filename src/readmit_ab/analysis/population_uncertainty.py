"""Study 6 - population uncertainty: what sampling with replacement can never tell us.

The simulator draws hundreds of thousands of virtual patients from 10,499 real ones. The A/B test then
estimates the simulator's effect very precisely, but that effect is itself a statistic of a finite
sample of real patients. A patient bootstrap of the ground-truth effect measures this second layer of
uncertainty, the one that matters for the real hospital and that no amount of simulated traffic removes.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import norm

from readmit_ab.analysis import (
    StudyInputs,
    chunk_sizes,
    resolve_inputs,
    resolve_settings,
    study_cli,
    want_plots,
    write_results,
)

if TYPE_CHECKING:
    from readmit_ab.config import Settings

STUDY = "population_uncertainty"


def run(
    settings: Settings | None = None,
    *,
    fast: bool = False,
    plots: bool = True,
    inputs: StudyInputs | None = None,
) -> dict[str, Any]:
    """Run the population-uncertainty study; returns (and writes) the results dictionary."""
    settings = resolve_settings(settings)
    inputs = resolve_inputs(settings, inputs)
    rng = np.random.default_rng([settings.seed, 6])
    twin = inputs.test
    alpha = settings.alpha
    crit = float(norm.ppf(1 - alpha / 2))
    n_boot = 500 if fast else 5000
    planned_n = int(settings.planned_n_per_arm)

    y = np.asarray(twin.y, dtype=float)
    flag_a = np.asarray(twin.flag_a, dtype=float)
    flag_b = np.asarray(twin.flag_b, dtype=float)
    n_patients = y.size
    # Per-patient contribution to the effect: rate_b - rate_a = mean(y * p * (flag_a - flag_b)).
    contribution = y * twin.p_avoid * (flag_a - flag_b)
    rate_a, rate_b = twin.true_rates()
    true_effect = float(twin.true_effect())

    boot = []
    for size in chunk_sizes(n_boot, 250):
        idx = rng.integers(0, n_patients, size=(size, n_patients))
        boot.append(contribution[idx].mean(axis=1))
    boot_effect = np.concatenate(boot)
    lo, hi = np.quantile(boot_effect, [alpha / 2, 1 - alpha / 2])
    se_population = float(boot_effect.std(ddof=1))
    se_analytic = float(contribution.std(ddof=1) / math.sqrt(n_patients))

    ab_variance_unit = rate_a * (1 - rate_a) + rate_b * (1 - rate_b)
    se_ab = math.sqrt(ab_variance_unit / planned_n)
    n_equal = ab_variance_unit / se_population**2 if se_population > 0 else math.inf
    hist_counts, hist_edges = np.histogram(100 * boot_effect, bins=50)

    ratio = se_population / se_ab
    if ratio >= 1:
        headline = (
            f"At the planned n the A/B interval is +/-{100 * crit * se_ab:.2f} pt, but the real-world effect is "
            f"only known to +/-{100 * crit * se_population:.2f} pt ({ratio:.1f}x wider): the experiment is more "
            "precise than the population it replays."
        )
    else:
        headline = (
            f"The {n_patients:,} real patients fix the effect only to +/-{100 * crit * se_population:.2f} pt. The "
            f"A/B interval at the planned n is +/-{100 * crit * se_ab:.2f} pt; beyond {n_equal:,.0f} patients per "
            "arm, more replayed traffic would be more precise than the population it replays."
        )
    result: dict[str, Any] = {
        "study": STUDY,
        "headline": headline,
        "fast": fast,
        "alpha": alpha,
        "n_patients": n_patients,
        "n_bootstrap": n_boot,
        "p_avoid": twin.p_avoid,
        "true_rate_a": rate_a,
        "true_rate_b": rate_b,
        "true_effect_pp": 100 * true_effect,
        "population": {
            "se_pp": 100 * se_population,
            "se_analytic_pp": 100 * se_analytic,
            "ci_low_pp": 100 * float(lo),
            "ci_high_pp": 100 * float(hi),
            "half_width_pp": 100 * float(hi - lo) / 2,
            "prob_b_better": float(np.mean(boot_effect < 0)),
        },
        "ab_at_planned_n": {
            "n_per_arm": planned_n,
            "se_pp": 100 * se_ab,
            "half_width_pp": 100 * crit * se_ab,
            "ci_low_pp": 100 * (true_effect - crit * se_ab),
            "ci_high_pp": 100 * (true_effect + crit * se_ab),
        },
        "width_ratio_population_over_ab": ratio,
        "n_per_arm_where_ab_matches_population": n_equal,
        "replication_factor_at_planned_n": 2 * planned_n / n_patients,
        "histogram": {"edges_pp": hist_edges, "counts": hist_counts},
        "figures": [],
    }
    if want_plots(plots):
        result["figures"] = _plot(result, settings.reports_dir)
    return write_results(settings, STUDY, result)


def _plot(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``population_uncertainty``: bootstrap distribution against the A/B sampling distribution."""
    from readmit_ab.analysis import style

    fig, ax = style.new_figure()
    edges = np.asarray(result["histogram"]["edges_pp"], dtype=float)
    counts = np.asarray(result["histogram"]["counts"], dtype=float)
    width = edges[1] - edges[0]
    density = counts / (counts.sum() * width)
    ax.bar(edges[:-1], density, width=width, align="edge", color=style.COLOR_B, alpha=0.55, linewidth=0)
    truth = result["true_effect_pp"]
    ab = result["ab_at_planned_n"]
    pop = result["population"]
    grid = np.linspace(edges[0], edges[-1], 600)
    ab_density = norm.pdf(grid, loc=truth, scale=ab["se_pp"])
    # The A/B curve is far taller than the bootstrap histogram: rescale it to the same peak so that
    # the figure compares widths, which is the message.
    ab_density = ab_density * density.max() / ab_density.max()
    ax.plot(grid, ab_density, color=style.COLOR_INK, linewidth=2.2)
    top = density.max()
    ax.plot(
        [pop["ci_low_pp"], pop["ci_high_pp"]],
        [-0.07 * top] * 2,
        color=style.COLOR_B,
        linewidth=6,
        solid_capstyle="butt",
    )
    ax.plot(
        [ab["ci_low_pp"], ab["ci_high_pp"]],
        [-0.15 * top] * 2,
        color=style.COLOR_INK,
        linewidth=6,
        solid_capstyle="butt",
    )
    ax.annotate(
        f"real-world uncertainty: {pop['ci_low_pp']:.2f} to {pop['ci_high_pp']:.2f} pt",
        xy=(pop["ci_high_pp"], -0.07 * top),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=style.COLOR_B,
        annotation_clip=False,
    )
    # Kept short (the subtitle gives the sample size): a longer label reaches the "no effect" line.
    ax.annotate(
        f"A/B test: +/-{ab['half_width_pp']:.2f} pt",
        xy=(ab["ci_high_pp"], -0.15 * top),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=style.COLOR_INK,
        annotation_clip=False,
    )
    # The zero line is the right edge of the plot: its label goes to the left so it stays on the canvas.
    style.reference_line(ax, 0.0, "no effect", axis="x", color=style.COLOR_BAD, flip=True)
    ax.set_ylim(-0.22 * top, 1.12 * top)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(False)
    ax.set_xlabel("Effect of B on the 30-day readmission rate (percentage points, B - A)")
    if result["width_ratio_population_over_ab"] >= 1:
        title = (
            f"More simulated traffic cannot shrink the real uncertainty: +/-{pop['half_width_pp']:.2f} pt from "
            f"{result['n_patients']:,} patients"
        )
    else:
        title = (
            f"{result['n_patients']:,} real patients fix the effect to +/-{pop['half_width_pp']:.2f} pt: a floor "
            f"that replayed traffic reaches at {result['n_per_arm_where_ab_matches_population'] / 1000:,.0f}k per arm"
        )
    style.heading(
        fig,
        title,
        f"Teal: bootstrap of the ground-truth effect over real patients ({result['n_bootstrap']:,} resamples). "
        f"Dark curve: sampling distribution of the A/B estimate at {ab['n_per_arm']:,} per arm (rescaled).",
    )
    style.footnote(
        fig,
        f"Every real patient is reused about {result['replication_factor_at_planned_n']:.0f} times at the planned "
        "sample size; thresholds held fixed.",
    )
    return style.save(fig, "population_uncertainty", reports_dir)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    return study_cli(run, __doc__.splitlines()[0], argv)


if __name__ == "__main__":
    raise SystemExit(main())
