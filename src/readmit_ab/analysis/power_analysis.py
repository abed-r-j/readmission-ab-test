"""Study 1 - power analysis: how many patients does the experiment need, and is that realistic?

The expected effect is small by construction: only the patients that B flags and A does not (or the
reverse) can have a different outcome, and the call avoids a readmission with probability ``p_avoid``
only. The study turns the validation metrics into a required sample size, validates the closed-form
power formula against the offline twin, and translates the answer into years of real hospital intake.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import norm

from readmit_ab.analysis import (
    PATIENTS_PER_YEAR,
    StudyInputs,
    planning_quantities,
    proportion_se,
    required_n,
    resolve_inputs,
    resolve_settings,
    study_cli,
    want_plots,
    with_p_avoid,
    write_results,
    z_from_counts,
)

if TYPE_CHECKING:
    from readmit_ab.config import Settings

STUDY = "power_analysis"
P_AVOID_GRID: tuple[float, ...] = (0.2, 0.3, 0.4)
HEATMAP_P_AVOID: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50)
HEATMAP_RECALL_GAP: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
TABLE_MDE_PP: tuple[float, ...] = (0.20, 0.30, 0.40, 0.50, 0.75, 1.00)


def _scenario(plan: dict[str, float], p_avoid: float, alpha: float) -> dict[str, float]:
    """Expected rates and required sample sizes for one intervention efficacy."""
    from readmit_ab.stats.power import expected_rates

    rate_a, rate_b = expected_rates(plan["base_rate"], p_avoid, plan["recall_a"], plan["recall_b"])
    n80 = required_n(rate_a, rate_b, alpha, 0.80)
    n90 = required_n(rate_a, rate_b, alpha, 0.90)
    return {
        "p_avoid": p_avoid,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "effect_pp": 100 * (rate_b - rate_a),
        "relative_effect": (rate_b - rate_a) / rate_a if rate_a > 0 else math.nan,
        "n_per_arm_power80": n80,
        "n_per_arm_power90": n90,
        "years_of_intake_power80": 2 * n80 / PATIENTS_PER_YEAR,
        "years_of_intake_power90": 2 * n90 / PATIENTS_PER_YEAR,
    }


def _monte_carlo(
    inputs: StudyInputs, p_avoid: float, n_per_arm: int, n_reps: int, alpha: float, rng: np.random.Generator
) -> dict[str, float]:
    """Empirical power of the z-test at one sample size, from the validation twin.

    The validation twin has exactly the planning rates (``mean(y * (1 - p * flag_k))`` equals
    ``base * (1 - p * recall_k)``), so any gap between the simulated and the analytic power is an error
    of the normal approximation, not a difference of populations.
    """
    from readmit_ab.stats.power import power_two_proportions

    twin = with_p_avoid(inputs.val, p_avoid)
    sim = twin.simulate_ab_many(2 * n_per_arm, n_reps, rng, days=1, share_b=0.5, null=False)
    _, _, z = z_from_counts(sim["x_a"][:, -1], sim["n_a"][:, -1], sim["x_b"][:, -1], sim["n_b"][:, -1])
    power_mc = float(np.mean(np.abs(z) > norm.ppf(1 - alpha / 2)))
    rate_a, rate_b = twin.true_rates()
    return {
        "p_avoid": p_avoid,
        "n_per_arm": n_per_arm,
        "power_mc": power_mc,
        "power_mc_se": proportion_se(power_mc, n_reps),
        "power_analytic": float(power_two_proportions(rate_a, rate_b, n_per_arm, alpha=alpha)),
        "n_reps": n_reps,
    }


def _heatmap(plan: dict[str, float], alpha: float, power: float) -> list[list[float]]:
    """Required n per arm over (p_avoid, recall gap), holding the champion's recall fixed."""
    from readmit_ab.stats.power import expected_rates

    rows = []
    for p_avoid in HEATMAP_P_AVOID:
        row = []
        for gap in HEATMAP_RECALL_GAP:
            recall_b = min(plan["recall_a"] + gap, 1.0)
            rate_a, rate_b = expected_rates(plan["base_rate"], p_avoid, plan["recall_a"], recall_b)
            row.append(required_n(rate_a, rate_b, alpha, power))
        rows.append(row)
    return rows


def run(
    settings: Settings | None = None,
    *,
    fast: bool = False,
    plots: bool = True,
    inputs: StudyInputs | None = None,
) -> dict[str, Any]:
    """Run the power analysis; returns (and writes) the results dictionary."""
    from readmit_ab.stats.power import mde_two_proportions, power_two_proportions

    settings = resolve_settings(settings)
    inputs = resolve_inputs(settings, inputs)
    rng = np.random.default_rng([settings.seed, 1])
    alpha = settings.alpha
    plan = planning_quantities(inputs.val, settings.p_avoid)
    planned_n = int(settings.planned_n_per_arm)

    scenarios = [_scenario(plan, p, alpha) for p in P_AVOID_GRID]
    reference = _scenario(plan, settings.p_avoid, alpha)

    finite = [s["n_per_arm_power80"] for s in scenarios if math.isfinite(s["n_per_arm_power80"])]
    upper = max([*finite, planned_n]) * 3.0
    n_grid = np.unique(np.round(np.geomspace(2_000, max(upper, 20_000), 80)).astype(int))
    curves = []
    for scenario in scenarios:
        power = [
            float(power_two_proportions(scenario["rate_a"], scenario["rate_b"], int(n), alpha=alpha))
            for n in n_grid
        ]
        curves.append({"p_avoid": scenario["p_avoid"], "n_per_arm": n_grid.tolist(), "power": power})

    n_reps = 200 if fast else 2000
    mc_fractions = (0.5, 1.0) if fast else (0.25, 0.5, 1.0, 1.5)
    monte_carlo = []
    for scenario in scenarios:
        anchor = scenario["n_per_arm_power80"]
        if not math.isfinite(anchor):
            continue
        for fraction in mc_fractions:
            n_point = max(round(anchor * fraction), 500)
            monte_carlo.append(_monte_carlo(inputs, scenario["p_avoid"], n_point, n_reps, alpha, rng))
    errors = [abs(m["power_mc"] - m["power_analytic"]) for m in monte_carlo]

    n_table = []
    for mde_pp in TABLE_MDE_PP:
        rate_b = reference["rate_a"] - mde_pp / 100
        if rate_b <= 0:
            continue
        n_table.append(
            {
                "mde_pp": mde_pp,
                "relative_reduction": (mde_pp / 100) / reference["rate_a"],
                "n_per_arm_power80": required_n(reference["rate_a"], rate_b, alpha, 0.80),
                "n_per_arm_power90": required_n(reference["rate_a"], rate_b, alpha, 0.90),
            }
        )

    mde_rate_b = reference["rate_a"] - settings.mde_abs
    n_for_mde = required_n(reference["rate_a"], mde_rate_b, alpha, settings.power)
    planned = {
        "n_per_arm": planned_n,
        "power_for_expected_effect": float(
            power_two_proportions(reference["rate_a"], reference["rate_b"], planned_n, alpha=alpha)
        ),
        "power_for_preregistered_mde": float(
            power_two_proportions(reference["rate_a"], mde_rate_b, planned_n, alpha=alpha)
        ),
        "mde_pp_at_design_power": 100
        * float(mde_two_proportions(reference["rate_a"], planned_n, alpha=alpha, power=settings.power)),
        "mde_pp_at_power80": 100
        * float(mde_two_proportions(reference["rate_a"], planned_n, alpha=alpha, power=0.80)),
        "n_per_arm_for_preregistered_mde": n_for_mde,
        "years_of_intake": 2 * planned_n / PATIENTS_PER_YEAR,
        "replication_factor": 2 * planned_n / inputs.test.y.size,
    }

    heatmap = {
        "power": 0.80,
        "p_avoid": list(HEATMAP_P_AVOID),
        "recall_gap": list(HEATMAP_RECALL_GAP),
        "n_per_arm": _heatmap(plan, alpha, 0.80),
        "reference_recall_gap": plan["recall_gap"],
    }

    headline = (
        f"Expected effect {reference['effect_pp']:.2f} pt needs {reference['n_per_arm_power80']:,.0f} "
        f"patients per arm for 80% power, i.e. {reference['years_of_intake_power80']:.0f} years of intake."
    )
    result: dict[str, Any] = {
        "study": STUDY,
        "headline": headline,
        "fast": fast,
        "alpha": alpha,
        "design_power": settings.power,
        "preregistered_mde_pp": 100 * settings.mde_abs,
        "patients_per_year": PATIENTS_PER_YEAR,
        "planning": plan,
        "reference": reference,
        "scenarios": scenarios,
        "curves": curves,
        "monte_carlo": monte_carlo,
        "monte_carlo_max_abs_error": max(errors) if errors else None,
        "n_table": n_table,
        "planned": planned,
        "heatmap": heatmap,
        "planning_file": inputs.planning,
        "figures": [],
    }
    if want_plots(plots):
        result["figures"] = _plot_curves(result, settings.reports_dir) + _plot_heatmap(
            result, settings.reports_dir
        )
    return write_results(settings, STUDY, result)


def _plot_curves(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``power_curves``: analytic power against n per arm, Monte-Carlo points on top."""
    from readmit_ab.analysis import style

    fig, ax = style.new_figure()
    # The scenarios are levels of one quantity (how well the call works), so they share the hue of the
    # challenger and differ in shade; the grey-blue of variant A would wrongly suggest a comparison of
    # variants. All curves end together at a power of 1, so a legend in the empty upper-left corner
    # names them: labels at the end of the lines would be printed on top of each other.
    colors = {0.2: "#86C5C6", 0.3: style.COLOR_B, 0.4: "#0A4F51"}
    for curve in sorted(result["curves"], key=lambda item: -item["p_avoid"]):
        p_avoid = curve["p_avoid"]
        color = colors.get(p_avoid, style.COLOR_INK)
        is_reference = math.isclose(p_avoid, result["planning"]["p_avoid"])
        ax.plot(
            curve["n_per_arm"],
            curve["power"],
            color=color,
            linewidth=3.0 if is_reference else 2.0,
            label=f"{p_avoid:.0%}" + (" (design assumption)" if is_reference else ""),
        )
        points = [m for m in result["monte_carlo"] if math.isclose(m["p_avoid"], p_avoid)]
        ax.errorbar(
            [m["n_per_arm"] for m in points],
            [m["power_mc"] for m in points],
            yerr=[1.96 * m["power_mc_se"] for m in points],
            fmt="o",
            color=color,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.0,
            elinewidth=1.2,
            capsize=2,
            zorder=4,
        )
    style.reference_line(ax, 0.80, "80% power")
    style.reference_line(ax, 0.90, "90% power")
    style.reference_line(
        ax,
        result["planned"]["n_per_arm"],
        f"planned: {style.thousands(result['planned']['n_per_arm'])} per arm",
        axis="x",
        at=0.03,
    )
    legend = ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 0.76),
        title="Share of flagged readmissions\nthat the follow-up call avoids",
        title_fontsize=9.5,
        fontsize=9.5,
        handlelength=2.2,
        labelspacing=0.6,
        alignment="left",
    )
    legend.get_title().set_color(style.COLOR_MUTED)
    ax.set_xscale("log")
    style.format_count_axis(ax.xaxis)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Patients per arm (log scale)")
    ax.set_ylabel("Power of the two-proportion z-test")
    reference = result["reference"]
    style.heading(
        fig,
        f"A {abs(reference['effect_pp']):.2f}-point drop in readmissions needs about "
        f"{reference['n_per_arm_power80'] / 1000:,.0f}k patients per arm",
        f"Lines: closed-form power (alpha = {result['alpha']:g}, two-sided). Dots: Monte-Carlo power of the "
        f"offline twin, {result['monte_carlo'][0]['n_reps'] if result['monte_carlo'] else 0:,} replications "
        "each, 95% interval.",
    )
    style.footnote(
        fig,
        "Rates planned on the validation split only: rate = base x (1 - p_avoid x recall at 15% capacity).",
    )
    return style.save(fig, "power_curves", reports_dir)


def _plot_heatmap(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``power_heatmap``: required n per arm over efficacy and recall gap."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.transforms import offset_copy

    from readmit_ab.analysis import style

    heat = result["heatmap"]
    grid = np.array([[v if v is not None else np.nan for v in row] for row in heat["n_per_arm"]], dtype=float)
    fig, ax = style.new_figure()
    ax.grid(False)
    cmap = LinearSegmentedColormap.from_list("need", ["#E6F4F4", style.COLOR_B, style.COLOR_INK])
    finite = grid[np.isfinite(grid)]
    image = ax.imshow(
        grid,
        cmap=cmap,
        norm=LogNorm(vmin=float(finite.min()), vmax=float(finite.max())),
        aspect="auto",
        origin="lower",
    )
    threshold = math.sqrt(float(finite.min()) * float(finite.max()))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            value = grid[i, j]
            text = style.thousands(float(f"{value:.2g}")) if np.isfinite(value) else "n/a"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color="white" if np.isfinite(value) and value > threshold else style.COLOR_INK,
            )
    ax.set_xticks(range(len(heat["recall_gap"])))
    ax.set_xticklabels([f"+{100 * g:.0f} pt" for g in heat["recall_gap"]])
    ax.set_yticks(range(len(heat["p_avoid"])))
    ax.set_yticklabels([f"{100 * p:.0f}%" for p in heat["p_avoid"]])
    ax.set_xlabel("Recall gain of the challenger at 15% capacity (B - A)")
    ax.set_ylabel("Share of flagged readmissions the call avoids")
    gaps = np.array(heat["recall_gap"])
    column = float(np.interp(heat["reference_recall_gap"], gaps, np.arange(len(gaps))))
    row = float(np.interp(result["planning"]["p_avoid"], heat["p_avoid"], np.arange(len(heat["p_avoid"]))))
    # The experiment sits between two columns of the grid, where a ring would cover the number of a
    # cell. The label is written on the upper edge of its row, the only band that is free of numbers,
    # and a small pointer under it marks the column position inside the row.
    ax.plot(
        [column],
        [row + 0.5],
        marker="v",
        markersize=7,
        color=style.COLOR_ACCENT,
        markeredgecolor="white",
        markeredgewidth=1.0,
        linestyle="none",
        transform=offset_copy(ax.transData, fig=fig, y=-11.5, units="points"),
        zorder=5,
    )
    reference_n = style.thousands(float(f"{result['reference']['n_per_arm_power80']:.3g}"))
    ax.annotate(
        f"this experiment: +{100 * heat['reference_recall_gap']:.0f} pt, {reference_n} per arm",
        xy=(column, row + 0.5),
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color=style.COLOR_INK,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": style.COLOR_ACCENT,
            "linewidth": 1.2,
        },
        zorder=6,
    )
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Patients per arm for 80% power")
    colorbar.outline.set_visible(False)
    style.format_count_axis(colorbar.ax.yaxis)
    style.heading(
        fig,
        "The required sample explodes when the model gain or the intervention is weak",
        f"Patients per arm for 80% power (alpha = {result['alpha']:g}); base readmission rate "
        f"{100 * result['planning']['base_rate']:.1f}%, champion recall {100 * result['planning']['recall_a']:.0f}%.",
    )
    style.footnote(
        fig, "Halving the effect quadruples the sample: n grows with 1 / (p_avoid x recall gap) squared."
    )
    return style.save(fig, "power_heatmap", reports_dir)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    return study_cli(run, __doc__.splitlines()[0], argv)


if __name__ == "__main__":
    raise SystemExit(main())
