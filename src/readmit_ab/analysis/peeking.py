"""Study 3 - peeking: what repeated looks at a running experiment cost, and what fixes it.

A dashboard that refreshes every five seconds is an invitation to stop the experiment the first time
the p-value dips under 0.05. Under the null hypothesis that rule fires far more often than 5% of the
time. The study measures the inflation on A/A simulations of the planned experiment and compares three
valid alternatives: the fixed horizon, O'Brien-Fleming group-sequential boundaries (the pre-registered
design: weekly looks), and the always-valid p-value of the mixture SPRT (what the live dashboard shows).
Under the alternative it reports what each rule costs in power and saves in sample.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import norm

from readmit_ab.analysis import (
    StudyInputs,
    chunk_sizes,
    proportion_se,
    resolve_inputs,
    resolve_settings,
    study_cli,
    want_plots,
    write_results,
    z_from_counts,
)

# Defined next to the group-sequential decision that the offline analysis and the live analyzer share;
# imported here because this study (and ``ab_analysis``) has always exposed it under this name.
from readmit_ab.stats.sequential import look_days as look_days

if TYPE_CHECKING:
    from readmit_ab.config import Settings
    from readmit_ab.stats.twin import Twin

STUDY = "peeking"
_COUNT_KEYS = ("n_a", "n_b", "x_a", "x_b")


def _simulate(
    twin: Twin, n_total: int, n_reps: int, days: int, rng: np.random.Generator, null: bool, chunk: int = 2000
) -> dict[str, np.ndarray]:
    """Cumulative per-day counts of ``n_reps`` simulated experiments, shape ``(n_reps, days)``."""
    parts: dict[str, list[np.ndarray]] = {key: [] for key in _COUNT_KEYS}
    for size in chunk_sizes(n_reps, chunk):
        sim = twin.simulate_ab_many(n_total, size, rng, days=days, share_b=0.5, null=null)
        for key in _COUNT_KEYS:
            parts[key].append(np.asarray(sim[key]))
    return {key: np.concatenate(value, axis=0) for key, value in parts.items()}


def _stopping(crossed: np.ndarray, day_numbers: np.ndarray, days: int) -> tuple[np.ndarray, np.ndarray]:
    """Per replication: whether the rule rejected, and the day it stopped (last day if it never did)."""
    rejected = crossed.any(axis=1)
    first = np.argmax(crossed, axis=1)
    stop_day = np.where(rejected, day_numbers[first], days)
    return rejected, stop_day


def _evaluate_rule(
    name: str,
    label: str,
    crossed_h0: np.ndarray,
    crossed_h1: np.ndarray,
    day_numbers: np.ndarray,
    days: int,
    sample_share_by_day: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    """Operating characteristics of one stopping rule under H0 (A/A) and H1 (the true effect)."""
    rejected_h0, _ = _stopping(crossed_h0, day_numbers, days)
    rejected_h1, stop_h1 = _stopping(crossed_h1, day_numbers, days)
    fpr = float(rejected_h0.mean())
    fpr_se = proportion_se(fpr, rejected_h0.size)
    power = float(rejected_h1.mean())
    return {
        "rule": name,
        "label": label,
        "n_looks": int(day_numbers.size),
        "false_positive_rate": fpr,
        "false_positive_rate_se": fpr_se,
        "controls_alpha": bool(fpr <= alpha + 2 * fpr_se),
        "power": power,
        "power_se": proportion_se(power, rejected_h1.size),
        "expected_stop_day": float(stop_h1.mean()),
        "expected_sample_fraction": float(sample_share_by_day[stop_h1 - 1].mean()),
        "stopped_early_share": float(np.mean(stop_h1 < days)),
    }


def _pick_example(z: np.ndarray, weekly_days: np.ndarray, weekly_bounds: np.ndarray, crit: float) -> int:
    """Index of an A/A run that fools a daily peeker but neither the final test nor the OBF design."""
    naive_cross = (np.abs(z) > crit).any(axis=1)
    final_ok = np.abs(z[:, -1]) <= crit
    obf_ok = ~(np.abs(z[:, weekly_days - 1]) > weekly_bounds).any(axis=1)
    candidates = np.flatnonzero(naive_cross & final_ok & obf_ok)
    if candidates.size == 0:
        candidates = np.flatnonzero(naive_cross)
    if candidates.size == 0:
        return 0
    # Prefer a crossing in the middle of the experiment: early crossings look like start-up noise.
    first_cross = np.argmax(np.abs(z[candidates]) > crit, axis=1)
    return int(candidates[np.argmin(np.abs(first_cross - z.shape[1] // 3))])


def run(
    settings: Settings | None = None,
    *,
    fast: bool = False,
    plots: bool = True,
    inputs: StudyInputs | None = None,
) -> dict[str, Any]:
    """Run the peeking study; returns (and writes) the results dictionary."""
    from readmit_ab.stats.sequential import always_valid_p, group_sequential_boundaries

    settings = resolve_settings(settings)
    inputs = resolve_inputs(settings, inputs)
    rng = np.random.default_rng([settings.seed, 3])
    alpha = settings.alpha
    days = int(settings.planned_days)
    n_total = 2 * int(settings.planned_n_per_arm)
    n_reps = 400 if fast else 20_000
    crit = float(norm.ppf(1 - alpha / 2))
    tau2 = settings.mde_abs**2
    twin = inputs.test

    h0 = _simulate(twin, n_total, n_reps, days, rng, null=True)
    h1 = _simulate(twin, n_total, n_reps, days, rng, null=False)
    stats = {}
    for name, sim in (("h0", h0), ("h1", h1)):
        diff, se, z = z_from_counts(sim["x_a"], sim["n_a"], sim["x_b"], sim["n_b"])
        stats[name] = {"diff": diff, "var": se**2, "z": z}
    sample_share_by_day = ((h1["n_a"] + h1["n_b"]) / n_total).mean(axis=0)
    all_days = np.arange(1, days + 1)

    # Naive peeking with k equally spaced looks.
    looks_grid = sorted({k for k in (1, 2, 4, 7, 14, 28, days) if k <= days})
    naive_by_looks = []
    for k in looks_grid:
        idx = look_days(days, k) - 1
        fpr = float((np.abs(stats["h0"]["z"][:, idx]) > crit).any(axis=1).mean())
        naive_by_looks.append(
            {
                "n_looks": int(idx.size),
                "false_positive_rate": fpr,
                "false_positive_rate_se": proportion_se(fpr, n_reps),
            }
        )
    daily_cumulative = np.maximum.accumulate(np.abs(stats["h0"]["z"]) > crit, axis=1).mean(axis=0)

    weekly_days = look_days(days, int(settings.n_looks))
    weekly_fracs = weekly_days / days
    obf_weekly = np.asarray(
        group_sequential_boundaries(weekly_fracs, alpha=alpha, spending="obf"), dtype=float
    )
    pocock_weekly = np.asarray(
        group_sequential_boundaries(weekly_fracs, alpha=alpha, spending="pocock"), dtype=float
    )
    obf_daily = np.asarray(
        group_sequential_boundaries(all_days / days, alpha=alpha, spending="obf"), dtype=float
    )

    def crossed(name: str, idx: np.ndarray, bounds: np.ndarray | float) -> np.ndarray:
        return np.abs(stats[name]["z"][:, idx]) > bounds

    def crossed_always_valid(name: str) -> np.ndarray:
        return always_valid_p(stats[name]["diff"], stats[name]["var"], tau2) < alpha

    last = np.array([days - 1])
    rule_specs = [
        ("fixed_horizon", "Fixed horizon (1 look)", last, crit),
        ("naive_weekly", f"Naive p < {alpha:g}, weekly looks", weekly_days - 1, crit),
        ("naive_daily", f"Naive p < {alpha:g}, daily looks", all_days - 1, crit),
        ("obf_weekly", f"O'Brien-Fleming, {weekly_days.size} weekly looks", weekly_days - 1, obf_weekly),
        ("pocock_weekly", f"Pocock, {weekly_days.size} weekly looks", weekly_days - 1, pocock_weekly),
        ("obf_daily", f"O'Brien-Fleming, {days} daily looks", all_days - 1, obf_daily),
    ]
    rules = [
        _evaluate_rule(
            name,
            label,
            crossed("h0", idx, bounds),
            crossed("h1", idx, bounds),
            idx + 1,
            days,
            sample_share_by_day,
            alpha,
        )
        for name, label, idx, bounds in rule_specs
    ]
    rules.append(
        _evaluate_rule(
            "always_valid_daily",
            "Always-valid p (mSPRT), daily looks",
            crossed_always_valid("h0"),
            crossed_always_valid("h1"),
            all_days,
            days,
            sample_share_by_day,
            alpha,
        )
    )
    by_name = {rule["rule"]: rule for rule in rules}

    example_idx = _pick_example(stats["h0"]["z"], weekly_days, obf_weekly, crit)
    example_z = stats["h0"]["z"][example_idx]
    example_cross = np.flatnonzero(np.abs(example_z) > crit)
    example = {
        "z": example_z,
        "first_naive_crossing_day": int(example_cross[0] + 1) if example_cross.size else None,
        "z_at_crossing": float(example_z[example_cross[0]]) if example_cross.size else None,
        "z_final": float(example_z[-1]),
        "n_days_beyond_naive_threshold": int(example_cross.size),
    }

    true_rate_a, true_rate_b = twin.true_rates()
    headline = (
        f"Daily peeking at p < {alpha:g} gives a {100 * by_name['naive_daily']['false_positive_rate']:.0f}% "
        f"false-positive rate; O'Brien-Fleming with weekly looks holds "
        f"{100 * by_name['obf_weekly']['false_positive_rate']:.1f}% and keeps "
        f"{100 * by_name['obf_weekly']['power']:.0f}% power (fixed horizon: "
        f"{100 * by_name['fixed_horizon']['power']:.0f}%)."
    )
    result: dict[str, Any] = {
        "study": STUDY,
        "headline": headline,
        "fast": fast,
        "alpha": alpha,
        "n_reps": n_reps,
        "n_total": n_total,
        "days": days,
        "true_effect_pp": 100 * (true_rate_b - true_rate_a),
        "msprt_tau_pp": 100 * settings.mde_abs,
        "naive_by_looks": naive_by_looks,
        "naive_daily_cumulative": {"day": all_days, "false_positive_rate": daily_cumulative},
        "boundaries": {
            "weekly_look_days": weekly_days,
            "weekly_information_fractions": weekly_fracs,
            "obf_weekly_z": obf_weekly,
            "pocock_weekly_z": pocock_weekly,
            "obf_daily_z": np.where(np.isfinite(obf_daily), obf_daily, np.nan),
            "fixed_z": crit,
        },
        "rules": rules,
        "example": example,
        "figures": [],
    }
    if want_plots(plots):
        result["figures"] = (
            _plot_fpr(result, settings.reports_dir)
            + _plot_tradeoff(result, settings.reports_dir)
            + _plot_example(result, settings.reports_dir)
        )
    return write_results(settings, STUDY, result)


def _rule(result: dict[str, Any], name: str) -> dict[str, Any]:
    return next(rule for rule in result["rules"] if rule["rule"] == name)


def _plot_fpr(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``peeking_fpr``: false-positive rate against the number of looks."""
    from readmit_ab.analysis import style

    fig, ax = style.new_figure()
    looks = [row["n_looks"] for row in result["naive_by_looks"]]
    fpr = [100 * row["false_positive_rate"] for row in result["naive_by_looks"]]
    err = [196 * row["false_positive_rate_se"] for row in result["naive_by_looks"]]
    ax.errorbar(
        looks,
        fpr,
        yerr=err,
        color=style.COLOR_BAD,
        marker="o",
        markersize=7,
        markeredgecolor="white",
        linewidth=2.6,
        capsize=2,
        zorder=4,
    )
    style.direct_label(
        ax,
        looks[-1],
        fpr[-1],
        f"stop at first p < {result['alpha']:g}",
        style.COLOR_BAD,
        xytext=(-8, 10),
        ha="right",
        va="bottom",
    )
    # The valid designs all sit just under the 5% line, two of them at the same number of looks, so
    # their names go into a legend in the empty upper-left corner instead of next to the markers.
    valid = [
        ("obf_weekly", style.COLOR_B, "s"),
        ("obf_daily", style.COLOR_B, "D"),
        ("always_valid_daily", style.COLOR_ACCENT, "^"),
    ]
    for name, color, marker in valid:
        rule = _rule(result, name)
        ax.plot(
            [rule["n_looks"]],
            [100 * rule["false_positive_rate"]],
            marker=marker,
            markersize=9,
            color=color,
            markeredgecolor="white",
            linestyle="none",
            zorder=5,
            label=f"{rule['label']}: {100 * rule['false_positive_rate']:.1f}%",
        )
    legend = ax.legend(
        loc="upper left",
        title="Designs that keep the false-positive rate under control",
        title_fontsize=9.5,
        fontsize=9.5,
        labelspacing=0.6,
        handletextpad=0.4,
        borderaxespad=0.8,
        alignment="left",
    )
    legend.get_title().set_color(style.COLOR_MUTED)
    style.reference_line(ax, 100 * result["alpha"], f"nominal {100 * result['alpha']:g}%", at=0.5)
    ax.set_xscale("log")
    ax.set_xticks(looks)
    ax.set_xticklabels([str(k) for k in looks])
    ax.minorticks_off()
    ax.set_ylim(0, max(fpr) * 1.18)
    ax.set_xlabel("Number of equally spaced looks at the data during the experiment (log scale)")
    ax.set_ylabel("False-positive rate under A/A (%)")
    style.heading(
        fig,
        f"Looking every day turns a {100 * result['alpha']:g}% test into a {fpr[-1]:.0f}% false-alarm rate",
        f"{result['n_reps']:,} simulated A/A experiments of {result['n_total']:,} patients over "
        f"{result['days']} days; error bars: 95% Monte-Carlo interval.",
    )
    style.footnote(fig, "Sequential designs spend the same 5% across looks instead of 5% at every look.")
    return style.save(fig, "peeking_fpr", reports_dir)


def _plot_tradeoff(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``sequential_tradeoff``: power against expected sample under the true effect."""
    from readmit_ab.analysis import style

    fig, ax = style.new_figure()
    # Four rules land within a few points of each other around 90% power: their labels leave in
    # different directions so that no label covers a neighbouring marker or label.
    offsets = {
        "fixed_horizon": (0, -22, "center"),
        "naive_weekly": (10, 12, "left"),
        "naive_daily": (10, 0, "left"),
        "obf_weekly": (10, 14, "left"),
        "pocock_weekly": (10, -12, "left"),
        "obf_daily": (-10, -6, "right"),
        "always_valid_daily": (10, -12, "left"),
    }
    for rule in result["rules"]:
        valid = rule["controls_alpha"]
        color = style.COLOR_B if valid else style.COLOR_BAD
        x = 100 * rule["expected_sample_fraction"]
        y = 100 * rule["power"]
        ax.plot(
            [x],
            [y],
            marker="o" if valid else "X",
            markersize=11,
            color=color,
            markeredgecolor="white",
            linestyle="none",
            zorder=4,
        )
        dx, dy, ha = offsets.get(rule["rule"], (8, 8, "left"))
        ax.annotate(
            f"{rule['label']}\nfalse positives {100 * rule['false_positive_rate']:.1f}%",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=9,
            color=color,
        )
    ax.set_xlabel("Expected share of the planned sample used before stopping, under the true effect (%)")
    ax.set_ylabel("Power to detect the true effect (%)")
    ax.margins(x=0.18, y=0.2)
    obf = _rule(result, "obf_weekly")
    fixed = _rule(result, "fixed_horizon")
    style.heading(
        fig,
        f"Weekly O'Brien-Fleming looks cost {100 * (fixed['power'] - obf['power']):.1f} points of power and "
        f"save {100 * (1 - obf['expected_sample_fraction']):.0f}% of the sample",
        f"True effect {result['true_effect_pp']:.2f} pt, {result['n_reps']:,} simulated experiments. "
        "Teal: type-I error controlled. Red crosses: invalid rules (inflated false positives).",
    )
    style.footnote(
        fig, "Always-valid inference allows unlimited looks; the price is a wider interval, hence less power."
    )
    return style.save(fig, "sequential_tradeoff", reports_dir)


def _plot_example(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``peeking_example``: one A/A trajectory against the naive and the OBF boundaries."""
    from readmit_ab.analysis import style

    fig, ax = style.new_figure()
    z = np.array([v if v is not None else np.nan for v in result["example"]["z"]], dtype=float)
    days = np.arange(1, z.size + 1)
    crit = result["boundaries"]["fixed_z"]
    weekly_days = np.asarray(result["boundaries"]["weekly_look_days"])
    weekly_z = np.asarray(result["boundaries"]["obf_weekly_z"], dtype=float)
    ax.axhspan(-crit, crit, color=style.COLOR_A, alpha=0.07, zorder=0)
    for sign in (1, -1):
        ax.axhline(sign * crit, color=style.COLOR_BAD, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.plot(weekly_days, sign * weekly_z, color=style.COLOR_B, marker="s", markersize=7, linewidth=1.6)
    ax.plot(days, z, color=style.COLOR_INK, linewidth=2.2, zorder=4)
    beyond = np.abs(z) > crit
    ax.plot(
        days[beyond],
        z[beyond],
        linestyle="none",
        marker="o",
        markersize=7,
        color=style.COLOR_BAD,
        markeredgecolor="white",
        zorder=5,
    )
    # Both boundary labels are written inside the axes, in areas the trajectory cannot reach: the naive
    # threshold on the side of zero where the run does not end, the O'Brien-Fleming boundary above its
    # upper branch, which the trajectory stays under in the example that is picked.
    final_sign = 1.0 if result["example"]["z_final"] >= 0 else -1.0
    ax.annotate(
        f"naive threshold |z| = {crit:.2f}",
        xy=(0.995, -final_sign * crit),
        xycoords=("axes fraction", "data"),
        xytext=(0, 4 * final_sign),
        textcoords="offset points",
        ha="right",
        va="bottom" if final_sign > 0 else "top",
        fontsize=10,
        fontweight="bold",
        color=style.COLOR_BAD,
    )
    style.direct_label(
        ax,
        weekly_days[-2],
        weekly_z[-2],
        "O'Brien-Fleming boundary",
        style.COLOR_B,
        va="bottom",
        xytext=(10, 12),
    )
    ax.axhline(0, color=style.COLOR_INK, linewidth=0.8)
    limit = max(4.2, float(np.nanmax(np.abs(z))) + 0.4)
    ax.set_ylim(-limit, limit)
    ax.set_xlim(1, z.size + 1.5)
    ax.set_xticks([1, *range(7, z.size + 1, 7)])
    ax.set_xlabel("Simulated day of the experiment")
    ax.set_ylabel("z statistic of the cumulative difference (B - A)")
    first = result["example"]["first_naive_crossing_day"]
    title = (
        f"One A/A run: a daily peeker declares a winner on day {first}, where no difference exists"
        if first is not None
        else "One A/A run: the z statistic wanders, the boundaries decide who is fooled"
    )
    style.heading(
        fig,
        title,
        "Both arms serve the same model. Red dots: days with naive p < 0.05. Teal squares: the four "
        "pre-registered looks.",
    )
    style.footnote(
        fig,
        f"Final z = {result['example']['z_final']:.2f}: the fixed-horizon test and the sequential design both keep A.",
    )
    return style.save(fig, "peeking_example", reports_dir)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    return study_cli(run, __doc__.splitlines()[0], argv)


if __name__ == "__main__":
    raise SystemExit(main())
