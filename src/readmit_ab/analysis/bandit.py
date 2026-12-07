"""Study 5 (bonus) - Thompson sampling against the fixed 50/50 experiment.

An A/B test spends half of its traffic on the worse arm until it ends; a bandit shifts traffic as soon
as the data favours an arm. The study compares, over a horizon of twice the planned experiment,

* ``fixed``: 50/50 for the whole horizon (an experiment that never concludes),
* ``explore_then_commit``: 50/50 for the planned duration, then everything to the observed winner
  (what an A/B test followed by a rollout does),
* ``thompson`` and ``thompson_triggered`` (posteriors fed only by discordant patients),
* ``oracle``: always the truly better arm (the unreachable lower bound),

on expected regret (extra readmissions compared with always serving B), on the allocation over time,
on the risk of ending on the wrong arm, and on the price of adaptivity for inference: the naive
per-arm difference is biased under adaptive allocation, inverse-propensity weighting repairs it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from readmit_ab.analysis import (
    StudyInputs,
    resolve_inputs,
    resolve_settings,
    study_cli,
    want_plots,
    write_results,
)

if TYPE_CHECKING:
    from readmit_ab.config import Settings

STUDY = "bandit"
LABEL_DELAY_DAYS = 2
POLICY_LABELS: dict[str, str] = {
    "fixed": "Fixed 50/50",
    "explore_then_commit": "A/B test, then commit",
    "thompson": "Thompson sampling",
    "thompson_triggered": "Thompson, discordant only",
    "oracle": "Oracle (always B)",
}


def _band(values: np.ndarray) -> dict[str, np.ndarray]:
    """Mean and 10-90% band across replications of a ``(n_reps, days)`` array."""
    p10, p90 = np.quantile(values, [0.10, 0.90], axis=0)
    return {"mean": values.mean(axis=0), "p10": p10, "p90": p90}


def _mean_se(values: np.ndarray) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0


def run(
    settings: Settings | None = None,
    *,
    fast: bool = False,
    plots: bool = True,
    inputs: StudyInputs | None = None,
) -> dict[str, Any]:
    """Run the bandit study; returns (and writes) the results dictionary."""
    from readmit_ab.stats.bandit import ipw_rates

    settings = resolve_settings(settings)
    inputs = resolve_inputs(settings, inputs)
    rng = np.random.default_rng([settings.seed, 5])
    twin = inputs.test
    truth = float(twin.true_effect())
    b_is_better = truth < 0
    n_reps = 20 if fast else 500
    ab_days = int(settings.planned_days)
    days = 2 * ab_days
    n_total = 2 * (2 * int(settings.planned_n_per_arm))
    min_share = settings.thompson_min_share
    policy_kwargs: dict[str, dict[str, Any]] = {
        "fixed": {"policy": "fixed"},
        "explore_then_commit": {"policy": "fixed", "commit_after": ab_days},
        "thompson": {"policy": "thompson"},
        "thompson_triggered": {"policy": "thompson_triggered"},
        "oracle": {"policy": "oracle"},
    }

    policies: dict[str, dict[str, Any]] = {}
    for name, kwargs in policy_kwargs.items():
        adaptive = name.startswith("thompson")
        regret = np.empty((n_reps, days))
        share = np.empty((n_reps, days))
        readmissions = np.empty(n_reps)
        naive_diff = np.full(n_reps, np.nan)
        hajek_diff = np.full(n_reps, np.nan)
        ht_diff = np.full(n_reps, np.nan)
        for rep in range(n_reps):
            sim = twin.simulate_bandit(
                n_total,
                rng,
                days=days,
                label_delay_days=LABEL_DELAY_DAYS,
                min_share=min_share,
                return_units=adaptive,
                **kwargs,
            )
            regret[rep] = sim["cumulative_regret"]
            share[rep] = sim["share_b"]
            readmissions[rep] = sim["x_a"][-1] + sim["x_b"][-1]
            if adaptive:
                naive_diff[rep] = sim["x_b"][-1] / sim["n_b"][-1] - sim["x_a"][-1] / sim["n_a"][-1]
                weighted = ipw_rates(sim["y_obs"], sim["arm"], sim["propensity"])
                hajek_diff[rep] = weighted["diff"]
                ht_diff[rep] = weighted["diff_ht"]
        final_share = share[:, -1]
        wrong = final_share < 0.5 if b_is_better else final_share > 0.5
        entry: dict[str, Any] = {
            "policy": name,
            "label": POLICY_LABELS[name],
            "cumulative_regret": _band(regret),
            "share_b": _band(share),
            "final_regret_mean": float(regret[:, -1].mean()),
            "final_regret_p10": float(np.quantile(regret[:, -1], 0.10)),
            "final_regret_p90": float(np.quantile(regret[:, -1], 0.90)),
            "regret_at_ab_end_mean": float(regret[:, ab_days - 1].mean()),
            "mean_share_b_overall": float(share.mean()),
            "final_share_b_mean": float(final_share.mean()),
            "prob_wrong_arm": float(wrong.mean()),
            "readmissions_mean": float(readmissions.mean()),
        }
        if adaptive:
            estimation = {}
            for key, values in (
                ("naive", naive_diff),
                ("ipw_hajek", hajek_diff),
                ("ipw_horvitz_thompson", ht_diff),
            ):
                bias, bias_se = _mean_se(values - truth)
                estimation[key] = {
                    "bias_pp": 100 * bias,
                    "bias_se_pp": 100 * bias_se,
                    "sd_pp": 100 * float(values.std(ddof=1)) if n_reps > 1 else 0.0,
                    "rmse_pp": 100 * float(np.sqrt(np.mean((values - truth) ** 2))),
                    "bias_significant": bool(abs(bias) > 2 * bias_se),
                }
            entry["estimation"] = estimation
        policies[name] = entry

    fixed_regret = policies["fixed"]["final_regret_mean"]
    for entry in policies.values():
        entry["readmissions_avoided_vs_fixed"] = fixed_regret - entry["final_regret_mean"]
        entry["regret_share_of_fixed"] = entry["final_regret_mean"] / fixed_regret if fixed_regret else None

    thompson, commit = policies["thompson"], policies["explore_then_commit"]
    headline = (
        f"Over {days} days and {n_total:,} patients Thompson sampling costs {thompson['final_regret_mean']:.0f} "
        f"extra readmissions against {fixed_regret:.0f} for a permanent 50/50 split and "
        f"{commit['final_regret_mean']:.0f} for test-then-commit; it ends on the wrong arm in "
        f"{100 * thompson['prob_wrong_arm']:.1f}% of runs (test-then-commit: {100 * commit['prob_wrong_arm']:.1f}%)."
    )
    result: dict[str, Any] = {
        "study": STUDY,
        "headline": headline,
        "fast": fast,
        "n_reps": n_reps,
        "days": days,
        "ab_days": ab_days,
        "n_total": n_total,
        "label_delay_days": LABEL_DELAY_DAYS,
        "min_share": min_share,
        "true_effect_pp": 100 * truth,
        "better_arm": "b" if b_is_better else "a",
        "day": np.arange(1, days + 1),
        "policies": policies,
        "figures": [],
    }
    if want_plots(plots):
        result["figures"] = _plot_regret(result, settings.reports_dir) + _plot_allocation(
            result, settings.reports_dir
        )
    return write_results(settings, STUDY, result)


def _policy_colors() -> dict[str, str]:
    from readmit_ab.analysis import style

    return {
        "fixed": style.COLOR_A,
        "explore_then_commit": style.COLOR_INK,
        "thompson": style.COLOR_B,
        "thompson_triggered": style.COLOR_ACCENT,
        "oracle": style.COLOR_MUTED,
    }


def _plot_regret(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``bandit_regret``: cumulative expected regret of each policy."""
    from readmit_ab.analysis import style

    fig, ax = style.new_figure()
    day = np.asarray(result["day"], dtype=float)
    colors = _policy_colors()
    labels = []
    for name, entry in result["policies"].items():
        if name == "oracle":
            continue
        band = entry["cumulative_regret"]
        mean = np.asarray(band["mean"], dtype=float)
        ax.fill_between(
            day,
            np.asarray(band["p10"], dtype=float),
            np.asarray(band["p90"], dtype=float),
            color=colors[name],
            alpha=0.13,
            linewidth=0,
        )
        ax.plot(day, mean, color=colors[name], linewidth=2.6 if name == "thompson" else 2.0)
        labels.append((float(mean[-1]), f"{entry['label']}: {mean[-1]:,.0f}", colors[name]))
    style.reference_line(ax, result["ab_days"], "planned end of the A/B test", axis="x")
    ax.set_xlim(1, day[-1])
    ax.set_xticks([1, *range(7, int(day[-1]) + 1, 7)])
    ax.set_ylim(0, None)
    style.reserve_right_margin(fig, 0.745)
    style.end_labels(ax, day[-1], labels, fontsize=9.5)
    ax.set_xlabel("Simulated day")
    ax.set_ylabel("Extra readmissions vs always serving B")
    thompson = result["policies"]["thompson"]
    style.heading(
        fig,
        f"Thompson sampling avoids {thompson['readmissions_avoided_vs_fixed']:,.0f} readmissions that a "
        "permanent 50/50 split would cause",
        f"Expected regret, mean and 10-90% band over {result['n_reps']:,} runs of {result['n_total']:,} patients; "
        f"outcomes arrive {result['label_delay_days']} days late.",
    )
    style.footnote(
        fig, "Regret uses exact expected outcomes per patient, so the curves carry no outcome noise."
    )
    return style.save(fig, "bandit_regret", reports_dir)


def _plot_allocation(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``bandit_allocation``: share of traffic sent to B over time."""
    from readmit_ab.analysis import style

    fig, ax = style.new_figure()
    day = np.asarray(result["day"], dtype=float)
    colors = _policy_colors()
    labels = []
    for name in ("fixed", "explore_then_commit", "thompson", "thompson_triggered"):
        entry = result["policies"][name]
        band = entry["share_b"]
        mean = 100 * np.asarray(band["mean"], dtype=float)
        if name.startswith("thompson"):
            ax.fill_between(
                day,
                100 * np.asarray(band["p10"], dtype=float),
                100 * np.asarray(band["p90"], dtype=float),
                color=colors[name],
                alpha=0.14,
                linewidth=0,
            )
        ax.plot(
            day,
            mean,
            color=colors[name],
            linewidth=2.4,
            drawstyle="steps-post" if not name.startswith("thompson") else "default",
        )
        labels.append((float(mean[-1]), f"{entry['label']}: {mean[-1]:.0f}%", colors[name]))
    # Three policies end between 95% and 100%: the end labels are spread so that each stays readable,
    # and the label of the vertical line goes to the bottom, away from the step of test-then-commit.
    style.reference_line(ax, result["ab_days"], "planned end of the A/B test", axis="x", at=0.03)
    ax.set_xlim(1, day[-1])
    ax.set_xticks([1, *range(7, int(day[-1]) + 1, 7)])
    ax.set_ylim(0, 102)
    style.reserve_right_margin(fig, 0.745)
    style.end_labels(ax, day[-1], labels, fontsize=9.5)
    ax.set_xlabel("Simulated day")
    ax.set_ylabel("Share of traffic sent to the challenger B (%)")
    thompson = result["policies"]["thompson"]
    naive = thompson["estimation"]["naive"]
    weighted = thompson["estimation"]["ipw_hajek"]
    wrong = thompson["prob_wrong_arm"]
    ending = (
        "never ends on the wrong arm"
        if wrong == 0
        else f"ends on the wrong arm in {100 * wrong:.1f}% of runs"
    )
    style.heading(
        fig,
        f"The bandit moves traffic to B gradually and {ending}",
        f"Mean share and 10-90% band over {result['n_reps']:,} runs; floor of {100 * result['min_share']:.0f}% per arm. "
        "Test-then-commit shows the share of runs that commit to B.",
    )
    style.footnote(
        fig,
        f"Inference under Thompson sampling: naive rate difference biased by {naive['bias_pp']:+.3f} pt "
        f"(+/-{2 * naive['bias_se_pp']:.3f}), SD {naive['sd_pp']:.3f} pt; inverse-propensity weighting "
        f"{weighted['bias_pp']:+.3f} pt (+/-{2 * weighted['bias_se_pp']:.3f}), SD {weighted['sd_pp']:.3f} pt.",
    )
    return style.save(fig, "bandit_allocation", reports_dir)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    return study_cli(run, __doc__.splitlines()[0], argv)


if __name__ == "__main__":
    raise SystemExit(main())
