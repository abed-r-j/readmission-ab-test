"""Study 2 - the with-replacement trap: why the randomisation unit must be the analysis unit.

The simulator reaches its sample size by drawing real patients with replacement. If the router hashed
on the real patient number, every copy of a patient would land in the same arm and share the same
underlying outcome: the observations are clustered, and a test that treats them as independent sees
far more information than exists. The study measures the false-positive rate of an A/A test under

  (i)   patient-level randomisation analysed naively (the trap),
  (ii)  patient-level randomisation analysed with cluster-robust standard errors (valid, but capped),
  (iii) clone-level randomisation analysed naively (what the platform does: every draw is a new unit),

and shows that with (ii) the minimum detectable effect stops improving: information is capped by the
number of distinct patients, however much traffic is replayed.
"""

from __future__ import annotations

import math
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

if TYPE_CHECKING:
    from readmit_ab.config import Settings
    from readmit_ab.stats.twin import Twin

STUDY = "replacement_trap"
N_TOTALS: tuple[int, ...] = (10_000, 30_000, 100_000, 360_000, 1_000_000)
N_TOTALS_FAST: tuple[int, ...] = (2_000, 20_000)


def simulate_patient_unit(
    p_event: np.ndarray, n_total: int, n_reps: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """A/A experiments randomised at the real-patient level, from per-patient sufficient statistics.

    Drawing ``n_total`` patients with replacement and hashing each on its patient number is equivalent
    to: multinomial copy counts per patient, one fair coin per patient for the arm (a fresh salt per
    replication), and ONE Bernoulli(``p_event``) outcome per patient that every copy repeats. The
    outcome is shared because the responder draw of ``readmit_ab.outcome`` is a hash of the user id,
    which under patient-level hashing is the same for all copies (``Twin.simulate_ab(unit="patient")``
    makes the same choice). Working with these three arrays costs O(distinct patients) per replication
    whatever ``n_total`` is, which is what makes 2,000 replications at one million draws affordable.

    Returns per-replication arrays: ``diff`` (B - A), ``se_naive`` (units treated as independent) and
    ``se_cluster`` (ratio-estimator linearisation, the formula of ``stats.cluster.cluster_robust_diff``).
    """
    n_patients = p_event.size
    uniform = np.full(n_patients, 1.0 / n_patients)
    counts = rng.multinomial(n_total, uniform, size=n_reps).astype(float)
    in_b = rng.random((n_reps, n_patients)) < 0.5
    events = counts * (rng.random((n_reps, n_patients)) < p_event)

    count_b = counts * in_b
    count_a = counts - count_b
    event_b = events * in_b
    event_a = events - event_b
    n_a = count_a.sum(axis=1)
    n_b = count_b.sum(axis=1)
    x_a = event_a.sum(axis=1)
    x_b = event_b.sum(axis=1)
    diff, se_naive, _ = z_from_counts(x_a, n_a, x_b, n_b)

    with np.errstate(divide="ignore", invalid="ignore"):
        rate_a = np.where(n_a > 0, x_a / n_a, 0.0)[:, None]
        rate_b = np.where(n_b > 0, x_b / n_b, 0.0)[:, None]
        influence = np.where(n_b[:, None] > 0, (event_b - rate_b * count_b) / n_b[:, None], 0.0) - np.where(
            n_a[:, None] > 0, (event_a - rate_a * count_a) / n_a[:, None], 0.0
        )
    n_clusters = np.count_nonzero(counts, axis=1)
    correction = n_clusters / np.maximum(n_clusters - 1, 1)
    se_cluster = np.sqrt(correction * np.einsum("ij,ij->i", influence, influence))
    return {"diff": diff, "se_naive": se_naive, "se_cluster": se_cluster}


def _rejection_rate(diff: np.ndarray, se: np.ndarray, crit: float) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, diff / se, 0.0)
    return float(np.mean(np.abs(z) > crit))


def _library_check(twin: Twin, n_total: int, rng: np.random.Generator) -> dict[str, float]:
    """One replication analysed twice: unit-level library estimator against the fast aggregated formula.

    Guards the Monte-Carlo shortcut above: if the two standard errors ever disagree, the shortcut no
    longer implements the estimator the live analysis uses.
    """
    from readmit_ab.stats.cluster import cluster_robust_diff

    n_patients = np.asarray(twin.y).size
    p_event = np.asarray(twin.y, dtype=float) * (1 - twin.p_avoid * np.asarray(twin.flag_a, dtype=float))
    idx = rng.integers(0, n_patients, size=n_total)
    patient_in_b = rng.random(n_patients) < 0.5
    y_obs = (rng.random(n_patients) < p_event)[idx].astype(float)  # one outcome per patient, repeated
    arm = patient_in_b[idx].astype(int)
    library = cluster_robust_diff(y_obs, idx, arm)

    counts = np.bincount(idx, minlength=n_patients).astype(float)
    events = np.bincount(idx, weights=y_obs, minlength=n_patients)
    count_b, event_b = counts * patient_in_b, events * patient_in_b
    count_a, event_a = counts - count_b, events - event_b
    n_a, n_b = count_a.sum(), count_b.sum()
    influence = (event_b - event_b.sum() / n_b * count_b) / n_b - (
        event_a - event_a.sum() / n_a * count_a
    ) / n_a
    n_clusters = np.count_nonzero(counts)
    se_fast = math.sqrt(n_clusters / (n_clusters - 1) * float(influence @ influence))
    return {
        "n_total": n_total,
        "se_cluster_library": library["se_cluster"],
        "se_cluster_fast": se_fast,
        "relative_difference": abs(se_fast - library["se_cluster"]) / library["se_cluster"],
        "design_effect_library": library["design_effect"],
    }


def run(
    settings: Settings | None = None,
    *,
    fast: bool = False,
    plots: bool = True,
    inputs: StudyInputs | None = None,
) -> dict[str, Any]:
    """Run the with-replacement study; returns (and writes) the results dictionary."""
    settings = resolve_settings(settings)
    inputs = resolve_inputs(settings, inputs)
    rng = np.random.default_rng([settings.seed, 2])
    twin = inputs.test
    alpha = settings.alpha
    crit = float(norm.ppf(1 - alpha / 2))
    multiplier = crit + float(norm.ppf(settings.power))
    n_reps = 200 if fast else 2000
    n_totals = N_TOTALS_FAST if fast else N_TOTALS

    y = np.asarray(twin.y, dtype=float)
    # A/A: both arms rank with model A; p_event is the probability of a patient's (shared) outcome.
    p_event = y * (1 - twin.p_avoid * np.asarray(twin.flag_a, dtype=float))
    n_patients = y.size
    rate = float(p_event.mean())
    # Limit of the patient-level design: with infinitely many copies each arm's rate is the mean of the
    # patients' single Bernoulli(p_event) outcomes over a random half of the patients, whose variance
    # across patients is rate * (1 - rate), so Var(diff) -> 4 * rate * (1 - rate) / n_patients.
    plateau_se = math.sqrt(4 * rate * (1 - rate) / n_patients)

    rows = []
    for n_total in n_totals:
        parts: dict[str, list[np.ndarray]] = {"diff": [], "se_naive": [], "se_cluster": []}
        for size in chunk_sizes(n_reps, 250):
            sim = simulate_patient_unit(p_event, n_total, size, rng)
            for key, values in parts.items():
                values.append(sim[key])
        patient = {key: np.concatenate(values) for key, values in parts.items()}
        clone = twin.simulate_ab_many(n_total, n_reps, rng, days=1, share_b=0.5, null=True)
        _, _, z_clone = z_from_counts(
            clone["x_a"][:, -1], clone["n_a"][:, -1], clone["x_b"][:, -1], clone["n_b"][:, -1]
        )

        fpr_naive = _rejection_rate(patient["diff"], patient["se_naive"], crit)
        fpr_cluster = _rejection_rate(patient["diff"], patient["se_cluster"], crit)
        fpr_clone = float(np.mean(np.abs(z_clone) > crit))
        sd_patient = float(patient["diff"].std(ddof=1))
        se_clone = math.sqrt(2 * rate * (1 - rate) / (n_total / 2))
        rows.append(
            {
                "n_total": n_total,
                "copies_per_patient": n_total / n_patients,
                "fpr_patient_naive": fpr_naive,
                "fpr_patient_naive_se": proportion_se(fpr_naive, n_reps),
                "fpr_patient_cluster": fpr_cluster,
                "fpr_patient_cluster_se": proportion_se(fpr_cluster, n_reps),
                "fpr_clone_naive": fpr_clone,
                "fpr_clone_naive_se": proportion_se(fpr_clone, n_reps),
                "design_effect": float(
                    np.mean(patient["se_cluster"] ** 2) / np.mean(patient["se_naive"] ** 2)
                ),
                "sd_diff_patient_pp": 100 * sd_patient,
                "mde_patient_cluster_pp": 100 * multiplier * sd_patient,
                "mde_clone_pp": 100 * multiplier * se_clone,
            }
        )

    worst = rows[-1]
    headline = (
        f"Hashing on the real patient and testing naively gives a {100 * worst['fpr_patient_naive']:.0f}% "
        f"false-positive rate at n = {worst['n_total']:,}; cluster-robust inference restores "
        f"{100 * worst['fpr_patient_cluster']:.1f}% but its MDE plateaus at {100 * multiplier * plateau_se:.2f} pt."
    )
    result: dict[str, Any] = {
        "study": STUDY,
        "headline": headline,
        "fast": fast,
        "alpha": alpha,
        "power_for_mde": settings.power,
        "n_reps": n_reps,
        "n_patients": n_patients,
        "aa_rate": rate,
        "rows": rows,
        "mde_plateau_pp": 100 * multiplier * plateau_se,
        "preregistered_mde_pp": 100 * settings.mde_abs,
        "library_check": _library_check(twin, n_totals[0], rng),
        "figures": [],
    }
    if want_plots(plots):
        result["figures"] = _plot(result, settings.reports_dir)
    return write_results(settings, STUDY, result)


def _plot(result: dict[str, Any], reports_dir: str) -> list[str]:
    """Figure ``replacement_trap``: false-positive rate (left) and detectable effect (right) against n."""
    from matplotlib.lines import Line2D

    from readmit_ab.analysis import style

    rows = result["rows"]
    n = [row["n_total"] for row in rows]
    fig, (left, right) = style.new_figure(ncols=2)
    marker = {"marker": "o", "markersize": 6, "markeredgecolor": "white", "linewidth": 2.2}

    # The three designs share their colours across both panels and two of them sit on top of each other
    # at 5%, so one legend row above the panels names them: direct labels cannot fit here.
    series = [
        ("fpr_patient_naive", style.COLOR_BAD, "Hash on patient, naive z-test"),
        ("fpr_patient_cluster", style.COLOR_ACCENT, "Hash on patient, cluster-robust test"),
        ("fpr_clone_naive", style.COLOR_B, "Hash on clone, naive z-test"),
    ]
    handles = []
    for key, color, label in series:
        values = [100 * row[key] for row in rows]
        errors = [196 * row[f"{key}_se"] for row in rows]
        left.errorbar(n, values, yerr=errors, color=color, capsize=2, **marker)
        handles.append(Line2D([], [], color=color, label=label, **marker))
    style.reference_line(left, 100 * result["alpha"], f"nominal {100 * result['alpha']:g}%", offset=9)
    left.set_xscale("log")
    style.format_count_axis(left.xaxis)
    left.set_ylim(0, None)
    left.set_xlabel("Patients drawn with replacement (log scale)")
    left.set_ylabel("False-positive rate of an A/A test (%)")
    left.set_title("False alarms", fontsize=11, color=style.COLOR_MUTED)

    mde_cluster = [row["mde_patient_cluster_pp"] for row in rows]
    mde_clone = [row["mde_clone_pp"] for row in rows]
    right.plot(n, mde_cluster, color=style.COLOR_ACCENT, **marker)
    right.plot(n, mde_clone, color=style.COLOR_B, **marker)
    style.reference_line(
        right,
        result["mde_plateau_pp"],
        f"floor set by {result['n_patients']:,} patients: {result['mde_plateau_pp']:.2f} pt",
        flip=True,
        offset=7,
    )
    right.set_xscale("log")
    right.set_yscale("log")
    style.format_count_axis(right.xaxis)
    style.format_plain_log_axis(right.yaxis)
    right.set_xlabel("Patients drawn with replacement (log scale)")
    right.set_ylabel("Minimum detectable effect (points)")
    right.set_title("Sensitivity", fontsize=11, color=style.COLOR_MUTED)

    worst = rows[-1]
    heading_bottom = style.heading(
        fig,
        f"Replaying {result['n_patients']:,} patients as independent units: "
        f"{100 * worst['fpr_patient_naive']:.0f}% false alarms instead of {100 * result['alpha']:g}%",
        f"{result['n_reps']:,} simulated A/A experiments per point; each patient is copied up to "
        f"{worst['copies_per_patient']:.0f} times. MDE at {100 * result['power_for_mde']:.0f}% power.",
        gap=0.135,
    )
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.02, heading_bottom - 0.012),
        ncol=len(handles),
        fontsize=9.5,
        handlelength=2.4,
        columnspacing=2.0,
        borderaxespad=0.0,
        borderpad=0.0,
    )
    style.footnote(
        fig,
        "Cluster-robust inference is honest but cannot detect less than the floor; randomising clones makes "
        "each draw a genuine unit.",
    )
    return style.save(fig, "replacement_trap", reports_dir)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    return study_cli(run, __doc__.splitlines()[0], argv)


if __name__ == "__main__":
    raise SystemExit(main())
