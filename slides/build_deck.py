"""Build the presentation deck (slides/readmission_ab_test.pptx) and the speaker script.

Every experimental result on a slide is read from the result files of the repository
(reports/**/results/*.json, reports/runs/*_manifest.json, data/processed/*.json). The pre-registered
constants (alpha, look days, guardrail thresholds, decision rules) are typed from
docs/experiment_design.md, and three profiling figures on slide 10 (49 ms, 57 ms, 8 ms) from README.md
section 5. The speaker notes are formatted with the same values, then written both into the deck and
into slides/speaker_script.md.

    python slides/build_deck.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from deck_kit import (
    A_COL,
    ACCENT,
    ACCENT_WASH,
    B_COL,
    B_WASH,
    BAD,
    BAD_WASH,
    CONTENT_TOP,
    CONTENT_W,
    INK,
    MARGIN,
    MONO,
    MSO_ANCHOR,
    MUTED,
    PAPER,
    PP_ALIGN,
    SLIDE_H,
    SLIDE_W,
    WASH,
    Deck,
    Inches,
)
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
OUT = HERE / "readmission_ab_test.pptx"
SCRIPT = HERE / "speaker_script.md"
REPO_URL = "github.com/abed-r-j/readmission-ab-test"
FOOTER = "Group 3  ·  MLOps  ·  USJ ESIB  ·  P2: A/B test of a readmission model"
SPEAKERS = ("[Abed]", "[Ghandi]", "[Ghadi]")  # order of the three contiguous blocks
In = Inches


# ---- data ------------------------------------------------------------------------------------
def load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def pct(x: float, d: int = 1) -> str:
    return f"{round(x * 100 + 1e-9, d):.{d}f}%"


def pp(x: float, d: int = 3) -> str:
    """A proportion difference in percentage points, signed."""
    return f"{x * 100:+.{d}f}".replace("+", "+").replace("-", "-")


def thousands(x: float) -> str:
    return f"{round(x):,}"


OM = load("data/processed/offline_metrics.json")
SPLIT = load("data/processed/split_manifest.json")
POWER = load("reports/results/power_analysis.json")
TRAP = load("reports/results/replacement_trap.json")
PEEK = load("reports/results/peeking.json")
BANDIT = load("reports/results/bandit.json")
POP = load("reports/results/population_uncertainty.json")
E1 = load("reports/exp1/results/ab_analysis.json")
E2 = load("reports/exp2/results/ab_analysis.json")
D1 = load("reports/exp1/results/decision.json")
D2 = load("reports/exp2/results/decision.json")
L1 = load("reports/exp1/results/latency_benchmark.json")
L2 = load("reports/exp2/results/latency_benchmark.json")
M1 = load("reports/runs/main_manifest.json")
M2 = load("reports/runs/confirm_manifest.json")
PLANNING = load("data/processed/planning.json")

# The current top-level results must be the confirmatory experiment.
assert load("reports/results/decision.json")["experiment_id"] == D2["experiment_id"]


def bench(d: dict, svc: str, key: str) -> float:
    return next(r for r in d["results"][svc] if r["concurrency"] == 1)[key]


def rule(name: str) -> dict:
    return next(r for r in PEEK["rules"] if r["rule"] == name)


def est(d: dict, name: str) -> dict:
    return next(e for e in d["estimators"] if e["name"] == name)


def looks_z(d: dict) -> str:
    return ", ".join(f"{k['z']:.2f}" for k in d["sequential"]["looks"])


def first_cross(d: dict) -> int:
    return next(k["look"] for k in d["sequential"]["looks"] if k["crossed"])


ta, tb = OM["models"]["a"]["test"], OM["models"]["b"]["test"]
bt = OM["bootstrap"]["test"]
ref, plan = POWER["reference"], POWER["planning"]
trap_last = TRAP["rows"][-1]
pol = BANDIT["policies"]
p1, p2 = E1["primary"], E2["primary"]
t2 = E2["triggered"]
look3_1 = E1["sequential"]["looks"][2]
look3_2 = E2["sequential"]["looks"][2]
bounds = [k["boundary_z"] for k in E2["sequential"]["looks"]]

V = {
    # offline models
    "n_total": thousands(SPLIT["rows_total"]),
    "n_train": thousands(OM["rows"]["train"]),
    "n_val": thousands(OM["rows"]["val"]),
    "n_test": thousands(OM["rows"]["test"]),
    "base_test": pct(OM["base_rate"]["test"], 2),
    "base_val": pct(OM["base_rate"]["val"], 2),
    "auc_a": f"{ta['roc_auc']:.3f}",
    "auc_b": f"{tb['roc_auc']:.3f}",
    "auc_a_ci": f"{bt['auc_a']['ci_low']:.3f} to {bt['auc_a']['ci_high']:.3f}",
    "auc_b_ci": f"{bt['auc_b']['ci_low']:.3f} to {bt['auc_b']['ci_high']:.3f}",
    "rec_a": pct(ta["recall_at_capacity"]),
    "rec_b": pct(tb["recall_at_capacity"]),
    "prec_a": pct(ta["precision_at_capacity"]),
    "prec_b": pct(tb["precision_at_capacity"]),
    "thr_a": f"{OM['thresholds']['a']:.4f}",
    "thr_b": f"{OM['thresholds']['b']:.4f}",
    # planning (validation split)
    "p_avoid": f"{ref['p_avoid']:.2f}",
    "gap_val": f"{plan['recall_gap'] * 100:.1f} pt",
    "eff_plan": f"{ref['effect_pp']:.3f}",
    "eff_plan2": f"{abs(ref['effect_pp']):.2f}",
    "n80": thousands(ref["n_per_arm_power80"]),
    "years": f"{ref['years_of_intake_power80']:.0f}",
    "intake": thousands(POWER["patients_per_year"]),
    "n_plan": thousands(POWER["planned"]["n_per_arm"]),
    "power_plan": f"{POWER['planned']['power_for_expected_effect'] * 100:.0f}%",
    "mde": f"{PLANNING['mde_abs'] * 100:.2f}",
    "mde_power": f"{PLANNING['power_mde'] * 100:.0f}",
    "n_mde": thousands(PLANNING["n_per_arm_mde"]),
    "b1": f"{bounds[0]:.2f}",
    "b4": f"{bounds[3]:.2f}",
    "trap_reps": thousands(TRAP["n_reps"]),
    "bench_n": thousands(L2["n_requests"]),
    "rps_lo": f"{round(min(r['rps'] for r in L2['results']['router']), -1):.0f}",
    "rps_hi": f"{round(max(r['rps'] for r in L2['results']['router']), -1):.0f}",
    "r_p95_0r": f"{bench(L1, 'router', 'p95_ms'):.0f}",
    # replacement trap
    "trap_fpr": f"{trap_last['fpr_patient_naive'] * 100:.0f}%",
    "trap_n": thousands(trap_last["n_total"]),
    "trap_cluster": pct(trap_last["fpr_patient_cluster"]),
    "trap_mde": f"{TRAP['mde_plateau_pp']:.2f}",
    "trap_ratio": f"{TRAP['mde_plateau_pp'] / abs(ref['effect_pp']):.0f}",
    # peeking
    "peek_daily": pct(rule("naive_daily")["false_positive_rate"]),
    "peek_daily0": f"{rule('naive_daily')['false_positive_rate'] * 100:.0f}%",
    "obf_fpr": pct(rule("obf_weekly")["false_positive_rate"]),
    "obf_power": pct(rule("obf_weekly")["power"]),
    "obf_early": f"{rule('obf_weekly')['stopped_early_share'] * 100:.0f}%",
    "fixed_power": pct(rule("fixed_horizon")["power"]),
    "av_fpr": pct(rule("always_valid_daily")["false_positive_rate"]),
    "av_power": f"{rule('always_valid_daily')['power'] * 100:.0f}%",
    "peek_reps": thousands(PEEK["n_reps"]),
    # experiment 1
    "e1_na": thousands(p1["n_a"]),
    "e1_nb": thousands(p1["n_b"]),
    "e1_xa": thousands(p1["x_a"]),
    "e1_xb": thousands(p1["x_b"]),
    "e1_ra": pct(p1["rate_a"], 2),
    "e1_rb": pct(p1["rate_b"], 2),
    "e1_eff": f"{p1['diff'] * 100:.3f}",
    "e1_eff2": f"{abs(p1['diff']) * 100:.2f}",
    "e1_lo": f"{p1['ci_low'] * 100:.3f}",
    "e1_hi": f"{p1['ci_high'] * 100:.3f}",
    "e1_lo2": f"{abs(p1['ci_low']) * 100:.2f}",
    "e1_hi2": f"{abs(p1['ci_high']) * 100:.2f}",
    "e1_z": f"{p1['z']:.2f}",
    "e1_p": f"{p1['p_value']:.5f}",
    "e1_srm": f"{E1['validity']['srm']['p_value']:.3f}",
    "e1_srm2": f"{E1['validity']['srm']['p_value']:.2f}",
    "e1_z3": f"{look3_1['z']:.2f}",
    "b3": f"{look3_1['boundary_z']:.2f}",
    "e1_fa": pct(E1["capacity"]["rate_a"], 2),
    "e1_fb": pct(E1["capacity"]["rate_b"], 2),
    "e1_fa1": pct(E1["capacity"]["rate_a"]),
    "e1_fb1": pct(E1["capacity"]["rate_b"]),
    "e1_la": f"{E1['latency']['a']['p95_ms']:.1f}",
    "e1_lb": f"{E1['latency']['b']['p95_ms']:.1f}",
    "e1_ld": f"{E1['latency']['p95_diff_ms']:.1f}",
    "e1_ld0": f"{E1['latency']['p95_diff_ms']:.0f}",
    "e1_ldlo": f"{E1['latency']['p95_diff_ci_low_ms']:.0f}",
    "e1_ldhi": f"{E1['latency']['p95_diff_ci_high_ms']:.0f}",
    "budget": f"{E1['latency']['guardrail_p95_ms']:.0f}",
    "e1_over": f"{E1['latency']['p95_diff_ms'] - E1['latency']['guardrail_p95_ms']:.0f}",
    # latency benchmark, single requests at concurrency 1
    "b_p50_0": f"{bench(L1, 'variant-b', 'p50_ms'):.1f}",
    "b_p50_1": f"{bench(L2, 'variant-b', 'p50_ms'):.1f}",
    "b_p95_0": f"{bench(L1, 'variant-b', 'p95_ms'):.1f}",
    "b_p95_1": f"{bench(L2, 'variant-b', 'p95_ms'):.1f}",
    "b_p95_0r": f"{bench(L1, 'variant-b', 'p95_ms'):.0f}",
    "b_p95_1r": f"{bench(L2, 'variant-b', 'p95_ms'):.0f}",
    "a_p95_0": f"{bench(L1, 'variant-a', 'p95_ms'):.1f}",
    "a_p95_1": f"{bench(L2, 'variant-a', 'p95_ms'):.1f}",
    "r_p50_0": f"{bench(L1, 'router', 'p50_ms'):.1f}",
    "r_p50_1": f"{bench(L2, 'router', 'p50_ms'):.1f}",
    "r_p95_0": f"{bench(L1, 'router', 'p95_ms'):.1f}",
    "r_p95_1": f"{bench(L2, 'router', 'p95_ms'):.1f}",
    "r_p95_1r": f"{bench(L2, 'router', 'p95_ms'):.0f}",
    # experiment 2
    "e2_na": thousands(p2["n_a"]),
    "e2_nb": thousands(p2["n_b"]),
    "e2_ra": pct(p2["rate_a"], 2),
    "e2_rb": pct(p2["rate_b"], 2),
    "e2_eff": f"{p2['diff'] * 100:.3f}",
    "e2_eff2": f"{abs(p2['diff']) * 100:.2f}",
    "e2_lo": f"{p2['ci_low'] * 100:.3f}",
    "e2_hi": f"{p2['ci_high'] * 100:.3f}",
    "e2_lo2": f"{abs(p2['ci_low']) * 100:.2f}",
    "e2_hi2": f"{abs(p2['ci_high']) * 100:.2f}",
    "e2_z": f"{p2['z']:.2f}",
    "e2_p": f"{p2['p_value']:.5f}",
    "e2_srm": f"{E2['validity']['srm']['p_value']:.3f}",
    "e2_srm2": f"{E2['validity']['srm']['p_value']:.2f}",
    "e2_z3": f"{look3_2['z']:.2f}",
    "e2_fa": pct(E2["capacity"]["rate_a"], 2),
    "e2_fb": pct(E2["capacity"]["rate_b"], 2),
    "e2_la": f"{E2['latency']['a']['p95_ms']:.1f}",
    "e2_lb": f"{E2['latency']['b']['p95_ms']:.1f}",
    "e2_ld": f"{E2['latency']['p95_diff_ms']:.1f}",
    "e2_ld0": f"{E2['latency']['p95_diff_ms']:.0f}",
    "truth": f"{E2['ground_truth']['effect_pp']:.3f}",
    "truth2": f"{abs(E2['ground_truth']['effect_pp']):.2f}",
    # estimators (experiment 2)
    "trig_share": f"{t2['share'] * 100:.0f}%",
    "trig_eff": f"{est(E2, 'triggered')['estimate_pp']:.3f}",
    "trig_eff2": f"{abs(est(E2, 'triggered')['estimate_pp']):.2f}",
    "trig_lo": f"{est(E2, 'triggered')['ci_low_pp']:.3f}",
    "trig_hi": f"{est(E2, 'triggered')['ci_high_pp']:.3f}",
    "trig_hw": f"{est(E2, 'triggered')['half_width_pp']:.3f}",
    "naive_hw": f"{est(E2, 'naive')['half_width_pp']:.3f}",
    "trig_x": f"{t2['variance_reduction']:.1f}",
    "cuped_rho": f"{E2['cuped']['rho']:.2f}",
    "cuped_x": f"{E2['cuped']['variance_reduction']:.3f}",
    # bandit
    "bd_days": str(BANDIT["days"]),
    "bd_n": thousands(BANDIT["n_total"]),
    "bd_reps": str(BANDIT["n_reps"]),
    "bd_fixed": thousands(pol["fixed"]["final_regret_mean"]),
    "bd_etc": thousands(pol["explore_then_commit"]["final_regret_mean"]),
    "bd_ts": thousands(pol["thompson"]["final_regret_mean"]),
    "bd_ts_wrong": pct(pol["thompson"]["prob_wrong_arm"]),
    "bd_etc_wrong": pct(pol["explore_then_commit"]["prob_wrong_arm"]),
    "bd_delay": str(BANDIT["label_delay_days"]),
    # population uncertainty
    "pop_hw": f"{POP['population']['half_width_pp']:.2f}",
    "pop_ab_hw": f"{POP['ab_at_planned_n']['half_width_pp']:.2f}",
    "pop_n": thousands(POP["n_per_arm_where_ab_matches_population"]),
    "pop_rep": f"{POP['replication_factor_at_planned_n']:.0f}",
    # decision
    "ben": f"{D2['benefit']['observed']['per_10k_discharges']:.0f}",
    "ben_lo": f"{D2['benefit']['observed']['ci_low']:.0f}",
    "ben_hi": f"{D2['benefit']['observed']['ci_high']:.0f}",
    "usd": thousands(D2["benefit"]["observed"]["value_usd_per_10k"]),
    "usd_round": thousands(round(D2["benefit"]["observed"]["value_usd_per_10k"], -3)),
    "cost_readm": thousands(D2["costs"]["cost_per_readmission_usd"]),
    "sticky2": str(M2["sticky_violations"]),
    "errors2": str(M2["totals"]["serving_errors"]),
}
assert D1["decision"] == "keep_a_guardrail" and D2["decision"] == "ship_b"
assert first_cross(E1) == 3 and first_cross(E2) == 3
assert abs(PEEK["true_effect_pp"] - E2["ground_truth"]["effect_pp"]) < 1e-6
assert (
    PEEK["n_total"] == 360000
    and PEEK["days"] == 28
    and p1["n_a"] + p1["n_b"] == 360000 == p2["n_a"] + p2["n_b"]
)
assert abs(PLANNING["n_per_arm_expected_effect"] - ref["n_per_arm_power80"]) < 1
assert not E1["latency"]["guardrail_pass"] and E2["latency"]["guardrail_pass"]
assert all(e["covers_truth"] for e in E2["estimators"]) and len(E2["estimators"]) == 5


# ---- figure crops ----------------------------------------------------------------------------
def crop(src: str, name: str, box: tuple[int, int, int, int]) -> Path:
    """Cut a region of a repository figure into slides/assets (the slide title replaces the baked one)."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    out = ASSETS / name
    with Image.open(ROOT / src) as im:
        w, h = im.size
        x0, y0, x1, y1 = box
        im.crop((x0, y0, min(x1, w), min(y1, h))).convert("RGB").save(out)
    return out


def splice(src: str, name: str, y0: int, y1: int, columns: list[tuple[int, int]], gap: int = 26) -> Path:
    """Crop several column bands of a wide screenshot and set them side by side (blank space removed)."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    out = ASSETS / name
    with Image.open(ROOT / src) as im:
        parts = [im.crop((a, y0, b, y1)).convert("RGB") for a, b in columns]
    width = sum(p.width for p in parts) + gap * (len(parts) - 1)
    canvas = Image.new("RGB", (width, y1 - y0), "white")
    x = 0
    for p in parts:
        canvas.paste(p, (x, 0))
        x += p.width + gap
    canvas.save(out)
    return out


def make_assets() -> dict[str, Path]:
    g1, g2 = "docs/img/grafana_exp1_dashboard.png", "docs/img/grafana_exp2_dashboard.png"
    return {
        "trap": crop("reports/figures/replacement_trap.png", "replacement_trap.png", (0, 128, 1910, 1046)),
        "peek": crop("reports/figures/peeking_fpr.png", "peeking_fpr.png", (0, 150, 1910, 1046)),
        "cum1": crop(
            "reports/exp1/figures/ab_cumulative_effect.png", "exp1_cumulative.png", (0, 222, 1976, 1046)
        ),
        "lat1": crop("reports/exp1/figures/ab_latency.png", "exp1_latency.png", (0, 205, 1937, 1010)),
        "forest": crop(
            "reports/exp2/figures/ab_estimators_forest.png", "exp2_forest.png", (0, 128, 1912, 1046)
        ),
        "bandit": crop("reports/figures/bandit_regret.png", "bandit_regret.png", (0, 128, 1990, 1046)),
        "pop": crop(
            "reports/figures/population_uncertainty.png", "population_uncertainty.png", (0, 128, 1910, 1046)
        ),
        "g1_verdict": crop(g1, "grafana_exp1_verdict.png", (36, 98, 1576, 250)),
        "g2_verdict": crop(g2, "grafana_exp2_verdict.png", (36, 98, 1576, 250)),
        "g2_looks": splice(g2, "grafana_exp2_looks.png", 942, 1132, [(42, 170), (890, 1012), (1690, 1876)]),
        "g2_guard": crop(g2, "grafana_exp2_guardrails.png", (1578, 1206, 1880, 1312)),
        "g2_health": crop(g2, "grafana_exp2_health.png", (1270, 292, 1496, 550)),
    }


# ---- layout helpers --------------------------------------------------------------------------
def stats_col(d: Deck, s, x, y, w, items, *, step=1.52, value_size=30):
    """Stack of big numbers: (value, label, colour)."""
    for i, (value, label, color) in enumerate(items):
        top = y + In(step * i)
        d.text(s, value, x, top, w, In(0.58), size=value_size, color=color, bold=True)
        d.text(s, label, x, top + In(0.6), w, In(0.8), size=12, color=MUTED, line_spacing=1.05)


def figure_slide(d: Deck, title, kicker, notes, image, items, caption=None, *, img_w=8.55, value_size=30):
    """Assertion title, one figure on the left, two or three numbers on the right."""
    s = d.slide(title, notes, kicker)
    pic = d.image(s, image, MARGIN, CONTENT_TOP + In(0.05), w=In(img_w))
    col_x = MARGIN + In(img_w) + In(0.35)
    stats_col(d, s, col_x, CONTENT_TOP + In(0.1), SLIDE_W - MARGIN - col_x, items, value_size=value_size)
    if caption:
        d.caption(s, caption, MARGIN, pic.top + pic.height + In(0.12), In(img_w))
    return s


def heading(d: Deck, s, text, x, y, w):
    d.text(s, text.upper(), x, y, w, In(0.3), size=11, color=B_COL, bold=True, spacing=1.2)


# ---- speaker notes ---------------------------------------------------------------------------
NOTES = [
    # 1
    """[Abed] Good morning. We are Group 3: I am Abed, with Ghandi and Ghadi. Our project is P2, the A/B test of a new readmission model. We will tell you what happened when we ran one properly. The short version: the challenger won the experiment, we refused to ship it, we found out why it was slow, we fixed that without touching the model, and we ran a second, pre-registered experiment before promoting it. I take the problem and the design. Ghandi takes the two experiments. Ghadi takes the promotion, what else we learned, and the limits.""",
    # 2
    """[Abed] The call centre can phone fifteen percent of discharged patients, whatever the model. So both arms place the same number of calls, and the only thing that changes is who gets called. On the test split, {n_test} patients with a base rate of {base_test}, the champion, a logistic regression on six features, catches {rec_a} of the true readmissions in its top fifteen percent. The challenger, gradient boosting on all features, catches {rec_b}. We assume a call avoids a flagged readmission with probability {p_avoid}. Multiply the three factors on the right, taken from the validation split, and the expected effect is minus {eff_plan2} points. That is small, and it drives every design decision that follows.""",
    # 3
    """[Abed] This is the platform: one image for all Python services, on one laptop. Three decisions matter. First, assignment is a pure function of the salt and the user id, a sha256 hash, so the router does not need the log to route a returning patient. The log is there to verify stickiness. Second, the first exposure wins and is written once to SQLite, together with the shadow score of the other model. Third, if the assigned variant fails, the router returns the error. It never serves the champion instead, because that would move treated patients into control. The analyzer recomputes the statistics from the log and exports them as Prometheus gauges.""",
    # 4
    """[Abed] Before any traffic, the power analysis gave us a problem. Detecting minus {eff_plan2} points with 80 percent power needs {n80} patients per arm. At the real intake of about {intake} patients a year, that is {years} years. So the simulator has to draw test patients with replacement. The obvious implementation hashes the real patient id. Our A/A study shows what that does: at one million draws the naive z-test rejects {trap_fpr} of the time. A cluster-robust test restores {trap_cluster}, but its detectable effect plateaus at {trap_mde} points, about {trap_ratio} times too large. So the unit of randomisation is the virtual patient, patient number plus clone index: the hash by patient that the brief asks for, applied to the unit that is independent. We still report the cluster-robust interval as a check.""",
    # 5
    """[Abed] Everything on this slide was committed and tagged prereg-v1 before the first request, and the analysis code reads the same constants as the services. Two-sided alpha of 0.05. {n_plan} patients per arm over 28 simulated days: a minimum detectable effect of {mde} points at {mde_power} percent power needs {n_mde}, and the plan gives {power_plan} power for the expected effect. Four looks, at days 7, 14, 21 and 28, with O'Brien-Fleming boundaries from {b1} down to {b4}. Four guardrails: sample ratio, latency, capacity parity and sticky assignment. And the decision rule. Please keep rule 3 in mind: if the boundary is crossed in favour of B but a guardrail fails, we keep A, fix B and re-test.""",
    # 6
    """[Abed] Why four looks and not a daily check? We simulated {peek_reps} A/A experiments of our exact size. If we stop at the first day where p is below 0.05, the false-positive rate is not 5 percent, it is {peek_daily}. The four O'Brien-Fleming looks hold it at {obf_fpr} and keep {obf_power} power, against {fixed_power} for a single final look, and under the true effect they stop early in {obf_early} of the runs. The always-valid p-value allows daily looks at {av_fpr}, but its power falls to {av_power}. So the four looks decide, and the always-valid p-value is what we are allowed to read between looks. Ghandi will show you what the experiment said.""",
    # 7
    """[Ghandi] Thank you Abed. Experiment 1. 360,000 virtual patients, split {e1_na} against {e1_nb}, sample-ratio p-value {e1_srm2}. The readmission rate is {e1_ra} under A and {e1_rb} under B. The effect is minus {e1_eff2} points, with a 95 percent interval from minus {e1_lo2} to minus {e1_hi2}, and z equals {e1_z}. On the chart, the squares are the pre-registered looks. The first two do not cross. The third does: z of {e1_z3} against a boundary of {b3}. The simulator's ground truth, minus {truth2}, is inside the interval. On the primary metric the challenger wins. We still did not ship it.""",
    # 8
    """[Ghandi] The pre-registration has four guardrails, and one of them failed. Sample ratio, capacity parity, with {e1_fa1} against {e1_fb1} of patients flagged, and stickiness all passed. Latency did not. On the batch replay, the p95 of the challenger's calls was {e1_lb} milliseconds against {e1_la} for the champion. The difference is {e1_ld0} milliseconds, with a bootstrap interval from {e1_ldlo} to {e1_ldhi}, against a budget of {budget}. To be exact: the pre-registration names two latency measurements without saying which one decides, and on single requests B was inside the budget, at {r_p95_0r} milliseconds through the router. We applied the stricter reading. Rule 3 then applies as written: keep A, fix B, re-test. The model won and we still said no. The result is archived in reports/exp1.""",
    # 9
    """[Ghandi] Experiment 1 gave us a second finding, about our own platform. This is the Grafana verdict row at the end of experiment 1. It says Ship B. The offline report, on the same exposure log, said keep A. The cause: the live analyzer had its own decision logic. It used the always-valid p-value as a shortcut for the outcome, and it did not apply the guardrails. Two code paths, two decisions. The fix is structural. The rule now lives in one place, readmit_ab/stats, and both the analyzer and the offline analysis call it, with the pre-registered looks. Replayed on the log of experiment 1, the analyzer now answers Keep A, guardrail.""",
    # 10
    """[Ghandi] Then the latency itself. We profiled the challenger, and the trees were not the problem. The scikit-learn pipeline spends about 50 milliseconds per call on per-column input validation, whatever the batch size: about 50 milliseconds for one row, 57 for 512. So we left model version 2 untouched and changed only the serving path. At load time the service compiles a scorer from the fitted pipeline, with its own encoding and a direct call of the fitted trees. It then checks itself against the registered pipeline on a probe set, with a tolerance of ten to the minus twelve and identical flags, and falls back to the pipeline otherwise. On single requests, B's p95 went from {b_p95_0r} to {b_p95_1r} milliseconds.""",
    # 11
    """[Ghandi] The scores are unchanged, so re-analysing experiment 1 would prove nothing. Amendment 1, tagged prereg-v2 before any new traffic, defines an independent replication: new experiment id, new salt, new seeds, the same sample size, looks and rules, and it states that both latency measurements must pass. The result is the right-hand column. Effect minus {e2_eff2} points, interval minus {e2_lo2} to minus {e2_hi2}, boundary crossed again at look 3. Sample-ratio p-value {e2_srm2}, no sticky violation, no serving error. The batch p95 difference is {e2_ld0} milliseconds instead of {e1_ld0}, and single requests through the router take {r_p95_1r} milliseconds at p95. Every guardrail holds. Rule 2: ship B.""",
    # 12
    """[Ghandi] And this is the dashboard at the end of experiment 2, with the corrected analyzer. The verdict row says Ship B, with the effect and its interval. Below it is the panel we added: the four pre-registered looks, z against the boundary, so the viewer sees which evidence decided. Look 3: {e2_z3} against {b3}. Next to it, the guardrail tiles for latency and capacity, the sample-ratio statistic and zero sticky violations. The point is not that the dashboard is green. The point is that it can no longer disagree with the report, because both call the same code. We will show it live in the demo. Ghadi continues with the promotion.""",
    # 13
    """[Ghadi] Thank you Ghandi. Both variant services follow registry aliases and poll them. So promoting B is one pointer move: the champion alias goes from version 1 to version 2. The champion service picked up version 2 and swapped it in, with no restart and no rebuild. The command is guarded: it reads decision.json and refuses unless the recorded decision is ship B for the experiment the stack is configured for. It stores the previous champion version as a tag, so rollback is the same command with one flag. Seven alert rules watch the experiment itself, starting with sample-ratio mismatch and sticky violations, and each one has a runbook entry.""",
    # 14
    """[Ghadi] Three things we learned beyond the decision. First, sensitivity. Because the router logs the shadow score, we know which patients the two models flag differently. That is {trig_share} of patients, and they are the only ones whose outcome can differ between the arms. Analysing them alone and scaling back gives minus {trig_eff2} points with a half-width of {trig_hw}, against {naive_hw} for the primary test. That is {trig_x} times fewer patients for the same precision. CUPED on the champion score gains almost nothing, because that score correlates only {cuped_rho} with the outcome. All five estimators cover the ground truth. The triggered estimate was pre-registered as secondary, so it informs and does not decide.""",
    # 15
    """[Ghadi] Second, the bonus: a Thompson-sampling bandit on the same simulator, over {bd_days} days and {bd_n} patients, with outcomes arriving {bd_delay} days late. Regret is counted in extra readmissions compared with always serving B. A permanent 50/50 split costs {bd_fixed}. A 28-day test followed by a commit costs {bd_etc}. Thompson sampling costs {bd_ts}, and it ended on the wrong arm in none of {bd_reps} runs. So for patients the bandit is cheaper. We still ran the fixed design, because a pre-registered test gives a clean interval and a guardrail verdict, while adaptive allocation needs inverse-propensity estimates. The router logs the propensity for that purpose.""",
    # 16
    """[Ghadi] Third, what this work does not show. The outcome is simulated. The {p_avoid} efficacy of a call is our assumption, so the platform and the statistics are real, but the clinical effect is not evidence. Virtual patients buy power for the simulated population only: the {n_test} real patients pin the effect to plus or minus {pop_hw} points, and beyond about 600,000 per arm the replay would be more precise than the population it replays. Batch latency is a proxy, the router is a single Python worker with a single SQLite writer, and the fast path relies on scikit-learn internals, which is why it checks itself at load time. Both models are weak rankers, and we ran no fairness audit.""",
    # 17
    """[Ghadi] To conclude. The decision is ship B: {ben} readmissions prevented per 10,000 discharges, with an interval from {ben_lo} to {ben_hi}, about {usd_round} dollars under a cost assumption of {cost_readm} dollars per readmission. Three things we would keep for any model release. One, write the decision rule before the traffic, including what happens when the metric wins and a guardrail loses. Two, one rule, one function: the dashboard and the report must share the code that decides. Three, when a guardrail fails, find the cause and replicate; do not re-analyse. Everything is in the repository, with the two pre-registration tags. Thank you. We are happy to take your questions.""",
    # 18
    """[Ghadi] Backup slide, for questions only. It maps each requirement of the P2 brief to the place in the repository that answers it: the split by patient, the offline check, sticky randomisation with the exposure log, the simulated outcome, the experiment design written before launch, the z-test with its interval, the sample-ratio check, the peeking simulation, the bandit bonus, and the deliverables. Every experimental result in this deck is read from the JSON result files by the script that builds it.""",
]
NOTES = [n.format(**V) for n in NOTES]


# ---- slides ----------------------------------------------------------------------------------
def build() -> Deck:
    A = make_assets()
    d = Deck(FOOTER)
    notes = iter(NOTES)

    # 1 ---- title -----------------------------------------------------------------------------
    s = d.blank(next(notes))
    d.box(s, 0, 0, In(0.32), SLIDE_H, fill=B_COL, shape=1)
    d.text(
        s,
        "MLOPS  ·  PROJECT P2  ·  USJ ESIB  ·  FALL 2026",
        In(0.95),
        In(0.85),
        In(11),
        In(0.3),
        size=12,
        color=B_COL,
        bold=True,
        spacing=1.5,
    )
    d.text(
        s,
        "The challenger won the A/B test twice.\nWe shipped it once.",
        In(0.95),
        In(1.35),
        In(11.5),
        In(1.9),
        size=40,
        color=INK,
        bold=True,
        line_spacing=1.05,
    )
    d.text(
        s,
        "An A/B testing platform for a 30-day readmission model: pre-registration, a guardrail veto, "
        "a root cause, and a confirmatory replication.",
        In(0.95),
        In(3.3),
        In(10.6),
        In(0.9),
        size=18,
        color=MUTED,
        line_spacing=1.1,
    )
    tiles = [
        (
            f"{V['e2_eff']} pt",
            f"effect B - A on the readmission rate, confirmatory run (95% CI {V['e2_lo']} to {V['e2_hi']})",
            B_COL,
        ),
        (
            f"{V['e1_ld0']} → {V['e2_ld0']} ms",
            f"p95 latency gap B - A on batch replay, before and after the "
            f"serving fix (budget {V['budget']} ms)",
            ACCENT,
        ),
        (
            "2 × 360,000",  # noqa: RUF001
            "virtual patients: one experiment that said no, one pre-registered replication that said ship",
            A_COL,
        ),
    ]
    for i, (value, label, color) in enumerate(tiles):
        x = In(0.95) + In(3.95) * i
        d.box(s, x, In(4.45), In(0.06), In(1.25), fill=color, shape=1)
        d.text(s, value, x + In(0.2), In(4.4), In(3.5), In(0.6), size=28, color=color, bold=True)
        d.text(s, label, x + In(0.2), In(5.0), In(3.45), In(0.8), size=12, color=MUTED, line_spacing=1.05)
    d.line(s, In(0.95), In(6.1), In(12.73), In(6.1))
    d.text(
        s,
        [[("Group 3   ", {"bold": True}), "Abed El Rahmane Jaafir  ·  Ghandi Mahmoud  ·  Ghadi El Basha"]],
        In(0.95),
        In(6.25),
        In(8.2),
        In(0.3),
        size=14,
        color=INK,
    )
    d.text(
        s,
        "Machine Learning Operations  ·  Dr Antoine Samaha",
        In(0.95),
        In(6.62),
        In(8.2),
        In(0.3),
        size=12,
        color=MUTED,
    )
    d.text(
        s,
        REPO_URL,
        In(8.2),
        In(6.27),
        In(4.53),
        In(0.3),
        size=12,
        color=B_COL,
        font=MONO,
        align=PP_ALIGN.RIGHT,
    )

    # 2 ---- decision problem ------------------------------------------------------------------
    s = d.slide(
        "At a fixed 15% call capacity, the better ranking is worth about 0.3 points of readmission rate",
        next(notes),
        "1 · The decision problem",
    )
    tw = In(7.35)
    heading(
        d,
        s,
        f"Offline check on the test split ({V['n_test']} patients, base rate {V['base_test']})",
        MARGIN,
        CONTENT_TOP,
        tw,
    )
    rows = [
        ["", "A  champion (v1)", "B  challenger (v2)"],
        ["Model", "logistic regression, 6 features", "HistGradientBoosting, all features"],
        ["AUC (95% CI)", f"{V['auc_a']}  ({V['auc_a_ci']})", f"{V['auc_b']}  ({V['auc_b_ci']})"],
        ["Recall in the top 15%", V["rec_a"], V["rec_b"]],
        ["Precision in the top 15%", V["prec_a"], V["prec_b"]],
        ["Flag threshold", V["thr_a"], V["thr_b"]],
    ]
    end = d.table(
        s,
        MARGIN,
        CONTENT_TOP + In(0.4),
        tw,
        rows,
        [2.2, 2.55, 2.6],
        size=12,
        row_h=0.46,
        bold_first_col=True,
        highlight_rows=(3,),
    )
    d.caption(
        s,
        f"UCI Diabetes 130-US hospitals: {V['n_total']} patients after cleaning (first encounter, deaths "
        f"and hospice excluded), split by patient {V['n_train']} / {V['n_val']} / {V['n_test']}. "
        "Each model flags above its own 85th validation percentile, so both arms place the same number "
        "of calls.",
        MARGIN,
        end + In(0.2),
        tw,
        h=In(0.9),
    )
    # the effect as a product of three factors (planning inputs, validation split)
    fx, fw = In(8.45), In(4.28)
    heading(d, s, "Expected effect, planned on validation", fx, CONTENT_TOP, fw)
    factors = [
        (
            V["p_avoid"],
            "a call avoids a flagged true readmission\n(assumption of the simulated outcome)",
            ACCENT_WASH,
        ),
        (V["base_val"], "30-day readmission base rate", WASH),
        (V["gap_val"], "recall gap B - A at 15% capacity", WASH),
    ]
    y = CONTENT_TOP + In(0.4)
    for i, (value, label, fill) in enumerate(factors):
        d.box(s, fx, y, fw, In(0.82), fill=fill)
        d.text(
            s,
            value,
            fx + In(0.2),
            y,
            In(1.3),
            In(0.82),
            size=22,
            color=INK,
            bold=True,
            anchor=MSO_ANCHOR.MIDDLE,
        )
        d.text(
            s,
            label,
            fx + In(1.55),
            y,
            fw - In(1.7),
            In(0.82),
            size=11,
            color=MUTED,
            anchor=MSO_ANCHOR.MIDDLE,
            line_spacing=1.05,
        )
        y += In(0.82)
        sign = "×" if i < 2 else "="  # noqa: RUF001
        d.text(s, sign, fx, y - In(0.02), fw, In(0.3), size=16, color=MUTED, bold=True, align=PP_ALIGN.CENTER)
        y += In(0.28)
    d.box(s, fx, y, fw, In(0.95), fill=B_COL)
    d.text(
        s,
        f"-{V['eff_plan'].lstrip('-')} pt",
        fx + In(0.2),
        y,
        In(1.75),
        In(0.95),
        size=24,
        color=PAPER,
        bold=True,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    d.text(
        s,
        "expected effect on the readmission rate (3.6% relative)",
        fx + In(1.95),
        y,
        fw - In(2.1),
        In(0.95),
        size=11,
        color=PAPER,
        anchor=MSO_ANCHOR.MIDDLE,
        line_spacing=1.05,
    )

    # 3 ---- architecture ----------------------------------------------------------------------
    s = d.slide(
        "Assignment is a pure hash, the first exposure wins, and a failing arm never falls back "
        "to the champion",
        next(notes),
        "2 · Platform",
    )
    n = d.node
    y_top, y_bot = In(2.75), In(5.05)
    n(
        s,
        In(0.6),
        y_top,
        In(2.05),
        In(1.05),
        "simulator",
        "virtual patients\n<patient_nbr>:<clone>\ndelayed outcomes",
    )
    n(
        s,
        In(3.35),
        y_top,
        In(2.4),
        In(1.05),
        "router (FastAPI)",
        "sha256(salt : user_id), sticky\nfirst exposure wins\nno fallback to A",
        fill=B_WASH,
        line=B_COL,
    )
    n(
        s,
        In(6.5),
        In(2.1),
        In(2.3),
        In(0.95),
        "variant-a",
        "models:/readmission@champion",
        fill=WASH,
        line=A_COL,
    )
    n(
        s,
        In(6.5),
        In(3.5),
        In(2.3),
        In(0.95),
        "variant-b",
        "models:/readmission@challenger",
        fill=WASH,
        line=B_COL,
    )
    n(
        s,
        In(9.75),
        y_top,
        In(2.6),
        In(1.05),
        "MLflow registry",
        "readmission v1, v2\naliases champion / challenger",
    )
    n(s, In(9.75), In(1.6), In(2.6), In(0.7), "trainer", "fit A and B, offline gate")
    n(
        s,
        In(3.35),
        y_bot,
        In(2.4),
        In(1.0),
        "exposure.db (SQLite)",
        "one row per patient\nscore, flag, shadow score, latency",
    )
    n(s, In(6.5), y_bot, In(2.3), In(1.0), "analyzer", "SRM, z-test, looks, guardrails\nexported as gauges")
    n(s, In(9.45), y_bot, In(1.4), In(1.0), "Prometheus", "7 alert rules")
    n(s, In(11.3), y_bot, In(1.43), In(1.0), "Grafana", "A and B\nside by side")
    n(s, In(0.6), y_bot, In(2.05), In(1.0), "offline studies", "reports/results\nreports/figures")
    a = d.arrow
    a(s, In(2.65), In(3.275), In(3.35), In(3.275))
    a(s, In(5.75), In(3.1), In(6.5), In(2.6), color=A_COL)
    a(s, In(5.75), In(3.45), In(6.5), In(3.95), color=B_COL)
    a(s, In(9.75), In(3.1), In(8.8), In(2.6))
    a(s, In(9.75), In(3.45), In(8.8), In(3.95))
    a(s, In(11.05), In(2.3), In(11.05), In(2.75))
    a(s, In(4.55), In(3.8), In(4.55), In(5.05))
    a(s, In(5.75), In(5.55), In(6.5), In(5.55))
    a(s, In(8.8), In(5.55), In(9.45), In(5.55))
    a(s, In(10.85), In(5.55), In(11.3), In(5.55))
    a(s, In(3.35), In(5.55), In(2.65), In(5.55))
    lab = dict(size=9, color=MUTED)
    d.text(
        s, "POST /predict\nPOST /outcome", In(0.6), In(3.87), In(2.05), In(0.4), align=PP_ALIGN.CENTER, **lab
    )
    d.text(
        s, "assigned arm\n+ shadow score", In(5.35), In(4.0), In(1.3), In(0.4), align=PP_ALIGN.CENTER, **lab
    )
    d.text(s, "poll alias,\nhot swap", In(8.85), In(3.12), In(0.95), In(0.4), align=PP_ALIGN.CENTER, **lab)
    d.text(s, "read-only", In(5.75), In(5.25), In(0.75), In(0.25), align=PP_ALIGN.CENTER, **lab)
    d.text(
        s,
        "One image for all Python services  ·  docker compose, CPU only  ·  every metric carries a variant label",
        MARGIN,
        In(6.4),
        CONTENT_W,
        In(0.3),
        size=12,
        color=MUTED,
        align=PP_ALIGN.CENTER,
    )

    # 4 ---- two design traps ------------------------------------------------------------------
    s = d.slide(
        f"At the real intake the test takes {V['years']} years, and the obvious replay shortcut gives "
        f"{V['trap_fpr']} false positives",
        next(notes),
        "3 · Two traps found before any traffic",
    )
    stats_col(
        d,
        s,
        MARGIN,
        CONTENT_TOP + In(0.1),
        In(3.3),
        [
            (V["n80"], f"patients per arm to detect {V['eff_plan']} pt with 80% power", INK),
            (
                f"{V['years']} years",
                f"of intake at {V['intake']} patients a year: the simulator must draw the "
                f"{V['n_test']} test patients with replacement",
                A_COL,
            ),
            (
                V["trap_fpr"],
                f"false positives of the naive z-test at n = {V['trap_n']} when the real "
                f"patient id is hashed (A/A, {V['trap_reps']} runs)",
                BAD,
            ),
        ],
    )
    pic = d.image(s, A["trap"], In(4.15), CONTENT_TOP + In(0.05), w=In(8.58))
    d.caption(
        s,
        f"Decision: the unit of randomisation is the virtual patient <patient_nbr>:<clone>. A cluster-robust "
        f"interval on the real patient is reported as a check: it restores {V['trap_cluster']}, but its "
        f"detectable effect plateaus at {V['trap_mde']} pt.",
        In(4.15),
        pic.top + pic.height + In(0.12),
        In(8.58),
        color=INK,
        size=12,
        h=In(0.75),
    )

    # 5 ---- pre-registration ------------------------------------------------------------------
    s = d.slide(
        "Every rule that could change the answer was fixed and tagged before the first request",
        next(notes),
        "4 · Pre-registration (git tag prereg-v1)",
    )
    c1, c2, c3 = MARGIN, In(4.55), In(8.3)
    heading(d, s, "Design", c1, CONTENT_TOP, In(3.6))
    d.table(
        s,
        c1,
        CONTENT_TOP + In(0.35),
        In(3.65),
        [
            ["Test", "two-sided, alpha 0.05"],
            ["Expected effect", f"{V['eff_plan']} pt"],
            ["Needed, 80% power", f"{V['n80']} per arm"],
            [f"MDE {V['mde']} pt, {V['mde_power']}%", f"{V['n_mde']} per arm"],
            ["Planned", f"{V['n_plan']} per arm"],
            ["Duration", "28 simulated days"],
            ["Power at plan", f"{V['power_plan']} (expected effect)"],
        ],
        [1.75, 1.9],
        header=False,
        size=12,
        row_h=0.37,
        bold_first_col=True,
    )
    heading(d, s, "Four looks, O'Brien-Fleming", c2, CONTENT_TOP, In(3.5))
    looks = [["Look", "Day", "Info.", "|z| to cross"]] + [
        [
            str(k["look"]),
            str(k["day_index"]),
            f"{k['information_fraction'] * 100:.0f}%",
            f"{k['boundary_z']:.2f}",
        ]
        for k in E2["sequential"]["looks"]
    ]
    d.table(s, c2, CONTENT_TOP + In(0.35), In(3.45), looks, [0.7, 0.7, 1.15, 1.1], size=12, row_h=0.37)
    d.caption(
        s,
        "Between looks only the always-valid p-value may be read as evidence.",
        c2,
        CONTENT_TOP + In(2.3),
        In(3.45),
    )
    heading(d, s, "Guardrails: any failure blocks shipping", c3, CONTENT_TOP, In(4.4))
    d.table(
        s,
        c3,
        CONTENT_TOP + In(0.35),
        In(4.43),
        [
            ["Sample ratio", "chi-square p < 0.001: invalid"],
            [
                "Latency",
                f"single requests: p95(B) ≤ {V['budget']} ms\nbatch replay: p95(B) - p95(A) ≤ {V['budget']} ms",
            ],
            ["Capacity parity", "flag rates of A and B within 1.5 pt"],
            ["Sticky assignment", "0 patients in two arms"],
        ],
        [1.6, 2.83],
        header=False,
        size=11,
        row_h=0.52,
        bold_first_col=True,
    )
    heading(d, s, "Decision rule", MARGIN, In(4.62), CONTENT_W)
    rules = [
        ("1", "Sample-ratio mismatch", "discard, restart with a new salt", WASH, INK),
        ("2", "Crossed for B, all guardrails hold", "promote B", B_WASH, INK),
        ("3", "Crossed for B, a guardrail fails", "keep A, fix B, re-test", ACCENT_WASH, INK),
        ("4", "Day 28 without crossing", "keep A", WASH, INK),
        ("5", "Crossed for A", "keep A and stop", WASH, INK),
    ]
    rw, gap = In(2.3), In(0.1575)
    for i, (num, cond, act, fill, col) in enumerate(rules):
        x = MARGIN + (rw + gap) * i
        d.box(s, x, In(4.98), rw, In(1.45), fill=fill, line=ACCENT if num == "3" else None)
        d.text(s, num, x + In(0.15), In(5.05), In(0.4), In(0.4), size=18, color=B_COL, bold=True)
        d.text(s, cond, x + In(0.15), In(5.45), rw - In(0.3), In(0.5), size=11, color=MUTED, line_spacing=1.0)
        d.text(
            s,
            act,
            x + In(0.15),
            In(5.93),
            rw - In(0.3),
            In(0.45),
            size=12,
            color=col,
            bold=True,
            line_spacing=1.0,
        )

    # 6 ---- peeking ---------------------------------------------------------------------------
    figure_slide(
        d,
        f"Four O'Brien-Fleming looks hold false positives at {V['obf_fpr']}; stopping at the first "
        f"significant day gives {V['peek_daily']}",
        "5 · Why four looks",
        next(notes),
        A["peek"],
        [
            (V["peek_daily"], "false positives when stopping at the first day with p < 0.05", BAD),
            (
                V["obf_fpr"],
                f"with four O'Brien-Fleming looks; power {V['obf_power']} against "
                f"{V['fixed_power']} for a single final look",
                B_COL,
            ),
            (
                V["av_fpr"],
                f"with the always-valid p-value at daily looks, but power falls to {V['av_power']}",
                ACCENT,
            ),
        ],
        f"{V['peek_reps']} simulated A/A experiments of 360,000 patients over 28 days; power under the true "
        f"effect of {V['truth']} pt.",
    )

    # 7 ---- experiment 1 ----------------------------------------------------------------------
    figure_slide(
        d,
        f"Experiment 1: B lowers readmissions by {V['e1_eff2']} pt (95% CI {V['e1_hi2']} to {V['e1_lo2']}), "
        "boundary crossed at look 3",
        "6 · Experiment 1, readmit-ab-2026-12",
        next(notes),
        A["cum1"],
        [
            (
                f"{V['e1_eff']} pt",
                f"B - A, 95% CI {V['e1_lo']} to {V['e1_hi']}; z = {V['e1_z']}, p = {V['e1_p']}",
                B_COL,
            ),
            (
                f"{V['e1_ra']} / {V['e1_rb']}",
                f"readmission rate A / B: {V['e1_xa']} of {V['e1_na']} against {V['e1_xb']} of {V['e1_nb']}",
                INK,
            ),
            (
                f"z = {V['e1_z3']}",
                f"at look 3 against a boundary of {V['b3']}; z at the four looks: {looks_z(E1)}",
                A_COL,
            ),
        ],
        f"Squares: the four pre-registered looks (red = boundary crossed). Sample-ratio p = {V['e1_srm']}. "
        "Intention to treat, 360,000 virtual patients.",
        value_size=28,
    )

    # 8 ---- the guardrail said no -------------------------------------------------------------
    s = d.slide(
        "The challenger won the experiment and we still kept the champion",
        next(notes),
        "7 · Experiment 1, guardrails",
    )
    pic = d.image(s, A["lat1"], MARGIN, CONTENT_TOP + In(0.05), w=In(7.9))
    d.caption(
        s,
        f"Batch replay, latency of the assigned variant's own call, measured by the router. "
        f"Bootstrap 95% CI of the p95 difference: {V['e1_ldlo']} to {V['e1_ldhi']} ms. "
        f"On single requests B was within budget (p95 {V['r_p95_0']} ms through the router); the "
        "pre-registration named both measurements without saying which decides, and the stricter "
        "reading was applied.",
        MARGIN,
        pic.top + pic.height + In(0.1),
        In(7.9),
        h=In(0.95),
    )
    cx, cw = In(8.85), In(3.88)
    d.text(s, f"+{V['e1_ld']} ms", cx, CONTENT_TOP + In(0.05), cw, In(0.6), size=32, color=BAD, bold=True)
    d.text(
        s,
        f"p95(B) - p95(A) on batch calls, against a pre-registered budget of {V['budget']} ms",
        cx,
        CONTENT_TOP + In(0.68),
        cw,
        In(0.5),
        size=12,
        color=MUTED,
        line_spacing=1.05,
    )
    checks = [
        ("Sample ratio", f"p = {V['e1_srm']}", True),
        ("Capacity parity", f"{V['e1_fa']} / {V['e1_fb']}", True),
        ("Sticky assignment", "0 violations", True),
        ("Latency", f"{V['e1_lb']} vs {V['e1_la']} ms", False),
    ]
    y = CONTENT_TOP + In(1.45)
    for name, val, ok in checks:
        d.box(s, cx, y, cw, In(0.46), fill=WASH if ok else BAD_WASH)
        d.text(
            s,
            name,
            cx + In(0.15),
            y,
            In(1.6),
            In(0.46),
            size=12,
            color=INK,
            bold=True,
            anchor=MSO_ANCHOR.MIDDLE,
        )
        d.text(s, val, cx + In(1.7), y, In(1.45), In(0.46), size=11, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        d.text(
            s,
            "pass" if ok else "FAIL",
            cx + cw - In(0.75),
            y,
            In(0.6),
            In(0.46),
            size=12,
            color=B_COL if ok else BAD,
            bold=True,
            anchor=MSO_ANCHOR.MIDDLE,
            align=PP_ALIGN.RIGHT,
        )
        y += In(0.52)
    y += In(0.12)
    d.box(s, cx, y, cw, In(1.2), fill=ACCENT_WASH, line=ACCENT)
    d.text(
        s,
        "Pre-registered rule 3",
        cx + In(0.2),
        y + In(0.12),
        cw - In(0.4),
        In(0.3),
        size=12,
        color=MUTED,
        bold=True,
    )
    d.text(
        s,
        "Keep A, fix B, re-test.",
        cx + In(0.2),
        y + In(0.45),
        cw - In(0.4),
        In(0.6),
        size=20,
        color=INK,
        bold=True,
    )

    # 9 ---- dashboard vs report ---------------------------------------------------------------
    s = d.slide(
        "The live dashboard said Ship B while the report said keep A: two code paths gave two decisions",
        next(notes),
        "8 · A bug in our own platform",
    )
    pic = d.image(s, A["g1_verdict"], MARGIN, CONTENT_TOP + In(0.05), w=In(10.1))
    d.caption(
        s,
        "Grafana verdict row at the end of experiment 1, produced by the OLD analyzer. Shown only as "
        "evidence of the bug: the offline analysis of the same exposure log said keep A.",
        MARGIN,
        pic.top + pic.height + In(0.08),
        In(10.1),
        color=BAD,
    )
    d.box(s, In(10.9), pic.top, In(1.83), pic.height, fill=BAD_WASH, line=BAD)
    d.text(
        s,
        ["Report, same log", [("Keep A", {"size": 20, "color": BAD, "bold": True})], "latency guardrail"],
        In(10.9),
        pic.top,
        In(1.83),
        pic.height,
        size=11,
        color=INK,
        align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    top = In(3.6)
    half = In(5.9)
    heading(d, s, "Before: two implementations of the decision", MARGIN, top, half)
    heading(d, s, "After: one rule, one function", In(6.83), top, half)
    d.line(s, In(6.6), top, In(6.6), In(6.55))
    # before
    bw = In(3.75)
    for i, (title, sub, verdict, col) in enumerate(
        [
            ("live analyzer", "always-valid p as a shortcut\nno guardrails applied", "Ship B", BAD),
            ("offline analysis", "O'Brien-Fleming looks\nthen the four guardrails", "Keep A", A_COL),
        ]
    ):
        y = top + In(0.45) + In(1.3) * i
        d.node(s, MARGIN, y, bw, In(1.05), title, sub)
        d.arrow(s, MARGIN + bw, y + In(0.525), MARGIN + bw + In(0.45), y + In(0.525))
        d.chip(s, MARGIN + bw + In(0.5), y + In(0.3), In(1.35), In(0.45), verdict, fill=col)
    # after
    ax = In(6.83)
    d.node(s, ax, top + In(0.45), In(1.75), In(1.05), "live analyzer", "every 5 s,\nfrom the log")
    d.node(s, ax, top + In(1.75), In(1.75), In(1.05), "offline analysis", "report,\ndecision.json")
    d.node(
        s,
        ax + In(2.2),
        top + In(1.0),
        In(1.95),
        In(1.25),
        "readmit_ab/stats",
        "pre-registered looks\n+ guardrails,\none decision",
        fill=B_WASH,
        line=B_COL,
    )
    d.arrow(s, ax + In(1.75), top + In(0.975), ax + In(2.2), top + In(1.4))
    d.arrow(s, ax + In(1.75), top + In(2.275), ax + In(2.2), top + In(1.85))
    d.arrow(s, ax + In(4.15), top + In(1.625), ax + In(4.5), top + In(1.625))
    d.chip(s, ax + In(4.55), top + In(1.4), In(1.35), In(0.45), "Keep A", fill=A_COL)
    d.text(
        s,
        "replay of the\nexperiment 1 log:\nKeep A - guardrail",
        ax + In(4.3),
        top + In(1.95),
        In(1.6),
        In(0.7),
        size=10,
        color=MUTED,
        align=PP_ALIGN.CENTER,
        line_spacing=1.0,
    )

    # 10 ---- root cause and fast path ---------------------------------------------------------
    s = d.slide(
        "The latency came from input validation, not from the model: an exact fast path cut B's p95 "
        f"from {V['b_p95_0r']} to {V['b_p95_1r']} ms",
        next(notes),
        "9 · Root cause and fix",
    )
    lw = In(5.75)
    d.card(
        s,
        MARGIN,
        CONTENT_TOP + In(0.05),
        lw,
        In(1.45),
        "Root cause: a fixed cost per call",
        "The scikit-learn pipeline of B spends about 50 ms per call on per-column input validation, "
        "whatever the batch size: about 50 ms for 1 row, 57 ms for 512 rows.",
        accent=BAD,
    )
    d.card(
        s,
        MARGIN,
        CONTENT_TOP + In(1.7),
        lw,
        In(2.5),
        "Fix: an exact scorer, model v2 untouched",
        [
            "- Compiled at load time from the fitted pipeline: own encoding, direct call of the fitted trees",
            "- Self-check against the registered pipeline on a probe set: every known category, unseen "
            "categories, NaN, +/-inf",
            "- Accepted only within 1e-12 with identical flags; otherwise the service falls back to the pipeline",
        ],
        accent=B_COL,
        body_size=12,
    )
    d.caption(
        s,
        "Earlier throughput fixes: micro-batching of concurrent requests; a missing optional dependency "
        "(sniffio) cost about 8 ms per request.",
        MARGIN,
        CONTENT_TOP + In(4.35),
        lw,
    )
    rx, rw_ = In(6.75), In(5.98)
    heading(
        d, s, f"Single requests, concurrency 1 ({V['bench_n']} requests)", rx, CONTENT_TOP + In(0.05), rw_
    )
    brow = [
        ["", "Before", "After"],
        ["variant B, p50", f"{V['b_p50_0']} ms", f"{V['b_p50_1']} ms"],
        ["variant B, p95", f"{V['b_p95_0']} ms", f"{V['b_p95_1']} ms"],
        ["variant A, p95", f"{V['a_p95_0']} ms", f"{V['a_p95_1']} ms"],
        ["through the router, p50", f"{V['r_p50_0']} ms", f"{V['r_p50_1']} ms"],
        ["through the router, p95", f"{V['r_p95_0']} ms", f"{V['r_p95_1']} ms"],
    ]
    end = d.table(
        s,
        rx,
        CONTENT_TOP + In(0.42),
        rw_,
        brow,
        [2.8, 1.55, 1.55],
        size=13,
        row_h=0.5,
        bold_first_col=True,
        highlight_rows=(2,),
        align=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
    )
    d.caption(
        s,
        "The router scores both models on every request (shadow scoring), so its latency includes the "
        "slower one. Scores verified bit-identical to the registered pipeline on all "
        f"{V['n_test']} test rows.",
        rx,
        end + In(0.15),
        rw_,
        h=In(0.8),
    )

    # 11 ---- confirmatory experiment ----------------------------------------------------------
    s = d.slide(
        "The pre-registered replication reproduced the effect and passed every guardrail: ship B",
        next(notes),
        "10 · Confirmatory experiment, readmit-ab-2026-12b",
    )
    d.box(s, MARGIN, CONTENT_TOP, CONTENT_W, In(0.5), fill=ACCENT_WASH)
    d.text(
        s,
        [
            [
                ("Amendment 1, tag prereg-v2, committed before the confirmatory traffic:  ", {"bold": True}),
                "independent replication with a new salt and new seeds; sample size, looks and rules unchanged; "
                "both latency measurements must pass.",
            ]
        ],
        MARGIN + In(0.15),
        CONTENT_TOP,
        CONTENT_W - In(0.3),
        In(0.5),
        size=11,
        color=INK,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    bad = {"color": BAD, "bold": True}
    good = {"color": B_COL, "bold": True}
    rows = [
        ["", "Experiment 1", "Experiment 2 (confirmatory)"],
        [
            "Salt, simulator seed, responder seed",
            f"salt-v1, {M1['args']['seed']}, {M1['args']['outcome_seed']}",
            f"salt-v2, {M2['args']['seed']}, {M2['args']['outcome_seed']}",
        ],
        [
            "Patients A / B (sample-ratio p)",
            f"{V['e1_na']} / {V['e1_nb']}  (p = {V['e1_srm']})",
            f"{V['e2_na']} / {V['e2_nb']}  (p = {V['e2_srm']})",
        ],
        ["Readmission rate A / B", f"{V['e1_ra']} / {V['e1_rb']}", f"{V['e2_ra']} / {V['e2_rb']}"],
        [
            "Effect B - A (95% CI)",
            f"{V['e1_eff']} pt  ({V['e1_lo']} to {V['e1_hi']})",
            f"{V['e2_eff']} pt  ({V['e2_lo']} to {V['e2_hi']})",
        ],
        ["z, p-value", f"{V['e1_z']},  {V['e1_p']}", f"{V['e2_z']},  {V['e2_p']}"],
        [
            "z at looks 1 to 4 (|z| to cross: " + ", ".join(f"{b:.2f}" for b in bounds) + ")",
            f"{looks_z(E1)}",
            f"{looks_z(E2)}",
        ],
        ["Flag rate A / B", f"{V['e1_fa']} / {V['e1_fb']}", f"{V['e2_fa']} / {V['e2_fb']}"],
        [
            f"Batch p95 B - A (budget {V['budget']} ms)",
            (f"+{V['e1_ld']} ms  FAIL", bad),
            (f"+{V['e2_ld']} ms  pass", good),
        ],
        [
            f"Single-request p95 via router (budget {V['budget']} ms)",
            f"{V['r_p95_0']} ms",
            f"{V['r_p95_1']} ms",
        ],
        [
            "Sticky violations, serving errors",
            f"{M1['sticky_violations']}, {M1['totals']['serving_errors']}",
            f"{V['sticky2']}, {V['errors2']}",
        ],
        ["Decision", ("Keep A (rule 3)", bad), ("Ship B (rule 2)", good)],
    ]
    d.table(
        s,
        MARGIN,
        CONTENT_TOP + In(0.65),
        CONTENT_W,
        rows,
        [4.6, 3.75, 3.78],
        size=12,
        row_h=0.365,
        bold_first_col=True,
        highlight_rows=(11,),
    )

    # 12 ---- final dashboard ------------------------------------------------------------------
    s = d.slide(
        "The final dashboard now reaches the report's verdict from the same looks and the same guardrails",
        next(notes),
        "11 · Grafana at the end of experiment 2",
    )
    pic = d.image(s, A["g2_verdict"], MARGIN, CONTENT_TOP + In(0.05), w=CONTENT_W)
    row_y = pic.top + pic.height + In(0.5)
    lab_y = row_y - In(0.32)
    looks_pic = d.image(s, A["g2_looks"], MARGIN, row_y, h=In(2.4))
    heading(d, s, "Pre-registered looks: z vs boundary", MARGIN, lab_y, In(4.6))
    gx = MARGIN + looks_pic.width + In(0.45)
    guard_pic = d.image(s, A["g2_guard"], gx, row_y, w=In(2.7))
    heading(d, s, "Guardrails", gx, lab_y, In(2.7))
    hx = gx + In(2.7) + In(0.4)
    d.image(s, A["g2_health"], hx, row_y, h=In(2.4))
    heading(d, s, "Validity", hx, lab_y, In(2.0))
    d.text(
        s,
        [
            [("Look 3 decides: ", {"bold": True}), f"z = {V['e2_z3']} against {V['b3']}."],
            "Both guardrails ok.",
            "The analyzer and the report call the same decision function.",
        ],
        gx,
        row_y + guard_pic.height + In(0.2),
        In(2.7),
        In(1.3),
        size=11,
        color=INK,
        line_spacing=1.05,
    )
    d.caption(
        s,
        "docs/img/grafana_exp2_dashboard.png, cropped; in the looks table the blank space between "
        "columns is removed.",
        MARGIN,
        row_y + In(2.55),
        CONTENT_W,
        size=10,
        h=In(0.3),
    )

    # 13 ---- promotion ------------------------------------------------------------------------
    s = d.slide(
        "Promotion is one alias move: the champion service swapped to v2 without restart, and "
        "rollback is one command",
        next(notes),
        "12 · Promotion, rollback, monitoring",
    )
    heading(d, s, "MLflow registered model: readmission", MARGIN, CONTENT_TOP, In(7))
    vx, vw = In(4.55), In(2.9)
    d.node(s, vx, In(2.05), vw, In(0.95), "version 1", "logistic regression, 6 features", line=A_COL)
    d.node(
        s,
        vx,
        In(3.7),
        vw,
        In(0.95),
        "version 2",
        "HistGradientBoosting, all features",
        fill=B_WASH,
        line=B_COL,
    )
    d.chip(s, In(0.9), In(2.9), In(1.75), In(0.5), "champion", fill=INK)
    d.chip(s, In(0.9), In(4.4), In(1.75), In(0.5), "challenger", fill=MUTED)
    d.arrow(s, In(2.65), In(3.05), vx, In(2.55), color=A_COL, width=1.25)
    d.arrow(s, In(2.65), In(3.25), vx, In(4.05), color=B_COL, width=3.0)
    d.arrow(s, In(2.65), In(4.65), vx, In(4.3), color=MUTED, width=1.5)
    d.text(s, "before", In(3.05), In(2.45), In(1.0), In(0.25), size=10, color=MUTED)
    d.text(s, "after promotion", In(2.72), In(3.72), In(1.3), In(0.25), size=10, color=B_COL, bold=True)
    d.box(s, MARGIN, In(5.2), In(6.85), In(1.2), fill=WASH)
    d.text(
        s,
        [
            [
                ("variant-a follows @champion: ", {"bold": True}),
                "it polled the alias and swapped v1 for v2 "
                "in memory. No container restart, no image rebuild.",
            ],
            [
                ("Tag previous_champion_version = 1 ", {"font": MONO, "size": 11}),
                "is what the rollback restores.",
            ],
        ],
        MARGIN + In(0.2),
        In(5.2),
        In(6.45),
        In(1.2),
        size=12,
        color=INK,
        anchor=MSO_ANCHOR.MIDDLE,
        line_spacing=1.08,
    )
    rx, rw_ = In(7.95), In(4.78)
    heading(d, s, "Guarded command", rx, CONTENT_TOP, rw_)
    d.code(
        s,
        rx,
        CONTENT_TOP + In(0.35),
        rw_,
        In(0.95),
        ["python -m readmit_ab.promote", "python -m readmit_ab.promote --rollback"],
        size=13,
    )
    d.text(
        s,
        [
            [
                ("Refuses to move the alias ", {"bold": True}),
                "unless reports/results/decision.json says "
                "ship_b for the experiment the stack is configured for.",
            ]
        ],
        rx,
        CONTENT_TOP + In(1.45),
        rw_,
        In(0.75),
        size=12,
        color=INK,
        line_spacing=1.08,
    )
    heading(d, s, "7 alert rules, one runbook entry each", rx, In(4.05), rw_)
    alerts = [
        "ABSampleRatioMismatch",
        "ABStickyViolation",
        "ABCapacityMismatch",
        "ABOutcomeFeedStalled",
        "ABLatencyGuardrail",
        "ABVariantErrors",
        "ABTargetDown",
    ]
    d.box(s, rx, In(4.4), rw_, In(2.0), fill=WASH)
    d.text(
        s,
        alerts[:4],
        rx + In(0.2),
        In(4.5),
        In(2.4),
        In(1.8),
        size=11,
        color=INK,
        font=MONO,
        line_spacing=1.35,
    )
    d.text(
        s,
        alerts[4:],
        rx + In(2.55),
        In(4.5),
        In(2.1),
        In(1.8),
        size=11,
        color=INK,
        font=MONO,
        line_spacing=1.35,
    )

    # 14 ---- triggered analysis ---------------------------------------------------------------
    figure_slide(
        d,
        f"The {V['trig_share']} of patients the two models flag differently carry the whole effect: "
        f"{V['trig_x']}x fewer patients needed",
        "13 · What else we learned: sensitivity",
        next(notes),
        A["forest"],
        [
            (
                f"±{V['trig_hw']} pt",
                f"half-width of the triggered estimate ({V['trig_eff']} pt, 95% CI "
                f"{V['trig_lo']} to {V['trig_hi']})",
                B_COL,
            ),
            (f"±{V['naive_hw']} pt", "half-width of the primary z-test on the same 360,000 patients", INK),
            (
                f"{V['trig_x']}x",
                f"variance reduction. CUPED on the champion score: {V['cuped_x']}x "
                f"(correlation with the outcome {V['cuped_rho']})",
                A_COL,
            ),
        ],
        f"Experiment 2. All five intervals cover the simulator's ground truth ({V['truth']} pt). Secondary "
        "analyses, pre-registered as reported and never used to decide.",
    )

    # 15 ---- bandit ---------------------------------------------------------------------------
    figure_slide(
        d,
        f"Thompson sampling costs {V['bd_ts']} extra readmissions over {V['bd_days']} days, against "
        f"{V['bd_etc']} for test-then-commit",
        "14 · What else we learned: the bandit",
        next(notes),
        A["bandit"],
        [
            (
                V["bd_ts"],
                f"extra readmissions with Thompson sampling, against always serving B ({V['bd_n']} patients)",
                B_COL,
            ),
            (
                V["bd_etc"],
                f"for a 28-day A/B test followed by a commit; {V['bd_fixed']} for a permanent 50/50 split",
                INK,
            ),
            (
                V["bd_ts_wrong"],
                f"of {V['bd_reps']} runs end on the wrong arm (test-then-commit: {V['bd_etc_wrong']})",
                A_COL,
            ),
        ],
        "Adaptive allocation needs inverse-propensity estimates; the exposure log stores the propensity. "
        "The fixed design was kept for the decision: clean interval, pre-registered guardrails.",
    )

    # 16 ---- limitations ----------------------------------------------------------------------
    s = d.slide(
        f"What this does not show: the clinical effect is an assumption, and replay cannot beat "
        f"{V['n_test']} real patients",
        next(notes),
        "15 · Limitations",
    )
    pic = d.image(s, A["pop"], MARGIN, CONTENT_TOP + In(0.05), w=In(6.0))
    d.caption(
        s,
        f"The {V['n_test']} real patients pin the effect to ±{V['pop_hw']} pt; the A/B interval at the "
        f"planned n is ±{V['pop_ab_hw']} pt. Beyond {V['pop_n']} per arm the replay would be more "
        "precise than the population it replays.",
        MARGIN,
        pic.top + pic.height + In(0.12),
        In(6.0),
        color=INK,
        size=12,
        h=In(0.9),
    )
    lim = [
        ["Limitation", "What it means"],
        ["Simulated outcome", f"the effect follows from p = {V['p_avoid']}; not clinical evidence"],
        ["Virtual patients", "power for the simulated population only"],
        ["Batch replay latency", "a proxy for production latency"],
        ["Shadow scoring is awaited", "client latency includes the slower model"],
        ["One router worker, SQLite", f"about {V['rps_lo']}-{V['rps_hi']} single requests/s, one writer"],
        ["Fast path", "relies on scikit-learn internals; self-checked at load"],
        ["Model quality", f"AUC {V['auc_a'][:4]} / {V['auc_b'][:4]}; subgroup effects, no fairness audit"],
    ]
    d.table(
        s,
        In(6.95),
        CONTENT_TOP + In(0.05),
        In(5.78),
        lim,
        [2.05, 3.73],
        size=11,
        row_h=0.56,
        bold_first_col=True,
    )

    # 17 ---- closing --------------------------------------------------------------------------
    s = d.slide(
        f"Decision: ship B. {V['ben']} fewer readmissions per 10,000 discharges (95% CI {V['ben_lo']} to "
        f"{V['ben_hi']}) under stated assumptions",
        next(notes),
        "16 · Decision and takeaways",
    )
    takes = [
        (
            "1",
            "Write the rule before the traffic",
            "Including the case where the metric wins and a guardrail loses. Rule 3 decided experiment 1.",
        ),
        (
            "2",
            "One rule, one function",
            "The dashboard and the report must call the same decision code, or they will disagree.",
        ),
        (
            "3",
            "A failed guardrail calls for a cause and a replication",
            "Not for a re-analysis: new salt, new seeds, amendment tagged before the traffic.",
        ),
    ]
    cw = In(3.9)
    for i, (num, head, body) in enumerate(takes):
        x = MARGIN + (cw + In(0.215)) * i
        d.box(s, x, CONTENT_TOP + In(0.05), cw, In(2.45), fill=WASH)
        d.text(
            s, num, x + In(0.25), CONTENT_TOP + In(0.15), In(0.6), In(0.6), size=30, color=B_COL, bold=True
        )
        d.text(
            s,
            head,
            x + In(0.25),
            CONTENT_TOP + In(0.82),
            cw - In(0.5),
            In(0.75),
            size=16,
            color=INK,
            bold=True,
            line_spacing=1.02,
        )
        d.text(
            s,
            body,
            x + In(0.25),
            CONTENT_TOP + In(1.55),
            cw - In(0.5),
            In(0.85),
            size=12,
            color=MUTED,
            line_spacing=1.08,
        )
    d.caption(
        s,
        f"{V['usd']} USD per 10,000 discharges (95% CI {thousands(D2['benefit']['observed']['value_usd_ci_low'])} to "
        f"{thousands(D2['benefit']['observed']['value_usd_ci_high'])}), assuming {V['cost_readm']} USD per readmission and "
        f"the same number of calls in both arms. The outcome is simulated (p = {V['p_avoid']}): the value "
        "illustrates the method, not a clinical result.",
        MARGIN,
        In(4.22),
        CONTENT_W,
        h=In(0.5),
    )
    d.box(s, MARGIN, In(4.95), CONTENT_W, In(1.55), fill=B_COL)
    d.text(
        s,
        "Questions",
        MARGIN + In(0.4),
        In(4.95),
        In(4.5),
        In(1.55),
        size=40,
        color=PAPER,
        bold=True,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    d.text(
        s,
        [
            [(REPO_URL, {"font": MONO, "size": 16, "bold": True})],
            "tags prereg-v1 and prereg-v2  ·  reports/exp1 and reports/exp2  ·  docs/experiment_design.md",
        ],
        In(5.2),
        In(4.95),
        In(7.3),
        In(1.55),
        size=12,
        color=PAPER,
        anchor=MSO_ANCHOR.MIDDLE,
        align=PP_ALIGN.RIGHT,
        line_spacing=1.2,
    )

    # 18 ---- backup ---------------------------------------------------------------------------
    s = d.slide(
        "Backup: where each requirement of the P2 brief is answered in the repository", next(notes), "Backup"
    )
    req = [
        ["Requirement of the brief", "Answer", "Where"],
        [
            "Split by patient, 70/15/15, fixed seed",
            f"{V['n_train']} / {V['n_val']} / {V['n_test']} patients, seed {SPLIT['seed']}",
            "data/processed/split_manifest.json",
        ],
        [
            "A and B registered and served, same image",
            "aliases @champion / @challenger, one image",
            "compose.yaml, src/readmit_ab/serving",
        ],
        [
            "Offline check that B ranks better",
            f"AUC {V['auc_a']} vs {V['auc_b']}; recall at 15% {V['rec_a']} vs {V['rec_b']}",
            "data/processed/offline_metrics.json",
        ],
        [
            "Sticky hash randomisation, exposure log",
            f"sha256(salt : user_id); {V['sticky2']} violations",
            "assignment.py, exposure_log.py",
        ],
        [
            "Enough traffic, drawn with replacement",
            f"{V['n_plan']} per arm; unit = virtual patient",
            "reports/results/replacement_trap.json",
        ],
        [
            "Simulated outcome, documented",
            f"flagged true readmission avoided with p = {V['p_avoid']}",
            "docs/simulated_outcome.md",
        ],
        [
            "Design before launch: metric, guardrail, power, duration",
            f"MDE {V['mde']} pt: {V['n_mde']} per arm; 28 days",
            "docs/experiment_design.md (tags)",
        ],
        [
            "Two-proportion z-test and CI",
            f"{V['e2_eff']} pt ({V['e2_lo']} to {V['e2_hi']})",
            "reports/exp2/results/ab_analysis.json",
        ],
        ["Sample-ratio mismatch check", f"p = {V['e1_srm']} and {V['e2_srm']}", "same file, validity.srm"],
        [
            "Peeking simulation",
            f"false positives {V['peek_daily']} against {V['obf_fpr']}",
            "reports/results/peeking.json",
        ],
        [
            "Bonus: Thompson-sampling bandit",
            f"regret {V['bd_ts']} against {V['bd_etc']}",
            "reports/results/bandit.json",
        ],
        [
            "Variant label on metrics, A and B side by side",
            "provisioned dashboard, 7 alert rules",
            "monitoring/, docs/img/",
        ],
        [
            "Report, Grafana screenshot, live demo",
            "decision and justification; make demo",
            "report/report.pdf, docs/img/, Makefile",
        ],
    ]
    d.table(
        s,
        MARGIN,
        CONTENT_TOP + In(0.05),
        CONTENT_W,
        req,
        [4.6, 4.2, 3.33],
        size=11,
        row_h=0.37,
        bold_first_col=True,
    )
    return d


# ---- outputs ---------------------------------------------------------------------------------
def titles(d: Deck) -> list[str]:
    out = []
    for i, slide in enumerate(d.prs.slides):
        texts = [
            sh.text_frame.text for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text.strip()
        ]
        # content slides: kicker first, then the title; the title slide: second text box
        out.append(texts[1].replace("\n", " ") if len(texts) > 1 else texts[0])
        if i == 0:
            out[0] = texts[1].replace("\n", " ")
    return out


BLOCK_CONTENT = {
    "[Abed]": "problem, platform, design constraints, pre-registration, peeking",
    "[Ghandi]": "experiment 1, guardrail failure, dashboard defect, root cause, confirmatory run, final dashboard",
    "[Ghadi]": "promotion, triggered analysis, bandit, limitations, decision (the last slide is a backup)",
}


def blocks() -> list[tuple[str, int, int, int]]:
    """Contiguous speaker blocks as (tag, first slide, last slide, words)."""
    out: list[list] = []
    for i, n in enumerate(NOTES, start=1):
        tag = n.split("]")[0] + "]"
        if out and out[-1][0] == tag:
            out[-1][2] = i
            out[-1][3] += len(n.split())
        else:
            out.append([tag, i, i, len(n.split())])
    return [tuple(b) for b in out]


def block_rows() -> list[str]:
    return [
        f"| {k} | {tag[1:-1]} | {a}-{b} | {w} | {BLOCK_CONTENT[tag]} |"
        for k, (tag, a, b, w) in enumerate(blocks(), start=1)
    ]


def write_script(d: Deck) -> int:
    ts = titles(d)
    total = sum(len(re.findall(r"\S+", n)) for n in NOTES)
    lines = [
        "# Speaker script",
        "",
        "Readmission A/B test, Group 3 (Abed El Rahmane Jaafir, Ghandi Mahmoud, Ghadi El Basha).",
        "The text below is identical to the speaker notes of `readmission_ab_test.pptx`; both are written by",
        "`slides/build_deck.py`, and every number is read from the JSON result files.",
        "",
        f"Total: {total} words, about {total / 140:.0f} minutes at 140 words per minute.",
        "",
        "| Block | Speaker | Slides | Words | Content |",
        "|---|---|---|---|---|",
        *block_rows(),
        "",
    ]
    for i, (t, n) in enumerate(zip(ts, NOTES, strict=True), start=1):
        words = len(re.findall(r"\S+", n))
        lines += [f"## Slide {i}. {t}", "", f"*{words} words*", "", n.strip(), ""]
    SCRIPT.write_text("\n".join(lines), encoding="utf-8")
    return total


def verify(path: Path) -> None:
    from pptx import Presentation

    prs = Presentation(str(path))
    n = len(prs.slides)
    assert n < 20, n
    for i, slide in enumerate(prs.slides, start=1):
        note = slide.notes_slide.notes_text_frame.text.strip()
        assert note.startswith(SPEAKERS), f"slide {i}: notes must start with a speaker tag"
        assert len(note.split()) >= 50, f"slide {i}: notes too short"
        for sh in slide.shapes:
            assert not sh.is_placeholder, f"slide {i}: empty placeholder"
    assert prs.slide_width == SLIDE_W and prs.slide_height == SLIDE_H
    # three speakers, one contiguous block each, of comparable length; total length of the talk
    bl = blocks()
    assert [b[0] for b in bl] == list(SPEAKERS), bl
    words = [b[3] for b in bl]
    assert max(words) <= 1.15 * min(words), words
    assert 1700 <= sum(words) <= 2000, sum(words)
    # the script file carries exactly the notes of the deck
    script = SCRIPT.read_text(encoding="utf-8")
    for i, slide in enumerate(prs.slides, start=1):
        note = slide.notes_slide.notes_text_frame.text.strip()
        assert note == NOTES[i - 1].strip(), f"slide {i}: notes differ from NOTES"
        assert note in script, f"slide {i}: notes missing from the script"


def main() -> None:
    d = build()
    assert len(d.prs.slides) == len(NOTES)
    d.save(OUT)
    total = write_script(d)
    verify(OUT)
    by = {}
    for n in NOTES:
        tag = n.split("]")[0] + "]"
        by[tag] = by.get(tag, 0) + len(n.split())
    print([len(n.split()) for n in NOTES])
    print(f"{OUT.name}: {len(d.prs.slides)} slides, {total} script words, per speaker {by}")
    for i, t in enumerate(titles(d), start=1):
        print(f"{i:2d} {NOTES[i - 1].split(']')[0]}] {t}")


if __name__ == "__main__":
    main()
