"""Study 7 - the decision: translate the experiment into readmissions, dollars and a ship / keep call.

The statistical result (a difference of rates) is not what a hospital manager decides on. This module
converts it into readmissions prevented per 10,000 discharges and into money, states the cost side
honestly (the call-centre cost is identical in both arms because capacity is fixed; the challenger's
only extra cost is latency, which the guardrail bounds), and applies the pre-registered rule:

1. sample-ratio mismatch -> the experiment is invalid, no decision;
2. ship B only if an O'Brien-Fleming boundary is crossed in favour of B at a pre-registered look
   AND every guardrail holds (latency p95, capacity parity, sticky assignment);
3. otherwise keep A (or keep running while the planned duration is not reached).

Monetary inputs are documented assumptions, not measurements: 15,200 USD per readmission (order of
magnitude of the AHRQ HCUP average cost of a 30-day all-cause readmission) and 25 USD per follow-up
call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from readmit_ab.analysis import MissingInputError, read_results, resolve_settings, study_cli, write_results

if TYPE_CHECKING:
    from readmit_ab.config import Settings

STUDY = "decision"
COST_PER_READMISSION_USD = 15_200.0
COST_PER_CALL_USD = 25.0
PER_DISCHARGES = 10_000

_ACTIONS: dict[str, str] = {
    "ship_b": "Promote the challenger: move the `champion` alias to model B.",
    "keep_a": "Keep the champion: no benefit of B was demonstrated at the pre-registered looks.",
    "keep_a_guardrail": "Keep the champion: B reduces readmissions but violates a guardrail; fix it and re-test.",
    "running": "Keep the experiment running until the next pre-registered look.",
    "invalid_srm": "Discard the experiment: the traffic split differs from the design (sample-ratio mismatch).",
}


def _prevented(effect_low: float, effect: float, effect_high: float) -> dict[str, float]:
    """Readmissions prevented per 10,000 discharges and their value (a negative effect is a benefit)."""
    point, low, high = (-PER_DISCHARGES * value for value in (effect, effect_high, effect_low))
    return {
        "per_10k_discharges": point,
        "ci_low": low,
        "ci_high": high,
        "value_usd_per_10k": point * COST_PER_READMISSION_USD,
        "value_usd_ci_low": low * COST_PER_READMISSION_USD,
        "value_usd_ci_high": high * COST_PER_READMISSION_USD,
    }


def run(
    settings: Settings | None = None,
    *,
    fast: bool = False,
    plots: bool = True,
    inputs: Any = None,
) -> dict[str, Any]:
    """Combine the stored results into ``reports/results/decision.json``.

    ``plots`` and ``inputs`` are accepted for a uniform study interface; the decision has no figure and
    reads only the results of the other studies, so that it can never disagree with them.
    """
    settings = resolve_settings(settings)
    ab = read_results(settings, "ab_analysis")
    if ab is None:
        raise MissingInputError(
            "reports/results/ab_analysis.json not found: run `python -m readmit_ab.analysis.ab_analysis` "
            "(after the experiment) before the decision."
        )
    primary, latency, capacity = ab["primary"], ab["latency"], ab["capacity"]
    observed = _prevented(primary["ci_low"], primary["diff"], primary["ci_high"])
    truth = ab["ground_truth"]["effect"]
    benefit: dict[str, Any] = {
        "observed": observed,
        "simulator_ground_truth": _prevented(truth, truth, truth),
        "relative_reduction": -primary["diff"] / primary["rate_a"] if primary["rate_a"] else None,
    }
    triggered = ab.get("triggered", {})
    if triggered.get("available") and triggered.get("ci_low") is not None:
        benefit["triggered"] = _prevented(triggered["ci_low"], triggered["itt_effect"], triggered["ci_high"])
    population = read_results(settings, "population_uncertainty")
    if population is not None:
        pop = population["population"]
        benefit["real_world_uncertainty"] = _prevented(
            pop["ci_low_pp"] / 100, population["true_effect_pp"] / 100, pop["ci_high_pp"] / 100
        )

    calls = settings.capacity_share * PER_DISCHARGES
    costs = {
        "cost_per_readmission_usd": COST_PER_READMISSION_USD,
        "cost_per_call_usd": COST_PER_CALL_USD,
        "calls_per_10k_discharges": calls,
        "call_cost_usd_per_10k_each_arm": calls * COST_PER_CALL_USD,
        "incremental_call_cost_usd": 0.0,
        "latency_p95_a_ms": latency["a"]["p95_ms"],
        "latency_p95_b_ms": latency["b"]["p95_ms"],
        "latency_p95_diff_ms": latency["p95_diff_ms"],
        "latency_cost_note": "Scoring happens once at discharge, not in an interactive loop: extra latency has "
        "no monetary cost as long as the p95 guardrail holds.",
    }
    net = {
        "net_value_usd_per_10k": observed["value_usd_per_10k"],
        "net_value_usd_ci_low": observed["value_usd_ci_low"],
        "net_value_usd_ci_high": observed["value_usd_ci_high"],
        "readmissions_prevented_per_100_calls": 100 * observed["per_10k_discharges"] / calls
        if calls
        else None,
    }
    guardrails = {
        "srm_ok": not ab["validity"]["srm"]["flagged"],
        "latency_ok": bool(latency["guardrail_pass"]),
        "capacity_parity_ok": bool(capacity["parity_ok"]),
        "stickiness_ok": bool(ab["stickiness"]["ok"]),
    }
    decision = ab["decision"]
    sequential = ab["sequential"]
    rule = {
        "alpha": ab["alpha"],
        "design": sequential["design"],
        "experiment_complete": sequential["complete"],
        "stopped_at_look": sequential["stopped_at_look"],
        "looks": sequential["looks"],
        "fixed_horizon_p_value": primary["p_value"],
        "always_valid_p_value": ab["always_valid"]["p_value"],
    }
    headline = (
        f"{ab['verdict'].capitalize()}. Observed benefit: {observed['per_10k_discharges']:.0f} readmissions "
        f"prevented per {PER_DISCHARGES:,} discharges (95% CI {observed['ci_low']:.0f} to {observed['ci_high']:.0f}), "
        f"worth about {observed['value_usd_per_10k']:,.0f} USD."
    )
    result = {
        "study": STUDY,
        "headline": headline,
        "fast": fast,
        "experiment_id": settings.experiment_id,
        "decision": decision,
        "verdict": ab["verdict"],
        "action": _ACTIONS[decision],
        "guardrails": guardrails,
        "rule": rule,
        "benefit": benefit,
        "costs": costs,
        "net": net,
        "assumptions": [
            f"Cost of one 30-day readmission: {COST_PER_READMISSION_USD:,.0f} USD (AHRQ HCUP order of magnitude).",
            f"Cost of one follow-up call: {COST_PER_CALL_USD:.0f} USD; both arms place the same number of calls.",
            f"The call avoids a flagged readmission with probability {settings.p_avoid:.2f} (simulated outcome).",
            "The outcome is simulated: the monetary value illustrates the method, not a clinical result.",
        ],
        "figures": [],
    }
    return write_results(settings, STUDY, result)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    return study_cli(run, __doc__.splitlines()[0], argv)


if __name__ == "__main__":
    raise SystemExit(main())
