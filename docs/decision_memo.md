# Decision memo: readmission model for the follow-up call centre

| | |
|---|---|
| To | Hospital management, follow-up call centre |
| From | Group 3: Abed El Rahmane Jaafir, Ghandi Mahmoud, Ghadi El Basha |
| Date | 8 December 2026 |
| Subject | Replace model A (version 1) by model B (version 2) to select the patients we call |
| Status | **Executed under the pre-registered rule** (ship B): the `champion` alias points to version 2. Management acknowledgement below |

## Decision

**Ship B.** The call centre keeps calling 15% of discharged diabetic patients; from now on the list is
ranked by model B. Nothing else changes: same number of calls, same staff, same script.

## Evidence

Two experiments, each on 360,000 simulated patients over 28 simulated days, with the plan written and
tagged before any traffic ([experiment_design.md](experiment_design.md), tags `prereg-v1` and `prereg-v2`).

| | Experiment 1 | Experiment 2 (confirmatory) |
|---|---|---|
| Readmission rate with A | 8.12% | 8.14% |
| Readmission rate with B | 7.78% | 7.82% |
| Effect of B | -0.343 points (95% CI -0.520 to -0.167) | -0.324 points (95% CI -0.501 to -0.147) |
| Evidence against "no difference" | z = -3.81, boundary crossed at look 3 | z = -3.58, boundary crossed at look 3 |
| Decision under the pre-registered rule | Keep A: latency guardrail failed | Ship B: every guardrail passed |

Experiment 1 already showed the benefit. We did not ship, because B was too slow and the plan says a
failed guardrail blocks the launch whatever the benefit. The delay came from the serving code, not from
the model; it was fixed without touching the model (same version, and the service checks at every load
that the scores are unchanged). Experiment 2 is an independent replication on newly drawn patients with a new
randomisation, announced in advance. It found the same benefit.

## Guardrails (experiment 2)

| Guardrail | Rule | Observed | Result |
|---|---|---|---|
| Sample ratio | split consistent with 50 / 50 (invalid if p < 0.001) | 180,216 / 179,784, p = 0.472 | pass |
| Latency, batch replay | p95 of B at most 100 ms above A | 166.6 ms against 144.3 ms: +22.3 ms | pass |
| Latency, single request | p95 through the router at most 100 ms | 15.4 ms | pass |
| Capacity parity | flag rates within 1.5 points | 14.59% and 14.52% | pass |
| Sticky assignment | no patient served by two variants | 0 violations among 360,000 | pass |
| Serving errors | | 0 | |

## Value

| Per 10,000 discharges | Estimate | 95% interval |
|---|---|---|
| Readmissions prevented by B compared with A | 32 | 15 to 50 |
| Value | 491,907 USD | 222,797 to 761,017 USD |
| Additional call cost | 0 USD | both models call 1,500 patients |
| Readmissions prevented per 100 calls | 2.2 | |

Assumptions, from [decision.json](../reports/exp2/results/decision.json): one 30-day readmission costs
15,200 USD (AHRQ HCUP order of magnitude); one call costs 25 USD and both arms place the same number of
calls; a call prevents a flagged readmission with probability 0.30. **That last number is an assumption
of the simulation, not a measurement**: the outcomes of both experiments are simulated
([simulated_outcome.md](simulated_outcome.md)). The value scales with it (0.20 gives about two thirds of
the benefit, 0.40 about four thirds) and is zero if calls do not work. With the 10,499 real patients
treated as a sample, the interval on the benefit under the same assumption is 20 to 39 readmissions per
10,000 discharges.

## Risks

1. **The calls may work less well than assumed.** The experiment establishes that B selects more of the
   patients who would be readmitted (recall at 15% capacity 32.1% against 20.6% on real held-out data).
   Whether calling them prevents readmissions must be measured on real outcomes.
2. **Benefit may differ between patient groups.** All subgroup estimates favour B, but the experiment was
   not sized to compare groups ([model card](model_card_v1_v2.md)).
3. **Speed depends on a serving optimisation.** If a library upgrade disables it, the service stays
   correct and becomes about 50 ms slower per call; the latency alert covers this case.
4. **Data age.** The models were trained on US hospital data from 1999 to 2008.

## Rollback

One command restores model A; no rebuild, no restart, effective within 30 seconds:

```
./tasks.ps1 rollback        (Linux / macOS: make rollback)
```

It moves the `champion` alias back to version 1, which stays registered ([runbook.md](runbook.md)).

## What would make us revisit this decision

- The real 30-day readmission rate of the called patients, once known, does not improve over the rate
  under A, or an estimate of the real call efficacy falls well below 0.30.
- A latency alert (`ABLatencyGuardrail`) or an error alert (`ABVariantErrors`) on a service that runs
  version 2.
- The share of flagged patients drifts away from 15%: the threshold must then be recomputed.
- A subgroup shows a higher readmission rate under B on real outcomes.
- A new challenger passes the offline gate: it is tested against B with the same procedure.

Acknowledged by hospital management: ______________________ Date: ______________
