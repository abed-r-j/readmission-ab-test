# Readmission A/B test - summary

**Decision:** B wins: ship the challenger.

## Validity checks

| Check | Value | Status |
|---|---|---|
| Sample-ratio mismatch | 180,216 vs 179,784 exposed, p = 0.472 | ok |
| Outcome completeness | A 100.0%, B 100.0% | - |
| Capacity parity (flag rate) | A 14.59%, B 14.52% | ok |
| Latency p95 | A 144.3 ms, B 166.6 ms (guardrail 100 ms) | ok |
| Sticky assignment | 0 users with several variants, 0 hash mismatches | ok |

## Primary result

Readmission rate A 8.14% (n = 180,216), B 7.82% (n = 179,784); z = -3.58, p = 0.00034.

## Estimators against the simulator's ground truth (-0.297 pt)

| Estimator | Effect (pt) | 95% CI (pt) | Half-width (pt) | Covers truth |
|---|---|---|---|---|
| Two-proportion z-test (primary) | -0.324 | -0.501 to -0.147 | 0.177 | yes |
| Cluster-robust (real patient) | -0.324 | -0.526 to -0.122 | 0.202 | yes |
| Always-valid (mSPRT) | -0.324 | -0.598 to -0.049 | 0.275 | yes |
| CUPED (champion score) | -0.333 | -0.510 to -0.156 | 0.177 | yes |
| Triggered (discordant patients) | -0.341 | -0.438 to -0.244 | 0.097 | yes |

## Pre-registered looks (O'Brien-Fleming)

| Look | Day | Information | z | Boundary | Crossed |
|---|---|---|---|---|---|
| 1 | 6 | 25% | -0.26 | +/-4.33 | no |
| 2 | 13 | 50% | -2.46 | +/-2.96 | no |
| 3 | 20 | 75% | -3.05 | +/-2.36 | yes |
| 4 | 27 | 100% | -3.58 | +/-2.01 | yes |
