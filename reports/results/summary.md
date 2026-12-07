# Readmission A/B test - summary

**Decision:** B reduces readmissions but fails a guardrail: keep the champion.

## Validity checks

| Check | Value | Status |
|---|---|---|
| Sample-ratio mismatch | 179,907 vs 180,093 exposed, p = 0.757 | ok |
| Outcome completeness | A 100.0%, B 100.0% | - |
| Capacity parity (flag rate) | A 14.67%, B 14.45% | ok |
| Latency p95 | A 190.3 ms, B 327.5 ms (guardrail 100 ms) | FAIL |
| Sticky assignment | 0 users with several variants, 0 hash mismatches | ok |

## Primary result

Readmission rate A 8.12% (n = 179,907), B 7.78% (n = 180,093); z = -3.81, p = 0.000141.

## Estimators against the simulator's ground truth (-0.297 pt)

| Estimator | Effect (pt) | 95% CI (pt) | Half-width (pt) | Covers truth |
|---|---|---|---|---|
| Two-proportion z-test (primary) | -0.343 | -0.520 to -0.167 | 0.177 | yes |
| Cluster-robust (real patient) | -0.343 | -0.549 to -0.138 | 0.206 | yes |
| Always-valid (mSPRT) | -0.343 | -0.617 to -0.069 | 0.274 | yes |
| CUPED (champion score) | -0.346 | -0.522 to -0.169 | 0.176 | yes |
| Triggered (discordant patients) | -0.311 | -0.406 to -0.215 | 0.095 | yes |

## Pre-registered looks (O'Brien-Fleming)

| Look | Day | Information | z | Boundary | Crossed |
|---|---|---|---|---|---|
| 1 | 6 | 25% | -2.25 | +/-4.33 | no |
| 2 | 13 | 50% | -1.72 | +/-2.96 | no |
| 3 | 20 | 75% | -2.49 | +/-2.36 | yes |
| 4 | 27 | 100% | -3.81 | +/-2.01 | yes |
