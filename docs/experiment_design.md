# Experiment design (pre-registration)

**Experiment:** `readmit-ab-2026-12` · **Status:** frozen before launch · **Git tag:** `prereg-v1`

This document was committed and tagged **before** any experimental traffic was sent. Every number in it
comes from the **validation** split (`data/processed/planning.json`); the test split, which feeds the
simulator, was not used to plan anything. The analysis code reads the same constants from
`src/readmit_ab/config.py`, so the report cannot quietly use a different rule from the one written here.

## 1. Question and hypothesis

The call centre phones the 15% of discharged diabetic patients with the highest predicted risk of
readmission within 30 days. Does choosing those patients with the challenger model (B, gradient boosting
on all features) instead of the champion (A, logistic regression on six basic features) lower the
30-day readmission rate?

- H0: `rate_B = rate_A`
- H1: `rate_B ≠ rate_A` (two-sided; B is shipped only if the difference is in its favour)

## 2. Design

| Item | Choice |
|---|---|
| Unit of randomisation | patient (`user_id`); one assignment for the whole experiment |
| Assignment | `sha256(salt : user_id) mod 10,000 < 5,000` → B, else A; 50 / 50 |
| Population | discharged patients of the test split (first encounter, alive, not hospice) |
| Analysis population | intention to treat: every patient counted in the arm they were assigned to, including patients whose variant failed to answer |
| Exposure | the patient's first scored request; logged with variant, score, flag, latency and the shadow score of the other model |
| Capacity | each model flags `score ≥ its own 85th validation percentile` (A: 0.1133, B: 0.1257) |
| Outcome delay | 30 simulated days in production terms; the simulator posts each label one simulated day after exposure so that the test fits a demo |

## 3. Metrics

**Primary (decision metric).** 30-day readmission rate per arm; effect = `rate_B − rate_A`, in
percentage points. Unpooled two-proportion z-test, two-sided, α = 0.05.

**Guardrails (any failure blocks shipping, whatever the primary metric says).**

| Guardrail | Rule |
|---|---|
| Sample ratio | chi-square test of the observed split against 50 / 50; p < 0.001 ⇒ experiment **invalid** |
| Latency | p95 of B ≤ 100 ms on single requests (batch replay: p95(B) − p95(A) ≤ 100 ms) |
| Capacity parity | flag rates of A and B within 1.5 points of each other |
| Sticky assignment | zero returning patients served by a different variant |

**Secondary (reported, never used to decide).** Triggered effect on discordant patients, CUPED-adjusted
effect, always-valid (mSPRT) p-value and interval, effect by age band, gender and admission type.

## 4. Sample size

The effect the test can see is fixed by the design: `effect = −p · base_rate · (recall_B − recall_A)`.

| Planning input (validation split, n = 10,498) | Value |
|---|---|
| Base rate | 8.68% |
| Recall at 15% capacity, A / B | 19.3% / 30.6% |
| Assumed efficacy of a call, `p` | 0.30 |
| Expected rates, A / B | 8.17% / 7.88% |
| Expected effect | −0.294 points (−3.6% relative) |
| Discordant patients (flagged by exactly one model) | 20.8% |

| Requirement | Patients per arm |
|---|---|
| Detect the expected effect, power 0.80 | 133,774 |
| Detect a minimum effect of 0.30 points, power 0.90 | 172,338 |
| **Planned** (rounded up, absorbs the ~2% inflation of the sequential design) | **180,000** |

The test split holds 10,499 patients, so the simulator draws them with replacement as *virtual patients*
(see `simulated_outcome.md`). This buys statistical power for the simulated population only; it does not
shrink the uncertainty of having observed 10,499 real patients, which is reported separately.

## 5. Duration and stopping

- Fixed duration: **28 simulated days**, about 12,860 new patients per day.
- **Four pre-registered looks** at days 7, 14, 21 and 28 (information 25%, 50%, 75%, 100%).
- Stopping boundaries: Lan–DeMets alpha spending with the O'Brien–Fleming function, overall α = 0.05,
  two-sided. Approximate |z| boundaries: 4.33, 2.96, 2.36, 2.01.
- The Grafana dashboard may be watched at any time. Between looks only the **always-valid** p-value may
  be read as evidence; the naive p-value on the dashboard is shown to be compared, not to be acted on.

## 6. Decision rule

1. Sample ratio mismatch → discard the experiment, fix the cause, restart with a new salt.
2. A boundary is crossed in favour of B at a look **and** every guardrail holds → promote B
   (move the `champion` alias to version 2).
3. A boundary is crossed in favour of B but a guardrail fails → keep A, fix B, re-test.
4. Day 28 reached without crossing → keep A.
5. A boundary is crossed in favour of A → keep A and stop.

## 7. Analyses fixed in advance

| Study | Question |
|---|---|
| `power_analysis` | Is the planned sample size right, and how does it move with `p` and with capacity? |
| `replacement_trap` | What happens to the false-positive rate if the real `patient_nbr` is hashed while patients are drawn with replacement? |
| `peeking` | How much does daily peeking inflate the false-positive rate, and do the two sequential methods restore 5%? |
| `ab_analysis` | The experiment itself: primary test, guardrails, sequential looks, triggered and CUPED estimates |
| `bandit` | Regret and decision quality of Thompson sampling against the fixed 50 / 50 split |
| `population_uncertainty` | How uncertain is the effect once the 10,499 real patients are treated as a sample? |
| `decision` | Readmissions prevented, value, and the ship / keep call |

## 8. What would make us distrust the result

- An A/A run through the same pipeline rejecting far more or far less often than 5%.
- An observed effect outside the range the offline twin produces for the same sample size.
- Any change of salt, split or thresholds after launch (visible as a sticky violation or SRM alert).

---

## Amendment 1: confirmatory experiment `readmit-ab-2026-12b` (tag `prereg-v2`)

*Written after the first experiment was analysed and before the confirmatory traffic was sent.*

**What happened.** The first experiment crossed the O'Brien-Fleming boundary in favour of B at the third
look (z = -2.49 against 2.36) and ended at z = -3.81, effect -0.34 points. It also **failed the latency
guardrail** as written in section 3: on the batch replay, p95(B) - p95(A) was 137 ms against a budget of
100 ms. Rule 3 of section 6 applies: **keep A, fix B, re-test.** The result of the first experiment is
kept in `reports/exp1/` and is not reinterpreted.

**What was wrong with B.** Not the model. The scikit-learn pipeline of B spends about 50 ms per call on
column validation, whatever the number of patients in the call. The fix is a serving change: the variant
service encodes the features itself and calls the fitted trees directly. The service verifies at load
time that this path returns the same scores as the registered pipeline, and falls back to the pipeline
if it does not. The registered model version (v2), its threshold and its scores are unchanged.

**Why a new experiment and not a re-analysis.** The scores are unchanged, so replaying the same patients
with the same salt would reproduce the first outcome by construction and prove nothing. The confirmatory
run is an independent replication:

| Item | First experiment | Confirmatory experiment |
|---|---|---|
| Experiment id | `readmit-ab-2026-12` | `readmit-ab-2026-12b` |
| Assignment salt | `...:salt-v1` | `readmit-ab-2026-12b:salt-v2` |
| Simulator seed (which patients are drawn, in which order) | 42 | 43 |
| Responder seed (who benefits from a call) | 20261207 | 20261208 |
| Everything else (sample size, looks, alpha, metrics, guardrails, decision rule) | section 2 to 6 | unchanged |

**Clarification of the latency guardrail (no change of threshold).** Section 3 gives two measurements and
did not say which one decides. Both must pass:

1. batch replay, from the exposure log: p95(B) - p95(A) <= 100 ms;
2. single requests, from `scripts/latency_benchmark.py` at concurrency 1 (requests do not overlap at the
   real arrival rate of one patient every few seconds): p95 of B through the router <= 100 ms.

**Decision.** B is promoted only if the confirmatory experiment crosses a boundary in favour of B and
every guardrail holds. A confirmatory experiment that does not cross keeps A, whatever the first
experiment showed.
