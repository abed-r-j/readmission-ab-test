# Model card: `readmission`, versions 1 and 2

This card describes the two registered versions as they were trained on 2026-12-07 (seed 42) and used in
experiments `readmit-ab-2026-12` and `readmit-ab-2026-12b`. The per-run card that the training job fills
and logs next to each MLflow run comes from the template [model_card.md](model_card.md); the numbers
below are those of `data/processed/offline_metrics.json` written by the same job, and of
[reports/exp2/results/ab_analysis.json](../reports/exp2/results/ab_analysis.json) for the online part.

| | Version 1 (variant A) | Version 2 (variant B) |
|---|---|---|
| Role during the experiments | `champion` (control) | `challenger` (treatment) |
| Role after experiment 2 | previous champion, kept for rollback | `champion` since the promotion |
| Algorithm | logistic regression | `HistGradientBoostingClassifier` |
| Inputs | 6 basic features | 42 features |
| Decision threshold (part of the model) | 0.1133 | 0.1257 |
| Serving path | verified fast path, pipeline as fallback | verified fast path, pipeline as fallback |

## Intended use

Rank diabetic patients at discharge by their risk of an unplanned readmission within 30 days, so that a
follow-up call centre with a fixed capacity (15% of discharges) phones the patients with the highest
scores. The score orders patients. It is not a diagnosis, it does not decide whether a patient is
discharged, and it is not a medical device: it has not been validated clinically and must not be used
for the care of real patients.

**Out of scope.** Any decision about an individual patient's care; patients who died or were discharged
to hospice (removed from the data, since they cannot be readmitted); populations other than adult
diabetic inpatients of US hospitals; any use of the stored threshold with a different call capacity.

## Data

UCI "Diabetes 130-US hospitals for years 1999-2008" (Strack et al., 2014; CC BY 4.0), 101,766
encounters. Cleaning follows the protocol of the paper: first encounter of each patient only, deaths and
hospice discharges excluded, which leaves 69,987 patients, one row each (30-day readmission rate 8.98%).
Target: `readmitted == "<30"`. The raw archive is checksum-verified (SHA-256) before use.

| Split (by patient, seed 42) | Patients | 30-day readmission rate |
|---|---|---|
| Train (70%) | 48,990 | 9.12% |
| Validation (15%) | 10,498 | 8.68% |
| Test (15%) | 10,499 | 8.63% |

The validation split fixes the thresholds and feeds the power analysis. The test split is touched once
for the offline numbers below and is then the population the simulator replays.

## Features

- **Version 1**: `age`, `gender`, `time_in_hospital`, `num_lab_procedures`, `num_medications`,
  `number_diagnoses`.
- **Version 2**: the 42 clinical and administrative columns of the cleaned data: demographics (`age`,
  `gender`), admission type, source and discharge disposition, medical specialty, the three diagnoses,
  glucose and A1C results, the 21 medication columns with `change` and `diabetesMed`, and the utilisation
  counts (`time_in_hospital`, lab procedures, procedures, medications, outpatient, emergency and
  inpatient visits, number of diagnoses).
- `race` and `payer_code` are not inputs of either model (a sensitive attribute and a socio-economic
  proxy for it). `race`, `gender` and `age` are kept to audit the models and the experiment.

## Threshold as part of the model

A service cannot rank patients it has not seen. Each version flags a patient when its score reaches the
85th percentile of its own **validation** scores, and that number is stored as a tag on the model version
in the registry: promoting a version promotes its threshold with it. The two thresholds differ (0.1133
and 0.1257) because the two score distributions differ; using one threshold for both would give the arms
different call volumes. The realised flag rate is a guardrail of the experiment (capacity parity within
1.5 points).

## Offline performance

Intervals are 95% patient-bootstrap intervals (2,000 resamples).

| Metric | V1 validation | V1 test | V2 validation | V2 test |
|---|---|---|---|---|
| ROC AUC | 0.591 | 0.584 (0.565 to 0.603) | 0.657 | 0.653 (0.634 to 0.672) |
| Average precision | 0.108 | 0.107 | 0.171 | 0.184 |
| Brier score | 0.0788 | 0.0784 | 0.0768 | 0.0758 |
| Recall at 15% capacity | 0.193 | 0.206 (0.181 to 0.233) | 0.306 | 0.321 (0.290 to 0.353) |
| Precision at 15% capacity | 0.112 | 0.121 | 0.177 | 0.192 |
| Share of patients flagged | 15.00% | 14.67% | 15.00% | 14.47% |

Differences V2 minus V1 on the test split: AUC +0.069 (0.048 to 0.090), recall at capacity +0.115
(0.077 to 0.151). **Offline gate** (validation): the recall gap of 0.113 must exceed twice its bootstrap
standard error (SE 0.018, threshold 0.036); passed. Recall at capacity is the metric that drives the experiment: the true
effect of the A/B test is `-p * base_rate * (recall_B - recall_A)`.

## Online performance

Readmission rate of the arm ranked by each version, confirmatory experiment `readmit-ab-2026-12b`
(simulated outcomes, 360,000 virtual patients): 8.14% with version 1, 7.82% with version 2; effect
-0.324 points (95% CI -0.501 to -0.147); flag rates 14.59% and 14.52%. Full record:
[decision_memo.md](decision_memo.md).

### Subgroup effects (exploratory)

Effect B minus A by group, experiment 2. Eleven tests; the intervals are Bonferroni-adjusted
(alpha = 0.05 / 11). These were not part of the decision rule.

| Group | n (A / B) | Rate A | Rate B | Effect (pt) | Adjusted 95% CI (pt) |
|---|---|---|---|---|---|
| Female | 97,009 / 96,467 | 8.03% | 7.57% | -0.459 | -0.805 to -0.113 |
| Male | 83,207 / 83,317 | 8.27% | 8.10% | -0.168 | -0.549 to +0.213 |
| Age under 50 | 29,600 / 29,074 | 6.13% | 5.66% | -0.467 | -1.019 to +0.085 |
| Age 50 to 69 | 73,035 / 72,735 | 7.61% | 7.27% | -0.338 | -0.728 to +0.052 |
| Age 70 and over | 77,581 / 77,975 | 9.41% | 9.14% | -0.278 | -0.696 to +0.139 |
| African American | 32,493 / 32,785 | 8.60% | 7.97% | -0.632 | -1.244 to -0.019 |
| Caucasian | 134,664 / 134,254 | 8.14% | 7.92% | -0.212 | -0.509 to +0.085 |
| Hispanic | 3,987 / 3,824 | 7.37% | 7.30% | -0.078 | -1.752 to +1.596 |
| Asian | 1,420 / 1,409 | 5.77% | 5.75% | -0.026 | -2.512 to +2.460 |
| Other | 2,767 / 2,681 | 7.95% | 6.42% | -1.535 | -3.518 to +0.448 |
| Race missing | 4,885 / 4,831 | 6.67% | 5.65% | -1.022 | -2.406 to +0.361 |

Reading: the point estimate favours B in every group, and no adjusted interval excludes a benefit. Two
groups are individually significant after adjustment (women, African American patients). The estimate
for men is about a third of the estimate for women, but their intervals overlap; the experiment was not
powered to compare groups. The virtual patients of a group are replicas of far fewer real patients (each real
patient is drawn about 34 times, so the smallest group stands for roughly 80 real patients), and these
intervals therefore understate the uncertainty about the real population.

Per-group selection rate, true-positive rate and false-positive rate of each version on the test split
are logged with each MLflow run (`fairness.json`, `fairness.csv`).

## Serving latency

Single requests at concurrency 1, 600 requests, before and after the fast path
([before](../reports/exp1/results/latency_benchmark.json),
[after](../reports/exp2/results/latency_benchmark.json)).

| | p50 before | p95 before | p50 after | p95 after |
|---|---|---|---|---|
| Version 1 (variant A) | 14.1 ms | 19.5 ms | 2.6 ms | 3.8 ms |
| Version 2 (variant B) | 51.2 ms | 70.2 ms | 4.8 ms | 9.4 ms |
| Through the router (both models scored) | 56.6 ms | 74.0 ms | 9.5 ms | 15.4 ms |

The gain comes from serving code only. The registered scikit-learn pipeline spends about 50 ms per call
on input validation; the service now builds the classifier's input itself and calls the fitted estimator
directly. At each load the service checks the fast scores against the registered pipeline on a probe set
(every known category, unseen categories, NaN, infinities; tolerance 1e-12, identical flags) and serves
the pipeline if the check fails. The unit tests assert exact equality of the two paths on synthetic
records (`tests/test_fastpath.py`); identical scores on the 10,499 test rows were observed during
development, and that check is not stored as an artifact.

## Limitations

- The outcome of the online experiments is simulated ([simulated_outcome.md](simulated_outcome.md)). The
  offline metrics are real; the measured effect of the calls is not clinical evidence.
- Discrimination is modest for both versions (test AUC 0.584 and 0.653). The models are useful to
  prioritise a fixed number of calls, not to predict who will be readmitted. Risk is not uplift: the
  patients at highest risk are not necessarily those a call helps most.
- No calibration step is applied. Use the score to rank, not as a probability.
- The threshold encodes the validation score distribution. Under drift the flag rate leaves the capacity;
  the alert `ABCapacityMismatch` watches the gap between the arms.
- The data are from US hospitals between 1999 and 2008. Coding and practice have changed.
- No fairness audit beyond the subgroup table above and the per-group rates logged at training time.
- The fast path depends on scikit-learn internals. A library upgrade can make the self-check fail, in
  which case the service is correct but about 50 ms slower per call.

## Ownership

Group 3 (Abed El Rahmane Jaafir, Ghandi Mahmoud, Ghadi El Basha). Promotion and rollback are alias moves
in the MLflow registry, done with `python -m readmit_ab.promote` ([runbook.md](runbook.md)).
