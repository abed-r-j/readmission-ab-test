# Model card: {{ model_name }} - variant {{ variant }} ({{ alias }})

This file is a template. `python -m readmit_ab.train` fills the double-brace placeholders with the
values of the run and logs the result as the `model_card.md` artifact of each MLflow run, so the card
always describes the model version it is attached to. A placeholder that is still visible in a logged
card is a value the training job did not produce.

| | |
|---|---|
| Registered model | `{{ model_name }}`, alias `{{ alias }}` |
| Algorithm | {{ algorithm }} |
| Trained on | {{ date }} |
| Code version | `{{ git_commit }}` |
| Decision threshold | {{ threshold }} (score >= threshold means "call this patient") |
| Offline gate of the challenger | {{ offline_gate }} |

## Intended use

Rank diabetic patients at discharge by their risk of an unplanned readmission within 30 days, so that
a follow-up call centre with a fixed capacity ({{ capacity_share }} of discharges) phones the patients
with the highest scores. The score orders patients; it is not a diagnosis and it does not decide
whether a patient is discharged.

**Out of scope.** Any decision about an individual patient's care, patients who died or were discharged
to hospice (removed from the data: they cannot be readmitted), populations other than adult diabetic
inpatients of US hospitals, and any use of the threshold with a different call capacity.

## Data

UCI "Diabetes 130-US hospitals for years 1999-2008" (Strack et al., 2014). One row per patient: the
first encounter only, so that patients are independent units. Split by patient into train (70%),
validation (15%) and test (15%) with a fixed seed. The data are more than fifteen years old and come
from one country; clinical practice and coding have changed since.

`race` and `payer_code` are deliberately not model inputs (a sensitive attribute and a socio-economic
proxy for it). `race`, `gender` and `age` are kept only to audit the model after training.

## Performance

The threshold is the quantile of the **validation** scores that flags the capacity share; the test
split is touched once, for the numbers below. Intervals are 95% patient-bootstrap intervals.

| Metric | Validation | Test |
|---|---|---|
| ROC AUC | {{ val_roc_auc }} | {{ test_roc_auc }} ({{ test_auc_ci_low }} to {{ test_auc_ci_high }}) |
| Average precision | {{ val_average_precision }} | {{ test_average_precision }} |
| Brier score | {{ val_brier }} | {{ test_brier }} |
| Recall at capacity | {{ val_recall_at_capacity }} | {{ test_recall_at_capacity }} ({{ test_recall_ci_low }} to {{ test_recall_ci_high }}) |
| Precision at capacity | {{ val_precision_at_capacity }} | {{ test_precision_at_capacity }} |
| Share of patients flagged | {{ val_flag_rate }} | {{ test_flag_rate }} |

Recall at capacity is the share of the patients who were readmitted that the call centre would have
phoned. It is the metric that matters for the decision, because the capacity is fixed.

## Fairness

`fairness.json` and `fairness.csv`, logged next to this card, give for every group of race, gender and
age band the number of patients, the number readmitted, the selection rate, the true-positive rate and
the false-positive rate on the test split. Small groups have wide uncertainty: read the group size
before comparing two rates.

## Limitations

- The 30-day outcome used by the online experiment is **simulated** (see `docs/simulated_outcome.md`):
  the offline metrics above are real, the measured effect of the calls is not.
- Discrimination is modest for both variants. The model is useful for prioritising a fixed number of
  calls, not for predicting who will be readmitted.
- The threshold encodes the score distribution of the validation split. If the population drifts, the
  share of flagged patients moves away from the capacity; the `ABCapacityMismatch` alert watches this.
- No calibration step is applied; use the score to rank, not as a probability to quote to a patient.

## Ownership

Group 3 (Abed El Rahmane Jaafir, Ghandi Mahmoud, Ghadi El Basha). Promotion and rollback are alias
moves in the MLflow registry, described in `docs/runbook.md`.
