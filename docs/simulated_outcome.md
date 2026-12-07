# The simulated outcome model

The UCI Diabetes dataset tells us whether a patient **was** readmitted within 30 days. It cannot tell us
what **would have happened** if a nurse had called that patient. The experiment therefore needs an
explicit, documented model of the intervention. This page is that model. It is deliberately simple, and
every assumption is stated so that it can be challenged.

## 1. Potential outcomes

Each simulated patient `i` carries three fixed quantities:

| Symbol | Meaning | Source |
|---|---|---|
| `y_i` | would be readmitted within 30 days **without** a call | the true label `readmitted == "<30"` |
| `r_i` | "responder": a call would prevent the readmission | latent, `Bernoulli(p)`, `p = 0.30` |
| `f_i(A)`, `f_i(B)` | flagged for a call by model A, by model B | `score >= threshold` of each model |

The outcome observed when the patient is routed to variant `k` is

```
Y_i(k) = y_i * (1 - f_i(k) * r_i)
```

In words: a patient who would not have been readmitted is never readmitted; a patient who would have
been readmitted avoids it only if they are flagged **and** they are a responder. Patients who are not
flagged keep their true outcome. This is exactly the rule stated in the project brief.

## 2. Why the responder draw belongs to the patient, not to the arm

`r_i` is drawn once per simulated patient from a hash of the patient's id
(`sha256(outcome_seed : user_id)`), not at the moment the outcome is generated. Three consequences:

1. **Both potential outcomes exist.** `Y_i(A)` and `Y_i(B)` are both defined for every patient, so the
   true effect of the experiment is a number we can compute exactly, not only estimate.
2. **Common random numbers.** A patient flagged by both models has the same outcome in both arms. The
   only patients whose outcome can differ are the **discordant** ones (flagged by exactly one model).
   This is what makes the trigger analysis of the report valid.
3. **Reproducibility.** Replaying the same cohort gives the same outcomes, whatever the order of the
   requests or the number of router workers.

## 3. Ground truth

With patients drawn at random from the test split, the expected readmission rate of arm `k` is

```
rate_k = mean_i [ y_i * (1 - p * f_i(k)) ] = base_rate * (1 - p * recall_k)
```

where `recall_k` is the share of truly readmitted patients that model `k` flags. The true effect is

```
effect = rate_B - rate_A = - p * base_rate * (recall_B - recall_A)
```

The A/B test is therefore an indirect, noisy measurement of the **recall gap at 15% capacity**, scaled
by `p * base_rate`. The offline twin (`readmit_ab.stats.twin`) computes this number exactly, and the
report checks every online estimate against it.

## 4. What "top 15%" means online

A service cannot rank patients it has not seen yet. Each model therefore flags a patient when its score
exceeds a fixed threshold: the 85th percentile of that model's scores on the **validation** split,
stored as a tag on the model version in the MLflow registry. The realised flag rate on live traffic is
monitored per variant (capacity parity guardrail): if one variant flagged noticeably more patients than
the other, a lower readmission rate could come from "more calls" rather than "better ranking".

## 5. Label delay

A 30-day readmission is known 30 days after discharge. The simulator posts each outcome to the router
`label-delay-days` simulated days after the exposure. Statistics that need outcomes always lag the
exposures by that delay, as they would in production.

## 6. Sampling with replacement and virtual patients

The test split has about 10,500 patients; the power analysis asks for far more. The simulator draws
patients from the test split **with replacement**. Each draw is a new *virtual patient* with its own id
`"<patient_nbr>:<draw index>"`, its own randomisation and its own responder draw. The real
`patient_nbr` is kept in the exposure log for traceability.

This choice matters. Hashing the real `patient_nbr` instead would send every copy of a patient to the
same arm, so the two arms would be two fixed groups of about 5,250 real patients, and the test would
mostly measure the chance difference between those two groups. The report quantifies this trap
(`replacement_trap` study).

Drawing with replacement also means the experiment measures the effect **on the population defined by
the test split**. It cannot remove the uncertainty that comes from having observed only ~10,500 real
patients; the `population_uncertainty` study measures that separately.

## 7. Limits of the model

- **Constant efficacy.** Every readmitted patient responds with the same probability `p`. In reality the
  benefit of a call varies across patients, and the patients at highest risk are not necessarily those
  who benefit most (risk is not uplift).
- **No harm, no spill-over.** A call never causes a readmission and one patient's call does not affect
  another patient.
- **Perfect compliance.** Every flagged patient is called.
- **`p` is an assumption.** The power analysis and the decision are reported for a range of `p`.
