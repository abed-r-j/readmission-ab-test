# Architecture

Everything runs on one laptop with `docker compose` (CPU only). All Python services use **one image**;
the compose `command` selects the role.

```mermaid
flowchart LR
    sim["simulator<br/>virtual patients, delayed outcomes"] -->|"POST /predict, /outcome"| router

    subgraph serving["serving path"]
        router["router :8080<br/>sticky sha256 assignment<br/>exposure log, no fallback to A"]
        va["variant-a<br/>models:/readmission@champion"]
        vb["variant-b<br/>models:/readmission@challenger"]
        router -->|assigned arm| va
        router -->|assigned arm| vb
        router -.->|shadow score| va
        router -.->|shadow score| vb
    end

    trainer["trainer<br/>fit A and B, offline gate"] -->|"register v1, v2, set aliases"| mlflow[("MLflow :5000<br/>tracking and registry")]
    mlflow -->|"poll alias, self-check, hot swap"| va
    mlflow -->|"poll alias, self-check, hot swap"| vb
    promote["promote / rollback<br/>guarded by decision.json"] -->|move champion alias| mlflow

    router --> db[("exposure.db<br/>SQLite, WAL")]
    db -->|read-only| analyzer["analyzer :9105<br/>readmit_ab.stats"]
    db --> offline["offline analysis<br/>readmit_ab.stats"]
    offline --> decision["reports/results/decision.json"]
    decision --> promote

    router -->|"/metrics"| prom[("Prometheus :9090<br/>7 alert rules")]
    va -->|"/metrics"| prom
    vb -->|"/metrics"| prom
    analyzer -->|"/metrics"| prom
    prom --> grafana["Grafana :3000<br/>A and B side by side"]
```

## Services

| Service | Role | Why it is built this way |
|---|---|---|
| `mlflow` | Tracking server and model registry (SQLite + local artifacts) | One registered model, `readmission`; v1 = A, v2 = B. Services follow the **aliases** `champion` / `challenger`, so promotion and rollback are pointer moves. |
| `trainer` | Cleans the data, splits by patient, fits A and B, applies the offline gate, registers both | The decision threshold of each model (85th percentile of its validation scores) is stored as a **tag on the model version**: the threshold is part of the model. |
| `variant-a`, `variant-b` | Score patients with one registered model | Same image, same code; only `MODEL_ALIAS` and `VARIANT_NAME` differ. Concurrent requests are coalesced into one model call (micro-batching). Scores come from a fast path that is checked against the registered pipeline at every load (see below). |
| `router` | Assigns each patient to an arm, calls the arm, logs the exposure, receives outcomes | Single worker: one writer makes "first exposure wins" trivially true. A failing arm returns an error; the patient **stays in their arm** (intention to treat). |
| `analyzer` | Recomputes the experiment statistics from the exposure log every 5 s and exposes them as gauges | Statistics are computed from the log, not from Prometheus counters: counters reset on restart and cannot join an outcome to an exposure. Its decision is the pre-registered rule, computed by the functions the offline analysis calls. |
| `prometheus` | Scrapes the four services, evaluates the 7 alert rules | Every metric carries a `variant` label. |
| `grafana` | Provisioned dashboard, A and B side by side | Read from top to bottom: verdict, validity, outcome, service guardrails, model. |
| `simulator` | Replays test patients as virtual patients and posts delayed outcomes | Outcomes follow the documented potential-outcomes model ([simulated_outcome.md](simulated_outcome.md)). |
| `tools` | Offline studies, promotion command, tests, lint | Mounts `src/` and `tests/` so no rebuild is needed while editing; the `lint` task mounts the whole repository read-only. |

## The exposure log

One row per patient, written at the first scored request (`exposures` table, primary key `user_id`,
`INSERT OR IGNORE`); the outcome is stored when it arrives (`outcomes` table).

| Column | Meaning |
|---|---|
| `user_id`, `patient_nbr` | Virtual patient id `"<patient_nbr>:<clone>"` (unit of randomisation) and the real patient it was drawn from |
| `variant`, `bucket`, `propensity` | Assigned arm, hash bucket, and the probability of that arm at assignment time (needed for unbiased estimates under Thompson sampling) |
| `score`, `flagged`, `model_version` | What the assigned model said |
| `score_shadow`, `flagged_shadow` | What the **other** model would have said (never acted on) |
| `served`, `latency_ms` | Whether the arm answered, and the duration of the variant call that served the patient |
| `sim_day`, `ts` | Simulated day and wall-clock time |

The shadow columns are what make the triggered analysis possible: the two models flag the same patients
about 80% of the time (79.2% on the validation split, 80.0% in experiment 2), and the outcome of those
patients cannot differ between the arms. Knowing which patients are **discordant** lets the analysis look
only where an effect can exist. The price is that the router waits for both models, so the latency seen
by a client includes the slower one.

## The fast scoring path

A registered model is a scikit-learn `Pipeline(ColumnTransformer -> classifier)`. Called with a
DataFrame it spends about 50 ms per call on per-column input validation, whatever the batch size (about
50 ms for 1 row, about 57 ms for 512). The classifier is not the cost: with the validation bypassed, a
whole request to B takes 4.8 ms at the median
([latency_benchmark.json](../reports/exp2/results/latency_benchmark.json)). That fixed cost is what made B fail the latency
guardrail in the first experiment.

`serving/fastpath.py` reads the fitted preprocessing (encoder categories, scaler statistics, column
order), builds the classifier's input matrix directly from the request records and calls the fitted
classifier's own `predict_proba`. Nothing is retrained or re-registered.

A wrong score would silently change which patients are called, so the path is used only when it is
proven equal:

- only the two pipeline structures built by `features.py` are compiled; anything else is served by the
  registered pipeline;
- before a model is swapped in, `checked_scorer` compares fast and pipeline scores on a probe set that
  covers every known category, unseen categories, missing and infinite numeric values, and requires
  agreement to 1e-12 with identical flags at the decision threshold;
- if the check fails, or if the fast scorer raises on a request, the registered pipeline answers;
- the gauge `variant_fast_path` (1 or 0 per variant) says which path is in service.

The unit tests assert exact equality of the two paths on synthetic records (`tests/test_fastpath.py`).
Identical scores on the 10,499 test rows were observed during development; that check is not stored as
an artifact.

## One decision rule, two readers

The pre-registered rule (experiment design, sections 5 and 6) is applied by two processes: the offline
analysis, which writes `reports/results/decision.json`, and the live analyzer, which feeds the dashboard.
In the first experiment they disagreed: the dashboard showed "Ship B" while the offline analysis kept A,
because the analyzer did not apply the guardrails and decided on the always-valid p-value. Both now call
the same code in `readmit_ab/stats`:

- `stats.sequential.group_sequential_decision`: the O'Brien-Fleming looks. A look is evaluated once it is
  mature (its day is over and all its outcomes have arrived); the always-valid p-value is displayed and
  never decides.
- `stats.guardrails.latency_guardrail` and the capacity tolerance: a "ship B" is downgraded to
  `ab_decision = 3` (keep A, a guardrail failed) when one does not hold. A guardrail that cannot be
  evaluated yet does not hold.

`ab_decision`: `-1` invalid (sample ratio mismatch), `0` running, `1` ship B, `2` keep A, `3` keep A
because a guardrail failed. Replayed on the log of the first experiment, the analyzer reports `3`, as the
offline analysis does. The one remaining difference is deliberate: sticky assignment is checked offline
(by re-hashing every user) and by the router's `ABStickyViolation` alert, not by the analyzer.

## Promotion and rollback

`python -m readmit_ab.promote` (tasks `promote` and `rollback`) moves the `champion` alias. It is not
free to promote anything: it reads `reports/results/decision.json` and refuses unless the decision is
`ship_b` and was taken for the experiment the stack is configured for (`EXPERIMENT_ID`). The previous
champion version is stored as a tag on the registered model (`previous_champion_version`), which is what
`--rollback` restores. The variant services poll their alias every 30 s (`RELOAD_INTERVAL_S`), run the
fast-path self-check on the new version and swap it in without a restart. After the confirmatory
experiment, `champion` was moved from version 1 to version 2 this way.

## Design decisions worth defending

1. **Assignment is a pure function** of `(salt, user_id)`: `sha256(salt:user_id) mod 10,000`. The log is
   not needed to route a returning patient; it is used to *verify* stickiness (alert `ABStickyViolation`).
2. **No fallback to the champion.** Serving A to a patient assigned to B would silently move treated
   patients into control. The router returns the error and keeps the assignment.
3. **Capacity is a guardrail.** Each model flags above its own validation threshold; the flag rates are
   monitored per arm so that "B called more patients" can never masquerade as "B ranks better".
4. **One image.** The model is evaluated offline and served online by identical library versions.
5. **The analysis is pre-registered** ([experiment_design.md](experiment_design.md)): tag `prereg-v1`
   for the first experiment, tag `prereg-v2` for Amendment 1 and the confirmatory experiment, each
   committed before its traffic. The code reads its constants from the same `Settings` object as the
   services, and each experiment's overrides are a file in `experiments/`.
6. **The virtual patient is the unit of randomisation.** Hashing the real `patient_nbr` while drawing
   with replacement would put every copy of a patient in one arm; the naive test then has an 85%
   false-positive rate at n = 1,000,000 (`replacement_trap` study).
7. **Serving speed is never bought with a different score.** The fast path must reproduce the registered
   pipeline to 1e-12 on the probe set or it is not used.

## Known limits

Single router worker (92 single requests per second at concurrency 1 and 118 at concurrency 4 in the
benchmark; 1,086 patients per second on average on the batch endpoint during the paced replay of
experiment 2, 366,939 visits in 337.9 s), one SQLite writer, shadow scoring awaited on the request
path, and a fast path that depends on scikit-learn internals and is therefore guarded rather than
trusted.
