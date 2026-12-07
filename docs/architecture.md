# Architecture

Everything runs on one laptop with `docker compose` (CPU only). All Python services use **one image**;
the compose `command` selects the role.

```mermaid
flowchart LR
    sim["simulator<br/>virtual patients + delayed outcomes"] -->|"POST /predict · /outcome"| router

    subgraph serving["serving path"]
        router["router :8080<br/>sticky hash · exposure log<br/>no silent fallback"]
        va["variant-a<br/>models:/readmission@champion"]
        vb["variant-b<br/>models:/readmission@challenger"]
        router -->|assigned arm| va
        router -->|assigned arm| vb
        router -.->|shadow score| va
        router -.->|shadow score| vb
    end

    trainer["trainer<br/>fit A and B · offline gate"] -->|register v1, v2 + aliases| mlflow[("MLflow :5000<br/>tracking + registry")]
    mlflow -->|poll alias, hot swap| va
    mlflow -->|poll alias, hot swap| vb

    router --> db[("exposure.db<br/>SQLite, WAL")]
    db -->|read-only| analyzer["analyzer :9105<br/>z-test · SRM · sequential · triggered"]

    router -->|/metrics| prom[("Prometheus :9090<br/>7 alert rules")]
    va -->|/metrics| prom
    vb -->|/metrics| prom
    analyzer -->|/metrics| prom
    prom --> grafana["Grafana :3000<br/>A vs B dashboard"]

    db --> studies["offline studies<br/>reports/figures · reports/results"]
```

## Services

| Service | Role | Why it is built this way |
|---|---|---|
| `mlflow` | Tracking server and model registry (SQLite + local artifacts) | One registered model, `readmission`; v1 = A, v2 = B. Services follow the **aliases** `champion` / `challenger`, so promotion and rollback are pointer moves. |
| `trainer` | Cleans the data, splits by patient, fits A and B, applies the offline gate, registers both | The decision threshold of each model (85th percentile of its validation scores) is stored as a **tag on the model version**: the threshold is part of the model. |
| `variant-a`, `variant-b` | Score patients with one registered model | Same image, same code; only `MODEL_ALIAS` and `VARIANT_NAME` differ. Concurrent requests are coalesced into one model call (micro-batching). |
| `router` | Assigns each patient to an arm, calls the arm, logs the exposure, receives outcomes | Single worker: one writer makes "first exposure wins" trivially true. A failing arm returns an error; the patient **stays in their arm** (intention to treat). |
| `analyzer` | Recomputes the experiment statistics from the exposure log every 5 s and exposes them as gauges; its live decision is the pre-registered group-sequential rule of the offline analysis, evaluated at the planned looks | Statistics are computed from the log, not from Prometheus counters: counters reset on restart and cannot join an outcome to an exposure. |
| `prometheus` | Scrapes the four services, evaluates the alert rules | Every metric carries a `variant` label. |
| `grafana` | Provisioned dashboard, A and B side by side | Read from top to bottom: verdict → validity → outcome → service guardrails → model. |
| `simulator` | Replays test patients as virtual patients and posts delayed outcomes | Outcomes follow the documented potential-outcomes model ([simulated_outcome.md](simulated_outcome.md)). |
| `tools` | Offline studies, tests, lint | Mounts `src/` and `tests/` so no rebuild is needed while editing. |

## The exposure log

One row per patient, written at the first scored request (`exposures` table); the outcome is stored when it arrives (`outcomes` table).

| Column | Meaning |
|---|---|
| `user_id`, `patient_nbr` | Virtual patient id (unit of randomisation) and the real patient it was drawn from |
| `variant`, `bucket`, `propensity` | Assigned arm, hash bucket, and the probability of that arm at assignment time (needed for unbiased estimates under Thompson sampling) |
| `score`, `flagged`, `model_version` | What the assigned model said |
| `score_shadow`, `flagged_shadow` | What the **other** model would have said (never acted on) |
| `served`, `latency_ms` | Whether the arm answered, and how fast |
| `sim_day`, `ts` | Simulated day and wall-clock time |

The shadow columns are what make the trigger analysis possible: the two models flag the same patients
about 79% of the time, and the outcome of those patients cannot differ between the arms. Knowing which
patients are **discordant** lets the analysis look only where an effect can exist.

## Design decisions worth defending

1. **Assignment is a pure function** of `(salt, user_id)`. The log is not needed to route a returning
   patient; it is used to *verify* stickiness (alert `ABStickyViolation`).
2. **No fallback to the champion.** Serving A to a patient assigned to B would silently move treated
   patients into control. The router returns the error and keeps the assignment.
3. **Capacity is a guardrail.** Each model flags above its own validation threshold; the flag rates are
   monitored per arm so that "B called more patients" can never masquerade as "B ranks better".
4. **One image.** The model is evaluated offline and served online by identical library versions.
5. **The analysis is pre-registered** ([experiment_design.md](experiment_design.md), tag `prereg-v1`)
   and the code reads its constants from the same `Settings` object as the services.
