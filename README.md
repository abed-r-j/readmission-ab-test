# readmission-ab-test

[![CI](https://github.com/abed-r-j/readmission-ab-test/actions/workflows/ci.yml/badge.svg)](https://github.com/abed-r-j/readmission-ab-test/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)

An A/B testing platform for a 30-day hospital readmission model, and the two experiments run on it.
A call centre phones the 15% of discharged diabetic patients with the highest predicted risk. The
question is whether choosing those patients with a gradient-boosting model (B) instead of the current
logistic regression (A) lowers the readmission rate. The first pre-registered experiment measured a
benefit of -0.343 points (95% CI -0.520 to -0.167) and we still kept A, because B failed the latency
guardrail (p95 137.2 ms slower than A on batch calls, budget 100 ms). The cause was 50 ms of input
validation per call in the serving pipeline, not the model. After an exact serving fix and a
pre-registered independent replication, B measured -0.324 points (95% CI -0.501 to -0.147) with every
guardrail passing, and was promoted by moving one registry alias.

Course project P2, Machine Learning Operations (USJ, ESIB), instructor Dr Antoine Samaha. Group 3:
Abed El Rahmane Jaafir, Ghandi Mahmoud, Ghadi El Basha.

> The 30-day outcomes are **simulated** from a documented potential-outcomes model
> ([docs/simulated_outcome.md](docs/simulated_outcome.md)). The platform, the statistics and the latency
> measurements are real. The size of the clinical effect is an assumption (a call prevents a flagged
> readmission with probability 0.30) and is not clinical evidence.

## Result in one screen

| | Experiment 1 `readmit-ab-2026-12` | Experiment 2 `readmit-ab-2026-12b` (confirmatory) |
|---|---|---|
| Pre-registration | tag `prereg-v1` | tag `prereg-v2` (Amendment 1) |
| Salt / simulator seed / responder seed | `salt-v1` / 42 / 20261207 | `salt-v2` / 43 / 20261208 |
| Readmission rate A | 8.12% (14,606 / 179,907) | 8.14% (14,675 / 180,216) |
| Readmission rate B | 7.78% (14,003 / 180,093) | 7.82% (14,058 / 179,784) |
| Effect B - A | -0.343 pt (95% CI -0.520 to -0.167) | -0.324 pt (95% CI -0.501 to -0.147) |
| z, fixed-horizon p | -3.81, p = 0.00014 | -3.58, p = 0.00034 |
| O'Brien-Fleming looks (z) | -2.25, -1.72, **-2.49**, -3.81 | -0.26, -2.46, **-3.05**, -3.58 |
| Boundary crossed | look 3 (\|z\| > 2.36) | look 3 (\|z\| > 2.36) |
| Sample ratio (SRM p) | 0.757, pass | 0.472, pass |
| Flag rate A / B (capacity parity, 1.5 pt) | 14.67% / 14.45%, pass | 14.59% / 14.52%, pass |
| Sticky assignment | 0 violations, pass | 0 violations, pass |
| Latency, batch replay p95 A / B | 190.3 / 327.5 ms, difference 137.2 ms, **fail** | 144.3 / 166.6 ms, difference 22.3 ms, pass |
| Latency, single request p95 through the router | 74.0 ms | 15.4 ms, pass |
| Decision (pre-registered rule) | **Keep A** (rule 3: fix B, re-test) | **Ship B** (rule 2) |

Sources: [reports/exp1/results/summary.md](reports/exp1/results/summary.md),
[reports/exp2/results/summary.md](reports/exp2/results/summary.md), and the JSON files next to them.
Simulator ground truth for both experiments: -0.297 points.

![Grafana dashboard at the end of the confirmatory experiment](docs/img/grafana_exp2_dashboard.png)

*Provisioned Grafana dashboard at the end of experiment 2: decision, validity, outcome with the
pre-registered looks, service guardrails, model versions. The screenshot was taken before the promotion,
so the champion alias still points to version 1.*

## Architecture

One image for every Python service; the compose `command` selects the role. Details and design
decisions: [docs/architecture.md](docs/architecture.md).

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

### Where each requirement of the P2 brief is implemented

| Requirement | Implementation |
|---|---|
| Compose stack on a laptop: router, variant-a, variant-b, MLflow, Prometheus, Grafana | [compose.yaml](compose.yaml) |
| Router written in FastAPI | [src/readmit_ab/serving/router.py](src/readmit_ab/serving/router.py) |
| Both variants run the same image and load `@champion` / `@challenger` | [docker/Dockerfile](docker/Dockerfile), [src/readmit_ab/serving/variant.py](src/readmit_ab/serving/variant.py), `ALIAS_BY_VARIANT` in [src/readmit_ab/config.py](src/readmit_ab/config.py) |
| Traffic simulator replaying the test split with stable user ids at a configurable rate | [src/readmit_ab/simulator.py](src/readmit_ab/simulator.py) (`--mode single --rate N`, `--day-seconds`, 2% repeat visits to exercise stickiness) |
| Every metric carries a `variant` label; Grafana shows A and B side by side | metrics in `router.py`, `variant.py`, [src/readmit_ab/analyzer.py](src/readmit_ab/analyzer.py); [monitoring/grafana/dashboards/readmission_ab.json](monitoring/grafana/dashboards/readmission_ab.json) |
| Models: A = logistic regression on a few basic features, B = gradient boosting on all features, registered and served | [src/readmit_ab/features.py](src/readmit_ab/features.py), [src/readmit_ab/train.py](src/readmit_ab/train.py) |
| Split by patient, 70/15/15, fixed seed | [src/readmit_ab/data.py](src/readmit_ab/data.py) (seed 42; 48,990 / 10,498 / 10,499 patients) |
| Offline check that B ranks better (AUC, recall in the top 15%) | offline gate in `train.py`; numbers in [docs/model_card_v1_v2.md](docs/model_card_v1_v2.md) |
| Sticky hash-based randomisation in the router, by `patient_nbr` | [src/readmit_ab/assignment.py](src/readmit_ab/assignment.py). Deliberate deviation: the hashed unit is the virtual patient `"<patient_nbr>:<clone>"`, not the bare `patient_nbr`, because hashing the real id under sampling with replacement invalidates the z-test (finding 2) |
| Exposure log (patient, variant, score, flagged) in SQLite | [src/readmit_ab/serving/exposure_log.py](src/readmit_ab/serving/exposure_log.py) |
| Enough traffic: sampling with replacement, stated | `simulator.py`; [docs/simulated_outcome.md](docs/simulated_outcome.md) section 6; [replacement trap study](src/readmit_ab/analysis/replacement_trap.py) |
| Simulated outcome, designed and documented | [src/readmit_ab/outcome.py](src/readmit_ab/outcome.py), [docs/simulated_outcome.md](docs/simulated_outcome.md) |
| Experiment design written before launch: primary metric, latency guardrail, power analysis, fixed duration | [docs/experiment_design.md](docs/experiment_design.md) (tags `prereg-v1`, `prereg-v2`); [src/readmit_ab/stats/power.py](src/readmit_ab/stats/power.py), [src/readmit_ab/analysis/power_analysis.py](src/readmit_ab/analysis/power_analysis.py) |
| Two-proportion z-test and confidence interval | [src/readmit_ab/stats/tests.py](src/readmit_ab/stats/tests.py), [src/readmit_ab/analysis/ab_analysis.py](src/readmit_ab/analysis/ab_analysis.py) |
| Sample-ratio-mismatch check | `stats/tests.py`; alert `ABSampleRatioMismatch` in [monitoring/prometheus/rules.yml](monitoring/prometheus/rules.yml) |
| Peeking simulation | [src/readmit_ab/analysis/peeking.py](src/readmit_ab/analysis/peeking.py), [src/readmit_ab/stats/sequential.py](src/readmit_ab/stats/sequential.py) |
| Bonus: Thompson-sampling bandit, regret against the A/B test | [src/readmit_ab/stats/bandit.py](src/readmit_ab/stats/bandit.py), [src/readmit_ab/analysis/bandit.py](src/readmit_ab/analysis/bandit.py); live mode `ALLOCATION_MODE=thompson` in the router |
| Short report with the statistical decision and its justification | [report/report.pdf](report/report.pdf), [reports/results/summary.md](reports/results/summary.md), [reports/results/decision.json](reports/results/decision.json), [docs/decision_memo.md](docs/decision_memo.md) |
| Grafana screenshot | [docs/img/grafana_exp2_dashboard.png](docs/img/grafana_exp2_dashboard.png) |
| Live demo | `./tasks.ps1 demo -Fresh` or `make demo FRESH=1` |

Beyond the brief: guardrails shared between the live analyzer and the offline analysis
([src/readmit_ab/stats/guardrails.py](src/readmit_ab/stats/guardrails.py)), group-sequential and
always-valid inference, triggered analysis, CUPED and cluster-robust estimators, a verified fast scoring
path ([src/readmit_ab/serving/fastpath.py](src/readmit_ab/serving/fastpath.py)), and a guarded promotion
command ([src/readmit_ab/promote.py](src/readmit_ab/promote.py)).

## Quick start

Requirements: Docker Desktop or Docker Engine with Compose v2.24+. No GPU, and no Python on the host:
everything runs in containers. Developed and run on one laptop (i7-11800H, 16 GB of RAM, Windows 11),
CPU only, budget 0 USD; this is the reference machine for the durations below.

| Step | Windows (PowerShell) | Linux / macOS | Duration on the reference laptop |
|---|---|---|---|
| Build the image | `./tasks.ps1 build` | `make build` | a few minutes, once |
| Start the core stack | `./tasks.ps1 up` | `make up` | about 1 min |
| Train and register A and B | `./tasks.ps1 train` | `make train` | a few minutes (downloads the dataset on first run, checksum verified) |
| Live demo (60,000 patients, 28 simulated days) | `./tasks.ps1 demo -Fresh` | `make demo FRESH=1` | about 3 min of traffic at 6 s per simulated day |
| Full pre-registered replay (360,000 patients) | `./tasks.ps1 simulate --day-seconds 12 --label-delay-days 1` | `make simulate SIM_ARGS="--day-seconds 12 --label-delay-days 1"` | 338 s measured |
| Offline studies and analysis of the exposure log | `./tasks.ps1 analyze` | `make analyze` | several minutes (Monte Carlo); `--fast` for a smoke run |
| Promote B (refused unless the decision is `ship_b`) | `./tasks.ps1 promote` | `make promote` | seconds; the service reloads within 30 s |
| Roll back | `./tasks.ps1 rollback` | `make rollback` | seconds |
| Unit tests | `./tasks.ps1 test` | `make test` | about 2 min |
| Lint and format check (whole repository, as in CI) | `./tasks.ps1 lint` | `make lint` | seconds |
| Stop (keep volumes) / delete volumes | `./tasks.ps1 down` / `clean` | `make down` / `make clean` | |

If PowerShell blocks scripts: `powershell -ExecutionPolicy Bypass -File .\tasks.ps1 demo`.
`demo` starts the stack, trains if no model is registered, and runs a paced simulation, so it is the only
command needed for a first look. A single analysis is selected with
`./tasks.ps1 analyze --only peeking,bandit` or `make analyze ARGS="--only peeking,bandit"`.

| Service | URL |
|---|---|
| Grafana (dashboard *Readmission A/B test*, anonymous read-only) | <http://localhost:3000> |
| MLflow (runs, registry, model cards, fairness tables) | <http://localhost:5000> |
| Prometheus (alerts) | <http://localhost:9090/alerts> |
| Router API documentation | <http://localhost:8080/docs> |
| Router experiment state | <http://localhost:8080/experiment> |

### Reproducing the two experiments

The configuration of each experiment is a file in [experiments/](experiments); the simulator seed is a
command-line argument. Assignment is `sha256(salt:user_id)` and the responder draw is
`sha256(outcome_seed:user_id)`, so a replay with the same three values gives the same patients, the same
arms and the same outcomes.

```powershell
# Experiment 2 (confirmatory, tag prereg-v2). For experiment 1 use readmit-ab-2026-12.env and --seed 42.
Copy-Item experiments\readmit-ab-2026-12b.env .env
./tasks.ps1 up
./tasks.ps1 train                      # only if no model is registered yet
./tasks.ps1 reset-state                # empty exposure log: first exposure wins
./tasks.ps1 simulate --seed 43 --day-seconds 12 --label-delay-days 1
./tasks.ps1 analyze --only ab_analysis,decision
./tasks.ps1 promote
```

```sh
cp experiments/readmit-ab-2026-12b.env .env
make up && make train && make reset-state   # drop "make train" if the models are already registered
make simulate SIM_ARGS="--seed 43 --day-seconds 12 --label-delay-days 1"
make analyze ARGS="--only ab_analysis,decision"
make promote
```

Four things to know. A replay needs the registry in its pre-promotion state (A = version 1 on
`champion`, B = version 2 on `challenger`): after a promotion both aliases point to version 2, so run
`./tasks.ps1 rollback` (`make rollback`) first. `train` always registers two new versions and resets
both aliases, so on an existing registry skip it, or expect versions 3 and 4 in place of 1 and 2.
`analyze` overwrites `reports/results/` and
`reports/figures/`; the results of the two runs are frozen in `reports/exp1/` and `reports/exp2/`.
The pre-registered plan is the state of
[docs/experiment_design.md](docs/experiment_design.md) at the tags: `git show prereg-v1:docs/experiment_design.md`
is the plan before any traffic, `prereg-v2` adds Amendment 1 before the confirmatory traffic. Finally,
the scores of both models are unchanged by the serving fix, so replaying experiment 1 on the current code
reproduces its rates, looks and z, but not its latency failure. The latency numbers of experiment 1
belong to the serving code of commit `90caa03`; they are kept in [reports/exp1/](reports/exp1/results).
The single-request benchmark is
`docker compose run --rm -v "${PWD}/scripts:/app/scripts:ro" tools python scripts/latency_benchmark.py`
(run it against a scratch exposure log).

## Findings

### 1. The design constraint: 38 years of patients

The test measures a recall gap indirectly: `effect = -p * base_rate * (recall_B - recall_A)`. With the
validation numbers (base rate 8.68%, recall at 15% capacity 19.3% against 30.6%, p = 0.30) the expected
effect is -0.294 points, which needs 133,774 patients per arm for 80% power. At about 7,000 eligible
discharges per year that is 38 years of intake. The planned 180,000 per arm gives 90% power for the
expected effect. A real hospital could not run this test; the simulator replays the 10,499 test patients
with replacement, which makes the next two findings necessary.

![Power curves](reports/figures/power_curves.png)

### 2. The replacement trap

If the router hashed the real `patient_nbr` while patients are drawn with replacement, every copy of a
patient would land in the same arm and the arms would be two fixed groups of about 5,250 people. At
n = 1,000,000 the naive z-test then rejects a true null 85% of the time. A cluster-robust standard error
restores 5.8%, but the detectable effect stops improving at 1.73 points, six times the effect we look
for. The unit of randomisation is therefore the virtual patient `"<patient_nbr>:<clone>"` (naive
false-positive rate 4.9% at the same n), and the analysis still reports a cluster-robust interval on the
real patient as a check (experiment 2: -0.526 to -0.122, design effect 1.30).

![Replacement trap](reports/figures/replacement_trap.png)

### 3. Peeking, and why the looks were fixed in advance

Under the null, stopping at the first day with p < 0.05 gives a 27.5% false-positive rate over 28 daily
looks (20,000 simulated experiments). Four weekly looks with O'Brien-Fleming boundaries (Lan-DeMets
spending) hold 4.6% and keep 90.5% power against 91.1% for the fixed horizon, with an expected stop on
day 21. The always-valid mSPRT with daily looks holds 1.3% at the price of 69% power; it is displayed
between looks and never decides.

![False-positive rate under peeking](reports/figures/peeking_fpr.png)

### 4. Experiment 1: the model won and we still said no

B crossed the boundary at look 3 (z = -2.49 against 2.36) and ended at -0.343 points (95% CI -0.520 to
-0.167), z = -3.81. SRM, capacity parity and stickiness passed. The latency guardrail did not: on batch
calls the p95 of B was 327.5 ms against 190.3 ms for A, a difference of 137.2 ms for a budget of 100 ms.
Rule 3 of the pre-registration applies: keep A, fix B, re-test. One caveat on our own plan: `prereg-v1`
gave two latency measurements without saying which one decides, and the single-request p95 through the
router was 74.0 ms, inside the budget. We applied the stricter reading; Amendment 1 removes the ambiguity
by requiring both.

![Experiment 1: latency per variant](reports/exp1/figures/ab_latency.png)

The same run exposed a defect in our own tooling. The live dashboard said "Ship B" while the offline
analysis said keep A, because the analyzer did not apply the guardrails and decided on an always-valid
p-value shortcut. The analyzer now calls the same guardrail function as the offline analysis and applies
the pre-registered looks (shared code in [src/readmit_ab/stats/](src/readmit_ab/stats)); replayed on the
log of experiment 1 it reports "Keep A - guardrail", as the offline analysis does.

![Dashboard of experiment 1 with the old analyzer](docs/img/grafana_exp1_dashboard.png)

*Evidence of the defect, not a result: this screenshot was taken with the old analyzer and shows the
wrong "Ship B" for experiment 1.*

### 5. Root cause and the exact fast path

The slow part was not the gradient-boosting model. The scikit-learn pipeline of B spends about 50 ms per
call on per-column input validation whatever the batch size (about 50 ms for 1 row, about 57 ms for 512
rows). The trees are not the cost: once the validation is bypassed, a whole request to B takes 4.8 ms at
the median (table below). [serving/fastpath.py](src/readmit_ab/serving/fastpath.py) compiles a
scorer from the fitted pipeline: it builds the input matrix with dictionary lookups and calls the fitted
classifier directly. Model version 2, its threshold and its scores are untouched. Before each hot swap
the service compares the fast scores with the registered pipeline on a probe set (every known category,
unseen categories, NaN, plus and minus infinity; tolerance 1e-12 and identical flags) and falls back to
the pipeline if they differ. The gauge `variant_fast_path` shows which path is serving. The unit tests
assert exact equality of the two paths on synthetic records
([tests/test_fastpath.py](tests/test_fastpath.py)). We also observed identical scores on the 10,499 test
rows during development; that check is not stored as an artifact in this repository.

| Single requests, concurrency 1 | Before (p50 / p95) | After (p50 / p95) |
|---|---|---|
| variant B | 51.2 / 70.2 ms | 4.8 / 9.4 ms |
| variant A | 14.1 / 19.5 ms | 2.6 / 3.8 ms |
| through the router (scores both models) | 56.6 / 74.0 ms | 9.5 / 15.4 ms |

Sources: [before](reports/exp1/results/latency_benchmark.json),
[after](reports/exp2/results/latency_benchmark.json). Two earlier throughput defects were fixed on the
way: concurrent requests are coalesced into one model call (micro-batching), and a missing optional
dependency (`sniffio`) made the HTTP client rescan `sys.path` on every request, about 8 ms each.

### 6. Experiment 2: pre-registered replication, ship B

Replaying the same patients with the same salt would have reproduced experiment 1 by construction.
Amendment 1 (tag `prereg-v2`, committed before the traffic) fixes an independent replication: new
experiment id, new salt, new simulator seed, new responder seed, and both latency measurements must
pass. Result: -0.324 points (95% CI -0.501 to -0.147), z = -3.58, boundary crossed at look 3
(z = -3.05), SRM p = 0.472, flag rates 14.59% and 14.52%, batch p95 difference 22.3 ms (bootstrap 95% CI
3.2 to 38.2), single-request p95 15.4 ms, 0 sticky violations, 0 serving errors. Decision: ship B, about
32 readmissions prevented per 10,000 discharges (95% CI 15 to 50), worth about 491,907 USD per 10,000
discharges (95% CI 222,797 to 761,017) under the assumptions of
[decision.json](reports/results/decision.json): 15,200 USD per readmission, 25 USD per call, the same
1,500 calls in both arms. The promotion moved the `champion`
alias from version 1 to version 2; the champion service loaded version 2 without restart or rebuild.

![Experiment 2: cumulative effect and looks](reports/figures/ab_cumulative_effect.png)

### 7. Triggered analysis: the same answer from a fifth of the patients

Shadow scoring logs what the other model would have said. The two models disagree on 20.0% of patients,
and only those can have a different outcome between arms. Restricting the comparison to them and scaling
back gives -0.341 points (95% CI -0.438 to -0.244): half-width 0.097 against 0.177 for the primary test,
a variance reduction of 3.36, i.e. the same precision with about 3.4 times fewer patients. CUPED on the
champion score gains almost nothing here (variance reduction 1.003): the score is weakly correlated with
the outcome (rho = 0.058). All five estimators cover the ground truth of -0.297 points.

![Estimators against the ground truth](reports/figures/ab_estimators_forest.png)

### 8. Bandit: what the A/B test costs

Over 56 days and 720,000 patients (500 runs), a permanent 50/50 split costs 1,071 readmissions more than
always serving B, test-then-commit costs 538 and Thompson sampling 226. Thompson ends on the wrong arm in
0.0% of runs, test-then-commit in 0.2%. The price of the bandit is inference: its allocation depends on
the outcomes, so its effect estimate needs inverse-propensity weighting (the propensity is logged with
each exposure).

![Cumulative regret](reports/figures/bandit_regret.png)

### 9. What the replay cannot buy

Virtual patients buy power for the population defined by the test split, not for the hospital.
Treating the 10,499 real patients as a sample, the true effect is known only to plus or minus 0.10
points (bootstrap, 5,000 resamples). The A/B interval at the planned n is plus or minus 0.18 points, so
the experiment is still the wider of the two; beyond 600,588 patients per arm the replay would be more
precise than the population it replays, and more traffic would be false precision.

![Population uncertainty](reports/figures/population_uncertainty.png)

## Repository layout

```
.
├── compose.yaml              core stack and the train / sim / tools profiles
├── compose.dev.yaml          overlay that runs the services on the working tree
├── docker/Dockerfile         the single image (Python 3.12)
├── Makefile, tasks.ps1       the same tasks for Linux/macOS and Windows
├── experiments/              .env file of each experiment that was run
├── src/readmit_ab/
│   ├── config.py             one Settings object shared by every process
│   ├── data.py               download, cleaning (Strack et al. 2014), split by patient
│   ├── features.py, train.py models A and B, offline gate, registration, model card
│   ├── assignment.py         sticky hash assignment (pure function)
│   ├── outcome.py            potential-outcomes model of the call
│   ├── simulator.py          virtual patients, delayed outcomes
│   ├── analyzer.py           live statistics exported as Prometheus gauges
│   ├── promote.py            guarded promotion and rollback
│   ├── serving/              router, variant service, exposure log, fast path
│   ├── stats/                tests, power, sequential, guardrails, triggered, CUPED, cluster, bandit, twin
│   └── analysis/             offline studies, ab_analysis, decision, run_all
├── tests/                    525 unit tests, no dataset or running stack needed
├── scripts/                  latency benchmark
├── monitoring/
│   ├── prometheus/           scrape configuration and 7 alert rules
│   └── grafana/              provisioned datasource and dashboard
├── docs/                     architecture, pre-registration, outcome model, runbook, model cards, decision memo
├── reports/
│   ├── figures/, results/    offline studies and the current (experiment 2) analysis
│   ├── exp1/, exp2/          frozen figures and results of each experiment
│   └── runs/                 simulator manifests of the two runs
├── report/                   written report (Typst source and PDF)
├── slides/                   presentation, speaker script and the script that builds the deck
└── .github/                  CI workflow, pull request template, dependabot
```

## Documentation

| Document | Content |
|---|---|
| [report/report.pdf](report/report.pdf) | Written report |
| [slides/readmission_ab_test.pptx](slides/readmission_ab_test.pptx) | Presentation with speaker notes |
| [docs/experiment_design.md](docs/experiment_design.md) | Pre-registration and Amendment 1 |
| [docs/decision_memo.md](docs/decision_memo.md) | One-page decision for the hospital manager |
| [docs/architecture.md](docs/architecture.md) | Services, exposure log, design decisions |
| [docs/simulated_outcome.md](docs/simulated_outcome.md) | Potential-outcomes model and its limits |
| [docs/model_card_v1_v2.md](docs/model_card_v1_v2.md) | Model card of the two registered versions |
| [docs/model_card.md](docs/model_card.md) | Template the training job fills and logs with each MLflow run |
| [docs/runbook.md](docs/runbook.md) | One section per alert; promotion and rollback |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Workflow and the rules that protect a running experiment |

## Testing and CI

525 unit tests in 20 files cover the assignment, the exposure log, the router and the variant service,
the fast path (equality with the pipeline), the statistics (z-test, SRM, power, sequential boundaries,
triggered, CUPED, cluster-robust, bandit), the guardrails, the analyzer, the simulator, the outcome
model and the promotion command. They use synthetic fixtures and need neither the dataset nor a running
stack.

The [CI workflow](.github/workflows/ci.yml) runs four jobs on every push to `main` and every pull
request: ruff lint and format check (ruff 0.17.6, the version pinned in pre-commit), the unit tests on
Python 3.12 with the locked dependencies, static validation of the infrastructure (`docker compose config`
for all profiles, `promtool check config` for the scrape configuration and the alert rules, structure of
the Grafana dashboard), and a build of the image followed by the test suite inside the image that is
deployed.

## Limitations

- **Outcomes are simulated.** The treatment effect is an assumption (p = 0.30, constant, no harm, perfect
  compliance). The experiments validate the platform and the statistical procedure, not the clinical
  benefit of the calls. The monetary value inherits this assumption.
- **Virtual patients buy power for the simulated population only.** The 10,499 real patients fix the
  effect to plus or minus 0.10 points whatever the amount of replayed traffic.
- **Batch replay latency is a proxy.** The 100 ms budget is written for single requests; the batch rule
  bounds what B adds to a call. Both were measured in experiment 2.
- **Shadow scoring is awaited.** The router waits for both models, so client latency includes the slower
  one. This is the price of the triggered analysis.
- **Single router worker.** About 90 to 120 single requests per second (benchmark: 92 at concurrency 1,
  118 at concurrency 4); the batch endpoint averaged 1,086 patients per second over the paced replay of
  experiment 2 (366,939 visits in 337.9 s, pacing included). SQLite has one writer; this design does not scale horizontally as written.
- **The fast path relies on scikit-learn internals.** It is guarded by the load-time self-check and falls
  back to the pipeline, but a scikit-learn upgrade can disable it and bring the 50 ms back.
- **Modest discrimination.** Test AUC 0.584 (A) and 0.653 (B). The models prioritise a fixed number of
  calls; they do not predict who will be readmitted.
- **No fairness audit of the experiment** beyond the exploratory subgroup effects in
  `ab_analysis.json` (11 groups, Bonferroni) and the per-group selection and error rates logged with each
  model. The data are from US hospitals, 1999 to 2008.

## Authors

Group 3: **Abed El Rahmane Jaafir**, **Ghandi Mahmoud**, **Ghadi El Basha**.
Machine Learning Operations (MLOps), Université Saint-Joseph de Beyrouth, ESIB, Fall 2026.
Instructor: Dr Antoine Samaha.

## License and citation

Code under the [MIT license](LICENSE). The dataset is "Diabetes 130-US hospitals for years 1999-2008"
(UCI Machine Learning Repository, CC BY 4.0; Strack et al., 2014); it is downloaded by the training job
and is not redistributed here.

To cite this work, use [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button), or:

> Jaafir, A. E. R., Mahmoud, G., and El Basha, G. (2026). *readmission-ab-test: an A/B testing platform
> for a 30-day hospital readmission model* (version 1.0.0).
> https://github.com/abed-r-j/readmission-ab-test
