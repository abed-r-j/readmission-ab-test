# Runbook: readmission A/B test

One section per alert in `monitoring/prometheus/rules.yml`. Each section says what the alert means, how
to confirm it, and what to do. During an A/B test the first question is always the same:
**is the comparison still valid?** A broken comparison is worse than a slow service, because it produces a
confident wrong decision.

Useful links when the stack is up: Grafana <http://localhost:3000> (dashboard *Readmission A/B test*),
Prometheus <http://localhost:9090/alerts>, MLflow <http://localhost:5000>, router
<http://localhost:8080/experiment>.

## ABSampleRatioMismatch

**Meaning.** The number of patients exposed to A and to B differs from the configured split by more than
chance allows (chi-square test, p < 0.001). The randomisation or the logging is broken.

**Confirm.** Dashboard row *Experiment health*: exposures per variant and SRM p-value.
`GET /experiment` on the router shows the configured share and the live counts.

**Typical causes.** One variant is failing and its exposures are not logged; the salt or the share was
changed mid-test; a client retries only on one arm; the router was restarted with a different
`ALLOCATION_MODE`.

**Action.** Stop reading the outcome metrics: the result is **invalid** while the mismatch stands
(`ab_decision = -1`). Find the cause, fix it, and restart the test with a **new salt**. Do not "correct"
the counts after the fact.

## ABLatencyGuardrail

**Meaning.** The 95th percentile latency of the challenger has stayed above the pre-registered budget
(100 ms) for two minutes.

**Confirm.** Dashboard row *Service guardrails*: p50 / p95 / p99 per variant over the same window.

**Action.** If only B is slow, the challenger fails its guardrail: keep the champion alias where it is
(pre-registered rule 3: keep A, fix B, re-test under a new experiment id and salt). If both variants are
slow, the problem is the host, not the model: check CPU and memory of the containers before concluding
anything about B.

**First thing to check: the fast path.** `variant_fast_path{variant="b"}` must be 1. A value of 0 means
the load-time self-check refused the fast scorer (the variant log says why: `fast path disabled for
version ...`) and the registered pipeline is answering, which is correct but about 50 ms slower per
call. That fixed cost is what failed this guardrail in experiment `readmit-ab-2026-12` (batch p95 of B
137.2 ms above A). The usual cause is a scikit-learn upgrade or a model structure the fast path does not
know. Do not relax the 1e-12 tolerance to get the speed back.

**On the dashboard.** The *Decision* panel applies the same rule as the offline analysis: the
pre-registered O'Brien-Fleming looks decide the outcome (a look counts once its day is over and all its
outcomes have arrived; the always-valid p-value is displayed but does not decide), then the guardrails
are applied by the function the offline analysis calls (`readmit_ab.stats.guardrails`). When the
readmission outcome favours B but a guardrail fails (latency, or capacity parity), it shows
**Keep A - guardrail** (`ab_decision = 3`) instead of *Ship B*, and the *Latency* / *Capacity* panels of
the *Service guardrails* row show which one says FAIL. This alert covers single-patient requests only;
for batch replays the analyzer compares the p95 of whole-batch calls (B minus A, at most 100 ms), so the
panel can say FAIL without this alert firing.

## ABVariantErrors

**Meaning.** More than 1% of the requests routed to one variant fail.

**Why there is no automatic fallback.** The router never silently serves the champion to a patient who
was assigned to the challenger. That would move treated patients into the control experience and bias
the comparison. Failed patients stay in their assigned arm (intention to treat) and are logged with
`served = 0`.

**Action.** `docker compose logs variant-b` (or `variant-a`). Check that the alias still points to a
loadable model version in MLflow. If the challenger is broken, stop the test; rolling back is not needed
because the champion alias never moved.

## ABStickyViolation

**Meaning.** A returning patient was hashed to a different variant than the one stored in the exposure
log. In fixed mode this must never happen.

**Typical causes.** `EXPERIMENT_SALT`, `TREATMENT_SHARE` or `N_BUCKETS` changed while the test was running.

**Action.** Treat as an invalid experiment, exactly like a sample ratio mismatch. Restore the
configuration, restart with a new salt and a fresh exposure log.

## ABCapacityMismatch

**Meaning.** The two variants flag noticeably different shares of patients (more than 1.5 points apart).
The call centre has one capacity (15%). If B flags more patients than A, B can show fewer readmissions
simply because more patients were called.

**Confirm.** Dashboard row *Experiment health*: flag rate per variant.

**Action.** Recompute each model's threshold on recent validation data (the score distribution may have
drifted since the threshold was stored with the model version) and re-register. Report the effect per
call as a sensitivity analysis.

## ABOutcomeFeedStalled

**Meaning.** Exposures keep arriving but no outcome has been received for several minutes.

**Action.** The outcome feed (in this project, the simulator's delayed labels; in production, the
readmission join 30 days after discharge) is down. Service metrics remain valid; outcome metrics are
stale. Do not take a decision until the feed is restored and the backlog has been ingested.

## ABTargetDown

**Meaning.** Prometheus has not been able to scrape one of the services (router, variant-a, variant-b,
analyzer) for more than a minute.

**Confirm.** <http://localhost:9090/targets> shows which target is down and the scrape error.
`docker compose ps` shows whether the container is running and healthy.

**Typical causes.** A variant answers 503 on `/health` and is restarted before any model is registered
(run `make train` / `./tasks.ps1 train` once); a container crashed (`docker compose logs <service>`).

**Action.** Bring the service back. If the target is a variant or the router, check afterwards that no
sample ratio mismatch appeared while it was down: patients routed to a dead variant are logged with
`served = 0` and stay in their arm, so the split must still be the configured one.

## Promoting or rolling back

Promotion is a pointer move in the registry, done by a named person after reading the
[decision memo](decision_memo.md). It is one command, and the command checks the decision first:

| | Windows | Linux / macOS |
|---|---|---|
| Promote the challenger | `./tasks.ps1 promote` | `make promote` |
| Roll back | `./tasks.ps1 rollback` | `make rollback` |

Both run `docker compose --profile tools run --rm tools python -m readmit_ab.promote [--rollback]`.

**What `promote` does.** It reads `reports/results/decision.json` and moves the `champion` alias to the
challenger's version only if the recorded decision is `ship_b` **and** was taken for the experiment the
stack is configured for (`EXPERIMENT_ID` in `.env`). Otherwise it prints `refused: ...` and exits with
code 1; the usual reasons are a decision of `keep_a_guardrail`, a `.env` that still names another
experiment, or an analysis that was not run (`./tasks.ps1 analyze --only ab_analysis,decision`). On
success it stores the old version in the tag `previous_champion_version` of the registered model and the
experiment in `promoted_by_experiment`.

**What `rollback` does.** It moves `champion` back to the version stored in `previous_champion_version`.
It needs no decision file: going back to the previous model must never be blocked.

**What happens in the services.** Each variant polls its alias every 30 s (`RELOAD_INTERVAL_S`), loads
the new version, runs the fast-path self-check and swaps without a restart or a rebuild.

**Verify.** Within about 30 s: dashboard row *Model*, panel *Model versions in service* shows the new
version for the champion; `variant_fast_path` is 1 for both variants; no `ABVariantErrors`. In MLflow the
alias `champion` of `readmission` points to the expected version.

**History.** The recorded decision of experiment `readmit-ab-2026-12` is `keep_a_guardrail`, which the
command refuses (`tests/test_promote.py`). After the confirmatory experiment `readmit-ab-2026-12b`
(decision `ship_b`) it moved `champion` from version 1 to version 2.

**Manual fallback** if the tools container is unavailable (no decision check, so say in the incident
note who did it and why):

```python
from mlflow import MlflowClient

c = MlflowClient("http://localhost:5000")
c.set_registered_model_alias("readmission", "champion", 1)  # back to version 1
```
