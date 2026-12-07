"""Experiment router: randomises patients between the two variants and logs what happened.

Responsibilities, in the order a request goes through them:

1. **Assignment.** A sticky, deterministic hash of ``(salt, user_id)`` (see
   :mod:`readmit_ab.assignment`). In Thompson mode the split moves once per simulated day; a
   returning patient always keeps the arm stored in the exposure log.
2. **Scoring.** The assigned variant is called; with shadow scoring the other variant is called
   concurrently and only logged (counterfactual logging - it never influences the response).
3. **Exposure logging.** One row per patient, first exposure wins, including patients whose
   variant call failed (intention to treat).
4. **Outcome ingestion.** Delayed 30-day outcomes are attached to the logged exposure.

There is deliberately NO fallback to the champion when the assigned variant fails: serving a
treatment patient with the control model would silently move treated patients into the control
experience and bias the intention-to-treat comparison towards zero (and hide the outage). The
request fails with 503, the exposure is logged with ``served = 0`` and an error counter fires.

Run with ``uvicorn readmit_ab.serving.router:app --host 0.0.0.0 --port 8000``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from readmit_ab.assignment import bucket, treatment_buckets
from readmit_ab.config import VARIANTS, Settings, get_settings
from readmit_ab.features import PatientRecord
from readmit_ab.serving.exposure_log import ExposureLog, OutcomeIngest
from readmit_ab.stats.bandit import prob_b_better

logger = logging.getLogger("readmit_ab.router")

MAX_BATCH = 1024
MAX_OUTCOME_BATCH = 100_000
VARIANT_TIMEOUT_S = 5.0
THOMPSON_DRAWS = 20_000
# Upper bound of the in-memory assignment cache. Evicted users are simply looked up in SQLite
# again, so the bound trades memory for a read, never for correctness.
ASSIGNMENT_CACHE_SIZE = 500_000

ENDPOINT_PREDICT = "/predict"
ENDPOINT_PREDICT_BATCH = "/predict/batch"
ENDPOINT_OUTCOME = "/outcome"
ENDPOINT_OUTCOME_BATCH = "/outcome/batch"
# Label value used when a request cannot be attributed to an arm (outcome of an unknown user).
NO_VARIANT = "none"

META_PI_B = "thompson_pi_b"
META_SIM_DAY = "thompson_sim_day"

_OTHER = {"a": "b", "b": "a"}
_JSON_HEADERS = {"content-type": "application/json"}

LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.0)
SCORE_BUCKETS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


# --------------------------------------------------------------------------- API schemas


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=128)
    sim_day: int = Field(default=0, ge=0)
    features: PatientRecord


class BatchItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=128)
    features: PatientRecord


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sim_day: int = Field(default=0, ge=0)
    items: list[BatchItem] = Field(min_length=1, max_length=MAX_BATCH)


class OutcomeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1, max_length=128)
    readmitted: bool
    sim_day: int = Field(default=0, ge=0)


class OutcomeBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[OutcomeRequest] = Field(min_length=1, max_length=MAX_OUTCOME_BATCH)


# --------------------------------------------------------------------------- metrics


class RouterMetrics:
    """All router metrics; every one carries a ``variant`` label so A and B plot side by side.

    Label values are restricted to small closed sets (variant, endpoint, status). User or patient
    identifiers are never used as labels: each distinct value creates a time series, so an
    identifier would explode Prometheus' memory and leak patient-level data into monitoring.
    """

    def __init__(self, registry: CollectorRegistry) -> None:
        self.registry = registry
        self.requests = Counter(
            "router_requests_total",
            "Patients handled, by assigned variant, endpoint and HTTP status.",
            ["variant", "endpoint", "status"],
            registry=registry,
        )
        self.request_seconds = Histogram(
            "router_request_seconds",
            "Duration of the call to the assigned variant (the shadow call is excluded).",
            ["variant", "endpoint"],
            buckets=LATENCY_BUCKETS,
            registry=registry,
        )
        self.exposures = Counter(
            "router_exposures_total",
            "First exposures (unique patients randomised), served or not.",
            ["variant"],
            registry=registry,
        )
        self.flagged = Counter(
            "router_flagged_total",
            "First exposures flagged for a follow-up call.",
            ["variant"],
            registry=registry,
        )
        self.outcomes = Counter(
            "router_outcomes_total", "Outcomes stored.", ["variant", "readmitted"], registry=registry
        )
        self.score = Histogram(
            "router_score",
            "Risk score returned at first exposure.",
            ["variant"],
            buckets=SCORE_BUCKETS,
            registry=registry,
        )
        self.variant_errors = Counter(
            "router_variant_errors_total",
            "Patients whose assigned variant failed (no fallback: answered with an error).",
            ["variant"],
            registry=registry,
        )
        self.shadow_errors = Counter(
            "router_shadow_errors_total",
            "Failed shadow (counterfactual) calls; these never affect the response.",
            ["variant"],
            registry=registry,
        )
        self.repeats = Counter(
            "router_repeat_requests_total",
            "Requests from already exposed patients.",
            ["variant"],
            registry=registry,
        )
        self.sticky_violations = Counter(
            "router_sticky_violations_total",
            "Repeat requests whose hash assignment differs from the logged one (must stay 0).",
            ["variant"],
            registry=registry,
        )
        self.allocation_share = Gauge(
            "router_allocation_share",
            "Current traffic share of each variant.",
            ["variant"],
            registry=registry,
        )
        # Create the per-variant series at zero so dashboards and alert rules (rate, ratios) have
        # a value before the first event instead of "no data".
        for variant in VARIANTS:
            for metric in (
                self.exposures,
                self.flagged,
                self.variant_errors,
                self.shadow_errors,
                self.repeats,
                self.sticky_violations,
            ):
                metric.labels(variant)


# --------------------------------------------------------------------------- internals


@dataclass(slots=True)
class _Assignment:
    variant: str
    propensity: float
    bucket: int
    repeat: bool


@dataclass(slots=True)
class _Reply:
    """Normalised answer of one variant call (single or batch)."""

    seconds: float
    scores: list[float] | None = None
    flags: list[bool] | None = None
    model_version: str | None = None
    error: str | None = None


def _dumps(payload: Any) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode()


def _parse_reply(path: str, payload: Any, expected: int) -> tuple[list[float], list[bool], str]:
    """Extract scores/flags from a variant response and check them against the request size."""
    if path == ENDPOINT_PREDICT:
        scores, flags = [payload["score"]], [payload["flagged"]]
    else:
        scores, flags = payload["scores"], payload["flagged"]
    if len(scores) != expected or len(flags) != expected:
        raise ValueError(f"expected {expected} predictions, got {len(scores)} scores and {len(flags)} flags")
    return [float(s) for s in scores], [bool(f) for f in flags], str(payload["model_version"])


class ExperimentRouter:
    """State and logic of the experiment, independent of the HTTP layer."""

    def __init__(
        self, settings: Settings, log: ExposureLog, client: httpx.AsyncClient, metrics: RouterMetrics
    ) -> None:
        self.settings = settings
        self.log = log
        self.client = client
        self.metrics = metrics
        self._urls = {"a": settings.variant_a_url.rstrip("/"), "b": settings.variant_b_url.rstrip("/")}
        self._thompson = settings.allocation_mode == "thompson"
        self._n_buckets = settings.n_buckets
        self._b_buckets = treatment_buckets(settings.treatment_share, settings.n_buckets)
        # Realised share of B in fixed mode: the bucket count is rounded, so this (not the
        # configured share) is the exact assignment probability to log as propensity.
        self.pi_b = self._b_buckets / self._n_buckets
        self.max_sim_day = -1
        self._day_lock = asyncio.Lock()
        self._cache: OrderedDict[str, tuple[str, float]] = OrderedDict()
        if self._thompson:
            self._restore_allocation()
        self._publish_share()

    # ------------------------------------------------------------- allocation (Thompson)

    def _restore_allocation(self) -> None:
        """Resume the bandit after a restart instead of silently going back to 50/50."""
        stored_share = self.log.get_meta(META_PI_B)
        stored_day = self.log.get_meta(META_SIM_DAY)
        if stored_share is not None and stored_day is not None:
            self._set_share(float(stored_share))
            self.max_sim_day = int(stored_day)

    def _quantise(self, share: float) -> int:
        """Number of buckets sent to B for a target share, keeping at least one bucket per arm.

        Users are assigned by comparing an integer bucket with this count, so the probability of B
        is exactly ``count / n_buckets``. Logging that value (not the unrounded posterior
        probability) keeps the propensity equal to the true assignment probability, which the
        inverse-propensity estimators rely on.
        """
        count = treatment_buckets(min(max(share, 0.0), 1.0), self._n_buckets)
        return min(max(count, 1), max(self._n_buckets - 1, 1))

    def _set_share(self, share: float) -> None:
        self._b_buckets = self._quantise(share)
        self.pi_b = self._b_buckets / self._n_buckets

    def _publish_share(self) -> None:
        self.metrics.allocation_share.labels("a").set(1.0 - self.pi_b)
        self.metrics.allocation_share.labels("b").set(self.pi_b)

    def _recompute_share(self, sim_day: int) -> float:
        """Thompson share of B from the outcomes received so far (blocking: runs in a worker thread).

        ``pi_b = P(theta_b < theta_a)`` under independent ``Beta(1 + readmissions, 1 + non-readmissions)``
        posteriors, i.e. the probability that B is the better arm. The floor keeps both arms alive so
        the estimate of the losing arm keeps improving and inverse-propensity weights stay bounded.
        The generator is seeded with ``(seed, sim_day)``: the share of a day is reproducible from the
        log alone, whatever the number of restarts.
        """
        counts = self.log.counts()
        outcomes, readmissions = counts["outcomes"], counts["readmissions"]
        if outcomes["a"] + outcomes["b"] == 0:
            share = self.pi_b
        else:
            rng = np.random.default_rng([self.settings.seed, sim_day])
            probability = prob_b_better(
                readmissions["a"],
                outcomes["a"] - readmissions["a"],
                readmissions["b"],
                outcomes["b"] - readmissions["b"],
                rng,
                n_draws=THOMPSON_DRAWS,
                lower_is_better=True,
            )
            floor = self.settings.thompson_min_share
            clipped = float(min(max(float(probability), floor), 1.0 - floor))
            share = self._quantise(clipped) / self._n_buckets
        self.log.set_meta(META_PI_B, repr(share))
        self.log.set_meta(META_SIM_DAY, str(sim_day))
        self.log.set_meta(f"{META_PI_B}_day_{sim_day}", repr(share))
        return share

    async def _advance_day(self, sim_day: int) -> None:
        """Update the allocation once per simulated day (outcomes are delayed, so a daily batch
        update loses nothing compared with a per-request update and keeps the hot path lock-free)."""
        if sim_day <= self.max_sim_day:
            return
        if not self._thompson:
            self.max_sim_day = sim_day
            return
        async with self._day_lock:
            if sim_day <= self.max_sim_day:
                return
            self._set_share(await asyncio.to_thread(self._recompute_share, sim_day))
            self.max_sim_day = sim_day
            self._publish_share()
            logger.info("sim_day %d: allocation share of B set to %.4f", sim_day, self.pi_b)

    # ------------------------------------------------------------------- assignment

    def _hash_variant(self, user_bucket: int) -> str:
        # Same integer comparison in both modes; in Thompson mode ``_b_buckets`` moves once a day.
        return "b" if user_bucket < self._b_buckets else "a"

    def _remember(self, user_id: str, assigned: tuple[str, float]) -> None:
        self._cache[user_id] = assigned
        if len(self._cache) > ASSIGNMENT_CACHE_SIZE:
            self._cache.popitem(last=False)

    async def _resolve(self, user_ids: Sequence[str]) -> list[_Assignment]:
        """Assign every user of a request with at most ONE round trip to SQLite.

        Lookup order: in-memory cache, then exposure log, then the hash. Everything after the
        single ``await`` is synchronous, so two concurrent requests for the same new user cannot
        interleave between "not found" and "remember": exactly one of them creates the assignment
        and the other one sees it as a repeat.
        """
        missing = [u for u in dict.fromkeys(user_ids) if u not in self._cache]
        logged = await asyncio.to_thread(self.log.get_assignments, missing) if missing else {}

        salt = self.settings.experiment_salt
        resolved: list[_Assignment] = []
        for user_id in user_ids:
            user_bucket = bucket(user_id, salt, self._n_buckets)
            hashed = self._hash_variant(user_bucket)
            known = self._cache.get(user_id)
            if known is None and user_id in logged:
                known = logged[user_id]
                self._remember(user_id, known)
            if known is None:
                propensity = self.pi_b if hashed == "b" else 1.0 - self.pi_b
                self._remember(user_id, (hashed, propensity))
                resolved.append(_Assignment(hashed, propensity, user_bucket, repeat=False))
                continue
            variant, propensity = known
            self.metrics.repeats.labels(variant).inc()
            if not self._thompson and hashed != variant:
                # The log wins (the patient keeps the experience they already had) but the mismatch
                # means the salt or the split changed mid-experiment: surface it loudly.
                self.metrics.sticky_violations.labels(variant).inc()
                logger.error("sticky violation: a logged %s user now hashes to %s", variant, hashed)
            resolved.append(_Assignment(variant, propensity, user_bucket, repeat=True))
        return resolved

    # ---------------------------------------------------------------------- scoring

    async def _call(self, variant: str, path: str, content: bytes, expected: int) -> _Reply:
        """POST to one variant; failures are returned as data so one arm cannot fail the other."""
        start = time.perf_counter()
        try:
            response = await self.client.post(
                f"{self._urls[variant]}{path}", content=content, headers=_JSON_HEADERS
            )
            seconds = time.perf_counter() - start
            if response.status_code != 200:
                return _Reply(seconds, error=f"variant {variant} answered HTTP {response.status_code}")
            scores, flags, version = _parse_reply(path, response.json(), expected)
            return _Reply(seconds, scores, flags, version)
        except httpx.HTTPError as exc:
            error = f"variant {variant} unreachable: {type(exc).__name__}"
            return _Reply(time.perf_counter() - start, error=error)
        except (KeyError, TypeError, ValueError) as exc:
            error = f"variant {variant} sent an invalid response: {exc}"
            return _Reply(time.perf_counter() - start, error=error)

    async def serve(
        self, endpoint: str, sim_day: int, user_ids: Sequence[str], records: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Assign, score and log a group of patients; returns one result dict per patient, in order.

        The whole group costs a constant number of awaits (one assignment lookup, the variant
        calls, one exposure insert) whatever its size: nothing is awaited per patient.
        """
        await self._advance_day(sim_day)
        assignments = await self._resolve(user_ids)
        n = len(user_ids)
        path = ENDPOINT_PREDICT if endpoint == ENDPOINT_PREDICT else ENDPOINT_PREDICT_BATCH
        members = {v: [i for i, a in enumerate(assignments) if a.variant == v] for v in VARIANTS}

        def body(selected: Sequence[dict[str, Any]]) -> bytes:
            if path == ENDPOINT_PREDICT:
                return _dumps({"features": selected[0]})
            return _dumps({"records": list(selected)})

        replies: dict[str, _Reply] = {}
        if self.settings.shadow_scoring:
            # Both variants score every patient: the assigned one for the response, the other one
            # for the counterfactual columns. The payload is serialised once and sent twice.
            content = body(records)
            answered = await asyncio.gather(*(self._call(v, path, content, n) for v in VARIANTS))
            replies = dict(zip(VARIANTS, answered, strict=True))
            position = list(range(n))
        else:
            active = [v for v in VARIANTS if members[v]]
            answered = await asyncio.gather(
                *(
                    self._call(v, path, body([records[i] for i in members[v]]), len(members[v]))
                    for v in active
                )
            )
            replies = dict(zip(active, answered, strict=True))
            position = [0] * n
            for indices in members.values():
                for rank, i in enumerate(indices):
                    position[i] = rank

        metrics = self.metrics
        experiment_id = self.settings.experiment_id
        now = time.time()
        results: list[dict[str, Any]] = []
        rows: list[dict[str, Any]] = []
        tally = {v: {"ok": 0, "failed": 0, "new": 0, "flagged": 0} for v in VARIANTS}
        for i, (user_id, assigned) in enumerate(zip(user_ids, assignments, strict=True)):
            variant = assigned.variant
            reply = replies[variant]
            shadow = replies.get(_OTHER[variant]) if self.settings.shadow_scoring else None
            served = reply.error is None
            result: dict[str, Any] = {
                "user_id": user_id,
                "experiment_id": experiment_id,
                "variant": variant,
                "model_version": reply.model_version,
                "score": reply.scores[position[i]] if served else None,
                "flagged": reply.flags[position[i]] if served else None,
                "propensity": assigned.propensity,
                "repeat": assigned.repeat,
            }
            if served:
                tally[variant]["ok"] += 1
            else:
                tally[variant]["failed"] += 1
                result["error"] = reply.error
            results.append(result)
            if assigned.repeat:
                continue
            shadow_ok = shadow is not None and shadow.error is None
            tally[variant]["new"] += 1
            if served:
                tally[variant]["flagged"] += int(result["flagged"])
                metrics.score.labels(variant).observe(result["score"])
            rows.append(
                {
                    "user_id": user_id,
                    "patient_nbr": user_id.split(":")[0],
                    "variant": variant,
                    "bucket": assigned.bucket,
                    "propensity": assigned.propensity,
                    "sim_day": sim_day,
                    "score": result["score"],
                    "flagged": result["flagged"],
                    "score_shadow": shadow.scores[position[i]] if shadow_ok else None,
                    "flagged_shadow": shadow.flags[position[i]] if shadow_ok else None,
                    "model_version": reply.model_version,
                    # Time the patient's request spent waiting for the assigned variant. In a batch
                    # this is the duration of the whole batch call: that is the latency the caller
                    # experienced, and it keeps a per-request slowdown of one variant visible.
                    "latency_ms": reply.seconds * 1000.0,
                    "served": int(served),
                    "ts": now,
                }
            )
        if rows:
            await asyncio.to_thread(self.log.add_exposures, rows)

        for variant, reply in replies.items():
            if members[variant]:
                metrics.request_seconds.labels(variant, endpoint).observe(reply.seconds)
            if reply.error is not None and self.settings.shadow_scoring and members[_OTHER[variant]]:
                # This call was (also) the counterfactual call of the other arm's patients: their
                # shadow columns stay NULL, which the analysis must know about.
                metrics.shadow_errors.labels(variant).inc()
        for variant, counted in tally.items():
            if counted["ok"]:
                metrics.requests.labels(variant, endpoint, "200").inc(counted["ok"])
            if counted["failed"]:
                metrics.requests.labels(variant, endpoint, "503").inc(counted["failed"])
                metrics.variant_errors.labels(variant).inc(counted["failed"])
            if counted["new"]:
                metrics.exposures.labels(variant).inc(counted["new"])
            if counted["flagged"]:
                metrics.flagged.labels(variant).inc(counted["flagged"])
        return results

    # --------------------------------------------------------------------- outcomes

    async def record_outcomes(self, endpoint: str, rows: Sequence[dict[str, Any]]) -> OutcomeIngest:
        ingest = await asyncio.to_thread(self.log.record_outcomes, rows)
        for variant, split in ingest.by_variant.items():
            self.metrics.outcomes.labels(variant, "true").inc(split[1])
            self.metrics.outcomes.labels(variant, "false").inc(split[0])
            self.metrics.requests.labels(variant, endpoint, "200").inc(split[0] + split[1])
        if ingest.unknown:
            self.metrics.requests.labels(NO_VARIANT, endpoint, "404").inc(ingest.unknown)
        return ingest

    # ------------------------------------------------------------------ introspection

    async def describe_assignment(self, user_id: str) -> dict[str, Any]:
        """Where a user is (log) or would be (hash) assigned; never creates an exposure."""
        user_bucket = bucket(user_id, self.settings.experiment_salt, self._n_buckets)
        known = self._cache.get(user_id)
        if known is None:
            known = await asyncio.to_thread(self.log.get_assignment, user_id)
        if known is not None:
            variant, propensity = known
            source = "log"
        else:
            variant = self._hash_variant(user_bucket)
            propensity = self.pi_b if variant == "b" else 1.0 - self.pi_b
            source = "hash"
        return {
            "user_id": user_id,
            "variant": variant,
            "bucket": user_bucket,
            "propensity": propensity,
            "sticky_source": source,
        }

    async def describe_experiment(self) -> dict[str, Any]:
        settings = self.settings
        counts = await asyncio.to_thread(self.log.counts)
        return {
            "experiment_id": settings.experiment_id,
            # The salt itself stays private (knowing it lets a client predict its arm); the
            # fingerprint is enough to check that two replicas run the same randomisation.
            "salt_fingerprint": hashlib.sha256(settings.experiment_salt.encode()).hexdigest()[:12],
            "allocation_mode": settings.allocation_mode,
            "treatment_share": settings.treatment_share,
            "n_buckets": settings.n_buckets,
            "thompson_min_share": settings.thompson_min_share,
            "shadow_scoring": settings.shadow_scoring,
            "capacity_share": settings.capacity_share,
            "planned_n_per_arm": settings.planned_n_per_arm,
            "planned_days": settings.planned_days,
            "pi_b": self.pi_b,
            "allocation_share": {"a": 1.0 - self.pi_b, "b": self.pi_b},
            "max_sim_day": self.max_sim_day,
            "counts": counts,
        }


# --------------------------------------------------------------------------- application


def create_app(
    settings: Settings | None = None,
    exposure_log: ExposureLog | None = None,
    client: httpx.AsyncClient | None = None,
    registry: CollectorRegistry | None = None,
) -> FastAPI:
    """Build the router application.

    ``exposure_log`` and ``client`` can be injected (tests plug fake variants through
    ``httpx.MockTransport`` / ``ASGITransport``); resources created here are closed on shutdown,
    injected ones are left to their owner. Each app gets its own metrics registry unless one is
    given, so several apps can coexist in one process without duplicate-metric errors.
    """
    settings = settings or get_settings()
    owns_log = exposure_log is None
    owns_client = client is None
    log = exposure_log if exposure_log is not None else ExposureLog(settings.exposure_db)
    http = (
        client
        if client is not None
        else httpx.AsyncClient(
            timeout=httpx.Timeout(VARIANT_TIMEOUT_S),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )
    )
    metrics = RouterMetrics(registry if registry is not None else CollectorRegistry())
    experiment = ExperimentRouter(settings, log, http, metrics)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_client:
                await http.aclose()
            if owns_log:
                log.close()

    api = FastAPI(
        title="Readmission A/B test - experiment router",
        description="Sticky randomisation between champion and challenger, exposure and outcome logging.",
        version="1.0.0",
        lifespan=lifespan,
    )
    api.state.experiment = experiment

    @api.post(ENDPOINT_PREDICT)
    async def predict(request: PredictRequest) -> JSONResponse:
        """Score one patient with the variant they are assigned to."""
        (result,) = await experiment.serve(
            ENDPOINT_PREDICT, request.sim_day, [request.user_id], [request.features.model_dump()]
        )
        if "error" in result:
            return JSONResponse({"detail": result.pop("error"), **result}, status_code=503)
        return JSONResponse(result)

    @api.post(ENDPOINT_PREDICT_BATCH)
    async def predict_batch(request: BatchPredictRequest) -> JSONResponse:
        """Score up to 1024 patients; a failing variant yields per-item ``{"error": ...}`` results."""
        results = await experiment.serve(
            ENDPOINT_PREDICT_BATCH,
            request.sim_day,
            [item.user_id for item in request.items],
            [item.features.model_dump() for item in request.items],
        )
        return JSONResponse({"results": results})

    @api.post(ENDPOINT_OUTCOME)
    async def outcome(request: OutcomeRequest) -> JSONResponse:
        """Attach a 30-day outcome to an exposed patient (404 for a user that was never exposed)."""
        ingest = await experiment.record_outcomes(ENDPOINT_OUTCOME, [request.model_dump()])
        if ingest.unknown:
            return JSONResponse({"detail": "unknown user_id: no exposure logged"}, status_code=404)
        return JSONResponse(
            {
                "user_id": request.user_id,
                "variant": ingest.variants[request.user_id],
                "stored": bool(ingest.stored),
            }
        )

    @api.post(ENDPOINT_OUTCOME_BATCH)
    async def outcome_batch(request: OutcomeBatchRequest) -> JSONResponse:
        ingest = await experiment.record_outcomes(
            ENDPOINT_OUTCOME_BATCH, [item.model_dump() for item in request.items]
        )
        return JSONResponse(
            {"stored": ingest.stored, "skipped": ingest.unknown, "duplicates": ingest.duplicates}
        )

    @api.get("/assignment/{user_id}")
    async def assignment(user_id: str) -> JSONResponse:
        return JSONResponse(await experiment.describe_assignment(user_id))

    @api.get("/experiment")
    async def describe() -> JSONResponse:
        return JSONResponse(await experiment.describe_experiment())

    @api.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "experiment_id": settings.experiment_id,
                "allocation_mode": settings.allocation_mode,
            }
        )

    @api.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return api


def __getattr__(name: str) -> Any:
    """Create the module-level ``app`` on first access (PEP 562).

    ``uvicorn readmit_ab.serving.router:app`` works as usual, while merely importing this module
    (tests, tooling) neither opens ``/state/exposure.db`` nor registers metrics.
    """
    if name == "app":
        instance = create_app(registry=REGISTRY)
        globals()["app"] = instance
        return instance
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
