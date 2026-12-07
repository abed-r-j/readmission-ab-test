"""Variant service: one registered model behind a small scoring API.

The same code and the same image serve both arms; only the environment differs
(``MODEL_ALIAS=champion|challenger``, ``VARIANT_NAME=a|b``). The model is resolved through its
MLflow registry *alias*, never a hard-coded version, so promoting or rolling back a model is a
registry operation that needs neither a build nor a restart: a background thread polls the alias
and hot-swaps the model when it moves.

Run with ``uvicorn readmit_ab.serving.variant:app --host 0.0.0.0 --port 8000``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import threading
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from readmit_ab.config import Settings, get_settings
from readmit_ab.features import PatientRecord, records_to_frame
from readmit_ab.serving import fastpath

logger = logging.getLogger("readmit_ab.variant")

MAX_BATCH = 1024
MAX_COALESCED_ROWS = 2048
LINGER_SECONDS = 0.002
RETRY_SECONDS = 3.0
FAKE_MODEL_VERSION = "fake"
FAKE_THRESHOLD = 0.12

# Readmission scores live between 0 and 0.5 (base rate 9%): default histogram buckets, designed
# for latencies up to 10 s, would put every observation in two bins.
SCORE_BUCKETS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
INFERENCE_BUCKETS = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)

PREDICTIONS = Counter(
    "variant_predictions_total",
    "Patients scored by this variant.",
    ["variant", "model_version", "flagged"],
)
SCORE = Histogram("variant_score", "Predicted 30-day readmission risk.", ["variant"], buckets=SCORE_BUCKETS)
INFERENCE_SECONDS = Histogram(
    "variant_inference_seconds",
    "Time a request spends in the variant: wait for the running model call + its own model call.",
    ["variant"],
    buckets=INFERENCE_BUCKETS,
)
BATCH_ROWS = Histogram(
    "variant_batch_rows",
    "Patients scored by one model call after coalescing concurrent requests.",
    ["variant"],
    buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048),
)
MODEL_INFO = Gauge(
    "variant_model_info",
    "Constant 1; the labels identify the model version currently served.",
    ["variant", "model_alias", "model_version"],
)
FAST_PATH = Gauge(
    "variant_fast_path",
    "1 when the installed model is scored by the verified fast path, 0 when by the generic pipeline.",
    ["variant"],
)

# Serving state. ``model`` is a plain module attribute on purpose (course convention): tests
# replace it with ``monkeypatch.setattr(variant, "model", FakeModel())``. The three values are
# always written together under ``_swap_lock`` so a request can never pair a new model with the
# previous model's threshold.
model: Any = None
model_version: str = "unloaded"
threshold: float = 0.5
# Fast scorer of the installed model, stored together with the model object it was compiled and
# verified for. ``_score`` uses it only for that very object, so a model put in place any other
# way (a test monkeypatching ``model``) can never be scored with another model's scorer.
_fast_scorer: tuple[Any, fastpath.Scorer] | None = None
_swap_lock = threading.Lock()


class DeterministicFakeModel:
    """Stand-in used when ``SKIP_MODEL=1`` (smoke tests and CI without a registry).

    It is a fixed logistic function of a few utilisation features, so the service contract can be
    exercised end to end with reproducible scores. Variant B puts weight on additional features so
    that the two arms disagree on some patients, as the real models do.
    """

    def __init__(self, variant: str) -> None:
        self._challenger = variant == "b"

    def predict_proba(self, frame: Any) -> np.ndarray:
        def column(name: str) -> np.ndarray:
            return np.asarray(frame[name], dtype=float)

        logit = -2.6 + 0.30 * column("number_inpatient") + 0.04 * column("time_in_hospital")
        if self._challenger:
            logit = logit + 0.25 * column("number_emergency") + 0.02 * (column("num_medications") - 15.0)
        proba = 1.0 / (1.0 + np.exp(-logit))
        return np.column_stack([1.0 - proba, proba])


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: PatientRecord


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[PatientRecord] = Field(min_length=1, max_length=MAX_BATCH)


def _snapshot() -> tuple[Any, str, float]:
    with _swap_lock:
        return model, model_version, threshold


def install_model(
    new_model: Any, version: str, new_threshold: float, settings: Settings | None = None
) -> None:
    """Atomically replace the served model and move the ``variant_model_info`` series with it.

    The fast scorer is compiled and checked against the pipeline here, before the swap, so the
    requests in flight keep being answered by the previous model meanwhile. Any failure leaves
    the new model on the generic pipeline path: slower, never wrong.
    """
    global model, model_version, threshold, _fast_scorer
    settings = settings or get_settings()
    try:
        scorer = fastpath.checked_scorer(new_model, float(new_threshold))
    except Exception as exc:
        logger.warning("fast path disabled for version %s: %s", version, exc)
        scorer = None
    with _swap_lock:
        previous = model_version
        model, model_version, threshold = new_model, str(version), float(new_threshold)
        _fast_scorer = (new_model, scorer) if scorer is not None else None
    FAST_PATH.labels(settings.variant_name).set(1 if scorer is not None else 0)
    if previous != str(version):
        # The previous series may not exist (first load): nothing to retire in that case.
        with contextlib.suppress(KeyError):
            MODEL_INFO.remove(settings.variant_name, settings.model_alias, previous)
    MODEL_INFO.labels(settings.variant_name, settings.model_alias, str(version)).set(1)
    logger.info(
        "variant %s serving %s@%s version %s (threshold %.5f)",
        settings.variant_name,
        settings.model_name,
        settings.model_alias,
        version,
        float(new_threshold),
    )


def _alias_version(settings: Settings) -> Any:
    """Resolve the registry alias to a model version (one cheap REST call)."""
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    return client.get_model_version_by_alias(settings.model_name, settings.model_alias)


def threshold_from_tags(version_info: Any, settings: Settings) -> float:
    """Decision threshold stored on the model version.

    The threshold is part of the model (it encodes the call-centre capacity on the validation
    scores), so it travels with the version as a tag. A version without the tag is refused rather
    than served with a default: a wrong threshold would silently change how many patients are called.
    """
    tags = dict(version_info.tags or {})
    if "threshold" not in tags:
        raise RuntimeError(
            f"model version {version_info.version} of '{settings.model_name}' has no 'threshold' tag"
        )
    return float(tags["threshold"])


def _download_model(settings: Settings, version: str) -> Any:
    """Fetch one registered version from MLflow (imported lazily: only this process path needs it)."""
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    # Loading by the resolved version number (not by the alias again) guarantees that the model
    # and the threshold tag come from the same version even if the alias moves in between.
    return mlflow.sklearn.load_model(f"models:/{settings.model_name}/{version}")


def refresh_from_registry(settings: Settings) -> bool:
    """Serve the version the alias points to; returns True when the served model changed."""
    info = _alias_version(settings)
    version = str(info.version)
    if version == _snapshot()[1]:
        return False
    cutoff = threshold_from_tags(info, settings)
    install_model(_download_model(settings, version), version, cutoff, settings)
    return True


def _registry_loop(settings: Settings, stop: threading.Event) -> None:
    """Load the model as soon as the alias exists, then follow the alias.

    Runs in a daemon thread so the HTTP server answers ``/health`` (503) while the registry is
    still empty - the trainer may not have run yet when the stack starts.
    """
    while not stop.is_set():
        loaded = _snapshot()[0] is not None
        try:
            refresh_from_registry(settings)
        except Exception as exc:
            if loaded:
                # Keep serving the model already in memory: a registry outage must not take the arm down.
                logger.warning("alias check failed, keeping version %s: %s", _snapshot()[1], exc)
            else:
                logger.info(
                    "model %s@%s not available yet: %s", settings.model_name, settings.model_alias, exc
                )
        stop.wait(settings.reload_interval_s if _snapshot()[0] is not None else RETRY_SECONDS)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    stop = threading.Event()
    if os.environ.get("SKIP_MODEL") == "1":
        install_model(
            DeterministicFakeModel(settings.variant_name), FAKE_MODEL_VERSION, FAKE_THRESHOLD, settings
        )
    else:
        threading.Thread(
            target=_registry_loop, args=(settings, stop), name="registry-poller", daemon=True
        ).start()
    try:
        yield
    finally:
        stop.set()


app = FastAPI(
    title="Readmission risk - variant service",
    description="Scores discharged diabetic patients with one registered model (champion or challenger).",
    version="1.0.0",
    lifespan=lifespan,
)


def _score(current_model: Any, records: Sequence[PatientRecord]) -> np.ndarray:
    """Positive-class probabilities, in request order.

    Uses the fast scorer when one was verified for exactly this model object, otherwise (and if
    the fast scorer ever raises) the registered pipeline called on a DataFrame.
    """
    fast = _fast_scorer  # one read: the pair is replaced as a whole on a swap
    if fast is not None and fast[0] is current_model:
        try:
            return fast[1](records)
        except Exception as exc:
            logger.warning("fast path failed (%s): scoring this call with the generic path", exc)
    return np.asarray(current_model.predict_proba(records_to_frame(list(records))), dtype=float)[:, 1]


class MicroBatcher:
    """Coalesce concurrent requests into one model call (opportunistic micro-batching).

    A scikit-learn pipeline has a large *fixed* cost per call (column validation, encoders): the
    challenger needs about 50 ms for one patient and about 57 ms for 512. Scoring concurrent
    requests in separate threads therefore buys nothing - the calls fight for the interpreter lock
    and every request gets slower - while scoring them together is almost free.

    The first request starts a model call immediately, and whatever arrives while that call is
    running is scored together in the next one. An idle service answers at the speed of one call;
    a busy one scales with the batch size.

    The model call runs **on the event loop**, one at a time, not in a pool of worker threads.
    Scoring is pure CPU work under the interpreter lock: forty threads scoring forty patients were
    measured slower than one thread scoring them in turn (40 s against 20 s for 400 patients).
    Scoring inline means the process is either scoring or doing I/O; requests received during a
    call wait in the socket buffers and are picked up together after a short linger. The price is
    that /health and /metrics answer after the running call (tens of milliseconds).
    """

    def __init__(self, max_rows: int = MAX_COALESCED_ROWS) -> None:
        self._max_rows = max_rows
        self._pending: list[tuple[Any, Sequence[PatientRecord], asyncio.Future[np.ndarray]]] = []
        self._draining = False
        self._tasks: set[asyncio.Task[None]] = set()

    async def score(self, current_model: Any, records: Sequence[PatientRecord]) -> np.ndarray:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[np.ndarray] = loop.create_future()
        self._pending.append((current_model, records, future))
        if not self._draining:
            self._draining = True
            task = loop.create_task(self._drain())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        return await future

    def _take(self) -> list[tuple[Any, Sequence[PatientRecord], asyncio.Future[np.ndarray]]]:
        """Pop the next group: same model object, at most ``max_rows`` rows, always at least one request."""
        first_model = self._pending[0][0]
        rows, count = 0, 0
        for queued_model, records, _ in self._pending:
            if queued_model is not first_model or (count and rows + len(records) > self._max_rows):
                break
            rows += len(records)
            count += 1
        group, self._pending = self._pending[:count], self._pending[count:]
        return group

    async def _drain(self) -> None:
        try:
            while self._pending:
                group = self._take()
                merged = [record for _, records, _ in group for record in records]
                BATCH_ROWS.labels(get_settings().variant_name).observe(len(merged))
                try:
                    scores = _score(group[0][0], merged)
                except Exception as exc:
                    for _, _, future in group:
                        if not future.done():
                            future.set_exception(exc)
                else:
                    offset = 0
                    for _, records, future in group:
                        if not future.done():  # the client may have gone away
                            future.set_result(scores[offset : offset + len(records)])
                        offset += len(records)
                # Let the loop answer the group and read the requests that queued up during the call.
                await asyncio.sleep(LINGER_SECONDS)
        finally:
            self._draining = False


_batcher = MicroBatcher()


async def _predict(records: Sequence[PatientRecord]) -> tuple[str, str, float, list[float], list[bool]]:
    settings = get_settings()
    current_model, version, cutoff = _snapshot()
    if current_model is None:
        raise HTTPException(status_code=503, detail="model not loaded yet")
    if settings.extra_latency_ms > 0:
        # Fault injection for the latency-guardrail demo; non-blocking so it delays this request only.
        await asyncio.sleep(settings.extra_latency_ms / 1000.0)
    start = time.perf_counter()
    scores = await _batcher.score(current_model, records)
    INFERENCE_SECONDS.labels(settings.variant_name).observe(time.perf_counter() - start)

    flags = scores >= cutoff
    n_flagged = int(flags.sum())
    PREDICTIONS.labels(settings.variant_name, version, "true").inc(n_flagged)
    PREDICTIONS.labels(settings.variant_name, version, "false").inc(len(flags) - n_flagged)
    observe = SCORE.labels(settings.variant_name).observe
    score_list = scores.tolist()
    for value in score_list:
        observe(value)
    return settings.variant_name, version, cutoff, score_list, flags.tolist()


@app.post("/predict")
async def predict(request: PredictRequest) -> JSONResponse:
    """Score one patient."""
    variant, version, cutoff, scores, flags = await _predict([request.features])
    return JSONResponse(
        {
            "variant": variant,
            "model_version": version,
            "score": scores[0],
            "flagged": flags[0],
            "threshold": cutoff,
        }
    )


@app.post("/predict/batch")
async def predict_batch(request: BatchPredictRequest) -> JSONResponse:
    """Score up to 1024 patients with a single vectorised model call."""
    variant, version, cutoff, scores, flags = await _predict(request.records)
    return JSONResponse(
        {
            "variant": variant,
            "model_version": version,
            "threshold": cutoff,
            "scores": scores,
            "flagged": flags,
        }
    )


@app.get("/health")
async def health() -> JSONResponse:
    """Readiness: 503 until a model is in memory, so the orchestrator waits before routing traffic."""
    settings = get_settings()
    current_model, version, _ = _snapshot()
    body = {
        "status": "ok" if current_model is not None else "loading",
        "variant": settings.variant_name,
        "model_alias": settings.model_alias,
        "model_version": version,
    }
    return JSONResponse(body, status_code=200 if current_model is not None else 503)


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
