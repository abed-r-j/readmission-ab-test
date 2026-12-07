"""Variant service: API contract, thresholding, readiness, metrics, fault injection and hot swap."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from prometheus_client import REGISTRY

from readmit_ab.config import Settings, get_settings
from readmit_ab.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, records_to_frame
from readmit_ab.serving import variant


def record(number_inpatient: float = 0.0, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = dict.fromkeys(CATEGORICAL_FEATURES, "No")
    payload.update(dict.fromkeys(NUMERIC_FEATURES, 1.0))
    payload["number_inpatient"] = number_inpatient
    payload.update(overrides)
    return payload


class FakeModel:
    """Scores a patient with ``number_inpatient / 100`` so tests control the score exactly."""

    def __init__(self) -> None:
        self.frames: list[Any] = []

    def predict_proba(self, frame: Any) -> np.ndarray:
        self.frames.append(frame)
        proba = np.asarray(frame["number_inpatient"], dtype=float) / 100.0
        return np.column_stack([1.0 - proba, proba])


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    """Install a fake model the course way; monkeypatch restores the module state afterwards."""
    fake = FakeModel()
    monkeypatch.delenv("SKIP_MODEL", raising=False)
    monkeypatch.setattr(variant, "model", fake)
    monkeypatch.setattr(variant, "model_version", "7")
    monkeypatch.setattr(variant, "threshold", 0.25)
    monkeypatch.setattr(variant, "get_settings", lambda: Settings(variant_name="b", model_alias="challenger"))
    return fake


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=variant.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://variant") as http:
        yield http


async def test_predict_returns_the_documented_contract(served: FakeModel, client: httpx.AsyncClient) -> None:
    response = await client.post("/predict", json={"features": record(number_inpatient=30)})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"variant", "model_version", "score", "flagged", "threshold"}
    assert body["variant"] == "b"
    assert body["model_version"] == "7"
    assert body["score"] == pytest.approx(0.30)
    assert body["flagged"] is True
    assert body["threshold"] == pytest.approx(0.25)


async def test_flag_is_score_greater_or_equal_to_threshold(
    served: FakeModel, client: httpx.AsyncClient
) -> None:
    response = await client.post(
        "/predict/batch", json={"records": [record(number_inpatient=v) for v in (24, 25, 26)]}
    )
    assert response.status_code == 200
    assert response.json()["flagged"] == [False, True, True]


async def test_batch_preserves_order_and_scores_in_one_model_call(
    served: FakeModel, client: httpx.AsyncClient
) -> None:
    values = [float(v % 60) for v in range(1024)]
    payload = {"records": [record(number_inpatient=v) for v in values]}
    response = await client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"variant", "model_version", "threshold", "scores", "flagged"}
    assert body["scores"] == pytest.approx([v / 100.0 for v in values])
    assert body["flagged"] == [v / 100.0 >= 0.25 for v in values]
    assert len(served.frames) == 1, "a batch must be scored with one vectorised call"
    assert len(served.frames[0]) == 1024


async def test_model_receives_all_features_in_training_order(
    served: FakeModel, client: httpx.AsyncClient
) -> None:
    await client.post("/predict", json={"features": record(gender="Female", age="[70-80)")})
    frame = served.frames[-1]
    assert list(frame.columns) == CATEGORICAL_FEATURES + NUMERIC_FEATURES
    assert frame.loc[0, "gender"] == "Female"
    assert isinstance(frame.loc[0, "age"], str)


@pytest.mark.parametrize(
    "payload",
    [
        {"features": {"gender": "Female"}},
        {"features": {**record(), "unexpected": 1}},
        {"features": {**record(), "time_in_hospital": "many"}},
        {"records": []},
    ],
)
async def test_invalid_payloads_are_rejected(
    served: FakeModel, client: httpx.AsyncClient, payload: dict[str, Any]
) -> None:
    path = "/predict/batch" if "records" in payload else "/predict"
    response = await client.post(path, json=payload)
    assert response.status_code == 422
    assert not served.frames


async def test_batch_size_is_capped(served: FakeModel, client: httpx.AsyncClient) -> None:
    response = await client.post("/predict/batch", json={"records": [record()] * (variant.MAX_BATCH + 1)})
    assert response.status_code == 422


async def test_health_is_503_until_a_model_is_loaded(
    monkeypatch: pytest.MonkeyPatch, client: httpx.AsyncClient
) -> None:
    monkeypatch.setattr(variant, "model", None)
    monkeypatch.setattr(variant, "get_settings", lambda: Settings(variant_name="a"))
    health = await client.get("/health")
    assert health.status_code == 503
    assert health.json()["status"] != "ok"
    assert (await client.post("/predict", json={"features": record()})).status_code == 503

    monkeypatch.setattr(variant, "model", FakeModel())
    monkeypatch.setattr(variant, "model_version", "3")
    health = await client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "variant": "a", "model_alias": "champion", "model_version": "3"}


async def test_metrics_carry_the_variant_label(served: FakeModel, client: httpx.AsyncClient) -> None:
    before_true = sample("variant_predictions_total", variant="b", model_version="7", flagged="true")
    before_false = sample("variant_predictions_total", variant="b", model_version="7", flagged="false")
    before_scores = sample("variant_score_count", variant="b")
    before_inference = sample("variant_inference_seconds_count", variant="b")

    await client.post("/predict/batch", json={"records": [record(number_inpatient=v) for v in (10, 40, 50)]})

    labels = {"variant": "b", "model_version": "7"}
    assert sample("variant_predictions_total", flagged="true", **labels) == before_true + 2
    assert sample("variant_predictions_total", flagged="false", **labels) == before_false + 1
    assert sample("variant_score_count", variant="b") == before_scores + 3
    assert sample("variant_inference_seconds_count", variant="b") == before_inference + 1

    exposition = (await client.get("/metrics")).text
    assert 'variant_predictions_total{flagged="true",model_version="7",variant="b"}' in exposition
    assert 'variant_score_bucket{le="0.5",variant="b"}' in exposition


async def test_extra_latency_delays_the_request(
    served: FakeModel, monkeypatch: pytest.MonkeyPatch, client: httpx.AsyncClient
) -> None:
    monkeypatch.setattr(variant, "get_settings", lambda: Settings(variant_name="b", extra_latency_ms=60.0))
    start = time.perf_counter()
    response = await client.post("/predict", json={"features": record()})
    assert response.status_code == 200
    assert time.perf_counter() - start >= 0.055


async def test_skip_model_serves_a_deterministic_fake(
    monkeypatch: pytest.MonkeyPatch, client: httpx.AsyncClient
) -> None:
    """SKIP_MODEL=1 is the smoke-test convention: the real lifespan runs without MLflow."""
    monkeypatch.setenv("SKIP_MODEL", "1")
    monkeypatch.setenv("VARIANT_NAME", "b")
    monkeypatch.setattr(variant, "model", None)
    monkeypatch.setattr(variant, "model_version", "unloaded")
    monkeypatch.setattr(variant, "threshold", 0.5)
    get_settings.cache_clear()
    try:
        async with variant.lifespan(variant.app):
            health = (await client.get("/health")).json()
            assert health["status"] == "ok"
            assert health["variant"] == "b"
            assert health["model_version"] == variant.FAKE_MODEL_VERSION
            low = (await client.post("/predict", json={"features": record(number_inpatient=0)})).json()
            high = (await client.post("/predict", json={"features": record(number_inpatient=8)})).json()
            again = (await client.post("/predict", json={"features": record(number_inpatient=8)})).json()
            assert 0.0 < low["score"] < high["score"] < 1.0
            assert high == again
            assert high["flagged"] is True
            assert low["threshold"] == pytest.approx(variant.FAKE_THRESHOLD)
    finally:
        get_settings.cache_clear()
        variant.MODEL_INFO.remove("b", "champion", variant.FAKE_MODEL_VERSION)


def test_fake_models_of_the_two_variants_disagree() -> None:
    frame = records_to_frame([record(number_emergency=float(v)) for v in range(5)])
    score_a = variant.DeterministicFakeModel("a").predict_proba(frame)[:, 1]
    score_b = variant.DeterministicFakeModel("b").predict_proba(frame)[:, 1]
    assert np.allclose(score_a, score_a[0])
    assert np.all(np.diff(score_b) > 0)


def test_threshold_tag_is_mandatory() -> None:
    settings = Settings()
    tagged = SimpleNamespace(version="2", tags={"threshold": "0.137"})
    assert variant.threshold_from_tags(tagged, settings) == pytest.approx(0.137)
    with pytest.raises(RuntimeError, match="threshold"):
        variant.threshold_from_tags(SimpleNamespace(version="2", tags={"variant": "b"}), settings)


def test_alias_move_hot_swaps_model_and_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """The poller serves the new version when the alias moves, and does nothing otherwise."""
    settings = Settings(variant_name="b", model_alias="challenger")
    monkeypatch.setattr(variant, "model", None)
    monkeypatch.setattr(variant, "model_version", "unloaded")
    monkeypatch.setattr(variant, "threshold", 0.5)
    registry = {"version": "2", "threshold": "0.2"}
    downloads: list[str] = []

    def fake_alias(_: Settings) -> SimpleNamespace:
        return SimpleNamespace(version=registry["version"], tags={"threshold": registry["threshold"]})

    def fake_download(_: Settings, version: str) -> FakeModel:
        downloads.append(version)
        return FakeModel()

    monkeypatch.setattr(variant, "_alias_version", fake_alias)
    monkeypatch.setattr(variant, "_download_model", fake_download)

    assert variant.refresh_from_registry(settings) is True
    assert (variant.model_version, variant.threshold) == ("2", pytest.approx(0.2))
    assert sample("variant_model_info", variant="b", model_alias="challenger", model_version="2") == 1

    assert variant.refresh_from_registry(settings) is False
    assert downloads == ["2"], "an unchanged alias must not trigger a download"

    registry.update(version="3", threshold="0.3")
    assert variant.refresh_from_registry(settings) is True
    assert (variant.model_version, variant.threshold) == ("3", pytest.approx(0.3))
    assert downloads == ["2", "3"]
    assert sample("variant_model_info", variant="b", model_alias="challenger", model_version="3") == 1
    assert (
        REGISTRY.get_sample_value(
            "variant_model_info", {"variant": "b", "model_alias": "challenger", "model_version": "2"}
        )
        is None
    ), "the retired version must disappear from the info metric"
    variant.MODEL_INFO.remove("b", "challenger", "3")


class SlowModel(FakeModel):
    """A model with a fixed cost per call, like a scikit-learn pipeline."""

    def predict_proba(self, frame: Any) -> np.ndarray:
        time.sleep(0.05)
        return super().predict_proba(frame)


async def test_concurrent_requests_are_coalesced_into_few_model_calls(
    monkeypatch: pytest.MonkeyPatch, served: FakeModel, client: httpx.AsyncClient
) -> None:
    slow = SlowModel()
    monkeypatch.setattr(variant, "model", slow)
    values = [float(v) for v in range(40)]
    responses = await asyncio.gather(
        *(client.post("/predict", json={"features": record(number_inpatient=v)}) for v in values)
    )
    assert [r.status_code for r in responses] == [200] * 40
    # Each caller gets its own score back, whatever the grouping was.
    assert [r.json()["score"] for r in responses] == pytest.approx([v / 100.0 for v in values])
    # 40 separate calls would take 2 s; the first request is scored alone and the rest together.
    assert len(slow.frames) <= 3
    assert sum(len(frame) for frame in slow.frames) == 40


async def test_a_failing_model_call_fails_every_request_of_its_group_only(
    monkeypatch: pytest.MonkeyPatch, served: FakeModel
) -> None:
    class Broken:
        def predict_proba(self, frame: Any) -> np.ndarray:
            raise RuntimeError("boom")

    batcher = variant.MicroBatcher()
    records = [variant.PatientRecord(**record())]
    with pytest.raises(RuntimeError, match="boom"):
        await batcher.score(Broken(), records)
    # The batcher is still usable afterwards.
    scores = await batcher.score(served, [variant.PatientRecord(**record(number_inpatient=12))])
    assert scores == pytest.approx([0.12])


def test_coalescing_respects_the_row_cap_and_never_mixes_models() -> None:
    batcher = variant.MicroBatcher(max_rows=3)
    model_1, model_2 = object(), object()
    batcher._pending = [(model_1, [1, 2], None), (model_1, [3, 4], None), (model_2, [5], None)]  # type: ignore[list-item]
    assert [len(records) for _, records, _ in batcher._take()] == [2]  # 2 + 2 rows would exceed the cap
    assert [len(records) for _, records, _ in batcher._take()] == [2]  # the next request belongs to model_2
    assert batcher._take()[0][0] is model_2
