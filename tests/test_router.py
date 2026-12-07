"""Experiment router, exercised end to end against fake in-process variants.

The variants are replaced by an ``httpx.MockTransport`` (or by tiny FastAPI apps behind
``httpx.ASGITransport``), so the tests cover the real routing, logging and metrics code without
any network, MLflow server or model.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from prometheus_client import CollectorRegistry
from scipy import stats as sps

from readmit_ab.assignment import assign, bucket, uniform
from readmit_ab.config import Settings
from readmit_ab.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from readmit_ab.serving import router as router_module
from readmit_ab.serving.exposure_log import ExposureLog, read_frame
from readmit_ab.serving.router import create_app

THRESHOLD = {"a": 0.30, "b": 0.40}
VERSION = {"a": "1", "b": "2"}


def features(number_inpatient: float = 0.0) -> dict[str, Any]:
    payload: dict[str, Any] = dict.fromkeys(CATEGORICAL_FEATURES, "No")
    payload.update(dict.fromkeys(NUMERIC_FEATURES, 1.0))
    payload["number_inpatient"] = float(number_inpatient)
    return payload


def is_null(value: Any) -> bool:
    """SQL NULL read back through pandas is ``None`` (object column) or NaN (float column)."""
    return value is None or value != value


def fake_score(variant: str, record: dict[str, Any]) -> float:
    """A scores ``x / 100``; B scores ``x / 100 + 0.2`` - different models, known to the tests."""
    base = record["number_inpatient"] / 100.0
    return base if variant == "a" else base + 0.2


class FakeVariants:
    """Both variant services behind one MockTransport handler, with switchable failure modes."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int]] = []
        self.http_500: set[str] = set()
        self.unreachable: set[str] = set()
        self.garbage: set[str] = set()
        self.delay_s: dict[str, float] = {}

    async def handler(self, request: httpx.Request) -> httpx.Response:
        variant = {"variant-a": "a", "variant-b": "b"}[request.url.host]
        body = json.loads(request.content)
        records = body["records"] if "records" in body else [body["features"]]
        self.calls.append((variant, request.url.path, len(records)))
        if variant in self.delay_s:
            await asyncio.sleep(self.delay_s[variant])
        if variant in self.unreachable:
            raise httpx.ConnectError("connection refused", request=request)
        if variant in self.http_500:
            return httpx.Response(500, json={"detail": "boom"})
        if variant in self.garbage:
            return httpx.Response(200, json={"variant": variant, "scores": [0.1]})
        scores = [fake_score(variant, r) for r in records]
        flags = [s >= THRESHOLD[variant] for s in scores]
        common = {"variant": variant, "model_version": VERSION[variant], "threshold": THRESHOLD[variant]}
        if request.url.path == "/predict":
            return httpx.Response(200, json={**common, "score": scores[0], "flagged": flags[0]})
        return httpx.Response(200, json={**common, "scores": scores, "flagged": flags})

    def calls_to(self, variant: str) -> list[tuple[str, str, int]]:
        return [call for call in self.calls if call[0] == variant]


class Harness:
    """One router app wired to fake variants, a temporary exposure log and a private registry."""

    def __init__(self, tmp_path: Path, variants: FakeVariants, **overrides: Any) -> None:
        self.variants = variants
        self.settings = Settings(exposure_db=str(tmp_path / "exposure.db"), **overrides)
        self.log = ExposureLog(self.settings.exposure_db)
        self.registry = CollectorRegistry()
        self.variant_client = httpx.AsyncClient(transport=httpx.MockTransport(variants.handler))
        self.app = create_app(self.settings, self.log, self.variant_client, registry=self.registry)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://router")

    def metric(self, name: str, **labels: str) -> float:
        return self.registry.get_sample_value(name, labels) or 0.0

    def rows(self) -> dict[str, dict[str, Any]]:
        frame = read_frame(self.settings.exposure_db)
        return {row["user_id"]: row for row in frame.to_dict(orient="records")}

    def arm(self, user_id: str) -> str:
        settings = self.settings
        return assign(user_id, settings.experiment_salt, settings.treatment_share, settings.n_buckets)

    def user_in(self, variant: str, start: int = 0) -> str:
        """A synthetic user id that the hash sends to the requested arm."""
        return next(f"{k}:0" for k in range(start, start + 10_000) if self.arm(f"{k}:0") == variant)

    async def predict(self, user_id: str, sim_day: int = 0, x: float = 10.0) -> httpx.Response:
        payload = {"user_id": user_id, "sim_day": sim_day, "features": features(x)}
        return await self.http.post("/predict", json=payload)

    async def batch(
        self, user_ids: list[str], sim_day: int = 0, x: Callable[[int], float] | None = None
    ) -> httpx.Response:
        value = x or (lambda i: float(i % 50))
        items = [{"user_id": u, "features": features(value(i))} for i, u in enumerate(user_ids)]
        return await self.http.post("/predict/batch", json={"sim_day": sim_day, "items": items})

    async def aclose(self) -> None:
        await self.http.aclose()
        await self.variant_client.aclose()
        self.log.close()


@pytest.fixture
def variants() -> FakeVariants:
    return FakeVariants()


@pytest.fixture
async def make(tmp_path: Path, variants: FakeVariants) -> AsyncIterator[Callable[..., Harness]]:
    created: list[Harness] = []

    def factory(subdir: str = "default", **overrides: Any) -> Harness:
        harness = Harness(tmp_path / subdir, variants, **overrides)
        created.append(harness)
        return harness

    yield factory
    for harness in created:
        await harness.aclose()


@pytest.fixture
def harness(make: Callable[..., Harness]) -> Harness:
    return make()


# ----------------------------------------------------------------------------- single predict


async def test_predict_contract_and_exposure_row(harness: Harness) -> None:
    user = harness.user_in("b")
    response = await harness.predict(user, sim_day=3, x=25.0)
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "user_id": user,
        "experiment_id": harness.settings.experiment_id,
        "variant": "b",
        "model_version": "2",
        "score": pytest.approx(0.45),
        "flagged": True,
        "propensity": 0.5,
        "repeat": False,
    }

    row = harness.rows()[user]
    assert row["patient_nbr"] == user.split(":")[0]
    assert row["variant"] == "b"
    assert row["bucket"] == bucket(user, harness.settings.experiment_salt)
    assert row["propensity"] == 0.5
    assert row["sim_day"] == 3
    assert row["score"] == pytest.approx(0.45)
    assert row["flagged"] == 1
    assert row["model_version"] == "2"
    assert row["served"] == 1
    assert row["latency_ms"] >= 0.0


async def test_assignment_follows_the_hash(harness: Harness) -> None:
    users = [f"{k}:0" for k in range(300)]
    for user in users[:40]:
        assert (await harness.predict(user)).json()["variant"] == harness.arm(user)
    results = (await harness.batch(users[40:])).json()["results"]
    assert [r["variant"] for r in results] == [harness.arm(u) for u in users[40:]]


async def test_repeat_visits_are_sticky_and_logged_once(harness: Harness) -> None:
    user = harness.user_in("a")
    first = (await harness.predict(user, sim_day=0, x=10.0)).json()
    second = (await harness.predict(user, sim_day=5, x=45.0)).json()
    assert (first["repeat"], second["repeat"]) == (False, True)
    assert first["variant"] == second["variant"] == "a"
    assert second["score"] == pytest.approx(0.45), "a repeat visit is still scored"

    rows = harness.rows()
    assert len(rows) == 1
    assert rows[user]["sim_day"] == 0, "the first exposure is never overwritten"
    assert rows[user]["score"] == pytest.approx(0.10)
    assert harness.metric("router_repeat_requests_total", variant="a") == 1
    assert harness.metric("router_exposures_total", variant="a") == 1
    assert harness.metric("router_sticky_violations_total", variant="a") == 0


async def test_stickiness_survives_a_router_restart(
    make: Callable[..., Harness], variants: FakeVariants
) -> None:
    first = make("shared")
    user = first.user_in("b")
    assert (await first.predict(user)).json()["repeat"] is False

    restarted = make("shared")
    body = (await restarted.predict(user)).json()
    assert body["variant"] == "b"
    assert body["repeat"] is True, "the exposure log, not process memory, is the source of truth"
    assert len(restarted.rows()) == 1


async def test_concurrent_first_requests_create_a_single_exposure(harness: Harness) -> None:
    user = harness.user_in("b")
    responses = await asyncio.gather(*(harness.predict(user) for _ in range(20)))
    bodies = [r.json() for r in responses]
    assert {b["variant"] for b in bodies} == {"b"}
    assert sum(not b["repeat"] for b in bodies) == 1
    assert len(harness.rows()) == 1
    assert harness.metric("router_exposures_total", variant="b") == 1


async def test_a_logged_arm_wins_over_a_changed_hash_and_raises_the_violation_metric(
    harness: Harness,
) -> None:
    """If the split changes mid-experiment the patient keeps their arm and the alert metric fires."""
    user = harness.user_in("a")
    harness.log.add_exposures(
        [{"user_id": user, "patient_nbr": "x", "variant": "b", "propensity": 0.5, "served": 1}]
    )
    body = (await harness.predict(user)).json()
    assert body["variant"] == "b"
    assert body["repeat"] is True
    assert harness.metric("router_sticky_violations_total", variant="b") == 1


# ----------------------------------------------------------------------------- shadow scoring


async def test_shadow_scoring_logs_the_other_models_answer(harness: Harness, variants: FakeVariants) -> None:
    user_a, user_b = harness.user_in("a"), harness.user_in("b")
    body_a = (await harness.predict(user_a, x=25.0)).json()
    body_b = (await harness.predict(user_b, x=25.0)).json()
    assert body_a["score"] == pytest.approx(0.25), "the response only contains the assigned model's score"
    assert body_b["score"] == pytest.approx(0.45)

    rows = harness.rows()
    assert rows[user_a]["score_shadow"] == pytest.approx(0.45)
    assert rows[user_a]["flagged_shadow"] == 1
    assert rows[user_a]["flagged"] == 0
    assert rows[user_b]["score_shadow"] == pytest.approx(0.25)
    assert rows[user_b]["flagged_shadow"] == 0
    assert len(variants.calls_to("a")) == len(variants.calls_to("b")) == 2


async def test_without_shadow_scoring_only_the_assigned_variant_is_called(
    make: Callable[..., Harness], variants: FakeVariants
) -> None:
    harness = make(shadow_scoring=False)
    user = harness.user_in("a")
    assert (await harness.predict(user)).status_code == 200
    assert variants.calls_to("a") == [("a", "/predict", 1)]
    assert variants.calls_to("b") == []
    row = harness.rows()[user]
    assert is_null(row["score_shadow"])

    users = [f"{k}:1" for k in range(200)]
    variants.calls.clear()
    results = (await harness.batch(users)).json()["results"]
    n_b = sum(harness.arm(u) == "b" for u in users)
    assert sorted(variants.calls) == [("a", "/predict/batch", 200 - n_b), ("b", "/predict/batch", n_b)]
    for i, (user_id, result) in enumerate(zip(users, results, strict=True)):
        assert result["score"] == pytest.approx(fake_score(harness.arm(user_id), features(i % 50)))
    frame = read_frame(harness.settings.exposure_db)
    assert frame["score_shadow"].isna().all()


async def test_a_failing_shadow_call_never_affects_the_response(
    harness: Harness, variants: FakeVariants
) -> None:
    variants.http_500.add("b")
    user = harness.user_in("a")
    response = await harness.predict(user)
    assert response.status_code == 200
    row = harness.rows()[user]
    assert row["served"] == 1
    assert is_null(row["score_shadow"]), "shadow columns stay NULL when the shadow call fails"
    assert harness.metric("router_variant_errors_total", variant="b") == 0
    assert harness.metric("router_shadow_errors_total", variant="b") == 1


async def test_latency_is_the_assigned_variants_own_call_time(
    harness: Harness, variants: FakeVariants
) -> None:
    """A slow B must not inflate the latency recorded for patients served by A (shadow call)."""
    variants.delay_s["b"] = 0.15
    user_a, user_b = harness.user_in("a"), harness.user_in("b")
    await harness.predict(user_a)
    await harness.predict(user_b)
    rows = harness.rows()
    assert rows[user_a]["latency_ms"] < 100.0
    assert rows[user_b]["latency_ms"] >= 140.0
    assert harness.metric("router_request_seconds_bucket", variant="a", endpoint="/predict", le="0.1") == 1
    assert harness.metric("router_request_seconds_bucket", variant="b", endpoint="/predict", le="0.1") == 0
    assert harness.metric("router_request_seconds_count", variant="b", endpoint="/predict") == 1


# ----------------------------------------------------------------------------- batch


async def test_batch_returns_one_result_per_item_in_order(harness: Harness, variants: FakeVariants) -> None:
    users = [f"{k}:7" for k in range(1024)]
    response = await harness.batch(users, sim_day=2)
    assert response.status_code == 200
    results = response.json()["results"]
    assert [r["user_id"] for r in results] == users
    for i, (user_id, result) in enumerate(zip(users, results, strict=True)):
        arm = harness.arm(user_id)
        assert result["variant"] == arm
        assert result["score"] == pytest.approx(fake_score(arm, features(i % 50)))
        assert result["flagged"] == (fake_score(arm, features(i % 50)) >= THRESHOLD[arm])
        assert result["model_version"] == VERSION[arm]
        assert result["repeat"] is False
        assert result["experiment_id"] == harness.settings.experiment_id
    assert sorted(variants.calls) == [("a", "/predict/batch", 1024), ("b", "/predict/batch", 1024)]

    rows = harness.rows()
    assert len(rows) == 1024
    sample_user = users[37]
    other = "a" if harness.arm(sample_user) == "b" else "b"
    assert rows[sample_user]["score_shadow"] == pytest.approx(fake_score(other, features(37)))
    assert rows[sample_user]["sim_day"] == 2


async def test_batch_of_1024_uses_a_constant_number_of_database_calls(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Performance contract: no per-item round trip to SQLite, whatever the batch size."""
    calls: Counter[str] = Counter()
    for name in ("get_assignments", "get_assignment", "add_exposures", "counts"):
        original = getattr(harness.log, name)

        def counted(*args: Any, _original: Any = original, _name: str = name, **kwargs: Any) -> Any:
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(harness.log, name, counted)

    users = [f"{k}:9" for k in range(1024)]
    start = time.perf_counter()
    assert (await harness.batch(users)).status_code == 200
    elapsed = time.perf_counter() - start
    assert dict(calls) == {"get_assignments": 1, "add_exposures": 1}
    assert elapsed < 5.0, f"a 1024-item batch took {elapsed:.2f} s"

    calls.clear()
    assert (await harness.batch(users)).status_code == 200
    assert dict(calls) == {}, "a batch of known users is answered from the in-memory cache"


async def test_batch_size_is_capped_at_1024(harness: Harness) -> None:
    response = await harness.batch([f"{k}:0" for k in range(1025)])
    assert response.status_code == 422
    assert (await harness.http.post("/predict/batch", json={"sim_day": 0, "items": []})).status_code == 422
    assert harness.rows() == {}


async def test_duplicate_users_inside_a_batch_share_one_exposure(harness: Harness) -> None:
    results = (await harness.batch(["5:0", "6:0", "5:0"], x=lambda i: 10.0 * (i + 1))).json()["results"]
    assert [r["repeat"] for r in results] == [False, False, True]
    assert results[0]["variant"] == results[2]["variant"]
    rows = harness.rows()
    assert len(rows) == 2
    assert rows["5:0"]["score"] == pytest.approx(fake_score(harness.arm("5:0"), features(10.0)))


async def test_invalid_features_are_rejected_before_any_assignment(
    harness: Harness, variants: FakeVariants
) -> None:
    bad = {"user_id": "1:0", "features": {**features(), "unexpected_column": 1}}
    assert (await harness.http.post("/predict", json=bad)).status_code == 422
    empty_id = {"user_id": "", "features": features()}
    assert (await harness.http.post("/predict", json=empty_id)).status_code == 422
    assert harness.rows() == {}
    assert variants.calls == []


# ----------------------------------------------------------------------------- no fallback


@pytest.mark.parametrize("failure", ["http_500", "unreachable", "garbage"])
async def test_no_fallback_when_the_assigned_variant_fails(
    harness: Harness, variants: FakeVariants, failure: str
) -> None:
    getattr(variants, failure).add("b")
    user = harness.user_in("b")
    response = await harness.predict(user, x=40.0)
    assert response.status_code == 503
    body = response.json()
    assert body["variant"] == "b"
    assert body["score"] is None, "the champion's score must never be served to a treatment patient"
    assert "detail" in body

    row = harness.rows()[user]
    assert row["variant"] == "b", "the patient stays in the intention-to-treat population of B"
    assert row["served"] == 0
    assert is_null(row["score"])
    assert row["score_shadow"] == pytest.approx(0.40), "the counterfactual champion score is still logged"
    assert harness.metric("router_variant_errors_total", variant="b") == 1
    assert harness.metric("router_variant_errors_total", variant="a") == 0
    assert harness.metric("router_requests_total", variant="b", endpoint="/predict", status="503") == 1
    assert harness.metric("router_exposures_total", variant="b") == 1
    assert harness.metric("router_flagged_total", variant="b") == 0

    getattr(variants, failure).clear()
    recovered = (await harness.predict(user, x=40.0)).json()
    assert recovered["variant"] == "b"
    assert recovered["repeat"] is True
    assert harness.rows()[user]["served"] == 0, "first exposure wins, also for a failed one"


async def test_batch_reports_errors_per_item_for_the_failing_arm_only(
    harness: Harness, variants: FakeVariants
) -> None:
    variants.unreachable.add("b")
    users = [f"{k}:3" for k in range(400)]
    response = await harness.batch(users)
    assert response.status_code == 200
    results = response.json()["results"]
    n_b = sum(harness.arm(u) == "b" for u in users)
    for user_id, result in zip(users, results, strict=True):
        if harness.arm(user_id) == "b":
            assert "error" in result
            assert result["score"] is None
            assert result["variant"] == "b"
        else:
            assert "error" not in result
            assert result["score"] is not None

    frame = read_frame(harness.settings.exposure_db)
    assert len(frame) == 400
    assert frame.loc[frame["variant"] == "b", "served"].eq(0).all()
    assert frame.loc[frame["variant"] == "a", "served"].eq(1).all()
    assert harness.metric("router_variant_errors_total", variant="b") == n_b
    endpoint = "/predict/batch"
    assert harness.metric("router_requests_total", variant="b", endpoint=endpoint, status="503") == n_b
    assert harness.metric("router_requests_total", variant="a", endpoint=endpoint, status="200") == 400 - n_b


# ----------------------------------------------------------------------------- outcomes


async def test_outcome_ingestion_single_and_batch(harness: Harness) -> None:
    users = [f"{k}:0" for k in range(60)]
    await harness.batch(users)

    single = await harness.http.post("/outcome", json={"user_id": users[0], "readmitted": True, "sim_day": 2})
    assert single.status_code == 200
    assert single.json() == {"user_id": users[0], "variant": harness.arm(users[0]), "stored": True}

    items = [{"user_id": u, "readmitted": i % 3 == 0, "sim_day": 2} for i, u in enumerate(users)]
    items.append({"user_id": "never-seen:0", "readmitted": True, "sim_day": 2})
    batch = await harness.http.post("/outcome/batch", json={"items": items})
    assert batch.status_code == 200
    assert batch.json() == {"stored": 59, "skipped": 1, "duplicates": 1}

    frame = read_frame(harness.settings.exposure_db).set_index("user_id")
    assert frame["readmitted"].notna().all()
    assert frame.loc[users[0], "readmitted"] == 1
    assert frame.loc[users[1], "readmitted"] == 0
    assert frame.loc[users[3], "readmitted"] == 1
    assert (frame["outcome_day"] == 2).all()

    expected = Counter(
        (harness.arm(u), "true" if frame.loc[u, "readmitted"] == 1 else "false") for u in users
    )
    for (variant, readmitted), n in expected.items():
        assert harness.metric("router_outcomes_total", variant=variant, readmitted=readmitted) == n
    rejected = {"variant": "none", "endpoint": "/outcome/batch", "status": "404"}
    assert harness.metric("router_requests_total", **rejected) == 1


async def test_outcome_for_an_unknown_user_is_rejected(harness: Harness) -> None:
    ghost = {"user_id": "ghost:0", "readmitted": True, "sim_day": 1}
    response = await harness.http.post("/outcome", json=ghost)
    assert response.status_code == 404
    assert harness.log.counts()["outcomes"] == {"a": 0, "b": 0}


async def test_a_replayed_outcome_does_not_change_the_data(harness: Harness) -> None:
    user = harness.user_in("a")
    await harness.predict(user)
    first = await harness.http.post("/outcome", json={"user_id": user, "readmitted": False, "sim_day": 2})
    replay = await harness.http.post("/outcome", json={"user_id": user, "readmitted": True, "sim_day": 9})
    assert first.json()["stored"] is True
    assert replay.status_code == 200
    assert replay.json()["stored"] is False
    assert harness.log.counts()["readmissions"] == {"a": 0, "b": 0}
    assert harness.metric("router_outcomes_total", variant="a", readmitted="false") == 1
    assert harness.metric("router_outcomes_total", variant="a", readmitted="true") == 0


async def test_failed_exposures_still_accept_their_outcome(harness: Harness, variants: FakeVariants) -> None:
    """Intention to treat: a patient whose variant call failed keeps contributing an outcome."""
    variants.http_500.add("b")
    user = harness.user_in("b")
    assert (await harness.predict(user)).status_code == 503
    response = await harness.http.post("/outcome", json={"user_id": user, "readmitted": True, "sim_day": 2})
    assert response.status_code == 200
    assert response.json()["variant"] == "b"


# ----------------------------------------------------------------------------- split quality


async def test_fifty_fifty_split_over_20k_users_without_srm(harness: Harness) -> None:
    users = [f"{100000 + k}:{k}" for k in range(20_000)]
    for start in range(0, len(users), 1000):
        response = await harness.batch(users[start : start + 1000])
        assert response.status_code == 200

    counts = harness.log.counts()["exposures"]
    assert counts["a"] + counts["b"] == 20_000
    chi2, p_value = sps.chisquare([counts["a"], counts["b"]])
    assert p_value > 0.001, f"sample ratio mismatch: {counts}, chi2={chi2:.2f}"
    assert harness.metric("router_exposures_total", variant="a") == counts["a"]
    assert harness.metric("router_exposures_total", variant="b") == counts["b"]

    frame = read_frame(harness.settings.exposure_db)
    assert (frame["propensity"] == 0.5).all()
    expected_arm = [harness.arm(u) for u in frame["user_id"]]
    assert list(frame["variant"]) == expected_arm
    # Buckets are uniform inside each arm too (deciles of the arm's own bucket range).
    for variant, low in (("b", 0), ("a", 5000)):
        deciles = ((frame.loc[frame["variant"] == variant, "bucket"] - low) // 500).value_counts()
        assert sps.chisquare(deciles.reindex(range(10), fill_value=0).to_numpy())[1] > 0.001
    assert harness.metric("router_sticky_violations_total", variant="a") == 0
    assert harness.metric("router_sticky_violations_total", variant="b") == 0


async def test_unequal_fixed_split_logs_the_right_propensity(make: Callable[..., Harness]) -> None:
    harness = make(treatment_share=0.2)
    users = [f"{k}:0" for k in range(3000)]
    for start in range(0, 3000, 1000):
        await harness.batch(users[start : start + 1000])
    frame = read_frame(harness.settings.exposure_db)
    n_b = int((frame["variant"] == "b").sum())
    assert sps.chisquare([3000 - n_b, n_b], f_exp=[2400, 600])[1] > 0.001
    assert set(frame.loc[frame["variant"] == "b", "propensity"]) == {0.2}
    assert set(frame.loc[frame["variant"] == "a", "propensity"]) == {0.8}
    assert harness.metric("router_allocation_share", variant="b") == pytest.approx(0.2)
    assert harness.metric("router_allocation_share", variant="a") == pytest.approx(0.8)


# ----------------------------------------------------------------------------- Thompson sampling


async def test_thompson_share_moves_towards_the_better_arm_on_a_new_day(make: Callable[..., Harness]) -> None:
    harness = make(allocation_mode="thompson", thompson_min_share=0.05)
    salt = harness.settings.experiment_salt
    day0 = [f"{k}:0" for k in range(600)]
    results = (await harness.batch(day0, sim_day=0)).json()["results"]
    assert {r["propensity"] for r in results} == {0.5}
    for user_id, result in zip(day0, results, strict=True):
        assert result["variant"] == ("b" if uniform(user_id, salt) < 0.5 else "a")
    assert harness.metric("router_allocation_share", variant="b") == pytest.approx(0.5)

    # Outcomes: every patient of A is readmitted, nobody in B -> B is certainly the better arm.
    items = [{"user_id": r["user_id"], "readmitted": r["variant"] == "a", "sim_day": 0} for r in results]
    assert (await harness.http.post("/outcome/batch", json={"items": items})).json()["stored"] == 600

    same_day = (await harness.batch([f"{k}:1" for k in range(200)], sim_day=0)).json()["results"]
    assert {r["propensity"] for r in same_day} == {0.5}, "the share only moves when a new day starts"

    day1_users = [f"{k}:2" for k in range(1000)]
    day1 = (await harness.batch(day1_users, sim_day=1)).json()["results"]
    experiment = (await harness.http.get("/experiment")).json()
    assert experiment["pi_b"] == pytest.approx(0.95), "clipped to 1 - thompson_min_share"
    assert experiment["max_sim_day"] == 1
    assert harness.metric("router_allocation_share", variant="b") == pytest.approx(0.95)
    assert harness.metric("router_allocation_share", variant="a") == pytest.approx(0.05)
    for user_id, result in zip(day1_users, day1, strict=True):
        expected = "b" if uniform(user_id, salt) < 0.95 else "a"
        assert result["variant"] == expected
        assert result["propensity"] == pytest.approx(0.95 if expected == "b" else 0.05)
    share_b = sum(r["variant"] == "b" for r in day1) / len(day1)
    assert 0.92 < share_b < 0.98

    frame = read_frame(harness.settings.exposure_db).set_index("user_id")
    logged = frame.loc[day1_users, "propensity"].to_numpy()
    assert (np.isclose(logged, 0.95) | np.isclose(logged, 0.05)).all()
    assert harness.log.get_meta("thompson_pi_b_day_1") is not None


async def test_thompson_returning_users_keep_their_arm_and_propensity(make: Callable[..., Harness]) -> None:
    harness = make(allocation_mode="thompson")
    salt = harness.settings.experiment_salt
    # A user whose fixed draw is in [0.5, 0.95): assigned to A at 50/50, would hash to B at 95%.
    mover = next(f"{k}:0" for k in range(10_000) if 0.6 < uniform(f"{k}:0", salt) < 0.9)
    others = [f"{k}:5" for k in range(400)]
    first = (await harness.predict(mover, sim_day=0)).json()
    results = (await harness.batch(others, sim_day=0)).json()["results"]
    assert first["variant"] == "a"
    items = [{"user_id": r["user_id"], "readmitted": r["variant"] == "a", "sim_day": 0} for r in results]
    await harness.http.post("/outcome/batch", json={"items": items})

    assert (await harness.batch([f"{k}:6" for k in range(10)], sim_day=3)).status_code == 200
    assert (await harness.http.get("/experiment")).json()["pi_b"] > 0.9

    again = (await harness.predict(mover, sim_day=3)).json()
    assert again["variant"] == "a", "a returning user keeps the logged arm even though the hash now says B"
    assert again["propensity"] == 0.5
    assert again["repeat"] is True
    violations = harness.metric("router_sticky_violations_total", variant="a")
    assert violations == 0, "moving shares are not a stickiness violation in Thompson mode"

    described = (await harness.http.get(f"/assignment/{mover}")).json()
    assert described["sticky_source"] == "log"
    assert described["variant"] == "a"


async def test_thompson_share_is_restored_after_a_restart(make: Callable[..., Harness]) -> None:
    first = make("bandit", allocation_mode="thompson", thompson_min_share=0.1)
    results = (await first.batch([f"{k}:0" for k in range(400)], sim_day=0)).json()["results"]
    items = [{"user_id": r["user_id"], "readmitted": r["variant"] == "b", "sim_day": 0} for r in results]
    await first.http.post("/outcome/batch", json={"items": items})
    await first.batch(["x:0"], sim_day=1)
    worse = (await first.http.get("/experiment")).json()["pi_b"]
    assert worse == pytest.approx(0.1), "B is worse: floor reached"

    restarted = make("bandit", allocation_mode="thompson", thompson_min_share=0.1)
    experiment = (await restarted.http.get("/experiment")).json()
    assert experiment["pi_b"] == pytest.approx(0.1)
    assert experiment["max_sim_day"] == 1
    assert restarted.metric("router_allocation_share", variant="b") == pytest.approx(0.1)


async def test_thompson_without_outcomes_keeps_the_initial_share(make: Callable[..., Harness]) -> None:
    harness = make(allocation_mode="thompson")
    await harness.batch(["1:0"], sim_day=0)
    await harness.batch(["2:0"], sim_day=4)
    assert (await harness.http.get("/experiment")).json()["pi_b"] == 0.5


async def test_fixed_mode_never_moves_the_share(harness: Harness) -> None:
    results = (await harness.batch([f"{k}:0" for k in range(300)], sim_day=0)).json()["results"]
    items = [{"user_id": r["user_id"], "readmitted": r["variant"] == "a", "sim_day": 0} for r in results]
    await harness.http.post("/outcome/batch", json={"items": items})
    later = (await harness.batch([f"{k}:1" for k in range(300)], sim_day=5)).json()["results"]
    assert {r["propensity"] for r in later} == {0.5}
    assert (await harness.http.get("/experiment")).json()["pi_b"] == 0.5


# ----------------------------------------------------------------------------- introspection and metrics


async def test_assignment_endpoint_reports_hash_then_log(harness: Harness) -> None:
    user = harness.user_in("b")
    before = (await harness.http.get(f"/assignment/{user}")).json()
    assert before == {
        "user_id": user,
        "variant": "b",
        "bucket": bucket(user, harness.settings.experiment_salt),
        "propensity": 0.5,
        "sticky_source": "hash",
    }
    assert harness.rows() == {}, "looking up an assignment must not create an exposure"
    await harness.predict(user)
    after = (await harness.http.get(f"/assignment/{user}")).json()
    assert after == {**before, "sticky_source": "log"}


async def test_experiment_and_health_endpoints(harness: Harness) -> None:
    users = [f"{k}:0" for k in range(100)]
    await harness.batch(users, sim_day=4)
    experiment = (await harness.http.get("/experiment")).json()
    assert experiment["experiment_id"] == harness.settings.experiment_id
    assert experiment["allocation_mode"] == "fixed"
    assert experiment["pi_b"] == 0.5
    assert experiment["max_sim_day"] == 4
    assert experiment["counts"]["exposures"]["a"] + experiment["counts"]["exposures"]["b"] == 100
    assert harness.settings.experiment_salt not in json.dumps(experiment), "the salt is not exposed"

    health = await harness.http.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"


async def test_metrics_exposition_has_a_variant_label_on_every_router_metric(harness: Harness) -> None:
    users = [f"{k}:0" for k in range(200)]
    await harness.batch(users, x=lambda i: float(i % 60))
    await harness.predict(users[0])
    await harness.http.post("/outcome", json={"user_id": users[0], "readmitted": True, "sim_day": 1})

    response = await harness.http.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    text = response.text
    for name in (
        "router_requests_total",
        "router_request_seconds_bucket",
        "router_exposures_total",
        "router_flagged_total",
        "router_outcomes_total",
        "router_score_bucket",
        "router_variant_errors_total",
        "router_repeat_requests_total",
        "router_sticky_violations_total",
        "router_allocation_share",
    ):
        lines = [line for line in text.splitlines() if line.startswith(name + "{")]
        assert lines, f"{name} is not exposed"
        assert all('variant="' in line for line in lines), f"{name} has a series without a variant label"
        if name != "router_outcomes_total":  # a single outcome was posted: one arm only
            assert any('variant="a"' in line for line in lines)
            assert any('variant="b"' in line for line in lines)

    n_b = sum(harness.arm(u) == "b" for u in users)
    flagged_b = sum(
        fake_score("b", features(i % 60)) >= THRESHOLD["b"]
        for i, u in enumerate(users)
        if harness.arm(u) == "b"
    )
    assert harness.metric("router_exposures_total", variant="b") == n_b
    assert harness.metric("router_flagged_total", variant="b") == flagged_b
    assert harness.metric("router_score_count", variant="b") == n_b
    assert harness.metric("router_request_seconds_count", variant="b", endpoint="/predict/batch") == 1


async def test_user_ids_never_appear_as_metric_label_values(harness: Harness, variants: FakeVariants) -> None:
    users = [f"zq{k}:{k}" for k in range(300)]
    await harness.batch(users)
    variants.http_500.add("a")
    for user in users[:20]:
        await harness.predict(user)
        await harness.predict(f"new-{user}")
        await harness.http.post("/outcome", json={"user_id": user, "readmitted": True, "sim_day": 1})
    await harness.http.post("/outcome", json={"user_id": "zqghost:0", "readmitted": True, "sim_day": 1})
    await harness.http.get(f"/assignment/{users[0]}")

    identifiers = set(users) | {f"new-{u}" for u in users[:20]} | {"zqghost:0"}
    identifiers |= {u.split(":")[0] for u in users}
    allowed_labels = {"variant", "endpoint", "status", "readmitted", "le"}
    label_values: set[str] = set()
    for family in harness.registry.collect():
        for sample in family.samples:
            assert set(sample.labels) <= allowed_labels, f"unexpected label on {sample.name}: {sample.labels}"
            label_values.update(sample.labels.values())
    assert not (label_values & identifiers)
    assert {v for v in label_values if "zq" in v} == set()
    assert label_values <= {"a", "b", "none", "true", "false", "200", "404", "503", "+Inf"} | {
        "/predict",
        "/predict/batch",
        "/outcome",
    } | {repr(float(b)) for b in (*router_module.LATENCY_BUCKETS, *router_module.SCORE_BUCKETS)}
    assert "zq" not in (await harness.http.get("/metrics")).text


# ----------------------------------------------------------------------------- wiring


async def test_end_to_end_with_in_process_variant_apps(tmp_path: Path) -> None:
    """Same flow with real ASGI applications as variants (httpx.ASGITransport mounted per host)."""

    def variant_app(variant: str) -> FastAPI:
        api = FastAPI()

        @api.post("/predict")
        async def predict(body: dict[str, Any]) -> dict[str, Any]:
            score = fake_score(variant, body["features"])
            return {
                "variant": variant,
                "model_version": VERSION[variant],
                "score": score,
                "flagged": score >= THRESHOLD[variant],
                "threshold": THRESHOLD[variant],
            }

        @api.post("/predict/batch")
        async def predict_batch(body: dict[str, Any]) -> dict[str, Any]:
            scores = [fake_score(variant, r) for r in body["records"]]
            return {
                "variant": variant,
                "model_version": VERSION[variant],
                "threshold": THRESHOLD[variant],
                "scores": scores,
                "flagged": [s >= THRESHOLD[variant] for s in scores],
            }

        return api

    settings = Settings(exposure_db=str(tmp_path / "e2e.db"))
    mounts = {
        "all://variant-a": httpx.ASGITransport(app=variant_app("a")),
        "all://variant-b": httpx.ASGITransport(app=variant_app("b")),
    }
    log = ExposureLog(settings.exposure_db)
    async with httpx.AsyncClient(mounts=mounts) as variant_client:
        app = create_app(settings, log, variant_client)
        router_transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=router_transport, base_url="http://router") as http:
            users = [f"{k}:0" for k in range(500)]
            items = [{"user_id": u, "features": features(i % 50)} for i, u in enumerate(users)]
            batch = await http.post("/predict/batch", json={"sim_day": 0, "items": items})
            results = batch.json()["results"]
            single = (await http.post("/predict", json={"user_id": users[0], "features": features(0)})).json()
            assert single["repeat"] is True
            assert single["variant"] == results[0]["variant"]
            outcomes = [{"user_id": u, "readmitted": False, "sim_day": 2} for u in users]
            assert (await http.post("/outcome/batch", json={"items": outcomes})).json()["stored"] == 500
    try:
        frame = read_frame(settings.exposure_db)
        assert len(frame) == 500
        assert frame["served"].eq(1).all()
        assert frame["score_shadow"].notna().all()
        discordant = frame["flagged"] != frame["flagged_shadow"]
        assert 0 < discordant.sum() < 500, "the fake models disagree on some patients only"
        assert frame["readmitted"].notna().all()
    finally:
        log.close()


def test_create_app_owns_and_closes_its_resources(tmp_path: Path) -> None:
    """Without injection the factory opens the exposure DB from the settings and closes it on shutdown."""
    settings = Settings(exposure_db=str(tmp_path / "owned" / "exposure.db"))
    app = create_app(settings)
    assert Path(settings.exposure_db).exists()
    experiment = app.state.experiment

    async def run_lifespan() -> None:
        async with app.router.lifespan_context(app):
            assert experiment.log.counts()["exposures"] == {"a": 0, "b": 0}

    asyncio.run(run_lifespan())
    assert experiment.client.is_closed
    with pytest.raises(Exception, match="closed"):
        experiment.log.counts()


def test_importing_the_serving_modules_has_no_side_effects() -> None:
    """Importing must not create the app (which would open /state) nor pull in MLflow or matplotlib."""
    assert "app" not in vars(router_module), "the module-level app must be created lazily"
    code = (
        "import sys;"
        "import readmit_ab.serving.router as r, readmit_ab.serving.variant as v;"
        "assert 'app' not in vars(r);"
        "assert 'mlflow' not in sys.modules and 'matplotlib' not in sys.modules;"
        "print('ok')"
    )
    command = [sys.executable, "-P", "-c", code]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_module_level_app_is_created_on_first_access(tmp_path: Path) -> None:
    """``uvicorn readmit_ab.serving.router:app`` resolves the attribute; it must build the real app."""
    code = (
        "import readmit_ab.serving.router as r;"
        "app = r.app;"
        "assert app is r.app;"
        "assert {'/predict', '/predict/batch', '/outcome', '/outcome/batch', '/experiment', '/health'}"
        " <= {route.path for route in app.routes};"
        "from prometheus_client import REGISTRY;"
        "assert REGISTRY.get_sample_value('router_allocation_share', {'variant': 'b'}) == 0.5;"
        "print('ok')"
    )
    env = {**os.environ, "EXPOSURE_DB": str(tmp_path / "lazy" / "exposure.db")}
    command = [sys.executable, "-P", "-c", code]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "lazy" / "exposure.db").exists()
