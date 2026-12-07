"""Tests of the traffic simulator: pure planning logic, the outcome model, and full runs against an
in-process fake router (FastAPI app behind ``httpx.ASGITransport``, so no socket is ever opened)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

pytest.importorskip("readmit_ab.outcome", reason="outcome model (SERVING) not available yet")

from readmit_ab import simulator as sim
from readmit_ab.outcome import is_responder, observed_outcome


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------
def make_population(n: int = 60, base_rate: float = 0.4, seed: int = 7) -> sim.Population:
    """A small synthetic test split; ``risk`` drives the fake router's flag so flags are not constant."""
    rng = np.random.default_rng(seed)
    return sim.Population(
        patient_ids=np.array([str(1000 + i) for i in range(n)], dtype=object),
        y=(rng.random(n) < base_rate).astype(np.int64),
        records=[{"risk": float(rng.random()), "age": "[70-80)"} for _ in range(n)],
    )


class FakeRouter:
    """Minimal stand-in for the real router: sticky hash assignment, exposure and outcome stores."""

    def __init__(
        self,
        *,
        health_failures: int = 0,
        batch_failures: int = 0,
        break_stickiness: bool = False,
        failing_patients: frozenset[str] = frozenset(),
    ) -> None:
        self.health_failures = health_failures
        self.batch_failures = batch_failures
        self.break_stickiness = break_stickiness
        self.failing_patients = failing_patients
        self.exposures: dict[str, dict[str, Any]] = {}
        self.outcomes: dict[str, dict[str, Any]] = {}
        self.requests: Counter[str] = Counter()
        self.batch_sizes: list[int] = []
        self.app = self._build()

    @staticmethod
    def hash_variant(user_id: str) -> str:
        return "b" if int(hashlib.sha256(user_id.encode()).hexdigest()[:8], 16) % 2 else "a"

    def _predict(self, user_id: str, features: dict[str, Any], sim_day: int) -> dict[str, Any]:
        known = self.exposures.get(user_id)
        if known is not None:
            variant = known["variant"]
            if self.break_stickiness:
                variant = "a" if variant == "b" else "b"
            return {**known, "variant": variant, "repeat": True}
        variant = self.hash_variant(user_id)
        if user_id.split(":")[0] in self.failing_patients:
            unserved = {"user_id": user_id, "variant": variant, "served": 0, "sim_day": sim_day}
            self.exposures[user_id] = unserved
            return {"user_id": user_id, "error": "variant unavailable"}
        threshold = 0.5 if variant == "a" else 0.4
        row = {
            "user_id": user_id,
            "experiment_id": "fake",
            "variant": variant,
            "model_version": "1" if variant == "a" else "2",
            "score": features["risk"],
            "flagged": features["risk"] >= threshold,
            "propensity": 0.5,
            "sim_day": sim_day,
        }
        self.exposures[user_id] = row
        return {**row, "repeat": False}

    def _build(self) -> FastAPI:
        app = FastAPI()

        @app.get("/health")
        async def health() -> JSONResponse:
            self.requests["health"] += 1
            if self.health_failures > 0:
                self.health_failures -= 1
                return JSONResponse({"status": "starting"}, status_code=503)
            return JSONResponse({"status": "ok"})

        @app.post("/predict/batch")
        async def predict_batch(body: dict[str, Any]) -> JSONResponse:
            self.requests["predict_batch"] += 1
            if self.batch_failures > 0:
                self.batch_failures -= 1
                return JSONResponse({"detail": "warming up"}, status_code=503)
            self.batch_sizes.append(len(body["items"]))
            results = [self._predict(i["user_id"], i["features"], body["sim_day"]) for i in body["items"]]
            return JSONResponse({"results": results})

        @app.post("/predict")
        async def predict(body: dict[str, Any]) -> JSONResponse:
            self.requests["predict"] += 1
            result = self._predict(body["user_id"], body["features"], body["sim_day"])
            if "error" in result:
                return JSONResponse({"detail": result["error"]}, status_code=503)
            return JSONResponse(result)

        @app.post("/outcome/batch")
        async def outcome_batch(body: dict[str, Any]) -> JSONResponse:
            self.requests["outcome_batch"] += 1
            stored = skipped = 0
            for item in body["items"]:
                if item["user_id"] not in self.exposures:
                    skipped += 1
                    continue
                self.outcomes.setdefault(item["user_id"], item)
                stored += 1
            return JSONResponse({"stored": stored, "skipped": skipped})

        return app

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://router")


class SleepRecorder:
    """Replaces ``asyncio.sleep`` so retries and pacing take no wall-clock time in tests."""

    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def config(tmp_path, **overrides: Any) -> sim.SimConfig:
    base: dict[str, Any] = {
        "n_users": 400,
        "days": 8,
        "batch_size": 32,
        "concurrency": 4,
        "label_delay_days": 2,
        "repeat_frac": 0.1,
        "seed": 3,
        "manifest": str(tmp_path / "state" / "sim_manifest.json"),
    }
    base.update(overrides)
    return sim.SimConfig(**base)


async def run(cfg: sim.SimConfig, population: sim.Population, router: FakeRouter) -> tuple[dict, list[str]]:
    lines: list[str] = []
    async with router.client() as client:
        manifest = await sim.simulate(cfg, population, client, sleep=SleepRecorder(), emit=lines.append)
    return manifest, lines


# --------------------------------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------------------------------
def test_draw_cohort_is_seeded_and_with_replacement() -> None:
    rows = sim.draw_cohort(50, 2000, seed=11)
    assert rows.shape == (2000,)
    assert rows.min() >= 0 and rows.max() < 50
    assert len(np.unique(rows)) == 50  # far more draws than patients: every patient comes back
    np.testing.assert_array_equal(rows, sim.draw_cohort(50, 2000, seed=11))
    assert not np.array_equal(rows, sim.draw_cohort(50, 2000, seed=12))


def test_user_ids_clone_are_unique_and_patient_ids_collapse() -> None:
    patient_ids = np.array(["p1", "p2", "p3"], dtype=object)
    rows = np.array([0, 2, 0, 1, 0])
    clone = sim.make_user_ids(patient_ids, rows, "clone")
    patient = sim.make_user_ids(patient_ids, rows, "patient")
    assert clone == ["p1:0", "p3:1", "p1:2", "p2:3", "p1:4"]
    assert len(set(clone)) == len(rows)
    assert patient == ["p1:0", "p3:0", "p1:0", "p2:0", "p1:0"]
    assert all(uid.split(":")[0] == patient_ids[r] for uid, r in zip(clone, rows, strict=True))
    with pytest.raises(ValueError):
        sim.make_user_ids(patient_ids, rows, "cluster")


@pytest.mark.parametrize(("n_users", "days"), [(100, 7), (28, 28), (1000, 28), (5, 3), (3, 5)])
def test_assign_days_spreads_users_evenly(n_users: int, days: int) -> None:
    day_of = sim.assign_days(n_users, days)
    assert len(day_of) == n_users
    assert np.all(np.diff(day_of) >= 0)
    assert day_of.min() == 0 and day_of.max() <= days - 1
    sizes = np.bincount(day_of, minlength=days)
    assert sizes.sum() == n_users
    assert sizes.max() - sizes.min() <= 1


def test_plan_clone_mode_new_and_repeat_visits() -> None:
    patient_ids = np.array([str(i) for i in range(40)], dtype=object)
    plans = sim.build_plan(patient_ids, n_users=500, days=10, unit="clone", repeat_frac=0.1, seed=5)
    assert [p.day for p in plans] == list(range(10))
    new_ids = [uid for p in plans for uid, _ in p.new]
    assert len(new_ids) == len(set(new_ids)) == 500
    assert plans[0].repeats == []  # nobody can come back on the first day
    first_day = {uid: p.day for p in plans for uid, _ in p.new}
    for plan in plans[1:]:
        assert len(plan.repeats) == 5  # 10% of 50 daily users
        assert len({uid for uid, _ in plan.repeats}) == 5
        assert all(first_day[uid] < plan.day for uid, _ in plan.repeats)
    for plan in plans:
        for uid, row in plan.new + plan.repeats:
            assert uid.split(":")[0] == patient_ids[row]


def test_plan_is_deterministic_and_cohort_does_not_depend_on_repeat_frac() -> None:
    patient_ids = np.array([str(i) for i in range(30)], dtype=object)
    one = sim.build_plan(patient_ids, 300, 6, "clone", 0.2, seed=9)
    two = sim.build_plan(patient_ids, 300, 6, "clone", 0.2, seed=9)
    none = sim.build_plan(patient_ids, 300, 6, "clone", 0.0, seed=9)
    assert one == two
    assert [p.new for p in one] == [p.new for p in none]
    assert all(p.repeats == [] for p in none)
    assert one != sim.build_plan(patient_ids, 300, 6, "clone", 0.2, seed=10)


def test_plan_patient_mode_treats_redrawn_patients_as_repeat_visits() -> None:
    patient_ids = np.array([str(i) for i in range(20)], dtype=object)
    plans = sim.build_plan(patient_ids, n_users=400, days=4, unit="patient", repeat_frac=0.0, seed=1)
    new_ids = [uid for p in plans for uid, _ in p.new]
    assert len(new_ids) == len(set(new_ids)) == 20  # information is capped by the distinct patients
    assert all(uid.endswith(":0") for uid in new_ids)
    assert sum(p.n_visits for p in plans) == 400
    assert sum(len(p.repeats) for p in plans) == 380


# --------------------------------------------------------------------------------------------------
# Outcome model
# --------------------------------------------------------------------------------------------------
def test_simulated_outcome_follows_the_potential_outcomes_model() -> None:
    seed, p = 20261207, 0.30
    ids = [f"{i}:{i}" for i in range(4000)]
    assert all(sim.simulated_outcome(u, 0, True, seed, p) == 0 for u in ids[:200])
    assert all(sim.simulated_outcome(u, 0, False, seed, p) == 0 for u in ids[:200])
    assert all(sim.simulated_outcome(u, 1, False, seed, p) == 1 for u in ids[:200])
    treated = np.array([sim.simulated_outcome(u, 1, True, seed, p) for u in ids])
    assert abs((1 - treated.mean()) - p) < 0.03  # a flagged would-be readmission is avoided w.p. p
    for u in ids[:50]:
        expected = observed_outcome(1, True, is_responder(u, seed, p))
        assert sim.simulated_outcome(u, 1, True, seed, p) == expected


def test_outcome_extremes() -> None:
    ids = [f"7:{i}" for i in range(300)]
    assert all(sim.simulated_outcome(u, 1, True, 1, 0.0) == 1 for u in ids)
    assert all(sim.simulated_outcome(u, 1, True, 1, 1.0) == 0 for u in ids)


# --------------------------------------------------------------------------------------------------
# End-to-end runs against the fake router
# --------------------------------------------------------------------------------------------------
async def test_batch_run_flushes_every_delayed_outcome(tmp_path) -> None:
    population = make_population()
    router = FakeRouter()
    cfg = config(tmp_path)
    manifest, lines = await run(cfg, population, router)

    totals = manifest["totals"]
    assert totals["unique_users"] == cfg.n_users == len(router.exposures)
    assert len(router.outcomes) == cfg.n_users  # nothing left pending after the last day
    assert totals["outcomes_posted"] == cfg.n_users and totals["outcomes_skipped"] == 0
    assert totals["repeat_visits"] == totals["repeat_confirmed"] > 0
    assert totals["visits_sent"] == cfg.n_users + totals["repeat_visits"]
    assert manifest["sticky_violations"] == 0 and manifest["success"] is True
    assert sum(totals["exposed"].values()) == cfg.n_users
    assert set(totals["exposed"]) == {"a", "b"}
    assert max(router.batch_sizes) <= cfg.batch_size
    assert len(lines) == cfg.days and lines[0].startswith("day   1/8")

    patient_y = dict(zip(population.patient_ids, population.y, strict=True))
    readmissions = Counter()
    for user_id, exposure in router.exposures.items():
        outcome = router.outcomes[user_id]
        # The label arrives label_delay days after the exposure, also for the final flush.
        assert outcome["sim_day"] == exposure["sim_day"] + cfg.label_delay_days
        expected = sim.simulated_outcome(
            user_id, int(patient_y[user_id.split(":")[0]]), exposure["flagged"], cfg.outcome_seed, cfg.p_avoid
        )
        assert int(outcome["readmitted"]) == expected
        readmissions[exposure["variant"]] += expected
    assert totals["readmissions"] == dict(sorted(readmissions.items()))

    on_disk = json.loads((tmp_path / "state" / "sim_manifest.json").read_text(encoding="utf-8"))
    assert on_disk["args"]["n_users"] == cfg.n_users
    assert on_disk["totals"] == totals
    assert on_disk["started_at"] <= on_disk["ended_at"]


async def test_single_mode_matches_batch_mode(tmp_path) -> None:
    population = make_population()
    batch_router, single_router = FakeRouter(), FakeRouter()
    batch, _ = await run(config(tmp_path, n_users=120, days=4), population, batch_router)
    single_cfg = config(tmp_path, n_users=120, days=4, mode="single", rate=500.0)
    single, _ = await run(single_cfg, population, single_router)
    assert single_router.requests["predict"] == single["totals"]["visits_sent"]
    assert single_router.requests["predict_batch"] == 0
    assert single["totals"] == batch["totals"]
    assert single_router.outcomes == batch_router.outcomes


async def test_patient_mode_exposes_each_real_patient_once(tmp_path) -> None:
    population = make_population(n=25)
    router = FakeRouter()
    cfg = config(tmp_path, unit="patient", n_users=300, repeat_frac=0.0)
    manifest, _ = await run(cfg, population, router)
    assert len(router.exposures) == len(router.outcomes) == 25
    assert manifest["totals"]["unique_users"] == 25
    assert manifest["totals"]["repeat_visits"] == manifest["totals"]["repeat_confirmed"] == 275
    assert manifest["sticky_violations"] == 0


async def test_stickiness_violations_are_counted_and_fail_the_run(tmp_path) -> None:
    router = FakeRouter(break_stickiness=True)
    manifest, _ = await run(config(tmp_path), make_population(), router)
    assert manifest["sticky_violations"] == manifest["totals"]["repeat_visits"] > 0
    assert manifest["totals"]["repeat_confirmed"] == 0
    assert manifest["success"] is False
    example = manifest["violation_examples"][0]
    assert example["first_variant"] != example["variant"]


def test_main_returns_non_zero_on_violations(tmp_path, monkeypatch, capsys) -> None:
    population = make_population()

    def fake_amain(router: FakeRouter):
        async def _amain(cfg: sim.SimConfig) -> dict:
            async with router.client() as client:
                return await sim.simulate(cfg, population, client, sleep=SleepRecorder(), emit=lambda _: None)

        return _amain

    argv = ["--n-users", "200", "--days", "5", "--repeat-frac", "0.1", "--batch-size", "50"]
    argv += ["--manifest", str(tmp_path / "m.json")]
    monkeypatch.setattr(sim, "_amain", fake_amain(FakeRouter()))
    assert sim.main(argv) == 0
    monkeypatch.setattr(sim, "_amain", fake_amain(FakeRouter(break_stickiness=True)))
    assert sim.main(argv) == 2
    assert "FAILED" in capsys.readouterr().err


async def test_failed_variant_keeps_the_user_in_the_itt_population(tmp_path) -> None:
    population = make_population()
    failing = frozenset(str(p) for p in population.patient_ids[:6])
    for mode in ("batch", "single"):
        router = FakeRouter(failing_patients=failing)
        manifest, _ = await run(config(tmp_path, mode=mode, repeat_frac=0.0), population, router)
        totals = manifest["totals"]
        unserved = [u for u, e in router.exposures.items() if e.get("served") == 0]
        assert totals["serving_errors"] == totals["exposed"]["unserved"] == len(unserved) > 0
        assert len(router.outcomes) == len(router.exposures)  # outcome still reported
        patient_y = dict(zip(population.patient_ids, population.y, strict=True))
        for user_id in unserved:  # nobody phoned them: the untreated outcome is observed
            assert int(router.outcomes[user_id]["readmitted"]) == int(patient_y[user_id.split(":")[0]])
        assert manifest["success"] is True


# --------------------------------------------------------------------------------------------------
# Robustness
# --------------------------------------------------------------------------------------------------
async def test_waits_for_the_router_and_retries_transient_failures(tmp_path) -> None:
    router = FakeRouter(health_failures=3, batch_failures=2)
    sleeper = SleepRecorder()
    cfg = config(tmp_path, n_users=64, days=2, repeat_frac=0.0)
    async with router.client() as client:
        manifest = await sim.simulate(cfg, make_population(), client, sleep=sleeper, emit=lambda _: None)
    assert router.requests["health"] == 4
    assert sleeper.calls[:3] == [0.5, 1.0, 2.0]  # exponential backoff while the router boots
    assert manifest["totals"]["unique_users"] == 64 and len(router.outcomes) == 64


async def test_wait_until_ready_gives_up_after_the_timeout() -> None:
    router = FakeRouter(health_failures=10**6)
    async with router.client() as client:
        with pytest.raises(sim.RouterUnavailableError):
            await sim.wait_until_ready(client, timeout_s=0.0, sleep=SleepRecorder())


async def test_post_with_retry_handles_transport_errors_and_exhaustion() -> None:
    attempts = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise httpx.ConnectError("router is down", request=request)
        return httpx.Response(200, json={"ok": True})

    sleeper = SleepRecorder()
    async with httpx.AsyncClient(transport=httpx.MockTransport(flaky), base_url="http://router") as client:
        response = await sim.post_with_retry(client, "/x", {}, sleep=sleeper)
    assert response.json() == {"ok": True} and attempts["n"] == 3 and sleeper.calls == [0.5, 1.0]

    always_503 = httpx.MockTransport(lambda request: httpx.Response(503))
    async with httpx.AsyncClient(transport=always_503, base_url="http://router") as client:
        with pytest.raises(sim.RouterUnavailableError):
            await sim.post_with_retry(client, "/x", {}, retries=3, sleep=SleepRecorder())
        untouched = await sim.post_with_retry(client, "/x", {}, retry_statuses=(502,), sleep=SleepRecorder())
    assert untouched.status_code == 503  # statuses outside the retry list go back to the caller


async def test_day_seconds_pads_each_simulated_day(tmp_path) -> None:
    sleeper = SleepRecorder()
    cfg = config(tmp_path, n_users=40, days=4, repeat_frac=0.0, day_seconds=3600.0)
    router = FakeRouter()
    async with router.client() as client:
        await sim.simulate(cfg, make_population(), client, sleep=sleeper, emit=lambda _: None)
    assert len(sleeper.calls) == 4 and all(3500.0 < s <= 3600.0 for s in sleeper.calls)


# --------------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------------
def test_parse_args_defaults_match_the_spec(monkeypatch) -> None:
    for name in list(__import__("os").environ):
        if name.startswith("SIM_") or name in ("SEED", "P_AVOID", "OUTCOME_SEED"):
            monkeypatch.delenv(name)
    cfg = sim.parse_args([])
    assert cfg == sim.SimConfig()
    assert (cfg.n_users, cfg.days, cfg.mode) == (360_000, 28, "batch")
    assert (cfg.batch_size, cfg.concurrency) == (256, 8)
    assert (cfg.label_delay_days, cfg.repeat_frac, cfg.unit, cfg.seed) == (2, 0.02, "clone", 42)
    assert (cfg.p_avoid, cfg.outcome_seed, cfg.rate, cfg.day_seconds) == (0.30, 20261207, 0.0, 0.0)
    assert cfg.router_url == "http://router:8000"
    assert cfg.test_path == "/data/processed/test.parquet" and cfg.manifest == "/state/sim_manifest.json"


def test_parse_args_environment_and_cli_precedence(monkeypatch) -> None:
    monkeypatch.setenv("SIM_N_USERS", "1234")
    monkeypatch.setenv("SIM_UNIT", "patient")
    monkeypatch.setenv("SIM_DAY_SECONDS", "1.5")
    monkeypatch.setenv("P_AVOID", "0.2")
    monkeypatch.delenv("SIM_P_AVOID", raising=False)
    cfg = sim.parse_args(["--days", "7"])
    assert (cfg.n_users, cfg.unit, cfg.day_seconds, cfg.days, cfg.p_avoid) == (1234, "patient", 1.5, 7, 0.2)
    assert sim.parse_args(["--n-users", "9"]).n_users == 9  # the command line wins over the environment


@pytest.mark.parametrize(
    "bad",
    [
        {"n_users": 0},
        {"days": 0},
        {"mode": "stream"},
        {"unit": "cluster"},
        {"batch_size": 2000},
        {"concurrency": 0},
        {"repeat_frac": 1.5},
        {"p_avoid": -0.1},
        {"label_delay_days": -1},
    ],
)
def test_config_rejects_invalid_values(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        sim.SimConfig(**bad)


def test_population_validates_its_shape() -> None:
    with pytest.raises(ValueError):
        sim.Population(patient_ids=np.array(["1"], dtype=object), y=np.array([0, 1]), records=[{}])
    with pytest.raises(ValueError):
        sim.Population(patient_ids=np.array([], dtype=object), y=np.array([]), records=[])
