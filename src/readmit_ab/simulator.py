"""Traffic simulator: replays the held-out test patients through the router as a live A/B test.

Why this module exists
----------------------
The experiment needs traffic and, 30 days later, outcomes.  We have neither, so the simulator plays
both roles: it draws discharged patients **with replacement** from the test split, sends them to the
router day by day, and later reports each patient's simulated 30-day readmission with the label delay a
real hospital feed would have.

Design choices that matter for the statistics
---------------------------------------------
* The randomisation unit is the ``user_id``.  In ``clone`` mode every draw is a new virtual patient
  (``"<patient_nbr>:<draw index>"``), so units are independent and a plain two-proportion test is valid.
  In ``patient`` mode the id is ``"<patient_nbr>:0"``: drawing the same real patient twice is a *repeat
  visit* of the same unit, the exposure log keeps one row per real patient, and the experiment can never
  hold more information than the distinct patients of the test split.  That contrast is the
  "sampling with replacement trap" studied offline.
* The outcome uses common random numbers: whether a patient responds to the call is a latent property
  of the patient (a hash of the id), not of the arm, so the two arms differ only through who is flagged.
* Planning (who visits on which day, who comes back) is pure and seeded; all network I/O is isolated in
  :class:`TrafficRunner`, which takes an ``httpx.AsyncClient`` so tests can plug in an in-process router.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from readmit_ab.outcome import is_responder, observed_outcome

logger = logging.getLogger("readmit_ab.simulator")

#: The router rejects larger batches (spec section 9), so the simulator never builds one.
MAX_BATCH_ITEMS = 1024
#: Statuses that mean "the router or a dependency is not ready yet", worth retrying.
RETRY_STATUSES = (502, 503, 504)

Visit = tuple[str, int]
"""One request to send: ``(user_id, row index into the population)``."""


# --------------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SimConfig:
    """Every knob of a simulation run; written verbatim into the manifest for reproducibility."""

    router_url: str = "http://router:8000"
    n_users: int = 360_000
    days: int = 28
    mode: str = "batch"
    batch_size: int = 256
    concurrency: int = 8
    rate: float = 0.0
    day_seconds: float = 0.0
    label_delay_days: int = 2
    repeat_frac: float = 0.02
    unit: str = "clone"
    seed: int = 42
    p_avoid: float = 0.30
    outcome_seed: int = 20261207
    test_path: str = "/data/processed/test.parquet"
    manifest: str = "/state/sim_manifest.json"

    def __post_init__(self) -> None:
        """Reject impossible settings early: a bad run costs minutes and pollutes the exposure log."""
        if self.n_users < 1 or self.days < 1:
            raise ValueError("n_users and days must be >= 1")
        if self.mode not in ("batch", "single"):
            raise ValueError("mode must be 'batch' or 'single'")
        if self.unit not in ("clone", "patient"):
            raise ValueError("unit must be 'clone' or 'patient'")
        if not 1 <= self.batch_size <= MAX_BATCH_ITEMS:
            raise ValueError(f"batch_size must be in [1, {MAX_BATCH_ITEMS}]")
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.rate < 0 or self.day_seconds < 0 or self.label_delay_days < 0:
            raise ValueError("rate, day_seconds and label_delay_days must be >= 0")
        if not 0.0 <= self.repeat_frac <= 1.0:
            raise ValueError("repeat_frac must be in [0, 1]")
        if not 0.0 <= self.p_avoid <= 1.0:
            raise ValueError("p_avoid must be in [0, 1]")


def _env(names: Sequence[str], default: Any, cast: Callable[[str], Any]) -> Any:
    """Return the first set environment variable among ``names`` (cast), else ``default``."""
    for name in names:
        raw = os.environ.get(name)
        if raw is not None and raw != "":
            return cast(raw)
    return default


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI; every option falls back to ``SIM_<OPTION>`` so compose can configure it by env.

    ``seed``, ``p_avoid`` and ``outcome_seed`` additionally fall back to the global settings variables
    (``SEED``, ``P_AVOID``, ``OUTCOME_SEED``) because the offline twin reads the same values and the two
    must agree for the ground-truth comparison to be meaningful.
    """
    d = SimConfig()
    p = argparse.ArgumentParser(
        prog="python -m readmit_ab.simulator",
        description="Replay test patients through the A/B router and feed back delayed simulated outcomes.",
    )
    p.add_argument("--router-url", default=_env(["SIM_ROUTER_URL"], d.router_url, str))
    p.add_argument("--n-users", type=int, default=_env(["SIM_N_USERS"], d.n_users, int))
    p.add_argument("--days", type=int, default=_env(["SIM_DAYS"], d.days, int))
    p.add_argument("--mode", choices=("batch", "single"), default=_env(["SIM_MODE"], d.mode, str))
    p.add_argument("--batch-size", type=int, default=_env(["SIM_BATCH_SIZE"], d.batch_size, int))
    p.add_argument("--concurrency", type=int, default=_env(["SIM_CONCURRENCY"], d.concurrency, int))
    p.add_argument(
        "--rate",
        type=float,
        default=_env(["SIM_RATE"], d.rate, float),
        help="requests/s cap in single mode, 0 = unlimited",
    )
    p.add_argument(
        "--day-seconds",
        type=float,
        default=_env(["SIM_DAY_SECONDS"], d.day_seconds, float),
        help="minimum wall-clock duration of a simulated day (live demos)",
    )
    p.add_argument(
        "--label-delay-days", type=int, default=_env(["SIM_LABEL_DELAY_DAYS"], d.label_delay_days, int)
    )
    p.add_argument("--repeat-frac", type=float, default=_env(["SIM_REPEAT_FRAC"], d.repeat_frac, float))
    p.add_argument("--unit", choices=("clone", "patient"), default=_env(["SIM_UNIT"], d.unit, str))
    p.add_argument("--seed", type=int, default=_env(["SIM_SEED", "SEED"], d.seed, int))
    p.add_argument("--p-avoid", type=float, default=_env(["SIM_P_AVOID", "P_AVOID"], d.p_avoid, float))
    p.add_argument(
        "--outcome-seed", type=int, default=_env(["SIM_OUTCOME_SEED", "OUTCOME_SEED"], d.outcome_seed, int)
    )
    p.add_argument("--test-path", default=_env(["SIM_TEST_PATH"], d.test_path, str))
    p.add_argument("--manifest", default=_env(["SIM_MANIFEST"], d.manifest, str))
    return p


def parse_args(argv: Sequence[str] | None = None) -> SimConfig:
    """Parse CLI arguments (and their environment fallbacks) into a validated :class:`SimConfig`."""
    return SimConfig(**vars(build_parser().parse_args(argv)))


# --------------------------------------------------------------------------------------------------
# Population and planning (pure, seeded, no I/O except the single parquet read)
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Population:
    """The finite pool of real test patients the virtual users are drawn from."""

    patient_ids: np.ndarray
    y: np.ndarray
    records: list[dict[str, Any]]

    def __post_init__(self) -> None:
        if not (len(self.patient_ids) == len(self.y) == len(self.records)):
            raise ValueError("patient_ids, y and records must have the same length")
        if len(self.records) == 0:
            raise ValueError("the population is empty")

    def __len__(self) -> int:
        return len(self.records)


def load_population(test_path: str | Path) -> Population:
    """Read the test split and turn it into router-ready feature records.

    This is the only place the simulator touches parquet (pyarrow exists in the container, not on
    the development host), which keeps everything else importable and testable anywhere.
    """
    import pandas as pd

    from readmit_ab.features import ID_COL, TARGET, frame_for_model

    frame = pd.read_parquet(test_path)
    features = frame_for_model(frame)
    return Population(
        patient_ids=frame[ID_COL].astype(str).to_numpy(dtype=object),
        y=frame[TARGET].to_numpy(dtype=np.int64),
        records=features.to_dict(orient="records"),
    )


def draw_cohort(n_patients: int, n_users: int, seed: int) -> np.ndarray:
    """Draw ``n_users`` row indices uniformly WITH replacement from ``n_patients`` rows.

    With replacement is deliberate: the planned sample is far larger than the test split, exactly as a
    real experiment is far larger than any historical sample one could replay.
    """
    if n_patients < 1:
        raise ValueError("n_patients must be >= 1")
    return np.random.default_rng(seed).integers(0, n_patients, size=n_users)


def make_user_ids(patient_ids: Sequence[Any] | np.ndarray, rows: np.ndarray, unit: str) -> list[str]:
    """Build the randomisation-unit ids: one per draw (``clone``) or one per real patient (``patient``)."""
    if unit == "clone":
        return [f"{patient_ids[row]}:{k}" for k, row in enumerate(rows)]
    if unit == "patient":
        return [f"{patient_ids[row]}:0" for row in rows]
    raise ValueError("unit must be 'clone' or 'patient'")


def assign_days(n_users: int, days: int) -> np.ndarray:
    """Spread draw ``k`` evenly over ``days``: day sizes differ by at most one user."""
    return (np.arange(n_users, dtype=np.int64) * days) // n_users


@dataclass(frozen=True)
class DayPlan:
    """What is sent on one simulated day.

    ``new`` holds first-ever visits (unique ids); ``repeats`` holds returning users, which are sent after
    the first visits so that the router has already logged the exposure they must be sticky to.
    """

    day: int
    new: list[Visit]
    repeats: list[Visit]

    @property
    def n_visits(self) -> int:
        return len(self.new) + len(self.repeats)


def build_plan(
    patient_ids: Sequence[Any] | np.ndarray,
    n_users: int,
    days: int,
    unit: str,
    repeat_frac: float,
    seed: int,
) -> list[DayPlan]:
    """Turn the configuration into a deterministic day-by-day list of requests.

    Repeat visits come from two sources: (i) ``repeat_frac`` of each day's volume is re-drawn from users
    first seen on EARLIER days (a patient calling back), and (ii) in ``patient`` mode, a real patient
    drawn again is by definition a returning unit.  The repeat sampler uses its own random stream so
    that changing ``repeat_frac`` never changes who is in the cohort.
    """
    rows = draw_cohort(len(patient_ids), n_users, seed)
    user_ids = make_user_ids(patient_ids, rows, unit)
    day_of = assign_days(n_users, days)
    repeat_rng = np.random.default_rng([seed, 1])

    plans: list[DayPlan] = []
    seen: set[str] = set()
    earlier: list[Visit] = []
    cursor = 0
    for day in range(days):
        new: list[Visit] = []
        repeats: list[Visit] = []
        n_draws = 0
        while cursor < n_users and day_of[cursor] == day:
            visit = (user_ids[cursor], int(rows[cursor]))
            if visit[0] in seen:
                repeats.append(visit)
            else:
                seen.add(visit[0])
                new.append(visit)
            cursor += 1
            n_draws += 1
        n_back = min(round(repeat_frac * n_draws), len(earlier))
        if n_back > 0:
            picks = repeat_rng.choice(len(earlier), size=n_back, replace=False)
            repeats.extend(earlier[int(i)] for i in picks)
        plans.append(DayPlan(day=day, new=new, repeats=repeats))
        earlier.extend(new)
    return plans


def simulated_outcome(user_id: str, y_true: int, flagged: bool, outcome_seed: int, p_avoid: float) -> int:
    """30-day readmission actually observed for this user under the potential-outcomes model.

    A patient who would have been readmitted avoids it only if the call centre phoned them (``flagged``)
    AND they are a responder; the responder draw depends on the id alone, never on the arm.
    """
    return int(observed_outcome(int(y_true), bool(flagged), is_responder(user_id, outcome_seed, p_avoid)))


# --------------------------------------------------------------------------------------------------
# HTTP plumbing
# --------------------------------------------------------------------------------------------------
class RouterUnavailableError(RuntimeError):
    """The router did not become ready, or kept failing, within the retry budget."""


Sleep = Callable[[float], Awaitable[None]]


async def wait_until_ready(
    client: httpx.AsyncClient, *, timeout_s: float = 300.0, sleep: Sleep = asyncio.sleep
) -> None:
    """Poll ``GET /health`` with exponential backoff until the router answers 200.

    Compose starts the simulator as soon as the router container is up, which can be well before the
    variants have pulled their models from MLflow; failing fast here would make every demo flaky.
    """
    deadline = time.monotonic() + timeout_s
    delay = 0.5
    last = "no attempt"
    while True:
        try:
            response = await client.get("/health")
            if response.status_code == 200:
                return
            last = f"HTTP {response.status_code}"
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}: {exc}"
        if time.monotonic() >= deadline:
            raise RouterUnavailableError(f"router not ready after {timeout_s:.0f} s ({last})")
        logger.info("router not ready (%s); retrying in %.1f s", last, delay)
        await sleep(delay)
        delay = min(delay * 2.0, 10.0)


async def post_with_retry(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    *,
    retries: int = 8,
    base_delay: float = 0.5,
    max_delay: float = 15.0,
    retry_statuses: Sequence[int] = RETRY_STATUSES,
    sleep: Sleep = asyncio.sleep,
) -> httpx.Response:
    """POST JSON, retrying transport errors and gateway-type statuses with exponential backoff.

    Retrying a prediction is safe because the router is idempotent per user: the first exposure wins
    and a replay returns the same variant.  Other statuses are returned to the caller untouched.
    """
    delay = base_delay
    last = "no attempt"
    for attempt in range(retries + 1):
        try:
            response = await client.post(url, json=payload)
            if response.status_code not in retry_statuses:
                return response
            last = f"HTTP {response.status_code}"
        except httpx.TransportError as exc:
            last = f"{type(exc).__name__}: {exc}"
        if attempt < retries:
            logger.warning(
                "POST %s failed (%s); retry %d/%d in %.1f s", url, last, attempt + 1, retries, delay
            )
            await sleep(delay)
            delay = min(delay * 2.0, max_delay)
    raise RouterUnavailableError(f"POST {url} still failing after {retries} retries ({last})")


# --------------------------------------------------------------------------------------------------
# The run itself
# --------------------------------------------------------------------------------------------------
@dataclass
class SimStats:
    """Running totals of a simulation, reported per day and stored in the manifest."""

    visits_sent: int = 0
    unique_users: int = 0
    repeat_visits: int = 0
    repeat_confirmed: int = 0
    sticky_violations: int = 0
    serving_errors: int = 0
    outcomes_posted: int = 0
    outcomes_skipped: int = 0
    exposed: dict[str, int] = field(default_factory=dict)
    flagged: dict[str, int] = field(default_factory=dict)
    outcomes: dict[str, int] = field(default_factory=dict)
    readmissions: dict[str, int] = field(default_factory=dict)
    violation_examples: list[dict[str, Any]] = field(default_factory=list)

    def bump(self, counter: dict[str, int], variant: str | None, by: int = 1) -> None:
        """Increment a per-variant counter (``unserved`` collects users whose variant call failed)."""
        key = variant if variant is not None else "unserved"
        counter[key] = counter.get(key, 0) + by


class TrafficRunner:
    """Send the planned visits to the router and feed the delayed outcomes back.

    The runner keeps, for every user, the variant and flag returned on the FIRST visit: that is the
    exposure the router logged, hence the one the outcome and the stickiness check must refer to.
    """

    def __init__(
        self,
        cfg: SimConfig,
        population: Population,
        client: httpx.AsyncClient,
        *,
        sleep: Sleep = asyncio.sleep,
        emit: Callable[[str], None] = print,
    ) -> None:
        self.cfg = cfg
        self.population = population
        self.client = client
        self.sleep = sleep
        self.emit = emit
        self.stats = SimStats()
        self.first_seen: dict[str, tuple[str | None, bool]] = {}
        self.pending: dict[int, list[tuple[str, int, str | None]]] = {}
        self._semaphore = asyncio.Semaphore(cfg.concurrency)

    # -- predictions -------------------------------------------------------------------------------
    def _item(self, visit: Visit) -> dict[str, Any]:
        user_id, row = visit
        return {"user_id": user_id, "features": self.population.records[row]}

    def _record(self, visit: Visit, result: dict[str, Any] | None, day: int, expect_repeat: bool) -> None:
        """Fold one router answer into the run state.

        ``result`` is ``None`` or carries ``error`` when the assigned variant failed.  Such a user stays
        in the intention-to-treat population (the router logged ``served = 0``): nobody phoned them, so
        their outcome is the untreated one and it is still reported.
        """
        user_id, row = visit
        self.stats.visits_sent += 1
        failed = result is None or bool(result.get("error")) or "variant" not in result
        variant = None if failed else str(result["variant"])
        flagged = False if failed else bool(result.get("flagged", False))
        if failed:
            self.stats.serving_errors += 1

        if expect_repeat:
            self.stats.repeat_visits += 1
            first_variant, _ = self.first_seen[user_id]
            if failed or first_variant is None:
                return
            if bool(result.get("repeat")) and variant == first_variant:
                self.stats.repeat_confirmed += 1
                return
            self.stats.sticky_violations += 1
            if len(self.stats.violation_examples) < 20:
                self.stats.violation_examples.append(
                    {
                        "user_id": user_id,
                        "day": day,
                        "first_variant": first_variant,
                        "variant": variant,
                        "repeat": bool(result.get("repeat")),
                    }
                )
            return

        self.first_seen[user_id] = (variant, flagged)
        self.stats.unique_users += 1
        self.stats.bump(self.stats.exposed, variant)
        if flagged:
            self.stats.bump(self.stats.flagged, variant)
        readmitted = simulated_outcome(
            user_id, int(self.population.y[row]), flagged, self.cfg.outcome_seed, self.cfg.p_avoid
        )
        self.pending.setdefault(day, []).append((user_id, readmitted, variant))

    async def _send_batch(self, visits: list[Visit], day: int, expect_repeat: bool) -> None:
        payload = {"sim_day": day, "items": [self._item(v) for v in visits]}
        async with self._semaphore:
            response = await post_with_retry(self.client, "/predict/batch", payload, sleep=self.sleep)
        response.raise_for_status()
        results = response.json()["results"]
        if len(results) != len(visits):
            raise RuntimeError(f"router returned {len(results)} results for {len(visits)} items")
        for visit, result in zip(visits, results, strict=True):
            returned_id = result.get("user_id") if isinstance(result, dict) else None
            if returned_id is not None and returned_id != visit[0]:
                raise RuntimeError(f"router answered for {returned_id!r} at the position of {visit[0]!r}")
            self._record(visit, result, day, expect_repeat)

    async def _send_single(self, visit: Visit, day: int, expect_repeat: bool, start_at: float) -> None:
        wait = start_at - time.monotonic()
        if wait > 0:
            await self.sleep(wait)
        payload = {"sim_day": day, **self._item(visit)}
        async with self._semaphore:
            # A 503 on /predict means "the assigned variant failed" (logged with served = 0), which is
            # an experimental fact to record, not a readiness problem to retry away.
            response = await post_with_retry(
                self.client, "/predict", payload, retry_statuses=(502, 504), sleep=self.sleep
            )
        if response.status_code == 503:
            self._record(visit, None, day, expect_repeat)
            return
        response.raise_for_status()
        self._record(visit, response.json(), day, expect_repeat)

    async def _send_visits(self, visits: list[Visit], day: int, expect_repeat: bool) -> None:
        if not visits:
            return
        if self.cfg.mode == "batch":
            size = self.cfg.batch_size
            chunks = [visits[i : i + size] for i in range(0, len(visits), size)]
            await asyncio.gather(*(self._send_batch(chunk, day, expect_repeat) for chunk in chunks))
            return
        t0 = time.monotonic()
        spacing = 1.0 / self.cfg.rate if self.cfg.rate > 0 else 0.0
        await asyncio.gather(
            *(self._send_single(v, day, expect_repeat, t0 + i * spacing) for i, v in enumerate(visits))
        )

    # -- outcomes ----------------------------------------------------------------------------------
    async def _post_outcomes(self, exposure_day: int) -> None:
        """Report the outcomes of the users first exposed on ``exposure_day``.

        ``sim_day`` is the day the label ARRIVES (exposure day + delay): that is what a daily bandit
        update or an interim look would actually have had in hand.
        """
        rows = self.pending.pop(exposure_day, [])
        arrival_day = exposure_day + self.cfg.label_delay_days
        size = self.cfg.batch_size
        for start in range(0, len(rows), size):
            chunk = rows[start : start + size]
            payload = {
                "items": [
                    {"user_id": user_id, "readmitted": bool(readmitted), "sim_day": arrival_day}
                    for user_id, readmitted, _ in chunk
                ]
            }
            response = await post_with_retry(self.client, "/outcome/batch", payload, sleep=self.sleep)
            response.raise_for_status()
            body = response.json()
            skipped = int(body.get("skipped", 0)) if isinstance(body, dict) else 0
            self.stats.outcomes_skipped += skipped
            self.stats.outcomes_posted += len(chunk) - skipped
            for _, readmitted, variant in chunk:
                self.stats.bump(self.stats.outcomes, variant)
                if readmitted:
                    self.stats.bump(self.stats.readmissions, variant)

    # -- orchestration -----------------------------------------------------------------------------
    def _progress_line(self, plan: DayPlan, elapsed: float) -> str:
        s = self.stats
        rps = plan.n_visits / elapsed if elapsed > 0 else float("inf")
        per_variant = " ".join(
            f"{k}: n={s.exposed.get(k, 0)} flagged={s.flagged.get(k, 0)} "
            f"readmit={s.readmissions.get(k, 0)}/{s.outcomes.get(k, 0)}"
            for k in sorted(s.exposed)
        )
        return (
            f"day {plan.day + 1:>3}/{self.cfg.days} sent={plan.n_visits} (new={len(plan.new)} "
            f"repeat={len(plan.repeats)}) rps={rps:,.0f} errors={s.serving_errors} "
            f"sticky_violations={s.sticky_violations} | {per_variant}"
        )

    async def run(self, plans: Sequence[DayPlan]) -> SimStats:
        """Play every day in order, then flush the outcomes still inside the label-delay window."""
        for plan in plans:
            started = time.monotonic()
            await self._send_visits(plan.new, plan.day, expect_repeat=False)
            await self._send_visits(plan.repeats, plan.day, expect_repeat=True)
            due = plan.day - self.cfg.label_delay_days
            if due >= 0:
                await self._post_outcomes(due)
            elapsed = time.monotonic() - started
            self.emit(self._progress_line(plan, elapsed))
            if self.cfg.day_seconds > elapsed:
                await self.sleep(self.cfg.day_seconds - elapsed)
        for exposure_day in sorted(self.pending):
            await self._post_outcomes(exposure_day)
        return self.stats


def build_manifest(
    cfg: SimConfig, stats: SimStats, population: Population, started: datetime, ended: datetime
) -> dict[str, Any]:
    """Assemble the audit record of a run: inputs, timing, totals and stickiness violations."""
    return {
        "args": asdict(cfg),
        "started_at": started.isoformat(),
        "ended_at": ended.isoformat(),
        "duration_s": round((ended - started).total_seconds(), 3),
        "population": {
            "rows": len(population),
            "base_rate": round(float(np.mean(population.y)), 6),
        },
        "totals": {
            "visits_sent": stats.visits_sent,
            "unique_users": stats.unique_users,
            "repeat_visits": stats.repeat_visits,
            "repeat_confirmed": stats.repeat_confirmed,
            "serving_errors": stats.serving_errors,
            "outcomes_posted": stats.outcomes_posted,
            "outcomes_skipped": stats.outcomes_skipped,
            "exposed": dict(sorted(stats.exposed.items())),
            "flagged": dict(sorted(stats.flagged.items())),
            "outcomes": dict(sorted(stats.outcomes.items())),
            "readmissions": dict(sorted(stats.readmissions.items())),
        },
        "sticky_violations": stats.sticky_violations,
        "violation_examples": stats.violation_examples,
        "success": stats.sticky_violations == 0 and stats.outcomes_skipped == 0,
    }


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> None:
    """Write the manifest atomically so a reader never sees a half-written file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, target)


async def simulate(
    cfg: SimConfig,
    population: Population,
    client: httpx.AsyncClient,
    *,
    sleep: Sleep = asyncio.sleep,
    emit: Callable[[str], None] = print,
    ready_timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Run one full simulation against ``client`` and return its manifest (also written to disk)."""
    started = datetime.now(UTC)
    await wait_until_ready(client, timeout_s=ready_timeout_s, sleep=sleep)
    plans = build_plan(population.patient_ids, cfg.n_users, cfg.days, cfg.unit, cfg.repeat_frac, cfg.seed)
    runner = TrafficRunner(cfg, population, client, sleep=sleep, emit=emit)
    stats = await runner.run(plans)
    manifest = build_manifest(cfg, stats, population, started, datetime.now(UTC))
    write_manifest(cfg.manifest, manifest)
    return manifest


async def _amain(cfg: SimConfig) -> dict[str, Any]:
    population = load_population(cfg.test_path)
    limits = httpx.Limits(max_connections=cfg.concurrency * 2, max_keepalive_connections=cfg.concurrency)
    async with httpx.AsyncClient(base_url=cfg.router_url, timeout=120.0, limits=limits) as client:
        return await simulate(cfg, population, client)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.  Returns 0 on success, 2 when stickiness or the outcome feed was violated."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # httpx logs one INFO line per request; at thousands of requests per second that hides the progress.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = parse_args(argv)
    print(f"simulator: {json.dumps(asdict(cfg))}", flush=True)
    manifest = asyncio.run(_amain(cfg))
    totals = manifest["totals"]
    print(
        f"simulator: done in {manifest['duration_s']:.1f} s - {totals['unique_users']} users, "
        f"{totals['visits_sent']} requests, {totals['outcomes_posted']} outcomes, "
        f"{manifest['sticky_violations']} sticky violations; manifest at {cfg.manifest}",
        flush=True,
    )
    if manifest["sticky_violations"] > 0:
        print(
            f"simulator: FAILED - {manifest['sticky_violations']} returning users changed variant or "
            f"were not recognised as repeats, e.g. {manifest['violation_examples'][:3]}",
            file=sys.stderr,
            flush=True,
        )
        return 2
    if totals["outcomes_skipped"] > 0:
        print(
            f"simulator: FAILED - the router rejected {totals['outcomes_skipped']} outcomes of users it "
            "had been sent (exposure log and outcome feed disagree)",
            file=sys.stderr,
            flush=True,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
