"""SQLite exposure log: who was assigned to which variant, what they were shown, what happened.

The log is the experiment's system of record. Every statistic of the analysis is recomputed from
it, so three properties matter more than raw speed:

* **First exposure wins.** ``user_id`` is the primary key and rows are written with
  ``INSERT OR IGNORE``: a repeat visit can never rewrite a patient's arm, score or timestamp.
* **Intention to treat.** A patient whose variant call failed is still logged (``served = 0``).
  Dropping those rows would condition the comparison on a post-randomisation event.
* **Counterfactual logging.** ``score_shadow`` / ``flagged_shadow`` hold the *other* model's
  answer, which makes the "discordant" indicator known for everybody (triggered analysis, CUPED).

SQLite in WAL mode lets the analyzer read while the router writes; ``synchronous=NORMAL`` avoids
an fsync per commit (a crash of the host could lose the last transactions, never corrupt the file).
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from readmit_ab.config import VARIANTS

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["EXPOSURE_COLUMNS", "OUTCOME_COLUMNS", "ExposureLog", "OutcomeIngest", "read_frame"]

EXPOSURE_COLUMNS: tuple[str, ...] = (
    "user_id",
    "patient_nbr",
    "variant",
    "bucket",
    "propensity",
    "sim_day",
    "score",
    "flagged",
    "score_shadow",
    "flagged_shadow",
    "model_version",
    "latency_ms",
    "served",
    "ts",
)
OUTCOME_COLUMNS: tuple[str, ...] = ("user_id", "readmitted", "sim_day", "ts")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS exposures (
    user_id        TEXT PRIMARY KEY,
    patient_nbr    TEXT,
    variant        TEXT,
    bucket         INTEGER,
    propensity     REAL,
    sim_day        INTEGER,
    score          REAL,
    flagged        INTEGER,
    score_shadow   REAL,
    flagged_shadow INTEGER,
    model_version  TEXT,
    latency_ms     REAL,
    served         INTEGER,
    ts             REAL
);
CREATE TABLE IF NOT EXISTS outcomes (
    user_id    TEXT PRIMARY KEY,
    readmitted INTEGER,
    sim_day    INTEGER,
    ts         REAL
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

_INSERT_EXPOSURE = (
    f"INSERT OR IGNORE INTO exposures ({', '.join(EXPOSURE_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in EXPOSURE_COLUMNS)})"
)
_INSERT_OUTCOME = "INSERT OR IGNORE INTO outcomes (user_id, readmitted, sim_day, ts) VALUES (?, ?, ?, ?)"

# Columns stored as 0/1 integers; accepted as bool, int or None from the callers.
_BOOLEAN_COLUMNS = frozenset({"flagged", "flagged_shadow", "served"})

# SQLite limits the number of bound parameters per statement (999 before 3.32). Staying under the
# historical limit keeps the log portable across the SQLite versions bundled with Python.
_IN_CHUNK = 900

_READ_FRAME_SQL = """
SELECT e.user_id, e.patient_nbr, e.variant, e.bucket, e.propensity, e.sim_day, e.score, e.flagged,
       e.score_shadow, e.flagged_shadow, e.model_version, e.latency_ms, e.served, e.ts,
       o.readmitted AS readmitted, o.sim_day AS outcome_day, o.ts AS outcome_ts
FROM exposures AS e
LEFT JOIN outcomes AS o ON o.user_id = e.user_id
ORDER BY e.rowid
"""


@dataclass(slots=True)
class OutcomeIngest:
    """Result of one outcome batch, split the way the router needs it for metrics and responses."""

    stored: int = 0
    unknown: int = 0
    duplicates: int = 0
    # {variant: {0: n_not_readmitted, 1: n_readmitted}} for the rows that were actually stored.
    by_variant: dict[str, dict[int, int]] = field(default_factory=dict)
    # Variant of every user of the batch that exists in the exposure log.
    variants: dict[str, str] = field(default_factory=dict)


def _chunks(items: Sequence[str], size: int = _IN_CHUNK) -> Iterable[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _as_int_or_none(value: Any) -> int | None:
    return None if value is None else int(value)


class ExposureLog:
    """Thread-safe wrapper around one SQLite connection.

    One connection guarded by a lock is deliberately simple: SQLite serialises writers anyway, and
    every public method issues a single batched statement followed by one commit, so the lock is
    held for a few milliseconds even for a 1024-row batch.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # check_same_thread=False: the router calls the log from worker threads (asyncio.to_thread);
        # the lock above provides the mutual exclusion that the sqlite3 module would otherwise enforce.
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30.0)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # ------------------------------------------------------------------ writes

    def add_exposures(self, rows: Sequence[Mapping[str, Any]]) -> int:
        """Insert exposures; a user that is already logged is left untouched. Returns rows inserted."""
        if not rows:
            return 0
        now = time.time()
        params = []
        for row in rows:
            values = []
            for column in EXPOSURE_COLUMNS:
                value = row.get(column)
                if column in _BOOLEAN_COLUMNS:
                    value = _as_int_or_none(value)
                elif column == "ts" and value is None:
                    value = now
                values.append(value)
            params.append(tuple(values))
        with self._lock:
            before = self._conn.total_changes
            self._conn.executemany(_INSERT_EXPOSURE, params)
            self._conn.commit()
            return self._conn.total_changes - before

    def add_outcomes(self, rows: Sequence[Mapping[str, Any]]) -> int:
        """Insert outcomes without any check against the exposures (first outcome wins).

        The router uses :meth:`record_outcomes`, which also rejects users that were never exposed;
        this lower-level method exists for back-fills and tests.
        """
        if not rows:
            return 0
        now = time.time()
        params = [
            (
                row["user_id"],
                int(row["readmitted"]),
                _as_int_or_none(row.get("sim_day")),
                row.get("ts") or now,
            )
            for row in rows
        ]
        with self._lock:
            before = self._conn.total_changes
            self._conn.executemany(_INSERT_OUTCOME, params)
            self._conn.commit()
            return self._conn.total_changes - before

    def record_outcomes(self, rows: Sequence[Mapping[str, Any]]) -> OutcomeIngest:
        """Validate and store a batch of outcomes atomically.

        An outcome is only meaningful for a randomised patient, so users absent from the exposure
        log are counted in ``unknown`` and not stored. A second outcome for the same user is counted
        in ``duplicates`` and ignored: outcome feeds are typically "at least once" and replays must
        not change the data.
        """
        result = OutcomeIngest()
        if not rows:
            return result
        now = time.time()
        user_ids = list(dict.fromkeys(str(row["user_id"]) for row in rows))
        with self._lock:
            assignments = self._assignments_locked(user_ids)
            already = self._existing_outcomes_locked(user_ids)
            params = []
            for row in rows:
                user_id = str(row["user_id"])
                assigned = assignments.get(user_id)
                if assigned is None:
                    result.unknown += 1
                    continue
                variant = assigned[0]
                result.variants[user_id] = variant
                if user_id in already:
                    result.duplicates += 1
                    continue
                already.add(user_id)
                readmitted = int(bool(row["readmitted"]))
                params.append(
                    (user_id, readmitted, _as_int_or_none(row.get("sim_day")), row.get("ts") or now)
                )
                per_variant = result.by_variant.setdefault(variant, {0: 0, 1: 0})
                per_variant[readmitted] += 1
            if params:
                self._conn.executemany(_INSERT_OUTCOME, params)
                self._conn.commit()
            result.stored = len(params)
        return result

    def set_meta(self, key: str, value: str) -> None:
        """Upsert a key/value pair (allocation share, current day, ...)."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )
            self._conn.commit()

    # ------------------------------------------------------------------- reads

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return default if row is None else row[0]

    def get_assignment(self, user_id: str) -> tuple[str, float] | None:
        """Return ``(variant, propensity)`` of the user's first exposure, or ``None``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT variant, propensity FROM exposures WHERE user_id = ?", (user_id,)
            ).fetchone()
        return None if row is None else (row[0], row[1])

    def get_assignments(self, user_ids: Sequence[str]) -> dict[str, tuple[str, float]]:
        """Bulk version of :meth:`get_assignment`; users that are not logged are absent from the dict."""
        if not user_ids:
            return {}
        with self._lock:
            return self._assignments_locked(list(user_ids))

    def counts(self) -> dict[str, dict[str, int]]:
        """Per-variant totals: exposures, served, flagged, outcomes and readmissions.

        Both variants are always present so that callers never have to special-case an empty arm.
        """
        totals = {
            name: dict.fromkeys(VARIANTS, 0)
            for name in ("exposures", "served", "flagged", "outcomes", "readmissions")
        }
        with self._lock:
            exposure_rows = self._conn.execute(
                "SELECT variant, COUNT(*), COALESCE(SUM(served), 0), COALESCE(SUM(flagged), 0) "
                "FROM exposures GROUP BY variant"
            ).fetchall()
            outcome_rows = self._conn.execute(
                "SELECT e.variant, COUNT(*), COALESCE(SUM(o.readmitted), 0) "
                "FROM outcomes AS o JOIN exposures AS e ON e.user_id = o.user_id GROUP BY e.variant"
            ).fetchall()
        for variant, n, served, flagged in exposure_rows:
            totals["exposures"][variant] = int(n)
            totals["served"][variant] = int(served)
            totals["flagged"][variant] = int(flagged)
        for variant, n, readmitted in outcome_rows:
            totals["outcomes"][variant] = int(n)
            totals["readmissions"][variant] = int(readmitted)
        return totals

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------------------------------------------------------------- internals

    def _assignments_locked(self, user_ids: Sequence[str]) -> dict[str, tuple[str, float]]:
        found: dict[str, tuple[str, float]] = {}
        for chunk in _chunks(user_ids):
            placeholders = ",".join("?" for _ in chunk)
            cursor = self._conn.execute(
                f"SELECT user_id, variant, propensity FROM exposures WHERE user_id IN ({placeholders})",
                tuple(chunk),
            )
            for user_id, variant, propensity in cursor:
                found[user_id] = (variant, propensity)
        return found

    def _existing_outcomes_locked(self, user_ids: Sequence[str]) -> set[str]:
        found: set[str] = set()
        for chunk in _chunks(user_ids):
            placeholders = ",".join("?" for _ in chunk)
            cursor = self._conn.execute(
                f"SELECT user_id FROM outcomes WHERE user_id IN ({placeholders})", tuple(chunk)
            )
            found.update(row[0] for row in cursor)
        return found


def read_frame(path: str | Path) -> pd.DataFrame:
    """Load ``exposures LEFT JOIN outcomes`` for the offline analysis (one row per exposed user).

    Columns: the exposure columns, then ``readmitted`` (NaN while the outcome has not arrived),
    ``outcome_day`` and ``outcome_ts``. The database is opened read-only so that an analysis can
    never modify the system of record, and can run while the router is still writing (WAL).
    """
    import pandas as pd

    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    try:
        return pd.read_sql_query(_READ_FRAME_SQL, conn)
    finally:
        conn.close()
