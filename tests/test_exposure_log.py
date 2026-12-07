"""Exposure log: schema, first-write-wins semantics, bulk reads, thread safety and the analysis frame."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from readmit_ab.serving.exposure_log import EXPOSURE_COLUMNS, ExposureLog, read_frame


def exposure(user_id: str, variant: str = "a", **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "user_id": user_id,
        "patient_nbr": user_id.split(":")[0],
        "variant": variant,
        "bucket": 1234,
        "propensity": 0.5,
        "sim_day": 0,
        "score": 0.11,
        "flagged": False,
        "score_shadow": 0.21,
        "flagged_shadow": True,
        "model_version": "1",
        "latency_ms": 3.5,
        "served": 1,
    }
    row.update(overrides)
    return row


@pytest.fixture
def log(tmp_path: Path) -> Iterator[ExposureLog]:
    instance = ExposureLog(tmp_path / "state" / "exposure.db")
    yield instance
    instance.close()


def test_creates_the_parent_directory_and_the_documented_schema(log: ExposureLog) -> None:
    conn = sqlite3.connect(log.path)
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"exposures", "outcomes", "meta"} <= tables
        columns = [row[1] for row in conn.execute("PRAGMA table_info(exposures)")]
        assert columns == list(EXPOSURE_COLUMNS)
        outcome_columns = [row[1] for row in conn.execute("PRAGMA table_info(outcomes)")]
        assert outcome_columns == ["user_id", "readmitted", "sim_day", "ts"]
        assert [row[1] for row in conn.execute("PRAGMA table_info(meta)")] == ["key", "value"]
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        conn.close()


def test_first_exposure_wins(log: ExposureLog) -> None:
    assert log.add_exposures([exposure("1:0", "a", score=0.1)]) == 1
    assert log.add_exposures([exposure("1:0", "b", score=0.9, propensity=0.9)]) == 0
    assert log.get_assignment("1:0") == ("a", 0.5)
    frame = read_frame(log.path)
    assert len(frame) == 1
    assert frame.loc[0, "score"] == pytest.approx(0.1)


def test_add_exposures_reports_only_the_rows_actually_inserted(log: ExposureLog) -> None:
    log.add_exposures([exposure("1:0")])
    inserted = log.add_exposures([exposure("1:0"), exposure("2:0", "b"), exposure("3:0", "b")])
    assert inserted == 2
    assert log.add_exposures([]) == 0


def test_booleans_missing_values_and_timestamps_are_stored_as_documented(log: ExposureLog) -> None:
    log.add_exposures(
        [
            exposure("1:0", flagged=True, flagged_shadow=False),
            {"user_id": "2:0", "patient_nbr": "2", "variant": "b", "served": 0},
        ]
    )
    frame = read_frame(log.path).set_index("user_id")
    assert frame.loc["1:0", "flagged"] == 1
    assert frame.loc["1:0", "flagged_shadow"] == 0
    assert frame.loc["2:0", "served"] == 0
    assert frame.loc[["2:0"], ["score", "flagged", "score_shadow", "flagged_shadow"]].isna().all(axis=None)
    assert (frame["ts"] > 1.6e9).all()


def test_bulk_assignment_lookup_handles_more_ids_than_one_sql_statement(log: ExposureLog) -> None:
    rows = [
        exposure(f"{i}:0", "b" if i % 2 else "a", propensity=0.25 if i % 2 else 0.75) for i in range(2500)
    ]
    assert log.add_exposures(rows) == 2500
    wanted = [f"{i}:0" for i in range(0, 2500, 2)] + ["missing:0", "missing:1"]
    found = log.get_assignments(wanted)
    assert len(found) == 1250
    assert "missing:0" not in found
    assert found["0:0"] == ("a", 0.75)
    assert log.get_assignments([]) == {}
    assert log.get_assignment("missing:0") is None


def test_counts_always_report_both_variants(log: ExposureLog) -> None:
    empty = log.counts()
    assert empty["exposures"] == {"a": 0, "b": 0}
    assert empty["outcomes"] == {"a": 0, "b": 0}

    log.add_exposures(
        [
            exposure("1:0", "a", flagged=True),
            exposure("2:0", "a", flagged=False),
            exposure("3:0", "b", flagged=None, score=None, served=0),
        ]
    )
    log.add_outcomes(
        [
            {"user_id": "1:0", "readmitted": True, "sim_day": 2},
            {"user_id": "3:0", "readmitted": 0, "sim_day": 2},
        ]
    )
    counts = log.counts()
    assert counts["exposures"] == {"a": 2, "b": 1}
    assert counts["served"] == {"a": 2, "b": 0}
    assert counts["flagged"] == {"a": 1, "b": 0}
    assert counts["outcomes"] == {"a": 1, "b": 1}
    assert counts["readmissions"] == {"a": 1, "b": 0}


def test_add_outcomes_keeps_the_first_outcome(log: ExposureLog) -> None:
    log.add_exposures([exposure("1:0")])
    assert log.add_outcomes([{"user_id": "1:0", "readmitted": 1, "sim_day": 3}]) == 1
    assert log.add_outcomes([{"user_id": "1:0", "readmitted": 0, "sim_day": 9}]) == 0
    frame = read_frame(log.path)
    assert frame.loc[0, "readmitted"] == 1
    assert frame.loc[0, "outcome_day"] == 3


def test_record_outcomes_separates_stored_unknown_and_duplicate_rows(log: ExposureLog) -> None:
    log.add_exposures([exposure("1:0", "a"), exposure("2:0", "b"), exposure("3:0", "b")])
    first = log.record_outcomes(
        [
            {"user_id": "1:0", "readmitted": True, "sim_day": 2},
            {"user_id": "2:0", "readmitted": False, "sim_day": 2},
            {"user_id": "2:0", "readmitted": True, "sim_day": 2},
            {"user_id": "ghost:0", "readmitted": True, "sim_day": 2},
        ]
    )
    assert (first.stored, first.unknown, first.duplicates) == (2, 1, 1)
    assert first.by_variant == {"a": {0: 0, 1: 1}, "b": {0: 1, 1: 0}}
    assert first.variants == {"1:0": "a", "2:0": "b"}

    replay = log.record_outcomes([{"user_id": "1:0", "readmitted": False, "sim_day": 5}])
    assert (replay.stored, replay.unknown, replay.duplicates) == (0, 0, 1)
    assert log.counts()["readmissions"] == {"a": 1, "b": 0}
    assert log.record_outcomes([]).stored == 0


def test_meta_is_an_upsert(log: ExposureLog) -> None:
    assert log.get_meta("pi_b") is None
    assert log.get_meta("pi_b", "0.5") == "0.5"
    log.set_meta("pi_b", "0.5")
    log.set_meta("pi_b", "0.8")
    assert log.get_meta("pi_b") == "0.8"


def test_data_survives_a_reopen(tmp_path: Path) -> None:
    path = tmp_path / "exposure.db"
    first = ExposureLog(path)
    first.add_exposures([exposure("1:0", "b", propensity=0.3)])
    first.set_meta("k", "v")
    first.close()
    second = ExposureLog(path)
    try:
        assert second.get_assignment("1:0") == ("b", 0.3)
        assert second.get_meta("k") == "v"
        assert second.add_exposures([exposure("1:0", "a")]) == 0
    finally:
        second.close()


def test_concurrent_writers_never_lose_or_duplicate_a_user(log: ExposureLog) -> None:
    """Eight threads insert overlapping users: every user ends up logged exactly once."""
    n_threads, per_thread, overlap = 8, 400, 100
    inserted: list[int] = []
    errors: list[Exception] = []

    def worker(index: int) -> None:
        try:
            own = [exposure(f"t{index}-{i}:0", "a" if i % 2 else "b") for i in range(per_thread)]
            shared = [exposure(f"shared-{i}:0", "a" if index % 2 else "b") for i in range(overlap)]
            for start in range(0, per_thread, 50):
                inserted.append(log.add_exposures(own[start : start + 50] + shared))
                log.get_assignments([str(row["user_id"]) for row in own[:20]])
                log.counts()
        except Exception as exc:  # surfaced in the main thread below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    expected = n_threads * per_thread + overlap
    assert sum(inserted) == expected
    counts = log.counts()["exposures"]
    assert counts["a"] + counts["b"] == expected
    frame = read_frame(log.path)
    assert frame["user_id"].is_unique
    # First exposure wins: each shared user has one arm, whichever thread got there first.
    assert frame[frame["user_id"].str.startswith("shared-")].shape[0] == overlap


def test_read_frame_is_exposures_left_join_outcomes(log: ExposureLog) -> None:
    log.add_exposures([exposure("1:0", "a"), exposure("2:0", "b"), exposure("3:0", "b")])
    log.add_outcomes([{"user_id": "2:0", "readmitted": 1, "sim_day": 4}])
    frame = read_frame(log.path)
    assert list(frame.columns) == [*EXPOSURE_COLUMNS, "readmitted", "outcome_day", "outcome_ts"]
    assert list(frame["user_id"]) == ["1:0", "2:0", "3:0"]
    assert frame["readmitted"].isna().tolist() == [True, False, True]
    assert frame.set_index("user_id").loc["2:0", "readmitted"] == 1
    assert list(frame["patient_nbr"]) == ["1", "2", "3"]


def test_read_frame_opens_the_database_read_only(log: ExposureLog) -> None:
    log.add_exposures([exposure("1:0")])
    uri = f"{Path(log.path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM exposures")
    finally:
        conn.close()
    assert len(read_frame(log.path)) == 1


def test_in_memory_database_is_supported() -> None:
    memory = ExposureLog(":memory:")
    try:
        assert memory.add_exposures([exposure("1:0")]) == 1
        assert memory.get_assignment("1:0") == ("a", 0.5)
    finally:
        memory.close()
