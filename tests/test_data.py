"""Tests of the cleaning protocol and of the patient-level split."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from readmit_ab import data
from readmit_ab.config import DEAD_OR_HOSPICE
from readmit_ab.data import ICD9_GROUPS, clean, icd9_group, split_by_patient, split_summary


@pytest.mark.parametrize(
    ("code", "group"),
    [
        ("428", "circulatory"), ("390", "circulatory"), ("459", "circulatory"), ("785", "circulatory"),
        ("486", "respiratory"), ("786", "respiratory"),
        ("560", "digestive"), ("787", "digestive"),
        ("250", "diabetes"), ("250.01", "diabetes"), ("250.83", "diabetes"),
        ("996", "injury"), ("800", "injury"),
        ("715", "musculoskeletal"),
        ("590", "genitourinary"), ("788", "genitourinary"),
        ("157", "neoplasms"), ("239", "neoplasms"),
        ("V57", "other"), ("E909", "other"), ("38", "other"), ("789", "other"), ("251", "other"), ("abc", "other"),
        (None, "missing"), (float("nan"), "missing"), ("?", "missing"), ("", "missing"), (pd.NA, "missing"),
    ],
)  # fmt: skip
def test_icd9_group(code: object, group: str) -> None:
    assert icd9_group(code) == group
    assert group in ICD9_GROUPS


def test_icd9_group_accepts_numeric_input() -> None:
    assert icd9_group(428) == "circulatory"
    assert icd9_group(250.6) == "diabetes"


def test_clean_keeps_first_eligible_encounter_per_patient(raw_small: pd.DataFrame) -> None:
    cleaned = clean(raw_small)
    eligible = raw_small[
        ~raw_small["discharge_disposition_id"].isin(DEAD_OR_HOSPICE)
        & (raw_small["gender"] != "Unknown/Invalid")
    ]
    expected = eligible.groupby("patient_nbr")["encounter_id"].min()

    assert cleaned["patient_nbr"].is_unique
    assert len(cleaned) == len(expected)
    got = cleaned.set_index(cleaned["patient_nbr"].astype(int))["encounter_id"]
    assert got.sort_index().tolist() == expected.sort_index().tolist()


def test_clean_applies_exclusions(raw_small: pd.DataFrame, clean_small: pd.DataFrame) -> None:
    assert (raw_small["discharge_disposition_id"].isin(DEAD_OR_HOSPICE)).any(), "fixture must contain deaths"
    assert not clean_small["discharge_disposition_id"].isin([str(code) for code in DEAD_OR_HOSPICE]).any()
    assert set(clean_small["gender"]) <= {"Female", "Male"}


def test_clean_target_and_columns(raw_small: pd.DataFrame, clean_small: pd.DataFrame) -> None:
    first = raw_small.set_index("encounter_id").loc[clean_small["encounter_id"], "readmitted"]
    assert clean_small["y"].tolist() == (first == "<30").astype(int).tolist()
    assert set(clean_small["y"].unique()) <= {0, 1}

    for dropped in ("weight", "examide", "citoglipton", "readmitted"):
        assert dropped not in clean_small.columns
    assert "encounter_id" in clean_small.columns
    assert not any("-" in column for column in clean_small.columns)
    assert {"glyburide_metformin", "metformin_pioglitazone"} <= set(clean_small.columns)


def test_clean_categoricals_are_str_without_missing(clean_small: pd.DataFrame) -> None:
    assert not clean_small.isna().any().any()
    for column in ("race", "payer_code", "medical_specialty", "diag_3", "admission_type_id", "patient_nbr"):
        assert all(isinstance(value, str) for value in clean_small[column]), column
    assert "missing" in set(clean_small["race"])
    assert set(clean_small["admission_type_id"]) <= {"1", "2", "3"}
    assert set(clean_small["diag_1"]) <= set(ICD9_GROUPS)
    assert "None" in set(clean_small["max_glu_serum"]), '"None" (test not ordered) is a category, not NaN'
    for column in ("time_in_hospital", "number_inpatient", "y", "encounter_id"):
        assert pd.api.types.is_integer_dtype(clean_small[column]), column


def test_clean_does_not_mutate_input(raw_small: pd.DataFrame) -> None:
    before = raw_small.copy(deep=True)
    clean(raw_small)
    pd.testing.assert_frame_equal(raw_small, before)


def test_clean_handles_float_ids_and_string_dtype(raw_small: pd.DataFrame) -> None:
    """Ids promoted to float by a missing value must not become "1.0"; pandas string dtype is accepted."""
    raw = raw_small.copy()
    raw["admission_source_id"] = raw["admission_source_id"].astype(float)
    raw.loc[5, "admission_source_id"] = np.nan
    raw["gender"] = raw["gender"].astype("string")
    cleaned = clean(raw)
    assert set(cleaned["admission_source_id"]) <= {"1", "7", "missing"}
    assert all(isinstance(value, str) for value in cleaned["gender"])


def test_split_is_disjoint_exhaustive_and_proportioned(clean_small: pd.DataFrame) -> None:
    splits = split_by_patient(clean_small, seed=42)
    assert list(splits) == ["train", "val", "test"]
    ids = {name: set(frame["patient_nbr"]) for name, frame in splits.items()}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    assert ids["train"] | ids["val"] | ids["test"] == set(clean_small["patient_nbr"])

    n = len(clean_small)
    assert len(splits["train"]) == int(0.70 * n)
    assert len(splits["val"]) == int(0.15 * n)
    assert len(splits["test"]) == n - int(0.70 * n) - int(0.15 * n)


def test_split_is_deterministic_and_order_invariant(clean_small: pd.DataFrame) -> None:
    first = split_by_patient(clean_small, seed=42)
    shuffled = clean_small.sample(frac=1.0, random_state=1)
    second = split_by_patient(shuffled, seed=42)
    other_seed = split_by_patient(clean_small, seed=43)
    for name in first:
        assert set(first[name]["patient_nbr"]) == set(second[name]["patient_nbr"])
    assert set(first["test"]["patient_nbr"]) != set(other_seed["test"]["patient_nbr"])


def test_split_summary(clean_small: pd.DataFrame) -> None:
    splits = split_by_patient(clean_small, seed=42)
    summary = split_summary(splits)
    for name, frame in splits.items():
        assert summary[name]["rows"] == summary[name]["patients"] == len(frame)
        assert summary[name]["base_rate"] == pytest.approx(frame["y"].mean())


def _write_zip(data_dir: Path, raw: pd.DataFrame) -> Path:
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True)
    path = raw_dir / data.RAW_ZIP_NAME
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(data.RAW_CSV_NAME, raw.to_csv(index=False, na_rep="?"))
    return path


def test_load_raw_reads_zip_and_question_marks(tmp_path: Path, raw_small: pd.DataFrame, monkeypatch) -> None:
    path = _write_zip(tmp_path, raw_small)
    monkeypatch.setattr(data, "RAW_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())

    assert data.ensure_raw(tmp_path) == path
    loaded = data.load_raw(tmp_path)
    assert loaded.shape == raw_small.shape
    assert list(loaded.columns) == list(raw_small.columns)
    assert loaded["weight"].isna().all()
    assert loaded["race"].isna().sum() == raw_small["race"].isna().sum()
    assert (loaded["max_glu_serum"] == "None").sum() == (raw_small["max_glu_serum"] == "None").sum()
    assert "250.01" in set(loaded["diag_1"]), "diagnosis codes must stay text"
    pd.testing.assert_frame_equal(clean(loaded), clean(raw_small), check_dtype=False)


def test_ensure_raw_warns_on_checksum_mismatch(tmp_path: Path, raw_small: pd.DataFrame, caplog) -> None:
    _write_zip(tmp_path, raw_small)
    with caplog.at_level("WARNING", logger="readmit_ab.data"):
        data.ensure_raw(tmp_path)
    assert "sha256 mismatch" in caplog.text


def test_processed_ready_is_false_on_empty_dir(tmp_path: Path) -> None:
    assert data.processed_ready(tmp_path) is False
    assert data.processed_dir(tmp_path) == tmp_path / "processed"
