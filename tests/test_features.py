"""Tests of the feature contract, the request schema and the two pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from readmit_ab.config import ALIAS_BY_VARIANT, VARIANTS, Settings, get_settings
from readmit_ab.features import (
    ALL_FEATURES,
    BASIC_FEATURES,
    CATEGORICAL_FEATURES,
    DRUG_FEATURES,
    NUMERIC_FEATURES,
    PatientRecord,
    build_model_a,
    build_model_b,
    frame_for_model,
    records_to_frame,
)


def test_feature_lists_are_consistent() -> None:
    assert len(ALL_FEATURES) == len(set(ALL_FEATURES)) == 42
    assert ALL_FEATURES == CATEGORICAL_FEATURES + NUMERIC_FEATURES
    assert set(BASIC_FEATURES) <= set(ALL_FEATURES)
    assert set(DRUG_FEATURES) <= set(CATEGORICAL_FEATURES)
    assert not {"race", "payer_code", "patient_nbr", "y", "encounter_id"} & set(ALL_FEATURES)


def test_cleaned_frame_provides_every_feature(clean_small: pd.DataFrame) -> None:
    assert set(ALL_FEATURES) <= set(clean_small.columns)


def test_frame_for_model_dtypes_and_order(clean_small: pd.DataFrame) -> None:
    frame = frame_for_model(clean_small)
    assert list(frame.columns) == ALL_FEATURES
    assert len(frame) == len(clean_small)
    for name in CATEGORICAL_FEATURES:
        assert frame[name].dtype == object, name
        assert all(isinstance(value, str) for value in frame[name]), name
    for name in NUMERIC_FEATURES:
        assert frame[name].dtype == np.float64, name


def test_frame_for_model_normalises_other_dtypes(clean_small: pd.DataFrame) -> None:
    """Integer ids, pandas string dtype and missing values all map to the same canonical frame."""
    variant = clean_small.copy()
    variant["admission_type_id"] = variant["admission_type_id"].astype(int)
    variant["gender"] = variant["gender"].astype("string")
    variant["age"] = variant["age"].astype("category")
    pd.testing.assert_frame_equal(frame_for_model(variant), frame_for_model(clean_small))

    with_missing = clean_small.copy()
    with_missing["medical_specialty"] = with_missing["medical_specialty"].astype(object)
    with_missing.loc[with_missing.index[0], "medical_specialty"] = None
    assert frame_for_model(with_missing)["medical_specialty"].iloc[0] == "missing"


def test_frame_for_model_reports_missing_columns(clean_small: pd.DataFrame) -> None:
    with pytest.raises(KeyError, match="insulin"):
        frame_for_model(clean_small.drop(columns=["insulin"]))


def test_patient_record_schema(clean_small: pd.DataFrame) -> None:
    assert list(PatientRecord.model_fields) == ALL_FEATURES
    payload = frame_for_model(clean_small).iloc[0].to_dict()
    record = PatientRecord(**payload)
    assert isinstance(record.age, str)
    assert isinstance(record.time_in_hospital, float)

    with pytest.raises(ValidationError):
        PatientRecord(**payload, race="Caucasian")  # extra fields are forbidden
    incomplete = dict(payload)
    del incomplete["insulin"]
    with pytest.raises(ValidationError):
        PatientRecord(**incomplete)
    with pytest.raises(ValidationError):
        PatientRecord(**{**payload, "num_medications": "many"})


def test_records_to_frame_roundtrip(clean_small: pd.DataFrame) -> None:
    expected = frame_for_model(clean_small).head(7).reset_index(drop=True)
    payloads = expected.to_dict(orient="records")
    from_dicts = records_to_frame(payloads)
    from_models = records_to_frame([PatientRecord(**payload) for payload in payloads])
    pd.testing.assert_frame_equal(from_dicts, expected)
    pd.testing.assert_frame_equal(from_models, expected)


def test_records_to_frame_empty_and_invalid() -> None:
    empty = records_to_frame([])
    assert list(empty.columns) == ALL_FEATURES
    assert len(empty) == 0
    with pytest.raises(ValidationError):
        records_to_frame([{"age": "[50-60)"}])


@pytest.mark.parametrize("builder", [build_model_a, build_model_b])
def test_pipelines_fit_and_score_the_full_frame(builder, clean_small: pd.DataFrame) -> None:
    features = frame_for_model(clean_small)
    target = clean_small["y"].to_numpy()
    model = builder(42).fit(features, target)
    proba = model.predict_proba(features)
    assert proba.shape == (len(features), 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.allclose(proba.sum(axis=1), 1.0)

    again = builder(42).fit(features, target).predict_proba(features)
    assert np.allclose(proba, again), "same seed must give the same model"

    # A JSON round trip (what the API receives) must give exactly the same scores.
    served = records_to_frame(features.head(20).to_dict(orient="records"))
    assert np.allclose(model.predict_proba(served), proba[:20])


@pytest.mark.parametrize("builder", [build_model_a, build_model_b])
def test_pipelines_tolerate_unseen_categories(builder, clean_small: pd.DataFrame) -> None:
    features = frame_for_model(clean_small)
    model = builder(42).fit(features, clean_small["y"].to_numpy())
    unseen = features.head(5).copy()
    unseen["age"] = "[90-100)"
    unseen["medical_specialty"] = "Never-Seen-Specialty"
    unseen["diag_1"] = "neoplasms-unknown"
    proba = model.predict_proba(unseen)[:, 1]
    assert np.all(np.isfinite(proba))


def test_model_a_uses_only_basic_features(clean_small: pd.DataFrame) -> None:
    features = frame_for_model(clean_small)
    model = build_model_a(42).fit(features, clean_small["y"].to_numpy())
    baseline = model.predict_proba(features)[:, 1]
    perturbed = features.copy()
    for name in set(ALL_FEATURES) - set(BASIC_FEATURES):
        perturbed[name] = perturbed[name].iloc[::-1].to_numpy()
    assert np.allclose(model.predict_proba(perturbed)[:, 1], baseline)


def test_model_b_learns_the_signal(clean_small: pd.DataFrame) -> None:
    from sklearn.metrics import roc_auc_score

    features = frame_for_model(clean_small)
    target = clean_small["y"].to_numpy()
    model = build_model_b(42).fit(features, target)
    classifier = model.named_steps["classifier"]
    assert classifier.is_categorical_.sum() == len(CATEGORICAL_FEATURES)
    assert roc_auc_score(target, model.predict_proba(features)[:, 1]) > 0.6


def test_settings_defaults_and_env_override(monkeypatch) -> None:
    for name in (
        "SEED",
        "MODEL_ALIAS",
        "VARIANT_NAME",
        "TREATMENT_SHARE",
        "SHADOW_SCORING",
        "PLANNED_N_PER_ARM",
        "EXPERIMENT_ID",
        "EXPERIMENT_SALT",
        "OUTCOME_SEED",
    ):
        monkeypatch.delenv(name, raising=False)
    defaults = Settings()
    assert (defaults.seed, defaults.capacity_share, defaults.p_avoid) == (42, 0.15, 0.30)
    assert (defaults.model_name, defaults.model_alias, defaults.variant_name) == (
        "readmission",
        "champion",
        "a",
    )
    assert defaults.experiment_salt == "readmit-ab-2026-12:salt-v1"
    assert (defaults.n_buckets, defaults.planned_n_per_arm, defaults.n_looks) == (10000, 180000, 4)
    assert (defaults.alpha, defaults.power, defaults.mde_abs) == (0.05, 0.90, 0.003)
    assert defaults.shadow_scoring is True
    assert defaults.exposure_db == "/state/exposure.db"
    assert (VARIANTS, ALIAS_BY_VARIANT) == (("a", "b"), {"a": "champion", "b": "challenger"})

    monkeypatch.setenv("model_alias", "challenger")
    monkeypatch.setenv("VARIANT_NAME", "b")
    monkeypatch.setenv("PLANNED_N_PER_ARM", "250000")
    monkeypatch.setenv("SHADOW_SCORING", "false")
    overridden = Settings()
    assert (overridden.model_alias, overridden.variant_name) == ("challenger", "b")
    assert overridden.planned_n_per_arm == 250000
    assert overridden.shadow_scoring is False

    with pytest.raises(ValidationError):
        Settings(allocation_mode="epsilon-greedy")
    get_settings.cache_clear()
    assert get_settings() is get_settings()
    get_settings.cache_clear()
