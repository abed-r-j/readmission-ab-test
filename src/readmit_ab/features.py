"""Feature contract and the two model pipelines compared by the experiment.

The feature lists are the single schema shared by training, the serving API
(:class:`PatientRecord`) and the traffic simulator. Both pipelines accept the *same* input frame
(all features): the champion simply selects its six columns. Sharing one request schema is what
lets the router send an identical payload to either variant, and shadow-score every patient
with both models.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, create_model
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "y"
ID_COL = "patient_nbr"
#: Used only to slice fairness metrics. ``race`` is deliberately not a model input.
AUDIT_COLS: list[str] = ["race", "gender", "age"]

BASIC_FEATURES: list[str] = [
    "age",
    "gender",
    "time_in_hospital",
    "num_lab_procedures",
    "num_medications",
    "number_diagnoses",
]
NUMERIC_FEATURES: list[str] = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]
DRUG_FEATURES: list[str] = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "insulin",
    "glyburide_metformin",
    "glipizide_metformin",
    "glimepiride_pioglitazone",
    "metformin_rosiglitazone",
    "metformin_pioglitazone",
]
CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "age",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "medical_specialty",
    "diag_1",
    "diag_2",
    "diag_3",
    "max_glu_serum",
    "A1Cresult",
    "change",
    "diabetesMed",
    *DRUG_FEATURES,
]
#: ``race`` and ``payer_code`` are deliberately NOT model inputs: the first is a sensitive
#: attribute, the second a socio-economic proxy for it.
ALL_FEATURES: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

BASIC_CATEGORICAL: list[str] = [name for name in BASIC_FEATURES if name in CATEGORICAL_FEATURES]
BASIC_NUMERIC: list[str] = [name for name in BASIC_FEATURES if name in NUMERIC_FEATURES]

_MISSING = "missing"

#: Request schema of one patient. Generated from the feature lists so the API can never drift
#: from the training columns; ``extra="forbid"`` rejects misspelt or unexpected fields instead
#: of silently ignoring them (a silent drop would score the patient with a default value).
PatientRecord: type[BaseModel] = create_model(
    "PatientRecord",
    __config__=ConfigDict(extra="forbid"),
    **{name: (str, ...) for name in CATEGORICAL_FEATURES},
    **{name: (float, ...) for name in NUMERIC_FEATURES},
)
PatientRecord.__doc__ = "One discharged patient: every model input, categorical as str, numeric as float."


def _categorical_as_str(series: pd.Series) -> pd.Series:
    """Return a categorical column as ``object`` dtype holding Python ``str``.

    ``object`` (rather than the pandas string dtype, whose default changed between pandas 2 and
    3) gives the encoders the same input type in training and serving regardless of the pandas
    version or of how the frame was built (parquet, JSON records, CSV).
    """
    missing = series.isna()
    if pd.api.types.is_float_dtype(series) and bool((series.dropna() % 1 == 0).all()):
        series = series.astype("Int64")
    return series.astype(str).astype(object).where(~missing, _MISSING).astype(object)


def frame_for_model(df: pd.DataFrame) -> pd.DataFrame:
    """Select ``ALL_FEATURES`` in canonical order with canonical dtypes.

    Categoricals become ``str`` (missing -> "missing"), numerics ``float64``. Float rather than
    integer so that the logged MLflow signature is not broken by a later missing value.
    """
    absent = [name for name in ALL_FEATURES if name not in df.columns]
    if absent:
        raise KeyError(f"missing feature columns: {absent}")
    out = pd.DataFrame(index=df.index)
    for name in CATEGORICAL_FEATURES:
        out[name] = _categorical_as_str(df[name])
    for name in NUMERIC_FEATURES:
        out[name] = pd.to_numeric(df[name], errors="raise").astype("float64")
    return out[ALL_FEATURES]


def records_to_frame(records: Iterable[BaseModel | Mapping[str, Any]]) -> pd.DataFrame:
    """Convert API records (validated models or plain dicts) into a model-ready frame.

    Dicts are validated through :class:`PatientRecord` as well, so both entry points enforce the
    same contract.

    The frame is built column by column with explicit dtypes instead of going through
    :func:`frame_for_model`: validation already guarantees ``str`` categoricals and ``float``
    numerics, so the generic dtype normalisation (several passes over 42 columns, about 30 ms
    whatever the batch size) would only add a fixed cost to every single-patient request - enough
    to eat a third of the 100 ms latency guardrail. The result is identical to
    ``frame_for_model`` applied to the same records (``object`` columns holding ``str``;
    the dtype is stated because pandas 3 would otherwise infer its string dtype).
    """
    rows = [
        record.model_dump() if isinstance(record, BaseModel) else PatientRecord(**record).model_dump()
        for record in records
    ]
    columns: dict[str, pd.Series] = {
        name: pd.Series([row[name] for row in rows], dtype=object) for name in CATEGORICAL_FEATURES
    }
    columns.update(
        {name: pd.Series([row[name] for row in rows], dtype="float64") for name in NUMERIC_FEATURES}
    )
    return pd.DataFrame(columns)[ALL_FEATURES]


def build_model_a(seed: int) -> Pipeline:
    """Champion: logistic regression on six basic features.

    A deliberately simple, transparent baseline of the kind a hospital would already run. The
    ColumnTransformer selects its columns by name and drops the rest, so the pipeline accepts the
    full feature frame.
    """
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), BASIC_CATEGORICAL),
            ("num", StandardScaler(), BASIC_NUMERIC),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("classifier", LogisticRegression(max_iter=2000, random_state=seed)),
        ]
    )


def build_model_b(seed: int) -> Pipeline:
    """Challenger: histogram gradient boosting on every feature.

    Categories are ordinal-encoded only to give them integer codes; the booster is told which
    columns are categorical and splits on category subsets, so the arbitrary code order carries
    no meaning. Unseen categories are encoded -1, which the booster treats as missing. Early
    stopping on an internal validation fraction bounds the number of trees without touching the
    project's validation split, which stays reserved for the threshold and the offline gate.
    """
    preprocess = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    classifier = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
        categorical_features=list(CATEGORICAL_FEATURES),
    )
    return Pipeline(steps=[("preprocess", preprocess), ("classifier", classifier)])
