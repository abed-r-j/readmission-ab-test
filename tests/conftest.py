"""Shared fixtures: a tiny synthetic frame with the real raw column names.

The fixtures let the data and feature tests run in milliseconds without the 100k-row dataset,
and without parquet (pyarrow is not required to run the unit tests).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

RAW_DRUG_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
    "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
    "troglitazone", "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]  # fmt: skip

N_RAW_SMALL = 300
N_PATIENTS_SMALL = 240


def make_raw(n_rows: int = N_RAW_SMALL, n_patients: int = N_PATIENTS_SMALL, seed: int = 0) -> pd.DataFrame:
    """Build a raw-like frame (as returned by ``load_raw``: "?" already parsed to NaN).

    It contains every case the cleaning protocol must handle: repeated patients, deaths and
    hospice discharges, an invalid gender, missing categories and V/E diagnosis codes. The target
    depends on ``number_inpatient`` so that a model can learn something.
    """
    rng = np.random.default_rng(seed)
    patient = np.r_[np.arange(n_patients), rng.integers(0, n_patients, n_rows - n_patients)] + 1000
    inpatient = rng.poisson(0.6, n_rows)
    p_readmit = 1.0 / (1.0 + np.exp(-(-1.6 + 0.9 * inpatient)))
    readmitted = np.where(rng.random(n_rows) < p_readmit, "<30", rng.choice([">30", "NO"], n_rows))
    codes = np.array(["250.01", "428", "486", "V57", "E909", "715", "996", "560", "590", "157", "785", "38"])

    frame = pd.DataFrame(
        {
            "encounter_id": rng.permutation(np.arange(n_rows)) + 500_000,
            "patient_nbr": patient,
            "race": rng.choice(
                ["Caucasian", "AfricanAmerican", "Hispanic", None], n_rows, p=[0.6, 0.25, 0.1, 0.05]
            ),
            "gender": rng.choice(["Female", "Male"], n_rows),
            "age": rng.choice(["[40-50)", "[50-60)", "[60-70)", "[70-80)"], n_rows),
            "weight": None,
            "admission_type_id": rng.integers(1, 4, n_rows),
            "discharge_disposition_id": rng.choice([1, 3, 6, 11, 13], n_rows, p=[0.6, 0.2, 0.14, 0.03, 0.03]),
            "admission_source_id": rng.choice([1, 7], n_rows),
            "time_in_hospital": rng.integers(1, 15, n_rows),
            "payer_code": rng.choice(["MC", "HM", None], n_rows),
            "medical_specialty": rng.choice(["Cardiology", "InternalMedicine", None], n_rows),
            "num_lab_procedures": rng.integers(1, 90, n_rows),
            "num_procedures": rng.integers(0, 7, n_rows),
            "num_medications": rng.integers(1, 40, n_rows),
            "number_outpatient": rng.poisson(0.3, n_rows),
            "number_emergency": rng.poisson(0.2, n_rows),
            "number_inpatient": inpatient,
            "diag_1": rng.choice(codes, n_rows),
            "diag_2": rng.choice(codes, n_rows),
            "diag_3": rng.choice(np.r_[codes, [None]].astype(object), n_rows),
            "number_diagnoses": rng.integers(1, 10, n_rows),
            "max_glu_serum": rng.choice(["None", "Norm", ">200"], n_rows, p=[0.9, 0.05, 0.05]),
            "A1Cresult": rng.choice(["None", "Norm", ">8"], n_rows, p=[0.8, 0.1, 0.1]),
        }
    )
    for column in RAW_DRUG_COLUMNS:
        frame[column] = rng.choice(["No", "Steady", "Up"], n_rows, p=[0.8, 0.15, 0.05])
    frame["change"] = rng.choice(["No", "Ch"], n_rows)
    frame["diabetesMed"] = rng.choice(["Yes", "No"], n_rows)
    frame["readmitted"] = readmitted
    frame.loc[0, "gender"] = "Unknown/Invalid"
    return frame


@pytest.fixture
def raw_small() -> pd.DataFrame:
    """300 raw-like encounters of 240 patients."""
    return make_raw()


@pytest.fixture
def clean_small(raw_small: pd.DataFrame) -> pd.DataFrame:
    """The cleaned version of ``raw_small`` (one row per patient)."""
    from readmit_ab.data import clean

    return clean(raw_small)
