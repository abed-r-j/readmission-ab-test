"""Data acquisition, cleaning and patient-level splitting.

Dataset: "Diabetes 130-US hospitals for years 1999-2008" (UCI id 296). The cleaning protocol
follows Strack et al. (2014): one encounter per patient, so that patients are independent
units. That independence is what makes the patient the natural randomisation unit of the
A/B test, and what makes the split by patient leak-free.

Run ``python -m readmit_ab.data`` to produce ``processed/{train,val,test}.parquet`` and the
split manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from readmit_ab.config import DEAD_OR_HOSPICE, get_settings

logger = logging.getLogger(__name__)

RAW_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
RAW_SHA256 = "f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a"
RAW_ZIP_NAME = "diabetes.zip"
RAW_CSV_NAME = "diabetic_data.csv"

MISSING = "missing"
SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")
SPLIT_FRACTIONS: tuple[float, float] = (0.70, 0.15)  # train, val; the remainder is the test split

#: Columns read as text even though they look numeric (ICD-9 codes such as "250.01" or "V57").
_TEXT_COLUMNS: tuple[str, ...] = ("diag_1", "diag_2", "diag_3", "payer_code", "medical_specialty")
_DIAG_COLUMNS: tuple[str, ...] = ("diag_1", "diag_2", "diag_3")
#: Counts and durations: the only columns that stay numeric after cleaning.
_NUMERIC_COLUMNS: tuple[str, ...] = (
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
)
#: ``weight`` is 97% missing; ``examide`` and ``citoglipton`` are constant; ``readmitted`` is
#: replaced by the binary target ``y``.
_DROPPED_COLUMNS: tuple[str, ...] = ("weight", "examide", "citoglipton", "readmitted")
#: Never converted to category strings: the traceability key and the target.
_PASSTHROUGH_COLUMNS: tuple[str, ...] = ("encounter_id", "y")

#: ICD-9 chapter ranges (inclusive bounds on the integer part) and the symptom codes that Strack
#: et al. attach to each chapter. Order matters only for readability: the ranges do not overlap.
_ICD9_RANGES: tuple[tuple[str, int, int], ...] = (
    ("neoplasms", 140, 239),
    ("circulatory", 390, 459),
    ("respiratory", 460, 519),
    ("digestive", 520, 579),
    ("genitourinary", 580, 629),
    ("musculoskeletal", 710, 739),
    ("injury", 800, 999),
)
_ICD9_SINGLE_CODES: dict[int, str] = {
    250: "diabetes",
    785: "circulatory",
    786: "respiratory",
    787: "digestive",
    788: "genitourinary",
}
ICD9_GROUPS: tuple[str, ...] = (
    "circulatory",
    "respiratory",
    "digestive",
    "diabetes",
    "injury",
    "musculoskeletal",
    "genitourinary",
    "neoplasms",
    "other",
    MISSING,
)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks to bound memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_raw(data_dir: str | Path) -> Path:
    """Return the path of the raw zip, downloading it only if it is not already on disk.

    The checksum is verified in both cases. A mismatch is logged as a warning rather than raised:
    UCI occasionally re-packs archives, and the split manifest records the digest actually used,
    so a changed input is visible instead of silently accepted.
    """
    raw_dir = Path(data_dir) / "raw"
    path = raw_dir / RAW_ZIP_NAME
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".zip.part")
        logger.info("downloading %s", RAW_URL)
        # Download to a temporary name so an interrupted transfer never looks like a valid file.
        with urllib.request.urlopen(RAW_URL, timeout=120) as response, tmp_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        tmp_path.replace(path)
    digest = sha256_file(path)
    if digest != RAW_SHA256:
        logger.warning("sha256 mismatch for %s: expected %s, got %s", path, RAW_SHA256, digest)
    return path


def load_raw(data_dir: str | Path) -> pd.DataFrame:
    """Read ``diabetic_data.csv`` from the raw zip.

    Only "?" is treated as missing. pandas' default NA strings are disabled on purpose: the
    literal "None" in ``max_glu_serum`` / ``A1Cresult`` means "test not ordered", which is an
    informative clinical category, not a missing value.
    """
    path = ensure_raw(data_dir)
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.endswith(RAW_CSV_NAME))
        with archive.open(member) as handle:
            return pd.read_csv(
                handle,
                na_values=["?"],
                keep_default_na=False,
                dtype=dict.fromkeys(_TEXT_COLUMNS, str),
                low_memory=False,
            )


def icd9_group(code: object) -> str:
    """Map an ICD-9 code to one of ten clinical groups (Strack et al., 2014, table 2).

    The raw diagnosis columns have more than 700 distinct codes; grouping them keeps the
    cardinality compatible with native categorical splits and avoids memorising rare codes.
    Supplementary V/E codes and anything unparseable fall into "other".
    """
    if code is None or (isinstance(code, float) and np.isnan(code)) or code is pd.NA:
        return MISSING
    text = str(code).strip()
    if text in ("", "?", "nan", "None", "<NA>", MISSING):
        return MISSING
    if text[0] in "VEve":
        return "other"
    try:
        integer_part = int(float(text))
    except ValueError:
        return "other"
    if integer_part in _ICD9_SINGLE_CODES:
        return _ICD9_SINGLE_CODES[integer_part]
    for group, low, high in _ICD9_RANGES:
        if low <= integer_part <= high:
            return group
    return "other"


def _to_category_str(series: pd.Series) -> pd.Series:
    """Convert a column to Python ``str`` categories with missing values labelled explicitly.

    Integer identifiers become "1", "2", ... (never "1.0", even if the column was promoted to
    float by a missing value). The result has ``object`` dtype so that the frame behaves the same
    under pandas 2 and pandas 3, whose default string dtypes differ.
    """
    missing = series.isna()
    if pd.api.types.is_numeric_dtype(series):
        if pd.api.types.is_float_dtype(series) and bool((series.dropna() % 1 == 0).all()):
            series = series.astype("Int64")
        text = series.astype(str)
    else:
        text = series.astype(str).str.strip()
    out = text.astype(object).where(~missing, MISSING)
    return out.astype(object)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning protocol and return one row per patient.

    Steps (order matters: exclusions are applied before the first encounter is selected, so a
    patient whose first stay ended in death simply leaves the cohort instead of being represented
    by a later, impossible encounter):

    1. drop encounters discharged to hospice or deceased - no readmission is possible;
    2. drop the three encounters with gender "Unknown/Invalid";
    3. keep the first encounter of each patient (smallest ``encounter_id``) - i.i.d. units;
    4. binary target ``y`` = readmitted within 30 days;
    5. ICD-9 diagnosis codes grouped into ten clinical categories;
    6. hyphenated drug columns renamed with underscores (valid Python / JSON field names);
    7. uninformative columns dropped;
    8. every non-numeric column stored as ``str`` with "missing" for NaN.
    """
    out = df.copy()
    disposition = pd.to_numeric(out["discharge_disposition_id"], errors="coerce")
    out = out.loc[~disposition.isin(DEAD_OR_HOSPICE)]
    out = out.loc[out["gender"].astype(str) != "Unknown/Invalid"]
    out = out.sort_values("encounter_id", kind="mergesort").drop_duplicates("patient_nbr", keep="first")
    out = out.reset_index(drop=True)

    out["y"] = (out["readmitted"].astype(str) == "<30").astype("int64")
    for column in _DIAG_COLUMNS:
        out[column] = out[column].map(icd9_group).astype(object)
    out = out.rename(columns={column: column.replace("-", "_") for column in out.columns if "-" in column})
    out = out.drop(columns=[column for column in _DROPPED_COLUMNS if column in out.columns])

    for column in out.columns:
        if column in _PASSTHROUGH_COLUMNS:
            continue
        if column in _NUMERIC_COLUMNS:
            out[column] = pd.to_numeric(out[column], errors="raise").astype("int64")
        else:
            out[column] = _to_category_str(out[column])
    out["encounter_id"] = out["encounter_id"].astype("int64")
    return out


def split_by_patient(df: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    """Split 70/15/15 by patient with a seeded permutation of the sorted patient ids.

    Sorting before permuting makes the split a function of (set of patients, seed) only, not of
    the row order of the input. The test split later plays the role of the experiment's traffic,
    so it must never share a patient with the data used to fit or threshold the models.
    """
    patients = np.sort(df["patient_nbr"].astype(str).unique())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(patients)
    n_train = int(SPLIT_FRACTIONS[0] * len(perm))
    n_val = int(SPLIT_FRACTIONS[1] * len(perm))
    members = {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }
    ids = df["patient_nbr"].astype(str)
    splits = {name: df.loc[ids.isin(set(chosen))].reset_index(drop=True) for name, chosen in members.items()}

    seen: set[str] = set()
    for name, frame in splits.items():
        current = set(frame["patient_nbr"].astype(str))
        if seen & current:
            raise AssertionError(f"patient leakage: split {name!r} shares patients with an earlier split")
        seen |= current
    if len(seen) != len(patients):
        raise AssertionError("the splits do not cover every patient exactly once")
    return splits


def split_summary(splits: dict[str, pd.DataFrame]) -> dict[str, dict[str, float | int]]:
    """Rows, distinct patients and base rate per split (recorded in the manifest)."""
    return {
        name: {
            "rows": len(frame),
            "patients": int(frame["patient_nbr"].nunique()),
            "base_rate": float(frame["y"].mean()) if len(frame) else float("nan"),
        }
        for name, frame in splits.items()
    }


def processed_dir(data_dir: str | Path) -> Path:
    """Directory holding the prepared splits and every derived offline artefact."""
    return Path(data_dir) / "processed"


def processed_ready(data_dir: str | Path) -> bool:
    """True when the three split files and the manifest are all present."""
    directory = processed_dir(data_dir)
    names = [f"{name}.parquet" for name in SPLIT_NAMES] + ["split_manifest.json"]
    return all((directory / name).exists() for name in names)


def load_splits(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Read the prepared splits written by :func:`prepare`."""
    directory = processed_dir(data_dir)
    return {name: pd.read_parquet(directory / f"{name}.parquet") for name in SPLIT_NAMES}


def prepare(data_dir: str | Path, seed: int) -> dict:
    """Run the full pipeline (raw zip -> cleaned splits on disk) and return the manifest.

    The manifest pins what the rest of the project depends on: the digest of the raw input, the
    seed, the size and base rate of each split, and the column list.
    """
    data_dir = Path(data_dir)
    raw_path = ensure_raw(data_dir)
    cleaned = clean(load_raw(data_dir))
    splits = split_by_patient(cleaned, seed)

    out_dir = processed_dir(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)

    manifest = {
        "seed": int(seed),
        "raw_file": raw_path.name,
        "raw_sha256": sha256_file(raw_path),
        "raw_sha256_expected": RAW_SHA256,
        "protocol": "Strack et al. 2014: first encounter per patient, deaths and hospice discharges excluded",
        "rows_total": len(cleaned),
        "patients_total": int(cleaned["patient_nbr"].nunique()),
        "base_rate_total": float(cleaned["y"].mean()),
        "splits": split_summary(splits),
        "columns": list(cleaned.columns),
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("prepared %d patients into %s", manifest["patients_total"], out_dir)
    return manifest


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``python -m readmit_ab.data [--data-dir DIR] [--seed N]``."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Download, clean and split the readmission dataset.")
    parser.add_argument("--data-dir", default=settings.data_dir)
    parser.add_argument("--seed", type=int, default=settings.seed)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    manifest = prepare(args.data_dir, args.seed)
    print(json.dumps({"splits": manifest["splits"], "patients_total": manifest["patients_total"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
