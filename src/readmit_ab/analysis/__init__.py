"""Offline studies of the readmission A/B test.

Every study is a module with ``run(settings, *, fast=False, plots=True, inputs=None) -> dict`` and a
command line. A study writes ``reports/results/<study>.json`` with every number that the report and
the slides quote (those documents are generated from the JSON files, never typed by hand) and its
figures under ``reports/figures``. This package module holds what the studies share: loading of the
planning inputs, JSON serialisation, and the vectorised z statistic used by the Monte-Carlo studies.

Design rule shared by all studies: planning quantities come from the VALIDATION split only. The test
split is the traffic of the experiment, so planning on it would be a form of peeking.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

    from readmit_ab.config import Settings
    from readmit_ab.stats.twin import Twin

#: Studies in execution order (``decision`` reads the results of the others).
STUDIES: tuple[str, ...] = (
    "power_analysis",
    "replacement_trap",
    "peeking",
    "ab_analysis",
    "bandit",
    "population_uncertainty",
    "decision",
)

#: Unique diabetic patients per year in the source data: about 70,000 distinct patients over the ten
#: years 1999-2008 across 130 US hospitals (Strack et al., 2014). Used to translate a required sample
#: size into "years of real intake".
PATIENTS_PER_YEAR = 7000


class MissingInputError(FileNotFoundError):
    """A study input (planning file, scored split, exposure database, earlier result) is missing."""


@dataclass(frozen=True)
class StudyInputs:
    """Everything a study reads from ``data_dir/processed``.

    ``test`` is the offline twin of the live simulator (the experiment's population), ``val`` the twin
    of the validation split (planning only). ``planning`` and ``offline_metrics`` are the trainer's
    JSON exports, kept verbatim for traceability. ``test_frame`` carries the audit columns (race,
    gender, age) for the exploratory heterogeneity analysis; it is None for synthetic inputs.
    """

    test: Twin
    val: Twin
    planning: dict[str, Any]
    offline_metrics: dict[str, Any]
    test_frame: pd.DataFrame | None = None


def resolve_settings(settings: Settings | None) -> Settings:
    """Return ``settings`` or the process-wide settings when None."""
    if settings is not None:
        return settings
    from readmit_ab.config import get_settings

    return get_settings()


def processed_dir(settings: Settings) -> Path:
    """Directory holding the trainer's exports."""
    return Path(settings.data_dir) / "processed"


def _require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise MissingInputError(f"Required input not found: {path}. {hint}")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_inputs(settings: Settings) -> StudyInputs:
    """Load the scored splits and the planning files written by ``python -m readmit_ab.train``.

    Fails with one explicit message per missing file: a study that silently fell back to defaults would
    produce figures that look plausible and mean nothing.
    """
    import pandas as pd

    from readmit_ab.stats.twin import Twin

    folder = processed_dir(settings)
    hint = "Run `python -m readmit_ab.train` first (it writes the scored splits and planning files)."
    test_path = _require(folder / "test_scored.parquet", hint)
    val_path = _require(folder / "val_scored.parquet", hint)
    planning_path = _require(folder / "planning.json", hint)
    metrics_path = _require(folder / "offline_metrics.json", hint)
    test_frame = pd.read_parquet(test_path)
    val_frame = pd.read_parquet(val_path)
    return StudyInputs(
        test=Twin.from_scored(test_frame, p_avoid=settings.p_avoid),
        val=Twin.from_scored(val_frame, p_avoid=settings.p_avoid),
        planning=_read_json(planning_path),
        offline_metrics=_read_json(metrics_path),
        test_frame=test_frame,
    )


def resolve_inputs(settings: Settings, inputs: StudyInputs | None) -> StudyInputs:
    """Return injected inputs (tests) or load them from disk (normal runs)."""
    return inputs if inputs is not None else load_inputs(settings)


def with_p_avoid(twin: Twin, p_avoid: float) -> Twin:
    """Copy of a twin with another intervention efficacy (sensitivity analyses)."""
    return replace(twin, p_avoid=p_avoid)


def planning_quantities(val: Twin, p_avoid: float) -> dict[str, float]:
    """Planning quantities of the experiment, computed on the validation twin.

    ``rate_k = base * (1 - p_avoid * recall_k)`` is the readmission rate expected in arm k: only the
    flagged would-be readmissions can be avoided, each with probability ``p_avoid``.
    """
    from readmit_ab.stats.power import expected_rates

    y = np.asarray(val.y, dtype=float)
    flag_a = np.asarray(val.flag_a, dtype=float)
    flag_b = np.asarray(val.flag_b, dtype=float)
    positives = float(y.sum())
    if positives == 0:
        raise ValueError("The validation split has no readmission: planning quantities are undefined.")
    base = float(y.mean())
    recall_a = float((y * flag_a).sum() / positives)
    recall_b = float((y * flag_b).sum() / positives)
    rate_a, rate_b = expected_rates(base, p_avoid, recall_a, recall_b)
    return {
        "base_rate": base,
        "recall_a": recall_a,
        "recall_b": recall_b,
        "recall_gap": recall_b - recall_a,
        "rate_a": float(rate_a),
        "rate_b": float(rate_b),
        "effect": float(rate_b - rate_a),
        "discordant_share": float(np.mean(flag_a != flag_b)),
        "flag_rate_a": float(flag_a.mean()),
        "flag_rate_b": float(flag_b.mean()),
        "p_avoid": float(p_avoid),
        "n_patients": float(y.size),
    }


def required_n(p_a: float, p_b: float, alpha: float, power: float) -> float:
    """Sample size per arm, or infinity when the two rates are equal (no effect is undetectable)."""
    from readmit_ab.stats.power import n_per_arm_two_proportions

    if p_a == p_b:
        return math.inf
    return float(n_per_arm_two_proportions(p_a, p_b, alpha=alpha, power=power))


def z_from_counts(
    x_a: np.ndarray, n_a: np.ndarray, x_b: np.ndarray, n_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised unpooled two-proportion statistic: returns ``(diff, se, z)`` with diff = B - A.

    Same formula as ``stats.tests.two_proportion_ztest`` (course convention: unpooled variance for A/B
    tests), applied to whole arrays of Monte-Carlo replications at once. Cells with no data or zero
    variance get z = 0: no evidence, hence no rejection.
    """
    x_a, n_a, x_b, n_b = (np.asarray(v, dtype=float) for v in (x_a, n_a, x_b, n_b))
    with np.errstate(divide="ignore", invalid="ignore"):
        rate_a = np.where(n_a > 0, x_a / n_a, 0.0)
        rate_b = np.where(n_b > 0, x_b / n_b, 0.0)
        var = np.where((n_a > 0) & (n_b > 0), rate_a * (1 - rate_a) / n_a + rate_b * (1 - rate_b) / n_b, 0.0)
        se = np.sqrt(var)
        diff = rate_b - rate_a
        z = np.where(se > 0, diff / se, 0.0)
    return diff, se, z


def proportion_se(share: float, n: int) -> float:
    """Monte-Carlo standard error of an estimated proportion (binomial)."""
    if n <= 0:
        return math.nan
    return math.sqrt(max(share * (1 - share), 0.0) / n)


def to_plain(obj: Any, digits: int = 6) -> Any:
    """Convert numpy / dataclass content to JSON types, floats rounded to ``digits`` significant digits.

    Non-finite floats become ``null``: NaN is not valid JSON and would break the report generator.
    """
    if isinstance(obj, Mapping):
        return {str(key): to_plain(value, digits) for key, value in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_plain(value, digits) for value in obj]
    if isinstance(obj, np.ndarray):
        return [to_plain(value, digits) for value in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        if not math.isfinite(value):
            return None
        return float(f"{value:.{digits}g}")
    if isinstance(obj, Path):
        return str(obj)
    return obj


def results_dir(settings: Settings) -> Path:
    """Directory of the machine-readable results (created on demand)."""
    path = Path(settings.reports_dir) / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_results(settings: Settings, study: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Write ``reports/results/<study>.json`` and return the JSON-ready payload."""
    plain = to_plain(payload)
    path = results_dir(settings) / f"{study}.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(plain, handle, indent=2, sort_keys=False)
        handle.write("\n")
    return plain


def read_results(settings: Settings, study: str) -> dict[str, Any] | None:
    """Return the stored results of another study, or None when it has not been run."""
    path = Path(settings.reports_dir) / "results" / f"{study}.json"
    if not path.exists():
        return None
    return _read_json(path)


def want_plots(plots: bool) -> bool:
    """Figures are drawn only when requested and when matplotlib is installed."""
    from readmit_ab.analysis.style import have_matplotlib

    return plots and have_matplotlib()


def chunk_sizes(total: int, chunk: int) -> list[int]:
    """Split ``total`` replications into chunks so Monte-Carlo arrays stay within a few hundred MB."""
    full, rest = divmod(total, chunk)
    return [chunk] * full + ([rest] if rest else [])


def study_cli(
    run: Callable[..., dict[str, Any]],
    description: str,
    argv: Sequence[str] | None = None,
    extra: Callable[[argparse.ArgumentParser], None] | None = None,
) -> int:
    """Shared command line of the studies: ``--fast`` and ``--no-plots`` plus study-specific options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--fast", action="store_true", help="small replication counts (smoke run)")
    parser.add_argument("--no-plots", action="store_true", help="skip the figures")
    if extra is not None:
        extra(parser)
    args = vars(parser.parse_args(argv))
    fast = args.pop("fast")
    plots = not args.pop("no_plots")
    result = run(None, fast=fast, plots=plots, **args)
    print(json.dumps({key: result[key] for key in ("study", "headline") if key in result}, indent=2))
    return 0
