"""Run every offline study in order: ``python -m readmit_ab.analysis.run_all [--only name,...]``.

A study whose inputs are missing (typically ``ab_analysis`` before any experiment has run) is reported
and skipped so that the planning studies can still be produced; the exit code is then non-zero, which
keeps a CI job or a Makefile target from passing silently on an incomplete report.
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
from collections.abc import Sequence
from typing import Any

from readmit_ab.analysis import (
    STUDIES,
    MissingInputError,
    StudyInputs,
    load_inputs,
    resolve_settings,
    results_dir,
)


def run_all(
    settings: Any = None,
    *,
    only: Sequence[str] | None = None,
    fast: bool = False,
    plots: bool = True,
    inputs: StudyInputs | None = None,
    db: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Run the selected studies and return ``{study: {"status", "seconds", "headline" | "error"}}``."""
    settings = resolve_settings(settings)
    selected = list(STUDIES) if not only else [name for name in STUDIES if name in set(only)]
    unknown = sorted(set(only or ()) - set(STUDIES))
    if unknown:
        raise ValueError(f"Unknown studies: {unknown}. Available: {list(STUDIES)}")
    report: dict[str, dict[str, Any]] = {}
    if inputs is None and any(name != "decision" for name in selected):
        # Loaded once and shared: parsing the scored splits for every study would be wasted work.
        try:
            inputs = load_inputs(settings)
        except MissingInputError as error:
            return {
                name: {"status": "missing_input", "seconds": 0.0, "error": str(error)} for name in selected
            }
    for name in selected:
        module = importlib.import_module(f"readmit_ab.analysis.{name}")
        kwargs: dict[str, Any] = {"fast": fast, "plots": plots, "inputs": inputs}
        if name == "ab_analysis" and db is not None:
            kwargs["db"] = db
        started = time.perf_counter()
        try:
            result = module.run(settings, **kwargs)
        except MissingInputError as error:
            report[name] = {
                "status": "missing_input",
                "seconds": time.perf_counter() - started,
                "error": str(error),
            }
            print(f"[{name}] skipped: {error}", flush=True)
            continue
        elapsed = time.perf_counter() - started
        report[name] = {"status": "ok", "seconds": round(elapsed, 2), "headline": result.get("headline", "")}
        print(f"[{name}] done in {elapsed:.1f} s - {result.get('headline', '')}", flush=True)
    with (results_dir(settings) / "run_all.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; returns 1 when at least one study could not run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default="", help=f"comma-separated subset of: {', '.join(STUDIES)}")
    parser.add_argument("--fast", action="store_true", help="small replication counts (smoke run)")
    parser.add_argument("--no-plots", action="store_true", help="skip the figures")
    parser.add_argument(
        "--db", default=None, help="exposure database for ab_analysis (default: settings.exposure_db)"
    )
    args = parser.parse_args(argv)
    only = [name.strip() for name in args.only.split(",") if name.strip()]
    report = run_all(None, only=only, fast=args.fast, plots=not args.no_plots, db=args.db)
    return 0 if all(entry["status"] == "ok" for entry in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
