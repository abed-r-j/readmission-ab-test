# Contributing

This is a course project (MLOps, USJ ESIB, Group 3). The rules below are the ones the three authors
follow; they also apply to anyone who forks the repository to run their own experiment.

## Workflow

1. Branch from `main`; open a pull request. `CODEOWNERS` requests a review from the authors.
2. Before pushing, run the local equivalents of the CI jobs (`lint` covers the whole repository, as
   `ruff check .` does in CI; CI additionally runs `promtool`, validates the dashboard JSON and rebuilds
   the image):

   | | Windows | Linux / macOS |
   |---|---|---|
   | Lint and format check | `./tasks.ps1 lint` | `make lint` |
   | Apply formatting | `./tasks.ps1 format` | `make format` |
   | Unit tests | `./tasks.ps1 test` | `make test` |
   | Compose file | `./tasks.ps1 config` | `make config` |

   `pip install pre-commit && pre-commit install` runs ruff (0.17.6, the version CI uses) and the file
   hygiene hooks at each commit.
3. Fill in the pull request template, including the *Experiment integrity* section when the change
   touches assignment, exposure logging, the outcome model or the analysis.

## Rules that protect an experiment

- **The plan is written before the traffic.** A change to the primary metric, alpha, sample size, looks,
  guardrails or decision rule is an amendment to [docs/experiment_design.md](docs/experiment_design.md),
  committed and tagged (`prereg-vN`) before any traffic of the experiment it governs. Results of a
  finished experiment are never reinterpreted under a later plan.
- **A new experiment gets a new id and a new salt**, stored as a file in `experiments/`. Never change
  `EXPERIMENT_SALT`, `TREATMENT_SHARE` or `N_BUCKETS` while an experiment runs.
- **One rule, one implementation.** Statistics and guardrails used by both the live analyzer and the
  offline analysis live in `src/readmit_ab/stats/`. Do not copy a threshold or a test into a service.
- **Serving changes must not change scores.** A faster path is acceptable only if it is checked against
  the registered pipeline at load time and falls back to it (`serving/fastpath.py`, `tests/test_fastpath.py`).
- **The test split is experiment traffic only.** Planning and thresholds use the validation split.
- **Promotion goes through `python -m readmit_ab.promote`**, which reads the recorded decision.
- **Frozen results.** `reports/exp1/` and `reports/exp2/` are records of what was observed; regenerate
  into `reports/results/` and `reports/figures/`, not into them.

## Tests

New behaviour comes with a unit test that needs neither the dataset nor a running stack (synthetic
fixtures, see `tests/conftest.py`). Statistical code is tested against a known answer: a closed form, a
reference library, or a simulation with a fixed seed.

## What must not be committed

Datasets, exposure databases, model binaries, MLflow stores and `.env` files (see `.gitignore`). No
patient identifier in a metric label or a log line.

## Style

Python 3.12, ruff (line length 110), type hints, docstrings that say why a choice was made. Documentation
in plain English: every claim carries its number and names the file it comes from.
