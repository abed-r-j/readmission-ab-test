"""Offline training, evaluation and registration of the champion (A) and the challenger (B).

Run ``python -m readmit_ab.train``. Re-running is idempotent in the registry sense: it creates
new model versions and moves the ``champion`` / ``challenger`` aliases onto them.

Layout of this module: everything above the "MLflow" section is pure numpy / pandas and unit
tested without a tracking server; MLflow, matplotlib and pyarrow are imported lazily inside the
few functions that need them.

Role of each split:

* train - fit both models;
* validation - capacity thresholds, the offline promotion gate and every planning quantity
  (power analysis). Planning on the test split would be peeking, because
* test - is the population the live experiment draws its traffic from.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

from readmit_ab.config import ALIAS_BY_VARIANT, Settings, get_settings
from readmit_ab.data import load_splits, prepare, processed_dir, processed_ready
from readmit_ab.features import (
    ALL_FEATURES,
    AUDIT_COLS,
    BASIC_FEATURES,
    ID_COL,
    TARGET,
    build_model_a,
    build_model_b,
    frame_for_model,
)

logger = logging.getLogger(__name__)

MLFLOW_EXPERIMENT = "readmission-offline"
N_BOOTSTRAP = 2000
#: Bootstrap resamples processed at once: bounds memory at roughly batch x n x 8 bytes.
_BOOTSTRAP_BATCH = 200
ALGORITHM_BY_VARIANT: dict[str, str] = {
    "a": "logistic_regression_6_features",
    "b": "hist_gradient_boosting_all_features",
}
_COLOR_BY_VARIANT: dict[str, str] = {"a": "#5B6C7D", "b": "#0F8B8D"}
_COLOR_ACCENT = "#E3A008"
_COLOR_INK = "#1F2933"


# --------------------------------------------------------------------------------------------
# Thresholds and point metrics
# --------------------------------------------------------------------------------------------
def capacity_threshold(scores: np.ndarray, capacity_share: float) -> float:
    """Score above which the top ``capacity_share`` of a reference population lies.

    Each model gets its own threshold so that both arms phone the same share of patients: the
    experiment then compares *who* is called, at equal cost, not how many.
    """
    return float(np.quantile(np.asarray(scores, dtype=float), 1.0 - capacity_share))


def recall_at_threshold(y: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """Share of readmitted patients whose score reaches the threshold (``score >= threshold``).

    This is the quantity the intervention acts on: only a flagged future readmission can be
    avoided, so the expected readmission rate of an arm is ``base * (1 - p_avoid * recall)``.
    """
    y = np.asarray(y).astype(bool)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    flagged = np.asarray(scores, dtype=float) >= threshold
    return float((flagged & y).sum() / positives)


def precision_at_threshold(y: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """Share of flagged patients who are readmitted (yield of a phone call)."""
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(scores, dtype=float) >= threshold
    n_flagged = int(flagged.sum())
    if n_flagged == 0:
        return float("nan")
    return float((flagged & y).sum() / n_flagged)


def classification_metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Ranking, calibration and at-capacity metrics of one model on one split."""
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "recall_at_capacity": recall_at_threshold(y, scores, threshold),
        "precision_at_capacity": precision_at_threshold(y, scores, threshold),
        "flag_rate": float((scores >= threshold).mean()),
    }


# --------------------------------------------------------------------------------------------
# Patient bootstrap (vectorised)
# --------------------------------------------------------------------------------------------
def _bootstrap_count_batches(
    n: int, n_boot: int, rng: np.random.Generator, batch: int = _BOOTSTRAP_BATCH
) -> Iterator[np.ndarray]:
    """Yield (batch, n) matrices of resampling counts.

    Drawing n patients with replacement is equivalent to multinomial counts over the n patients;
    working with counts turns every statistic into a weighted sum and avoids fancy indexing.
    """
    probabilities = np.full(n, 1.0 / n)
    remaining = n_boot
    while remaining > 0:
        size = min(batch, remaining)
        yield rng.multinomial(n, probabilities, size=size).astype(np.float64)
        remaining -= size


class _AucKernel:
    """Pre-sorted representation of (y, score) for fast weighted AUC over many resamples."""

    def __init__(self, y: np.ndarray, scores: np.ndarray) -> None:
        self.order = np.argsort(scores, kind="mergesort")
        sorted_scores = scores[self.order]
        self.y_sorted = y[self.order].astype(np.float64)
        # First index of each run of tied scores: ties must share their rank (mid-rank AUC).
        self.group_starts = np.flatnonzero(np.r_[True, sorted_scores[1:] != sorted_scores[:-1]])

    def auc(self, counts: np.ndarray) -> np.ndarray:
        """Weighted AUC of each resample (rows of ``counts``), ties counted one half."""
        weights = counts[:, self.order]
        pos = np.add.reduceat(weights * self.y_sorted, self.group_starts, axis=1)
        neg = np.add.reduceat(weights * (1.0 - self.y_sorted), self.group_starts, axis=1)
        neg_below = np.cumsum(neg, axis=1) - neg
        concordant = (pos * (neg_below + 0.5 * neg)).sum(axis=1)
        denominator = pos.sum(axis=1) * neg.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(denominator > 0, concordant / denominator, np.nan)


class _RecallKernel:
    """Weighted recall at capacity over many resamples.

    With ``capacity_share=None`` the flags are frozen (the threshold is an external constant, as
    on the test split). With a capacity share the threshold is re-estimated inside every resample
    as its own (1 - capacity) quantile, which propagates the uncertainty of the threshold when it
    was estimated on the very sample being resampled (the validation split).
    """

    def __init__(
        self, y: np.ndarray, scores: np.ndarray, flags: np.ndarray, capacity_share: float | None
    ) -> None:
        self.capacity_share = capacity_share
        self.y = y.astype(np.float64)
        self.flagged_positive = self.y * flags.astype(np.float64)
        self.order = np.argsort(scores, kind="mergesort")
        self.y_sorted = self.y[self.order]

    def recall(self, counts: np.ndarray) -> np.ndarray:
        """Recall of each resample (rows of ``counts``)."""
        positives = counts @ self.y
        with np.errstate(invalid="ignore", divide="ignore"):
            if self.capacity_share is None:
                return np.where(positives > 0, (counts @ self.flagged_positive) / positives, np.nan)
            weights = counts[:, self.order]
            cumulative = np.cumsum(weights, axis=1)
            target = (1.0 - self.capacity_share) * cumulative[:, -1]
            # First sorted position whose cumulative weight reaches the quantile = threshold.
            cut = (cumulative < target[:, None]).sum(axis=1)
            positives_below = np.cumsum(weights * self.y_sorted, axis=1)
            below = np.where(
                cut > 0, np.take_along_axis(positives_below, np.maximum(cut - 1, 0)[:, None], 1)[:, 0], 0.0
            )
            return np.where(positives > 0, 1.0 - below / positives, np.nan)


def _summarise(estimate: float, replicates: np.ndarray, alpha: float) -> dict[str, float]:
    """Point estimate, bootstrap standard error and percentile interval."""
    finite = replicates[np.isfinite(replicates)]
    if finite.size < 2:
        return {
            "estimate": float(estimate),
            "se": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    low, high = np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate": float(estimate),
        "se": float(finite.std(ddof=1)),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def bootstrap_ci(
    y: np.ndarray,
    score_a: np.ndarray,
    flag_a: np.ndarray,
    score_b: np.ndarray,
    flag_b: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = 42,
    alpha: float = 0.05,
    capacity_share: float | None = None,
) -> dict[str, dict[str, float]]:
    """Paired patient bootstrap of AUC and recall at capacity for A, B and the difference B - A.

    Both models are evaluated on the *same* resamples, so the difference keeps the strong
    positive correlation between the two models' metrics: its interval is much narrower than what
    two independent intervals would suggest, which is what makes the offline gate meaningful.

    Returns a dict with keys ``auc_a, auc_b, auc_diff, recall_a, recall_b, recall_diff``, each a
    dict ``{estimate, se, ci_low, ci_high}`` (percentile interval at level ``1 - alpha``).
    ``capacity_share`` switches recall from frozen flags to a per-resample threshold (see
    :class:`_RecallKernel`).
    """
    y = np.asarray(y).astype(int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    flag_a = np.asarray(flag_a).astype(bool)
    flag_b = np.asarray(flag_b).astype(bool)
    n = len(y)
    if not (len(score_a) == len(score_b) == len(flag_a) == len(flag_b) == n):
        raise ValueError("y, scores and flags must have the same length")
    if n == 0 or y.min() == y.max():
        raise ValueError("the bootstrap needs at least one positive and one negative patient")

    auc_kernels = {"a": _AucKernel(y, score_a), "b": _AucKernel(y, score_b)}
    recall_kernels = {
        "a": _RecallKernel(y, score_a, flag_a, capacity_share),
        "b": _RecallKernel(y, score_b, flag_b, capacity_share),
    }
    rng = np.random.default_rng(seed)
    replicates: dict[str, list[np.ndarray]] = {"auc_a": [], "auc_b": [], "recall_a": [], "recall_b": []}
    for counts in _bootstrap_count_batches(n, n_boot, rng):
        for variant in ("a", "b"):
            replicates[f"auc_{variant}"].append(auc_kernels[variant].auc(counts))
            replicates[f"recall_{variant}"].append(recall_kernels[variant].recall(counts))
    stacked = {name: np.concatenate(chunks) for name, chunks in replicates.items()}

    identity = np.ones((1, n))
    estimates = {
        "auc_a": float(auc_kernels["a"].auc(identity)[0]),
        "auc_b": float(auc_kernels["b"].auc(identity)[0]),
        "recall_a": float(recall_kernels["a"].recall(identity)[0]),
        "recall_b": float(recall_kernels["b"].recall(identity)[0]),
    }
    out = {name: _summarise(estimates[name], stacked[name], alpha) for name in estimates}
    for metric in ("auc", "recall"):
        out[f"{metric}_diff"] = _summarise(
            estimates[f"{metric}_b"] - estimates[f"{metric}_a"],
            stacked[f"{metric}_b"] - stacked[f"{metric}_a"],
            alpha,
        )
    return out


def offline_gate(recall_diff: Mapping[str, float]) -> dict[str, float | bool]:
    """Course promotion rule: the challenger passes iff its gain exceeds two standard errors.

    Applied to the paired validation difference in recall at capacity. Two standard errors is a
    one-sided test at roughly the 2.5% level: an offline screen that decides whether B deserves
    online traffic, not a claim about its causal effect on readmissions.
    """
    diff = float(recall_diff["estimate"])
    se = float(recall_diff["se"])
    return {
        "diff": diff,
        "se": se,
        "threshold": 2.0 * se,
        "passed": bool(np.isfinite(se) and diff > 2.0 * se),
    }


# --------------------------------------------------------------------------------------------
# Fairness slices
# --------------------------------------------------------------------------------------------
def per_group_metrics(y: np.ndarray, flag: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """Selection rate, true-positive rate and false-positive rate per group.

    Columns: ``group, n, positives, selection_rate, tpr, fpr``. Here a "selection" is a
    preventive phone call, i.e. a benefit: a lower TPR in a group means its future readmissions
    are less likely to receive the intervention (equal-opportunity gap). Rates with an empty
    denominator are NaN rather than 0, so a small group is never reported as perfectly fair.
    """
    frame = pd.DataFrame(
        {
            "group": pd.Series(np.asarray(groups)).astype(str).to_numpy(dtype=object),
            "y": np.asarray(y).astype(int),
            "flag": np.asarray(flag).astype(int),
        }
    )
    rows = []
    for group, part in frame.groupby("group", sort=True):
        positives = int(part["y"].sum())
        negatives = len(part) - positives
        true_positives = int((part["flag"] * part["y"]).sum())
        false_positives = int((part["flag"] * (1 - part["y"])).sum())
        rows.append(
            {
                "group": str(group),
                "n": len(part),
                "positives": positives,
                "selection_rate": float(part["flag"].mean()),
                "tpr": true_positives / positives if positives else float("nan"),
                "fpr": false_positives / negatives if negatives else float("nan"),
            }
        )
    return pd.DataFrame(rows, columns=["group", "n", "positives", "selection_rate", "tpr", "fpr"])


def fairness_table(
    frame: pd.DataFrame, flag: np.ndarray, attributes: Sequence[str] = AUDIT_COLS
) -> pd.DataFrame:
    """Stack :func:`per_group_metrics` over the audit attributes (race, gender, age band)."""
    parts = []
    for attribute in attributes:
        table = per_group_metrics(frame[TARGET].to_numpy(), flag, frame[attribute].to_numpy())
        table.insert(0, "attribute", attribute)
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def _nan_to_none(value: Any) -> Any:
    """JSON has no NaN: replace non-finite floats by null, recursively."""
    if isinstance(value, dict):
        return {key: _nan_to_none(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_nan_to_none(item) for item in value]
    if isinstance(value, float | np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


# --------------------------------------------------------------------------------------------
# Curves, reference statistics, planning
# --------------------------------------------------------------------------------------------
def gain_curve(y: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative gain: share of readmissions captured when contacting the top-x share by score."""
    y = np.asarray(y).astype(float)
    order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
    captured = np.cumsum(y[order])
    total = captured[-1] if len(captured) else 0.0
    share_contacted = np.r_[0.0, np.arange(1, len(y) + 1) / max(len(y), 1)]
    share_captured = np.r_[0.0, captured / total] if total > 0 else np.zeros(len(y) + 1)
    return share_contacted, share_captured


def reference_stats(
    val_scores: np.ndarray, threshold: float, capacity_share: float, features: Sequence[str]
) -> dict:
    """Serving reference logged with the model: threshold and validation score quantiles.

    The quantiles (every 5%) are the baseline against which live score drift can be judged.
    """
    levels = np.arange(0, 101, 5)
    quantiles = np.quantile(np.asarray(val_scores, dtype=float), levels / 100.0)
    return {
        "threshold": float(threshold),
        "capacity_share": float(capacity_share),
        "val_score_quantiles": {
            str(int(level)): float(value) for level, value in zip(levels, quantiles, strict=True)
        },
        "features": list(features),
    }


def planning_quantities(
    y_val: np.ndarray,
    flag_a: np.ndarray,
    flag_b: np.ndarray,
    p_avoid: float,
    mde_abs: float,
    alpha: float,
    power_mde: float,
    capacity_share: float,
    power_expected: float = 0.80,
) -> dict[str, float | int | str]:
    """Design quantities of the experiment, computed on the validation split only.

    ``rate_k = base * (1 - p_avoid * recall_k)`` is the expected readmission rate of arm k under
    the simulated outcome model. Two sample sizes are reported: the one that detects the
    *expected* effect with 80% power (what the models are likely to deliver) and the one that
    detects the pre-registered minimum detectable effect with the pre-registered power.
    """
    from readmit_ab.stats.power import n_per_arm_two_proportions

    y_val = np.asarray(y_val).astype(int)
    flag_a = np.asarray(flag_a).astype(bool)
    flag_b = np.asarray(flag_b).astype(bool)
    base = float(y_val.mean())
    positives = max(int(y_val.sum()), 1)
    recall_a = float((flag_a & (y_val == 1)).sum() / positives)
    recall_b = float((flag_b & (y_val == 1)).sum() / positives)
    rate_a = base * (1.0 - p_avoid * recall_a)
    rate_b = base * (1.0 - p_avoid * recall_b)
    effect = rate_b - rate_a
    n_expected = (
        float(n_per_arm_two_proportions(rate_a, rate_b, alpha=alpha, power=power_expected))
        if effect != 0.0
        else float("inf")
    )
    n_mde = float(n_per_arm_two_proportions(rate_a, rate_a - mde_abs, alpha=alpha, power=power_mde))
    return {
        "split": "validation",
        "n_val": len(y_val),
        "base_rate": base,
        "p_avoid": float(p_avoid),
        "capacity_share": float(capacity_share),
        "recall_a": recall_a,
        "recall_b": recall_b,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "expected_effect": effect,
        "discordant_share": float((flag_a != flag_b).mean()),
        "alpha": float(alpha),
        "power_expected_effect": float(power_expected),
        "n_per_arm_expected_effect": n_expected,
        "mde_abs": float(mde_abs),
        "power_mde": float(power_mde),
        "n_per_arm_mde": n_mde,
    }


def scored_frame(
    frame: pd.DataFrame,
    score_a: np.ndarray,
    score_b: np.ndarray,
    threshold_a: float,
    threshold_b: float,
) -> pd.DataFrame:
    """Per-patient export used by the offline twin: both scores, both flags, audit attributes."""
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    out = pd.DataFrame(
        {
            ID_COL: frame[ID_COL].astype(str).to_numpy(dtype=object),
            TARGET: frame[TARGET].to_numpy().astype("int64"),
            "score_a": score_a,
            "score_b": score_b,
            "flag_a": (score_a >= threshold_a).astype("int64"),
            "flag_b": (score_b >= threshold_b).astype("int64"),
        }
    )
    for column in AUDIT_COLS:
        out[column] = frame[column].astype(str).to_numpy(dtype=object)
    return out


def render_model_card(template: str, values: Mapping[str, Any]) -> str:
    """Fill ``{{ name }}`` placeholders; unknown placeholders are left untouched (visible)."""

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            return match.group(0)
        value = values[key]
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    return re.sub(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}", replace, template)


def find_model_card() -> Path | None:
    """Locate ``docs/model_card.md`` (env ``MODEL_CARD_PATH``, working directory, repo root)."""
    candidates = [
        Path(os.environ["MODEL_CARD_PATH"]) if os.environ.get("MODEL_CARD_PATH") else None,
        Path.cwd() / "docs" / "model_card.md",
        Path(__file__).resolve().parents[2] / "docs" / "model_card.md",
    ]
    return next((path for path in candidates if path is not None and path.is_file()), None)


# --------------------------------------------------------------------------------------------
# Fit and evaluate (no MLflow)
# --------------------------------------------------------------------------------------------
def positive_scores(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Predicted probability of readmission within 30 days."""
    return np.asarray(model.predict_proba(features)[:, 1], dtype=float)


def fit_and_evaluate(
    splits: Mapping[str, pd.DataFrame], settings: Settings, n_boot: int = N_BOOTSTRAP
) -> dict:
    """Fit A and B on train and compute every offline quantity of spec steps 2-4 and 7.

    Returns a dict with the fitted ``models``, per-split ``scores``, ``thresholds``, the JSON-ready
    ``offline_metrics``, the ``planning`` quantities, ``scored`` export frames, the model-ready
    feature ``frames`` and the ``fairness`` tables.
    """
    frames = {name: frame_for_model(frame) for name, frame in splits.items()}
    targets = {name: frame[TARGET].to_numpy().astype(int) for name, frame in splits.items()}

    models: dict[str, Pipeline] = {"a": build_model_a(settings.seed), "b": build_model_b(settings.seed)}
    for variant, model in models.items():
        started = time.perf_counter()
        model.fit(frames["train"], targets["train"])
        logger.info("fitted model %s in %.1f s", variant, time.perf_counter() - started)

    scores = {v: {s: positive_scores(m, frames[s]) for s in ("val", "test")} for v, m in models.items()}
    thresholds = {v: capacity_threshold(scores[v]["val"], settings.capacity_share) for v in models}
    flags = {v: {s: scores[v][s] >= thresholds[v] for s in ("val", "test")} for v in models}

    metrics = {
        v: {s: classification_metrics(targets[s], scores[v][s], thresholds[v]) for s in ("val", "test")}
        for v in models
    }
    # Validation: the threshold is estimated on the resampled data itself, so it is re-estimated
    # in each resample. Test: the threshold is frozen, exactly as it will be in production.
    bootstrap = {
        "val": bootstrap_ci(
            targets["val"], scores["a"]["val"], flags["a"]["val"], scores["b"]["val"], flags["b"]["val"],
            n_boot=n_boot, seed=settings.seed, alpha=settings.alpha, capacity_share=settings.capacity_share,
        ),
        "test": bootstrap_ci(
            targets["test"], scores["a"]["test"], flags["a"]["test"], scores["b"]["test"], flags["b"]["test"],
            n_boot=n_boot, seed=settings.seed, alpha=settings.alpha,
        ),
    }  # fmt: skip
    gate = offline_gate(bootstrap["val"]["recall_diff"])
    planning = planning_quantities(
        targets["val"], flags["a"]["val"], flags["b"]["val"],
        p_avoid=settings.p_avoid, mde_abs=settings.mde_abs, alpha=settings.alpha,
        power_mde=settings.power, capacity_share=settings.capacity_share,
    )  # fmt: skip
    fairness = {v: fairness_table(splits["test"], flags[v]["test"]) for v in models}

    offline_metrics = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": settings.seed,
        "capacity_share": settings.capacity_share,
        "n_bootstrap": n_boot,
        "ci_level": 1.0 - settings.alpha,
        "rows": {name: len(frame) for name, frame in splits.items()},
        "base_rate": {name: float(target.mean()) for name, target in targets.items()},
        "thresholds": thresholds,
        "models": {
            v: {
                "variant": v,
                "alias": ALIAS_BY_VARIANT[v],
                "algorithm": ALGORITHM_BY_VARIANT[v],
                "features": BASIC_FEATURES if v == "a" else ALL_FEATURES,
                "val": metrics[v]["val"],
                "test": metrics[v]["test"],
            }
            for v in models
        },
        "bootstrap": bootstrap,
        "offline_gate": {
            "rule": "validation recall_at_capacity(B) - recall_at_capacity(A) > 2 * bootstrap SE",
            **gate,
        },
    }
    scored = {
        s: scored_frame(splits[s], scores["a"][s], scores["b"][s], thresholds["a"], thresholds["b"])
        for s in ("val", "test")
    }
    return {
        "models": models,
        "frames": frames,
        "targets": targets,
        "scores": scores,
        "thresholds": thresholds,
        "offline_metrics": _nan_to_none(offline_metrics),
        "planning": _nan_to_none(planning),
        "scored": scored,
        "fairness": fairness,
    }


def write_exports(result: Mapping[str, Any], out_dir: Path) -> None:
    """Write the scored splits and the JSON summaries consumed by the offline studies."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, frame in result["scored"].items():
        frame.to_parquet(out_dir / f"{split}_scored.parquet", index=False)
    (out_dir / "offline_metrics.json").write_text(
        json.dumps(result["offline_metrics"], indent=2), encoding="utf-8"
    )
    (out_dir / "planning.json").write_text(json.dumps(result["planning"], indent=2), encoding="utf-8")


# --------------------------------------------------------------------------------------------
# MLflow (lazy imports)
# --------------------------------------------------------------------------------------------
def plot_roc_gain(y: np.ndarray, scores: np.ndarray, variant: str, capacity_share: float, path: Path) -> Path:
    """Save the ROC curve and the cumulative gain curve (with the capacity line) of one model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color = _COLOR_BY_VARIANT[variant]
    false_positive_rate, true_positive_rate, _ = roc_curve(y, scores)
    auc = roc_auc_score(y, scores)
    contacted, captured = gain_curve(y, scores)
    at_capacity = float(np.interp(capacity_share, contacted, captured))

    style = {"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25}
    with plt.rc_context(style):
        fig, (ax_roc, ax_gain) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
        ax_roc.plot(
            false_positive_rate,
            true_positive_rate,
            color=color,
            lw=2,
            label=f"model {variant.upper()} (AUC {auc:.3f})",
        )
        ax_roc.plot([0, 1], [0, 1], color=_COLOR_INK, lw=1, ls=":", label="chance")
        ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test split)")
        ax_roc.legend(loc="lower right", frameon=False)

        ax_gain.plot(contacted * 100, captured * 100, color=color, lw=2, label=f"model {variant.upper()}")
        ax_gain.plot([0, 100], [0, 100], color=_COLOR_INK, lw=1, ls=":", label="random calls")
        ax_gain.axvline(
            capacity_share * 100, color=_COLOR_ACCENT, lw=1.5, ls="--", label=f"capacity {capacity_share:.0%}"
        )
        ax_gain.scatter([capacity_share * 100], [at_capacity * 100], color=_COLOR_ACCENT, zorder=3)
        ax_gain.set(
            xlabel="Patients contacted, ranked by score (%)",
            ylabel="Readmissions captured (%)",
            title=f"Calling the top {capacity_share:.0%} reaches {at_capacity:.0%} of readmissions",
        )
        ax_gain.legend(loc="lower right", frameon=False)
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
    return path


def _log_sklearn_model(mlflow: Any, model: Pipeline, input_example: pd.DataFrame, signature: Any) -> Any:
    """Log the pipeline under the name "model" (``name=`` in MLflow 3, ``artifact_path=`` before).

    The serialisation format is pinned to cloudpickle. Recent MLflow releases default to skops,
    which refuses the challenger (the tree predictors of HistGradientBoosting are not on its list
    of trusted types), so the default would register the champion and then fail on B. Pickle is
    acceptable here because the registry is written and read only by this project's own image.
    """
    options = {"input_example": input_example, "signature": signature, "serialization_format": "cloudpickle"}
    try:
        return mlflow.sklearn.log_model(model, name="model", **options)
    except TypeError:
        return mlflow.sklearn.log_model(model, artifact_path="model", **options)


def _set_experiment_with_retry(mlflow: Any, name: str, attempts: int = 20, delay_s: float = 3.0) -> None:
    """Select the experiment, waiting for the tracking server to accept connections."""
    for attempt in range(1, attempts + 1):
        try:
            mlflow.set_experiment(name)
            return
        except Exception as error:
            if attempt == attempts:
                raise
            logger.warning("tracking server not ready (%s); retry %d/%d", error, attempt, attempts)
            time.sleep(delay_s)


def log_and_register(result: Mapping[str, Any], settings: Settings) -> dict[str, str]:
    """Log one run per model, register both, then move the champion / challenger aliases.

    A is logged first so that on a fresh registry A is version 1 and B version 2. Returns the
    registered version of each variant.
    """
    import mlflow
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    _set_experiment_with_retry(mlflow, MLFLOW_EXPERIMENT)
    client = MlflowClient()
    git_commit = os.environ.get("GIT_COMMIT", "")
    offline = result["offline_metrics"]
    gate_label = "pass" if offline["offline_gate"]["passed"] else "fail"
    card_path = find_model_card()
    versions: dict[str, str] = {}

    for variant in ("a", "b"):
        model: Pipeline = result["models"][variant]
        threshold = float(result["thresholds"][variant])
        metrics = offline["models"][variant]
        with mlflow.start_run(run_name=f"model-{variant}-{ALGORITHM_BY_VARIANT[variant]}") as run:
            mlflow.set_tags({"variant": variant, "alias": ALIAS_BY_VARIANT[variant]})
            if git_commit:
                mlflow.set_tag("git_commit", git_commit)
            estimator_params = {
                key: value
                for key, value in model.named_steps["classifier"].get_params().items()
                if isinstance(value, int | float | str | bool) or value is None
            }
            mlflow.log_params(
                {
                    "variant": variant,
                    "algorithm": ALGORITHM_BY_VARIANT[variant],
                    "seed": settings.seed,
                    "capacity_share": settings.capacity_share,
                    "n_features": len(metrics["features"]),
                    "n_train": offline["rows"]["train"],
                    **{f"clf__{key}": value for key, value in estimator_params.items()},
                }
            )
            logged: dict[str, float] = {"threshold": threshold}
            for split in ("val", "test"):
                logged.update({f"{split}_{k}": v for k, v in metrics[split].items() if v is not None})
                for metric in ("auc", "recall"):
                    summary = offline["bootstrap"][split][f"{metric}_{variant}"]
                    logged.update(
                        {
                            f"{split}_{metric}_{k}": v
                            for k, v in summary.items()
                            if k != "estimate" and v is not None
                        }
                    )
            if variant == "b":
                for split in ("val", "test"):
                    for metric in ("auc", "recall"):
                        summary = offline["bootstrap"][split][f"{metric}_diff"]
                        logged.update(
                            {f"{split}_{metric}_diff_{k}": v for k, v in summary.items() if v is not None}
                        )
                logged["offline_gate_passed"] = float(offline["offline_gate"]["passed"])
                logged.update(
                    {
                        f"planning_{k}": float(v)
                        for k, v in result["planning"].items()
                        if isinstance(v, int | float)
                    }
                )
            mlflow.log_metrics(logged)

            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                reference = reference_stats(
                    result["scores"][variant]["val"], threshold, settings.capacity_share, metrics["features"]
                )
                (tmp_dir / "reference.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
                fairness: pd.DataFrame = result["fairness"][variant]
                fairness.to_csv(tmp_dir / "fairness.csv", index=False)
                (tmp_dir / "fairness.json").write_text(
                    json.dumps(_nan_to_none(fairness.to_dict(orient="records")), indent=2), encoding="utf-8"
                )
                plot_roc_gain(
                    result["targets"]["test"], result["scores"][variant]["test"], variant,
                    settings.capacity_share, tmp_dir / "roc_gain.png",
                )  # fmt: skip
                if variant == "b":
                    (tmp_dir / "planning.json").write_text(
                        json.dumps(result["planning"], indent=2), encoding="utf-8"
                    )
                if card_path is not None:
                    values = {
                        "model_name": settings.model_name, "variant": variant, "alias": ALIAS_BY_VARIANT[variant],
                        "algorithm": ALGORITHM_BY_VARIANT[variant], "threshold": threshold,
                        "capacity_share": settings.capacity_share, "git_commit": git_commit or "unknown",
                        "date": offline["generated_at"], "offline_gate": gate_label,
                        **{k: v for k, v in logged.items() if k != "threshold"},
                    }  # fmt: skip
                    rendered = render_model_card(card_path.read_text(encoding="utf-8"), values)
                    (tmp_dir / "model_card.md").write_text(rendered, encoding="utf-8")
                mlflow.log_artifacts(str(tmp_dir))

            example = result["frames"]["train"].head(5)
            signature = infer_signature(example, positive_scores(model, example))
            model_info = _log_sklearn_model(mlflow, model, example, signature)
            version = str(mlflow.register_model(model_info.model_uri, settings.model_name).version)
            logger.info("run %s: registered %s v%s", run.info.run_id, settings.model_name, version)

        tags = {
            "threshold": repr(threshold),
            "variant": variant,
            "algorithm": ALGORITHM_BY_VARIANT[variant],
            "val_auc": f"{metrics['val']['roc_auc']:.6f}",
            "test_auc": f"{metrics['test']['roc_auc']:.6f}",
            "val_recall_at_capacity": f"{metrics['val']['recall_at_capacity']:.6f}",
        }
        if variant == "b":
            tags["offline_gate"] = gate_label
        if git_commit:
            tags["git_commit"] = git_commit
        for key, value in tags.items():
            client.set_model_version_tag(settings.model_name, version, key, value)
        versions[variant] = version

    # The aliases move only once BOTH versions are registered and tagged: a failure while logging
    # B must not leave a new champion paired with the previous challenger, whose threshold and
    # offline comparison belong to a different training run.
    for variant, version in versions.items():
        client.set_registered_model_alias(settings.model_name, ALIAS_BY_VARIANT[variant], version)
    return versions


def run(settings: Settings | None = None, n_boot: int = N_BOOTSTRAP, register: bool = True) -> dict:
    """Full training job: prepare data if needed, fit, evaluate, export, log and register."""
    settings = settings or get_settings()
    if not processed_ready(settings.data_dir):
        prepare(settings.data_dir, settings.seed)
    result = fit_and_evaluate(load_splits(settings.data_dir), settings, n_boot=n_boot)
    write_exports(result, processed_dir(settings.data_dir))
    versions = log_and_register(result, settings) if register else {}
    return {
        "versions": versions,
        "thresholds": result["thresholds"],
        "offline_gate": result["offline_metrics"]["offline_gate"],
        "planning": result["planning"],
        "test": {v: result["offline_metrics"]["models"][v]["test"] for v in ("a", "b")},
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``python -m readmit_ab.train [--n-boot N] [--no-register]``."""
    parser = argparse.ArgumentParser(description="Train, evaluate and register models A and B.")
    parser.add_argument("--n-boot", type=int, default=N_BOOTSTRAP, help="bootstrap resamples")
    parser.add_argument("--no-register", action="store_true", help="skip MLflow logging and registration")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = run(n_boot=args.n_boot, register=not args.no_register)
    print(json.dumps(_nan_to_none(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
