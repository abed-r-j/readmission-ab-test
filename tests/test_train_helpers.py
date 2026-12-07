"""Tests of the pure training helpers (no MLflow, no parquet)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from readmit_ab import train
from readmit_ab.config import Settings
from readmit_ab.data import split_by_patient
from readmit_ab.train import (
    bootstrap_ci,
    capacity_threshold,
    classification_metrics,
    fairness_table,
    gain_curve,
    offline_gate,
    per_group_metrics,
    precision_at_threshold,
    recall_at_threshold,
    reference_stats,
    render_model_card,
    scored_frame,
)


def _simulated_scores(n: int = 1500, seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Outcome plus a weak score (A) and a stronger one (B)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    score_a = 0.4 * y + rng.normal(size=n)
    score_b = 1.2 * y + rng.normal(size=n)
    return y, score_a, score_b


def test_recall_and_precision_at_threshold() -> None:
    y = np.array([1, 1, 0, 0, 1, 0])
    scores = np.array([0.9, 0.2, 0.8, 0.1, 0.5, 0.5])
    assert recall_at_threshold(y, scores, 0.5) == pytest.approx(2 / 3)  # >= is inclusive
    assert precision_at_threshold(y, scores, 0.5) == pytest.approx(2 / 4)
    assert recall_at_threshold(y, scores, 0.0) == 1.0
    assert recall_at_threshold(y, scores, 2.0) == 0.0
    assert np.isnan(precision_at_threshold(y, scores, 2.0))
    assert np.isnan(recall_at_threshold(np.zeros(4), np.arange(4.0), 1.0))


def test_capacity_threshold_flags_the_capacity_share() -> None:
    rng = np.random.default_rng(0)
    scores = rng.random(10_000)
    threshold = capacity_threshold(scores, 0.15)
    assert threshold == pytest.approx(np.quantile(scores, 0.85))
    assert (scores >= threshold).mean() == pytest.approx(0.15, abs=1e-3)


def test_classification_metrics_keys_and_values() -> None:
    y, _, score_b = _simulated_scores()
    proba = 1.0 / (1.0 + np.exp(-score_b))
    threshold = capacity_threshold(proba, 0.15)
    metrics = classification_metrics(y, proba, threshold)
    assert set(metrics) == {
        "roc_auc", "average_precision", "brier", "recall_at_capacity", "precision_at_capacity", "flag_rate",
    }  # fmt: skip
    assert metrics["roc_auc"] == pytest.approx(roc_auc_score(y, proba))
    assert metrics["flag_rate"] == pytest.approx(0.15, abs=2e-3)
    assert metrics["recall_at_capacity"] == pytest.approx(recall_at_threshold(y, proba, threshold))
    # Bayes: precision * flag_rate = recall * base rate.
    assert metrics["precision_at_capacity"] * metrics["flag_rate"] == pytest.approx(
        metrics["recall_at_capacity"] * y.mean()
    )


def test_bootstrap_point_estimates_match_sklearn_including_ties() -> None:
    y, score_a, score_b = _simulated_scores()
    score_a = np.round(score_a, 1)  # heavy ties: the weighted AUC must use mid-ranks
    flag_a = score_a >= capacity_threshold(score_a, 0.15)
    flag_b = score_b >= capacity_threshold(score_b, 0.15)
    result = bootstrap_ci(y, score_a, flag_a, score_b, flag_b, n_boot=300, seed=7)

    assert set(result) == {"auc_a", "auc_b", "auc_diff", "recall_a", "recall_b", "recall_diff"}
    assert result["auc_a"]["estimate"] == pytest.approx(roc_auc_score(y, score_a), abs=1e-12)
    assert result["auc_b"]["estimate"] == pytest.approx(roc_auc_score(y, score_b), abs=1e-12)
    assert result["recall_a"]["estimate"] == pytest.approx(flag_a[y == 1].mean())
    assert result["recall_diff"]["estimate"] == pytest.approx(flag_b[y == 1].mean() - flag_a[y == 1].mean())
    for summary in result.values():
        assert set(summary) == {"estimate", "se", "ci_low", "ci_high"}
        assert summary["se"] > 0
        assert summary["ci_low"] <= summary["estimate"] <= summary["ci_high"]


def test_bootstrap_matches_explicit_resampling() -> None:
    """The count-based vectorised bootstrap must agree with naive index resampling."""
    y, score_a, score_b = _simulated_scores(n=800, seed=3)
    flag_a = score_a >= capacity_threshold(score_a, 0.15)
    flag_b = score_b >= capacity_threshold(score_b, 0.15)
    fast = bootstrap_ci(y, score_a, flag_a, score_b, flag_b, n_boot=1500, seed=11)

    rng = np.random.default_rng(5)
    aucs, recalls = [], []
    for _ in range(1500):
        idx = rng.integers(0, len(y), len(y))
        aucs.append(roc_auc_score(y[idx], score_b[idx]) - roc_auc_score(y[idx], score_a[idx]))
        recalls.append(flag_b[idx][y[idx] == 1].mean())
    assert fast["auc_diff"]["se"] == pytest.approx(np.std(aucs, ddof=1), rel=0.12)
    assert fast["recall_b"]["se"] == pytest.approx(np.std(recalls, ddof=1), rel=0.12)
    # Analytic check: recall with a frozen threshold is a binomial proportion over the positives.
    p = flag_b[y == 1].mean()
    assert fast["recall_b"]["se"] == pytest.approx(np.sqrt(p * (1 - p) / y.sum()), rel=0.12)


def test_bootstrap_is_seeded_and_paired() -> None:
    y, score_a, score_b = _simulated_scores()
    flag_a = score_a >= capacity_threshold(score_a, 0.15)
    flag_b = score_b >= capacity_threshold(score_b, 0.15)
    first = bootstrap_ci(y, score_a, flag_a, score_b, flag_b, n_boot=400, seed=1)
    assert first == bootstrap_ci(y, score_a, flag_a, score_b, flag_b, n_boot=400, seed=1)
    assert first != bootstrap_ci(y, score_a, flag_a, score_b, flag_b, n_boot=400, seed=2)

    # A model compared with itself has exactly zero difference in every resample.
    same = bootstrap_ci(y, score_b, flag_b, score_b, flag_b, n_boot=200, seed=1)
    assert same["auc_diff"] == {"estimate": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    # Pairing: the SE of the difference is below the independent-samples SE.
    assert first["auc_diff"]["se"] < np.hypot(first["auc_a"]["se"], first["auc_b"]["se"])


def test_bootstrap_with_reestimated_threshold() -> None:
    y, score_a, score_b = _simulated_scores(n=4000, seed=9)
    flag_a = score_a >= capacity_threshold(score_a, 0.15)
    flag_b = score_b >= capacity_threshold(score_b, 0.15)
    frozen = bootstrap_ci(y, score_a, flag_a, score_b, flag_b, n_boot=500, seed=3)
    refit = bootstrap_ci(y, score_a, flag_a, score_b, flag_b, n_boot=500, seed=3, capacity_share=0.15)
    # Same quantity on the full sample (up to the quantile interpolation convention) ...
    assert refit["recall_b"]["estimate"] == pytest.approx(frozen["recall_b"]["estimate"], abs=0.01)
    assert refit["recall_a"]["estimate"] == pytest.approx(frozen["recall_a"]["estimate"], abs=0.01)
    # ... same AUC replicates, and a finite, comparable uncertainty.
    assert refit["auc_diff"] == frozen["auc_diff"]
    assert 0.5 * frozen["recall_b"]["se"] < refit["recall_b"]["se"] < 2.0 * frozen["recall_b"]["se"]


def test_bootstrap_rejects_bad_input() -> None:
    y, score_a, score_b = _simulated_scores(n=50)
    flags = np.zeros(50, dtype=bool)
    with pytest.raises(ValueError, match="same length"):
        bootstrap_ci(y, score_a[:-1], flags, score_b, flags)
    with pytest.raises(ValueError, match="positive and one negative"):
        bootstrap_ci(np.zeros(50), score_a, flags, score_b, flags)


def test_offline_gate_rule() -> None:
    assert offline_gate({"estimate": 0.10, "se": 0.04})["passed"] is True
    assert offline_gate({"estimate": 0.08, "se": 0.04})["passed"] is False  # strict inequality
    assert offline_gate({"estimate": -0.2, "se": 0.04})["passed"] is False
    assert offline_gate({"estimate": 0.5, "se": float("nan")})["passed"] is False
    assert offline_gate({"estimate": 0.10, "se": 0.04})["threshold"] == pytest.approx(0.08)


def test_per_group_metrics_hand_computed() -> None:
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    flag = np.array([1, 0, 1, 0, 1, 0, 0, 1])
    groups = np.array(["x", "x", "x", "x", "z", "z", "w", "w"])
    table = per_group_metrics(y, flag, groups).set_index("group")
    assert list(table.columns) == ["n", "positives", "selection_rate", "tpr", "fpr"]
    assert table.index.tolist() == ["w", "x", "z"]
    assert table.loc["x"].tolist() == [4, 2, 0.5, 0.5, 0.5]
    assert table.loc["z"].tolist() == [2, 1, 0.5, 1.0, 0.0]
    assert table.loc["w", "selection_rate"] == 0.5
    assert np.isnan(table.loc["w", "tpr"]), "a group without positives has no TPR"
    assert table.loc["w", "fpr"] == 0.5
    assert int(table["n"].sum()) == len(y)


def test_fairness_table_covers_audit_attributes(clean_small: pd.DataFrame) -> None:
    flag = (np.arange(len(clean_small)) % 4 == 0).astype(int)
    table = fairness_table(clean_small, flag)
    assert list(table.columns) == ["attribute", "group", "n", "positives", "selection_rate", "tpr", "fpr"]
    assert table["attribute"].unique().tolist() == ["race", "gender", "age"]
    for _, part in table.groupby("attribute"):
        assert int(part["n"].sum()) == len(clean_small)
        assert int(part["positives"].sum()) == int(clean_small["y"].sum())
    json.dumps(train._nan_to_none(table.to_dict(orient="records")), allow_nan=False)


def test_gain_curve() -> None:
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8])
    contacted, captured = gain_curve(y, scores)
    assert contacted.tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert captured.tolist() == [0.0, 0.5, 1.0, 1.0, 1.0]


def test_reference_stats() -> None:
    scores = np.linspace(0, 1, 101)
    reference = reference_stats(scores, 0.85, 0.15, ["age", "gender"])
    assert reference["threshold"] == 0.85
    assert reference["capacity_share"] == 0.15
    assert reference["features"] == ["age", "gender"]
    assert list(reference["val_score_quantiles"]) == [str(level) for level in range(0, 101, 5)]
    assert reference["val_score_quantiles"]["85"] == pytest.approx(0.85)
    json.dumps(reference, allow_nan=False)


def test_scored_frame_schema(clean_small: pd.DataFrame) -> None:
    n = len(clean_small)
    score_a = np.linspace(0, 1, n)
    score_b = score_a[::-1].copy()
    scored = scored_frame(clean_small, score_a, score_b, 0.85, 0.5)
    assert list(scored.columns) == [
        "patient_nbr", "y", "score_a", "score_b", "flag_a", "flag_b", "race", "gender", "age",
    ]  # fmt: skip
    assert scored["flag_a"].tolist() == (score_a >= 0.85).astype(int).tolist()
    assert scored["flag_b"].mean() == pytest.approx((score_b >= 0.5).mean())
    assert all(isinstance(value, str) for value in scored["patient_nbr"])


def test_render_model_card() -> None:
    template = "AUC {{ test_roc_auc }} for {{variant}}; cost $15,200; {{ unknown_key }}"
    rendered = render_model_card(template, {"test_roc_auc": 0.65612, "variant": "b"})
    assert rendered == "AUC 0.6561 for b; cost $15,200; {{ unknown_key }}"


def test_nan_to_none_makes_strict_json() -> None:
    payload = {
        "a": float("nan"),
        "b": [np.float64(1.5), np.int64(2), np.bool_(True)],
        "c": {"d": float("inf")},
    }
    assert train._nan_to_none(payload) == {"a": None, "b": [1.5, 2, True], "c": {"d": None}}


class _FakeSklearnFlavor:
    """Stand-in for ``mlflow.sklearn`` that records how ``log_model`` was called."""

    def __init__(self, accepts_name: bool) -> None:
        self.accepts_name = accepts_name
        self.calls: list[dict] = []

    def log_model(self, model: object, **kwargs: object) -> str:
        if "name" in kwargs and not self.accepts_name:
            raise TypeError("log_model() got an unexpected keyword argument 'name'")
        self.calls.append(kwargs)
        return "model-info"


@pytest.mark.parametrize(("accepts_name", "location_key"), [(True, "name"), (False, "artifact_path")])
def test_model_is_logged_with_cloudpickle(accepts_name: bool, location_key: str) -> None:
    """skops (the default of recent MLflow) rejects HistGradientBoosting: the format is pinned."""

    class _FakeMlflow:
        sklearn = _FakeSklearnFlavor(accepts_name)

    assert train._log_sklearn_model(_FakeMlflow, object(), pd.DataFrame({"x": [1.0]}), None) == "model-info"
    (call,) = _FakeMlflow.sklearn.calls
    assert call[location_key] == "model"
    assert call["serialization_format"] == "cloudpickle"


def test_planning_quantities() -> None:
    power = pytest.importorskip("readmit_ab.stats.power")
    y = np.r_[np.ones(100), np.zeros(900)].astype(int)
    flag_a = np.zeros(1000, dtype=bool)
    flag_b = np.zeros(1000, dtype=bool)
    flag_a[:20] = True  # recall 0.20
    flag_a[100:230] = True
    flag_b[:40] = True  # recall 0.40
    flag_b[300:410] = True
    plan = train.planning_quantities(
        y, flag_a, flag_b, p_avoid=0.30, mde_abs=0.003, alpha=0.05, power_mde=0.90, capacity_share=0.15
    )
    assert plan["split"] == "validation"
    assert plan["base_rate"] == pytest.approx(0.10)
    assert (plan["recall_a"], plan["recall_b"]) == pytest.approx((0.20, 0.40))
    assert plan["rate_a"] == pytest.approx(0.10 * (1 - 0.3 * 0.2))
    assert plan["rate_b"] == pytest.approx(0.10 * (1 - 0.3 * 0.4))
    assert plan["expected_effect"] == pytest.approx(-0.006)
    assert plan["discordant_share"] == pytest.approx((flag_a != flag_b).mean())
    assert plan["n_per_arm_expected_effect"] == pytest.approx(
        power.n_per_arm_two_proportions(plan["rate_a"], plan["rate_b"], alpha=0.05, power=0.80)
    )
    assert plan["n_per_arm_mde"] == pytest.approx(
        power.n_per_arm_two_proportions(plan["rate_a"], plan["rate_a"] - 0.003, alpha=0.05, power=0.90)
    )
    assert plan["n_per_arm_mde"] > plan["n_per_arm_expected_effect"]


def test_fit_and_evaluate_end_to_end() -> None:
    """Whole offline job on synthetic data: thresholds, metrics, gate, planning and exports."""
    pytest.importorskip("readmit_ab.stats.power")
    from conftest import make_raw
    from readmit_ab.data import clean

    cleaned = clean(make_raw(n_rows=2600, n_patients=2400, seed=4))
    splits = split_by_patient(cleaned, seed=42)
    settings = Settings(seed=42)
    result = train.fit_and_evaluate(splits, settings, n_boot=200)

    for variant in ("a", "b"):
        val_scores = result["scores"][variant]["val"]
        assert result["thresholds"][variant] == pytest.approx(np.quantile(val_scores, 0.85))
        assert result["offline_metrics"]["models"][variant]["val"]["flag_rate"] == pytest.approx(
            0.15, abs=0.01
        )
        assert list(result["fairness"][variant]["attribute"].unique()) == ["race", "gender", "age"]
    offline = result["offline_metrics"]
    assert set(offline["bootstrap"]) == {"val", "test"}
    assert offline["offline_gate"]["passed"] in (True, False)
    assert offline["models"]["b"]["test"]["roc_auc"] > 0.6, "B sees number_inpatient, which drives the target"
    assert offline["rows"] == {name: len(frame) for name, frame in splits.items()}
    json.dumps(offline, allow_nan=False)
    json.dumps(result["planning"], allow_nan=False)

    scored = result["scored"]["test"]
    assert len(scored) == len(splits["test"])
    assert scored["patient_nbr"].tolist() == splits["test"]["patient_nbr"].tolist()
    assert scored["flag_b"].tolist() == (scored["score_b"] >= result["thresholds"]["b"]).astype(int).tolist()
    assert result["planning"]["discordant_share"] == pytest.approx(
        (result["scored"]["val"]["flag_a"] != result["scored"]["val"]["flag_b"]).mean()
    )
