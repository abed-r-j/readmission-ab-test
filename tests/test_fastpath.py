"""Fast scoring path: exact agreement with the fitted pipeline, and safe fallbacks."""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pytest
from prometheus_client import REGISTRY
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from readmit_ab.config import Settings
from readmit_ab.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PatientRecord,
    build_model_a,
    build_model_b,
    records_to_frame,
)
from readmit_ab.serving import fastpath, variant

CATEGORY_VALUES = ["No", "Steady", "Up", "Down", "missing"]
THRESHOLD = 0.12


def make_records(n: int, seed: int, *, unseen: bool = False) -> list[dict[str, Any]]:
    """Random records; with ``unseen`` some categorical fields hold values absent from training."""
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(n):
        payload: dict[str, Any] = {
            name: CATEGORY_VALUES[int(rng.integers(len(CATEGORY_VALUES)))] for name in CATEGORICAL_FEATURES
        }
        payload.update({name: float(rng.integers(0, 30)) for name in NUMERIC_FEATURES})
        if unseen:
            for name in CATEGORICAL_FEATURES:
                if rng.random() < 0.3:
                    payload[name] = str(rng.choice(["never-seen", "", "Missing", "?"]))
        records.append(payload)
    return records


def fit(builder: Any) -> Pipeline:
    records = make_records(600, seed=1)
    frame = records_to_frame(records)
    logit = (
        -2.0
        + 0.15 * frame["number_inpatient"]
        + 0.8 * (frame["insulin"] == "Up")
        - 0.5 * (frame["age"] == "No")
    )
    target = (np.random.default_rng(2).random(len(frame)) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return builder(0).fit(frame, target)


@pytest.fixture(scope="module")
def challenger() -> Pipeline:
    return fit(build_model_b)


@pytest.fixture(scope="module")
def champion() -> Pipeline:
    return fit(build_model_a)


@pytest.fixture(params=["champion", "challenger"])
def model(request: pytest.FixtureRequest) -> Pipeline:
    return request.getfixturevalue(request.param)


def reference(model: Pipeline, records: list[Any]) -> np.ndarray:
    return np.asarray(model.predict_proba(records_to_frame(records)), dtype=float)[:, 1]


def assert_same_scores(fast: np.ndarray, expected: np.ndarray) -> None:
    assert fast.shape == expected.shape
    assert np.allclose(fast, expected, rtol=0.0, atol=fastpath.ATOL)
    assert np.array_equal(fast >= THRESHOLD, expected >= THRESHOLD)


def test_both_project_pipelines_are_recognised(champion: Pipeline, challenger: Pipeline) -> None:
    assert fastpath.compile_scorer(champion).kind == "onehot+scale->LogisticRegression"
    compiled = fastpath.compile_scorer(challenger)
    assert compiled.calls_trees_directly
    assert compiled.kind.startswith("ordinal+passthrough->HistGradientBoostingClassifier")


@pytest.mark.parametrize("unseen", [False, True])
def test_batch_scores_equal_the_pipeline(model: Pipeline, unseen: bool) -> None:
    records = make_records(300, seed=3, unseen=unseen)
    scorer = fastpath.compile_scorer(model)
    assert scorer is not None
    assert_same_scores(scorer(records), reference(model, records))


def test_single_rows_equal_the_pipeline_and_the_batch(model: Pipeline) -> None:
    records = make_records(12, seed=4, unseen=True)
    scorer = fastpath.compile_scorer(model)
    assert scorer is not None
    singles = np.concatenate([scorer([record]) for record in records])
    assert_same_scores(singles, reference(model, records))
    # Not bit for bit: the linear model's matrix product may round differently per batch shape.
    assert_same_scores(singles, scorer(records))


def test_validated_models_and_plain_dicts_score_alike(model: Pipeline) -> None:
    records = make_records(20, seed=5, unseen=True)
    scorer = fastpath.compile_scorer(model)
    assert scorer is not None
    assert np.array_equal(scorer([PatientRecord(**r) for r in records]), scorer(records))


def test_a_category_unknown_everywhere_is_scored_like_the_pipeline(model: Pipeline) -> None:
    record = dict.fromkeys(CATEGORICAL_FEATURES, "never-seen") | dict.fromkeys(NUMERIC_FEATURES, 3.0)
    scorer = fastpath.compile_scorer(model)
    assert scorer is not None
    assert_same_scores(scorer([record]), reference(model, [record]))


def test_missing_numeric_value_is_scored_like_the_challenger_pipeline(challenger: Pipeline) -> None:
    records = make_records(40, seed=6, unseen=True)
    for i, record in enumerate(records):
        record[NUMERIC_FEATURES[i % len(NUMERIC_FEATURES)]] = float("nan")
    scorer = fastpath.compile_scorer(challenger)
    assert scorer is not None
    assert_same_scores(scorer(records), reference(challenger, records))


def test_missing_numeric_value_is_refused_by_both_champion_paths(champion: Pipeline) -> None:
    record = make_records(1, seed=7)[0] | {"num_medications": float("nan")}
    scorer = fastpath.compile_scorer(champion)
    assert scorer is not None
    with pytest.raises(ValueError):
        reference(champion, [record])
    with pytest.raises(ValueError):
        scorer([record])


def test_challenger_through_public_predict_proba_equals_the_pipeline(challenger: Pipeline) -> None:
    """The fallback candidate: same matrix, but handed to the classifier's own predict_proba."""
    records = make_records(200, seed=15, unseen=True)
    for i in range(0, len(records), 5):
        records[i][NUMERIC_FEATURES[i % len(NUMERIC_FEATURES)]] = float("nan")
    compiled = fastpath.compile_scorer(challenger)
    assert compiled is not None
    public = compiled.through_predict_proba()
    assert not public.calls_trees_directly
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # in particular: no "X does not have valid feature names"
        scores = public(records)
        direct = compiled(records)
    assert_same_scores(scores, reference(challenger, records))
    assert np.array_equal(direct, reference(challenger, records)), "the trees must see identical inputs"


def test_wrong_direct_tree_evaluation_is_replaced_by_predict_proba(
    challenger: Pipeline, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def wrong(_: Any) -> Any:
        return lambda features: np.full((features.shape[0], 2), 0.5)

    monkeypatch.setattr(fastpath, "_compile_direct_trees", wrong)
    with caplog.at_level(logging.WARNING, logger="readmit_ab.fastpath"):
        scorer = fastpath.checked_scorer(challenger, THRESHOLD)
    assert scorer is not None and not scorer.calls_trees_directly
    assert "self-check failed" in caplog.text
    records = make_records(20, seed=16, unseen=True)
    assert_same_scores(scorer(records), reference(challenger, records))


def test_direct_tree_evaluation_needs_the_expected_private_layout() -> None:
    assert fastpath._compile_direct_trees(object()) is None


def test_the_self_check_passes_on_the_project_pipelines(model: Pipeline) -> None:
    scorer = fastpath.checked_scorer(model, THRESHOLD)
    assert scorer is not None
    finite, with_nan = fastpath.probe_records(scorer)
    used = {
        name: table
        for block in scorer.blocks
        for name, table in zip(block.columns, block.tables, strict=False)
    }
    for name, table in used.items():
        seen = {getattr(record, name) for record in finite}
        assert set(table) <= seen, f"probe misses known categories of {name}"
        assert seen - set(table), f"probe has no unseen category for {name}"
    assert all(any(np.isnan(getattr(r, name)) for name in NUMERIC_FEATURES) for r in with_nan)


class NotAPipeline:
    def predict_proba(self, frame: Any) -> np.ndarray:
        proba = np.asarray(frame["number_inpatient"], dtype=float) / 100.0
        return np.column_stack([1.0 - proba, proba])


def test_unknown_model_types_have_no_fast_path() -> None:
    assert fastpath.compile_scorer(NotAPipeline()) is None
    assert fastpath.compile_scorer(variant.DeterministicFakeModel("b")) is None
    assert fastpath.compile_scorer(build_model_b(0)) is None  # recognised structure, but not fitted
    assert fastpath.checked_scorer(NotAPipeline(), THRESHOLD) is None


def test_an_unusual_encoder_option_is_left_to_the_generic_path(challenger: Pipeline) -> None:
    encoder = challenger.named_steps["preprocess"].named_transformers_["cat"]
    original = encoder.handle_unknown
    encoder.handle_unknown = "error"
    try:
        assert fastpath.compile_scorer(challenger) is None
    finally:
        encoder.handle_unknown = original


def test_self_check_rejects_a_scorer_that_disagrees(challenger: Pipeline) -> None:
    scorer = fastpath.compile_scorer(challenger)
    assert scorer is not None
    records = make_records(50, seed=9)
    assert fastpath.self_check(challenger, scorer, THRESHOLD, records)
    assert not fastpath.self_check(challenger, lambda r: scorer(r) + 1e-9, THRESHOLD, records)
    assert not fastpath.self_check(challenger, lambda r: scorer(r)[::-1], THRESHOLD, records)
    assert not fastpath.self_check(challenger, lambda r: scorer(r)[:-1], THRESHOLD, records)


def test_self_check_rejects_a_flag_flip_inside_the_tolerance(challenger: Pipeline) -> None:
    scorer = fastpath.compile_scorer(challenger)
    assert scorer is not None
    records = make_records(5, seed=10)
    cutoff = float(reference(challenger, records)[0])  # a score exactly on the threshold
    assert fastpath.self_check(challenger, scorer, cutoff, records)
    assert not fastpath.self_check(challenger, lambda r: scorer(r) - 1e-14, cutoff, records)


def test_failed_self_check_falls_back_to_the_generic_path(
    challenger: Pipeline, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(fastpath, "self_check", lambda *args, **kwargs: False)
    with caplog.at_level(logging.WARNING, logger="readmit_ab.fastpath"):
        assert fastpath.checked_scorer(challenger, THRESHOLD) is None
    assert "self-check failed" in caplog.text


def test_crashing_self_check_falls_back_to_the_generic_path(
    challenger: Pipeline, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def crash(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("probe exploded")

    monkeypatch.setattr(fastpath, "self_check", crash)
    with caplog.at_level(logging.WARNING, logger="readmit_ab.fastpath"):
        assert fastpath.checked_scorer(challenger, THRESHOLD) is None
    assert "probe exploded" in caplog.text


def scores_or_error(score: Any) -> Any:
    try:
        return score()
    except Exception as exc:
        return type(exc)


@pytest.fixture(scope="module")
def scaled_booster() -> Pipeline:
    """A booster behind a scaler: the scaler refuses an infinite value that the trees would score."""
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    categorical = list(range(len(NUMERIC_FEATURES), len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)))
    classifier = HistGradientBoostingClassifier(max_iter=20, categorical_features=categorical, random_state=0)
    frame = records_to_frame(make_records(400, seed=1))
    target = (np.random.default_rng(2).random(len(frame)) < 0.3).astype(int)
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)]).fit(frame, target)


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_infinite_numeric_value_is_treated_like_the_pipeline(model: Pipeline, value: float) -> None:
    scorer = fastpath.compile_scorer(model)
    assert scorer is not None
    for name in NUMERIC_FEATURES:
        records = make_records(3, seed=17, unseen=True)
        records[1][name] = value
        expected = scores_or_error(lambda records=records: reference(model, records))
        got = scores_or_error(lambda records=records: scorer(records))
        if isinstance(expected, type):
            assert got is expected, f"the pipeline refuses {value} in {name}, the fast path must too"
        else:
            assert np.array_equal(got, expected)


def test_infinite_value_behind_a_scaler_is_refused_like_the_pipeline(scaled_booster: Pipeline) -> None:
    """Regression: the fast path used to score a row that StandardScaler refuses."""
    scorer = fastpath.checked_scorer(scaled_booster, THRESHOLD)
    assert scorer is not None
    assert scorer.kind.startswith("scale+ordinal")
    record = make_records(1, seed=18)[0]
    for name in NUMERIC_FEATURES:
        for value in (float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                reference(scaled_booster, [record | {name: value}])
            with pytest.raises(ValueError):
                scorer([record | {name: value}])
        missing = [record | {name: float("nan")}]  # a missing value is accepted by both
        assert np.array_equal(scorer(missing), reference(scaled_booster, missing))


def test_self_check_rejects_a_scorer_that_scores_what_the_pipeline_refuses(scaled_booster: Pipeline) -> None:
    compiled = fastpath.compile_scorer(scaled_booster)
    assert compiled is not None

    class Lenient(fastpath.FastScorer):
        """Right on every finite and missing value, but scores infinite values instead of refusing."""

        def __call__(self, records: Any) -> np.ndarray:
            rows = [
                {k: (0.0 if isinstance(v, float) and np.isinf(v) else v) for k, v in dict(r).items()}
                for r in records
            ]
            return compiled(rows)

    lenient = Lenient(scaled_booster.steps[1][1], compiled.blocks, as_sparse=False, kind="lenient")
    finite, with_nan = fastpath.probe_records(compiled)
    assert fastpath.self_check(scaled_booster, lenient, THRESHOLD, finite)
    assert np.array_equal(lenient(with_nan), reference(scaled_booster, with_nan))
    assert not fastpath.self_check(scaled_booster, lenient, THRESHOLD)
    assert fastpath.self_check(scaled_booster, compiled, THRESHOLD)


def test_an_empty_batch_is_refused_like_the_pipeline(model: Pipeline) -> None:
    """Regression: the trees called directly returned an empty array where scikit-learn raises."""
    scorer = fastpath.compile_scorer(model)
    assert scorer is not None
    with pytest.raises(ValueError):
        reference(model, [])
    with pytest.raises(ValueError):
        scorer([])
    with pytest.raises(ValueError):
        scorer.through_predict_proba()([])


# --- integration with the variant service -------------------------------------------------------


@pytest.fixture
def serving(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Isolate the module-level serving state; monkeypatch restores it after the test."""
    settings = Settings(variant_name="a", model_alias="fastpath-test")
    for name, value in (("model", None), ("model_version", "unloaded"), ("threshold", 0.5)):
        monkeypatch.setattr(variant, name, value)
    monkeypatch.setattr(variant, "_fast_scorer", None)
    monkeypatch.setattr(variant, "get_settings", lambda: settings)
    return settings


def fast_path_gauge() -> float | None:
    return REGISTRY.get_sample_value("variant_fast_path", {"variant": "a"})


def test_installed_pipeline_is_served_by_the_fast_path(
    challenger: Pipeline, serving: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [PatientRecord(**r) for r in make_records(30, seed=11, unseen=True)]
    variant.install_model(challenger, "11", THRESHOLD, serving)
    try:
        assert fast_path_gauge() == 1
        assert variant._fast_scorer is not None and variant._fast_scorer[0] is challenger

        def no_frame(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("the generic path must not run when the fast path is active")

        monkeypatch.setattr(variant, "records_to_frame", no_frame)
        assert_same_scores(variant._score(challenger, records), reference(challenger, records))
    finally:
        variant.MODEL_INFO.remove("a", "fastpath-test", "11")


def test_monkeypatched_model_never_gets_the_previous_models_scorer(
    challenger: Pipeline, serving: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant.install_model(challenger, "12", THRESHOLD, serving)
    try:
        fake = NotAPipeline()
        monkeypatch.setattr(variant, "model", fake)  # the course way: no install_model call
        records = [PatientRecord(**r) for r in make_records(4, seed=12)]
        expected = np.array([r.number_inpatient / 100.0 for r in records])
        assert np.allclose(variant._score(variant._snapshot()[0], records), expected)
    finally:
        variant.MODEL_INFO.remove("a", "fastpath-test", "12")


def test_unrecognised_model_is_installed_on_the_generic_path(challenger: Pipeline, serving: Settings) -> None:
    variant.install_model(challenger, "13", THRESHOLD, serving)
    variant.install_model(NotAPipeline(), "14", THRESHOLD, serving)
    try:
        assert fast_path_gauge() == 0
        assert variant._fast_scorer is None
    finally:
        variant.MODEL_INFO.remove("a", "fastpath-test", "14")


def test_failed_self_check_installs_the_model_on_the_generic_path(
    challenger: Pipeline, serving: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fastpath, "self_check", lambda *args, **kwargs: False)
    records = [PatientRecord(**r) for r in make_records(5, seed=13)]
    variant.install_model(challenger, "15", THRESHOLD, serving)
    try:
        assert fast_path_gauge() == 0
        assert variant._fast_scorer is None
        assert np.array_equal(variant._score(challenger, records), reference(challenger, records))
    finally:
        variant.MODEL_INFO.remove("a", "fastpath-test", "15")


def test_a_fast_scorer_that_raises_falls_back_for_that_call(
    challenger: Pipeline, serving: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(records: Any) -> np.ndarray:
        raise RuntimeError("boom")

    records = [PatientRecord(**r) for r in make_records(5, seed=14)]
    monkeypatch.setattr(variant, "_fast_scorer", (challenger, broken))
    assert np.array_equal(variant._score(challenger, records), reference(challenger, records))


def test_hot_swap_keeps_every_request_on_its_own_version(
    champion: Pipeline, challenger: Pipeline, scaled_booster: Pipeline, serving: Settings
) -> None:
    """A request that took its snapshot before a swap is scored by that version, not the new scorer."""
    records = [PatientRecord(**r) for r in make_records(6, seed=19, unseen=True)]
    try:
        variant.install_model(challenger, "21", THRESHOLD, serving)
        before_swap = variant._snapshot()[0]
        variant.install_model(champion, "22", 0.2, serving)
        assert variant._fast_scorer is not None and variant._fast_scorer[0] is champion
        assert np.array_equal(variant._score(before_swap, records), reference(challenger, records))
        assert np.array_equal(variant._score(variant._snapshot()[0], records), reference(champion, records))
        assert variant._snapshot()[1:] == ("22", 0.2)

        # What the fast path refuses still ends as the pipeline's own error, through the fallback.
        variant.install_model(scaled_booster, "23", THRESHOLD, serving)
        assert fast_path_gauge() == 1
        bad = [records[0].model_copy(update={"number_inpatient": float("inf")})]
        with pytest.raises(ValueError, match="infinity"):
            variant._score(scaled_booster, bad)
        with pytest.raises(ValueError):
            variant._score(scaled_booster, [])
    finally:
        variant.MODEL_INFO.remove("a", "fastpath-test", variant._snapshot()[1])
