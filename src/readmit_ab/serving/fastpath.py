"""Fast scoring path: the same fitted model, without the pandas round trip.

A registered model is a scikit-learn ``Pipeline(ColumnTransformer -> classifier)``. Called with a
DataFrame it spends about 50 ms per call on per-column input validation (once in the encoder and,
for the gradient boosting model, a second time inside the classifier), whatever the batch size.
The trees themselves need well under a millisecond. That fixed cost alone used half of the 100 ms
latency guardrail.

:func:`compile_scorer` reads the *fitted* preprocessing (encoder categories, scaler statistics,
column order) and returns a function that builds the classifier's input matrix directly from the
request records with dictionary lookups, then calls the fitted classifier's own ``predict_proba``.
Nothing is retrained or re-registered, and the arithmetic is still done by scikit-learn: only the
construction of the input matrix is replaced.

A wrong score would silently change which patients get called, so correctness beats speed:

* only the exact structures built by ``features.build_model_a`` / ``build_model_b`` are compiled;
  anything else (test fakes, a future model family, an unusual encoder option) returns ``None``
  and is served by the generic pipeline path;
* :func:`checked_scorer` compares the fast scores with the pipeline scores on a probe set that
  covers every known category, unseen categories, missing and infinite numeric values, and refuses the fast
  path unless they agree to 1e-12 with identical flags at the decision threshold.
"""

from __future__ import annotations

import logging
import threading
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from readmit_ab.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, PatientRecord, records_to_frame

logger = logging.getLogger("readmit_ab.fastpath")

#: Largest accepted absolute difference between a fast score and the pipeline score.
ATOL = 1e-12
#: Category strings that no training set contains; the probe uses them to exercise the
#: "unknown category" branch. ``missing`` is how the feature contract writes an absent value.
UNSEEN_CATEGORIES = ("__unseen_category__", "missing", "")
_PROBE_NUMERIC_VALUES = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 40.0, 80.0, 0.5, -1.0, 1e6)
_PROBE_MIN_ROWS = 256
_PROBE_MAX_ROWS = 1024
_PROBE_UNSEEN_ROWS = 24
_PROBE_NAN_ROWS = 8

# The classifier was fitted on a DataFrame (the transformer has pandas output) and now receives a
# bare array in the same column order, which scikit-learn reports on every call. The order is
# checked once at compile time, so this one message is noise here. ``warnings.catch_warnings``
# edits process-wide state and is not thread safe: the lock keeps the registry thread (self-check)
# and the event loop (scoring) from restoring each other's filters.
_FEATURE_NAMES_WARNING = "X does not have valid feature names"
_warnings_lock = threading.Lock()

Scorer = Callable[[Sequence[BaseModel | Mapping[str, Any]]], np.ndarray]


@dataclass(frozen=True)
class _Block:
    """One fitted transformer of the ColumnTransformer and the output columns it fills."""

    kind: str  # "ordinal" | "onehot" | "scale" | "passthrough"
    columns: tuple[str, ...]
    width: int
    #: ordinal: category -> code; onehot: category -> column offset inside the feature's group.
    tables: tuple[dict[str, float] | dict[str, int], ...] = ()
    unknown: float = np.nan
    group_sizes: tuple[int, ...] = ()
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None


class FastScorer:
    """Callable returning positive-class probabilities for request records, in request order."""

    def __init__(
        self,
        classifier: Any,
        blocks: Sequence[_Block],
        *,
        as_sparse: bool,
        kind: str,
        direct: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self._classifier = classifier
        self._blocks = tuple(blocks)
        self._width = sum(block.width for block in blocks)
        self._as_sparse = as_sparse
        self._named_input = hasattr(classifier, "feature_names_in_")
        self._direct = direct
        self._kind = kind

    @property
    def blocks(self) -> tuple[_Block, ...]:
        return self._blocks

    @property
    def kind(self) -> str:
        """Short description of the compiled path, for logs."""
        return self._kind + (" (trees called directly)" if self._direct is not None else "")

    @property
    def calls_trees_directly(self) -> bool:
        return self._direct is not None

    def through_predict_proba(self) -> FastScorer:
        """The same scorer restricted to the classifier's public ``predict_proba``."""
        return FastScorer(self._classifier, self._blocks, as_sparse=self._as_sparse, kind=self._kind)

    def matrix(self, records: Sequence[BaseModel | Mapping[str, Any]]) -> np.ndarray:
        """The classifier's input, column for column what the fitted ColumnTransformer produces."""
        rows = [_as_row(record) for record in records]
        out = np.zeros((len(rows), self._width), dtype=np.float64)
        offset = 0
        for block in self._blocks:
            if block.kind == "ordinal":
                for k, (name, table) in enumerate(zip(block.columns, block.tables, strict=True)):
                    lookup, unknown = table.get, block.unknown
                    out[:, offset + k] = [lookup(row[name], unknown) for row in rows]
            elif block.kind == "onehot":
                start = offset
                for name, table, size in zip(block.columns, block.tables, block.group_sizes, strict=True):
                    lookup = table.get
                    # An unknown category sets no column at all (handle_unknown="ignore").
                    hits = [
                        (i, start + j) for i, row in enumerate(rows) if (j := lookup(row[name])) is not None
                    ]
                    if hits:
                        row_idx, col_idx = zip(*hits, strict=True)
                        out[row_idx, col_idx] = 1.0
                    start += size
            else:
                values = np.array([[row[name] for name in block.columns] for row in rows], dtype=np.float64)
                values = values.reshape(len(rows), len(block.columns))
                if block.kind == "scale" and np.isinf(values).any():
                    # StandardScaler lets a missing value through but refuses an infinite one. A
                    # tree model behind it would happily score the row, so refuse here as well:
                    # the caller then falls back to the pipeline, which reports its own error.
                    raise ValueError("infinite value in a standardised column")
                # Same two in-place operations, in the same order, as StandardScaler.transform.
                if block.mean is not None:
                    values -= block.mean
                if block.scale is not None:
                    values /= block.scale
                out[:, offset : offset + block.width] = values
            offset += block.width
        return out

    def __call__(self, records: Sequence[BaseModel | Mapping[str, Any]]) -> np.ndarray:
        if len(records) == 0:
            # scikit-learn refuses an empty input; the trees called directly would return an
            # empty array instead. Keep the pipeline's behaviour.
            raise ValueError("no records to score")
        features: Any = self.matrix(records)
        if self._direct is not None:
            return np.asarray(self._direct(features), dtype=float)[:, 1]
        if self._as_sparse:
            # The pipeline hands the classifier a CSR matrix holding the non-zero entries only;
            # the same storage gives the same order of additions in the dot product.
            features = sparse.csr_matrix(features)
        if not self._named_input:
            return np.asarray(self._classifier.predict_proba(features), dtype=float)[:, 1]
        with _warnings_lock, warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_FEATURE_NAMES_WARNING, category=UserWarning)
            return np.asarray(self._classifier.predict_proba(features), dtype=float)[:, 1]


def _as_row(record: BaseModel | Mapping[str, Any]) -> Mapping[str, Any]:
    """Field values of one record; plain dicts go through the same validation as the pipeline path."""
    if not isinstance(record, BaseModel):
        record = PatientRecord(**record)
    return record.__dict__


def pipeline_scores(model: Any, records: Sequence[BaseModel | Mapping[str, Any]]) -> np.ndarray:
    """Reference scores: the registered pipeline called the generic way, on a DataFrame."""
    return np.asarray(model.predict_proba(records_to_frame(list(records))), dtype=float)[:, 1]


def _string_categories(encoder: Any) -> list[list[str]] | None:
    """Fitted categories, or None when a column holds something else than plain strings.

    Missing values (NaN or None among the categories) and infrequent-category grouping have
    their own encoding rules; the feature contract never produces them, so they are not
    reimplemented here and such an encoder is left to the generic path.
    """
    if getattr(encoder, "_infrequent_enabled", False) or np.dtype(encoder.dtype) != np.float64:
        return None
    categories = [list(values) for values in encoder.categories_]
    if any(type(value) is not str for values in categories for value in values):
        return None
    return categories


def _compile_block(transformer: Any, columns: tuple[str, ...]) -> _Block | None:
    if isinstance(transformer, OrdinalEncoder):
        categories = _string_categories(transformer)
        if categories is None or transformer.handle_unknown != "use_encoded_value":
            return None
        tables = tuple({value: float(code) for code, value in enumerate(values)} for values in categories)
        return _Block("ordinal", columns, len(columns), tables, unknown=float(transformer.unknown_value))
    if isinstance(transformer, OneHotEncoder):
        categories = _string_categories(transformer)
        if categories is None or transformer.handle_unknown != "ignore" or transformer.drop_idx_ is not None:
            return None
        onehot = tuple({value: code for code, value in enumerate(values)} for values in categories)
        sizes = tuple(len(values) for values in categories)
        return _Block("onehot", columns, sum(sizes), onehot, group_sizes=sizes)
    if isinstance(transformer, StandardScaler):
        mean = np.asarray(transformer.mean_, dtype=np.float64) if transformer.with_mean else None
        scale = np.asarray(transformer.scale_, dtype=np.float64) if transformer.with_std else None
        return _Block("scale", columns, len(columns), mean=mean, scale=scale)
    passthrough = isinstance(transformer, FunctionTransformer) and transformer.func is None
    if passthrough or (isinstance(transformer, str) and transformer == "passthrough"):
        return _Block("passthrough", columns, len(columns))
    return None


def _compile_direct_trees(classifier: Any) -> Callable[[np.ndarray], np.ndarray] | None:
    """Evaluate a fitted gradient boosting model on an already validated float matrix.

    ``HistGradientBoostingClassifier.predict_proba`` first sends its input through an internal
    ColumnTransformer that re-encodes the categorical columns (code -> rank of the code among the
    codes seen in training, anything else -> NaN) and moves them in front of the numeric ones.
    On 34 categorical columns that step costs about 13 ms per call, far more than the trees.
    The function returned here applies the same re-encoding with one ``searchsorted`` per
    column and then runs the fitted trees exactly as ``_raw_predict`` does.

    It relies on private scikit-learn attributes, so it returns ``None`` when anything is not
    laid out as expected, and :func:`checked_scorer` only keeps it if it reproduces the pipeline.
    """
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

    try:
        inner = classifier._preprocessor
        predictors, baseline = classifier._predictors, classifier._baseline_prediction
        predict_iterations, loss = classifier._predict_iterations, classifier._loss
        n_trees = int(classifier.n_trees_per_iteration_)
        n_features = int(classifier.n_features_in_)
        if inner is None:
            categorical_idx = np.empty(0, dtype=np.intp)
            numeric_idx = np.arange(n_features)
            category_codes: list[np.ndarray] = []
        else:
            mask = np.asarray(classifier.is_categorical_, dtype=bool)
            categorical_idx, numeric_idx = np.flatnonzero(mask), np.flatnonzero(~mask)
            layout = inner.output_indices_
            if layout["encoder"] != slice(0, len(categorical_idx)):
                return None
            if layout["numerical"] != slice(len(categorical_idx), n_features):
                return None
            category_codes = []
            for values in inner.named_transformers_["encoder"].categories_:
                codes = np.asarray(values, dtype=np.float64)
                codes = codes[~np.isnan(codes)]  # NaN is encoded as NaN whether it was seen or not
                if len(codes) == 0 or np.any(np.diff(codes) <= 0):
                    return None
                category_codes.append(codes)
            if len(category_codes) != len(categorical_idx):
                return None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    n_categorical = len(categorical_idx)

    def predict_proba(features: np.ndarray) -> np.ndarray:
        n_rows = features.shape[0]
        prepared = np.empty((n_rows, n_features), dtype=np.float64)
        for k, (column, codes) in enumerate(zip(categorical_idx, category_codes, strict=True)):
            values = features[:, column]
            rank = np.minimum(np.searchsorted(codes, values), len(codes) - 1)
            prepared[:, k] = np.where(codes[rank] == values, rank, np.nan)
        prepared[:, n_categorical:] = features[:, numeric_idx]
        raw = np.zeros((n_rows, n_trees), dtype=baseline.dtype, order="F")
        raw += baseline
        predict_iterations(prepared, predictors, raw, False, _openmp_effective_n_threads(None))
        return loss.predict_proba(raw)

    return predict_proba


def _compile(model: Any) -> FastScorer | None:
    if not isinstance(model, Pipeline) or len(model.steps) != 2:
        return None
    preprocess, classifier = model.steps[0][1], model.steps[1][1]
    if not isinstance(preprocess, ColumnTransformer):
        return None
    if not isinstance(classifier, HistGradientBoostingClassifier | LogisticRegression):
        return None

    known = set(CATEGORICAL_FEATURES) | set(NUMERIC_FEATURES)
    blocks: list[_Block] = []
    for _, transformer, columns in preprocess.transformers_:
        if isinstance(transformer, str) and transformer == "drop":
            continue
        names = tuple(columns) if isinstance(columns, list | tuple) else ()
        if not names or any(not isinstance(name, str) or name not in known for name in names):
            return None
        categorical = isinstance(transformer, OrdinalEncoder | OneHotEncoder)
        if any((name in CATEGORICAL_FEATURES) != categorical for name in names):
            return None
        block = _compile_block(transformer, names)
        if block is None:
            return None
        blocks.append(block)
    if not blocks or sum(block.width for block in blocks) != classifier.n_features_in_:
        return None

    if hasattr(classifier, "feature_names_in_"):
        # The classifier was fitted on named columns: the matrix must follow exactly that order.
        if any(block.kind == "onehot" for block in blocks):
            return None
        produced = [name for block in blocks for name in block.columns]
        if produced != [str(name) for name in classifier.feature_names_in_]:
            return None
    kind = "+".join(block.kind for block in blocks) + "->" + type(classifier).__name__
    as_sparse = bool(preprocess.sparse_output_)
    direct = None
    if isinstance(classifier, HistGradientBoostingClassifier) and not as_sparse:
        direct = _compile_direct_trees(classifier)
    return FastScorer(classifier, blocks, as_sparse=as_sparse, kind=kind, direct=direct)


def compile_scorer(model: Any) -> FastScorer | None:
    """Fast scorer for a recognised fitted pipeline, ``None`` for anything else.

    ``None`` is the safe answer: the caller then scores with the generic pipeline path. Any
    surprise while reading the fitted attributes (another scikit-learn version, an unfitted
    step) is therefore turned into ``None`` rather than an error at model-load time.
    """
    try:
        return _compile(model)
    except Exception as exc:
        logger.warning("fast path not available for %s: %s", type(model).__name__, exc)
        return None


def probe_records(scorer: FastScorer, seed: int = 0) -> tuple[list[BaseModel], list[BaseModel]]:
    """Synthetic records for the self-check: ``(finite, with_missing_numeric)``.

    The first list walks through every category the encoders know (so each lookup table entry
    is compared at least once), mixes them at random, and ends with rows holding categories the
    model never saw. The second list has a missing value in a numeric field; it is kept apart
    because some models refuse such input, and then the only requirement is that both paths
    refuse it.
    """
    rng = np.random.default_rng(seed)
    known: dict[str, list[str]] = {}
    for block in scorer.blocks:
        for name, table in zip(block.columns, block.tables, strict=False):
            known[name] = list(table)
    n_rows = min(max([_PROBE_MIN_ROWS, *(len(values) for values in known.values())]), _PROBE_MAX_ROWS)

    def build(i: int, unseen: bool, missing_numeric: bool) -> BaseModel:
        payload: dict[str, Any] = {}
        for name in CATEGORICAL_FEATURES:
            values = known.get(name) or ["missing"]
            # First pass in order (covers every category), then random combinations.
            payload[name] = values[i % len(values)] if i < len(values) else values[rng.integers(len(values))]
        for name in NUMERIC_FEATURES:
            payload[name] = float(rng.choice(_PROBE_NUMERIC_VALUES))
        if unseen:
            everywhere = i % 4 == 0
            for name in CATEGORICAL_FEATURES:
                if everywhere or rng.random() < 0.2:
                    payload[name] = UNSEEN_CATEGORIES[int(rng.integers(len(UNSEEN_CATEGORIES)))]
        if missing_numeric:
            payload[NUMERIC_FEATURES[i % len(NUMERIC_FEATURES)]] = float("nan")
        return PatientRecord(**payload)

    finite = [build(i, False, False) for i in range(n_rows)]
    finite += [build(i, True, False) for i in range(_PROBE_UNSEEN_ROWS)]
    with_nan = [build(i, i % 2 == 1, True) for i in range(_PROBE_NAN_ROWS)]
    return finite, with_nan


def _with_infinite_numeric(finite: Sequence[BaseModel]) -> list[BaseModel]:
    """Probe rows holding +inf, then -inf, in each numeric field in turn.

    JSON input can carry an infinite number. Transformers and classifiers disagree on it (a
    scaler refuses it, a tree model scores it), so the fast path is only kept if it treats such
    rows exactly like the pipeline: same scores, or a refusal on both sides.
    """
    return [
        finite[i % len(finite)].model_copy(update={name: sign * np.inf})
        for i, (sign, name) in enumerate((s, n) for s in (1.0, -1.0) for n in NUMERIC_FEATURES)
    ]


def _agree(fast: np.ndarray, reference: np.ndarray, threshold: float) -> bool:
    return (
        fast.shape == reference.shape
        and bool(np.all(np.isfinite(fast)))
        and bool(np.allclose(fast, reference, rtol=0.0, atol=ATOL))
        and bool(np.array_equal(fast >= threshold, reference >= threshold))
    )


def _scores_or_none(score: Callable[[], np.ndarray]) -> np.ndarray | None:
    try:
        return score()
    except Exception:
        return None


def self_check(
    model: Any,
    scorer: Scorer,
    threshold: float,
    records: Sequence[BaseModel | Mapping[str, Any]] | None = None,
) -> bool:
    """True when ``scorer`` reproduces the pipeline: scores within 1e-12 and identical flags.

    Without ``records`` the probe set of :func:`probe_records` is used, including rows with a
    missing numeric value, and rows with an infinite one. On those rows the two paths must
    either agree or both fail.
    """
    if records is not None:
        return _agree(np.asarray(scorer(records), dtype=float), pipeline_scores(model, records), threshold)
    if not isinstance(scorer, FastScorer):
        raise TypeError("a probe set can only be derived from a FastScorer; pass records explicitly")
    finite, with_nan = probe_records(scorer)
    if not _agree(scorer(finite), pipeline_scores(model, finite), threshold):
        return False
    for group in (with_nan, _with_infinite_numeric(finite)):
        reference = _scores_or_none(lambda group=group: pipeline_scores(model, group))
        fast = _scores_or_none(lambda group=group: scorer(group))
        if reference is None or fast is None:
            if reference is not None or fast is not None:
                return False
        elif not _agree(fast, reference, threshold):
            return False
    return True


def checked_scorer(model: Any, threshold: float) -> FastScorer | None:
    """Compile the fast path and keep it only if the self-check passes.

    Called once per installed model (about one generic pipeline call of extra load time). A
    failed or crashing check is logged and answered with ``None``: the model is then served by
    the generic path, slower but known to be right.
    """
    scorer = compile_scorer(model)
    if scorer is None:
        return None
    # Fastest candidate first; the one that only uses the classifier's public API is the fallback.
    candidates = [scorer, scorer.through_predict_proba()] if scorer.calls_trees_directly else [scorer]
    for candidate in candidates:
        try:
            passed = self_check(model, candidate, threshold)
        except Exception as exc:
            logger.warning("fast path self-check crashed for %s: %s", candidate.kind, exc)
            continue
        if passed:
            logger.info("fast path active (%s), verified against the pipeline to %.0e", candidate.kind, ATOL)
            return candidate
        logger.warning("fast path self-check failed for %s", candidate.kind)
    logger.warning("no verified fast path: serving with the generic pipeline path")
    return None
