"""Simulated outcome: the latent responder draw and the potential-outcomes rule."""

from __future__ import annotations

import hashlib
import itertools

import numpy as np
import pytest
from scipy import stats as sps

from readmit_ab.assignment import assign
from readmit_ab.outcome import is_responder, observed_outcome

SEED = 20261207
USER_IDS = [f"{100000 + i}:{i}" for i in range(20_000)]


def test_responder_matches_the_documented_formula() -> None:
    draw = int(hashlib.sha256(f"{SEED}:777:3".encode()).hexdigest()[:15], 16) / 16**15
    assert is_responder("777:3", SEED, 0.30) == (draw < 0.30)


def test_responder_is_deterministic() -> None:
    first = [is_responder(u, SEED, 0.3) for u in USER_IDS[:2000]]
    assert first == [is_responder(u, SEED, 0.3) for u in USER_IDS[:2000]]


def test_responder_rate_matches_p_avoid() -> None:
    n_responders = sum(is_responder(u, SEED, 0.30) for u in USER_IDS)
    p_value = sps.binomtest(n_responders, len(USER_IDS), 0.30).pvalue
    assert p_value > 0.001
    assert abs(n_responders / len(USER_IDS) - 0.30) < 0.015


def test_responder_edge_probabilities() -> None:
    assert not any(is_responder(u, SEED, 0.0) for u in USER_IDS[:1000])
    assert all(is_responder(u, SEED, 1.0) for u in USER_IDS[:1000])


def test_responders_are_nested_when_efficacy_grows() -> None:
    """Common random numbers across scenarios: a responder at p = 0.2 is still one at p = 0.4."""
    low = {u for u in USER_IDS[:5000] if is_responder(u, SEED, 0.2)}
    high = {u for u in USER_IDS[:5000] if is_responder(u, SEED, 0.4)}
    assert low <= high


def test_responder_depends_on_the_seed() -> None:
    same = np.mean([is_responder(u, SEED, 0.5) == is_responder(u, SEED + 1, 0.5) for u in USER_IDS[:5000]])
    assert 0.45 < same < 0.55


def test_responder_is_independent_of_the_arm() -> None:
    """The latent draw must not correlate with the assignment hash, or the arms would differ a priori."""
    arm_b = np.array([assign(u, "readmit-ab-2026-12:salt-v1") == "b" for u in USER_IDS])
    responder = np.array([is_responder(u, SEED, 0.30) for u in USER_IDS])
    table = [
        [int((arm_b & responder).sum()), int((arm_b & ~responder).sum())],
        [int((~arm_b & responder).sum()), int((~arm_b & ~responder).sum())],
    ]
    _, p_value, _, _ = sps.chi2_contingency(table)
    assert p_value > 0.001


def test_invalid_p_avoid_is_rejected() -> None:
    with pytest.raises(ValueError, match="p_avoid"):
        is_responder("u", SEED, 1.2)


@pytest.mark.parametrize(
    ("y_true", "flagged", "responder", "expected"),
    [
        (0, False, False, 0),
        (0, False, True, 0),
        (0, True, False, 0),
        (0, True, True, 0),
        (1, False, False, 1),
        (1, False, True, 1),
        (1, True, False, 1),
        (1, True, True, 0),
    ],
)
def test_observed_outcome_truth_table(y_true: int, flagged: bool, responder: bool, expected: int) -> None:
    assert observed_outcome(y_true, flagged, responder) == expected


def test_a_call_never_creates_a_readmission() -> None:
    """Monotonicity: the observed outcome can only be lower than or equal to the untreated one."""
    for y_true, flagged, responder in itertools.product((0, 1), (False, True), (False, True)):
        assert observed_outcome(y_true, flagged, responder) <= y_true


def test_observed_outcome_accepts_numpy_scalars_and_returns_int() -> None:
    result = observed_outcome(np.int64(1), np.bool_(True), np.bool_(False))
    assert result == 1
    assert type(result) is int


def test_expected_rate_matches_the_planning_formula() -> None:
    """rate = base * (1 - p_avoid * recall): the identity used for the power analysis."""
    rng = np.random.default_rng(7)
    n = len(USER_IDS)
    y_true = rng.random(n) < 0.09
    flagged = rng.random(n) < np.where(y_true, 0.34, 0.13)
    observed = np.array(
        [
            observed_outcome(int(y), bool(f), is_responder(u, SEED, 0.30))
            for y, f, u in zip(y_true, flagged, USER_IDS, strict=True)
        ]
    )
    recall = flagged[y_true].mean()
    expected = y_true.mean() * (1 - 0.30 * recall)
    standard_error = np.sqrt(expected * (1 - expected) / n)
    assert abs(observed.mean() - expected) < 4 * standard_error
