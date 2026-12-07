"""Hash assignment: determinism, stickiness, uniformity and the absence of sample-ratio mismatch."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest
from scipy import stats as sps

from readmit_ab.assignment import assign, bucket, treatment_buckets, uniform

SALT = "readmit-ab-2026-12:salt-v1"
USER_IDS = [f"{100000 + i}:{i}" for i in range(20_000)]


def test_bucket_matches_the_documented_formula() -> None:
    expected = int(hashlib.sha256(f"{SALT}:12345:0".encode()).hexdigest()[:15], 16) % 10000
    assert bucket("12345:0", SALT) == expected
    assert 0 <= expected < 10000


def test_assignment_is_deterministic_within_a_process() -> None:
    first = [assign(u, SALT) for u in USER_IDS[:2000]]
    second = [assign(u, SALT) for u in USER_IDS[:2000]]
    assert first == second


def test_assignment_is_stable_across_processes() -> None:
    """Python's built-in hash is salted per process; the assignment must not depend on it."""
    code = (
        "from readmit_ab.assignment import bucket;"
        f"print(','.join(str(bucket(f'{{i}}:0', {SALT!r})) for i in range(50)))"
    )
    outputs = set()
    for hash_seed in ("0", "12345"):
        completed = subprocess.run(
            [sys.executable, "-P", "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
        )
        outputs.add(completed.stdout.strip())
    assert outputs == {",".join(str(bucket(f"{i}:0", SALT)) for i in range(50))}


def test_uniform_is_the_bucket_scaled_to_unit_interval() -> None:
    for user_id in USER_IDS[:500]:
        value = uniform(user_id, SALT)
        assert 0.0 <= value < 1.0
        assert value == bucket(user_id, SALT) / 10000


def test_assign_follows_the_bucket_threshold() -> None:
    for user_id in USER_IDS[:2000]:
        expected = "b" if bucket(user_id, SALT) < 3000 else "a"
        assert assign(user_id, SALT, share_b=0.3) == expected


def test_extreme_shares_send_everybody_to_one_arm() -> None:
    assert {assign(u, SALT, share_b=0.0) for u in USER_IDS[:1000]} == {"a"}
    assert {assign(u, SALT, share_b=1.0) for u in USER_IDS[:1000]} == {"b"}


def test_increasing_the_share_only_moves_users_from_a_to_b() -> None:
    """Monotone ramp-up: nobody already in B is sent back to A when the share grows."""
    at_20 = {u for u in USER_IDS[:5000] if assign(u, SALT, share_b=0.2) == "b"}
    at_50 = {u for u in USER_IDS[:5000] if assign(u, SALT, share_b=0.5) == "b"}
    assert at_20 <= at_50


def test_fifty_fifty_split_shows_no_sample_ratio_mismatch() -> None:
    counts = Counter(assign(u, SALT) for u in USER_IDS)
    assert counts["a"] + counts["b"] == len(USER_IDS)
    chi2, p_value = sps.chisquare([counts["a"], counts["b"]])
    assert p_value > 0.001, f"SRM: {dict(counts)} chi2={chi2:.2f}"
    assert abs(counts["b"] / len(USER_IDS) - 0.5) < 0.015


@pytest.mark.parametrize("share_b", [0.1, 0.25, 0.9])
def test_unequal_splits_match_the_requested_share(share_b: float) -> None:
    n_b = sum(assign(u, SALT, share_b=share_b) == "b" for u in USER_IDS)
    n = len(USER_IDS)
    _, p_value = sps.chisquare([n - n_b, n_b], f_exp=[n * (1 - share_b), n * share_b])
    assert p_value > 0.001


def test_buckets_are_uniform() -> None:
    """Chi-square goodness of fit over 100 groups of buckets (a hash that clumps would fail here)."""
    groups = np.bincount([bucket(u, SALT) // 100 for u in USER_IDS], minlength=100)
    _, p_value = sps.chisquare(groups)
    assert p_value > 0.001


def test_a_different_salt_gives_an_independent_assignment() -> None:
    """Re-using patients in a second experiment must not reproduce the first experiment's groups."""
    first = np.array([assign(u, SALT) == "b" for u in USER_IDS])
    second = np.array([assign(u, "another-experiment:salt") == "b" for u in USER_IDS])
    table = [
        [int((first & second).sum()), int((first & ~second).sum())],
        [int((~first & second).sum()), int((~first & ~second).sum())],
    ]
    _, p_value, _, _ = sps.chi2_contingency(table)
    assert p_value > 0.001
    assert 0.45 < float((first == second).mean()) < 0.55


def test_the_clone_suffix_is_part_of_the_unit() -> None:
    """Clones of the same real patient are independent units: they must not all share one arm."""
    arms = {assign(f"4242:{k}", SALT) for k in range(200)}
    assert arms == {"a", "b"}


def test_invalid_arguments_are_rejected() -> None:
    with pytest.raises(ValueError, match="n_buckets"):
        bucket("u", SALT, n_buckets=0)
    with pytest.raises(ValueError, match="share_b"):
        assign("u", SALT, share_b=1.5)
    assert treatment_buckets(0.5, 10000) == 5000
