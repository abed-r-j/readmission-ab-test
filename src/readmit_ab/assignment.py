"""Deterministic, sticky randomisation of experiment units.

A patient must see the same variant on every visit, on every router replica and after every
restart. Keeping that guarantee in a database would make the database a single point of failure
for the experiment, so the assignment is a pure function of ``(salt, user_id)`` instead: a
SHA-256 hash mapped to one of ``n_buckets`` buckets. The exposure log is then only an audit
trail (and the source of truth in Thompson mode, where the split moves over time).

The salt is experiment specific. Re-using a salt across experiments would put the same patients
in the treatment group every time and correlate the experiments with each other.
"""

from __future__ import annotations

import hashlib

__all__ = ["assign", "bucket", "treatment_buckets", "uniform"]

# 15 hexadecimal digits = 60 bits: comfortably inside a signed 64-bit integer (portable to SQL
# and to other languages) while making the modulo bias negligible (below 1e-14 for 10,000 buckets).
_HEX_DIGITS = 15


def bucket(user_id: str, salt: str, n_buckets: int = 10000) -> int:
    """Map a user to a bucket in ``[0, n_buckets)``, uniformly and deterministically.

    SHA-256 rather than Python's ``hash`` because the built-in is salted per process
    (``PYTHONHASHSEED``) and would break stickiness across restarts and replicas.
    """
    if n_buckets <= 0:
        raise ValueError(f"n_buckets must be positive, got {n_buckets}")
    digest = hashlib.sha256(f"{salt}:{user_id}".encode()).hexdigest()
    return int(digest[:_HEX_DIGITS], 16) % n_buckets


def uniform(user_id: str, salt: str, n_buckets: int = 10000) -> float:
    """Return the user's fixed pseudo-uniform draw in ``[0, 1)`` (``bucket / n_buckets``).

    Thompson mode compares this number with the current share of B: because the draw never
    changes, widening B's share only ever moves *new* users to B, and the comparison stays a
    proper randomisation with a known propensity.
    """
    return bucket(user_id, salt, n_buckets) / n_buckets


def treatment_buckets(share_b: float, n_buckets: int = 10000) -> int:
    """Number of buckets routed to B; the realised share is this count divided by ``n_buckets``."""
    if not 0.0 <= share_b <= 1.0:
        raise ValueError(f"share_b must be in [0, 1], got {share_b}")
    return round(share_b * n_buckets)


def assign(user_id: str, salt: str, share_b: float = 0.5, n_buckets: int = 10000) -> str:
    """Return ``"b"`` for the first ``round(share_b * n_buckets)`` buckets and ``"a"`` otherwise."""
    return "b" if bucket(user_id, salt, n_buckets) < treatment_buckets(share_b, n_buckets) else "a"
