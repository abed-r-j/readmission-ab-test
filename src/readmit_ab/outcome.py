"""Simulated 30-day outcome (potential-outcomes model, see docs/simulated_outcome.md).

The public dataset tells us what happened to each patient *without* any call-centre programme
(``y_true``). The experiment needs to know what would happen *with* a follow-up call, which no
dataset can contain, so it is simulated with one explicit assumption: a call prevents the
readmission of a patient who would otherwise have been readmitted with probability ``p_avoid``.

Whether a given patient responds to the call is drawn once, from a hash of the patient
identifier, and does not depend on the arm. This is the "common random numbers" device: both
potential outcomes of a patient are defined consistently, a patient flagged by both models has
exactly the same outcome in both arms, and the only source of a difference between the arms is
the difference in who gets flagged - which is the thing the experiment is meant to measure.
"""

from __future__ import annotations

import hashlib

__all__ = ["is_responder", "observed_outcome"]

_HEX_DIGITS = 15
_SCALE = float(16**_HEX_DIGITS)


def is_responder(user_id: str, seed: int, p_avoid: float) -> bool:
    """Deterministic Bernoulli(``p_avoid``) draw: would a follow-up call prevent this readmission?

    The draw is a latent property of the simulated patient: it depends only on ``(seed, user_id)``,
    never on the variant, on the score or on the request order, so replaying the simulation gives
    the same outcomes and the two arms share the same latent population.
    """
    if not 0.0 <= p_avoid <= 1.0:
        raise ValueError(f"p_avoid must be in [0, 1], got {p_avoid}")
    digest = hashlib.sha256(f"{seed}:{user_id}".encode()).hexdigest()
    return int(digest[:_HEX_DIGITS], 16) / _SCALE < p_avoid


def observed_outcome(y_true: int, flagged: bool, responder: bool) -> int:
    """Observed readmission: 1 iff the patient would be readmitted and the call did not prevent it.

    A call can only remove a readmission, never create one (monotonicity), and it only acts on
    patients who were flagged *and* are responders.
    """
    return int(int(y_true) == 1 and not (bool(flagged) and bool(responder)))
