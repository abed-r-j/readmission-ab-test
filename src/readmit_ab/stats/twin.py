"""Vectorised offline twin of the live traffic simulator.

The live stack (router, variants, simulator) produces ONE realisation of the experiment in a
few minutes. Questions such as "what is the false-positive rate of daily peeking?" or "is the
triggered estimator unbiased?" need thousands of realisations, so this module re-implements the
same data-generating process in numpy:

* a visit draws a test patient with replacement;
* the patient has a true 30-day readmission label ``y`` and a call decision under each model
  (``flag_a``, ``flag_b``);
* a latent responder indicator ``R ~ Bernoulli(p_avoid)`` says whether a call would prevent
  the readmission;
* the observed outcome in arm ``k`` is ``y * (1 - flag_k * R)``.

Because the outcome of a visit depends on the patient only through the eight-valued cell
``(y, flag_a, flag_b)``, an experiment with independent ("clone") randomisation is fully
described by multinomial cell counts per day and arm followed by a binomial thinning of the
flagged would-be readmissions. Thousands of replications of a 360,000-visit experiment are
therefore simulated in about a second without ever creating per-visit arrays. Per-visit arrays
are built only when explicitly requested or when the randomisation unit is the real patient.

The twin also knows the simulator's ground truth exactly (``true_effect``), which is what the
estimators are validated against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from readmit_ab.stats.bandit import thompson_share

__all__ = ["Twin"]

_COUNT_KEYS = ("n_a", "n_b", "x_a", "x_b", "n_disc_a", "x_disc_a", "n_disc_b", "x_disc_b")
_BANDIT_POLICIES = ("thompson", "fixed", "oracle", "thompson_triggered")

# A patient matters to the simulation only through the cell 4 * y + 2 * flag_a + flag_b.
_CELL_Y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=bool)
_CELL_FLAG_A = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=bool)
_CELL_FLAG_B = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=bool)
_CELL_DISC = _CELL_FLAG_A != _CELL_FLAG_B


def _day_sizes(n_total: int, days: int) -> np.ndarray:
    """Spread ``n_total`` visits as evenly as possible over ``days`` (earlier days get the remainder)."""
    if days <= 0:
        raise ValueError("days must be positive")
    if n_total < 0:
        raise ValueError("n_total must be non-negative")
    sizes = np.full(days, n_total // days, dtype=np.int64)
    sizes[: n_total % days] += 1
    return sizes


def _check_share(share_b: float) -> None:
    if not 0.0 <= share_b <= 1.0:
        raise ValueError(f"share_b must be in [0, 1], got {share_b!r}")


@dataclass(eq=False)
class Twin:
    """Offline twin built from the scored test patients.

    ``y``, ``flag_a``, ``flag_b``, ``score_a`` and ``patient_ids`` are aligned arrays with one
    entry per test patient; ``p_avoid`` is the efficacy of the intervention in the simulated
    outcome. Arms are coded 0 = variant A and 1 = variant B in every returned array.
    """

    y: np.ndarray
    flag_a: np.ndarray
    flag_b: np.ndarray
    score_a: np.ndarray
    patient_ids: np.ndarray
    p_avoid: float = 0.30
    _cell_probs: np.ndarray = field(init=False, repr=False)
    _patient_codes: np.ndarray = field(init=False, repr=False)
    _n_distinct: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.y = np.asarray(self.y).astype(bool)
        self.flag_a = np.asarray(self.flag_a).astype(bool)
        self.flag_b = np.asarray(self.flag_b).astype(bool)
        self.score_a = np.asarray(self.score_a, dtype=float)
        self.patient_ids = np.asarray(self.patient_ids)
        n = self.y.size
        if n == 0:
            raise ValueError("the twin needs at least one patient")
        for name in ("flag_a", "flag_b", "score_a", "patient_ids"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must be one-dimensional with the same length as y")
        if not 0.0 <= self.p_avoid <= 1.0:
            raise ValueError(f"p_avoid must be in [0, 1], got {self.p_avoid!r}")
        cells = 4 * self.y.astype(np.intp) + 2 * self.flag_a.astype(np.intp) + self.flag_b.astype(np.intp)
        self._cell_probs = np.bincount(cells, minlength=8) / n
        # Patient-level randomisation must give one arm per REAL patient even if a patient
        # appears on several rows, hence codes of the distinct identifiers rather than row numbers.
        ids = self.patient_ids if self.patient_ids.dtype.kind in "iuUS" else self.patient_ids.astype(str)
        distinct, codes = np.unique(ids, return_inverse=True)
        self._patient_codes = codes.astype(np.intp)
        self._n_distinct = int(distinct.size)

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_scored(cls, path_or_frame: Any, p_avoid: float = 0.30) -> Twin:
        """Build the twin from ``test_scored.parquet`` (or an equivalent DataFrame).

        Expected columns: ``patient_nbr``, ``y``, ``score_a``, ``flag_a``, ``flag_b``. pandas is
        imported here rather than at module level so that the statistics library keeps importing
        with numpy and scipy alone.
        """
        if isinstance(path_or_frame, str | Path):
            import pandas as pd

            frame = pd.read_parquet(path_or_frame)
        else:
            frame = path_or_frame
        missing = [c for c in ("patient_nbr", "y", "score_a", "flag_a", "flag_b") if c not in frame.columns]
        if missing:
            raise ValueError(f"scored frame is missing columns: {missing}")
        return cls(
            y=frame["y"].to_numpy(),
            flag_a=frame["flag_a"].to_numpy(),
            flag_b=frame["flag_b"].to_numpy(),
            score_a=frame["score_a"].to_numpy(dtype=float),
            patient_ids=frame["patient_nbr"].astype(str).to_numpy(dtype=str),
            p_avoid=p_avoid,
        )

    @classmethod
    def synthetic(
        cls,
        n_patients: int = 10_000,
        base_rate: float = 0.09,
        capacity_share: float = 0.15,
        signal_a: float = 0.26,
        signal_b: float = 0.57,
        noise_corr: float = 0.4,
        p_avoid: float = 0.30,
        seed: int = 0,
    ) -> Twin:
        """A synthetic population with the same shape as the real scored test split.

        It lets tests and smoke runs exercise every estimator without the dataset. Each model's
        latent score is ``signal * y + noise`` with unit-variance Gaussian noise, so its AUC is
        ``Phi(signal / sqrt(2))``: the defaults give about 0.57 for A and 0.66 for B, as measured
        on the real data. The two noises are correlated (``noise_corr``) because both models read
        the same patient record, which yields a realistic overlap of the two flag sets (roughly
        one patient in five is flagged by exactly one model). Each model flags its top
        ``capacity_share`` of patients, exactly like the call-centre capacity rule.
        """
        if n_patients < 2:
            raise ValueError("n_patients must be at least 2")
        rng = np.random.default_rng(seed)
        y = np.zeros(n_patients, dtype=bool)
        y[: round(base_rate * n_patients)] = True
        rng.shuffle(y)
        shared = rng.standard_normal(n_patients)
        noise_a = shared
        noise_b = noise_corr * shared + np.sqrt(1.0 - noise_corr**2) * rng.standard_normal(n_patients)
        latent_a = signal_a * y + noise_a
        latent_b = signal_b * y + noise_b
        n_flagged = max(1, round(capacity_share * n_patients))

        def top(latent: np.ndarray) -> np.ndarray:
            flags = np.zeros(n_patients, dtype=bool)
            flags[np.argsort(-latent, kind="stable")[:n_flagged]] = True
            return flags

        # A logistic squashing puts the champion score on a probability-like scale near the base rate.
        score_a = 1.0 / (1.0 + np.exp(-(np.log(base_rate / (1.0 - base_rate)) + 0.5 * latent_a)))
        ids = np.array([f"P{i:07d}" for i in range(n_patients)])
        flag_a, flag_b = top(latent_a), top(latent_b)
        return cls(y=y, flag_a=flag_a, flag_b=flag_b, score_a=score_a, patient_ids=ids, p_avoid=p_avoid)

    # ------------------------------------------------------------------ ground truth

    @property
    def n_patients(self) -> int:
        """Number of rows (test patients) visits are drawn from."""
        return int(self.y.size)

    def true_rates(self) -> tuple[float, float]:
        """Exact expected readmission rate of each arm: ``mean(y * (1 - p_avoid * flag_k))``.

        Visits are drawn uniformly with replacement and the responder draw is independent of
        everything else, so this expectation is exact, not an approximation.
        """
        y = self.y.astype(float)
        rate_a = float(np.mean(y * (1.0 - self.p_avoid * self.flag_a)))
        rate_b = float(np.mean(y * (1.0 - self.p_avoid * self.flag_b)))
        return rate_a, rate_b

    def true_effect(self) -> float:
        """Ground-truth intention-to-treat effect ``rate_b - rate_a`` (negative when B is better)."""
        rate_a, rate_b = self.true_rates()
        return rate_b - rate_a

    def discordant_share(self) -> float:
        """Share of patients flagged by exactly one of the two models."""
        return float(np.mean(self.flag_a != self.flag_b))

    # ------------------------------------------------------------------ count-based engine

    def _draw_cells(
        self, n: np.ndarray, flagged_cells: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cell counts and readmission counts for groups of ``n`` independent visits.

        ``flagged_cells`` says in which cells the arm's model calls the patient. A would-be
        readmission (``y = 1``) that is not called is always observed; one that is called is
        observed only when the patient is not a responder, i.e. with probability ``1 - p_avoid``.
        """
        counts = rng.multinomial(n, self._cell_probs)
        events = np.where(_CELL_Y & ~flagged_cells, counts, 0)
        treated = np.flatnonzero(_CELL_Y & flagged_cells)
        events[..., treated] = rng.binomial(counts[..., treated], 1.0 - self.p_avoid)
        return counts, events

    def simulate_ab_many(
        self,
        n_total: int,
        n_reps: int,
        rng: np.random.Generator,
        days: int = 28,
        share_b: float = 0.5,
        null: bool = False,
    ) -> dict[str, np.ndarray]:
        """``n_reps`` independent A/B tests with clone-level randomisation, from sufficient statistics.

        Returns integer arrays of shape ``(n_reps, days)`` holding per-day CUMULATIVE counts:
        ``n_a``, ``n_b`` (visits), ``x_a``, ``x_b`` (readmissions) and the same four quantities
        restricted to discordant patients (``n_disc_a``, ``x_disc_a``, ``n_disc_b``,
        ``x_disc_b``). ``null=True`` simulates an A/A test: both arms act on model A's flags, so
        the true effect is exactly zero while the discordant indicator keeps its meaning.
        """
        _check_share(share_b)
        if n_reps <= 0:
            raise ValueError("n_reps must be positive")
        sizes = _day_sizes(n_total, days)
        n_b = rng.binomial(sizes, share_b, size=(n_reps, days))
        n_a = sizes - n_b
        counts_a, events_a = self._draw_cells(n_a, _CELL_FLAG_A, rng)
        counts_b, events_b = self._draw_cells(n_b, _CELL_FLAG_A if null else _CELL_FLAG_B, rng)
        disc = _CELL_DISC
        daily = {
            "n_a": n_a,
            "n_b": n_b,
            "x_a": events_a.sum(axis=-1),
            "x_b": events_b.sum(axis=-1),
            "n_disc_a": counts_a[..., disc].sum(axis=-1),
            "x_disc_a": events_a[..., disc].sum(axis=-1),
            "n_disc_b": counts_b[..., disc].sum(axis=-1),
            "x_disc_b": events_b[..., disc].sum(axis=-1),
        }
        return {key: np.cumsum(daily[key], axis=1, dtype=np.int64) for key in _COUNT_KEYS}

    # ------------------------------------------------------------------ unit-level engine

    def _simulate_units(
        self, n_total: int, rng: np.random.Generator, days: int, share_b: float, null: bool, unit: str
    ) -> dict[str, np.ndarray]:
        """One experiment with explicit per-visit arrays (needed for patient-level randomisation)."""
        sizes = _day_sizes(n_total, days)
        idx = rng.integers(0, self.n_patients, size=n_total)
        cluster = self._patient_codes[idx]
        if unit == "clone":
            # Every visit is a new virtual patient: its own coin flip and its own responder draw.
            arm_b = rng.random(n_total) < share_b
            responder = rng.random(n_total) < self.p_avoid
        else:
            # The hash of the real patient number with a fresh salt is a fresh random arm per
            # distinct patient; the responder status is a latent property of that same patient
            # (the live user id is "<patient_nbr>:0" for every visit), so repeated visits of a
            # patient are perfectly correlated: this is the with-replacement trap.
            arm_b = (rng.random(self._n_distinct) < share_b)[cluster]
            responder = (rng.random(self._n_distinct) < self.p_avoid)[cluster]
        flag_a = self.flag_a[idx]
        flag_b = self.flag_b[idx]
        called = flag_a if null else np.where(arm_b, flag_b, flag_a)
        y_obs = self.y[idx] & ~(called & responder)
        discordant = flag_a != flag_b
        day = np.repeat(np.arange(days), sizes)

        group = 2 * day + arm_b
        shape = (days, 2)
        n = np.bincount(group, minlength=2 * days).reshape(shape)
        x = np.bincount(group, weights=y_obs, minlength=2 * days).reshape(shape)
        n_disc = np.bincount(group, weights=discordant, minlength=2 * days).reshape(shape)
        x_disc = np.bincount(group, weights=y_obs & discordant, minlength=2 * days).reshape(shape)
        daily = {
            "n_a": n[:, 0],
            "n_b": n[:, 1],
            "x_a": x[:, 0],
            "x_b": x[:, 1],
            "n_disc_a": n_disc[:, 0],
            "x_disc_a": x_disc[:, 0],
            "n_disc_b": n_disc[:, 1],
            "x_disc_b": x_disc[:, 1],
        }
        out = {key: np.cumsum(daily[key]).astype(np.int64) for key in _COUNT_KEYS}
        out.update(
            idx=idx,
            arm=arm_b.astype(np.int8),
            y_obs=y_obs.astype(np.int8),
            day=day,
            discordant=discordant,
            cluster=cluster,
        )
        return out

    def simulate_ab(
        self,
        n_total: int,
        rng: np.random.Generator,
        days: int = 28,
        share_b: float = 0.5,
        null: bool = False,
        unit: str = "clone",
        return_units: bool = False,
    ) -> dict[str, np.ndarray]:
        """Simulate one A/B test and return per-day CUMULATIVE counts (arrays of length ``days``).

        Keys: ``n_a``, ``n_b``, ``x_a``, ``x_b``, ``n_disc_a``, ``x_disc_a``, ``n_disc_b``,
        ``x_disc_b``. With ``return_units=True`` the dict also holds per-visit arrays: ``idx``
        (row of the drawn patient, usable to look up ``score_a``), ``arm`` (0 = A, 1 = B),
        ``y_obs``, ``day``, ``discordant`` and ``cluster`` (integer code of the real patient).

        ``unit="clone"`` randomises every visit independently (the design of the live
        experiment). ``unit="patient"`` makes the arm a deterministic function of the real
        patient, as hashing ``patient_nbr`` would: visits of the same patient then share their
        arm and their outcome, and an analysis that treats visits as independent is invalid.
        ``null=True`` gives an A/A test.
        """
        _check_share(share_b)
        if unit not in ("clone", "patient"):
            raise ValueError(f"unit must be 'clone' or 'patient', got {unit!r}")
        if unit == "clone" and not return_units:
            many = self.simulate_ab_many(n_total, 1, rng, days=days, share_b=share_b, null=null)
            return {key: value[0] for key, value in many.items()}
        out = self._simulate_units(n_total, rng, days, share_b, null, unit)
        if not return_units:
            return {key: out[key] for key in _COUNT_KEYS}
        return out

    # ------------------------------------------------------------------ bandit

    def simulate_bandit(
        self,
        n_total: int,
        rng: np.random.Generator,
        days: int = 28,
        policy: str = "thompson",
        label_delay_days: int = 2,
        min_share: float = 0.05,
        commit_after: int | None = None,
        n_draws: int = 2000,
        return_units: bool = True,
    ) -> dict[str, Any]:
        """Simulate an adaptive experiment whose traffic share is updated once per day.

        The allocation mirrors the router: the share of B is fixed during a day and recomputed
        at the start of the next one from the outcomes received so far, and the outcome of a
        visit of day ``d`` only becomes available ``label_delay_days`` days later (readmission
        labels are delayed), so day ``d`` uses the visits of days ``0 .. d - 1 - label_delay_days``.

        Policies:

        * ``"thompson"``: share of B = posterior probability that B has the lower readmission
          rate, from Beta(1 + readmissions, 1 + non-readmissions) posteriors, clipped to
          ``[min_share, 1 - min_share]``.
        * ``"thompson_triggered"``: the same, but the posteriors only use discordant patients.
          Concordant patients have the same outcome distribution in both arms, so they add
          noise and no signal; removing them lets the bandit learn faster.
        * ``"fixed"``: 50/50 throughout. With ``commit_after=d`` the split is 50/50 until day
          ``d`` and then all traffic goes to the arm with the lower observed rate over the
          exploration phase (explore-then-commit, i.e. what an A/B test does once it ends; the
          complete outcomes of the exploration phase are used, as a finished test would).
        * ``"oracle"``: all traffic to the truly better arm from the first day (lower bound).

        Returns per-day arrays ``share_b`` (also under ``propensity_b``), cumulative ``n_a``,
        ``n_b``, ``x_a``, ``x_b`` with their per-day increments under ``*_daily``,
        ``regret_daily`` and ``cumulative_regret``, plus the scalars ``final_share_b`` and
        ``true_effect``. Regret is the expected number of extra readmissions relative to sending
        every patient to B: each patient served by A contributes the exact expected difference
        ``E[y_obs | A] - E[y_obs | B]`` given their cell, so the curves carry no outcome noise.
        With ``return_units=True`` the per-visit arrays needed for inverse-propensity weighting
        are included: ``arm`` (0 = A, 1 = B), ``y_obs``, ``day`` and ``propensity`` (probability
        with which the visit was assigned to the arm it received). Visits are exchangeable within
        a day and arm, so these arrays are expanded from the counts.
        """
        if policy not in _BANDIT_POLICIES:
            raise ValueError(f"policy must be one of {_BANDIT_POLICIES}, got {policy!r}")
        if commit_after is not None and policy != "fixed":
            raise ValueError("commit_after is only meaningful with policy='fixed'")
        if commit_after is not None and not 0 < commit_after <= days:
            raise ValueError("commit_after must be in 1..days")
        if label_delay_days < 0:
            raise ValueError("label_delay_days must be non-negative")
        sizes = _day_sizes(n_total, days)
        true_effect = self.true_effect()
        # Expected extra readmissions when a patient of a given cell is served by A instead of B.
        cell_regret = _CELL_Y * self.p_avoid * (_CELL_FLAG_B.astype(float) - _CELL_FLAG_A)
        disc = _CELL_DISC

        share = np.empty(days)
        n = np.zeros((days, 2), dtype=np.int64)
        x = np.zeros((days, 2), dtype=np.int64)
        n_disc = np.zeros((days, 2), dtype=np.int64)
        x_disc = np.zeros((days, 2), dtype=np.int64)
        regret = np.zeros(days)
        committed_share: float | None = None

        for d in range(days):
            if policy == "oracle":
                share[d] = 1.0 if true_effect <= 0.0 else 0.0
            elif policy == "fixed":
                if commit_after is not None and d >= commit_after:
                    if committed_share is None:
                        seen_n = n[:commit_after].sum(axis=0)
                        seen_x = x[:commit_after].sum(axis=0)
                        rates = seen_x / np.maximum(seen_n, 1)
                        # A tie keeps the champion: the challenger has to earn the switch.
                        committed_share = 1.0 if rates[1] < rates[0] else 0.0
                    share[d] = committed_share
                else:
                    share[d] = 0.5
            else:
                labelled_days = d - label_delay_days
                if labelled_days <= 0:
                    share[d] = 0.5
                else:
                    src_n, src_x = (n_disc, x_disc) if policy == "thompson_triggered" else (n, x)
                    seen_n = src_n[:labelled_days].sum(axis=0)
                    seen_x = src_x[:labelled_days].sum(axis=0)
                    share[d] = thompson_share(
                        seen_x[0],
                        seen_n[0] - seen_x[0],
                        seen_x[1],
                        seen_n[1] - seen_x[1],
                        rng,
                        n_draws=n_draws,
                        min_share=min_share,
                    )
            day_b = int(rng.binomial(sizes[d], share[d]))
            day_n = np.array([sizes[d] - day_b, day_b])
            counts_a, events_a = self._draw_cells(day_n[0], _CELL_FLAG_A, rng)
            counts_b, events_b = self._draw_cells(day_n[1], _CELL_FLAG_B, rng)
            n[d] = day_n
            x[d] = events_a.sum(), events_b.sum()
            n_disc[d] = counts_a[disc].sum(), counts_b[disc].sum()
            x_disc[d] = events_a[disc].sum(), events_b[disc].sum()
            regret[d] = float(counts_a @ cell_regret)

        out: dict[str, Any] = {
            "policy": policy,
            "share_b": share,
            "propensity_b": share.copy(),
            "n_a": np.cumsum(n[:, 0]),
            "n_b": np.cumsum(n[:, 1]),
            "x_a": np.cumsum(x[:, 0]),
            "x_b": np.cumsum(x[:, 1]),
            "n_a_daily": n[:, 0].copy(),
            "n_b_daily": n[:, 1].copy(),
            "x_a_daily": x[:, 0].copy(),
            "x_b_daily": x[:, 1].copy(),
            "n_disc_a": np.cumsum(n_disc[:, 0]),
            "n_disc_b": np.cumsum(n_disc[:, 1]),
            "x_disc_a": np.cumsum(x_disc[:, 0]),
            "x_disc_b": np.cumsum(x_disc[:, 1]),
            "regret_daily": regret,
            "cumulative_regret": np.cumsum(regret),
            "final_share_b": float(share[-1]),
            "true_effect": true_effect,
        }
        if return_units:
            # Blocks are ordered (day 0, A), (day 0, B), (day 1, A), ... ; inside a block the
            # readmitted visits come first, which is immaterial because they are exchangeable.
            block_sizes = n.ravel()
            block_events = x.ravel()
            out["day"] = np.repeat(np.repeat(np.arange(days), 2), block_sizes)
            out["arm"] = np.repeat(np.tile(np.array([0, 1], dtype=np.int8), days), block_sizes)
            out["propensity"] = np.repeat(np.column_stack([1.0 - share, share]).ravel(), block_sizes)
            outcome_runs = np.column_stack([block_events, block_sizes - block_events]).ravel()
            out["y_obs"] = np.repeat(np.tile(np.array([1, 0], dtype=np.int8), 2 * days), outcome_runs)
        return out
