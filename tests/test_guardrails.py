"""Tests of the guardrail rules shared by the live analyzer and the offline analysis."""

from __future__ import annotations

import math

import numpy as np
import pytest

from readmit_ab.stats import (
    CAPACITY_TOLERANCE,
    LATENCY_GUARDRAIL_P95_MS,
    capacity_parity_ok,
    latency_guardrail,
)


def test_thresholds_are_the_pre_registered_ones() -> None:
    assert LATENCY_GUARDRAIL_P95_MS == 100.0
    assert CAPACITY_TOLERANCE == 0.015


def test_single_requests_bound_the_absolute_p95_of_the_challenger() -> None:
    rows_a = np.linspace(5.0, 15.0, 200)
    check = latency_guardrail(rows_a, rows_a + 80.0)
    assert check.mode == "single" and check.rule == "p95(B) <= budget"
    assert check.n_rows == check.n_calls == {"a": 200, "b": 200}
    assert check.p95_ms["b"] == pytest.approx(np.percentile(rows_a + 80.0, 95))
    assert check.guarded_ms == pytest.approx(check.p95_ms["b"])
    assert check.p95_diff_ms == pytest.approx(80.0)
    assert check.passed and check.evaluable
    assert not latency_guardrail(rows_a, rows_a + 90.0).passed  # p95 of B = 104.5 ms


def test_batch_calls_bound_what_the_challenger_adds() -> None:
    calls_a = np.linspace(300.0, 400.0, 30)
    rows_a = np.repeat(calls_a, 512)  # every patient of a batch logs the duration of the batch call
    check = latency_guardrail(rows_a, np.repeat(calls_a + 50.0, 512))
    assert check.mode == "batch" and "batch" in check.rule
    assert check.n_rows == {"a": 30 * 512, "b": 30 * 512} and check.n_calls == {"a": 30, "b": 30}
    assert check.p95_ms["a"] == pytest.approx(np.percentile(calls_a, 95))  # over calls, not rows
    assert check.guarded_ms == pytest.approx(50.0) and check.passed  # 445 ms absolute would fail
    assert check.values["a"].size == 30
    slow = latency_guardrail(rows_a, np.repeat(calls_a + 137.0, 512))
    assert slow.guarded_ms == pytest.approx(137.0) and not slow.passed


def test_one_batched_arm_is_enough_to_switch_mode() -> None:
    singles = np.linspace(5.0, 15.0, 100)
    batched = np.repeat([300.0, 310.0, 320.0], 40)
    assert latency_guardrail(singles, batched).mode == "batch"
    assert latency_guardrail(np.repeat([10.0, 11.0], 9), np.repeat([10.0, 11.0], 9)).mode == "single"  # < 20


def test_too_little_data_is_not_a_pass() -> None:
    for rows_a, rows_b in (([], []), ([10.0, 11.0], [12.0]), ([10.0], [12.0, 13.0])):
        check = latency_guardrail(rows_a, rows_b)
        assert not check.passed and not check.evaluable
        assert math.isnan(check.guarded_ms) and math.isnan(check.p95_diff_ms)
    assert math.isnan(latency_guardrail([], [12.0]).p95_ms["a"])
    assert latency_guardrail([], [12.0]).p95_ms["b"] == pytest.approx(12.0)
    ignored = latency_guardrail([10.0, math.nan, 12.0], [11.0, 13.0, math.inf])
    assert ignored.n_rows == {"a": 2, "b": 2} and ignored.passed


def test_capacity_parity_tolerance() -> None:
    assert capacity_parity_ok(0.15, 0.15)
    assert capacity_parity_ok(0.15, 0.16) and capacity_parity_ok(0.16, 0.15)
    assert not capacity_parity_ok(0.15, 0.17) and not capacity_parity_ok(0.17, 0.15)
    assert not capacity_parity_ok(math.nan, 0.15)
    assert capacity_parity_ok(0.15, 0.17, tolerance=0.05)
