"""
Unit tests for src.features.sampling — CUSUM event sampler.
Deterministic synthetic data only. No network. No randomness.

Run with:  python -m tests.test_sampling_unit
"""

from __future__ import annotations

import sys
import traceback

import numpy as np
import pandas as pd

from src.features.sampling import (
    cusum_events,
    build_static_thresholds,
    build_volatility_scaled_thresholds,
    _cusum_inner,
    CUSUMSamplerError,
)


PASSED = 0
FAILED = 0


def expect(name, fn):
    global PASSED, FAILED
    try:
        fn()
        print(f"  [PASS] {name}")
        PASSED += 1
    except AssertionError as e:
        print(f"  [FAIL] {name}: {e}")
        FAILED += 1
    except Exception as e:
        print(f"  [ERROR] {name}: {type(e).__name__}: {e}")
        traceback.print_exc()
        FAILED += 1


def expect_raises(name, exc_type, fn):
    global PASSED, FAILED
    try:
        fn()
        print(f"  [FAIL] {name}: expected {exc_type.__name__}, no raise")
        FAILED += 1
    except exc_type:
        print(f"  [PASS] {name}: raised {exc_type.__name__}")
        PASSED += 1
    except Exception as e:
        print(f"  [FAIL] {name}: expected {exc_type.__name__}, got {type(e).__name__}: {e}")
        FAILED += 1


def section(t):
    print(f"\n[group] {t}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_price_df(prices, base_ts="2024-06-03 13:30:00", interval_s=1):
    n = len(prices)
    ts = pd.date_range(start=pd.Timestamp(base_ts, tz="UTC"),
                       periods=n, freq=f"{interval_s}s")
    return pd.DataFrame({"timestamp": ts, "mid": np.asarray(prices, dtype="float64")})


# ---------------------------------------------------------------------------
# build_static_thresholds
# ---------------------------------------------------------------------------

def test_static_thresholds():
    section("build_static_thresholds")

    expect("constant after warm-up; first element disabled", lambda: _arr_eq(
        build_static_thresholds(5, 0.001),
        [0.0, 0.001, 0.001, 0.001, 0.001],
    ))
    expect("n=0 -> empty", lambda: _arr_eq(
        build_static_thresholds(0, 0.001), []
    ))
    expect_raises("non-positive threshold raises",
                  CUSUMSamplerError, lambda: build_static_thresholds(5, 0.0))


# ---------------------------------------------------------------------------
# build_volatility_scaled_thresholds
# ---------------------------------------------------------------------------

def test_vol_thresholds():
    section("build_volatility_scaled_thresholds")

    def case_warmup_zero():
        # First `window` indices have zero threshold (no history to compute std)
        n = 50
        rets = np.full(n, 0.001, dtype="float64")  # constant returns -> std=0
        thr = build_volatility_scaled_thresholds(rets, k=2.0, window=10)
        # Constant returns have std=0, so threshold should be 0 throughout
        # (zero-std treated as "not valid" in our impl).
        assert (thr == 0.0).all(), f"expected all zeros for constant returns, max {thr.max()}"

    expect("constant returns -> all-zero thresholds (std=0 treated as invalid)", case_warmup_zero)

    def case_oscillating():
        # Alternating +eps, -eps -> sample std uses (n-1) Bessel correction.
        # For n=window=10, std = eps * sqrt(n/(n-1)) = eps * sqrt(10/9).
        # k=2 -> threshold ~= 2 * eps * sqrt(10/9).
        eps = 0.001
        window = 10
        rets = np.array([eps, -eps] * 50, dtype="float64")
        thr = build_volatility_scaled_thresholds(rets, k=2.0, window=window)
        assert (thr[:10] == 0.0).all(), "warm-up not zero"
        expected = 2.0 * eps * np.sqrt(window / (window - 1))
        late = thr[20:]
        assert np.allclose(late, expected, atol=1e-6), \
            f"expected ~{expected:.6f}, got mean {late.mean():.6f}"

    expect("alternating +/- eps -> threshold ~= 2*eps*sqrt(n/(n-1)) after warmup",
           case_oscillating)

    expect_raises("k <= 0 raises", CUSUMSamplerError,
                  lambda: build_volatility_scaled_thresholds(np.zeros(50), k=0.0, window=10))
    expect_raises("window < 2 raises", CUSUMSamplerError,
                  lambda: build_volatility_scaled_thresholds(np.zeros(50), k=1.0, window=1))


# ---------------------------------------------------------------------------
# _cusum_inner — direct loop tests
# ---------------------------------------------------------------------------

def test_cusum_inner_constant_price():
    section("_cusum_inner: zero returns")

    n = 100
    log_returns = np.zeros(n, dtype="float64")
    thresholds = build_static_thresholds(n, 0.001)
    idx, side, move, thr = _cusum_inner(log_returns, thresholds)

    expect("zero returns produce no events", lambda: _arr_eq(idx, []))


def test_cusum_inner_monotonic_ramp():
    section("_cusum_inner: monotonic ramp")

    # Each step is +0.0005; threshold 0.0010 -> events every 2 steps
    n = 21  # indices 0..20
    log_returns = np.zeros(n, dtype="float64")
    log_returns[1:] = 0.0005   # 20 positive steps
    thresholds = build_static_thresholds(n, 0.0010)

    idx, side, move, thr = _cusum_inner(log_returns, thresholds)
    # After each event, S+ resets to 0; cumulative needs 2 steps of +0.0005 to
    # cross 0.0010 again. Steps to first emit: r1=0.0005 (S+=0.0005), r2=0.0005 (S+=0.0010 >= h) -> emit at idx 2.
    # Next: r3 -> 0.0005, r4 -> 0.0010 -> emit at idx 4. Etc.
    expected_indices = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]

    expect("monotonic ramp emits at every threshold-multiple",
           lambda: _arr_eq(idx, expected_indices))
    expect("all events on +1 side",
           lambda: _arr_eq(side, [1] * len(expected_indices)))


def test_cusum_inner_oscillation():
    section("_cusum_inner: symmetric oscillation cancels")

    n = 100
    log_returns = np.zeros(n, dtype="float64")
    # Alternating +0.0003, -0.0003: each S+ rises to 0.0003 then falls back to 0
    log_returns[1:] = np.tile([0.0003, -0.0003], (n - 1) // 2 + 1)[: n - 1]
    thresholds = build_static_thresholds(n, 0.0010)

    idx, side, move, thr = _cusum_inner(log_returns, thresholds)
    expect("oscillation below threshold emits no events",
           lambda: _arr_eq(idx, []))


def test_cusum_inner_jump():
    section("_cusum_inner: single jump")

    n = 20
    log_returns = np.zeros(n, dtype="float64")
    log_returns[10] = 0.005   # large positive jump
    thresholds = build_static_thresholds(n, 0.0010)

    idx, side, move, thr = _cusum_inner(log_returns, thresholds)
    expect("single +0.005 jump emits one +1 event at idx 10",
           lambda: _arr_eq(idx, [10]) and _arr_eq(side, [1]))


def test_cusum_inner_negative_drift():
    section("_cusum_inner: negative drift")

    n = 21
    log_returns = np.zeros(n, dtype="float64")
    log_returns[1:] = -0.0005
    thresholds = build_static_thresholds(n, 0.0010)

    idx, side, move, thr = _cusum_inner(log_returns, thresholds)
    expect("negative drift emits -1 events every 2 steps", lambda: (
        _arr_eq(idx, [2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
        and _arr_eq(side, [-1] * 10)
    ))


def test_cusum_inner_independence():
    section("_cusum_inner: positive and negative sums are independent")

    # First half: +0.0005 each (5 events expected on +1)
    # Second half: -0.0005 each (5 events expected on -1)
    n = 21
    log_returns = np.zeros(n, dtype="float64")
    log_returns[1:11] = 0.0005   # 10 positive steps
    log_returns[11:21] = -0.0005 # 10 negative steps
    thresholds = build_static_thresholds(n, 0.0010)
    idx, side, move, thr = _cusum_inner(log_returns, thresholds)

    expect("first half: 5 +1 events", lambda: (
        _arr_eq(idx[:5], [2, 4, 6, 8, 10])
        and _arr_eq(side[:5], [1] * 5)
    ))
    # The second half: after the last +1 emit at idx=10, S+ resets. Negative
    # returns then accumulate S- to -0.0010 over 2 steps (idx 11->-0.0005, idx 12->-0.0010 emit).
    expect("second half: 5 -1 events at idx 12,14,...,20", lambda: (
        _arr_eq(idx[5:], [12, 14, 16, 18, 20])
        and _arr_eq(side[5:], [-1] * 5)
    ))


def test_cusum_inner_nan_skip():
    section("_cusum_inner: NaN returns are skipped")

    n = 10
    log_returns = np.array([0, 0.0005, np.nan, 0.0005, 0, 0, 0, 0, 0, 0], dtype="float64")
    thresholds = build_static_thresholds(n, 0.0010)
    idx, side, move, thr = _cusum_inner(log_returns, thresholds)
    # NaN at idx 2 is skipped. r1=+0.0005, r3=+0.0005, cumulative = 0.0010 -> emit at idx 3.
    expect("NaN return is silently skipped",
           lambda: _arr_eq(idx, [3]) and _arr_eq(side, [1]))


# ---------------------------------------------------------------------------
# cusum_events public API
# ---------------------------------------------------------------------------

def test_public_api_dataframe_input():
    section("cusum_events: DataFrame input")

    # Build prices with log-step LARGER than half the threshold so even with
    # IEEE-754 round-off error each pair of returns crosses the threshold.
    # We use log_step=0.0006 and threshold=0.0010: 2 steps cumulate to 0.0012
    # > 0.0010, robust to ~1e-15 FP drift over 20 steps.
    base = 100.0
    n = 21
    log_step = 0.0006
    prices = [base * np.exp(log_step * i) for i in range(n)]
    df = _make_price_df(prices, interval_s=1)

    events, stats = cusum_events(df, threshold=0.0010)

    def _check_count():
        assert stats.n_events == 10, f"expected 10 events, got {stats.n_events}"
    expect("ramp 0.0006/step with threshold 0.001 -> 10 events", _check_count)

    def _check_sides():
        assert stats.n_pos == 10 and stats.n_neg == 0, \
            f"expected 10 pos / 0 neg, got {stats.n_pos} / {stats.n_neg}"
    expect("all events on +1 side", _check_sides)

    def _check_timestamps_in_input():
        in_input = events["timestamp"].isin(df["timestamp"]).all()
        assert in_input, "emitted timestamp not in input timestamps"
    expect("event timestamps come from input timestamps", _check_timestamps_in_input)


def test_public_api_series_input():
    section("cusum_events: Series input")

    n = 21
    base = 100.0
    log_step = 0.0008
    prices = [base * np.exp(log_step * i) for i in range(n)]
    ts = pd.date_range("2024-06-03 13:30:00", periods=n, freq="1s", tz="UTC")
    s = pd.Series(prices, index=ts)
    events, stats = cusum_events(s, threshold=0.0010)

    def _check():
        assert stats.n_events == 10, f"expected 10, got {stats.n_events}"
    expect("Series input: ramp 0.0008/step with threshold 0.001 -> 10 events", _check)


def test_public_api_validation():
    section("cusum_events: input validation")

    expect_raises("must specify exactly one threshold mode", CUSUMSamplerError,
                  lambda: cusum_events(_make_price_df([100, 100, 100]),
                                        threshold=0.001, threshold_k=2.0))
    expect_raises("must specify at least one threshold mode", CUSUMSamplerError,
                  lambda: cusum_events(_make_price_df([100, 100, 100])))
    expect_raises("non-positive prices rejected", CUSUMSamplerError,
                  lambda: cusum_events(_make_price_df([100, -1, 100]), threshold=0.001))
    expect_raises("non-finite prices rejected", CUSUMSamplerError,
                  lambda: cusum_events(_make_price_df([100, np.inf, 100]), threshold=0.001))


def test_public_api_empty():
    section("cusum_events: empty input")

    events, stats = cusum_events(_make_price_df([]), threshold=0.001)
    expect("empty input -> empty events", lambda: len(events) == 0
           or _raise(f"events: {len(events)}"))
    expect("empty input -> stats.n_input=0",
           lambda: stats.n_input == 0 and stats.n_events == 0
                   or _raise(f"stats: {stats}"))


def test_lookahead_safety():
    section("cusum_events: vol-scaled threshold has no lookahead")

    # Build two price series: identical for the first 50 ticks, divergent later.
    n = 100
    base_prices = [100.0 + 0.001 * i for i in range(50)]
    a = base_prices + [100.05 + 0.001 * i for i in range(50)]   # continues drift
    b = base_prices + [200.0 - 0.5 * i for i in range(50)]      # huge drop

    df_a = _make_price_df(a, interval_s=1)
    df_b = _make_price_df(b, interval_s=1)

    events_a, _ = cusum_events(df_a, threshold_k=2.0, threshold_window=20)
    events_b, _ = cusum_events(df_b, threshold_k=2.0, threshold_window=20)

    # For the first 50 ticks the series are identical, so the events emitted
    # within that window must be identical.
    a_first = events_a[events_a["event_idx"] < 50]
    b_first = events_b[events_b["event_idx"] < 50]

    expect("first-50 events identical between divergent futures (no lookahead)",
           lambda: a_first.reset_index(drop=True).equals(b_first.reset_index(drop=True))
                   or _raise(f"diverged: {len(a_first)} vs {len(b_first)}"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _arr_eq(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.size == 0 and b.size == 0:
        return True
    return np.allclose(a.astype("float64"), b.astype("float64"), atol=1e-9)


def assert_eq(a, b):
    if a != b:
        raise AssertionError(f"{a} != {b}")
    return True


def _raise(msg):
    raise AssertionError(msg)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("CUSUM sampling — unit tests (no network)")
    print("=" * 72)

    test_static_thresholds()
    test_vol_thresholds()
    test_cusum_inner_constant_price()
    test_cusum_inner_monotonic_ramp()
    test_cusum_inner_oscillation()
    test_cusum_inner_jump()
    test_cusum_inner_negative_drift()
    test_cusum_inner_independence()
    test_cusum_inner_nan_skip()
    test_public_api_dataframe_input()
    test_public_api_series_input()
    test_public_api_validation()
    test_public_api_empty()
    test_lookahead_safety()

    print("\n" + "=" * 72)
    print(f"RESULTS: {PASSED} passed, {FAILED} failed")
    print("=" * 72)
    sys.exit(0 if FAILED == 0 else 1)


if __name__ == "__main__":
    main()
