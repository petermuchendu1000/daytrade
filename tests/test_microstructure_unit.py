"""
Unit tests for src.features.microstructure_clean.

Pure deterministic synthetic data — no network, no fixtures, no randomness.
Each test feeds known input and asserts the expected output explicitly.

Run with:  python -m tests.test_microstructure_clean_unit
"""

from __future__ import annotations

import sys
import traceback

import numpy as np
import pandas as pd

from src.features.microstructure import (
    classify_tick_direction,
    classify_by_quote,
    compute_tick_imbalance,
    compute_tick_imbalance_multi_window,
    compute_signed_tick_delta,
    compute_tick_intensity,
    compute_session_twap,
    compute_spread_features,
    compute_realized_volatility,
    compute_bipower_variation,
    compute_amihud_count,
    build_microstructure_features,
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


def section(title):
    print(f"\n[group] {title}")


# ---------------------------------------------------------------------------
# Helpers to build synthetic ticks
# ---------------------------------------------------------------------------

def _make_ticks(prices, spreads=None, base_ts="2024-06-03 13:30:00", interval_ms=1000):
    """Build a DataFrame of synthetic ticks with given mid prices."""
    n = len(prices)
    if spreads is None:
        spreads = [0.30] * n
    ts = pd.date_range(start=pd.Timestamp(base_ts, tz="UTC"),
                       periods=n, freq=f"{interval_ms}ms")
    mids = np.asarray(prices, dtype="float64")
    spr = np.asarray(spreads, dtype="float64")
    bid = mids - spr / 2
    ask = mids + spr / 2
    return pd.DataFrame({
        "timestamp": ts,
        "bid":      bid,
        "ask":      ask,
        "mid":      mids,
        "spread":   spr,
        # Include volume cols populated with garbage to verify they're ignored
        "ask_vol":  np.full(n, 999.0),
        "bid_vol":  np.full(n, 999.0),
    })


# ---------------------------------------------------------------------------
# classify_tick_direction
# ---------------------------------------------------------------------------

def test_classify_tick_direction():
    section("classify_tick_direction")

    expect("monotonic up -> all +1 (after first tick filled to +1)", lambda: _eq_arr(
        classify_tick_direction(_make_ticks([100.0, 100.1, 100.2, 100.3])).values,
        [1.0, 1.0, 1.0, 1.0],
    ))
    expect("monotonic down -> +1, -1, -1, -1 (first tick has no predecessor)", lambda: _eq_arr(
        classify_tick_direction(_make_ticks([100.0, 99.9, 99.8, 99.7])).values,
        [1.0, -1.0, -1.0, -1.0],
    ))
    expect("alternating up/down", lambda: _eq_arr(
        classify_tick_direction(_make_ticks([100.0, 100.1, 100.0, 100.1, 100.0])).values,
        [1.0, 1.0, -1.0, 1.0, -1.0],
    ))
    expect("zero-tick filled forward from previous", lambda: _eq_arr(
        classify_tick_direction(_make_ticks([100.0, 100.1, 100.1, 100.1, 100.0])).values,
        [1.0, 1.0, 1.0, 1.0, -1.0],
    ))


# ---------------------------------------------------------------------------
# classify_by_quote
# ---------------------------------------------------------------------------

def test_classify_by_quote():
    section("classify_by_quote")

    def case_above_midpoint():
        ticks = _make_ticks([100.10], spreads=[0.20])
        # bid=100.0, ask=100.2, midpoint=100.1, mid=100.1 → on midpoint
        # Tie -> falls back to tick rule -> +1 (no predecessor, defaults to +1)
        d = classify_by_quote(ticks).values
        assert d[0] == 1.0, f"expected +1 (tick fallback default), got {d[0]}"

    expect("mid at midpoint falls back to tick rule (default +1)", case_above_midpoint)

    def case_strict_above():
        ticks = _make_ticks([100.0])
        # spread 0.30, bid=99.85, ask=100.15, midpoint=100.0
        # mid=100.0 == midpoint → tie → tick rule → +1
        # Now alter: set mid = 100.05 by editing
        ticks.loc[0, "mid"] = 100.05  # above midpoint 100.0
        d = classify_by_quote(ticks).values
        assert d[0] == 1.0, f"expected +1 (mid above midpoint), got {d[0]}"

    expect("mid strictly above midpoint -> +1", case_strict_above)

    def case_strict_below():
        ticks = _make_ticks([100.0])
        ticks.loc[0, "mid"] = 99.95  # below midpoint 100.0
        d = classify_by_quote(ticks).values
        assert d[0] == -1.0, f"expected -1, got {d[0]}"

    expect("mid strictly below midpoint -> -1", case_strict_below)


# ---------------------------------------------------------------------------
# compute_tick_imbalance
# ---------------------------------------------------------------------------

def test_tick_imbalance():
    section("compute_tick_imbalance")

    def case_all_up():
        # 5 strictly up-ticks, 1-second apart, 30s window
        ticks = _make_ticks([100.0, 100.1, 100.2, 100.3, 100.4],
                            base_ts="2024-06-03 13:30:00", interval_ms=1000)
        ticks["direction"] = classify_by_quote(ticks)
        # First tick has no predecessor; classify_by_quote uses bid/ask which
        # places mid=100.0 at midpoint, so first tick = +1 from tick fallback
        result = compute_tick_imbalance(ticks, window_seconds=30)
        # All +1 -> imbalance should be +1 throughout
        assert (result == 1.0).all(), f"expected all +1, got {result.tolist()}"

    expect("all up-ticks -> imbalance = +1", case_all_up)

    def case_alternating():
        # Alternating up/down. Note: classify_by_quote with default spread
        # places mid at the bid/ask midpoint, so it falls back to tick rule.
        # The FIRST tick has no predecessor and defaults to +1, biasing slightly
        # positive. With many ticks the bias washes out — verify it stays small.
        n_pairs = 100
        prices = []
        for i in range(n_pairs):
            prices.append(100.0)
            prices.append(100.1)
        ticks = _make_ticks(prices, interval_ms=200)  # 200ms apart, 200 ticks total
        ticks["direction"] = classify_by_quote(ticks)
        result = compute_tick_imbalance(ticks, window_seconds=30)
        # 30s window with ticks every 200ms holds ~150 ticks. With many
        # alternations and only a single first-tick bias, imbalance is small.
        last = float(result.iloc[-1])
        assert abs(last) < 0.05, f"expected near 0, got {last}"

    expect("alternating with many ticks -> imbalance ~= 0", case_alternating)

    def case_range_bounded():
        # Imbalance should always be within [-1, +1]
        prices = [100.0 + 0.01 * (i % 5) for i in range(50)]
        ticks = _make_ticks(prices, interval_ms=500)
        ticks["direction"] = classify_by_quote(ticks)
        result = compute_tick_imbalance(ticks, window_seconds=30)
        assert result.between(-1.0, 1.0).all(), f"out of range: {result.min()}, {result.max()}"

    expect("imbalance always in [-1, +1]", case_range_bounded)


# ---------------------------------------------------------------------------
# compute_signed_tick_delta
# ---------------------------------------------------------------------------

def test_signed_tick_delta():
    section("compute_signed_tick_delta")

    def case_cumulative_up():
        ticks = _make_ticks([100.0, 100.1, 100.2, 100.3, 100.4])
        result = compute_signed_tick_delta(ticks, reset_session=True)
        std = result["signed_tick_delta"].values.tolist()
        # All +1 ticks -> cumulative 1, 2, 3, 4, 5
        assert std == [1.0, 2.0, 3.0, 4.0, 5.0], f"got {std}"

    expect("monotonic up -> cumulative 1..5", case_cumulative_up)

    def case_alternating_cumulative():
        ticks = _make_ticks([100.0, 100.1, 100.0, 100.1, 100.0])
        result = compute_signed_tick_delta(ticks, reset_session=True)
        std = result["signed_tick_delta"].values.tolist()
        # +1, +1, -1, +1, -1 -> 1, 2, 1, 2, 1
        assert std == [1.0, 2.0, 1.0, 2.0, 1.0], f"got {std}"

    expect("alternating -> 1,2,1,2,1", case_alternating_cumulative)

    def case_session_reset():
        # Two ticks one day, two ticks next day -> cumsum resets
        ts1 = pd.Timestamp("2024-06-03 23:59:00", tz="UTC")
        ts2 = pd.Timestamp("2024-06-04 00:00:30", tz="UTC")  # next session
        ts3 = pd.Timestamp("2024-06-04 00:01:00", tz="UTC")
        ticks = pd.DataFrame({
            "timestamp": [ts1, ts2, ts3],
            "bid":       [99.85, 99.95, 100.05],
            "ask":       [100.15, 100.25, 100.35],
            "mid":       [100.0, 100.1, 100.2],
            "spread":    [0.30, 0.30, 0.30],
            "ask_vol":   [1.0, 1.0, 1.0],
            "bid_vol":   [1.0, 1.0, 1.0],
        })
        result = compute_signed_tick_delta(ticks, reset_session=True, session_reset_hour_utc=0)
        std = result["signed_tick_delta"].values.tolist()
        # Session 1 (06-03): tick1 +1 -> 1
        # Session 2 (06-04): tick2 +1 -> 1, tick3 +1 -> 2
        assert std == [1.0, 1.0, 2.0], f"got {std}"

    expect("cumulative resets at session boundary (UTC midnight)", case_session_reset)


# ---------------------------------------------------------------------------
# compute_tick_intensity
# ---------------------------------------------------------------------------

def test_tick_intensity():
    section("compute_tick_intensity")

    def case_one_per_second():
        # 60 ticks at 1-second intervals -> 1.0 ticks/sec for 60s window
        n = 60
        ticks = _make_ticks([100.0 + i * 0.01 for i in range(n)], interval_ms=1000)
        result = compute_tick_intensity(ticks, windows_seconds=(60,))
        last = float(result["tick_intensity_60s"].iloc[-1])
        assert abs(last - 1.0) < 0.05, f"expected ~1.0/s, got {last}"

    expect("60 ticks/60s -> 1.0/s", case_one_per_second)

    def case_burst():
        # 100 ticks in 10s -> 10/s for 10s window
        n = 100
        ticks = _make_ticks([100.0 + i * 0.001 for i in range(n)], interval_ms=100)
        result = compute_tick_intensity(ticks, windows_seconds=(10,))
        last = float(result["tick_intensity_10s"].iloc[-1])
        assert abs(last - 10.0) < 0.5, f"expected ~10.0/s, got {last}"

    expect("100 ticks in 10s -> 10/s", case_burst)


# ---------------------------------------------------------------------------
# compute_session_twap
# ---------------------------------------------------------------------------

def test_session_twap():
    section("compute_session_twap")

    def case_constant_price():
        ticks = _make_ticks([100.0] * 10, interval_ms=1000)
        out = compute_session_twap(ticks)
        # First tick: dt=0, twap = mid (fallback). All subsequent: TWAP = 100.0.
        assert (out["twap"].values == 100.0).all(), f"got {out['twap'].values}"
        assert (out["twap_dev"].values == 0.0).all(), "deviation should be 0"

    expect("constant price -> twap = price, dev = 0", case_constant_price)

    def case_step_change():
        # Half at 100, half at 110: twap should converge between them
        prices = [100.0] * 5 + [110.0] * 5
        ticks = _make_ticks(prices, interval_ms=1000)
        out = compute_session_twap(ticks)
        twap_last = float(out["twap"].iloc[-1])
        # Roughly halfway between 100 and 110 (with weight on time-elapsed only;
        # first tick contributes 0 weight)
        assert 100.0 < twap_last < 110.0, f"twap last out of range: {twap_last}"

    expect("step from 100 to 110 -> twap between them", case_step_change)


# ---------------------------------------------------------------------------
# compute_spread_features
# ---------------------------------------------------------------------------

def test_spread_features():
    section("compute_spread_features")

    def case_constant_spread():
        ticks = _make_ticks([100.0] * 250, spreads=[0.30] * 250, interval_ms=1000)
        out = compute_spread_features(ticks, percentile_window=200)
        # zscore should be 0 (or NaN where window not full) — definitely not raise
        # After window fills, zscore should be 0 since spread is constant
        z = out["spread_zscore"].iloc[-1]
        assert pd.isna(z) or abs(z) < 1e-6, f"expected ~0 zscore, got {z}"

    expect("constant spread -> zscore = 0", case_constant_spread)

    def case_spread_spike():
        spreads = [0.30] * 200 + [3.0]  # 10x spike at end
        ticks = _make_ticks([100.0] * 201, spreads=spreads, interval_ms=1000)
        out = compute_spread_features(ticks, percentile_window=200)
        z_last = float(out["spread_zscore"].iloc[-1])
        assert z_last > 5, f"expected large positive zscore, got {z_last}"

    expect("spread spike -> large positive zscore", case_spread_spike)


# ---------------------------------------------------------------------------
# compute_realized_volatility
# ---------------------------------------------------------------------------

def test_realized_vol():
    section("compute_realized_volatility")

    def case_constant_price():
        ticks = _make_ticks([100.0] * 60, interval_ms=1000)
        out = compute_realized_volatility(ticks, windows_seconds=(30,))
        # log_ret of constant = 0; rolling std = 0
        rv = out["rvol_30s"].dropna()
        assert (rv == 0.0).all(), f"expected 0, got non-zero in rv"

    expect("constant price -> realized vol = 0", case_constant_price)

    def case_oscillation():
        # Sine-wave-like oscillation -> non-zero RV
        prices = [100.0 + 0.1 * np.sin(i * 0.5) for i in range(60)]
        ticks = _make_ticks(prices, interval_ms=1000)
        out = compute_realized_volatility(ticks, windows_seconds=(30,))
        rv = out["rvol_30s"].dropna()
        assert (rv > 0).any(), f"expected some positive rv"

    expect("oscillating price -> realized vol > 0", case_oscillation)


# ---------------------------------------------------------------------------
# compute_bipower_variation
# ---------------------------------------------------------------------------

def test_bipower_variation():
    section("compute_bipower_variation")

    def case_zero():
        ticks = _make_ticks([100.0] * 30, interval_ms=1000)
        bv = compute_bipower_variation(ticks, window_seconds=15)
        # Constant price -> all zero (after warm-up)
        assert (bv.dropna() == 0).all(), "bipower should be 0 for constant price"

    expect("constant price -> bipower = 0", case_zero)

    def case_nonzero():
        prices = [100.0 + 0.05 * (i % 7) for i in range(30)]
        ticks = _make_ticks(prices, interval_ms=1000)
        bv = compute_bipower_variation(ticks, window_seconds=15)
        # Some positive values expected after warm-up
        assert (bv.dropna() > 0).any(), "expected some positive bipower"

    expect("varying price -> bipower > 0", case_nonzero)


# ---------------------------------------------------------------------------
# compute_amihud_count
# ---------------------------------------------------------------------------

def test_amihud():
    section("compute_amihud_count")

    def case_high_illiquidity():
        # Big jump, few ticks -> high illiquidity
        prices = [100.0, 100.0, 100.0, 100.0, 100.0, 105.0, 105.0, 105.0]  # 5% jump
        ticks = _make_ticks(prices, interval_ms=1000)
        ill = compute_amihud_count(ticks, window_seconds=10)
        v = ill.dropna()
        assert (v > 0).any(), "expected positive illiquidity values"

    expect("price jump on few ticks -> positive illiquidity", case_high_illiquidity)


# ---------------------------------------------------------------------------
# Builder integration
# ---------------------------------------------------------------------------

def test_build_features_no_volume_cols():
    section("build_microstructure_features integration")

    def case_no_volume_in_output():
        # 200 ticks across 200 seconds — enough for all rolling windows to populate
        prices = [100.0 + 0.01 * (i % 7) for i in range(200)]
        ticks = _make_ticks(prices, interval_ms=1000)
        out = build_microstructure_features(ticks)
        # Must NOT contain any volume-derived columns
        forbidden = ["volume", "ask_vol", "bid_vol", "vwap", "ofi_", "kyles_lambda",
                     "volume_delta", "delta_velocity", "total_vol"]
        bad = [c for c in out.columns if any(f in c for f in forbidden)]
        assert not bad, f"forbidden volume columns leaked into output: {bad}"

    expect("output has no volume-based columns", case_no_volume_in_output)

    def case_expected_cols_present():
        prices = [100.0 + 0.01 * (i % 7) for i in range(200)]
        ticks = _make_ticks(prices, interval_ms=1000)
        out = build_microstructure_features(ticks)
        required = [
            "timestamp", "mid", "spread", "direction",
            "tick_imb_5s", "tick_imb_30s", "tick_imb_60s",
            "tick_imb_div_short", "tick_imb_div_medium",
            "tick_intensity_1s", "tick_intensity_60s",
            "signed_tick_delta", "signed_tick_velocity", "signed_tick_acceleration",
            "twap", "twap_dev", "twap_zscore",
            "spread_pct", "spread_rank", "spread_zscore",
            "spread_expanding", "spread_velocity",
            "rvol_30s", "rvol_120s", "rvol_300s", "rvol_900s", "rvol_ratio",
            "bipower_var_30s", "amihud_count_60s",
            "log_ret",
            "hour_utc", "minute_utc", "is_comex_window", "is_london_open",
        ]
        missing = [c for c in required if c not in out.columns]
        assert not missing, f"missing required cols: {missing}"

    expect("expected feature columns are produced", case_expected_cols_present)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _eq_arr(a, b, tol=1e-9):
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    if a.shape != b.shape:
        raise AssertionError(f"shape mismatch: {a.shape} vs {b.shape}")
    diff = np.abs(a - b)
    if not (diff <= tol).all():
        raise AssertionError(f"arr mismatch: {a.tolist()} != {b.tolist()}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("microstructure_clean — unit tests (no network)")
    print("=" * 72)

    test_classify_tick_direction()
    test_classify_by_quote()
    test_tick_imbalance()
    test_signed_tick_delta()
    test_tick_intensity()
    test_session_twap()
    test_spread_features()
    test_realized_vol()
    test_bipower_variation()
    test_amihud()
    test_build_features_no_volume_cols()

    print("\n" + "=" * 72)
    print(f"RESULTS: {PASSED} passed, {FAILED} failed")
    print("=" * 72)
    sys.exit(0 if FAILED == 0 else 1)


if __name__ == "__main__":
    main()
