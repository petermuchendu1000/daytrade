"""
Unit tests for src.data.oanda_history. NO NETWORK CALLS.

These tests verify the validation, schema, and helper logic in isolation.
Run with: python -m tests.test_oanda_history_unit
"""

from __future__ import annotations

import sys
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.data.oanda_history import (
    _to_utc,
    _SCHEMA_COLUMNS,
    OANDADataError,
    OANDAHistoryFetcher,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


PASSED = 0
FAILED = 0


def _make_good_row(ts: pd.Timestamp, mid: float = 2400.0, spread: float = 0.30) -> dict:
    """Build a well-formed row matching the canonical schema."""
    bid = mid - spread / 2
    ask = mid + spread / 2
    return {
        "timestamp": ts,
        "mid_o": mid, "mid_h": mid + 0.5, "mid_l": mid - 0.5, "mid_c": mid + 0.1,
        "bid_o": bid, "bid_h": bid + 0.5, "bid_l": bid - 0.5, "bid_c": bid + 0.1,
        "ask_o": ask, "ask_h": ask + 0.5, "ask_l": ask - 0.5, "ask_c": ask + 0.1,
        "volume": 100, "complete": True,
    }


def _make_good_df(n: int = 5) -> pd.DataFrame:
    if n == 0:
        # Construct a properly typed empty DataFrame with the right schema.
        empty = {c: pd.Series(dtype="float64") for c in _SCHEMA_COLUMNS}
        empty["timestamp"] = pd.Series(dtype="datetime64[ns, UTC]")
        empty["volume"] = pd.Series(dtype="int64")
        empty["complete"] = pd.Series(dtype="bool")
        return pd.DataFrame(empty)[list(_SCHEMA_COLUMNS)]
    base = pd.Timestamp("2024-01-15 13:30", tz="UTC")
    rows = [
        _make_good_row(base + pd.Timedelta(minutes=5 * i), mid=2400.0 + i * 0.1)
        for i in range(n)
    ]
    df = pd.DataFrame(rows)
    return df[list(_SCHEMA_COLUMNS)]


def expect(name: str, fn):
    """Run a test, print PASS/FAIL."""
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


def expect_raises(name: str, exc_type, fn):
    """Run a test that should raise exc_type."""
    global PASSED, FAILED
    try:
        fn()
        print(f"  [FAIL] {name}: expected {exc_type.__name__}, got no exception")
        FAILED += 1
    except exc_type as e:
        print(f"  [PASS] {name}: raised as expected ({e!s:.80})")
        PASSED += 1
    except Exception as e:
        print(f"  [FAIL] {name}: expected {exc_type.__name__}, got {type(e).__name__}: {e}")
        FAILED += 1


# ---------------------------------------------------------------------------
# _to_utc
# ---------------------------------------------------------------------------


def test_to_utc():
    print("\n[group] _to_utc")
    expect(
        "iso string parsed to UTC",
        lambda: _check_eq(_to_utc("2024-01-15"), pd.Timestamp("2024-01-15", tz="UTC")),
    )
    expect(
        "naive datetime localized to UTC",
        lambda: _check_eq(
            _to_utc(datetime(2024, 1, 15, 13, 30)),
            pd.Timestamp("2024-01-15 13:30", tz="UTC"),
        ),
    )
    expect(
        "tz-aware datetime preserved",
        lambda: _check_eq(
            _to_utc(datetime(2024, 1, 15, 13, 30, tzinfo=timezone.utc)),
            pd.Timestamp("2024-01-15 13:30", tz="UTC"),
        ),
    )
    expect(
        "non-UTC tz-aware converted",
        lambda: _check_eq(
            _to_utc(pd.Timestamp("2024-01-15 13:30", tz="America/New_York")),
            pd.Timestamp("2024-01-15 18:30", tz="UTC"),
        ),
    )
    expect_raises(
        "invalid type raises",
        TypeError,
        lambda: _to_utc(12345),
    )


def _check_eq(a, b):
    assert a == b, f"expected {b}, got {a}"


# ---------------------------------------------------------------------------
# _validate_chunk — happy path
# ---------------------------------------------------------------------------


def test_validate_happy():
    print("\n[group] _validate_chunk happy path")
    expect("good 5-row df passes", lambda: OANDAHistoryFetcher._validate_chunk(_make_good_df(5), "M5"))
    expect("empty df passes (allowed)", lambda: OANDAHistoryFetcher._validate_chunk(_make_good_df(0), "M5"))
    expect("single-row df passes", lambda: OANDAHistoryFetcher._validate_chunk(_make_good_df(1), "M5"))


# ---------------------------------------------------------------------------
# _validate_chunk — every failure mode must raise
# ---------------------------------------------------------------------------


def test_validate_failure_modes():
    print("\n[group] _validate_chunk failure modes")

    def case_missing_column():
        df = _make_good_df(5).drop(columns=["mid_h"])
        OANDAHistoryFetcher._validate_chunk(df, "M5")

    expect_raises("missing column", OANDADataError, case_missing_column)

    def case_naive_ts():
        df = _make_good_df(5)
        df["timestamp"] = df["timestamp"].dt.tz_localize(None)
        OANDAHistoryFetcher._validate_chunk(df, "M5")

    expect_raises("tz-naive timestamps", OANDADataError, case_naive_ts)

    def case_non_monotonic():
        df = _make_good_df(5)
        df.loc[2, "timestamp"] = df.loc[0, "timestamp"]  # break ordering
        OANDAHistoryFetcher._validate_chunk(df, "M5")

    expect_raises("non-monotonic timestamps", OANDADataError, case_non_monotonic)

    def case_duplicate_ts():
        df = _make_good_df(5).copy()
        df.loc[3, "timestamp"] = df.loc[2, "timestamp"]
        df = df.sort_values("timestamp").reset_index(drop=True)
        OANDAHistoryFetcher._validate_chunk(df, "M5")

    expect_raises("duplicate timestamps", OANDADataError, case_duplicate_ts)

    def case_high_lt_low():
        df = _make_good_df(5).copy()
        df.loc[2, "mid_h"] = df.loc[2, "mid_l"] - 1.0
        OANDAHistoryFetcher._validate_chunk(df, "M5")

    expect_raises("high < low", OANDADataError, case_high_lt_low)

    def case_bid_gt_ask():
        # Shift the entire bid band above the ask band (uniformly), so bid OHLC
        # self-consistency holds and only the bid<=ask check fires.
        df = _make_good_df(5).copy()
        for comp in ("o", "h", "l", "c"):
            df[f"bid_{comp}"] = df[f"ask_{comp}"] + 1.0
        OANDAHistoryFetcher._validate_chunk(df, "M5")

    expect_raises("bid > ask", OANDADataError, case_bid_gt_ask)

    def case_negative_volume():
        df = _make_good_df(5).copy()
        df.loc[1, "volume"] = -1
        OANDAHistoryFetcher._validate_chunk(df, "M5")

    expect_raises("negative volume", OANDADataError, case_negative_volume)

    def case_nan_in_price():
        df = _make_good_df(5).copy()
        df.loc[2, "mid_c"] = float("nan")
        OANDAHistoryFetcher._validate_chunk(df, "M5")

    expect_raises("NaN price", OANDADataError, case_nan_in_price)

    def case_inf_in_price():
        df = _make_good_df(5).copy()
        df.loc[2, "mid_c"] = float("inf")
        OANDAHistoryFetcher._validate_chunk(df, "M5")

    expect_raises("inf price", OANDADataError, case_inf_in_price)

    def case_mid_outside_band():
        # Shift the entire mid band above the ask band uniformly, so mid OHLC
        # self-consistency holds and only the mid<=ask check fires.
        df = _make_good_df(5).copy()
        for comp in ("o", "h", "l", "c"):
            df[f"mid_{comp}"] = df[f"ask_{comp}"] + 1.0
        OANDAHistoryFetcher._validate_chunk(df, "M5")

    expect_raises("mid outside [bid, ask]", OANDADataError, case_mid_outside_band)


# ---------------------------------------------------------------------------
# _candles_to_dataframe
# ---------------------------------------------------------------------------


def test_candles_to_dataframe():
    print("\n[group] _candles_to_dataframe")

    def make_candle(t: str, mid: float, complete: bool = True) -> dict:
        bid = mid - 0.15
        ask = mid + 0.15
        return {
            "time": t,
            "complete": complete,
            "volume": 100,
            "mid": {"o": str(mid), "h": str(mid + 0.5), "l": str(mid - 0.5), "c": str(mid + 0.1)},
            "bid": {"o": str(bid), "h": str(bid + 0.5), "l": str(bid - 0.5), "c": str(bid + 0.1)},
            "ask": {"o": str(ask), "h": str(ask + 0.5), "l": str(ask - 0.5), "c": str(ask + 0.1)},
        }

    def case_ok():
        candles = [
            make_candle("2024-01-15T13:30:00.000000000Z", 2400.0),
            make_candle("2024-01-15T13:35:00.000000000Z", 2400.5),
        ]
        df = OANDAHistoryFetcher._candles_to_dataframe(candles, "M5")
        assert len(df) == 2, f"expected 2, got {len(df)}"
        assert list(df.columns) == list(_SCHEMA_COLUMNS), f"cols mismatch: {df.columns.tolist()}"
        assert df["timestamp"].dt.tz is not None, "tz lost"
        OANDAHistoryFetcher._validate_chunk(df, "M5")  # full pipeline

    expect("happy path produces canonical schema", case_ok)

    def case_drops_incomplete():
        candles = [
            make_candle("2024-01-15T13:30:00.000000000Z", 2400.0, complete=True),
            make_candle("2024-01-15T13:35:00.000000000Z", 2400.5, complete=False),
        ]
        df = OANDAHistoryFetcher._candles_to_dataframe(candles, "M5")
        assert len(df) == 1, f"expected 1 (incomplete dropped), got {len(df)}"

    expect("incomplete candles dropped", case_drops_incomplete)

    def case_empty_input():
        df = OANDAHistoryFetcher._candles_to_dataframe([], "M5")
        assert df.empty
        assert list(df.columns) == list(_SCHEMA_COLUMNS)

    expect("empty input -> empty canonical df", case_empty_input)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("OANDA history puller — unit tests (no network)")
    print("=" * 70)

    test_to_utc()
    test_validate_happy()
    test_validate_failure_modes()
    test_candles_to_dataframe()

    print("\n" + "=" * 70)
    print(f"RESULTS: {PASSED} passed, {FAILED} failed")
    print("=" * 70)
    sys.exit(0 if FAILED == 0 else 1)


if __name__ == "__main__":
    main()
