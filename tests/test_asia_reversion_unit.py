"""Unit tests for Strategy A (Asia reversion) and triple-barrier labeler."""
from __future__ import annotations
import sys, traceback
import numpy as np
import pandas as pd

from src.strategies.asia_reversion import AsiaReversionParams, generate_signals
from src.strategies.primary_signals import Trade, label_trade

PASSED = 0; FAILED = 0

def expect(name, fn):
    global PASSED, FAILED
    try:
        fn(); print(f"  [PASS] {name}"); PASSED += 1
    except AssertionError as e:
        print(f"  [FAIL] {name}: {e}"); FAILED += 1
    except Exception as e:
        print(f"  [ERROR] {name}: {type(e).__name__}: {e}"); traceback.print_exc(); FAILED += 1


def make_m5_day(date_str: str, asia_low: float, asia_high: float, london_open_close: float) -> pd.DataFrame:
    """Build a synthetic M5 day for a single 24h period.
    Asia bars (22:00 prev day -> 07:00) bounce between asia_low and asia_high.
    London bar at 07:05 has close = london_open_close.
    Subsequent bars hold flat at london_open_close.
    """
    # Asia session: previous day 22:00 -> current day 07:00 = 9 hours = 108 M5 bars
    prev = pd.Timestamp(date_str, tz="UTC") - pd.Timedelta(days=1)
    asia_start = prev.replace(hour=22, minute=0)
    bars = []
    cur = asia_start
    end_of_day = pd.Timestamp(date_str, tz="UTC").replace(hour=23, minute=55)
    while cur <= end_of_day:
        # Asia bars: alternate touching asia_low and asia_high
        in_asia = (cur.hour >= 22) or (cur.hour < 7)
        if in_asia:
            # Each bar's high=asia_high, low=asia_low, close = midpoint
            o = (asia_low + asia_high) / 2
            h = asia_high
            l = asia_low
            c = (asia_low + asia_high) / 2
        elif cur.hour == 7 and cur.minute == 5:
            # The trigger bar (07:05) — close = london_open_close
            o = h = l = c = london_open_close
        else:
            # Other bars hold flat at london_open_close
            o = h = l = c = london_open_close
        bars.append({
            "timestamp": cur, "mid_o": o, "mid_h": h, "mid_l": l, "mid_c": c,
        })
        cur += pd.Timedelta(minutes=5)
    return pd.DataFrame(bars)


def test_no_signal_when_in_range():
    print("\n[group] no signal when entry near Asia midpoint")

    # Asia range [4500, 4600], midpoint 4550. London open = 4550 (right on midpoint).
    df = make_m5_day("2024-06-04", asia_low=4500, asia_high=4600, london_open_close=4550)
    trades = generate_signals(df)
    expect("no trades when London open at midpoint", lambda: assert_eq(len(trades), 0))


def test_signal_short_when_above():
    print("\n[group] short signal when entry above midpoint")

    # Asia range [4500, 4600], midpoint 4550, range 100 = 2.2%.
    # London open at 4595 -> displacement +45 / 100 = 0.45 (below threshold 0.6)
    df = make_m5_day("2024-06-04", asia_low=4500, asia_high=4600, london_open_close=4595)
    trades = generate_signals(df)
    expect("entry at 0.45 of range -> no trade (threshold 0.6)",
           lambda: assert_eq(len(trades), 0))

    # London open at 4615 -> displacement +65 / 100 = 0.65 (above threshold)
    df2 = make_m5_day("2024-06-04", asia_low=4500, asia_high=4600, london_open_close=4615)
    trades2 = generate_signals(df2)
    expect("entry at 0.65 of range -> short trade",
           lambda: assert_eq(len(trades2), 1) and assert_eq(trades2[0].side, -1))

    def case_geometry():
        t = trades2[0]
        # TP = midpoint = 4550
        # SL = entry + 0.4 * range = 4615 + 40 = 4655
        # Side = -1 (short)
        assert abs(t.tp_price - 4550) < 1e-6, f"TP wrong: {t.tp_price}"
        assert abs(t.sl_price - 4655) < 1e-6, f"SL wrong: {t.sl_price}"
        assert abs(t.entry_price - 4615) < 1e-6, f"entry wrong: {t.entry_price}"
        # entry time should be 07:05 UTC on 2024-06-04
        assert t.entry_time.hour == 7 and t.entry_time.minute == 5, f"entry_time wrong: {t.entry_time}"
        # time stop = 11:00 UTC same day
        assert t.time_stop.hour == 11 and t.time_stop.minute == 0
    expect("trade geometry: entry/TP/SL/time_stop correct", case_geometry)


def test_signal_long_when_below():
    print("\n[group] long signal when entry below midpoint")
    df = make_m5_day("2024-06-04", asia_low=4500, asia_high=4600, london_open_close=4485)
    trades = generate_signals(df)
    expect("entry below midpoint -> long trade",
           lambda: assert_eq(len(trades), 1) and assert_eq(trades[0].side, 1))


def test_no_signal_when_range_too_small():
    print("\n[group] no signal when Asia range too small")
    # Range [4549, 4551] = 2 dollars, mid 4550. 2/4550 = 0.044% < 0.4% threshold.
    df = make_m5_day("2024-06-04", asia_low=4549, asia_high=4551, london_open_close=4560)
    trades = generate_signals(df)
    expect("range < min_range_pct -> no trade", lambda: assert_eq(len(trades), 0))


def test_label_trade_tp_first():
    print("\n[group] label_trade: TP hit first")
    # Long trade at 100, TP at 105, SL at 95, time stop in 1 hour
    base = pd.Timestamp("2024-06-04 07:05", tz="UTC")
    trade = Trade(
        strategy_id="test", entry_time=base, side=1,
        entry_price=100.0, sl_price=95.0, tp_price=105.0,
        time_stop=base + pd.Timedelta(hours=1),
    )
    # Bars: first bar high reaches 106 -> TP hit
    bars = pd.DataFrame({
        "timestamp": [base + pd.Timedelta(minutes=5)],
        "mid_h":     [106.0],
        "mid_l":     [99.0],
    })
    out = label_trade(trade, bars)
    expect("TP hit -> label=1", lambda: assert_eq(out.label, 1))
    expect("exit price = TP",  lambda: assert_eq(out.exit_price, 105.0))


def test_label_trade_sl_first():
    print("\n[group] label_trade: SL hit first")
    base = pd.Timestamp("2024-06-04 07:05", tz="UTC")
    trade = Trade(
        strategy_id="test", entry_time=base, side=1,
        entry_price=100.0, sl_price=95.0, tp_price=105.0,
        time_stop=base + pd.Timedelta(hours=1),
    )
    bars = pd.DataFrame({
        "timestamp": [base + pd.Timedelta(minutes=5)],
        "mid_h":     [102.0],
        "mid_l":     [94.0],   # below SL
    })
    out = label_trade(trade, bars)
    expect("SL hit -> label=-1", lambda: assert_eq(out.label, -1))


def test_label_trade_time_stop():
    print("\n[group] label_trade: time stop")
    base = pd.Timestamp("2024-06-04 07:05", tz="UTC")
    trade = Trade(
        strategy_id="test", entry_time=base, side=1,
        entry_price=100.0, sl_price=95.0, tp_price=105.0,
        time_stop=base + pd.Timedelta(hours=1),
    )
    # All bars stay between SL and TP -> time stop
    bars = pd.DataFrame({
        "timestamp": [base + pd.Timedelta(minutes=15*i) for i in range(1, 5)],
        "mid_h":     [101.0, 102.0, 101.5, 100.5],
        "mid_l":     [99.0, 98.0, 99.5, 99.5],
    })
    out = label_trade(trade, bars)
    expect("no barrier hit -> label=0", lambda: assert_eq(out.label, 0))


def test_label_trade_short():
    print("\n[group] label_trade: short side")
    base = pd.Timestamp("2024-06-04 07:05", tz="UTC")
    # Short at 100, TP at 95 (below), SL at 105 (above)
    trade = Trade(
        strategy_id="test", entry_time=base, side=-1,
        entry_price=100.0, sl_price=105.0, tp_price=95.0,
        time_stop=base + pd.Timedelta(hours=1),
    )
    # Bar with low touching 94 -> TP hit
    bars = pd.DataFrame({
        "timestamp": [base + pd.Timedelta(minutes=5)],
        "mid_h":     [101.0],
        "mid_l":     [94.0],
    })
    out = label_trade(trade, bars)
    expect("short TP hit -> label=1, exit=TP", lambda:
           assert_eq(out.label, 1) and assert_eq(out.exit_price, 95.0))


def assert_eq(a, b):
    if a != b: raise AssertionError(f"{a} != {b}")
    return True


def main():
    print("=" * 72); print("Strategy A + label_trade unit tests"); print("=" * 72)
    test_no_signal_when_in_range()
    test_signal_short_when_above()
    test_signal_long_when_below()
    test_no_signal_when_range_too_small()
    test_label_trade_tp_first()
    test_label_trade_sl_first()
    test_label_trade_time_stop()
    test_label_trade_short()
    print(f"\nRESULTS: {PASSED} passed, {FAILED} failed")
    sys.exit(0 if FAILED == 0 else 1)


if __name__ == "__main__":
    main()
