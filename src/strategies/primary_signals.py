"""
Common types for primary-signal-generator strategies.

A primary signal is a rule-based emitter of candidate trades. Each candidate
is a `Trade` with explicit entry/SL/TP/time-stop. The meta-labeler ML model
later predicts P(this trade wins) based on the trade plus contextual features.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional

import pandas as pd


@dataclass
class Trade:
    """A candidate trade emitted by a primary signal."""
    strategy_id:    str            # e.g. "asia_reversion_v1"
    entry_time:     pd.Timestamp   # tz-aware UTC
    side:           int            # +1 long, -1 short
    entry_price:    float
    sl_price:       float
    tp_price:       float
    time_stop:      pd.Timestamp   # tz-aware UTC; close at this time if not exited
    signal_strength: float = 1.0   # strategy-defined confidence (0..1)
    metadata:       dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class TradeOutcome:
    """Result of running a Trade through tick-level price data."""
    strategy_id:    str
    entry_time:     pd.Timestamp
    exit_time:      pd.Timestamp
    side:           int
    entry_price:    float
    exit_price:     float
    sl_price:       float
    tp_price:       float
    label:          int        # +1=TP first, -1=SL first, 0=time stop
    pnl_per_unit:   float      # exit - entry, signed by side
    r_multiple:     float      # pnl / risk-per-unit


def label_trade(
    trade:  Trade,
    bars:   pd.DataFrame,
    price_col_high: str = "mid_h",
    price_col_low:  str = "mid_l",
    timestamp_col:  str = "timestamp",
) -> TradeOutcome:
    """
    Apply triple-barrier labeling to a single Trade given subsequent bars.

    bars must contain rows with timestamp >= trade.entry_time and have at least
    timestamp + high/low columns (configurable). For each bar between entry
    and time_stop, check whether the high/low touches TP/SL.

    Side semantics:
      side=+1 (long):  TP = entry + R, SL = entry - r ; hit if high >= tp or low <= sl
      side=-1 (short): TP = entry - R, SL = entry + r ; hit if low <= tp or high >= sl

    If both TP and SL appear hit on the same bar, we are conservative and
    prefer the SL (worst-case fill assumption). This is the OHLC ambiguity
    that real backtests must resolve carefully.
    """
    risk = abs(trade.entry_price - trade.sl_price)
    if risk <= 0:
        raise ValueError("trade.sl_price equals entry_price; risk is zero")

    # Filter bars in (entry_time, time_stop]
    mask = (bars[timestamp_col] > trade.entry_time) & (bars[timestamp_col] <= trade.time_stop)
    sub = bars.loc[mask]
    if sub.empty:
        # No subsequent data; treat as time-stop with no movement
        return TradeOutcome(
            strategy_id=trade.strategy_id, entry_time=trade.entry_time,
            exit_time=trade.time_stop, side=trade.side,
            entry_price=trade.entry_price, exit_price=trade.entry_price,
            sl_price=trade.sl_price, tp_price=trade.tp_price,
            label=0, pnl_per_unit=0.0, r_multiple=0.0,
        )

    highs = sub[price_col_high].to_numpy()
    lows = sub[price_col_low].to_numpy()
    times = sub[timestamp_col].to_numpy()

    for i in range(len(sub)):
        h, l, t = highs[i], lows[i], times[i]
        if trade.side == 1:
            sl_hit = l <= trade.sl_price
            tp_hit = h >= trade.tp_price
        else:
            sl_hit = h >= trade.sl_price
            tp_hit = l <= trade.tp_price

        if sl_hit and tp_hit:
            # OHLC ambiguity: assume SL first (conservative)
            label, exit_price = -1, trade.sl_price
        elif sl_hit:
            label, exit_price = -1, trade.sl_price
        elif tp_hit:
            label, exit_price = 1, trade.tp_price
        else:
            continue

        pnl = (exit_price - trade.entry_price) * trade.side
        return TradeOutcome(
            strategy_id=trade.strategy_id, entry_time=trade.entry_time,
            exit_time=pd.Timestamp(t), side=trade.side,
            entry_price=trade.entry_price, exit_price=float(exit_price),
            sl_price=trade.sl_price, tp_price=trade.tp_price,
            label=label, pnl_per_unit=float(pnl), r_multiple=float(pnl / risk),
        )

    # Time stop hit — exit at last bar's close (use high midpoint as approximation)
    last_close = float((highs[-1] + lows[-1]) / 2)
    pnl = (last_close - trade.entry_price) * trade.side
    return TradeOutcome(
        strategy_id=trade.strategy_id, entry_time=trade.entry_time,
        exit_time=pd.Timestamp(times[-1]), side=trade.side,
        entry_price=trade.entry_price, exit_price=last_close,
        sl_price=trade.sl_price, tp_price=trade.tp_price,
        label=0, pnl_per_unit=float(pnl), r_multiple=float(pnl / risk),
    )
