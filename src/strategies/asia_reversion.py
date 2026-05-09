"""
Strategy A — Asia-session reversion at London open.

Thesis (PLAN.md §24, §29.7)
---------------------------
Asia session ranges (22:00 UTC prev day → 07:00 UTC) form on thin liquidity.
When London opens at 07:00 UTC, real liquidity arrives and the "thin" range
gets repriced. Empirically: when price is far from Asia midpoint at London
open, mean-reversion toward Asia midpoint is high-probability.

Trigger
-------
For each trading day:
  1. Compute Asia session range [low, high] over [22:00 UTC prev day, 07:00 UTC].
  2. Compute Asia midpoint = (low + high) / 2.
  3. Compute Asia range = high - low.
  4. At 07:05 UTC (5 min after London open, dampens spike noise), check entry price.
  5. Conditions to fire:
       a. Asia range / current price >= min_range_pct (default 0.4%)
       b. |entry_price - midpoint| / Asia_range >= entry_distance_threshold
          (default 0.6 — must be >60% of Asia range away from midpoint)
  6. Side: opposite of current displacement.
       - If entry above midpoint, side = -1 (short, expect reversion down)
       - If entry below midpoint, side = +1 (long, expect reversion up)

Exit
----
  - TP: Asia midpoint
  - SL: entry +/- (sl_atr_multiple * Asia_range) in adverse direction
        default 0.4 * Asia_range
  - Time stop: 11:00 UTC same day

Why these defaults
------------------
  - 0.4% min range filters out flat days where reversion has no juice
  - 0.6 entry-distance ensures reward (entry → midpoint) > risk (entry → SL)
  - 0.4 SL ensures r:r >= 1.5 by construction (need to verify in backtest)
  - 4-hour time-stop fits the typical Asia-revert play
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.strategies.primary_signals import Trade

logger = logging.getLogger(__name__)


@dataclass
class AsiaReversionParams:
    asia_start_hour:           int   = 22   # UTC hour (prev day) Asia session begins
    asia_end_hour:             int   = 7    # UTC hour London open / Asia ends
    entry_offset_minutes:      int   = 5    # delay after London open
    time_stop_hour:            int   = 11   # UTC hour to force exit
    min_range_pct:             float = 0.004  # 0.4% min Asia range / price
    entry_distance_threshold:  float = 0.6  # entry must be >60% of range from midpoint
    sl_range_multiple:         float = 0.4  # SL distance = 0.4 * Asia range
    strategy_id:               str   = "asia_reversion_v1"


def _ensure_utc(df: pd.DataFrame, col: str = "timestamp") -> pd.DataFrame:
    if df[col].dt.tz is None:
        df = df.copy()
        df[col] = df[col].dt.tz_localize("UTC")
    return df


def generate_signals(
    bars: pd.DataFrame,
    params: AsiaReversionParams = None,
    high_col: str = "mid_h",
    low_col: str = "mid_l",
    close_col: str = "mid_c",
    timestamp_col: str = "timestamp",
) -> list[Trade]:
    """
    Generate Asia-reversion trade candidates from a bar DataFrame.

    bars must have columns: timestamp (tz-aware UTC), high, low, close.
    Granularity should be M1, M5, or M15 — fine enough that 07:05 UTC
    falls on a bar.

    Returns a list of Trade candidates, one per qualifying day.
    """
    if params is None:
        params = AsiaReversionParams()

    bars = _ensure_utc(bars, timestamp_col)
    bars = bars.sort_values(timestamp_col).reset_index(drop=True)

    if bars.empty:
        return []

    ts = bars[timestamp_col]
    hours = ts.dt.hour
    minutes = ts.dt.minute

    # Identify Asia session bars: hour >= asia_start_hour OR hour < asia_end_hour
    in_asia = (hours >= params.asia_start_hour) | (hours < params.asia_end_hour)
    # Group Asia bars by their "session date" — the date of London open they precede.
    # If hour >= asia_start_hour, the session belongs to NEXT calendar day.
    session_date = ts.dt.normalize()
    next_day_mask = hours >= params.asia_start_hour
    session_date = session_date.where(~next_day_mask, session_date + pd.Timedelta(days=1))

    asia_bars = bars[in_asia].copy()
    asia_bars["_session"] = session_date[in_asia].values

    # Aggregate Asia high/low per session
    asia_agg = asia_bars.groupby("_session").agg(
        asia_high=(high_col, "max"),
        asia_low=(low_col, "min"),
        asia_n=(timestamp_col, "count"),
    ).reset_index().rename(columns={"_session": "session_date"})

    asia_agg["asia_mid"] = (asia_agg["asia_high"] + asia_agg["asia_low"]) / 2.0
    asia_agg["asia_range"] = asia_agg["asia_high"] - asia_agg["asia_low"]

    trades: list[Trade] = []

    for _, row in asia_agg.iterrows():
        # Coerce session_date back to tz-aware UTC (groupby/reset_index can drop tz)
        sess = pd.Timestamp(row["session_date"])
        if sess.tzinfo is None:
            sess = sess.tz_localize("UTC")
        asia_mid = float(row["asia_mid"])
        asia_range = float(row["asia_range"])
        if asia_range <= 0 or row["asia_n"] < 10:
            # Insufficient Asia data
            continue

        # Find the entry bar at session_date 07:05 UTC (or first bar after)
        entry_target = sess.replace(hour=params.asia_end_hour, minute=params.entry_offset_minutes)
        # Look for the first bar at-or-after entry_target on this session date
        same_day_mask = (ts >= entry_target) & (ts < sess + pd.Timedelta(days=1))
        idx = bars.index[same_day_mask]
        if len(idx) == 0:
            continue
        entry_idx = idx[0]
        entry_bar = bars.loc[entry_idx]
        entry_price = float(entry_bar[close_col])
        entry_time = pd.Timestamp(entry_bar[timestamp_col])

        # Filter: range / price big enough?
        if asia_range / entry_price < params.min_range_pct:
            continue

        # Filter: price far enough from Asia midpoint?
        displacement = entry_price - asia_mid
        normalized_disp = abs(displacement) / asia_range
        if normalized_disp < params.entry_distance_threshold:
            continue

        # Side: revert toward midpoint
        side = -1 if displacement > 0 else 1
        tp_price = asia_mid
        sl_distance = params.sl_range_multiple * asia_range
        if side == 1:
            sl_price = entry_price - sl_distance
        else:
            sl_price = entry_price + sl_distance

        time_stop = sess.replace(hour=params.time_stop_hour, minute=0)

        trades.append(Trade(
            strategy_id=params.strategy_id,
            entry_time=entry_time,
            side=side,
            entry_price=entry_price,
            sl_price=sl_price,
            tp_price=tp_price,
            time_stop=time_stop,
            signal_strength=float(min(1.0, normalized_disp)),
            metadata={
                "asia_high":  float(row["asia_high"]),
                "asia_low":   float(row["asia_low"]),
                "asia_mid":   asia_mid,
                "asia_range": asia_range,
                "displacement_pct_of_range": float(normalized_disp),
            },
        ))

    return trades
