"""
Tick-level microstructure features for XAU/USD — cleaned of fake-volume signals.

Why this rewrite
----------------
The audit at reports/dukascopy_volume_audit.md proved that Dukascopy's
ask_vol / bid_vol fields have a Pearson correlation of -0.0063 with real
COMEX exchange volume. They are broker-side liquidity *estimates*, not
transacted volume. Any feature that treats them as volume (Order Flow
Imbalance, Volume Delta, Kyle's Lambda, volume-weighted VWAP) is built on
noise — empirically, on this codebase, not by analogy.

This module replaces the broken volume-dependent features with **price-only
or tick-count-only** equivalents. Every feature here is derivable from the
mid price, the bid/ask spread, and the count of ticks — no fake volume.

What was REMOVED
----------------
  - compute_ofi (Order Flow Imbalance using ask_vol+bid_vol)
  - compute_ofi_multi_window
  - compute_volume_delta (also had a KeyError bug)
  - compute_session_vwap (volume-weighted)
  - compute_kyles_lambda (slow Python loop, requires real volume)

What was KEPT (price-only / spread-only)
----------------------------------------
  - classify_tick_direction  (Lee-Ready tick test — uses mid changes)
  - classify_by_quote        (uses bid/ask midpoint vs mid — no volume)
  - compute_spread_features  (spread dynamics — directly observable)
  - compute_realized_volatility (price return std)

What is NEW (replaces removed features with honest equivalents)
---------------------------------------------------------------
  - compute_tick_imbalance   (count of up-ticks vs down-ticks in window
                              — replaces volume-OFI)
  - compute_signed_tick_delta (cumulative session signed tick count
                              — replaces volume-delta)
  - compute_session_twap     (time-weighted average price
                              — replaces volume-weighted VWAP)
  - compute_tick_intensity   (ticks per second — activity proxy)
  - compute_bipower_variation (robust RV estimator: (pi/2) * sum(|r_t| |r_{t-1}|)
                              — less sensitive to jumps than realized var)
  - compute_amihud_count     (|r_t| / sqrt(tick_count)
                              — illiquidity proxy without volume)

All features are computed without lookahead bias: rolling windows are
strictly backward-looking; cumulative quantities reset on session boundaries.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ===========================================================================
# Tick-direction classification (price-only — no volume needed)
# ===========================================================================

def classify_tick_direction(ticks: pd.DataFrame) -> pd.Series:
    """
    Lee-Ready (1991) tick test. Returns +1 (up-tick / inferred buy) or -1
    (down-tick / inferred sell) per tick based on mid-price change.

    For zero-tick (mid unchanged), use the previous classification (Rule 2).
    """
    mid_chg = ticks["mid"].diff()
    direction = np.sign(mid_chg)
    direction = direction.replace(0, np.nan).ffill().fillna(1.0)
    return direction.astype(np.float32)


def classify_by_quote(ticks: pd.DataFrame) -> pd.Series:
    """
    Quote rule classification. If mid price > bid-ask midpoint, the tick is
    classified as buyer-initiated (+1); if mid < midpoint, seller-initiated
    (-1). Ties fall back to the tick test.
    """
    midpoint = (ticks["ask"] + ticks["bid"]) / 2
    above = ticks["mid"] > midpoint
    below = ticks["mid"] < midpoint
    direction = pd.Series(0.0, index=ticks.index, dtype="float32")
    direction[above] = 1.0
    direction[below] = -1.0
    ambiguous = direction == 0.0
    if ambiguous.any():
        tick_dir = classify_tick_direction(ticks)
        direction[ambiguous] = tick_dir[ambiguous]
    return direction.astype(np.float32)


# ===========================================================================
# Tick-count features (replaces volume-based features)
# ===========================================================================

def compute_tick_imbalance(
    ticks:           pd.DataFrame,
    window_seconds:  int = 30,
    direction_col:   str = "direction",
) -> pd.Series:
    """
    Tick imbalance: (up_ticks - down_ticks) / total_ticks over a rolling
    time window. Range [-1, +1]. This replaces the volume-based OFI with a
    count-based equivalent.

    Justification: even without real volume, the *direction* of each tick
    is a real and observable property of the price stream. Persistent
    directional imbalance is a real signal of order-flow pressure visible
    to the broker's quote engine.
    """
    if direction_col not in ticks.columns:
        ticks = ticks.copy()
        ticks["direction"] = classify_by_quote(ticks)

    work = ticks[["timestamp", direction_col]].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.set_index("timestamp")

    up = (work[direction_col] > 0).astype("float32")
    down = (work[direction_col] < 0).astype("float32")

    freq = f"{window_seconds}s"
    up_sum = up.rolling(freq, min_periods=1).sum()
    down_sum = down.rolling(freq, min_periods=1).sum()
    total = up_sum + down_sum

    imbalance = np.where(total > 0, (up_sum - down_sum) / total, 0.0)
    return pd.Series(
        imbalance,
        index=work.index,
        name=f"tick_imb_{window_seconds}s",
    ).reset_index(drop=True)


def compute_tick_imbalance_multi_window(
    ticks:    pd.DataFrame,
    windows:  tuple[int, ...] = (1, 5, 15, 30, 60, 120),
) -> pd.DataFrame:
    """Tick imbalance at multiple time scales + cross-scale divergences."""
    ticks = ticks.copy()
    ticks["direction"] = classify_by_quote(ticks)

    result = pd.DataFrame({"timestamp": ticks["timestamp"].values})
    for w in windows:
        result[f"tick_imb_{w}s"] = compute_tick_imbalance(
            ticks, window_seconds=w, direction_col="direction"
        ).values

    if "tick_imb_5s" in result.columns and "tick_imb_60s" in result.columns:
        result["tick_imb_div_short"] = result["tick_imb_5s"] - result["tick_imb_60s"]
    if "tick_imb_30s" in result.columns and "tick_imb_120s" in result.columns:
        result["tick_imb_div_medium"] = result["tick_imb_30s"] - result["tick_imb_120s"]

    return result


def compute_signed_tick_delta(
    ticks:           pd.DataFrame,
    reset_session:   bool = True,
    session_reset_hour_utc: int = 0,
) -> pd.DataFrame:
    """
    Cumulative signed tick count, session-reset. Replaces the broken
    compute_volume_delta. Each tick contributes +1 (up-tick) or -1
    (down-tick); the running sum within a session is the signed_tick_delta.
    """
    ticks = ticks.copy()
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
    if "direction" not in ticks.columns:
        ticks["direction"] = classify_by_quote(ticks)

    if reset_session:
        # Anchor each tick to its session-start (UTC date + reset hour)
        session_start = (
            ticks["timestamp"].dt.floor("D")
            + pd.to_timedelta(session_reset_hour_utc, unit="h")
        )
        ticks["session"] = session_start
        ticks["std"] = ticks.groupby("session")["direction"].transform("cumsum")
    else:
        ticks["std"] = ticks["direction"].cumsum()

    ticks = ticks.rename(columns={"std": "signed_tick_delta"})
    out = ticks[["timestamp", "signed_tick_delta"]].copy()
    out["std_velocity"] = out["signed_tick_delta"].diff(5)
    out["std_acceleration"] = out["std_velocity"].diff(5)
    return out.rename(columns={
        "std_velocity": "signed_tick_velocity",
        "std_acceleration": "signed_tick_acceleration",
    })


def compute_tick_intensity(
    ticks:           pd.DataFrame,
    windows_seconds: tuple[int, ...] = (1, 10, 60),
) -> pd.DataFrame:
    """
    Tick intensity = ticks per second over rolling windows. Activity proxy
    that does not require volume. Useful for detecting bursts of activity
    (likely informed flow) vs quiet periods.
    """
    ticks = ticks.copy()
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
    indexed = ticks.set_index("timestamp")
    one = pd.Series(1.0, index=indexed.index)

    result = pd.DataFrame({"timestamp": ticks["timestamp"].values})
    for w in windows_seconds:
        freq = f"{w}s"
        # rolling.count over a time window gives count of obs in window
        cnt = one.rolling(freq, min_periods=1).sum()
        # ticks per second = count / window
        result[f"tick_intensity_{w}s"] = (cnt.values / float(w)).astype("float32")
    return result


# ===========================================================================
# Time-weighted average price (replaces volume-weighted VWAP)
# ===========================================================================

def compute_session_twap(
    ticks:                  pd.DataFrame,
    session_reset_hour_utc: int = 0,
) -> pd.DataFrame:
    """
    Time-weighted average price (TWAP) computed over the trading session.
    Uses time gaps between ticks as weights — no volume required.

    For a sequence of ticks, the TWAP at tick t is:
        twap_t = sum_{i<=t}(p_i * dt_i) / sum_{i<=t}(dt_i)
    where dt_i = time gap between tick i-1 and tick i.

    Resets at each session boundary. Mathematically meaningful even when
    volume is unobservable, and with high tick density approximates VWAP
    closely (since each tick represents roughly equal liquidity at retail
    timescales).
    """
    ticks = ticks.copy()
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
    ticks["session"] = (
        ticks["timestamp"].dt.floor("D")
        + pd.to_timedelta(session_reset_hour_utc, unit="h")
    )

    # Time gap from previous tick within the same session.
    # First tick of each session gets a gap of 0 so it contributes weight 0
    # (its TWAP = its own price; subsequent ticks weight by elapsed time).
    # Use timedelta arithmetic — astype("Int64") on shifted datetimes fails
    # because the first row per group is NaT and can't coerce.
    prev_ts = ticks.groupby("session")["timestamp"].shift(1)
    dt_td = ticks["timestamp"] - prev_ts            # Timedelta with NaT in first row
    dt_seconds = dt_td.dt.total_seconds().fillna(0.0)
    # Cap absurdly long gaps (e.g., overnight stale) at 60s to prevent any
    # single gap from dominating the running TWAP.
    dt_seconds = dt_seconds.clip(upper=60.0)

    pdt = ticks["mid"] * dt_seconds
    cum_pdt = pdt.groupby(ticks["session"]).cumsum()
    cum_dt = dt_seconds.groupby(ticks["session"]).cumsum()
    # TWAP only defined once any time has elapsed in the session.
    # Where cum_dt = 0 (first tick), fall back to current mid.
    twap = np.where(cum_dt > 0, cum_pdt / cum_dt.replace(0, np.nan), ticks["mid"])
    twap = pd.Series(twap, index=ticks.index, name="twap")

    twap_dev = ticks["mid"] - twap
    # Rolling std of deviation, within session, over last 100 ticks
    twap_std = twap_dev.groupby(ticks["session"]).transform(
        lambda x: x.rolling(100, min_periods=20).std()
    )
    twap_zscore = twap_dev / twap_std.replace(0, np.nan)

    return pd.DataFrame({
        "timestamp":   ticks["timestamp"].values,
        "twap":        twap.values,
        "twap_dev":    twap_dev.values,
        "twap_zscore": twap_zscore.values,
    })


# ===========================================================================
# Spread analysis (price/quote-only — no volume)
# ===========================================================================

def compute_spread_features(
    ticks:             pd.DataFrame,
    percentile_window: int = 200,
) -> pd.DataFrame:
    """
    Bid-ask spread dynamics. Spread is directly observable in the quote
    stream and does not depend on volume. These features capture market
    maker behavior.
    """
    ticks = ticks.copy()

    spread = ticks["spread"]
    ticks["spread_pct"] = spread / ticks["mid"] * 100

    def rolling_rank_last(x: pd.Series) -> float:
        return float(x.rank(pct=True).iloc[-1] * 100)

    ticks["spread_rank"] = spread.rolling(
        percentile_window, min_periods=20
    ).apply(rolling_rank_last, raw=False)

    rmean = spread.rolling(percentile_window, min_periods=20).mean()
    rstd = spread.rolling(percentile_window, min_periods=20).std()
    ticks["spread_zscore"] = (spread - rmean) / rstd.replace(0, np.nan)
    ticks["spread_expanding"] = (ticks["spread_zscore"] > 2.0).astype(np.float32)
    ticks["spread_velocity"] = spread.diff(5)

    return ticks[[
        "timestamp", "spread", "spread_pct", "spread_rank",
        "spread_zscore", "spread_expanding", "spread_velocity",
    ]]


# ===========================================================================
# Realized volatility + bipower variation (price returns only — no volume)
# ===========================================================================

def compute_realized_volatility(
    ticks:           pd.DataFrame,
    windows_seconds: tuple[int, ...] = (30, 120, 300, 900),
) -> pd.DataFrame:
    """
    Multi-scale realized volatility from log-returns of the mid price.
    Annualized using sqrt of trading-second scaling.
    """
    ticks = ticks.copy()
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
    log_ret = np.log(ticks["mid"]).diff()
    indexed = log_ret.copy()
    indexed.index = ticks["timestamp"].values

    result = pd.DataFrame({"timestamp": ticks["timestamp"].values})
    SECONDS_PER_TRADING_YEAR = 252.0 * 24.0 * 3600.0  # over 24/5 markets approximately
    for w in windows_seconds:
        freq = f"{w}s"
        rv = indexed.rolling(freq, min_periods=5).std() * np.sqrt(SECONDS_PER_TRADING_YEAR / w)
        result[f"rvol_{w}s"] = rv.values

    if "rvol_30s" in result.columns and "rvol_300s" in result.columns:
        denom = result["rvol_300s"].replace(0, np.nan)
        result["rvol_ratio"] = result["rvol_30s"] / denom

    return result


def compute_bipower_variation(
    ticks:          pd.DataFrame,
    window_seconds: int = 30,
) -> pd.Series:
    """
    Realized bipower variation (Barndorff-Nielsen & Shephard).
        BV_t = (pi/2) * sum_{i in window}(|r_i| * |r_{i-1}|)
    Robust to single-tick price jumps because each term involves the
    product of two consecutive |return|s — a single jump enters only via
    its product with adjacent (typically smaller) returns. Useful as a
    cleaner volatility regime measure.
    """
    ticks = ticks.copy()
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
    log_ret = np.log(ticks["mid"]).diff().abs()
    log_ret_prev = log_ret.shift(1)
    bp_term = (np.pi / 2.0) * log_ret * log_ret_prev

    indexed = bp_term.copy()
    indexed.index = ticks["timestamp"].values
    freq = f"{window_seconds}s"
    bv = indexed.rolling(freq, min_periods=5).sum()
    return pd.Series(
        bv.values,
        index=ticks.index,
        name=f"bipower_var_{window_seconds}s",
    )


def compute_amihud_count(
    ticks:          pd.DataFrame,
    window_seconds: int = 60,
) -> pd.Series:
    """
    Amihud-style illiquidity proxy that uses TICK COUNT instead of dollar
    volume:
        illiq_t = |return| / sqrt(tick_count)
    over a rolling window. High illiquidity = large price move per unit of
    activity. This avoids using fake Dukascopy volume entirely.
    """
    ticks = ticks.copy()
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
    indexed = ticks.set_index("timestamp")

    log_ret = np.log(indexed["mid"]).diff()
    abs_ret = log_ret.abs()
    one = pd.Series(1.0, index=indexed.index)

    freq = f"{window_seconds}s"
    sum_abs_ret = abs_ret.rolling(freq, min_periods=5).sum()
    cnt = one.rolling(freq, min_periods=5).sum()
    illiq = sum_abs_ret / np.sqrt(cnt.replace(0, np.nan))
    return pd.Series(illiq.values, index=ticks.index, name=f"amihud_count_{window_seconds}s")


# ===========================================================================
# Master builder
# ===========================================================================

def build_microstructure_features(
    ticks:                pd.DataFrame,
    tick_imb_windows:     tuple[int, ...] = (1, 5, 15, 30, 60, 120),
    rvol_windows:         tuple[int, ...] = (30, 120, 300, 900),
    intensity_windows:    tuple[int, ...] = (1, 10, 60),
    spread_window:        int = 200,
    twap_reset_hour:      int = 0,
    bipower_window:       int = 30,
    amihud_window:        int = 60,
) -> pd.DataFrame:
    """
    Build the full microstructure feature matrix from raw tick data,
    using ONLY price, spread, and tick-count signals — no fake Dukascopy
    volume. Output columns are documented in the module docstring.
    """
    if ticks.empty:
        return pd.DataFrame()

    logger.info(f"Building cleaned microstructure features from {len(ticks):,} ticks")

    ticks = ticks.copy()
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
    ticks = ticks.sort_values("timestamp").reset_index(drop=True)
    ticks["direction"] = classify_by_quote(ticks)

    # Base passthroughs (price + spread + direction; volume fields intentionally
    # NOT propagated — they are noise per audit)
    result = pd.DataFrame({
        "timestamp": ticks["timestamp"].values,
        "mid":       ticks["mid"].values,
        "spread":    ticks["spread"].values,
        "direction": ticks["direction"].values,
    })

    # Tick imbalance at multiple scales
    imb = compute_tick_imbalance_multi_window(ticks, windows=tick_imb_windows)
    for c in imb.columns:
        if c != "timestamp":
            result[c] = imb[c].values

    # Tick intensity
    inten = compute_tick_intensity(ticks, windows_seconds=intensity_windows)
    for c in inten.columns:
        if c != "timestamp":
            result[c] = inten[c].values

    # Signed tick delta (cumulative session)
    std = compute_signed_tick_delta(ticks, reset_session=True)
    for c in ("signed_tick_delta", "signed_tick_velocity", "signed_tick_acceleration"):
        if c in std.columns:
            result[c] = std[c].values

    # Session TWAP
    twap = compute_session_twap(ticks, session_reset_hour_utc=twap_reset_hour)
    for c in ("twap", "twap_dev", "twap_zscore"):
        if c in twap.columns:
            result[c] = twap[c].values

    # Spread features
    sp = compute_spread_features(ticks, percentile_window=spread_window)
    for c in ("spread_pct", "spread_rank", "spread_zscore",
              "spread_expanding", "spread_velocity"):
        if c in sp.columns:
            result[c] = sp[c].values

    # Realized volatility
    rv = compute_realized_volatility(ticks, windows_seconds=rvol_windows)
    for c in rv.columns:
        if c != "timestamp":
            result[c] = rv[c].values

    # Bipower variation (robust RV)
    result[f"bipower_var_{bipower_window}s"] = compute_bipower_variation(
        ticks, window_seconds=bipower_window
    ).values

    # Amihud-by-count illiquidity
    result[f"amihud_count_{amihud_window}s"] = compute_amihud_count(
        ticks, window_seconds=amihud_window
    ).values

    # Log return (1 lag)
    result["log_ret"] = np.log(ticks["mid"]).diff().values

    # Session/calendar features
    result["hour_utc"] = ticks["timestamp"].dt.hour.values
    result["minute_utc"] = ticks["timestamp"].dt.minute.values
    result["is_comex_window"] = (
        (result["hour_utc"] >= 13) & (result["hour_utc"] < 18)
    ).astype(np.float32)
    result["is_london_open"] = (
        (result["hour_utc"] >= 7) & (result["hour_utc"] < 12)
    ).astype(np.float32)

    logger.info(f"Cleaned feature matrix: {result.shape[1]} cols x {len(result):,} ticks")
    return result
