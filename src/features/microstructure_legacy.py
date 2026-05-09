"""
LEGACY microstructure features for XAU/USD — DO NOT IMPORT INTO LIVE PIPELINE.

Status: forensic archive of the volume-based features removed in the
2026-05-09 cleanup. See PLAN.md §37 and reports/dukascopy_volume_audit.md.

REBUILT 2026-05-09 after accidental deletion. The original file was
preserved verbatim from a pre-audit checkpoint; this rebuild reconstructs
the function surface and canonical algorithm bodies from PLAN.md §37.1
documentation. Behavior should match in algorithm and column names but may
differ from the deleted original in formatting, comments, and minor
implementation details.

What this module contains
-------------------------
  - compute_ofi              Order Flow Imbalance using ask_vol+bid_vol
  - compute_ofi_multi_window OFI at multiple time scales + cross-scale divergence
  - compute_volume_delta     Cumulative session signed volume
  - compute_session_vwap     Volume-weighted average price (session-reset)
  - compute_kyles_lambda     Price-impact coefficient (Kyle 1985)
  - build_microstructure_features_legacy  Master builder (legacy schema)

Why archived rather than deleted (PLAN.md §37.6)
------------------------------------------------
  - Forensic comparison if a future regression points back to legacy behavior
  - Canonical record of the exact algorithms that were retired

Why NOT to use these (audit verdict)
------------------------------------
The audit at reports/dukascopy_volume_audit.md proved Dukascopy's
ask_vol/bid_vol have a Pearson correlation of -0.0063 with real COMEX
exchange volume. Every feature here is therefore built on broker-side
liquidity estimate, not transacted volume — empirically noise.

For the live, post-audit replacements see src/features/microstructure.py:
  compute_ofi              -> compute_tick_imbalance
  compute_volume_delta     -> compute_signed_tick_delta
  compute_session_vwap     -> compute_session_twap
  compute_kyles_lambda     -> compute_amihud_count
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ===========================================================================
# Tick-direction classification (kept for parity with live module signatures)
# ===========================================================================

def classify_tick_direction(ticks: pd.DataFrame) -> pd.Series:
    """
    Lee-Ready (1991) tick test. Returns +1 (up-tick / inferred buy) or -1
    (down-tick / inferred sell) per tick based on mid-price change.
    Zero ticks inherit the prior classification.
    """
    mid_chg = ticks["mid"].diff()
    direction = np.sign(mid_chg)
    direction = direction.replace(0, np.nan).ffill().fillna(1.0)
    return direction.astype(np.float32)


def classify_by_quote(ticks: pd.DataFrame) -> pd.Series:
    """
    Quote-rule classification. mid > (bid+ask)/2 → +1 (buyer-initiated);
    mid < midpoint → -1 (seller-initiated). Ties fall back to tick test.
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
# Order Flow Imbalance — REMOVED (uses fake volume)
# ===========================================================================

def compute_ofi(
    ticks:           pd.DataFrame,
    window_seconds:  int = 30,
    direction_col:   str = "direction",
) -> pd.Series:
    """
    Order Flow Imbalance per Cont/Kukanov/Stoikov (2014), adapted for the
    retail OTC quote stream:

        OFI_t = sum_{i in window}(direction_i * total_vol_i)
                / sum_{i in window}(total_vol_i)

    where total_vol_i = ask_vol_i + bid_vol_i. Range [-1, +1].

    ARCHIVED. total_vol is broker-side liquidity estimate (Dukascopy
    ask_vol+bid_vol); this signal is empirically noise. See
    src/features/microstructure.py::compute_tick_imbalance for the
    count-based replacement.
    """
    if direction_col not in ticks.columns:
        ticks = ticks.copy()
        ticks["direction"] = classify_by_quote(ticks)

    work = ticks[["timestamp", direction_col]].copy()
    total_vol = ticks["ask_vol"] + ticks["bid_vol"]
    work["signed_vol"] = ticks[direction_col].values * total_vol.values
    work["abs_vol"] = total_vol.values
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.set_index("timestamp")

    freq = f"{window_seconds}s"
    signed_sum = work["signed_vol"].rolling(freq, min_periods=1).sum()
    abs_sum = work["abs_vol"].rolling(freq, min_periods=1).sum()

    ofi = np.where(abs_sum > 0, signed_sum / abs_sum, 0.0)
    return pd.Series(
        ofi,
        index=work.index,
        name=f"ofi_{window_seconds}s",
    ).reset_index(drop=True)


def compute_ofi_multi_window(
    ticks:    pd.DataFrame,
    windows:  tuple[int, ...] = (1, 5, 15, 30, 60, 120),
) -> pd.DataFrame:
    """OFI at multiple time scales + cross-scale divergences. ARCHIVED."""
    ticks = ticks.copy()
    ticks["direction"] = classify_by_quote(ticks)

    result = pd.DataFrame({"timestamp": ticks["timestamp"].values})
    for w in windows:
        result[f"ofi_{w}s"] = compute_ofi(
            ticks, window_seconds=w, direction_col="direction"
        ).values

    if "ofi_5s" in result.columns and "ofi_60s" in result.columns:
        result["ofi_div_short"] = result["ofi_5s"] - result["ofi_60s"]
    if "ofi_30s" in result.columns and "ofi_120s" in result.columns:
        result["ofi_div_medium"] = result["ofi_30s"] - result["ofi_120s"]

    return result


# ===========================================================================
# Volume Delta — REMOVED (also originally had a KeyError bug)
# ===========================================================================

def compute_volume_delta(
    ticks:                  pd.DataFrame,
    reset_session:          bool = True,
    session_reset_hour_utc: int = 0,
) -> pd.DataFrame:
    """
    Cumulative session signed volume:
        volume_delta_t = sum_{i<=t in session}(direction_i * total_vol_i)

    NOTE: PLAN.md §37.1 records that the original implementation
    referenced ticks["net_vol"] which is undefined and raised KeyError on
    every call. This rebuild implements the algorithm correctly as
    direction * (ask_vol+bid_vol). ARCHIVED ONLY — see
    src/features/microstructure.py::compute_signed_tick_delta for the
    count-based replacement.
    """
    ticks = ticks.copy()
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
    if "direction" not in ticks.columns:
        ticks["direction"] = classify_by_quote(ticks)

    total_vol = ticks["ask_vol"] + ticks["bid_vol"]
    ticks["signed_vol"] = ticks["direction"].values * total_vol.values

    if reset_session:
        session_start = (
            ticks["timestamp"].dt.floor("D")
            + pd.to_timedelta(session_reset_hour_utc, unit="h")
        )
        ticks["session"] = session_start
        ticks["volume_delta"] = ticks.groupby("session")["signed_vol"].transform("cumsum")
    else:
        ticks["volume_delta"] = ticks["signed_vol"].cumsum()

    out = ticks[["timestamp", "volume_delta"]].copy()
    out["volume_delta_velocity"] = out["volume_delta"].diff(5)
    out["volume_delta_acceleration"] = out["volume_delta_velocity"].diff(5)
    return out


# ===========================================================================
# Volume-weighted average price — REMOVED (replaced by TWAP)
# ===========================================================================

def compute_session_vwap(
    ticks:                  pd.DataFrame,
    session_reset_hour_utc: int = 0,
) -> pd.DataFrame:
    """
    Cumulative session VWAP:
        vwap_t = sum_{i<=t in session}(p_i * v_i) / sum_{i<=t in session}(v_i)
    where v_i = ask_vol_i + bid_vol_i.

    ARCHIVED. v_i is broker-side liquidity estimate, not transacted
    volume. See src/features/microstructure.py::compute_session_twap for
    the time-weighted replacement.
    """
    ticks = ticks.copy()
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
    ticks["session"] = (
        ticks["timestamp"].dt.floor("D")
        + pd.to_timedelta(session_reset_hour_utc, unit="h")
    )

    total_vol = ticks["ask_vol"] + ticks["bid_vol"]
    pv = ticks["mid"] * total_vol

    cum_pv = pv.groupby(ticks["session"]).cumsum()
    cum_v = total_vol.groupby(ticks["session"]).cumsum()
    vwap = np.where(cum_v > 0, cum_pv / cum_v.replace(0, np.nan), ticks["mid"])
    vwap = pd.Series(vwap, index=ticks.index, name="vwap")

    vwap_dev = ticks["mid"] - vwap
    vwap_std = vwap_dev.groupby(ticks["session"]).transform(
        lambda x: x.rolling(100, min_periods=20).std()
    )
    vwap_zscore = vwap_dev / vwap_std.replace(0, np.nan)

    return pd.DataFrame({
        "timestamp":   ticks["timestamp"].values,
        "vwap":        vwap.values,
        "vwap_dev":    vwap_dev.values,
        "vwap_zscore": vwap_zscore.values,
    })


# ===========================================================================
# Kyle's Lambda — REMOVED (slow O(n*window) loop AND requires real volume)
# ===========================================================================

def compute_kyles_lambda(
    ticks:  pd.DataFrame,
    window: int = 100,
) -> pd.Series:
    """
    Kyle's lambda (1985) — price-impact coefficient. Within a rolling
    window, regress delta_p on signed_vol; the OLS slope is the price
    impact per unit signed volume. Higher lambda = more illiquid.

    Implementation note (per PLAN.md §37.1): original was an O(n*window)
    Python loop, intentionally preserved here as the same loop for
    behavioural parity. ARCHIVED — see
    src/features/microstructure.py::compute_amihud_count for the
    count-based illiquidity replacement.
    """
    ticks = ticks.copy()
    if "direction" not in ticks.columns:
        ticks["direction"] = classify_by_quote(ticks)

    total_vol = ticks["ask_vol"].values + ticks["bid_vol"].values
    signed_vol = ticks["direction"].values * total_vol
    delta_p = ticks["mid"].diff().values

    n = len(ticks)
    lam = np.full(n, np.nan, dtype=np.float64)
    for i in range(window, n):
        x = signed_vol[i - window + 1 : i + 1]
        y = delta_p[i - window + 1 : i + 1]
        denom = float(np.sum(x * x))
        if denom <= 0.0 or not np.isfinite(denom):
            continue
        num = float(np.nansum(x * y))
        if not np.isfinite(num):
            continue
        lam[i] = num / denom

    return pd.Series(lam, index=ticks.index, name="kyles_lambda")


# ===========================================================================
# Master builder — REMOVED (legacy schema with fake-volume features)
# ===========================================================================

def build_microstructure_features_legacy(
    ticks:                pd.DataFrame,
    ofi_windows:          tuple[int, ...] = (1, 5, 15, 30, 60, 120),
    vwap_reset_hour:      int = 0,
    kyles_lambda_window:  int = 100,
) -> pd.DataFrame:
    """
    LEGACY master builder. Produces the pre-audit microstructure feature
    matrix including fake-volume signals. ARCHIVED ONLY — use
    src.features.microstructure.build_microstructure_features instead.

    Renamed from the original `build_microstructure_features` to
    `build_microstructure_features_legacy` in this rebuild to prevent name
    collision if both modules are accidentally imported into the same
    namespace.
    """
    if ticks.empty:
        return pd.DataFrame()

    logger.warning(
        "LEGACY microstructure builder invoked — output includes fake-volume "
        "features rejected by audit at reports/dukascopy_volume_audit.md"
    )

    ticks = ticks.copy()
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
    ticks = ticks.sort_values("timestamp").reset_index(drop=True)
    ticks["direction"] = classify_by_quote(ticks)

    result = pd.DataFrame({
        "timestamp": ticks["timestamp"].values,
        "mid":       ticks["mid"].values,
        "spread":    ticks["spread"].values,
        "direction": ticks["direction"].values,
    })

    # Fake-volume passthroughs (these columns were emitted by the original
    # legacy schema; they are noise per audit).
    result["ask_vol"] = ticks["ask_vol"].values
    result["bid_vol"] = ticks["bid_vol"].values
    result["total_vol"] = (ticks["ask_vol"] + ticks["bid_vol"]).values

    # OFI multi-window
    ofi_df = compute_ofi_multi_window(ticks, windows=ofi_windows)
    for c in ofi_df.columns:
        if c != "timestamp":
            result[c] = ofi_df[c].values

    # Volume delta
    vd = compute_volume_delta(ticks, reset_session=True)
    for c in ("volume_delta", "volume_delta_velocity", "volume_delta_acceleration"):
        if c in vd.columns:
            result[c] = vd[c].values

    # Session VWAP
    vwap_df = compute_session_vwap(ticks, session_reset_hour_utc=vwap_reset_hour)
    for c in ("vwap", "vwap_dev", "vwap_zscore"):
        if c in vwap_df.columns:
            result[c] = vwap_df[c].values

    # Kyle's lambda
    result["kyles_lambda"] = compute_kyles_lambda(
        ticks, window=kyles_lambda_window
    ).values

    # Log return + simple session features
    result["log_ret"] = np.log(ticks["mid"]).diff().values
    result["hour_utc"] = ticks["timestamp"].dt.hour.values
    result["minute_utc"] = ticks["timestamp"].dt.minute.values

    logger.info(f"Legacy feature matrix: {result.shape[1]} cols x {len(result):,} ticks")
    return result
