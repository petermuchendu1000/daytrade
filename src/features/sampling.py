"""
Event-driven sampling for financial time series.

Why this exists
---------------
PLAN.md §1 issue #1 (FATAL) — the existing pipeline samples entry candidates
uniformly via ``entry_mask.iloc[::100] = True``. Uniform-time sampling has two
fatal flaws for financial ML:

1. **It dilutes the signal.** Most market moments contain no information; only
   a small fraction (regime changes, breakouts, reversals) carry tradable
   information. Random sampling picks mostly the noisy moments.
2. **It violates the IID assumption** that downstream cross-validation relies
   on. Adjacent samples are highly correlated; samples taken every 100 ticks
   are nearly identical and effectively reduce statistical power.

This module replaces ``entry_mask.iloc[::100]`` with **CUSUM event sampling**:
emit a candidate event only when the cumulative log-return since the last
event has exceeded a threshold. This concentrates samples around informationally
significant moves and decorrelates them in time.

CUSUM filter (re-derived from first principles, no library)
-----------------------------------------------------------
Given log-returns r_1, r_2, ... and threshold h > 0:

    S+_t = max(0, S+_{t-1} + r_t)        # positive cumulative
    S-_t = min(0, S-_{t-1} + r_t)        # negative cumulative

When S+_t  >=  h: emit event with side = +1,  reset S+ = 0
When S-_t  <= -h: emit event with side = -1,  reset S- = 0

The two sums run independently — a downward filter doesn't reset on an upward
event and vice versa. This is critical: a sustained one-sided drift produces
multiple events on its side without false events on the opposite side.

Threshold modes
---------------
- **Static**: ``threshold=h`` constant. Use when you want a fixed bar of move
  size (e.g., 5 bps).
- **Volatility-scaled**: ``threshold=h_t = k * sigma_t`` where sigma_t is a
  backward-only rolling realized vol. Adapts to volatility regimes — emits
  fewer events in quiet markets and more in storms. Use when you want a
  consistent rate of events relative to current vol.

Lookahead-bias guarantee
------------------------
The CUSUM update at time t uses only r_1...r_t. The volatility-scaled threshold
sigma_t uses only the rolling window ending at t-1 (strictly backward). No
forward information leaks into event timestamps.

Output
------
DataFrame with one row per event:
  event_idx        int64    position in the input array (0-based)
  timestamp        datetime64[ns, UTC]
  side             int8     +1 (upward) or -1 (downward)
  cumulative_move  float64  the cumulative log-return that triggered (~ +/- h)
  threshold_used   float64  the h that was active at emission
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

EVENT_COLUMNS: tuple[str, ...] = (
    "event_idx", "timestamp", "side",
    "cumulative_move", "threshold_used",
)


class CUSUMSamplerError(ValueError):
    pass


@dataclass
class CUSUMStats:
    n_input:           int
    n_events:          int
    n_pos:             int
    n_neg:             int
    mean_threshold:    float
    first_event_idx:   Optional[int]
    last_event_idx:    Optional[int]
    pct_sampled:       float


# ---------------------------------------------------------------------------
# Core inner loop (pure-numpy; explicit, deterministic, no dependencies)
# ---------------------------------------------------------------------------

def _cusum_inner(
    log_returns: np.ndarray,
    thresholds:  np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Inner CUSUM loop. Pure numpy; deterministic; O(n).

    Args:
        log_returns: 1-D array of log-returns of length n. log_returns[0] is
                     defined as 0 (no predecessor).
        thresholds:  1-D array of length n giving the threshold active at each
                     index. Must be strictly positive everywhere except possibly
                     the warm-up region (where any non-positive value disables
                     emission for that index).

    Returns:
        (event_idx, side, cumulative_move, threshold_at_emission) — all 1-D
        arrays of equal length (number of events).
    """
    n = log_returns.shape[0]
    if thresholds.shape[0] != n:
        raise CUSUMSamplerError(
            f"thresholds length {thresholds.shape[0]} != log_returns length {n}"
        )

    s_pos = 0.0
    s_neg = 0.0
    out_idx = []
    out_side = []
    out_move = []
    out_thresh = []

    for t in range(n):
        r = log_returns[t]
        h = thresholds[t]

        # NaN-safety: a NaN return means we have no information at this step.
        # Carry the running sums forward but do not emit.
        if not (r == r):  # NaN check
            continue

        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)

        # Disable emission if threshold is non-positive (warm-up region).
        if not (h > 0.0):
            continue

        # Check for emissions. If both fire on the same step (extreme case),
        # emit the larger-magnitude side first.
        emit_pos = s_pos >= h
        emit_neg = s_neg <= -h
        if emit_pos and emit_neg:
            if s_pos >= -s_neg:
                out_idx.append(t); out_side.append(+1)
                out_move.append(s_pos); out_thresh.append(h); s_pos = 0.0
                # Then handle the negative side too
                out_idx.append(t); out_side.append(-1)
                out_move.append(s_neg); out_thresh.append(h); s_neg = 0.0
            else:
                out_idx.append(t); out_side.append(-1)
                out_move.append(s_neg); out_thresh.append(h); s_neg = 0.0
                out_idx.append(t); out_side.append(+1)
                out_move.append(s_pos); out_thresh.append(h); s_pos = 0.0
        elif emit_pos:
            out_idx.append(t); out_side.append(+1)
            out_move.append(s_pos); out_thresh.append(h); s_pos = 0.0
        elif emit_neg:
            out_idx.append(t); out_side.append(-1)
            out_move.append(s_neg); out_thresh.append(h); s_neg = 0.0

    return (
        np.asarray(out_idx, dtype=np.int64),
        np.asarray(out_side, dtype=np.int8),
        np.asarray(out_move, dtype=np.float64),
        np.asarray(out_thresh, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Threshold construction (lookahead-free)
# ---------------------------------------------------------------------------

def build_static_thresholds(n: int, value: float) -> np.ndarray:
    """All-elements constant threshold, with a one-sample warm-up disabled."""
    if value <= 0:
        raise CUSUMSamplerError(f"static threshold must be > 0, got {value}")
    out = np.full(n, value, dtype=np.float64)
    if n > 0:
        # The first element has log_return=0 (no predecessor). Disable emission
        # there to avoid spurious emissions if h were 0.
        out[0] = 0.0
    return out


def build_volatility_scaled_thresholds(
    log_returns: np.ndarray,
    k:           float,
    window:      int,
) -> np.ndarray:
    """
    h_t = k * sigma_t  where sigma_t is the rolling std of log_returns over
    the prior `window` observations (strictly backward-looking).

    Indices where sigma_t cannot be computed (warm-up: t < window) get
    threshold = 0 (emission disabled), so no events fire until enough
    history has accumulated.
    """
    if k <= 0:
        raise CUSUMSamplerError(f"k must be > 0, got {k}")
    if window < 2:
        raise CUSUMSamplerError(f"window must be >= 2, got {window}")
    n = log_returns.shape[0]
    out = np.zeros(n, dtype=np.float64)
    if n < window + 1:
        return out

    s = pd.Series(log_returns)
    # std at index t uses [t-window+1 .. t]. We want strictly backward — i.e.,
    # at index t the threshold should depend only on data BEFORE t. So shift by
    # one: sigma_t = std of [t-window .. t-1].
    sigma = s.rolling(window=window, min_periods=window).std().shift(1)
    valid = sigma.notna() & (sigma > 0)
    out[valid.values] = (k * sigma[valid].values).astype(np.float64)
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def cusum_events(
    prices:                pd.Series | pd.DataFrame,
    threshold:             Optional[float] = None,
    threshold_k:           Optional[float] = None,
    threshold_window:      int = 100,
    timestamp_col:         str = "timestamp",
    price_col:             str = "mid",
) -> tuple[pd.DataFrame, CUSUMStats]:
    """
    Run CUSUM filter on a price series and return events.

    Args:
        prices: either a Series of prices indexed by datetime, or a DataFrame
                with a timestamp column and a price column.
        threshold: static threshold h. Mutually exclusive with threshold_k.
        threshold_k: multiplier for vol-scaled threshold (h_t = k * sigma_t).
                     Mutually exclusive with threshold.
        threshold_window: lookback window in samples for sigma_t (when k mode).
        timestamp_col, price_col: column names if `prices` is a DataFrame.

    Returns:
        (events_df, stats)
        events_df has columns EVENT_COLUMNS.
    """
    if (threshold is None) == (threshold_k is None):
        raise CUSUMSamplerError(
            "exactly one of threshold (static) or threshold_k (vol-scaled) "
            "must be set"
        )

    # Normalize input to (timestamps, prices) numpy arrays
    if isinstance(prices, pd.DataFrame):
        if timestamp_col not in prices.columns or price_col not in prices.columns:
            raise CUSUMSamplerError(
                f"DataFrame must contain '{timestamp_col}' and '{price_col}'"
            )
        ts = pd.to_datetime(prices[timestamp_col], utc=True)
        p = prices[price_col].astype("float64").to_numpy()
    elif isinstance(prices, pd.Series):
        if not isinstance(prices.index, pd.DatetimeIndex):
            raise CUSUMSamplerError("prices Series must have a DatetimeIndex")
        ts = prices.index
        if ts.tz is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        ts = pd.to_datetime(ts, utc=True)
        p = prices.astype("float64").to_numpy()
    else:
        raise CUSUMSamplerError(f"unsupported prices type: {type(prices).__name__}")

    n = p.shape[0]
    if n == 0:
        empty = pd.DataFrame(columns=list(EVENT_COLUMNS))
        return empty, CUSUMStats(0, 0, 0, 0, 0.0, None, None, 0.0)

    # Validate inputs
    if not pd.Series(ts).is_monotonic_increasing:
        raise CUSUMSamplerError("timestamps must be monotonic increasing")
    if (p <= 0).any():
        raise CUSUMSamplerError("prices must be strictly positive (log-returns required)")
    if not np.isfinite(p).all():
        raise CUSUMSamplerError("prices contain non-finite values")

    # Compute log-returns; pad first element with 0 (no predecessor)
    log_p = np.log(p)
    log_returns = np.empty(n, dtype=np.float64)
    log_returns[0] = 0.0
    log_returns[1:] = np.diff(log_p)

    # Build thresholds (lookahead-free)
    if threshold is not None:
        thresholds = build_static_thresholds(n, threshold)
    else:
        thresholds = build_volatility_scaled_thresholds(
            log_returns, threshold_k, threshold_window
        )

    # Run CUSUM
    idx, side, move, thresh_at = _cusum_inner(log_returns, thresholds)

    if idx.size == 0:
        empty = pd.DataFrame(columns=list(EVENT_COLUMNS))
        return empty, CUSUMStats(
            n_input=n, n_events=0, n_pos=0, n_neg=0,
            mean_threshold=float(thresholds[thresholds > 0].mean()) if (thresholds > 0).any() else 0.0,
            first_event_idx=None, last_event_idx=None, pct_sampled=0.0,
        )

    # ``ts`` is a tz-aware DatetimeIndex (or Series). Use positional indexing
    # via .take() / .iloc to preserve the timezone — naive numpy slicing via
    # ts.values[idx] would strip it.
    if isinstance(ts, pd.DatetimeIndex):
        event_ts = ts.take(idx)
    else:
        event_ts = ts.iloc[idx].values  # may strip tz, fix below
        event_ts = pd.DatetimeIndex(event_ts).tz_localize("UTC") if pd.DatetimeIndex(event_ts).tz is None else pd.DatetimeIndex(event_ts)

    events = pd.DataFrame({
        "event_idx":       idx,
        "timestamp":       event_ts,
        "side":            side,
        "cumulative_move": move,
        "threshold_used":  thresh_at,
    })

    # Self-validation
    if not events["timestamp"].is_monotonic_increasing:
        raise CUSUMSamplerError("emitted events are not monotonic in time")
    if not events["side"].isin([-1, 1]).all():
        raise CUSUMSamplerError("invalid side values emitted")

    stats = CUSUMStats(
        n_input=n,
        n_events=len(events),
        n_pos=int((events["side"] == 1).sum()),
        n_neg=int((events["side"] == -1).sum()),
        mean_threshold=float(thresholds[thresholds > 0].mean()) if (thresholds > 0).any() else 0.0,
        first_event_idx=int(events["event_idx"].iloc[0]),
        last_event_idx=int(events["event_idx"].iloc[-1]),
        pct_sampled=round(len(events) / n * 100, 4),
    )
    return events, stats
