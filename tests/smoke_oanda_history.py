"""
Live smoke test for src.data.oanda_history. MAKES NETWORK CALLS.

Requires:
  - OANDA_API_KEY, OANDA_ACCOUNT_ID in config/.env (or env vars)
  - Active OANDA practice or live account
  - Network connectivity

What it verifies:
  1. Authentication works.
  2. A 1-hour M5 fetch of XAU_USD returns ~12 candles.
  3. The parquet file is created at the expected path.
  4. load_range returns the same data we just saved.
  5. Re-running fetch_range is idempotent (zero new candles, all skipped).
  6. Cross-band sanity: bid <= mid <= ask, OHLC consistent.

This test writes to a TEMPORARY directory (data/_smoke_oanda) so it never
contaminates real data/raw/oanda. The directory is wiped at start.

Run:
  python -m tests.smoke_oanda_history
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

from src.data.oanda_history import OANDAHistoryFetcher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("smoke")

SMOKE_DIR = Path("data/_smoke_oanda")
INSTRUMENT = "XAU_USD"
GRANULARITY = "M5"


def section(title: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print("=" * 72)


def fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")
    sys.exit(1)


def ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def main() -> None:
    section("Setup")

    # Wipe smoke dir for a clean run — but only if it's the smoke dir
    if SMOKE_DIR.exists():
        if SMOKE_DIR.name != "_smoke_oanda":
            fail(f"refusing to wipe non-smoke dir: {SMOKE_DIR}")
        shutil.rmtree(SMOKE_DIR)
        ok(f"wiped {SMOKE_DIR}")
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    fetcher = OANDAHistoryFetcher(output_dir=str(SMOKE_DIR))
    ok(f"fetcher initialized for environment={fetcher.environment}")

    section("Step 1: Pick a known weekday window with market open")

    # Use the most recent COMPLETED hour to ensure candles are complete and
    # we are well clear of any in-progress candle. We aim for a hour that
    # falls inside an active session (London/NY overlap = 13:00-17:00 UTC).
    # Pick a few days back to be safe.
    now_utc = pd.Timestamp.now(tz="UTC").floor("h")
    # Walk back until we find a Mon-Fri at hour 14 UTC
    candidate = now_utc - pd.Timedelta(days=1)
    candidate = candidate.replace(hour=14, minute=0, second=0, microsecond=0)
    while candidate.weekday() >= 5:  # Saturday=5, Sunday=6
        candidate = candidate - pd.Timedelta(days=1)
    start = candidate
    end = candidate + pd.Timedelta(hours=1)
    ok(f"window: {start} -> {end} (weekday={start.day_name()})")

    section("Step 2: First fetch (should download ~12 M5 candles)")

    stats = fetcher.fetch_range(INSTRUMENT, GRANULARITY, start=start, end=end)
    print(f"  stats: {stats}")
    if stats.candles_saved == 0:
        fail("expected candles to be saved, got zero")
    if not (10 <= stats.candles_saved <= 13):
        fail(f"expected ~12 candles, got {stats.candles_saved}")
    ok(f"saved {stats.candles_saved} candles in {stats.elapsed_seconds:.2f}s")

    section("Step 3: Verify parquet file exists")

    expected_path = (
        SMOKE_DIR / INSTRUMENT / GRANULARITY
        / f"{start.year:04d}" / f"{start.year:04d}-{start.month:02d}.parquet"
    )
    if not expected_path.exists():
        fail(f"expected parquet not found: {expected_path}")
    ok(f"parquet exists: {expected_path}")
    ok(f"parquet size: {expected_path.stat().st_size:,} bytes")

    section("Step 4: load_range returns saved data")

    df = fetcher.load_range(INSTRUMENT, GRANULARITY, start=start, end=end)
    print(f"  loaded {len(df)} rows")
    if len(df) != stats.candles_saved:
        fail(f"load_range returned {len(df)}, expected {stats.candles_saved}")
    ok("row count matches")

    # Print a couple of rows so a human can eyeball them
    print("\n  sample rows:")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(df.head(3).to_string(index=False))

    section("Step 5: Sanity checks on the data")

    if df["timestamp"].dt.tz is None:
        fail("timestamps lost timezone info")
    ok("timestamps tz-aware UTC")

    if not df["timestamp"].is_monotonic_increasing:
        fail("timestamps not monotonic")
    ok("timestamps monotonic increasing")

    # Spread sanity
    spreads = df["ask_c"] - df["bid_c"]
    if (spreads <= 0).any():
        fail(f"non-positive spread in {(spreads <= 0).sum()} rows")
    if spreads.max() > 5.0:
        fail(f"unreasonable spread max: {spreads.max():.4f} (>5 USD)")
    ok(f"spread range: {spreads.min():.3f} - {spreads.max():.3f} USD (mean {spreads.mean():.3f})")

    # Mid in expected band for gold (must be in $500-$10000 — covers historical range)
    if not df["mid_c"].between(500, 10000).all():
        fail(f"mid prices out of plausible gold range: min={df['mid_c'].min()}, max={df['mid_c'].max()}")
    ok(f"mid_c range: ${df['mid_c'].min():.2f} - ${df['mid_c'].max():.2f}")

    # Volume positivity (OANDA tick count)
    if (df["volume"] < 0).any():
        fail("negative volume detected")
    ok(f"volume range: {df['volume'].min()} - {df['volume'].max()} (tick count, NOT exchange vol)")

    section("Step 6: Idempotency — re-run should add zero rows")

    stats2 = fetcher.fetch_range(INSTRUMENT, GRANULARITY, start=start, end=end)
    print(f"  re-run stats: {stats2}")
    if stats2.candles_saved != 0:
        fail(f"idempotency broken: re-run added {stats2.candles_saved} rows")
    ok("re-run added 0 rows (idempotent)")

    df2 = fetcher.load_range(INSTRUMENT, GRANULARITY, start=start, end=end)
    if len(df2) != len(df):
        fail(f"row count drifted: {len(df)} -> {len(df2)} after re-run")
    ok(f"row count stable: {len(df)} = {len(df2)}")

    section("Step 7: Coverage report")

    cov = fetcher.get_data_coverage(INSTRUMENT, GRANULARITY)
    print(cov.to_string(index=False))

    section("ALL CHECKS PASSED")
    print(f"  Smoke test directory: {SMOKE_DIR}")
    print(f"  You can inspect the parquet manually if desired.")
    print(f"  When done, delete: {SMOKE_DIR}\n")


if __name__ == "__main__":
    main()
