"""
Live smoke test for src.data.yahoo_gc. MAKES NETWORK CALLS.

Validates:
  1. yfinance fetches GC=F (the critical real-volume symbol)
  2. Schema and validation pass
  3. Idempotency on re-fetch

Writes to data/_smoke_yahoo (cleaned at start). Run:
  python -m tests.smoke_yahoo_gc
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

from src.data.yahoo_gc import YahooDailyFetcher

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

SMOKE_DIR = Path("data/_smoke_yahoo")


def fail(msg: str):
    print(f"  [FAIL] {msg}")
    sys.exit(1)


def ok(msg: str):
    print(f"  [OK]   {msg}")


def section(title: str):
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def main():
    if SMOKE_DIR.exists():
        if SMOKE_DIR.name != "_smoke_yahoo":
            fail("refusing to wipe non-smoke dir")
        shutil.rmtree(SMOKE_DIR)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    fetcher = YahooDailyFetcher(output_dir=str(SMOKE_DIR))
    ok(f"fetcher initialized: {SMOKE_DIR}")

    section("Step 1: fetch GC=F last 30 calendar days")
    end = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    start = (pd.Timestamp.utcnow() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    stats = fetcher.fetch_symbol("GC=F", start=start, end=end)
    print(f"  stats: {stats}")
    if stats.error:
        fail(f"yfinance error: {stats.error}")
    if stats.rows_saved < 10:
        fail(f"expected at least 10 trading days, got {stats.rows_saved}")
    ok(f"saved {stats.rows_saved} trading days; range {stats.first_date.date()} -> {stats.last_date.date()}")

    section("Step 2: load and inspect")
    df = fetcher.load_symbol("GC=F")
    print(df.tail(5).to_string(index=False))

    if df["volume"].sum() == 0:
        fail("GC=F volume is all zero — should be REAL exchange volume")
    ok(f"non-zero volume confirmed (sum: {df['volume'].sum():,})")

    if not df["close"].between(500, 10000).all():
        fail(f"close out of plausible gold range: {df['close'].min()} - {df['close'].max()}")
    ok(f"close range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")

    section("Step 3: idempotency — re-fetch same range adds zero rows")
    stats2 = fetcher.fetch_symbol("GC=F", start=start, end=end)
    print(f"  stats: {stats2}")
    if stats2.rows_saved != 0:
        fail(f"idempotency broken: re-fetch saved {stats2.rows_saved} rows")
    ok("re-fetch added 0 rows")

    section("Step 4: fetch ^VIX (different symbol, no Adj Close natively)")
    stats3 = fetcher.fetch_symbol("^VIX", start=start, end=end)
    if stats3.error:
        fail(f"^VIX error: {stats3.error}")
    ok(f"^VIX: {stats3.rows_saved} rows")
    df_vix = fetcher.load_symbol("^VIX")
    if not df_vix["close"].between(5, 200).all():
        fail(f"VIX out of plausible range: {df_vix['close'].min()} - {df_vix['close'].max()}")
    ok(f"VIX range: {df_vix['close'].min():.2f} - {df_vix['close'].max():.2f}")

    section("Step 5: coverage report")
    cov = fetcher.get_data_coverage()
    print(cov.to_string(index=False))

    section("ALL CHECKS PASSED")
    print(f"  cleanup: rm -rf {SMOKE_DIR}")


if __name__ == "__main__":
    main()
