"""
Smoke test for src.data.lbma_fix.

If config/.env has FRED_API_KEY and data/raw/macro/fred_macro.parquet exists,
the FRED path is exercised. Otherwise only the live LBMA JSON endpoint is tested.

Run:
  python -m tests.smoke_lbma_fix
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

from src.data.lbma_fix import LBMAFixFetcher

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

OUT_DIR = Path("data/_smoke_lbma_out")


def fail(msg: str):
    print(f"  [FAIL] {msg}")
    sys.exit(1)


def ok(msg: str):
    print(f"  [OK]   {msg}")


def section(title: str):
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def main():
    if OUT_DIR.exists():
        if not OUT_DIR.name.startswith("_smoke_"):
            fail("refusing to wipe non-smoke dir")
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    section("Step 1: build (live JSON + FRED if available)")
    fetcher = LBMAFixFetcher(
        macro_dir="data/raw/macro",   # use real FRED data if present
        output_dir=str(OUT_DIR),
    )
    stats = fetcher.build()
    print(f"  stats: {stats}")
    if stats.rows_built == 0:
        fail("no rows built from any source")
    ok(f"built {stats.rows_built} rows; FRED={stats.fred_rows}, JSON={stats.json_rows}")
    ok(f"date range: {stats.first_date.date()} -> {stats.last_date.date()}")

    section("Step 2: load and inspect")
    df = fetcher.load()
    print(f"  total rows: {len(df)}")
    print("  head:")
    print(df.head(3).to_string(index=False))
    print("  tail:")
    print(df.tail(3).to_string(index=False))

    # Range covers Bretton Woods era ($35 floor in 1968) onwards
    if not df["pm_fix_usd"].between(20, 30000).all():
        fail(f"pm_fix_usd out of range: {df['pm_fix_usd'].min()} - {df['pm_fix_usd'].max()}")
    ok(f"pm_fix_usd range: ${df['pm_fix_usd'].min():.2f} - ${df['pm_fix_usd'].max():.2f}")
    # Most recent fix should be in the current-era range
    recent_max = df.tail(30)["pm_fix_usd"].max()
    if not (1000 < recent_max < 30000):
        fail(f"recent fix out of plausible 2020s range: {recent_max}")
    ok(f"most recent fix: ${df['pm_fix_usd'].iloc[-1]:.2f}")

    src_counts = df["source"].value_counts().to_dict()
    ok(f"source breakdown: {src_counts}")

    if df["date"].duplicated().any():
        fail("duplicate dates after merge")
    ok("no duplicate dates")

    section("Step 3: idempotency — re-build should produce same result")
    stats2 = fetcher.build()
    if stats2.rows_built != stats.rows_built and abs(stats2.rows_built - stats.rows_built) > 1:
        fail(f"row count drifted: {stats.rows_built} -> {stats2.rows_built} (>1 diff)")
    ok(f"re-build stable: {stats.rows_built} -> {stats2.rows_built} rows (allow ±1 if new fix printed)")

    section("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
