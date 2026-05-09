"""
Smoke test for src.data.cme_volume.
Requires GC=F yahoo data and (optionally) COT data.

Run:
  python -m tests.smoke_cme_volume
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

from src.data.yahoo_gc import YahooDailyFetcher
from src.data.cme_volume import CMEVolumeBuilder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

YAHOO_DIR = Path("data/_smoke_cme_yahoo")
COT_DIR = Path("data/raw/cot")  # use real COT if present
OUT_DIR = Path("data/_smoke_cme_out")


def fail(msg: str):
    print(f"  [FAIL] {msg}")
    sys.exit(1)


def ok(msg: str):
    print(f"  [OK]   {msg}")


def section(title: str):
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def main():
    for d in (YAHOO_DIR, OUT_DIR):
        if d.exists():
            if not d.name.startswith("_smoke_"):
                fail("refusing to wipe non-smoke dir")
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    section("Step 1: pull GC=F continuous (for fallback path)")
    yf_fetcher = YahooDailyFetcher(output_dir=str(YAHOO_DIR))
    end = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    start = (pd.Timestamp.utcnow() - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
    s = yf_fetcher.fetch_symbol("GC=F", start=start, end=end)
    if s.error:
        fail(f"yahoo error: {s.error}")
    ok(f"GC=F: {s.rows_saved} rows")

    section("Step 2: build CME volume series with multi-expiry aggregation")
    builder = CMEVolumeBuilder(
        yahoo_dir=str(YAHOO_DIR),
        cot_dir=str(COT_DIR),  # use real COT data if present
        output_dir=str(OUT_DIR),
    )
    stats = builder.build()
    print(f"  stats: {stats}")
    if stats.rows_built == 0:
        fail("zero rows built")
    ok(f"built {stats.rows_built} daily rows; OI present: {stats.has_oi}")
    ok(f"  rows from multi-expiry aggregation: {stats.rows_multi_expiry}")
    ok(f"  rows from GC continuous fallback:   {stats.rows_gc_continuous}")
    ok(f"  expiries used: {stats.expiries_used}")

    section("Step 3: inspect tail (multi-expiry rows expected at end)")
    df = builder.load()
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print(df.tail(7).to_string(index=False))

    if (df["agg_volume"] < 0).any():
        fail("negative agg_volume")

    # Sanity: most-recent multi-expiry row should have a sensible aggregate volume.
    # COMEX gold typical day: 100k-300k contracts. We require >= 50k as a floor
    # to confirm aggregation worked (single front-month is often ~150k).
    multi_rows = df[df["source"] == "multi_expiry"]
    if multi_rows.empty:
        fail("no multi_expiry rows produced")
    last_multi = multi_rows.iloc[-1]
    print(f"\n  Last multi-expiry row: date={last_multi['date'].date()} "
          f"agg_volume={last_multi['agg_volume']:,} active_expiries={last_multi['active_expiries']}")
    if last_multi["agg_volume"] < 50_000:
        fail(f"last multi-expiry agg_volume too low: {last_multi['agg_volume']:,} (<50k)")
    ok(f"agg_volume sanity passes: latest day = {last_multi['agg_volume']:,} contracts")

    if last_multi["active_expiries"] < 2:
        fail(f"expected >= 2 active expiries on a recent day, got {last_multi['active_expiries']}")
    ok(f"active_expiries on latest day: {last_multi['active_expiries']}")

    if stats.has_oi:
        n_oi = int(df["cot_open_interest"].notna().sum())
        ok(f"OI populated for {n_oi} of {len(df)} rows (weekly forward-filled)")

    section("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
