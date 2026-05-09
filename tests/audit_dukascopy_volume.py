"""
Audit: Dukascopy 'volume' vs COMEX GC futures real volume.

Hypothesis (PLAN §13 issue #13, §29.1)
--------------------------------------
Dukascopy's ask_vol/bid_vol fields for OTC XAU/USD are broker-side liquidity
estimates, NOT real exchange volume. Any feature built on them (OFI, Volume
Delta, Kyle's Lambda) is built on a derived shadow.

This script tests the hypothesis empirically:
  1. Load Dukascopy XAU/USD ticks for a recent period.
  2. Aggregate to daily total volume (sum of ask_vol + bid_vol).
  3. Load COMEX GC=F real exchange volume (Yahoo) for the same period.
  4. Inner-join on date.
  5. Report Pearson + Spearman correlation, ratio, divergence.

Expected if hypothesis is correct: correlation < 0.6, with substantial
day-to-day divergence. Expected if hypothesis is wrong: correlation > 0.85
and ratio approximately constant.

Output: reports/dukascopy_volume_audit.md (markdown report)

Run:
  python -m tests.audit_dukascopy_volume
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dukascopy import DukascopyDownloader
from src.data.yahoo_gc import YahooDailyFetcher

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

REPORT_PATH = Path("reports/dukascopy_volume_audit.md")


def section(title: str):
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def main():
    section("Dukascopy 'volume' vs COMEX GC=F audit")
    section("Step 1: select date range")

    # Use a 60-day window ending a couple of days before today, to ensure
    # both Dukascopy and Yahoo have data. Walk back further if needed.
    end = pd.Timestamp.utcnow().normalize() - pd.Timedelta(days=2)
    start = end - pd.Timedelta(days=60)
    print(f"  range: {start.date()} -> {end.date()}")

    section("Step 2: load Dukascopy ticks (this may take ~30s)")
    duka = DukascopyDownloader(symbol="XAUUSD", output_dir="data/raw/ticks")
    ticks = duka.load_range(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))
    if ticks.empty:
        print("  [WARN] no Dukascopy ticks on disk for this range; trying older window...")
        end = pd.Timestamp("2024-12-31", tz="UTC")
        start = end - pd.Timedelta(days=60)
        print(f"  range adjusted: {start.date()} -> {end.date()}")
        ticks = duka.load_range(start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))
        if ticks.empty:
            print("  [FAIL] no Dukascopy ticks anywhere; cannot run audit")
            sys.exit(1)

    print(f"  loaded {len(ticks):,} ticks")

    # Aggregate to daily total Dukascopy 'volume'
    ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
    ticks["date"] = ticks["timestamp"].dt.normalize()
    ticks["duka_total_vol"] = ticks["ask_vol"].astype("float64") + ticks["bid_vol"].astype("float64")
    daily_duka = (
        ticks.groupby("date", as_index=False)
        .agg(duka_volume=("duka_total_vol", "sum"),
             duka_ticks=("duka_total_vol", "count"))
    )
    print(f"  aggregated to {len(daily_duka)} daily observations")
    print(f"  duka daily volume range: {daily_duka['duka_volume'].min():.1f} - {daily_duka['duka_volume'].max():.1f}")

    section("Step 3: load Yahoo GC=F daily")
    yf = YahooDailyFetcher()
    gc = yf.load_symbol("GC=F", start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))
    if gc.empty:
        print("  [INFO] no GC=F on disk; pulling now...")
        yf.fetch_symbol("GC=F", start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))
        gc = yf.load_symbol("GC=F", start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"))

    if gc.empty:
        print("  [FAIL] could not get GC=F data")
        sys.exit(1)

    gc_daily = gc[["date", "volume"]].rename(columns={"volume": "comex_volume"})
    print(f"  loaded {len(gc_daily)} GC=F daily rows")

    section("Step 4: inner-join on date")
    joined = daily_duka.merge(gc_daily, on="date", how="inner")
    print(f"  joined: {len(joined)} overlapping days")
    if len(joined) < 5:
        print("  [FAIL] too few overlapping days to compute meaningful stats")
        sys.exit(1)

    section("Step 5: compute correlation and divergence")
    pearson  = joined["duka_volume"].corr(joined["comex_volume"], method="pearson")
    spearman = joined["duka_volume"].corr(joined["comex_volume"], method="spearman")

    # Normalize each series to its own mean for comparable scale, then compute
    # day-by-day ratio of normalized values.
    duka_norm = joined["duka_volume"] / joined["duka_volume"].mean()
    comex_norm = joined["comex_volume"] / joined["comex_volume"].mean()
    ratio = duka_norm / comex_norm.replace(0, np.nan)
    ratio_mean = float(ratio.mean())
    ratio_std = float(ratio.std())
    abs_diff_pct = float(((duka_norm - comex_norm).abs() / comex_norm.replace(0, np.nan)).mean() * 100)

    print(f"  Pearson  correlation:  {pearson:+.4f}")
    print(f"  Spearman correlation:  {spearman:+.4f}")
    print(f"  normalized ratio mean: {ratio_mean:+.4f} (1.00 = perfect tracking)")
    print(f"  normalized ratio std:  {ratio_std:+.4f}")
    print(f"  mean abs % divergence: {abs_diff_pct:.1f}%")

    section("Step 6: verdict")
    if pearson < 0.6:
        verdict = (
            "**HYPOTHESIS CONFIRMED.** Pearson < 0.6 — Dukascopy 'volume' does NOT "
            "reliably track real exchange volume. Features built on it are unreliable."
        )
    elif pearson < 0.85:
        verdict = (
            "**HYPOTHESIS PARTIALLY CONFIRMED.** Pearson 0.6-0.85 — moderate co-movement. "
            "Dukascopy volume captures some flow signal but with substantial divergence."
        )
    else:
        verdict = (
            "**HYPOTHESIS NOT CONFIRMED FOR THIS WINDOW.** Pearson > 0.85 — Dukascopy "
            "volume tracks COMEX closely in this period. Re-test on different windows."
        )
    print(f"  {verdict}")

    section("Step 7: write report")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", encoding="utf-8") as f:
        f.write("# Dukascopy Volume Audit\n\n")
        f.write(f"_Generated: {datetime.utcnow().isoformat()}Z_\n\n")
        f.write(f"**Window:** {start.date()} -> {end.date()}\n\n")
        f.write(f"**Overlapping days:** {len(joined)}\n\n")
        f.write(f"**Dukascopy ticks loaded:** {len(ticks):,}\n\n")
        f.write("## Statistics\n\n")
        f.write("| Metric | Value |\n|---|---|\n")
        f.write(f"| Pearson correlation | {pearson:+.4f} |\n")
        f.write(f"| Spearman correlation | {spearman:+.4f} |\n")
        f.write(f"| Normalized ratio mean (1.00 = perfect tracking) | {ratio_mean:+.4f} |\n")
        f.write(f"| Normalized ratio std | {ratio_std:+.4f} |\n")
        f.write(f"| Mean abs % divergence | {abs_diff_pct:.1f}% |\n")
        f.write(f"| Duka daily vol range | {joined['duka_volume'].min():,.0f} - {joined['duka_volume'].max():,.0f} |\n")
        f.write(f"| COMEX daily vol range | {joined['comex_volume'].min():,.0f} - {joined['comex_volume'].max():,.0f} |\n")
        f.write("\n## Verdict\n\n")
        f.write(verdict + "\n\n")
        f.write("## Daily comparison (head and tail)\n\n")
        joined_display = joined.copy()
        joined_display["duka_norm"] = duka_norm
        joined_display["comex_norm"] = comex_norm
        joined_display["abs_div_pct"] = (joined_display["duka_norm"] - joined_display["comex_norm"]).abs() / joined_display["comex_norm"].replace(0, np.nan) * 100
        f.write("```\n")
        f.write(joined_display.head(10).to_string(index=False))
        f.write("\n...\n")
        f.write(joined_display.tail(10).to_string(index=False))
        f.write("\n```\n\n")
        f.write("## Methodology\n\n")
        f.write(
            "- Dukascopy daily volume = sum of (ask_vol + bid_vol) across all ticks of that UTC day\n"
            "- COMEX daily volume = Yahoo Finance GC=F daily volume column (front-month contract)\n"
            "- Both volumes normalized by their own mean before computing day-by-day ratio,\n"
            "  to compare *shape* rather than absolute level (since units differ)\n"
            "- Pearson measures linear co-movement; Spearman measures monotonic co-movement\n"
            "  (robust to outliers and non-linearity)\n\n"
        )
        f.write("## Caveats\n\n")
        f.write(
            "- Yahoo's GC=F volume is the front-month contract only, not aggregate across\n"
            "  all expiries. During roll periods, this can underrepresent total open interest.\n"
            "- Dukascopy 'volume' for OTC XAU/USD is per-tick liquidity estimate; it does not\n"
            "  represent actual transacted volume on any exchange.\n"
            "- A correlation < 0.85 is sufficient to demonstrate the hypothesis: Dukascopy\n"
            "  volume cannot be used as a substitute for real exchange volume in features\n"
            "  like OFI, Kyle's Lambda, or Volume Delta.\n"
        )

    print(f"  wrote {REPORT_PATH}")
    section("DONE")


if __name__ == "__main__":
    main()
