"""
Live smoke test for src.data.etf_flows.
Requires yahoo_gc data already pulled for GLD (and optionally IAU).

Run:
  python -m tests.smoke_etf_flows
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

from src.data.yahoo_gc import YahooDailyFetcher
from src.data.etf_flows import ETFFlowBuilder, ETF_SYMBOLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

YAHOO_DIR = Path("data/_smoke_etf_yahoo")
ETF_DIR = Path("data/_smoke_etf_out")
MANUAL_DIR = Path("data/_smoke_etf_manual")


def fail(msg: str):
    print(f"  [FAIL] {msg}")
    sys.exit(1)


def ok(msg: str):
    print(f"  [OK]   {msg}")


def section(title: str):
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def main():
    for d in (YAHOO_DIR, ETF_DIR, MANUAL_DIR):
        if d.exists():
            if not d.name.startswith("_smoke_"):
                fail("refusing to wipe non-smoke dir")
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    section("Step 1: pull GLD daily into smoke yahoo dir")
    yf_fetcher = YahooDailyFetcher(output_dir=str(YAHOO_DIR))
    end = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    start = (pd.Timestamp.utcnow() - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    stats = yf_fetcher.fetch_symbol("GLD", start=start, end=end)
    if stats.error:
        fail(f"yahoo GLD error: {stats.error}")
    ok(f"yahoo GLD: {stats.rows_saved} rows ({stats.first_date.date()} -> {stats.last_date.date()})")

    section("Step 2: build GLD with SSGA auto-fetch (primary source)")
    builder = ETFFlowBuilder(
        yahoo_dir=str(YAHOO_DIR),
        manual_dir=str(MANUAL_DIR),
        output_dir=str(ETF_DIR),
    )
    flow_stats = builder.build_symbol("GLD")
    print(f"  stats: {flow_stats}")
    if not flow_stats.has_shares_outstanding:
        fail("expected SSGA archive to provide shares-outstanding")
    if flow_stats.shares_out_source != "ssga_archive":
        fail(f"expected source=ssga_archive, got {flow_stats.shares_out_source}")
    ok(f"built {flow_stats.rows_built} rows from SSGA; SO source: {flow_stats.shares_out_source}")

    section("Step 3: load and inspect")
    df = builder.load("GLD")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print(df.tail(7).to_string(index=False))

    if df["close"].lt(0).any():
        fail("negative close")
    ok(f"close range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")

    if df["vol_z20"].dropna().abs().max() > 10:
        ok(f"vol_z20 max abs: {df['vol_z20'].dropna().abs().max():.2f} (some extreme volume present, OK)")
    else:
        ok(f"vol_z20 max abs: {df['vol_z20'].dropna().abs().max():.2f}")

    section("Step 4: verify AUM is populated (from SSGA, not derived)")
    df2 = builder.load("GLD")
    n_aum = int(df2["aum_usd"].notna().sum())
    if n_aum == 0:
        fail("aum_usd never populated despite SSGA fetch")
    ok(f"aum_usd populated for {n_aum} of {len(df2)} rows")
    print(f"  current AUM (last row): ${df2['aum_usd'].iloc[-1]:,.0f}")
    print(f"  current shares-out (last row): {df2['shares_outstanding'].iloc[-1]:,}")

    # Sanity: shares should be in 100M-1B range for GLD (currently ~362M)
    so_last = int(df2["shares_outstanding"].iloc[-1])
    if not (100_000_000 < so_last < 2_000_000_000):
        fail(f"shares-outstanding implausible: {so_last:,}")
    ok(f"shares-outstanding plausible: {so_last:,}")

    section("Step 5: test fallback to manual CSV (simulate IAU)")
    # IAU has no SSGA path; the manual CSV should be picked up.
    iau_csv = MANUAL_DIR / "IAU_shares_outstanding.csv"
    sample_dates = df["date"].iloc[::5]  # every 5th day from GLD as sample
    fake_so = pd.DataFrame({
        "date": sample_dates.dt.strftime("%Y-%m-%d"),
        "shares_outstanding": [50_000_000 + i * 100_000 for i in range(len(sample_dates))],
    })
    fake_so.to_csv(iau_csv, index=False)
    ok(f"wrote fake IAU manual CSV: {iau_csv}")

    # First need IAU yahoo data
    yf_fetcher.fetch_symbol("IAU", start=start, end=end)
    iau_stats = builder.build_symbol("IAU")
    if iau_stats.shares_out_source != "manual_csv":
        fail(f"expected source=manual_csv for IAU, got {iau_stats.shares_out_source}")
    ok(f"IAU: built {iau_stats.rows_built} rows, source={iau_stats.shares_out_source}")

    section("ALL CHECKS PASSED")
    for d in (YAHOO_DIR, ETF_DIR, MANUAL_DIR):
        print(f"  cleanup: rm -rf {d}")


if __name__ == "__main__":
    main()
