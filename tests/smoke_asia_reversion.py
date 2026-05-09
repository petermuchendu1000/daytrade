"""Real-data smoke for Strategy A — Asia reversion at London open.

Pulls ~60 days of XAU_USD M5 from OANDA, generates signals, labels via
triple-barrier, reports hit rate / R-multiple distribution.
"""
from __future__ import annotations
import logging, shutil, sys
from pathlib import Path
import pandas as pd

from src.data.oanda_history import OANDAHistoryFetcher
from src.strategies.asia_reversion import AsiaReversionParams, generate_signals
from src.strategies.primary_signals import label_trade

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")

SMOKE_DIR = Path("data/_smoke_asia_rev")


def main():
    if SMOKE_DIR.exists():
        if SMOKE_DIR.name != "_smoke_asia_rev":
            print("[FAIL] refusing to wipe non-smoke dir"); sys.exit(1)
        shutil.rmtree(SMOKE_DIR)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    fetcher = OANDAHistoryFetcher(output_dir=str(SMOKE_DIR))
    end = pd.Timestamp.utcnow().floor("D") - pd.Timedelta(days=2)
    start = end - pd.Timedelta(days=70)
    print(f"Fetching {start.date()} -> {end.date()} M5...")
    stats = fetcher.fetch_range("XAU_USD", "M5", start=start, end=end)
    print(f"  fetched: {stats.candles_saved} candles in {stats.elapsed_seconds:.1f}s")

    bars = fetcher.load_range("XAU_USD", "M5", start=start, end=end)
    if bars.empty:
        print("[FAIL] no bars loaded"); sys.exit(1)
    print(f"  loaded: {len(bars):,} bars")

    print("\nGenerating Asia-reversion signals...")
    trades = generate_signals(bars)
    print(f"  trades: {len(trades)}")

    if not trades:
        print("[INFO] no trades fired in this window — relaxed thresholds may be needed")
        shutil.rmtree(SMOKE_DIR)
        return

    print("\nLabeling trades via triple-barrier on bar OHLC...")
    outcomes = []
    for t in trades:
        oc = label_trade(t, bars)
        outcomes.append(oc)

    df_out = pd.DataFrame([{
        "entry": o.entry_time, "exit": o.exit_time, "side": o.side,
        "entry_price": o.entry_price, "exit_price": o.exit_price,
        "tp": o.tp_price, "sl": o.sl_price,
        "label": o.label, "r_multiple": o.r_multiple,
    } for o in outcomes])

    n_total = len(df_out)
    n_tp = (df_out["label"] == 1).sum()
    n_sl = (df_out["label"] == -1).sum()
    n_ts = (df_out["label"] == 0).sum()

    print(f"\nOutcome breakdown:")
    print(f"  TP first (label=+1): {n_tp:>3}  ({n_tp/n_total*100:.1f}%)")
    print(f"  SL first (label=-1): {n_sl:>3}  ({n_sl/n_total*100:.1f}%)")
    print(f"  Time stop (label=0): {n_ts:>3}  ({n_ts/n_total*100:.1f}%)")
    print(f"\nR-multiple stats:")
    print(f"  mean:   {df_out['r_multiple'].mean():+.3f}")
    print(f"  median: {df_out['r_multiple'].median():+.3f}")
    print(f"  std:    {df_out['r_multiple'].std():.3f}")
    print(f"  min:    {df_out['r_multiple'].min():+.3f}")
    print(f"  max:    {df_out['r_multiple'].max():+.3f}")

    # Crude expectancy: this is RAW (no costs). Just a sanity signal.
    print(f"\nRaw expectancy per trade (R-multiples, no costs): {df_out['r_multiple'].mean():+.3f}")
    print(f"Raw win rate (TP / (TP + SL)): "
          f"{n_tp/(n_tp+n_sl)*100:.1f}%" if (n_tp+n_sl) > 0 else "  no resolved trades")

    print("\nSample trades (first 5):")
    print(df_out.head(5).to_string(index=False))

    shutil.rmtree(SMOKE_DIR)
    print("\nDONE")


if __name__ == "__main__":
    main()
