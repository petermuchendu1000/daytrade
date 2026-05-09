"""
Master data pipeline orchestrator.

Runs all data ingestion and feature engineering phases in sequence.
This is the entry point for building the full dataset needed for model training.

Usage:
    python -m src.pipeline --phase data    # Download all raw data
    python -m src.pipeline --phase features  # Build feature matrix
    python -m src.pipeline --phase train     # Train ML models
    python -m src.pipeline --all             # Full pipeline
"""

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.logging import RichHandler

from src.data.dukascopy import DukascopyDownloader
from src.data.fred_data import FredDataFetcher
from src.data.cot_data import COTDataFetcher
from src.data.oanda_history import OANDAHistoryFetcher
from src.data.yahoo_gc import YahooDailyFetcher
from src.features.microstructure import build_microstructure_features
from src.features.macro_regime import MacroRegimeScorer

console = Console()


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    # Suppress noisy third-party loggers
    for noisy in ["urllib3", "requests", "oandapyV20", "lightgbm"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Phase 1: Raw Data Download
# ---------------------------------------------------------------------------

def phase_data(
    start: str = "2010-01-01",
    end: str = None,
    skip_ticks: bool = False,
    skip_macro: bool = False,
    skip_cot: bool = False,
    skip_oanda: bool = False,
    skip_yahoo: bool = False,
    oanda_granularities: tuple[str, ...] = ("M5", "H1"),
    oanda_instrument: str = "XAU_USD",
    max_workers: int = 3,
):
    end = end or datetime.today().strftime("%Y-%m-%d")
    console.rule("[bold blue]Phase 1: Data Download")

    if not skip_ticks:
        console.print(f"[cyan]Downloading Dukascopy XAU/USD tick data ({max_workers} workers)...[/cyan]")
        downloader = DukascopyDownloader(
            symbol="XAUUSD",
            output_dir="data/raw/ticks",
            max_workers=max_workers,
        )
        total_ticks = downloader.download_range(start=start, end=end)
        coverage = downloader.get_data_coverage()

        if not coverage.empty:
            table = Table(title="Tick Data Coverage")
            for col in coverage.columns:
                table.add_column(col)
            for _, row in coverage.tail(12).iterrows():
                table.add_row(*[str(v) for v in row])
            console.print(table)

        console.print(f"[green]Tick download complete: {total_ticks:,} new ticks[/green]")

    if not skip_macro:
        console.print("[cyan]Fetching FRED macro data...[/cyan]")
        try:
            fred = FredDataFetcher(output_dir="data/raw/macro")
            macro_df = fred.fetch_all(start=start, end=end)
            console.print(f"[green]FRED data: {len(macro_df)} daily observations, {macro_df.shape[1]} series[/green]")
        except ValueError as e:
            console.print(f"[yellow]FRED skipped: {e}[/yellow]")
            console.print("[yellow]Set FRED_API_KEY in config/.env to enable macro features[/yellow]")

    if not skip_cot:
        console.print("[cyan]Fetching CFTC COT data...[/cyan]")
        try:
            cot = COTDataFetcher(output_dir="data/raw/cot")
            start_year = int(start[:4])
            cot_df = cot.fetch_all_years(start_year=start_year)
            cot_idx = cot.compute_cot_index()
            console.print(f"[green]COT data: {len(cot_df)} weekly reports[/green]")

            # Show most recent COT reading
            if not cot_idx.empty:
                latest = cot_idx.iloc[-1]
                console.print(
                    f"[cyan]Latest COT ({latest.get('date', 'N/A')}):[/cyan] "
                    f"Commercial Index: {latest.get('comm_cot_index', 'N/A'):.1f} | "
                    f"MM Index: {latest.get('mm_cot_index', 'N/A'):.1f} | "
                    f"Bullish: {bool(latest.get('cot_bullish_signal', 0))}"
                )
        except Exception as e:
            console.print(f"[yellow]COT skipped: {e}[/yellow]")

    if not skip_oanda:
        console.print(f"[cyan]Fetching OANDA history ({oanda_instrument}, {','.join(oanda_granularities)})...[/cyan]")
        try:
            oanda = OANDAHistoryFetcher(output_dir="data/raw/oanda")
            for gran in oanda_granularities:
                stats = oanda.fetch_range(
                    instrument=oanda_instrument,
                    granularity=gran,
                    start=start,
                    end=end,
                )
                console.print(
                    f"[green]OANDA {oanda_instrument} {gran}: "
                    f"{stats.candles_saved:,} candles saved, "
                    f"{stats.candles_skipped:,} already on disk, "
                    f"{stats.elapsed_seconds:.1f}s[/green]"
                )
        except RuntimeError as e:
            # Missing API key or env config
            console.print(f"[yellow]OANDA skipped: {e}[/yellow]")
        except Exception as e:
            console.print(f"[yellow]OANDA failed: {e}[/yellow]")

    if not skip_yahoo:
        console.print("[cyan]Fetching Yahoo daily cross-asset data...[/cyan]")
        try:
            yahoo = YahooDailyFetcher(output_dir="data/raw/yahoo")
            results = yahoo.fetch_all(start=start, end=end)
            ok = sum(1 for r in results if r.error is None)
            failed = [r for r in results if r.error is not None]
            console.print(f"[green]Yahoo: {ok}/{len(results)} symbols fetched[/green]")
            for r in failed:
                console.print(f"[yellow]  {r.symbol}: {r.error}[/yellow]")
        except Exception as e:
            console.print(f"[yellow]Yahoo failed: {e}[/yellow]")


# ---------------------------------------------------------------------------
# Phase 2: Feature Engineering
# ---------------------------------------------------------------------------

def phase_features(
    start: str = "2010-01-01",
    end: str = None,
    chunk_days: int = 30,
    output_path: str = "data/features/microstructure_features.parquet",
    use_parallel: bool = False,
):
    end = end or datetime.today().strftime("%Y-%m-%d")
    console.rule("[bold blue]Phase 2: Feature Engineering")
    if use_parallel:
        console.print("[cyan]Parallel processing enabled[/cyan]")

    downloader = DukascopyDownloader(symbol="XAUUSD", output_dir="data/raw/ticks")

    # Check macro data availability
    macro_available = Path("data/raw/macro/fred_macro.parquet").exists()
    if not macro_available:
        console.print("[yellow]Macro data not found — microstructure features only[/yellow]")

    regime_scorer = MacroRegimeScorer() if macro_available else None
    
    # Pre-cache regime scores for all dates
    regime_cache = {}
    if regime_scorer is not None:
        console.print("[cyan]Pre-computing macro regime scores...[/cyan]")
        date_range_full = pd.date_range(start=start, end=end, freq="D")
        for d in date_range_full:
            try:
                regime_cache[d.date()] = regime_scorer.score(str(d.date()))
            except Exception:
                pass

    # Load checkpoint to resume from previously completed months
    checkpoint_path = Path("data/checkpoints/features_progress.json")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    completed_months = set()
    resume_from = pd.Timestamp(start)
    
    if checkpoint_path.exists():
        try:
            import json
            with open(checkpoint_path, "r") as f:
                checkpoint = json.load(f)
                completed_months = set(checkpoint.get("completed_months", []))
                if completed_months:
                    # Find the latest completed month and resume from the next one
                    latest_completed = sorted(completed_months)[-1]
                    resume_from = pd.Timestamp(latest_completed + "-01") + pd.DateOffset(months=1)
                    console.print(f"[cyan]Resume checkpoint: Found {len(completed_months)} completed months[/cyan]")
                    if resume_from > pd.Timestamp(end):
                        console.print(f"[green]Features already up to date through {latest_completed}[/green]")
                        return
                    console.print(f"[cyan]Resuming from {resume_from.strftime('%Y-%m-%d')}[/cyan]")
        except Exception as e:
            console.print(f"[yellow]Checkpoint load failed: {e} — starting fresh[/yellow]")

    # Process in monthly chunks to manage memory
    date_range = pd.date_range(start=resume_from, end=end, freq="ME")
    if len(date_range) == 0:
        date_range = [pd.Timestamp(end)]

    all_features = []
    prev = resume_from

    for chunk_end in date_range:
        chunk_start_str = prev.strftime("%Y-%m-%d")
        chunk_end_str = chunk_end.strftime("%Y-%m-%d")
        month_key = prev.strftime("%Y-%m")
        
        # Skip if already completed
        if month_key in completed_months:
            console.print(f"  [dim]Skipping {chunk_start_str} to {chunk_end_str} (already completed)[/dim]")
            prev = chunk_end
            continue
        
        console.print(f"  Processing {chunk_start_str} to {chunk_end_str}...")

        ticks = downloader.load_range(start=chunk_start_str, end=chunk_end_str)
        if ticks.empty:
            console.print(f"  [yellow]No tick data for this period — skipping[/yellow]")
            prev = chunk_end
            continue

        console.print(f"  Loaded {len(ticks):,} ticks")

        features = build_microstructure_features(ticks)
        if features.empty:
            prev = chunk_end
            continue

        # Add macro regime score (daily resolution, broadcast to tick level)
        if regime_scorer is not None:
            try:
                features["timestamp"] = pd.to_datetime(features["timestamp"], utc=True)
                features["date"] = pd.to_datetime(features["timestamp"].dt.date)
                unique_dates = features["date"].unique()

                regime_scores = {}
                for d in unique_dates:
                    score_dict = regime_cache.get(d.date(), {})
                    if score_dict:
                        regime_scores[d] = score_dict

                if regime_scores:
                    regime_df = pd.DataFrame(regime_scores).T
                    regime_df.index = pd.to_datetime(regime_df.index)
                    features = features.merge(
                        regime_df[["regime_score", "real_yield_score", "usd_score", "cot_score"]].rename_axis("date").reset_index(),
                        on="date",
                        how="left",
                    )
            except Exception as e:
                console.print(f"  [yellow]Macro features skipped: {e}[/yellow]")

        # Drop helper columns before saving
        drop_cols = ["date"]
        features = features.drop(columns=[c for c in drop_cols if c in features.columns])
        all_features.append(features)
        
        # Mark this month as completed
        completed_months.add(month_key)
        try:
            import json
            checkpoint_data = {"completed_months": sorted(list(completed_months))}
            with open(checkpoint_path, "w") as f:
                json.dump(checkpoint_data, f, indent=2)
        except Exception as e:
            console.print(f"[yellow]Failed to save checkpoint: {e}[/yellow]")
        
        prev = chunk_end

        # Free memory
        del ticks, features

    if not all_features:
        console.print("[red]No features generated[/red]")
        return

    console.print("[cyan]Combining and saving feature matrix...[/cyan]")
    combined = pd.concat(all_features, ignore_index=True)
    combined = combined.sort_values("timestamp").reset_index(drop=True)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output_path, compression="snappy", index=False)

    console.print(
        f"[green]Features saved: {len(combined):,} rows × {combined.shape[1]} columns → {output_path}[/green]"
    )

    # Summary stats
    table = Table(title="Feature Matrix Summary")
    table.add_column("Feature")
    table.add_column("Non-null %")
    table.add_column("Mean")
    table.add_column("Std")

    for col in sorted(combined.select_dtypes("number").columns)[:20]:
        non_null = combined[col].notna().mean() * 100
        mean = combined[col].mean()
        std = combined[col].std()
        table.add_row(col, f"{non_null:.1f}%", f"{mean:.4f}", f"{std:.4f}")

    console.print(table)


# ---------------------------------------------------------------------------
# Phase 3: Model Training
# ---------------------------------------------------------------------------

def phase_train(
    features_dir: str = "data/features/monthly",
    labels_path: Optional[str] = None,
    train_end: str = "2026-04-30",
    validate_end: str = "2026-05-08",
):
    console.rule("[bold blue]Phase 3: Model Training")
    from typing import Optional

    features_dir_path = Path(features_dir)
    if not features_dir_path.exists():
        console.print(f"[red]Features directory not found at {features_dir}. Run phase_features first.[/red]")
        return

    # Load monthly feature files
    monthly_files = sorted(features_dir_path.glob("features_*.parquet"))
    if not monthly_files:
        console.print(f"[red]No monthly feature files found in {features_dir}[/red]")
        return

    console.print(f"[cyan]Found {len(monthly_files)} monthly feature files[/cyan]")
    
    # Determine date range from monthly files
    first_month = monthly_files[0].stem.split("_")[1]  # features_2024-01 -> 2024-01
    last_month = monthly_files[-1].stem.split("_")[1]
    features_min_date = f"{first_month}-01"
    console.print(f"[cyan]Available features: {first_month} to {last_month}[/cyan]")

    # Build OHLCV bars for labeling
    console.print("[cyan]Resampling ticks to 5-minute bars for ATR calculation...[/cyan]")
    downloader = DukascopyDownloader(symbol="XAUUSD", output_dir="data/raw/ticks")
    ticks_sample = downloader.load_range(start=features_min_date, end=train_end)

    if ticks_sample.empty:
        console.print("[red]No tick data available for labeling[/red]")
        return

    from src.models.labeling import label_triple_barrier
    from src.models.trainer import GoldMLTrainer

    console.print("[cyan]Generating triple barrier labels...[/cyan]")

    # Sample entry points: every 100th tick (for efficiency in initial training)
    # In production, use signal-filtered entry points
    entry_mask = pd.Series(False, index=ticks_sample.index)
    entry_mask.iloc[::100] = True

    labels_df = label_triple_barrier(
        ticks=ticks_sample,
        entry_mask=entry_mask,
        tp_atr_multiple=1.5,
        sl_atr_multiple=1.0,
        max_holding_seconds=3600,
    )

    if labels_df.empty:
        console.print("[red]No labels generated[/red]")
        return

    console.print(f"[green]Labels: {len(labels_df):,} | Win: {(labels_df['label']==1).mean()*100:.1f}%[/green]")

    # Ensure labels_df has UTC timezone
    if labels_df["timestamp"].dt.tz is None:
        labels_df["timestamp"] = pd.to_datetime(labels_df["timestamp"], utc=True)
    
    # Load monthly features and merge with labels (streaming to avoid memory overflow)
    console.print("[cyan]Loading features and merging with labels...[/cyan]")
    all_labeled_features = []
    total_labeled = 0
    
    for i, monthly_file in enumerate(monthly_files, 1):
        features_batch = pd.read_parquet(monthly_file)
        features_batch["timestamp"] = pd.to_datetime(features_batch["timestamp"], utc=True)
        
        # Merge with labels on timestamp
        batch_with_labels = features_batch.merge(
            labels_df[["timestamp", "label"]],
            on="timestamp",
            how="left"
        )
        
        # IMPORTANT: Only keep labeled rows to avoid memory overflow
        labeled_rows = batch_with_labels[batch_with_labels["label"].notna()].copy()
        
        if len(labeled_rows) > 0:
            all_labeled_features.append(labeled_rows)
            total_labeled += len(labeled_rows)
        
        console.print(f"[{i}/{len(monthly_files)}] {monthly_file.name}: {len(labeled_rows):,} labeled rows")
        
        # Clear memory
        del features_batch, batch_with_labels, labeled_rows

    # Concatenate only labeled features (much smaller than full dataset)
    console.print("[cyan]Combining labeled feature samples...[/cyan]")
    labeled_features = pd.concat(all_labeled_features, ignore_index=True)
    console.print(f"[green]Combined: {len(labeled_features):,} labeled rows[/green]")
    
    if len(labeled_features) == 0:
        console.print("[red]No labeled samples found[/red]")
        return

    console.print("[cyan]Training final model...[/cyan]")
    trainer = GoldMLTrainer(model_dir="models", min_confidence=0.62)

    try:
        # Train on labeled data up to train_end
        train_data = labeled_features[
            labeled_features["timestamp"] <= pd.Timestamp(train_end, tz="UTC")
        ].copy()
        
        if len(train_data) == 0:
            console.print(f"[red]No training data found before {train_end}[/red]")
            return
        
        # Extract features and labels
        # trainer.prepare_features() will merge them, so pass separately
        features_for_training = train_data[[c for c in train_data.columns if c not in ["label"]]].copy()
        labels_for_training = train_data[["timestamp", "label"]].copy()
        
        # Train model
        metrics = trainer.train_final(features_df=features_for_training, labels_df=labels_for_training, save=True)
        console.print(f"[green]Model trained: {metrics}[/green]")
        
        # Feature importance
        top_features = trainer.get_top_features(15)
        table = Table(title="Top 15 Features by SHAP Importance")
        table.add_column("Feature")
        table.add_column("SHAP Importance")
        for _, row in top_features.iterrows():
            table.add_row(row["feature"], f"{row['shap_importance']:.5f}")
        console.print(table)

    except Exception as e:
        console.print(f"[red]Training failed: {e}[/red]")
        import traceback
        traceback.print_exc()


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Gold Trading System Pipeline")
    parser.add_argument("--phase", choices=["data", "features", "train", "live"], help="Pipeline phase to run")
    parser.add_argument("--all", action="store_true", help="Run all phases sequentially")
    parser.add_argument("--start", default="2010-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--workers", type=int, default=3, help="Number of parallel download workers (default: 3)")
    parser.add_argument("--parallel", action="store_true", help="Enable parallel chunk processing for features")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    parser.add_argument("--skip-ticks", action="store_true", help="Skip Dukascopy tick download")
    parser.add_argument("--skip-macro", action="store_true", help="Skip FRED macro fetch")
    parser.add_argument("--skip-cot", action="store_true", help="Skip CFTC COT fetch")
    parser.add_argument("--skip-oanda", action="store_true", help="Skip OANDA history fetch")
    parser.add_argument("--skip-yahoo", action="store_true", help="Skip Yahoo daily fetch")
    parser.add_argument("--oanda-granularity", action="append", default=None,
                        help="OANDA granularity (repeatable). Default: M5 H1")
    parser.add_argument("--oanda-instrument", default="XAU_USD", help="OANDA instrument (default: XAU_USD)")
    args = parser.parse_args()

    setup_logging(args.log_level)

    console.rule("[bold green]Gold Trading System — XAU/USD ML Strategy")
    console.print(f"Start: {args.start} | End: {args.end or 'today'}")

    if args.all or args.phase == "data":
        oanda_grans = tuple(args.oanda_granularity) if args.oanda_granularity else ("M5", "H1")
        phase_data(
            start=args.start,
            end=args.end,
            skip_ticks=args.skip_ticks,
            skip_macro=args.skip_macro,
            skip_cot=args.skip_cot,
            skip_oanda=args.skip_oanda,
            skip_yahoo=args.skip_yahoo,
            oanda_granularities=oanda_grans,
            oanda_instrument=args.oanda_instrument,
            max_workers=args.workers,
        )

    if args.all or args.phase == "features":
        phase_features(start=args.start, end=args.end, use_parallel=args.parallel)

    if args.all or args.phase == "train":
        phase_train()

    console.rule("[bold green]Pipeline Complete")


if __name__ == "__main__":
    main()
