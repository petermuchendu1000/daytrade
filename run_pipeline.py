"""
Autonomous full pipeline runner with checkpointing and resume support.
If interrupted at any point, re-run this script — it picks up exactly where it left off.

Checkpoints saved in: data/checkpoints/
Log file: logs/pipeline.log
"""

import json
import logging
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.logging import RichHandler

sys.path.insert(0, str(Path(__file__).parent))

# ── Logging ────────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
Path("data/checkpoints").mkdir(parents=True, exist_ok=True)

log_file = Path("logs/pipeline.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        RichHandler(console=Console(), rich_tracebacks=True, show_path=False),
    ],
)
for noisy in ["urllib3", "requests", "oandapyV20", "lightgbm", "xgboost"]:
    logging.getLogger(noisy).setLevel(logging.WARNING)

logger = logging.getLogger("pipeline")

CHECKPOINT_FILE = Path("data/checkpoints/pipeline_state.json")
FEATURES_CHECKPOINT = Path("data/checkpoints/features_progress.json")

START_DATE = "2010-01-01"
END_DATE   = datetime.today().strftime("%Y-%m-%d")


# ── Checkpoint helpers ──────────────────────────────────────────────────────

def load_checkpoint() -> dict:
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {
        "phase_data_done":     False,
        "phase_features_done": False,
        "phase_train_done":    False,
        "last_updated":        None,
    }


def save_checkpoint(state: dict):
    state["last_updated"] = datetime.now(timezone.utc).isoformat()
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(state, f, indent=2)


def load_features_progress() -> set:
    if FEATURES_CHECKPOINT.exists():
        with open(FEATURES_CHECKPOINT) as f:
            data = json.load(f)
            return set(data.get("completed_months", []))
    return set()


def save_features_progress(completed: set):
    with open(FEATURES_CHECKPOINT, "w") as f:
        json.dump({"completed_months": sorted(completed)}, f, indent=2)


# ── Phase 1: Tick Data Download ─────────────────────────────────────────────

def run_phase_data(state: dict):
    if state["phase_data_done"]:
        logger.info("Phase 1 (data download) already complete — skipping")
        return

    logger.info("=" * 60)
    logger.info("PHASE 1: Downloading XAU/USD tick data 2010 → present")
    logger.info("Resume-safe: existing hourly files are skipped automatically")
    logger.info("=" * 60)

    from src.data.dukascopy import DukascopyDownloader

    downloader = DukascopyDownloader(
        symbol="XAUUSD",
        output_dir="data/raw/ticks",
        max_workers=6,
        retry_attempts=5,
    )

    # Download in annual chunks so progress is visible and any year can be re-run
    years = range(int(START_DATE[:4]), int(END_DATE[:4]) + 1)
    total_new_ticks = 0

    for year in years:
        year_start = f"{year}-01-01"
        year_end   = f"{year}-12-31" if year < int(END_DATE[:4]) else END_DATE

        logger.info(f"Downloading year {year} ({year_start} to {year_end})...")
        t0 = time.time()
        try:
            ticks = downloader.download_range(
                start=year_start,
                end=year_end,
                show_progress=True,
            )
            elapsed = time.time() - t0
            logger.info(f"Year {year}: {ticks:,} new ticks in {elapsed:.0f}s")
            total_new_ticks += ticks
        except Exception as e:
            logger.error(f"Year {year} failed: {e} — will retry on next run")
            # Don't mark phase as done — allows resume
            return

    # Verify coverage
    coverage = downloader.get_data_coverage()
    logger.info(f"Total new ticks downloaded: {total_new_ticks:,}")
    logger.info(f"Coverage summary:\n{coverage.to_string()}")

    state["phase_data_done"] = True
    save_checkpoint(state)
    logger.info("Phase 1 COMPLETE")


# ── Phase 2: Feature Engineering ────────────────────────────────────────────

def run_phase_features(state: dict):
    if state["phase_features_done"]:
        logger.info("Phase 2 (features) already complete — skipping")
        return

    logger.info("=" * 60)
    logger.info("PHASE 2: Building microstructure + macro feature matrix")
    logger.info("Checkpoint saved per month — safe to interrupt and resume")
    logger.info("=" * 60)

    from src.data.dukascopy import DukascopyDownloader
    from src.features.microstructure import build_microstructure_features
    from src.features.macro_regime import MacroRegimeScorer

    downloader = DukascopyDownloader(symbol="XAUUSD", output_dir="data/raw/ticks")
    macro_available = Path("data/raw/macro/fred_macro.parquet").exists()
    cot_available   = Path("data/raw/cot/cot_gold_combined.parquet").exists()

    scorer = MacroRegimeScorer() if (macro_available and cot_available) else None
    if scorer:
        logger.info("Macro regime scorer active (FRED + COT)")
    else:
        logger.warning("Macro data missing — microstructure features only")

    # Build list of all months to process
    all_months = pd.period_range(start=START_DATE, end=END_DATE, freq="M")
    completed_months = load_features_progress()
    pending = [m for m in all_months if str(m) not in completed_months]

    logger.info(f"Months total: {len(all_months)} | Already done: {len(completed_months)} | Pending: {len(pending)}")

    output_dir = Path("data/features/monthly")
    output_dir.mkdir(parents=True, exist_ok=True)

    for month in pending:
        month_str    = str(month)
        month_start  = month.start_time.strftime("%Y-%m-%d")
        month_end    = month.end_time.strftime("%Y-%m-%d")
        output_path  = output_dir / f"features_{month_str}.parquet"

        logger.info(f"Processing {month_str}...")

        try:
            ticks = downloader.load_range(month_start, month_end)
            if ticks.empty:
                logger.warning(f"  No tick data for {month_str} — skipping")
                completed_months.add(month_str)
                save_features_progress(completed_months)
                continue

            logger.info(f"  Loaded {len(ticks):,} ticks")
            features = build_microstructure_features(ticks)

            if features.empty:
                logger.warning(f"  Feature builder returned empty for {month_str}")
                completed_months.add(month_str)
                save_features_progress(completed_months)
                continue

            # Add macro regime scores (daily → broadcast to tick level)
            if scorer is not None:
                features["timestamp"] = pd.to_datetime(features["timestamp"], utc=True)
                features["_date"] = features["timestamp"].dt.date
                unique_dates = features["_date"].unique()

                regime_map = {}
                for d in unique_dates:
                    try:
                        s = scorer.score(str(d))
                        regime_map[d] = {
                            "regime_score":     s["regime_score"],
                            "real_yield_score": s["real_yield_score"],
                            "usd_score":        s["usd_score"],
                            "cot_score":        s["cot_score"],
                            "risk_score":       s["risk_score"],
                        }
                    except Exception:
                        pass

                if regime_map:
                    regime_df = pd.DataFrame.from_dict(regime_map, orient="index")
                    regime_df.index.name = "_date"
                    regime_df = regime_df.reset_index()
                    features = features.merge(regime_df, on="_date", how="left")

            features = features.drop(columns=["_date"], errors="ignore")
            features.to_parquet(output_path, compression="snappy", index=False)

            completed_months.add(month_str)
            save_features_progress(completed_months)
            logger.info(f"  Saved {len(features):,} rows x {features.shape[1]} cols -> {output_path.name}")

        except Exception as e:
            logger.error(f"  Month {month_str} failed: {e}\n{traceback.format_exc()}")
            # Don't add to completed — will retry on next run
            continue

        del ticks, features  # Free memory after each month

    # Combine all monthly files into one master feature parquet
    logger.info("Combining monthly feature files into master dataset...")
    monthly_files = sorted(output_dir.glob("features_*.parquet"))

    if not monthly_files:
        logger.error("No monthly feature files found")
        return

    master_path = Path("data/features/features_master.parquet")
    chunk_size  = 24  # combine 2 years at a time to manage memory

    first_chunk = True
    for i in range(0, len(monthly_files), chunk_size):
        chunk = monthly_files[i:i + chunk_size]
        frames = []
        for f in chunk:
            try:
                frames.append(pd.read_parquet(f))
            except Exception as e:
                logger.warning(f"Could not read {f.name}: {e}")

        if not frames:
            continue

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values("timestamp").reset_index(drop=True)

        if first_chunk:
            combined.to_parquet(master_path, compression="snappy", index=False)
            first_chunk = False
        else:
            existing = pd.read_parquet(master_path)
            pd.concat([existing, combined], ignore_index=True).to_parquet(
                master_path, compression="snappy", index=False
            )
        del combined, frames

    total_rows = pd.read_parquet(master_path, columns=["timestamp"]).shape[0]
    logger.info(f"Master feature file: {total_rows:,} rows -> {master_path}")

    state["phase_features_done"] = True
    save_checkpoint(state)
    logger.info("Phase 2 COMPLETE")


# ── Phase 3: Model Training ──────────────────────────────────────────────────

def run_phase_train(state: dict):
    if state["phase_train_done"]:
        logger.info("Phase 3 (training) already complete — skipping")
        return

    logger.info("=" * 60)
    logger.info("PHASE 3: ML model training with walk-forward validation")
    logger.info("=" * 60)

    master_path = Path("data/features/features_master.parquet")
    if not master_path.exists():
        logger.error(f"Master features not found at {master_path}. Run phase 2 first.")
        return

    from src.data.dukascopy import DukascopyDownloader
    from src.models.labeling import label_triple_barrier
    from src.models.trainer import GoldMLTrainer

    logger.info("Loading feature matrix...")
    features_df = pd.read_parquet(master_path)
    features_df["timestamp"] = pd.to_datetime(features_df["timestamp"], utc=True)
    logger.info(f"Features: {len(features_df):,} rows x {features_df.shape[1]} columns")

    # Build labels from tick data
    logger.info("Generating triple-barrier labels (train period: 2010-2021)...")
    downloader = DukascopyDownloader(symbol="XAUUSD", output_dir="data/raw/ticks")

    # Label in annual chunks to manage memory
    all_labels = []
    for year in range(2010, 2022):
        logger.info(f"  Labeling {year}...")
        try:
            ticks = downloader.load_range(f"{year}-01-01", f"{year}-12-31")
            if ticks.empty:
                continue

            # Entry signal: every 50th tick during COMEX window (13:00-18:30 UTC)
            ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)
            comex_mask = (ticks["timestamp"].dt.hour >= 13) & (ticks["timestamp"].dt.hour < 18)
            entry_mask = pd.Series(False, index=ticks.index)
            comex_idx  = ticks.index[comex_mask]
            entry_mask.loc[comex_idx[::50]] = True  # Every 50th COMEX tick

            labels = label_triple_barrier(
                ticks=ticks,
                entry_mask=entry_mask,
                tp_atr_multiple=1.5,
                sl_atr_multiple=1.0,
                max_holding_seconds=3600,
                bar_freq="5min",
            )
            if not labels.empty:
                all_labels.append(labels)
                win_rate = (labels["label"] == 1).mean() * 100
                logger.info(f"  {year}: {len(labels):,} labels | Win rate: {win_rate:.1f}%")
        except Exception as e:
            logger.error(f"  Labeling {year} failed: {e}")
        del ticks

    if not all_labels:
        logger.error("No labels generated — check tick data availability")
        return

    labels_df = pd.concat(all_labels, ignore_index=True)
    labels_df["timestamp"] = pd.to_datetime(labels_df["timestamp"], utc=True)
    logger.info(f"Total labels: {len(labels_df):,} | Overall win rate: {(labels_df['label']==1).mean()*100:.1f}%")

    # Save labels for reference
    labels_df.to_parquet("data/features/labels.parquet", compression="snappy", index=False)

    # Walk-forward validation
    logger.info("Running walk-forward validation...")
    trainer = GoldMLTrainer(model_dir="models", min_confidence=0.62)
    Path("models").mkdir(exist_ok=True)

    wf_results = trainer.walk_forward_validate(
        features_df=features_df,
        labels_df=labels_df,
        train_months=24,
        test_months=6,
        embargo_days=5,
    )

    if not wf_results.empty:
        wf_results.to_csv("logs/walkforward_results.csv", index=False)
        logger.info(f"Walk-forward summary:")
        logger.info(f"  Mean accuracy: {wf_results['accuracy'].mean():.4f}")
        logger.info(f"  Mean AUC:      {wf_results['auc'].mean():.4f}")
        logger.info(f"  Mean coverage: {wf_results['coverage'].mean():.2%}")

    # Train final model on full train period
    logger.info("Training final production model on 2010-2021 data...")
    train_labels = labels_df[labels_df["timestamp"] <= pd.Timestamp("2021-12-31", tz="UTC")]

    metrics = trainer.train_final(
        features_df=features_df,
        labels_df=train_labels,
        save=True,
    )
    logger.info(f"Final model metrics: {metrics}")

    # Feature importance
    top_features = trainer.get_top_features(20)
    top_features.to_csv("logs/feature_importance.csv", index=False)
    logger.info(f"Top 5 features by SHAP:\n{top_features.head().to_string()}")

    state["phase_train_done"] = True
    save_checkpoint(state)
    logger.info("Phase 3 COMPLETE")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    logger.info("=" * 60)
    logger.info("GOLD ML TRADING SYSTEM — AUTONOMOUS PIPELINE")
    logger.info(f"Run started: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    logger.info(f"Data range:  {START_DATE} to {END_DATE}")
    logger.info("Resume: re-run this script at any time to continue from last checkpoint")
    logger.info("=" * 60)

    state = load_checkpoint()
    logger.info(f"Checkpoint state: {state}")

    from dotenv import load_dotenv
    load_dotenv("config/.env")

    t_start = time.time()

    run_phase_data(state)
    run_phase_features(state)
    run_phase_train(state)

    elapsed = (time.time() - t_start) / 3600
    logger.info("=" * 60)
    logger.info(f"ALL PHASES COMPLETE in {elapsed:.2f} hours")
    logger.info("Next step: paper trading validation on OANDA demo")
    logger.info("Run: python live_trader.py --mode paper")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
