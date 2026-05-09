"""
Live paper trading engine — runs continuously against OANDA demo account.
Streams live XAU/USD ticks, computes features in real-time, fires trades.

Usage:
    python live_trader.py          # paper trade on demo account
    python live_trader.py --live   # CAUTION: real money (only after 30 days paper trading)

Resume: fully stateless — restarts cleanly from any interruption.
"""

import json
import logging
import signal
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv("config/.env")

from src.execution.oanda_exec import OANDAExecutor
from src.execution.risk import RiskManager, TradeSignal
from src.features.microstructure import build_microstructure_features, classify_by_quote
from src.features.macro_regime import MacroRegimeScorer
from src.models.trainer import GoldMLTrainer

# ── Logging ────────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    handlers=[
        logging.FileHandler("logs/live_trader.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("live_trader")

# ── Constants ──────────────────────────────────────────────────────────────
TICK_BUFFER_SIZE    = 500       # keep last N ticks for feature computation
SIGNAL_COOLDOWN_S   = 300       # min seconds between trade signals
MIN_COMEX_HOUR_UTC  = 13        # only trade during COMEX hours
MAX_COMEX_HOUR_UTC  = 18
TRADE_LOG_PATH      = "logs/trades.csv"


class LiveTrader:

    def __init__(self, environment: str = "practice"):
        logger.info(f"Initializing LiveTrader (environment: {environment})")

        self.executor     = OANDAExecutor(environment=environment)
        self.risk_manager = RiskManager(
            account_balance=self.executor.get_account_balance(),
            max_risk_per_trade=0.01,
            max_daily_drawdown=0.02,
            kelly_fraction=0.25,
            max_open_positions=3,
            max_spread=1.50,
            min_confidence=0.62,
        )

        # Load ML model
        self.trainer = GoldMLTrainer(model_dir="models", min_confidence=0.62)
        try:
            self.trainer.load()
            logger.info("ML model loaded successfully")
        except FileNotFoundError:
            logger.warning("ML model not found — running in macro-regime-only mode")
            self.trainer = None

        # Macro regime scorer
        self.regime_scorer = MacroRegimeScorer(
            fred_data_path="data/raw/macro/fred_macro.parquet",
            cot_data_path="data/raw/cot/cot_gold_combined.parquet",
        )

        # Rolling tick buffer for real-time feature computation
        self.tick_buffer: deque = deque(maxlen=TICK_BUFFER_SIZE)
        self.last_signal_time  = 0.0
        self.current_regime    = None
        self.regime_updated_at = None

        # Trade log
        self._init_trade_log()

        # Graceful shutdown
        signal.signal(signal.SIGINT,  self._shutdown)
        signal.signal(signal.SIGTERM, self._shutdown)
        self._running = True

        logger.info(f"Account balance: ${self.risk_manager.account_balance:,.2f}")

    def _init_trade_log(self):
        p = Path(TRADE_LOG_PATH)
        if not p.exists():
            pd.DataFrame(columns=[
                "timestamp", "direction", "entry_price", "tp_price",
                "sl_price", "lot_size", "risk_amount", "confidence",
                "regime_score", "exit_price", "pnl", "status"
            ]).to_csv(p, index=False)

    def _log_trade(self, order, status: str = "OPEN", exit_price: float = 0.0, pnl: float = 0.0):
        row = {
            "timestamp":    order.timestamp.isoformat(),
            "direction":    order.direction,
            "entry_price":  order.entry_price,
            "tp_price":     order.tp_price,
            "sl_price":     order.sl_price,
            "lot_size":     order.lot_size,
            "risk_amount":  order.risk_amount,
            "confidence":   order.confidence,
            "regime_score": self.current_regime.get("regime_score", 0) if self.current_regime else 0,
            "exit_price":   exit_price,
            "pnl":          pnl,
            "status":       status,
        }
        pd.DataFrame([row]).to_csv(TRADE_LOG_PATH, mode="a", header=False, index=False)

    def _refresh_regime(self):
        """Refresh macro regime score (once per hour — it's daily resolution data)."""
        now = datetime.now(timezone.utc)
        if (self.regime_updated_at is None or
                (now - self.regime_updated_at).total_seconds() > 3600):
            try:
                self.current_regime    = self.regime_scorer.score(now)
                self.regime_updated_at = now
                logger.info(
                    f"Regime refreshed: score={self.current_regime['regime_score']:.1f} "
                    f"bias={self.current_regime['bias']}"
                )
            except Exception as e:
                logger.warning(f"Regime refresh failed: {e}")

    def _get_session(self, hour_utc: int) -> str:
        if 7 <= hour_utc < 12:   return "london"
        if 12 <= hour_utc < 18:  return "comex"
        if 18 <= hour_utc < 22:  return "ny_close"
        return "asian"

    def _compute_features(self) -> pd.DataFrame:
        """Build feature vector from current tick buffer."""
        if len(self.tick_buffer) < 50:
            return pd.DataFrame()

        ticks = pd.DataFrame(list(self.tick_buffer))
        ticks["timestamp"] = pd.to_datetime(ticks["timestamp"], utc=True)

        try:
            features = build_microstructure_features(
                ticks,
                tick_imb_windows=(1, 5, 15, 30, 60, 120),
                rvol_windows=(30, 120, 300, 900),
            )
        except Exception as e:
            logger.debug(f"Feature computation failed: {e}")
            return pd.DataFrame()

        if features.empty:
            return pd.DataFrame()

        # Add macro regime
        if self.current_regime:
            for k in ["regime_score", "real_yield_score", "usd_score", "cot_score"]:
                features[k] = self.current_regime.get(k, 0.0)

        return features

    def _evaluate_signal(self, features: pd.DataFrame, latest_tick: dict) -> None:
        """
        Given latest features, determine if a trade signal exists.
        Only fires during COMEX window with sufficient model confidence.
        """
        now      = datetime.now(timezone.utc)
        hour_utc = now.hour

        # Session filter — COMEX window only
        if not (MIN_COMEX_HOUR_UTC <= hour_utc < MAX_COMEX_HOUR_UTC):
            return

        # Cooldown — don't spam signals
        if time.time() - self.last_signal_time < SIGNAL_COOLDOWN_S:
            return

        # Spread filter — check before any model inference
        spread = latest_tick.get("spread", 999)
        if spread > 1.50:
            logger.debug(f"Spread too wide: ${spread:.3f}")
            return

        # Regime filter
        if not self.current_regime:
            return
        macro_bias = self.current_regime["bias"]

        # ML prediction
        if self.trainer is not None:
            try:
                latest_row = features.iloc[[-1]]
                probabilities, conf_mask = self.trainer.predict(latest_row)
                prob = float(probabilities[0])
                confident = bool(conf_mask[0])
            except Exception as e:
                logger.debug(f"Model prediction failed: {e}")
                return

            if not confident:
                return

            direction   = "long" if prob >= 0.5 else "short"
            confidence  = prob if direction == "long" else (1.0 - prob)
        else:
            # Macro-only mode: use regime score as signal
            if self.current_regime["regime_score"] > 40:
                direction, confidence = "long",  0.65
            elif self.current_regime["regime_score"] < -40:
                direction, confidence = "short", 0.65
            else:
                return

        # ATR for barrier sizing (approximate from recent price range)
        recent_prices = [t["mid"] for t in list(self.tick_buffer)[-300:]]
        atr = (max(recent_prices) - min(recent_prices)) * 0.5 if len(recent_prices) > 10 else 5.0

        entry = latest_tick["mid"]
        if direction == "long":
            tp = entry + 1.5 * atr
            sl = entry - 1.0 * atr
        else:
            tp = entry - 1.5 * atr
            sl = entry + 1.0 * atr

        signal = TradeSignal(
            timestamp    = now,
            direction    = direction,
            entry_price  = entry,
            tp_price     = tp,
            sl_price     = sl,
            confidence   = confidence,
            regime_score = self.current_regime["regime_score"],
            spread       = spread,
            atr          = atr,
            session      = self._get_session(hour_utc),
        )

        open_trades = self.executor.get_open_trades()
        order = self.risk_manager.evaluate_signal(
            signal=signal,
            win_probability=confidence,
            current_open_positions=len(open_trades),
            macro_bias=macro_bias,
        )

        if order.approved:
            logger.info(
                f"SIGNAL APPROVED: {direction.upper()} @ {entry:.2f} | "
                f"TP:{tp:.2f} SL:{sl:.2f} | Lots:{order.lot_size} | "
                f"Conf:{confidence:.3f} | Regime:{macro_bias}"
            )
            order_id = self.executor.submit_limit_order(order, expire_seconds=300)
            if order_id:
                self._log_trade(order)
                self.last_signal_time = time.time()
        else:
            logger.debug(f"Signal rejected: {order.reject_reason}")

    def _on_tick(self, tick: dict):
        """Called on every incoming tick from the OANDA stream."""
        self.tick_buffer.append(tick)

        # Refresh regime every hour
        self._refresh_regime()

        # Only compute features every 10 ticks (reduce CPU load)
        if len(self.tick_buffer) % 10 != 0:
            return

        features = self._compute_features()
        if features.empty:
            return

        self._evaluate_signal(features, tick)

    def run(self):
        """Start streaming and trading. Reconnects automatically on disconnect."""
        logger.info("Starting live trading stream...")
        self._refresh_regime()

        consecutive_errors = 0
        while self._running:
            try:
                logger.info("Connecting to OANDA price stream...")
                self.executor.stream_prices(callback=self._on_tick)
            except Exception as e:
                consecutive_errors += 1
                wait = min(30 * consecutive_errors, 300)  # backoff up to 5 minutes
                logger.error(f"Stream disconnected: {e}. Reconnecting in {wait}s (attempt {consecutive_errors})")
                time.sleep(wait)
            else:
                consecutive_errors = 0

    def _shutdown(self, signum, frame):
        logger.info("Shutdown signal received — stopping gracefully")
        self._running = False
        status = self.risk_manager.status()
        logger.info(f"Final status: {status}")
        sys.exit(0)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Trade with real money (use after 30 days paper trading)")
    args = parser.parse_args()

    env = "live" if args.live else "practice"
    if env == "live":
        confirm = input("WARNING: This will trade with REAL MONEY. Type 'YES I UNDERSTAND' to proceed: ")
        if confirm != "YES I UNDERSTAND":
            print("Aborted.")
            sys.exit(0)

    trader = LiveTrader(environment=env)
    trader.run()
