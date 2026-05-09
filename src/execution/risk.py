"""
Risk management engine.

Every great strategy is destroyed by poor risk management.
This module enforces:
  1. Kelly criterion position sizing (fractional Kelly = 0.25x for safety)
  2. Per-trade risk limit (max 1% account)
  3. Daily drawdown hard stop (halt at -2%)
  4. Max concurrent positions
  5. Spread filter (no trade when spread is wide)
  6. Macro regime filter (no counter-trend trades)
  7. Automatic lot size calculation
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TradeSignal:
    timestamp:        datetime
    direction:        str          # "long" or "short"
    entry_price:      float
    tp_price:         float
    sl_price:         float
    confidence:       float        # ML model probability (0.5 to 1.0)
    regime_score:     float        # Macro regime score (-100 to +100)
    spread:           float        # Current spread in price units
    atr:              float        # Current ATR for sizing
    session:          str          # "london", "comex", "asian", "other"


@dataclass
class TradeOrder:
    direction:        str
    entry_price:      float
    tp_price:         float
    sl_price:         float
    lot_size:         float
    risk_amount:      float        # $ at risk
    confidence:       float
    timestamp:        datetime
    approved:         bool = True
    reject_reason:    str = ""


@dataclass
class DailyStats:
    date:             date
    starting_balance: float
    current_balance:  float
    realized_pnl:     float = 0.0
    n_trades:         int = 0
    n_wins:           int = 0
    n_losses:         int = 0
    max_drawdown:     float = 0.0
    peak_balance:     float = 0.0

    @property
    def daily_return_pct(self) -> float:
        return (self.current_balance - self.starting_balance) / self.starting_balance * 100

    @property
    def win_rate(self) -> float:
        return self.n_wins / self.n_trades if self.n_trades > 0 else 0.0


class RiskManager:

    def __init__(
        self,
        account_balance: float,
        max_risk_per_trade: float = 0.01,      # 1% per trade
        max_daily_drawdown: float = 0.02,       # 2% daily halt
        kelly_fraction: float = 0.25,           # quarter-Kelly
        max_open_positions: int = 3,
        max_spread: float = 1.50,               # USD — don't trade above this spread
        min_confidence: float = 0.62,
        lot_size_min: float = 0.01,
        lot_size_max: float = 5.0,
    ):
        self.account_balance = account_balance
        self.max_risk_per_trade = max_risk_per_trade
        self.max_daily_drawdown = max_daily_drawdown
        self.kelly_fraction = kelly_fraction
        self.max_open_positions = max_open_positions
        self.max_spread = max_spread
        self.min_confidence = min_confidence
        self.lot_size_min = lot_size_min
        self.lot_size_max = lot_size_max

        self.open_positions: list = []
        self.daily_stats: Optional[DailyStats] = None
        self.peak_balance = account_balance
        self._trading_halted = False
        self._halt_reason = ""

        self._init_daily_stats()

    def _init_daily_stats(self):
        today = date.today()
        if self.daily_stats is None or self.daily_stats.date != today:
            self.daily_stats = DailyStats(
                date=today,
                starting_balance=self.account_balance,
                current_balance=self.account_balance,
                peak_balance=self.account_balance,
            )

    def update_balance(self, new_balance: float, trade_pnl: float = 0.0):
        self.account_balance = new_balance
        self._init_daily_stats()
        self.daily_stats.current_balance = new_balance
        self.daily_stats.realized_pnl += trade_pnl

        if new_balance > self.peak_balance:
            self.peak_balance = new_balance
        if new_balance > self.daily_stats.peak_balance:
            self.daily_stats.peak_balance = new_balance

        # Check daily drawdown
        daily_dd = (self.daily_stats.starting_balance - new_balance) / self.daily_stats.starting_balance
        if daily_dd > self.max_daily_drawdown:
            self._trading_halted = True
            self._halt_reason = f"Daily drawdown limit hit: {daily_dd:.2%} > {self.max_daily_drawdown:.2%}"
            logger.critical(f"TRADING HALTED: {self._halt_reason}")

    def record_trade_result(self, won: bool, pnl: float):
        self._init_daily_stats()
        self.daily_stats.n_trades += 1
        if won:
            self.daily_stats.n_wins += 1
        else:
            self.daily_stats.n_losses += 1
        self.update_balance(self.account_balance + pnl, trade_pnl=pnl)

    def kelly_position_fraction(
        self,
        win_probability: float,
        reward_risk_ratio: float,
    ) -> float:
        """
        Kelly criterion: f* = (p * b - q) / b
        where p = win probability, q = 1-p, b = reward/risk ratio.
        We use fractional Kelly (multiply by kelly_fraction) for safety.
        Full Kelly has huge variance — quarter-Kelly gives ~94% of the geometric growth.
        """
        p = win_probability
        q = 1.0 - p
        b = reward_risk_ratio

        if b <= 0 or p <= 0:
            return 0.0

        kelly_full = (p * b - q) / b
        kelly_full = max(0.0, kelly_full)  # Never go negative (never short the recommended side)
        return kelly_full * self.kelly_fraction

    def calculate_lot_size(
        self,
        signal: TradeSignal,
        win_probability: float,
    ) -> float:
        """
        Calculate lot size based on:
        1. Fixed-fraction risk (max 1% of account per trade)
        2. Kelly criterion adjustment
        3. ATR-based stop distance

        Returns lot size in OANDA lots (1 lot = 1 troy oz for XAU/USD on OANDA).
        Actually for OANDA XAU/USD: 1 unit = 1 troy oz of gold.
        """
        if signal.direction == "long":
            risk_per_unit = signal.entry_price - signal.sl_price
        else:
            risk_per_unit = signal.sl_price - signal.entry_price

        if risk_per_unit <= 0:
            logger.warning("Invalid SL: risk per unit is zero or negative")
            return 0.0

        # Reward/risk ratio
        if signal.direction == "long":
            reward = signal.tp_price - signal.entry_price
        else:
            reward = signal.entry_price - signal.tp_price
        rr_ratio = reward / risk_per_unit if risk_per_unit > 0 else 0.0

        # Fixed-fraction max risk
        max_risk_amount = self.account_balance * self.max_risk_per_trade
        fixed_fraction_units = max_risk_amount / risk_per_unit

        # Kelly adjustment
        kelly_frac = self.kelly_position_fraction(win_probability, rr_ratio)
        kelly_units = self.account_balance * kelly_frac / risk_per_unit if risk_per_unit > 0 else 0

        # Take the minimum of fixed-fraction and Kelly
        units = min(fixed_fraction_units, kelly_units)

        # Convert to OANDA lot size (OANDA XAU/USD units = troy oz)
        # 1 "lot" in our system = 100 oz (standard COMEX mini)
        lot_size = units / 100.0
        lot_size = max(self.lot_size_min, min(self.lot_size_max, lot_size))
        lot_size = round(lot_size, 2)

        return lot_size

    def evaluate_signal(
        self,
        signal: TradeSignal,
        win_probability: float,
        current_open_positions: int,
        macro_bias: str,
    ) -> TradeOrder:
        """
        Full risk evaluation of a trade signal.
        Returns a TradeOrder with approved=True if all checks pass.
        """
        self._init_daily_stats()

        # Check 1: Trading not halted
        if self._trading_halted:
            return TradeOrder(
                direction=signal.direction, entry_price=signal.entry_price,
                tp_price=signal.tp_price, sl_price=signal.sl_price,
                lot_size=0.0, risk_amount=0.0, confidence=signal.confidence,
                timestamp=signal.timestamp, approved=False,
                reject_reason=f"Trading halted: {self._halt_reason}",
            )

        # Check 2: Confidence threshold
        if signal.confidence < self.min_confidence:
            return self._reject(signal, win_probability, f"Low confidence: {signal.confidence:.3f} < {self.min_confidence}")

        # Check 3: Max open positions
        if current_open_positions >= self.max_open_positions:
            return self._reject(signal, win_probability, f"Max positions ({self.max_open_positions}) already open")

        # Check 4: Spread filter
        if signal.spread > self.max_spread:
            return self._reject(signal, win_probability, f"Spread too wide: ${signal.spread:.2f} > ${self.max_spread:.2f}")

        # Check 5: Macro regime alignment
        if macro_bias == "LONG" and signal.direction == "short":
            if signal.confidence < 0.72:  # Allow counter-trend only with very high confidence
                return self._reject(signal, win_probability, f"Counter-trend short in LONG regime (confidence {signal.confidence:.3f} < 0.72)")
        elif macro_bias == "SHORT" and signal.direction == "long":
            if signal.confidence < 0.72:
                return self._reject(signal, win_probability, f"Counter-trend long in SHORT regime (confidence {signal.confidence:.3f} < 0.72)")

        # Check 6: Session filter — no trades in thin Asian session unless very high confidence
        if signal.session == "asian" and signal.confidence < 0.68:
            return self._reject(signal, win_probability, "Asian session requires confidence > 0.68")

        # Check 7: Minimum reward/risk ratio
        if signal.direction == "long":
            rr = (signal.tp_price - signal.entry_price) / max(signal.entry_price - signal.sl_price, 0.001)
        else:
            rr = (signal.entry_price - signal.tp_price) / max(signal.sl_price - signal.entry_price, 0.001)

        if rr < 1.3:
            return self._reject(signal, win_probability, f"Insufficient R:R ratio: {rr:.2f} < 1.3")

        # All checks passed — calculate position size
        lot_size = self.calculate_lot_size(signal, win_probability)

        if lot_size < self.lot_size_min:
            return self._reject(signal, win_probability, f"Calculated lot size too small: {lot_size}")

        if signal.direction == "long":
            risk_amount = (signal.entry_price - signal.sl_price) * lot_size * 100
        else:
            risk_amount = (signal.sl_price - signal.entry_price) * lot_size * 100

        logger.info(
            f"APPROVED {signal.direction.upper()} @ {signal.entry_price:.2f} | "
            f"Lots: {lot_size} | Risk: ${risk_amount:.2f} | "
            f"Conf: {signal.confidence:.3f} | R:R: {rr:.2f}"
        )

        return TradeOrder(
            direction=signal.direction,
            entry_price=signal.entry_price,
            tp_price=signal.tp_price,
            sl_price=signal.sl_price,
            lot_size=lot_size,
            risk_amount=risk_amount,
            confidence=signal.confidence,
            timestamp=signal.timestamp,
            approved=True,
        )

    def _reject(self, signal: TradeSignal, win_prob: float, reason: str) -> TradeOrder:
        logger.debug(f"REJECTED {signal.direction} @ {signal.entry_price:.2f}: {reason}")
        return TradeOrder(
            direction=signal.direction, entry_price=signal.entry_price,
            tp_price=signal.tp_price, sl_price=signal.sl_price,
            lot_size=0.0, risk_amount=0.0, confidence=signal.confidence,
            timestamp=signal.timestamp, approved=False, reject_reason=reason,
        )

    def reset_daily_halt(self):
        """Call at start of each new trading day to reset the daily halt."""
        self._trading_halted = False
        self._halt_reason = ""
        self._init_daily_stats()
        logger.info(f"Daily risk reset. Balance: ${self.account_balance:,.2f}")

    @property
    def is_halted(self) -> bool:
        return self._trading_halted

    def status(self) -> dict:
        self._init_daily_stats()
        return {
            "balance":           round(self.account_balance, 2),
            "daily_pnl":         round(self.daily_stats.realized_pnl, 2),
            "daily_return_pct":  round(self.daily_stats.daily_return_pct, 3),
            "trades_today":      self.daily_stats.n_trades,
            "win_rate_today":    round(self.daily_stats.win_rate * 100, 1),
            "halted":            self._trading_halted,
            "halt_reason":       self._halt_reason,
            "open_positions":    len(self.open_positions),
        }
