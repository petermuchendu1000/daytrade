"""
Macro regime scoring for gold trading.

The macro regime is the highest-level filter — it determines whether
we trade long, short, or stay flat. No microstructure edge matters
if you're fighting the macro direction.

Regime components (weighted):
  1. Real yield direction (35%) — primary driver
  2. USD trend (25%) — inversely correlated
  3. COT positioning (20%) — institutional footprint
  4. Risk sentiment / credit stress (15%)
  5. Inflation expectations (5%)

Score: -100 (strong bear) to +100 (strong bull)
Thresholds:
  > +30 → only long trades
  < -30 → only short trades
  -30 to +30 → both directions allowed (ranging regime)
"""

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MacroRegimeScorer:

    def __init__(
        self,
        fred_data_path: str = "data/raw/macro/fred_macro.parquet",
        cot_data_path: str = "data/raw/cot/cot_gold_combined.parquet",
        lookback_days: int = 20,
    ):
        self.fred_path = Path(fred_data_path)
        self.cot_path = Path(cot_data_path)
        self.lookback_days = lookback_days
        self._fred_df: Optional[pd.DataFrame] = None
        self._cot_df: Optional[pd.DataFrame] = None

    def _load_fred(self) -> pd.DataFrame:
        if self._fred_df is None:
            if not self.fred_path.exists():
                raise FileNotFoundError(f"FRED data not found at {self.fred_path}")
            df = pd.read_parquet(self.fred_path)
            df.index = pd.to_datetime(df.index)
            self._fred_df = df
        return self._fred_df

    def _load_cot(self) -> pd.DataFrame:
        if self._cot_df is None:
            if not self.cot_path.exists():
                logger.warning("COT data not found — COT component will be skipped")
                return pd.DataFrame()
            df = pd.read_parquet(self.cot_path)
            df["date"] = pd.to_datetime(df["date"])
            self._cot_df = df
        return self._cot_df

    def _get_real_yield_score(self, df: pd.DataFrame, date: pd.Timestamp) -> float:
        """
        Real yield component.
        Falling real yields → gold bullish (+35)
        Rising real yields → gold bearish (-35)
        """
        if "real_yield_10y" not in df.columns:
            return 0.0

        end_idx = df.index.get_indexer([date], method="pad")[0]
        if end_idx < self.lookback_days:
            return 0.0

        window = df["real_yield_10y"].iloc[end_idx - self.lookback_days: end_idx + 1].dropna()
        if len(window) < 5:
            return 0.0

        # Direction: is current level below the rolling mean? (falling = bullish)
        current = float(window.iloc[-1])
        mean_val = float(window.mean())
        trend_5d = float(window.iloc[-1] - window.iloc[-min(5, len(window))])
        trend_20d = float(window.iloc[-1] - window.iloc[0])

        # Score based on direction and momentum
        score = 0.0
        if current < mean_val:
            score += 15.0  # Below rolling mean = bullish
        else:
            score -= 15.0

        # 5-day momentum
        if trend_5d < -0.05:  # Falling more than 5bps in 5 days
            score += 12.0
        elif trend_5d < 0:
            score += 6.0
        elif trend_5d > 0.05:
            score -= 12.0
        else:
            score -= 6.0

        # 20-day momentum confirmation
        if trend_20d < -0.10:
            score += 8.0
        elif trend_20d > 0.10:
            score -= 8.0

        return float(np.clip(score, -35, 35))

    def _get_usd_score(self, df: pd.DataFrame, date: pd.Timestamp) -> float:
        """
        USD trend component. USD down = gold bullish.
        """
        if "usd_index" not in df.columns:
            return 0.0

        end_idx = df.index.get_indexer([date], method="pad")[0]
        if end_idx < self.lookback_days:
            return 0.0

        window = df["usd_index"].iloc[end_idx - self.lookback_days: end_idx + 1].dropna()
        if len(window) < 5:
            return 0.0

        current = float(window.iloc[-1])
        mean_val = float(window.mean())
        trend_5d = float((window.iloc[-1] - window.iloc[-min(5, len(window))]) / window.iloc[-min(5, len(window))] * 100)
        trend_20d = float((window.iloc[-1] - window.iloc[0]) / window.iloc[0] * 100)

        score = 0.0
        if current < mean_val:
            score += 12.0
        else:
            score -= 12.0

        if trend_5d < -0.3:
            score += 8.0
        elif trend_5d < 0:
            score += 4.0
        elif trend_5d > 0.3:
            score -= 8.0
        else:
            score -= 4.0

        if trend_20d < -1.0:
            score += 5.0
        elif trend_20d > 1.0:
            score -= 5.0

        return float(np.clip(score, -25, 25))

    def _get_cot_score(self, date: pd.Timestamp) -> float:
        """
        COT positioning component.
        Commercial COT Index > 75 → +20
        Money Manager COT Index < 30 → additional +10 (speculators max short = fuel for rally)
        """
        cot_df = self._load_cot()
        if cot_df.empty:
            return 0.0

        prior = cot_df[cot_df["date"] <= date]
        if prior.empty:
            return 0.0

        row = prior.iloc[-1]

        # Compute rolling COT index if not pre-computed
        comm_net = row.get("comm_net", np.nan)
        mm_net = row.get("mm_net", np.nan)

        if pd.isna(comm_net):
            return 0.0

        # Use pre-computed COT index if available
        comm_idx = row.get("comm_cot_index", np.nan)
        mm_idx = row.get("mm_cot_index", np.nan)

        if pd.isna(comm_idx):
            # Fallback: normalize over available history
            lookback = cot_df[cot_df["date"] <= date].tail(52)
            if len(lookback) > 4:
                comm_min = lookback["comm_net"].min()
                comm_max = lookback["comm_net"].max()
                if comm_max > comm_min:
                    comm_idx = (comm_net - comm_min) / (comm_max - comm_min) * 100
                else:
                    comm_idx = 50.0
            else:
                comm_idx = 50.0

        score = 0.0

        if comm_idx > 75:
            score += 15.0  # Commercials heavily net long → very bullish
        elif comm_idx > 60:
            score += 8.0
        elif comm_idx < 25:
            score -= 15.0  # Commercials heavily short → bearish
        elif comm_idx < 40:
            score -= 8.0

        if not pd.isna(mm_idx):
            if mm_idx < 25:
                score += 7.0  # Funds max short = contrarian bullish (short squeeze fuel)
            elif mm_idx > 80:
                score -= 7.0  # Funds max long = contrarian bearish

        return float(np.clip(score, -20, 20))

    def _get_risk_sentiment_score(self, df: pd.DataFrame, date: pd.Timestamp) -> float:
        """
        Risk-off environments bid gold. VIX spikes, credit spread widening = gold bullish.
        """
        score = 0.0

        end_idx = df.index.get_indexer([date], method="pad")[0]
        if end_idx < 20:
            return 0.0

        # High yield spread
        if "high_yield_spread" in df.columns:
            hy_window = df["high_yield_spread"].iloc[end_idx - 60: end_idx + 1].dropna()
            if len(hy_window) > 10:
                current_hy = float(hy_window.iloc[-1])
                pct_75 = float(hy_window.quantile(0.75))
                if current_hy > pct_75:
                    score += 10.0  # Credit stress = gold bullish
                elif current_hy < hy_window.quantile(0.25):
                    score -= 5.0   # Tight credit = risk-on = mild gold bearish

        # Yield curve inversion
        if "yield_curve_10y2y" in df.columns:
            yc = df["yield_curve_10y2y"].iloc[end_idx]
            if pd.notna(yc):
                if float(yc) < -0.5:
                    score += 5.0   # Deep inversion = recession fear = gold bid

        return float(np.clip(score, -15, 15))

    def _get_inflation_score(self, df: pd.DataFrame, date: pd.Timestamp) -> float:
        """
        Rising inflation expectations = real yield down = gold up.
        """
        if "breakeven_inflation" not in df.columns:
            return 0.0

        end_idx = df.index.get_indexer([date], method="pad")[0]
        if end_idx < 5:
            return 0.0

        be_window = df["breakeven_inflation"].iloc[end_idx - 20: end_idx + 1].dropna()
        if len(be_window) < 3:
            return 0.0

        trend_5d = float(be_window.iloc[-1] - be_window.iloc[-min(5, len(be_window))])

        if trend_5d > 0.10:
            return 5.0    # Rising breakeven → gold bullish
        elif trend_5d < -0.10:
            return -5.0
        return 0.0

    def score(self, date: str | pd.Timestamp) -> dict:
        """
        Compute composite macro regime score for a given date.
        Returns full breakdown by component.
        """
        dt = pd.to_datetime(date)
        fred_df = self._load_fred()

        real_yield_score = self._get_real_yield_score(fred_df, dt)
        usd_score = self._get_usd_score(fred_df, dt)
        cot_score = self._get_cot_score(dt)
        risk_score = self._get_risk_sentiment_score(fred_df, dt)
        inflation_score = self._get_inflation_score(fred_df, dt)

        total = real_yield_score + usd_score + cot_score + risk_score + inflation_score
        total = float(np.clip(total, -100, 100))

        bias = "LONG" if total > 30 else "SHORT" if total < -30 else "NEUTRAL"

        return {
            "date":               str(dt.date()),
            "regime_score":       round(total, 2),
            "bias":               bias,
            "real_yield_score":   round(real_yield_score, 2),
            "usd_score":          round(usd_score, 2),
            "cot_score":          round(cot_score, 2),
            "risk_score":         round(risk_score, 2),
            "inflation_score":    round(inflation_score, 2),
        }

    def build_daily_regime_series(
        self,
        start: str = "2010-01-01",
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Pre-compute regime scores for every trading day in a date range.
        Store as daily series for fast lookup during feature engineering.
        """
        end = end or datetime.today().strftime("%Y-%m-%d")
        dates = pd.bdate_range(start=start, end=end)  # business days only
        rows = []

        logger.info(f"Computing daily regime scores from {start} to {end}")
        for dt in dates:
            try:
                row = self.score(dt)
                rows.append(row)
            except Exception as e:
                logger.debug(f"Regime score failed for {dt.date()}: {e}")
                continue

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        return df

    def get_bias_for_date(self, date: str | pd.Timestamp) -> str:
        """Quick lookup: LONG / SHORT / NEUTRAL bias for a date."""
        return self.score(date)["bias"]
