import sys
sys.path.insert(0, ".")
from dotenv import load_dotenv
load_dotenv("config/.env")

from src.features.macro_regime import MacroRegimeScorer
from src.data.fred_data import FredDataFetcher
from datetime import datetime, timedelta
import pandas as pd

scorer = MacroRegimeScorer(
    fred_data_path="data/raw/macro/fred_macro.parquet",
    cot_data_path="data/raw/cot/cot_gold_combined.parquet",
)

# Score today and last 10 trading days
dates = pd.bdate_range(end=datetime.today(), periods=10)

print("=" * 65)
print(f"{'Date':<12} {'Score':>7} {'Bias':<10} {'RealYld':>8} {'USD':>7} {'Risk':>7}")
print("=" * 65)

for dt in dates:
    try:
        s = scorer.score(dt)
        score = s["regime_score"]
        bias = s["bias"]
        ry = s["real_yield_score"]
        usd = s["usd_score"]
        risk = s["risk_score"]
        print(f"{str(dt.date()):<12} {score:>7.1f} {bias:<10} {ry:>8.1f} {usd:>7.1f} {risk:>7.1f}")
    except Exception as e:
        print(f"{str(dt.date()):<12} ERROR: {e}")

print("=" * 65)
today_score = scorer.score(datetime.today())
print(f"\nTODAY'S FULL BREAKDOWN ({today_score['date']}):")
print(f"  Composite Score:  {today_score['regime_score']:+.1f} / 100  =>  {today_score['bias']}")
print(f"  Real Yield:       {today_score['real_yield_score']:+.1f}  (falling = bullish gold)")
print(f"  USD Trend:        {today_score['usd_score']:+.1f}  (USD down = bullish gold)")
print(f"  COT Positioning:  {today_score['cot_score']:+.1f}  (commercials long = bullish)")
print(f"  Risk Sentiment:   {today_score['risk_score']:+.1f}  (stress = bullish gold)")
print(f"  Inflation:        {today_score['inflation_score']:+.1f}  (rising breakeven = bullish)")
print()

# Show current FRED key macro values
import pandas as pd
df = pd.read_parquet("data/raw/macro/fred_macro.parquet")
latest = df.iloc[-1]
print(f"CURRENT MACRO SNAPSHOT ({df.index[-1].date()}):")
print(f"  10Y Real Yield (TIPS):     {latest['real_yield_10y']:.2f}%")
print(f"  10Y Nominal Yield:         {latest['nominal_yield_10y']:.2f}%")
print(f"  10Y Breakeven Inflation:   {latest['breakeven_inflation']:.2f}%")
print(f"  USD Index (Trade-Weighted):{latest['usd_index']:.2f}")
print(f"  HY Credit Spread:          {latest['high_yield_spread']:.2f}%")
print(f"  Yield Curve (10Y-2Y):      {latest['yield_curve_10y2y']:.2f}%")
print(f"  Fed Funds Rate:            {latest['fed_funds_rate']:.2f}%")
