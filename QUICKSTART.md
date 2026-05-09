# Gold ML Trading System — Quickstart

## Setup

1. Copy config template and add your API keys:
```
copy config\.env.example config\.env
```

Edit `config\.env`:
```
FRED_API_KEY=your_key_here       # Free: https://fred.stlouisfed.org/docs/api/api_key.html
OANDA_API_KEY=your_key_here      # Free demo: https://www.oanda.com/register/
OANDA_ACCOUNT_ID=your_account_id
```

2. Install dependencies:
```
pip install -r requirements.txt
```

## Run the Pipeline

```bash
# Phase 1: Download 15 years of gold tick data + macro data (takes 2-4 hours)
python main.py --phase data --start 2010-01-01

# Phase 2: Build feature matrix
python main.py --phase features --start 2010-01-01

# Phase 3: Train ML models
python main.py --phase train

# Launch monitoring dashboard
python main.py --dashboard
# → Open http://localhost:8050

# Quick test (3 months of data)
python main.py --all --start 2024-01-01 --end 2024-03-31
```

## Architecture

```
Data Sources (FREE)
├── Dukascopy Bank      → XAU/USD tick data (millisecond precision, 2004-present)
├── FRED API            → Real yields, USD index, inflation, credit spreads
└── CFTC COT Reports    → Institutional positioning (weekly)

Feature Engineering
├── Microstructure      → OFI, Volume Delta, VWAP, Spread dynamics, Kyle's Lambda
└── Macro Regime        → Composite score (-100 to +100) from all macro signals

ML Models
├── XGBoost + LightGBM  → Ensemble probability prediction
├── Triple Barrier      → Rigorous labeling (Lopez de Prado method)
└── Walk-forward CV     → Zero lookahead bias validation

Risk Management
├── Kelly criterion     → Optimal position sizing (quarter-Kelly)
├── 1% per-trade risk   → Hard limit
└── 2% daily halt       → Auto-shutoff

Execution
└── OANDA REST API      → Limit orders only, TP/SL attached
```

## Key Design Principles

1. **Macro regime first** — Only trade in the direction the macro supports
2. **Tick-level microstructure** — OFI and volume delta reveal institutional positioning before price moves
3. **Walk-forward validation** — No lookahead bias, realistic performance estimates
4. **Limit orders only** — Never pay spread on entry
5. **Quarter-Kelly sizing** — Mathematically optimal risk per trade
6. **2% daily halt** — Survive losing streaks
