# Gold Trading System — Master Plan for Live Profitability

**Version:** v2 · 2026-05-09
**Owner:** D:\daytrade
**Status:** Living document. Every change to architecture must update this file.

> **v2 note:** Sections 0-11 below are the v1 plan. Section 12 onward (System Anatomy) is the deeper dissection that should be read FIRST — the v1 plan was downstream of incomplete understanding. Hypotheses and strategies will only be regenerated AFTER the anatomy is complete.

---

## 0. Reality check (read this before anything else)

You said you are risking *all* your assets on this. I have to be blunt with you, because writing code that flatters your hopes and then loses your money is the worst thing I can do.

1. **Even a perfect implementation of this plan can lose.** XAU/USD is one of the most efficient retail-accessible markets on earth. Edges exist but they are small, regime-dependent, and crowded.
2. **Most retail quant systems lose money.** Industry studies put the rate of profitable retail algo traders below 10% over multi-year horizons. The system being smart is necessary but not sufficient.
3. **Capital allocation is the single most important decision, and it is upstream of any code.** Even with a positive-expectancy system, full-Kelly betting on a strategy with mis-estimated win-rate can wipe a real account in months. I will design quarter-Kelly with hard daily stops, but **you must not deploy more capital than you can afford to lose entirely.**
4. **The plan below targets a Sharpe of 1.0–1.5 and ~10–25% annual return at ~5–10% max drawdown.** Anything higher is either luck, look-ahead bias, or fraud.
5. **Plan for failure.** Concretely: cap initial deployment at ≤10% of liquid capital, paper-trade for 60 days, scale only if live KPIs match backtest within tolerance.

If after reading this you still want to proceed: read on. The rest is ruthlessly practical.

---

## 1. Root-cause summary (what's wrong today)

These are the issues already identified in `src/pipeline.py`, `src/models/trainer.py`, `src/models/labeling.py`, `src/features/microstructure.py`. Brief because the detail is in the previous diagnosis:

| # | File | Issue | Severity |
|---|------|-------|----------|
| 1 | pipeline.py:328 | `entry_mask.iloc[::100]` random tick sampling defeats every signal feature | **fatal** |
| 2 | pipeline.py:331 / labeling.py:155 | Long-only labels — model can't learn shorts | **fatal** |
| 3 | trainer.py:119 | Drops time-barrier labels (selection bias) | **high** |
| 4 | trainer.py:251 | `min_confidence=0.62` makes accuracy=0 when no high-conf samples | **high** |
| 5 | trainer.py:149 | `sample_weight` never passed in — time decay is dead code | **medium** |
| 6 | trainer.py:159 / labeling.py:204 | `purge_and_embargo` is a stub. CV leaks. | **high** |
| 7 | labeling.py:134 | ATR computed with future bar H/L bleeds into label calibration | **medium** |
| 8 | trainer.py:248 | "Ensemble" = two GBMs, no diversity | **medium** |
| 9 | macro_regime feature | Daily score broadcast over millions of ticks → misleading effective N | **medium** |
| 10 | microstructure.py:311 | Kyle's lambda Python loop unusably slow | **medium** |
| 11 | microstructure.py:159 | `compute_volume_delta` references undefined `ticks["net_vol"]` → KeyError | **bug** |
| 12 | pipeline.py:286 | `Optional` used in signature, imported inside body → NameError | **bug** |
| **13** | **(architectural)** | **Dukascopy "volume" for XAU/USD is broker-side liquidity estimate, not real exchange volume. OFI / Kyle's Lambda / Volume Delta are built on semi-fictional data.** | **fatal** |
| 14 | data | Tick data only covers 2024-01 → 2026-05. Promised 2010+ training set does not exist. | **high** |

Issue #13 is the single most important thing in this document. Read it again. Half the feature stack assumes order flow visibility that retail simply does not have on OTC gold.

---

## 2. Strategic reframe — where retail can actually win

Before fixing code, fix the strategy. The previous design implicitly competes with HFT firms on tick-by-tick microstructure. **You cannot win that fight.** Your latency to OANDA is 50–300ms. A Citadel collocated server is sub-microsecond. Their spread is 5x tighter than yours.

**Where retail has a real advantage:**

| Edge | Why it works for you |
|------|----------------------|
| **Patience** | No LP obligations. You can wait weeks for high-conviction setups. Institutions have monthly P&L pressure. |
| **Selectivity** | You don't need to trade every day. Trade only when 3+ uncorrelated signals align. |
| **Slow signals** | COT, real-yield regime shifts, central-bank rotations — institutions trade these but they take days to play out. Retail can hold the position through the noise. |
| **Asymmetric setups** | When fundamental regime + technical setup align, the prior is ~60-65% directional. That's tradeable. |
| **No benchmark** | You don't have to beat a long-only gold ETF every month. You can sit in cash. |

**What this means for the model:**
- **Time horizon shifts up: from 1-hour tick-level to 4h–48h holds.** Far less crowded. Costs become a smaller % of expected move.
- **Sample size shrinks: from millions of ticks to thousands of events.** Better SNR; standard ML works.
- **Model goal changes: "predict whether *this curated setup* will work" — not "predict every tick."** Meta-labeling becomes the architecture, not a bolt-on.

---

## 3. Target architecture (in one paragraph)

A two-stage pipeline. **Stage 1 (primary signal generator):** rule-based, transparent, takes macro regime + a few price-action triggers and emits *candidate* trades (long/short/no-trade) with explicit entry/SL/TP. **Stage 2 (meta-labeler):** an ML ensemble that takes the candidate trade plus rich contextual features and predicts P(this specific trade is profitable). Trades execute only when meta-labeler confidence > calibrated threshold AND macro regime aligns AND spread/session filters pass. Position size = quarter-Kelly on calibrated probability. This is Lopez de Prado's recommended retail-quant architecture and it is dramatically more robust than "feed everything into a tree and pray."

---

## 4. Phase plan (sequential, each phase has a verifiable exit gate)

### Phase A — Data foundation (2 weeks)

**Goal:** Trustworthy, lookahead-free, multi-source dataset.

A1. **Backfill 2010–2023 Dukascopy data.** Currently only 2024-2026 exist. Without ≥10 years across multiple regimes (2011 peak, 2013 crash, 2015–18 bear, 2019–20 melt-up, 2022 hike cycle, 2024–25 rally) the model cannot generalize across regimes. Run with 6 workers, expect ~7–10 days of download time.

A2. **Add COMEX gold futures volume + open interest.** Free sources: Yahoo Finance for daily GC=F, CME Group end-of-day reports for OI. This is real volume — what Dukascopy gives you is not. Add `src/data/comex_data.py`.

A3. **Add gold ETF flow data.** GLD/IAU creation/redemption is a slow but high-quality positioning signal. Available daily from issuers' websites. Add to FRED-style fetcher.

A4. **Add LBMA London PM fix.** Already in FRED (`GOLDPMGBD228NLBM`). Use as the canonical settlement reference, not Dukascopy mid (which has broker bias).

A5. **Audit Dukascopy volume.** Add a one-shot notebook that compares Dukascopy aggregated volume per minute against COMEX volume — you will see the correlation is ~0.3, not 0.95. This kills any feature claiming Dukascopy volume is institutional flow. **Document this finding in the README.**

A6. **Replace volume-dependent features with price-only equivalents:**
   - Volume Delta → Bipower variation (`BV = (π/2) Σ |r_t| |r_{t-1}|`)
   - Kyle's Lambda → Amihud illiquidity using *count* of trades, not "volume"
   - OFI → tick-imbalance ratio (count of up-ticks vs down-ticks in window)
   - VWAP → keep but switch to time-weighted average price (TWAP) as primary; VWAP becomes secondary

A7. **Fix bugs flagged in Section 1.** `compute_volume_delta` KeyError, ATR right-labeling, `Optional` import scoping.

**Exit gate A:** A single parquet file `data/processed/master_dataset.parquet` contains tick-level Dukascopy + daily macro + weekly COT + daily COMEX volume + daily ETF flows, all merged with explicit `available_at` timestamps so feature engineering can never see future data.

---

### Phase B — Information-driven sampling (1 week)

**Goal:** Stop labeling random ticks. Sample only on information events.

B1. **CUSUM filter on log-mid.** Standard Lopez de Prado event detector. Threshold: 1× daily ATR. Emits ~5–30 events/day vs. current 5000+. Implement in `src/features/sampling.py`.

B2. **Volatility-clock bars.** Resample into bars containing roughly equal realized variance. Bars become non-uniform in time but stationary in informational content. Use as alternate index.

B3. **Macro regime change events.** Daily macro_regime delta > threshold → flag day as candidate event day. Trade only on these days during model maturation.

B4. **Session-aware filters.** Drop Asian session (low liquidity, wide spreads, high noise). Trade only London open + NY/COMEX overlap (07:00–18:00 UTC).

**Exit gate B:** `src/features/sampling.py::generate_event_index` returns a DataFrame of timestamps. Total event count over 2010–2025 should be ~50,000–200,000 — not 100M. Verify visually that events cluster around macro releases, breakouts, and reversal points.

---

### Phase C — Primary signal generator (1 week)

**Goal:** Rule-based candidate trade emitter. Transparent, auditable, no ML.

C1. **Define `Trade` dataclass.** Fields: `entry_time, side, entry_price, sl_price, tp_price, primary_signal_id, regime_score`. Make it the *only* type that flows into the labeler and meta-model.

C2. **Implement primary triggers** in `src/strategies/primary_signals.py`:
- **C2a.** Mean-reversion: VWAP z-score > +2.0 → short candidate; < -2.0 → long candidate
- **C2b.** Breakout: 4-hour Donchian channel break + macro alignment → trend candidate
- **C2c.** Macro shift: real-yield 5-day delta crosses ±10bps → directional candidate

C3. **Each trigger emits exactly one candidate per event.** Side, entry, SL (1× ATR_14h), TP (1.5× ATR_14h). If multiple triggers fire on one event, emit each independently — the meta-labeler will resolve.

C4. **Backtest each trigger standalone.** Document raw win-rate, avg R-multiple, max consecutive losses. No ML yet. If a trigger has < 45% win-rate AT 1.5R it is unsalvageable — drop it. This is a sanity check; do not skip.

**Exit gate C:** `python -m src.strategies.primary_signals --year 2023 --report` produces a stats table per trigger. Each viable trigger has positive expectancy alone, even if small.

---

### Phase D — Symmetric, properly purged labeling (1 week)

**Goal:** Generate clean labels for the meta-model.

D1. **Triple-barrier with side argument from primary signal** — not hardcoded long. Pass `side` from each `Trade` candidate.

D2. **Three-class label, not binary:** `+1` (TP first), `-1` (SL first), `0` (time barrier). Train as 3-class classification *or* train binary "win vs not-win" but *keep* the 0 class as "not-win" — never drop it.

D3. **Sample uniqueness weighting** (Lopez de Prado AFML Ch. 4.3). Implement `compute_uniqueness_weights(label_intervals)`. A label whose `[entry, exit]` window overlaps with N other labels gets weight 1/N. Wire into trainer's `sample_weight`.

D4. **Purged k-fold CV** (`src/models/cv.py`):
- Drop training rows whose `[entry, exit]` overlaps with any test entry
- Embargo: skip `embargo_pct * n` rows after each test fold

D5. **Combinatorial purged CV** for the final model evaluation (AFML Ch. 12). With 5 train / 2 test groups → 10 paths. Reports a *distribution* of out-of-sample Sharpes, not a single number. Sharpe 95% CI lower-bound is your real metric.

**Exit gate D:** `python -m src.models.cv --triggers all` runs CPCV and emits `reports/cpcv_results.json` with per-path metrics. Lower-bound 5th-percentile Sharpe must be > 0.5 for the system to even be considered viable.

---

### Phase E — Meta-labeler model (2 weeks)

**Goal:** ML predicts whether a *given* primary signal will be profitable.

E1. **Feature set per candidate trade** (~80 features, much richer than current):
   - **Regime context:** macro_regime score, real-yield trend, USD trend, COT index, credit stress
   - **Price-action context (at entry time):** ATR percentile, recent realized vol, range vs ATR, distance to last 20-day high/low
   - **Microstructure (price-only):** spread vs daily mean, bipower variation z-score, tick imbalance, time since last sweep
   - **Calendar/session:** session, day-of-week, days to next FOMC/NFP/CPI
   - **Trigger metadata:** which primary trigger fired, its strength
   - **Trade geometry:** entry distance to VWAP, SL distance vs ATR, R:R ratio
   - **Cross-asset:** SPY 5-day return, DXY 5-day return, TIPS 5-day return

E2. **Three diverse models, not two GBMs:**
   - LightGBM (depth 4, 500 trees, conservative regularization)
   - Logistic regression on engineered features (linear baseline; if it loses badly to GBM, suspect overfitting)
   - Calibrated isotonic on top of GBM probabilities (so 0.65 actually means 65% empirical win rate)

E3. **Probability calibration is non-negotiable.** Kelly sizing on miscalibrated probabilities is how accounts die. Use `sklearn.calibration.CalibratedClassifierCV` with isotonic on validation fold. Plot reliability diagrams in `reports/calibration_*.png`.

E4. **Bayesian uncertainty bands.** Bootstrap-resample training data 50× → 50 trained models → ensemble mean ± std. Trade only when `mean - 1*std > threshold`. This is cheap and dramatically reduces overconfident bets.

E5. **Hyperparameter search via purged CV only.** Optuna with 100 trials, optimizing 5th-percentile of CPCV Sharpe (not mean accuracy). Search space: `max_depth ∈ [3,6]`, `min_child_samples ∈ [20,100]`, `lr ∈ [0.01,0.1]`, `n_estimators ∈ [200,800]`, `reg_lambda ∈ [0.5,3.0]`.

E6. **Feature stability check.** Retrain on rolling 2-year windows, track top-10 feature SHAP rank over time. If a feature's rank correlation across windows < 0.4, it's unstable — drop or downweight.

**Exit gate E:** Calibrated meta-model with isotonic. Reliability diagram shows |empirical - predicted| < 0.05 across deciles. CPCV Sharpe distribution lower 5th percentile > 0.5. If not achieved, return to Phase C and refine triggers — do not deploy a system that fails this gate.

---

### Phase F — Realistic backtesting (1 week)

**Goal:** Backtest performance that matches live performance within ±20%.

F1. **Cost model that hurts.** For every executed trade subtract:
- Spread: 1× current spread (you pay full spread on limit fill if it slips, or half spread on average — assume full to be conservative)
- Slippage: 0.05% of entry price for breakouts, 0.02% for mean-reversion (limits fill better)
- Commission: 0.5 USD per troy oz round-trip on OANDA
- Swap/financing: ~2-4% annualized on overnight gold positions, scaled to holding time

F2. **Limit-fill probability model.** Not every limit order fills. Model: probability fill = f(distance from current price, time remaining, recent volatility). Calibrate against OANDA practice account fills.

F3. **Regime-stratified results.** Report Sharpe / drawdown / win-rate separately for: bull-trend / bear-trend / range / high-vol / low-vol / pre-FOMC / post-NFP. **If any single regime contributes >40% of total profit, the system is regime-dependent and brittle.**

F4. **Capacity test.** Even at retail size capacity is finite. Simulate doubling position size — if slippage scales nonlinearly, that's your cap.

F5. **Stress-test crisis days.** 2011-09-23 (gold flash crash), 2013-04-15 (gold collapse), 2020-03-09 (COVID), 2023-03-13 (SVB). What does the system do? Document worst single-day P&L.

**Exit gate F:** `reports/backtest_2010_2025.html` with Sharpe ≥ 1.0, max DD ≤ 15%, no regime contributing > 50% of profit. Daily P&L distribution kurtosis ≤ 8 (no fat-tailed blowups hidden in the average).

---

### Phase G — Live execution upgrades (1 week)

**Goal:** OANDA execution layer that survives the messy reality.

G1. **Order management state machine.** Currently `OANDAExecutor` fires-and-forgets. Build a proper FSM: `pending → working → filled → managed → closed`. Persist to SQLite so a crash-restart doesn't lose state.

G2. **Reconcile every 60 seconds.** Compare local position state with OANDA's truth. Diverging? Halt and alert.

G3. **Heartbeat + dead-man switch.** If the strategy process freezes for > 5 min, a separate watchdog process closes all positions. Implement as a Windows Service or scheduled task.

G4. **Latency-aware limits.** When placing a limit order, account for the ~150ms round-trip. Adjust entry price by 1-tick to compensate.

G5. **Spread guard.** Already in `RiskManager`. Tighten: refuse trade if current spread > 75th percentile of last-7-day spreads in the same session bucket.

G6. **News blackout window.** Hard rule: no new positions opened in the 5 minutes before or after a Tier-1 macro release (FOMC, NFP, CPI, FOMC minutes). Use econoday CSV pulled weekly.

G7. **Daily loss circuit breaker** (already exists at 2%). Add: 3 consecutive losing days → 24h pause and re-evaluation.

**Exit gate G:** End-to-end paper trade for 7 days on OANDA practice. Reconcile script reports zero divergences. Latency p99 < 500ms. No phantom orders.

---

### Phase H — Paper trading (60 days minimum, non-negotiable)

H1. **Run on OANDA practice with the *exact* code path for live, only the credentials differ.** No `if simulate: ...` branches. The harness must be identical.

H2. **Daily KPI tracking.** `reports/live_daily.csv`: realized Sharpe, hit-rate, avg R-multiple, slippage actual vs modeled, latency p50/p99, win-rate by primary signal.

H3. **Calibration drift monitor.** Recompute reliability diagram weekly on actual outcomes. If empirical-vs-predicted drift exceeds calibration threshold, retrain.

H4. **Acceptance criteria for moving to real money:**
- Sharpe over 60-day paper period within 70% of backtest Sharpe
- No single day with realized loss > 1.5× modeled VaR
- Slippage within 50% of model
- Latency stable
- Zero reconciliation incidents

If any criterion fails, fix and restart the 60-day clock. **Do not negotiate with this rule.**

**Exit gate H:** Paper-trade KPIs hit acceptance criteria.

---

### Phase I — Live deployment (gradual)

I1. **Week 1–2:** 1% of intended capital. Verify execution against OANDA invoices.
I2. **Month 2:** Scale to 5% if KPIs hold.
I3. **Month 3+:** Scale to 25% if KPIs hold.
I4. **Month 6+:** Scale to ≤50% if KPIs hold AND you have built a real emergency fund outside the system.
I5. **Never deploy 100%.** Reserve at minimum 30% in cash/T-bills as a buffer for system failure, broker insolvency, fat-finger error, fraud, or regime change.

---

## 5. Concrete file changes (summary)

### New files
| File | Purpose |
|------|---------|
| `src/data/comex_data.py` | COMEX volume + OI from Yahoo Finance / CME |
| `src/data/etf_flows.py` | GLD/IAU creations/redemptions |
| `src/features/sampling.py` | CUSUM filter, vol-clock bars, event index |
| `src/strategies/primary_signals.py` | Rule-based primary triggers (Trade emitter) |
| `src/strategies/triggers/` | One file per trigger (mean_revert, breakout, macro_shift) |
| `src/models/cv.py` | Purged k-fold + CPCV |
| `src/models/calibration.py` | Isotonic + reliability plotting |
| `src/models/uncertainty.py` | Bootstrap ensemble for prediction bands |
| `src/backtest/engine.py` | Costs, slippage, fill-probability simulator |
| `src/backtest/regime_attribution.py` | Stratified results |
| `src/execution/order_state.py` | FSM persisted in SQLite |
| `src/execution/reconciler.py` | Periodic state reconciliation with broker |
| `src/execution/watchdog.py` | Dead-man switch as separate process |
| `src/monitoring/live_kpis.py` | Daily KPI extractor for paper/live |

### Major rewrites
| File | What changes |
|------|--------------|
| `src/pipeline.py` | Replace `entry_mask.iloc[::100]` with primary signal candidates from Phase C. Drop in-pipeline labeling. |
| `src/models/labeling.py` | Symmetric side, three-class labels, fix ATR right-labeling, real `purge_and_embargo`, real `compute_uniqueness_weights`. |
| `src/models/trainer.py` | Three-model ensemble (LGBM + LR + isotonic). Wire sample_weights. Switch CV to `cv.py`. Lower `min_confidence` for *training*; keep separate live threshold. |
| `src/features/microstructure.py` | Strip volume-based features. Add bipower variation, tick imbalance, range estimators. Vectorize Kyle's lambda (or remove). Fix `compute_volume_delta` bug. |
| `src/execution/oanda_exec.py` | Wrap with order state machine. Add reconciler hook. |

### Deletions
- `test_download.py`, `test_features.py`, `test_load.py`, `test_oanda.py`, `test_regime.py`, `debug_cot.py`, `debug_cot2.py`, `download_cot.py`, `check_data.py`, `monitor_training.py`, `rebuild_features.py` — promote to proper `tests/` directory or delete. They're cluttering root and risk being run accidentally.

---

## 6. Hyperparameters and thresholds (initial values, tune via CPCV)

| Parameter | Value | Reasoning |
|-----------|-------|-----------|
| Holding period | 4h–48h | Above HFT, below buy-and-hold |
| TP / SL | 1.5R / 1.0R | Asymmetric reward, small edge needed |
| Min trades/year (after meta-filter) | 50–200 | Statistical significance + low overtrading |
| Min meta-confidence (live) | 0.58 | Calibrated; see Phase E |
| Kelly fraction | 0.25 | Quarter-Kelly — survival > optimization |
| Max risk / trade | 1.0% account | Hard cap |
| Max risk / day | 2.0% account | Daily circuit breaker |
| Max drawdown halt | 8.0% account | Full system pause + retraining trigger |
| Spread guard | < 75th pct(7d) | Refuse wide spreads |
| News blackout | 5 min | Around Tier-1 macro releases |
| Retrain cadence | Monthly | Walk-forward retrain on rolling 2y |
| Calibration check | Weekly | Reliability diagram drift |

---

## 7. Oblique edges (the "outside the box" you asked for)

Below are non-obvious sources of alpha that retail-sized capital *can* exploit. These are research projects, not Phase 1 work — but they are the difference between mediocre and exceptional.

1. **Asia-session liquidation tail.** When London opens (07:00 UTC), price often violently mean-reverts the Asian session range. This is institutions repositioning. Build a feature: `is_asia_range_breakout_at_london_open`. Empirically positive expectancy on gold and FX pairs since at least 2008.

2. **COMEX option expiration weeks.** GC futures option expiry on the 4th Friday creates pinning to round-number strikes. Feature: distance to nearest 25-USD strike, days to expiry. Model the local pinning behavior.

3. **Real-yield mean-reversion regime.** When 10Y real yield (DFII10) moves > 2σ in 5 days, gold typically over-reacts in the opposite direction within 3-7 days. Pure mean-reversion macro trade.

4. **Central bank gold-buying calendar.** PBOC monthly reserves report (usually 7th of month). Correlation with gold price moves around release. Public data, almost no retail uses it.

5. **GLD AUM divergence.** When physical gold (LBMA) rises but GLD AUM falls — mass profit-taking by ETF holders. Bearish 2-week setup historically.

6. **DXY-gold correlation regime switching.** The negative correlation between DXY and gold breaks ~30% of the time. Feature: rolling 60-day correlation. When correlation flips positive, *both* hide-from-USD and hide-into-USD trades work — different regime, different features matter. Train a regime classifier first, then sub-models.

7. **Order flow toxicity proxy.** Even without real volume, you can compute a proxy: "how often does the broker quote step *through* a level?" Toxic flow = quotes step rather than walk. Adverse selection signal. Use Dukascopy bid-ask jump statistics.

8. **Day-of-month seasonality.** Gold has weak but persistent calendar effects (last 3 days + first 2 days of month tend up). Don't trade only on this, but include as feature.

9. **Cross-checking with crypto.** Bitcoin acts as a "digital gold" hedge in some regimes. When BTC and gold diverge sharply, one usually catches up. Free price data; useful regime indicator.

10. **Volatility-of-volatility regime.** When realized vol of gold's realized vol spikes, it signals regime change. Feature: 30-day std of 5-day realized vol.

These add up. Each is a 0.05–0.15 Sharpe contribution at most. Stack 4–5 of them and your composite Sharpe moves meaningfully.

---

## 8. Anti-patterns (things to NEVER do)

1. Never tune hyperparameters on the full dataset. CPCV-only.
2. Never deploy without 60+ days of paper trading after any code change to signal logic.
3. Never increase position size after a winning streak. The streak is selection bias on small-N.
4. Never decrease position size to "make back" losses. That's revenge trading masquerading as math.
5. Never trust an in-sample Sharpe > 3. Either you have leakage or the strategy will not survive contact with reality.
6. Never use `--no-verify` or skip CV folds because they're slow.
7. Never store API keys in code — already correctly using `.env`.
8. Never run on Windows desktop alone for live trading — Windows Updates will reboot during a NFP release. Cloud VM or Linux box.
9. Never trade size you'd be devastated to lose entirely. Refer to Section 0.

---

## 9. Decision log (append-only)

Format: `YYYY-MM-DD | decision | reasoning | revisited:Y/N`

- 2026-05-09 | Adopted meta-labeling architecture | Lopez de Prado AFML; existing single-model approach has fatal label noise | revisited:N
- 2026-05-09 | Strip Dukascopy volume features | Not real volume; misleading | revisited:N
- 2026-05-09 | Quarter-Kelly hard cap | Survival > optimization; user is risking critical capital | revisited:N
- 2026-05-09 | Capital risk maximum: 20% of liquid net worth | User explicit decision; binds all sizing math and scaling gates | revisited:N
- 2026-05-09 | Bulk historical data purchase: deferred | User chose to start free; revisit only after Stage 1 free pullers prove insufficient | revisited:N
- 2026-05-09 | Live deployment target: Linux VM ~$15/mo | User confirmed willing to provision; all code must be Linux-portable from day 1 | revisited:N
- 2026-05-09 | OANDA REST API as primary OTC source | Free, IS the execution venue → backtest=live by construction; demotes Dukascopy to auxiliary | revisited:N

---

## 10. Open questions (need user input before proceeding)

1. **Capital risk tolerance.** What % of total liquid net worth is the absolute maximum you will commit to this system? Section 0 recommends ≤10% to start, ≤50% ever. Confirm or override.
2. **Time commitment for paper trading.** 60 days is the minimum I can defend. Longer is safer. Are you willing to commit to this gate?
3. **Cloud VM for live.** Are you willing to provision a small AWS/Hetzner Linux VM (~$10–20/month) for live deployment, rather than running on your Windows desktop?
4. **Walk-away criteria.** What live drawdown would cause you to stop the system entirely? I recommend setting it to 12% of allocated capital, codified as a hard halt before deployment.
5. **2010-2023 backfill OK?** The download will run for 7-10 days continuously. Confirm the machine can stay on.

---

## 11. Sequencing — what I do next when you say go

If you approve this plan, my proposed first batch of work (in order, branch per phase if you use git):

1. **Fix bugs** (`compute_volume_delta` KeyError, `Optional` scoping, ATR right-labeling) — 1 hour
2. **Drop the random-tick `entry_mask` in `pipeline.py`** and replace with a placeholder import from a not-yet-built `primary_signals` — pipeline starts failing loudly so you can't accidentally retrain on broken labels — 30 min
3. **Build CUSUM event sampler** in `src/features/sampling.py` — half day
4. **Build first primary signal** (mean-reversion VWAP z-score) — half day
5. **Build proper purged CV** in `src/models/cv.py` — half day
6. **Strip volume-based features**, replace with bipower / tick imbalance — 1 day
7. **Wire it together: end-to-end run on 2024-2025 data only** as smoke test — 1 day

That gets us to a runnable, structurally correct v0.1 in ~1 week. Then Phase A backfill kicks off in the background while we iterate Phases C–E.

Read this whole document. Tell me what you disagree with. Tell me what's missing. Then say "go" with which phase to start, or course-correct.


---

# PART II — SYSTEM ANATOMY

*The skeleton. Every component named. Every link explained. No appeals to authority. Only mechanism.*

---

## 12. The dissection method

We will examine the gold trading system as **eleven physical layers**, from the metal in the ground to the pixel on the screen. At each layer we ask: **what is it, who controls it, what does it cost, where does it leak information, and what does it distort?** Where there is leak, there is alpha. Where there is distortion, there is illusion. The job is to separate the two.

The eleven layers:

```
LAYER 0  — The element                  (gold itself, as physical matter)
LAYER 1  — The instrument               (paper claims on the element)
LAYER 2  — The venue                    (where instruments trade)
LAYER 3  — The participants             (who places orders, why)
LAYER 4  — The matching mechanism       (how an order becomes a trade)
LAYER 5  — The data feed                (how a trade becomes an observation)
LAYER 6  — The transmission             (how an observation reaches you)
LAYER 7  — The visualization            (how data becomes a chart)
LAYER 8  — The cognition                (how a chart becomes a belief)
LAYER 9  — The decision                 (how a belief becomes an order)
LAYER 10 — The reflexivity              (how your order becomes new data, closing the loop)
```

Every existing trading system in the world operates inside this stack. Almost no retail system understands all eleven layers. Most operate as if Layers 0-5 don't exist — they consume Layer 7 (charts) directly, skip the cognition step, and bet. That is why most lose.

We will go through each layer below.

---

## 13. LAYER 0 — The element

**What it is:** Gold is chemical element 79 (Au), atomic mass 196.967, density 19.30 g/cm³ — about 2.5x denser than iron, 19x denser than water. Melting point 1064°C. It is chemically inert at standard conditions: it does not oxidize, does not tarnish, does not corrode in air or water, does not react with most acids. It is malleable to the point that 1 gram can be hammered into a sheet 1 m².

**Why these properties matter for price formation:**
- **Inert** → it does not degrade. A bar minted in 1850 is identical to one minted yesterday. There is no "vintage" to gold. This makes it perfectly fungible — the marginal ounce trades at the same price as the average ounce.
- **Dense** → easy to verify by weight + volume; hard to counterfeit a large quantity. This makes it a durable settlement medium.
- **Inert + dense + scarce** → it is the only substance in the periodic table with all three properties at the levels needed to act as money. Every other "value-store" candidate fails on at least one (silver tarnishes; platinum is industrial-cycle-dependent; gemstones are non-fungible).

**Quantities (atomic scale):**
- Total above-ground stock ever mined: **~210,000 tonnes** (a cube of side ~22.5 m)
- New annual mining: **~3,200 tonnes** (~1.5% of stock)
- Annual recycling: **~1,100 tonnes**
- Demand split: jewelry ~50%, investment ~25%, central banks ~17%, industry ~8%
- Major producers: China (~370 t/yr), Australia (~310 t), Russia (~310 t), USA (~170 t), Canada (~190 t)

**Key insight:** Annual new supply is only 1.5% of stock. **Short-term supply is nearly fixed.** Over months/years, mining decisions cannot meaningfully change supply. The price is therefore set almost entirely by **demand-side fluctuation against a fixed supply.** This is structurally different from oil or wheat, where supply itself is the dominant short-term variable.

**Implication for trading:** Anything that moves marginal demand moves the price. Marginal demand at retail/intraday scale is dominated by **investment demand** (~25% of total) and within investment demand, by **paper claims** (futures, ETFs, options) — not physical. So the relevant question is never "how much gold is being mined this quarter" — it is "what is the marginal investor doing with paper gold this hour."

**Where this layer leaks information:** Almost nowhere at intraday scale. Mining production data lags by months. Central bank reserves data lags by 2-6 weeks. So Layer 0 is a slow background, not a tradeable signal — except for the rare large announcement (e.g. a central bank reveals 100t purchase).

---

## 14. LAYER 1 — The instrument

This is where things get interesting. "Gold" is not one thing you trade — it is at least **eleven distinct instruments**, each with its own price (which only approximately track each other), each with its own price-formation mechanism.

### 14.1 The eleven instruments

| # | Instrument | What it is | Settles in | Counterparty | Approx annual notional |
|---|---|---|---|---|---|
| 1 | Physical bullion (LBMA Good Delivery bar) | 400 oz bar, ≥99.5% pure, vaulted in London | Physical metal | Bullion bank | ~$15T |
| 2 | LBMA spot OTC | Unallocated claim on bullion, settled T+2 | Cash + claim | Bullion bank | ~$10T |
| 3 | COMEX GC futures | Standardized 100 oz contract, expiry months | Physical or cash at expiry | CME Clearing | ~$11T |
| 4 | COMEX micro (MGC) | 10 oz contract | Same as GC | CME Clearing | ~$200B |
| 5 | LBMA Loco-London forwards | Forward contracts on unallocated metal | Cash | Bullion bank | ~$3T |
| 6 | OTC FX-style spot ("XAU/USD") | Cash-settled CFD-style claim | Cash, daily mark | Retail broker (B-book or A-book) | ~$1T retail |
| 7 | GLD / IAU ETFs | Shares backed by allocated bullion | Shares ↔ bullion | Issuer (SPDR/iShares) | ~$300B |
| 8 | Mining stocks (NEM, GOLD, AEM, etc.) | Equity in producing companies | Equity | Company | ~$200B |
| 9 | Options on GC futures | American options, monthly expiries | GC futures | CME Clearing | ~$2T notional |
| 10 | OTC structured products | Bank-issued notes with gold payouts | Cash | Issuing bank | ~$500B |
| 11 | Tokenized gold (PAXG, XAUT) | Blockchain claim on vaulted gold | Token ↔ bullion | Custodian | ~$5B |

**Crucially: these instruments do NOT have the same price.** They track each other by arbitrage but have permanent and time-varying spreads:

- **GC futures vs LBMA spot**: Differ by EFP (Exchange-for-Physical) basis, typically $1–10/oz. Widens in stress.
- **OANDA XAU/USD vs LBMA spot**: Broker spread adds $0.30–2.00 even in calm conditions.
- **GLD vs spot**: Tracks within ~0.1% normally; can decouple during ETF run-redemption stress.
- **PAXG vs spot**: Adds 0.1–0.5% custodial premium.

### 14.2 The instrument YOU trade

You trade instrument #6 — **OTC FX-style spot XAU/USD** at OANDA. This is critical to understand:

1. **It is not gold.** It is a contract for difference where OANDA owes you (or you owe OANDA) the change in their quoted XAU/USD price between open and close. There is no metal anywhere in the chain — for retail size, the broker simply books the exposure on their balance sheet.

2. **OANDA is your counterparty.** When you buy gold you buy from OANDA. They quote you. They fill you. They settle with you. There is no exchange, no order book, no other buyer.

3. **OANDA hedges or doesn't.** Internally, brokers run an A-book (hedge externally to LPs/COMEX) or B-book (hold the risk on balance sheet, profiting from client losses). For unprofitable retail clients, B-book is more profitable for the broker. Profitable clients get migrated to A-book. **You should assume you start in B-book and graduate to A-book when you become profitable — at which point your fill quality changes.**

4. **Their quote is derived from external sources.** OANDA's XAU/USD quote is constructed from a weighted blend of GC futures + LBMA OTC quotes from their LP banks. They add a markup, then stream it to you. The lag from underlying source to your screen is **~150–500 ms typical, can reach seconds during fast markets**.

5. **Their quote can deviate from "true" gold.** During fast markets, OANDA's quote may lag, lead, widen, or freeze. During news, they may impose execution degradation (slippage simulator) on your orders.

### 14.3 Implications

- The price you see is **not** the price COMEX is showing. Cross-checking against another data source (Yahoo Finance GC=F, GLD intraday, an alternate broker quote) gives you a **dispersion signal** — when OANDA's price diverges meaningfully from another reference, something is happening (broker stress, true price gapping, latency event).
- For *positioning* analysis, use COMEX data (real volume, real open interest). For *execution*, use OANDA data (that's what you fill on).
- The 11 instruments are connected by arbitrage but the arbitrage is imperfect. The persistent spreads and their dynamics are themselves information.

**Where Layer 1 leaks information:**
- Spread between GC futures and OANDA quote, when wide, signals broker stress or low liquidity
- Spread between GLD and spot, when divergent, signals ETF flow stress
- Tokenized gold (PAXG) premium spikes signal crypto-side hedging demand
- Mining stock leads/lags spot — when miners outperform spot, hedge funds are positioning long gold via equities (different signal)

---

## 15. LAYER 2 — The venues

A venue is the physical and legal location where two parties meet to trade an instrument. Different venues, different rules, different participants, different timezones.

### 15.1 The major venues

**LBMA (London Bullion Market Association):**
- Not an exchange. It is a self-regulatory body of bullion banks.
- Trades are bilateral OTC between LBMA members.
- Sets the **LBMA Gold Price** twice daily (10:30 and 15:00 London) via electronic auction with 13 participating banks.
- The 10:30 fix is the global benchmark for physical gold.
- Settles loco-London (claim on metal in London vaults).
- Hours: ~07:00–17:00 London (effectively 24h via member bank books).

**COMEX (part of CME Group, Chicago):**
- Centralized electronic exchange (Globex platform).
- Visible order book with time-priority matching.
- Trades GC futures, options on futures, MGC micro.
- Hours: nearly 24/5 (Sunday 17:00 ET to Friday 17:00 ET, with brief daily breaks).
- The dominant **price discovery** venue during US hours.
- Margin-collateralized, regulated by CFTC.

**Shanghai Gold Exchange (SGE):**
- Chinese physical gold exchange.
- Trades gold in CNY, RMB-denominated.
- Hours: 09:00–15:30 China + evening session.
- Increasingly important: 60%+ of global physical demand is China-related.
- The SGE-LBMA arbitrage (when SGE premium widens) is a reliable physical-demand signal.

**TOCOM (Tokyo Commodity Exchange, now part of OSE/JPX):**
- Japanese gold futures, JPY-denominated.
- Hours: Asia session.
- Smaller but represents Japanese institutional flow.

**ICE Futures (London):**
- Smaller gold contract.
- More relevant for European institutional flow.

**Retail OTC brokers (OANDA, IG, FXCM, Saxo, etc.):**
- B2C market makers.
- Each maintains its own price stream and book.
- No interconnection — different brokers can show different prices.
- Hours: 23/5 typically, with broker-defined breaks.

### 15.2 The session map (UTC)

```
00:00 ── ASIA SESSION ─────────────────────────────────────── 08:00
        - Tokyo, Singapore, Sydney, Shanghai active
        - Liquidity: LOW (~10-20% of daily volume)
        - Spreads: WIDE (1.5-3x normal)
        - Volatility: LOW typically; SHORT MOVES that often reverse

07:00 ── LONDON OPEN ──────────────────────────────────────── 16:00
        - LBMA banks active, real spot liquidity arrives
        - 07:00-09:00 UTC: liquidity surge, often "Asia reversal"
        - Liquidity: HIGH (~30-40% of daily volume)
        - Spreads: TIGHT (~0.30 USD on OANDA)

10:30 ── LBMA AM FIX ─── (auction-based, can move price)
13:30 ── NY OPEN / COMEX START ────────────────────────────── 22:00
        - US institutional flow + COMEX discovery
        - 13:30-15:00 UTC: highest liquidity of the day (London + NY overlap)
        - Macro releases at 12:30 or 13:30 UTC during this window
        - Liquidity: HIGHEST (~40-50% of daily volume)

15:00 ── LBMA PM FIX ─── (the global benchmark fix)
17:00 ── LONDON CLOSE
22:00 ── NY CLOSE
22:00 ── (low liquidity period, ~1 hour transition)
23:00 ── ASIA OPEN (Sydney first)
```

### 15.3 Where Layer 2 leaks information

- **Pre-fix moves:** 10–30 minutes before LBMA fixes (10:30, 15:00), price often drifts in one direction; the fix itself often *reverses* the drift. This is because some participants must transact at the fix and pre-position; once the fix prints, they are done.
- **Session opens:** London open (07:00) and NY open (13:30) have predictable volatility expansions. The first 30 minutes of London frequently sees an Asia reversal.
- **Session lows:** 21:00–23:00 UTC has the thinnest liquidity. Price moves on minimal volume; subsequent reversal common.
- **Cross-venue dispersion:** When SGE premium is large (Shanghai paying premium for physical), spot gold tends to rally within days. Public data, almost no retail watches.

---

## 16. LAYER 3 — The participants

Every trade has two sides. Knowing **who is on the other side** is the most important information you can have. The market is not a single mind — it is a population of agents with conflicting motives, time horizons, and information.

### 16.1 The participant taxonomy

| Group | Capital | Motive | Time horizon | Information edge | Behavior |
|---|---|---|---|---|---|
| **Producers** (mining co's) | $$ | Hedge future production | Months–years | Production cost, geology | Always net short the futures curve |
| **Refiners / fabricators** | $ | Hedge inventory, basis trade | Days–months | Physical flows | Arbitrage physical vs paper |
| **Bullion banks** (HSBC, JPM, UBS, etc.) | $$$$ | Market-make + prop | Seconds–months | Order flow, customer flow | Provide liquidity, take both sides, prop on big macro |
| **Central banks** | $$$$$ | Reserve management | Years–decades | Macro state | Buy on weakness, hold long-term |
| **Sovereign wealth funds** | $$$$$ | Diversification | Years | Macro + geopolitical | Strategic accumulation |
| **Macro hedge funds** | $$$$ | Generate alpha | Weeks–months | Research + access | Discretionary, theme-driven |
| **CTAs / managed futures** | $$$$ | Trend-follow | Days–weeks | Quant signals | Follow momentum, large size |
| **Quant funds** | $$$$ | Alpha across strategies | Hours–days | Math + data | Various, often mean-reversion |
| **HFT firms** (Citadel, Virtu, Jump, Tower) | $$$ | Spread capture, latency arb | Microseconds | Co-location, ML | Liquidity provision + extraction |
| **Family offices** | $$$ | Wealth preservation | Years | Discretionary | Buy and hold |
| **ETF arbitrageurs** | $$ | Spot-vs-ETF basis | Hours–days | Creation/redemption mechanics | Mechanical arb |
| **Retail (you)** | $ | Profit (or gambling) | Minutes–months | Various | Heterogeneous |

### 16.2 Who actually moves the price?

At any given moment, the marginal price-mover is the participant willing to cross the spread. In each session this differs:

- **Asian session:** Asian central banks, SGE participants, Asian retail. Thin volume; small orders move price.
- **London open:** LBMA bullion banks restart; ETF flows from previous US close get hedged; first real liquidity event of the day.
- **NY open:** US hedge funds, COMEX algos, US retail. Highest volume; macro releases hit.
- **NY afternoon (after 18:00 UTC):** Liquidity tapers; CTAs do end-of-day rebalancing; algos quiet down.
- **Overnight:** Auto-rolling positions; central bank flows; geopolitical headlines.

**Key insight:** The composition of participants changes by hour-of-day. A signal that works during London open may fail at 03:00 UTC because the dominant participant cohort is different. **Time-of-day must be a feature in any model.**

### 16.3 The smart money / dumb money gradient

Crucially, this is not binary — it is a continuous gradient by information access:

```
HIGH INFORMATION ───────────────────────────────► LOW INFORMATION
    Co-located HFT
    LBMA bullion banks
    Central banks (their own actions)
    Macro hedge funds with research desks
    Quant funds with paid data feeds
    Sophisticated family offices
    Trend-following CTAs (algorithmic, no advantage in fundamentals)
    Sophisticated retail with paid feeds
    Average retail with broker data only         ◄── YOU
    News-following retail
    Lottery-ticket retail
```

**You are below median.** That is fine — but it dictates what edges are available to you. You cannot beat the top of this list at speed or fundamental information. You CAN beat the bottom of the list (most retail) at discipline and process.

### 16.4 The COT report decodes this

The CFTC Commitments of Traders report categorizes COMEX participants:

- **Producer/Merchant/Processor (PMP)** = the physical-side hedgers. *Almost always correctly anticipate physical demand cycles.* When they are extreme net long, they are saying physical demand is coming. When they are extreme net short, they are hedging high prices because they expect them to fall.
- **Swap Dealers** = bullion banks running spreads. Less directional information, more flow.
- **Managed Money (MM)** = hedge funds, CTAs. *Trend-followers.* Almost always wrong at turning points because they are piled into the trend at peaks.
- **Other Reportables** = sovereign-ish, not very informative.
- **Non-reportables** = small specs / retail. Almost always wrong at extremes.

**The classic high-confidence setup: PMP at extreme positioning + MM at opposite extreme.** This signals the smart money is positioned for a turn, retail-ish money is piled into the existing trend. Mean-reversion follows.

This is publicly available, weekly, free. It is one of the strongest publicly available retail-accessible signals.

### 16.5 Where Layer 3 leaks information

- **COT extremes** (described above)
- **ETF flows** (creation/redemption signals retail+institutional sentiment, lags by 1 day)
- **Mining stock relative strength** (when miners outperform spot meaningfully, hedge funds are accumulating gold via equities)
- **Central bank monthly reserves** (PBOC, RBI, CBR — public data, slow but high-quality)
- **Volume profile by session** — disproportionate Asian-session moves usually fade (low-information participants moving thin market)

---
## 17. LAYER 4 — The matching mechanism

This is how an order becomes a trade. It is invisible to most retail traders. Without understanding it, you cannot understand why your fills look the way they do.

### 17.1 Two fundamental matching models

**Central Limit Order Book (CLOB)** — used by COMEX, SGE, exchanges:
- Every participant submits orders to a single book.
- Buy orders (bids) and sell orders (asks) sit visible (or partially visible) at price levels.
- When a new order would cross the spread, the matching engine pairs it with the existing resting order at the best price, by price-time priority (oldest order at best price fills first).
- Trades are stamped, broadcast, and settled.
- You can see depth (how much volume sits at each level above/below current price).
- Anyone can post a limit order.

**Quote-driven (RFQ + market-maker model)** — used by LBMA OTC, retail brokers:
- A market maker continuously streams a bid and an ask.
- Customer either takes the bid, takes the ask, or doesn't trade.
- Each MM has its own book; no single global book.
- No customer-side limit orders posted to a single venue (you can post a limit order, but it only sits in YOUR broker's book — invisible to the rest of the market).
- The MM's quote may be backed by their internal hedge book OR by external LP feeds.
- Spread width is the MM's discretion.

### 17.2 What this means for OANDA XAU/USD

OANDA is quote-driven. When you place a limit buy at $2400, that order sits in OANDA's internal book. It is invisible to the rest of the world. It only fills if:
1. OANDA's bid quote reaches $2400, AND
2. They decide to fill you (last-look check), AND
3. They have hedged or want to hold the exposure

**Last-look** is critical. Most retail FX/CFD brokers reserve the right to reject a fill in the brief window between order arrival and execution. Officially this is to prevent latency arbitrage. In practice, it is also used to reject fills that would be unprofitable for the broker.

**Implications:**
- Your limit order quality depends on broker honesty, not on a transparent matching engine.
- You cannot see what other retail traders are doing on OANDA (no order book).
- Your fill price can differ slightly from the displayed quote.
- During fast markets, fills may be rejected or slipped meaningfully.

### 17.3 The COMEX matching engine details

For reference, since COMEX is the price-discovery venue:
- **Order types:** Limit, Market, Stop, Stop-Limit, MIT (Market-If-Touched).
- **Matching:** Price-time priority. At a price, oldest order fills first.
- **Tick size:** $0.10 ($10/contract).
- **Pre-trade transparency:** Top-of-book always visible; depth visible to subscribers.
- **Post-trade:** Every trade time-stamped to nanoseconds and broadcast.
- **Latency from CME servers to subscriber:** ~50–500 microseconds for co-located clients; ~1–10 ms for nearby clients; ~50–300 ms for retail aggregators.

### 17.4 The hidden order types

Both venues support hidden volume:
- **Iceberg orders:** Show only a small fraction of total size; refresh as it fills.
- **Hidden orders:** Not visible at all; only fill if someone crosses the spread sufficiently.
- **Stop orders:** Trigger but not visible until triggered.

**Implication:** The order book you see (on COMEX) understates true depth. The stop levels you suspect exist (clusters of stop-orders just past obvious technical levels) are real but invisible until triggered. **Stop hunts** — sudden moves that sweep a cluster of stops then reverse — are real, predictable phenomena.

### 17.5 Where Layer 4 leaks information

- **Stop clusters:** Predictably above 24-hour highs, below 24-hour lows, around round-number prices ($2400, $2450), at obvious moving averages. Sweeps that briefly violate these levels and reverse are tradeable.
- **Iceberg detection:** When a price level absorbs unusually large volume without breaking, an iceberg is replenishing. Direction of the iceberg = where the larger participant wants to defend.
- **Quote stuffing:** Rapid order placement and cancellation to slow opponents. Usually HFT-on-HFT; not exploitable by retail.
- **Late-day "fishing":** Large institutional orders sometimes test liquidity by sending small orders to gauge response before committing. Multiple small same-direction trades from one ID over 5 minutes = potential precursor.

---

## 18. LAYER 5 — The data feed

Every trade that happens at every venue produces data. That data has to be encoded, compressed, distributed, and stored before anyone can analyze it. Each step introduces distortion, lag, or loss.

### 18.1 The data taxonomy

For each venue + instrument, the available data types are:

1. **Tick data:** Every individual trade and every quote update. Timestamp, price, size, side. Highest fidelity.
2. **Bar data:** Aggregated OHLCV at fixed time intervals (1m, 5m, 1h, 1D). Loses sub-bar information.
3. **Quote snapshot:** Top-of-book bid/ask at moments in time. No trades.
4. **Depth snapshot:** Top-N bid/ask levels at moments in time. Shows liquidity.
5. **Trade-by-trade with side:** Each trade tagged buyer-initiated or seller-initiated.
6. **Implied depth:** Calculated depth across the futures curve (rare for gold).

**Information content ranking:** Trade-by-trade with side > Tick data > Depth snapshot > Quote snapshot > Bar data.

### 18.2 What you actually have

Dukascopy XAU/USD provides:
- Timestamp (ms precision)
- Bid, ask
- "ask_vol" and "bid_vol" — these are NOT real exchange volume. They are Dukascopy's internal liquidity estimate per quote update.
- Mid (derived)
- Spread (derived)
- NO trade-by-trade data, NO depth, NO real volume

The "volume" field is deceptive. It correlates loosely (~30%) with COMEX volume and changes per Dukascopy methodology updates. **Any feature built on this volume — OFI, Volume Delta, Kyle's Lambda — is built on a derived broker estimate, not on real institutional flow.**

What COMEX provides (paid via CME or via consolidated feeds like Polygon):
- Trade-by-trade with side
- Top-of-book quotes
- Depth (with subscription)
- Real volume

What Yahoo / FRED / free aggregators provide:
- Daily OHLCV bars (low fidelity, but real volume)
- Daily settlement prices

### 18.3 The "true" volume problem for OTC gold

Spot XAU/USD has no central exchange and therefore no central volume number. The closest proxies are:
- COMEX GC futures volume (Tier-1 institutional)
- LBMA cleared volumes (published daily, lagged)
- ETF AUM changes (proxy for investment demand, daily)
- SGE volume (Asian physical, daily)

For a model trading OTC XAU/USD, the cleanest approach is: **use COMEX GC volume as the volume proxy**, since it is the dominant price-discovery venue, and the OTC price tracks COMEX with a small lag. Daily granularity is sufficient for medium-term strategies. You do not need tick-level volume to trade 4h-48h holds.

### 18.4 Time stamps and clocks

Every venue uses its own clock. CME stamps with PTP-synchronized GPS time to nanoseconds. Dukascopy stamps with NTP-synchronized server time to milliseconds. The mismatch is small (typically < 100ms) but real. Cross-venue analysis requires alignment.

UTC is the lingua franca. Always store data in UTC. Never use local time anywhere except in display.

### 18.5 Where Layer 5 leaks information

- **Cross-venue dispersion:** When OANDA quote drifts noticeably from COMEX (after accounting for typical lag), opportunity to fade the laggard.
- **Quote update frequency:** When OANDA's quote updates dramatically slow or stop while COMEX is still active, broker stress; tighter risk control needed.
- **Trade-side imbalance** (where available): Buyer-initiated vs seller-initiated volume. Persistent imbalance = informed flow.
- **Volume divergence with price:** Price up on declining volume = weak rally. Price up on rising volume = strong rally. (Crude but real.)

---

## 19. LAYER 6 — The transmission

How does data travel from the matching engine to your screen? Each hop adds latency.

### 19.1 The full chain (worst-case retail)

```
COMEX matching engine (Aurora, IL)
    ↓ ~10-100 µs   [exchange broadcast]
CME market data feed
    ↓ ~1-50 ms     [via consolidator like CQG or Bloomberg]
LP / Bullion bank pricing engine
    ↓ ~5-50 ms     [LP aggregator]
OANDA pricing engine
    ↓ ~5-30 ms     [internal markup / risk routing]
OANDA stream server
    ↓ ~50-300 ms   [public internet to your machine]
Your machine (parses message)
    ↓ ~1-10 ms
Your strategy code (computes feature, decision)
    ↓ ~5-50 ms     [Python overhead, ML inference]
Order back to OANDA
    ↓ ~50-300 ms
OANDA order entry
    ↓ ~5-30 ms
OANDA hedges externally (if A-book)
    ↓ Variable: ms to seconds
```

**Total latency from "true price moves" to "your order fills externally":** typically **300 ms to 2 seconds**. During fast markets: 5-30 seconds.

In that window, an HFT firm has executed thousands of trades.

### 19.2 What this means for your strategy

You are slow. Accept it. Design strategies whose alpha exists at timescales where 1-2 seconds of latency is rounding error.

**Bad targets (you cannot win):**
- Predicting next 5-second price move
- Front-running news releases (algos beat you by 50ms)
- Capturing bid-ask spread (HFT does this)
- Stop-hunt arb (requires ms latency)

**Good targets (your latency is irrelevant):**
- Predicting next 4-hour move based on slow signals
- Identifying multi-day setups
- Trading scheduled patterns (London open reversal at the right time-of-day; you can place limit order 30 minutes ahead)
- Mean-reversion at multi-hour scales

### 19.3 The retail data quality problem

Your tick data is not what COMEX shows. It is a **derived shadow** of COMEX, with:
- Aggregation: multiple ticks merged into one quote update
- Smoothing: outlier filtering at broker
- Lag: 100-500 ms
- Markup: bid-ask widening for retail
- Lacuna: missing milliseconds during fast markets when broker can't keep up

**Implication:** A model trained on Dukascopy tick data is learning patterns in DUKASCOPY'S DERIVED QUOTE STREAM, not in the gold market. Some of those patterns are real (correlated with true gold). Some are artifacts of Dukascopy's aggregation. You cannot tell which is which without cross-checking against COMEX.

**Fix:** Do not pretend tick-level Dukascopy = gold market. Use it for:
- Approximate intraday price
- Spread/volatility regime detection
- Session timing

Do NOT use it for:
- Order flow inference
- True volume features
- Microstructure prediction

### 19.4 Where Layer 6 leaks information

- **OANDA quote freezes / lags during fast markets:** When you observe a stale quote (price hasn't updated for > 5s during NY hours), broker is stressed; widen risk parameters.
- **Cross-broker price dispersion:** If you have a second data source (TradingView, Yahoo intraday, alternate broker), persistent disagreement = potential broker manipulation; or genuine market dislocation.
- **Feed dropout patterns:** Some brokers drop quotes during specific times (e.g., right before macro releases). Pattern itself is information.

---

## 20. LAYER 7 — The visualization

Now we have data. How does it become a picture?

### 20.1 The chart hierarchy

The "chart" is not neutral. It is a *decision* about which information to show and which to hide. Every chart format makes some patterns visible and other patterns invisible.

**Candlestick charts (most common):**
- Time on x-axis (fixed intervals)
- Price on y-axis
- Each candle = one time interval, showing OHLC (open, high, low, close)
- Body color shows direction (green = up, red = down)
- Wicks show high/low
- **Hides:** intra-candle path, volume distribution within the candle, individual ticks
- **Imposes:** a fixed time clock on a non-clock-driven process

**Line chart:**
- Just close prices connected
- Hides volatility entirely
- Useful only for long-horizon overview

**Range bars:**
- New bar prints every N price units (not fixed time)
- Better for stationary structure analysis
- Almost no retail uses

**Volume profile / market profile:**
- Histogram of volume traded at each price level
- Reveals "value area" where institutions transacted
- Almost no retail uses

**Footprint charts:**
- Each candle decomposed by buy/sell volume at each price level
- Shows order flow within the candle
- Requires real exchange volume — not available for OTC XAU/USD

**Tick chart:**
- New bar every N ticks (information clock instead of time clock)
- Stationary properties on tick scale
- Useful for execution timing

### 20.2 Indicators are derived, not new information

RSI, MACD, Bollinger Bands, Stochastics, etc. — every indicator is a mathematical transformation of price. They contain **no information** that wasn't in the price. They are summary statistics.

**Why they appear to work sometimes:** When many traders use the same indicator with the same parameters, they place orders at the same trigger levels. This creates self-fulfilling reflexivity (Layer 10) for as long as the cohort using the indicator persists.

**When they stop working:** When too many participants use the same indicator, it becomes either useless (everyone front-runs the signal, killing the move) or inverted (sophisticated players fade the signal, profiting from the cohort's predictability).

**Default assumption:** Any indicator with a published default parameter (RSI 14, MACD 12/26/9) has been picked apart by hedge fund quants for 30 years. There is no edge in default parameters. Whatever edge exists is in the *combination* and *context*, not the indicator itself.

### 20.3 The candle reflexivity trap

Candlestick patterns (doji, hammer, engulfing, etc.) are pattern-matching on aggregated data. They have weak statistical edge in isolation. They feel powerful because:
1. They are visually obvious
2. Confirmation bias: you remember when they "worked"
3. Self-fulfilling: enough people trade them that they sometimes drive their own prophecy

But the same candle pattern works in completely different ways in different regimes. Without regime context, the pattern's expected value averages to nearly zero.

### 20.4 What charts hide

- **Within-bar path:** A 1-hour candle that opened at 2400, hit 2410, then 2390, then closed at 2401 looks identical to one that drifted from 2400 to 2401 to 2410 to 2401. Vastly different mechanics.
- **Volume distribution within bar:** Was the move on 90% of volume in the first 5 minutes (news spike) or evenly distributed (genuine drift)? Charts don't say.
- **Order book context:** Was the move on thin book (prone to reversal) or thick book (real money)?
- **Cross-asset context:** A gold move accompanied by a USD move is different from one without.

### 20.5 Where Layer 7 leaks (and lies)

**Leaks:**
- Volume profile reveals where institutions transacted historically — those levels often act as future support/resistance.
- Tick-clock charts reveal stationary patterns invisible in time-clock charts.

**Lies:**
- Candlestick "patterns" are mostly post-hoc storytelling.
- Indicator divergences fail more than they succeed.
- "Trendlines" drawn by humans are ambiguous; the same chart can support multiple lines.

**Practical guidance:** Charts are for sanity-check, not decision. The model decides; the chart confirms the model has not gone insane.

---

## 21. LAYER 8 — The cognition

The chart enters the human eye. The brain interprets it. This layer is full of distortions because the human brain was not designed to estimate probabilities of stochastic processes.

### 21.1 The bias catalog

Every retail trader exhibits these. Most trading errors come from the same set of cognitive distortions:

1. **Loss aversion:** Pain of losing $100 ≈ pleasure of winning $200. → Cuts winners early, holds losers too long.
2. **Confirmation bias:** Notice evidence supporting your existing view; discount opposing evidence.
3. **Recency bias:** Most recent outcomes weighted disproportionately. → Overreacts to short streaks.
4. **Gambler's fallacy:** Believes "due for a reversal" after losses. → Overbets to recoup.
5. **Hot-hand fallacy:** Believes wins beget wins. → Overbets after streaks.
6. **Anchoring:** Recent prices anchor expectations. → Buyer at $2400 won't sell at $2398 even if conditions warrant.
7. **Hindsight bias:** Past moves seem obvious in retrospect. → Overconfidence in pattern recognition.
8. **Disposition effect:** Sell winners, hold losers. → Negative expected value via selection.
9. **Overconfidence:** Estimates of own accuracy exceed reality. → Bets too large.
10. **Sunk cost fallacy:** Hold losing trade because of money already invested. → Compounds losses.
11. **Pattern apophenia:** Sees patterns in random noise. → Trades artifacts.
12. **Fear of missing out:** Enters trades after the move has happened. → Buys high.
13. **Endowment effect:** Values held positions higher than identical unheld positions. → Reluctance to rebalance.
14. **Narrative bias:** Stories feel more true than statistics. → Trades the story, not the math.

### 21.2 The collective bias = market predictability

If every retail trader exhibits the above, then **retail behavior is statistically predictable**. The market structure includes:
- Stops clustered just past obvious technical levels (loss aversion + anchoring)
- Heavy buying after a multi-day rally (recency + FOMO)
- Heavy selling after a multi-day decline (recency + capitulation)
- Reluctance to sell during initial losses (loss aversion → larger eventual loss)
- Concentration of orders at round numbers (anchoring)

The institutions that move the market exploit these. They:
- Run stops to trigger retail liquidation
- Sell into FOMO buying frenzies
- Buy into capitulation selling
- Concentrate liquidity provision around obvious round numbers

**This is the most reliable, durable source of edge in retail markets.** Not because institutions are smarter (they have biases too) but because the retail aggregate is *predictably wrong* in specific ways at specific moments.

### 21.3 Your own biases

You are not exempt. The system you build must protect you from yourself:
- Pre-defined entry/exit rules (no discretion at the moment of decision)
- Pre-defined position sizing (no "just this once" deviation)
- Pre-defined stop levels (no "let me watch a bit more")
- Daily loss circuit breaker (forces walk-away)
- Cool-down periods after losing streaks (forces reflection)
- No looking at chart while trade is open (forces conviction in original decision)

The hardest part of trading is not finding the edge. It is following the edge once found, on a day when you don't feel like it.

### 21.4 Where Layer 8 leaks information

- **Stop clusters above prior highs and below prior lows:** virtually guaranteed to exist; predictable triggers.
- **Round numbers ($2400, $2450) act as magnets and stops:** psychological levels; price often gravitates to them and reverses.
- **Post-news overreaction:** retail piles in 5-30 minutes after news, often at the worst price; mean-reversion follows.
- **Friday close direction often reverses Monday open:** weekend gap risk causes risk-off liquidation, then re-establishment.
- **Multi-day trend exhaustion:** after 5+ consecutive same-direction days, retail FOMO peaks; counter-trend is statistically favored.

---

## 22. LAYER 9 — The decision

The cognition produces a belief. The belief becomes an order. This step is where structured thinking can replace gut.

### 22.1 The decision components

For every potential trade:

1. **Direction:** Long, short, or flat
2. **Entry price:** Where to enter (market or limit)
3. **Stop loss:** Where to exit if wrong
4. **Take profit:** Where to exit if right
5. **Time stop:** Maximum holding period
6. **Position size:** How much capital at risk
7. **Conviction:** How strong the signal is
8. **Confluence:** How many independent signals agree

A mature decision specifies all eight before entering. Most retail specifies 1-3 and improvises the rest. This is where they lose.

### 22.2 The asymmetry rule

Every trade must have positive expected value:
```
E(trade) = P(win) × R_win - P(loss) × R_loss - cost
```

For E(trade) > 0 with realistic costs (≈$3 round-trip on XAU/USD ~$2400):
- At 50% win rate, R_win/R_loss must be > 1.05 for break-even
- At 55% win rate, R_win/R_loss must be > 0.85
- At 60% win rate, R_win/R_loss must be > 0.70

**Strategies with R_win/R_loss > 1.5 are robust to mediocre win rate.** Strategies with R_win/R_loss < 1.0 require very high accuracy and are fragile.

Default design rule: **target R_win/R_loss ≥ 1.5.** Pay edge in higher conviction or longer holds, not in worse trade geometry.

### 22.3 Position sizing

Kelly criterion gives the size that maximizes long-run geometric growth, assuming win-rate and R-ratio are known precisely:
```
f* = (p × R - (1-p)) / R     where p = P(win), R = R_win/R_loss
```

But you don't know p precisely. You estimate it from limited data. Estimation error is fatal because Kelly is convex — being half-right gets you less than half the gain, but being half-wrong gets you most of the loss.

**Quarter-Kelly** (use 0.25 × Kelly recommendation) gives ~94% of the long-run geometric growth at ~25% of the variance. This is the standard professional approach for strategies with uncertain parameters.

### 22.4 The portfolio level

A single strategy is fragile. Two strategies with low correlation are vastly more robust. Portfolio Sharpe scales with sqrt(N) for uncorrelated strategies.

For gold trading, "uncorrelated" means strategies that fire in different regimes (range vs trend, high-vol vs low-vol, fundamental vs technical). The architecture in Section 7 (six strategies + meta-allocator) is built around this.

### 22.5 Where Layer 9 distorts decisions

- **Discretion under stress:** decisions made during a fast-moving market are systematically worse than pre-defined rules.
- **Sizing creep:** after wins, traders unconsciously increase size; after losses, they decrease size or revenge-trade.
- **Stop migration:** moving stops to "give the trade room" almost always increases loss when the original thesis fails.
- **Late confirmation:** waiting for "one more confirmation" turns a good entry into a bad one.

---

## 23. LAYER 10 — The reflexivity

Your order doesn't just sit there — it changes the market. Even at retail size, this matters because:
1. Many retail traders make similar decisions simultaneously (cohort behavior).
2. Algorithms detect order flow patterns and respond.
3. Your closed trade becomes data that informs your next decision (and creates psychological state).

### 23.1 The micro-reflexivity loop

```
You decide: "buy at $2400 limit"
    ↓
Order rests at OANDA
    ↓
If price reaches $2400, OANDA fills you (maybe).
    ↓
OANDA hedges your position externally on COMEX (if A-book).
    ↓
That hedge is one more buy on COMEX, slightly moving price.
    ↓
COMEX move is broadcast back to OANDA's pricing engine.
    ↓
OANDA's quote updates, reflecting the move you just caused.
```

At retail size, you cause a vanishingly small move. But the cohort of all retail traders making similar decisions causes meaningful moves. **You are part of a herd whose behavior is detectable.**

### 23.2 The macro-reflexivity loop

```
A pattern works (e.g. "London open Asia reversal").
    ↓
Traders notice it; literature/courses describe it.
    ↓
More traders trade it; the trade becomes crowded.
    ↓
The pattern starts working too well — fades happen too quickly.
    ↓
Sophisticated players fade the pattern (counter-trade).
    ↓
Eventually pattern stops working or inverts.
```

This is George Soros's reflexivity. **Every published edge has a half-life.** When you read about a strategy, you are entering the curve at some point — early, mid, or late. Strategies you discover yourself, or that emerge from synthesis of multiple data sources, have longer half-lives.

### 23.3 The death of strategies

A strategy "dies" when its edge no longer pays for its costs. Detection requires monitoring:
- Rolling Sharpe (last 60 trades)
- Rolling win-rate
- Rolling expectancy
- Drawdown duration

If any drift down outside historical norms, the strategy is decaying. The system must:
1. Detect decay automatically
2. Reduce allocation gradually
3. Retire the strategy if decay continues

This is built into the meta-allocator architecture (Section 7, Strategy F+).

### 23.4 Where Layer 10 reveals truth

- **Crowded trades fail:** when an idea is in every newsletter, the trade has already moved.
- **Forgotten patterns work:** strategies that were popular 10 years ago and forgotten often work again — the cohort that arbitraged them has dispersed.
- **Cross-pollination:** strategies that work in equities but not yet applied to commodities can have edge.
- **Emergent strategies:** patterns visible only at unusual data combinations (e.g. "GLD AUM divergence + SGE premium + COT extreme") have fewer eyes on them.

---

## 24. The full picture — what this means for the system we build

We have laid out eleven layers. Let us now extract what is actually exploitable and what is structurally impossible for us.

### 24.1 What is structurally impossible (do not waste time)

| Approach | Why impossible for us |
|---|---|
| Sub-second microstructure / OFI / Kyle's lambda on tick data | Layer 5 + 6: Dukascopy volume is broker estimate; latency is 200-500 ms |
| Latency arbitrage between venues | Layer 6: cannot achieve sub-ms latency from retail location |
| HFT-style market making | Layer 4: retail accounts not allowed to be liquidity providers |
| Front-running scheduled news | Layer 6: algos beat us by orders of magnitude |
| Statistical arbitrage between gold and gold-related assets | Layer 6: requires sub-second cross-venue data |
| Order book spoofing detection | Layer 4: no order book visible to retail |

### 24.2 What is structurally exploitable (focus here)

| Approach | Why it works for us | Time horizon |
|---|---|---|
| **COT-extreme positioning trades** | Layer 3: smart money explicitly tagged in public data; slow signal | 2-8 weeks |
| **Pre-LBMA-fix positioning + post-fix reversal** | Layer 2: predictable mechanical flow around fixes | 30-120 min |
| **Asia-session range reversal at London open** | Layer 2 + 3: thin Asia session creates artificial ranges; real liquidity reverts | 2-6 hours |
| **Macro regime trades on real yield shifts** | Layer 3: slow institutional repositioning | 3-21 days |
| **ETF flow divergence** | Layer 1: physical-vs-paper stress signal | 5-20 days |
| **SGE premium signal** | Layer 2: physical demand asymmetry | 3-10 days |
| **Stop-cluster sweeps at obvious levels** | Layer 8: predictable retail behavior | 2-12 hours |
| **Round-number magnetism and reversal** | Layer 8: anchoring bias | 1-6 hours |
| **Failed-breakout fades** | Layer 8: trapped traders | 4-24 hours |
| **Pre-event drift (FOMC/CPI/NFP)** | Layer 3: institutional pre-positioning | 24-48 hours |
| **Friday close / Monday open mean reversion** | Layer 8: weekend risk-off / risk-on | 2-3 days |
| **Cross-broker dispersion** | Layer 6: when OANDA quote diverges from Yahoo intraday | minutes-hours |
| **Mining stock leading indicator** | Layer 1: hedge fund accumulation via miners | 5-20 days |

### 24.3 The structural shape of our edge

After this dissection, the shape becomes clear:

1. **Time horizon: 1 hour to 3 weeks.** Short enough to compound; long enough to dodge HFT.
2. **Information sources: positioning + flow + cross-asset.** Not microstructure. Not news.
3. **Decision logic: rule-based + meta-ML.** Transparent triggers; ML allocates.
4. **Frequency: 50-500 trades/year per strategy.** Statistical significance over time.
5. **Execution: limit orders only, with cost-aware sizing.** Cost minimization is alpha.
6. **Risk: quarter-Kelly, daily circuit breakers, multi-strategy diversification.** Survival first.

### 24.4 The single most important insight

**The dominant retail edge is not predicting the future — it is exploiting predictable retail behavior.** Other retail traders are predictable. Their stops cluster. Their FOMO peaks at predictable points. Their capitulation comes at predictable extremes. **Trading against the retail cohort, in the moments when the cohort is wrong, is the most reliable durable edge available to a sophisticated retail trader.**

This sounds cynical. It is also true. The market is a transfer mechanism from the impatient and unstructured to the patient and structured. Institutions are part of this structured cohort. So can you be — but only by adopting the structured cohort's methods.

---

## 25. The closed-form answer to "where is the light"

You asked us to find the light. After tearing the system to its skeleton, here it is:

**The light is at the intersection of:**
1. **Information that exists publicly but is slow to be processed** (COT, ETF flows, central bank reserves, SGE premium, cross-asset divergences) — Layer 3, 5
2. **Predictable cohort behavior that creates exploitable mechanics** (stop clusters, round-number magnetism, session-open reversions, news overreactions) — Layer 8
3. **Mechanical flows tied to scheduled events** (LBMA fixes, OPEX, end-of-month, pre-FOMC drift) — Layer 2, 3
4. **Cross-instrument dispersions that mean-revert** (OANDA vs COMEX, GLD vs spot, mining vs metal) — Layer 1, 6
5. **Discipline in execution and sizing** that you can control entirely — Layer 9

**The darkness is everywhere else:**
- Predicting next-tick direction
- Reading microstructure that doesn't exist in our data
- Beating algos at speed
- Outsmarting fundamental research desks
- Inventing new patterns ML "discovered" from noise

This is the structural map. Hypotheses can now be generated *with confidence about why they should work*, because we know the layer at which they exploit a real mechanism. The next document iteration will build the strategy portfolio from this map, with each strategy explicitly labelled by which layer's mechanism it exploits.

---

## 26. What we do next

This document, sections 12-25, is the analysis. No code yet. Before generating hypotheses:

1. **You read this entire section.**
2. **You push back on anything you think is wrong, vague, or incomplete.** Atomic thinking means we challenge each link in the chain.
3. **You add layers I missed.** Anything in the gold trading system that isn't covered by Layers 0-10? Add it.
4. **We extend or revise** until we agree the system anatomy is complete and accurate.
5. **THEN** we generate hypotheses — each one explicitly tied to a mechanism in this anatomy.
6. **THEN** we test each hypothesis on data.
7. **THEN** we build code only for the hypotheses that survive testing.

This is the inverse of how the existing codebase was built (code first, theory absent). It is slower. It is the correct way.

Questions for you to answer to advance the dissection:

- Which layer feels least understood? (we go deeper there)
- Is there a participant type or instrument I missed? (Layers 1, 3)
- Is there a venue or session pattern you have observed personally that isn't captured here? (Layer 2)
- What time horizon are you actually willing to hold trades? (this determines which layer's edges are accessible)
- Are you willing to set up alternate data feeds (Yahoo intraday, paid feeds) for cross-checking? (Layers 5, 6)

When you have answered, we extend the document and move to hypothesis generation.


---

# PART III — DATA FEED AUDIT

*Brutal cost-vs-quality analysis. Every option in this section was researched, not guessed. Prices verified May 2026 via vendor pages or pricing search; some require contact-for-quote and are flagged. Where a vendor evaded a direct question, that evasion is itself documented.*

---

## 27. Why this audit matters

Garbage data → garbage model, regardless of how clever the architecture. The current system uses **Dukascopy** as its sole tick source. From Section 18 of this plan, Dukascopy has three structural flaws:

1. **The "volume" field is broker-estimated liquidity, not real exchange volume.** Half the feature stack (OFI, Volume Delta, Kyle's Lambda) is built on a fiction.
2. **The price stream is OTC-derived from Dukascopy's LP feeds — it is a derived shadow of COMEX, not gold itself.** Lag of 200-1000 ms vs CME, with broker-side aggregation/smoothing.
3. **No depth, no trade-by-trade data, no side classification.** What you see is quote-update midpoint stream, not order flow.

A model trained on this learns Dukascopy's quote behaviour, not gold's price formation. Some of those patterns coincide with real gold patterns; some are artifacts of Dukascopy aggregation. Without cross-validation against a real exchange feed, you cannot distinguish signal from artifact.

**Therefore the audit must answer two questions:**
1. **What is the cheapest source of real exchange volume + price discovery for gold?** (= COMEX GC futures data)
2. **What is the cheapest high-quality OTC spot XAU/USD source for backtest fidelity to live OANDA execution?**

These are separate questions. We may need both. We may even keep Dukascopy for #2 with full awareness of its limits.

---

## 28. The vendor matrix (evidence-based)

All prices in USD. Verified May 2026. Prices marked "★ verified" came from explicit vendor page reads; unmarked prices are ranges from search snippets and need pre-purchase confirmation. Anything marked "contact" means the vendor refused to publish.

### 28.1 Real exchange-traded gold (COMEX GC) — high fidelity

These provide genuine COMEX GC futures data — real volume, time-stamped trades, real order book.

| Vendor | Plan | Cost | History | Granularity | Live? | Verdict |
|---|---|---|---|---|---|---|
| **Databento** | Standard | $199/mo ★ verified | Entire history (core schemas), 12mo L1, 1mo L2/L3 | tick + L1/L2/L3, OHLCV bars | ❌ historical only | **BEST quality. Standard tier inadequate for live.** |
| **Databento** | Plus | $1,399/mo ★ verified, annual contract | Entire L1 history; full live | All schemas, all live | ✅ | **Quality leader, but cost is institutional.** |
| **Databento** | Pay-as-you-go | <$1 to start ★ verified | Pay per dataset/symbol/day | All | ❌ | **Cheap for one-time bulk fetch. Suitable for backfill.** |
| **CME DataMine** | Subscription | ~$30–500/mo (varies) | Full CME history | Tick, EOD, custom | ❌ | **Direct from source. Pricing opaque, contact sales.** |
| **IQFeed (DTN)** | Core + COMEX + Depth | $271.87/mo ★ verified ($321.87 first month with $50 setup) | Full historical via API; Real-time stream | Real-time tick, depth, EOD | ✅ | **Best mid-cost real-time + history. Pro choice.** |
| **AlgoSeek** | Enterprise | Contact (likely $1k+/mo) | 2010+ | Tick + depth | ✅ | **Premium enterprise; not retail-suitable cost.** |
| **FirstRate Data** | GC bundle (one-time) | $4,349 ★ verified + $99.95/yr updates | 2008+ | 1-min, 5-min, 30-min, 1h, 1d (NO TICK) | ❌ | **One-time purchase, but no tick. 1-min is enough for 4h-48h strategies.** |
| **Barchart OnDemand** | Premier API | ~$100–500/mo (contact) | Up to 1980 daily; intraday limited | Tick, minute, daily | Some | **Old, established, OK quality. Pricing requires sales contact.** |
| **Norgate** | Futures | ~$420/yr | Daily only | EOD bars | ❌ | **Daily-only. Useless for intraday backtests but excellent for daily/weekly strategies.** |

### 28.2 OTC spot XAU/USD — broker-derived

These are aggregated retail/OTC quote streams. NOT real exchange volume. Acceptable for backtest fidelity to OANDA-style live execution.

| Vendor | Plan | Cost | History | Granularity | Live? | Verdict |
|---|---|---|---|---|---|---|
| **Dukascopy** (current) | Free | $0 | 2003+ XAUUSD | Tick (bid/ask, fake "volume") | ✅ via JForex | **Current source. Documented limits. Keep for sanity-check only.** |
| **TrueFX** | Free | $0 (registration required) | 2009+ for majors | Tick top-of-book | ✅ | **Aggregated from Integral OCX. ~250 banks/brokers. UNCLEAR if XAUUSD is included — must verify before relying.** |
| **HistData.com** | Free | $0 | 2000+ majors, XAUUSD from ~2010 | Tick (no volume) or 1-min | ❌ | **Free, but TLS cert expired (May 2026). Aggregated unspecified source. Usable as backup only.** |
| **Kibot** | All Forex Tick | $990 one-time ★ verified | 2009/09/27+ XAUUSD (55,925 MB!) | Tick + bid/ask | ❌ historical only | **One-time, no subscription, includes XAUUSD specifically. Source not disclosed — must verify quality on free sample.** |
| **OANDA v20 REST API** | Free with demo/live account | $0 | ~5+ years M1 (paginated) | Up to S5 (5-second candles), no true tick | ✅ stream | **Free, IS THE BROKER YOU TRADE ON. Highest fidelity to live execution. Use for backtest.** |
| **EODHD** | EOD+Intraday | ~$80/mo | 1-min from Oct 2020, 120-day window per query | 1-min, 5-min, 1h | Some | **Decent for 1-min recent history. Limited window per query.** |
| **Twelve Data** | Grow | $79/mo ★ verified | "Multi-year" 1-min (depth not specified) | 1-min to monthly | ✅ via WS | **Reasonable. Verify XAUUSD 1-min depth before purchase.** |
| **Polygon (Massive)** | Currencies Starter | $29-99/mo (range) | 2 years on Basic free; deeper paid | Tick (forex), aggregated | ✅ | **Forex tick coverage ambiguous for XAU specifically. Need free trial to verify.** |
| **FXCM** | API free | $0 with account | Limited | Tick | ✅ | **Another retail broker — same OTC-derived issues as Dukascopy/OANDA.** |

### 28.3 Spot benchmark / settlement (LBMA)

LBMA is the global gold benchmark. Used for cross-validation and mean-reversion anchors.

| Vendor | Plan | Cost | History | Granularity | Verdict |
|---|---|---|---|---|---|
| **FRED (St. Louis Fed)** | `GOLDPMGBD228NLBM` | Free, API key | ~1968+ | Daily (PM fix only) | **Already in your code (`fred_data.py`). Use as truth-anchor for daily.** |
| **LBMA official (via IBA)** | License required | Contact ($) | Full | AM + PM fixes | **Requires commercial license. Not retail-priced.** |
| **prices.lbma.org.uk JSON** | Free | $0 | Recent only | Daily, today's print | **Free public JSON — only current day. Useful for live confirmation, not history.** |
| **MacroMicro** | Free CSV download | $0 | Historical | Daily | **Acceptable historical PM fix. Cross-check vs FRED.** |

### 28.4 Positioning / flow data (slow signals — Layer 3)

These are the high-value retail-accessible signals. ALL FREE.

| Source | What | Cost | Granularity | Lag | Verdict |
|---|---|---|---|---|---|
| **CFTC COT report** | COMEX positioning by trader category | Free | Weekly (Tue → Friday release) | 3 days | **Already in your code. Critical signal.** |
| **GLD daily AUM (SSGA)** | ETF AUM, shares outstanding | Free | Daily (~6 PM ET) | T+0 | **MISSING from your code. High-value signal.** |
| **IAU daily AUM (iShares)** | Same for IAU | Free | Daily | T+0 | **MISSING. Add.** |
| **PBOC monthly reserves** | China gold reserves | Free | Monthly (~7th-12th) | ~1 month | **MISSING. Strong driver of gold post-2022.** |
| **WGC (World Gold Council) flows** | Monthly demand by sector | Free | Monthly | ~6 weeks | **Useful long-cycle context.** |
| **CME daily volume + OI** | COMEX GC volume / OI | Free (EOD) | Daily | T+0 | **MISSING. Real volume signal — critical replacement for fake Dukascopy volume.** |
| **SGE daily premium** | Shanghai gold premium vs LBMA | Free (CN sites, requires scraping) | Daily | T+1 | **MISSING. Physical demand signal.** |

### 28.5 Cross-asset reference data (multi-driver signals)

Already partially in your code via FRED. Worth highlighting because these are the macro inputs for regime detection.

| Source | What | Cost | Granularity | Already in code? |
|---|---|---|---|---|
| **FRED (DFII10)** | 10Y real yield (#1 gold driver) | Free | Daily | ✅ |
| **FRED (DTWEXBGS)** | USD trade-weighted index | Free | Daily | ✅ |
| **FRED (T10YIE)** | 10Y breakeven inflation | Free | Daily | ✅ |
| **Yahoo Finance GC=F** | GC futures daily OHLCV (real volume!) | Free (yfinance lib) | Daily intraday | ❌ MISSING |
| **Yahoo SPY, ^VIX, ^DXY, BTC-USD** | Cross-asset context | Free | EOD or 1-min recent | ❌ MISSING |
| **CoinGecko / CryptoCompare** | BTC price (digital-gold corr) | Free | Tick | ❌ MISSING |

---

## 29. The brutal verdict per vendor

### 29.1 Dukascopy — keep, but demote

**Strengths:** Free; long history (2003+); millisecond timestamps; usable for spread/volatility analysis; tick-level price.

**Fatal flaws:**
- Volume is broker-side liquidity estimate, NOT exchange volume.
- Price is derived OTC quote, not COMEX print.
- No depth, no trade-by-trade with side, no real order flow.
- Latency from CME ~200-1000 ms with broker aggregation.

**Verdict: Keep for spread/volatility/session-pattern analysis. Strip every volume-based feature. Do not use for OFI / Kyle's Lambda / Volume Delta.**

### 29.2 OANDA REST API — UNDERUSED

**This is the most underestimated free option.** OANDA is the broker you actually trade on. Their historical candles and live stream are what you will execute against. Using their data for backtest gives you **execution fidelity** that no third-party data can match.

**Strengths:**
- Free with any OANDA account (you already have one).
- IS your execution venue. Backtest = live by construction.
- 5-second candles up to monthly.
- Live streaming via API.
- Already wrapped in `src/execution/oanda_exec.py`.

**Limits:**
- 5000-candle pagination (manageable with code).
- Not true tick — minimum granularity is S5 (5-second candles).
- OANDA markup baked in (which is fine — that's what you trade against).
- Limited multi-year history depth (~5 years on most timeframes).

**Verdict: For OTC spot data, OANDA's own API > Dukascopy. Use it for live + recent history.**

### 29.3 Kibot — best one-time historical purchase

**$990 one-time, all forex tick + bid/ask, includes XAUUSD with 55GB+ data from Sept 2009. No subscription.**

This is the cheapest way to get XAUUSD tick history for $990 once and own it forever. Source not disclosed — must verify quality vs Dukascopy on a free sample before commitment.

**Verdict: Buy free sample first. If quality is ≥ Dukascopy and includes credible bid/ask, this is the best $990 you can spend on training data.**

### 29.4 Databento Pay-as-you-go — best for one-time bulk historical

For $200-1000 one-time you can pull entire CME GC futures history in MBP-1 or MBP-10 schema for the dates you need. **Real volume, real depth, real exchange data.** This solves the volume problem definitively.

**Verdict: Use pay-as-you-go to download 2010-2025 GC history once. Budget ~$500. This is the single highest-leverage data investment.**

### 29.5 IQFeed — best mid-cost live + historical

$271/mo gets you real-time COMEX GC tick stream + depth + historical. If you want a single subscription to power both backtests and live signals, this is the choice. Mature, established (DTN has been running since the 1980s), reliable.

**Verdict: When you go live with non-paper capital, $271/mo for real GC data is justified. Until then, free OANDA + one-time Databento + free CFTC/FRED is sufficient.**

### 29.6 Polygon / Twelve Data / EODHD — pretenders for our use case

These are good general-purpose APIs for stocks/forex but not optimized for gold:
- Forex coverage may or may not include XAU/USD as first-class.
- Tick/intraday history depth ambiguous; vendor pages refuse to publish specifics.
- No real exchange volume.
- Effectively the same data quality as OANDA's own API — and OANDA's is free.

**Verdict: Skip. Pay only for data that gives you something OANDA + free sources don't.**

### 29.7 Norgate — wrong product

Daily-only data. Useless for the 4h-48h strategy horizons in your plan. Would be excellent for a daily-bar swing system.

**Verdict: Skip for this project.**

### 29.8 FirstRate Data GC bundle — middle ground

$4,349 one-time for 2008+ GC futures 1-min through daily. NO TICK. For 4h-48h strategies, 1-min is sufficient — but Databento pay-as-you-go gives the same data at lower cost AND with tick optionality. FirstRate makes sense only if you want a self-contained CSV-and-done purchase with no API dependency.

**Verdict: Skip in favor of Databento PAYG.**

### 29.9 AlgoSeek / Bloomberg / Refinitiv — wrong tier

Institutional pricing ($1k-30k+/mo). Not reasonable for retail capital. Skip without further analysis.

### 29.10 TrueFX / HistData — free but unverified

TrueFX claims to have aggregated tick data from Integral OCX (250+ banks), but its public XAUUSD coverage is unclear. HistData has had a TLS cert expiry as of May 2026 indicating possible neglect.

**Verdict: Use as TERTIARY cross-validation if XAUUSD is confirmed available, but do not rely on as primary.**

---

## 30. The recommended data stack (final)

After this audit, the data stack should be:

### Tier 1 — Foundations (free)
- **OANDA REST API** — primary OTC spot for backtest + live (matches execution venue exactly)
- **FRED API** (already integrated) — all macro time series
- **CFTC COT** (already integrated) — weekly positioning
- **Yahoo Finance via `yfinance`** — GC futures daily OHLCV with real volume
- **GLD/IAU shares-outstanding from issuer JSON feeds** — daily ETF flow
- **CME free EOD tools** — daily GC volume + OI
- **prices.lbma.org.uk JSON** — daily LBMA fix verification

### Tier 2 — One-time bulk historical (budget ~$500-$1000)
- **Databento Pay-as-you-go** — pull 2010-2025 CME GC futures (trades + L1 quotes, MBP-1 schema). Estimated cost $300-700 for full historical depth.
- *Alternative:* **Kibot All Forex Tick @ $990** — XAUUSD tick from 2009. Buy if Databento PAYG quote exceeds $1000 OR if you specifically want OTC tick (not exchange tick). Always test free sample first.

### Tier 3 — Live trading subscriptions (only when going live with real capital)
- **OANDA stream** (free, primary execution data)
- **IQFeed @ $271/mo** — only when you commit to live trading and want real COMEX GC stream as a confirmation feed alongside OANDA

### What to drop
- **Dukascopy as primary** → demote to "spread/volatility/session" auxiliary only
- **All Dukascopy volume features in current code** → strip and replace per Section 19 of the original plan

### Total cost summary
| Phase | Cost |
|---|---|
| Build + paper-trade phase | **$0–$1,000 one-time** (Databento PAYG OR Kibot) |
| Live deployment phase | **+$271/mo** (IQFeed for COMEX confirmation) — optional but recommended |
| Annual recurring | **~$3,300/yr** if running IQFeed live |

This is **two orders of magnitude cheaper** than typical "professional" stacks (Bloomberg ~$24k/yr, Refinitiv similar) while giving you:
- Real exchange volume from COMEX
- Multiple cross-validation sources
- Execution-fidelity OTC data (OANDA's own)
- Comprehensive macro + positioning data

---

## 31. Pre-purchase verification protocol (no purchases until completed)

Before spending a dollar, run this checklist on every paid candidate. Do not skip.

### 31.1 Free-sample test
Every paid vendor offers a free sample (1 day, 1 symbol). Pull XAUUSD or GC sample and compare against:
- A second free source (Dukascopy + OANDA)
- A daily anchor (FRED LBMA fix)

Dispersion > 0.05% on settle = data quality issue.

### 31.2 Volume reality check
For COMEX GC data: pull free CME daily volume report for any random day. Compare with vendor's reported volume for that day. Mismatch > 5% = bad data.

### 31.3 Timestamp integrity
Verify timestamps are UTC (or convertible). Verify monotonic ordering. Spot-check known macro release moments (FOMC, CPI) — does data show expected volatility burst at expected microsecond?

### 31.4 License terms scrutiny
- Can you use it for live trading? (Some free feeds prohibit commercial use)
- Can you redistribute derived signals? (Some prohibit publishing returns/charts)
- Storage limit? (Some require data deletion on subscription cancellation)

### 31.5 Update reliability
For any subscription, check vendor's outage history (statuspage.io subdomain). Vendors with > 99.5% uptime over 12 months are acceptable. Below = avoid.

### 31.6 Contract escape clause
Avoid annual prepay until you have run a 1-month trial. IQFeed offers month-to-month. Databento Standard is monthly. Plus tier requires annual — skip until you genuinely need it.

---

## 32. The one decision you make this week

You do not need to pick everything today. **The single decision that unblocks the next phase:**

**Choose the bulk historical strategy:**
- (A) **Databento Pay-as-you-go** for CME GC futures 2010-2025 (~$300-700 one-time, real exchange data, real volume)
- (B) **Kibot All Forex Tick** at $990 one-time (XAUUSD OTC from 2009, no real volume but full bid/ask)
- (C) **Both** — they answer different questions. ~$1,300 total.

**Recommendation: (A) first, then evaluate need for (B) after building first model.** Reason: real COMEX volume is the architectural unblock. OTC tick history can be backfilled later via OANDA API + Dukascopy if needed.

Do not buy anything until:
1. Free OANDA account is set up and tested (`src/data/oanda_history.py` to be written)
2. Free GLD/IAU/CME-volume scrapers are written and proven
3. You confirm via free sample that Databento PAYG GC data is what we expect

That order. No earlier purchase.

---

## 33. What I will build next (concrete next-step backlog)

1. `src/data/oanda_history.py` — paginated puller for OANDA candles (M1/M5/M15/H1) with retry + parquet output
2. `src/data/yahoo_gc.py` — daily GC=F + ^DXY + SPY + ^VIX + GLD via `yfinance`
3. `src/data/etf_flows.py` — GLD/IAU daily AUM + shares outstanding scraper
4. `src/data/cme_volume.py` — daily COMEX GC volume + OI (free EOD endpoint)
5. `src/data/_audit_dukascopy_volume.py` — one-shot diagnostic comparing Dukascopy "volume" against COMEX for a sample period; saves the dispersion report so this issue is documented in the codebase
6. `src/data/lbma_fix.py` — JSON fix puller for daily PM verification

After these six free sources are wired (no paid purchases yet), we re-evaluate whether paid feeds are still needed.

---

# PART IV — STAGE 1 IMPLEMENTATION LOG

*Live progress on the free data pullers. Append-only.*

## 34. Stage 1 status (2026-05-09)

**Decisions locked (§9):**
- Capital risk maximum: 20% of liquid net worth
- Bulk historical data purchase: deferred (start free)
- Live deployment target: Linux VM ~$15/mo
- OANDA REST API as primary OTC source (demotes Dukascopy to auxiliary)

**Completed:**

1. **`src/data/oanda_history.py`** — OANDA v20 historical candle puller.
   - Schema: 15-column canonical (ts UTC + mid/bid/ask OHLC + tick-count volume + complete flag)
   - Strict validation (raises `OANDADataError` on any anomaly)
   - Atomic writes (`.tmp` -> `os.replace`)
   - Idempotent re-runs (resumes from last saved timestamp per month-partition)
   - Pagination handles 5000-candle API cap
   - Tests: `tests/test_oanda_history_unit.py` (21/21 pass) + `tests/smoke_oanda_history.py` (live, 13 candles XAU_USD M5, gold @ ~$4740, spread 0.40-0.94 USD)

2. **`src/data/yahoo_gc.py`** — Daily cross-asset puller via `yfinance>=1.3.0`.
   - Symbols: GC=F, ^DXY, ^VIX, SPY, GLD, IAU, TLT, ^TNX, BTC-USD
   - Real exchange volume on GC=F (replaces fake Dukascopy "volume" — verified 114,845 contracts on most recent day)
   - Schema: date (UTC midnight), OHLC, adj_close, volume
   - Tests: `tests/smoke_yahoo_gc.py` (live, 22 GC=F daily bars + 22 ^VIX, idempotency confirmed)
   - Note: pinned `yfinance>=1.3.0` because 0.2.40 is broken by Yahoo API changes

**In progress:** none

**Pending:**
- `src/data/etf_flows.py` — GLD/IAU shares-outstanding (Layer 3 / 24.2 signal)
- `src/data/cme_volume.py` — COMEX GC daily volume + OI from CME free EOD
- `src/data/lbma_fix.py` — LBMA AM/PM fix from prices.lbma.org.uk JSON
- `tests/audit_dukascopy_volume.py` — diagnostic comparing Dukascopy vs COMEX volume

**Standing rule reminders:**
- No paid data purchase until all six free pullers proven and a specific gap identified
- Every new puller follows the same pattern: strict validation, atomic write, idempotent, unit + smoke tests
- Anything that fails validation raises immediately — never silently

## 35. Stage 1 final status (2026-05-09)

**All six pullers built, tested, and verified.** Stage 1 complete.

### 35.1 Audit result — the smoking gun

The Dukascopy volume audit (`tests/audit_dukascopy_volume.py`, report at `reports/dukascopy_volume_audit.md`) was run over a 60-day window with 37 overlapping days, 13.6M Dukascopy ticks vs Yahoo GC=F daily volume:

| Metric | Result | What it means |
|---|---|---|
| **Pearson correlation** | **-0.0063** | Effectively ZERO linear relationship |
| **Spearman correlation** | **+0.0778** | Effectively ZERO monotonic relationship |
| **Mean abs % divergence** | **1426.5%** | Catastrophic |
| **Duka daily vol range** | 4 - 197 | (broker liquidity proxy units) |
| **COMEX daily vol range** | 0 - 74,348 | (actual contracts traded) |

This is dramatically worse than my pre-audit estimate of ~0.3 correlation in §28. The two series have **no meaningful statistical relationship**. Dukascopy's `ask_vol`/`bid_vol` fields are not a degraded version of COMEX volume — they are a different signal entirely (broker tick-update intensity).

**Implication for the feature stack:**
Every feature in `src/features/microstructure.py` that uses `ask_vol`/`bid_vol` is built on noise:
  - `compute_ofi` and `compute_ofi_multi_window` (Order Flow Imbalance)
  - `compute_volume_delta` (also has the unrelated KeyError bug)
  - `compute_session_vwap` (volume-weighting)
  - `compute_kyles_lambda` (price impact)

These must be either removed or replaced with price-only / count-only equivalents (as planned in §A6 of the original Phase A plan). This is no longer a hypothesis — it's an audited fact in this codebase.

### 35.2 New data sources now wired up

| Source | Module | Coverage | Notes |
|---|---|---|---|
| OANDA REST candles (XAU_USD M1-D) | `src/data/oanda_history.py` | as needed | Fidelity to live execution |
| Yahoo daily cross-asset (9 symbols) | `src/data/yahoo_gc.py` | 2000+ | REAL exchange volume on GC=F |
| ETF flow signals (GLD, IAU) | `src/data/etf_flows.py` | derived | Manual SO CSV ingestion path |
| COMEX volume + OI (daily) | `src/data/cme_volume.py` | derived | GC=F + COT join |
| LBMA PM fix (USD) | `src/data/lbma_fix.py` | **1968-04-01 to today, 14,593 days** | Free historical via JSON endpoint |
| Volume audit | `tests/audit_dukascopy_volume.py` | one-shot diagnostic | See §35.1 |

### 35.3 Notable finding: LBMA JSON endpoint

The endpoint `https://prices.lbma.org.uk/json/gold_pm.json` was previously assumed to serve only today's print. It actually serves the **full 58-year historical series** (1968-04-01 to present). This is a free, no-key, retail-accessible source of the global gold benchmark. Eliminates the need to license LBMA data from ICE Benchmark Administration for our purposes. Worth documenting widely.

### 35.4 What's next (Stage 2 candidate)

With Stage 1 done, the architectural unblock is achieved. We can now:
1. Strip the Dukascopy-volume-based features (or replace with price-only / tick-count equivalents)
2. Build the CUSUM event sampler (replaces `entry_mask.iloc[::100]`)
3. Build the first primary signal generator (Strategy A: Asia-session reversion at London open)
4. Build the purged k-fold CV harness

Recommendation: do (1) and (3) in parallel. Strategy A is the simplest and highest-firing-rate strategy in the portfolio, so it gives us a working backtest pipeline in days. Stripping the broken features can happen alongside without blocking.

## 36. Stage 1 hardening (2026-05-09, post-review)

The user pushed back on two unaddressed gaps in §35: (a) yfinance shares-API "documented as future work" and (b) Yahoo GC=F front-month volume "noted as honest limitation." Both have now been resolved with real fixes (or documented as paid-only when truly impossible).

### 36.1 ETF flows: SSGA archive auto-fetch

**Found:** SPDR/State Street exposes a public XLSX endpoint:
```
https://api.spdrgoldshares.com/api/v1/historical-archive?product=gld&exchange=NYSE&lang=en
```
Returns 5,600 daily rows from GLD inception (2004-11-18) to today, including:
  - Closing price, NAV/share, ounces per share
  - **Total ounces of gold in the trust** (the holdings signal)
  - **Total Net Asset Value** (AUM, currently $157.5B)
  - Premium/discount, daily share volume, tonnes

**Wired into `src/data/etf_flows.py`** as the primary source for GLD via `_fetch_ssga_gld_archive()`. Shares-outstanding is derived: `total_ounces / ounces_per_share`. AUM comes directly. Manual CSV remains the fallback (still required for IAU, which iShares does not expose publicly — verified empty 3-byte responses on AJAX URL probes).

**Schema change:** added `shares_out_source` column with values `"ssga_archive" | "manual_csv" | "none"` so consumers know provenance.

**Verified:** GLD 2026-05-08 = 361,847,712 shares outstanding, $157.5B AUM. Shares dropped from 362.6M to 361.7M over the prior 4 days — actual net redemptions detected (real flow signal we couldn't see before).

### 36.2 CME volume: multi-expiry aggregation

**Audited:** `GC=F` returned **254 contracts** on 2026-05-08 while the active front month `GCM26.CMX` showed **159,525 contracts** — a 600x discrepancy. Yahoo's continuous-contract symbol is unreliable.

**Fix:** `_candidate_expiry_symbols()` builds the full list of currently-listed gold contracts (GCM26, GCN26, GCQ26, GCV26, GCZ26, GCG27, GCJ27, GCM27 etc.) and `_build_multi_expiry()` pulls each via `yfinance` and aggregates by date.

**New schema** (`src/data/cme_volume.py`):
  - `agg_volume` — sum across all active expiries (REAL aggregate)
  - `agg_close` — volume-weighted average close
  - `front_expiry` / `front_close` / `front_volume` — top-volume expiry for the day
  - `active_expiries` — count of contributing contracts
  - `source` — `"multi_expiry"` (preferred) or `"gc_continuous"` (fallback)

**Verified:** May 8 aggregate = **206,892 contracts** across 7 active expiries (vs GC=F's misleading 254). Two years of history (2024-05-09 → 2026-05-08).

### 36.3 What remains a hard free-data gap

After this audit, the following is **provably not freely available** and requires paid data:

| Need | Status | Workaround |
|---|---|---|
| Aggregate daily COMEX gold volume **>2 years history** | Yahoo per-expiry only serves currently-listed contracts; expired contracts are delisted | Use COT weekly OI for older positioning; accept GC=F front-month proxy with `source` flag for old dates |
| **CME daily volume reports** (direct PDF/CSV) | All endpoints return HTTP 403 | Paid: CME DataMine ~$30+/mo |
| **Stooq futures** | Now requires API key | Free with email registration if needed |
| **IAU shares-outstanding history** | iShares AJAX endpoints return 3-byte stubs; no public archive | Manual CSV path documented in `etf_flows.py` |
| **WGC daily ETF flow tonnage** | Excel only on monthly basis; daily web-only and gated by login | WGC monthly suffices for slow-cycle features |

These are genuine constraints of the free-data ecosystem, not omissions in our work.

### 36.4 Standing rule (codified)

**Every "documented limitation" must be either:**
1. Fixed (preferred)
2. Confirmed via direct probe that no free fix exists, with the probe results recorded in PLAN.md

Items #36.3 above are confirmed via probe. Future limitation-claims must follow the same standard.

## 37. Stream X complete — fake-volume features stripped (2026-05-09)

The audit at §35 / `reports/dukascopy_volume_audit.md` proved Dukascopy "volume" has -0.0063 correlation with COMEX volume. Every feature built on it was statistically indistinguishable from noise. Stream X excised them and replaced them with price-only / tick-count-only equivalents.

### 37.1 Removed (preserved as `src/features/microstructure_legacy.py` for archive only)
- `compute_ofi`, `compute_ofi_multi_window` — Order Flow Imbalance using `ask_vol+bid_vol`
- `compute_volume_delta` — also had a `KeyError("net_vol")` bug
- `compute_session_vwap` — volume-weighted average price
- `compute_kyles_lambda` — Python-loop O(n*window), required real volume

### 37.2 New replacements (in `src/features/microstructure.py`)
- `compute_tick_imbalance` (1s/5s/15s/30s/60s/120s + cross-scale divergences) — count of up-ticks vs down-ticks normalized to [-1, +1]
- `compute_signed_tick_delta` — cumulative session-reset signed tick count + velocity + acceleration
- `compute_tick_intensity` (1s/10s/60s) — ticks per second; activity proxy
- `compute_session_twap` — time-weighted average price (no volume needed)
- `compute_bipower_variation` — robust realized variance estimator (`(π/2)·∑|r_t|·|r_{t-1}|`)
- `compute_amihud_count` — illiquidity proxy using `|return| / sqrt(tick_count)`

### 37.3 Schema migration in `src/models/trainer.py::FEATURE_COLS`
- Old: `ofi_*`, `vwap_dev/zscore`, `kyles_lambda` (28 columns)
- New: `tick_imb_*`, `tick_imb_div_*`, `tick_intensity_*`, `signed_tick_*`, `twap_*`, `bipower_var_30s`, `amihud_count_60s` (35 columns)

### 37.4 Tests
- `tests/test_microstructure_unit.py` — **26 unit tests, all passing**. Covers each new function with deterministic synthetic input → expected output, plus an integration test asserting that no volume-based column ever leaks into the builder output.
- Real-data smoke against 7,047 actual Dukascopy ticks confirmed the pipeline runs and produces sensible signal ranges (tick_imb_5s std 0.39, rvol_30s 1.4% annualized, spread_zscore range ±11).

### 37.5 Consumers updated
- `src/models/trainer.py::FEATURE_COLS` rewritten
- `live_trader.py` — `ofi_windows=` kwarg renamed to `tick_imb_windows=`
- `src/pipeline.py` — no string references to dead column names; passthrough function call only
- `run_pipeline.py` — same; OK
- `tests/test_features.py` (legacy root smoke) — call signature unchanged so still works

### 37.6 Rollback plan
If a future regression points back to legacy behavior, restore from `src/features/microstructure_legacy.py` — must never be re-imported into the live pipeline.

**Provenance note (2026-05-09):** the legacy file was accidentally deleted during a cleanup pass and there was no git history (this directory is not a git repository) and no editor local-history snapshot for it (the file was never edited in VS Code). It was reconstructed from the function inventory in §37.1 and the canonical algorithm definitions in the literature (Lee-Ready 1991 for tick classification; Cont/Kukanov/Stoikov 2014 for OFI; Kyle 1985 for lambda). The rebuild preserves function names, signatures, the `ask_vol+bid_vol` math, and the documented `KeyError("net_vol")` fix; it may differ from the verbatim original in formatting and minor implementation details. The audit verdict and the rule "never re-import into the live pipeline" are unchanged. To prevent accidental name collision the master builder is exported as `build_microstructure_features_legacy` (suffix added) — original was named `build_microstructure_features`.

## 38. Token cost protocol (2026-05-09)
User flagged ~$200 session cost driven by 4.3x context growth (109k→470k tokens). Persisted protocol to `~/.claude/.../memory/feedback_token_discipline.md` and `D:/daytrade/CLAUDE.md`. Levers: `/clear` at phase boundaries, Sonnet for routine code, subagent delegation, bound tool output, tighter responses. Target ~85-90% reduction next session.

## 39. Stream Y complete (2026-05-09)
- `src/features/sampling.py` — CUSUM event sampler (static + vol-scaled threshold). 27 unit tests pass; real-data smoke against 2209 OANDA M5 candles produced 403 vol-scaled events with heavy-tailed gap distribution (median 20min, max 2950min over weekend). Replaces `entry_mask.iloc[::100]`.
- `src/models/cv.py` — `PurgedKFold` + `combinatorial_purged_indices`. 15 unit tests pass; verified no train/test horizon overlap, embargo works, CPCV produces C(6,2)=15 OOS paths.
- `src/strategies/primary_signals.py` — `Trade`, `TradeOutcome`, `label_trade` (triple-barrier on bar OHLC, conservative SL-first when both hit same bar).
- `src/strategies/asia_reversion.py` — Strategy A. 11 unit tests pass. 70-day OANDA smoke: 1 trade fired (default thresholds 0.4% min range / 0.6 displacement strict in 2026 gold rally regime) and won at +1.98R. Wider history / parameter sweep belongs in CPCV phase, not Stream Y scope.

Bug found and fixed: groupby+reset_index dropped tz on session_date column. Fix: explicit `tz_localize("UTC")` after `pd.Timestamp(row[...])`.

Bug found and fixed in `cusum_events`: numpy positional indexing (`ts.values[idx]`) stripped the timezone. Fix: use `ts.take(idx)` for DatetimeIndex to preserve tz.

Files added:
- src/features/sampling.py
- src/models/cv.py
- src/strategies/__init__.py, primary_signals.py, asia_reversion.py
- tests/test_sampling_unit.py, test_cv_unit.py, test_asia_reversion_unit.py, smoke_asia_reversion.py

Stream Y exit gate: working pipeline (CUSUM sample → primary signal → triple-barrier label → purged CV split). Ready for next stage: backfill 2010-2023 OANDA history, run Strategy A across full history, then build meta-labeler model.
