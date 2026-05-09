# Dukascopy Volume Audit

_Generated: 2026-05-09T04:15:21.172601Z_

**Window:** 2026-03-08 -> 2026-05-07

**Overlapping days:** 37

**Dukascopy ticks loaded:** 13,639,233

## Statistics

| Metric | Value |
|---|---|
| Pearson correlation | -0.0063 |
| Spearman correlation | +0.0778 |
| Normalized ratio mean (1.00 = perfect tracking) | +15.1366 |
| Normalized ratio std | +29.1974 |
| Mean abs % divergence | 1426.5% |
| Duka daily vol range | 4 - 197 |
| COMEX daily vol range | 0 - 74,348 |

## Verdict

**HYPOTHESIS CONFIRMED.** Pearson < 0.6 — Dukascopy 'volume' does NOT reliably track real exchange volume. Features built on it are unreliable.

## Daily comparison (head and tail)

```
                     date  duka_volume  duka_ticks  comex_volume  duka_norm  comex_norm  abs_div_pct
2026-03-16 00:00:00+00:00    29.308559      118950           130   0.315273    0.043771   620.284865
2026-03-17 00:00:00+00:00     8.034540       32238           239   0.086428    0.080471     7.402967
2026-03-18 00:00:00+00:00   120.560838      325150          1461   1.296878    0.491915   163.638732
2026-03-19 00:00:00+00:00   135.022927      537270           627   1.452447    0.211109   588.007463
2026-03-20 00:00:00+00:00   125.907751      484545           235   1.354395    0.079124  1611.739908
2026-03-23 00:00:00+00:00   182.409886      794588           544   1.962190    0.183163   971.279128
2026-03-24 00:00:00+00:00   197.352175      703732           378   2.122925    0.127272  1568.027811
2026-03-25 00:00:00+00:00   110.802027      425358           388   1.191902    0.130639   812.366126
2026-03-26 00:00:00+00:00   127.018157      480175          1070   1.366339    0.360266   279.258393
2026-03-27 00:00:00+00:00    89.554130      339089         74348   0.963337   25.032769    96.151695
...
                     date  duka_volume  duka_ticks  comex_volume  duka_norm  comex_norm  abs_div_pct
2026-04-23 00:00:00+00:00   109.622627      443950           292   1.179215    0.098316  1099.417902
2026-04-24 00:00:00+00:00    96.781598      386832            45   1.041083    0.015151  6771.213527
2026-04-27 00:00:00+00:00    76.587378      312241           538   0.823853    0.181143   354.808003
2026-04-28 00:00:00+00:00   103.569788      420468          2660   1.114104    0.895615    24.395486
2026-04-29 00:00:00+00:00   110.507218      436170           507   1.188731    0.170706   596.363269
2026-04-30 00:00:00+00:00   109.993147      444730            77   1.183201    0.025926  4463.815459
2026-05-01 00:00:00+00:00    75.015848      303189           113   0.806948    0.038047  2020.936918
2026-05-04 00:00:00+00:00    96.853539      393826            20   1.041857    0.006734 15371.722532
2026-05-05 00:00:00+00:00    77.689518      308169           426   0.835709    0.143433   482.647651
2026-05-06 00:00:00+00:00     3.736320       15327           212   0.040192    0.071380    43.693133
```

## Methodology

- Dukascopy daily volume = sum of (ask_vol + bid_vol) across all ticks of that UTC day
- COMEX daily volume = Yahoo Finance GC=F daily volume column (front-month contract)
- Both volumes normalized by their own mean before computing day-by-day ratio,
  to compare *shape* rather than absolute level (since units differ)
- Pearson measures linear co-movement; Spearman measures monotonic co-movement
  (robust to outliers and non-linearity)

## Caveats

- Yahoo's GC=F volume is the front-month contract only, not aggregate across
  all expiries. During roll periods, this can underrepresent total open interest.
- Dukascopy 'volume' for OTC XAU/USD is per-tick liquidity estimate; it does not
  represent actual transacted volume on any exchange.
- A correlation < 0.85 is sufficient to demonstrate the hypothesis: Dukascopy
  volume cannot be used as a substitute for real exchange volume in features
  like OFI, Kyle's Lambda, or Volume Delta.
