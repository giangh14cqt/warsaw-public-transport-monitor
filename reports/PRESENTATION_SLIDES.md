# Warsaw Public Transport Telemetry & Delay Attribution
## Econometric Benchmarking & Explainable AI (xAI) Diagnostics

**Master's Thesis Presentation | University of Warsaw (UW)**  
**Author**: Giang Truong Do  
**Advisor & Department**: Faculty of Economic Sciences & Data Science  
**Date**: December 2026  

---

## Slide 1: Problem Statement & Research Objectives

### The Challenge of Urban Transit Delays
- Public transit delays are non-linear and driven by complex interactions:
  - **Operational disruptions**: Vehicle bunching and autoregressive delays carried over from prior stops.
  - **Infrastructure bottlenecks**: Traffic signal friction and conflicts in mixed street traffic.
  - **Weather dynamics**: Rain onset, precipitation accumulation, and cold-weather road adhesion.
- **Core Research Questions**:
  1. *How do weather shocks and road bottlenecks propagate through urban transit networks?*
  2. *How effectively does dedicated public transit infrastructure buffer against operational shocks?*
  3. *Can explainable machine learning uncover root causes and evaluate actionable operational remedies?*

---

## Slide 2: End-to-End Pipeline Architecture

```text
[Track B: Warsaw City API (10s Grid)]      [Track A: GTFS-RT Protobuf (30s)]
  │ (dane.um.warszawa.pl bus & tram)          │ (api.zbiorkom.live baseline)
  ▼                                           ▼
[Bronze Daily Parquet Store]               [Raw Hive Parquet Partitions]
  │ (616.0M GPS fixes across 61 days)         │
  ▼                                           │
[Silver Kinematic Trajectories]               │
  │ (480.3M GPS fixes, DST-safe, <=300s age)  │
  ▼                                           │
[Gold Reconstructed Stop Events] ─────────────┘
  │ (42.06M arrival/departure events across 1,658,565 trips)
  ▼
[Embedded Zero-Lock DuckDB Equi-Join Streaming Fusion]
   ├── IMGW-PIB & Open-Meteo Weather (Warszawa-Okęcie WMO 12375, 2,523 hrs, 1h/3h lags)
   ├── Citywide OSM Road Network (10,081 links, 4,179 signals)
   ├── Polish School & Holiday Calendar (All Saints' Day & Independence Day)
   └── Metro M1/M2 Station Buffers & Transfer Hub Centrality
  ▼
[Full-Dataset & Multi-Dimensional Stratified IPS Weighting]
   └── 34.10M adjacent stop-to-stop observations (100% range-invariant features)
  ▼
[Purged Temporal Block Validation (30m Embargo + Winsorization + Huber Loss)]
   ├── Econometric TWFE Baseline (Weighted Least Squares + Route-Clustered CRVE)
   ├── Non-Linear Gradient Boosters (LightGBM & CatBoost with Huber Loss δ=60s)
   └── xAI Suite (TreeSHAP, ALE Curves, 2D Interactions, DiCE Counterfactuals)
```

---

## Slide 3: Telemetry & Feature Engineering Scale

- **Observed Ground-Truth Tier (Track B Historian, Oct 18 – Dec 17, 2026 — 61 Days)**:
  - **Bronze Daily Parquet**: **616,002,763 raw GPS fixes** unpacked into fast daily Parquet partitions.
  - **Silver Trajectories**: **480,294,862 GPS fixes** deduplicated, DST-fold resolved, stale fixes filtered ($\le 300\text{s}$), overnight `N`-line trips matched, with vectorized kinematic velocity & acceleration (**10.2× speedup**).
  - **Gold Stop Events**: **42,063,840 reconstructed stop arrival/departure events** (`38,259,848` `STOPPED`) across **1,658,565 service-dated trips** with sub-10s linear interpolation, single-vehicle trip enforcement, and 100% active calendar compliance.
- **Multi-Source Spatiotemporal Feature Mart (`feature_mart_observed.parquet`, 34,095,222 rows)**:
  - Operational: `prev_stop_delay`, `prev2_stop_delay`, date-partitioned deterministic `headway_deviation`, `trip_progress`.
  - Infrastructure: `lane_capacity`, `signalized_intersection_count`, `actual_path_length_meters`, `tortuosity_ratio`, `is_dedicated_right_of_way`.
  - Transfer Hubs: `interchange_line_count`, `is_metro_proximity` (300m buffer to 39 M1/M2 stations).
  - Decomposed Weather (`Warszawa-Okęcie WMO 12375`): `precipitation_mm`, `precip_lag_1h`, `precip_3h_cumulative`, `freezing_rain_flag`, `temperature_c`, `wind_speed_ms` (spanning autumn `6.4°C` → early winter `0.7°C`).
- **Multi-Month Scalability**: DuckDB hash-equi joins (**34.10M rows fused in 249.6s**), memory-safe column/cohort pushdown (`float32`/category), and 100% bit-exact historical feature invariance under date-range expansion.

---

## Slide 4: Validation Strategy: Zero Data Leakage & Debiasing

### 1. Full-Dataset & Multi-Dimensional Stratified IPS Weighting
- **Full-Scale Evaluation**: Evaluated across all **34,095,222** fused records (`Train = 20,392,153`, `Val = 6,772,476`, `Test = 6,786,531`), alongside 12-cell orthogonal stratified sampling ($\text{Weather} \times \text{ROW} \times \text{Peak}$).
- **Normalized Inverse Probability of Sampling (IPS) Weights**:
  $$w_i = \frac{N_{\text{pop}, k} / N_{\text{pop}, \text{total}}}{N_{\text{sample}, k} / N_{\text{sample}, \text{total}}}$$
  Applied in Weighted Least Squares (WLS) TWFE regression and gradient boosting.

### 2. Boundary-Scoped Purged Temporal Block Splitting
- **Trip Boundary Purging**: Active vehicle trips crossing split boundaries within $\pm 4\text{h}$ (`Train–Val = 1,196`, `Val–Test = 1,152`) are completely dropped without discarding recurring weekday `trip_id`s on other service dates.
- **Embargo Buffering**: 30-minute blackout window between train, validation, and test sets.
- **In-Fold Winsorization & Huber Loss**: Features and training targets winsorized strictly on training folds; Huber loss ($\delta=120.0\text{s}$) prevents quadratic penalty blowups on extreme delay shocks.

---

## Slide 5: Model Benchmark Performance

### Hold-Out Test Results ($N_{\text{test}}=6{,}786{,}531$ Full Dataset, Target: $\Delta t_{\text{run}}$, Cleaned Layovers)

| Transit Cohort | Model Architecture | Test MAE | Test RMSE | Median AE | WAPE | Test $R^2$ | Dry MAE | Rain MAE | Peak MAE | Off-Peak MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pooled** *(All, $6.79\text{M}$)* | **TWFE Panel (WLS)** | 28.14s | 43.48s | 19.35s | 98.46% | +0.0213 | 28.01s | 28.47s | 31.10s | 26.46s |
| | **LightGBM (Huber)** | **26.16s** | **41.45s** | **17.37s** | **91.53%** | **+0.1106** | **26.04s** | **26.46s** | **29.06s** | **24.51s** |
| | **CatBoost (Huber)** | 26.80s | 42.20s | 17.87s | 93.80% | +0.0779 | 26.68s | 27.14s | 29.79s | 25.11s |
| **Urban Tram** *($1.79\text{M}$)* | **TWFE Panel (WLS)** | 24.54s | 34.94s | 16.99s | 98.95% | +0.0150 | 24.54s | 24.54s | 25.09s | 24.20s |
| | **LightGBM (Huber)** | **19.91s** | **29.35s** | **13.53s** | **80.26%** | **+0.3051** | **19.87s** | **19.99s** | **20.56s** | **19.50s** |
| | **CatBoost (Huber)** | 21.25s | 30.67s | 14.96s | 85.69% | +0.2412 | 21.24s | 21.30s | 21.93s | 20.83s |
| **Urban Bus** *($4.41\text{M}$)* | **TWFE Panel (WLS)** | 29.57s | 46.55s | 20.02s | 98.18% | +0.0192 | 29.38s | 30.07s | 33.62s | 27.28s |
| | **LightGBM (Huber)** | **27.44s** | **44.41s** | **17.78s** | **91.11%** | **+0.1073** | **27.26s** | **27.93s** | **31.41s** | **25.20s** |
| | **CatBoost (Huber)** | 28.11s | 45.25s | 18.20s | 93.34% | +0.0732 | 27.92s | 28.62s | 32.17s | 25.82s |
| **Suburban Bus** *($473\text{k}$)* | **TWFE Panel (WLS)** | 28.07s | 43.16s | 20.29s | 97.72% | +0.0276 | 27.85s | 28.66s | 31.20s | 26.26s |
| | **LightGBM (Huber)** | **23.92s** | **38.71s** | **16.66s** | **83.26%** | **+0.2179** | **23.73s** | **24.41s** | **26.76s** | **22.27s** |
| | **CatBoost (Huber)** | 25.46s | 40.60s | 17.94s | 88.62% | +0.1394 | 25.24s | 26.03s | 28.48s | 23.71s |
| **Night Bus** *($116\text{k}$)* | **TWFE Panel (WLS)** | 26.21s | 35.49s | 21.20s | 99.09% | +0.0120 | 26.29s | 25.79s | — | 26.21s |
| | **LightGBM (Huber)** | **21.72s** | **30.29s** | **17.20s** | **82.11%** | **+0.2804** | **21.80s** | **21.29s** | — | **21.72s** |
| | **CatBoost (Huber)** | 23.59s | 32.41s | 18.85s | 89.17% | +0.1761 | 23.66s | 23.21s | — | 23.59s |

### Key Empirical Findings:
1. **Non-Linear Boost over Linear TWFE**: On first-differenced link running delay ($\Delta t_{\text{run}}$), LightGBM increases out-of-sample $R^2$ by **5.2x to 23.4x** over TWFE ($+0.1106$ vs $+0.0213$ pooled; $+0.3051$ on Urban Trams; $+0.2804$ on Night Buses; $+0.2179$ on Suburban Buses) while maintaining strong autumn-to-winter WAPE (**91.53% pooled**, **91.11% Urban Bus**, **83.26% Suburban Bus**).
2. **Infrastructure Isolation Advantage**: Urban trams on dedicated tracks achieve the lowest errors (**LightGBM MAE = 19.91s**, **MedAE = 13.53s**, **WAPE = 80.26%**, **$R^2 = +0.3051$**; validation $R^2 = +0.3891$ / WAPE `74.70%`)—confirming physical segregation insulates transit from winter traffic volatility.
3. **Diurnal Peak & Rain Disparity**: Rush hour increases Urban Bus MAE by **+6.21s/stop** (`25.20s` $\to$ `31.41s`) and Suburban Bus MAE by **+4.49s/stop** (`22.27s` $\to$ `26.76s`) vs only **+1.06s/stop** on segregated Urban Trams (`19.50s` $\to$ `20.56s`), while rainy conditions elevate mixed-traffic bus errors (`27.93s` vs `27.26s` Urban Bus) with virtually zero wet-weather gap on Trams (`19.99s` vs `19.87s`).

---

## Slide 6: Econometric Panel Specification (TWFE with WLS & CRVE)

### Model Specification
$$\Delta t_{\text{run}, ist} = \alpha_i + \lambda_t + \beta_1 \text{Signals}_{is} + \beta_2 \text{Lanes}_{is} + \beta_3 \text{Length}_{is} + \beta_4 \text{Progress}_{ist} + \epsilon_{ist}$$
- Estimated via **Weighted Least Squares (WLS)** with vectorized multi-way fixed-effects demeaning (`route_id` $\times$ `hour_of_day`, $N = 20{,}392{,}153$ training rows) and float64 chunked normal equations.
- **Variance Decomposition**:
  - Pooled TWFE: Overall $R^2 = 0.0236$, Within-$R^2 = 0.0090$ (Hold-out Test $R^2 = 0.0213$).
  - Suburban Bus TWFE: Overall $R^2 = 0.0318$, Within-$R^2 = 0.0141$ (Hold-out Test $R^2 = 0.0276$).
- **Non-Linear Advantage of Tree Boosters**: Linear TWFE assumes additive shocks across heterogeneous road links. Gradient boosting captures non-linear signal, tortuosity, and upstream recovery thresholds, reaching $R^2 = 0.3051$ on trams, $0.2804$ on night buses, and $0.2179$ on suburban buses.

---

## Slide 7: Global & Cohort-Stratified Delay Attribution (TreeSHAP)

### Decomposing Delay Drivers Across Pooled & Modal Cohorts ($\max |\Delta| \le 2.8 \times 10^{-13}\text{s}$)

| Policy Domain Group | Pooled ($+4.90\text{s}$) | Urban Tram ($+2.51\text{s}$) | Urban Bus ($+6.70\text{s}$) | Suburban Bus ($+6.19\text{s}$) | Night Bus ($+3.32\text{s}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Infrastructure Geometry** | **25.9%** | **28.8%** | **32.1%** | **28.8%** | **37.7%** |
| **Infrastructure Bottlenecks** | **16.5%** | **22.6%** | **16.3%** | **20.6%** | **16.3%** |
| **Operational Delay Propagation** | **11.8%** | **15.2%** | **9.5%** | **14.8%** | **13.9%** |
| **Operational Dispatch Regularity** | **10.6%** | **11.1%** | **10.7%** | 5.0% | 4.6% |
| **Meteorological Conditions** | **8.0%** | 8.0% | **10.5%** | 6.9% | **10.9%** |
| **Operational Schedule Profile** | 6.5% | 6.6% | **8.4%** | **11.0%** | **9.6%** |
| **Temporal Congestion Peaks** | 6.4% | 2.9% | **8.3%** | **7.8%** | 2.5% |

- **Urban Tram**: Driven by signalized intersections (`15.4%`) and rail dispatch & upstream propagation (`prev_stop_delay` `15.2%`, `headway_deviation` `11.1%`), insulated from peak road congestion (`2.9%`).
- **Urban vs. Suburban Bus**: Urban buses are shaped by corridor geometry (`32.1%`), signals (`11.9%`), headway bunching (`10.7%`), weather (`10.5%`), and winter rush-hour peaks (`8.3%`); suburban buses are dominated by arterial signals (`16.2%` #1 feature) and commuter peaks (`7.8%`).
- **Night Bus (`N01–N95`)**: Free of rush-hour congestion, route geometry (`37.7%`), schedule pacing (`prev_stop_delay` `13.9%`, `trip_progress` `9.6%`), and winter nocturnal meteorology (`10.9%`) govern link running times.

*Exhibit*: `reports/figures/xai/shap_beeswarm_summary.png`, `reports/figures/xai/shap_group_comparison_by_cohort.png`, `reports/figures/xai/shap_beeswarm_{urban_tram,urban_bus,suburban_bus,night_bus}.png`

---

## Slide 8: Non-Linear Threshold Detection (ALE Curves)

### Identifying Operational Tipping Points
1. **Early Pacing, Slack Recovery & Saturation (`prev_stop_delay`)**:
   - Vehicles $>60\text{s}$ ahead of schedule (`-79.0s` threshold) lose their lead on the next link (`+13s` to `+31s`), consistent with early-running avoidance (hypothesis); moderate delays (`0s–250s`) trigger `-3.7s/link` schedule recovery before saturating under severe gridlock (`>300s`).
2. **Route Progress Congestion Transitions (`trip_progress`)**:
   - Initial departure merge friction (`+3s` to `+5s`) transitions at `0.10–0.25` route completion into steady mid-route schedule recovery (`-0.5s` to `-1.4s`).
3. **Dedicated Right-of-Way (ROW) Protection (`is_dedicated_right_of_way`)**:
   - Provides a negative step-function reduction in link delay escalation across operating conditions.

*Exhibit*: `reports/figures/xai/ale_trip_progress.png`, `reports/figures/xai/ale_prev_stop_delay.png`

---

## Slide 9: Infrastructure Buffering & 2D Interactions

### Does Dedicated Infrastructure Protect Against Operational Shocks?
- **Pairwise SHAP Interaction Matrix**: $\Phi_{i, j}(x)$ exported to `reports/tables/xai/shap_interaction_matrix.csv`.
- **Empirical Buffering Metrics**:
  - **Upstream Delay (`prev_stop_delay`)**: Dedicated ROW mitigates **3.38s per stop link (57.8% reduction)** of delay escalation under upstream congestion shocks.
  - **Precipitation Shocks (`precipitation_mm`)**: Dedicated ROW saves **2.58s/link (42.9% reduction)** during wet-weather operations.
  - **Segment Distance & Signals (`segment_length_meters`, `signalized_intersection_count`)**: Dedicated ROW saves **3.00s/link (57.3% reduction)** on long segments and **1.86s/link (18.0% reduction)** across high-signal corridors.

*Exhibit*: `reports/figures/xai/interaction_headway_deviation_vs_dedicated_row.png`

---

## Slide 10: Actionable Counterfactual Remedies (DiCE)

### Operational Remedies for Delayed Vehicles (50 Severe Incident Case Studies, Mean Delay 489.0s)

| Operational Remedy | Mean Delay Reduction | On-Time Restoration Rate ($\le 120$s) |
| :--- | :--- | :--- |
| **Dedicated ROW Upgrade ($ROW \to 1$)** | **+1.06s / stop link** saved | **0.0%** (single link cannot erase 8.2 min of prior delay) |
| **Dynamic Headway Regularization** | **+1.99s / stop link** saved | **0.0%** (prevents bunching escalation per stop) |
| **Transit Signal Priority ($TSP$)** | **+1.54s / stop link** saved | **0.0%** (cumulative corridor savings ~38s per 25-stop trip) |
| **Upstream Delay Absorption (Turnaround Recovery)** | **+306.55s / incident** saved | **40.0%** (absorbs accumulated backlog at turnaround/hubs) |
| **Joint Multimodal Remedy** | **+312.79s / incident** saved | **40.0%** (highest recovery + downstream link resilience) |

- **Key Policy Takeaway**: Link-level physical & signal upgrades (headway pacing + TSP + dedicated ROW) prevent incremental delay accumulation along a 25-stop corridor (~65–115s cumulative trip savings) and buffer against upstream, precipitation, and signal shocks (18%–58% reduction), while turnaround schedule recovery absorption restores **40.0%** of severely delayed winter trips to on-time status.

*Exhibit*: `reports/figures/xai/counterfactual_policy_impact.png`, `reports/figures/xai/counterfactual_case_study.png`

---

## Slide 11: Policy Recommendations for Warsaw ZTM

1. **Implement Dynamic Headway Pacing**:
   - Shift dispatch optimization from static schedule adherence to active headway holding at major transfer hubs (e.g., Rondo Daszyńskiego, Dworzec Centralny) to prevent delay cascading.
2. **Target Dedicated ROW Upgrades**:
   - Prioritize bus lane allocation on mixed-traffic corridors with severe peak and wet-weather sensitivity (Urban & Suburban feeder corridors, Puławska, Al. Jerozolimskie).
3. **Deploy Corridor-Wide Transit Signal Priority (TSP)**:
   - Target TSP green-extension at high-density signalized intersections ($\ge 5$ signals/link) to save ~2.1–3.5s per link (~55–85s per 25-stop route).

---

## Slide 12: Engineering & Open Science Deliverables

- **Codebase**: Fully reproducible, modular Python package.
- **Production Daemons**: 10s Warsaw City API poller (`historian_daemon.py`) + GTFS-RT poller (`collector_daemon.py`) with automated daily Parquet materialization.
- **Scalability**: Vectorized NumPy Silver/Gold reconstruction (**10.2× / 5.0× speedups** with multi-core parallelism), DuckDB hash-equi joins (**34.10M rows fused in 249.6s**), and memory-safe DuckDB cohort pushdown + vectorized TWFE (full 34.1M benchmark in **11.7 min** on 16 GB RAM).
- **Unit & Integration Test Suite**: **100% pass rate across all unit and integration tests**.
- **Open Access**: Complete codebase, data pipelines, and documentation hosted at:  
  [`https://github.com/giangh14cqt/warsaw-public-transport-monitor`](https://github.com/giangh14cqt/warsaw-public-transport-monitor)

---

## Questions & Discussion
*Thank you!*
