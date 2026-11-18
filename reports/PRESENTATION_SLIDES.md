# Warsaw Public Transport Telemetry & Delay Attribution
## Econometric Benchmarking & Explainable AI (xAI) Diagnostics

**Master's Thesis Presentation | University of Warsaw (UW)**  
**Author**: Giang Truong Do  
**Advisor & Department**: Faculty of Economic Sciences & Data Science  
**Date**: November 2026  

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
  │ (307.7M GPS fixes across 31 days)         │
  ▼                                           │
[Silver Kinematic Trajectories]               │
  │ (266.8M GPS fixes, DST-safe, <=300s age)  │
  ▼                                           │
[Gold Reconstructed Stop Events] ─────────────┘
  │ (21.84M arrival/departure events across 844,481 trips)
  ▼
[Embedded Zero-Lock DuckDB Equi-Join Streaming Fusion]
   ├── IMGW-PIB & Open-Meteo Weather (Warszawa-Okęcie WMO 12375, 1,803 hrs, 1h/3h lags)
   ├── Citywide OSM Road Network (10,081 links, 4,179 signals)
   ├── Polish School & Holiday Calendar (All Saints' Day & Independence Day)
   └── Metro M1/M2 Station Buffers & Transfer Hub Centrality
  ▼
[Full-Dataset & Multi-Dimensional Stratified IPS Weighting]
   └── 18.33M adjacent stop-to-stop observations (100% range-invariant features)
  ▼
[Purged Temporal Block Validation (30m Embargo + Winsorization + Huber Loss)]
   ├── Econometric TWFE Baseline (Weighted Least Squares + Route-Clustered CRVE)
   ├── Non-Linear Gradient Boosters (LightGBM & CatBoost with Huber Loss δ=60s)
   └── xAI Suite (TreeSHAP, ALE Curves, 2D Interactions, DiCE Counterfactuals)
```

---

## Slide 3: Telemetry & Feature Engineering Scale

- **Observed Ground-Truth Tier (Track B Historian, Oct 18 – Nov 17, 2026 — 31 Days)**:
  - **Bronze Daily Parquet**: **307,732,570 raw GPS fixes** unpacked into fast daily Parquet partitions.
  - **Silver Trajectories**: **266,782,910 GPS fixes** deduplicated, DST-fold resolved, stale fixes filtered ($\le 300\text{s}$), overnight `N`-line trips matched, with vectorized kinematic velocity & acceleration (**10.2× speedup**).
  - **Gold Stop Events**: **21,840,401 reconstructed stop arrival/departure events** (`20,260,739` `STOPPED`) across **844,481 service-dated trips** with sub-10s linear interpolation, single-vehicle trip enforcement, and 100% active calendar compliance.
- **Multi-Source Spatiotemporal Feature Mart (`feature_mart_observed.parquet`, 18,329,075 rows)**:
  - Operational: `prev_stop_delay`, `prev2_stop_delay`, date-partitioned deterministic `headway_deviation`, `trip_progress`.
  - Infrastructure: `lane_capacity`, `signalized_intersection_count`, `actual_path_length_meters`, `tortuosity_ratio`, `is_dedicated_right_of_way`.
  - Transfer Hubs: `interchange_line_count`, `is_metro_proximity` (300m buffer to 39 M1/M2 stations).
  - Decomposed Weather (`Warszawa-Okęcie WMO 12375`): `precipitation_mm`, `precip_lag_1h`, `precip_3h_cumulative`, `freezing_rain_flag`, `temperature_c`, `wind_speed_ms`.
- **Multi-Month Scalability**: DuckDB hash-equi joins (**18.33M rows fused in 89.4s**), memory downcasting (`downcast_dataframe`), and 100% bit-exact historical feature invariance under date-range expansion.

---

## Slide 4: Validation Strategy: Zero Data Leakage & Debiasing

### 1. Full-Dataset & Multi-Dimensional Stratified IPS Weighting
- **Full-Scale Evaluation**: Evaluated across all **18,329,075** fused records (`Train = 10,952,760`, `Val = 3,591,634`, `Test = 3,630,673`), alongside 12-cell orthogonal stratified sampling ($\text{Weather} \times \text{ROW} \times \text{Peak}$).
- **Normalized Inverse Probability of Sampling (IPS) Weights**:
  $$w_i = \frac{N_{\text{pop}, k} / N_{\text{pop}, \text{total}}}{N_{\text{sample}, k} / N_{\text{sample}, \text{total}}}$$
  Applied in Weighted Least Squares (WLS) TWFE regression and gradient boosting.

### 2. Boundary-Scoped Purged Temporal Block Splitting
- **Trip Boundary Purging**: Active vehicle trips crossing split boundaries within $\pm 4\text{h}$ (`Train–Val = 2,238`, `Val–Test = 970`) are completely dropped without discarding recurring weekday `trip_id`s on other service dates.
- **Embargo Buffering**: 30-minute blackout window between train, validation, and test sets.
- **In-Fold Winsorization & Huber Loss**: Features and training targets winsorized strictly on training folds; Huber loss ($\delta=60.0\text{s}$) prevents quadratic penalty blowups on extreme delay shocks.

---

## Slide 5: Model Benchmark Performance

### Hold-Out Test Results ($N_{\text{test}}=3{,}630{,}673$ Full Dataset, Target: $\Delta t_{\text{run}}$, Cleaned Layovers)

| Transit Cohort | Model Architecture | Test MAE | Test RMSE | Median AE | WAPE | Test $R^2$ | Dry MAE | Rain MAE | Peak MAE | Off-Peak MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pooled** *(All, $3.63\text{M}$)* | **TWFE Panel (WLS)** | 26.20s | 38.40s | 18.60s | 100.04% | +0.0109 | 26.14s | 26.60s | 28.18s | 25.07s |
| | **LightGBM (Huber)** | **23.94s** | **35.93s** | **16.34s** | **91.38%** | **+0.1342** | **23.87s** | **24.32s** | **25.82s** | **22.85s** |
| | **CatBoost (Huber)** | 24.61s | 36.73s | 16.81s | 93.94% | +0.0949 | 24.54s | 24.99s | 26.57s | 23.48s |
| **Urban Tram** *($925\text{k}$)* | **TWFE Panel (WLS)** | 24.40s | 34.52s | 16.90s | 98.79% | +0.0230 | 24.35s | 24.72s | 24.69s | 24.22s |
| | **LightGBM (Huber)** | **18.48s** | **27.17s** | **12.65s** | **74.79%** | **+0.3945** | **18.41s** | **18.83s** | **18.83s** | **18.25s** |
| | **CatBoost (Huber)** | 20.20s | 29.06s | 14.13s | 81.77% | +0.3077 | 20.13s | 20.58s | 20.58s | 19.96s |
| **Urban Bus** *($2.38\text{M}$)* | **TWFE Panel (WLS)** | 26.76s | 39.75s | 18.77s | 100.22% | +0.0079 | 26.68s | 27.22s | 29.48s | 25.18s |
| | **LightGBM (Huber)** | **24.46s** | **37.20s** | **16.39s** | **91.61%** | **+0.1309** | **24.38s** | **24.91s** | **27.10s** | **22.93s** |
| | **CatBoost (Huber)** | 25.06s | 38.04s | 16.69s | 93.86% | +0.0913 | 24.98s | 25.52s | 27.76s | 23.50s |
| **Suburban Bus** *($256\text{k}$)* | **TWFE Panel (WLS)** | 26.59s | 39.03s | 19.74s | 99.19% | +0.0169 | 26.54s | 26.89s | 28.75s | 25.37s |
| | **LightGBM (Huber)** | **22.52s** | **34.38s** | **16.36s** | **83.98%** | **+0.2371** | **22.46s** | **22.82s** | **24.41s** | **21.45s** |
| | **CatBoost (Huber)** | 24.00s | 36.12s | 17.61s | 89.52% | +0.1584 | 23.95s | 24.29s | 26.03s | 22.85s |
| **Night Bus** *($64\text{k}$)* | **TWFE Panel (WLS)** | 26.44s | 35.28s | 21.68s | 100.62% | +0.0179 | 26.48s | 26.29s | — | 26.44s |
| | **LightGBM (Huber)** | **21.55s** | **29.54s** | **17.38s** | **82.02%** | **+0.3116** | **21.56s** | **21.52s** | — | **21.55s** |
| | **CatBoost (Huber)** | 23.42s | 31.74s | 18.96s | 89.14% | +0.2051 | 23.42s | 23.41s | — | 23.42s |

### Key Empirical Findings:
1. **Non-Linear Boost over Linear TWFE**: On first-differenced link running delay ($\Delta t_{\text{run}}$), LightGBM increases out-of-sample $R^2$ by **12.3x to 17.4x** over TWFE ($+0.1342$ vs $+0.0109$ pooled; $+0.3945$ on Urban Trams; $+0.3116$ on Night Buses; $+0.2371$ on Suburban Buses).
2. **Infrastructure Isolation Advantage**: Urban trams on dedicated tracks achieve the lowest errors (**LightGBM MAE = 18.48s**, **MedAE = 12.65s**, **WAPE = 74.79%**, **$R^2 = +0.3945$**)—confirming physical segregation insulates transit from traffic volatility.
3. **Diurnal Peak & Rain Disparity**: Rush hour increases Urban Bus MAE by **+4.17s/stop** (`22.93s` $\to$ `27.10s`) and Suburban Bus MAE by **+2.96s/stop** (`21.45s` $\to$ `24.41s`) vs only **+0.58s/stop** on segregated Urban Trams (`18.25s` $\to$ `18.83s`), while rainy conditions consistently elevate daytime link errors (`24.32s` Rain vs `23.87s` Dry pooled).

---

## Slide 6: Econometric Panel Specification (TWFE with WLS & CRVE)

### Model Specification
$$\Delta t_{\text{run}, ist} = \alpha_i + \lambda_t + \beta_1 \text{Signals}_{is} + \beta_2 \text{Lanes}_{is} + \beta_3 \text{Length}_{is} + \beta_4 \text{Progress}_{ist} + \epsilon_{ist}$$
- Estimated via **Weighted Least Squares (WLS)** with iterative multi-way fixed-effects demeaning (`route_id` $\times$ `hour_of_day`, $N = 10{,}952{,}760$ training rows) and route-clustered CRVE standard errors.
- **Variance Decomposition**:
  - Pooled TWFE: Overall $R^2 = 0.0252$, Within-$R^2 = 0.0089$ (Hold-out Test $R^2 = 0.0109$).
  - Suburban Bus TWFE: Overall $R^2 = 0.0340$, Within-$R^2 = 0.0153$ (Hold-out Test $R^2 = 0.0169$).
- **Non-Linear Advantage of Tree Boosters**: Linear TWFE assumes additive shocks across heterogeneous road links. Gradient boosting captures non-linear signal, tortuosity, and upstream recovery thresholds, reaching $R^2 = 0.3945$ on trams, $0.3116$ on night buses, and $0.2371$ on suburban buses.

---

## Slide 7: Global & Cohort-Stratified Delay Attribution (TreeSHAP)

### Decomposing Delay Drivers Across Pooled & Modal Cohorts ($\max |\Delta| \le 2.6 \times 10^{-13}\text{s}$)

| Policy Domain Group | Pooled ($+5.11\text{s}$) | Urban Tram ($+2.88\text{s}$) | Urban Bus ($+6.55\text{s}$) | Suburban Bus ($+6.45\text{s}$) | Night Bus ($+3.14\text{s}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Infrastructure Geometry** | **21.9%** | **29.5%** | **26.4%** | **27.3%** | **40.6%** |
| **Infrastructure Bottlenecks** | **15.9%** | **17.8%** | **16.8%** | **22.8%** | **17.4%** |
| **Operational Delay Propagation** | **15.4%** | **16.0%** | **13.7%** | **13.5%** | **12.7%** |
| **Operational Dispatch Regularity** | **12.3%** | **14.3%** | **11.8%** | 3.7% | **7.2%** |
| **Meteorological Conditions** | **11.7%** | 7.4% | **14.7%** | **9.3%** | 5.9% |
| **Operational Schedule Profile** | 6.6% | 5.8% | 7.0% | **8.8%** | **9.3%** |
| **Temporal Congestion Peaks** | 4.3% | 3.6% | 4.7% | **7.6%** | 1.7% |

- **Urban Tram**: Driven by rail dispatch & upstream propagation (`prev_stop_delay` `16.0%`, `headway_deviation` `14.3%`), insulated from peak congestion (`3.6%`).
- **Urban vs. Suburban Bus**: Urban buses show strong weather sensitivity (`14.7%`, late-autumn `temperature_c` `10.6%`) and headway bunching (`11.8%`); suburban buses are dominated by arterial signals (`16.6%` #1 feature) and commuter peak hours (`7.6%`).
- **Night Bus (`N01–N95`)**: Free of rush-hour congestion, route geometry (`40.6%`), schedule pacing (`prev_stop_delay` `12.7%`, `trip_progress` `9.3%`), and *Dworzec Centralny* / Metro hub synchronization (`7.2%` headway + `9.9%` interchange/metro) govern link running times.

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
  - **Upstream Delay (`prev_stop_delay`)**: Dedicated ROW mitigates **2.33s per stop link (192.7% reduction)** of delay escalation under upstream congestion shocks, turning mixed-traffic delay escalation into net link recovery.
  - **Precipitation Shocks (`precipitation_mm`)**: Dedicated ROW saves **1.96s/link (52.3% reduction)** during wet-weather operations.
  - **Segment Distance & Signals (`segment_length_meters`, `signalized_intersection_count`)**: Dedicated ROW saves **1.93s/link (49.5% reduction)** on long segments and **1.88s/link (21.4% reduction)** across high-signal corridors.

*Exhibit*: `reports/figures/xai/interaction_headway_deviation_vs_dedicated_row.png`

---

## Slide 10: Actionable Counterfactual Remedies (DiCE)

### Operational Remedies for Delayed Vehicles (50 Severe Incident Case Studies, Mean Delay 462.4s)

| Operational Remedy | Mean Delay Reduction | On-Time Restoration Rate ($\le 120$s) |
| :--- | :--- | :--- |
| **Dedicated ROW Upgrade ($ROW \to 1$)** | **+0.88s / stop link** saved | **0.0%** (single link cannot erase 7.7 min of prior delay) |
| **Dynamic Headway Regularization** | **+0.94s / stop link** saved | **0.0%** (prevents bunching escalation per stop) |
| **Transit Signal Priority ($TSP$)** | **+2.13s / stop link** saved | **0.0%** (cumulative corridor savings ~53s per 25-stop trip) |
| **Upstream Delay Absorption (Turnaround Recovery)** | **+295.12s / incident** saved | **56.0%** (absorbs accumulated backlog at turnaround/hubs) |
| **Joint Multimodal Remedy** | **+303.82s / incident** saved | **56.0%** (highest recovery + downstream link resilience) |

- **Key Policy Takeaway**: Link-level physical & signal upgrades (TSP + headway pacing + dedicated ROW) prevent incremental delay accumulation along a 25-stop corridor (~65–95s cumulative trip savings) and buffer against upstream, precipitation, and signal shocks (21%–52%+ reduction), while turnaround schedule recovery absorption restores **56.0%** of severely delayed trips to on-time status.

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
- **Scalability**: Vectorized NumPy Silver/Gold reconstruction (**10.2× / 5.0× speedups** with multi-core parallelism) and DuckDB hash-equi joins (**18.33M rows fused in 89.4s**) with 100% bit-exact historical feature invariance.
- **Unit & Integration Test Suite**: **100% pass rate across all unit and integration tests**.
- **Open Access**: Complete codebase, data pipelines, and documentation hosted at:  
  [`https://github.com/giangh14cqt/warsaw-public-transport-monitor`](https://github.com/giangh14cqt/warsaw-public-transport-monitor)

---

## Questions & Discussion
*Thank you!*
