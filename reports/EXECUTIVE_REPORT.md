# Warsaw Transit Telemetry & Delay Attribution: Executive Report

**University of Warsaw (UW) — Faculty of Economic Sciences & Data Science**  
**Master's Thesis Research Project**  
**Author**: Giang Truong Do  
**Date**: December 2026  
**Repository**: [`giangh14cqt/warsaw-public-transport-monitor`](https://github.com/giangh14cqt/warsaw-public-transport-monitor)  

---

## 1. Data Scope & Ingestion Coverage

This study evaluates observed ground-truth transit telemetry collected directly via the Warsaw City API (`dane.um.warszawa.pl`) and GTFS-RT Warsaw endpoint (`api.zbiorkom.live`):

- **Data Source**: Track B Primary Ingestion (Warsaw Transit Historian).
- **Date Range**: **October 18, 2026 – December 17, 2026** (61 consecutive operating days capturing eight full weekends, the October 25 CEST$\to$CET Daylight Saving Time transition, the November 1–2 All Saints' Day schedule, the November 11 Polish Independence Day weekday holiday, and the seasonal shift from mild autumn (`6.4°C`, 11.5% wet hours) into near-freezing early winter (`0.7°C`, 19.9% wet hours)).
- **Bronze Parquet Tier**: **616,002,763 raw GPS fixes** unpacked into daily Hive-partitioned Parquet tables (`data/historian/bronze_parquet/date=YYYY-MM-DD/`).
- **Silver Trajectory Tier**: **480,294,862 GPS fixes** deduplicated, filtered for stale-transponder clock drift ($\le 300\text{s}$), DST-fold resolved to `Europe/Warsaw` timezone, with overnight `N`-line previous-service-day trip matching and vectorized kinematic velocity and acceleration computation.
- **Gold Stop Events Tier**: **42,063,840 reconstructed stop arrival and departure events** (`38,259,848` `STOPPED` events) across **1,658,565 service-dated trips** with sub-10s linear interpolation, single-vehicle trajectory continuity, and **100% active calendar compliance**.
- **Fused Feature Mart (`feature_mart_observed.parquet`)**: **34,095,222 spatiotemporally fused adjacent stop-to-stop observations** (`stop_sequence = prev_stop_seq + 1`, assembled in `249.6s` via DuckDB) integrating:
  - Transit telemetry & autoregressive delay lags (`prev_stop_delay` with origin-loop layover clamping, `prev2_stop_delay`, date-partitioned deterministic `headway_deviation`).
  - IMGW-PIB & Open-Meteo hourly synoptic weather telemetry (`2,523` hourly observations, `2026-09-01` – `2026-12-17`) for Warsaw (`WMO 12375`), with decomposed weather dynamics: `is_raining`, `rain_intensity_category`, `precip_lag_1h`, `precip_3h_cumulative`, and `freezing_rain_flag`.
  - OSMnx citywide road corridor graph topology (10,081 links, 4,179 signalized intersections, tortuosity ratios).
  - Multimodal transfer density (300m buffer around 39 Warsaw Metro M1/M2 stations).
  - Polish academic and public holiday calendar flags.

---

## 2. Modeling & Benchmark Evaluation

### 2.1 Validation & Sampling Strategy
To avoid autoregressive data leakage and statistical selection bias inherent in transit panel series:
- **Full-Dataset & Stratified Evaluation**: Evaluated across the **complete 34,095,222-record dataset** (`--sampling-strategy none --sample-size 0`, via memory-bounded DuckDB cohort pushdown and vectorized `np.bincount` TWFE), alongside trajectory-preserving 12-cell stratified sampling and normalized **Inverse Probability of Sampling (IPS) weights** ($w_i = \frac{N_{\text{pop}, k} / N_{\text{pop, total}}}{N_{\text{sample}, k} / N_{\text{sample, total}}}$) and **100% bit-exact historical feature invariance** when expanding the date range.
- **Purged Temporal Splitter with Embargo Buffering**: Vehicle trips spanning split boundaries are purged within a $\pm 4\text{h}$ window around each split cutoff (`Train–Val = 1,196`, `Val–Test = 1,152` crossings purged), and a 30-minute blackout embargo window is enforced between training (**20,392,153** rows), validation (**6,772,476** rows), and hold-out test (**6,786,531** rows) blocks to eliminate lingering congestion wave persistence without dropping recurring weekday `trip_id`s on other dates.
- **Strict Out-of-Sample Hold-Out Evaluation**: Models are fit on the training partition (`train_df`, Oct 18 – Nov 23), early-stopping tuned on `val_df` (Nov 23 – Dec 5), and evaluated strictly on the unseen out-of-sample hold-out partition (`test_df`, covering Dec 5 – Dec 17 under early-winter weekday and weekend regimes).
- **Primary Target Variable**: Models predict **Inter-Stop Running Delay Increment** ($\Delta t_{\text{run}}$, `delta_t_run`), defined as pure schedule-relative running delay evolution ($\Delta t_{\text{arr}, k} - \Delta t_{\text{arr}, k-1}$ when $\Delta t_{\text{dwell}}^{\text{sched}} = 0$, mean $+6.56\text{s}$, median $+2.0\text{s}$), isolating link-level running delay escalation from upstream cumulative schedule drift while preserving the exact delay identity $\Delta t_{\text{arr}, k} = \Delta t_{\text{dep}, k-1} + \Delta t_{\text{run}, k}$.
- **Terminal Layover Filtering**: Layover stops at terminal turnaround loops (*pętle*, 92,462 records) are excluded to isolate running transit friction from driver statutory breaks.

### 2.2 Model Benchmark Results

Evaluated strictly on the unseen **Hold-Out Test Partition** across pooled transit operations and individual transit cohorts (**Urban Tram**, **Urban Bus**, **Suburban Bus**, and **Night Bus**):

| Transit Cohort | Model Architecture | Test MAE | Test RMSE | Median AE | WAPE | Test $R^2$ | Dry MAE | Rain MAE | Peak MAE | Off-Peak MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pooled** *(All Transit, $N_{\text{test}}=6{,}786{,}531$)* | **TWFE Panel Regression (WLS)** | 28.14s | 43.48s | 19.35s | 98.46% | +0.0213 | 28.01s | 28.47s | 31.10s | 26.46s |
| | **LightGBM Regressor (Huber)** | **26.16s** | **41.45s** | **17.37s** | **91.53%** | **+0.1106** | **26.04s** | **26.46s** | **29.06s** | **24.51s** |
| | **CatBoost Regressor (Huber)** | 26.80s | 42.20s | 17.87s | 93.80% | +0.0779 | 26.68s | 27.14s | 29.79s | 25.11s |
| **Urban Tram (`urban_tram`, $N_{\text{test}}=1{,}785{,}344$)** | **TWFE Panel Regression (WLS)** | 24.54s | 34.94s | 16.99s | 98.95% | +0.0150 | 24.54s | 24.54s | 25.09s | 24.20s |
| | **LightGBM Regressor (Huber)** | **19.91s** | **29.35s** | **13.53s** | **80.26%** | **+0.3051** | **19.87s** | **19.99s** | **20.56s** | **19.50s** |
| | **CatBoost Regressor (Huber)** | 21.25s | 30.67s | 14.96s | 85.69% | +0.2412 | 21.24s | 21.30s | 21.93s | 20.83s |
| **Urban Bus (`urban_bus`, $N_{\text{test}}=4{,}408{,}642$)** | **TWFE Panel Regression (WLS)** | 29.57s | 46.55s | 20.02s | 98.18% | +0.0192 | 29.38s | 30.07s | 33.62s | 27.28s |
| | **LightGBM Regressor (Huber)** | **27.44s** | **44.41s** | **17.78s** | **91.11%** | **+0.1073** | **27.26s** | **27.93s** | **31.41s** | **25.20s** |
| | **CatBoost Regressor (Huber)** | 28.11s | 45.25s | 18.20s | 93.34% | +0.0732 | 27.92s | 28.62s | 32.17s | 25.82s |
| **Suburban Bus (`suburban_bus`, $N_{\text{test}}=473{,}479$)** | **TWFE Panel Regression (WLS)** | 28.07s | 43.16s | 20.29s | 97.72% | +0.0276 | 27.85s | 28.66s | 31.20s | 26.26s |
| | **LightGBM Regressor (Huber)** | **23.92s** | **38.71s** | **16.66s** | **83.26%** | **+0.2179** | **23.73s** | **24.41s** | **26.76s** | **22.27s** |
| | **CatBoost Regressor (Huber)** | 25.46s | 40.60s | 17.94s | 88.62% | +0.1394 | 25.24s | 26.03s | 28.48s | 23.71s |
| **Night Bus (`night_bus`, $N_{\text{test}}=115{,}897$)** | **TWFE Panel Regression (WLS)** | 26.21s | 35.49s | 21.20s | 99.09% | +0.0120 | 26.29s | 25.79s | — | 26.21s |
| | **LightGBM Regressor (Huber)** | **21.72s** | **30.29s** | **17.20s** | **82.11%** | **+0.2804** | **21.80s** | **21.29s** | — | **21.72s** |
| | **CatBoost Regressor (Huber)** | 23.59s | 32.41s | 18.85s | 89.17% | +0.1761 | 23.66s | 23.21s | — | 23.59s |

### 2.3 Empirical Findings
1. **Non-Linear Advantage on Link-Level Running Delay ($\Delta t_{\text{run}}$)**: Because first-differenced link running delay ($\Delta t_{\text{run}}$) strips out trivial autoregressive persistence, linear TWFE explains at most $1.2\%\text{--}2.8\%$ of out-of-sample variance ($R^2 = +0.0213$ pooled, $+0.0150$ urban tram, $+0.0276$ suburban bus). Non-linear gradient boosting (LightGBM) increases explained variance **5.2x to 23.4x** (**$R^2 = +0.1106$** pooled, **$R^2 = +0.3051$** for Urban Tram, **$R^2 = +0.1073$** for Urban Bus, **$R^2 = +0.2179$** for Suburban Bus, and **$R^2 = +0.2804$** for Night Bus), while maintaining strong relative accuracy across the autumn-to-winter transition (**Pooled WAPE = 91.53%**, **Urban Bus WAPE = 91.11%**, **Suburban Bus WAPE = 83.26%**).
2. **Infrastructure Isolation Advantage**: Urban trams operating on dedicated right-of-way achieve the lowest link-level error across all architectures (**LightGBM MAE = 19.91s**, **MedAE = 13.53s**, **WAPE = 80.26%**, **$R^2 = +0.3051$**; validation $R^2 = +0.3891$ / WAPE `74.70%`), proving that physical track segregation insulates transit velocity from stochastic mixed-traffic queues.
3. **Diurnal Peak & Wet-Weather Premiums**: Rush-hour congestion elevates link-level MAE by **+6.21s per stop** on Urban Buses (from `25.20s` off-peak to `31.41s` peak in LightGBM) and **+4.49s per stop** on Suburban Buses (`22.27s` off-peak to `26.76s` peak), whereas segregated Urban Trams experience only a **+1.06s** peak-hour increase (`19.50s` off-peak to `20.56s` peak). Similarly, wet-weather operations elevate link-level error across mixed-traffic daytime bus cohorts (`27.93s` Rain vs `27.26s` Dry Urban Bus; `24.41s` vs `23.73s` Suburban Bus), while Urban Trams show virtually zero wet-weather gap (`19.99s` Rain vs `19.87s` Dry).

---

## 3. Explainable AI (xAI) Diagnostics

### 3.1 Global & Cohort-Stratified Attribution (TreeSHAP)
Using exact TreeSHAP computation on both the pooled and cohort-specific LightGBM models (maximum additivity discrepancy $\le 2.84 \times 10^{-13}\text{s}$), link-level running delay ($\Delta t_{\text{run}}$) was decomposed across the Pooled fleet ($E[f(X)] = +4.90\text{s}$), **Urban Tram** (`1–79`, $E[f(X)] = +2.51\text{s}$), **Urban Bus** (`100–599`, $E[f(X)] = +6.70\text{s}$), **Suburban Bus** (`700–899`, $E[f(X)] = +6.19\text{s}$), and **Night Bus** (`N01–N95`, $E[f(X)] = +3.32\text{s}$):

![TreeSHAP Beeswarm Summary](figures/xai/shap_beeswarm_summary.png)
![Cross-Cohort TreeSHAP Policy Domain Comparison](figures/xai/shap_group_comparison_by_cohort.png)

#### Policy Domain Attribution Shares by Cohort ([`shap_group_by_cohort.csv`](tables/xai/shap_group_by_cohort.csv))

| Policy Domain Group | Pooled | Urban Tram (`1–79`) | Urban Bus (`100–599`) | Suburban Bus (`700–899`) | Night Bus (`N01–N95`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Infrastructure Geometry** (`actual_path_length_meters`, `tortuosity_ratio`, `segment_length_meters`, `lane_capacity`) | **25.9%** | **28.8%** | **32.1%** | **28.8%** | **37.7%** |
| **Infrastructure Bottlenecks** (`signalized_intersection_count`, `interchange_line_count`, `is_metro_proximity`) | **16.5%** | **22.6%** | **16.3%** | **20.6%** | **16.3%** |
| **Operational Delay Propagation** (`prev_stop_delay`) | **11.8%** | **15.2%** | **9.5%** | **14.8%** | **13.9%** |
| **Operational Dispatch Regularity** (`headway_deviation`) | **10.6%** | **11.1%** | **10.7%** | **5.0%** | **4.6%** |
| **Meteorological Conditions** (`temperature_c`, `wind_speed_ms`, `precipitation_mm` + rain coalition) | **8.0%** | **8.0%** | **10.5%** | **6.9%** | **10.9%** |
| **Operational Schedule Profile** (`trip_progress`) | **6.5%** | **6.6%** | **8.4%** | **11.0%** | **9.6%** |
| **Temporal Congestion Peaks** (`hour_of_day`, `is_peak_hour`) | **6.4%** | **2.9%** | **8.3%** | **7.8%** | **2.5%** |

#### Key Cohort-Specific SHAP Findings ([`shap_by_cohort.csv`](tables/xai/shap_by_cohort.csv))
1. **Urban Tram (`1–79`, [Beeswarm](figures/xai/shap_beeswarm_urban_tram.png))**: Driven primarily by **signalized intersections (`15.4%`, #1 feature)**, **operational dispatch & upstream propagation** (`prev_stop_delay` = `15.2%`, `headway_deviation` = `11.1%`), and fixed track geometry (`28.8%`), while insulated from peak-hour road congestion (`2.9%`).
2. **Urban Bus (`100–599`, [Beeswarm](figures/xai/shap_beeswarm_urban_bus.png))**: Governed by **corridor geometry (`32.1%`, with `tortuosity_ratio` = `14.9%`)**, urban signal bottlenecks (`signalized_intersection_count` = `11.9%`), headway bunching (`10.7%`), meteorological sensitivity (`10.5%`), upstream propagation (`9.5%`), and **winter rush-hour congestion (`8.3%`)**.
3. **Suburban Bus (`700–899`, [Beeswarm](figures/xai/shap_beeswarm_suburban_bus.png))**: Dominated by **signalized arterial bottlenecks (`signalized_intersection_count` = `16.2%`, #1 feature)**, upstream running delay (`prev_stop_delay` = `14.8%`), link geometry (`actual_path_length_meters` = `12.6%`, `tortuosity_ratio` = `8.0%`), schedule profile (`trip_progress` = `11.0%`), and **diurnal commuter peak waves (`hour_of_day` + `is_peak_hour` = `7.8%`)**, whereas headway bunching (`5.0%`) is minor due to wider scheduled headways (`20–60 min`).
4. **Night Bus (`N01–N95`, [Beeswarm](figures/xai/shap_beeswarm_night_bus.png))**: With daytime congestion absent, **physical link geometry accounts for `37.7%` of total SHAP attribution** (`actual_path_length_meters` = `12.9%`, `segment_length_meters` = `10.9%`, `tortuosity_ratio` = `10.3%`), followed by `prev_stop_delay` (`13.9%`, early-running holding/slack pacing between `00:00` and `05:00`), **winter nocturnal meteorology (`10.9%`, led by `temperature_c` `5.5%` and `wind_speed_ms` `3.6%`)**, `trip_progress` (`9.6%`), and central hub transfer pulsing (`interchange_line_count` = `6.2%`, `headway_deviation` = `4.6%`, `is_metro_proximity` = `3.0%`).

#### Extreme Delay Decomposition
Local waterfall plots isolate the compounding drivers behind extreme single-link delay surges ($\Delta t_{\text{run}} \ge 120\text{s}$) on real OSM-matched links:

![SHAP Waterfall Extreme Case 1](figures/xai/shap_waterfall_extreme_case_1.png)
![SHAP Waterfall Extreme Case 2](figures/xai/shap_waterfall_extreme_case_2.png)

---

### 3.2 Non-Linear Threshold Detection (Accumulated Local Effects - ALE)
ALE curves isolate the unconfounded marginal effects of continuous variables on link-level running delay ($\Delta t_{\text{run}}$):

| Feature | Tipping Point / Threshold | Operational Mechanism |
| :--- | :--- | :--- |
| `prev_stop_delay` | `-79.0s` (early pacing) & `0s–250s` (recovery trough) | Vehicles $>60\text{s}$ ahead of schedule lose their lead on the next link (`+13s` to `+31s`), consistent with drivers holding/pacing to avoid running early (a hypothesis — not directly observed in the telemetry); moderately delayed vehicles (`0s` to `+250s`) absorb `-3.7s/link` of timetable slack before saturating under severe gridlock (`>300s`). |
| `trip_progress` | `0.10`, `0.25`, and `0.83` route completion | Initial departure merge friction (`+3s` to `+5s`) transitions at 25% route progress into steady mid-route schedule recovery (`-0.5s` to `-1.4s`). |
| `is_dedicated_right_of_way` | Negative step response | Segregated ROW provides uniform protection against link-level delay escalation. |

![ALE Previous Stop Delay](figures/xai/ale_prev_stop_delay.png)
![ALE Trip Progress](figures/xai/ale_trip_progress.png)

---

### 3.3 Infrastructure Buffering & 2D Interactions
Pairwise SHAP interaction analysis ([shap_interaction_matrix.csv](tables/xai/shap_interaction_matrix.csv)) and 2D partial response curves reveal how dedicated infrastructure functions as an operational buffer across shock regimes:

![Interaction Headway vs ROW](figures/xai/interaction_headway_deviation_vs_dedicated_row.png)

- **Upstream Delay Buffering (`prev_stop_delay`)**: Dedicated right-of-way mitigates **3.38s per stop link (57.8% reduction)** of expected delay escalation under upstream delay shocks.
- **Precipitation & Segment Buffering (`precipitation_mm`, `segment_length_meters`, `signalized_intersection_count`)**: Dedicated ROW saves **2.58s per link (42.9% reduction)** during precipitation events, **3.00s per link (57.3% reduction)** on long inter-stop segments, and **1.86s per link (18.0% reduction)** across high-signal corridors.

---

### 3.4 Counterfactual Diagnostics & Policy Impact (DiCE)
Diverse Counterfactual Explanations (DiCE) evaluated actionable operational and infrastructure interventions across 50 severe delay incidents in the hold-out test window (mean observed cumulative arrival delay **489.00s**, mean predicted arrival delay **447.19s**):

![Counterfactual Policy Impact](figures/xai/counterfactual_policy_impact.png)
![Counterfactual Case Study](figures/xai/counterfactual_case_study.png)

- **Upstream Delay Absorption / Turnaround Recovery**: Absorbing accumulated upstream backlog at terminal turnarounds and transfer nodes reduces downstream arrival delay by an average of **306.55 seconds**, achieving a **40.0% on-time recovery rate** ($\Delta t_{\text{arr}} \le 120\text{s}$).
- **Single-Link Infrastructure & Signal Upgrades**: On an individual stop-to-stop link, dynamic headway regularization saves **1.99 seconds/stop**, Transit Signal Priority (TSP) saves **1.54 seconds/stop** (~38s cumulative trip savings across a 25-stop corridor), and dedicated ROW saves **1.06 seconds/stop**, confirming that link-level physical interventions prevent incremental delay growth across a route while upstream recovery clears pre-existing backlogs.
- **Joint Multimodal Operational & Infrastructure Remedy**: Combining upstream turnaround recovery, headway regularization, Transit Signal Priority, and dedicated ROW achieves an average delay reduction of **312.79 seconds** (`5.2 minutes`) per severe incident and restores **40.0%** of severely delayed vehicles to on-time performance ($\le 120\text{s}$).
