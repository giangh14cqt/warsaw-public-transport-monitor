# Warsaw Transit Telemetry & Delay Attribution: Executive Report

**University of Warsaw (UW) — Faculty of Economic Sciences & Data Science**  
**Master's Thesis Research Project**  
**Author**: Giang Truong Do  
**Date**: November 2026  
**Repository**: [`giangh14cqt/warsaw-public-transport-monitor`](https://github.com/giangh14cqt/warsaw-public-transport-monitor)  

---

## 1. Data Scope & Ingestion Coverage

This study evaluates observed ground-truth transit telemetry collected directly via the Warsaw City API (`dane.um.warszawa.pl`) and GTFS-RT Warsaw endpoint (`api.zbiorkom.live`):

- **Data Source**: Track B Primary Ingestion (Warsaw Transit Historian).
- **Date Range**: **October 18, 2026 – November 17, 2026** (31 consecutive operating days capturing four full weekends, the October 25 CEST$\to$CET Daylight Saving Time transition, the November 1–2 All Saints' Day schedule, the November 11 Polish Independence Day weekday holiday, and full weekday transit operations).
- **Bronze Parquet Tier**: **307,732,570 raw GPS fixes** unpacked into daily Hive-partitioned Parquet tables (`data/historian/bronze_parquet/date=YYYY-MM-DD/`).
- **Silver Trajectory Tier**: **266,782,910 GPS fixes** deduplicated, filtered for stale-transponder clock drift ($\le 300\text{s}$), DST-fold resolved to `Europe/Warsaw` timezone, with overnight `N`-line previous-service-day trip matching and vectorized kinematic velocity and acceleration computation.
- **Gold Stop Events Tier**: **21,840,401 reconstructed stop arrival and departure events** (`20,260,739` `STOPPED` events) across **844,481 service-dated trips** (`222,988` on Oct 18; `848,523` on Oct 19; `851,938` on Oct 20; `863,099` on Oct 21; `824,858` on Oct 22; `824,038` on Oct 23; `504,463` on Oct 24; `571,192` on Oct 25; `745,438` on Oct 26; `743,193` on Oct 27; `610,439` on Oct 28; `834,833` on Oct 29; `868,094` on Oct 30; `599,264` on Oct 31; `596,374` on Nov 1; `815,131` on Nov 2; `834,966` on Nov 3; `861,078` on Nov 4; `848,996` on Nov 5; `853,689` on Nov 6; `570,854` on Nov 7; `520,458` on Nov 8; `843,127` on Nov 9; `741,055` on Nov 10; `463,369` on Nov 11; `862,875` on Nov 12; `836,534` on Nov 13; `577,821` on Nov 14; `546,934` on Nov 15; `804,445` on Nov 16; `350,335` on Nov 17) with sub-10s linear interpolation, single-vehicle trajectory continuity, and **100% active calendar compliance**.
- **Fused Feature Mart (`feature_mart_observed.parquet`)**: **18,329,075 spatiotemporally fused adjacent stop-to-stop observations** (`stop_sequence = prev_stop_seq + 1`, assembled in `89.42s` via DuckDB) integrating:
  - Transit telemetry & autoregressive delay lags (`prev_stop_delay` with origin-loop layover clamping, `prev2_stop_delay`, date-partitioned deterministic `headway_deviation`).
  - IMGW-PIB & Open-Meteo hourly synoptic weather telemetry (`1,803` hourly observations) for Warsaw (`WMO 12375`), with decomposed weather dynamics: `is_raining`, `rain_intensity_category`, `precip_lag_1h`, `precip_3h_cumulative`, and `freezing_rain_flag`.
  - OSMnx citywide road corridor graph topology (10,081 links, 4,179 signalized intersections, tortuosity ratios).
  - Multimodal transfer density (300m buffer around 39 Warsaw Metro M1/M2 stations).
  - Polish academic and public holiday calendar flags.

---

## 2. Modeling & Benchmark Evaluation

### 2.1 Validation & Sampling Strategy
To avoid autoregressive data leakage and statistical selection bias inherent in transit panel series:
- **Full-Dataset & Stratified Evaluation**: Evaluated across the **complete 18,329,075-record dataset** (`--sampling-strategy none --sample-size 0`), alongside trajectory-preserving 12-cell stratified sampling and normalized **Inverse Probability of Sampling (IPS) weights** ($w_i = \frac{N_{\text{pop}, k} / N_{\text{pop, total}}}{N_{\text{sample}, k} / N_{\text{sample, total}}}$) and **100% bit-exact historical feature invariance** when expanding the date range.
- **Purged Temporal Splitter with Embargo Buffering**: Vehicle trips spanning split boundaries are purged within a $\pm 4\text{h}$ window around each split cutoff (`Train–Val = 2,238`, `Val–Test = 970` crossings purged), and a 30-minute blackout embargo window is enforced between training (**10,952,760** rows), validation (**3,591,634** rows), and hold-out test (**3,630,673** rows) blocks to eliminate lingering congestion wave persistence without dropping recurring weekday `trip_id`s on other dates.
- **Strict Out-of-Sample Hold-Out Evaluation**: Models are fit on the training partition (`train_df`, Oct 18 – Nov 5), early-stopping tuned on `val_df` (Nov 5 – Nov 11), and evaluated strictly on the unseen out-of-sample hold-out partition (`test_df`, covering Nov 11 – Nov 17 across holiday, weekday, and weekend regimes).
- **Primary Target Variable**: Models predict **Inter-Stop Running Delay Increment** ($\Delta t_{\text{run}}$, `delta_t_run`), defined as pure schedule-relative running delay evolution ($\Delta t_{\text{arr}, k} - \Delta t_{\text{arr}, k-1}$ when $\Delta t_{\text{dwell}}^{\text{sched}} = 0$, mean $+5.95\text{s}$, median $+2.0\text{s}$), isolating link-level running delay escalation from upstream cumulative schedule drift while preserving the exact delay identity $\Delta t_{\text{arr}, k} = \Delta t_{\text{dep}, k-1} + \Delta t_{\text{run}, k}$.
- **Terminal Layover Filtering**: Layover stops at terminal turnaround loops (*pętle*, 48,775 records) are excluded to isolate running transit friction from driver statutory breaks.

### 2.2 Model Benchmark Results

Evaluated strictly on the unseen **Hold-Out Test Partition** across pooled transit operations and individual transit cohorts (**Urban Tram**, **Urban Bus**, **Suburban Bus**, and **Night Bus**):

| Transit Cohort | Model Architecture | Test MAE | Test RMSE | Median AE | WAPE | Test $R^2$ | Dry MAE | Rain MAE | Peak MAE | Off-Peak MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pooled** *(All Transit, $N_{\text{test}}=3{,}630{,}673$)* | **TWFE Panel Regression (WLS)** | 26.20s | 38.40s | 18.60s | 100.04% | +0.0109 | 26.14s | 26.60s | 28.18s | 25.07s |
| | **LightGBM Regressor (Huber)** | **23.94s** | **35.93s** | **16.34s** | **91.38%** | **+0.1342** | **23.87s** | **24.32s** | **25.82s** | **22.85s** |
| | **CatBoost Regressor (Huber)** | 24.61s | 36.73s | 16.81s | 93.94% | +0.0949 | 24.54s | 24.99s | 26.57s | 23.48s |
| **Urban Tram (`urban_tram`, $N_{\text{test}}=924{,}725$)** | **TWFE Panel Regression (WLS)** | 24.40s | 34.52s | 16.90s | 98.79% | +0.0230 | 24.35s | 24.72s | 24.69s | 24.22s |
| | **LightGBM Regressor (Huber)** | **18.48s** | **27.17s** | **12.65s** | **74.79%** | **+0.3945** | **18.41s** | **18.83s** | **18.83s** | **18.25s** |
| | **CatBoost Regressor (Huber)** | 20.20s | 29.06s | 14.13s | 81.77% | +0.3077 | 20.13s | 20.58s | 20.58s | 19.96s |
| **Urban Bus (`urban_bus`, $N_{\text{test}}=2{,}379{,}605$)** | **TWFE Panel Regression (WLS)** | 26.76s | 39.75s | 18.77s | 100.22% | +0.0079 | 26.68s | 27.22s | 29.48s | 25.18s |
| | **LightGBM Regressor (Huber)** | **24.46s** | **37.20s** | **16.39s** | **91.61%** | **+0.1309** | **24.38s** | **24.91s** | **27.10s** | **22.93s** |
| | **CatBoost Regressor (Huber)** | 25.06s | 38.04s | 16.69s | 93.86% | +0.0913 | 24.98s | 25.52s | 27.76s | 23.50s |
| **Suburban Bus (`suburban_bus`, $N_{\text{test}}=255{,}619$)** | **TWFE Panel Regression (WLS)** | 26.59s | 39.03s | 19.74s | 99.19% | +0.0169 | 26.54s | 26.89s | 28.75s | 25.37s |
| | **LightGBM Regressor (Huber)** | **22.52s** | **34.38s** | **16.36s** | **83.98%** | **+0.2371** | **22.46s** | **22.82s** | **24.41s** | **21.45s** |
| | **CatBoost Regressor (Huber)** | 24.00s | 36.12s | 17.61s | 89.52% | +0.1584 | 23.95s | 24.29s | 26.03s | 22.85s |
| **Night Bus (`night_bus`, $N_{\text{test}}=63{,}679$)** | **TWFE Panel Regression (WLS)** | 26.44s | 35.28s | 21.68s | 100.62% | +0.0179 | 26.48s | 26.29s | — | 26.44s |
| | **LightGBM Regressor (Huber)** | **21.55s** | **29.54s** | **17.38s** | **82.02%** | **+0.3116** | **21.56s** | **21.52s** | — | **21.55s** |
| | **CatBoost Regressor (Huber)** | 23.42s | 31.74s | 18.96s | 89.14% | +0.2051 | 23.42s | 23.41s | — | 23.42s |

### 2.3 Empirical Findings
1. **Non-Linear Advantage on Link-Level Running Delay ($\Delta t_{\text{run}}$)**: Because first-differenced link running delay ($\Delta t_{\text{run}}$) strips out trivial autoregressive persistence, linear TWFE explains at most $0.8\%\text{--}2.3\%$ of out-of-sample variance ($R^2 = +0.0109$ pooled, $+0.0230$ urban tram, $+0.0169$ suburban bus). Non-linear gradient boosting (LightGBM) increases explained variance **12.3x to 17.4x** (**$R^2 = +0.1342$** pooled, **$R^2 = +0.3945$** for Urban Tram, **$R^2 = +0.1309$** for Urban Bus, **$R^2 = +0.2371$** for Suburban Bus, and **$R^2 = +0.3116$** for Night Bus).
2. **Infrastructure Isolation Advantage**: Urban trams operating on dedicated right-of-way achieve the lowest link-level error across all architectures (**LightGBM MAE = 18.48s**, **MedAE = 12.65s**, **WAPE = 74.79%**, **$R^2 = +0.3945$**; **CatBoost MAE = 20.20s**, **MedAE = 14.13s**, **$R^2 = +0.3077$**), proving that physical track segregation insulates transit velocity from stochastic mixed-traffic queues.
3. **Diurnal Peak & Wet-Weather Premiums**: Rush-hour congestion elevates link-level MAE by **+4.17s per stop** on Urban Buses (from `22.93s` off-peak to `27.10s` peak in LightGBM) and **+2.96s per stop** on Suburban Buses (`21.45s` off-peak to `24.41s` peak), whereas segregated Urban Trams experience only a **+0.58s** peak-hour increase (`18.25s` off-peak to `18.83s` peak). Similarly, wet-weather operations consistently elevate link-level error across all daytime cohorts (`24.32s` Rain vs `23.87s` Dry pooled; `24.91s` vs `24.38s` Urban Bus).

---

## 3. Explainable AI (xAI) Diagnostics

### 3.1 Global & Cohort-Stratified Attribution (TreeSHAP)
Using exact TreeSHAP computation on both the pooled and cohort-specific LightGBM models (maximum additivity discrepancy $\le 2.56 \times 10^{-13}\text{s}$), link-level running delay ($\Delta t_{\text{run}}$) was decomposed across the Pooled fleet ($E[f(X)] = +5.11\text{s}$), **Urban Tram** (`1–79`, $E[f(X)] = +2.88\text{s}$), **Urban Bus** (`100–599`, $E[f(X)] = +6.55\text{s}$), **Suburban Bus** (`700–899`, $E[f(X)] = +6.45\text{s}$), and **Night Bus** (`N01–N95`, $E[f(X)] = +3.14\text{s}$):

![TreeSHAP Beeswarm Summary](figures/xai/shap_beeswarm_summary.png)
![Cross-Cohort TreeSHAP Policy Domain Comparison](figures/xai/shap_group_comparison_by_cohort.png)

#### Policy Domain Attribution Shares by Cohort ([`shap_group_by_cohort.csv`](tables/xai/shap_group_by_cohort.csv))

| Policy Domain Group | Pooled | Urban Tram (`1–79`) | Urban Bus (`100–599`) | Suburban Bus (`700–899`) | Night Bus (`N01–N95`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Infrastructure Geometry** (`actual_path_length_meters`, `tortuosity_ratio`, `segment_length_meters`, `lane_capacity`) | **21.9%** | **29.5%** | **26.4%** | **27.3%** | **40.6%** |
| **Infrastructure Bottlenecks** (`signalized_intersection_count`, `interchange_line_count`, `is_metro_proximity`) | **15.9%** | **17.8%** | **16.8%** | **22.8%** | **17.4%** |
| **Operational Delay Propagation** (`prev_stop_delay`) | **15.4%** | **16.0%** | **13.7%** | **13.5%** | **12.7%** |
| **Operational Dispatch Regularity** (`headway_deviation`) | **12.3%** | **14.3%** | **11.8%** | **3.7%** | **7.2%** |
| **Meteorological Conditions** (`temperature_c`, `wind_speed_ms`, `precipitation_mm` + rain coalition) | **11.7%** | **7.4%** | **14.7%** | **9.3%** | **5.9%** |
| **Operational Schedule Profile** (`trip_progress`) | **6.6%** | **5.8%** | **7.0%** | **8.8%** | **9.3%** |
| **Temporal Congestion Peaks** (`hour_of_day`, `is_peak_hour`) | **4.3%** | **3.6%** | **4.7%** | **7.6%** | **1.7%** |

#### Key Cohort-Specific SHAP Findings ([`shap_by_cohort.csv`](tables/xai/shap_by_cohort.csv))
1. **Urban Tram (`1–79`, [Beeswarm](figures/xai/shap_beeswarm_urban_tram.png))**: Driven primarily by **operational dispatch & upstream propagation** (`prev_stop_delay` = `16.0%`, `headway_deviation` = `14.3%`) alongside fixed track geometry (`29.5%`) and signalized intersections (`11.4%`), while insulated from peak-hour road congestion (`3.6%`).
2. **Urban Bus (`100–599`, [Beeswarm](figures/xai/shap_beeswarm_urban_bus.png))**: Exhibits the highest sensitivity to **meteorological conditions (`14.7%`, with late-autumn `temperature_c` at `10.6%`)**, upstream propagation (`13.7%`), dense urban signal bottlenecks (`signalized_intersection_count` = `13.1%`), and headway bunching (`11.8%`).
3. **Suburban Bus (`700–899`, [Beeswarm](figures/xai/shap_beeswarm_suburban_bus.png))**: Dominated by **signalized arterial bottlenecks (`signalized_intersection_count` = `16.6%`, #1 feature)**, upstream running delay (`prev_stop_delay` = `13.5%`), link geometry (`tortuosity_ratio` = `9.9%`, `actual_path_length_meters` = `9.5%`), and **diurnal commuter peak waves (`hour_of_day` + `is_peak_hour` = `7.6%`)**, whereas headway bunching (`3.7%`) is minor due to wider scheduled headways (`20–60 min`).
4. **Night Bus (`N01–N95`, [Beeswarm](figures/xai/shap_beeswarm_night_bus.png))**: With daytime congestion absent (`is_peak_hour = 0`), **physical link geometry accounts for `40.6%` of total SHAP attribution** (`actual_path_length_meters` = `16.4%`, `tortuosity_ratio` = `14.8%`, `segment_length_meters` = `7.9%`), followed by `prev_stop_delay` (`12.7%`, early-running holding/slack pacing between `00:00` and `05:00`), `trip_progress` (`9.3%`), and central hub transfer pulsing (`headway_deviation` = `7.2%`, `interchange_line_count` = `5.9%`, `is_metro_proximity` = `4.0%`).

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

- **Upstream Delay Buffering (`prev_stop_delay`)**: Dedicated right-of-way mitigates **2.33s per stop link** of expected delay escalation under upstream delay shocks, fully reversing mixed-traffic delay growth into net link recovery (**192.7% reduction** relative to mixed street traffic).
- **Precipitation & Segment Buffering (`precipitation_mm`, `segment_length_meters`, `signalized_intersection_count`)**: Dedicated ROW saves **1.96s per link (52.3% reduction)** during precipitation events, **1.93s per link (49.5% reduction)** on long inter-stop segments, and **1.88s per link (21.4% reduction)** across high-signal corridors.

---

### 3.4 Counterfactual Diagnostics & Policy Impact (DiCE)
Diverse Counterfactual Explanations (DiCE) evaluated actionable operational and infrastructure interventions across 50 severe delay incidents in the hold-out test window (mean observed cumulative arrival delay **462.36s**, mean predicted arrival delay **430.78s**):

![Counterfactual Policy Impact](figures/xai/counterfactual_policy_impact.png)
![Counterfactual Case Study](figures/xai/counterfactual_case_study.png)

- **Upstream Delay Absorption / Turnaround Recovery**: Absorbing accumulated upstream backlog at terminal turnarounds and transfer nodes reduces downstream arrival delay by an average of **295.12 seconds**, achieving a **56.0% on-time recovery rate** ($\Delta t_{\text{arr}} \le 120\text{s}$).
- **Single-Link Infrastructure & Signal Upgrades**: On an individual stop-to-stop link, Transit Signal Priority (TSP) saves **2.13 seconds/stop** (~53s cumulative trip savings across a 25-stop corridor), dynamic headway regularization saves **0.94 seconds/stop**, and dedicated ROW saves **0.88 seconds/stop**, confirming that link-level physical interventions prevent incremental delay growth across a route while upstream recovery clears pre-existing backlogs.
- **Joint Multimodal Operational & Infrastructure Remedy**: Combining upstream turnaround recovery, headway regularization, Transit Signal Priority, and dedicated ROW achieves an average delay reduction of **303.82 seconds** (`5.1 minutes`) per severe incident and restores **56.0%** of severely delayed vehicles to on-time performance ($\le 120\text{s}$).
