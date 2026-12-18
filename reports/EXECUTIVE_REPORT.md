# Warsaw Transit Telemetry & Delay Attribution: Executive Report

**University of Warsaw (UW) — Faculty of Economic Sciences & Data Science**  
**Master's Thesis Research Project**  
**Author**: Giang Truong Do  
**Date**: December 2026  
**Repository**: [`giangh14cqt/warsaw-public-transport-monitor`](https://github.com/giangh14cqt/warsaw-public-transport-monitor)  

---

## 1. Data Scope & Ingestion Coverage

This study evaluates observed ground-truth public transit telemetry collected directly from the Warsaw City API (`dane.um.warszawa.pl`, 10-second wall-clock grid) alongside concurrent GTFS-RT forecast benchmarks (`api.zbiorkom.live`, 30-second grid):

- **Data Source**: Track B Primary Ingestion (Warsaw Transit Historian).
- **Date Range**: **October 18, 2026 – December 17, 2026** (61 consecutive operating days capturing eight full weekends, the October 25 CEST$\to$CET Daylight Saving Time transition with ZTM `27:00–29:00` wall-clock fold resolution, the November 1–2 All Saints' Day schedule, the November 11 Polish Independence Day holiday and march corridor disruptions, and the seasonal shift from mild late October (`9.3°C`) into near-freezing December (`-0.1°C`, `27` freezing-precipitation hours)).
- **Bronze Parquet Tier**: **616,002,763 raw GPS fixes** unpacked into daily Hive-partitioned Parquet tables (`data/historian/bronze_parquet/date=YYYY-MM-DD/`).
- **Silver Trajectory Tier**: **485,906,046 GPS fixes** deduplicated, filtered for stale-transponder clock drift ($\le 300\text{s}$), DST-fold resolved to `Europe/Warsaw`, and **±3h UTC midnight-stitched** across adjacent daily partitions to eliminate the `00:00 UTC` night-bus cliff (yielding a flat nocturnal curve of `8,170 → 8,086 → 8,096 → 8,010` trips across `00:00–03:00` CET).
- **Gold Stop Events Tier**: **42,817,402 reconstructed stop arrival and departure events** (`38,942,675` `STOPPED` events) across **1,687,242 service-dated trips** with sub-10s linear interpolation, single-vehicle trajectory continuity, and **100% active calendar compliance**.
- **Fused Feature Mart (`feature_mart_observed.parquet`)**: **34,616,239 spatiotemporally fused adjacent stop-to-stop observations** (~`1.39 GB`, `58` columns across **1,580,201** service-dated trips, `97,789` distinct `trip_id`s, and `269` routes; `0` duplicate `(service_date, trip_id, stop_sequence)` keys, `0` terminal layover rows, `98.79%` OSM match rate) integrating:
  - Transit telemetry & operational lags: `prev_stop_delay`, `prev2_stop_delay`, causal arrival-based upstream `headway_deviation` (eliminating shared upstream dwell leakage), and `trip_progress`.
  - IMGW-PIB (`WMO 12375` *Warszawa-Okęcie*) & Open-Meteo hourly synoptic weather (`2,523` hourly observations, `2026-09-01` – `2026-12-17`; `wind_speed_ms` strictly standardized to **m/s**, mean `3.04 m/s`, max `6.56 m/s`), with source-priority deduplication and time-verified `is_raining`, `rain_intensity_category`, `precip_lag_1h`, `precip_3h_cumulative`, and `freezing_rain_flag`.
  - **True Citywide OSM + GTFS Shape Topology**: **10,081 stop-to-stop links** derived from **35,295 cached Warsaw OpenStreetMap ways** (`bus:lanes`, `lanes:bus`, `lanes:psv`, `highway=busway`, `lanes` with `87.0%` OSM tag coverage, `railway=tram`/`embedded_rails`, and `highway=traffic_signals`) paired with metric GTFS `shapes.txt` centerline projections (`tortuosity_ratio <= 3.0`, `0` loop-jump violations), revealing true citywide ROW shares: **`urban_tram = 99.12%`** (`0.88%` street-running mixed-traffic trams), **`urban_bus = 10.67%`** (`2.34` avg lanes), **`suburban_bus = 10.94%`** (`2.34` avg lanes), and **`night_bus = 10.22%`** (`2.49` avg lanes).
  - Multimodal transfer centrality (`6,894` stops; 300m great-circle buffer around 39 Warsaw Metro M1/M2 stations) and Polish statutory/academic calendars (`1,461` days, 2024–2027, including statutory Dec 24 *Wigilia* from 2025+).

---

## 2. Modeling & Benchmark Evaluation

### 2.1 Validation, Sampling & Modeling Protocol
To eliminate temporal, trajectory, and physical-vehicle leakage while ensuring honest econometric and ML comparisons:
- **Full-Population Evaluation & 18-Cell Stratified IPS Subsampling**: Primary benchmark models are fit and evaluated across the **complete 34,616,239-record dataset** (`--sampling-strategy none --sample-size 0`, where sample weights are identically $w_i = 1.0$) via memory-bounded DuckDB cohort pushdown. Downstream xAI diagnostics and scientific ablations use a **50,000-observation trajectory-preserving 18-cell stratified subsample** (`3 weather [dry, light_rain, mod_heavy_rain]` $\times$ `3 infrastructure [tram_row, bus_dedicated_row, bus_mixed_traffic]` $\times$ `2 diurnal [peak, offpeak]`) with exact stop-level normalized Horvitz-Thompson **Inverse Probability of Sampling (IPS) weights** ($w_i = \frac{N_{\text{pop}, k} / N_{\text{pop, total}}}{n_{\text{sample}, k} / n_{\text{sample, total}}}$), recovering all 34.6M population margins within $\le 0.43\text{ pp}$ (`0.00 pp` exact on tram share, `+0.05 pp` on rain, `-0.05 pp` on weekend).
- **Purged Temporal Splitter with Embargo & Vehicle-Rotation Purging**: Chronological 60/20/20 splits enforce a **30-minute blackout embargo**, **$\pm 4\text{h}$ boundary-crossing trip purging** (`Train–Val = 1,440`, `Val–Test = 798` crossings purged in pooled), and **45-minute physical `vehicle_id` rotation purging**. Every cohort passes `verify_no_leakage(raise_on_error=True)` with **0 trip-level and 0 vehicle-rotation boundary leaks** across both Train–Val and Val–Test boundaries:
  - **Training (`train_df`)**: `20,759,089` rows (**2026-10-18 15:56 – 2026-11-20 20:15**, embargo gap `39.5m`).
  - **Validation (`val_df`)**: `6,887,356` rows (**2026-11-20 20:54 – 2026-12-04 04:56**, embargo gap `30.3m`; used strictly for early stopping).
  - **Hold-Out Test (`test_df`)**: `6,911,838` rows (**2026-12-04 05:26 – 2026-12-17 18:59**; strictly unseen during fitting and tuning).
- **Primary & Auxiliary Target Variables**:
  - **Primary Target (`delta_t_run`)**: Stop-to-stop delay increment (mean **`+5.85s`**, median **`+2.00s`**, SD `41.36s`), equal to $\Delta t_{\text{arr}, s} - \Delta t_{\text{dep}, s-1}$ on origin/timing-point links and $\Delta t_{\text{arr}, s} - \Delta t_{\text{arr}, s-1}$ on standard intermediate Warsaw ZTM links where GTFS sets $t_{\text{arr}}^{\text{sched}} = t_{\text{dep}}^{\text{sched}}$ (bundling upstream dwell `prev_dwell_seconds` into timetable link time). Terminal turnaround loops (*pętle*) are excluded (`0` terminal rows).
  - **Auxiliary Target (`delta_t_run_pure`)**: Pure inter-stop running delay excluding upstream dwell ($\Delta t_{\text{arr}, s} - \Delta t_{\text{dep}, s-1}$, mean `-15.51s`, SD `39.57s`), audited in §4.2.
- **Estimator & Loss Specification**:
  - **Econometric TWFE Baseline**: Absorbs `route_id` ($\alpha_i$, 268 routes) and `hour_of_day` ($\lambda_t$, 24 hours) via vectorized `np.bincount` alternating projections (`max_delta < 1e-5`), estimated by **OLS** on the full 34.6M population ($w_i = 1.0$) and **WLS** on IPS-weighted stratified subsamples, with **exact chunked route-clustered CRVE** standard errors (`cov_type="cluster"`), explicit `headway_deviation_is_missing` indicator, and column-scaled Gram QR rank auditing.
  - **Gradient Boosters (LightGBM & CatBoost)**: Unconstrained trees (`use_monotone_constraints=False`), **Huber loss ($\delta = 120.0\text{s}$)** for robustness against heavy delay tails, in-fold feature winsorization strictly on operational lag/headway covariates (**training targets are never winsorized**), native `NaN` routing preserved, and IPS weights passed to both training and validation (`eval_sample_weight` / `cb.Pool`).

### 2.2 Full-Population Hold-Out Benchmark Results

Evaluated strictly on the unseen **Hold-Out Test Partition (`test_*` columns)** in [`benchmark_comparison.csv`](tables/benchmark_comparison.csv) and [`benchmark_by_cohort.csv`](tables/benchmark_by_cohort.csv) (end-to-end 34.6M runtime: `1,075.9s` / 17.9 min):

| Transit Cohort | Model Architecture | Test MAE | Test RMSE | MedAE | Tail-P95 | WAPE | Test $R^2$ | Dry MAE | Rain MAE | Peak MAE | Off-Peak MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pooled** *($N_{\text{test}}=6{,}911{,}838$)* | **TWFE Panel (OLS + CRVE)** | 27.82s | 42.65s | 19.27s | 76.31s | 98.57% | +0.0225 | 27.71s | 28.12s | 30.54s | 26.26s |
| | **LightGBM (Huber $\delta=120$s)** | **25.85s** | **40.63s** | **17.49s** | **71.87s** | **91.60%** | **+0.1132** | **25.75s** | **26.14s** | **28.55s** | **24.30s** |
| | **CatBoost (Huber $\delta=120$s)** | 26.72s | 41.65s | 18.14s | 73.93s | 94.66% | +0.0681 | 26.60s | 27.03s | 29.49s | 25.13s |
| **Urban Tram** *(`1–79`, $1{,}815{,}247$)* | **TWFE Panel (OLS + CRVE)** | 24.40s | 34.66s | 17.04s | 68.11s | 98.81% | +0.0194 | 24.43s | 24.33s | 24.89s | 24.10s |
| | **LightGBM (Huber $\delta=120$s)** | **19.41s** | **28.84s** | **13.11s** | **56.90s** | **78.62%** | **+0.3208** | **19.40s** | **19.46s** | **20.00s** | **19.06s** |
| | **CatBoost (Huber $\delta=120$s)** | 21.11s | 30.56s | 14.80s | 59.71s | 85.48% | +0.2373 | 21.11s | 21.12s | 21.69s | 20.75s |
| **Urban Bus** *(`100–599`, $4{,}472{,}320$)* | **TWFE Panel (OLS + CRVE)** | 29.16s | 45.40s | 19.94s | 80.81s | 98.41% | +0.0212 | 28.98s | 29.65s | 32.88s | 27.01s |
| | **LightGBM (Huber $\delta=120$s)** | **27.05s** | **43.28s** | **17.92s** | **75.90s** | **91.29%** | **+0.1104** | **26.88s** | **27.52s** | **30.71s** | **24.94s** |
| | **CatBoost (Huber $\delta=120$s)** | 27.94s | 44.35s | 18.59s | 78.17s | 94.27% | +0.0658 | 27.75s | 28.45s | 31.69s | 25.77s |
| **Suburban Bus** *(`700–899`, $479{,}758$)* | **TWFE Panel (OLS + CRVE)** | 27.91s | 43.23s | 20.16s | 72.59s | 97.74% | +0.0266 | 27.71s | 28.42s | 30.94s | 26.12s |
| | **LightGBM (Huber $\delta=120$s)** | **23.60s** | **38.57s** | **16.47s** | **62.80s** | **82.65%** | **+0.2250** | **23.44s** | **24.01s** | **26.32s** | **21.99s** |
| | **CatBoost (Huber $\delta=120$s)** | 25.36s | 40.67s | 17.93s | 66.86s | 88.82% | +0.1382 | 25.18s | 25.85s | 28.28s | 23.64s |
| **Night Bus** *(`N01–N95`, $124{,}340$)* | **TWFE Panel (OLS + CRVE)** | 26.87s | 39.10s | 21.33s | 68.12s | 100.12% | +0.0170 | 26.95s | 26.44s | — | 26.87s |
| | **LightGBM (Huber $\delta=120$s)** | **22.57s** | **34.66s** | **17.61s** | **57.97s** | **84.10%** | **+0.2275** | **22.66s** | **22.11s** | — | **22.57s** |
| | **CatBoost (Huber $\delta=120$s)** | 24.08s | 36.15s | 18.89s | 61.96s | 89.72% | +0.1596 | 24.16s | 23.65s | — | 24.08s |

*(Validation LightGBM $R^2$ / WAPE: Pooled `+0.1394` / `90.39%`; Urban Tram **`+0.4136`** / `72.47%`; Urban Bus `+0.1275` / `91.06%`; Suburban Bus `+0.2421` / `82.55%`; Night Bus `+0.2954` / `83.62%`. Night Bus has zero daytime peak-hour rows, reported as `—` rather than silently falling back.)*

### 2.3 Pooled Econometric Panel Regression (20.76M-Row TWFE with Route-Clustered CRVE)

Absorbing `route_id` (`268` routes) and `hour_of_day` (`24` hours) across **`N = 20,759,089`** training observations yields `Overall R² = 0.0247` and `Within R² = 0.0107`. Replacing heuristic corridor names with true citywide OSM `bus:lanes`/`lanes`/`railway=tram` topology unlocks highly statistically significant within-route structural coefficients under conservative route-clustered CRVE standard errors:

| Regressor | Coef ($\hat{\beta}$) | Cluster SE | $t$-stat | $P>\|t\|$ | Elasticity | Sig |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`is_dedicated_right_of_way`** | **`-6.1991s`** | `0.8439` | **`-7.35`** | **`<0.0001`** | `-0.3886` | **`***`** |
| **`signalized_intersection_count`** | **`+1.3330s`** | `0.1094` | **`+12.19`** | **`<0.0001`** | `+0.6420` | **`***`** |
| **`precipitation_mm`** | **`+2.2681s`** | `0.2376` | **`+9.55`** | **`<0.0001`** | `+0.0297` | **`***`** |
| **`precip_lag_1h`** | **`+1.0002s`** | `0.1417` | **`+7.06`** | **`<0.0001`** | `+0.0120` | **`***`** |
| **`is_school_day`** | **`+2.1691s`** | `0.1571` | **`+13.80`** | **`<0.0001`** | `+0.3203` | **`***`** |
| **`is_public_holiday`** | **`-1.8209s`** | `0.1774` | **`-10.26`** | **`<0.0001`** | `-0.0142` | **`***`** |
| **`headway_deviation`** | **`+0.0020s`** | `0.0002` | **`+8.91`** | **`<0.0001`** | `-0.0005` | **`***`** |
| **`headway_deviation_is_missing`** | **`-1.4891s`** | `0.1882` | **`-7.91`** | **`<0.0001`** | `-0.0140` | **`***`** |
| **`actual_path_length_meters`** | **`+0.0041s`** | `0.0012` | **`+3.50`** | **`0.0006`** | `+0.4204` | **`***`** |
| **`temperature_c`** | **`+0.1265s`** | `0.0135` | **`+9.39`** | **`<0.0001`** | `+0.1516` | **`***`** |
| **`wind_speed_ms`** | **`-0.3238s`** | `0.0402` | **`-8.06`** | **`<0.0001`** | `-0.1693` | **`***`** |
| **`lane_capacity`** | **`-0.8096s`** | `0.3641` | **`-2.22`** | **`0.0270`** | `-0.3646` | **`*`** |
| `prev_stop_delay` | `-0.0009s` | `0.0006` | `-1.52` | `0.1294` | `-0.0190` | `ns` |
| `is_study_corridor` | `+0.9487s` | `0.6108` | `+1.55` | `0.1216` | `+0.0366` | `ns` |
| `interchange_line_count`, `is_metro_proximity`, `trip_progress`, `tortuosity_ratio`, `precip_3h_cumulative` | — | — | $\|t\|\le 1.18$ | `>=0.24` | — | `ns` |
| `is_tram`, `freezing_rain_flag` | `0.0000` | — | — | `1.0000` | — | `[absorbed]` |

*Econometric interpretation*: Within the exact same transit route and hour of day, links with OSM-verified dedicated right-of-way incur **`-6.20s/link`** lower running delay growth ($t = -7.35, p < 0.0001$), each additional traffic signal adds **`+1.33s/link`** ($t = +12.19$), each additional vehicular lane reduces friction by **`-0.81s/link`** ($t = -2.22, p = 0.027$), contemporaneous rain adds **`+2.27s/(mm/h)`** plus **`+1.00s/(mm/h)`** lagged 1-hour persistence, and Polish school days add **`+2.17s/link`** while public holidays save **`-1.82s/link`**. Both `is_tram` (time-invariant within `route_id`) and `freezing_rain_flag` (**zero training occurrences** during Oct 18–Nov 20; all `558,466` freezing-precip events occur in Val/Test) are correctly absorbed.

### 2.4 Benchmark Takeaways
1. **Non-Linear Advantage on First-Differenced Link Delay ($\Delta t_{\text{run}}$)**: Stripping trivial autoregressive level persistence leaves linear TWFE at $1.7\%\text{--}2.7\%$ out-of-sample $R^2$. Unconstrained LightGBM (Huber $\delta=120\text{s}$) increases explained variance **5.0× to 16.5×** (**$R^2 = +0.1132$** pooled, **$+0.3208$** Urban Tram, **$+0.1104$** Urban Bus, **$+0.2250$** Suburban Bus, **$+0.2275$** Night Bus) while cutting Tail-P95 error by `4.4–11.2s` across cohorts.
2. **Infrastructure Isolation Advantage**: Urban Trams achieve the lowest error across every metric (**MAE = 19.41s**, **MedAE = 13.11s**, **Tail-P95 = 56.90s**, **WAPE = 78.62%**, **$R^2 = +0.3208$**; Val $R^2 = +0.4136$).
3. **Diurnal Peak & Wet-Weather Disparity**: Rush hour adds **`+5.77s/stop`** to Urban Bus LightGBM MAE (`24.94s → 30.71s`) and **`+4.33s/stop`** to Suburban Bus (`21.99s → 26.32s`), versus only **`+0.94s/stop`** on Urban Trams (`19.06s → 20.00s`). Rain elevates mixed-traffic Urban Bus MAE (`27.52s` vs `26.88s`) and Suburban Bus MAE (`24.01s` vs `23.44s`), while Urban Trams show virtually zero wet-weather error gap (`19.46s` vs `19.40s`).

---

## 3. Explainable AI (xAI) Diagnostics

> **Sample Scope Disclosure**: All xAI diagnostics below are computed strictly on the **unseen held-out test split** (`Test = 10,291` pooled; `N = 1,000` IPS-weighted subsample for TreeSHAP) of unconstrained LightGBM models (Huber $\delta=120.0\text{s}$) fit on the **50,000-observation 18-cell Horvitz-Thompson IPS-weighted stratified subsample** (`Train = 31,121`, `Val = 10,318`), rather than the 34.6M full-population model. All SHAP, ALE, interaction, and policy-sensitivity outputs represent **observational model attributions and ceteris-paribus sensitivities**, not causally identified treatment effects.

### 3.1 Global & Cohort-Stratified Coalition Attribution (TreeSHAP)

Using exact coalition TreeSHAP additivity $E_w[|\sum_{j \in G}\phi_j(x)|]$ (maximum additivity discrepancy $\le 3.06 \times 10^{-13}\text{s}$; pooled $7.82 \times 10^{-14}\text{s}$), link-level delay predictions were decomposed across all **11 policy domain groups** (summing to **100.0%**) for the Pooled fleet ($E[f(X)] = +4.33\text{s}$), **Urban Tram** ($+2.05\text{s}$), **Urban Bus** ($+5.90\text{s}$), **Suburban Bus** ($+5.56\text{s}$), and **Night Bus** ($+3.41\text{s}$):

![TreeSHAP Beeswarm Summary](figures/xai/shap_beeswarm_summary.png)
![Cross-Cohort TreeSHAP Policy Domain Comparison](figures/xai/shap_group_comparison_by_cohort.png)

#### Complete 11-Group Policy Domain Coalition Shares ([`shap_group_by_cohort.csv`](tables/xai/shap_group_by_cohort.csv))

| Policy Domain Group | Pooled (`+4.33s`) | Urban Tram (`+2.05s`) | Urban Bus (`+5.90s`) | Suburban Bus (`+5.56s`) | Night Bus (`+3.41s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Infrastructure Geometry** (`actual_path_length_meters`, `segment_length_meters`, `tortuosity_ratio`, `lane_capacity`) | **22.2%** | **33.4%** | **27.7%** | **28.5%** | **36.3%** |
| **Infrastructure Bottlenecks** (`signalized_intersection_count`, `interchange_line_count`, `is_metro_proximity`) | **17.2%** | **23.6%** | **14.9%** | **20.8%** | **14.5%** |
| **Operational Delay Propagation** (`prev_stop_delay`) | **12.4%** | **14.1%** | **11.6%** | **10.8%** | **17.8%** |
| **Temporal Congestion Peaks** (`hour_of_day`, `is_peak_hour`) | **10.2%** | 3.2% | **13.7%** | **12.1%** | 2.5% |
| **Infrastructure Right-of-Way** (`is_dedicated_right_of_way`) | **10.0%** | 1.0% | **4.2%** | 2.5% | 2.0% |
| **Meteorological Conditions** (`temperature_c`, `wind_speed_ms`, `precipitation_mm` + rain coalition) | **7.2%** | 6.6% | **8.7%** | 5.8% | 4.0% |
| **Operational Dispatch Regularity** (`headway_deviation`) | **5.9%** | 5.6% | **7.8%** | 2.4% | 5.0% |
| **Operational Schedule Profile** (`trip_progress`) | **5.3%** | **8.1%** | 6.6% | **10.1%** | **11.7%** |
| **Operational Fleet Type** (`is_tram`) | **4.9%** | — | — | — | — |
| **Temporal Day-to-Day** (`day_of_week`, `is_school_day`, `is_public_holiday`) | **3.6%** | 2.3% | 3.5% | 4.3% | 2.9% |
| **Infrastructure Corridor** (`is_study_corridor`) | **1.0%** | 2.0% | 1.2% | 2.7% | 3.2% |
| **Total (Exact Coalition Sum)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |

*(`is_tram` is constant within modal cohorts and therefore excluded from single-cohort models.)*

#### Key Cohort-Specific SHAP Findings ([`shap_by_cohort.csv`](tables/xai/shap_by_cohort.csv), [`shap_precipitation_intensity.csv`](tables/xai/shap_precipitation_intensity.csv))
1. **Unconstrained OSM Right-of-Way Emergence**: With true citywide OSM `bus:lanes`/`railway=tram` tags and **zero monotonicity constraints**, `Infrastructure Right-of-Way` becomes the **#5 policy domain pooled (`10.0%`, `1.50s`; single-feature `8.4%`)**, jumping **7×** inside `urban_bus` (`4.2%`, `0.66s`), **2.4×** inside `suburban_bus` (`2.5%`, `0.47s`), and emerging at **`1.0%` (`0.21s`) inside `urban_tram`** (detecting Warsaw's `0.88%` street-running mixed-traffic tram segments).
2. **Modal Driver Contrasts**: **Urban Tram** ([Beeswarm](figures/xai/shap_beeswarm_urban_tram.png)) is led by `signalized_intersection_count` (`16.1%`, #1 feature) and track geometry (`33.4%`) while insulated from traffic peaks (`3.2%`). **Urban Bus** ([Beeswarm](figures/xai/shap_beeswarm_urban_bus.png)) combines `actual_path_length_meters` (`15.1%`), `hour_of_day` (`11.0%`), signals (`10.8%`), `prev_stop_delay` (`9.5%`), weather (`8.7%`), and headway bunching (`7.8%`). **Suburban Bus** ([Beeswarm](figures/xai/shap_beeswarm_suburban_bus.png)) is dominated by arterial signals (`16.7%`, #1 feature), geometry (`28.5%`), and commuter peaks (`12.1%`) with minor headway bunching (`2.4%`). **Night Bus** ([Beeswarm](figures/xai/shap_beeswarm_night_bus.png)) is governed by link geometry (`36.3%`), nocturnal schedule pacing (`prev_stop_delay` `17.8%`, `trip_progress` `11.7%`), and transfer hubs (`interchange_line_count` `7.8%`).
3. **Non-Linear Heavy Rain Escalation**: Mean absolute rain-coalition TreeSHAP rises **11.8×** from Dry (`0.132s`, $n=638$) and Light rain (`0.187s`, $n=305$) to Moderate (`0.469s`, $n=36$) and **Heavy rain $>1.5\text{ mm/h}$ (`1.554s`, $n=21$)**.

![SHAP Waterfall Extreme Case 1](figures/xai/shap_waterfall_extreme_case_1.png)
![SHAP Waterfall Extreme Case 2](figures/xai/shap_waterfall_extreme_case_2.png)

---

### 3.2 Non-Linear Threshold Detection (Accumulated Local Effects — ALE)

Computed strictly on the held-out test split with IPS-weighted Apley & Zhu centering and exact 2-level binary handling:

| Feature | Tipping Point / Range | Operational Mechanism |
| :--- | :--- | :--- |
| **`is_dedicated_right_of_way`** | Exact 2-level binary `[0, 1]`: **`+1.27s → -2.31s`** (**`-3.58s/link`**) | Unconstrained marginal step reduction on segregated ROW links across the pooled fleet. |
| **`prev_stop_delay`** | Tipping point **`-45.0s`** (`[-1.59s, +18.91s]`) | Early vehicles ($<-45\text{s}$) shed lead time rapidly on the next link (consistent with early-running holding/pacing, a behavioral hypothesis not directly measured in GPS); moderately late vehicles absorb modest timetable slack (`-1.59s`) before saturating. |
| **`signalized_intersection_count`** | Tipping point **`5.0` signals** (`[-3.60s, +10.04s]`) | Delay escalates steeply once inter-stop links cross $\ge 5$ signalized intersections. |
| **`trip_progress`** | Tipping points **`0.054` & `0.944`** (`[-6.47s, +0.93s]`) | Route-origin merge friction transitions to steady mid-route running and sharp end-of-trip slack absorption (`>94%` completion). |
| **`segment_length_meters` / `headway_deviation` / `precipitation_mm`** | `505.7m` (`[-6.02s, +4.36s]`) / `3.0s` (`[-1.27s, +6.15s]`) / `[-0.12s, +1.79s]` | Longer links and positive headway gaps increase marginal link delay; heavy rain induces an upward marginal tail (`+1.79s`). |

![ALE Previous Stop Delay](figures/xai/ale_prev_stop_delay.png)
![ALE Dedicated ROW](figures/xai/ale_is_dedicated_right_of_way.png)

---

### 3.3 Infrastructure Buffering & 2D Bus-Only Interactions (Bus-Lane + TSP Complementarity)

To prevent tram-vs-bus mode confounding, 2D partial-dependence buffering compares **`is_dedicated_right_of_way = 1` vs. `0` strictly within buses (`is_tram = 0` in both arms)**, reporting **signed slope buffering** ($\Delta_{\text{mixed}} - \Delta_{\text{dedicated}}$) separately from **level difference at high shock** (`level_diff_at_shock_s`), alongside exact TreeSHAP interaction values ([`shap_interaction_matrix.csv`](tables/xai/shap_interaction_matrix.csv)):

![Interaction Signals vs Dedicated ROW](figures/xai/interaction_signalized_intersection_count_vs_dedicated_row.png)
![Interaction Headway vs Dedicated ROW](figures/xai/interaction_headway_deviation_vs_dedicated_row.png)

| Stressor Feature (Bus-Only `is_tram = 0`) | Level Savings at Shock (`ROW=0 − ROW=1`) | Signed Slope Buffering | Exact TreeSHAP $\Phi(\text{ROW}, j)$ | Operational Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **`prev_stop_delay`** | **`+4.74s/link`** | **`+0.95s`** (mixed `+0.16s`) | `0.093s` | Bus lanes preserve a large baseline speed advantage and modest slope cushion under upstream delay. |
| **`segment_length_meters`** | **`+4.07s/link`** | **`+0.11s`** (`+5.7%` of `+1.92s`) | `0.109s` | Dedicated bus lanes prevent link-length friction across long arterial segments. |
| **`precipitation_mm`** | **`+3.80s/link`** | `-0.02s` (mixed `+0.01s`) | `0.020s` | Level advantage persists during rain; marginal rain slope is nearly parallel across arms. |
| **`headway_deviation`** | **`+3.63s/link`** | `-0.23s` (`-7.8%` of `+2.90s`) | `0.039s` | Bus lanes cut baseline delay by `3.63s`, though headway bunching escalation persists similarly in both arms. |
| **`signalized_intersection_count`** | **`+2.19s/link`** | **`-2.92s`** (mixed `+2.88s`) | **`0.350s`** | **Key Policy Discovery (Complementarity)**: Bus lanes provide a `+2.19s` baseline advantage, but **still stop at red traffic signals without priority** (`-2.92s` negative slope buffering; largest pairwise TreeSHAP interaction `0.350s` beside diagonal $\Phi(\text{ROW},\text{ROW})=1.508\text{s}$). Dedicated bus lanes and Transit Signal Priority (TSP) are **complementary, not substitutes**. |

---

### 3.4 Rule-Based Ceteris-Paribus Policy Sensitivity Analysis

We evaluate targeted feature perturbations across **50 severe delay incidents** in the held-out test set (mean observed cumulative arrival delay **`507.92s`**, mean predicted `delta_t_run` **`+8.41s`**, mean predicted arrival delay `464.21s`; [`counterfactual_policy_metrics.json`](tables/xai/counterfactual_policy_metrics.json), [`counterfactual_summary.csv`](tables/xai/counterfactual_summary.csv)).

> **Methodological Transparency**: Although DiCE (`method='kdtree'`) was initialized for single-case exploration, it returned **`dice_case_study_counterfactuals_found = 0`** feasible in-distribution counterfactuals under strict immutability and target constraints. Accordingly, all policy metrics below are explicitly labeled **`rule_based_ceteris_paribus_sensitivity_analysis`** — **not DiCE counterfactuals** — with genuine single-link ML model shifts strictly separated from exogenous turnaround holding assumptions, and with both mean/median signed shifts and `% worsened` reported without zero-clamping.

![Counterfactual Policy Impact](figures/xai/counterfactual_policy_impact.png)
![Counterfactual Case Study](figures/xai/counterfactual_case_study.png)

| Policy Lever (Held-Out Severe Incidents, $N=50$) | Applicable $n$ | Genuine ML Link Shift ($\Delta\hat{y}$, Mean / Median) | `% Worsened` | Exogenous Holding Assumption | Implied On-Time Recovery ($\le 120$s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dedicated ROW Upgrade** (`ROW: 0 → 1`, buses only) | `43` | **`+5.43s` / `+4.86s` per link** | **`4.7%`** | `0.0s` | `0.0%` *(single link)* |
| **Dynamic Headway Regularization** (`|hdw| → 0`) | `50` | **`+1.25s` / `+0.24s` per link** | `32.0%` | `0.0s` | `0.0%` *(single link)* |
| **Upstream Delay Absorption** (`prev_stop_delay` reduced) | `50` | **`+1.07s` / `+1.16s` per link** | `30.0%` | **`309.38s`** *(exogenous turnaround reset)* | `28.0%` *(driven by exogenous holding)* |
| **Transit Signal Priority (TSP)** (signals reduced) | `50` | **`+1.01s` / `0.00s` per link** | `20.0%` | `0.0s` | `0.0%` *(single link)* |
| **Joint Multimodal Remedy** (all applicable levers) | `50` | **`+8.09s` / `+7.06s` per link** | **`6.0%`** | **`309.38s`** *(exogenous turnaround reset)* | **`32.0%`** *(holding + link gains)* |

*Key insight*: On a single stop-to-stop link, upgrading mixed-traffic buses to dedicated ROW delivers the largest genuine ML sensitivity (**`+5.43s/link`**, worsening only `4.7%` of incidents), and combining all levers achieves **`+8.09s/link`** (`~202s` if linearly extrapolated across a 25-stop route, subject to non-linear route feedback). Clearing an already-accumulated 8.5-minute backlog (`507.9s`), however, cannot be achieved on a single link and requires upstream turnaround/hub schedule recovery (`309.38s` exogenous reset, restoring `28–32%` to $\le 120\text{s}$).

---

## 4. Deep-Dive Empirical Insights, Scientific Ablations & Methodological Caveats

### 4.1 Empirical Natural Experiments & Operational Mechanisms (34.6M Mart)
1. **Citywide OSM Bus-Lane & Street-Running Tram Natural Experiment**:
   - **Bus-Only (`is_tram = 0`)**: True OSM bus lanes cut observed link running delay (`mean delta_t_run`) by **`-40.1%` during Rush Hour (`+10.71s → +6.42s/link`, `-4.29s/link`** across `975k` bus-lane vs `8.02M` mixed-traffic obs) and **`-33.9%` Off-Peak (`+5.69s → +3.76s/link`, `-1.93s/link`)** — despite endogenous placement on Warsaw's highest-demand arterials (higher incoming cumulative delay: `4.05m` vs `3.67m` peak).
   - **Street-Running Trams (`is_tram = 1`)**: The `0.88%` street-running mixed-traffic tram segments (`80,472` obs) suffer **`+18.86s/link` peak / `+16.31s/link` off-peak** vs. only **`+2.54s/link` peak / `+1.51s/link` off-peak** on segregated tracks (`9.03M` obs) — a **7.4× to 10.8× running-delay penalty** (`-86.5%` / `-90.7%` reduction from track segregation).
2. **Normalized Fractional Headway U-Curve & Single-Rail Tram Platooning**: Across `32.69M` rows with causal arrival headway, **`75.0%`** operate in `Regular (±20%)` (`mean delta_t_run = +5.15s`, `mean arrival = 1.43m`), escalating to `+9.33s` under Severe Bunching (`3.3%`) and `+10.77s` under Severe Gapping (`1.4%`). On high-frequency weekday peak lines (`180–600s` headway), **trams cannot overtake on single rails**: severe tram bunching ($\le 60\text{s}$, $n=34,083$) spikes `delta_t_run` to **`+11.75s`** (**4.15× regular `+2.83s`** and **3.1× worse than severe gapping `+3.79s`**), whereas urban buses form a symmetric U-curve (`+20.06s` bunching → `+11.97s` regular → `+18.40s` gapping).
3. **Hybrid-Work Day-of-Week Asymmetry, Rain Hysteresis, Metro Paradox & December Surge**:
   - **Hybrid Work**: Friday morning peak collapses **`-53%`** vs. Tuesday (`88.0s` vs `187.1s`), while Tuesday/Thursday evening peaks (`313–314s`) exceed Monday (`218.6s`) by **`+44%`**.
   - **Peak-Controlled Rain & Duration Hysteresis**: Controlling for PM-peak confounding narrows the heavy-rain (`>1.5 mm/h`) cumulative delay premium from `+163%` raw to **`+46.3%` PM-peak-controlled** (`6.26m` vs `4.28m`; `delta_t_run` `17.93s` vs `10.64s`), and sustained $\ge 2\text{h}$ rain spikes urban bus PM delay to **`465.3s`** (`delta_t_run = 19.47s`) vs. `305.6s` in hour-1 onset.
   - **Metro 2×2 Asymmetry & Mid-December Congestion**: Urban bus links departing a Metro hub (`1→0`: `+11.54s`) and approaching (`0→1`: `+10.08s`) suffer nearly double the link delay of Metro-to-Metro links (`1→1`: `+5.74s`; `urban_tram 1→1 = -1.05s`, reflecting timetable padding). Comparing clean dry telemetry (`Dec 8–17` vs `Nov 3–27`) isolates a **`+31.4%` pre-Christmas urban bus congestion surge** (`162.9s → 214.1s`) with identical stop dwell (`23.0s → 23.1s`).
   - **Zbiorkom GTFS-RT Departure Alignment**: Aligning `zbk_forecast_delay_s` to physical `departure_delay_seconds` instead of door-open arrival slashes forecast MAE across every cohort: **`urban_tram` `24.3s → 10.5s` (`-57.0%`)**, **`urban_bus` `16.4s → 10.8s` (`-34.1%`)**, **`suburban_bus` `13.8s → 9.6s` (`-30.7%`)**, **`night_bus` `12.1s → 8.9s` (`-25.9%`)**.

### 4.2 Scientific Ablations & Methodological Caveats
Four targeted stratified-50k ablations (evaluated under IPS-weighted purged temporal validation) validate model robustness and clarify causal limits:
1. **Reduced-Form Exogenous-Only Ablation (Post-Treatment Mediator Check)**: Dropping both operational mediators (`prev_stop_delay` and `headway_deviation`, leaving 22 exogenous features) retains **~98% of pooled $R^2$** (`+0.0561` vs `+0.0572`) and **slightly improves test MAE** (`26.86s` vs `26.99s` pooled; `urban_tram` improves on every metric: MAE `20.27s` vs `20.70s`, $R^2$ `+0.2007` vs `+0.1957`). Conditioning on upstream lags in the full 24-feature model therefore measures **direct link-level predictive attribution**, not total causal effects of exogenous shocks.
2. **Dwell-Free Running Target (`delta_t_run_pure`) vs. Stop-to-Stop (`delta_t_run`)**: Subtracting upstream dwell (`arr_s - dep_{s-1}`) improves LightGBM MAE, RMSE, and WAPE across every cohort (pooled MAE `26.11s` vs `26.99s`, WAPE `83.14%` vs `94.67%`, $R^2$ `+0.0627` vs `+0.0572`), cuts `prev_stop_delay` SHAP share by **`-42%`** (`11.94% → 6.90%`, confirming nearly half its stop-to-stop share reflects upstream holding/dwell), and raises `is_tram` 3.3× (`8.01% → 26.32%`, capturing tram dwell-buffer bundling).
3. **Clean-Telemetry Window Ablation (Dec 1–6 Warsaw API Throttling)**: Excluding the temporary Dec 1–6 Warsaw City API GPS throttling window leaves pooled LightGBM virtually unchanged (`26.97s` clean `Dec 7–17` vs `26.99s` full `Dec 4–17`), whereas `suburban_bus` suffers a **`+26%` MAE spike** during Dec 4–6 (`36.90s` degraded vs `29.23s` clean) due to sparser suburban GPS interpolation.
4. **Zero Training Support for Freezing Rain & Observational Identification**: All `558,466` `freezing_rain_flag = True` observations (`27` hours) occur after `2026-11-20` (**`0` training observations**), so freezing-rain coefficients cannot be learned out-of-sample from this split. Finally, because bus lanes and TSP are non-randomly assigned by Warsaw ZTM to high-demand arterials, all TWFE, SHAP, ALE, and rule-based policy-sensitivity estimates should be interpreted as **within-route associational benchmarks and observational model sensitivities** rather than randomized causal effects.

---

## 5. Policy Recommendations for Warsaw ZTM

1. **Co-Deploy Dedicated Bus Lanes with Transit Signal Priority (Complementarity Principle)**: Bus-only 2D interaction analysis proves bus lanes deliver substantial baseline savings (`+2.19s..+4.74s/link`, `-40.1%` peak delay in the natural experiment, `-6.20s/link ***` within-route TWFE), but **cannot bypass red signals** (`-2.92s` signal slope interaction; $\Phi(\text{ROW},\text{signals}) = 0.350\text{s}$). Pair bus-lane allocations with TSP green-extension at high-signal arterials ($\ge 5$ signals/link, ALE tipping point) for compounded corridor gains (`+8.09s/link` joint ML sensitivity).
2. **Eliminate Residual Street-Running Tram Bottlenecks & Enforce Single-Rail Headway Control**: Segregating the remaining `0.88%` street-running tram links targets a **7.4×–10.8× running-delay penalty** (`+18.86s` vs `+2.54s` peak), while active headway holding at major transfer hubs prevents single-rail tram platooning (`+11.75s` under $\le 60\text{s}$ bunching — 4.15× regular).
3. **Adaptive Schedule Recovery & Weather/Hybrid-Work Dispatch**: Use turnaround/hub recovery buffers to absorb severe backlogs (`309.4s` exogenous reset restores `28–32%` of extreme incidents), trigger proactive wet-weather reserves when rain persists $\ge 2$ hours (`465.3s` PM bus delay hysteresis), and reallocate Tuesday–Thursday PM peak capacity relative to Friday AM (`-53%` demand collapse).
