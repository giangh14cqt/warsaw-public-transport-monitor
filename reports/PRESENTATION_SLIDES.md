# Warsaw Public Transport Telemetry & Delay Attribution
## Econometric Benchmarking & Explainable AI (xAI) Diagnostics

**Master's Thesis Presentation | University of Warsaw (UW)**  
**Author**: Giang Truong Do  
**Advisor & Department**: Faculty of Economic Sciences & Data Science  
**Date**: December 2026  

---

## Slide 1: Problem Statement & Research Objectives

### The Challenge of Urban Transit Delays
- Public transit delays are non-linear and driven by compounding interactions:
  - **Operational disruptions**: Single-rail tram platooning, headway bunching, and autoregressive upstream carryover.
  - **Infrastructure bottlenecks**: Traffic signals, street-running mixed traffic, and corridor tortuosity.
  - **Weather & seasonal dynamics**: Rain duration hysteresis, sub-zero transitions, and hybrid-work peak asymmetry.
- **Core Research Questions**:
  1. *How do infrastructure bottlenecks, operational lags, and weather shocks drive link-level running delay ($\Delta t_{\text{run}}$)?*
  2. *How effectively do citywide dedicated bus lanes and segregated tramways buffer operational shocks?*
  3. *Can transparent econometric & explainable ML diagnostics guide actionable Warsaw ZTM policy without causal overclaiming?*

---

## Slide 2: End-to-End Pipeline Architecture

```text
[Track B: Warsaw City API (10s Grid)]      [Track A: GTFS-RT Protobuf (30s)]
  │ (dane.um.warszawa.pl bus & tram)          │ (api.zbiorkom.live baseline)
  ▼                                           ▼
[Bronze Daily Parquet Store]               [Raw Hive Parquet Partitions]
  │ (616.0M raw GPS fixes · 61 days)          │
  ▼                                           │
[Silver Kinematic Trajectories]               │
  │ (485.9M fixes · DST-safe · ±3h UTC stitch)│
  ▼                                           │
[Gold Reconstructed Stop Events] ─────────────┘
  │ (42.82M events · 1.69M trips · 100% calendar-compliant)
  ▼
[Embedded Zero-Lock DuckDB Streaming Fusion]
   ├── IMGW-PIB (WMO 12375) & Open-Meteo Weather (2,523 hrs · m/s · 1h/3h lags)
   ├── True Citywide OSM + GTFS Shapes (10,081 links · 35,295 OSM ways · 87.0% lanes)
   ├── Polish School & Holiday Calendar (incl. Dec 24 Wigilia from 2025+)
   └── Stop Interchanges (6,894 stops · 300m Metro M1/M2 buffers across 39 stations)
  ▼
[Full 34.62M Population & 18-Cell Horvitz-Thompson IPS Weighting]
   └── 34,616,239 adjacent stop-to-stop links × 58 columns (~1.39 GB · 1.58M trips)
  ▼
[Purged Temporal Block Validation (30m Embargo · ±4h Trip & 45m Vehicle Purging)]
   ├── Econometric TWFE Baseline (OLS / WLS + Exact Chunked Route-Clustered CRVE)
   ├── Unconstrained Gradient Boosters (LightGBM & CatBoost · Huber Loss δ=120.0s)
   └── xAI Suite (11-Group Coalition TreeSHAP · ALE · Bus-Only 2D ROW · Policy Sensitivity)
```

---

## Slide 3: Telemetry Scale & True Citywide OSM Topology

- **Observed Ground-Truth Tier (Track B Historian, Oct 18 – Dec 17, 2026 — 61 Days)**:
  - **Bronze Daily Parquet**: **616,002,763 raw GPS fixes** unpacked into fast daily Parquet partitions.
  - **Silver Trajectories**: **485,906,046 cleaned GPS fixes** ($\le 300\text{s}$ age, ZTM Oct 25 DST wall-clock fold resolved, **±3h UTC midnight-stitched** eliminating the `00:00 UTC` night-bus cliff: `8,170 → 8,086 → 8,096 → 8,010` trips across `00:00–03:00` CET).
  - **Gold Stop Events**: **42,817,402 stop events** (`38,942,675` `STOPPED`) across **1,687,242 service-dated trips** with sub-10s linear interpolation.
- **Unified Feature Mart (`feature_mart_observed.parquet`: 34,616,239 rows × 58 cols, ~1.39 GB, 1.58M trips)**:
  - **True Citywide OSM Topology**: **10,081 links** built from **35,295 cached Warsaw OSM ways** (`98.79%` match rate, `87.0%` OSM `lanes` coverage, `max tortuosity = 3.000`): **`urban_tram = 99.12%` ROW** (`0.88%` street-running trams), **`urban_bus = 10.67%`**, **`suburban_bus = 10.94%`**, **`night_bus = 10.22%`**.
  - **Clean Operational & Weather Covariates**: Causal arrival-based `headway_deviation`, `delta_t_run` (mean `+5.85s`) & dwell-free `delta_t_run_pure` (mean `-15.51s`), standardized `wind_speed_ms` (mean `3.04 m/s`, max `6.56 m/s`), spanning late-Oct `9.3°C` $\to$ Dec `-0.1°C` (`27` freezing-precip hrs).

---

## Slide 4: Validation Strategy: Zero Leakage, IPS Debiasing & Honest Losses

### 1. Full-Population Evaluation & 18-Cell Stratified IPS Subsampling
- **Full-Scale Benchmark**: Evaluated on all **34,616,239** records (`w_i = 1.0`, `OLS + CRVE` TWFE & unweighted Huber GBMs).
- **xAI & Ablation Subsamples**: **50,000-row 18-cell** trajectory-preserving stratified sample (`3 Weather × 3 Infra [tram_row, bus_row, bus_mixed] × 2 Peak`) with normalized Horvitz-Thompson IPS weights:
  $$w_i = \frac{N_{\text{pop}, k} / N_{\text{pop, total}}}{n_{\text{sample}, k} / n_{\text{sample, total}}} \quad (\text{recovers 34.6M margins within } \le 0.43\text{ pp})$$

### 2. Zero-Leakage Purged Chronological Split (`verify_no_leakage() = True`)
- **Exact Pooled Windows**: **Train** `20,759,089` (`Oct 18–Nov 20`) | **Val** `6,887,356` (`Nov 20–Dec 4`) | **Test** `6,911,838` (`Dec 4–Dec 17`).
- **Triple-Barrier Isolation**: 30-min blackout embargo (`39.5m` / `30.3m` realized), $\pm 4\text{h}$ boundary trip purging (`1,440` / `798` crossings), and **45-min physical `vehicle_id` rotation purging** (`0` trip & `0` vehicle leaks across all 5 cohorts).
- **Loss & Hygiene**: Unconstrained trees (`use_monotone_constraints=False`), **Huber loss ($\delta = 120.0\text{s}$)**, in-fold feature winsorization ONLY (**targets never winsorized**), native `NaN` preserved, and IPS-weighted validation early stopping.

---

## Slide 5: Full-Population Hold-Out Benchmark ($N_{\text{test}} = 6{,}911{,}838$)

### Strictly Unseen Test Metrics (`test_*`, Target: $\Delta t_{\text{run}}$, 0 Terminal Layovers)

| Transit Cohort | Model Architecture | Test MAE | Test RMSE | MedAE | Tail-P95 | WAPE | Test $R^2$ | Dry / Rain MAE | Peak / Off-Peak |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pooled** *($6.91\text{M}$)* | **TWFE (OLS + CRVE)** | 27.82s | 42.65s | 19.27s | 76.31s | 98.57% | +0.0225 | 27.71 / 28.12 | 30.54 / 26.26 |
| | **LightGBM (Huber)** | **25.85s** | **40.63s** | **17.49s** | **71.87s** | **91.60%** | **+0.1132** | **25.75 / 26.14** | **28.55 / 24.30** |
| | **CatBoost (Huber)** | 26.72s | 41.65s | 18.14s | 73.93s | 94.66% | +0.0681 | 26.60 / 27.03 | 29.49 / 25.13 |
| **Urban Tram** *($1.82\text{M}$)* | **TWFE (OLS + CRVE)** | 24.40s | 34.66s | 17.04s | 68.11s | 98.81% | +0.0194 | 24.43 / 24.33 | 24.89 / 24.10 |
| | **LightGBM (Huber)** | **19.41s** | **28.84s** | **13.11s** | **56.90s** | **78.62%** | **+0.3208** | **19.40 / 19.46** | **20.00 / 19.06** |
| **Urban Bus** *($4.47\text{M}$)* | **TWFE (OLS + CRVE)** | 29.16s | 45.40s | 19.94s | 80.81s | 98.41% | +0.0212 | 28.98 / 29.65 | 32.88 / 27.01 |
| | **LightGBM (Huber)** | **27.05s** | **43.28s** | **17.92s** | **75.90s** | **91.29%** | **+0.1104** | **26.88 / 27.52** | **30.71 / 24.94** |
| **Suburban Bus** *($480\text{k}$)* | **TWFE (OLS + CRVE)** | 27.91s | 43.23s | 20.16s | 72.59s | 97.74% | +0.0266 | 27.71 / 28.42 | 30.94 / 26.12 |
| | **LightGBM (Huber)** | **23.60s** | **38.57s** | **16.47s** | **62.80s** | **82.65%** | **+0.2250** | **23.44 / 24.01** | **26.32 / 21.99** |
| **Night Bus** *($124\text{k}$)* | **TWFE (OLS + CRVE)** | 26.87s | 39.10s | 21.33s | 68.12s | 100.12% | +0.0170 | 26.95 / 26.44 | — / 26.87 |
| | **LightGBM (Huber)** | **22.57s** | **34.66s** | **17.61s** | **57.97s** | **84.10%** | **+0.2275** | **22.66 / 22.11** | — / **22.57** |

- **5.0×–16.5× $R^2$ Gain**: LightGBM reaches **$R^2 = +0.3208$** on Urban Trams (Val $+0.4136$), **`+0.2275`** Night Bus, **`+0.2250`** Suburban Bus, **`+0.1132`** Pooled, cutting Tail-P95 by `4.4–11.2s`.
- **Peak & Rain Segregation**: Rush hour adds **`+5.77s/stop`** to Urban Bus MAE vs only **`+0.94s/stop`** on Urban Trams (rain gap `+0.64s` vs `+0.06s`).

---

## Slide 6: Econometric Panel Specification (20.76M TWFE + Route-Clustered CRVE)

### Within-Route Structural Specification (`N = 20,759,089`, `268` routes × `24` hours)
$$\Delta t_{\text{run}, ist} = \alpha_{\text{route}(i)} + \lambda_{\text{hour}(t)} + \mathbf{X}_{ist}\boldsymbol{\beta} + \varepsilon_{ist} \quad (\text{Overall } R^2 = 0.0247,\; \text{Within } R^2 = 0.0107)$$

| Key Structural Regressor | Coef ($\hat{\beta}$) | Cluster SE | $t$-stat | $P>\|t\|$ | Interpretation (Within Same Route & Hour) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`is_dedicated_right_of_way`** | **`-6.20s`** | `0.84` | **`-7.35`** | **`<0.0001 ***`** | True OSM ROW cuts running delay growth by **6.20s/link** |
| **`signalized_intersection_count`** | **`+1.33s`** | `0.11` | **`+12.19`** | **`<0.0001 ***`** | Each traffic signal adds **+1.33s/link** |
| **`precipitation_mm` / `precip_lag_1h`** | **`+2.27s` / `+1.00s`** | `0.24 / 0.14` | **`+9.55` / `+7.06`** | **`<0.0001 ***`** | Contemporaneous + 1h lagged wet-road persistence |
| **`is_school_day` / `is_public_holiday`** | **`+2.17s` / `-1.82s`** | `0.16 / 0.18` | **`+13.80` / `-10.26`** | **`<0.0001 ***`** | Strong Polish academic & statutory holiday demand shifts |
| **`lane_capacity`** | **`-0.81s`** | `0.36` | **`-2.22`** | **`0.0270 *`** | Wider OSM multi-lane corridors reduce link friction |
| `headway_deviation` / `_is_missing` | `+0.002s` / `-1.49s` | `0.0002 / 0.19` | `+8.91` / `-7.91` | `<0.0001 ***` | Causal arrival headway & explicit missingness control |

- **Exact Chunked CRVE**: Absorbed-FE DoF-adjusted route-clustered SEs (`268` clusters); `is_tram` (time-invariant) and `freezing_rain_flag` (`0` train rows Oct 18–Nov 20; all `558k` events in Val/Test) cleanly absorbed.

---

## Slide 7: Global & Cohort Coalition Attribution (11-Group TreeSHAP)

### Held-Out IPS-Weighted Test Attribution (50k Subsample · Exact Coalition Additivity $\max|\Delta| \le 3.1 \times 10^{-13}\text{s}$)

| Policy Domain Group (All 11 Groups = 100%) | Pooled (`+4.33s`) | Urban Tram (`+2.05s`) | Urban Bus (`+5.90s`) | Suburban Bus (`+5.56s`) | Night Bus (`+3.41s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Infrastructure Geometry** *(length, tortuosity, lanes)* | **22.2%** | **33.4%** | **27.7%** | **28.5%** | **36.3%** |
| **Infrastructure Bottlenecks** *(signals, hubs, Metro)* | **17.2%** | **23.6%** | **14.9%** | **20.8%** | **14.5%** |
| **Operational Delay Propagation** *(`prev_stop_delay`)* | **12.4%** | **14.1%** | **11.6%** | **10.8%** | **17.8%** |
| **Temporal Congestion Peaks** *(`hour_of_day`, peak)* | **10.2%** | 3.2% | **13.7%** | **12.1%** | 2.5% |
| **Infrastructure Right-of-Way** *(`is_dedicated_row`)* | **10.0%** | 1.0% | **4.2%** | 2.5% | 2.0% |
| **Meteorological Conditions** *(temp, wind, rain coal.)* | **7.2%** | 6.6% | **8.7%** | 5.8% | 4.0% |
| **Operational Dispatch Regularity** *(`headway_dev`)* | **5.9%** | 5.6% | **7.8%** | 2.4% | 5.0% |
| **Operational Schedule Profile** *(`trip_progress`)* | **5.3%** | **8.1%** | 6.6% | **10.1%** | **11.7%** |
| **Operational Fleet Type** *(`is_tram`)* | **4.9%** | — | — | — | — |
| **Temporal Day-to-Day** + **Infra Corridor** | **3.6% + 1.0%** | 2.3% + 2.0% | 3.5% + 1.2% | 4.3% + 2.7% | 2.9% + 3.2% |

- **Unconstrained OSM ROW Breakthrough**: `Infrastructure Right-of-Way` hits **10.0% (#5 pooled)**, surges **7×** inside `urban_bus` (`4.2%`), and emerges at `1.0%` inside `urban_tram` (detecting street-running trams!). Heavy rain (`>1.5 mm/h`) SHAP jumps **11.8×** (`0.132s → 1.554s`).

*Exhibits*: `reports/figures/xai/shap_beeswarm_summary.png`, `reports/figures/xai/shap_group_comparison_by_cohort.png`

---

## Slide 8: Non-Linear Thresholds (ALE) & Empirical Natural Experiments

### 1. Held-Out IPS-Weighted ALE Tipping Points (50k Stratified Test Split)
- **`is_dedicated_right_of_way`** *(exact 2-level binary)*: **`+1.27s → -2.31s` (`-3.58s/link` unconstrained step reduction!)**.
- **`signalized_intersection_count`**: Steep delay escalation beyond **`5.0` signals/link** (`[-3.60s, +10.04s]`).
- **`prev_stop_delay`**: Tipping point at **`-45.0s`** (`[-1.59s, +18.91s]`) — early vehicles rapidly shed lead time (early-holding hypothesis) while delayed trips absorb modest slack before saturating.
- **`trip_progress` & `segment_length_meters`**: Origin/terminal transitions at **`0.054` & `0.944`** (`[-6.47s, +0.93s]`); segment threshold at **`505.7m`** (`[-6.02s, +4.36s]`).

### 2. Citywide 34.6M Empirical Natural Experiments & Operational Mechanisms
- **Bus-Only OSM Bus Lanes (`is_tram = 0`)**: Cut observed link delay by **`-40.1%` Peak** (`+10.71s → +6.42s/link`, `-4.29s`) and **`-33.9%` Off-Peak** (`+5.69s → +3.76s/link`), despite endogenous placement on high-demand arterials.
- **Street-Running Trams (`0.88%` of tram links)**: Suffer **`+18.86s` Peak / `+16.31s` Off-Peak** vs **`+2.54s` / `+1.51s`** segregated — a **7.4× to 10.8× penalty** (`-86.5%` / `-90.7%` reduction from track segregation).
- **Single-Rail Tram Platoons, Hybrid Work & Hysteresis**: Severe tram bunching ($\le 60\text{s}$) spikes **`+11.75s`** (**4.15× regular**, 3.1× worse than gapping); Friday AM collapses **`-53%`** vs Tuesday while Tue/Thu PM exceed Monday **`+44%`**; sustained $\ge 2\text{h}$ rain spikes bus PM delay to **`465.3s`** vs `305.6s` onset; dry mid-Dec bus congestion surges **`+31.4%`**; Zbiorkom departure alignment cuts tram forecast MAE **`-57.0%`** (`24.3s → 10.5s`).

*Exhibits*: `reports/figures/xai/ale_is_dedicated_right_of_way.png`, `reports/figures/xai/ale_prev_stop_delay.png`

---

## Slide 9: Bus-Only 2D ROW Interactions — Bus-Lane + TSP Complementarity

### Symmetric Bus-Only Control (`is_tram = 0` in Both Arms) Eliminates Mode Confounding

| Stressor Feature (Bus-Only) | Level Savings at Shock (`ROW=0 − ROW=1`) | Signed Slope Buffering | Exact TreeSHAP $\Phi(\text{ROW}, j)$ |
| :--- | :---: | :---: | :---: |
| **`prev_stop_delay`** | **`+4.74s / link`** | **`+0.95s`** (mixed `+0.16s`) | `0.093s` |
| **`segment_length_meters`** | **`+4.07s / link`** | **`+0.11s`** (`+5.7%`) | `0.109s` |
| **`precipitation_mm`** | **`+3.80s / link`** | `-0.02s` (mixed `+0.01s`) | `0.020s` |
| **`headway_deviation`** | **`+3.63s / link`** | `-0.23s` (`-7.8%`) | `0.039s` |
| **`signalized_intersection_count`** | **`+2.19s / link`** | **`-2.92s`** (mixed `+2.88s`) | **`0.350s`** *(top pairwise!)* |

- **Key Scientific Discovery**: Dedicated bus lanes cut baseline delay by **`+2.19s..+4.74s/link`** across all 5 stressors (diagonal $\Phi(\text{ROW},\text{ROW}) = 1.508\text{s}$), **but yield negative slope buffering (`-2.92s`) across traffic signals** because bus lanes still queue at red lights without priority.
- **Policy Implication**: **Dedicated Bus Lanes and Transit Signal Priority (TSP) are complements, not substitutes.**

*Exhibits*: `reports/figures/xai/interaction_signalized_intersection_count_vs_dedicated_row.png`, `reports/figures/xai/interaction_headway_deviation_vs_dedicated_row.png`

---

## Slide 10: Rule-Based Ceteris-Paribus Policy Sensitivity & Scientific Ablations

### 1. Policy Sensitivity on 50 Severe Held-Out Incidents (`Mean Delay 507.9s`; `DiCE Found = 0` → Rule-Based Ceteris-Paribus)

| Policy Lever *(Strictly Associational Model Sensitivity)* | Genuine ML Link Shift (Mean / Median) | `% Worsened` | Exogenous Holding Reset | Implied On-Time ($\le 120$s) |
| :--- | :---: | :---: | :---: | :---: |
| **Dedicated ROW Upgrade** (`ROW: 0 → 1`, `43` buses) | **`+5.43s` / `+4.86s` per link** | **`4.7%`** | `0.0s` | `0.0%` *(single link)* |
| **Dynamic Headway Regularization** (`50` incidents) | **`+1.25s` / `+0.24s` per link** | `32.0%` | `0.0s` | `0.0%` *(single link)* |
| **Upstream Delay Absorption** (`50` incidents) | **`+1.07s` / `+1.16s` per link** | `30.0%` | **`309.38s`** *(turnaround)* | `28.0%` *(via holding)* |
| **Transit Signal Priority (TSP)** (`50` incidents) | **`+1.01s` / `0.00s` per link** | `20.0%` | `0.0s` | `0.0%` *(single link)* |
| **Joint Multimodal Remedy** (`50` incidents) | **`+8.09s` / `+7.06s` per link** | **`6.0%`** | **`309.38s`** *(turnaround)* | **`32.0%`** *(holding + link)* |

### 2. Robustness Ablations & Honest Identification Caveats
- **Mediator Check (22 Exogenous-Only Feats)**: Retains **~98% of pooled $R^2$** (`0.0561` vs `0.0572`) and improves MAE (`26.86s` vs `26.99s`; trams improve on every metric).
- **Dwell-Free `delta_t_run_pure`**: Improves MAE/RMSE/WAPE in every cohort (`26.11s` vs `26.99s`), cuts `prev_stop_delay` SHAP **`-42%`**, and raises `is_tram` `3.3×`.
- **Clean Window (Excl. Dec 1–6 GPS Throttling)**: Pooled unchanged (`26.97s` vs `26.99s`); `suburban_bus` degrades `+26%` (`36.90s` vs `29.23s`) on throttled days. All ML/TWFE estimates remain **observational benchmarks**, not randomized causal effects.

*Exhibits*: `reports/figures/xai/counterfactual_policy_impact.png`, `reports/figures/xai/counterfactual_case_study.png`

---

## Slide 11: Evidence-Based Policy Recommendations for Warsaw ZTM

1. **Co-Deploy Dedicated Bus Lanes + Transit Signal Priority (TSP Complementarity)**:
   - Bus lanes deliver **`-6.20s/link ***`** within-route TWFE savings, **`-40.1%`** peak delay reduction, and **`+5.43s/link`** ML sensitivity, but still stop at red lights (`-2.92s` signal slope interaction; $\Phi = 0.350\text{s}$).
   - Pair bus-lane expansion with TSP green-extension on corridors exceeding the **`5.0`-signal ALE tipping point** for compounded gains (**`+8.09s/link`** joint ML sensitivity).
2. **Eliminate Residual Street-Running Tram Bottlenecks & Prevent Single-Rail Platooning**:
   - Segregating the remaining **`0.88%`** mixed-traffic tram links addresses a **7.4×–10.8× running-delay penalty** (`+18.86s` vs `+2.54s` peak).
   - Deploy active headway holding at major hubs (e.g., *Centrum*, *Rondo Daszyńskiego*) to curb single-rail tram bunching (`+11.75s` at $\le 60\text{s}$ — **4.15× regular**).
3. **Adaptive Turnaround Recovery, Rain-Duration Triggers & Hybrid-Work Timetabling**:
   - Use hub turnaround recovery to clear severe backlogs (`309.4s` exogenous reset restores `28–32%` to on-time), trigger wet-weather reserves after **$\ge 2\text{h}$ sustained rain** (`465.3s` PM bus delay), and rebalance Tue–Thu PM capacity (`+44%` vs Monday) against Friday AM (`-53%` vs Tuesday).

---

## Slide 12: Engineering & Open Science Deliverables

- **Production Ingestion Stack**: 10s Warsaw City API poller (`historian_daemon.py`), daily Parquet compactor, Healthchecks.io dead man's switch, and automated 6-hour `rclone` Google Drive backup.
- **Scalable Analytical Engine**: Vectorized Silver/Gold reconstruction with ±3h UTC midnight stitching & DST-safe scheduling, DuckDB streaming feature-mart fusion (**34.62M rows × 58 cols**), memory-bounded DuckDB cohort pushdown, and exact chunked route-clustered CRVE TWFE (**full 34.6M 5-cohort benchmark in 17.9 min**).
- **Reproducibility & Verification**: Complete schema documentation ([`DATA_SCHEMA.md`](../DATA_SCHEMA.md)), interactive DuckDB EDA notebooks (`dataoverview/`), **100% pass rate across all unit and integration tests**, and **25 publication-ready xAI figures + 8 CSV/JSON deliverables** in `reports/`.
- **Open Access Repository**:  
  [`https://github.com/giangh14cqt/warsaw-public-transport-monitor`](https://github.com/giangh14cqt/warsaw-public-transport-monitor)

---

## Questions & Discussion
*Thank you!*
