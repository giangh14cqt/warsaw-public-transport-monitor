# Warsaw Public Transport Telemetry: Data Overview & Visualizations

This directory contains Jupyter notebooks for exploratory data analysis (EDA), visual diagnostics, and telemetry inspection of the **Warsaw Transit Telemetry & Delay Attribution System**.

---

## Notebooks Overview

### 1. [`01_transit_delay_overview.ipynb`](01_transit_delay_overview.ipynb)
**Focus**: *Live High-Frequency Transit Delay Telemetry (Track B Historian Gold)*
- **Fast DuckDB Scanning**: Queries **42.82 million** reconstructed stop events across **61 operating days (October 18 – December 17, 2026)** in Hive-partitioned Parquet without running out of RAM.
- **Daily Ingestion Breakdown**: Tracks `STOPPED` vs. `PASSED` stop-event volume and delay progression across autumn and early winter.
- **Delay Distributions**: Explores arrival delay ($\Delta t$) distributions, kernel density estimates (KDE), and quantiles comparing **Urban Trams, Urban Buses, Suburban Buses, and Night Buses**.
- **Daily Rush-Hour Patterns**: Plots 24-hour delay profiles across Warsaw's morning peak (`07:00–09:00`) and evening peak (`16:00–18:00`).
- **Route Rankings & Geographic Hotspots**: Identifies Warsaw's most delayed and most punctual lines and maps stop-level delay hotspots + a 15-minute diurnal heatmap GIF (`reports/figures/warsaw_delay_diurnal_heatmap.gif`).

### 2. [`02_exogenous_features_overview.ipynb`](02_exogenous_features_overview.ipynb)
**Focus**: *Meteorological Telemetry & Citywide Road Network Topology*
- **Open-Meteo Archive + IMGW-PIB Synoptic Weather**: Audits hourly Warsaw weather (`WMO 12375` / Okęcie, Europe/Warsaw local time, `2,520+` hourly records spanning autumn to early winter) with `wind_speed_ms` standardized strictly to **m/s**, source-priority deduplication, temperature, rainfall, relative humidity, and freezing precipitation.
- **Citywide OSM + GTFS Shape Topology**: Examines **10,081+** stop-to-stop road links across **12 core transit study corridors** (*Al. Jerozolimskie*, *Puławska*, *Al. Jana Pawła II*, *Modlińska*, *Górczewska*, *Trasa Łazienkowska*, *Trasa W-Z*, *Marszałkowska*, *Towarowa/Okopowa*, *Radzymińska*, *Wisłostrada*, *Prosta/Kasprzaka*) and the citywide network — using true OSM `bus:lanes`/`lanes:psv`/`highway=busway`/`railway=tram` segregation, OSM `lanes` capacity, traffic signal density, and **GTFS `shapes.txt`-projected** physical path lengths (`actual_path_length_meters`, `tortuosity_ratio`).
- **Multi-Source Spatiotemporal Fusion**: Demonstrates Track B Historian stop-event joins against weather and OSM/GTFS topology in DuckDB.

### 3. [`03_feature_mart_overview.ipynb`](03_feature_mart_overview.ipynb)
**Focus**: *Master Modeling Feature Mart Exploration, Econometric Diagnostics & Deep-Dive Empirical Insights*
- **Dual-Track Comparative Inventory**: Audits **Track B Observed Ground Truth** (**34.62 million** adjacent stop-to-stop transitions across **58 columns** and **1.58 million** service-dated trips, Oct 18 – Dec 17, 2026) alongside the archival **Track A GTFS-RT Baseline** (8.83M rows, 45 columns, Oct 4–17, 2026).
- **Target Variable Decomposition**: Evaluates operational arrival delay ($\Delta t_{\text{arr}}$), **stop-to-stop delay increment** (`delta_t_run` = $\Delta t_{\text{arr}, s} - \Delta t_{\text{arr}, s-1}$, which includes upstream dwell on intermediate links where ZTM GTFS sets $t_{\text{arr}}^{\text{sched}} = t_{\text{dep}}^{\text{sched}}$), **pure link running delay** (`delta_t_run_pure` = $\Delta t_{\text{arr}, s} - \Delta t_{\text{dep}, s-1}$), and physical dwell (`dwell_seconds`, `prev_dwell_seconds`).
- **Modal Cohort Heterogeneity & Autoregressive Persistence ($\rho$)**: Contrasts segregated electric trams against mixed-traffic urban, suburban, and night buses across delay quantiles, punctuality rates, lag-1 persistence, and normalized route progress (`trip_progress`).
- **Exogenous Meteorological Shocks (Peak-Controlled)**: Evaluates dry vs. rain penalties across corrected `rain_intensity_category` tiers (`0: Dry`, `1: <= 0.5 mm/h`, `2: 0.5–1.5 mm/h`, `3: > 1.5 mm/h`) while explicitly controlling for weekday evening-peak confounding (Simpson's Paradox).
- **Arterial Corridors & Dedicated Right-of-Way**: Benchmarks peak vs. off-peak friction across Warsaw's 12 focal arteries and citywide segments, reporting both pooled and **bus-only (`is_tram = 0`)** ROW comparisons.
- **Network Centrality & Fractional Headway Irregularity**: Quantifies Metro M1/M2 dwell premiums (`is_metro_proximity`) and computes **true normalized fractional headway regimes** ($\delta_h = \text{headway\_deviation} / h_{\text{sched}}$) from raw-second causal arrival-based upstream headways, uncovering the U-shaped bunching/gapping curve.
- **GTFS-RT Forecast Fidelity & Departure Alignment**: Evaluates public Zbiorkom forecasts (`forecast_error_s = arrival_delay_seconds - zbk_forecast_delay_s`) against both physical door-open arrivals and stop-exit departures (`departure_delay_seconds`), showing a 25–56% MAE drop when aligned to departures.
- **Deep-Dive Empirical Insights**: Dedicated analytical suite covering (1) U-shaped bunching & single-rail tram platoon penalty, (2) hybrid-work day-of-week asymmetry (Tue/Thu peak, Friday-AM collapse) & holiday-bridge / Nov 11 Independence March discontinuities, (3) non-linear rain-duration hysteresis & sub-zero tram vulnerability, (4) upstream vs. downstream Metro hub asymmetry & the Metro-to-Metro padding paradox, and (5) clean-telemetry December pre-Christmas congestion surge.
- **Multivariate Correlation & Modeling Readiness Matrix**: Correlation heatmap and descriptive statistics table spanning `delta_t_run`, `delta_t_run_pure`, `prev_dwell_seconds`, operational lags, topology, and meteorological regressors.

---

## How to Run

1. Open the repository in your code editor (such as VS Code or JupyterLab).
2. Select the virtual environment Python interpreter:
   ```bash
   .venv/bin/python
   ```
3. Run the notebook cells interactively (or headless via `.venv/bin/jupyter nbconvert --to notebook --execute --inplace dataoverview/03_feature_mart_overview.ipynb`).

### Tips for Querying Large Datasets
The Track B Historian Gold tier contains **42.82 million stop events** (`1.69M` service-dated trips), and the fused modeling mart (`data/historian/processed/feature_mart_observed.parquet`) contains **34,616,239 records** (~1.39 GB Parquet, `1.58M` service-dated trips). All notebook queries use **DuckDB** for low-RAM vectorized execution:
- **Fast Sampling**: Use `USING SAMPLE 100000 (reservoir, 42)` to preview distributions and plots cleanly.
- **Filter Operational Envelope**: Use `WHERE ABS(arrival_delay_seconds) <= 1800` to focus on normal transit operations and remove extreme non-operational tails.
- **Schema & Data Dictionary**: For full column-level definitions and pipeline specifications across all tiers, see [`DATA_SCHEMA.md`](../DATA_SCHEMA.md).
- **SQL Workbench**: For ready-to-run DuckDB queries, see [`query.sql`](query.sql).
