# Warsaw Transit Telemetry & Delay Attribution: Data Schema Reference

This document provides the canonical technical reference for all data schemas used across the Warsaw Transit Telemetry & Delay Attribution System, including Track B primary observed telemetry (Historian Medallion tiers), Track A legacy GTFS-RT baseline feeds, exogenous auxiliary stores, and the unified modeling feature mart.

---

## 1. Data Flow & Master Analysis Table Overview

The telemetry pipeline processes transit observations through progressive Medallion refinement stages, culminating in the **Observed Master Feature Mart (`data/historian/processed/feature_mart_observed.parquet`)**, which serves as the single source of truth for econometric panel regression, gradient boosting benchmarks, and xAI attribution.

### 1.1 Pipeline Data Flow

```mermaid
flowchart TD
    subgraph INGESTION["Stage 1-2 · Dual-Track Ingestion & Medallion Storage"]
        subgraph TRACK_B["Track B: Observed Ground Truth (Primary)"]
            UM["Warsaw City API\ndane.um.warszawa.pl · 10s grid"]
            BRONZE["Bronze Daily Parquet\ndata/historian/bronze_parquet/date=YYYY-MM-DD/\n616.0M raw GPS fixes (61 days)"]
            SILVER["Silver Trajectories\ndata/historian/silver/date=YYYY-MM-DD/trajectories.parquet\n485.9M GPS fixes · kinematic speed & ±3h UTC stitch"]
            GOLD["Gold Stop Events\ndata/historian/gold/stop_events/date=YYYY-MM-DD/stop_events.parquet\n42.82M stop events · 1.69M trips"]
            UM --> BRONZE --> SILVER --> GOLD
        end

        subgraph TRACK_A["Track A: GTFS-RT Baseline (Reference)"]
            GTFSRT["GTFS-RT Protobuf Feed\napi.zbiorkom.live (v6) · 30s"]
            RAW["Raw Parquet Partitions\ndata/raw/year=YYYY/month=MM/day=DD/\n24.4M records · frozen baseline"]
            GTFSRT --> RAW
        end

        GTFS["Static GTFS Timetable\ndata/historian/gtfs/ + data/gtfs/"]
        GTFS -.->|"schedule match"| GOLD
        GTFS -.->|"schedule reference"| RAW
    end

    subgraph EXOGENOUS["Stage 2 · Exogenous Sources"]
        WEATHER["Synoptic Weather\nimgw_weather_hourly.parquet\n2,523 hrs · Open-Meteo (m/s) + IMGW"]
        OSM["Road & Rail Topology\nosm_corridor_segments.parquet\n10,081 links (35,295 OSM ways · 87.0% lanes · 99.12% tram ROW)"]
        CAL["Polish Calendar\ncalendar_lookup.parquet\n1,461 days (2024-2027) · incl. Dec 24 Wigilia"]
        HUB["Stop Interchanges\ntransit_stop_interchanges.parquet\n6,894 stops · 300m Metro M1/M2 (39 stations)"]
    end

    subgraph FUSION["Stage 3 · Scalable Spatiotemporal Fusion"]
        direction TB
        SQL["DuckDB Streaming Key-Join SQL\npriority deduplication · arrival-based headway · 18-cell Horvitz-Thompson IPS"]
    end

    subgraph MART["Master Analysis Datasets"]
        FM_OBS["feature_mart_observed.parquet (Track B)\n34.62M rows × 58 columns (~1.39 GB · 1.58M trips)\nOct 18 – Dec 17, 2026 (PRIMARY)"]
        FM_REF["feature_mart.parquet (Track A)\n8.83M rows · Oct 4 – Oct 17, 2026 (LEGACY BASELINE)"]
    end

    subgraph ANALYSIS["Stage 4-5 · Modeling & xAI"]
        TWFE["Econometric TWFE\nOLS / WLS + Chunked Route-Clustered CRVE"]
        GBM["LightGBM + CatBoost\nUnconstrained · Huber Loss (δ=120s) · Native NaN"]
        XAI["xAI Suite\nIPS-Weighted Coalition TreeSHAP · ALE · Bus-Only 2D ROW · Sensitivity"]
    end

    GOLD -->|"observed stop events\nΔt_run & Δt_run_pure"| SQL
    RAW -.->|"legacy reference"| SQL
    WEATHER -->|"source-priority hourly join\non timestamp_bucket"| SQL
    OSM -->|"spatial topology join\non prev_stop_id + stop_id"| SQL
    CAL -->|"date join\non calendar_date"| SQL
    HUB -->|"stop centrality join\non stop_id"| SQL
    SQL --> FM_OBS
    SQL -.-> FM_REF
    FM_OBS --> TWFE
    FM_OBS --> GBM
    FM_OBS --> XAI
```

---

### 1.2 Table Relationships (Entity-Relationship Diagram)

```mermaid
erDiagram
    SILVER_TRAJECTORIES {
        VARCHAR service_date
        VARCHAR vehicle_type
        VARCHAR vehicle_number
        VARCHAR route_id
        VARCHAR brigade
        DOUBLE  lat
        DOUBLE  lon
        BIGINT  gps_timestamp_utc
        VARCHAR gps_time_str
        BIGINT  tick_ts
        FLOAT   delta_t_s
        FLOAT   delta_d_m
        FLOAT   speed_mps
        BOOLEAN is_static
        INTEGER n_ticks_seen
        VARCHAR matched_trip_id
        DATE    date
    }

    GOLD_STOP_EVENTS {
        VARCHAR service_date
        VARCHAR trip_id FK
        VARCHAR route_id FK
        VARCHAR brigade
        VARCHAR vehicle_number
        VARCHAR vehicle_type
        INTEGER stop_sequence
        VARCHAR stop_id FK
        VARCHAR stop_name
        BIGINT  scheduled_arrival_utc
        BIGINT  scheduled_departure_utc
        BIGINT  actual_arrival_utc
        BIGINT  actual_departure_utc
        INTEGER arrival_delay_seconds
        INTEGER departure_delay_seconds
        INTEGER dwell_seconds
        INTEGER zbk_forecast_delay_s
        INTEGER forecast_error_s
        VARCHAR event_type
        VARCHAR confidence
        FLOAT   min_distance_to_stop_m
        DATE    date
    }

    IMGW_WEATHER_HOURLY {
        VARCHAR   station_id
        VARCHAR   station_name
        TIMESTAMP timestamp
        TIMESTAMP timestamp_bucket PK
        DOUBLE    temperature_c
        DOUBLE    relative_humidity
        DOUBLE    precipitation_mm
        DOUBLE    wind_speed_ms
        DOUBLE    pressure_hpa
        BOOLEAN   freezing_rain_flag
        DOUBLE    visibility_m
        VARCHAR   source
        VARCHAR   wind_speed_unit
    }

    OSM_CORRIDOR_SEGMENTS {
        VARCHAR edge_id PK
        VARCHAR corridor_name
        VARCHAR stop_id_prev FK
        VARCHAR stop_id_curr FK
        VARCHAR stop_name_prev
        VARCHAR stop_name_curr
        VARCHAR slug_prev
        VARCHAR slug_curr
        DOUBLE  segment_length_meters
        DOUBLE  actual_path_length_meters
        DOUBLE  tortuosity_ratio
        BOOLEAN is_dedicated_right_of_way
        BIGINT  signalized_intersection_count
        BIGINT  lane_capacity
    }

    CALENDAR_LOOKUP {
        VARCHAR calendar_date PK
        BIGINT  is_school_day
        BIGINT  is_public_holiday
        BIGINT  is_holiday_eve
    }

    TRANSIT_STOP_INTERCHANGES {
        VARCHAR stop_id PK
        VARCHAR stop_name
        BIGINT  interchange_line_count
        BIGINT  is_metro_proximity
        DOUBLE  min_dist_to_metro_m
        BIGINT  is_major_transfer_hub
    }

    FEATURE_MART_OBSERVED {
        VARCHAR   service_date
        VARCHAR   trip_id
        VARCHAR   route_id
        VARCHAR   vehicle_id
        INTEGER   stop_sequence
        VARCHAR   stop_id
        VARCHAR   prev_stop_id
        INTEGER   arrival_delay_seconds
        INTEGER   departure_delay_seconds
        INTEGER   dwell_seconds
        INTEGER   prev_dwell_seconds
        INTEGER   prev_stop_delay
        INTEGER   prev2_stop_delay
        DOUBLE    delta_t_run
        DOUBLE    delta_t_run_pure
        INTEGER   delta_t_dwell
        BIGINT    observed_run_time_s
        DOUBLE    trip_progress
        INTEGER   is_tram
        VARCHAR   transit_cohort
        TIMESTAMP arrival_ts
        TIMESTAMP timestamp_bucket
        BIGINT    hour_of_day
        BIGINT    day_of_week
        INTEGER   is_weekend
        INTEGER   is_peak_hour
        BIGINT    is_school_day
        BIGINT    is_public_holiday
        BIGINT    headway_actual_s
        DOUBLE    headway_deviation
        BIGINT    interchange_line_count
        BIGINT    is_metro_proximity
        DOUBLE    temperature_c
        DOUBLE    precipitation_mm
        INTEGER   is_raining
        INTEGER   rain_intensity_category
        DOUBLE    precip_lag_1h
        DOUBLE    precip_3h_cumulative
        DOUBLE    wind_speed_ms
        BOOLEAN   freezing_rain_flag
        VARCHAR   corridor_name
        INTEGER   osm_matched
        DOUBLE    segment_length_meters
        DOUBLE    actual_path_length_meters
        DOUBLE    tortuosity_ratio
        BIGINT    signalized_intersection_count
        BOOLEAN   is_dedicated_right_of_way
        BIGINT    lane_capacity
        INTEGER   is_study_corridor
    }

    SILVER_TRAJECTORIES ||--o{ GOLD_STOP_EVENTS : "linear stop arrival interpolation"
    GOLD_STOP_EVENTS ||--o{ FEATURE_MART_OBSERVED : "adjacent stop transitions (stop_seq = prev_seq + 1)"
    IMGW_WEATHER_HOURLY ||--o{ FEATURE_MART_OBSERVED : "hourly join (timestamp_bucket)"
    OSM_CORRIDOR_SEGMENTS ||--o{ FEATURE_MART_OBSERVED : "priority slug/stop_id join (prev_stop_id + stop_id)"
    CALENDAR_LOOKUP ||--o{ FEATURE_MART_OBSERVED : "date join (CAST(arrival_ts AS DATE) = calendar_date)"
    TRANSIT_STOP_INTERCHANGES ||--o{ FEATURE_MART_OBSERVED : "stop join (stop_id)"
```

---

### 1.3 Table Usage at a Glance

| Dataset | File Path | Format / Scale | Role in System | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Observed Feature Mart (Track B)** | `data/historian/processed/feature_mart_observed.parquet` | Parquet (~1.39 GB, 34,616,239 rows × 58 cols, 1.58M trips) | Master modeling matrix (Observed Ground Truth) | **PRIMARY ANALYSIS** |
| **Gold Stop Events (Track B)** | `data/historian/gold/stop_events/date=*/stop_events.parquet` | Date-partitioned Parquet (42.82M events, 1.69M trips, 22 cols) | Reconstructed stop arrivals & departures | Ground Truth Tier |
| **Silver Trajectories (Track B)** | `data/historian/silver/date=*/trajectories.parquet` | Date-partitioned Parquet (485.9M fixes, 17 cols) | Deduplicated GPS fixes with speed & trip match | Cleaned Silver Tier |
| **Legacy Feature Mart (Track A)** | `data/processed/feature_mart.parquet` | Parquet (~286 MB, 8.83M rows) | Frozen GTFS-RT baseline reference | Legacy Reference |
| **Raw GTFS-RT Partitions (Track A)** | `data/raw/year=*/month=*/day=*/*.parquet` | Hive-partitioned Parquet (24.4M rows) | Track A historical archive (Oct 4–17, 2026) | Legacy Archive |
| **Static GTFS Schedules** | `data/historian/gtfs/` & `data/gtfs/` | Versioned ZIP / DuckDB indices | Weekly content-addressed timetables | Reference Lookup |
| **Hourly Weather Telemetry** | `data/processed/imgw_weather_hourly.parquet` | Parquet (~60 KB, 2,523 rows × 13 cols) | Open-Meteo (`m/s`) + IMGW synoptic weather | Joined into Mart |
| **Corridor & Citywide OSM Topology** | `data/processed/osm_corridor_segments.parquet` | Parquet (~711 KB, 10,081 links × 14 cols; 35,295 OSM ways) | Stop-to-stop geometry, signals, OSM `bus:lanes`/`lanes` (87.0% cov.)/tram ROW | Joined into Mart |
| **Polish Calendar Lookup** | `data/processed/calendar_lookup.parquet` | Parquet (~11 KB, 1,461 days, 2024–2027) | School days & statutory holidays (incl. Dec 24 Wigilia from 2025) | Joined into Mart |
| **Stop Interchanges & Metro** | `data/processed/transit_stop_interchanges.parquet` | Parquet (~230 KB, 6,894 stops × 6 cols) | Transfer centrality & 300m Metro M1/M2 proximity | Joined into Mart |

---

## 2. Primary Analysis Dataset: Unified Observed Feature Mart

* **Canonical File Path**: [`data/historian/processed/feature_mart_observed.parquet`](data/historian/processed/feature_mart_observed.parquet) (`DataPaths.feature_mart_observed` in `src/core/config.py`)
* **Comparative Legacy Reference**: [`data/processed/feature_mart.parquet`](data/processed/feature_mart.parquet) (Track A GTFS-RT baseline)
* **Dimensions**: **34,616,239 rows × 58 columns** (~1.39 GB Snappy-compressed Parquet across **1,580,201** service-dated trips and **269** routes; `is_terminal_stop = FALSE`, adjacent `STOPPED` links `stop_sequence = prev_stop_seq + 1`, `|delta_t_run| <= 600s`, `osm_matched = 98.79%`, ZTM Oct 25 DST wall-clock fold resolved)
* **Observation Unit**: Single adjacent stop-to-stop transit vehicle transition $(i, s-1 \to s, t)$

### Schema & Data Dictionary (Exact 58 Parquet Columns)

| # | Column Name | DuckDB / Parquet Type | Nullable | Domain Taxonomy | Description & Exact Formula / Encoding |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | `service_date` | `VARCHAR` | No | Identifier | Operating GTFS service date (`'YYYY-MM-DD'`), preserving overnight trips crossing `00:00` local time |
| 2 | `trip_id` | `VARCHAR` | No | Identifier | Static GTFS trip identifier (e.g., `'100/1/TP-SZO'`); hashed via DuckDB `hash(trip_id)` during 34M pushdown |
| 3 | `route_id` | `VARCHAR` | No | Identifier | Warsaw ZTM transit line code (e.g., `'17'`, `'186'`, `'709'`, `'N37'`) |
| 4 | `vehicle_id` | `VARCHAR` | Yes | Identifier | Physical fleet number (`vehicle_number` from Gold); hashed via `hash(vehicle_id)` for 34M vehicle-rotation purging |
| 5 | `stop_sequence` | `INTEGER` | No | Operational | Sequential stop index along the trip (`>= 1` since origin stop `0` has no predecessor) |
| 6 | `stop_id` | `VARCHAR` | No | Spatial Key | Current GTFS stop identifier / Zbiorkom stop slug |
| 7 | `stop_name` | `VARCHAR` | Yes | Spatial Label | Human-readable stop name (e.g., `'Centrum 01'`) |
| 8 | `prev_stop_id` | `VARCHAR` | No | Spatial Key | Immediately preceding stop identifier (`stop_sequence - 1`) |
| 9 | `arrival_delay_seconds` | `INTEGER` | No | Cumulative Delay | Observed minus scheduled arrival time at stop $s$: $\Delta t_{\text{arr}, s}$ (seconds; `>0` late, `<0` early) |
| 10 | `departure_delay_seconds` | `INTEGER` | Yes | Cumulative Delay | Observed minus scheduled departure time at stop $s$: $\Delta t_{\text{dep}, s}$ (seconds) |
| 11 | `dwell_seconds` | `INTEGER` | Yes | Operational | Observed stop dwell duration at stop $s$: `actual_departure_utc - actual_arrival_utc` (seconds) |
| 12 | `prev_dwell_seconds` | `INTEGER` | Yes | Operational | Observed dwell duration at upstream stop $s-1$ (seconds); persisted to isolate dwell vs pure running time |
| 13 | `zbk_forecast_delay_s` | `INTEGER` | Yes | Reference Feed | Concurrent Zbiorkom GTFS-RT predicted delay at stop $s$ (seconds) |
| 14 | `forecast_error_s` | `INTEGER` | Yes | Reference Feed | Observed minus forecast delay (`arrival_delay_seconds - zbk_forecast_delay_s`, seconds) |
| 15 | `confidence` | `VARCHAR` | Yes | Data Quality | Gold stop-event reconstruction confidence tier (`'HIGH'`, `'MEDIUM'`, `'LOW'`) |
| 16 | `prev_stop_delay` | `INTEGER` | Yes | Operational | Lag-1 arrival delay at preceding stop $s-1$ ($\Delta t_{\text{arr}, s-1}$, seconds) |
| 17 | `prev2_stop_delay` | `INTEGER` | Yes | Operational | Lag-2 arrival delay two stops prior ($\Delta t_{\text{arr}, s-2}$, seconds) |
| 18 | **`delta_t_run`** | `DOUBLE` | No | **Primary Target** | **Primary modeling target** (stop-to-stop delay increment, seconds): on origin-leaving links (`prev_stop_seq = min_seq`) or explicit timing points (`prev_sched_dep > prev_sched_arr`), equals $\Delta t_{\text{arr}, s} - \Delta t_{\text{dep}, s-1}$; on standard intermediate stops where Warsaw ZTM GTFS sets `prev_sched_dep == prev_sched_arr`, equals $\Delta t_{\text{arr}, s} - \Delta t_{\text{arr}, s-1}$ (which embeds upstream dwell `prev_dwell_seconds` because ZTM bundles dwell into inter-stop timetable time). Bounded to `[-600, +600]`. |
| 19 | **`delta_t_run_pure`** | `DOUBLE` | Yes | **Auxiliary Target** | Pure inter-stop running delay evolution excluding upstream dwell: $\Delta t_{\text{arr}, s} - \Delta t_{\text{dep}, s-1}$ (seconds, strictly negative mean because unscheduled dwell is subtracted out) |
| 20 | `delta_t_dwell` | `INTEGER` | Yes | Operational | Dwell delay increment at stop $s$: $\Delta t_{\text{dep}, s} - \Delta t_{\text{arr}, s}$ (seconds) |
| 21 | `observed_run_time_s` | `BIGINT` | Yes | Operational | Observed link travel time `actual_arrival_utc[s] - actual_departure_utc[s-1]` (seconds) |
| 22 | `trip_progress` | `DOUBLE` | No | Operational | Normalized route completion ratio `(stop_sequence - min_seq) / (max_seq - min_seq)` $\in [0.0, 1.0]$ |
| 23 | `is_origin_stop` | `BOOLEAN` | No | Operational | `true` iff `stop_sequence == min_seq` (always `false` in adjacent transition mart) |
| 24 | `is_terminal_stop` | `BOOLEAN` | No | Operational | `true` iff `stop_sequence == max_seq` (strictly filtered to `false` in Track B mart: 0 terminal layovers) |
| 25 | `is_tram` | `INTEGER` | No | Fleet / Mode | Binary mode flag: `1` for tram (`vehicle_type='tram'` or numeric line `< 100`), `0` for bus |
| 26 | `transit_cohort` | `VARCHAR` | No | Operational | `'urban_tram'` (1–79), `'urban_bus'` (100–599), `'suburban_bus'` (700–899 & L-lines), `'night_bus'` (N01–N95), `'other'` |
| 27 | `arrival_ts` | `TIMESTAMP` | No | Temporal Key | Wall-clock `Europe/Warsaw` local arrival timestamp (`timezone('Europe/Warsaw', to_timestamp(actual_arrival_utc))`) |
| 28 | `timestamp_bucket` | `TIMESTAMP` | No | Temporal Key | Hourly-truncated `Europe/Warsaw` local timestamp (`date_trunc('hour', arrival_ts)`) for weather join |
| 29 | `hour_of_day` | `BIGINT` | No | Temporal | Local Warsaw hour $\in [0, 23]$ |
| 30 | `day_of_week` | `BIGINT` | No | Temporal | DuckDB `EXTRACT(dayofweek)` encoding: **`0 = Sunday, 1 = Monday, ..., 6 = Saturday`** |
| 31 | `is_weekend` | `INTEGER` | No | Temporal | Binary flag: `1` when `day_of_week IN (0, 6)` (Sunday or Saturday), else `0` |
| 32 | `is_peak_hour` | `INTEGER` | No | Temporal | Binary flag: `1` during morning (`07–09`) or evening (`16–18`) peak hours, else `0` |
| 33 | `is_morning_peak` | `INTEGER` | No | Temporal | Binary flag: `1` when `hour_of_day BETWEEN 7 AND 9` |
| 34 | `is_evening_peak` | `INTEGER` | No | Temporal | Binary flag: `1` when `hour_of_day BETWEEN 16 AND 18` |
| 35 | `is_school_day` | `BIGINT` | No | Calendar | `1` if Polish public schools are in session (excludes weekends, school breaks, and public holidays) |
| 36 | `is_public_holiday` | `BIGINT` | No | Calendar | `1` on statutory Polish national holidays (including Dec 24 Wigilia effective 2025+) |
| 37 | `headway_actual_s` | `BIGINT` | Yes | Operational | Causal upstream **arrival** headway at stop $s-1$ behind preceding vehicle on same `(service_date, route_id, prev_stop_id)` within `[10, 3600]` seconds (uses `prev_actual_arr` to eliminate shared `prev_dwell` leakage) |
| 38 | `headway_deviation` | `DOUBLE` | Yes | Operational | Raw headway irregularity in **seconds**: `headway_actual_s - headway_sched_s` (using causal scheduled arrival headway; `NULL` when unavailable — preserved natively by LightGBM/CatBoost and paired with `headway_deviation_is_missing` in TWFE) |
| 39 | `interchange_line_count` | `BIGINT` | No | Infrastructure | Count of distinct scheduled transit lines serving downstream `stop_id` (default `1` if unmatched) |
| 40 | `is_metro_proximity` | `BIGINT` | No | Infrastructure | `1` if downstream `stop_id` is within 300m great-circle radius of any of the 39 Warsaw Metro M1/M2 stations |
| 41 | `temperature_c` | `DOUBLE` | No | Meteorological | Hourly 2m air temperature (°C) |
| 42 | `precipitation_mm` | `DOUBLE` | No | Meteorological | Hourly total precipitation depth (mm/h) |
| 43 | `is_raining` | `INTEGER` | No | Meteorological | Binary flag: `1` if `precipitation_mm > 0`, else `0` |
| 44 | `rain_intensity_category` | `INTEGER` | No | Meteorological | Ordinal integer tier: `0` Dry (`0.0`), `1` Light (`(0.0, 0.5]`), `2` Moderate (`(0.5, 1.5]`), `3` Heavy (`> 1.5 mm/h`) |
| 45 | `precip_lag_1h` | `DOUBLE` | No | Meteorological | Time-verified preceding 1-hour precipitation (`date_diff('hour', prev_ts, ts) = 1`, mm/h) |
| 46 | `precip_3h_cumulative` | `DOUBLE` | No | Meteorological | Time-windowed 3-hour cumulative precipitation (`RANGE BETWEEN INTERVAL '2' HOUR PRECEDING AND CURRENT ROW`, mm) |
| 47 | `wind_speed_ms` | `DOUBLE` | No | Meteorological | 10m horizontal wind speed strictly in **m/s** (Open-Meteo `wind_speed_unit=ms` + IMGW synoptic `m/s`) |
| 48 | `relative_humidity` | `DOUBLE` | No | Meteorological | Hourly relative humidity (%) |
| 49 | `freezing_rain_flag` | `BOOLEAN` | No | Meteorological | `true` when `temperature_c <= 0.5` and `precipitation_mm > 0.0` (icing / sleet risk) |
| 50 | `corridor_name` | `VARCHAR` | Yes | Topology | Name of one of 12 Warsaw study corridors (if matched), else `NULL` |
| 51 | `osm_matched` | `INTEGER` | No | Data Quality | Binary join flag: `1` if `(prev_stop_id, stop_id)` matched `osm_corridor_segments.parquet`, else `0` |
| 52 | `segment_length_meters` | `DOUBLE` | No | Topology | Straight-line geodesic inter-stop distance (meters; `500.0` fallback if `osm_matched=0`) |
| 53 | `actual_path_length_meters` | `DOUBLE` | No | Topology | Metric GTFS shape centerline path distance (meters; capped against loop-jump artifacts) |
| 54 | `tortuosity_ratio` | `DOUBLE` | No | Topology | Path sinuosity `actual_path_length_meters / segment_length_meters` $\in [1.0, 3.0]$ |
| 55 | `signalized_intersection_count` | `BIGINT` | No | Topology | Count of OSM traffic signal nodes within corridor buffer along the link (metric projection) |
| 56 | `is_dedicated_right_of_way` | `BOOLEAN` | No | Topology | Physical ROW segregation derived from OSM `bus:lanes`/`highway=busway`/`railway=tram` tags (distinguishing segregated tram tracks from street-running rails and true citywide bus lanes) |
| 57 | `lane_capacity` | `BIGINT` | No | Topology | Corridor vehicular lane count from OSM `lanes` tag (`2` fallback when unmatched/untagged) |
| 58 | `is_study_corridor` | `INTEGER` | No | Topology | Binary flag: `1` if segment lies on one of Warsaw's **12 focal study corridors** (`corridor_name IS NOT NULL`), else `0` |

> **Runtime Sampling Column (`inverse_sampling_weight`, `DOUBLE`)**: Not stored on disk in `feature_mart_observed.parquet`; dynamically appended by `src/fusion/sampling.py` (`load_feature_mart_sample()`).
> - For full-population runs (`strategy="none"` / `sample_size=0`), `inverse_sampling_weight = 1.0` identically.
> - For stratified subsamples (`strategy="stratified"`), trips are stratified across **18 orthogonal cells** (`3 weather [dry, light_rain, mod_heavy_rain]` $\times$ `3 infrastructure [tram_row, bus_dedicated_row, bus_mixed_traffic]` $\times$ `2 diurnal [peak, offpeak]`) and weighted via exact global stop-level Horvitz-Thompson IPS weights:
>   $$w_i = \frac{N_{\text{pop}, k} / N_{\text{pop, total}}}{n_{\text{sample}, k} / n_{\text{sample, total}}}$$
>   normalized to mean `1.0` across the sample.

---

## 3. Feature Subsets & Modeling Specifications

### A. Econometric Baseline: Two-Way Fixed Effects (TWFE) Panel Regression (`src/models/twfe.py`)
* **Dependent Variable ($Y$)**: `delta_t_run` (primary) or `delta_t_run_pure` (ablation).
* **Specification**:
  $$\Delta t_{\text{run}, i,s,t} = \alpha_{\text{route}(i)} + \lambda_{\text{hour}(t)} + \mathbf{X}_{i,s,t}\boldsymbol{\beta} + \varepsilon_{i,s,t}$$
* **Fixed Effects**: Entity FE $\alpha_i$ (`route_id`, 268 routes) + Time FE $\lambda_t$ (`hour_of_day`, 24 hours), demeaned via `pyhdfe` (`N <= 2M`) or vectorized `np.bincount` alternating projections (`N > 2M`), with converged FE recovery (`max_delta < 1e-5`, up to 25 iterations).
* **Estimation & Standard Errors**:
  - **OLS** on full 34.6M population (`w_i = 1.0`, `N_train = 20,759,089`); **WLS** with weighted moments (`overall_r2`, `within_r2`, `std_coefficients`, `elasticities`) on IPS-weighted stratified subsamples.
  - **Route-Clustered CRVE** (`cov_type="cluster"`): `statsmodels` for `N <= 2M`; exact chunked route-clustered meat matrix $\sum_g (\mathbf{X}_g^\top \mathbf{W}_g \hat{\mathbf{e}}_g)(\mathbf{X}_g^\top \mathbf{W}_g \hat{\mathbf{e}}_g)^\top$ with absorbed-FE degrees-of-freedom adjustment for `N > 2M`.
* **Regressors**: All active non-collinear numeric features from `FeatureRegistry.benchmark_features` (excluding `hour_of_day`, `is_peak_hour`, `day_of_week`, and `segment_length_meters` to avoid FE/linear collinearity; adding `headway_deviation_is_missing` when `headway_deviation` contains `NULL`s; pruning rank-deficient columns via column-scaled Gram QR).

### B. Machine Learning Benchmark: LightGBM & CatBoost (`src/models/gbm.py`, `src/core/config.py`)
* **Target**: `delta_t_run` (primary) or `delta_t_run_pure` (ablation).
* **Objective & Regularization**: Huber loss ($\delta = 120.0\text{s}$ for `delta_t_run`; $250.0\text{s}$ for `arrival_delay_seconds`), unconstrained by default (`use_monotone_constraints=False`), in-fold winsorization on `prev_stop_delay`, `prev2_stop_delay`, and `headway_deviation` (training targets are **never** winsorized), native `NaN` routing preserved, IPS `sample_weight` applied to both training and early-stopping validation (`eval_sample_weight` / `cb.Pool(..., weight=w_val)`).
* **Validation**: Purged chronological 60/20/20 split with 30-min embargo, $\pm 4\text{h}$ boundary trip purging, and 45-min physical `vehicle_id` rotation purging (`verify_no_leakage()` audits both Train–Val and Val–Test boundaries for both `trip_id` and `vehicle_id`). Evaluation metrics in `benchmark_comparison.csv` / `benchmark_by_cohort.csv` use `test_*` columns (`test_mae`, `test_rmse`, `test_medae`, `test_p95_error`, `test_wape`, `test_r2`, and regime MAEs).
* **Exact Canonical 24-Feature Vector (`FeatureRegistry.benchmark_features` in `src/core/config.py:171-198`)**:
  1. `prev_stop_delay` (Operational Delay Propagation)
  2. `signalized_intersection_count` (Infrastructure Bottlenecks)
  3. `segment_length_meters` (Infrastructure Geometry)
  4. `actual_path_length_meters` (Infrastructure Geometry)
  5. `tortuosity_ratio` (Infrastructure Geometry)
  6. `interchange_line_count` (Infrastructure Bottlenecks)
  7. `is_metro_proximity` (Infrastructure Bottlenecks)
  8. `is_dedicated_right_of_way` (Infrastructure Right-of-Way)
  9. `is_study_corridor` (Infrastructure Corridor)
  10. `trip_progress` (Operational Schedule Profile)
  11. `headway_deviation` (Operational Dispatch Regularity)
  12. `hour_of_day` (Temporal Congestion Peaks)
  13. `day_of_week` (Temporal Day-to-Day)
  14. `is_peak_hour` (Temporal Congestion Peaks)
  15. `is_school_day` (Temporal Day-to-Day)
  16. `is_public_holiday` (Temporal Day-to-Day)
  17. `is_tram` (Operational Fleet Type)
  18. `lane_capacity` (Infrastructure Geometry)
  19. `precipitation_mm` (Meteorological Conditions)
  20. `precip_lag_1h` (Meteorological Conditions)
  21. `precip_3h_cumulative` (Meteorological Conditions)
  22. `temperature_c` (Meteorological Conditions)
  23. `wind_speed_ms` (Meteorological Conditions)
  24. `freezing_rain_flag` (Meteorological Conditions)

### C. Explainable AI (xAI) Suite (`src/xai/`)
* **TreeSHAP (`shap_explainer.py`)**: Strictly out-of-sample held-out `test_df` evaluation (IPS-weighted, no extreme-event injection, no train fallback). Policy-domain group importance computed via exact Shapley coalition additivity $E_w[|\sum_{j \in G} \phi_j(x)|]$. Optional `coalesce_precipitation=True` merges `precip_lag_1h`, `precip_3h_cumulative`, and `freezing_rain_flag` into `precipitation_mm` for single-feature display.
* **Accumulated Local Effects (`ale_curves.py`)**: Strictly held-out `test_df` with IPS-weighted Apley & Zhu bin-count centering, exact 2-level `[0, 1]` handling for binary indicators (`is_dedicated_right_of_way`), and width-normalized curvature tipping detection (`min_change_seconds` enforced).
* **2D Dedicated ROW Interactions (`interactions.py`)**: Bus-only symmetric control (`is_tram = 0` in both arms), IPS-weighted, reporting honest signed slope buffering (`delta_mixed - delta_dedicated`) separately from `level_diff_at_shock_s` alongside exact TreeSHAP interaction matrices (`shap_interaction_matrix.csv`).
* **Rule-Based Ceteris-Paribus Policy Sensitivity (`counterfactuals.py`)**: Perturbs actionable features (`prev_stop_delay`, `headway_deviation`, `is_dedicated_right_of_way` [strictly applicable to `ROW == 0 & is_tram == 0` buses], `signalized_intersection_count`) while holding immutable environmental/physical features fixed (`FeatureRegistry.immutable`). Reports honest signed ML single-link `delta_t_run` shifts and `pct_worsened` strictly separated from any exogenous upstream holding assumption (`exogenous_upstream_reduction_s`), and logs `dice_case_study_counterfactuals_found` transparently.

---

## 4. Ingestion & Auxiliary Source Schemas

### A. Track B Primary: Gold Stop Events
* **Directory**: `data/historian/gold/stop_events/date=YYYY-MM-DD/stop_events.parquet`
* **Format**: Date-partitioned Snappy Parquet (22 columns; **42,817,402** stop events [`42.82M`, `38,942,675` `STOPPED`] across **1,687,242** service-dated trips over 61 days, Oct 18–Dec 17, 2026)
* **Generation**: Linearly interpolated from Silver trajectories matched to active GTFS schedules using ZTM wall-clock day-offset + fold UTC conversion (DST-safe).

| Field Name | Parquet / DuckDB Type | Description |
| :--- | :--- | :--- |
| `service_date` | `VARCHAR` | GTFS operating service date (`'YYYY-MM-DD'`) |
| `trip_id` | `VARCHAR` | Matched GTFS trip identifier |
| `route_id` | `VARCHAR` | Transit line number (e.g., `'1'`, `'175'`, `'N42'`) |
| `brigade` | `VARCHAR` | ZTM vehicle duty / brigade code |
| `vehicle_number` | `VARCHAR` | Physical vehicle fleet identifier |
| `vehicle_type` | `VARCHAR` | `'bus'` or `'tram'` |
| `stop_sequence` | `INTEGER` | Stop sequence index along trip |
| `stop_id` | `VARCHAR` | Stop post / Zbiorkom stop slug identifier |
| `stop_name` | `VARCHAR` | Official stop name |
| `scheduled_arrival_utc` | `BIGINT` | Scheduled arrival Unix epoch seconds (UTC) |
| `scheduled_departure_utc` | `BIGINT` | Scheduled departure Unix epoch seconds (UTC) |
| `actual_arrival_utc` | `BIGINT` | Reconstructed observed arrival Unix epoch seconds (UTC) |
| `actual_departure_utc` | `BIGINT` | Reconstructed observed departure Unix epoch seconds (UTC) |
| `arrival_delay_seconds` | `INTEGER` | Observed minus scheduled arrival time (seconds) |
| `departure_delay_seconds` | `INTEGER` | Observed minus scheduled departure time (seconds) |
| `dwell_seconds` | `INTEGER` | Observed stop dwell duration (seconds) |
| `zbk_forecast_delay_s` | `INTEGER` | Concurrent Zbiorkom GTFS-RT forecast delay (seconds) |
| `forecast_error_s` | `INTEGER` | `arrival_delay_seconds - zbk_forecast_delay_s` (seconds) |
| `event_type` | `VARCHAR` | Stop observation classification (`'STOPPED'`, `'PASSED'`, `'MISSED'`) |
| `confidence` | `VARCHAR` | Reconstruction confidence (`'HIGH'`, `'MEDIUM'`, `'LOW'`) |
| `min_distance_to_stop_m` | `FLOAT` | Closest GPS trajectory approach distance to stop post (meters) |
| `date` | `DATE` | Hive partition date |

---

### B. Track B Primary: Silver Kinematic Trajectories
* **Directory**: `data/historian/silver/date=YYYY-MM-DD/trajectories.parquet`
* **Format**: Date-partitioned Snappy Parquet (17 columns; **485,906,046** cleaned GPS fixes [`485.9M`] across 61 days)
* **Processing**: Deduplicated, stale-transponder filtered (`<= 300s`), DST-resolved, ±3h UTC midnight-stitched across adjacent daily partitions to recover `00:00–02:00` night-bus trajectories without cross-day duplicates, with vectorized kinematic speed computation.

| Field Name | Parquet / DuckDB Type | Description |
| :--- | :--- | :--- |
| `service_date` | `VARCHAR` | Owning GTFS service date (`'YYYY-MM-DD'`) |
| `vehicle_type` | `VARCHAR` | `'bus'` or `'tram'` |
| `vehicle_number` | `VARCHAR` | Physical fleet number |
| `route_id` | `VARCHAR` | Transit line identifier |
| `brigade` | `VARCHAR` | ZTM duty / brigade code |
| `lat` | `DOUBLE` | WGS84 latitude |
| `lon` | `DOUBLE` | WGS84 longitude |
| `gps_timestamp_utc` | `BIGINT` | Vehicle GPS observation epoch seconds (UTC) |
| `gps_time_str` | `VARCHAR` | Original local timestamp string from Warsaw City API |
| `tick_ts` | `BIGINT` | 10-second wall-clock poll tick epoch seconds (UTC) |
| `delta_t_s` | `FLOAT` | Elapsed seconds since previous GPS fix for the same vehicle |
| `delta_d_m` | `FLOAT` | Great-circle displacement from previous fix (meters) |
| `speed_mps` | `FLOAT` | Instantaneous kinematic speed `delta_d_m / delta_t_s` (m/s) |
| `is_static` | `BOOLEAN` | `true` if vehicle is stationary (at stop or red light) |
| `n_ticks_seen` | `INTEGER` | Count of 10s polling ticks observing this stationary/deduplicated fix |
| `matched_trip_id` | `VARCHAR` | Assigned static GTFS `trip_id` |
| `date` | `DATE` | Hive partition date |

---

### C. Track A Legacy Baseline: Raw Partitioned GTFS-RT Telemetry
* **Directory**: `data/raw/year=YYYY/month=MM/day=DD/*.parquet`
* **Scale**: 24,395,598 frozen baseline GTFS-RT records (Oct 4–17, 2026).

| Field Name | PyArrow Type | Description |
| :--- | :--- | :--- |
| `feed_timestamp` | `INT64` | Unix epoch seconds when GTFS-RT feed was produced |
| `trip_id` | `STRING` | Static GTFS trip identifier |
| `route_id` | `STRING` | Public line identifier |
| `start_date` | `STRING` | Scheduled trip start date (`'YYYYMMDD'`) |
| `start_time` | `STRING` | Scheduled trip start time (`'HH:MM:SS'`) |
| `vehicle_id` | `STRING` | Vehicle tracker code |
| `stop_sequence` | `INT32` | Stop sequence index |
| `stop_id` | `STRING` | Stop identifier |
| `arrival_delay_seconds` | `INT32` | Forecast/observed arrival delay (seconds) |
| `departure_delay_seconds` | `INT32` | Forecast/observed departure delay (seconds) |
| `rt_arrival_time` | `INT64` | Estimated arrival Unix epoch seconds |
| `rt_departure_time` | `INT64` | Estimated departure Unix epoch seconds |
| `record_ingested_at` | `STRING` | UTC ISO-8601 ingestion timestamp |
| *Partitions: `year`, `month`, `day`* | `INT64` / `STRING` | Hive date partition keys |

---

### D. Synoptic Weather Telemetry (Open-Meteo & IMGW-PIB)
* **File Path**: [`data/processed/imgw_weather_hourly.parquet`](data/processed/imgw_weather_hourly.parquet) (`2,523` hourly rows, `2026-09-01` – `2026-12-17`)
* **Provenance**: Combines official IMGW-PIB synoptic station records (*Warszawa-Okęcie* WMO `12375`: `720` `imgw_synop` rows + `3` `imgw_live` rows) and Open-Meteo ERA5/IFS hourly archive (`1,800` `open_meteo` rows, `wind_speed_unit=ms`). During feature-mart fusion (`v_weather`), rows are deduplicated by source priority (`imgw_live`/`imgw_synop` > `open_meteo`) before computing derived `is_raining`, `rain_intensity_category` (`INTEGER 0–3`), `precip_lag_1h`, and `precip_3h_cumulative`.

| Column Name | DuckDB Type | Description |
| :--- | :--- | :--- |
| `station_id` | `VARCHAR` | Station identifier (`'12375'` / `'352200375'`) |
| `station_name` | `VARCHAR` | Station label (e.g., `'Warszawa-Okęcie'`) |
| `timestamp` | `TIMESTAMP` | Local Warsaw hourly timestamp |
| `timestamp_bucket` | `TIMESTAMP` | Hourly-truncated join key |
| `temperature_c` | `DOUBLE` | 2m ambient air temperature (°C) |
| `relative_humidity` | `DOUBLE` | Relative humidity (%) |
| `precipitation_mm` | `DOUBLE` | Hourly precipitation depth (mm/h) |
| `wind_speed_ms` | `DOUBLE` | 10m horizontal wind speed strictly in **m/s** |
| `pressure_hpa` | `DOUBLE` | Sea-level atmospheric pressure (hPa) |
| `freezing_rain_flag` | `BOOLEAN` | Icing / freezing precipitation indicator |
| `visibility_m` | `DOUBLE` | Horizontal visibility (meters) |
| `source` | `VARCHAR` | Provenance tag: `'imgw_live'`, `'imgw_synop'`, or `'open_meteo'` |
| `wind_speed_unit` | `VARCHAR` | Explicit wind unit audit tag (`'ms'`) |

---

### E. Citywide & Corridor Road/Rail Topology (OSM + GTFS Shapes)
* **File Path**: [`data/processed/osm_corridor_segments.parquet`](data/processed/osm_corridor_segments.parquet) (`10,081` stop-to-stop links × 14 columns)
* **Source**: Citywide stop-to-stop topology combining Warsaw GTFS `shapes.txt` metric centerline projection (cosine-scaled Warsaw coordinates, loop-safe contiguous snapping, `tortuosity_ratio <= 3.0`) with **35,295 cached Warsaw OpenStreetMap ways** (`bus:lanes`, `bus:lanes:forward/backward`, `lanes:bus`, `lanes:psv`, `highway=busway`, `lanes` [`87.0%` OSM coverage], `railway=tram` / `embedded_rails` [`99.12%` segregated trams vs. `0.88%` street-running mixed-traffic trams], and `highway=traffic_signals`), covering **12 focal Warsaw study corridors**: `al_jana_pawla_ii`, `al_jerozolimskie`, `gorczewska`, `marszalkowska`, `modlinska`, `prosta_kasprzaka`, `pulawska`, `radzyminska`, `towarowa_okopowa`, `trasa_lazienkowska`, `trasa_wz`, and `wislostrada`.

| Column Name | DuckDB Type | Description |
| :--- | :--- | :--- |
| `edge_id` | `VARCHAR` | Unique segment key |
| `corridor_name` | `VARCHAR` | Focal study corridor slug (12 corridors) or `NULL` outside focal corridors |
| `stop_id_prev` | `VARCHAR` | Upstream static GTFS stop ID |
| `stop_id_curr` | `VARCHAR` | Downstream static GTFS stop ID |
| `stop_name_prev` | `VARCHAR` | Upstream stop name |
| `stop_name_curr` | `VARCHAR` | Downstream stop name |
| `slug_prev` | `VARCHAR` | Track B Zbiorkom upstream stop slug (priority join key) |
| `slug_curr` | `VARCHAR` | Track B Zbiorkom downstream stop slug (priority join key) |
| `segment_length_meters` | `DOUBLE` | Straight-line geodesic inter-stop distance (meters) |
| `actual_path_length_meters` | `DOUBLE` | Metric GTFS shape centerline path distance (meters) |
| `tortuosity_ratio` | `DOUBLE` | Path sinuosity ratio $\in [1.0, 3.0]$ |
| `is_dedicated_right_of_way` | `BOOLEAN` | True OSM-derived segregation (bus lanes / busways / segregated tramways) |
| `signalized_intersection_count` | `BIGINT` | OSM traffic signals along segment (metric buffer projection) |
| `lane_capacity` | `BIGINT` | Vehicular lane count from OSM `lanes` tag |

---

### F. Polish Calendar & Statutory Holidays
* **File Path**: [`data/processed/calendar_lookup.parquet`](data/processed/calendar_lookup.parquet) (`1,461` days, `2024-01-01` – `2027-12-31`)
* **Source**: `src/core/polish_calendar.py` (*Ustawa o dniach wolnych od pracy* — including statutory Christmas Eve / *Wigilia* `Dec 24` effective `year >= 2025` — and Mazovia Voivodeship MEN school calendars).

| Column Name | DuckDB Type | Description |
| :--- | :--- | :--- |
| `calendar_date` | `VARCHAR` | ISO date string (`'YYYY-MM-DD'`) |
| `is_school_day` | `BIGINT` | `1` when Mazovia public schools are in session |
| `is_public_holiday` | `BIGINT` | `1` on statutory Polish public holidays (incl. Dec 24 from 2025+) |
| `is_holiday_eve` | `BIGINT` | `1` on days preceding a statutory holiday |

---

### G. Transit Stop Interchanges & Metro Proximity
* **File Path**: [`data/processed/transit_stop_interchanges.parquet`](data/processed/transit_stop_interchanges.parquet) (`6,894` stops × 6 columns)
* **Source**: `src/exogenous/interchange.py` derived from Static GTFS stops/trips and 39 Warsaw Metro M1/M2 station portals.

| Column Name | DuckDB Type | Description |
| :--- | :--- | :--- |
| `stop_id` | `VARCHAR` | GTFS stop identifier |
| `stop_name` | `VARCHAR` | Official stop name |
| `interchange_line_count` | `BIGINT` | Distinct bus/tram lines serving the stop platform |
| `is_metro_proximity` | `BIGINT` | `1` if haversine distance to nearest Metro M1/M2 portal $\le 300\text{m}$ |
| `min_dist_to_metro_m` | `DOUBLE` | Great-circle distance to closest Metro M1/M2 station (meters) |
| `is_major_transfer_hub` | `BIGINT` | Composite indicator: `1` if stop serves **$\ge 10$ distinct routes** OR `is_metro_proximity == 1` |

---

## 5. SQL Reference: Querying the Datasets with DuckDB

### Querying the Observed Master Feature Mart (Track B)
```sql
SELECT
    transit_cohort,
    is_raining,
    COUNT(*) AS total_observations,
    ROUND(AVG(delta_t_run), 2) AS mean_delta_t_run_s,
    ROUND(AVG(delta_t_run_pure), 2) AS mean_delta_t_run_pure_s,
    ROUND(AVG(arrival_delay_seconds), 1) AS mean_arrival_delay_s,
    ROUND(AVG(CASE WHEN is_dedicated_right_of_way THEN 1.0 ELSE 0.0 END) * 100, 1) AS pct_dedicated_row
FROM read_parquet('data/historian/processed/feature_mart_observed.parquet')
GROUP BY transit_cohort, is_raining
ORDER BY transit_cohort, is_raining;
```

### Querying the Gold Reconstructed Stop Events
```sql
SELECT
    service_date,
    COUNT(*) AS stop_events,
    COUNT(DISTINCT trip_id) AS distinct_trips,
    COUNT(DISTINCT route_id) AS routes_served,
    ROUND(AVG(arrival_delay_seconds), 1) AS mean_arrival_delay_s,
    ROUND(AVG(CASE WHEN event_type = 'STOPPED' THEN 1.0 ELSE 0.0 END) * 100, 2) AS pct_stopped
FROM read_parquet('data/historian/gold/stop_events/date=*/stop_events.parquet')
GROUP BY service_date
ORDER BY service_date;
```
