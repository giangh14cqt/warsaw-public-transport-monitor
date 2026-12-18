"""
Pipeline Stage Executors for Warsaw Transit Telemetry & Attribution System.
Implements the 5 core stages:
1. Pre-Flight Integrity Check
2. Exogenous Data Fusion (IMGW Weather & OSM Corridors)
3. Spatiotemporal Fusion & Feature Mart Assembly
4. Econometric & Machine Learning Benchmarks
5. Explainable AI Diagnostics & Policy Counterfactuals
"""

import argparse
import logging
import os
import time
from typing import Any, Dict

import pandas as pd

from src.core.config import paths

logger = logging.getLogger(__name__)


def banner(text: str, fill: str = "=") -> None:
    """Print visually distinguished stage banner."""
    width = 80
    print("\n" + fill * width)
    print(f"  {text}".center(width))
    print(fill * width + "\n")


def get_parquet_row_count(parquet_path: str) -> int:
    """Safely count rows in a Parquet file via DuckDB, returning 0 if empty or None."""
    if not os.path.exists(parquet_path) or os.path.getsize(parquet_path) == 0:
        return 0
    import duckdb

    con = duckdb.connect()
    try:
        res = con.execute(f"SELECT count(*) FROM '{parquet_path}'").fetchone()
        if res and res[0] is not None:
            return int(res[0])
        return 0
    except Exception as e:
        logger.warning(f"Could not count rows in {parquet_path}: {e}")
        return 0
    finally:
        con.close()


def run_stage_preflight(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute pre-flight system integrity checks."""
    banner("STAGE 1: PRE-FLIGHT INTEGRITY CHECK")
    from src.fetcher import GTFSRTFetcher
    from src.gtfs_manager import GTFSManager
    from src.storage import ParquetPartitionStorage

    t0 = time.time()
    logger.info("Verifying static GTFS schedule manager...")
    gtfs_mgr = GTFSManager(gtfs_base_dir=str(paths.gtfs_dir))
    unpack_dir = gtfs_mgr.sync_weekly_gtfs()
    logger.info(f"Static GTFS unpack directory: {unpack_dir}")

    logger.info("Connecting to live Warsaw GTFS-RT endpoint...")
    fetcher = GTFSRTFetcher()
    feed_bytes = fetcher.fetch_feed()
    records, stats = fetcher.parse_feed(feed_bytes, gtfs_mgr)
    logger.info(f"Parsed {len(records)} vehicle observation records from live feed.")

    logger.info("Verifying Parquet buffer flush...")
    test_storage = ParquetPartitionStorage(
        base_dir="data/raw_test" if getattr(args, "dry_run", False) else str(paths.raw_dir)
    )
    test_storage.filter_and_buffer(records)
    part_path = test_storage.flush()

    duration = time.time() - t0
    logger.info(f"Pre-flight gate passed in {duration:.2f}s.")
    return {
        "status": "success",
        "duration_seconds": duration,
        "feed_bytes": len(feed_bytes),
        "parsed_records": len(records),
        "test_partition": part_path,
    }


def run_stage_ranges(args: argparse.Namespace) -> Dict[str, Any]:
    """Inspect and display available temporal ranges across all data sources."""
    from src.pipeline.ranges import inspect_available_ranges, print_range_report

    banner("DATA SOURCE TEMPORAL RANGE AUDIT")
    report = inspect_available_ranges(data_dir=str(paths.data_dir))
    print_range_report(report)
    return {
        "status": "success",
        "report": report,
    }


def run_stage_exogenous(args: argparse.Namespace) -> Dict[str, Any]:
    """Verify or harvest exogenous IMGW weather and OSM corridor topology."""
    banner("STAGE 2: EXOGENOUS FEATURE MART INTEGRATION")
    t0 = time.time()

    weather_path = str(paths.weather_hourly)
    osm_path = str(paths.osm_corridors)
    force_rebuild = getattr(args, "force_rebuild", False)
    start_date = getattr(args, "start_date", None)
    end_date = getattr(args, "end_date", None)

    # Weather check: rebuild if missing, force_rebuild, or if requested end_date exceeds current data
    need_weather_rebuild = not os.path.exists(weather_path) or force_rebuild
    if not need_weather_rebuild and end_date:
        import duckdb

        con = duckdb.connect(":memory:")
        try:
            curr_max = con.execute(f"SELECT MAX(timestamp) FROM '{weather_path}'").fetchone()[0]
            if curr_max and str(curr_max)[:10] < end_date[:10]:
                logger.info(
                    f"Requested end_date '{end_date}' extends beyond current weather ({str(curr_max)[:10]}); triggering weather rebuild..."
                )
                need_weather_rebuild = True
        except Exception:
            need_weather_rebuild = True
        finally:
            con.close()

    if not need_weather_rebuild:
        logger.info(
            f"Found active IMGW weather telemetry at {weather_path} ({os.path.getsize(weather_path):,} bytes)."
        )
    else:
        logger.info(
            f"Harvesting IMGW-PIB hourly synoptic weather telemetry (window: {start_date or '2026-10-04'} to {end_date or 'latest'})..."
        )
        from src.exogenous.imgw import fetch_imgw_synoptic_archive

        fetch_imgw_synoptic_archive(
            output_path=weather_path,
            start_date=start_date or "2026-10-04",
            end_date=end_date,
        )

    # OSM corridors check (rebuild if missing, forced, or lacking tortuosity_ratio)
    need_osm_rebuild = not os.path.exists(osm_path) or force_rebuild
    if not need_osm_rebuild:
        import duckdb

        con = duckdb.connect(":memory:")
        try:
            cols = [
                c[0]
                for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{osm_path}')").fetchall()
            ]
            if "tortuosity_ratio" not in cols:
                logger.info(
                    "Existing OSM corridor topology lacks tortuosity_ratio; triggering rebuild..."
                )
                need_osm_rebuild = True
        except Exception:
            need_osm_rebuild = True
        finally:
            con.close()

    if not need_osm_rebuild:
        logger.info(
            f"Found active OSMnx road corridor topology at {osm_path} ({os.path.getsize(osm_path):,} bytes)."
        )
    else:
        logger.info("Extracting OSMnx corridor infrastructure & tortuosity attributes...")
        from src.exogenous.osm import extract_default_corridors

        extract_default_corridors(output_path=osm_path)

    # Calendar lookup check
    calendar_path = str(paths.calendar_lookup)
    if not os.path.exists(calendar_path) or force_rebuild:
        logger.info("Generating Polish public holiday and school calendar lookup...")
        from src.core.polish_calendar import generate_calendar_parquet

        generate_calendar_parquet(output_path=calendar_path)
    else:
        logger.info(f"Found active calendar lookup at {calendar_path}.")

    # Stop interchanges and Metro proximity check
    interchange_path = str(paths.stop_interchanges)
    if not os.path.exists(interchange_path) or force_rebuild:
        logger.info("Extracting transit stop interchanges and Metro proximity...")
        from src.exogenous.interchange import extract_default_interchanges

        extract_default_interchanges(output_path=interchange_path)
    else:
        logger.info(f"Found active transit stop interchanges at {interchange_path}.")

    duration = time.time() - t0
    return {
        "status": "success",
        "duration_seconds": duration,
        "weather_path": weather_path,
        "osm_path": osm_path,
        "calendar_path": calendar_path,
        "interchange_path": interchange_path,
    }


def _reconstruct_single_date_worker(task: tuple) -> str:
    """Worker function for parallel multi-date Silver and Gold reconstruction."""
    d_str, force_rebuild, use_raw_bronze = task
    from src.historian.gold import GoldStopEventReconstructor
    from src.historian.silver import SilverTrajectoryProcessor

    silver_proc = SilverTrajectoryProcessor()
    gold_rec = GoldStopEventReconstructor()
    silver_proc.process_date(d_str, force=force_rebuild, use_raw_bronze=use_raw_bronze)
    gold_rec.process_date(d_str, force=force_rebuild, use_raw_bronze=use_raw_bronze)
    return d_str


def run_stage_gold(args: argparse.Namespace) -> Dict[str, Any]:
    """Reconstruct Historian Silver trajectories and Gold stop-event ground truth."""
    banner("STAGE 2.5: HISTORIAN SILVER & GOLD STOP-EVENT RECONSTRUCTION")
    from concurrent.futures import ProcessPoolExecutor

    from src.historian.config import paths as hist_paths
    from src.historian.gold import GoldStopEventReconstructor
    from src.historian.silver import SilverTrajectoryProcessor

    t0 = time.time()
    force_rebuild = getattr(args, "force_rebuild", False)
    use_raw_bronze = getattr(args, "use_raw_bronze", False)
    start_date = getattr(args, "start_date", None)
    end_date = getattr(args, "end_date", None)
    req_workers = getattr(args, "workers", None)

    silver_proc = SilverTrajectoryProcessor()
    gold_rec = GoldStopEventReconstructor()

    # Discover all bronze date partitions (across both fast bronze_parquet/ and cold raw bronze/)
    bronze_dates = set()
    if hist_paths.bronze_parquet_dir.exists():
        for d_dir in hist_paths.bronze_parquet_dir.glob("date=*"):
            if d_dir.is_dir():
                bronze_dates.add(d_dir.name.split("=", 1)[1])
    for src_dir in hist_paths.bronze_dir.glob("source=*"):
        for d_dir in src_dir.glob("date=*"):
            bronze_dates.add(d_dir.name.split("=", 1)[1])
    sorted_dates = sorted(bronze_dates)
    if start_date:
        sorted_dates = [d for d in sorted_dates if d >= start_date[:10]]
    if end_date:
        sorted_dates = [d for d in sorted_dates if d <= end_date[:10]]

    cached_dates = []
    dates_to_build = []
    for d_str in sorted_dates:
        s_file = silver_proc.silver_dir / f"date={d_str}" / "trajectories.parquet"
        g_file = gold_rec.gold_dir / "stop_events" / f"date={d_str}" / "stop_events.parquet"
        if (
            not force_rebuild
            and s_file.exists()
            and s_file.stat().st_size > 0
            and g_file.exists()
            and g_file.stat().st_size > 0
        ):
            cached_dates.append(d_str)
        else:
            dates_to_build.append(d_str)

    for d_str in cached_dates:
        silver_proc.process_date(d_str, force=False, use_raw_bronze=use_raw_bronze)
        gold_rec.process_date(d_str, force=False, use_raw_bronze=use_raw_bronze)

    if dates_to_build:
        # Pre-warm GTFS DuckDB indices in the parent process to prevent concurrent write locks
        for d_str in dates_to_build:
            silver_proc.gtfs_versioner.get_active_duckdb(d_str)

        default_workers = min(4, max(1, (os.cpu_count() or 4) // 2))
        max_workers = req_workers if (req_workers and req_workers > 0) else default_workers
        workers = min(len(dates_to_build), max_workers)

        if workers <= 1:
            for d_str in dates_to_build:
                silver_proc.process_date(d_str, force=force_rebuild, use_raw_bronze=use_raw_bronze)
                gold_rec.process_date(d_str, force=force_rebuild, use_raw_bronze=use_raw_bronze)
        else:
            logger.info(
                f"Reconstructing {len(dates_to_build)} date(s) in parallel across {workers} worker processes: {dates_to_build}"
            )
            tasks = [(d_str, force_rebuild, use_raw_bronze) for d_str in dates_to_build]
            with ProcessPoolExecutor(max_workers=workers) as executor:
                list(executor.map(_reconstruct_single_date_worker, tasks))

    processed_dates = sorted_dates
    duration = time.time() - t0
    return {
        "status": "success",
        "duration_seconds": duration,
        "processed_dates": processed_dates,
    }


def run_stage_fusion(args: argparse.Namespace) -> Dict[str, Any]:
    """Fuse raw telemetry, weather, and road topology into unified feature mart."""
    banner("STAGE 3: SPATIOTEMPORAL FUSION & FEATURE MART ASSEMBLY")
    from src.fusion.feature_mart import FeatureMartAssembler

    t0 = time.time()
    datasource = getattr(args, "datasource", None)
    raw_pat_arg = getattr(args, "raw_pattern", None)
    if datasource is None:
        if raw_pat_arg and ("data/raw" in raw_pat_arg or "delays_part" in raw_pat_arg):
            datasource = "legacy"
        else:
            datasource = "historian"
    assembler = FeatureMartAssembler(data_dir=str(paths.data_dir))
    mart_path = paths.get_feature_mart_str(datasource)

    # Subsample only if explicitly requested for fusion or in dry-run mode
    max_records = getattr(args, "fusion_sample_size", None)
    if max_records is None and getattr(args, "dry_run", False):
        max_records = 5000

    force_rebuild = getattr(args, "force_rebuild", False)
    default_pat = paths.historian_gold_pattern if datasource == "historian" else paths.get_raw_pattern()
    raw_pat = raw_pat_arg or default_pat
    start_date = getattr(args, "start_date", None)
    end_date = getattr(args, "end_date", None)

    # If start_date or end_date are specified, or if new features are missing, rebuild feature mart
    need_rebuild = not os.path.exists(mart_path) or force_rebuild or bool(start_date or end_date)
    if not need_rebuild:
        import duckdb

        con = duckdb.connect(":memory:")
        try:
            cols = [
                c[0]
                for c in con.execute(
                    f"DESCRIBE SELECT * FROM read_parquet('{mart_path}')"
                ).fetchall()
            ]
            if (
                "tortuosity_ratio" not in cols
                or "interchange_line_count" not in cols
                or "is_school_day" not in cols
            ):
                logger.info(
                    "Existing feature mart lacks newly engineered features (tortuosity, interchange, calendar); triggering rebuild..."
                )
                need_rebuild = True
        except Exception:
            need_rebuild = True
        finally:
            con.close()

    if not need_rebuild:
        logger.info(
            f"Existing feature mart [{datasource}] verified at {mart_path} ({os.path.getsize(mart_path):,} bytes)."
        )
        total_rows = get_parquet_row_count(mart_path)
        logger.info(f"Feature mart contains {total_rows:,} rows.")
    else:
        range_desc = f"{start_date or 'earliest'} to {end_date or 'latest'}"
        logger.info(f"Assembling unified feature mart [{datasource}] into {mart_path} (range: {range_desc})...")
        assembler.assemble_mart(
            raw_pattern=raw_pat,
            output_parquet=mart_path,
            max_records=max_records,
            start_date=start_date,
            end_date=end_date,
            datasource=datasource,
        )
        total_rows = get_parquet_row_count(mart_path)
        logger.info(f"Successfully assembled {total_rows:,} feature records.")

    duration = time.time() - t0
    return {
        "status": "success",
        "duration_seconds": duration,
        "mart_path": mart_path,
        "total_rows": total_rows,
        "start_date": start_date,
        "end_date": end_date,
        "datasource": datasource,
    }


def run_stage_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    """Train econometric TWFE baseline and gradient boosting benchmark models."""
    banner("STAGE 4: ECONOMETRIC & MACHINE LEARNING BENCHMARK MODELS")
    import duckdb

    from src.models.benchmark import run_benchmark, run_stratified_benchmark

    t0 = time.time()
    datasource = getattr(args, "datasource", "historian")
    mart_path = paths.get_feature_mart_str(datasource)
    if not os.path.exists(mart_path):
        raise FileNotFoundError(f"Feature mart [{datasource}] not found at {mart_path}. Run --stage fusion --datasource {datasource} first.")

    sample_size = getattr(args, "sample_size", 100000)
    if sample_size is None:
        sample_size = 100000
    exclude_terminals = not getattr(args, "include_terminals", False)
    cohort_arg = getattr(args, "cohort", "stratified")
    start_date = getattr(args, "start_date", None)
    end_date = getattr(args, "end_date", None)

    date_where_sql = ""
    if start_date or end_date:
        from src.pipeline.ranges import build_date_filter_clause

        date_filter = build_date_filter_clause(
            "arrival_ts", start_date=start_date, end_date=end_date
        )
        if date_filter and date_filter != "1=1":
            date_where_sql = f"WHERE {date_filter}"

    sampling_strategy = getattr(args, "sampling_strategy", "stratified")
    objective = getattr(args, "objective", "huber")
    target_var = getattr(args, "target", None)

    output_dir = getattr(args, "output_dir", "reports")
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    summary_csv = os.path.join(tables_dir, "benchmark_comparison.csv")

    from src.core.config import features as feat_cfg
    from src.fusion.sampling import load_feature_mart_sample

    range_lbl = (
        f" ({start_date or 'earliest'} to {end_date or 'latest'})"
        if (start_date or end_date)
        else ""
    )

    # Memory-safe streaming path for full-population stratified benchmark:
    # Push column projection, terminal filtering, cohort filtering, and chronological sort
    # down into DuckDB one cohort at a time so 34M+ rows never exceed 16 GB RAM.
    is_full_population = sample_size <= 0 or sampling_strategy == "none"
    if cohort_arg == "stratified" and is_full_population:
        import gc

        import pandas as pd

        target_cohorts = ["pooled", "urban_tram", "urban_bus", "suburban_bus", "night_bus"]
        needed_cols = list(
            dict.fromkeys(
                [
                    "arrival_ts",
                    "trip_id",
                    "vehicle_id",
                    "route_id",
                    "transit_cohort",
                    "is_terminal_stop",
                    target_var or "delta_t_run",
                    "delta_t_run",
                    "arrival_delay_seconds",
                ]
                + list(feat_cfg.benchmark_features)
            )
        )
        base_conds = []
        if date_where_sql:
            stripped = date_where_sql.strip()
            if stripped.upper().startswith("WHERE "):
                stripped = stripped[6:].strip()
            if stripped:
                base_conds.append(f"({stripped})")
        if exclude_terminals:
            base_conds.append("(is_terminal_stop = FALSE)")

        logger.info(
            f"Executing memory-safe full-population stratified benchmark from {mart_path}{range_lbl} "
            f"(DuckDB column/cohort pushdown, objective={objective}, target={target_var or 'delta_t_run'})..."
        )
        all_results = []
        for c in target_cohorts:
            logger.info(f"\n{'=' * 70}\nRunning benchmark for cohort: {c.upper()}\n{'=' * 70}")
            conds = list(base_conds)
            if c != "pooled":
                conds.append(f"(transit_cohort = '{c}')")
            where_sql = f"WHERE {' AND '.join(conds)}" if conds else ""

            con = duckdb.connect()
            try:
                df_cohort = load_feature_mart_sample(
                    mart_path=mart_path,
                    sample_size=0,
                    strategy="none",
                    date_where_sql=where_sql,
                    downcast_memory=True,
                    con=con,
                    columns=needed_cols,
                    order_by="arrival_ts",
                    hash_trip_id=True,
                    hash_vehicle_id=True,
                )
            finally:
                con.close()

            if df_cohort.empty:
                logger.warning(f"Cohort '{c}' returned 0 rows; skipping.")
                continue

            try:
                summary = run_benchmark(
                    df_cohort,
                    sample_size=0,
                    cohort="all",
                    exclude_terminals=False,
                    objective=objective,
                    target=target_var,
                )
                summary.insert(0, "cohort", c)
                all_results.append(summary)
            except Exception as e:
                logger.error(f"Failed benchmark for cohort {c}: {e}")
            finally:
                del df_cohort
                gc.collect()

        cohort_df = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
        cohort_csv = os.path.join(tables_dir, "benchmark_by_cohort.csv")
        cohort_df.to_csv(cohort_csv, index=False)
        logger.info(f"Stratified cohort benchmark table exported to {cohort_csv}")

        if not cohort_df.empty and "cohort" in cohort_df.columns:
            pooled_df = (
                cohort_df[cohort_df["cohort"] == "pooled"]
                .drop(columns=["cohort"])
                .reset_index(drop=True)
            )
            pooled_df.to_csv(summary_csv, index=False)
            logger.info(f"Pooled benchmark comparison table exported to {summary_csv}")
        summary_df = cohort_df
        duration = time.time() - t0
        print("\n" + summary_df.to_string(index=False) + "\n")
        return {
            "status": "success",
            "duration_seconds": duration,
            "summary_csv": summary_csv,
            "benchmark_results": summary_df.to_dict(orient="records"),
        }

    con = duckdb.connect()
    logger.info(
        f"Loading {sample_size:,} sample rows ({sampling_strategy}) from {mart_path}{range_lbl}..."
    )

    try:
        df_sample = load_feature_mart_sample(
            mart_path=mart_path,
            sample_size=sample_size,
            strategy=sampling_strategy,
            date_where_sql=date_where_sql,
            con=con,
        )
    finally:
        con.close()

    if df_sample.empty:
        logger.warning(f"Feature mart at {mart_path} contains 0 records; skipping benchmark.")
        return {
            "status": "empty",
            "duration_seconds": time.time() - t0,
            "summary_csv": summary_csv,
            "benchmark_results": [],
        }

    if cohort_arg == "stratified":
        logger.info(
            f"Executing stratified benchmark across pooled, urban tram, urban bus, and suburban bus cohorts (objective={objective}, target={target_var or 'delta_t_run'})..."
        )
        cohort_df = run_stratified_benchmark(
            df_sample,
            sample_size=sample_size,
            exclude_terminals=exclude_terminals,
            objective=objective,
            target=target_var,
        )
        cohort_csv = os.path.join(tables_dir, "benchmark_by_cohort.csv")
        cohort_df.to_csv(cohort_csv, index=False)
        logger.info(f"Stratified cohort benchmark table exported to {cohort_csv}")

        # Also extract pooled benchmark as primary comparison table
        if not cohort_df.empty and "cohort" in cohort_df.columns:
            pooled_df = (
                cohort_df[cohort_df["cohort"] == "pooled"]
                .drop(columns=["cohort"])
                .reset_index(drop=True)
            )
        else:
            pooled_df = pd.DataFrame()

        if pooled_df.empty:
            pooled_df = run_benchmark(
                df_sample,
                sample_size=sample_size,
                exclude_terminals=exclude_terminals,
                objective=objective,
                target=target_var,
            )
        pooled_df.to_csv(summary_csv, index=False)
        logger.info(f"Pooled benchmark comparison table exported to {summary_csv}")
        summary_df = cohort_df if not cohort_df.empty else pooled_df
    else:
        target_cohort = None if cohort_arg == "all" else cohort_arg
        logger.info(
            f"Executing benchmark for cohort '{cohort_arg}' (exclude_terminals={exclude_terminals}, objective={objective}, target={target_var or 'delta_t_run'})..."
        )
        summary_df = run_benchmark(
            df_sample,
            sample_size=sample_size,
            cohort=target_cohort,
            exclude_terminals=exclude_terminals,
            objective=objective,
            target=target_var,
        )
        summary_df.to_csv(summary_csv, index=False)
        logger.info(f"Benchmark comparison table exported to {summary_csv}")

    duration = time.time() - t0
    print("\n" + summary_df.to_string(index=False) + "\n")
    return {
        "status": "success",
        "duration_seconds": duration,
        "summary_csv": summary_csv,
        "benchmark_results": summary_df.to_dict(orient="records"),
    }


def run_stage_xai(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute complete explainable AI attribution and diagnostics suite."""
    banner("STAGE 5: EXPLAINABLE AI (xAI) ATTRIBUTION & COUNTERFACTUAL DIAGNOSTICS")
    t0 = time.time()

    from src.xai.ale_curves import run_ale_pipeline
    from src.xai.counterfactuals import run_counterfactual_pipeline
    from src.xai.interactions import run_interaction_pipeline
    from src.xai.shap_explainer import run_shap_pipeline

    output_dir = getattr(args, "output_dir", "reports")
    figures_dir = os.path.join(output_dir, "figures", "xai")
    tables_dir = os.path.join(output_dir, "tables", "xai")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    datasource = getattr(args, "datasource", "historian")
    mart_path = paths.get_feature_mart_str(datasource)
    start_date = getattr(args, "start_date", None)
    end_date = getattr(args, "end_date", None)
    sample_size = getattr(args, "sample_size", 50000)
    sampling_strategy = getattr(args, "sampling_strategy", "stratified")
    objective = getattr(args, "objective", "huber")

    # 1. TreeSHAP Attribution
    logger.info(f"1/4: Computing global TreeSHAP beeswarm and local waterfall attributions ({sampling_strategy}, N={sample_size:,})...")
    shap_res = run_shap_pipeline(
        feature_mart_path=mart_path,
        output_dir=figures_dir,
        sample_size=sample_size,
        sampling_strategy=sampling_strategy,
        objective=objective,
        start_date=start_date,
        end_date=end_date,
    )

    # 2. ALE Non-Linear Thresholds
    logger.info(f"2/4: Computing Accumulated Local Effects (ALE) non-linear curves ({sampling_strategy}, N={sample_size:,})...")
    ale_res = run_ale_pipeline(
        feature_mart_path=mart_path,
        output_dir=figures_dir,
        sample_size=sample_size,
        sampling_strategy=sampling_strategy,
        objective=objective,
        start_date=start_date,
        end_date=end_date,
    )

    # 3. Infrastructure Buffering & Interactions
    logger.info(f"3/4: Quantifying dedicated right-of-way infrastructure buffering ({sampling_strategy}, N={sample_size:,})...")
    inter_res = run_interaction_pipeline(
        feature_mart_path=mart_path,
        output_dir=figures_dir,
        sample_size=sample_size,
        sampling_strategy=sampling_strategy,
        objective=objective,
        start_date=start_date,
        end_date=end_date,
    )

    # 4. DiCE Counterfactual Diagnostics
    logger.info(f"4/4: Generating actionable counterfactual intervention diagnostics ({sampling_strategy}, N={sample_size:,})...")
    cf_res = run_counterfactual_pipeline(
        feature_mart_path=mart_path,
        output_dir=figures_dir,
        tables_dir=tables_dir,
        sample_size=sample_size,
        sampling_strategy=sampling_strategy,
        objective=objective,
        start_date=start_date,
        end_date=end_date,
    )

    duration = time.time() - t0
    logger.info(f"xAI diagnostics completed in {duration:.2f}s.")
    return {
        "status": "success",
        "duration_seconds": duration,
        "shap_summary": shap_res,
        "ale_summary": ale_res,
        "interaction_summary": inter_res,
        "counterfactual_summary": cf_res,
    }
