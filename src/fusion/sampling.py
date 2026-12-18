"""
Multi-Dimensional Stratified Feature Sampling & Inverse Probability Weighting (IPS).
Enables statistically rigorous, balanced subsampling across rare meteorological and
infrastructure regimes without target-variable selection bias or temporal leakage.
Designed for streaming DuckDB execution across multi-month datasets.
"""

import logging
from typing import Optional

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)


def _inspect_mart_columns(mart_path: str) -> set:
    """Safely inspect Parquet schema columns via DuckDB, returning empty set if unavailable."""
    con = duckdb.connect(":memory:")
    try:
        rows = con.execute(f"DESCRIBE SELECT * FROM '{mart_path}'").fetchall()
        return {r[0] for r in rows}
    except Exception:
        return set()
    finally:
        con.close()


def build_stratified_sampling_sql(
    mart_path: str,
    sample_size: int = 100000,
    date_where_sql: str = "",
    seed: int = 42,
    strata_quota: Optional[int] = None,
    exclude_terminals: bool = True,
) -> str:
    """
    Constructs an optimized DuckDB SQL query that stratifies along orthogonal feature dimensions
    (3 weather regimes x 3 infrastructure ROW regimes x 2 diurnal peak regimes = 18 strata per day)
    and computes exact global stop-level Horvitz-Thompson Inverse Probability of Sampling (IPS) weights.

    Parameters
    ----------
    mart_path : str
        Path or glob pattern to feature mart Parquet file(s).
    sample_size : int
        Target total sample size (if <= 0, returns full dataset with unit weights).
    date_where_sql : str
        Optional WHERE filter clause (e.g. "WHERE arrival_ts >= ...").
    seed : int
        Random seed for deterministic pseudo-random hash ranking.
    strata_quota : Optional[int]
        Max trip observations per stratum cell across the full window. If omitted,
        dynamically calculated as ceil(target_trips / 18).
    exclude_terminals : bool
        If True and `is_terminal_stop` exists in schema, filters `is_terminal_stop = FALSE`.

    Returns
    -------
    str
        DuckDB SQL query ready for execution or COPY streaming.
    """
    cols = _inspect_mart_columns(mart_path)
    has_service_date = "service_date" in cols
    has_is_terminal = "is_terminal_stop" in cols

    conds = []
    if date_where_sql and date_where_sql.strip():
        stripped = date_where_sql.strip()
        if stripped.upper().startswith("WHERE "):
            stripped = stripped[6:].strip()
        if stripped:
            conds.append(f"({stripped})")
    if exclude_terminals and has_is_terminal:
        conds.append("(is_terminal_stop = FALSE)")

    where_filter = f"WHERE {' AND '.join(conds)}" if conds else ""

    if sample_size <= 0:
        # Full dataset with unit weights
        return f"""
            SELECT *, 1.0::DOUBLE AS inverse_sampling_weight
            FROM '{mart_path}'
            {where_filter}
        """

    if strata_quota and strata_quota > 0:
        quota = strata_quota
        cap_expr = f"GREATEST(1, CAST(CEIL(CAST({quota} AS DOUBLE) / GREATEST(_n_days, 1)) AS BIGINT))"
    else:
        # Average Warsaw trip contains ~25 stops; 3 weather x 3 infra x 2 time = 18 strata
        avg_stops_per_trip = 25
        target_trips = max(1, sample_size // avg_stops_per_trip)
        cap_expr = f"GREATEST(1, CAST(CEIL(CAST({target_trips} AS DOUBLE) / GREATEST(_n_active_cells, 1)) AS BIGINT))"

    if has_service_date:
        trip_key_expr = "trip_id || '_' || COALESCE(CAST(service_date AS VARCHAR), CAST(arrival_ts AS DATE)::VARCHAR)"
        trip_key_expr_b = "b.trip_id || '_' || COALESCE(CAST(b.service_date AS VARCHAR), CAST(b.arrival_ts AS DATE)::VARCHAR)"
        service_day_expr = "MIN(COALESCE(CAST(service_date AS VARCHAR), CAST(arrival_ts AS DATE)::VARCHAR))"
    else:
        trip_key_expr = "trip_id || '_' || CAST(arrival_ts AS DATE)::VARCHAR"
        trip_key_expr_b = "b.trip_id || '_' || CAST(b.arrival_ts AS DATE)::VARCHAR"
        service_day_expr = "CAST(MIN(arrival_ts) AS DATE)::VARCHAR"

    return f"""
        WITH trip_metrics AS (
            SELECT
                {trip_key_expr} AS _trip_instance,
                {service_day_expr} AS _service_day,
                -- 1. Meteorological Regime (Max severity across trip duration)
                CASE
                    WHEN MAX(precipitation_mm) > 1.0 THEN 'mod_heavy_rain'
                    WHEN MAX(precipitation_mm) > 0.0 THEN 'light_rain'
                    ELSE 'dry'
                END AS _regime_weather,

                -- 2. Infrastructure Right-of-Way Regime
                CASE
                    WHEN MAX(CASE WHEN transit_cohort = 'urban_tram' OR is_tram = 1 THEN 1 ELSE 0 END) = 1 THEN 'tram_row'
                    WHEN MAX(CASE WHEN is_dedicated_right_of_way THEN 1 ELSE 0 END) = 1 THEN 'bus_dedicated_row'
                    ELSE 'bus_mixed_traffic'
                END AS _regime_infra,

                -- 3. Temporal Congestion Peak Regime
                CASE
                    WHEN MAX(is_peak_hour) = 1 THEN 'peak'
                    ELSE 'offpeak'
                END AS _regime_time,
                COUNT(*) AS _n_stops_in_trip
            FROM '{mart_path}'
            {where_filter}
            GROUP BY 1
        ),
        strata_trip_ranks AS (
            SELECT
                _trip_instance,
                _service_day,
                _regime_weather,
                _regime_infra,
                _regime_time,
                _n_stops_in_trip,
                -- Global stop-level population counts for exact Horvitz-Thompson IPS weights across all days
                SUM(_n_stops_in_trip) OVER (PARTITION BY _service_day, _regime_weather, _regime_infra, _regime_time) AS _n_stratum_stops_pop,
                SUM(_n_stops_in_trip) OVER () AS _n_total_stops_pop,
                COUNT(DISTINCT _service_day) OVER () AS _n_days,
                COUNT(DISTINCT (_service_day || '|' || _regime_weather || '|' || _regime_infra || '|' || _regime_time)) OVER () AS _n_active_cells,
                ROW_NUMBER() OVER (
                    PARTITION BY _service_day, _regime_weather, _regime_infra, _regime_time
                    ORDER BY hash(_trip_instance || '_{seed}')
                ) AS _rank_in_stratum
            FROM trip_metrics
        ),
        sampled_trips AS (
            SELECT
                _trip_instance,
                _n_stratum_stops_pop,
                _n_total_stops_pop,
                SUM(_n_stops_in_trip) OVER (PARTITION BY _service_day, _regime_weather, _regime_infra, _regime_time) AS _n_stratum_stops_sample,
                SUM(_n_stops_in_trip) OVER () AS _n_total_stops_sample
            FROM strata_trip_ranks
            WHERE _rank_in_stratum <= {cap_expr}
        )
        SELECT
            b.*,
            -- Global Stop-Level Horvitz-Thompson IPS Weight:
            -- (N_pop_stratum_stops / N_pop_total_stops) / (n_sample_stratum_stops / n_sample_total_stops)
            -- Preserves exact population day, weather, weekend, and infrastructure shares with mean(w) = 1.0
            ROUND(
                (CAST(s._n_stratum_stops_pop AS DOUBLE) / NULLIF(s._n_total_stops_pop, 0.0)) /
                NULLIF(CAST(s._n_stratum_stops_sample AS DOUBLE) / NULLIF(s._n_total_stops_sample, 0.0), 0.0),
                6
            ) AS inverse_sampling_weight
        FROM sampled_trips s
        JOIN (
            SELECT *
            FROM '{mart_path}'
            {where_filter}
        ) b
          ON s._trip_instance = ({trip_key_expr_b})
        ORDER BY b.arrival_ts
    """


def downcast_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Downcasts numeric and categorical columns to optimize memory usage by ~30-50%.
    Essential when scaling up sample sizes or evaluating across multi-month datasets.
    """
    import numpy as np

    for col in df.columns:
        dtype_str = str(df[col].dtype)
        if dtype_str == "float64":
            df[col] = df[col].astype(np.float32)
        elif dtype_str == "int64":
            df[col] = pd.to_numeric(df[col], downcast="integer")
        elif dtype_str == "object" and col in (
            "transit_cohort",
            "corridor_name",
            "event_type",
            "confidence",
            "route_id",
        ):
            df[col] = df[col].astype("category")
    return df


def load_feature_mart_sample(
    mart_path: str,
    sample_size: int = 100000,
    strategy: str = "stratified",
    date_where_sql: str = "",
    seed: int = 42,
    downcast_memory: bool = True,
    con: Optional[duckdb.DuckDBPyConnection] = None,
    columns: Optional[list] = None,
    order_by: Optional[str] = None,
    hash_trip_id: bool = False,
    hash_vehicle_id: bool = False,
) -> pd.DataFrame:
    """
    Loads a representative sample from a feature mart Parquet file or multi-month glob.

    Parameters
    ----------
    mart_path : str
        Parquet file path or glob pattern.
    sample_size : int
        Desired number of observations (0 or negative for all).
    strategy : str
        'stratified' (orthogonal feature strata + IPS weights),
        'uniform' (uniform reservoir sampling + unit weights),
        or 'none' (full dataset).
    date_where_sql : str
        Optional SQL WHERE clause.
    seed : int
        Random seed for reproducibility.
    downcast_memory : bool
        Whether to downcast dtypes (float32, int32/int16, category) to conserve RAM (default: True).
    con : Optional[duckdb.DuckDBPyConnection]
        Optional DuckDB connection. If None, creates a temporary connection.

    Returns
    -------
    pd.DataFrame
        Sampled dataframe with an 'inverse_sampling_weight' column.
    """
    close_con = False
    if con is None:
        con = duckdb.connect()
        close_con = True

    try:
        where_clause = date_where_sql
        if where_clause and not where_clause.strip().upper().startswith("WHERE"):
            where_clause = f"WHERE {where_clause}"

        if sample_size <= 0 or strategy == "none":
            logger.info(f"Loading FULL dataset from {mart_path}...")
            if columns:
                # Filter requested columns against actual Parquet schema
                schema_rows = con.execute(f"DESCRIBE SELECT * FROM '{mart_path}'").fetchall()
                schema_map = {r[0]: r[1].upper() for r in schema_rows}
                select_exprs = []
                for col in columns:
                    if col not in schema_map:
                        continue
                    col_type = schema_map[col]
                    if hash_trip_id and col == "trip_id":
                        select_exprs.append("hash(trip_id) AS trip_id")
                    elif hash_vehicle_id and col == "vehicle_id":
                        select_exprs.append("hash(vehicle_id) AS vehicle_id")
                    elif downcast_memory and col_type == "DOUBLE":
                        select_exprs.append(f'CAST("{col}" AS FLOAT) AS "{col}"')
                    elif downcast_memory and col_type == "BIGINT":
                        select_exprs.append(f'CAST("{col}" AS INTEGER) AS "{col}"')
                    else:
                        select_exprs.append(f'"{col}"')
                select_sql = ", ".join(select_exprs) if select_exprs else "*"
            else:
                select_sql = "*"
            order_sql = f"ORDER BY {order_by}" if order_by else ""
            weight_cast = "FLOAT" if downcast_memory else "DOUBLE"
            query = f"SELECT {select_sql}, 1.0::{weight_cast} AS inverse_sampling_weight FROM '{mart_path}' {where_clause} {order_sql}"
            df = con.execute(query).df()
            if downcast_memory and not df.empty:
                df = downcast_dataframe(df)
            return df

        if strategy == "stratified":
            logger.info(
                f"Extracting {sample_size:,} stratified observations with IPS weights from {mart_path}..."
            )
            query = build_stratified_sampling_sql(
                mart_path=mart_path,
                sample_size=sample_size,
                date_where_sql=where_clause,
                seed=seed,
            )
            df = con.execute(query).df()
            if df.empty:
                logger.warning("Stratified query returned 0 rows, falling back to reservoir sampling.")
                query = f"SELECT *, 1.0::DOUBLE AS inverse_sampling_weight FROM '{mart_path}' {where_clause} USING SAMPLE {sample_size} (reservoir, {seed})"
                df = con.execute(query).df()
            else:
                # Normalize weights so that mean(weight) == 1.0
                mean_w = df["inverse_sampling_weight"].mean()
                if mean_w > 0:
                    df["inverse_sampling_weight"] = (df["inverse_sampling_weight"] / mean_w).round(6)
            if downcast_memory and not df.empty:
                df = downcast_dataframe(df)
            return df

        # Default fallback: uniform reservoir sampling
        logger.info(f"Extracting {sample_size:,} uniform reservoir sample rows from {mart_path}...")
        query = f"SELECT *, 1.0::DOUBLE AS inverse_sampling_weight FROM '{mart_path}' {where_clause} USING SAMPLE {sample_size} (reservoir, {seed})"
        df = con.execute(query).df()
        if downcast_memory and not df.empty:
            df = downcast_dataframe(df)
        return df

    finally:
        if close_con:
            con.close()


def stream_feature_mart_batches(
    mart_path: str,
    batch_size: int = 250000,
    date_where_sql: str = "",
    downcast_memory: bool = True,
):
    """
    Generator yielding DataFrame chunks from multi-month Parquet files for out-of-core streaming.
    Enables memory-capped model scoring and residual evaluation across tens of millions of records.

    Parameters
    ----------
    mart_path : str
        Parquet file path or glob pattern.
    batch_size : int
        Chunk size in rows per iteration (default: 250,000).
    date_where_sql : str
        Optional WHERE filter clause.
    downcast_memory : bool
        Whether to downcast numeric dtypes.

    Yields
    ------
    pd.DataFrame
        Batches of feature mart records.
    """
    con = duckdb.connect()
    try:
        where_clause = date_where_sql
        if where_clause and not where_clause.strip().upper().startswith("WHERE"):
            where_clause = f"WHERE {where_clause}"

        query = f"SELECT * FROM '{mart_path}' {where_clause}"
        cursor = con.cursor()
        cursor.execute(query)

        while True:
            chunk_df = cursor.fetch_df_chunk(batch_size)
            if chunk_df is None or len(chunk_df) == 0:
                break
            if downcast_memory:
                chunk_df = downcast_dataframe(chunk_df)
            yield chunk_df
    finally:
        con.close()

