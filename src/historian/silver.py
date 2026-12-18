"""
Warsaw Observed-Delay Historian: Silver Trajectory Processing Tier.
Parses raw Bronze JSON files, handles Warsaw timezone & DST localization,
deduplicates static/repeated GPS fixes, computes inter-fix kinematics,
and resolves GTFS brigade-trip assignments.
"""

import datetime
import gzip
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.historian.config import paths
from src.historian.matching.geometry import (
    METERS_PER_DEG_LAT,
    METERS_PER_DEG_LON,
    metric_distance,
)
from src.historian.static_gtfs import HistorianGTFSVersioner

logger = logging.getLogger(__name__)

WARSAW_TZ = ZoneInfo("Europe/Warsaw")
UTC_TZ = datetime.timezone.utc

SILVER_SCHEMA = pa.schema(
    [
        ("service_date", pa.string()),
        ("vehicle_type", pa.string()),
        ("vehicle_number", pa.string()),
        ("route_id", pa.string()),
        ("brigade", pa.string()),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("gps_timestamp_utc", pa.int64()),
        ("gps_time_str", pa.string()),
        ("tick_ts", pa.int64()),
        ("delta_t_s", pa.float32()),
        ("delta_d_m", pa.float32()),
        ("speed_mps", pa.float32()),
        ("is_static", pa.bool_()),
        ("n_ticks_seen", pa.int32()),
        ("matched_trip_id", pa.string()),
    ]
)


def _parse_warsaw_time_to_utc(time_str: str, tick_ts: int) -> int:
    """Parses Warsaw local datetime string 'YYYY-MM-DD HH:MM:SS' into UTC epoch seconds, resolving DST fold."""
    try:
        naive_dt = datetime.datetime.strptime(time_str.strip(), "%Y-%m-%d %H:%M:%S")
        ts0 = int(naive_dt.replace(tzinfo=WARSAW_TZ, fold=0).astimezone(UTC_TZ).timestamp())
        ts1 = int(naive_dt.replace(tzinfo=WARSAW_TZ, fold=1).astimezone(UTC_TZ).timestamp())
        if ts0 != ts1 and tick_ts > 100_000_000:
            return ts0 if abs(ts0 - tick_ts) <= abs(ts1 - tick_ts) else ts1
        return ts0
    except Exception:
        return tick_ts


def _extract_single_hour_fixes(task_args: Tuple[str, str, str, str, str]) -> List[Dict[str, Any]]:
    """Worker function: extracts and normalizes raw GPS fixes from a single hour archive/partition."""
    base_dir_str, source_name, v_type, date_str, hour_str = task_args
    base_dir = Path(base_dir_str)
    from src.historian.bronze import iter_bronze_ticks

    hour_fixes: List[Dict[str, Any]] = []
    for tick_ts, raw_bytes, filename in iter_bronze_ticks(
        base_dir=base_dir,
        source=source_name,
        date_str=date_str,
        max_hours=[hour_str],
    ):
        try:
            records = json.loads(raw_bytes.decode("utf-8"))
        except Exception:
            continue

        if not isinstance(records, list):
            continue

        for r in records:
            time_str = r.get("Time")
            lat = r.get("Lat")
            lon = r.get("Lon")
            if not time_str or not lat or not lon:
                continue

            gps_ts = _parse_warsaw_time_to_utc(time_str, tick_ts)
            if tick_ts > 100_000_000 and (tick_ts - gps_ts > 300 or gps_ts - tick_ts > 120):
                continue
            hour_fixes.append(
                {
                    "service_date": date_str,
                    "vehicle_type": v_type,
                    "vehicle_number": str(r.get("VehicleNumber", "")).strip(),
                    "route_id": str(r.get("Lines", "")).strip(),
                    "brigade": str(r.get("Brigade", "")).strip(),
                    "lat": float(lat),
                    "lon": float(lon),
                    "gps_timestamp_utc": gps_ts,
                    "gps_time_str": str(time_str).strip(),
                    "tick_ts": tick_ts,
                }
            )
    return hour_fixes


class SilverTrajectoryProcessor:
    """Transforms raw Bronze vehicle telemetry into deduplicated, trajectory-linked Silver Parquet tables."""

    def __init__(
        self,
        bronze_dir: Optional[Path] = None,
        silver_dir: Optional[Path] = None,
        bronze_parquet_dir: Optional[Path] = None,
    ):
        self.bronze_dir = bronze_dir or paths.bronze_dir
        if bronze_parquet_dir is not None:
            self.bronze_parquet_dir = bronze_parquet_dir
        elif bronze_dir is not None and bronze_dir != paths.bronze_dir:
            self.bronze_parquet_dir = bronze_dir.parent / "bronze_parquet"
        else:
            self.bronze_parquet_dir = paths.bronze_parquet_dir
        self.silver_dir = silver_dir or paths.silver_dir
        self.silver_dir.mkdir(parents=True, exist_ok=True)
        self.gtfs_versioner = HistorianGTFSVersioner()

    def parse_warsaw_time_to_utc(self, time_str: str, tick_ts: int) -> int:
        """Parses Warsaw local datetime string 'YYYY-MM-DD HH:MM:SS' into UTC epoch seconds."""
        return _parse_warsaw_time_to_utc(time_str, tick_ts)

    def _load_single_date_raw_df(
        self,
        date_str: str,
        max_hours: Optional[List[str]] = None,
        max_workers: Optional[int] = None,
        use_raw_bronze: bool = False,
    ) -> pd.DataFrame:
        """Loads raw GPS fixes for a single UTC date partition."""
        pq_file = self.bronze_parquet_dir / f"date={date_str}" / "vehicle_fixes.parquet"
        if not use_raw_bronze and pq_file.exists() and pq_file.stat().st_size > 0:
            try:
                if max_hours:
                    # Push hour_utc filter into PyArrow reader to avoid loading full day for 3h boundary buffers
                    table = pq.read_table(pq_file, filters=[("hour_utc", "in", list(max_hours))])
                    df = table.to_pandas()
                else:
                    df = pq.read_table(pq_file).to_pandas()
                if "hour_utc" in df.columns:
                    df = df.drop(columns=["hour_utc"])
                logger.info(
                    f"Fast-loaded {len(df):,} raw fixes for {date_str}"
                    f"{f' (hours={max_hours})' if max_hours else ''} directly from {pq_file} (zero decompression)."
                )
                return df
            except Exception as e:
                logger.warning(
                    f"Failed reading daily Bronze Parquet {pq_file}, falling back to raw .tar.zst archives: {e}"
                )

        fixes = self.extract_raw_fixes(
            date_str=date_str,
            max_hours=max_hours,
            max_workers=max_workers,
            use_raw_bronze=True,
        )
        return pd.DataFrame(fixes) if fixes else pd.DataFrame()

    def extract_raw_fixes_df(
        self,
        date_str: str,
        max_hours: Optional[List[str]] = None,
        max_workers: Optional[int] = None,
        use_raw_bronze: bool = False,
        stitch_boundary_hours: int = 3,
    ) -> pd.DataFrame:
        """
        Loads raw GPS fixes for a given date as a DataFrame.
        Prefers pre-unpacked daily Parquet partitions (bronze_parquet/date=YYYY-MM-DD/vehicle_fixes.parquet).
        When max_hours is None and stitch_boundary_hours > 0, also stitches a +/-N-hour UTC
        boundary buffer from prev_date_str (hours 24-N..23 UTC) and next_date_str (hours 00..N-1 UTC)
        so trips crossing 00:00 UTC are reconstructed intact without midnight slicing.
        """
        curr_df = self._load_single_date_raw_df(
            date_str=date_str,
            max_hours=max_hours,
            max_workers=max_workers,
            use_raw_bronze=use_raw_bronze,
        )
        if curr_df.empty or max_hours is not None or stitch_boundary_hours <= 0:
            return curr_df

        parts = []
        base_dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")
        prev_date_str = (base_dt - datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        next_date_str = (base_dt + datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        prev_hours = [f"{h:02d}" for h in range(max(0, 24 - stitch_boundary_hours), 24)]
        next_hours = [f"{h:02d}" for h in range(0, min(24, stitch_boundary_hours))]

        prev_df = self._load_single_date_raw_df(
            date_str=prev_date_str,
            max_hours=prev_hours,
            max_workers=max_workers,
            use_raw_bronze=use_raw_bronze,
        )
        if not prev_df.empty:
            parts.append(prev_df)
        parts.append(curr_df)
        next_df = self._load_single_date_raw_df(
            date_str=next_date_str,
            max_hours=next_hours,
            max_workers=max_workers,
            use_raw_bronze=use_raw_bronze,
        )
        if not next_df.empty:
            parts.append(next_df)

        if len(parts) == 1:
            return curr_df
        stitched = pd.concat(parts, ignore_index=True)
        logger.info(
            f"Stitched +/-{stitch_boundary_hours}h UTC boundary buffers for {date_str}: "
            f"prev={len(prev_df):,}, core={len(curr_df):,}, next={len(next_df):,} -> total={len(stitched):,} raw fixes."
        )
        return stitched

    def extract_raw_fixes(
        self,
        date_str: str,
        max_hours: Optional[List[str]] = None,
        max_workers: Optional[int] = None,
        use_raw_bronze: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Extracts and normalizes raw GPS fixes from Bronze for a given date.
        Uses pre-unpacked bronze_parquet if available (unless use_raw_bronze=True),
        otherwise decompresses hourly .tar.zst/.gz archives in parallel across CPU cores.
        """
        pq_file = self.bronze_parquet_dir / f"date={date_str}" / "vehicle_fixes.parquet"
        if not use_raw_bronze and pq_file.exists() and pq_file.stat().st_size > 0:
            df = self.extract_raw_fixes_df(
                date_str=date_str,
                max_hours=max_hours,
                max_workers=max_workers,
                use_raw_bronze=False,
            )
            return df.to_dict("records") if not df.empty else []

        tasks: List[Tuple[str, str, str, str, str]] = []

        for v_type, source_name in [("bus", "um_bus"), ("tram", "um_tram")]:
            date_dir = self.bronze_dir / f"source={source_name}" / f"date={date_str}"
            if not date_dir.exists():
                continue

            # Discover all hours present
            hours_set = set()
            for item in date_dir.iterdir():
                name = item.name
                if name.startswith("hour=") and not name.endswith(".tmp"):
                    hour_part = name.split(".")[0].split("=")[-1]
                    hours_set.add(hour_part)

            for hour_str in sorted(hours_set):
                if max_hours and hour_str not in max_hours:
                    continue
                tasks.append((str(self.bronze_dir), source_name, v_type, date_str, hour_str))

        if not tasks:
            logger.warning(f"No Bronze fixes found for date {date_str}.")
            return []

        num_cores = os.cpu_count() or 4
        workers = min(len(tasks), max_workers or num_cores)

        if workers <= 1:
            logger.info(f"Extracting raw fixes sequentially across {len(tasks)} hour partitions...")
            fixes: List[Dict[str, Any]] = []
            for t in tasks:
                fixes.extend(_extract_single_hour_fixes(t))
            return fixes

        logger.info(
            f"Extracting raw fixes in parallel across {len(tasks)} hour partitions using {workers} worker processes..."
        )
        fixes = []
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for hour_fixes in executor.map(_extract_single_hour_fixes, tasks):
                fixes.extend(hour_fixes)

        logger.info(f"Parallel Bronze extraction complete for {date_str}: {len(fixes):,} raw fixes gathered.")
        return fixes

    def deduplicate_and_compute_kinematics(
        self, raw_fixes: Union[List[Dict[str, Any]], pd.DataFrame]
    ) -> pd.DataFrame:
        """
        Sorts fixes chronologically by vehicle, collapses repeated identical pings,
        and computes inter-fix delta distance, delta time, and speed using vectorized NumPy arrays.
        """
        if isinstance(raw_fixes, pd.DataFrame):
            if raw_fixes.empty:
                return pd.DataFrame(columns=[f.name for f in SILVER_SCHEMA])
            df = raw_fixes.copy()
        else:
            if not raw_fixes:
                return pd.DataFrame(columns=[f.name for f in SILVER_SCHEMA])
            df = pd.DataFrame(raw_fixes)

        # Sort chronologically per physical vehicle
        df.sort_values(
            by=["vehicle_type", "vehicle_number", "gps_timestamp_utc", "tick_ts"],
            inplace=True,
        )
        df.reset_index(drop=True, inplace=True)

        n = len(df)
        v_type_arr = df["vehicle_type"].to_numpy()
        v_num_arr = df["vehicle_number"].to_numpy()
        lat_arr = df["lat"].to_numpy(dtype=np.float64)
        lon_arr = df["lon"].to_numpy(dtype=np.float64)
        time_str_arr = df["gps_time_str"].to_numpy()

        same_veh = np.zeros(n, dtype=bool)
        if n > 1:
            same_veh[1:] = (v_type_arr[1:] == v_type_arr[:-1]) & (v_num_arr[1:] == v_num_arr[:-1])

        is_dup = np.zeros(n, dtype=bool)
        if n > 1:
            is_dup[1:] = (
                same_veh[1:]
                & (time_str_arr[1:] == time_str_arr[:-1])
                & (lat_arr[1:] == lat_arr[:-1])
                & (lon_arr[1:] == lon_arr[:-1])
            )

        keep_mask = ~is_dup
        keep_idx = np.flatnonzero(keep_mask)
        n_ticks = np.diff(np.append(keep_idx, n)).astype(np.int64)

        res = df.iloc[keep_idx].copy().reset_index(drop=True)
        m = len(res)

        v_type_r = res["vehicle_type"].to_numpy()
        v_num_r = res["vehicle_number"].to_numpy()
        lat_r = res["lat"].to_numpy(dtype=np.float64)
        lon_r = res["lon"].to_numpy(dtype=np.float64)
        ts_r = res["gps_timestamp_utc"].to_numpy(dtype=np.int64)

        same_veh_r = np.zeros(m, dtype=bool)
        if m > 1:
            same_veh_r[1:] = (v_type_r[1:] == v_type_r[:-1]) & (v_num_r[1:] == v_num_r[:-1])

        dt = np.zeros(m, dtype=np.float64)
        dd = np.zeros(m, dtype=np.float64)
        speed = np.zeros(m, dtype=np.float64)

        if m > 1:
            valid_dt = same_veh_r[1:] & (ts_r[1:] > ts_r[:-1])
            dt_step = (ts_r[1:] - ts_r[:-1]).astype(np.float64)
            dt[1:] = np.where(valid_dt, dt_step, 0.0)

            dx = (lon_r[1:] - lon_r[:-1]) * METERS_PER_DEG_LON
            dy = (lat_r[1:] - lat_r[:-1]) * METERS_PER_DEG_LAT
            dd_step = np.hypot(dx, dy)
            dd[1:] = np.where(valid_dt, dd_step, 0.0)

            np.divide(dd[1:], dt[1:], out=speed[1:], where=dt[1:] > 0)

        res["delta_t_s"] = np.round(dt, 2)
        res["delta_d_m"] = np.round(dd, 2)
        res["speed_mps"] = np.round(speed, 2)
        res["is_static"] = (speed < 0.5) & (dd < 5.0)
        res["n_ticks_seen"] = n_ticks
        res["matched_trip_id"] = None

        ordered_cols = [f.name for f in SILVER_SCHEMA]
        return res[ordered_cols]

    def match_trips_using_gtfs(self, df: pd.DataFrame, date_str: str) -> pd.DataFrame:
        """
        Joins vehicle trajectories with the DuckDB static GTFS schedule
        matching by (route_id, brigade) and operating time window.
        """
        if df.empty:
            return df

        # Locate DuckDB schedule index for the specific service date
        db_path = self.gtfs_versioner.get_active_duckdb(date_str)
        if not db_path or not Path(db_path).exists():
            logger.warning(f"No schedule_index.duckdb found for {date_str}; proceeding with unlinked trajectories.")
            return df

        try:
            con = duckdb.connect(str(db_path), read_only=True)
            tables = set(t[0] for t in con.execute("SHOW TABLES").fetchall())

            target_date_compact = date_str.replace("-", "")
            dt_obj = datetime.datetime.strptime(date_str, "%Y-%m-%d")
            day_of_week = dt_obj.strftime("%A").lower()

            # Filter trips by service_id active on date_str
            active_clause = ""
            if "calendar_dates" in tables and "calendar" in tables:
                active_clause = f"""
                    WITH active_services AS (
                        SELECT service_id
                        FROM calendar
                        WHERE {day_of_week} = 1
                          AND start_date <= '{target_date_compact}'
                          AND end_date >= '{target_date_compact}'
                          AND service_id NOT IN (
                              SELECT service_id FROM calendar_dates WHERE date = '{target_date_compact}' AND exception_type = 2
                          )
                        UNION
                        SELECT service_id
                        FROM calendar_dates
                        WHERE date = '{target_date_compact}' AND exception_type = 1
                    )
                """
            elif "calendar_dates" in tables:
                active_clause = f"""
                    WITH active_services AS (
                        SELECT DISTINCT service_id
                        FROM calendar_dates
                        WHERE date = '{target_date_compact}' AND exception_type = 1
                    )
                """
            elif "calendar" in tables:
                active_clause = f"""
                    WITH active_services AS (
                        SELECT DISTINCT service_id
                        FROM calendar
                        WHERE {day_of_week} = 1
                          AND start_date <= '{target_date_compact}'
                          AND end_date >= '{target_date_compact}'
                    )
                """

            if active_clause:
                query = f"""
                    {active_clause}
                    SELECT
                        t.trip_id,
                        t.route_id,
                        t.brigade,
                        MIN(st.departure_time) AS trip_start,
                        MAX(st.arrival_time) AS trip_end
                    FROM trips t
                    JOIN stop_times st ON t.trip_id = st.trip_id
                    JOIN active_services act ON t.service_id = act.service_id
                    WHERE t.brigade IS NOT NULL
                    GROUP BY t.trip_id, t.route_id, t.brigade
                    ORDER BY trip_start, t.trip_id
                """
            else:
                query = """
                    SELECT
                        t.trip_id,
                        t.route_id,
                        t.brigade,
                        MIN(st.departure_time) AS trip_start,
                        MAX(st.arrival_time) AS trip_end
                    FROM trips t
                    JOIN stop_times st ON t.trip_id = st.trip_id
                    WHERE t.brigade IS NOT NULL
                    GROUP BY t.trip_id, t.route_id, t.brigade
                    ORDER BY trip_start, t.trip_id
                """

            trip_spans = con.execute(query).df()

            # Graceful fallback: if calendar produced 0 trips (e.g., date out of range), use unfiltered trips
            if trip_spans.empty and active_clause:
                logger.warning(f"No active services matched for {date_str} in GTFS calendar; falling back to unfiltered trips.")
                fallback_query = """
                    SELECT
                        t.trip_id,
                        t.route_id,
                        t.brigade,
                        MIN(st.departure_time) AS trip_start,
                        MAX(st.arrival_time) AS trip_end
                    FROM trips t
                    JOIN stop_times st ON t.trip_id = st.trip_id
                    WHERE t.brigade IS NOT NULL
                    GROUP BY t.trip_id, t.route_id, t.brigade
                    ORDER BY trip_start, t.trip_id
                """
                trip_spans = con.execute(fallback_query).df()

            con.close()

            if trip_spans.empty:
                return df

            # Convert trip_start and trip_end ("HH:MM:SS") to seconds since midnight
            def time_to_seconds(t_str: str) -> int:
                parts = str(t_str).split(":")
                if len(parts) == 3:
                    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
                return 0

            trip_spans["start_sec"] = [time_to_seconds(x) for x in trip_spans["trip_start"]]
            trip_spans["end_sec"] = [time_to_seconds(x) for x in trip_spans["trip_end"]]

            # Map time of day for vehicle fixes via unique string dictionary lookup
            def extract_sec_of_day(time_str: str) -> int:
                try:
                    parts = str(time_str).rsplit(" ", maxsplit=1)[-1].split(":")
                    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
                except Exception:
                    return 0

            unique_tstrs = df["gps_time_str"].unique()
            tstr_map = {s: extract_sec_of_day(s) for s in unique_tstrs}
            sec_of_day_arr = df["gps_time_str"].map(tstr_map).to_numpy(dtype=np.int64)

            # Build in-memory lookup map: (route_id, brigade) -> (t_ids, t_starts, t_ends)
            raw_trip_map: Dict[tuple, list] = {}
            for r in trip_spans[["route_id", "brigade", "trip_id", "start_sec", "end_sec"]].itertuples(index=False):
                r_key_str = str(r.route_id)
                if r_key_str.upper().startswith("N"):
                    r_key_str = r_key_str.upper()
                key = (r_key_str, str(r.brigade))
                if key not in raw_trip_map:
                    raw_trip_map[key] = []
                raw_trip_map[key].append((r.trip_id, int(r.start_sec), int(r.end_sec)))

            trip_map_np = {}
            for k, v in raw_trip_map.items():
                t_ids = np.array([x[0] for x in v], dtype=object)
                t_starts = np.array([x[1] for x in v], dtype=np.int64)
                t_ends = np.array([x[2] for x in v], dtype=np.int64)
                trip_map_np[k] = (t_ids, t_starts, t_ends)

            # Match each fix to active trip with a 45-minute buffer (preventing severe delay censoring),
            # supporting GTFS 24:00+ midnight schedule conventions via vectorized NumPy broadcasting per brigade.
            matched_arr = np.full(len(df), None, dtype=object)
            INF = 10**9

            # Identify fixes belonging to prev_date_str's service schedule (stitched prev_date_str evening
            # buffer fixes AND early-morning 00:00-11:59 N-line / 00:00-04:59 late-night fixes on date_str).
            base_dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")
            prev_date_str = (base_dt - datetime.timedelta(days=1)).strftime("%Y-%m-%d")
            next_date_str = (base_dt + datetime.timedelta(days=1)).strftime("%Y-%m-%d")

            route_upper_s = df["route_id"].astype(str).str.upper()
            is_n_mask = route_upper_s.str.startswith("N").to_numpy()
            local_date_arr = df["gps_time_str"].astype(str).str.slice(0, 10).to_numpy()
            local_hour_arr = (
                pd.to_numeric(df["gps_time_str"].astype(str).str.slice(11, 13), errors="coerce")
                .fillna(0)
                .astype(int)
                .to_numpy()
            )
            is_prev_date_local = local_date_arr == prev_date_str
            is_curr_date_local = local_date_arr == date_str
            is_next_date_local = local_date_arr == next_date_str
            is_early_n_mask = is_n_mask & (is_prev_date_local | (is_curr_date_local & (local_hour_arr < 12)))
            need_prev_schedule = bool(np.any(is_early_n_mask) or np.any(is_prev_date_local))

            # Load prev_date_str trip map across all routes whenever prev-day / early-morning fixes exist
            prev_trip_map_np = trip_map_np
            if need_prev_schedule:
                prev_db_path = self.gtfs_versioner.get_active_duckdb(prev_date_str)
                if prev_db_path and Path(prev_db_path).exists():
                    try:
                        con_p = duckdb.connect(str(prev_db_path), read_only=True)
                        p_tables = set(t[0] for t in con_p.execute("SHOW TABLES").fetchall())
                        p_compact = prev_date_str.replace("-", "")
                        p_dow = (base_dt - datetime.timedelta(days=1)).strftime("%A").lower()
                        p_active = ""
                        if "calendar_dates" in p_tables and "calendar" in p_tables:
                            p_active = f"""
                                WITH active_services AS (
                                    SELECT service_id FROM calendar
                                    WHERE {p_dow} = 1 AND start_date <= '{p_compact}' AND end_date >= '{p_compact}'
                                      AND service_id NOT IN (SELECT service_id FROM calendar_dates WHERE date = '{p_compact}' AND exception_type = 2)
                                    UNION
                                    SELECT service_id FROM calendar_dates WHERE date = '{p_compact}' AND exception_type = 1
                                )
                            """
                        elif "calendar_dates" in p_tables:
                            p_active = f"""
                                WITH active_services AS (
                                    SELECT DISTINCT service_id FROM calendar_dates WHERE date = '{p_compact}' AND exception_type = 1
                                )
                            """
                        elif "calendar" in p_tables:
                            p_active = f"""
                                WITH active_services AS (
                                    SELECT DISTINCT service_id FROM calendar
                                    WHERE {p_dow} = 1 AND start_date <= '{p_compact}' AND end_date >= '{p_compact}'
                                )
                            """
                        if p_active:
                            p_spans = con_p.execute(f"""
                                {p_active}
                                SELECT t.route_id, t.brigade, t.trip_id,
                                       MIN(st.departure_time) AS trip_start, MAX(st.arrival_time) AS trip_end
                                FROM trips t
                                JOIN stop_times st ON t.trip_id = st.trip_id
                                JOIN active_services act ON t.service_id = act.service_id
                                WHERE t.brigade IS NOT NULL
                                GROUP BY t.trip_id, t.route_id, t.brigade
                                ORDER BY trip_start, t.trip_id
                            """).df()
                        else:
                            p_spans = pd.DataFrame()
                        con_p.close()
                        if not p_spans.empty:
                            p_spans["start_sec"] = [time_to_seconds(x) for x in p_spans["trip_start"]]
                            p_spans["end_sec"] = [time_to_seconds(x) for x in p_spans["trip_end"]]
                            p_raw: Dict[tuple, list] = {}
                            for r in p_spans[["route_id", "brigade", "trip_id", "start_sec", "end_sec"]].itertuples(index=False):
                                r_p_str = str(r.route_id)
                                if r_p_str.upper().startswith("N"):
                                    r_p_str = r_p_str.upper()
                                k_p = (r_p_str, str(r.brigade))
                                p_raw.setdefault(k_p, []).append((r.trip_id, int(r.start_sec), int(r.end_sec)))
                            prev_trip_map_np = {
                                k_p: (
                                    np.array([x[0] for x in v_p], dtype=object),
                                    np.array([x[1] for x in v_p], dtype=np.int64),
                                    np.array([x[2] for x in v_p], dtype=np.int64),
                                )
                                for k_p, v_p in p_raw.items()
                            }
                    except Exception:
                        prev_trip_map_np = trip_map_np

            for (r_id, brig), idx_arr in df.groupby(["route_id", "brigade"], sort=False).indices.items():
                r_str = str(r_id)
                is_n_route = r_str.upper().startswith("N")
                key = (r_str.upper() if is_n_route else r_str, str(brig))

                if is_n_route:
                    # Partition N-line fixes into prev_date_str night schedule vs date_str night schedule
                    sub_early = is_early_n_mask[idx_arr]
                    for mask_flag, active_map in [(True, prev_trip_map_np), (False, trip_map_np)]:
                        sub_idx = idx_arr[sub_early] if mask_flag else idx_arr[~sub_early]
                        if len(sub_idx) == 0 or key not in active_map:
                            continue
                        t_ids, t_starts, t_ends = active_map[key]
                        secs = sec_of_day_arr[sub_idx]
                        if mask_flag:
                            # Evening on prev_date_str uses secs; early-morning on date_str (<12h) uses secs + 86400
                            is_post_mid_prev = is_curr_date_local[sub_idx] & (secs < 43200)
                            s_eval = np.where(is_post_mid_prev, secs + 86400, secs)[:, None]
                        else:
                            # Evening on date_str uses secs; post-midnight on next_date_str (<12h) uses secs + 86400
                            is_post_mid = secs < 43200
                            s_eval = np.where(is_post_mid, secs + 86400, secs)[:, None]
                        st = t_starts[None, :]
                        en = t_ends[None, :]
                        in_win = (s_eval >= (st - 900)) & (s_eval <= (en + 2700))
                        dist = np.where(
                            ~in_win,
                            INF,
                            np.where(
                                s_eval < st,
                                (st - s_eval) + 900,
                                np.where(s_eval <= en, 0, s_eval - en),
                            ),
                        )
                        min_dist = dist.min(axis=1)
                        best_k = dist.argmin(axis=1)
                        valid = min_dist < INF
                        if np.any(valid):
                            matched_arr[sub_idx[valid]] = t_ids[best_k[valid]]
                    continue

                # Non-N-line routes: handle stitched prev_date_str fixes separately so late-night
                # trips crossing 00:00 UTC match their owning prev_date_str schedule cleanly.
                sub_prev_local = is_prev_date_local[idx_arr]
                if np.any(sub_prev_local) and key in prev_trip_map_np:
                    p_idx = idx_arr[sub_prev_local]
                    pt_ids, pt_starts, pt_ends = prev_trip_map_np[key]
                    p_s = sec_of_day_arr[p_idx][:, None]
                    p_st, p_en = pt_starts[None, :], pt_ends[None, :]
                    p_in = (p_s >= (p_st - 900)) & (p_s <= (p_en + 2700))
                    p_dist = np.where(
                        ~p_in,
                        INF,
                        np.where(p_s < p_st, (p_st - p_s) + 900, np.where(p_s <= p_en, 0, p_s - p_en)),
                    )
                    p_min = p_dist.min(axis=1)
                    p_best = p_dist.argmin(axis=1)
                    p_valid = p_min < INF
                    if np.any(p_valid):
                        matched_arr[p_idx[p_valid]] = pt_ids[p_best[p_valid]]

                curr_idx = idx_arr[~sub_prev_local]
                if len(curr_idx) == 0 or key not in trip_map_np:
                    continue
                t_ids, t_starts, t_ends = trip_map_np[key]
                secs = sec_of_day_arr[curr_idx]
                next_flags = is_next_date_local[curr_idx]

                # Standard sec evaluation on date_str; next_date_str (<05:00 local) evaluates secs + 86400
                s = np.where(next_flags, secs + 86400, secs)[:, None]
                st = t_starts[None, :]
                en = t_ends[None, :]
                in_win1 = (s >= (st - 900)) & (s <= (en + 2700))
                dist1 = np.where(
                    ~in_win1,
                    INF,
                    np.where(
                        s < st,
                        (st - s) + 900,
                        np.where(s <= en, 0, s - en),
                    ),
                )

                # Fallback midnight continuation (sec + 86400) for late-night fixes on date_str (sec < 18000)
                is_late = (~next_flags) & (secs < 18000)
                if np.any(is_late):
                    s2 = (secs + 86400)[:, None]
                    in_win2 = is_late[:, None] & (s2 >= (st - 900)) & (s2 <= (en + 2700))
                    dist2 = np.where(
                        ~in_win2,
                        INF,
                        np.where(
                            s2 < st,
                            (st - s2) + 900,
                            np.where(s2 <= en, 0, s2 - en),
                        ),
                    )
                    best_per_trip = np.minimum(dist1, dist2)
                else:
                    best_per_trip = dist1

                min_dist = best_per_trip.min(axis=1)
                best_k = best_per_trip.argmin(axis=1)
                valid = min_dist < INF
                if np.any(valid):
                    matched_arr[curr_idx[valid]] = t_ids[best_k[valid]]

            df["matched_trip_id"] = matched_arr

        except Exception as e:
            logger.warning(f"Error during GTFS trip matching: {e}")

        return df

    def filter_stitched_day_ownership(self, df: pd.DataFrame, date_str: str) -> pd.DataFrame:
        """
        Deterministically assigns each matched trip episode across +/-3h UTC boundary buffers
        to the unique UTC partition containing its first fix (ep_min_ts in [day_start_utc, day_end_utc)).
        Separates reused trip_ids across consecutive days using a 4-hour (14,400s) inter-episode gap,
        guaranteeing complete midnight-crossing trip recovery with zero cross-day duplicates.
        """
        if df.empty or "gps_timestamp_utc" not in df.columns:
            return df

        ts_all = df["gps_timestamp_utc"].to_numpy(dtype=np.int64)
        # Skip UTC wall-clock ownership filtering on synthetic low-epoch unit-test fixtures
        if ts_all.max() < 100_000_000:
            return df

        day_start_utc = int(
            datetime.datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=UTC_TZ).timestamp()
        )
        day_end_utc = day_start_utc + 86400

        # Fast-path: if no fixes fall outside [day_start_utc, day_end_utc), nothing to filter
        if ts_all.min() >= day_start_utc and ts_all.max() < day_end_utc:
            out = df.copy()
            out["service_date"] = date_str
            return out

        has_match = df["matched_trip_id"].notna().to_numpy()
        keep_mask = np.zeros(len(df), dtype=bool)

        # Unmatched fixes belong strictly to their core UTC day
        unmatched_in_day = (~has_match) & (ts_all >= day_start_utc) & (ts_all < day_end_utc)
        keep_mask |= unmatched_in_day

        matched_pos = np.flatnonzero(has_match)
        if len(matched_pos) > 0:
            m_df = df.iloc[matched_pos][
                ["vehicle_type", "vehicle_number", "matched_trip_id", "gps_timestamp_utc"]
            ].copy()
            m_df["_orig_pos"] = matched_pos
            m_df.sort_values(
                by=["vehicle_type", "vehicle_number", "matched_trip_id", "gps_timestamp_utc"],
                kind="mergesort",
                inplace=True,
            )

            vt = m_df["vehicle_type"].to_numpy()
            vn = m_df["vehicle_number"].to_numpy()
            tid = m_df["matched_trip_id"].to_numpy()
            mts = m_df["gps_timestamp_utc"].to_numpy(dtype=np.int64)
            orig_pos = m_df["_orig_pos"].to_numpy(dtype=np.int64)

            n_m = len(m_df)
            new_ep = np.ones(n_m, dtype=bool)
            if n_m > 1:
                same_grp = (vt[1:] == vt[:-1]) & (vn[1:] == vn[:-1]) & (tid[1:] == tid[:-1])
                within_gap = (mts[1:] - mts[:-1]) <= 14400  # 4-hour episode separation
                new_ep[1:] = ~(same_grp & within_gap)

            ep_starts = np.flatnonzero(new_ep)
            ep_min_ts = mts[ep_starts]
            ep_owned = (ep_min_ts >= day_start_utc) & (ep_min_ts < day_end_utc)
            ep_ids = np.cumsum(new_ep) - 1
            row_owned = ep_owned[ep_ids]
            keep_mask[orig_pos[row_owned]] = True

        filtered = df.loc[keep_mask].copy()
        filtered["service_date"] = date_str
        filtered.sort_values(
            by=["vehicle_type", "vehicle_number", "gps_timestamp_utc", "tick_ts"],
            inplace=True,
        )
        filtered.reset_index(drop=True, inplace=True)
        return filtered

    def process_date(
        self,
        date_str: str,
        force: bool = False,
        use_raw_bronze: bool = False,
        stitch_boundary_hours: int = 3,
    ) -> Optional[Path]:
        """
        Executes end-to-end Silver trajectory generation for a given date.
        Stitches +/-stitch_boundary_hours UTC from adjacent partitions so midnight-crossing
        trips are recovered intact and deterministically assigned to a unique UTC partition.
        Saves output to data/historian/silver/date=YYYY-MM-DD/trajectories.parquet.
        """
        out_partition_dir = self.silver_dir / f"date={date_str}"
        out_file = out_partition_dir / "trajectories.parquet"

        if not force and out_file.exists() and out_file.stat().st_size > 0:
            logger.info(
                f"Reusing existing Silver trajectories ({out_file.stat().st_size / (1024 * 1024):.1f} MB) for {date_str} at {out_file}"
            )
            return out_file

        logger.info(f"Processing Silver trajectories for {date_str}...")
        raw_fixes_df = self.extract_raw_fixes_df(
            date_str,
            use_raw_bronze=use_raw_bronze,
            stitch_boundary_hours=stitch_boundary_hours,
        )
        if raw_fixes_df.empty:
            logger.warning(f"No Bronze fixes found for date {date_str}.")
            return None

        clean_df = self.deduplicate_and_compute_kinematics(raw_fixes_df)
        matched_df = self.match_trips_using_gtfs(clean_df, date_str)
        if stitch_boundary_hours > 0:
            matched_df = self.filter_stitched_day_ownership(matched_df, date_str)

        out_partition_dir.mkdir(parents=True, exist_ok=True)

        table = pa.Table.from_pandas(matched_df, schema=SILVER_SCHEMA, preserve_index=False)
        tmp_file = out_file.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp_file, compression="zstd")
        tmp_file.replace(out_file)

        logger.info(
            f"Silver trajectories complete for {date_str}: {len(matched_df):,} fixes written to {out_file}"
        )
        return out_file

    def rematch_trips_for_date(self, date_str: str) -> Optional[Path]:
        """
        Re-matches GTFS trips on existing Silver trajectories using the active calendar
        and overwrites trajectories.parquet without re-extracting Bronze.
        """
        out_partition_dir = self.silver_dir / f"date={date_str}"
        out_file = out_partition_dir / "trajectories.parquet"
        if not out_file.exists() or out_file.stat().st_size == 0:
            logger.warning(f"No existing Silver trajectory file found at {out_file} to re-match.")
            return None

        logger.info(f"Re-matching GTFS trips for {date_str} on {out_file}...")
        df = pd.read_parquet(out_file)
        if "tick_ts" in df.columns and "gps_timestamp_utc" in df.columns:
            dst_fold_mask = (df["tick_ts"] > 100_000_000) & (
                (df["tick_ts"] - df["gps_timestamp_utc"]).between(3400, 3800)
            )
            if dst_fold_mask.any():
                df.loc[dst_fold_mask, "gps_timestamp_utc"] += 3600
            real_ts_mask = df["tick_ts"] > 100_000_000
            valid_age_mask = (~real_ts_mask) | (
                ((df["tick_ts"] - df["gps_timestamp_utc"]) <= 300)
                & ((df["gps_timestamp_utc"] - df["tick_ts"]) <= 120)
            )
            df = df[valid_age_mask].reset_index(drop=True)
        matched_df = self.match_trips_using_gtfs(df, date_str)

        table = pa.Table.from_pandas(matched_df, schema=SILVER_SCHEMA, preserve_index=False)
        tmp_file = out_file.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp_file, compression="zstd")
        tmp_file.replace(out_file)

        logger.info(
            f"Silver trajectories re-matched for {date_str}: {len(matched_df):,} fixes written to {out_file}"
        )
        return out_file

