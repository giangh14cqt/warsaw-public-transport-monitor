"""
Unit tests for Historian Silver trajectory processor.
"""



from src.historian.silver import SilverTrajectoryProcessor


def test_parse_warsaw_time_to_utc():
    processor = SilverTrajectoryProcessor()
    # Warsaw in October is UTC+2 (CEST)
    time_str = "2026-10-18 14:00:00"
    epoch = processor.parse_warsaw_time_to_utc(time_str, tick_ts=1792330000)

    # 14:00 Warsaw CEST = 12:00 UTC
    assert epoch == 1792324800


def test_deduplicate_and_compute_kinematics():
    processor = SilverTrajectoryProcessor()

    # Synthetic vehicle moving 100 meters in 10 seconds (10 m/s)
    raw_fixes = [
        {
            "service_date": "2026-10-18",
            "vehicle_type": "bus",
            "vehicle_number": "9999",
            "route_id": "100",
            "brigade": "1",
            "lat": 52.2300,
            "lon": 21.0000,
            "gps_timestamp_utc": 100,
            "gps_time_str": "2026-10-18 14:00:00",
            "tick_ts": 100,
        },
        # Repeated identical fix in next tick (stuttering GPS)
        {
            "service_date": "2026-10-18",
            "vehicle_type": "bus",
            "vehicle_number": "9999",
            "route_id": "100",
            "brigade": "1",
            "lat": 52.2300,
            "lon": 21.0000,
            "gps_timestamp_utc": 100,
            "gps_time_str": "2026-10-18 14:00:00",
            "tick_ts": 110,
        },
        # Moving fix at t=120s: ~136 meters East (0.002 deg lon at 52.23N is ~136.6m)
        {
            "service_date": "2026-10-18",
            "vehicle_type": "bus",
            "vehicle_number": "9999",
            "route_id": "100",
            "brigade": "1",
            "lat": 52.2300,
            "lon": 21.0020,
            "gps_timestamp_utc": 120,
            "gps_time_str": "2026-10-18 14:00:20",
            "tick_ts": 120,
        },
    ]

    df = processor.deduplicate_and_compute_kinematics(raw_fixes)

    # Check deduplication: 3 raw pings should collapse into 2 distinct trajectory points
    assert len(df) == 2
    assert df.iloc[0]["n_ticks_seen"] == 2
    assert df.iloc[0]["speed_mps"] == 0.0

    # Check second point kinematics
    assert df.iloc[1]["delta_t_s"] == 20.0
    assert df.iloc[1]["delta_d_m"] > 100.0
    assert 5.0 < df.iloc[1]["speed_mps"] < 10.0
    assert not df.iloc[1]["is_static"]


def test_match_trips_using_gtfs_calendar_awareness(tmp_path):
    from pathlib import Path
    import pandas as pd
    from src.historian.static_gtfs import HistorianGTFSVersioner

    gtfs_dir = tmp_path / "gtfs"
    snapshot_dir = gtfs_dir / "snap1"
    snapshot_dir.mkdir(parents=True)

    # Weekday trip at 12:24 vs Weekend trip at 12:27 for same route 503 brigade 7
    (snapshot_dir / "trips.txt").write_text(
        "trip_id,route_id,brigade,service_id,shape_id,direction_id\n"
        "TRIP_WEEKDAY,503,7,SERV_WEEKDAY,SH1,0\n"
        "TRIP_WEEKEND,503,7,SERV_WEEKEND,SH1,0\n"
    )
    (snapshot_dir / "stop_times.txt").write_text(
        "trip_id,stop_id,stop_sequence,arrival_time,departure_time\n"
        "TRIP_WEEKDAY,STOP_1,1,12:24:00,12:24:00\n"
        "TRIP_WEEKDAY,STOP_2,2,13:10:00,13:10:00\n"
        "TRIP_WEEKEND,STOP_1,1,12:27:00,12:27:00\n"
        "TRIP_WEEKEND,STOP_2,2,13:12:00,13:12:00\n"
    )
    (snapshot_dir / "calendar_dates.txt").write_text(
        "service_id,date,exception_type\n"
        "SERV_WEEKDAY,20261019,1\n"
        "SERV_WEEKEND,20261018,1\n"
    )
    (snapshot_dir / "feed_info.txt").write_text(
        "feed_publisher_name,feed_publisher_url,feed_contact_email,feed_lang,feed_start_date,feed_end_date,feed_version\n"
        "Test,http://test.pl,test@test.pl,pl,20261018,20261025,1\n"
    )

    versioner = HistorianGTFSVersioner(gtfs_dir=gtfs_dir)
    versioner._build_duckdb_index(snapshot_dir)

    processor = SilverTrajectoryProcessor(silver_dir=tmp_path / "silver")
    processor.gtfs_versioner = versioner

    # Fix on Monday 2026-10-19 at 12:24:24
    monday_df = pd.DataFrame([{
        "route_id": "503",
        "brigade": "7",
        "gps_time_str": "2026-10-19 12:24:24",
    }])
    monday_matched = processor.match_trips_using_gtfs(monday_df, "2026-10-19")
    assert monday_matched.iloc[0]["matched_trip_id"] == "TRIP_WEEKDAY"

    # Fix on Sunday 2026-10-18 at 12:27:10
    sunday_df = pd.DataFrame([{
        "route_id": "503",
        "brigade": "7",
        "gps_time_str": "2026-10-18 12:27:10",
    }])
    sunday_matched = processor.match_trips_using_gtfs(sunday_df, "2026-10-18")
    assert sunday_matched.iloc[0]["matched_trip_id"] == "TRIP_WEEKEND"


def test_utc_midnight_stitching_recovers_trip_with_zero_duplicates(tmp_path):
    """
    Proves +/-3h UTC boundary stitching in SilverTrajectoryProcessor:
    1. A night-bus trip crossing 00:00 UTC (2026-10-26 23:45 UTC -> 2026-10-27 00:25 UTC,
       i.e. 00:45 -> 01:25 CET on 2026-10-27) is stitched into ONE complete trajectory in
       date=2026-10-26 and excluded from date=2026-10-27 (zero cross-day duplicates).
    2. Reusing the exact same trip_id 24 hours later (2026-10-27 23:45 UTC -> 2026-10-28 00:25 UTC)
       is kept cleanly in date=2026-10-27 via 4-hour episode separation.
    """
    import datetime
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.historian.compact import VEHICLE_FIXES_PARQUET_SCHEMA
    from src.historian.static_gtfs import HistorianGTFSVersioner

    gtfs_dir = tmp_path / "gtfs"
    snap = gtfs_dir / "snap1"
    snap.mkdir(parents=True)

    (snap / "trips.txt").write_text(
        "trip_id,route_id,brigade,service_id,shape_id,direction_id\n"
        "TRIP_NIGHT_CROSS,N01,1,SVC_ALL,SH1,0\n"
    )
    # Scheduled 24:45:00 -> 25:25:00 local CET (= 23:45 UTC -> 00:25 UTC next day)
    (snap / "stop_times.txt").write_text(
        "trip_id,stop_id,stop_sequence,arrival_time,departure_time\n"
        "TRIP_NIGHT_CROSS,S0,0,24:45:00,24:45:00\n"
        "TRIP_NIGHT_CROSS,S1,1,25:05:00,25:05:00\n"
        "TRIP_NIGHT_CROSS,S2,2,25:25:00,25:25:00\n"
    )
    (snap / "calendar_dates.txt").write_text(
        "service_id,date,exception_type\n"
        "SVC_ALL,20261026,1\n"
        "SVC_ALL,20261027,1\n"
    )
    (snap / "feed_info.txt").write_text(
        "feed_publisher_name,feed_publisher_url,feed_contact_email,feed_lang,feed_start_date,feed_end_date,feed_version\n"
        "Test,http://test.pl,test@test.pl,pl,20261026,20261028,1\n"
    )

    versioner = HistorianGTFSVersioner(gtfs_dir=gtfs_dir)
    versioner._build_duckdb_index(snap)

    bpq_dir = tmp_path / "bronze_parquet"

    def write_bpq(date_str: str, rows: list):
        p = bpq_dir / f"date={date_str}"
        p.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        table = pa.Table.from_pandas(df, schema=VEHICLE_FIXES_PARQUET_SCHEMA, preserve_index=False)
        pq.write_table(table, p / "vehicle_fixes.parquet")

    def make_fix(utc_iso: str, local_str: str, lat: float, lon: float, svc_date: str):
        ts = int(datetime.datetime.fromisoformat(utc_iso).timestamp())
        return {
            "service_date": svc_date,
            "vehicle_type": "bus",
            "vehicle_number": "5501",
            "route_id": "N01",
            "brigade": "1",
            "lat": lat,
            "lon": lon,
            "gps_timestamp_utc": ts,
            "gps_time_str": local_str,
            "tick_ts": ts,
            "hour_utc": f"{datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).hour:02d}",
        }

    # Day 1 (2026-10-26 UTC): trip starts at 23:45 UTC (2026-10-27 00:45 CET)
    write_bpq("2026-10-26", [
        make_fix("2026-10-26T23:45:00+00:00", "2026-10-27 00:45:00", 52.200, 21.000, "2026-10-26"),
        make_fix("2026-10-26T23:55:00+00:00", "2026-10-27 00:55:00", 52.205, 21.005, "2026-10-26"),
    ])
    # Day 2 (2026-10-27 UTC): tail of Day 1 trip at 00:05-00:25 UTC + Day 2's own trip at 23:45 UTC
    write_bpq("2026-10-27", [
        make_fix("2026-10-27T00:05:00+00:00", "2026-10-27 01:05:00", 52.210, 21.010, "2026-10-27"),
        make_fix("2026-10-27T00:25:00+00:00", "2026-10-27 01:25:00", 52.220, 21.020, "2026-10-27"),
        make_fix("2026-10-27T23:45:00+00:00", "2026-10-28 00:45:00", 52.200, 21.000, "2026-10-27"),
    ])
    # Day 3 (2026-10-28 UTC): tail of Day 2 trip at 00:25 UTC
    write_bpq("2026-10-28", [
        make_fix("2026-10-28T00:25:00+00:00", "2026-10-28 01:25:00", 52.220, 21.020, "2026-10-28"),
    ])

    proc = SilverTrajectoryProcessor(
        bronze_dir=tmp_path / "bronze",
        silver_dir=tmp_path / "silver",
        bronze_parquet_dir=bpq_dir,
    )
    proc.gtfs_versioner = versioner

    p1 = proc.process_date("2026-10-26", force=True)
    p2 = proc.process_date("2026-10-27", force=True)

    df1 = pd.read_parquet(p1)
    df2 = pd.read_parquet(p2)

    # Day 1 owns ALL 4 fixes of the 2026-10-26 23:45 -> 2026-10-27 00:25 UTC trip
    assert len(df1) == 4
    assert (df1["matched_trip_id"] == "TRIP_NIGHT_CROSS").all()
    assert df1["gps_time_str"].tolist() == [
        "2026-10-27 00:45:00",
        "2026-10-27 00:55:00",
        "2026-10-27 01:05:00",
        "2026-10-27 01:25:00",
    ]

    # Day 2 excludes Day 1's 00:05/00:25 tail (0 duplicates!) and owns ALL 2 fixes of Day 2's 23:45 -> 00:25 trip
    assert len(df2) == 2
    assert (df2["matched_trip_id"] == "TRIP_NIGHT_CROSS").all()
    assert df2["gps_time_str"].tolist() == [
        "2026-10-28 00:45:00",
        "2026-10-28 01:25:00",
    ]
    # Zero overlapping timestamps between Day 1 and Day 2
    assert set(df1["gps_timestamp_utc"]).isdisjoint(set(df2["gps_timestamp_utc"]))


