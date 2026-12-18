"""
Unit & Integration Tests for Stratified Feature Sampling & Inverse Probability Weighting.
"""

import numpy as np
import pandas as pd
import pytest

from src.fusion.sampling import build_stratified_sampling_sql, load_feature_mart_sample


@pytest.fixture
def dummy_mart_parquet(tmp_path):
    """Creates a temporary feature mart with known imbalanced strata and multi-stop trips."""
    records = []
    # 50 trips with 20 stops each (1000 records total):
    # 45 dry trips (900 records), 4 light rain (80 records), 1 heavy rain (20 records)
    for trip_idx in range(50):
        if trip_idx < 45:
            p = 0.0
        elif trip_idx < 49:
            p = 0.5
        else:
            p = 2.0

        for seq in range(20):
            records.append(
                {
                    "trip_id": f"trip_{trip_idx}",
                    "stop_sequence": seq + 1,
                    "route_id": "100" if trip_idx % 2 == 0 else "1",
                    "transit_cohort": "urban_bus" if trip_idx % 2 == 0 else "urban_tram",
                    "is_tram": 0 if trip_idx % 2 == 0 else 1,
                    "is_dedicated_right_of_way": False if trip_idx % 2 == 0 else True,
                    "is_peak_hour": 1 if trip_idx % 3 == 0 else 0,
                    "arrival_ts": f"2026-10-20 0{(trip_idx % 8) + 1}:00:00",
                    "arrival_delay_seconds": float((seq * 5) % 120),
                    "delta_t_run": float((seq * 2) % 60),
                    "precipitation_mm": p,
                }
            )
    df = pd.DataFrame(records)
    out_file = tmp_path / "test_mart.parquet"
    df.to_parquet(out_file)
    return str(out_file)


def test_build_stratified_sampling_sql_structure(dummy_mart_parquet):
    sql = build_stratified_sampling_sql(dummy_mart_parquet, sample_size=200)
    assert "WITH trip_metrics AS" in sql
    assert "inverse_sampling_weight" in sql
    assert "mod_heavy_rain" in sql


def test_load_stratified_sample_weights_normalized(dummy_mart_parquet):
    df_sample = load_feature_mart_sample(dummy_mart_parquet, sample_size=200, strategy="stratified")
    assert not df_sample.empty
    assert len(df_sample) <= 250
    assert "inverse_sampling_weight" in df_sample.columns

    # Check that weights are positive and normalized around 1.0
    weights = df_sample["inverse_sampling_weight"].to_numpy()
    assert np.all(weights > 0)
    assert np.isclose(weights.mean(), 1.0, atol=0.05)


def test_load_stratified_sample_balances_rare_regimes(dummy_mart_parquet):
    df_sample = load_feature_mart_sample(dummy_mart_parquet, sample_size=200, strategy="stratified")
    # In population, heavy rain is only 2%. In stratified sample, it should have substantial quota.
    heavy_rain_sampled = (df_sample["precipitation_mm"] > 1.0).sum()
    assert heavy_rain_sampled > 5  # Substantially boosted compared to 2% (which would be 4 in 200)


def test_load_sample_full_dataset(dummy_mart_parquet):
    df_full = load_feature_mart_sample(dummy_mart_parquet, sample_size=0, strategy="none")
    assert len(df_full) == 1000
    assert np.all(df_full["inverse_sampling_weight"] == 1.0)


def test_load_sample_uniform(dummy_mart_parquet):
    df_uni = load_feature_mart_sample(dummy_mart_parquet, sample_size=100, strategy="uniform")
    assert len(df_uni) == 100
    assert "inverse_sampling_weight" in df_uni.columns
    assert np.all(df_uni["inverse_sampling_weight"] == 1.0)


def test_cross_day_global_ips_unbiased_and_where_filter_no_leak(tmp_path):
    """
    Verifies two critical fixes in sampling.py:
    1. Cross-day global stop-level Horvitz-Thompson IPS weights preserve exact population
       day/rain shares even when Day 1 is 100% dry (many trips) and Day 2 is rainy (fewer trips).
    2. date_where_sql is strictly enforced on the final join (zero out-of-window rows leak back).
    """
    records = []
    # Day 1 (dry weekday): 40 dry bus trips x 10 stops = 400 rows
    for t in range(40):
        for s in range(10):
            records.append(
                {
                    "service_date": "2026-10-20",
                    "trip_id": f"D1_T{t}",
                    "stop_sequence": s + 1,
                    "route_id": "190",
                    "transit_cohort": "urban_bus",
                    "is_tram": 0,
                    "is_dedicated_right_of_way": False,
                    "is_peak_hour": 0,
                    "is_terminal_stop": False,
                    "arrival_ts": pd.Timestamp("2026-10-20 10:00:00") + pd.Timedelta(minutes=s * 10),
                    "arrival_delay_seconds": 10.0,
                    "delta_t_run": 5.0,
                    "precipitation_mm": 0.0,
                    "is_raining": 0,
                }
            )
    # Day 2 (rainy weekend): 5 dry trips + 5 light rain + 5 heavy rain x 10 stops = 150 rows
    for t in range(15):
        p = 0.0 if t < 5 else (0.5 if t < 10 else 2.5)
        for s in range(10):
            records.append(
                {
                    "service_date": "2026-10-24",
                    "trip_id": f"D2_T{t}",
                    "stop_sequence": s + 1,
                    "route_id": "190",
                    "transit_cohort": "urban_bus",
                    "is_tram": 0,
                    "is_dedicated_right_of_way": False,
                    "is_peak_hour": 0,
                    "is_terminal_stop": False,
                    "arrival_ts": pd.Timestamp("2026-10-24 10:00:00") + pd.Timedelta(minutes=s * 10),
                    "arrival_delay_seconds": 30.0,
                    "delta_t_run": 15.0,
                    "precipitation_mm": p,
                    "is_raining": 1 if p > 0 else 0,
                }
            )
    df_pop = pd.DataFrame(records)
    pq_file = str(tmp_path / "cross_day_mart.parquet")
    df_pop.to_parquet(pq_file, index=False)

    df_s = load_feature_mart_sample(pq_file, sample_size=100, strategy="stratified", seed=42, downcast_memory=False)
    w = df_s["inverse_sampling_weight"].to_numpy()
    pop_rain = df_pop["is_raining"].mean()  # 100 / 550 = 0.181818
    ips_rain = np.average(df_s["is_raining"], weights=w)
    assert np.isclose(ips_rain, pop_rain, atol=1e-4)

    pop_day2 = (df_pop["service_date"] == "2026-10-24").mean()  # 150 / 550 = 0.272727
    ips_day2 = np.average((df_s["service_date"] == "2026-10-24").astype(float), weights=w)
    assert np.isclose(ips_day2, pop_day2, atol=1e-4)

    # Verify strict WHERE enforcement (no out-of-window rows leak from sampled trips)
    df_win = load_feature_mart_sample(
        pq_file,
        sample_size=200,
        strategy="stratified",
        date_where_sql="WHERE arrival_ts >= '2026-10-20 10:20:00' AND arrival_ts <= '2026-10-20 10:50:00'",
        downcast_memory=False,
    )
    assert not df_win.empty
    assert (df_win["arrival_ts"] >= pd.Timestamp("2026-10-20 10:20:00")).all()
    assert (df_win["arrival_ts"] <= pd.Timestamp("2026-10-20 10:50:00")).all()
