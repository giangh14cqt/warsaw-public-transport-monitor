"""
Comparative Benchmark Runner: TWFE vs. LightGBM vs. CatBoost.
Executes purged temporal block validation and outputs comparative performance metrics.
"""

import gc
import logging
import os
from typing import Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd

from src.core.config import features, paths
from src.core.constants import classify_cohort_series
from src.models.gbm import GradientBoostingBenchmark
from src.models.metrics import compute_regression_metrics
from src.models.twfe import TWFEBaselineModel
from src.models.validation import PurgedTemporalBlockSplitter

logger = logging.getLogger(__name__)


def classify_cohort(df: pd.DataFrame) -> pd.Series:
    """Classify Warsaw transit line into operational cohort."""
    return classify_cohort_series(df)


def compute_regime_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eval_df: pd.DataFrame,
    sample_weight: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Evaluates hold-out test MAE across orthogonal regimes: dry vs rain and peak vs offpeak.

    Returns NaN when a regime has 0 test observations (never falls back to validation split).
    """
    res: Dict[str, float] = {
        "test_mae_dry": np.nan,
        "test_mae_rain": np.nan,
        "test_mae_peak": np.nan,
        "test_mae_offpeak": np.nan,
    }
    if len(y_true) == 0:
        return res

    abs_err = np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))
    w = np.asarray(sample_weight, dtype=np.float64) if sample_weight is not None else None
    use_w = w is not None and len(w) == len(abs_err) and not np.allclose(w, w[0], rtol=1e-7, atol=1e-9)

    def _masked_mae(mask: np.ndarray) -> float:
        if mask.sum() == 0:
            return np.nan
        if use_w and w is not None:
            w_sub = w[mask]
            w_sum = float(np.sum(w_sub))
            if w_sum > 0:
                return round(float(np.sum(w_sub * abs_err[mask]) / w_sum), 2)
        return round(float(np.mean(abs_err[mask])), 2)

    if "precipitation_mm" in eval_df.columns:
        rain_mask = (eval_df["precipitation_mm"] > 0).to_numpy()
        res["test_mae_rain"] = _masked_mae(rain_mask)
        res["test_mae_dry"] = _masked_mae(~rain_mask)

    if "is_peak_hour" in eval_df.columns:
        peak_mask = (eval_df["is_peak_hour"] == 1).to_numpy()
        res["test_mae_peak"] = _masked_mae(peak_mask)
        res["test_mae_offpeak"] = _masked_mae(~peak_mask)

    return res


def run_benchmark(
    feature_mart_df: pd.DataFrame,
    sample_size: int = 100000,
    cohort: Optional[str] = None,
    exclude_terminals: bool = True,
    objective: str = "huber",
    target: Optional[str] = None,
) -> pd.DataFrame:
    """
    Run end-to-end comparative benchmark across:
    1. Econometric Two-Way Fixed Effects Panel Regression
    2. LightGBM Non-Linear Gradient Boosting Regressor
    3. CatBoost Non-Linear Gradient Boosting Regressor

    Parameters
    ----------
    feature_mart_df : pd.DataFrame
        Input feature mart records.
    sample_size : int
        Maximum observations to evaluate.
    cohort : Optional[str]
        Optional transit cohort to filter on ('urban_tram', 'urban_bus', 'suburban_bus', 'night_bus', 'all').
    exclude_terminals : bool
        Whether to filter out terminal turnaround layover stops (default: True).
    objective : str
        Loss objective for gradient boosting: 'huber' (default), 'quantile', or 'regression'.
    target : Optional[str]
        Target column name: 'arrival_delay_seconds' or 'delta_t_run'.
    """
    df = feature_mart_df

    # 1. Terminal Layover Filtering (Removes statutory driver layovers at pętle)
    if exclude_terminals:
        if "is_terminal_stop" in df.columns:
            n_before = len(df)
            if df["is_terminal_stop"].any():
                df = df[df["is_terminal_stop"] == False].copy()
                logger.info(
                    f"Filtered {n_before - len(df):,} terminal layover stops via is_terminal_stop flag."
                )
        elif "trip_progress" in df.columns:
            n_before = len(df)
            if (df["trip_progress"] >= 0.99).any():
                df = df[df["trip_progress"] < 0.99].copy()
                logger.info(
                    f"Filtered {n_before - len(df):,} terminal layover stops via trip_progress < 0.99."
                )

    # 2. Cohort Filtering
    if cohort and cohort != "all":
        cohort_series = classify_cohort(df)
        mask = cohort_series == cohort
        if not mask.all():
            df = df[mask].copy()
        logger.info(f"Filtered dataset to cohort '{cohort}': {len(df):,} records remaining.")

    if len(df) > sample_size and sample_size > 0 and "inverse_sampling_weight" not in df.columns:
        logger.info(f"Subsampling {sample_size} rows from {len(df)} rows for benchmark efficiency.")
        df = df.sample(n=sample_size, random_state=42).copy()

    # Determine primary target variable (default to inter-stop delay diff delta_t_run)
    if target and target in df.columns:
        target_col = target
    else:
        target_col = "delta_t_run" if "delta_t_run" in df.columns else "arrival_delay_seconds"

    splitter = PurgedTemporalBlockSplitter(embargo_minutes=30.0, purge_trips=True)
    train_df, val_df, test_df = splitter.split(df, train_ratio=0.6, val_ratio=0.2)
    del df
    gc.collect()
    audit = splitter.verify_no_leakage(train_df, val_df, test_df, raise_on_error=True)
    logger.info(
        f"Validation audit verified: Zero leakage across {audit['train_rows']} train, "
        f"{audit['val_rows']} val, {audit['test_rows']} test records."
    )

    valid_features = [c for c in features.benchmark_features if c in train_df.columns]

    # Primary hold-out evaluation partition (unseen test partition)
    eval_df = test_df if (test_df is not None and len(test_df) > 0) else val_df
    logger.info(f"Evaluating benchmark models on hold-out test partition ({len(eval_df):,} records, target={target_col})...")

    eval_weights = None
    if "inverse_sampling_weight" in eval_df.columns:
        w_arr = eval_df["inverse_sampling_weight"].to_numpy(dtype=np.float64)
        if len(w_arr) > 0 and not np.allclose(w_arr, w_arr[0], rtol=1e-7, atol=1e-9):
            eval_weights = w_arr

    eval_y_true = eval_df[target_col].to_numpy()

    # 1. TWFE Panel Regression Baseline
    logger.info("Training TWFE baseline model...")
    twfe = TWFEBaselineModel(target_col=target_col, entity_col="route_id", time_col="hour_of_day")
    twfe.fit(train_df, valid_features)
    twfe_preds = twfe.predict(eval_df)
    twfe_metrics = compute_regression_metrics(
        eval_y_true, twfe_preds, prefix="test_", sample_weight=eval_weights
    )
    twfe_regimes = compute_regime_metrics(
        eval_y_true, twfe_preds, eval_df, sample_weight=eval_weights
    )
    del twfe, twfe_preds
    gc.collect()

    # 2. LightGBM Non-Linear Regressor
    logger.info(f"Training LightGBM regressor (objective={objective})...")
    lgb_gbm = GradientBoostingBenchmark(target_col=target_col, model_type="lightgbm", objective=objective)
    lgb_gbm.train(
        train_df, val_df, valid_features, n_estimators=200, learning_rate=0.05
    )
    lgb_preds = lgb_gbm.predict(eval_df)
    lgb_test_metrics = compute_regression_metrics(
        eval_y_true, lgb_preds, prefix="test_", sample_weight=eval_weights
    )
    lgb_regimes = compute_regime_metrics(
        eval_y_true, lgb_preds, eval_df, sample_weight=eval_weights
    )
    del lgb_gbm, lgb_preds
    gc.collect()

    # 3. CatBoost Non-Linear Regressor
    logger.info(f"Training CatBoost regressor (objective={objective})...")
    cb_gbm = GradientBoostingBenchmark(target_col=target_col, model_type="catboost", objective=objective)
    cb_gbm.train(
        train_df, val_df, valid_features, n_estimators=200, learning_rate=0.05
    )
    cb_preds = cb_gbm.predict(eval_df)
    cb_test_metrics = compute_regression_metrics(
        eval_y_true, cb_preds, prefix="test_", sample_weight=eval_weights
    )
    cb_regimes = compute_regime_metrics(
        eval_y_true, cb_preds, eval_df, sample_weight=eval_weights
    )
    del cb_gbm, cb_preds, train_df, val_df, test_df
    gc.collect()

    benchmark_summary = pd.DataFrame(
        [
            {
                "model": "TWFE Panel Regression",
                "test_mae": twfe_metrics.get("test_mae"),
                "test_rmse": twfe_metrics.get("test_rmse"),
                "test_medae": twfe_metrics.get("test_medae"),
                "test_p95_error": twfe_metrics.get("test_p95_error"),
                "test_wape": twfe_metrics.get("test_wape"),
                "test_r2": twfe_metrics.get("test_r2"),
                "test_mae_dry": twfe_regimes.get("test_mae_dry"),
                "test_mae_rain": twfe_regimes.get("test_mae_rain"),
                "test_mae_peak": twfe_regimes.get("test_mae_peak"),
                "test_mae_offpeak": twfe_regimes.get("test_mae_offpeak"),
            },
            {
                "model": "LightGBM Regressor",
                "test_mae": lgb_test_metrics.get("test_mae"),
                "test_rmse": lgb_test_metrics.get("test_rmse"),
                "test_medae": lgb_test_metrics.get("test_medae"),
                "test_p95_error": lgb_test_metrics.get("test_p95_error"),
                "test_wape": lgb_test_metrics.get("test_wape"),
                "test_r2": lgb_test_metrics.get("test_r2"),
                "test_mae_dry": lgb_regimes.get("test_mae_dry"),
                "test_mae_rain": lgb_regimes.get("test_mae_rain"),
                "test_mae_peak": lgb_regimes.get("test_mae_peak"),
                "test_mae_offpeak": lgb_regimes.get("test_mae_offpeak"),
            },
            {
                "model": "CatBoost Regressor",
                "test_mae": cb_test_metrics.get("test_mae"),
                "test_rmse": cb_test_metrics.get("test_rmse"),
                "test_medae": cb_test_metrics.get("test_medae"),
                "test_p95_error": cb_test_metrics.get("test_p95_error"),
                "test_wape": cb_test_metrics.get("test_wape"),
                "test_r2": cb_test_metrics.get("test_r2"),
                "test_mae_dry": cb_regimes.get("test_mae_dry"),
                "test_mae_rain": cb_regimes.get("test_mae_rain"),
                "test_mae_peak": cb_regimes.get("test_mae_peak"),
                "test_mae_offpeak": cb_regimes.get("test_mae_offpeak"),
            },
        ]
    )
    return benchmark_summary


def run_stratified_benchmark(
    feature_mart_df: pd.DataFrame,
    sample_size: int = 100000,
    cohorts: Optional[List[str]] = None,
    exclude_terminals: bool = True,
    objective: str = "huber",
    target: Optional[str] = None,
) -> pd.DataFrame:
    """
    Run comparative benchmarks across pooled data and stratified transit cohorts:
    - urban_tram (Trams on tracks/ROW)
    - urban_bus (City core routes 100-599)
    - suburban_bus (Regional feeder routes 700-899 & L-lines)
    - night_bus (Overnight routes N01-N95)
    """
    target_cohorts = cohorts or ["pooled", "urban_tram", "urban_bus", "suburban_bus", "night_bus"]
    all_results = []

    for c in target_cohorts:
        cohort_name = c if c != "pooled" else "all"
        logger.info(f"\n{'=' * 70}\nRunning benchmark for cohort: {c.upper()}\n{'=' * 70}")
        try:
            summary = run_benchmark(
                feature_mart_df,
                sample_size=sample_size,
                cohort=cohort_name,
                exclude_terminals=exclude_terminals,
                objective=objective,
                target=target,
            )
            summary.insert(0, "cohort", c)
            all_results.append(summary)
        except Exception as e:
            logger.error(f"Failed benchmark for cohort {c}: {e}")

    if all_results:
        return pd.concat(all_results, ignore_index=True)
    return pd.DataFrame()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    mart_path = paths.get_feature_mart_str()
    if os.path.exists(mart_path):
        con = duckdb.connect()
        logger.info(f"Loading feature mart from {mart_path}...")
        df_sample = con.execute(
            f"SELECT * FROM '{mart_path}' USING SAMPLE 100000 (reservoir, 42)"
        ).df()
        summary = run_benchmark(df_sample)
        print("\n" + "=" * 78)
        print("MODEL BENCHMARK COMPARISON SUMMARY (HOLD-OUT VALIDATION)")
        print("=" * 78)
        print(summary.to_string(index=False))
        print("=" * 78 + "\n")
    else:
        print(f"Error: Feature mart artifact not found at {mart_path}")
