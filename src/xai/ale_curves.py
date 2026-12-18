"""
Non-Linear Threshold Detection via Accumulated Local Effects (ALE).
Identifies tipping points and bifurcation thresholds in transit delay response curves:
- Precipitation non-linear break thresholds (e.g. tipping points beyond 2.0 mm/h).
- Sub-zero ambient temperature transitions (freezing point boundary at 0°C).
- Operational upstream delay propagation tipping points.
- Signalized intersection density capacity thresholds.
"""

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.core.config import paths
from src.visualization.plots import plot_ale_curve

logger = logging.getLogger(__name__)


class ALENonLinearDetector:
    """
    Computes 1D Accumulated Local Effects (ALE) curves and detects non-linear tipping points.
    Based on Apley & Zhu (2020) Visualizing the Effects of Predictor Variables.
    """

    def __init__(self, model_obj: Any, feature_cols: Optional[List[str]] = None):
        """
        Initialize ALENonLinearDetector.

        Parameters
        ----------
        model_obj : Any
            Trained model (LGBMRegressor, CatBoostRegressor, or GradientBoostingBenchmark).
        feature_cols : List[str], optional
            Feature column names.
        """
        if hasattr(model_obj, "model") and model_obj.model is not None:
            self.gbm_wrapper = model_obj if hasattr(model_obj, "_prepare_data") else None
            self.model = model_obj.model
            self.feature_cols = feature_cols or getattr(model_obj, "feature_cols", None)
        else:
            self.gbm_wrapper = None
            self.model = model_obj
            self.feature_cols = feature_cols

    def compute_ale(
        self,
        feature_name: str,
        data: pd.DataFrame,
        n_bins: int = 25,
        grid_type: str = "quantile",
        sample_weight: Optional[Any] = None,
    ) -> pd.DataFrame:
        """
        Compute 1D Accumulated Local Effects curve for feature_name with Apley & Zhu
        weighted bin-count centering and exact 2-level handling for binary features.

        Parameters
        ----------
        feature_name : str
            Feature to analyze.
        data : pd.DataFrame
            Evaluation dataset (strictly held-out test partition).
        n_bins : int
            Number of intervals (default 25).
        grid_type : str
            'quantile' (equal frequency) or 'uniform' (equal width).
        sample_weight : array-like, optional
            Optional IPS observation weights aligned with rows of data.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: [grid_val, ale, ale_centered, local_slope, bin_count]
        """
        if feature_name not in data.columns:
            raise KeyError(f"Feature '{feature_name}' not present in dataframe.")

        # Ensure X_base, vals, and weights share the exact same row index
        valid_rows = data[feature_name].notna()
        eval_cols = self.feature_cols if self.feature_cols else list(data.columns)
        active_cols = [c for c in eval_cols if c in data.columns]
        if feature_name not in active_cols:
            active_cols = active_cols + [feature_name]

        if self.gbm_wrapper is not None:
            X_base, _ = self.gbm_wrapper._prepare_data(
                data.loc[valid_rows, active_cols], active_cols, is_training=False
            )
        else:
            X_base = data.loc[valid_rows, active_cols].copy()

        w_valid = None
        if sample_weight is not None:
            w_arr = np.asarray(sample_weight, dtype=float).ravel()
            if len(w_arr) == len(data):
                w_sub = w_arr[valid_rows.to_numpy()]
                if len(w_sub) > 0 and float(np.sum(w_sub)) > 0.0:
                    w_valid = w_sub

        # Preserve category dtypes and native NaNs for LightGBM/CatBoost; only cast booleans/objects
        for c in X_base.columns:
            if X_base[c].dtype == bool or str(X_base[c].dtype) == "boolean":
                X_base[c] = X_base[c].astype(float)
            elif str(X_base[c].dtype) == "category":
                continue
            elif X_base[c].dtype == object:
                X_base[c] = pd.to_numeric(X_base[c], errors="coerce")

        vals = X_base[feature_name].to_numpy(dtype=float)
        if len(vals) == 0 or np.var(vals) < 1e-9:
            logger.warning(
                f"Feature '{feature_name}' has zero or near-zero variance; returning flat ALE."
            )
            val_mean = float(np.mean(vals)) if len(vals) > 0 else 0.0
            return pd.DataFrame(
                {
                    "grid_val": [val_mean, val_mean + 1.0],
                    "ale": [0.0, 0.0],
                    "ale_centered": [0.0, 0.0],
                    "local_slope": [0.0, 0.0],
                    "bin_count": [len(vals), 0],
                }
            )

        unique_vals = np.sort(np.unique(vals))
        is_binary = len(unique_vals) == 2

        if is_binary:
            # Exact 2-level binary effect: no artificial fractional interior bins
            z_low, z_high = float(unique_vals[0]), float(unique_vals[1])
            grid = np.array([z_low, z_high], dtype=float)
            sub_low = X_base.copy()
            sub_low[feature_name] = z_low
            sub_high = X_base.copy()
            sub_high[feature_name] = z_high
            diffs = np.asarray(self.model.predict(sub_high), dtype=float) - np.asarray(
                self.model.predict(sub_low), dtype=float
            )
            if w_valid is not None:
                delta_effect = float(np.average(diffs, weights=w_valid))
                p_high = float(np.average(vals == z_high, weights=w_valid))
            else:
                delta_effect = float(np.mean(diffs))
                p_high = float(np.mean(vals == z_high))
            ale = np.array([0.0, delta_effect], dtype=float)
            # Exact weighted centering: (1 - p_high) * 0 + p_high * delta_effect
            center_constant = p_high * delta_effect
            ale_centered = ale - center_constant
            slope = delta_effect / max(z_high - z_low, 1e-9)
            n_low = int(np.sum(vals == z_low))
            n_high = int(np.sum(vals == z_high))
            return pd.DataFrame(
                {
                    "grid_val": grid,
                    "ale": ale,
                    "ale_centered": ale_centered,
                    "local_slope": np.array([slope, slope], dtype=float),
                    "bin_count": np.array([n_low, n_high], dtype=int),
                }
            )

        # Generate grid boundaries with special support for zero-inflated continuous features
        zero_frac = float(np.mean(vals == 0.0))
        pos_vals = vals[vals > 0.0]
        if grid_type == "quantile" and zero_frac > 0.5 and len(pos_vals) >= 3:
            n_pos_unique = len(np.unique(pos_vals))
            if n_pos_unique >= 2:
                pos_q = np.quantile(
                    pos_vals, np.linspace(0.0, 0.99, min(n_bins, max(4, n_pos_unique)))
                )
                grid = np.unique(np.concatenate([[0.0], pos_q]))
            else:
                grid = np.unique(np.array([0.0, float(pos_vals.max())], dtype=float))
        elif grid_type == "quantile":
            if len(unique_vals) > 15:
                p01, p99 = float(np.quantile(vals, 0.01)), float(np.quantile(vals, 0.99))
                vals_for_grid = np.clip(vals, p01, p99) if p99 > p01 else vals
            else:
                vals_for_grid = vals
            quantiles = np.linspace(0, 1, n_bins + 1)
            raw_grid = np.quantile(vals_for_grid, quantiles)
            grid = np.unique(raw_grid)
            if len(grid) < 3 and len(unique_vals) > 2:
                grid = np.linspace(vals_for_grid.min(), vals_for_grid.max(), max(n_bins, 5))
        else:
            grid = np.linspace(vals.min(), vals.max(), n_bins + 1)

        K = len(grid) - 1
        ale_diffs = []
        bin_counts = []
        bin_weights = []

        for k in range(K):
            z_low, z_high = grid[k], grid[k + 1]
            if k == K - 1:
                mask = (vals >= z_low) & (vals <= z_high)
            else:
                mask = (vals >= z_low) & (vals < z_high)

            n_k = int(np.sum(mask))
            bin_counts.append(n_k)

            if n_k > 0:
                sub = X_base[mask].copy()

                sub[feature_name] = z_high
                pred_high = np.asarray(self.model.predict(sub), dtype=float)

                sub[feature_name] = z_low
                pred_low = np.asarray(self.model.predict(sub), dtype=float)

                if w_valid is not None:
                    w_k = w_valid[mask]
                    w_k_sum = float(np.sum(w_k))
                    diff = float(np.average(pred_high - pred_low, weights=w_k)) if w_k_sum > 0 else float(np.mean(pred_high - pred_low))
                    bin_weights.append(w_k_sum)
                else:
                    diff = float(np.mean(pred_high - pred_low))
                    bin_weights.append(float(n_k))
                ale_diffs.append(diff)
            else:
                ale_diffs.append(0.0)
                bin_weights.append(0.0)

        # Cumulative sum of local differences
        ale = np.concatenate([[0.0], np.cumsum(ale_diffs)])

        # Apley & Zhu (2020) weighted bin-count centering over bin midpoints
        bw_arr = np.asarray(bin_weights, dtype=float)
        bin_mid_ale = 0.5 * (ale[:-1] + ale[1:])
        if float(np.sum(bw_arr)) > 0.0:
            center_constant = float(np.average(bin_mid_ale, weights=bw_arr))
        else:
            center_constant = float(np.mean(ale))
        ale_centered = ale - center_constant

        # Compute local slopes dALE/dx
        dx = np.diff(grid)
        dx[dx == 0] = 1e-9
        slopes = np.diff(ale_centered) / dx
        slopes = np.append(slopes, slopes[-1])  # align length

        ale_df = pd.DataFrame(
            {
                "grid_val": grid,
                "ale": ale,
                "ale_centered": ale_centered,
                "local_slope": slopes,
                "bin_count": np.append(bin_counts, [0]),
            }
        )
        return ale_df

    def detect_tipping_points(
        self,
        ale_df: pd.DataFrame,
        feature_name: str = "",
        min_change_seconds: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """
        Detect non-linear tipping points, inflection points, and slope changes.

        Parameters
        ----------
        ale_df : pd.DataFrame
            Computed ALE DataFrame.
        feature_name : str
            Feature name being evaluated.
        min_change_seconds : float
            Minimum change in effect size to qualify as a tipping point.

        Returns
        -------
        List[Dict[str, Any]]
            Detected tipping points with threshold, slope_before, slope_after, and description.
        """
        binary_indicators = {
            "is_dedicated_right_of_way",
            "is_tram",
            "is_peak_hour",
            "is_morning_peak",
            "is_evening_peak",
            "is_weekend",
            "is_school_day",
            "is_public_holiday",
            "is_raining",
            "is_study_corridor",
            "is_metro_proximity",
        }
        if len(ale_df) < 4 or feature_name in binary_indicators or ale_df["grid_val"].nunique() <= 2:
            return []

        x = ale_df["grid_val"].to_numpy()
        y = ale_df["ale_centered"].to_numpy()
        if float(y.max() - y.min()) < max(0.15, min_change_seconds * 0.15):
            return []

        dx = np.diff(x)
        dx[dx == 0] = 1e-9
        slopes = np.diff(y) / dx

        # Normalized second derivative (curvature d^2 ALE / dx^2) accounting for uneven quantile widths
        dx_mid = np.maximum(0.5 * (dx[:-1] + dx[1:]), 1e-9)
        d_slopes = np.diff(slopes)
        curvature = d_slopes / dx_mid
        abs_curvature = np.abs(curvature)

        tipping_points = []
        if len(abs_curvature) > 0 and np.max(np.abs(d_slopes)) > 0.05:
            threshold_cutoff = np.quantile(abs_curvature, 0.75)
            candidate_indices = np.where(abs_curvature >= threshold_cutoff)[0]

            for idx in candidate_indices:
                x_val = float(x[idx + 1])
                slope_pre = float(slopes[idx])
                slope_post = float(slopes[idx + 1])
                # Enforce min_change_seconds across adjacent bins so noise is not flagged as a tipping point
                local_effect_span = max(
                    abs(float(y[idx + 1] - y[idx])),
                    abs(float(y[idx + 2] - y[idx + 1])),
                    abs(float(y[idx + 2] - y[idx])),
                )
                if local_effect_span < min_change_seconds:
                    continue

                # Domain-specific annotation
                desc = f"Curvature acceleration at {x_val:.2f}"
                if "precipitation" in feature_name.lower():
                    if 1.0 <= x_val <= 3.5:
                        desc = f"Precipitation bifurcation threshold (~{x_val:.1f} mm/h): rain runoff impedes traction"
                elif "temp" in feature_name.lower():
                    if -2.0 <= x_val <= 2.0:
                        desc = f"Freezing boundary tipping point (~{x_val:.1f}°C): icing risk on rails/roadways"
                elif "signal" in feature_name.lower():
                    desc = f"Signalized intersection capacity bottleneck at {x_val:.1f} signals"

                tipping_points.append(
                    {
                        "feature": feature_name,
                        "threshold_value": round(x_val, 3),
                        "ale_effect_at_threshold": round(float(y[idx + 1]), 2),
                        "slope_before": round(slope_pre, 3),
                        "slope_after": round(slope_post, 3),
                        "slope_change": round(slope_post - slope_pre, 3),
                        "curvature": round(float(curvature[idx]), 4),
                        "description": desc,
                    }
                )

        # Sort by normalized curvature magnitude and enforce minimum horizontal separation (12% of x-span)
        tipping_points.sort(key=lambda t: abs(t["curvature"]), reverse=True)
        x_span = max(float(x.max() - x.min()), 1e-6)
        selected_points: List[Dict[str, Any]] = []
        for tp in tipping_points:
            if all(
                abs(tp["threshold_value"] - s["threshold_value"]) >= 0.12 * x_span
                for s in selected_points
            ):
                selected_points.append(tp)
            if len(selected_points) >= 3:
                break
        return selected_points or tipping_points[:1]

    def plot_ale(
        self,
        feature_name: str,
        ale_df: pd.DataFrame,
        tipping_points: Optional[List[Dict[str, Any]]] = None,
        data_rug: Optional[pd.DataFrame] = None,
        output_path: Optional[str] = None,
    ) -> str:
        """
        Generate and save a publication-quality 1D ALE diagnostic chart.
        """
        return plot_ale_curve(
            feature_name=feature_name,
            ale_df=ale_df,
            tipping_points=tipping_points,
            data_rug=data_rug,
            output_path=output_path,
        )

    def run_suite(
        self,
        data: pd.DataFrame,
        features: Optional[List[str]] = None,
        output_dir: str = "reports/figures/xai",
        sample_weight: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Execute full ALE diagnostic suite on key features and export charts.
        """
        os.makedirs(output_dir, exist_ok=True)
        default_features = [
            "precipitation_mm",
            "temperature_c",
            "prev_stop_delay",
            "signalized_intersection_count",
            "segment_length_meters",
        ]
        target_features = features or default_features
        results = {}

        for feat in target_features:
            if feat not in data.columns:
                continue

            ale_df = self.compute_ale(feat, data, sample_weight=sample_weight)
            tipping = self.detect_tipping_points(ale_df, feature_name=feat)
            chart_path = os.path.join(output_dir, f"ale_{feat}.png")
            self.plot_ale(
                feat, ale_df, tipping_points=tipping, data_rug=data, output_path=chart_path
            )

            results[feat] = {
                "chart_path": chart_path,
                "ale_min": round(float(ale_df["ale_centered"].min()), 2),
                "ale_max": round(float(ale_df["ale_centered"].max()), 2),
                "tipping_points": tipping,
            }

        return results


def run_ale_pipeline(
    feature_mart_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    sample_size: int = 50000,
    sampling_strategy: str = "stratified",
    objective: str = "huber",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute end-to-end ALE non-linear curve diagnostics workflow."""
    from src.core.config import features
    from src.fusion.sampling import load_feature_mart_sample
    from src.models.gbm import GradientBoostingBenchmark
    from src.models.validation import PurgedTemporalBlockSplitter
    from src.pipeline.ranges import build_date_filter_clause

    mart_path_str = feature_mart_path or paths.get_feature_mart_str()
    out_dir_str = output_dir or str(paths.figures_xai)
    os.makedirs(out_dir_str, exist_ok=True)

    date_where = ""
    if start_date or end_date:
        date_where = build_date_filter_clause(
            "arrival_ts", start_date=start_date, end_date=end_date
        )

    logger.info(
        f"Loading {sample_size:,} observations ({sampling_strategy}) from {mart_path_str} for ALE curve diagnostics..."
    )
    df = load_feature_mart_sample(
        mart_path=mart_path_str,
        sample_size=sample_size,
        strategy=sampling_strategy,
        date_where_sql=date_where,
        seed=42,
    )

    if "is_terminal_stop" in df.columns:
        df = df[df["is_terminal_stop"] == False].copy()
    elif "trip_progress" in df.columns:
        df = df[df["trip_progress"] < 0.99].copy()

    valid_features = [c for c in features.benchmark_features if c in df.columns]

    splitter = PurgedTemporalBlockSplitter(embargo_minutes=30.0, purge_trips=True)
    train_df, val_df, test_df = splitter.split(df, train_ratio=0.6, val_ratio=0.2)

    target_col = "delta_t_run" if "delta_t_run" in df.columns else "arrival_delay_seconds"
    logger.info(f"Training gradient boosting model (objective={objective}, target={target_col}) for ALE analysis...")
    gbm = GradientBoostingBenchmark(target_col=target_col, model_type="lightgbm", objective=objective)
    gbm.train(train_df, val_df, valid_features, n_estimators=200)

    ale_target_features = [
        "prev_stop_delay",
        "trip_progress",
        "signalized_intersection_count",
        "segment_length_meters",
        "is_dedicated_right_of_way",
        "temperature_c",
        "precipitation_mm",
        "precip_lag_1h",
        "precip_3h_cumulative",
        "headway_deviation",
    ]
    active_ale_targets = [c for c in ale_target_features if c in test_df.columns]

    # Strictly out-of-sample hold-out test split (never fall back to val/train data)
    ale_eval_df = test_df[valid_features]
    w_test = (
        test_df["inverse_sampling_weight"].to_numpy(dtype=float)
        if "inverse_sampling_weight" in test_df.columns
        else None
    )

    detector = ALENonLinearDetector(gbm)
    report = detector.run_suite(
        ale_eval_df,
        features=active_ale_targets,
        output_dir=out_dir_str,
        sample_weight=w_test,
    )
    return report


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    mart_path = paths.get_feature_mart_str()
    if not os.path.exists(mart_path):
        print(f"Error: {mart_path} not found.")
        sys.exit(1)

    import duckdb

    from src.models.gbm import GradientBoostingBenchmark

    con = duckdb.connect()
    logger.info("Loading feature mart sample for ALE curve diagnostics...")
    df = con.execute(f"SELECT * FROM '{mart_path}' USING SAMPLE 30000").df()

    feature_cols = [
        "prev_stop_delay",
        "signalized_intersection_count",
        "segment_length_meters",
        "is_dedicated_right_of_way",
        "trip_progress",
        "headway_deviation",
        "hour_of_day",
        "day_of_week",
        "is_peak_hour",
        "precipitation_mm",
        "temperature_c",
    ]
    valid_features = [c for c in feature_cols if c in df.columns]

    target_col = "arrival_delay_seconds" if "arrival_delay_seconds" in df.columns else "delta_t_run"
    logger.info(f"Training gradient boosting model (target={target_col}) for ALE analysis...")
    gbm = GradientBoostingBenchmark(target_col=target_col, model_type="lightgbm")
    gbm.train(df.iloc[:20000], df.iloc[20000:], valid_features, n_estimators=80)

    detector = ALENonLinearDetector(gbm)
    report = detector.run_suite(df.iloc[2000:], features=valid_features[:5])

    print("\n" + "=" * 70)
    print("ALE NON-LINEAR THRESHOLD DIAGNOSTICS REPORT")
    print("=" * 70)
    for feat, res in report.items():
        print(f"\nFeature: {feat}")
        print(f"  Chart: {res['chart_path']}")
        print(f"  ALE Range: [{res['ale_min']}s, {res['ale_max']}s]")
        if res["tipping_points"]:
            for tp in res["tipping_points"]:
                print(f"  -> Tipping Point at {tp['threshold_value']}: {tp['description']}")
        else:
            print("  -> Linear or smooth monotonic relationship without sharp tipping points.")
    print("=" * 70 + "\n")
