"""
Infrastructure Buffering & Pairwise Feature Interaction Quantification.
Quantifies mitigation benefits of dedicated transit rights-of-way (trams / bus lanes)
against adverse operating shocks (severe weather, upstream delay propagation, signal congestion).

Capabilities:
1. Exact SHAP Interaction Value Matrices:
   Phi_{i,j}(x) separating main feature effects from non-linear cross-product interaction terms.
2. Infrastructure Buffering Metric:
   Quantifies marginal delay reduction (seconds saved) provided by dedicated infrastructure
   under environmental and operational shocks relative to mixed-traffic operations.
3. 2D Interaction Dependence Visualizations:
   Exports publication-grade interaction curves comparing delay growth slopes across
   dedicated vs mixed-traffic corridors.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap

from src.core.config import paths
from src.visualization.plots import plot_interaction_buffering

logger = logging.getLogger(__name__)


class InteractionQuantifier:
    """Computes SHAP interaction matrices and quantifies infrastructure buffering effects."""

    def __init__(self, model_obj: Any, feature_cols: Optional[List[str]] = None):
        """
        Initialize InteractionQuantifier.

        Parameters
        ----------
        model_obj : Any
            Trained model (LGBMRegressor, CatBoostRegressor, or GradientBoostingBenchmark).
        feature_cols : List[str], optional
            Ordered list of feature column names.
        """
        if hasattr(model_obj, "model") and model_obj.model is not None:
            self.gbm_wrapper = model_obj if hasattr(model_obj, "_prepare_data") else None
            self.model = model_obj.model
            self.feature_cols = feature_cols or getattr(model_obj, "feature_cols", None)
        else:
            self.gbm_wrapper = None
            self.model = model_obj
            self.feature_cols = feature_cols

        self.explainer: Optional[shap.TreeExplainer] = None

    def _ensure_explainer(self) -> shap.TreeExplainer:
        """Ensure TreeExplainer is initialized."""
        if self.explainer is None:
            self.explainer = shap.TreeExplainer(self.model)
        return self.explainer

    def _clean_data(self, data: pd.DataFrame, features: List[str]) -> pd.DataFrame:
        """Prepare clean copy of features while preserving category dtypes and native NaNs."""
        if self.gbm_wrapper is not None:
            X, _ = self.gbm_wrapper._prepare_data(data[features], features, is_training=False)
        else:
            X = data[features].copy()
        for c in X.columns:
            if X[c].dtype == bool or str(X[c].dtype) == "boolean":
                X[c] = X[c].astype(float)
            elif str(X[c].dtype) == "category":
                continue
            elif X[c].dtype == object:
                X[c] = pd.to_numeric(X[c], errors="coerce")
        return X

    def compute_interaction_matrix(
        self,
        data: pd.DataFrame,
        features: Optional[List[str]] = None,
        max_samples: int = 500,
        random_state: int = 42,
        coalesce_precipitation: bool = True,
        sample_weight: Optional[Any] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Compute (IPS-weighted when available) mean absolute pairwise SHAP interaction matrix.
        """
        self._ensure_explainer()
        active_features = features or self.feature_cols or list(data.columns)
        active_features = [c for c in active_features if c in data.columns]

        w_series = None
        if sample_weight is not None:
            w_arr = np.asarray(sample_weight, dtype=float).ravel()
            if len(w_arr) == len(data):
                w_series = pd.Series(w_arr, index=data.index)

        if len(data) > max_samples:
            eval_df = data.sample(n=max_samples, random_state=random_state)
        else:
            eval_df = data

        w_eval = None
        if w_series is not None:
            w_cand = w_series.loc[eval_df.index].to_numpy(dtype=float)
            if len(w_cand) > 0 and float(np.sum(w_cand)) > 0.0:
                w_eval = w_cand

        X_clean = self._clean_data(eval_df, active_features)

        try:
            # 3D tensor of shape (N, M, M)
            interaction_tensor = np.asarray(
                self.explainer.shap_interaction_values(X_clean), dtype=float
            )
            lag_cols = [
                c
                for c in ("precip_lag_1h", "precip_3h_cumulative", "freezing_rain_flag")
                if c in active_features
            ]
            if (
                coalesce_precipitation
                and "precipitation_mm" in active_features
                and lag_cols
            ):
                p_idx = active_features.index("precipitation_mm")
                lag_indices = [active_features.index(c) for c in lag_cols]
                for l_idx in lag_indices:
                    interaction_tensor[:, p_idx, :] += interaction_tensor[:, l_idx, :]
                for l_idx in lag_indices:
                    interaction_tensor[:, :, p_idx] += interaction_tensor[:, :, l_idx]
                keep_mask = [
                    i for i, c in enumerate(active_features) if c not in lag_cols
                ]
                interaction_tensor = interaction_tensor[:, keep_mask, :][:, :, keep_mask]
                active_features = [active_features[i] for i in keep_mask]

            # Mean absolute interaction across all observations (IPS-weighted if provided)
            abs_tensor = np.abs(interaction_tensor)
            if w_eval is not None:
                mean_int_matrix = np.average(abs_tensor, axis=0, weights=w_eval)
            else:
                mean_int_matrix = np.mean(abs_tensor, axis=0)
            return mean_int_matrix, active_features
        except Exception as e:
            logger.warning(
                f"TreeSHAP interaction values computation failed ({e}); returning zero matrix."
            )
            M = len(active_features)
            mean_int_matrix = np.zeros((M, M))
            return mean_int_matrix, active_features

    def compute_buffering_effect(
        self,
        data: pd.DataFrame,
        shock_feature: str = "prev_stop_delay",
        infra_feature: str = "is_dedicated_right_of_way",
        shock_percentile: float = 85.0,
        baseline_percentile: float = 15.0,
        sample_weight: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Quantify the genuine difference-in-differences buffering interaction provided by
        dedicated infrastructure when subject to an operating or environmental shock.

        Calculation:
            Delta_mixed = E_w[f(X_shock, ROW=0)] - E_w[f(X_baseline, ROW=0)]
            Delta_dedicated = E_w[f(X_shock, ROW=1)] - E_w[f(X_baseline, ROW=1)]
            Slope Buffering = Delta_mixed - Delta_dedicated (honest signed interaction;
                never silently substituted with level differences).
            Level Diff at Shock = E_w[f(X_shock, ROW=0)] - E_w[f(X_shock, ROW=1)] (reported separately).

        When infra_feature == 'is_dedicated_right_of_way' and 'is_tram' is present,
        is_tram is held at 0 in BOTH arms (and restricted to bus rows when available)
        so bus-lane ROW is never confounded with tram mode.
        """
        if shock_feature not in data.columns or infra_feature not in data.columns:
            raise KeyError(f"Columns '{shock_feature}' or '{infra_feature}' not in data.")

        eval_cols = self.feature_cols or list(data.columns)
        active_cols = [c for c in eval_cols if c in data.columns]
        X = self._clean_data(data, active_cols)

        w = None
        if sample_weight is not None:
            w_arr = np.asarray(sample_weight, dtype=float).ravel()
            if len(w_arr) == len(X) and float(np.sum(w_arr)) > 0.0:
                w = w_arr

        # Prevent is_tram mode confounding when analyzing dedicated bus-lane ROW
        hold_bus_only = infra_feature == "is_dedicated_right_of_way" and "is_tram" in X.columns
        if hold_bus_only:
            bus_mask = (X["is_tram"] == 0).to_numpy()
            if bus_mask.sum() >= 20:
                X = X.loc[bus_mask].copy()
                if w is not None:
                    w = w[bus_mask]

        def _wmean(arr: np.ndarray) -> float:
            vals = np.asarray(arr, dtype=float)
            if w is not None and len(w) == len(vals) and float(np.sum(w)) > 0.0:
                return float(np.average(vals, weights=w))
            return float(np.mean(vals))

        shock_vals = X[shock_feature].dropna().to_numpy(dtype=float)
        if len(shock_vals) == 0:
            val_baseline, val_shock = 0.0, 0.0
        elif (shock_vals > 0).mean() < 0.20 and (shock_vals > 0).sum() >= 3:
            val_baseline = 0.0
            val_shock = float(np.percentile(shock_vals[shock_vals > 0], shock_percentile))
        else:
            val_shock = float(np.percentile(shock_vals, shock_percentile))
            val_baseline = float(np.percentile(shock_vals, baseline_percentile))

        # 1. Mixed traffic (ROW=0) under baseline vs shock
        X_mixed_base = X.copy()
        X_mixed_base[infra_feature] = 0.0
        if hold_bus_only:
            X_mixed_base["is_tram"] = 0.0
        X_mixed_base[shock_feature] = val_baseline
        pred_mixed_base = _wmean(self.model.predict(X_mixed_base))

        X_mixed_shock = X.copy()
        X_mixed_shock[infra_feature] = 0.0
        if hold_bus_only:
            X_mixed_shock["is_tram"] = 0.0
        X_mixed_shock[shock_feature] = val_shock
        pred_mixed_shock = _wmean(self.model.predict(X_mixed_shock))

        delta_mixed = float(pred_mixed_shock - pred_mixed_base)

        # 2. Dedicated ROW (ROW=1) under baseline vs shock (symmetric is_tram=0)
        X_ded_base = X.copy()
        X_ded_base[infra_feature] = 1.0
        if hold_bus_only:
            X_ded_base["is_tram"] = 0.0
        X_ded_base[shock_feature] = val_baseline
        pred_ded_base = _wmean(self.model.predict(X_ded_base))

        X_ded_shock = X.copy()
        X_ded_shock[infra_feature] = 1.0
        if hold_bus_only:
            X_ded_shock["is_tram"] = 0.0
        X_ded_shock[shock_feature] = val_shock
        pred_ded_shock = _wmean(self.model.predict(X_ded_shock))

        delta_dedicated = float(pred_ded_shock - pred_ded_base)

        # Honest signed difference-in-differences buffering metric (no silent fallback swap)
        slope_buffering = float(delta_mixed - delta_dedicated)
        level_diff_at_shock = float(pred_mixed_shock - pred_ded_shock)
        shock_escalates = bool(delta_mixed > 1e-6)
        mitigation_pct = (
            float((slope_buffering / delta_mixed) * 100.0) if shock_escalates else 0.0
        )

        res = {
            "shock_feature": shock_feature,
            "infra_feature": infra_feature,
            "bus_only_controlled": hold_bus_only,
            "baseline_value": round(val_baseline, 2),
            "shock_value": round(val_shock, 2),
            "pred_mixed_shock_s": round(float(pred_mixed_shock), 2),
            "pred_dedicated_shock_s": round(float(pred_ded_shock), 2),
            "level_diff_at_shock_s": round(level_diff_at_shock, 2),
            "shock_regime_savings_s": round(level_diff_at_shock, 2),
            "delay_increase_mixed_traffic_s": round(delta_mixed, 2),
            "delay_increase_dedicated_row_s": round(delta_dedicated, 2),
            "shock_escalates_in_mixed_traffic": shock_escalates,
            "buffering_effect_seconds_saved": round(slope_buffering, 2),
            "buffering_mitigation_pct": round(mitigation_pct, 1),
        }
        logger.info(
            f"Infrastructure Buffering for '{shock_feature}': signed slope_buffering="
            f"{slope_buffering:+.2f}s ({mitigation_pct:+.1f}% of mixed escalation {delta_mixed:+.2f}s), "
            f"level_diff_at_shock={level_diff_at_shock:+.2f}s."
        )
        return res

    def plot_interaction(
        self,
        shock_feature: str,
        infra_feature: str = "is_dedicated_right_of_way",
        data: Optional[pd.DataFrame] = None,
        output_path: Optional[str] = None,
        n_points: int = 40,
        sample_weight: Optional[Any] = None,
    ) -> str:
        """
        Plot 2D interaction curve comparing predicted delay escalation under shock_feature
        across Mixed Traffic (ROW=0) vs Dedicated Infrastructure (ROW=1), holding is_tram=0
        symmetrically when evaluating bus-lane ROW.
        """
        if data is None or shock_feature not in data.columns:
            raise ValueError(
                f"Valid DataFrame with '{shock_feature}' required for interaction plot."
            )

        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

        eval_cols = self.feature_cols or list(data.columns)
        active_cols = [c for c in eval_cols if c in data.columns]
        X = self._clean_data(data, active_cols)

        w = None
        if sample_weight is not None:
            w_arr = np.asarray(sample_weight, dtype=float).ravel()
            if len(w_arr) == len(X) and float(np.sum(w_arr)) > 0.0:
                w = w_arr

        hold_bus_only = infra_feature == "is_dedicated_right_of_way" and "is_tram" in X.columns
        if hold_bus_only:
            bus_mask = (X["is_tram"] == 0).to_numpy()
            if bus_mask.sum() >= 20:
                X = X.loc[bus_mask].copy()
                if w is not None:
                    w = w[bus_mask]

        def _wmean(arr: np.ndarray) -> float:
            vals = np.asarray(arr, dtype=float)
            if w is not None and len(w) == len(vals) and float(np.sum(w)) > 0.0:
                return float(np.average(vals, weights=w))
            return float(np.mean(vals))

        shock_vals = X[shock_feature].dropna().to_numpy(dtype=float)
        if (shock_vals > 0).mean() < 0.20 and (shock_vals > 0).sum() >= 3:
            x_grid = np.linspace(0.0, float(np.percentile(shock_vals[shock_vals > 0], 98)), n_points)
        else:
            x_grid = np.linspace(np.percentile(shock_vals, 2), np.percentile(shock_vals, 98), n_points)

        preds_mixed = []
        preds_dedicated = []

        for val in x_grid:
            X_temp = X.copy()
            X_temp[shock_feature] = val

            X_mixed = X_temp.copy()
            X_mixed[infra_feature] = 0.0
            if hold_bus_only:
                X_mixed["is_tram"] = 0.0
            preds_mixed.append(_wmean(self.model.predict(X_mixed)))

            X_ded = X_temp.copy()
            X_ded[infra_feature] = 1.0
            if hold_bus_only:
                X_ded["is_tram"] = 0.0
            preds_dedicated.append(_wmean(self.model.predict(X_ded)))

        preds_mixed = np.array(preds_mixed)
        preds_dedicated = np.array(preds_dedicated)

        if not output_path:
            return ""

        return plot_interaction_buffering(
            shock_feature=shock_feature,
            x_grid=x_grid,
            preds_mixed=preds_mixed,
            preds_dedicated=preds_dedicated,
            output_path=output_path,
        )

    def run_suite(
        self,
        data: pd.DataFrame,
        shock_features: Optional[List[str]] = None,
        infra_feature: str = "is_dedicated_right_of_way",
        output_dir: str = "reports/figures/xai",
        sample_weight: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Execute full interaction quantification suite across key shock features.
        """
        os.makedirs(output_dir, exist_ok=True)
        default_shocks = [
            "prev_stop_delay",
            "signalized_intersection_count",
            "segment_length_meters",
            "headway_deviation",
            "precipitation_mm",
        ]
        shocks = shock_features or default_shocks
        results = {}

        for sf in shocks:
            if sf not in data.columns or infra_feature not in data.columns:
                continue

            buffering_res = self.compute_buffering_effect(
                data,
                shock_feature=sf,
                infra_feature=infra_feature,
                sample_weight=sample_weight,
            )
            chart_path = os.path.join(output_dir, f"interaction_{sf}_vs_dedicated_row.png")
            self.plot_interaction(
                sf,
                infra_feature,
                data=data,
                output_path=chart_path,
                sample_weight=sample_weight,
            )
            buffering_res["chart_path"] = chart_path
            results[sf] = buffering_res

        return results


def run_interaction_pipeline(
    feature_mart_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    sample_size: int = 50000,
    sampling_strategy: str = "stratified",
    objective: str = "huber",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute end-to-end interaction and infrastructure buffering workflow."""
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
        f"Loading {sample_size:,} observations ({sampling_strategy}) from {mart_path_str} for interaction quantification..."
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
    logger.info(f"Training gradient boosting model (objective={objective}, target={target_col}) for interaction analysis...")
    gbm = GradientBoostingBenchmark(target_col=target_col, model_type="lightgbm", objective=objective)
    gbm.train(train_df, val_df, valid_features, n_estimators=200)

    # Strictly held-out test split (never fall back to val/train data) with IPS weights
    eval_df = test_df[valid_features]
    w_test = (
        test_df["inverse_sampling_weight"].to_numpy(dtype=float)
        if "inverse_sampling_weight" in test_df.columns
        else None
    )

    quantifier = InteractionQuantifier(gbm)
    suite_res = quantifier.run_suite(eval_df, output_dir=out_dir_str, sample_weight=w_test)

    # Also compute exact TreeSHAP interaction matrix (IPS-weighted) and export to reports/tables/xai/
    try:
        int_mat, feat_names = quantifier.compute_interaction_matrix(
            eval_df, max_samples=500, sample_weight=w_test
        )
        tables_xai_dir = str(paths.tables_dir / "xai")
        os.makedirs(tables_xai_dir, exist_ok=True)
        int_df = pd.DataFrame(int_mat, index=feat_names, columns=feat_names)
        int_df.to_csv(os.path.join(tables_xai_dir, "shap_interaction_matrix.csv"))
    except Exception as e:
        logger.warning(f"Could not export SHAP interaction matrix CSV: {e}")

    return suite_res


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
    logger.info("Loading feature mart sample for interaction quantification...")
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
    logger.info(f"Training gradient boosting model (target={target_col}) for interaction analysis...")
    gbm = GradientBoostingBenchmark(target_col=target_col, model_type="lightgbm")
    gbm.train(df.iloc[:20000], df.iloc[20000:], valid_features, n_estimators=80)

    quantifier = InteractionQuantifier(gbm)
    suite_res = quantifier.run_suite(df.iloc[2000:], output_dir="reports/figures/xai")

    print("\n" + "=" * 76)
    print("INFRASTRUCTURE BUFFERING & INTERACTION QUANTIFICATION REPORT")
    print("=" * 76)
    for feat, res in suite_res.items():
        print(f"\nShock Feature: {feat}")
        print(f"  Baseline Value: {res['baseline_value']} -> Shock Value: {res['shock_value']}")
        print(f"  Delay Increase in Mixed Traffic: +{res['delay_increase_mixed_traffic_s']:.2f} s")
        print(f"  Delay Increase on Dedicated ROW: +{res['delay_increase_dedicated_row_s']:.2f} s")
        print(
            f"  -> Buffering Savings: {res['buffering_effect_seconds_saved']:.2f} s ({res['buffering_mitigation_pct']:.1f}% reduction)"
        )
        print(f"  Chart: {res['chart_path']}")
    print("=" * 76 + "\n")
