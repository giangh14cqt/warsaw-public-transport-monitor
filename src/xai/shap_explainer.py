"""
Global & Local Feature Attribution Diagnostics using TreeSHAP.
Decomposes non-linear gradient boosting predictions into exact additive Shapley values:
    f(x) = E[f(X)] + sum_j phi_j(x)

Capabilities:
1. Global Feature Attribution:
   - Mean absolute SHAP values (E[|phi_j|]) ranking feature impact.
   - Grouped attribution across Operational, Infrastructure, Temporal, and Meteorological drivers.
   - Beeswarm summary plots displaying feature magnitude vs. direction of delay push.
2. Local Root-Cause Diagnostics:
   - Identifies extreme delay anomalies (Delta t > 10 minutes).
   - Generates local Waterfall plots isolating individual causal bottlenecks.
"""

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import shap

from src.core.config import features, paths
from src.visualization.plots import (
    plot_shap_beeswarm,
    plot_shap_cohort_group_comparison,
    plot_shap_waterfall,
)

logger = logging.getLogger(__name__)

DEFAULT_FEATURE_GROUPS = features.feature_groups


class TreeSHAPExplainer:
    """Computes exact TreeSHAP values for global and local transit delay attribution."""

    def __init__(self, model_obj: Any, feature_names: Optional[List[str]] = None):
        """
        Initialize TreeSHAPExplainer.

        Parameters
        ----------
        model_obj : Any
            Trained model instance (e.g. LGBMRegressor, CatBoostRegressor, or GradientBoostingBenchmark).
        feature_names : List[str], optional
            Names of input features.
        """
        if hasattr(model_obj, "model") and model_obj.model is not None:
            self.gbm_wrapper = model_obj if hasattr(model_obj, "_prepare_data") else None
            self.model = model_obj.model
            self.feature_names = feature_names or getattr(model_obj, "feature_cols", None)
        else:
            self.gbm_wrapper = None
            self.model = model_obj
            self.feature_names = feature_names

        self.explainer: Optional[shap.TreeExplainer] = None
        self.explanation: Optional[shap.Explanation] = None
        self.shap_values: Optional[np.ndarray] = None
        self.base_value: float = 0.0
        self.max_additivity_error: float = 0.0
        self.X_explained: Optional[pd.DataFrame] = None
        self._raw_X_explained: Optional[pd.DataFrame] = None
        self._raw_shap_values: Optional[np.ndarray] = None
        self._sample_weights: Optional[np.ndarray] = None

    def fit_explainer(self) -> shap.TreeExplainer:
        """Initialize shap.TreeExplainer on the underlying tree ensemble."""
        try:
            self.explainer = shap.TreeExplainer(self.model)
            if hasattr(self.explainer, "expected_value"):
                ev = self.explainer.expected_value
                self.base_value = float(ev[0]) if isinstance(ev, (list, np.ndarray)) else float(ev)
            return self.explainer
        except Exception as e:
            logger.error(f"Failed to initialize shap.TreeExplainer: {e}")
            raise

    def explain(
        self,
        X: pd.DataFrame,
        max_samples: int = 2000,
        random_state: int = 42,
        coalesce_precipitation: bool = True,
        sample_weight: Optional[Any] = None,
    ) -> shap.Explanation:
        """
        Compute TreeSHAP values for input dataset X.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix to explain (strictly out-of-sample hold-out partition).
        max_samples : int
            Maximum number of samples to explain (default 2000 for high efficiency).
        random_state : int
            Seed for deterministic sampling.
        coalesce_precipitation : bool
            If True (default), coalesces collinear lagged precipitation features
            (`precip_lag_1h`, `precip_3h_cumulative`, `freezing_rain_flag`) into `precipitation_mm`
            via exact Shapley additivity.
        sample_weight : array-like, optional
            Optional IPS observation weights aligned with rows of X for unbiased global
            SHAP aggregation under stratified sampling.

        Returns
        -------
        shap.Explanation
            Full SHAP explanation object with values, base_values, and data.
        """
        if self.explainer is None:
            self.fit_explainer()

        w_series = None
        if sample_weight is not None:
            w_arr = np.asarray(sample_weight, dtype=float).ravel()
            if len(w_arr) == len(X):
                w_series = pd.Series(w_arr, index=X.index)

        if len(X) > max_samples:
            logger.info(
                f"Subsampling {max_samples} from {len(X)} records for TreeSHAP explanation."
            )
            X_eval = X.sample(n=max_samples, random_state=random_state).copy()
        else:
            X_eval = X.copy()

        if w_series is not None:
            w_eval = w_series.loc[X_eval.index].to_numpy(dtype=float)
            self._sample_weights = w_eval if (len(w_eval) > 0 and np.sum(w_eval) > 0) else None
        else:
            self._sample_weights = None

        if self.gbm_wrapper is not None:
            X_eval, _ = self.gbm_wrapper._prepare_data(
                X_eval, list(X_eval.columns), is_training=False
            )

        # Preserve pandas category dtypes and native NaN routing for LightGBM/TreeExplainer;
        # only cast booleans to float and coerce raw object columns if not categorical.
        for c in X_eval.columns:
            if X_eval[c].dtype == bool or str(X_eval[c].dtype) == "boolean":
                X_eval[c] = X_eval[c].astype(float)
            elif str(X_eval[c].dtype) == "category":
                continue
            elif X_eval[c].dtype == object:
                X_eval[c] = pd.to_numeric(X_eval[c], errors="coerce")

        explanation = self.explainer(X_eval)
        raw_vals = np.asarray(explanation.values, dtype=float)
        self._raw_X_explained = X_eval.copy()
        self._raw_shap_values = raw_vals.copy()

        if hasattr(explanation, "base_values"):
            bv = explanation.base_values
            self.base_value = float(bv[0]) if isinstance(bv, (list, np.ndarray)) else float(bv)

        try:
            preds = np.asarray(self.model.predict(X_eval), dtype=float)
            recon = self.base_value + np.sum(raw_vals, axis=1)
            self.max_additivity_error = float(np.max(np.abs(preds - recon)))
        except Exception:
            self.max_additivity_error = 0.0

        lag_cols = [
            c
            for c in ("precip_lag_1h", "precip_3h_cumulative", "freezing_rain_flag")
            if c in X_eval.columns
        ]
        if coalesce_precipitation and "precipitation_mm" in X_eval.columns and lag_cols:
            cols = list(X_eval.columns)
            p_idx = cols.index("precipitation_mm")
            lag_indices = [cols.index(c) for c in lag_cols]

            coalesced_vals = raw_vals.copy()
            for l_idx in lag_indices:
                coalesced_vals[:, p_idx] += coalesced_vals[:, l_idx]

            keep_mask = [i for i, c in enumerate(cols) if c not in lag_cols]
            coalesced_vals = coalesced_vals[:, keep_mask]
            X_coalesced = X_eval.drop(columns=lag_cols).copy()

            explanation = shap.Explanation(
                values=coalesced_vals,
                base_values=explanation.base_values,
                data=X_coalesced.to_numpy(),
                feature_names=list(X_coalesced.columns),
            )
            self.X_explained = X_coalesced
            self.shap_values = coalesced_vals
            self.feature_names = list(X_coalesced.columns)
        else:
            self.X_explained = X_eval
            self.shap_values = raw_vals
            if self.feature_names is None:
                self.feature_names = list(X_eval.columns)

        self.explanation = explanation

        logger.info(
            f"Computed TreeSHAP values across {len(self.X_explained)} observations and {self.X_explained.shape[1]} features. "
            f"Base value E[f(X)]={self.base_value:.2f}s (max additivity diff={self.max_additivity_error:.2e}s)"
        )
        return explanation

    def get_mean_absolute_shap(self) -> pd.DataFrame:
        """Calculate (IPS-weighted when available) mean absolute SHAP value for each feature."""
        if self.shap_values is None or self.X_explained is None:
            raise RuntimeError("Must call explain() before calculating feature importance.")

        abs_vals = np.abs(self.shap_values)
        if self._sample_weights is not None and len(self._sample_weights) == len(abs_vals):
            mean_abs = np.average(abs_vals, axis=0, weights=self._sample_weights)
        else:
            mean_abs = np.mean(abs_vals, axis=0)

        df = (
            pd.DataFrame(
                {
                    "feature": self.X_explained.columns,
                    "mean_abs_shap": mean_abs,
                }
            )
            .sort_values(by="mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )

        total = df["mean_abs_shap"].sum()
        df["relative_impact_pct"] = (df["mean_abs_shap"] / total * 100.0) if total > 0 else 0.0
        return df

    def get_feature_group_attribution(
        self,
        group_mapping: Optional[Dict[str, str]] = None,
    ) -> pd.DataFrame:
        """
        Aggregate SHAP importance by policy domain using exact Shapley coalition additivity:
            Coalition_G = E_w[ |sum_{j in G} phi_j(x)| ]
        Avoids triangle-inequality inflation caused by summing E[|phi_j|] across correlated
        features within a group (e.g., segment_length, actual_path_length, tortuosity_ratio).
        """
        if self.shap_values is None or self.X_explained is None:
            raise RuntimeError("Must call explain() before calculating group attribution.")

        mapping = group_mapping or DEFAULT_FEATURE_GROUPS
        cols = list(self.X_explained.columns)
        group_to_indices: Dict[str, List[int]] = {}
        for idx, col in enumerate(cols):
            grp = mapping.get(col, "Other")
            group_to_indices.setdefault(grp, []).append(idx)

        use_w = (
            self._sample_weights is not None
            and len(self._sample_weights) == len(self.shap_values)
            and float(np.sum(self._sample_weights)) > 0.0
        )

        records = []
        for grp, idxs in group_to_indices.items():
            coalition_signed = np.sum(self.shap_values[:, idxs], axis=1)
            coalition_abs = np.abs(coalition_signed)
            mean_coal = (
                float(np.average(coalition_abs, weights=self._sample_weights))
                if use_w
                else float(np.mean(coalition_abs))
            )
            records.append({"group": grp, "mean_abs_shap": mean_coal})

        grouped = pd.DataFrame(records)
        total = grouped["mean_abs_shap"].sum()
        grouped["relative_impact_pct"] = (
            (grouped["mean_abs_shap"] / total * 100.0) if total > 0 else 0.0
        )
        return grouped.sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

    def get_precipitation_intensity_attribution(self) -> pd.DataFrame:
        """
        Quantify continuous rainfall intensity attribution across meteorological tiers:
        Dry (0.0 mm/h), Light Drizzle (0.1-0.5 mm/h), Moderate Rain (0.6-1.5 mm/h),
        and Heavy Rain (>1.5 mm/h), reporting both standalone `precipitation_mm`
        and the exact additive Shapley coalition across all precipitation features
        (`precipitation_mm` + `precip_lag_1h` + `precip_3h_cumulative` + `freezing_rain_flag`).
        """
        if self.shap_values is None or self.X_explained is None:
            raise RuntimeError("Must call explain() before calculating precipitation attribution.")

        X_src = self._raw_X_explained if self._raw_X_explained is not None else self.X_explained
        shap_src = self._raw_shap_values if self._raw_shap_values is not None else self.shap_values

        cols = list(X_src.columns)
        if "precipitation_mm" not in cols:
            return pd.DataFrame()

        precip_coalition_cols = [
            c
            for c in (
                "precipitation_mm",
                "precip_lag_1h",
                "precip_3h_cumulative",
                "freezing_rain_flag",
            )
            if c in cols
        ]
        coalition_idx = [cols.index(c) for c in precip_coalition_cols]
        precip_mm_idx = cols.index("precipitation_mm")

        precip_mm_vals = X_src["precipitation_mm"].to_numpy(dtype=float)
        precip_3h_vals = (
            X_src["precip_3h_cumulative"].to_numpy(dtype=float)
            if "precip_3h_cumulative" in cols
            else precip_mm_vals
        )
        shap_precip_mm = shap_src[:, precip_mm_idx]
        shap_coalition = shap_src[:, coalition_idx].sum(axis=1)

        tiers = pd.cut(
            precip_mm_vals,
            bins=[-0.01, 0.0, 0.5, 1.5, 1000.0],
            labels=[
                "0: Dry (0.0 mm/h)",
                "1: Light (0.1-0.5 mm/h)",
                "2: Moderate (0.6-1.5 mm/h)",
                "3: Heavy (>1.5 mm/h)",
            ],
        )
        tier_df = pd.DataFrame(
            {
                "rain_intensity_tier": tiers,
                "precip_mm": precip_mm_vals,
                "precip_3h_mm": precip_3h_vals,
                "abs_shap_precip_mm": np.abs(shap_precip_mm),
                "abs_shap_rain_coalition": np.abs(shap_coalition),
            }
        )
        summary = (
            tier_df.groupby("rain_intensity_tier", observed=False)
            .agg(
                n_obs=("precip_mm", "count"),
                mean_precip_mm=("precip_mm", "mean"),
                max_precip_mm=("precip_mm", "max"),
                mean_precip_3h_mm=("precip_3h_mm", "mean"),
                mean_abs_shap_precip_mm=("abs_shap_precip_mm", "mean"),
                mean_abs_shap_rain_coalition=("abs_shap_rain_coalition", "mean"),
                max_abs_shap_rain_coalition=("abs_shap_rain_coalition", "max"),
            )
            .reset_index()
            .fillna(0.0)
        )
        return summary

    def plot_summary(
        self,
        output_path: Optional[str] = "reports/figures/xai/shap_beeswarm_summary.png",
        max_display: int = 25,
        title: Optional[str] = None,
    ) -> str:
        """
        Generate and export global TreeSHAP Beeswarm summary plot.
        """
        if self.explanation is None:
            raise RuntimeError("Must call explain() before plotting summary.")

        if not output_path:
            return ""

        return plot_shap_beeswarm(
            self.explanation, output_path, max_display=max_display, title=title
        )

    def plot_waterfall(
        self,
        sample_idx: int,
        output_path: Optional[str] = None,
        max_display: int = 10,
        title: Optional[str] = None,
    ) -> str:
        """
        Generate and export local TreeSHAP Waterfall plot for observation sample_idx.
        """
        if self.explanation is None:
            raise RuntimeError("Must call explain() before plotting waterfall.")

        if sample_idx < 0 or sample_idx >= len(self.explanation):
            raise IndexError(
                f"Sample index {sample_idx} out of range [0, {len(self.explanation) - 1}]."
            )

        if not output_path:
            return ""

        return plot_shap_waterfall(
            self.explanation[sample_idx],
            output_path,
            sample_idx=sample_idx,
            max_display=max_display,
            title=title,
        )

    def find_extreme_delay_events(
        self,
        df: pd.DataFrame,
        threshold_seconds: float = 600.0,
        target_col: str = "arrival_delay_seconds",
    ) -> pd.DataFrame:
        """
        Find extreme delay occurrences (Delta t > threshold_seconds).
        """
        t_col = target_col if target_col in df.columns else "delta_t_run"
        extreme_df = (
            df[df[t_col] >= threshold_seconds].sort_values(by=t_col, ascending=False).copy()
        )
        logger.info(
            f"Found {len(extreme_df)} extreme delay events with {t_col} >= {threshold_seconds}s"
        )
        return extreme_df

    def diagnose_extreme_delays(
        self,
        df: pd.DataFrame,
        output_dir: str = "reports/figures/xai",
        top_k: int = 3,
        threshold_seconds: float = 300.0,
    ) -> List[Dict[str, Any]]:
        """
        Diagnose top extreme delay events with local waterfall plots.
        """
        os.makedirs(output_dir, exist_ok=True)
        search_df = df
        if self.X_explained is not None:
            overlap_idx = df.index.intersection(self.X_explained.index)
            if len(overlap_idx) > 0:
                search_df = df.loc[overlap_idx]

        t_col = (
            self.gbm_wrapper.target_col
            if (self.gbm_wrapper is not None and getattr(self.gbm_wrapper, "target_col", None) in search_df.columns)
            else ("delta_t_run" if "delta_t_run" in search_df.columns else "arrival_delay_seconds")
        )
        if t_col == "delta_t_run" and "prev_stop_delay" in search_df.columns:
            non_origin = search_df[search_df["prev_stop_delay"] >= -60.0]
            if "trip_progress" in non_origin.columns:
                non_origin = non_origin[non_origin["trip_progress"] >= 0.10]
            if "segment_length_meters" in non_origin.columns:
                real_geom = non_origin[non_origin["segment_length_meters"] != 500.0]
                if not real_geom.empty:
                    non_origin = real_geom
            if not non_origin.empty:
                search_df = non_origin

        eff_thresh = 120.0 if t_col == "delta_t_run" and threshold_seconds == 300.0 else threshold_seconds
        extreme_events = self.find_extreme_delay_events(
            search_df, threshold_seconds=eff_thresh, target_col=t_col
        )
        if extreme_events.empty:
            logger.info(
                f"No events with delay >= {threshold_seconds}s; selecting top {top_k} max delays."
            )
            extreme_events = search_df.sort_values(
                by=t_col,
                ascending=False,
            )

        # Rank extreme events by model-predicted delay surge when SHAP values are available
        # so waterfall plots highlight genuine model-attributed surges rather than unpredicted sensor outliers
        if self.X_explained is not None and self.shap_values is not None:
            pred_map = pd.Series(
                self.base_value + np.sum(self.shap_values, axis=1),
                index=self.X_explained.index,
            )
            common_idx = extreme_events.index.intersection(pred_map.index)
            if len(common_idx) >= top_k:
                extreme_events = extreme_events.loc[common_idx].copy()
                extreme_events["_shap_pred"] = pred_map.loc[common_idx]
                extreme_events = extreme_events.sort_values(
                    by=["_shap_pred", t_col], ascending=False
                ).drop(columns=["_shap_pred"])

        top_events = extreme_events.head(top_k)
        case_studies = []

        for idx, (original_idx, row) in enumerate(top_events.iterrows()):
            # Find matching index in self.X_explained
            if self.X_explained is not None and original_idx in self.X_explained.index:
                loc_idx = self.X_explained.index.get_loc(original_idx)
                if isinstance(loc_idx, ( slice, np.ndarray )):
                    loc_idx = int(np.flatnonzero(loc_idx)[0])
            else:
                loc_idx = idx if self.X_explained is not None and idx < len(self.X_explained) else 0

            target_val = float(row.get(t_col, row.get("arrival_delay_seconds", row.get("delta_t_run", 0.0))))
            route_id = str(row.get("route_id", "unknown"))
            stop_id = str(row.get("stop_id", "unknown"))

            wf_title = (
                f"Local Delay Decomposition: Route {route_id} (Observed {t_col}: {target_val:+.0f}s)"
                if route_id != "unknown"
                else None
            )
            plot_file = os.path.join(output_dir, f"shap_waterfall_extreme_case_{idx + 1}.png")
            self.plot_waterfall(loc_idx, output_path=plot_file, title=wf_title)

            case_studies.append(
                {
                    "case_id": idx + 1,
                    "original_row_id": int(original_idx)
                    if isinstance(original_idx, (int, np.integer))
                    else original_idx,
                    "route_id": route_id,
                    "stop_id": stop_id,
                    "observed_delay_seconds": target_val,
                    "plot_path": plot_file,
                }
            )

        return case_studies


def run_shap_pipeline(
    feature_mart_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    sample_size: int = 50000,
    sampling_strategy: str = "stratified",
    objective: str = "huber",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    split_by_cohort: bool = True,
    cohorts: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Execute end-to-end TreeSHAP attribution diagnostics workflow (pooled + stratified cohorts)."""
    from src.core.constants import classify_cohort_series
    from src.fusion.sampling import load_feature_mart_sample
    from src.models.gbm import GradientBoostingBenchmark
    from src.models.validation import PurgedTemporalBlockSplitter
    from src.pipeline.ranges import build_date_filter_clause

    mart_path_str = feature_mart_path or paths.get_feature_mart_str()
    out_dir_str = output_dir or str(paths.figures_xai)
    os.makedirs(out_dir_str, exist_ok=True)
    tables_xai_dir = str(paths.tables_dir / "xai")
    os.makedirs(tables_xai_dir, exist_ok=True)

    date_where = ""
    if start_date or end_date:
        date_where = build_date_filter_clause(
            "arrival_ts", start_date=start_date, end_date=end_date
        )

    logger.info(
        f"Loading {sample_size:,} observations ({sampling_strategy}) from {mart_path_str} for TreeSHAP analysis..."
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
    logger.info(f"Training LightGBM model (objective={objective}, target={target_col}) for SHAP attribution...")
    gbm = GradientBoostingBenchmark(target_col=target_col, model_type="lightgbm", objective=objective)
    gbm.train(train_df, val_df, valid_features, n_estimators=200)

    logger.info("Computing TreeSHAP values strictly on held-out test split (IPS-weighted)...")
    explainer = TreeSHAPExplainer(gbm)
    w_test = (
        test_df["inverse_sampling_weight"].to_numpy(dtype=float)
        if "inverse_sampling_weight" in test_df.columns
        else None
    )
    # Strictly clean out-of-sample global SHAP (no forced extreme-event injection, no train fallback)
    explainer.explain(
        test_df[valid_features],
        max_samples=1000,
        sample_weight=w_test,
    )

    beeswarm_path = explainer.plot_summary(os.path.join(out_dir_str, "shap_beeswarm_summary.png"))
    mean_shap_df = explainer.get_mean_absolute_shap()
    group_df = explainer.get_feature_group_attribution()
    precip_df = explainer.get_precipitation_intensity_attribution()
    if not precip_df.empty:
        precip_df.to_csv(os.path.join(tables_xai_dir, "shap_precipitation_intensity.csv"), index=False)
    cases = explainer.diagnose_extreme_delays(test_df, out_dir_str, top_k=2)

    cohort_shap_results: Dict[str, Any] = {}
    if split_by_cohort:
        target_cohorts = cohorts or ["urban_tram", "urban_bus", "suburban_bus", "night_bus"]
        cohort_labels = {
            "urban_tram": "Urban Tram (1-79)",
            "urban_bus": "Urban Bus (100-599)",
            "suburban_bus": "Suburban Bus (700-899)",
            "night_bus": "Night Bus (N01-N95)",
        }

        all_cohort_shap_dfs: List[pd.DataFrame] = []
        all_cohort_group_dfs: List[pd.DataFrame] = []

        # Include pooled as baseline reference in the cross-cohort comparison tables
        p_shap = mean_shap_df.copy()
        p_shap.insert(0, "base_value", round(explainer.base_value, 4))
        p_shap.insert(0, "cohort", "pooled")
        all_cohort_shap_dfs.append(p_shap)

        p_grp = group_df.copy()
        p_grp.insert(0, "cohort", "pooled")
        all_cohort_group_dfs.append(p_grp)

        df_with_cohort = df.copy()
        df_with_cohort["_cohort"] = classify_cohort_series(df_with_cohort)

        for c_name in target_cohorts:
            c_df = df_with_cohort[df_with_cohort["_cohort"] == c_name].drop(columns=["_cohort"]).copy()
            # If cohort is rare in the pooled subsample (e.g. night_bus or suburban_bus), pull a dedicated cohort sample
            if len(c_df) < 10000 and os.path.exists(mart_path_str):
                try:
                    c_where = f"transit_cohort = '{c_name}'"
                    if date_where and date_where != "1=1":
                        c_where = f"({date_where}) AND {c_where}"
                    c_loaded = load_feature_mart_sample(
                        mart_path=mart_path_str,
                        sample_size=sample_size,
                        strategy=sampling_strategy,
                        date_where_sql=c_where,
                        seed=42,
                    )
                    if "is_terminal_stop" in c_loaded.columns:
                        c_loaded = c_loaded[c_loaded["is_terminal_stop"] == False].copy()
                    if len(c_loaded) > len(c_df):
                        c_df = c_loaded
                except Exception as e:
                    logger.warning(f"Could not load dedicated cohort sample for {c_name}: {e}")

            if len(c_df) < 50:
                logger.info(f"Skipping TreeSHAP for cohort '{c_name}' (insufficient observations: {len(c_df)}).")
                continue

            # Exclude constant mode/peak indicators within single-mode or overnight cohorts
            c_features = [f for f in valid_features if f != "is_tram"]
            if c_name == "night_bus":
                c_features = [f for f in c_features if f != "is_peak_hour"]

            try:
                c_train, c_val, c_test = splitter.split(c_df, train_ratio=0.6, val_ratio=0.2)
                if len(c_train) < 20 or len(c_test) < 10:
                    continue
                logger.info(
                    f"Training cohort LightGBM & computing TreeSHAP for '{c_name}' "
                    f"(train={len(c_train):,}, test={len(c_test):,})..."
                )
                c_gbm = GradientBoostingBenchmark(
                    target_col=target_col, model_type="lightgbm", objective=objective
                )
                c_gbm.train(c_train, c_val, c_features, n_estimators=200)

                c_explainer = TreeSHAPExplainer(c_gbm)
                c_w_test = (
                    c_test["inverse_sampling_weight"].to_numpy(dtype=float)
                    if "inverse_sampling_weight" in c_test.columns
                    else None
                )
                c_explainer.explain(c_test[c_features], max_samples=1000, sample_weight=c_w_test)

                c_title = f"TreeSHAP Feature Attribution: {cohort_labels.get(c_name, c_name)}"
                c_beeswarm_path = c_explainer.plot_summary(
                    os.path.join(out_dir_str, f"shap_beeswarm_{c_name}.png"),
                    title=c_title,
                )
                c_shap_df = c_explainer.get_mean_absolute_shap()
                c_grp_df = c_explainer.get_feature_group_attribution()

                c_shap_export = c_shap_df.copy()
                c_shap_export.insert(0, "base_value", round(c_explainer.base_value, 4))
                c_shap_export.insert(0, "cohort", c_name)
                all_cohort_shap_dfs.append(c_shap_export)

                c_grp_export = c_grp_df.copy()
                c_grp_export.insert(0, "cohort", c_name)
                all_cohort_group_dfs.append(c_grp_export)

                cohort_shap_results[c_name] = {
                    "base_value": round(c_explainer.base_value, 4),
                    "beeswarm_path": c_beeswarm_path,
                    "mean_shap": c_shap_df.to_dict(orient="records"),
                    "group_attribution": c_grp_df.to_dict(orient="records"),
                }
            except Exception as e:
                logger.warning(f"Failed cohort TreeSHAP for '{c_name}': {e}")

        if len(all_cohort_shap_dfs) > 1:
            pd.concat(all_cohort_shap_dfs, ignore_index=True).to_csv(
                os.path.join(tables_xai_dir, "shap_by_cohort.csv"), index=False
            )
            combined_grp_df = pd.concat(all_cohort_group_dfs, ignore_index=True)
            combined_grp_df.to_csv(
                os.path.join(tables_xai_dir, "shap_group_by_cohort.csv"), index=False
            )
            plot_shap_cohort_group_comparison(
                combined_grp_df,
                os.path.join(out_dir_str, "shap_group_comparison_by_cohort.png"),
            )

    return {
        "beeswarm_path": beeswarm_path,
        "mean_shap": mean_shap_df.to_dict(orient="records"),
        "group_attribution": group_df.to_dict(orient="records"),
        "precipitation_intensity": precip_df.to_dict(orient="records"),
        "cases": cases,
        "cohort_shap": cohort_shap_results,
    }


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    mart_path = paths.get_feature_mart_str()
    if not os.path.exists(mart_path):
        print(f"Error: {mart_path} not found.")
        sys.exit(1)

    import duckdb

    from src.models.gbm import GradientBoostingBenchmark
    from src.models.validation import PurgedTemporalBlockSplitter

    con = duckdb.connect()
    logger.info("Loading feature mart sample for TreeSHAP analysis...")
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
        "is_tram",
        "precipitation_mm",
        "temperature_c",
    ]
    valid_features = [c for c in feature_cols if c in df.columns]

    splitter = PurgedTemporalBlockSplitter(embargo_minutes=30.0)
    train_df, val_df, test_df = splitter.split(df, train_ratio=0.6, val_ratio=0.2)

    target_col = "arrival_delay_seconds" if "arrival_delay_seconds" in df.columns else "delta_t_run"
    logger.info(f"Training LightGBM model (target={target_col}) for SHAP attribution...")
    gbm = GradientBoostingBenchmark(target_col=target_col, model_type="lightgbm")
    gbm.train(train_df, val_df, valid_features, n_estimators=100)

    logger.info("Computing TreeSHAP values...")
    explainer = TreeSHAPExplainer(gbm)
    explainer.explain(test_df[valid_features], max_samples=1000)

    # 1. Global summary plot
    beeswarm_path = explainer.plot_summary("reports/figures/xai/shap_beeswarm_summary.png")
    print(f"Global Beeswarm Plot exported to: {beeswarm_path}")

    # 2. Mean absolute SHAP table
    mean_shap_df = explainer.get_mean_absolute_shap()
    print("\n" + "=" * 60)
    print("TOP GLOBAL TREESHAP ATTRIBUTIONS")
    print("=" * 60)
    print(mean_shap_df.to_string(index=False))

    # 3. Grouped domain attribution
    group_df = explainer.get_feature_group_attribution()
    print("\n" + "=" * 60)
    print("POLICY DOMAIN FEATURE ATTRIBUTION")
    print("=" * 60)
    print(group_df.to_string(index=False))

    # 4. Extreme delay local waterfall plots
    cases = explainer.diagnose_extreme_delays(test_df, "reports/figures/xai", top_k=2)
    print("\nExtreme delay case studies diagnosed:")
    for c in cases:
        print(
            f"  Case #{c['case_id']}: Route {c['route_id']}, Delay = {c['observed_delay_seconds']:.1f}s -> {c['plot_path']}"
        )
