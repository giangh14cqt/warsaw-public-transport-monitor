"""
Rule-Based Ceteris-Paribus Sensitivity Analysis & Optional DiCE Counterfactual Diagnostics.
Evaluates single-link predictive sensitivity of trained delay models under structured
operational, dispatch, and infrastructural feature perturbations (strictly separating
genuine ML model prediction shifts from any exogenous upstream holding assumptions).

Key Capabilities:
1. Rule-Based Ceteris-Paribus Sensitivity Analysis: Evaluates dedicated bus-lane ROW upgrades
   (restricted strictly to non-ROW buses), headway regularization, upstream delay absorption,
   Transit Signal Priority (TSP), and consistent joint perturbations — reporting honest signed
   savings (never clamped to 0) and fraction of incidents worsened.
2. Optional DiCE Integration: Attempts Diverse Counterfactual Explanations via dice-ml on a
   case study and transparently reports `dice_case_study_counterfactuals_found`.
3. Policy Sensitivity Visualizations: Charts comparing baseline vs perturbed predictions.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import dice_ml

    HAS_DICE = True
except ImportError:
    HAS_DICE = False

from src.core.config import features, paths
from src.visualization.plots import plot_counterfactual_policy_summary

logger = logging.getLogger(__name__)


class CounterfactualDiagnostics:
    """Generates and analyzes actionable counterfactual interventions for transit delay mitigation."""

    ACTIONABLE_FEATURES = features.actionable
    IMMUTABLE_FEATURES = features.immutable

    def __init__(
        self,
        model_obj: Any,
        feature_cols: Optional[List[str]] = None,
        target_col: str = "arrival_delay_seconds",
    ):
        """
        Initialize CounterfactualDiagnostics.

        Parameters
        ----------
        model_obj : Any
            Trained regression model (LGBMRegressor, CatBoostRegressor, or GradientBoostingBenchmark).
        feature_cols : List[str], optional
            Ordered feature columns used during training.
        target_col : str
            Target prediction column name ('arrival_delay_seconds' or 'delta_t_run').
        """
        if hasattr(model_obj, "model") and model_obj.model is not None:
            self.gbm_wrapper = model_obj if hasattr(model_obj, "_prepare_data") else None
            self.model = model_obj.model
            self.feature_cols = feature_cols or getattr(model_obj, "feature_cols", None)
        else:
            self.gbm_wrapper = None
            self.model = model_obj
            self.feature_cols = feature_cols

        self.target_col = target_col
        self.dice_exp = None
        self.dice_data = None
        self.dice_model = None

    def setup_dice(
        self,
        reference_df: pd.DataFrame,
        continuous_features: Optional[List[str]] = None,
        categorical_features: Optional[List[str]] = None,
        method: str = "kdtree",
    ) -> bool:
        """
        Configure DiCE framework using reference baseline data.

        Parameters
        ----------
        reference_df : pd.DataFrame
            Reference dataset (training or validation split).
        continuous_features : List[str], optional
            Names of continuous features.
        categorical_features : List[str], optional
            Names of categorical features.
        method : str
            DiCE generation method ('kdtree', 'random', 'genetic').

        Returns
        -------
        bool
            True if DiCE was successfully initialized, False otherwise.
        """
        if not HAS_DICE:
            logger.warning("dice-ml is not installed. DiCE backend unavailable.")
            return False

        if self.feature_cols is None:
            self.feature_cols = [c for c in reference_df.columns if c != self.target_col]

        active_cols = [c for c in self.feature_cols if c in reference_df.columns]
        prep_df = reference_df[active_cols].copy()

        # Add target column if missing
        if self.target_col not in prep_df.columns:
            if self.target_col in reference_df.columns:
                prep_df[self.target_col] = reference_df[self.target_col].astype(float)
            else:
                prep_df[self.target_col] = self.predict(prep_df)

        # Cast all numeric and boolean features to float to ensure compatibility with pandas 2.x in DiCE
        for col in active_cols:
            if prep_df[col].dtype == bool or str(prep_df[col].dtype) in ("bool", "boolean"):
                prep_df[col] = prep_df[col].astype(float)
            elif np.issubdtype(prep_df[col].dtype, np.number):
                prep_df[col] = prep_df[col].astype(float)

        cont_feats = continuous_features or [
            c for c in active_cols if c not in (categorical_features or [])
        ]

        try:
            self.dice_data = dice_ml.Data(
                dataframe=prep_df,
                continuous_features=cont_feats,
                outcome_name=self.target_col,
            )
            self.dice_model = dice_ml.Model(
                model=self.model,
                backend="sklearn",
                model_type="regressor",
            )
            self.dice_exp = dice_ml.Dice(self.dice_data, self.dice_model, method=method)
            logger.info(f"DiCE framework initialized successfully with method='{method}'.")
            return True
        except Exception as e:
            logger.warning(
                f"Failed to initialize DiCE explainer: {e}. Falling back to optimization engine."
            )
            self.dice_exp = None
            return False

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Generate model predictions with column alignment."""
        if self.gbm_wrapper is not None:
            return np.asarray(self.gbm_wrapper.predict(df), dtype=float)

        if self.feature_cols is not None:
            cols = [c for c in self.feature_cols if c in df.columns]
            X = df[cols].copy()
        else:
            X = df.copy()

        # Align category dtypes if model is LightGBM
        for c in X.columns:
            if X[c].dtype == object:
                X[c] = X[c].astype("category")

        preds = self.model.predict(X)
        return np.asarray(preds, dtype=float)

    def explain_instance_dice(
        self,
        instance: Union[pd.Series, pd.DataFrame],
        total_cfs: int = 3,
        desired_range: Tuple[float, float] = (0.0, 120.0),
        features_to_vary: Optional[List[str]] = None,
        permitted_range: Optional[Dict[str, List[float]]] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Generate counterfactuals for a single instance using DiCE.

        Parameters
        ----------
        instance : pd.Series or pd.DataFrame
            Query instance with severe delay.
        total_cfs : int
            Number of diverse counterfactuals to produce.
        desired_range : tuple
            Target delay interval in seconds [min_delay, max_delay] (default: 0 to 120s on-time).
        features_to_vary : List[str], optional
            Features permitted to mutate.
        permitted_range : Dict[str, List[float]], optional
            Upper and lower bounds for mutated features.

        Returns
        -------
        pd.DataFrame or None
            Counterfactual scenarios, or None if DiCE search failed.
        """
        if self.dice_exp is None:
            return None

        query_df = instance.to_frame().T if isinstance(instance, pd.Series) else instance.copy()
        query_df = query_df[[c for c in self.feature_cols if c in query_df.columns]].copy()
        for c in query_df.columns:
            if (
                query_df[c].dtype == bool
                or str(query_df[c].dtype) in ("bool", "boolean")
                or np.issubdtype(query_df[c].dtype, np.number)
            ):
                query_df[c] = query_df[c].astype(float)

        vary_feats = features_to_vary or [
            f for f in self.ACTIONABLE_FEATURES if f in query_df.columns
        ]

        try:
            cf_exp = self.dice_exp.generate_counterfactuals(
                query_df,
                total_CFs=total_cfs,
                desired_range=list(desired_range),
                features_to_vary=vary_feats,
                permitted_range=permitted_range,
            )
            cf_df = cf_exp.cf_examples_list[0].final_cfs_df
            if cf_df is not None and len(cf_df) > 0:
                return cf_df
        except Exception as e:
            logger.debug(f"DiCE counterfactual generation exception: {e}")

        return None

    def generate_actionable_interventions(
        self,
        instance: Union[pd.Series, pd.DataFrame],
        target_on_time_threshold: float = 120.0,
    ) -> Dict[str, Any]:
        """
        Generate rule-based ceteris-paribus sensitivity scenarios for a delayed instance.

        Strictly separates genuine ML model prediction changes (delta_t_run or arrival_delay_seconds)
        from any exogenous upstream holding assumption, preserves true signed savings (no clamping
        of negative/worsened shifts to 0.0), evaluates the joint scenario on a single consistent
        feature vector (no mixed-world min()), and marks dedicated ROW upgrades as applicable ONLY
        for mixed-traffic buses (is_dedicated_right_of_way == 0 and is_tram == 0).
        """
        row = instance.iloc[0] if isinstance(instance, pd.DataFrame) else instance.copy()
        base_df = pd.DataFrame([row])
        current_pred = float(self.predict(base_df)[0])

        orig_prev_delay = float(row.get("prev_stop_delay", 0.0))
        if np.isnan(orig_prev_delay):
            orig_prev_delay = 0.0
        is_level = self.target_col == "arrival_delay_seconds"
        orig_arrival_delay = current_pred if is_level else (orig_prev_delay + current_pred)
        observed_arrival = float(row.get("arrival_delay_seconds", orig_arrival_delay))

        orig_row_val = float(row.get("is_dedicated_right_of_way", 0.0))
        is_tram_row = float(row.get("is_tram", 0.0)) == 1.0
        row_upgrade_applicable = (orig_row_val == 0.0) and (not is_tram_row)

        results: Dict[str, Any] = {
            "methodology": "rule_based_ceteris_paribus_sensitivity_analysis",
            "original_prediction": current_pred,
            "predicted_arrival_delay": orig_arrival_delay,
            "observed_arrival_delay": observed_arrival,
            "on_time_target": target_on_time_threshold,
            "is_currently_on_time": orig_arrival_delay <= target_on_time_threshold,
            "scenarios": {},
        }

        # 1. Policy: Dedicated Right-of-Way Upgrade (strictly applicable to ROW==0 buses only)
        scen_row = base_df.copy()
        if "is_dedicated_right_of_way" in scen_row.columns:
            if row_upgrade_applicable:
                scen_row["is_dedicated_right_of_way"] = 1.0
                pred_row = float(self.predict(scen_row)[0])
                pred_arr_row = pred_row if is_level else (orig_prev_delay + pred_row)
                signed_sav_row = float(current_pred - pred_row)
            else:
                pred_row = current_pred
                pred_arr_row = orig_arrival_delay
                signed_sav_row = float("nan")
            results["scenarios"]["dedicated_row_upgrade"] = {
                "name": "Dedicated Transit Right-of-Way (Bus-Only)",
                "applicable": row_upgrade_applicable,
                "predicted_delay": pred_row,
                "predicted_arrival_delay": pred_arr_row,
                "delay_savings": signed_sav_row,
                "achieves_on_time": pred_arr_row <= target_on_time_threshold,
                "mutations": {
                    "is_dedicated_right_of_way": {
                        "from": orig_row_val,
                        "to": 1.0 if row_upgrade_applicable else orig_row_val,
                    }
                },
            }

        # 2. Policy: Headway Regularization (Zero Dispatch Deviation)
        scen_hw = base_df.copy()
        if "headway_deviation" in scen_hw.columns:
            raw_hw = row.get("headway_deviation", np.nan)
            has_hw = pd.notna(raw_hw)
            orig_hw = float(raw_hw) if has_hw else float("nan")
            if has_hw:
                scen_hw["headway_deviation"] = 0.0
                pred_hw = float(self.predict(scen_hw)[0])
                target_hw = 0.0
            else:
                pred_hw = current_pred
                target_hw = float("nan")
            pred_arr_hw = pred_hw if is_level else (orig_prev_delay + pred_hw)
            results["scenarios"]["headway_regularization"] = {
                "name": "Dynamic Headway Regularization (Zero Deviation)",
                "applicable": bool(has_hw),
                "predicted_delay": pred_hw,
                "predicted_arrival_delay": pred_arr_hw,
                "delay_savings": float(current_pred - pred_hw),
                "achieves_on_time": pred_arr_hw <= target_on_time_threshold,
                "mutations": {
                    "headway_deviation": {
                        "from": orig_hw,
                        "to": target_hw,
                    }
                },
            }

        # 3. Policy: Upstream Delay Absorption (Bounded Holding / Short-Turn Buffer)
        # Strictly separates ML single-link delta_t_run shift from the exogenous input subtraction
        scen_up = base_df.copy()
        exogenous_up_reduction = 0.0
        bounded_prev_delay = orig_prev_delay
        if "prev_stop_delay" in scen_up.columns:
            holding_buffer = 240.0  # 4-minute exogenous turnaround / reserve holding assumption
            bounded_prev_delay = (
                min(max(0.0, orig_prev_delay - holding_buffer), orig_prev_delay * 0.35)
                if orig_prev_delay > 0
                else orig_prev_delay
            )
            exogenous_up_reduction = max(0.0, orig_prev_delay - bounded_prev_delay)
            scen_up["prev_stop_delay"] = bounded_prev_delay
            pred_up = float(self.predict(scen_up)[0])
            pred_arr_up = pred_up if is_level else (bounded_prev_delay + pred_up)
            # Genuine ML model savings only (never inflates ML savings with hardcoded input subtraction)
            ml_savings_up = float(current_pred - pred_up)
            results["scenarios"]["upstream_delay_absorption"] = {
                "name": "Upstream Schedule Recovery / Bounded Holding",
                "applicable": bool(orig_prev_delay > 0),
                "predicted_delay": pred_up,
                "predicted_arrival_delay": pred_arr_up,
                "delay_savings": ml_savings_up,
                "exogenous_upstream_reduction_s": float(exogenous_up_reduction),
                "implied_total_arrival_reduction_s": float(orig_arrival_delay - pred_arr_up),
                "achieves_on_time": pred_arr_up <= target_on_time_threshold,
                "mutations": {"prev_stop_delay": {"from": orig_prev_delay, "to": bounded_prev_delay}},
            }

        # 4. Policy: Transit Signal Priority (TSP Green Wave)
        scen_tsp = base_df.copy()
        if "signalized_intersection_count" in scen_tsp.columns:
            orig_sig = float(row.get("signalized_intersection_count", 0.0))
            tsp_sig = max(0.0, orig_sig - 2.0)  # TSP green wave mitigates up to 2 stop signals
            scen_tsp["signalized_intersection_count"] = tsp_sig
            pred_tsp = float(self.predict(scen_tsp)[0])
            pred_arr_tsp = pred_tsp if is_level else (orig_prev_delay + pred_tsp)
            results["scenarios"]["transit_signal_priority"] = {
                "name": "Transit Signal Priority (TSP Green Wave)",
                "applicable": bool(orig_sig > 0),
                "predicted_delay": pred_tsp,
                "predicted_arrival_delay": pred_arr_tsp,
                "delay_savings": float(current_pred - pred_tsp),
                "achieves_on_time": pred_arr_tsp <= target_on_time_threshold,
                "mutations": {
                    "signalized_intersection_count": {
                        "from": orig_sig,
                        "to": tsp_sig,
                    }
                },
            }

        # 5. Policy: Consistent Joint Multimodal Perturbation (single consistent feature vector; no min())
        scen_joint = base_df.copy()
        joint_mutations = {}
        if "is_dedicated_right_of_way" in scen_joint.columns and row_upgrade_applicable:
            scen_joint["is_dedicated_right_of_way"] = 1.0
            joint_mutations["is_dedicated_right_of_way"] = {"from": orig_row_val, "to": 1.0}
        if "headway_deviation" in scen_joint.columns and pd.notna(row.get("headway_deviation", np.nan)):
            scen_joint["headway_deviation"] = 0.0
            joint_mutations["headway_deviation"] = {
                "from": float(row.get("headway_deviation", 0.0)),
                "to": 0.0,
            }
        if "prev_stop_delay" in scen_joint.columns:
            scen_joint["prev_stop_delay"] = bounded_prev_delay
            joint_mutations["prev_stop_delay"] = {"from": orig_prev_delay, "to": bounded_prev_delay}
        if "signalized_intersection_count" in scen_joint.columns:
            orig_sig = float(row.get("signalized_intersection_count", 0.0))
            tsp_sig = max(0.0, orig_sig - 2.0)
            scen_joint["signalized_intersection_count"] = tsp_sig
            joint_mutations["signalized_intersection_count"] = {"from": orig_sig, "to": tsp_sig}

        pred_joint = float(self.predict(scen_joint)[0])
        pred_arr_joint = pred_joint if is_level else (bounded_prev_delay + pred_joint)
        results["scenarios"]["joint_multimodal_remedy"] = {
            "name": "Joint Multimodal Operational & Infrastructure Perturbation",
            "applicable": True,
            "predicted_delay": pred_joint,
            "predicted_arrival_delay": pred_arr_joint,
            "delay_savings": float(current_pred - pred_joint),
            "exogenous_upstream_reduction_s": float(exogenous_up_reduction),
            "implied_total_arrival_reduction_s": float(orig_arrival_delay - pred_arr_joint),
            "achieves_on_time": pred_arr_joint <= target_on_time_threshold,
            "mutations": joint_mutations,
        }

        # Determine most effective single physical/dispatch intervention (ignoring NaN non-applicable)
        single_scenarios = [
            k
            for k in ["headway_regularization", "dedicated_row_upgrade", "transit_signal_priority"]
            if k in results["scenarios"]
            and results["scenarios"][k].get("applicable", True)
            and np.isfinite(results["scenarios"][k]["delay_savings"])
        ]
        if single_scenarios:
            best_single = max(
                single_scenarios, key=lambda k: results["scenarios"][k]["delay_savings"]
            )
            results["most_effective_single_lever"] = best_single
            results["max_single_delay_savings"] = results["scenarios"][best_single]["delay_savings"]

        return results

    def run_severe_delay_batch_diagnostics(
        self,
        df: pd.DataFrame,
        delay_threshold: float = 300.0,
        max_samples: int = 50,
        target_on_time: float = 120.0,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Run counterfactual policy diagnostics over severe delay incidents.

        Parameters
        ----------
        df : pd.DataFrame
            Validation or test set containing transit records.
        delay_threshold : float
            Threshold identifying severe delay incidents (default 300s = 5 minutes).
        max_samples : int
            Maximum severe delay cases to evaluate.
        target_on_time : float
            Delay ceiling defining on-time transit arrival (default 120s = 2 minutes).

        Returns
        -------
        Tuple[pd.DataFrame, Dict[str, Any]]
            Per-sample scenario results dataframe and aggregate policy impact metrics.
        """
        filter_col = (
            "arrival_delay_seconds" if "arrival_delay_seconds" in df.columns else self.target_col
        )
        severe_df = df[df[filter_col] >= delay_threshold].copy()
        if (
            self.target_col == "delta_t_run"
            and "prev_stop_delay" in severe_df.columns
            and "delta_t_run" in severe_df.columns
        ):
            compounded = severe_df[
                (severe_df["prev_stop_delay"] >= 180.0) & (severe_df["delta_t_run"] > 0.0)
            ]
            if len(compounded) >= min(10, max_samples):
                severe_df = compounded.copy()

        if len(severe_df) == 0:
            logger.warning(
                f"No records found with {filter_col} >= {delay_threshold}s. Subsampling top delays."
            )
            severe_df = df.sort_values(by=filter_col, ascending=False).head(max_samples).copy()
        elif len(severe_df) > max_samples:
            # Prefer actionable severe delays (300s to 900s) sampled across diverse routes
            moderate_severe = severe_df[severe_df[filter_col] <= 900.0]
            if len(moderate_severe) >= max_samples:
                severe_df = moderate_severe.sample(n=max_samples, random_state=42).sort_values(
                    by=filter_col, ascending=False
                ).copy()
            else:
                severe_df = severe_df.sample(n=max_samples, random_state=42).sort_values(
                    by=filter_col, ascending=False
                ).copy()

        logger.info(
            f"Evaluating counterfactual diagnostics across {len(severe_df)} severe delay incidents..."
        )

        records = []
        for _idx, row in severe_df.iterrows():
            diag = self.generate_actionable_interventions(
                row, target_on_time_threshold=target_on_time
            )
            rec = {
                "route_id": str(row.get("route_id", "unknown")),
                "observed_delay": float(row.get(filter_col, 0.0)),
                "predicted_delay": diag["original_prediction"],
                "predicted_arrival_delay": diag["predicted_arrival_delay"],
                "most_effective_single_lever": diag.get("most_effective_single_lever", "none"),
                "max_single_savings": diag.get("max_single_delay_savings", 0.0),
            }
            for k, sc in diag["scenarios"].items():
                rec[f"{k}_applicable"] = bool(sc.get("applicable", True))
                rec[f"{k}_pred"] = sc["predicted_delay"]
                rec[f"{k}_arrival_pred"] = sc["predicted_arrival_delay"]
                rec[f"{k}_savings"] = sc["delay_savings"]
                rec[f"{k}_on_time"] = sc["achieves_on_time"]
                if "exogenous_upstream_reduction_s" in sc:
                    rec[f"{k}_exogenous_upstream_reduction_s"] = sc["exogenous_upstream_reduction_s"]
            records.append(rec)

        results_df = pd.DataFrame(records)

        # Aggregate summary statistics (strictly over applicable rows; honest signed savings + pct_worsened)
        policy_keys = [
            "dedicated_row_upgrade",
            "headway_regularization",
            "upstream_delay_absorption",
            "transit_signal_priority",
            "joint_multimodal_remedy",
        ]

        def _policy_series(key: str, suffix: str) -> pd.Series:
            col = f"{key}_{suffix}"
            if col not in results_df.columns:
                return pd.Series(dtype=float)
            app_col = f"{key}_applicable"
            if key == "dedicated_row_upgrade" and app_col in results_df.columns:
                sub = results_df.loc[results_df[app_col] == True, col]
            else:
                sub = results_df[col]
            return pd.to_numeric(sub, errors="coerce").dropna()

        on_time_rates: Dict[str, float] = {}
        mean_savings: Dict[str, float] = {}
        median_savings: Dict[str, float] = {}
        pct_worsened: Dict[str, float] = {}

        for key in policy_keys:
            s_sav = _policy_series(key, "savings")
            mean_savings[key] = float(s_sav.mean()) if len(s_sav) > 0 else 0.0
            median_savings[key] = float(s_sav.median()) if len(s_sav) > 0 else 0.0
            pct_worsened[key] = float((s_sav < -1e-9).mean()) if len(s_sav) > 0 else 0.0

            on_col = f"{key}_on_time"
            app_col = f"{key}_applicable"
            if on_col in results_df.columns:
                if key == "dedicated_row_upgrade" and app_col in results_df.columns:
                    sub_on = results_df.loc[results_df[app_col] == True, on_col]
                else:
                    sub_on = results_df[on_col]
                on_time_rates[key] = float(sub_on.mean()) if len(sub_on) > 0 else 0.0
            else:
                on_time_rates[key] = 0.0

        row_app_count = (
            int(results_df["dedicated_row_upgrade_applicable"].sum())
            if "dedicated_row_upgrade_applicable" in results_df.columns
            else 0
        )
        exog_up_col = "upstream_delay_absorption_exogenous_upstream_reduction_s"
        mean_exog_up = (
            float(results_df[exog_up_col].mean()) if exog_up_col in results_df.columns else 0.0
        )

        n = len(results_df)
        summary = {
            "methodology": "rule_based_ceteris_paribus_sensitivity_analysis",
            "target_col": self.target_col,
            "total_incidents_analyzed": n,
            "dedicated_row_applicable_incidents": row_app_count,
            "mean_observed_delay": float(results_df["observed_delay"].mean()),
            "mean_predicted_delay": float(results_df["predicted_delay"].mean()),
            "mean_predicted_arrival_delay": float(results_df["predicted_arrival_delay"].mean()),
            "mean_exogenous_upstream_reduction_seconds": mean_exog_up,
            "on_time_recovery_rates": on_time_rates,
            "mean_delay_reduction_seconds": mean_savings,
            "median_delay_reduction_seconds": median_savings,
            "pct_worsened": pct_worsened,
        }

        return results_df, summary

    def plot_counterfactual_case_study(
        self,
        instance_dict: Dict[str, Any],
        output_path: str = "reports/figures/xai/counterfactual_case_study.png",
        title: Optional[str] = None,
    ) -> str:
        """
        Plot bar chart comparing predicted arrival delay under various policy interventions for a single case.
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        orig_delay = instance_dict.get(
            "predicted_arrival_delay", instance_dict["original_prediction"]
        )
        target = instance_dict["on_time_target"]

        labels = ["Baseline (Status Quo)"]
        values = [orig_delay]
        colors = ["#d9534f"]

        scenario_colors = {
            "dedicated_row_upgrade": "#0275d8",
            "headway_regularization": "#5bc0de",
            "upstream_delay_absorption": "#f0ad4e",
            "transit_signal_priority": "#9b59b6",
            "joint_multimodal_remedy": "#5cb85c",
        }

        for k, sc in instance_dict["scenarios"].items():
            labels.append(sc["name"])
            values.append(sc.get("predicted_arrival_delay", sc["predicted_delay"]))
            colors.append(scenario_colors.get(k, "#6c757d"))

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(labels, values, color=colors, edgecolor="black", alpha=0.85, height=0.55)
        ax.axvline(
            target,
            color="green",
            linestyle="--",
            linewidth=2.0,
            label=f"On-Time Threshold ({target:.0f}s)",
        )
        ax.set_xlabel("Predicted Arrival Delay at Stop (seconds)", fontsize=12, fontweight="bold")
        ax.set_title(
            title or "Rule-Based Ceteris-Paribus Sensitivity for Severe Transit Delay",
            fontsize=13,
            fontweight="bold",
            pad=14,
        )
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        ax.legend(loc="lower right", fontsize=11)
        ax.invert_yaxis()

        # Add value labels (showing true signed delta, including worsening shifts)
        for bar, val in zip(bars, values, strict=False):
            delta = val - orig_delay
            diff_text = f" ({delta:+.1f}s)" if abs(delta) > 0.05 else ""
            ax.text(
                val + 5,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}s{diff_text}",
                va="center",
                ha="left",
                fontsize=10,
                fontweight="bold",
            )

        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()
        logger.info(f"Counterfactual case study saved to {output_path}")
        return output_path

    def plot_policy_remedy_summary(
        self,
        summary_dict: Dict[str, Any],
        output_path: str = "reports/figures/xai/counterfactual_policy_impact.png",
    ) -> str:
        """
        Plot comparative bar chart comparing mean delay reduction and on-time recovery rates across policies.
        """
        return plot_counterfactual_policy_summary(summary_dict, output_path)


def run_counterfactual_pipeline(
    feature_mart_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    tables_dir: Optional[str] = None,
    sample_size: int = 50000,
    sampling_strategy: str = "stratified",
    objective: str = "huber",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute end-to-end Counterfactual Diagnostics workflow."""
    from src.fusion.sampling import load_feature_mart_sample
    from src.models.gbm import GradientBoostingBenchmark
    from src.models.validation import PurgedTemporalBlockSplitter
    from src.pipeline.ranges import build_date_filter_clause

    mart_path_str = feature_mart_path or paths.get_feature_mart_str()
    out_dir_str = output_dir or str(paths.figures_xai)
    tbl_dir_str = tables_dir or str(paths.tables_dir / "xai")
    os.makedirs(out_dir_str, exist_ok=True)
    os.makedirs(tbl_dir_str, exist_ok=True)

    date_where = ""
    if start_date or end_date:
        date_where = build_date_filter_clause(
            "arrival_ts", start_date=start_date, end_date=end_date
        )

    logger.info(
        f"Loading {sample_size:,} observations ({sampling_strategy}) from {mart_path_str} for counterfactual diagnostics..."
    )
    sample_df = load_feature_mart_sample(
        mart_path=mart_path_str,
        sample_size=sample_size,
        strategy=sampling_strategy,
        date_where_sql=date_where,
        seed=42,
    )

    if "is_terminal_stop" in sample_df.columns:
        sample_df = sample_df[sample_df["is_terminal_stop"] == False].copy()
    elif "trip_progress" in sample_df.columns:
        sample_df = sample_df[sample_df["trip_progress"] < 0.99].copy()

    target_col = "delta_t_run" if "delta_t_run" in sample_df.columns else "arrival_delay_seconds"
    valid_features = [c for c in features.benchmark_features if c in sample_df.columns]

    splitter = PurgedTemporalBlockSplitter(embargo_minutes=30.0, purge_trips=True)
    train_df, val_df, test_df = splitter.split(sample_df, train_ratio=0.6, val_ratio=0.2)

    logger.info(f"Training reference LightGBM regressor (objective={objective}) for counterfactual diagnostics...")
    gbm = GradientBoostingBenchmark(target_col=target_col, model_type="lightgbm", objective=objective)
    gbm.train(train_df, val_df, valid_features, n_estimators=200, learning_rate=0.05)

    cf_engine = CounterfactualDiagnostics(gbm, valid_features, target_col=target_col)
    cf_engine.setup_dice(train_df.head(2000), method="kdtree")

    # Evaluate batch diagnostics on severe delays
    batch_df, summary = cf_engine.run_severe_delay_batch_diagnostics(
        test_df,
        delay_threshold=300.0,
        max_samples=50,
        target_on_time=120.0,
    )

    # Case study plot on a representative severe delay incident (300s - 480s arrival delay, positive link delay)
    arr_col = "arrival_delay_seconds" if "arrival_delay_seconds" in test_df.columns else target_col
    cand_case = test_df[(test_df[arr_col] >= 300.0) & (test_df[arr_col] <= 480.0)]
    if target_col == "delta_t_run" and "delta_t_run" in cand_case.columns:
        pos_run = cand_case[cand_case["delta_t_run"] > 15.0]
        if "prev_stop_delay" in pos_run.columns:
            comp_run = pos_run[pos_run["prev_stop_delay"] >= 240.0]
            if not comp_run.empty:
                pos_run = comp_run
        if not pos_run.empty:
            cand_case = pos_run
    if not cand_case.empty and "is_dedicated_right_of_way" in cand_case.columns:
        mixed_cand = cand_case[cand_case["is_dedicated_right_of_way"] == 0]
        if not mixed_cand.empty:
            cand_case = mixed_cand
    if not cand_case.empty:
        try:
            cand_preds = pd.Series(cf_engine.predict(cand_case), index=cand_case.index)
            worst_idx = cand_preds.idxmax()
        except Exception:
            worst_idx = cand_case[target_col].idxmax()
    else:
        worst_idx = test_df[target_col].idxmax()
    worst_instance = test_df.loc[worst_idx]
    dice_range = (-60.0, 0.0) if target_col == "delta_t_run" else (0.0, 120.0)
    dice_cfs = cf_engine.explain_instance_dice(worst_instance, total_cfs=3, desired_range=dice_range)
    summary["dice_case_study_counterfactuals_found"] = int(len(dice_cfs)) if dice_cfs is not None else 0

    # Save summary tables
    summary_csv = os.path.join(tbl_dir_str, "counterfactual_summary.csv")
    batch_df.to_csv(summary_csv, index=False)
    summary_json = os.path.join(tbl_dir_str, "counterfactual_policy_metrics.json")
    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    case_diag = cf_engine.generate_actionable_interventions(
        worst_instance, target_on_time_threshold=120.0
    )

    case_plot = os.path.join(out_dir_str, "counterfactual_case_study.png")
    obs_arr_val = float(worst_instance.get(arr_col, worst_instance[target_col]))
    cf_engine.plot_counterfactual_case_study(
        case_diag,
        output_path=case_plot,
        title=f"Route {worst_instance.get('route_id', 'Unknown')} Incident (Observed Delay: {obs_arr_val:.0f}s, Δt_run: {worst_instance[target_col]:+.0f}s)",
    )

    policy_plot = os.path.join(out_dir_str, "counterfactual_policy_impact.png")
    cf_engine.plot_policy_remedy_summary(summary, output_path=policy_plot)

    return {
        "summary": summary,
        "batch_records": len(batch_df),
        "case_plot": case_plot,
        "policy_plot": policy_plot,
        "summary_csv": summary_csv,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_counterfactual_pipeline()
