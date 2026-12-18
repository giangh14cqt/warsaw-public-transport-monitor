"""
Unit tests for TreeSHAP Global and Local Feature Attribution Diagnostics.
Validates:
- TreeSHAP explainer initialization and explanation calculation.
- Global mean absolute SHAP rankings and relative importance.
- Policy domain feature group attribution.
- Beeswarm summary plot generation and file export.
- Local waterfall plot generation for individual delay spikes.
- Extreme delay anomaly detection.
"""

import os
import unittest

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.visualization.plots import plot_shap_cohort_group_comparison
from src.xai.shap_explainer import TreeSHAPExplainer


class TestXAIShap(unittest.TestCase):
    """Test suite for TreeSHAPExplainer."""

    def setUp(self):
        """Train a lightweight tree model on synthetic non-linear delay data."""
        np.random.seed(42)
        n = 300
        x_prop = np.random.exponential(15, n)  # Prior delay propagation
        x_signals = np.random.poisson(3, n)  # Signal density
        x_length = np.random.uniform(200, 800, n)  # Segment length
        x_precip = np.random.choice([0.0, 1.5, 5.0], n)  # Rain

        # Synthetic ground truth
        y = (
            0.8 * x_prop
            + 2.5 * x_signals
            + 0.02 * x_length
            + 4.0 * x_precip
            + np.random.normal(0, 2, n)
        )

        self.df = pd.DataFrame(
            {
                "prev_stop_delay": x_prop,
                "signalized_intersection_count": x_signals,
                "segment_length_meters": x_length,
                "precipitation_mm": x_precip,
                "delta_t_run": y,
            }
        )
        self.features = [
            "prev_stop_delay",
            "signalized_intersection_count",
            "segment_length_meters",
            "precipitation_mm",
        ]

        self.model = lgb.LGBMRegressor(
            n_estimators=30, learning_rate=0.1, random_state=42, verbosity=-1
        )
        self.model.fit(self.df[self.features], self.df["delta_t_run"])
        self.output_dir = "reports/figures/xai_test"
        os.makedirs(self.output_dir, exist_ok=True)

    def tearDown(self):
        """Clean up test artifacts."""
        if os.path.exists(self.output_dir):
            import shutil

            shutil.rmtree(self.output_dir, ignore_errors=True)

    def test_explain_and_global_rankings(self):
        """Verify explain() computes valid SHAP values and mean absolute rankings."""
        explainer = TreeSHAPExplainer(self.model, self.features)
        exp = explainer.explain(self.df[self.features], max_samples=100)

        self.assertIsNotNone(exp)
        self.assertEqual(len(exp), 100)
        self.assertEqual(exp.values.shape[1], len(self.features))

        # Check mean absolute SHAP table
        rankings = explainer.get_mean_absolute_shap()
        self.assertEqual(len(rankings), len(self.features))
        self.assertIn("mean_abs_shap", rankings.columns)
        self.assertIn("relative_impact_pct", rankings.columns)
        self.assertAlmostEqual(rankings["relative_impact_pct"].sum(), 100.0, places=2)

    def test_feature_group_attribution(self):
        """Verify grouping SHAP values by policy domains."""
        explainer = TreeSHAPExplainer(self.model, self.features)
        explainer.explain(self.df[self.features], max_samples=100)

        groups = explainer.get_feature_group_attribution()
        self.assertGreater(len(groups), 1)
        self.assertIn("group", groups.columns)
        self.assertAlmostEqual(groups["relative_impact_pct"].sum(), 100.0, places=2)

        precip_tiers = explainer.get_precipitation_intensity_attribution()
        self.assertEqual(len(precip_tiers), 4)
        self.assertIn("mean_abs_shap_precip_mm", precip_tiers.columns)
        self.assertIn("mean_abs_shap_rain_coalition", precip_tiers.columns)

    def test_beeswarm_plot_export(self):
        """Verify global beeswarm plot generates and saves to disk."""
        explainer = TreeSHAPExplainer(self.model, self.features)
        explainer.explain(self.df[self.features], max_samples=80)

        plot_path = os.path.join(self.output_dir, "test_beeswarm.png")
        saved_path = explainer.plot_summary(plot_path)

        self.assertEqual(saved_path, plot_path)
        self.assertTrue(os.path.exists(plot_path))
        self.assertGreater(os.path.getsize(plot_path), 5000)

    def test_waterfall_plot_and_extreme_diagnostics(self):
        """Verify local waterfall plot generation and extreme event diagnostics."""
        explainer = TreeSHAPExplainer(self.model, self.features)
        explainer.explain(self.df[self.features], max_samples=80)

        waterfall_path = os.path.join(self.output_dir, "test_waterfall.png")
        saved_path = explainer.plot_waterfall(0, waterfall_path)

        self.assertEqual(saved_path, waterfall_path)
        self.assertTrue(os.path.exists(waterfall_path))
        self.assertGreater(os.path.getsize(waterfall_path), 5000)

        # Test extreme delays diagnosis
        cases = explainer.diagnose_extreme_delays(
            self.df, self.output_dir, top_k=2, threshold_seconds=20.0
        )
        self.assertGreaterEqual(len(cases), 1)
        self.assertTrue(os.path.exists(cases[0]["plot_path"]))

    def test_coalesce_precipitation_lags(self):
        """Verify precip_lag_1h, precip_3h_cumulative, and freezing_rain_flag coalesce into precipitation_mm in XAI."""
        df_lags = self.df.copy()
        df_lags["precip_lag_1h"] = df_lags["precipitation_mm"] * 0.5
        df_lags["precip_3h_cumulative"] = df_lags["precipitation_mm"] * 2.0
        df_lags["freezing_rain_flag"] = (df_lags["precipitation_mm"] > 2.0).astype(float)
        feat_lags = self.features + ["precip_lag_1h", "precip_3h_cumulative", "freezing_rain_flag"]

        model_lags = lgb.LGBMRegressor(
            n_estimators=20, learning_rate=0.1, random_state=42, verbosity=-1
        )
        model_lags.fit(df_lags[feat_lags], df_lags["delta_t_run"])

        explainer = TreeSHAPExplainer(model_lags, feat_lags)
        exp = explainer.explain(df_lags[feat_lags], max_samples=50, coalesce_precipitation=True)

        self.assertNotIn("precip_lag_1h", explainer.X_explained.columns)
        self.assertNotIn("precip_3h_cumulative", explainer.X_explained.columns)
        self.assertNotIn("freezing_rain_flag", explainer.X_explained.columns)
        self.assertIn("precipitation_mm", explainer.X_explained.columns)
        self.assertEqual(exp.values.shape[1], len(self.features))
        self.assertLess(explainer.max_additivity_error, 1e-5)

    def test_cohort_beeswarm_title_and_comparison_plot(self):
        """Verify cohort-specific beeswarm title and cross-cohort group comparison chart."""
        explainer = TreeSHAPExplainer(self.model, self.features)
        explainer.explain(self.df[self.features], max_samples=50)

        beeswarm_path = os.path.join(self.output_dir, "shap_beeswarm_night_bus.png")
        saved = explainer.plot_summary(
            beeswarm_path, title="TreeSHAP Feature Attribution: Night Bus (N01-N95)"
        )
        self.assertEqual(saved, beeswarm_path)
        self.assertTrue(os.path.exists(beeswarm_path))

        grp_df = explainer.get_feature_group_attribution()
        cohort_dfs = []
        for c_name in ["pooled", "urban_tram", "urban_bus", "suburban_bus", "night_bus"]:
            c_grp = grp_df.copy()
            c_grp.insert(0, "cohort", c_name)
            cohort_dfs.append(c_grp)
        combined = pd.concat(cohort_dfs, ignore_index=True)

        cmp_path = os.path.join(self.output_dir, "shap_group_comparison_by_cohort.png")
        saved_cmp = plot_shap_cohort_group_comparison(combined, cmp_path)
        self.assertEqual(saved_cmp, cmp_path)
        self.assertTrue(os.path.exists(cmp_path))
        self.assertGreater(os.path.getsize(cmp_path), 5000)

    def test_true_coalition_group_attribution_and_ips_weights(self):
        """Verify grouped SHAP uses true coalition E[|sum phi_j|] and respects IPS weights."""
        explainer = TreeSHAPExplainer(self.model, self.features)
        # Synthetic canceling pair in same group: E[|phi_a + phi_b|] must be strictly < E[|phi_a|] + E[|phi_b|]
        explainer.X_explained = pd.DataFrame({"segment_length_meters": [1.0, 2.0], "actual_path_length_meters": [1.0, 2.0], "prev_stop_delay": [5.0, 10.0]})
        explainer.shap_values = np.array([[5.0, -4.0, 3.0], [-5.0, 4.0, 6.0]], dtype=float)
        explainer._sample_weights = np.array([1.0, 3.0], dtype=float)

        grp = explainer.get_feature_group_attribution().set_index("group")
        # Infrastructure Geometry coalition: |5 + (-4)| = 1.0 for both rows -> 1.0 (NOT 5 + 4 = 9.0!)
        self.assertAlmostEqual(grp.loc["Infrastructure Geometry", "mean_abs_shap"], 1.0, places=6)
        # Operational Delay Propagation weighted mean: (1*3 + 3*6) / 4 = 5.25
        self.assertAlmostEqual(grp.loc["Operational Delay Propagation", "mean_abs_shap"], 5.25, places=6)


if __name__ == "__main__":
    unittest.main()
