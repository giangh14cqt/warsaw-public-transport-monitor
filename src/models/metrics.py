"""
Standardized Evaluation Metrics Harness for Transit Delay Prediction Models.
Computes robust, industry-standard regression metrics:
- MAE: Mean Absolute Error (seconds)
- RMSE: Root Mean Squared Error (seconds)
- R²: Coefficient of Determination
- WAPE: Weighted Absolute Percentage Error (%)
- MedAE: Median Absolute Error (seconds)
- MaxAE: Maximum Absolute Error (seconds)
- Pearson R: Pearson correlation coefficient between actual and predicted delays
"""

import logging
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _weighted_quantile(values: np.ndarray, q: float, weights: np.ndarray) -> float:
    """Compute exact weighted quantile for 1D array with positive weights."""
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    total_w = cum_w[-1]
    if total_w <= 0:
        return float(np.quantile(values, q))
    target = q * total_w
    idx = int(np.searchsorted(cum_w, target, side="left"))
    idx = min(max(idx, 0), len(v_sorted) - 1)
    return float(v_sorted[idx])


def compute_regression_metrics(
    y_true: Union[np.ndarray, pd.Series, list],
    y_pred: Union[np.ndarray, pd.Series, list],
    prefix: str = "",
    sample_weight: Optional[Union[np.ndarray, pd.Series, list]] = None,
) -> Dict[str, float]:
    """
    Compute standardized regression evaluation metrics with optional IPS sample weighting.

    Parameters
    ----------
    y_true : array-like
        Ground truth transit delay targets.
    y_pred : array-like
        Model predicted delay targets.
    prefix : str, optional
        Optional prefix for metric dict keys (e.g., 'val_' or 'test_').
    sample_weight : array-like, optional
        Optional observation weights (e.g., inverse_sampling_weight). When provided and
        non-uniform, all metrics (MAE, RMSE, R², WAPE, MedAE, P95, Pearson R) are weighted.

    Returns
    -------
    Dict[str, float]
        Dictionary of standardized regression metrics:
        - {prefix}mae: Mean Absolute Error (seconds)
        - {prefix}rmse: Root Mean Squared Error (seconds)
        - {prefix}r2: R-squared coefficient of determination
        - {prefix}wape: Weighted Absolute Percentage Error (%)
        - {prefix}medae: Median Absolute Error (seconds)
        - {prefix}p95_error: 95th Percentile Absolute Error (seconds)
        - {prefix}max_error: Maximum Absolute Error (seconds)
        - {prefix}pearson_r: Pearson correlation coefficient
    """
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()

    empty_res = {
        f"{prefix}mae": 0.0,
        f"{prefix}rmse": 0.0,
        f"{prefix}r2": 0.0,
        f"{prefix}wape": 0.0,
        f"{prefix}medae": 0.0,
        f"{prefix}p95_error": 0.0,
        f"{prefix}max_error": 0.0,
        f"{prefix}pearson_r": 0.0,
    }

    if len(y_t) == 0 or len(y_p) == 0:
        return empty_res

    if len(y_t) != len(y_p):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_t)} vs len(y_pred)={len(y_p)}")

    w = None
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float64).ravel()
        if len(w) != len(y_t):
            raise ValueError(f"Length mismatch: len(sample_weight)={len(w)} vs len(y_true)={len(y_t)}")

    # Filter out NaNs / Infs (and non-positive weights if provided)
    valid_mask = np.isfinite(y_t) & np.isfinite(y_p)
    if w is not None:
        valid_mask = valid_mask & np.isfinite(w) & (w > 0.0)
    if not np.all(valid_mask):
        n_dropped = int(np.sum(~valid_mask))
        logger.warning(f"Dropping {n_dropped} non-finite entries from metric calculation")
        y_t = y_t[valid_mask]
        y_p = y_p[valid_mask]
        if w is not None:
            w = w[valid_mask]

    if len(y_t) == 0:
        return empty_res

    use_weights = w is not None and not np.allclose(w, w[0], rtol=1e-7, atol=1e-9)

    errors = y_p - y_t
    abs_errors = np.abs(errors)
    max_error = float(np.max(abs_errors))

    if use_weights and w is not None:
        w_sum = float(np.sum(w))
        mae = float(np.sum(w * abs_errors) / w_sum)
        rmse = float(np.sqrt(np.sum(w * (errors**2)) / w_sum))
        medae = _weighted_quantile(abs_errors, 0.5, w)
        p95_error = _weighted_quantile(abs_errors, 0.95, w)

        y_mean = float(np.sum(w * y_t) / w_sum)
        ss_tot = float(np.sum(w * ((y_t - y_mean) ** 2)))
        ss_res = float(np.sum(w * (errors**2)))
        if ss_tot > 1e-9:
            r2 = float(1.0 - (ss_res / ss_tot))
        else:
            r2 = 1.0 if ss_res < 1e-9 else 0.0

        denom_wape = float(np.sum(w * np.abs(y_t)))
        if denom_wape > 1e-9:
            wape = float((np.sum(w * abs_errors) / denom_wape) * 100.0)
        else:
            wape = 0.0 if np.sum(w * abs_errors) < 1e-9 else 100.0

        p_mean = float(np.sum(w * y_p) / w_sum)
        var_t = float(np.sum(w * ((y_t - y_mean) ** 2)) / w_sum)
        var_p = float(np.sum(w * ((y_p - p_mean) ** 2)) / w_sum)
        if var_t > 1e-18 and var_p > 1e-18:
            cov_tp = float(np.sum(w * (y_t - y_mean) * (y_p - p_mean)) / w_sum)
            pearson_r = float(np.clip(cov_tp / np.sqrt(var_t * var_p), -1.0, 1.0))
        else:
            pearson_r = 0.0
    else:
        mae = float(np.mean(abs_errors))
        rmse = float(np.sqrt(np.mean(errors**2)))
        medae = float(np.median(abs_errors))
        p95_error = float(np.percentile(abs_errors, 95))

        ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
        ss_res = float(np.sum(errors**2))
        if ss_tot > 1e-9:
            r2 = float(1.0 - (ss_res / ss_tot))
        else:
            r2 = 1.0 if ss_res < 1e-9 else 0.0

        denom_wape = float(np.sum(np.abs(y_t)))
        if denom_wape > 1e-9:
            wape = float((np.sum(abs_errors) / denom_wape) * 100.0)
        else:
            wape = 0.0 if np.sum(abs_errors) < 1e-9 else 100.0

        std_t = float(np.std(y_t))
        std_p = float(np.std(y_p))
        if std_t > 1e-9 and std_p > 1e-9:
            corr_matrix = np.corrcoef(y_t, y_p)
            pearson_r = float(corr_matrix[0, 1])
        else:
            pearson_r = 0.0

    return {
        f"{prefix}mae": round(mae, 4),
        f"{prefix}rmse": round(rmse, 4),
        f"{prefix}r2": round(r2, 4),
        f"{prefix}wape": round(wape, 4),
        f"{prefix}medae": round(medae, 4),
        f"{prefix}p95_error": round(p95_error, 4),
        f"{prefix}max_error": round(max_error, 4),
        f"{prefix}pearson_r": round(pearson_r, 4),
    }


def format_metrics_table(metrics: Dict[str, float], model_name: str = "") -> str:
    """Format evaluation metrics as an ASCII string table."""
    header = (
        f"=== Benchmark Performance: {model_name} ==="
        if model_name
        else "=== Benchmark Performance ==="
    )
    lines = [header]
    for k, v in metrics.items():
        if "wape" in k:
            lines.append(f"  {k:15s}: {v:8.2f}%")
        elif "r2" in k or "pearson_r" in k:
            lines.append(f"  {k:15s}: {v:8.4f}")
        else:
            lines.append(f"  {k:15s}: {v:8.2f} s")
    return "\n".join(lines)


def compare_models_table(models_metrics: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Convert a dictionary of model metrics into a comparison DataFrame.

    Parameters
    ----------
    models_metrics : Dict[str, Dict[str, float]]
        e.g., {"TWFE": {"mae": 32.1, ...}, "LightGBM": {"mae": 18.4, ...}}
    """
    records = []
    for model_name, metrics in models_metrics.items():
        row = {"model": model_name}
        row.update(metrics)
        records.append(row)
    df = pd.DataFrame(records)
    if "model" in df.columns:
        df = df.set_index("model")
    return df
