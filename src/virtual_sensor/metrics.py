"""Regression metrics for virtual sensor evaluation."""
from __future__ import annotations
import numpy as np
from typing import Dict, Tuple


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list = None,
) -> Dict[str, float]:
    """
    Compute regression metrics per target.

    Returns: MAE, RMSE, MAPE, R² for each target.
    """
    n_targets = y_true.shape[1] if y_true.ndim > 1 else 1
    if y_true.ndim == 1:
        y_true = y_true[:, None]
        y_pred = y_pred[:, None]

    if target_names is None:
        target_names = [f"target_{i}" for i in range(n_targets)]

    metrics = {}
    for i, name in enumerate(target_names):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        mae = float(np.mean(np.abs(yt - yp)))
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - yt.mean()) ** 2)
        r2 = float(1 - ss_res / max(ss_tot, 1e-10))
        mape = float(np.mean(np.abs((yt - yp) / np.maximum(np.abs(yt), 1e-8)))) * 100
        metrics[name] = {"MAE": mae, "RMSE": rmse, "MAPE_%": mape, "R2": r2}

    return metrics


def prediction_interval(
    y_pred: np.ndarray, residuals: np.ndarray, confidence: float = 0.95
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Non-parametric prediction interval from empirical residual distribution.
    """
    alpha = 1 - confidence
    lower_q = np.quantile(residuals, alpha / 2, axis=0)
    upper_q = np.quantile(residuals, 1 - alpha / 2, axis=0)
    return y_pred + lower_q, y_pred + upper_q
