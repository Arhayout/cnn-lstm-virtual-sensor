"""
Production inference wrapper with calibrated uncertainty.
"""
from __future__ import annotations
import numpy as np
from typing import Dict, Optional, Tuple
from .metrics import prediction_interval


class VirtualSensorPredictor:
    """
    Production predictor: model + preprocessor + uncertainty estimation.

    Wraps the trained model for deployment. Handles:
    - Input preprocessing (normalization, windowing)
    - Batch inference
    - Confidence intervals via residual bootstrap
    - Anomaly detection (flag if input is out-of-distribution)
    """

    def __init__(self, model, preprocessor, trainer=None):
        self.model = model
        self.preprocessor = preprocessor
        self.trainer = trainer
        self._residuals: Optional[np.ndarray] = None
        self._ood_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def calibrate(self, X_val: np.ndarray, y_val_true: np.ndarray) -> "VirtualSensorPredictor":
        """Fit residuals on validation set for uncertainty calibration."""
        if self.trainer is not None:
            y_pred = self.trainer.predict(X_val)
        else:
            y_pred = self._raw_predict(X_val)
        y_true_raw = self.preprocessor.inverse_transform_targets(y_val_true)
        y_pred_raw = self.preprocessor.inverse_transform_targets(y_pred)
        self._residuals = y_true_raw - y_pred_raw
        # OOD bounds: [mean ± 4σ] for each input feature across validation
        feat_mean = X_val.mean(axis=(0, 1))
        feat_std = X_val.std(axis=(0, 1))
        self._ood_bounds = (feat_mean - 4 * feat_std, feat_mean + 4 * feat_std)
        return self

    def predict(
        self,
        X: np.ndarray,
        return_confidence: bool = False,
        confidence: float = 0.95,
    ) -> Dict:
        """
        Run inference.

        Parameters
        ----------
        X : np.ndarray of shape (batch, seq_len, n_features) — normalized windows
        return_confidence : bool — whether to return prediction intervals

        Returns
        -------
        dict with 'predictions' (denormalized), optionally 'lower', 'upper', 'ood_flags'
        """
        if self.trainer is not None:
            y_norm = self.trainer.predict(X)
        else:
            y_norm = self._raw_predict(X)

        y_raw = self.preprocessor.inverse_transform_targets(y_norm)
        result = {"predictions": y_raw}

        if return_confidence and self._residuals is not None:
            lower, upper = prediction_interval(y_raw, self._residuals, confidence)
            result["lower"] = lower
            result["upper"] = upper
            result["confidence"] = confidence

        # OOD detection
        if self._ood_bounds is not None:
            lo, hi = self._ood_bounds
            mean_input = X.mean(axis=1)  # (batch, n_features)
            ood = np.any((mean_input < lo) | (mean_input > hi), axis=1)
            result["ood_flags"] = ood

        return result

    def _raw_predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_numpy(X)
