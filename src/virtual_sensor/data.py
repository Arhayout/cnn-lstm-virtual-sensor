"""
Sensor data loading, preprocessing, and windowing.

Data Pipeline
-------------
Raw sensor data → cleaning → normalization → sliding window → dataset

Automotive sensor data characteristics:
- High-frequency: 100Hz–10kHz sampling
- Multiple correlated channels (temperature, pressure, RPM, torque, etc.)
- Missing values from sensor failures
- Non-stationary (distribution shifts with engine state)

The sliding window approach:
- Window size W: number of past timesteps used as input
- Stride S: step between consecutive windows
- Horizon H: how far ahead to predict (usually 0 = same time step, no forecast)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import List, Optional, Tuple, Union
from pathlib import Path


class SensorPreprocessor:
    """
    Preprocess raw sensor time series for CNN-LSTM input.

    Steps:
    1. Handle missing values (forward fill, then linear interpolation)
    2. Remove outliers (IQR-based clipping)
    3. Normalize per-channel (StandardScaler)
    4. Create sliding windows
    """

    def __init__(
        self,
        feature_cols: List[str],
        target_cols: List[str],
        window_size: int = 64,
        stride: int = 1,
        outlier_clip: float = 5.0,  # clip at N standard deviations
    ):
        self.feature_cols = feature_cols
        self.target_cols = target_cols
        self.window_size = window_size
        self.stride = stride
        self.outlier_clip = outlier_clip

        self._feat_mean: Optional[np.ndarray] = None
        self._feat_std: Optional[np.ndarray] = None
        self._tgt_mean: Optional[np.ndarray] = None
        self._tgt_std: Optional[np.ndarray] = None

    def fit(self, df: pd.DataFrame) -> "SensorPreprocessor":
        """Fit normalizer statistics on training data."""
        X = df[self.feature_cols].values.astype(np.float32)
        y = df[self.target_cols].values.astype(np.float32)

        self._feat_mean = X.mean(axis=0)
        self._feat_std = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
        self._tgt_mean = y.mean(axis=0)
        self._tgt_std = np.where(y.std(axis=0) > 1e-8, y.std(axis=0), 1.0)

        return self

    def transform(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform raw dataframe to (X_windows, y_targets).

        Returns
        -------
        X : np.ndarray of shape (n_windows, window_size, n_features)
        y : np.ndarray of shape (n_windows, n_targets)
        """
        if self._feat_mean is None:
            raise ValueError("Call fit() first.")

        # Fill missing
        df = df.copy()
        df[self.feature_cols] = df[self.feature_cols].ffill().bfill()
        df[self.target_cols] = df[self.target_cols].ffill().bfill()

        X_raw = df[self.feature_cols].values.astype(np.float32)
        y_raw = df[self.target_cols].values.astype(np.float32)

        # Clip outliers
        X_raw = np.clip(
            X_raw,
            self._feat_mean - self.outlier_clip * self._feat_std,
            self._feat_mean + self.outlier_clip * self._feat_std,
        )

        # Normalize
        X_norm = (X_raw - self._feat_mean) / self._feat_std
        y_norm = (y_raw - self._tgt_mean) / self._tgt_std

        # Sliding windows
        n = len(X_norm)
        starts = range(0, n - self.window_size + 1, self.stride)
        X_windows = np.stack([X_norm[s:s + self.window_size] for s in starts])
        y_targets = y_norm[
            [s + self.window_size - 1 for s in starts]
        ]

        return X_windows, y_targets

    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self.fit(df).transform(df)

    def inverse_transform_targets(self, y_norm: np.ndarray) -> np.ndarray:
        """Denormalize target predictions."""
        return y_norm * self._tgt_std + self._tgt_mean


class SensorDataset:
    """
    Sensor dataset with train/val/test split and optional augmentation.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        val_split: float = 0.1,
        test_split: float = 0.1,
        seed: int = 42,
    ):
        self.X = X
        self.y = y
        n = len(X)
        n_test = int(n * test_split)
        n_val = int(n * val_split)
        n_train = n - n_val - n_test

        self.X_train = X[:n_train]
        self.y_train = y[:n_train]
        self.X_val = X[n_train:n_train + n_val]
        self.y_val = y[n_train:n_train + n_val]
        self.X_test = X[n_train + n_val:]
        self.y_test = y[n_train + n_val:]

    def __len__(self):
        return len(self.X)

    @classmethod
    def generate_synthetic(
        cls,
        n_samples: int = 5000,
        n_features: int = 8,
        n_targets: int = 3,
        window_size: int = 64,
        seed: int = 42,
    ) -> "SensorDataset":
        """
        Generate synthetic automotive-like sensor data for testing.

        Simulates:
        - Correlated sensor channels (engine temperature, pressure, RPM)
        - Smooth temporal dynamics (Ornstein-Uhlenbeck process)
        - Non-linear relationships between inputs and targets
        """
        rng = np.random.default_rng(seed)
        T = n_samples + window_size

        # Generate OU processes (stationary time series)
        def ou_process(n, theta=0.1, mu=0.0, sigma=0.3):
            x = np.zeros(n)
            x[0] = rng.normal(mu, sigma)
            for t in range(1, n):
                x[t] = x[t-1] + theta*(mu - x[t-1]) + sigma*rng.normal()
            return x

        # Correlated features
        base = ou_process(T)
        X = np.column_stack([
            base + 0.1 * rng.normal(size=T) for _ in range(n_features)
        ])
        # Add some non-linear features
        X[:, 1] = np.sin(2 * np.pi * np.arange(T) / 200) + 0.1 * rng.normal(size=T)
        X[:, 2] = X[:, 0] ** 2 + 0.05 * rng.normal(size=T)

        # Targets = non-linear combinations of features
        y_raw = np.column_stack([
            0.3 * X[:, 0] + 0.5 * X[:, 1] - 0.2 * X[:, 3] + 0.05 * rng.normal(size=T),
            np.tanh(X[:, 0] + X[:, 2]) + 0.1 * rng.normal(size=T),
            X[:, 0] * X[:, 1] + 0.05 * rng.normal(size=T),
        ])[:, :n_targets]

        # Create sliding windows
        X_windows = np.stack([X[i:i+window_size] for i in range(n_samples)])
        y_targets = y_raw[window_size:][:n_samples]

        return cls(
            X_windows.astype(np.float32),
            y_targets.astype(np.float32),
        )
