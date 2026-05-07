"""Tests for CNN-LSTM virtual sensor."""
import pytest
import numpy as np
from virtual_sensor.model import ModelConfig, CNNLSTMSensor
from virtual_sensor.data import SensorDataset, SensorPreprocessor
from virtual_sensor.metrics import regression_metrics


@pytest.fixture
def config():
    return ModelConfig(n_features=6, n_targets=2, seq_len=32,
                       cnn_channels=[16, 32], cnn_kernels=[3, 5],
                       lstm_hidden=32, lstm_layers=1)


@pytest.fixture
def synthetic_dataset():
    return SensorDataset.generate_synthetic(
        n_samples=500, n_features=6, n_targets=2, window_size=32, seed=42
    )


class TestModelConfig:
    def test_default_config(self):
        cfg = ModelConfig(n_features=8, n_targets=3)
        assert cfg.seq_len == 64
        assert cfg.lstm_bidirectional is True

    def test_custom_config(self, config):
        assert config.n_features == 6
        assert config.n_targets == 2


class TestDataset:
    def test_shapes(self, synthetic_dataset):
        ds = synthetic_dataset
        assert ds.X_train.shape[1] == 32   # window size
        assert ds.X_train.shape[2] == 6    # n_features
        assert ds.y_train.shape[1] == 2    # n_targets

    def test_split_sizes(self, synthetic_dataset):
        ds = synthetic_dataset
        total = len(ds.X_train) + len(ds.X_val) + len(ds.X_test)
        assert total == 500

    def test_no_nan(self, synthetic_dataset):
        ds = synthetic_dataset
        assert not np.any(np.isnan(ds.X_train))
        assert not np.any(np.isnan(ds.y_train))


class TestPreprocessor:
    def test_fit_transform_shapes(self):
        import pandas as pd
        n = 300
        feature_cols = ["f1", "f2", "f3"]
        target_cols = ["t1", "t2"]
        df = pd.DataFrame(
            np.random.randn(n, 5),
            columns=feature_cols + target_cols
        )
        prep = SensorPreprocessor(feature_cols, target_cols, window_size=16, stride=1)
        X, y = prep.fit_transform(df)
        assert X.shape[1] == 16
        assert X.shape[2] == 3
        assert y.shape[1] == 2

    def test_inverse_transform(self):
        import pandas as pd
        n = 200
        df = pd.DataFrame({"f1": np.random.randn(n), "t1": np.arange(n, dtype=float)})
        prep = SensorPreprocessor(["f1"], ["t1"], window_size=10)
        X, y = prep.fit_transform(df)
        y_orig = prep.inverse_transform_targets(y)
        # Should recover roughly original values
        assert y_orig.shape == y.shape


class TestMetrics:
    def test_perfect_predictions(self):
        y = np.random.randn(100, 3)
        metrics = regression_metrics(y, y)
        for name, m in metrics.items():
            assert m["RMSE"] < 1e-10
            assert abs(m["R2"] - 1.0) < 1e-6

    def test_metrics_structure(self):
        y_true = np.random.randn(50, 2)
        y_pred = y_true + 0.1 * np.random.randn(50, 2)
        m = regression_metrics(y_true, y_pred, ["sensor_A", "sensor_B"])
        assert "sensor_A" in m
        assert "sensor_B" in m
        for name in m:
            assert "RMSE" in m[name]
            assert "R2" in m[name]
            assert "MAE" in m[name]
