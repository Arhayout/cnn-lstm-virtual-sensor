"""
cnn-lstm-virtual-sensor
~~~~~~~~~~~~~~~~~~~~~~~~
CNN-LSTM architecture for virtual sensor modeling in automotive systems.

Replaces expensive physical sensors with software models trained on
correlated sensor signals. Designed for production deployment on AWS
via Docker containers with automated CI/CD pipelines.

Built during ML Software Engineering apprenticeship at Vitesco Technologies
(Continental spin-off), Toulouse, 2022–2023.

Architecture:
  CNN layers  → extract local temporal features from raw sensor windows
  LSTM layers → capture long-range temporal dependencies
  Dense head  → multi-target regression (predict N sensor values)
"""

from .model import CNNLSTMSensor, ModelConfig
from .data import SensorDataset, SensorPreprocessor
from .trainer import SensorTrainer, TrainingConfig
from .predictor import VirtualSensorPredictor
from .metrics import regression_metrics, prediction_interval

__all__ = [
    "CNNLSTMSensor",
    "ModelConfig",
    "SensorDataset",
    "SensorPreprocessor",
    "SensorTrainer",
    "TrainingConfig",
    "VirtualSensorPredictor",
    "regression_metrics",
    "prediction_interval",
]
