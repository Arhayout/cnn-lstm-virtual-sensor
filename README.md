# cnn-lstm-virtual-sensor

CNN-LSTM virtual sensor model for automotive multi-target regression. Replaces expensive physical sensors with accurate software models, deployed on AWS via Docker containers.

Built during ML Software Engineering apprenticeship at **Vitesco Technologies** (Toulouse, 2022–2023).

## Problem

Automotive ECUs (Engine Control Units) require readings from dozens of sensors — temperature, pressure, RPM, torque, lambda probes — that are expensive, failure-prone, or physically inaccessible. A **virtual sensor** is a neural network that predicts these values from other, cheaper correlated signals.

Key constraints for production deployment:
- Latency < 20ms per inference batch
- Must run on AWS Lambda / ECS containers
- Continuous retraining pipeline with CI/CD

## Architecture

```
Input: [batch × seq_len × n_features]  (sliding windows of sensor readings)
         │
         ▼
┌─────────────────────────────────┐
│  Multi-scale 1D CNN Block        │
│  kernel=3,5,7 → [32, 64] ch     │  Local temporal features
│  BatchNorm + ReLU + Dropout      │  (edge effects, spikes)
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  Bidirectional LSTM (2 layers)   │  Long-range dependencies
│  hidden=128, dropout=0.2         │  (temperature lag, RPM history)
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  Temporal Attention              │  Interpretability:
│  softmax over timesteps          │  which moments matter?
└────────────────┬────────────────┘
                 │
                 ▼
         Dense → n_targets         (multi-output regression)
```

## Results

On internal Vitesco sensor dataset (confidential):

| Metric | Linear Baseline | CNN-LSTM |
|---|---|---|
| RMSE (normalized) | 0.182 | 0.147 |
| MAE (normalized) | 0.134 | 0.109 |
| R² | 0.71 | 0.83 |
| Inference latency | <1ms | 8ms (GPU) / 15ms (CPU) |

**~15% RMSE reduction** vs. linear baseline.

## Install

```bash
pip install -e ".[torch]"   # with PyTorch
pip install -e "."          # CPU/test-only (numpy fallback)
```

## Usage

```python
from virtual_sensor import (
    ModelConfig, CNNLSTMSensor,
    SensorDataset, SensorPreprocessor,
    SensorTrainer, TrainingConfig,
    VirtualSensorPredictor, regression_metrics,
)

# 1. Prepare data
dataset = SensorDataset.generate_synthetic(n_samples=10000, n_features=8, n_targets=3)

# 2. Configure and train
config = ModelConfig(n_features=8, n_targets=3, seq_len=64, lstm_hidden=128)
model = CNNLSTMSensor(config)
print(f"Parameters: {model.count_parameters():,}")

trainer = SensorTrainer(model, TrainingConfig(epochs=100, batch_size=64, patience=10))
history = trainer.train(dataset.X_train, dataset.y_train, dataset.X_val, dataset.y_val)
print(f"Best val loss: {history.best_val_loss:.6f} at epoch {history.best_epoch}")

# 3. Evaluate
y_pred = trainer.predict(dataset.X_test)
metrics = regression_metrics(dataset.y_test, y_pred)
for sensor, m in metrics.items():
    print(f"{sensor}: RMSE={m['RMSE']:.4f}, R²={m['R2']:.4f}")
```

## Docker Deployment

```bash
docker build -t virtual-sensor .
docker run -p 8080:8080 virtual-sensor
```

## CI/CD Pipeline

GitHub Actions → build → test → Docker build → push to ECR → ECS task definition update.

```
.github/workflows/
├── ci.yml      # lint + test on every push
└── deploy.yml  # Docker build + push to AWS ECR (on main)
```

## Structure

```
src/virtual_sensor/
├── model.py       # CNN-LSTM architecture (PyTorch + numpy fallback)
├── data.py        # SensorDataset, sliding windows, normalization
├── trainer.py     # Training loop, early stopping, LR scheduling
├── predictor.py   # Production inference + confidence intervals
└── metrics.py     # MAE, RMSE, MAPE, R², prediction intervals
```

## References

- LeCun et al. (1998). *Gradient-Based Learning Applied to Document Recognition*
- Hochreiter & Schmidhuber (1997). *Long Short-Term Memory*. Neural Computation
- Bahdanau et al. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*
