# Reproducible Training Pipeline (`training/`)

This directory contains the complete, modular training, partitioning, aggregation, threshold calibration, and evaluation pipeline for **Federated Learning for Zero-Day Attack Detection in SCADA/IIoT Networks**.

All scripts are non-destructive by default: outputs are written to `results/reproduced_training/` so existing pre-trained `.keras` models in `models/` and benchmark results in `results/` are never overwritten.

---

## 1. Directory Structure

| Module | Responsibility |
|---|---|
| `config.py` | Shared hyperparameters, random seed (`42`), dataset paths, and canonical 44-feature list (`FEATURE_COLUMNS_44` from `dashboard/config/app_config.py`). |
| `model_architecture.py` | Symmetric 4-layer Autoencoder (`44 -> 32 -> 16 -> 32 -> 44`, ReLU hidden + Linear output, **3,964 trainable parameters**) and `.keras` zip/HDF5 archive exporter compatible with `dashboard.data.model_loader.AutoencoderModel`. |
| `preprocessing_pipeline.py` | Enforces 44-feature canonical ordering and fits `MinMaxScaler(feature_range=(0, 1), clip=False)` strictly on benign training data (zero test leakage). |
| `client_partitioning.py` | Implements both **IID** (random permutation equal split across 5 clients) and **Non-IID** (`MiniBatchKMeans`, $k=5$, `random_state=42`) client partitioning. |
| `fedavg_aggregation.py` | Implements sample-count-weighted Federated Averaging (`w_global = sum((n_k / N) * w_k)`). |
| `threshold_calibration.py` | Computes 99th-percentile reconstruction MSE threshold $\tau$ strictly on 100% benign validation telemetry. |
| `centralized_training.py` | Trains the Centralized Baseline Autoencoder (Adam, `lr=0.001`, MSE loss, `batch_size=1024`, 30 epochs) and exports `.keras` archive + calibrated threshold. |
| `federated_training.py` | Trains the sequential 5-client FedAvg model (30 rounds, 1 local epoch/round, fresh random initialization) for either IID or Non-IID partitions. |
| `evaluate_models.py` | Evaluates exported `.keras` models using the dashboard's native `AutoencoderModel` loader and exports Accuracy, Precision, Recall, $F_1$, FPR, FNR, ROC-AUC, and PR-AUC. |

---

## 2. Dependencies & Environment

* **Python:** `3.10+` (verified on Python `3.14`)
* **Required Packages:**
  * `torch>=2.0`
  * `numpy>=1.24`
  * `pandas>=2.0`
  * `scikit-learn>=1.3`
  * `joblib>=1.3`
  * `h5py>=3.9`

*(Note: Original project training histories were recorded with Keras/TensorFlow using identical architecture, Adam `lr=0.001`, MSE loss, `batch_size=1024`, and 30 epochs/rounds. This PyTorch implementation matches those exact specifications and exports `.keras`-compatible `model.weights.h5` archives.)*

---

## 3. Running the Pipeline

### A. Centralized Training
Run a fast verification on the 500-sample benign demonstration split (or `--mode val_split` for the full 242,346-sample benign validation array):
```bash
python -m training.centralized_training --mode demo --epochs 30 --seed 42
```
Outputs are written to `results/reproduced_training/centralized/`:
* `centralized_autoencoder.keras`
* `centralized_training_history.json`
* `centralized_threshold.npy` & `centralized_threshold_metadata.json`

### B. Federated Learning (IID FedAvg)
```bash
python -m training.federated_training --partition iid --mode demo --rounds 30 --local-epochs 1 --seed 42
```
Outputs are written to `results/reproduced_training/federated_iid/`.

### C. Federated Learning (Non-IID FedAvg)
```bash
python -m training.federated_training --partition noniid --mode demo --rounds 30 --local-epochs 1 --seed 42
```
Outputs are written to `results/reproduced_training/federated_noniid/`.

### D. Model Evaluation & Dashboard Compatibility Verification
Evaluate any exported `.keras` model against the demonstration benign and held-out attack datasets:
```bash
python -m training.evaluate_models \
  --model results/reproduced_training/federated_iid/global_model_round_30.keras \
  --threshold <calibrated_threshold> \
  --name "Reproduced IID FedAvg" \
  --output results/reproduced_training/federated_iid/eval_results.json
```
