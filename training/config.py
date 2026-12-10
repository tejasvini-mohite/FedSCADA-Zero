"""
Shared training configuration matching the verified project hyperparameters and architecture.
Reuses canonical 44-feature definitions from dashboard.config.app_config.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.config.app_config import FEATURE_COLUMNS_44

# Reproducibility Seed
RANDOM_SEED = 42

# Dataset & Preprocessing Paths
DATA_SPLIT_PATH = PROJECT_ROOT / "cleaned_project_data" / "data_split.npz"
SCALER_PATH = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2" / "scaler.joblib"
VAL_44_PATH = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2" / "val_44.npy"
VAL_LABELS_PATH = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2" / "val_labels.npy"
TEST_LABELS_PATH = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2" / "test_labels_corrected.npy"

# Demonstration datasets (for lightweight verification without overwriting full artifacts)
DEMO_BENIGN_PATH = PROJECT_ROOT / "dashboard" / "demo_data" / "benign_validation_demo.csv"
DEMO_ATTACK_PATH = PROJECT_ROOT / "dashboard" / "demo_data" / "heldout_attack_demo.csv"

# Safe Default Output Directory (never overwrites models/ or results/ benchmark files)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "reproduced_training"

# Autoencoder Architecture (3,964 total trainable parameters)
# 44 -> 32 (ReLU) -> 16 (ReLU) -> 32 (ReLU) -> 44 (Linear)
ARCHITECTURE = {
    "input_features": len(FEATURE_COLUMNS_44),  # 44
    "encoder_units": [32, 16],
    "decoder_units": [32, 44],
    "activations": ["relu", "relu", "relu", "linear"],
    "trainable_parameters": 3964,
}

# Training Hyperparameters (from models/federated_44/iid_fedavg_config.json)
TRAINING_SETTINGS = {
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "batch_size": 1024,
    "loss": "mean_squared_error",
    "shuffle": True,
    "epochs": 30,
    "random_seed": RANDOM_SEED,
}

# Federated Learning Settings
FEDERATED_SETTINGS = {
    "algorithm": "FedAvg",
    "num_clients": 5,
    "client_participation": 1.0,
    "communication_rounds": 30,
    "local_epochs": 1,
    "aggregation": "sample_count_weighted_average",
    "execution": "sequential",
    "noniid_kmeans_fit_sample_size": 100000,
}

# Threshold Calibration Settings
THRESHOLD_PERCENTILE = 99.0  # 99th percentile on benign validation MSE
