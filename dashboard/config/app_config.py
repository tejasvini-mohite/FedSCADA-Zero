"""
Application Configuration for Federated Learning Cybersecurity Dashboard.
Holds paths, thresholds, model metadata, and 44-feature definitions.
"""
import json
from pathlib import Path

# Base Paths (Relative to repository root)
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DASHBOARD_DIR = BASE_DIR / "dashboard"
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "cleaned_project_data"
PREPROCESSING_DIR = BASE_DIR / "preprocessing"
DEMO_DATA_DIR = DASHBOARD_DIR / "demo_data"
CALIBRATED_THRESHOLDS_PATH = BASE_DIR / "results" / "threshold_calibration" / "calibrated_thresholds.json"
FINAL_SUMMARY_PATH = BASE_DIR / "results" / "final_experiment_summary.json"


def load_calibrated_thresholds() -> dict:
    """Loads unified benign-validation calibrated thresholds and metadata."""
    if not CALIBRATED_THRESHOLDS_PATH.exists():
        return {}
    with open(CALIBRATED_THRESHOLDS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_final_experiment_summary() -> dict:
    """Loads the centralized experiment summary manifest."""
    if not FINAL_SUMMARY_PATH.exists():
        return {}
    with open(FINAL_SUMMARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


_CALIBRATED_PAYLOAD = load_calibrated_thresholds()
_CALIBRATED_MODELS = _CALIBRATED_PAYLOAD.get("models", {})


def _calibrated_threshold(model_key: str) -> float | None:
    entry = _CALIBRATED_MODELS.get(model_key)
    if entry is None or "threshold" not in entry:
        return None
    return float(entry["threshold"])


# Model Configurations & Thresholds
MODEL_CONFIGS = {
    "Centralized Autoencoder": {
        "id": "centralized",
        "name": "Centralized Autoencoder (Baseline)",
        "model_path": MODELS_DIR / "centralized_autoencoder_44.keras",
        "threshold": _calibrated_threshold("Centralized Autoencoder"),
        "type": "Centralized Baseline",
        "badge": "Centralized",
        "badge_color": "#4361ee",
        "description": "Autoencoder trained on centrally pooled benign SCADA traffic.",
        "params": 3964,
        "input_dim": 44,
        "architecture": [44, 32, 16, 32, 44],
        "training_strategy": "Centralized Server Training",
        "threshold_source": "Benign Validation 99th Percentile (242,346 records)",
        "calibration_percentile": 99.0,
        "validation_records": 242346,
    },
    "IID Federated FedAvg": {
        "id": "iid_fedavg",
        "name": "IID Federated FedAvg (Round 30)",
        "model_path": MODELS_DIR / "federated_44" / "iid_fedavg_checkpoints" / "round_030_global.keras",
        "threshold": _calibrated_threshold("IID Federated FedAvg"),
        "type": "Federated IID",
        "badge": "Federated IID",
        "badge_color": "#00f5d4",
        "description": "Federated Autoencoder trained across 5 simulated IID clients over 30 communication rounds using FedAvg.",
        "params": 3964,
        "input_dim": 44,
        "architecture": [44, 32, 16, 32, 44],
        "training_strategy": "Sample-count weighted FedAvg (30 Rounds, 5 Clients)",
        "threshold_source": "Benign Validation 99th Percentile (242,346 records)",
        "calibration_percentile": 99.0,
        "validation_records": 242346,
    },
    "Non-IID FedAvg Recovery": {
        "id": "noniid_fedavg",
        "name": "Non-IID Federated FedAvg Recovery",
        "model_path": MODELS_DIR / "federated_44" / "noniid_fedavg" / "noniid_fedavg_final.keras",
        "threshold": _calibrated_threshold("Non-IID FedAvg Recovery"),
        "type": "Federated Non-IID Recovery",
        "badge": "Non-IID Recovery",
        "badge_color": "#f72585",
        "description": "Recovery federated model trained under reconstructed heterogeneous non-IID client partitions.",
        "params": 3964,
        "input_dim": 44,
        "architecture": [44, 32, 16, 32, 44],
        "training_strategy": "Non-IID Client Partitions (MiniBatchKMeans k=5 clustering)",
        "threshold_source": "Benign Validation 99th Percentile (242,346 records)",
        "calibration_percentile": 99.0,
        "validation_records": 242346,
    },
    "Non-IID FedProx (μ=0.001)": {
        "id": "noniid_fedprox",
        "name": "Non-IID Federated FedProx (μ=0.001)",
        "model_path": BASE_DIR / "results" / "fedprox_experiments" / "noniid_fedprox_0.001" / "noniid_fedprox_0.001.keras",
        "threshold": _calibrated_threshold("Non-IID FedProx (μ=0.001)"),
        "type": "Federated Non-IID FedProx",
        "badge": "FedProx μ=0.001",
        "badge_color": "#10b981",
        "description": "Federated Autoencoder trained on Non-IID client partitions with FedProx proximal regularization (μ=0.001).",
        "params": 3964,
        "input_dim": 44,
        "architecture": [44, 32, 16, 32, 44],
        "training_strategy": "FedProx Proximal Regularization (μ=0.001, 30 Rounds, 5 Non-IID Clients)",
        "threshold_source": "Benign Validation 99th Percentile (242,346 records)",
        "calibration_percentile": 99.0,
        "validation_records": 242346,
    }
}

# The verified 44 numerical feature columns in exact required order
FEATURE_COLUMNS_44 = [
    "arp.opcode",
    "arp.hw.size",
    "icmp.checksum",
    "icmp.seq_le",
    "icmp.transmit_timestamp",
    "icmp.unused",
    "http.content_length",
    "http.response",
    "http.tls_port",
    "tcp.ack",
    "tcp.ack_raw",
    "tcp.checksum",
    "tcp.connection.fin",
    "tcp.connection.rst",
    "tcp.connection.syn",
    "tcp.connection.synack",
    "tcp.dstport",
    "tcp.flags",
    "tcp.flags.ack",
    "tcp.len",
    "tcp.seq",
    "tcp.srcport",
    "udp.port",
    "udp.stream",
    "udp.time_delta",
    "dns.qry.name",
    "dns.qry.name.len",
    "dns.qry.qu",
    "dns.qry.type",
    "dns.retransmission",
    "dns.retransmit_request",
    "dns.retransmit_request_in",
    "mqtt.conflag.cleansess",
    "mqtt.conflags",
    "mqtt.hdrflags",
    "mqtt.len",
    "mqtt.msg_decoded_as",
    "mqtt.msgtype",
    "mqtt.proto_len",
    "mqtt.topic_len",
    "mqtt.ver",
    "mbtcp.len",
    "mbtcp.trans_id",
    "mbtcp.unit_id"
]

# Demo File Paths
BENIGN_DEMO_PATH = DEMO_DATA_DIR / "benign_validation_demo.csv"
ATTACK_DEMO_PATH = DEMO_DATA_DIR / "heldout_attack_demo.csv"

# Experimental Baseline Figures
DATASET_STATS = {
    "name": "Edge-IIoTset (Industrial IoT / SCADA Cybersecurity Benchmark)",
    "training_records": 1130950,
    "validation_records": 242346,
    "test_records": 845905,
    "test_benign": 242347,
    "test_attack": 603558,
    "features_total": 44,
    "clients": 5,
    "communication_rounds": 30
}
