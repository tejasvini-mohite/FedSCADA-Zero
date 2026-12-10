"""
Benchmark experimental data and ground truth results for the dashboard.
Preserves all existing corrected research metrics and experimental values.
"""
import pandas as pd

# Section 2: Model Comparison Data
MODEL_COMPARISON_DATA = [
    {
        "Model": "Centralized Autoencoder",
        "Type": "Centralized Baseline",
        "Threshold": 6.0175e-06,
        "Accuracy": 0.7327,
        "Precision": 0.9938,
        "Recall": 0.6293,
        "F1-Score": 0.7706,
        "ROC-AUC": 0.6305,
        "PR-AUC": 0.8916,
        "TN": 239973,
        "FP": 2374,
        "FN": 223763,
        "TP": 379795,
        "Total Test": 845905,
        "Privacy": "Centralized (Raw data pooled)",
        "Training Strategy": "Single Cloud Server",
        "Rounds": "N/A (15 Epochs)",
        "Notes": "Theoretical upper-bound baseline on centrally pooled benign telemetry."
    },
    {
        "Model": "IID Federated FedAvg",
        "Type": "Federated IID",
        "Threshold": 0.00020488,
        "Accuracy": 0.7217,
        "Precision": 0.9936,
        "Recall": 0.6139,
        "F1-Score": 0.7589,
        "ROC-AUC": 0.8469,
        "PR-AUC": 0.9450,
        "TN": 239962,
        "FP": 2385,
        "FN": 233031,
        "TP": 370527,
        "Total Test": 845905,
        "Privacy": "Data Locality Preserved (Weights only; DP/SecAgg not implemented)",
        "Training Strategy": "FedAvg Across 5 Clients",
        "Rounds": "30 Rounds",
        "Notes": "Collaborative model trained on uniform benign partitions with zero raw data transfer."
    },
    {
        "Model": "Non-IID FedAvg Recovery",
        "Type": "Federated Non-IID (Genuine 30-Round)",
        "Threshold": 0.09072094,
        "Accuracy": 0.2873,
        "Precision": 0.7024,
        "Recall": 0.0020,
        "F1-Score": 0.0040,
        "ROC-AUC": 0.5003,
        "PR-AUC": 0.7134,
        "TN": 241833,
        "FP": 514,
        "FN": 602345,
        "TP": 1213,
        "Total Test": 845905,
        "Privacy": "Data Locality Preserved (Weights only; DP/SecAgg not implemented)",
        "Training Strategy": "Genuine FedAvg Across 5 Non-IID Partitions (MiniBatchKMeans k=5)",
        "Rounds": "30 Rounds",
        "Notes": "Genuine 30-round Non-IID FedAvg showing severe client-drift degradation compared to IID FedAvg."
    }
]

def get_model_comparison_df():
    return pd.DataFrame(MODEL_COMPARISON_DATA)


# Section 3: Reference Attack Taxonomy (Descriptive Metadata Only — No Fabricated Metrics)
ATTACK_REFERENCE_TAXONOMY = [
    {"Category": "TCP SYN / RST Floods & Scans", "Attack_Mechanism": "High-volume TCP SYN/RST floods and port scans targeting SCADA sockets.", "Anomaly_Signature": "Elevated tcp.connection.syn, tcp.connection.rst, and abnormal tcp.flags."},
    {"Category": "SCADA / IIoT (Modbus & MQTT)", "Attack_Mechanism": "Unauthorized Modbus TCP commands and tampered MQTT telemetry payloads.", "Anomaly_Signature": "Deviations in mbtcp.len, mbtcp.trans_id, mqtt.len, and mqtt.msgtype."},
    {"Category": "UDP / Generic Volumetric Floods", "Attack_Mechanism": "UDP packet storms and generic volumetric anomalies saturating edge bandwidth.", "Anomaly_Signature": "Unusual udp.stream / udp.port distributions and payload length deviations."},
]

def get_attack_categories_df():
    """Returns dynamically evaluated category-wise detection metrics across all 3 trained models."""
    from dashboard.data.attack_category_eval import evaluate_attack_categories
    return evaluate_attack_categories()["wide_df"]


# Section 4: Dynamic Gaussian Noise Robustness Evaluation
def get_robustness_df():
    """Returns dynamically evaluated robustness metrics across 0%, 1%, 5%, and 10% Gaussian noise."""
    from dashboard.data.robustness_eval import run_dynamic_robustness_evaluation
    return run_dynamic_robustness_evaluation(seed=42)["summary_df"]


# Section 5: Dynamic SHAP Feature Importance Attribution
def get_shap_features_df():
    """Returns dynamically computed mean |SHAP| feature importance across all 3 trained models."""
    from dashboard.data.shap_explainer import compute_global_shap_comparison
    return compute_global_shap_comparison(n_samples=15, nsamples=128, seed=42)


# Section 6: Communication Cost Figures
COMMUNICATION_METRICS = {
    "model_parameters": 3964,
    "parameter_data_type": "float32 (4 bytes per parameter)",
    "single_model_payload_bytes": 15856,
    "single_model_payload_kb": 15.48,
    "communication_rounds": 30,
    "num_clients": 5,
    "client_participation_rate": "100% (All 5 clients active every round)",
    "per_round_upload_bytes": 79280,
    "per_round_download_bytes": 79280,
    "per_round_total_bytes": 158560,
    "total_upload_bytes": 2378400,
    "total_upload_mb": 2.268,
    "total_download_bytes": 2378400,
    "total_download_mb": 2.268,
    "total_theoretical_payload_bytes": 4756800,
    "total_theoretical_payload_mb": 4.536,
    "raw_training_data_samples": 1130950,
    "raw_training_data_features": 44,
    "raw_training_data_bytes": 199047200,
    "raw_training_data_mb": 189.826,
    "bandwidth_savings_percentage": 97.61
}
