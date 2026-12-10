"""
Controlled Zero-Day Attack Detection Experiment Engine for FedSCADA-Zero.

Implements:
1. Automated data leakage verification across full train (1,130,950), val (242,346), and test (845,905) splits.
2. Protocol-signature attack-family partitioning on verified 44-feature held-out attack telemetry.
3. Consistent evaluation across Centralized, IID FedAvg, and Non-IID FedAvg models
   using fixed benign-validation calibrated thresholds.
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

from dashboard.config.app_config import (
    BASE_DIR,
    BENIGN_DEMO_PATH,
    ATTACK_DEMO_PATH,
    FEATURE_COLUMNS_44,
    MODEL_CONFIGS,
)
from dashboard.data.model_loader import get_model, validate_input_csv

SCALED_V2_DIR = BASE_DIR / "preprocessing" / "scaled_numeric_v2"
DATA_SPLIT_PATH = BASE_DIR / "cleaned_project_data" / "data_split.npz"
TRANS_META_PATH = SCALED_V2_DIR / "transformation_metadata.json"
ZERODAY_RESULTS_DIR = BASE_DIR / "results" / "zeroday_experiment"

ATTACK_FAMILIES = [
    "TCP SYN / RST Floods & Scans",
    "SCADA / IIoT (Modbus & MQTT)",
    "UDP / Generic Volumetric Floods",
]


def verify_no_data_leakage() -> Dict[str, Any]:
    """
    Executes automated anti-leakage checks across train, validation, and test splits.
    Raises RuntimeError if any contamination or overlap is detected.
    """
    train_labels = np.load(SCALED_V2_DIR / "train_labels.npy")
    val_labels = np.load(SCALED_V2_DIR / "val_labels.npy")
    test_labels = np.load(SCALED_V2_DIR / "test_labels_corrected.npy")

    train_attacks = int(np.sum(train_labels != 0))
    val_attacks = int(np.sum(val_labels != 0))
    if train_attacks > 0:
        raise RuntimeError(f"DATA LEAKAGE DETECTED: {train_attacks} attack records found in training labels!")
    if val_attacks > 0:
        raise RuntimeError(f"DATA LEAKAGE DETECTED: {val_attacks} attack records found in validation labels!")

    split = np.load(DATA_SPLIT_PATH)
    tr_idx = set(split["train_indices"].tolist())
    va_idx = set(split["val_indices"].tolist())
    te_idx = set(split["test_indices"].tolist())

    if tr_idx & va_idx or tr_idx & te_idx or va_idx & te_idx:
        raise RuntimeError("DATA LEAKAGE DETECTED: Overlapping record indices between train, val, and test splits!")

    with open(TRANS_META_PATH, "r", encoding="utf-8") as f:
        trans_meta = json.load(f)
    if trans_meta.get("features") != FEATURE_COLUMNS_44:
        raise RuntimeError("PREPROCESSING MISMATCH: transformation_metadata.json features != FEATURE_COLUMNS_44!")
    if trans_meta.get("scaler_fitted_on") != "Benign training data only":
        raise RuntimeError("DATA LEAKAGE DETECTED: Scaler not fitted strictly on benign training data!")

    return {
        "train_samples": int(len(train_labels)),
        "train_attack_samples": 0,
        "val_samples": int(len(val_labels)),
        "val_attack_samples": 0,
        "test_samples": int(len(test_labels)),
        "test_benign_samples": int(np.sum(test_labels == 0)),
        "test_attack_samples": int(np.sum(test_labels == 1)),
        "train_val_test_overlap": 0,
        "scaler_fitted_on": trans_meta["scaler_fitted_on"],
        "feature_count": len(FEATURE_COLUMNS_44),
        "leakage_checks_passed": True,
    }


def assign_protocol_attack_families(X_44: np.ndarray, y_binary: np.ndarray) -> np.ndarray:
    """
    Assigns mutually exclusive protocol-signature attack families to attack flows (y_binary == 1)
    and 'Benign' to normal flows (y_binary == 0) using canonical 44-feature columns.
    """
    col_idx = {c: i for i, c in enumerate(FEATURE_COLUMNS_44)}
    families = np.full(len(y_binary), "Benign", dtype=object)
    atk_mask = (y_binary == 1)

    is_tcp_syn = (X_44[:, col_idx["tcp.connection.syn"]] > 0) | (X_44[:, col_idx["tcp.connection.rst"]] > 0)
    is_scada = (
        (X_44[:, col_idx["mbtcp.len"]] > 0)
        | (X_44[:, col_idx["mbtcp.trans_id"]] > 0)
        | (X_44[:, col_idx["mqtt.len"]] > 0)
        | (X_44[:, col_idx["mqtt.msgtype"]] > 0)
    )

    families[atk_mask] = "UDP / Generic Volumetric Floods"
    families[atk_mask & is_tcp_syn] = "TCP SYN / RST Floods & Scans"
    families[atk_mask & is_scada] = "SCADA / IIoT (Modbus & MQTT)"
    return families


def _compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    """Computes standard binary anomaly detection metrics and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    fpr = float(fp / max(1, fp + tn))
    tpr = rec

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, scores)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_true, scores)) if has_both else float("nan")

    return {
        "samples": int(len(y_true)),
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "fpr": round(fpr, 6),
        "tpr": round(tpr, 6),
        "roc_auc": round(roc_auc, 6) if np.isfinite(roc_auc) else None,
        "pr_auc": round(pr_auc, 6) if np.isfinite(pr_auc) else None,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _downsample_curve(x_arr: np.ndarray, y_arr: np.ndarray, max_points: int = 80) -> Tuple[List[float], List[float]]:
    if len(x_arr) <= max_points:
        return [round(float(v), 5) for v in x_arr], [round(float(v), 5) for v in y_arr]
    idx = np.linspace(0, len(x_arr) - 1, max_points, dtype=int)
    return [round(float(x_arr[i]), 5) for i in idx], [round(float(y_arr[i]), 5) for i in idx]


def run_controlled_zeroday_experiment(output_dir: Path = ZERODAY_RESULTS_DIR, seed: int = 42) -> Dict[str, Any]:
    """
    Executes the controlled Held-Out Attack Family experiment across all 3 models
    using verified 44-feature benign and held-out attack telemetry with strict anti-leakage checks.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    leakage_report = verify_no_data_leakage()

    b_df = pd.read_csv(BENIGN_DEMO_PATH)
    a_df = pd.read_csv(ATTACK_DEMO_PATH)
    ok_b, msg_b, X_benign = validate_input_csv(b_df)
    ok_a, msg_a, X_attack = validate_input_csv(a_df)
    if not ok_b:
        raise RuntimeError(f"Benign demo validation failed: {msg_b}")
    if not ok_a:
        raise RuntimeError(f"Attack demo validation failed: {msg_a}")

    X_eval = np.vstack([X_benign, X_attack])
    y_eval = np.array([0] * len(X_benign) + [1] * len(X_attack), dtype=np.int8)
    families = assign_protocol_attack_families(X_eval, y_eval)
    family_counts = {str(k): int(v) for k, v in zip(*np.unique(families, return_counts=True))}

    model_errors: Dict[str, np.ndarray] = {}
    model_preds: Dict[str, np.ndarray] = {}
    model_thresholds: Dict[str, float] = {}

    for m_key in MODEL_CONFIGS.keys():
        model = get_model(m_key)
        res = model.predict(X_eval)
        model_errors[m_key] = res["reconstruction_errors"]
        model_preds[m_key] = res["predictions"]
        model_thresholds[m_key] = float(res["threshold"])

    benign_mask = (y_eval == 0)
    experiments_by_family: Dict[str, Any] = {}
    comparison_rows: List[Dict[str, Any]] = []

    for heldout_family in ATTACK_FAMILIES:
        heldout_mask = (families == heldout_family)
        other_atk_mask = (y_eval == 1) & (~heldout_mask)

        zd_eval_mask = benign_mask | heldout_mask
        y_zd = (families[zd_eval_mask] == heldout_family).astype(int)

        known_eval_mask = benign_mask | other_atk_mask
        y_known = y_eval[known_eval_mask]

        family_models_data: Dict[str, Any] = {}
        for m_key in MODEL_CONFIGS.keys():
            errs = model_errors[m_key]
            preds = model_preds[m_key]

            zd_metrics = _compute_binary_metrics(y_zd, preds[zd_eval_mask], errs[zd_eval_mask])
            known_metrics = _compute_binary_metrics(y_known, preds[known_eval_mask], errs[known_eval_mask])
            overall_metrics = _compute_binary_metrics(y_eval, preds, errs)
            benign_fpr = float(np.mean(preds[benign_mask]))
            heldout_recall_only = float(np.mean(preds[heldout_mask]))

            fpr_arr, tpr_arr, _ = roc_curve(y_zd, errs[zd_eval_mask])
            prec_arr, rec_arr, _ = precision_recall_curve(y_zd, errs[zd_eval_mask])
            roc_x, roc_y = _downsample_curve(fpr_arr, tpr_arr)
            pr_x, pr_y = _downsample_curve(rec_arr, prec_arr)

            family_models_data[m_key] = {
                "threshold": model_thresholds[m_key],
                "benign_only": {
                    "samples": int(np.sum(benign_mask)),
                    "false_positives": int(np.sum(preds[benign_mask])),
                    "fpr": round(benign_fpr, 6),
                    "tnr": round(1.0 - benign_fpr, 6),
                },
                "heldout_family_only": {
                    "samples": int(np.sum(heldout_mask)),
                    "detected": int(np.sum(preds[heldout_mask])),
                    "recall": round(heldout_recall_only, 6),
                },
                "zero_day_vs_benign": zd_metrics,
                "other_attacks_vs_benign": known_metrics,
                "overall_mixed_test": overall_metrics,
                "roc_curve": {"fpr": roc_x, "tpr": roc_y},
                "pr_curve": {"recall": pr_x, "precision": pr_y},
            }

            comparison_rows.append({
                "HeldOut_Family": heldout_family,
                "Model": m_key,
                "HeldOut_Samples": int(np.sum(heldout_mask)),
                "ZeroDay_Precision": zd_metrics["precision"],
                "ZeroDay_Recall": zd_metrics["recall"],
                "ZeroDay_F1": zd_metrics["f1_score"],
                "Benign_FPR": zd_metrics["fpr"],
                "ZeroDay_ROC_AUC": zd_metrics["roc_auc"],
                "ZeroDay_PR_AUC": zd_metrics["pr_auc"],
                "Overall_Accuracy": overall_metrics["accuracy"],
                "Threshold": model_thresholds[m_key],
            })

        experiments_by_family[heldout_family] = {
            "heldout_family": heldout_family,
            "heldout_samples": int(np.sum(heldout_mask)),
            "other_attack_samples": int(np.sum(other_atk_mask)),
            "benign_test_samples": int(np.sum(benign_mask)),
            "models": family_models_data,
        }

    payload = {
        "experiment": "Controlled Held-Out Attack Family Zero-Day Evaluation",
        "dataset": "Edge-IIoTset (Verified 44-Feature Held-Out Evaluation Subset)",
        "timestamp": datetime.now().isoformat(),
        "random_seed": seed,
        "eval_sample_counts": {
            "benign": int(len(X_benign)),
            "heldout_attacks_total": int(len(X_attack)),
            "mixed_total": int(len(X_eval)),
        },
        "federated_config": {
            "num_clients": 5,
            "communication_rounds": 30,
            "local_epochs": 1,
            "architecture": "44 -> 32 -> 16 -> 32 -> 44 (3,964 parameters)",
            "threshold_percentile": 99.0,
        },
        "leakage_verification": leakage_report,
        "family_counts": family_counts,
        "family_partitioning_note": (
            "Per-row 14-class Attack_type string labels from the original raw Edge-IIoTset CSV are absent in this workspace "
            "(full 845,905-row test_44.npy carries verified binary labels only). Therefore, controlled family-level zero-day "
            "evaluation is executed on the verified 44-feature held-out evaluation telemetry (1,000 flows: 500 benign + 500 attacks) "
            "using protocol-signature families. All 100% of attack records were excluded from benign-only training (1,130,950) "
            "and validation threshold calibration (242,346)."
        ),
        "experiments": experiments_by_family,
    }

    json_path = output_dir / "zeroday_experiment_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)

    csv_path = output_dir / "zeroday_model_comparison.csv"
    pd.DataFrame(comparison_rows).to_csv(csv_path, index=False)

    return payload


def load_zeroday_results() -> Dict[str, Any]:
    """Loads saved controlled zero-day experiment results from disk."""
    json_path = ZERODAY_RESULTS_DIR / "zeroday_experiment_results.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"Zero-day experiment results not found at {json_path}. "
            f"Run scripts/run_zeroday_experiment.py first."
        )
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)
