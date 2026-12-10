"""
Model Evaluation & Result Export Module.

Reuses dashboard.data.model_loader.AutoencoderModel to verify that any trained or
exported .keras archive is 100% compatible with the dashboard inference engine.
Computes Accuracy, Precision, Recall, F1-Score, FPR, FNR, ROC-AUC, PR-AUC, and Confusion Matrix.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, Any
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
)

from dashboard.data.model_loader import AutoencoderModel
from training.config import DEMO_BENIGN_PATH, DEMO_ATTACK_PATH


def evaluate_keras_model(
    model_path: Path,
    threshold: float,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Evaluated Model",
    output_json: Path = None,
) -> Dict[str, Any]:
    """Loads a .keras archive via AutoencoderModel and evaluates all benchmark metrics."""
    ae = AutoencoderModel(
        name=model_name,
        model_path=Path(model_path),
        threshold=float(threshold),
        description="Reproducibility Verification Evaluation",
    )
    if not ae.is_loaded or ae.total_params != 3964:
        raise RuntimeError(f"Model compatibility error: loaded={ae.is_loaded}, params={ae.total_params}")

    res = ae.predict(X_test)
    preds = res["predictions"]
    errors = res["reconstruction_errors"]

    acc = float(accuracy_score(y_test, preds))
    prec = float(precision_score(y_test, preds, zero_division=0))
    rec = float(recall_score(y_test, preds, zero_division=0))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    fpr = float(fp / max(1, fp + tn))
    fnr = float(fn / max(1, fn + tp))

    roc_auc = float(roc_auc_score(y_test, errors))
    pr_auc = float(average_precision_score(y_test, errors))

    metrics = {
        "model_name": model_name,
        "model_path": str(model_path),
        "total_params": ae.total_params,
        "threshold": float(threshold),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "fpr": fpr,
        "fnr": fnr,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a .keras Autoencoder archive on Demo Data")
    parser.add_argument("--model", type=str, required=True, help="Path to .keras model archive")
    parser.add_argument("--threshold", type=float, required=True, help="Calibrated MSE threshold")
    parser.add_argument("--name", type=str, default="Evaluated Autoencoder")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    b_df = pd.read_csv(DEMO_BENIGN_PATH)
    a_df = pd.read_csv(DEMO_ATTACK_PATH)
    X = np.vstack([b_df.values, a_df.values]).astype(np.float32)
    y = np.array([0] * len(b_df) + [1] * len(a_df))

    metrics = evaluate_keras_model(
        model_path=Path(args.model),
        threshold=args.threshold,
        X_test=X,
        y_test=y,
        model_name=args.name,
        output_json=Path(args.output) if args.output else None,
    )
    print(json.dumps(metrics, indent=2))
