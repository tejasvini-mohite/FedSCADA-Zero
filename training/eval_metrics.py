"""
Shared evaluation metrics for federated algorithm comparisons.

All metrics are computed from reconstruction MSE scores and a fixed benign-validation
threshold. Test / evaluation data is never used for threshold selection.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_detection_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute precision/recall/F1/FPR/AUROC/AUPRC from MSE scores and threshold."""
    y_true = np.asarray(y_true).astype(int).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if y_true.shape[0] != scores.shape[0]:
        raise ValueError(f"y_true/scores length mismatch: {y_true.shape[0]} vs {scores.shape[0]}")
    if y_true.size == 0:
        raise ValueError("Cannot evaluate empty arrays.")

    preds = (scores > float(threshold)).astype(int)
    neg_mask = y_true == 0
    pos_mask = y_true == 1
    tp = int(np.sum((preds == 1) & pos_mask))
    fp = int(np.sum((preds == 1) & neg_mask))
    tn = int(np.sum((preds == 0) & neg_mask))
    fn = int(np.sum((preds == 0) & pos_mask))

    metrics: Dict[str, Any] = {
        "samples": int(y_true.size),
        "benign_samples": int(np.sum(neg_mask)),
        "attack_samples": int(np.sum(pos_mask)),
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1_score": float(f1_score(y_true, preds, zero_division=0)),
        "fpr": float(fp / max(1, int(np.sum(neg_mask)))),
        "mean_score": float(np.mean(scores)),
    }

    # AUROC / AUPRC require both classes present
    if np.unique(y_true).size >= 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        metrics["pr_auc"] = float(average_precision_score(y_true, scores))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
        metrics["note"] = "AUROC/AUPRC undefined: evaluation set contains a single class."

    return metrics
