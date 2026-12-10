"""
Threshold Calibration Module.

Calibrates the anomaly decision threshold tau strictly on 100% benign validation data
using a configurable percentile (default: 99th percentile) of per-record MSE
reconstruction errors with zero test-data or attack-label leakage.
"""
from typing import Any, Dict, Optional
import numpy as np
import torch

from training.config import THRESHOLD_PERCENTILE
from training.model_architecture import Autoencoder44


def compute_reconstruction_mse(model: Autoencoder44, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Computes per-record MSE reconstruction errors using float32 forward pass and float64 error output."""
    model.eval()
    errors = []
    X_arr = np.asarray(X, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(X_arr), batch_size):
            batch = torch.from_numpy(X_arr[start : start + batch_size])
            recon = model(batch)
            mse = torch.mean((batch - recon) ** 2, dim=1).cpu().numpy().astype(np.float64)
            errors.append(mse)
    return np.concatenate(errors, axis=0)


def calibrate_threshold_from_errors(
    val_errors: np.ndarray,
    percentile: float = THRESHOLD_PERCENTILE,
    y_val: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Calibrates threshold tau at `percentile` from benign validation reconstruction errors.
    Uses float64 percentile calculation for deterministic numerical precision.
    """
    if not (0.0 < float(percentile) < 100.0):
        raise ValueError(f"Calibration percentile must be strictly between 0 and 100; got {percentile}.")

    errs = np.asarray(val_errors, dtype=np.float64).ravel()
    if errs.size == 0:
        raise ValueError("Validation error array is empty; cannot calibrate threshold.")
    if not np.all(np.isfinite(errs)):
        raise ValueError("Validation errors contain NaN or Inf; cannot calibrate threshold.")

    if y_val is not None:
        y_arr = np.asarray(y_val).ravel()
        if y_arr.shape[0] != errs.shape[0]:
            raise ValueError(f"y_val length ({y_arr.shape[0]}) does not match val_errors ({errs.shape[0]}).")
        if np.any(y_arr != 0):
            raise ValueError("Data leakage detected: non-benign (attack) labels found in calibration validation set.")

    threshold = float(np.percentile(errs, float(percentile)))
    val_fpr = float(np.mean(errs > threshold))

    return {
        "validation_records": int(errs.size),
        "validation_labels": "benign_only",
        "error_metric": "per_record_mean_squared_error",
        "threshold_method": f"{float(percentile):g}th_percentile_benign_validation",
        "percentile": float(percentile),
        "threshold": threshold,
        "validation_false_positive_rate": val_fpr,
        "test_data_accessed": False,
        "error_summary": {
            "min": float(np.min(errs)),
            "median": float(np.median(errs)),
            "mean": float(np.mean(errs)),
            "std": float(np.std(errs)),
            "p95": float(np.percentile(errs, 95.0)),
            "p99": float(np.percentile(errs, 99.0)),
            "max": float(np.max(errs)),
        },
        "validation_errors": errs,
    }


def calibrate_threshold_percentile(
    model: Autoencoder44,
    X_val_benign: np.ndarray,
    percentile: float = THRESHOLD_PERCENTILE,
    y_val: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes the benign validation reconstruction error distribution and calibrates
    tau at the specified percentile (default: 99th percentile -> ~1% validation FPR).
    """
    if y_val is not None and np.any(np.asarray(y_val) != 0):
        raise ValueError("Data leakage detected: non-benign (attack) labels found in calibration validation set.")
    val_errors = compute_reconstruction_mse(model, X_val_benign)
    return calibrate_threshold_from_errors(val_errors, percentile=percentile, y_val=y_val)
