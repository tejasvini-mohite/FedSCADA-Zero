"""
Calibrate Anomaly Detection Thresholds Consistently Across All Trained Models.

Loads strictly benign validation data (preprocessing/scaled_numeric_v2/val_44.npy),
verifies zero attack-label leakage (val_labels.npy == 0), runs the shared
AutoencoderModel reconstruction error pipeline for every model in MODEL_CONFIGS,
and calibrates the 99th-percentile threshold in float64 precision.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.config.app_config import MODEL_CONFIGS
from dashboard.data.model_loader import AutoencoderModel
from training.config import THRESHOLD_PERCENTILE
from training.threshold_calibration import calibrate_threshold_from_errors


def main() -> None:
    val_features_path = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2" / "val_44.npy"
    val_labels_path = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2" / "val_labels.npy"

    if not val_features_path.exists():
        raise FileNotFoundError(f"Validation features not found: {val_features_path}")

    X_val = np.load(val_features_path)
    y_val = np.load(val_labels_path) if val_labels_path.exists() else None
    if y_val is not None and np.any(y_val != 0):
        raise ValueError("Data leakage detected: validation labels contain non-benign samples!")

    out_dir = PROJECT_ROOT / "results" / "threshold_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)

    models_out = {}
    for m_key, cfg in MODEL_CONFIGS.items():
        ae = AutoencoderModel(
            name=cfg["name"],
            model_path=cfg["model_path"],
            threshold=0.0,  # Placeholder before calibration
            description=cfg["description"],
        )
        _, val_errors = ae.compute_reconstruction_error(X_val)
        calib = calibrate_threshold_from_errors(
            val_errors,
            percentile=float(THRESHOLD_PERCENTILE),
            y_val=y_val,
        )

        # Build compact log10 histogram of validation errors for fast dashboard visualization
        eps = 1e-12
        log_errs = np.log10(np.maximum(val_errors, eps))
        counts, bin_edges = np.histogram(log_errs, bins=40)

        models_out[m_key] = {
            "id": cfg["id"],
            "name": cfg["name"],
            "model_path": str(Path(cfg["model_path"]).relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "calibration_method": f"{float(THRESHOLD_PERCENTILE):g}th Percentile of Benign Validation Reconstruction MSE",
            "threshold_method": calib["threshold_method"],
            "percentile": calib["percentile"],
            "validation_records": calib["validation_records"],
            "validation_labels": calib["validation_labels"],
            "test_data_accessed": False,
            "threshold": calib["threshold"],
            "previous_configured_threshold": float(cfg["threshold"]),
            "validation_false_positive_rate": calib["validation_false_positive_rate"],
            "validation_anomalies_flagged": int(np.sum(val_errors > calib["threshold"])),
            "error_summary": calib["error_summary"],
            "log10_histogram": {
                "counts": [int(c) for c in counts],
                "bin_edges": [float(b) for b in bin_edges],
            },
        }
        print(
            f"[CALIBRATED] {m_key}: tau={calib['threshold']:.16e} | "
            f"val_n={calib['validation_records']} | val_FPR={calib['validation_false_positive_rate']*100:.4f}%"
        )

    payload = {
        "timestamp": datetime.now().isoformat(),
        "formula": "tau = Percentile_p({ MSE(x_i, f(x_i)) : x_i in D_val_benign })",
        "mse_definition": "mean((x_f32 - recon_f32)^2) computed in float64",
        "default_percentile": float(THRESHOLD_PERCENTILE),
        "validation_source": "preprocessing/scaled_numeric_v2/val_44.npy",
        "validation_records": int(len(X_val)),
        "test_data_accessed": False,
        "models": models_out,
    }

    out_path = out_dir / "calibrated_thresholds.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved unified threshold calibration metadata -> {out_path}")


if __name__ == "__main__":
    main()
