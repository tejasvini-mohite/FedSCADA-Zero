"""
Model Loader and Anomaly Detection Inference Engine.
Loads trained Autoencoders directly from .keras archives using H5/NumPy,
validates uploaded CSVs for exact 44-feature schema, and executes real-time inference.
"""
import io
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple, Any

import h5py
import numpy as np
import pandas as pd

from dashboard.config.app_config import FEATURE_COLUMNS_44, MODEL_CONFIGS
from preprocessing.pipeline import get_preprocessor


EXPECTED_LAYER_SHAPES = [((44, 32), (32,)), ((32, 16), (16,)), ((16, 32), (32,)), ((32, 44), (44,))]
EXPECTED_TOTAL_PARAMS = 3964
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_UPLOAD_ROWS = 100_000


class AutoencoderModel:
    """Lightweight, ultra-fast Autoencoder inference engine using extracted weights."""

    def __init__(self, name: str, model_path: Path, threshold: float, description: str):
        if threshold is None or not np.isfinite(float(threshold)) or float(threshold) < 0.0:
            raise ValueError(f"Invalid or missing anomaly threshold for model '{name}'.")
        self.name = name
        self.model_path = model_path
        self.threshold = float(threshold)
        self.description = description
        self.weights: List[Tuple[np.ndarray, np.ndarray]] = []
        self.input_dim = 44
        self.total_params = 0
        self.is_loaded = False
        self._load_weights()

    def _load_weights(self):
        """Extracts and validates dense layer weights and biases from the .keras zip archive."""
        model_p = Path(self.model_path)
        if not model_p.exists() or not model_p.is_file():
            raise FileNotFoundError(f"Model checkpoint for '{self.name}' is missing.")

        try:
            with zipfile.ZipFile(model_p, "r") as z:
                if "model.weights.h5" not in z.namelist():
                    raise ValueError(f"Corrupted model archive for '{self.name}': missing weights payload.")
                weights_bytes = z.read("model.weights.h5")
                bio = io.BytesIO(weights_bytes)
                with h5py.File(bio, "r") as h5f:
                    if "layers" not in h5f:
                        raise ValueError(f"Corrupted weights file for '{self.name}': missing layers group.")
                    dense_keys = [k for k in h5f["layers"].keys() if "dense" in k.lower()]

                    def get_order(k):
                        parts = k.split("_")
                        if len(parts) == 1:
                            return 0
                        try:
                            return int(parts[1])
                        except ValueError:
                            return 0

                    dense_keys.sort(key=get_order)
                    if len(dense_keys) != len(EXPECTED_LAYER_SHAPES):
                        raise ValueError(
                            f"Incompatible architecture for '{self.name}': expected {len(EXPECTED_LAYER_SHAPES)} dense layers, found {len(dense_keys)}."
                        )

                    total_p = 0
                    loaded_weights: List[Tuple[np.ndarray, np.ndarray]] = []
                    for idx, dk in enumerate(dense_keys):
                        w = np.array(h5f["layers"][dk]["vars"]["0"], dtype=np.float32)
                        b = np.array(h5f["layers"][dk]["vars"]["1"], dtype=np.float32)
                        exp_w_shape, exp_b_shape = EXPECTED_LAYER_SHAPES[idx]
                        if w.shape != exp_w_shape or b.shape != exp_b_shape:
                            raise ValueError(
                                f"Incompatible layer shape in '{self.name}' layer {idx}: expected {(exp_w_shape, exp_b_shape)}, got {(w.shape, b.shape)}."
                            )
                        if not np.all(np.isfinite(w)) or not np.all(np.isfinite(b)):
                            raise ValueError(f"Non-finite (NaN/Inf) weights detected in '{self.name}' layer {idx}.")
                        loaded_weights.append((w, b))
                        total_p += w.size + b.size

                    if total_p != EXPECTED_TOTAL_PARAMS:
                        raise ValueError(
                            f"Parameter count mismatch in '{self.name}': expected {EXPECTED_TOTAL_PARAMS}, got {total_p}."
                        )

                    self.weights = loaded_weights
                    self.total_params = total_p
                    self.is_loaded = True
        except (zipfile.BadZipFile, OSError, KeyError) as exc:
            raise ValueError(f"Corrupted or unreadable model file for '{self.name}'.") from exc

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Executes forward pass through the Autoencoder in float32."""
        h = np.asarray(X, dtype=np.float32)
        n_layers = len(self.weights)
        for i, (w, b) in enumerate(self.weights):
            h = np.dot(h, w) + b
            if i < n_layers - 1:
                # ReLU activation on hidden layers
                h = np.maximum(0.0, h)
            # Final output layer uses linear activation
        return h

    def compute_reconstruction_error(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Computes reconstructed output and per-record MSE deterministically across float32/float64 inputs."""
        X_f32 = np.asarray(X, dtype=np.float32)
        recon = self.forward(X_f32)
        mse = np.mean((X_f32 - recon) ** 2, axis=1).astype(np.float64)
        return recon, mse

    def predict(self, X: np.ndarray) -> Dict[str, Any]:
        """Runs anomaly detection inference, computes MSE, and compares with threshold."""
        if self.threshold is None or not np.isfinite(self.threshold) or self.threshold < 0.0:
            raise ValueError(f"Missing or non-finite threshold for model '{self.name}'.")
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.input_dim:
            raise ValueError(f"Expected 2D input with {self.input_dim} features, got shape {X_arr.shape}.")
        if len(X_arr) == 0:
            return {
                "model_name": self.name,
                "reconstructed": np.empty((0, self.input_dim), dtype=np.float32),
                "reconstruction_errors": np.empty((0,), dtype=np.float64),
                "predictions": np.empty((0,), dtype=np.int32),
                "is_attack": np.empty((0,), dtype=bool),
                "threshold": self.threshold,
                "total_samples": 0,
                "normal_count": 0,
                "attack_count": 0,
                "attack_rate_pct": 0.0,
                "mean_mse": 0.0,
                "max_mse": 0.0,
                "min_mse": 0.0,
                "elapsed_seconds": 0.0,
                "latency_us_per_sample": 0.0,
            }
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("Input array contains NaN or Inf values; inference aborted.")

        start_time = time.perf_counter()
        recon, mse = self.compute_reconstruction_error(X_arr)
        elapsed_sec = time.perf_counter() - start_time

        is_attack = mse > self.threshold
        predictions = np.where(is_attack, 1, 0)

        latency_per_sample_us = (elapsed_sec / max(1, len(X))) * 1_000_000

        return {
            "model_name": self.name,
            "reconstructed": recon,
            "reconstruction_errors": mse,
            "predictions": predictions,
            "is_attack": is_attack,
            "threshold": self.threshold,
            "total_samples": len(X),
            "normal_count": int(np.sum(~is_attack)),
            "attack_count": int(np.sum(is_attack)),
            "attack_rate_pct": float(np.mean(is_attack) * 100),
            "mean_mse": float(np.mean(mse)),
            "max_mse": float(np.max(mse)),
            "min_mse": float(np.min(mse)),
            "elapsed_seconds": elapsed_sec,
            "latency_us_per_sample": latency_per_sample_us,
        }


# Cache loaded model instances
_LOADED_MODELS: Dict[str, AutoencoderModel] = {}

def get_model(model_key: str) -> AutoencoderModel:
    """Retrieves or loads the specified Autoencoder model."""
    if model_key not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model key: {model_key}. Available: {list(MODEL_CONFIGS.keys())}")

    if model_key not in _LOADED_MODELS:
        cfg = MODEL_CONFIGS[model_key]
        if "threshold" not in cfg or cfg["threshold"] is None:
            raise ValueError(f"Threshold is missing from configuration for model '{model_key}'.")
        _LOADED_MODELS[model_key] = AutoencoderModel(
            name=cfg["name"],
            model_path=cfg["model_path"],
            threshold=cfg["threshold"],
            description=cfg["description"],
        )
    return _LOADED_MODELS[model_key]


def predict_anomalies(model_key: str, X: np.ndarray) -> Dict[str, Any]:
    """
    Shared prediction entrypoint used across all dashboard evaluations and live detection.
    Returns reconstruction errors, binary predictions, threshold, and model name.
    """
    model = get_model(model_key)
    out = model.predict(X)
    out["model_key"] = model_key
    return out


def validate_input_csv(df: pd.DataFrame) -> Tuple[bool, str, np.ndarray]:
    """
    Validates that the uploaded CSV contains strictly the 44 preprocessed numerical features.
    Rejects missing features, extra/unexpected columns, label columns, duplicates,
    non-numeric values, and NaN/Inf. Reorders columns into canonical 44-feature order.
    Returns: (is_valid, error_message, numpy_array)
    """
    if df is None or df.empty:
        return False, "Uploaded CSV file is empty or contains no data rows.", np.empty((0, 44))

    # Clean whitespace and quotes from column names on a shallow copy
    df = df.copy()
    df.columns = [str(c).strip().strip('"').strip("'") for c in df.columns]

    # 1. Explicitly reject forbidden ground-truth label columns
    forbidden_labels = {"attack_type", "attack_label", "label", "target", "class", "y", "is_attack"}
    found_labels = [c for c in df.columns if str(c).lower() in forbidden_labels]
    if found_labels:
        return (
            False,
            f"Label column(s) rejected: Found forbidden ground-truth label column(s) [{', '.join(found_labels)}]. "
            f"Live inference requires strictly unlabeled 44-feature telemetry.",
            np.empty((0, 44)),
        )

    # 2. Reject duplicate columns (exact or case-insensitive)
    lower_cols = [str(c).lower() for c in df.columns]
    if df.columns.duplicated().any() or len(lower_cols) != len(set(lower_cols)):
        seen = set()
        dups = []
        for c in df.columns:
            cl = str(c).lower()
            if cl in seen and c not in dups:
                dups.append(str(c))
            seen.add(cl)
        return (
            False,
            f"Duplicate column(s) detected: [{', '.join(dups[:6])}]. "
            f"Each of the 44 input features must appear exactly once.",
            np.empty((0, 44)),
        )

    # 3. Strict 44-column count check (reject both < 44 and > 44)
    canonical_lower_set = {f.lower() for f in FEATURE_COLUMNS_44}
    if df.shape[1] != 44:
        missing_preview = [c for c in FEATURE_COLUMNS_44 if c.lower() not in set(lower_cols)]
        extra_preview = [c for c in df.columns if c.lower() not in canonical_lower_set]
        details = []
        if missing_preview:
            details.append(f"Missing {len(missing_preview)} required feature(s): {', '.join(missing_preview[:5])}")
        if extra_preview:
            details.append(f"Unexpected column(s) ({len(extra_preview)}): {', '.join(extra_preview[:5])}")
        detail_str = (" " + " | ".join(details)) if details else ""
        return (
            False,
            f"Invalid column count: The model requires strictly 44 features, but the uploaded CSV contains {df.shape[1]} columns.{detail_str}",
            np.empty((0, 44)),
        )

    # 4. Case-insensitive header mapping if exact set matches
    col_lower_map = {str(c).lower(): c for c in df.columns}
    if set(col_lower_map.keys()) == canonical_lower_set:
        df = df.rename(columns={col_lower_map[f.lower()]: f for f in FEATURE_COLUMNS_44})

    # 5. Verify exact canonical feature names & FedSCADAPreprocessor parity
    prep = get_preprocessor()
    if prep.feature_columns != FEATURE_COLUMNS_44:
        return False, "Internal schema mismatch between dashboard config and FedSCADAPreprocessor.", np.empty((0, 44))
    missing = [c for c in FEATURE_COLUMNS_44 if c not in df.columns]
    extra = [c for c in df.columns if c not in FEATURE_COLUMNS_44]
    if missing or extra:
        err = "Feature column mismatch:\n"
        if missing:
            err += f"- Missing {len(missing)} expected feature(s): {', '.join(missing[:6])}\n"
        if extra:
            err += f"- Unexpected column(s) ({len(extra)}): {', '.join(extra[:6])}\n"
        err += "Please ensure the CSV includes strictly the 44 canonical flow feature headers."
        return False, err, np.empty((0, 44))

    # 6. Extract features in canonical 44-feature order
    df_44 = df[FEATURE_COLUMNS_44].copy()

    # Check non-numeric values
    try:
        arr = df_44.to_numpy(dtype=np.float32)
    except (ValueError, TypeError) as e:
        # Identify specific offending non-numeric columns
        bad_cols = []
        for c in FEATURE_COLUMNS_44:
            s_num = pd.to_numeric(df_44[c], errors="coerce")
            if s_num.isna().any() and not df_44[c].isna().any():
                bad_cols.append(c)
        if bad_cols:
            return False, f"Non-numeric data detected: Column(s) [{', '.join(bad_cols[:5])}] contain text/string values. All 44 features must be numerical.", np.empty((0, 44))
        return False, f"Non-numeric data detected: All 44 features must be numeric floats. Error: {str(e)}", np.empty((0, 44))

    # Check NaN or Inf
    if not np.all(np.isfinite(arr)):
        nan_mask = np.isnan(arr)
        inf_mask = np.isinf(arr)
        nan_count = int(np.sum(nan_mask))
        inf_count = int(np.sum(inf_mask))
        nan_cols = [FEATURE_COLUMNS_44[i] for i in np.where(nan_mask.any(axis=0))[0]]
        inf_cols = [FEATURE_COLUMNS_44[i] for i in np.where(inf_mask.any(axis=0))[0]]
        parts = []
        if nan_count:
            parts.append(f"{nan_count} NaNs in [{', '.join(nan_cols[:4])}]")
        if inf_count:
            parts.append(f"{inf_count} Infs in [{', '.join(inf_cols[:4])}]")
        return False, f"Invalid values detected: Found {'; '.join(parts)}. Input features must be finite numbers.", np.empty((0, 44))

    # 7. Verify preprocessed scaled_numeric_v2 invariants via FedSCADAPreprocessor
    # (a) The 9 constant-feature binary-deviation columns must be strictly in {0.0, 1.0}
    const_vals = arr[:, prep.const_mask]
    is_binary_const = np.isclose(const_vals, 0.0, atol=1e-5) | np.isclose(const_vals, 1.0, atol=1e-5)
    if not np.all(is_binary_const):
        bad_const = [prep.feature_columns[i] for i in np.where(prep.const_mask)[0] if not np.all(np.isclose(arr[:, i], 0.0, atol=1e-5) | np.isclose(arr[:, i], 1.0, atol=1e-5))]
        return (
            False,
            f"Unpreprocessed/invalid constant-feature values in [{', '.join(bad_const[:4])}]: "
            "This live interface expects verified, preprocessed 44-feature CSV data (binary {0, 1} for constant-deviation features).",
            np.empty((0, 44)),
        )

    # (b) Reject negative values or raw/unscaled feature magnitudes
    if float(np.min(arr)) < -1e-6 or float(np.max(arr)) > 20.0:
        return (
            False,
            "Unpreprocessed/out-of-range values detected: This live interface expects verified, preprocessed 44-feature CSV data "
            "(scaled_numeric_v2 schema). Raw unpreprocessed CSV data cannot be accepted directly.",
            np.empty((0, 44)),
        )

    return True, "", arr


def parse_binary_labels_strict(series: pd.Series) -> np.ndarray:
    """
    Strictly parses binary labels (0=Benign, 1=Attack).
    Never silently coerces unrecognized string attack labels to benign (0).
    """
    benign_tokens = {"0", "0.0", "benign", "normal"}
    attack_tokens = {"1", "1.0", "attack", "anomaly", "malicious"}
    out = np.empty(len(series), dtype=int)
    for i, val in enumerate(series):
        if pd.isna(val):
            raise ValueError(f"Missing label value at row {i}; cannot coerce NaN to benign.")
        s = str(val).strip().lower()
        if s in benign_tokens:
            out[i] = 0
        elif s in attack_tokens:
            out[i] = 1
        else:
            raise ValueError(f"Unrecognized string/non-binary label '{val}' at row {i}; refusing silent conversion to benign.")
    return out


def validate_uploaded_csv_bytes(
    file_name: str,
    file_bytes: bytes,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_rows: int = MAX_UPLOAD_ROWS,
) -> Tuple[bool, str, pd.DataFrame, str]:
    """
    Safely validates uploaded CSV file metadata, size, and row count before full schema validation.
    Returns: (is_ok, error_message, parsed_dataframe, sanitized_filename)
    """
    safe_name = Path(str(file_name or "upload.csv")).name
    if not safe_name.lower().endswith(".csv"):
        return False, "Invalid file type: Only .csv files are accepted.", pd.DataFrame(), safe_name
    if not file_bytes or len(file_bytes) == 0:
        return False, "Uploaded CSV file is empty (0 bytes).", pd.DataFrame(), safe_name
    if len(file_bytes) > max_bytes:
        return (
            False,
            f"Uploaded file exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
            pd.DataFrame(),
            safe_name,
        )
    try:
        df = pd.read_csv(io.BytesIO(file_bytes), nrows=max_rows + 1)
    except Exception:
        return False, "Unable to parse uploaded file as a valid UTF-8 CSV.", pd.DataFrame(), safe_name
    if len(df) > max_rows:
        return (
            False,
            f"Uploaded CSV exceeds maximum row limit ({max_rows:,} rows).",
            pd.DataFrame(),
            safe_name,
        )
    return True, "", df, safe_name
