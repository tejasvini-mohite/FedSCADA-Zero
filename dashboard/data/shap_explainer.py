"""
Dynamic SHAP Explainability Engine for FedSCADA-Zero.

Computes genuine Shapley Additive exPlanations (SHAP) on the Autoencoder's
reconstruction error (MSE) using shap.KernelExplainer and a benign background
dataset summarized with shap.kmeans.
"""
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

try:
    import shap
    SHAP_AVAILABLE = True
    SHAP_IMPORT_ERROR = ""
except ImportError as exc:
    shap = None
    SHAP_AVAILABLE = False
    SHAP_IMPORT_ERROR = str(exc)

from dashboard.config.app_config import (
    BENIGN_DEMO_PATH,
    ATTACK_DEMO_PATH,
    FEATURE_COLUMNS_44,
    MODEL_CONFIGS,
)
from dashboard.data.model_loader import get_model

_BACKGROUND_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}
_EXPLAINER_CACHE: Dict[str, Any] = {}
_GLOBAL_COMP_CACHE: Dict[Tuple[int, int, int], pd.DataFrame] = {}


def load_benign_background(
    max_samples: int = 200,
    n_clusters: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """
    Loads benign telemetry samples and summarizes them with shap.kmeans
    for fast, reproducible KernelSHAP background estimation.
    """
    if not SHAP_AVAILABLE:
        raise RuntimeError(f"SHAP library is not installed: {SHAP_IMPORT_ERROR}")

    cache_key = (max_samples, n_clusters, seed)
    if cache_key in _BACKGROUND_CACHE:
        return _BACKGROUND_CACHE[cache_key]

    if not BENIGN_DEMO_PATH.exists():
        raise FileNotFoundError(f"Benign background dataset not found at: {BENIGN_DEMO_PATH}")

    b_df = pd.read_csv(BENIGN_DEMO_PATH)
    missing = [c for c in FEATURE_COLUMNS_44 if c not in b_df.columns]
    if missing:
        raise ValueError(f"Benign background dataset missing features: {missing[:5]}")

    X_benign = b_df[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32)
    if not np.all(np.isfinite(X_benign)):
        raise ValueError("Benign background dataset contains NaN or Inf values.")

    rng = np.random.default_rng(seed)
    n_avail = len(X_benign)
    sample_size = min(max_samples, n_avail)
    idx = rng.choice(n_avail, size=sample_size, replace=False)
    X_sub = X_benign[idx]

    k = min(n_clusters, len(X_sub))
    np.random.seed(seed)
    summary = shap.kmeans(X_sub, k)
    bg_data = np.asarray(summary.data, dtype=np.float32)

    _BACKGROUND_CACHE[cache_key] = bg_data
    return bg_data


def get_shap_explainer(model_key: str, seed: int = 42):
    """Creates and caches a shap.KernelExplainer for the specified Autoencoder's MSE."""
    if not SHAP_AVAILABLE:
        raise RuntimeError(f"SHAP library is not installed: {SHAP_IMPORT_ERROR}")

    if model_key in _EXPLAINER_CACHE:
        return _EXPLAINER_CACHE[model_key]

    model = get_model(model_key)
    bg_data = load_benign_background(seed=seed)

    def mse_fn(X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        _, mse = model.compute_reconstruction_error(X_arr)
        return mse

    np.random.seed(seed)
    explainer = shap.KernelExplainer(mse_fn, bg_data)
    _EXPLAINER_CACHE[model_key] = explainer
    return explainer


def explain_records(
    model_key: str,
    X_records: np.ndarray,
    nsamples: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes dynamic SHAP values explaining each feature's contribution to
    Autoencoder reconstruction MSE for the given (N, 44) input records.
    """
    if not SHAP_AVAILABLE:
        raise RuntimeError(f"SHAP library is not installed: {SHAP_IMPORT_ERROR}")

    X_arr = np.asarray(X_records, dtype=np.float32)
    if X_arr.ndim != 2 or X_arr.shape[1] != len(FEATURE_COLUMNS_44):
        raise ValueError(f"Expected shape (N, {len(FEATURE_COLUMNS_44)}), got {X_arr.shape}.")
    if len(X_arr) == 0:
        raise ValueError("Cannot compute SHAP explanations for 0 records.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Input records contain NaN or Inf values.")

    model = get_model(model_key)
    pred_out = model.predict(X_arr)
    explainer = get_shap_explainer(model_key, seed=seed)

    np.random.seed(seed)
    raw_sv = explainer.shap_values(X_arr, nsamples=nsamples, silent=True)
    shap_values = np.asarray(raw_sv, dtype=np.float64)
    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(1, -1)

    expected_val = float(np.asarray(explainer.expected_value).item())

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    mean_signed = np.mean(shap_values, axis=0)
    global_df = pd.DataFrame({
        "Feature": FEATURE_COLUMNS_44,
        "Mean_Abs_SHAP": mean_abs,
        "Mean_Signed_SHAP": mean_signed,
    }).sort_values(by="Mean_Abs_SHAP", ascending=False).reset_index(drop=True)

    return {
        "model_key": model_key,
        "model_name": model.name,
        "feature_names": list(FEATURE_COLUMNS_44),
        "X_records": X_arr,
        "shap_values": shap_values,
        "expected_value": expected_val,
        "reconstruction_errors": pred_out["reconstruction_errors"].astype(np.float64),
        "threshold": float(pred_out["threshold"]),
        "is_attack": pred_out["is_attack"],
        "predictions": pred_out["predictions"],
        "global_importance_df": global_df,
    }


def build_record_explanation_df(explanation: Dict[str, Any], record_idx: int) -> pd.DataFrame:
    """Builds a sorted feature-contribution DataFrame for a single explained record."""
    n_records = len(explanation["X_records"])
    if record_idx < 0 or record_idx >= n_records:
        raise IndexError(f"record_idx {record_idx} out of range [0, {n_records - 1}].")

    x_row = explanation["X_records"][record_idx]
    sv_row = explanation["shap_values"][record_idx]
    mse_val = float(explanation["reconstruction_errors"][record_idx])
    thresh_val = float(explanation["threshold"])
    pred_label = "ANOMALY" if bool(explanation["is_attack"][record_idx]) else "NORMAL"

    df = pd.DataFrame({
        "Feature": explanation["feature_names"],
        "Input_Value": x_row.astype(float),
        "SHAP_Value": sv_row.astype(float),
        "Abs_SHAP": np.abs(sv_row).astype(float),
        "Model_Name": explanation["model_name"],
        "Reconstruction_Error": mse_val,
        "Anomaly_Threshold": thresh_val,
        "Prediction": pred_label,
    }).sort_values(by="Abs_SHAP", ascending=False).reset_index(drop=True)
    return df


def compute_global_shap_comparison(
    n_samples: int = 15,
    nsamples: int = 128,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Computes genuine mean |SHAP| feature importance across all 3 trained models
    on held-out attack telemetry samples.
    """
    cache_key = (n_samples, nsamples, seed)
    if cache_key in _GLOBAL_COMP_CACHE:
        return _GLOBAL_COMP_CACHE[cache_key].copy()

    if not ATTACK_DEMO_PATH.exists():
        raise FileNotFoundError(f"Held-out attack demo dataset not found at: {ATTACK_DEMO_PATH}")

    a_df = pd.read_csv(ATTACK_DEMO_PATH)
    X_eval = a_df[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32)[:n_samples]

    col_map = {
        "Centralized Autoencoder": "Importance_Centralized",
        "IID Federated FedAvg": "Importance_IID",
        "Non-IID FedAvg Recovery": "Importance_NonIID",
        "Non-IID FedProx (μ=0.001)": "Importance_FedProx",
    }

    result_df = pd.DataFrame({"Feature": FEATURE_COLUMNS_44})
    for m_key, col_name in col_map.items():
        if m_key in MODEL_CONFIGS:
            exp = explain_records(m_key, X_eval, nsamples=nsamples, seed=seed)
            result_df[col_name] = np.mean(np.abs(exp["shap_values"]), axis=0)

    result_df = result_df.sort_values(by="Importance_IID", ascending=False).head(15).reset_index(drop=True)
    _GLOBAL_COMP_CACHE[cache_key] = result_df
    return result_df.copy()
