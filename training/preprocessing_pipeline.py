"""
Preprocessing & Feature Mapping Pipeline.

Enforces the canonical 44-feature Edge-IIoTset schema (FEATURE_COLUMNS_44),
fits MinMaxScaler strictly on benign training data (no clipping, zero test leakage),
and applies identical scaling transformations to validation and test splits.
"""
from typing import Tuple, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from training.config import FEATURE_COLUMNS_44, SCALER_PATH


def extract_canonical_features(df: pd.DataFrame) -> np.ndarray:
    """Extracts the exact 44 canonical numerical features in fixed order."""
    missing = [c for c in FEATURE_COLUMNS_44 if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required canonical features: {missing}")
    return df[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32)


def fit_benign_scaler(X_train_benign: np.ndarray, save_path: Optional[str] = None) -> MinMaxScaler:
    """
    Fits MinMaxScaler strictly on 100% benign training records.
    Uses feature_range=(0, 1) and clip=False matching preprocessing/scaled_numeric_v2/transformation_metadata.json.
    """
    if X_train_benign.shape[1] != 44:
        raise ValueError(f"Expected 44 features, got {X_train_benign.shape[1]}")

    scaler = MinMaxScaler(feature_range=(0, 1), clip=False)
    scaler.fit(X_train_benign)

    if save_path is not None:
        joblib.dump(scaler, save_path)
    return scaler


def load_pretrained_scaler(scaler_path=SCALER_PATH) -> MinMaxScaler:
    """Loads the existing training-fitted MinMaxScaler."""
    return joblib.load(scaler_path)


def transform_splits(
    scaler: MinMaxScaler,
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Applies training-fitted MinMaxScaler uniformly across splits without refitting."""
    X_train_scaled = scaler.transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32) if X_test is not None else None
    return X_train_scaled, X_val_scaled, X_test_scaled


def raw_50_to_scaled_44(X_raw_50: np.ndarray) -> np.ndarray:
    """
    Applies the verified 50-to-44 feature selection, NaN/Inf training-median
    imputation, binary constant-feature deviation, log1p transform, and
    benign-fitted MinMaxScaler transformation via the canonical FedSCADAPreprocessor.
    """
    from preprocessing.pipeline import get_preprocessor

    return get_preprocessor().transform_raw_50(X_raw_50)
