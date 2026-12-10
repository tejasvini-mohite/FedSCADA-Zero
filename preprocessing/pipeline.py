"""
Centralized, Reusable 44-Feature Preprocessing Pipeline for FedSCADA-Zero.

Implements the verified Edge-IIoTset transformation:
- 9 constant benign features: binary deviation (x != train_baseline) -> {0.0, 1.0}
- 35 variable features: log1p(max(x, 0)) followed by MinMaxScaler fitted on benign training data only
- Missing-value imputation using training medians only
- Exact canonical 44-feature ordering and float32 output without silent clipping
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_V2_DIR = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2"
DEFAULT_SELECTION_50_PATH = PROJECT_ROOT / "preprocessing" / "final_feature_selection.json"
DEFAULT_CLEAN_META_PATH = PROJECT_ROOT / "preprocessing" / "clean_numeric" / "feature_metadata.json"


class FedSCADAPreprocessor:
    """Deterministic, zero-leakage 44-feature preprocessor for train, val, test, and live CSV."""

    def __init__(
        self,
        feature_columns: List[str],
        constant_features: List[str],
        training_medians: Dict[str, float],
        scaler: Optional[MinMaxScaler] = None,
        constant_baselines: Optional[np.ndarray] = None,
    ) -> None:
        if len(feature_columns) != 44:
            raise ValueError(f"Expected 44 features, got {len(feature_columns)}")
        self.feature_columns: List[str] = list(feature_columns)
        self.constant_features: List[str] = list(constant_features)
        self.const_set = set(self.constant_features)
        self.var_mask: np.ndarray = np.array([f not in self.const_set for f in self.feature_columns], dtype=bool)
        self.const_mask: np.ndarray = ~self.var_mask

        self.training_medians: Dict[str, float] = {f: float(training_medians.get(f, 0.0)) for f in self.feature_columns}
        self._median_vec: np.ndarray = np.array(
            [self.training_medians[f] for f in self.feature_columns], dtype=np.float32
        )
        self.constant_baselines: np.ndarray = (
            np.asarray(constant_baselines, dtype=np.float32)
            if constant_baselines is not None
            else np.zeros(int(self.const_mask.sum()), dtype=np.float32)
        )
        self.scaler: Optional[MinMaxScaler] = scaler

    @classmethod
    def from_artifacts(cls, v2_dir: Path = DEFAULT_V2_DIR) -> "FedSCADAPreprocessor":
        """Loads the verified scaler and transformation metadata from disk."""
        v2_dir = Path(v2_dir)
        meta_path = v2_dir / "transformation_metadata.json"
        scaler_path = v2_dir / "scaler.joblib"
        if not meta_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(f"Missing preprocessing artifacts in {v2_dir}")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        with open(DEFAULT_CLEAN_META_PATH, "r", encoding="utf-8") as f:
            clean_meta = json.load(f)

        scaler = joblib.load(scaler_path)
        return cls(
            feature_columns=meta["features"],
            constant_features=meta["constant_feature_names"],
            training_medians=clean_meta["training_medians"],
            scaler=scaler,
            constant_baselines=meta.get("constant_baselines"),
        )

    def _impute_nonfinite(self, X: np.ndarray) -> np.ndarray:
        """Replaces NaN and +/-Inf values using training-fitted medians only."""
        out = np.asarray(X, dtype=np.float32).copy()
        bad_mask = ~np.isfinite(out)
        if bad_mask.any():
            out[bad_mask] = np.take(self._median_vec, np.where(bad_mask)[1])
        return out

    def _impute_nans(self, X: np.ndarray) -> np.ndarray:
        """Backward-compatible alias for _impute_nonfinite."""
        return self._impute_nonfinite(X)

    def _apply_pre_scale_transform(self, X_44: np.ndarray) -> np.ndarray:
        X = self._impute_nonfinite(X_44)
        X[:, self.var_mask] = np.log1p(np.maximum(X[:, self.var_mask], 0.0))
        X[:, self.const_mask] = (X[:, self.const_mask] != self.constant_baselines).astype(np.float32)
        return X

    def fit(self, X_train_44: np.ndarray, y_train: Optional[np.ndarray] = None) -> "FedSCADAPreprocessor":
        """Fits medians, constant baselines, and MinMaxScaler on benign training data only."""
        if y_train is not None and np.any(np.asarray(y_train) != 0):
            raise ValueError("Data leakage detected: training set contains non-benign labels.")

        X_arr = np.asarray(X_train_44, dtype=np.float32).copy()
        if X_arr.ndim != 2 or X_arr.shape[1] != 44:
            raise ValueError(f"Expected (N, 44) array, got {X_arr.shape}")

        # Convert +/-Inf to NaN before computing training medians so infinities cannot skew medians
        inf_mask = np.isinf(X_arr)
        if inf_mask.any():
            X_arr[inf_mask] = np.nan

        medians = np.nanmedian(X_arr, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)
        self._median_vec = medians
        self.training_medians = {f: float(m) for f, m in zip(self.feature_columns, medians)}
        self.constant_baselines = medians[self.const_mask].copy()

        X_pre = self._apply_pre_scale_transform(X_arr)
        self.scaler = MinMaxScaler(feature_range=(0, 1), clip=False)
        self.scaler.fit(X_pre)
        return self

    def transform_44(self, X_raw_44: np.ndarray, chunk_size: int = 200_000) -> np.ndarray:
        """Transforms a (N, 44) raw numeric array into float32 model-ready features (no clipping)."""
        if self.scaler is None:
            raise RuntimeError("Preprocessor scaler is not fitted or loaded.")
        X_arr = np.asarray(X_raw_44, dtype=np.float32)
        if X_arr.ndim != 2 or X_arr.shape[1] != 44:
            raise ValueError(f"Expected (N, 44) array, got {X_arr.shape}")

        n = X_arr.shape[0]
        if n <= chunk_size:
            X_pre = self._apply_pre_scale_transform(X_arr)
            return self.scaler.transform(X_pre).astype(np.float32)

        out = np.empty((n, 44), dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            X_pre = self._apply_pre_scale_transform(X_arr[start:end])
            out[start:end] = self.scaler.transform(X_pre).astype(np.float32)
        return out

    def extract_44_from_50(self, X_raw_50: np.ndarray) -> np.ndarray:
        """Extracts the canonical 44 features in exact order from 50-column raw_numeric arrays."""
        with open(DEFAULT_SELECTION_50_PATH, "r", encoding="utf-8") as f:
            cols_50 = json.load(f)["input_features"]
        idx_44 = [cols_50.index(col) for col in self.feature_columns]
        return np.asarray(X_raw_50[:, idx_44], dtype=np.float32)

    def transform_raw_50(self, X_raw_50: np.ndarray, chunk_size: int = 200_000) -> np.ndarray:
        """Selects the 44 features from 50-column raw_numeric arrays and applies the full transform."""
        with open(DEFAULT_SELECTION_50_PATH, "r", encoding="utf-8") as f:
            cols_50 = json.load(f)["input_features"]
        idx_44 = [cols_50.index(col) for col in self.feature_columns]
        n = X_raw_50.shape[0]
        out = np.empty((n, 44), dtype=np.float32)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sub_44 = np.asarray(X_raw_50[start:end, idx_44], dtype=np.float32)
            X_pre = self._apply_pre_scale_transform(sub_44)
            out[start:end] = self.scaler.transform(X_pre).astype(np.float32)
        return out

    def transform_live_dataframe(
        self,
        df: pd.DataFrame,
        allow_extra_columns: bool = False,
    ) -> Tuple[bool, str, np.ndarray]:
        """Validates, reorders, and transforms a raw 44-feature DataFrame for live inference."""
        if df is None or df.empty:
            return False, "Input DataFrame is empty.", np.empty((0, 44), dtype=np.float32)

        clean_cols = [str(c).strip().strip('"').strip("'") for c in df.columns]
        lower_cols = [c.lower() for c in clean_cols]

        # Reject forbidden ground-truth label columns
        forbidden_labels = {"attack_type", "attack_label", "label", "target", "class", "y", "is_attack"}
        found_labels = [c for c in clean_cols if c.lower() in forbidden_labels]
        if found_labels:
            return (
                False,
                f"Label column(s) rejected: {found_labels}. Live preprocessing requires unlabeled features.",
                np.empty((0, 44), dtype=np.float32),
            )

        # Reject duplicate columns (exact or case-insensitive)
        if len(lower_cols) != len(set(lower_cols)):
            return False, "Duplicate column names detected in input DataFrame.", np.empty((0, 44), dtype=np.float32)

        lower_map = {c.lower(): c for c in clean_cols}
        missing = [f for f in self.feature_columns if f.lower() not in lower_map]
        if missing:
            return False, f"Missing required features: {missing[:5]}", np.empty((0, 44), dtype=np.float32)

        canonical_lower = {f.lower() for f in self.feature_columns}
        extra = [c for c in clean_cols if c.lower() not in canonical_lower]
        if extra and not allow_extra_columns:
            return False, f"Unexpected column(s) detected: {extra[:5]}", np.empty((0, 44), dtype=np.float32)

        df_clean = df.copy()
        df_clean.columns = clean_cols
        ordered_cols = [lower_map[f.lower()] for f in self.feature_columns]
        sub = df_clean[ordered_cols].apply(pd.to_numeric, errors="coerce")
        arr = self.transform_44(sub.to_numpy(dtype=np.float32))
        return True, "Validated and preprocessed 44 features.", arr

    def export_scaler_params(self) -> Dict[str, object]:
        """Returns version-independent MinMaxScaler parameters as JSON-serializable dict."""
        if self.scaler is None:
            raise RuntimeError("Scaler is not fitted or loaded.")
        return {
            "feature_range": list(self.scaler.feature_range),
            "clip": bool(self.scaler.clip),
            "n_features_in": int(self.scaler.n_features_in_),
            "n_samples_seen": int(self.scaler.n_samples_seen_),
            "data_min": [float(v) for v in self.scaler.data_min_],
            "data_max": [float(v) for v in self.scaler.data_max_],
            "data_range": [float(v) for v in self.scaler.data_range_],
            "scale": [float(v) for v in self.scaler.scale_],
            "min": [float(v) for v in self.scaler.min_],
        }

    def save(self, output_dir: Path = DEFAULT_V2_DIR) -> None:
        """Persists scaler and metadata so preprocessing is reproducible across restarts."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if self.scaler is None:
            raise RuntimeError("Cannot save unfitted preprocessor.")
        joblib.dump(self.scaler, output_dir / "scaler.joblib")
        meta = {
            "features": self.feature_columns,
            "constant_feature_names": self.constant_features,
            "variable_feature_count": int(self.var_mask.sum()),
            "constant_feature_count": int(self.const_mask.sum()),
            "constant_feature_method": "Binary deviation from benign training value",
            "variable_feature_method": "log1p followed by MinMaxScaler",
            "scaler_fitted_on": "Benign training data only",
            "clipping": False,
            "constant_baselines": [float(v) for v in self.constant_baselines],
            "training_medians": self.training_medians,
        }
        with open(output_dir / "transformation_metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


_CACHED_PREPROCESSOR: Optional[FedSCADAPreprocessor] = None


def get_preprocessor() -> FedSCADAPreprocessor:
    """Returns a cached FedSCADAPreprocessor loaded from preprocessing/scaled_numeric_v2."""
    global _CACHED_PREPROCESSOR
    if _CACHED_PREPROCESSOR is None:
        _CACHED_PREPROCESSOR = FedSCADAPreprocessor.from_artifacts()
    return _CACHED_PREPROCESSOR
