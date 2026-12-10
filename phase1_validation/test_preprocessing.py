"""
Phase 1 Automated Preprocessing & Validation Test Suite for FedSCADA-Zero.

Covers all 14 required test categories:
1. Missing required columns
2. Unexpected columns
3. Incorrect feature ordering
4. NaN values
5. Infinite values
6. Categorical encoding / non-numeric rejection
7. Scaler consistency
8. Train-only preprocessing fitting
9. Duplicate-record detection
10. Label mapping
11. Reproducibility with fixed random seeds
12. Model input compatibility
13. Benign-only training data
14. Benign-only validation data
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.config.app_config import FEATURE_COLUMNS_44, MODEL_CONFIGS  # noqa: E402
from dashboard.data.model_loader import predict_anomalies, validate_input_csv  # noqa: E402
from preprocessing.pipeline import DEFAULT_V2_DIR, FedSCADAPreprocessor, get_preprocessor  # noqa: E402
from training.preprocessing_pipeline import raw_50_to_scaled_44  # noqa: E402

PHASE1_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PHASE1_DIR / "preprocessing_artifacts"


class TestPhase1Preprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prep = get_preprocessor()
        cls.phase1_prep = FedSCADAPreprocessor.from_artifacts(ARTIFACTS_DIR)
        cls.rng = np.random.default_rng(42)

    def _make_raw_df(self, n_rows: int = 8) -> pd.DataFrame:
        data = self.rng.uniform(0.0, 100.0, size=(n_rows, 44)).astype(np.float32)
        for j in np.where(self.prep.const_mask)[0]:
            data[:, j] = self.prep.constant_baselines[
                list(np.where(self.prep.const_mask)[0]).index(j)
            ]
        return pd.DataFrame(data, columns=FEATURE_COLUMNS_44)

    def test_01_missing_required_columns(self):
        df = self._make_raw_df().drop(columns=[FEATURE_COLUMNS_44[0], FEATURE_COLUMNS_44[10]])
        ok, msg, arr = self.prep.transform_live_dataframe(df)
        self.assertFalse(ok)
        self.assertIn("Missing required features", msg)
        self.assertEqual(arr.shape, (0, 44))

        ok_csv, msg_csv, _ = validate_input_csv(df)
        self.assertFalse(ok_csv)
        self.assertIn("Missing", msg_csv)

    def test_02_unexpected_columns(self):
        df = self._make_raw_df()
        df["unexpected_extra_col"] = 1.0
        ok, msg, arr = self.prep.transform_live_dataframe(df)
        self.assertFalse(ok)
        self.assertIn("Unexpected", msg)
        self.assertEqual(arr.shape, (0, 44))

        ok_csv, msg_csv, _ = validate_input_csv(df)
        self.assertFalse(ok_csv)
        self.assertIn("Unexpected", msg_csv)

    def test_03_incorrect_feature_ordering(self):
        df = self._make_raw_df()
        _, _, expected = self.prep.transform_live_dataframe(df)
        reversed_df = df[list(reversed(FEATURE_COLUMNS_44))]
        ok, _, reordered = self.prep.transform_live_dataframe(reversed_df)
        self.assertTrue(ok)
        self.assertTrue(np.allclose(expected, reordered, atol=1e-7))

        # validate_input_csv must reject raw unpreprocessed data and accept preprocessed shuffled data
        ok_raw_csv, _, _ = validate_input_csv(reversed_df)
        self.assertFalse(ok_raw_csv)

        scaled_reversed_df = pd.DataFrame(expected, columns=FEATURE_COLUMNS_44)[list(reversed(FEATURE_COLUMNS_44))]
        ok_csv, _, reordered_csv = validate_input_csv(scaled_reversed_df)
        self.assertTrue(ok_csv)
        self.assertTrue(np.allclose(expected, reordered_csv, atol=1e-7))

    def test_04_nan_values_imputed_with_training_medians(self):
        df = self._make_raw_df(n_rows=4)
        df.loc[1, "tcp.ack"] = np.nan
        df.loc[2, "tcp.dstport"] = np.nan
        ok, _, arr = self.prep.transform_live_dataframe(df)
        self.assertTrue(ok)
        self.assertTrue(np.all(np.isfinite(arr)))

        # Compare against explicitly substituting training medians
        df_manual = df.copy()
        df_manual.loc[1, "tcp.ack"] = self.prep.training_medians["tcp.ack"]
        df_manual.loc[2, "tcp.dstport"] = self.prep.training_medians["tcp.dstport"]
        _, _, arr_manual = self.prep.transform_live_dataframe(df_manual)
        self.assertTrue(np.allclose(arr, arr_manual, atol=1e-7))

        # Scaled CSV validator must reject NaNs
        ok_csv, msg_csv, _ = validate_input_csv(df)
        self.assertFalse(ok_csv)
        self.assertIn("NaNs", msg_csv)

    def test_05_infinite_values_handled_safely(self):
        df = self._make_raw_df(n_rows=4)
        df.loc[0, "tcp.ack"] = np.inf
        df.loc[1, "tcp.seq"] = -np.inf
        ok, _, arr = self.prep.transform_live_dataframe(df)
        self.assertTrue(ok)
        self.assertTrue(np.all(np.isfinite(arr)))

        # Verify training fit also ignores +/-Inf when computing medians
        X_train = self._make_raw_df(n_rows=50).to_numpy(dtype=np.float32, copy=True)
        X_train[0, 9] = np.inf
        X_train[1, 9] = -np.inf
        fresh = FedSCADAPreprocessor(
            FEATURE_COLUMNS_44, self.prep.constant_features, self.prep.training_medians
        ).fit(X_train, y_train=np.zeros(50, dtype=np.int8))
        out = fresh.transform_44(X_train)
        self.assertTrue(np.all(np.isfinite(out)))

        # Scaled CSV validator must reject Infs
        ok_csv, msg_csv, _ = validate_input_csv(df)
        self.assertFalse(ok_csv)
        self.assertIn("Infs", msg_csv)

    def test_06_categorical_encoding_and_non_numeric_rejection(self):
        with open(ARTIFACTS_DIR / "categorical_encoding_policy.json", "r", encoding="utf-8") as f:
            policy = json.load(f)
        self.assertIn("ip.src_host", policy["excluded_non_numeric_or_identifier_columns"])
        self.assertIn("http.request.method", policy["excluded_mixed_http_columns"])

        # Scaled CSV validator must reject string/categorical values
        df = self._make_raw_df(n_rows=4)
        df["tcp.flags"] = ["SYN", "ACK", "FIN", "RST"]
        ok_csv, msg_csv, _ = validate_input_csv(df)
        self.assertFalse(ok_csv)
        self.assertIn("Non-numeric", msg_csv)

    def test_07_scaler_consistency_and_no_clipping(self):
        self.assertFalse(self.phase1_prep.scaler.clip)
        with open(ARTIFACTS_DIR / "scaler_params.json", "r", encoding="utf-8") as f:
            sp = json.load(f)
        self.assertTrue(np.allclose(self.phase1_prep.scaler.data_min_, sp["data_min"], atol=1e-7))
        self.assertTrue(np.allclose(self.phase1_prep.scaler.data_max_, sp["data_max"], atol=1e-7))
        self.assertTrue(np.allclose(self.phase1_prep.scaler.scale_, sp["scale"], atol=1e-7))

        # Parity between phase1_validation artifacts and preprocessing/scaled_numeric_v2
        self.assertTrue(
            np.allclose(self.phase1_prep.scaler.scale_, self.prep.scaler.scale_, atol=1e-6)
        )
        raw_50 = np.load(PROJECT_ROOT / "preprocessing" / "raw_numeric" / "val_raw.npy", mmap_mode="r")[:500]
        self.assertTrue(
            np.allclose(
                self.phase1_prep.transform_raw_50(raw_50),
                raw_50_to_scaled_44(raw_50),
                atol=1e-6,
            )
        )

    def test_08_train_only_preprocessing_fitting(self):
        X_train = self._make_raw_df(n_rows=40).to_numpy(dtype=np.float32)
        X_val_extreme = self._make_raw_df(n_rows=20).to_numpy(dtype=np.float32) * 1000.0
        p1 = FedSCADAPreprocessor(FEATURE_COLUMNS_44, self.prep.constant_features, {}).fit(
            X_train, y_train=np.zeros(40, dtype=np.int8)
        )
        # Transforming extreme val/test data must NOT mutate scaler parameters
        before_max = p1.scaler.data_max_.copy()
        transformed_val = p1.transform_44(X_val_extreme)
        self.assertTrue(np.array_equal(before_max, p1.scaler.data_max_))
        self.assertGreater(float(transformed_val.max()), 1.0)

        # Fitting on attack labels must fail immediately
        with self.assertRaises(ValueError):
            FedSCADAPreprocessor(FEATURE_COLUMNS_44, self.prep.constant_features, {}).fit(
                X_train, y_train=np.array([0] * 39 + [1], dtype=np.int8)
            )

    def test_09_duplicate_record_detection(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]], dtype=np.float32)
        contig = np.ascontiguousarray(arr)
        view = contig.view(np.dtype((np.void, contig.dtype.itemsize * contig.shape[1]))).ravel()
        uniq = np.unique(view)
        self.assertEqual(len(uniq), 2)

        # Duplicate column names in live DataFrame must be rejected
        df = self._make_raw_df(n_rows=3)
        dup_df = pd.concat([df, df.iloc[:, :1]], axis=1)
        ok, msg, _ = self.prep.transform_live_dataframe(dup_df)
        self.assertFalse(ok)
        self.assertIn("Duplicate", msg)

    def test_10_label_mapping_and_leakage_rejection(self):
        manifest = np.load(DEFAULT_V2_DIR / "sample_metadata_manifest.npz")
        test_labels = np.load(DEFAULT_V2_DIR / "test_labels_corrected.npy")
        expected = np.isin(manifest["test_sample_ids"], manifest["attack_sample_ids"]).astype(np.int8)
        self.assertTrue(np.array_equal(test_labels, expected))

        # Forbidden label column must be rejected by both transform_live_dataframe and validate_input_csv
        df = self._make_raw_df(n_rows=3)
        df_lbl = df.copy()
        df_lbl["Attack_label"] = [0, 1, 0]
        ok, msg, _ = self.prep.transform_live_dataframe(df_lbl)
        self.assertFalse(ok)
        self.assertIn("Label", msg)
        ok_csv, _, _ = validate_input_csv(df_lbl)
        self.assertFalse(ok_csv)

    def test_11_reproducibility_with_fixed_seed(self):
        np.random.seed(42)
        x1 = np.random.rand(100, 44).astype(np.float32)
        np.random.seed(42)
        x2 = np.random.rand(100, 44).astype(np.float32)
        p1 = FedSCADAPreprocessor(FEATURE_COLUMNS_44, self.prep.constant_features, {}).fit(x1)
        p2 = FedSCADAPreprocessor(FEATURE_COLUMNS_44, self.prep.constant_features, {}).fit(x2)
        self.assertTrue(np.array_equal(p1.transform_44(x1), p2.transform_44(x2)))

    def test_12_model_input_compatibility(self):
        test_44 = np.load(DEFAULT_V2_DIR / "test_44.npy", mmap_mode="r")[:16]
        for model_key in MODEL_CONFIGS:
            res = predict_anomalies(model_key, np.array(test_44, dtype=np.float32))
            self.assertEqual(res["total_samples"], 16)
            self.assertTrue(np.all(np.isfinite(res["reconstruction_errors"])))

    def test_13_benign_only_training_data(self):
        train_labels = np.load(DEFAULT_V2_DIR / "train_labels.npy")
        self.assertEqual(len(train_labels), 1130950)
        self.assertEqual(int(np.sum(train_labels != 0)), 0)
        train_44 = np.load(DEFAULT_V2_DIR / "train_44.npy", mmap_mode="r")
        self.assertTrue(bool(np.all(np.isfinite(train_44))))

    def test_14_benign_only_validation_data(self):
        val_labels = np.load(DEFAULT_V2_DIR / "val_labels.npy")
        self.assertEqual(len(val_labels), 242346)
        self.assertEqual(int(np.sum(val_labels != 0)), 0)
        val_44 = np.load(DEFAULT_V2_DIR / "val_44.npy", mmap_mode="r")
        test_44 = np.load(DEFAULT_V2_DIR / "test_44.npy", mmap_mode="r")
        self.assertTrue(bool(np.all(np.isfinite(val_44))))
        self.assertTrue(bool(np.all(np.isfinite(test_44))))

    def test_15_nine_constant_features_verification(self):
        self.assertEqual(len(self.prep.constant_features), 9)
        const_indices = np.where(self.prep.const_mask)[0]
        self.assertEqual(len(const_indices), 9)

        # Verify each of the 9 constant features individually: baseline -> 0.0, deviation -> 1.0
        for pos, col_idx in enumerate(const_indices):
            baseline = float(self.prep.constant_baselines[pos])
            arr = np.zeros((4, 44), dtype=np.float32)
            arr[:, col_idx] = np.array([baseline, baseline + 1.0, baseline - 0.5, 42.0], dtype=np.float32)
            out = self.prep.transform_44(arr)
            self.assertEqual(float(out[0, col_idx]), 0.0, f"{self.prep.feature_columns[col_idx]} baseline failed")
            self.assertEqual(float(out[1, col_idx]), 1.0, f"{self.prep.feature_columns[col_idx]} +1 deviation failed")
            self.assertEqual(float(out[2, col_idx]), 1.0, f"{self.prep.feature_columns[col_idx]} -0.5 deviation failed")
            self.assertEqual(float(out[3, col_idx]), 1.0, f"{self.prep.feature_columns[col_idx]} 42.0 deviation failed")

        # Verify exact parity against test_44.npy for all 9 constant columns
        te_44 = np.load(DEFAULT_V2_DIR / "test_44.npy", mmap_mode="r")
        for col_idx in const_indices:
            self.assertEqual(int(np.sum(te_44[:, col_idx] != 0.0)), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
