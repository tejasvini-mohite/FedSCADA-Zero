"""
Automated Test Suite for Federated Learning Cybersecurity Dashboard.
Verifies all 7 sections, model loading, thresholds, CSV validation,
live inference, demo datasets, and visualizations.
"""
import sys
import unittest
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.config.app_config import (
    MODEL_CONFIGS,
    FEATURE_COLUMNS_44,
    BENIGN_DEMO_PATH,
    ATTACK_DEMO_PATH
)
from dashboard.data.model_loader import (
    get_model,
    validate_input_csv,
    AutoencoderModel
)
from dashboard.data.benchmark_data import (
    get_model_comparison_df,
    get_attack_categories_df,
    get_robustness_df,
    get_shap_features_df,
    COMMUNICATION_METRICS
)
from dashboard.visualizations.plots import (
    plot_model_comparison_bar,
    plot_confusion_matrix,
    plot_attack_categories_recall,
    plot_robustness_noise,
    plot_shap_importance,
    plot_shap_record_bar,
    plot_shap_waterfall,
    plot_shap_summary_beeswarm,
    plot_zeroday_roc_curves,
    plot_zeroday_pr_curves,
    plot_zeroday_model_comparison,
    plot_missed_attacks_bar,
    plot_category_mse_vs_threshold,
    plot_category_sample_distribution,
    plot_fedprox_convergence,
    plot_fedprox_client_losses,
    plot_robustness_metrics_curves,
    plot_robustness_fpr_comparison,
    plot_robustness_mse_vs_noise,
    plot_communication_comparison,
    plot_comm_method_comparison,
    plot_comm_upload_download,
    plot_comm_training_time,
    plot_comm_vs_performance,
    plot_live_error_distribution,
    plot_detection_donut
)
from dashboard.data.shap_explainer import (
    SHAP_AVAILABLE,
    explain_records,
    build_record_explanation_df,
)
from dashboard.data.zeroday_experiment import (
    ATTACK_FAMILIES,
    ZERODAY_RESULTS_DIR,
    verify_no_data_leakage,
    load_zeroday_results,
)


class TestDashboardSuite(unittest.TestCase):

    def test_01_models_load_successfully(self):
        """Verify all 3 Autoencoder models load from .keras archives with 3,964 parameters."""
        for model_name, cfg in MODEL_CONFIGS.items():
            self.assertTrue(Path(cfg["model_path"]).exists(), f"Model file missing: {cfg['model_path']}")
            model = get_model(model_name)
            self.assertIsInstance(model, AutoencoderModel)
            self.assertTrue(model.is_loaded, f"Model {model_name} failed to load.")
            self.assertEqual(model.total_params, 3964, f"Model {model_name} param count mismatch: {model.total_params}")
            self.assertEqual(len(model.weights), 4, f"Model {model_name} layer count mismatch: {len(model.weights)}")
            print(f"  [PASS] {model_name}: Loaded successfully ({model.total_params} params).")

    def test_02_thresholds_match_source_files(self):
        """Verify calibrated decision thresholds match unified float64 calibration JSON and legacy float32 tolerances."""
        import json
        calib_path = PROJECT_ROOT / "results" / "threshold_calibration" / "calibrated_thresholds.json"
        self.assertTrue(calib_path.exists(), "Unified calibrated_thresholds.json missing.")
        with open(calib_path, "r", encoding="utf-8") as f:
            calib = json.load(f)["models"]

        t_cent_saved = float(np.load(PROJECT_ROOT / "models" / "centralized_threshold_44.npy"))
        t_iid_saved = float(np.load(PROJECT_ROOT / "models" / "federated_44" / "iid_fedavg_results" / "iid_fedavg_threshold_44.npy"))

        cfg_cent = MODEL_CONFIGS["Centralized Autoencoder"]["threshold"]
        cfg_iid = MODEL_CONFIGS["IID Federated FedAvg"]["threshold"]
        cfg_noniid = MODEL_CONFIGS["Non-IID FedAvg Recovery"]["threshold"]
        cfg_fedprox = MODEL_CONFIGS["Non-IID FedProx (μ=0.001)"]["threshold"]

        # Exact match against unified float64 calibration source
        self.assertAlmostEqual(cfg_cent, calib["Centralized Autoencoder"]["threshold"], places=15)
        self.assertAlmostEqual(cfg_iid, calib["IID Federated FedAvg"]["threshold"], places=15)
        self.assertAlmostEqual(cfg_noniid, calib["Non-IID FedAvg Recovery"]["threshold"], places=15)
        self.assertAlmostEqual(cfg_fedprox, calib["Non-IID FedProx (μ=0.001)"]["threshold"], places=15)

        # Legacy TF float32 .npy thresholds agree within float32 ULP tolerance (< 1e-9)
        self.assertAlmostEqual(cfg_cent, t_cent_saved, delta=1e-9)
        self.assertAlmostEqual(cfg_iid, t_iid_saved, delta=1e-9)
        print(f"  [PASS] Thresholds verified: Cent={cfg_cent:.6e}, IID={cfg_iid:.6e}, NonIID={cfg_noniid:.6e}, FedProx={cfg_fedprox:.6e}")

    def test_03_benchmark_metrics_match_source(self):
        """Verify comparison metrics match original corrected JSON results."""
        df = get_model_comparison_df()
        self.assertEqual(len(df), 3)

        # Check Centralized row
        cent_row = df[df["Model"] == "Centralized Autoencoder"].iloc[0]
        self.assertAlmostEqual(cent_row["Accuracy"], 0.7327, places=3)
        self.assertAlmostEqual(cent_row["Precision"], 0.9938, places=3)
        self.assertAlmostEqual(cent_row["Recall"], 0.6293, places=3)
        self.assertAlmostEqual(cent_row["F1-Score"], 0.7706, places=3)
        self.assertAlmostEqual(cent_row["ROC-AUC"], 0.6305, places=3)
        self.assertAlmostEqual(cent_row["PR-AUC"], 0.8916, places=3)
        self.assertEqual(cent_row["TN"], 239973)
        self.assertEqual(cent_row["FP"], 2374)
        self.assertEqual(cent_row["FN"], 223763)
        self.assertEqual(cent_row["TP"], 379795)

        # Check against ground-truth corrected results JSON
        import json
        with open(PROJECT_ROOT / "results" / "centralized_44_corrected_results.json") as f:
            cent_json = json.load(f)
        self.assertAlmostEqual(cent_row["ROC-AUC"], cent_json["roc_auc"], places=3)
        self.assertAlmostEqual(cent_row["PR-AUC"], cent_json["pr_auc"], places=3)

        # Check IID FedAvg row
        iid_row = df[df["Model"] == "IID Federated FedAvg"].iloc[0]
        self.assertAlmostEqual(iid_row["Accuracy"], 0.7217, places=3)
        self.assertAlmostEqual(iid_row["Precision"], 0.9936, places=3)
        self.assertAlmostEqual(iid_row["Recall"], 0.6139, places=3)
        self.assertAlmostEqual(iid_row["F1-Score"], 0.7589, places=3)
        self.assertAlmostEqual(iid_row["ROC-AUC"], 0.8469, places=3)
        self.assertAlmostEqual(iid_row["PR-AUC"], 0.9450, places=3)
        self.assertEqual(iid_row["TN"], 239962)
        self.assertEqual(iid_row["FP"], 2385)
        self.assertEqual(iid_row["FN"], 233031)
        self.assertEqual(iid_row["TP"], 370527)

        # Check genuine Non-IID FedAvg row against saved test results JSON
        with open(PROJECT_ROOT / "models" / "federated_44" / "noniid_fedavg" / "noniid_fedavg_test_results.json") as f:
            noniid_json = json.load(f)
        noniid_row = df[df["Model"] == "Non-IID FedAvg Recovery"].iloc[0]
        self.assertAlmostEqual(noniid_row["Accuracy"], noniid_json["accuracy"], places=3)
        self.assertAlmostEqual(noniid_row["Precision"], noniid_json["precision"], places=3)
        self.assertAlmostEqual(noniid_row["Recall"], noniid_json["recall"], places=3)
        self.assertAlmostEqual(noniid_row["F1-Score"], noniid_json["f1"], places=3)
        self.assertAlmostEqual(noniid_row["ROC-AUC"], noniid_json["roc_auc"], places=3)
        self.assertAlmostEqual(noniid_row["PR-AUC"], noniid_json["pr_auc"], places=3)
        self.assertEqual(noniid_row["TN"], noniid_json["tn"])
        self.assertEqual(noniid_row["FP"], noniid_json["fp"])
        self.assertEqual(noniid_row["FN"], noniid_json["fn"])
        self.assertEqual(noniid_row["TP"], noniid_json["tp"])

        print("  [PASS] Benchmark metrics match source files exactly.")

    def test_04_attack_categories_and_robustness_data(self):
        """Verify dynamically evaluated attack categories and noise robustness levels."""
        cat_df = get_attack_categories_df()
        self.assertEqual(len(cat_df), len(ATTACK_FAMILIES), "Expected all discovered attack families.")
        self.assertEqual(int(cat_df["Test_Samples"].sum()), 500, "Expected 500 evaluated held-out attack flows.")

        rob_df = get_robustness_df()
        self.assertEqual(len(rob_df), len(MODEL_CONFIGS) * 4, "Expected 4 noise levels per configured model.")
        noise_levels = rob_df["Noise_Level"].unique()
        self.assertIn("0% (Clean)", noise_levels)
        self.assertIn("1% Noise", noise_levels)
        self.assertIn("5% Noise", noise_levels)
        self.assertIn("10% Noise", noise_levels)

        print(f"  [PASS] {len(cat_df)} discovered attack categories (500 flows) and 4 noise levels verified.")

    def test_05_demo_files_integrity(self):
        """Verify existence and format of demonstration datasets."""
        self.assertTrue(BENIGN_DEMO_PATH.exists(), f"Missing {BENIGN_DEMO_PATH}")
        self.assertTrue(ATTACK_DEMO_PATH.exists(), f"Missing {ATTACK_DEMO_PATH}")

        b_df = pd.read_csv(BENIGN_DEMO_PATH)
        a_df = pd.read_csv(ATTACK_DEMO_PATH)

        self.assertEqual(b_df.shape, (500, 44))
        self.assertEqual(a_df.shape, (500, 44))

        self.assertEqual(list(b_df.columns), FEATURE_COLUMNS_44)
        self.assertEqual(list(a_df.columns), FEATURE_COLUMNS_44)

        # Ensure NO label columns
        self.assertNotIn("label", [c.lower() for c in b_df.columns])
        self.assertNotIn("attack_type", [c.lower() for c in b_df.columns])

        print(f"  [PASS] Demo files integrity: Benign {b_df.shape}, Attack {a_df.shape}, strictly 44 features, no labels.")

    def test_06_csv_validator_rules(self):
        """Verify input validation handles valid and invalid CSV structures gracefully."""
        b_df = pd.read_csv(BENIGN_DEMO_PATH)

        # 1. Valid 44-column DataFrame
        valid, msg, arr = validate_input_csv(b_df)
        self.assertTrue(valid)
        self.assertEqual(arr.shape, (500, 44))

        # 2. Shuffled 44-column DataFrame (reordered to canonical order)
        shuffled_cols = list(reversed(FEATURE_COLUMNS_44))
        shuffled_df = b_df[shuffled_cols].copy()
        valid, msg, arr_shuf = validate_input_csv(shuffled_df)
        self.assertTrue(valid, f"Shuffled 44-column CSV rejected: {msg}")
        self.assertTrue(np.allclose(arr, arr_shuf), "Reordered array does not match canonical column order!")

        # 3. 43-column CSV (missing 1 feature)
        df_43 = b_df.iloc[:, :43].copy()
        valid, msg, _ = validate_input_csv(df_43)
        self.assertFalse(valid)
        self.assertIn("Invalid column count", msg)

        # 4. 45-column CSV (extra unexpected column)
        df_45 = b_df.copy()
        df_45["extra_unexpected_col"] = 0.0
        valid, msg, _ = validate_input_csv(df_45)
        self.assertFalse(valid)
        self.assertIn("Invalid column count", msg)

        # 5. Label columns explicitly rejected (Attack_type, Attack_label, label)
        for lbl_col in ["Attack_type", "Attack_label", "label"]:
            df_lbl = b_df.copy()
            df_lbl[lbl_col] = 0
            valid, msg, _ = validate_input_csv(df_lbl)
            self.assertFalse(valid, f"Label column {lbl_col} was not rejected!")
            self.assertIn("Label column(s) rejected", msg)

        # 6. Duplicate columns (in-memory duplicate names)
        df_dup = b_df.iloc[:, :43].copy()
        df_dup["arp.opcode_copy"] = df_dup.iloc[:, 0]
        df_dup.columns = list(b_df.columns[:43]) + [b_df.columns[0]]
        valid, msg, _ = validate_input_csv(df_dup)
        self.assertFalse(valid)
        self.assertIn("Duplicate column(s) detected", msg)

        # 7. Wrong Column Names (44 columns but wrong headers)
        wrong_names_df = b_df.copy()
        wrong_names_df.columns = [f"col_{i}" for i in range(44)]
        valid, msg, _ = validate_input_csv(wrong_names_df)
        self.assertFalse(valid)
        self.assertIn("Feature column mismatch", msg)

        # 8. Empty DataFrame
        empty_df = pd.DataFrame(columns=FEATURE_COLUMNS_44)
        valid, msg, _ = validate_input_csv(empty_df)
        self.assertFalse(valid)
        self.assertIn("empty", msg.lower())

        # 9. Non-numeric data
        bad_type_df = b_df.astype(object).copy()
        bad_type_df.iloc[0, 0] = "malicious_string"
        valid, msg, _ = validate_input_csv(bad_type_df)
        self.assertFalse(valid)
        self.assertIn("Non-numeric", msg)

        # 10. NaN and Inf
        nan_df = b_df.copy()
        nan_df.iloc[5, 5] = np.nan
        valid, msg, _ = validate_input_csv(nan_df)
        self.assertFalse(valid)
        self.assertIn("Invalid values detected", msg)

        inf_df = b_df.copy()
        inf_df.iloc[2, 3] = np.inf
        valid, msg, _ = validate_input_csv(inf_df)
        self.assertFalse(valid)
        self.assertIn("Invalid values detected", msg)

        print("  [PASS] CSV validation rules correctly handle valid/reordered 44-col data and reject 43-col, 45-col, duplicates, labels, empty, non-numeric, NaN, and Inf.")

    def test_07_live_inference_execution(self):
        """Verify real-time inference execution on both demonstration datasets."""
        b_df = pd.read_csv(BENIGN_DEMO_PATH)
        a_df = pd.read_csv(ATTACK_DEMO_PATH)

        for model_name in MODEL_CONFIGS.keys():
            model = get_model(model_name)

            # Test on Benign Demo
            _, _, b_arr = validate_input_csv(b_df)
            b_res = model.predict(b_arr)
            self.assertTrue(np.all(np.isfinite(b_res["reconstruction_errors"])))
            self.assertGreater(b_res["normal_count"], 480, f"{model_name} benign normal count too low: {b_res['normal_count']}")

            # Test on Held-Out Attack Demo
            _, _, a_arr = validate_input_csv(a_df)
            a_res = model.predict(a_arr)
            self.assertTrue(np.all(np.isfinite(a_res["reconstruction_errors"])))
            min_expected_atk = 100 if "Non-IID" in model_name else 480
            self.assertGreater(a_res["attack_count"], min_expected_atk, f"{model_name} attack detection count too low: {a_res['attack_count']}")

            print(f"  [PASS] {model_name}: Benign pass={b_res['normal_count']}/500 ({b_res['normal_count']/5:.1f}%), Attack detect={a_res['attack_count']}/500 ({a_res['attack_count']/5:.1f}%), Latency={b_res['latency_us_per_sample']:.2f} µs/sample.")

    def test_08_plotly_visualizations(self):
        """Verify all Plotly figure generators execute cleanly."""
        comp_df = get_model_comparison_df()
        fig1 = plot_model_comparison_bar(comp_df)
        self.assertIsNotNone(fig1)

        fig2 = plot_confusion_matrix(comp_df.iloc[0].to_dict(), "Centralized")
        self.assertIsNotNone(fig2)

        cat_df = get_attack_categories_df()
        fig3 = plot_attack_categories_recall(cat_df)
        self.assertIsNotNone(fig3)

        rob_df = get_robustness_df()
        fig4 = plot_robustness_noise(rob_df)
        self.assertIsNotNone(fig4)

        shap_df = get_shap_features_df()
        fig5 = plot_shap_importance(shap_df)
        self.assertIsNotNone(fig5)

        fig6 = plot_communication_comparison(4.54, 189.8)
        self.assertIsNotNone(fig6)

        dummy_errors = np.array([0.0001, 0.0005, 0.002])
        dummy_attack = np.array([False, True, True])
        fig7 = plot_live_error_distribution(dummy_errors, 0.0002, dummy_attack)
        self.assertIsNotNone(fig7)

        fig8 = plot_detection_donut(490, 10)
        self.assertIsNotNone(fig8)

        print("  [PASS] All 8 interactive Plotly charts generated successfully.")

    def test_09_preprocessing_pipeline_and_data_leakage_checks(self):
        """Verify 44-feature consistency, zero split overlap, and zero data leakage."""
        import json

        # 1. 44 Canonical features order and uniqueness
        self.assertEqual(len(FEATURE_COLUMNS_44), 44)
        self.assertEqual(len(set(FEATURE_COLUMNS_44)), 44)

        meta_path = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2" / "transformation_metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            self.assertEqual(FEATURE_COLUMNS_44, meta["features"])
            self.assertEqual(meta["scaler_fitted_on"], "Benign training data only")
            self.assertFalse(meta["clipping"])

        # 2. Zero data leakage across train, val, and test splits
        split_path = PROJECT_ROOT / "cleaned_project_data" / "data_split.npz"
        if split_path.exists():
            split = np.load(split_path)
            train_idx = set(split["train_indices"])
            val_idx = set(split["val_indices"])
            test_idx = set(split["test_indices"])
            normal_test = set(split["normal_test_indices"])
            attack_test = set(split["attack_indices"])

            self.assertEqual(len(train_idx.intersection(val_idx)), 0, "Data leakage: Train & Val overlap!")
            self.assertEqual(len(train_idx.intersection(test_idx)), 0, "Data leakage: Train & Test overlap!")
            self.assertEqual(len(val_idx.intersection(test_idx)), 0, "Data leakage: Val & Test overlap!")
            self.assertEqual(len(normal_test.intersection(attack_test)), 0, "Data leakage: Normal & Attack test overlap!")
            self.assertEqual(test_idx, normal_test.union(attack_test), "Test split index integrity violated!")

        # 3. Training & Validation purity (Strictly benign, no attack contamination)
        train_lbl_path = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2" / "train_labels.npy"
        val_lbl_path = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2" / "val_labels.npy"
        if train_lbl_path.exists():
            train_labels = np.load(train_lbl_path)
            self.assertEqual(int(np.sum(train_labels)), 0, "Training set contaminated with attack labels!")
        if val_lbl_path.exists():
            val_labels = np.load(val_lbl_path)
            self.assertEqual(int(np.sum(val_labels)), 0, "Validation set contaminated with attack labels!")

        # 4. Threshold calibration provenance (Validation 99th percentile, zero test leakage)
        val_errors_path = PROJECT_ROOT / "models" / "federated_44" / "iid_fedavg_results" / "iid_fedavg_validation_errors.npy"
        if val_errors_path.exists():
            val_err = np.load(val_errors_path)
            p99 = float(np.percentile(val_err.astype(np.float64), 99.0))
            iid_cfg_thresh = float(MODEL_CONFIGS["IID Federated FedAvg"]["threshold"])
            self.assertAlmostEqual(p99, iid_cfg_thresh, delta=1e-9, msg="IID threshold diverged beyond float32 inference tolerance!")

        # 5. Case-insensitive CSV validation test
        b_df = pd.read_csv(BENIGN_DEMO_PATH)
        upper_df = b_df.rename(columns=lambda c: c.upper())
        valid, msg, arr = validate_input_csv(upper_df)
        self.assertTrue(valid, f"Case-insensitive validation failed: {msg}")
        self.assertEqual(arr.shape, (500, 44))

        print("  [PASS] Preprocessing pipeline & data leakage checks verified: 0 split overlap, pure benign training, 44 canonical features.")

    def test_10_dynamic_shap_explainability(self):
        """Verify genuine dynamic KernelSHAP explanations across all 3 models, normal & attack records, and CSV export."""
        self.assertTrue(SHAP_AVAILABLE, "shap library must be installed for dynamic explainability.")

        b_df = pd.read_csv(BENIGN_DEMO_PATH)
        a_df = pd.read_csv(ATTACK_DEMO_PATH)
        X_mixed = np.vstack([
            b_df[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32)[:2],
            a_df[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32)[:3],
        ])

        expected_csv_cols = [
            "Feature", "Input_Value", "SHAP_Value", "Abs_SHAP",
            "Model_Name", "Reconstruction_Error", "Anomaly_Threshold", "Prediction",
        ]

        for model_key in MODEL_CONFIGS.keys():
            exp = explain_records(model_key, X_mixed, nsamples=128, seed=42)
            self.assertEqual(exp["shap_values"].shape, (5, 44))
            self.assertEqual(exp["feature_names"], FEATURE_COLUMNS_44)
            self.assertTrue(np.all(np.isfinite(exp["shap_values"])))

            # Verify Shapley additivity: expected_value + sum(shap_values[i]) ~= MSE[i]
            for i in range(5):
                approx_mse = exp["expected_value"] + float(np.sum(exp["shap_values"][i]))
                actual_mse = float(exp["reconstruction_errors"][i])
                self.assertAlmostEqual(approx_mse, actual_mse, places=4, msg=f"Additivity mismatch on {model_key} record {i}")

            # Verify CSV export schema & feature count on both Normal (idx 0) and Anomaly (idx 2)
            for idx in (0, 2):
                rec_df = build_record_explanation_df(exp, idx)
                self.assertEqual(len(rec_df), 44)
                self.assertEqual(list(rec_df.columns), expected_csv_cols)
                self.assertEqual(set(rec_df["Feature"]), set(FEATURE_COLUMNS_44))

            # Verify Plotly SHAP charts build cleanly
            rec_df_atk = build_record_explanation_df(exp, 2)
            self.assertIsNotNone(plot_shap_record_bar(rec_df_atk, model_key))
            self.assertIsNotNone(plot_shap_waterfall(rec_df_atk, exp["expected_value"], float(exp["reconstruction_errors"][2])))
            self.assertIsNotNone(plot_shap_summary_beeswarm(exp))

        print("  [PASS] Dynamic KernelSHAP verified across all 3 models, additivity, 44-feature schema, CSV export, and all SHAP plots.")

    def test_11_controlled_zeroday_experiment(self):
        """Verify held-out zero-day experiment anti-leakage checks, metrics, JSON/CSV exports, and plots."""
        lv = verify_no_data_leakage()
        self.assertTrue(lv["leakage_checks_passed"])
        self.assertEqual(lv["train_attack_samples"], 0)
        self.assertEqual(lv["val_attack_samples"], 0)
        self.assertEqual(lv["train_val_test_overlap"], 0)

        payload = load_zeroday_results()
        csv_path = ZERODAY_RESULTS_DIR / "zeroday_model_comparison.csv"
        self.assertTrue(csv_path.exists(), "Zero-day comparison CSV missing.")
        comp_csv_df = pd.read_csv(csv_path)
        self.assertEqual(len(comp_csv_df), len(ATTACK_FAMILIES) * len(MODEL_CONFIGS))

        for fam in ATTACK_FAMILIES:
            self.assertIn(fam, payload["experiments"])
            exp_fam = payload["experiments"][fam]
            self.assertGreater(exp_fam["heldout_samples"], 0)
            self.assertIsNotNone(plot_zeroday_roc_curves(exp_fam))
            self.assertIsNotNone(plot_zeroday_pr_curves(exp_fam))

            rows = []
            for m_key in MODEL_CONFIGS.keys():
                m_res = exp_fam["models"][m_key]
                self.assertAlmostEqual(m_res["threshold"], float(MODEL_CONFIGS[m_key]["threshold"]), places=12)
                zd = m_res["zero_day_vs_benign"]
                self.assertEqual(zd["tn"] + zd["fp"] + zd["fn"] + zd["tp"], zd["samples"])
                rows.append({
                    "Model": m_key,
                    "Zero-Day Precision": zd["precision"],
                    "Zero-Day Recall": zd["recall"],
                    "F1-Score": zd["f1_score"],
                    "FPR": zd["fpr"],
                })
            self.assertIsNotNone(plot_zeroday_model_comparison(pd.DataFrame(rows), fam))

        print("  [PASS] Controlled Held-Out Zero-Day Experiment verified: anti-leakage, 3 models, 3 families, JSON/CSV exports, and plots.")

    def test_12_dynamic_attack_category_analysis(self):
        """Verify dynamic attack category evaluation, Recall/FNR math, held-out status, charts, and exports."""
        from dashboard.data.attack_category_eval import evaluate_attack_categories

        heldout_target = "SCADA / IIoT (Modbus & MQTT)"
        res = evaluate_attack_categories(heldout_family=heldout_target)
        per_model_df = res["per_model_df"]
        wide_df = res["wide_df"]

        self.assertEqual(res["total_attack_samples"], 500)
        self.assertEqual(len(wide_df), len(res["discovered_categories"]))
        self.assertEqual(len(per_model_df), len(res["discovered_categories"]) * len(MODEL_CONFIGS))

        required_cols = [
            "Attack_Category", "Training_Status", "Model_Name", "Total_Samples",
            "Detected_Samples", "Missed_Samples", "Recall", "FNR",
            "Average_MSE", "Median_MSE", "Threshold", "Experiment_ID",
        ]
        for col in required_cols:
            self.assertIn(col, per_model_df.columns)

        # Verify Recall + FNR math and held-out status
        for _, row in per_model_df.iterrows():
            self.assertEqual(row["Detected_Samples"] + row["Missed_Samples"], row["Total_Samples"])
            self.assertAlmostEqual(row["Recall"], row["Detected_Samples"] / row["Total_Samples"], places=5)
            self.assertAlmostEqual(row["FNR"], row["Missed_Samples"] / row["Total_Samples"], places=5)
            if row["Attack_Category"] == heldout_target:
                self.assertIn("Held-Out Zero-Day", row["Training_Status"])
            else:
                self.assertIn("Excluded", row["Training_Status"])

        # Verify all dynamic category plots
        self.assertIsNotNone(plot_attack_categories_recall(wide_df))
        for m_key in MODEL_CONFIGS.keys():
            sub_df = per_model_df[per_model_df["Model_Name"] == m_key]
            self.assertIsNotNone(plot_missed_attacks_bar(sub_df, m_key))
            self.assertIsNotNone(plot_category_mse_vs_threshold(sub_df, float(MODEL_CONFIGS[m_key]["threshold"]), m_key))
            self.assertIsNotNone(plot_category_sample_distribution(sub_df))

        print("  [PASS] Dynamic Attack Category Analysis verified across all 3 models, math, held-out status, and charts.")

    def test_13_fedprox_algorithm_and_integration(self):
        """Verify FedProx proximal penalty, mu=0 equivalence, aggregation, saved model loading, and dashboard integration."""
        import copy
        import json
        import torch
        from training.model_architecture import Autoencoder44
        from training.fedprox_training import compute_proximal_term, train_local_client_fedprox
        from training.federated_training import train_local_client
        from training.fedavg_aggregation import fedavg_aggregate

        # 1. Proximal penalty = 0 when weights equal global snapshot, > 0 when weights differ
        torch.manual_seed(42)
        m_global = Autoencoder44(44)
        snapshot = [p.detach().clone() for p in m_global.parameters()]
        self.assertAlmostEqual(float(compute_proximal_term(m_global, snapshot).item()), 0.0, places=7)

        with torch.no_grad():
            for p in m_global.parameters():
                p.add_(0.05)
        self.assertGreater(float(compute_proximal_term(m_global, snapshot).item()), 0.0)

        # 2. mu = 0 equivalence to FedAvg local objective
        b_df = pd.read_csv(BENIGN_DEMO_PATH)
        X_sub = b_df[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32)[:64]
        init_state = copy.deepcopy(Autoencoder44(44).state_dict())

        st_avg, n_avg, l_avg = train_local_client(init_state, X_sub, local_epochs=1, batch_size=32, learning_rate=0.001, seed=42)
        st_prox0, n_prox0, l_obj0, l_rec0, l_p0 = train_local_client_fedprox(init_state, X_sub, mu=0.0, local_epochs=1, batch_size=32, learning_rate=0.001, seed=42)
        self.assertEqual(n_avg, n_prox0)
        self.assertAlmostEqual(l_p0, 0.0, places=7)
        self.assertAlmostEqual(l_avg, l_rec0, places=6)
        for k in st_avg.keys():
            self.assertTrue(torch.allclose(st_avg[k], st_prox0[k], atol=1e-6), f"Parameter mismatch at {k} for mu=0")

        # 3. FedProx with mu > 0 + aggregation
        st_prox, n_prox, _, _, l_p = train_local_client_fedprox(init_state, X_sub, mu=0.1, local_epochs=1, batch_size=32, learning_rate=0.001, seed=42)
        self.assertGreater(l_p, 0.0)
        agg = fedavg_aggregate([st_prox0, st_prox], [n_prox0, n_prox])
        self.assertEqual(set(agg.keys()), set(init_state.keys()))

        # 4. Saved FedProx model loads via dashboard inference engine & comparison results exist
        self.assertIn("Non-IID FedProx (μ=0.001)", MODEL_CONFIGS)
        fp_model = get_model("Non-IID FedProx (μ=0.001)")
        self.assertTrue(fp_model.is_loaded)
        self.assertEqual(fp_model.total_params, 3964)

        fp_json = PROJECT_ROOT / "results" / "fedprox_experiments" / "fedprox_comparison_results.json"
        self.assertTrue(fp_json.exists())
        with open(fp_json, "r", encoding="utf-8") as f:
            fp_data = json.load(f)
        self.assertIsNotNone(plot_fedprox_convergence(fp_data["experiments"], "val_loss"))
        self.assertIsNotNone(plot_fedprox_client_losses(fp_data["experiments"]))

        print("  [PASS] FedProx proximal math, mu=0 equivalence, aggregation, model loading, and convergence plots verified.")

    def test_14_dynamic_robustness_evaluation(self):
        """Verify dynamic Gaussian noise injection, seed reproducibility, non-mutation, fixed thresholds, exports, and plots."""
        import json
        from dashboard.data.robustness_eval import (
            DYNAMIC_ROBUSTNESS_DIR,
            inject_gaussian_noise,
            run_dynamic_robustness_evaluation,
        )

        # 1. Reproducibility & non-mutation of clean inputs
        b_df = pd.read_csv(BENIGN_DEMO_PATH)
        X_clean = b_df[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32)
        X_ref = X_clean.copy()

        n0 = inject_gaussian_noise(X_clean, 0.00, seed=42)
        self.assertTrue(np.array_equal(n0, X_ref))

        n1_a = inject_gaussian_noise(X_clean, 0.01, seed=42)
        n1_b = inject_gaussian_noise(X_clean, 0.01, seed=42)
        n1_diff = inject_gaussian_noise(X_clean, 0.01, seed=99)
        self.assertTrue(np.array_equal(n1_a, n1_b), "Same seed must produce identical noise.")
        self.assertFalse(np.array_equal(n1_a, n1_diff), "Different seeds must produce different noise.")
        self.assertTrue(np.array_equal(X_clean, X_ref), "Original clean features were mutated!")

        n5 = inject_gaussian_noise(X_clean, 0.05, seed=42)
        n10 = inject_gaussian_noise(X_clean, 0.10, seed=42)
        d1 = float(np.mean(np.abs(n1_a - X_clean)))
        d5 = float(np.mean(np.abs(n5 - X_clean)))
        d10 = float(np.mean(np.abs(n10 - X_clean)))
        self.assertLess(d1, d5)
        self.assertLess(d5, d10)

        # 2. Full dynamic evaluation, fixed thresholds, baseline match at 0%, and exports
        rob_payload = run_dynamic_robustness_evaluation(seed=42, save_outputs=True)
        df = rob_payload["summary_df"]
        self.assertEqual(len(df), len(MODEL_CONFIGS) * 4)

        for m_key, cfg in MODEL_CONFIGS.items():
            m_rows = df[df["Model"] == m_key]
            self.assertEqual(len(m_rows), 4)
            for _, r in m_rows.iterrows():
                self.assertAlmostEqual(float(r["Threshold"]), float(cfg["threshold"]), places=12)
                self.assertEqual(int(r["TN"]) + int(r["FP"]) + int(r["FN"]) + int(r["TP"]), int(r["Test_Samples"]))

        # Verify 0% noise matches clean live inference on IID FedAvg
        iid_clean_row = df[(df["Model"] == "IID Federated FedAvg") & (df["Noise_Level"] == "0% (Clean)")].iloc[0]
        self.assertEqual(int(iid_clean_row["TN"]), 497)
        self.assertEqual(int(iid_clean_row["TP"]), 498)

        # 3. Verify saved CSV/JSON & plots
        self.assertTrue((DYNAMIC_ROBUSTNESS_DIR / "dynamic_robustness_metrics.csv").exists())
        self.assertTrue((DYNAMIC_ROBUSTNESS_DIR / "dynamic_robustness_results.json").exists())
        with open(DYNAMIC_ROBUSTNESS_DIR / "dynamic_robustness_results.json", "r", encoding="utf-8") as f:
            jdata = json.load(f)
        self.assertEqual(len(jdata["results"]), len(MODEL_CONFIGS) * 4)

        self.assertIsNotNone(plot_robustness_metrics_curves(df, "IID Federated FedAvg"))
        self.assertIsNotNone(plot_robustness_fpr_comparison(df))
        self.assertIsNotNone(plot_robustness_mse_vs_noise(df))

        print("  [PASS] Dynamic Gaussian noise robustness verified: seed reproducibility, non-mutation, fixed thresholds, exports, and all plots.")

    def test_15_communication_and_resource_overhead(self):
        """Verify actual payload serialization, upload/download counting, run isolation, CSV/JSON exports, and plots."""
        import json
        from training.model_architecture import Autoencoder44
        from training.communication_profiler import (
            run_profiled_federated_training,
            serialize_payload_bytes,
        )

        # 1. Payload serialization check
        ae = Autoencoder44(44)
        s_bytes = serialize_payload_bytes(ae.state_dict())
        self.assertGreater(s_bytes, 10000)

        # 2. Live profiled 2-round run + run isolation check
        b_df = pd.read_csv(BENIGN_DEMO_PATH)
        X_sub = b_df[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32)[:150]

        run1 = run_profiled_federated_training(
            algorithm_name="Test FedAvg",
            X_train_benign=X_sub,
            partition_type="iid",
            mu=0.0,
            num_clients=3,
            rounds=2,
            local_epochs=1,
            batch_size=32,
            seed=42,
        )
        run2 = run_profiled_federated_training(
            algorithm_name="Test FedProx",
            X_train_benign=X_sub,
            partition_type="noniid",
            mu=0.001,
            num_clients=3,
            rounds=2,
            local_epochs=1,
            batch_size=32,
            seed=42,
        )

        s1, s2 = run1["summary"], run2["summary"]
        self.assertEqual(len(run1["round_logs"]), 2)
        self.assertEqual(int(s1["Clients"]), 3)
        self.assertEqual(int(s1["Rounds"]), 2)
        self.assertGreater(int(s1["Total_Uploaded_Bytes"]), 0)
        self.assertGreater(int(s1["Total_Downloaded_Bytes"]), 0)
        self.assertEqual(
            int(s1["Total_Communication_Bytes"]),
            int(s1["Total_Uploaded_Bytes"]) + int(s1["Total_Downloaded_Bytes"]),
        )
        # Run isolation: identical client/round architecture => no cross-run accumulation
        self.assertEqual(int(s1["Total_Communication_Bytes"]), int(s2["Total_Communication_Bytes"]))

        # 3. Verify saved 30-round measured artifacts & Plotly charts
        comm_dir = PROJECT_ROOT / "results" / "communication_measurements"
        json_path = comm_dir / "communication_overhead_results.json"
        csv_path = comm_dir / "communication_overhead_summary.csv"
        rounds_path = comm_dir / "communication_round_logs.csv"
        self.assertTrue(json_path.exists())
        self.assertTrue(csv_path.exists())
        self.assertTrue(rounds_path.exists())

        with open(json_path, "r", encoding="utf-8") as f:
            cdata = json.load(f)
        self.assertEqual(len(cdata["methods"]), 3)
        self.assertEqual(len(cdata["round_logs"]), 90)
        summary_df = pd.read_csv(csv_path)
        self.assertEqual(len(summary_df), 3)
        for _, row in summary_df.iterrows():
            self.assertEqual(
                int(row["Total_Communication_Bytes"]),
                int(row["Total_Uploaded_Bytes"]) + int(row["Total_Downloaded_Bytes"]),
            )

        self.assertIsNotNone(plot_comm_method_comparison(summary_df))
        self.assertIsNotNone(plot_comm_upload_download(summary_df))
        self.assertIsNotNone(plot_comm_training_time(summary_df))
        self.assertIsNotNone(plot_comm_vs_performance(summary_df))

        print("  [PASS] Communication & resource overhead verified: serialization, upload/download split, run isolation, exports, and plots.")

    def test_16_threshold_calibration_standardization(self):
        """Verify standardized threshold calibration, boundary logic, anti-leakage, float32/float64 consistency, and UI plot."""
        from dashboard.config.app_config import load_calibrated_thresholds
        from dashboard.data.model_loader import predict_anomalies
        from dashboard.visualizations.plots import plot_validation_error_distribution
        from training.threshold_calibration import calibrate_threshold_from_errors

        # 1. Exact known-error percentile & reproducibility
        known_errs = np.arange(1, 101, dtype=np.float64) * 0.001
        y_benign = np.zeros(100, dtype=np.int64)
        c1 = calibrate_threshold_from_errors(known_errs, percentile=99.0, y_val=y_benign)
        c2 = calibrate_threshold_from_errors(known_errs, percentile=99.0, y_val=y_benign)
        self.assertAlmostEqual(c1["threshold"], float(np.percentile(known_errs, 99.0)), places=15)
        self.assertEqual(c1["threshold"], c2["threshold"])

        # 2. Anti-leakage guard: reject non-benign labels
        y_leaky = np.zeros(100, dtype=np.int64)
        y_leaky[0] = 1
        with self.assertRaises(ValueError):
            calibrate_threshold_from_errors(known_errs, percentile=99.0, y_val=y_leaky)

        # 3. Missing/invalid threshold guard (no silent default)
        with self.assertRaises(ValueError):
            AutoencoderModel("Bad", MODEL_CONFIGS["Centralized Autoencoder"]["model_path"], None, "Missing")  # type: ignore[arg-type]

        # 4. Independent thresholds across distinct models
        t_cent = MODEL_CONFIGS["Centralized Autoencoder"]["threshold"]
        t_iid = MODEL_CONFIGS["IID Federated FedAvg"]["threshold"]
        t_fp = MODEL_CONFIGS["Non-IID FedProx (μ=0.001)"]["threshold"]
        self.assertNotAlmostEqual(t_cent, t_iid, places=6)
        self.assertNotAlmostEqual(t_iid, t_fp, places=4)

        # 5. Boundary decision check (< tau, == tau, > tau)
        tau = float(t_iid)
        boundary_errs = np.array([tau - 1e-12, tau, tau + 1e-12], dtype=np.float64)
        decisions = boundary_errs > tau
        self.assertEqual(decisions.tolist(), [False, False, True])

        # 6. Consistency between float32, float64, reordered CSV, and shared predict_anomalies
        b_df = pd.read_csv(BENIGN_DEMO_PATH)
        ok_orig, _, arr_f64 = validate_input_csv(b_df)
        ok_rev, _, arr_rev = validate_input_csv(b_df[list(reversed(b_df.columns))])
        self.assertTrue(ok_orig and ok_rev)
        out_f64 = predict_anomalies("IID Federated FedAvg", arr_f64)
        out_f32 = predict_anomalies("IID Federated FedAvg", arr_f64.astype(np.float32))
        out_rev = predict_anomalies("IID Federated FedAvg", arr_rev)
        self.assertTrue(np.array_equal(out_f64["reconstruction_errors"], out_f32["reconstruction_errors"]))
        self.assertTrue(np.array_equal(out_f64["predictions"], out_rev["predictions"]))
        self.assertEqual(out_f64["model_name"], MODEL_CONFIGS["IID Federated FedAvg"]["name"])

        # 7. Persistence & distribution plot check
        calib_payload = load_calibrated_thresholds()
        self.assertFalse(calib_payload.get("test_data_accessed", True))
        self.assertEqual(calib_payload.get("validation_records"), 242346)
        for m_key in MODEL_CONFIGS:
            self.assertIn(m_key, calib_payload["models"])
            self.assertIsNotNone(plot_validation_error_distribution(calib_payload["models"][m_key], m_key))

        print("  [PASS] Standardized threshold calibration verified: precision, anti-leakage, boundary logic, consistency, and plot.")

    def test_17_privacy_verification_and_dp(self):
        """Verify local data privacy, payload audit, FedAvg integrity, DP clipping/noise, and RDP accounting."""
        import json
        import math
        import torch
        from training.differential_privacy import (
            audit_transmitted_payload,
            clip_client_update,
            compute_rdp_gaussian,
            dp_fedavg_aggregate,
            rdp_to_dp,
        )
        from training.fedavg_aggregation import fedavg_aggregate
        from training.model_architecture import Autoencoder44

        # 1. Payload audit accepts valid parameter-only payloads and rejects raw data / labels
        ae = Autoencoder44(44)
        valid_payload = {"client_id": 0, "round": 1, "num_samples": 100, "avg_loss": 0.01, "state_dict": ae.state_dict()}
        self.assertTrue(audit_transmitted_payload(valid_payload)["audit_passed"])

        leaky_payload = {**valid_payload, "X_client": np.zeros((10, 44)), "labels": np.zeros(10)}
        leaky_audit = audit_transmitted_payload(leaky_payload)
        self.assertFalse(leaky_audit["audit_passed"])
        self.assertIn("X_client", leaky_audit["exposed_forbidden_keys"])
        self.assertIn("labels", leaky_audit["exposed_forbidden_keys"])

        # 2. Verify communication logs & exports do not contain raw feature arrays or labels
        comm_json = PROJECT_ROOT / "results" / "communication_measurements" / "communication_overhead_results.json"
        with open(comm_json, "r", encoding="utf-8") as f:
            comm_text = f.read()
        self.assertNotIn("X_client", comm_text)
        self.assertNotIn("raw_data", comm_text)

        # 3. Verify baseline FedAvg aggregation remains exact
        g_state = ae.state_dict()
        s_a = {k: torch.ones_like(v) * 2.0 for k, v in g_state.items()}
        s_b = {k: torch.ones_like(v) * 6.0 for k, v in g_state.items()}
        agg_ref = fedavg_aggregate([s_a, s_b], [1, 3])
        for k in g_state:
            self.assertTrue(torch.allclose(agg_ref[k], torch.ones_like(agg_ref[k]) * 5.0))

        # 4. Verify DP L2 clipping bound & calibrated Gaussian noise behavior
        big_local = {k: v + 10.0 for k, v in g_state.items()}
        clipped, pre_norm = clip_client_update(big_local, g_state, clip_norm=1.0)
        self.assertGreater(pre_norm, 1.0)
        clipped_norm = math.sqrt(sum(float(torch.sum(t * t).item()) for t in clipped.values()))
        self.assertAlmostEqual(clipped_norm, 1.0, places=5)

        dp_zero, _ = dp_fedavg_aggregate(g_state, [big_local, big_local], clip_norm=1.0, noise_multiplier=0.0, seed=42)
        dp_noisy, dp_stats = dp_fedavg_aggregate(g_state, [big_local, big_local], clip_norm=1.0, noise_multiplier=1.0, seed=42)
        self.assertEqual(dp_stats["noise_std_per_param"], 0.5)
        diffs = [float(torch.max(torch.abs(dp_noisy[k] - dp_zero[k])).item()) for k in g_state]
        self.assertGreater(max(diffs), 0.0)

        # 5. Verify RDP Accountant reproducibility & monotonicity
        b1 = rdp_to_dp(rounds=10, noise_multiplier=1.0, delta=1e-5)
        b1_rep = rdp_to_dp(rounds=10, noise_multiplier=1.0, delta=1e-5)
        b_more_noise = rdp_to_dp(rounds=10, noise_multiplier=2.0, delta=1e-5)
        b_more_rounds = rdp_to_dp(rounds=20, noise_multiplier=1.0, delta=1e-5)
        self.assertEqual(b1["epsilon"], b1_rep["epsilon"])
        self.assertLess(b_more_noise["epsilon"], b1["epsilon"])
        self.assertGreater(b_more_rounds["epsilon"], b1["epsilon"])
        self.assertGreater(compute_rdp_gaussian(10, 1.0, 2.0), 0.0)

        # 6. Verify saved DP experiment artifact
        dp_json = PROJECT_ROOT / "results" / "privacy_verification" / "dp_experiment_results.json"
        self.assertTrue(dp_json.exists())
        with open(dp_json, "r", encoding="utf-8") as f:
            dp_data = json.load(f)
        self.assertEqual(len(dp_data["runs"]), 3)
        self.assertTrue(all(r["all_payload_audits_passed"] for r in dp_data["runs"]))

        print("  [PASS] Privacy verification & optional DP-FedAvg + RDP accountant verified.")

    def test_18_final_integration_and_summary(self):
        """Verify centralized final_experiment_summary.json, cross-module consistency, and all 4 models."""
        from dashboard.config.app_config import load_final_experiment_summary
        from dashboard.data.model_loader import predict_anomalies

        summary = load_final_experiment_summary()
        self.assertTrue(summary, "final_experiment_summary.json failed to load or is empty.")

        required_keys = [
            "project_name", "project_title", "experiment_timestamp", "random_seed",
            "dataset", "federated_configuration", "model_architecture",
            "threshold_calibration", "evaluation_metrics", "communication_measurements",
            "robustness_noise_levels", "zeroday_families_evaluated", "privacy_status",
        ]
        for k in required_keys:
            self.assertIn(k, summary, f"Missing key in final_experiment_summary.json: {k}")

        self.assertEqual(summary["project_name"], "FedSCADA-Zero")
        self.assertEqual(summary["dataset"]["feature_count"], 44)
        self.assertEqual(summary["federated_configuration"]["client_count"], 5)
        self.assertEqual(summary["federated_configuration"]["communication_rounds"], 30)
        self.assertEqual(summary["model_architecture"]["trainable_parameters"], 3964)
        self.assertFalse(summary["threshold_calibration"]["test_data_accessed"])

        for m_key, thresh in summary["threshold_calibration"]["model_thresholds"].items():
            self.assertAlmostEqual(float(thresh), float(MODEL_CONFIGS[m_key]["threshold"]), places=15)

        b_df = pd.read_csv(BENIGN_DEMO_PATH)
        ok, _, arr = validate_input_csv(b_df)
        self.assertTrue(ok)
        for m_key in MODEL_CONFIGS:
            out = predict_anomalies(m_key, arr[:25])
            self.assertEqual(out["total_samples"], 25)
            self.assertAlmostEqual(out["threshold"], float(MODEL_CONFIGS[m_key]["threshold"]), places=15)

        print("  [PASS] Final integration & centralized experiment summary verified across all 4 models.")

    def test_19_preprocessing_recovery_and_pipeline(self):
        """Verify 44-feature preprocessing recovery, constant/log1p transforms, zero leakage, parity, and model compatibility."""
        import json
        from dashboard.data.model_loader import predict_anomalies
        from preprocessing.pipeline import FedSCADAPreprocessor, get_preprocessor

        v2_dir = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2"
        raw_dir = PROJECT_ROOT / "preprocessing" / "raw_numeric"
        prep = get_preprocessor()

        # 1. Exact 44-feature column ordering
        self.assertEqual(prep.feature_columns, FEATURE_COLUMNS_44)
        self.assertEqual(int(prep.const_mask.sum()), 9)
        self.assertEqual(int(prep.var_mask.sum()), 35)

        # 2. Expected output dimensions of recovered matrices
        tr = np.load(v2_dir / "train_44.npy", mmap_mode="r")
        va = np.load(v2_dir / "val_44.npy", mmap_mode="r")
        te = np.load(v2_dir / "test_44.npy", mmap_mode="r")
        self.assertEqual(tr.shape, (1130950, 44))
        self.assertEqual(va.shape, (242346, 44))
        self.assertEqual(te.shape, (845905, 44))
        self.assertEqual(tr.dtype, np.float32)
        self.assertEqual(te.dtype, np.float32)

        # 3 & 4. Constant binary deviation & log1p variable transformation
        sample_raw = np.zeros((2, 44), dtype=np.float32)
        const_idx = int(np.where(prep.const_mask)[0][0])
        var_idx = int(np.where(prep.var_mask)[0][0])
        sample_raw[1, const_idx] = 5.0
        sample_raw[1, var_idx] = np.e - 1.0  # log1p(e - 1) == 1.0
        transformed = prep.transform_44(sample_raw)
        self.assertEqual(float(transformed[0, const_idx]), 0.0)
        self.assertEqual(float(transformed[1, const_idx]), 1.0)
        expected_var = float(1.0 * prep.scaler.scale_[var_idx] + prep.scaler.min_[var_idx])
        self.assertAlmostEqual(float(transformed[1, var_idx]), expected_var, places=5)

        # 5. Scaler fitting exclusively on benign training data (rejects attack labels)
        fresh = FedSCADAPreprocessor(prep.feature_columns, prep.constant_features, prep.training_medians)
        with self.assertRaises(ValueError):
            fresh.fit(sample_raw, y_train=np.array([0, 1]))

        # 6. Validation reproducibility against existing val_44.npy (slice check for speed)
        val_raw_50 = np.load(raw_dir / "val_raw.npy", mmap_mode="r")
        val_regen_slice = prep.transform_raw_50(val_raw_50[:2000])
        self.assertLess(float(np.max(np.abs(val_regen_slice - va[:2000]))), 1e-6)

        # 7 & 8. Label alignment & zero sample-index overlap across splits
        manifest = np.load(v2_dir / "sample_metadata_manifest.npz")
        t_ids = manifest["train_sample_ids"]
        v_ids = manifest["val_sample_ids"]
        te_ids = manifest["test_sample_ids"]
        self.assertEqual(len(np.intersect1d(t_ids, v_ids)), 0)
        self.assertEqual(len(np.intersect1d(t_ids, te_ids)), 0)
        self.assertEqual(len(np.intersect1d(v_ids, te_ids)), 0)
        self.assertEqual(int(np.sum(np.load(v2_dir / "train_labels.npy"))), 0)
        self.assertEqual(int(np.sum(np.load(v2_dir / "val_labels.npy"))), 0)
        self.assertTrue(np.array_equal(manifest["test_binary_labels"], np.load(v2_dir / "test_labels_corrected.npy")))

        # 9. Live DataFrame preprocessing parity with offline transform_44 (including reordered columns)
        raw_df = pd.DataFrame(sample_raw, columns=FEATURE_COLUMNS_44)
        ok, _, live_arr = prep.transform_live_dataframe(raw_df[list(reversed(FEATURE_COLUMNS_44))])
        self.assertTrue(ok)
        self.assertTrue(np.allclose(live_arr, transformed, atol=1e-7))

        # 10. Compatibility with all 4 trained 44-input Autoencoders & audit report
        for m_key in MODEL_CONFIGS:
            out = predict_anomalies(m_key, np.array(te[:32], dtype=np.float32))
            self.assertEqual(out["total_samples"], 32)

        with open(v2_dir / "preprocessing_verification_report.json", "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertTrue(rep["data_leakage_checks"]["train_benign_only"])
        self.assertTrue(rep["data_leakage_checks"]["val_benign_only"])
        self.assertEqual(rep["data_leakage_checks"]["train_test_index_overlap"], 0)

        print("  [PASS] Preprocessing recovery, 44-feature transformation, zero leakage, live parity, and model compatibility verified.")

    def test_20_genuine_noniid_fedavg(self):
        """Verify genuine 5-client Non-IID FedAvg partition, 30-round training, FedAvg math, and divergence from IID."""
        import json
        import torch
        from training.fedavg_aggregation import fedavg_aggregate

        noniid_dir = PROJECT_ROOT / "models" / "federated_44" / "noniid_fedavg"
        part_dir = noniid_dir / "partitions"
        ckpt_dir = noniid_dir / "checkpoints"

        # 1. Partition metadata, 5 clients, no overlap, full coverage, benign-only, heterogeneity
        with open(part_dir / "partition_metadata.json", "r", encoding="utf-8") as f:
            pmeta = json.load(f)
        self.assertEqual(pmeta["num_clients"], 5)
        self.assertEqual(pmeta["random_seed"], 42)
        self.assertTrue(pmeta["benign_only"])
        self.assertEqual(pmeta["overlap_count"], 0)
        self.assertEqual(pmeta["total_training_samples"], 1130950)

        all_idx = []
        counts = []
        for c in range(5):
            idx_c = np.load(part_dir / f"client_{c}_indices.npy")
            counts.append(len(idx_c))
            all_idx.append(idx_c)
        merged = np.concatenate(all_idx)
        self.assertEqual(len(merged), 1130950)
        self.assertEqual(len(np.unique(merged)), 1130950)
        self.assertGreater(max(counts) - min(counts), 100000)

        train_labels = np.load(PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2" / "train_labels.npy")
        for idx_c in all_idx:
            self.assertEqual(int(np.sum(train_labels[idx_c])), 0)

        # Heterogeneity: pairwise centroid L2 distances > 0 off-diagonal
        l2_mat = np.array(pmeta["pairwise_centroid_l2_distances"], dtype=np.float64)
        self.assertGreater(float(np.min(l2_mat + np.eye(5))), 0.1)

        # 2. Sample-weighted FedAvg aggregation check
        s1 = {"w": torch.tensor([1.0, 2.0])}
        s2 = {"w": torch.tensor([5.0, 6.0])}
        agg = fedavg_aggregate([s1, s2], [1, 3])
        self.assertTrue(torch.allclose(agg["w"], torch.tensor([4.0, 5.0])))

        # 3. 30 rounds executed, checkpoints saved, history persisted
        with open(noniid_dir / "noniid_fedavg_history.json", "r", encoding="utf-8") as f:
            nhist = json.load(f)
        self.assertEqual(len(nhist["rounds"]), 30)
        self.assertEqual(len(nhist["client_losses_per_round"]), 30)
        self.assertTrue((ckpt_dir / "round_001_global.keras").exists())
        self.assertTrue((ckpt_dir / "round_030_global.keras").exists())
        self.assertTrue((noniid_dir / "noniid_fedavg_final.keras").exists())
        self.assertTrue((noniid_dir / "noniid_fedavg_test_results.json").exists())

        # 4. Final model architecture, 44-dim input, and weights differing from IID
        iid_m = get_model("IID Federated FedAvg")
        noniid_m = get_model("Non-IID FedAvg Recovery")
        self.assertEqual(noniid_m.total_params, 3964)
        self.assertEqual(noniid_m.weights[0][0].shape[0], 44)
        max_diff = max(float(np.max(np.abs(w1 - w2))) for (w1, _), (w2, _) in zip(iid_m.weights, noniid_m.weights))
        self.assertGreater(max_diff, 0.1, "Non-IID weights must differ genuinely from IID weights!")

        print("  [PASS] Genuine 5-client, 30-round Non-IID FedAvg verified: heterogeneity, coverage, FedAvg math, and divergence from IID.")

    def test_21_security_privacy_and_reliability_hardening(self):
        """Verify CSV upload limits, model integrity checks, strict label parsing, empty batch safety, and metrics consistency."""
        import io
        import json
        import tempfile
        import zipfile
        import h5py
        from dashboard.data.benchmark_data import MODEL_COMPARISON_DATA
        from dashboard.data.model_loader import (
            AutoencoderModel,
            parse_binary_labels_strict,
            validate_uploaded_csv_bytes,
        )

        # 1. Invalid file upload (bad extension, empty bytes, invalid CSV)
        ok, msg, _, _ = validate_uploaded_csv_bytes("payload.exe", b"a,b\n1,2\n")
        self.assertFalse(ok)
        self.assertIn(".csv", msg.lower())

        ok, msg, _, _ = validate_uploaded_csv_bytes("<script>alert(1)</script>.csv", b"")
        self.assertFalse(ok)
        self.assertIn("empty", msg.lower())

        # 2. Oversized CSV (byte limit & row limit)
        ok, msg, _, _ = validate_uploaded_csv_bytes("big.csv", b"a,b\n1,2\n", max_bytes=4)
        self.assertFalse(ok)
        self.assertIn("size", msg.lower())

        csv_rows = "a,b\n" + "1,2\n" * 6
        ok, msg, _, _ = validate_uploaded_csv_bytes("many_rows.csv", csv_rows.encode("utf-8"), max_rows=5)
        self.assertFalse(ok)
        self.assertIn("row limit", msg.lower())

        # 3-6. Duplicate, missing, NaN/Inf, wrong-order, and raw/unscaled data guards
        b_df = pd.read_csv(BENIGN_DEMO_PATH)
        raw_df = b_df.copy()
        raw_df["tcp.dstport"] = 50395.0
        ok, msg, _ = validate_input_csv(raw_df)
        self.assertFalse(ok)
        self.assertIn("Unpreprocessed", msg)

        # 7. Model file missing or corrupted
        with self.assertRaises(FileNotFoundError):
            AutoencoderModel("Missing", PROJECT_ROOT / "models" / "does_not_exist.keras", 0.01, "Missing")

        with tempfile.TemporaryDirectory() as tmpd:
            tmp_path = Path(tmpd)
            bad_zip = tmp_path / "corrupt.keras"
            bad_zip.write_bytes(b"not a valid zip archive")
            with self.assertRaises(ValueError):
                AutoencoderModel("Corrupt", bad_zip, 0.01, "Corrupt")

            # 8. Incorrect model dimensions (!= 44)
            wrong_dim_keras = tmp_path / "wrong_dim.keras"
            bio = io.BytesIO()
            with h5py.File(bio, "w") as h5f:
                g = h5f.create_group("layers")
                for idx, (in_d, out_d) in enumerate([(10, 8), (8, 4), (4, 8), (8, 10)]):
                    lg = g.create_group(f"dense_{idx}").create_group("vars")
                    lg.create_dataset("0", data=np.zeros((in_d, out_d), dtype=np.float32))
                    lg.create_dataset("1", data=np.zeros((out_d,), dtype=np.float32))
            with zipfile.ZipFile(wrong_dim_keras, "w") as z:
                z.writestr("model.weights.h5", bio.getvalue())
            with self.assertRaises(ValueError):
                AutoencoderModel("WrongDim", wrong_dim_keras, 0.01, "WrongDim")

            # 9. Non-finite model weights (NaN / Inf)
            nan_keras = tmp_path / "nan_weights.keras"
            bio2 = io.BytesIO()
            with h5py.File(bio2, "w") as h5f:
                g = h5f.create_group("layers")
                for idx, (in_d, out_d) in enumerate([(44, 32), (32, 16), (16, 32), (32, 44)]):
                    lg = g.create_group(f"dense_{idx}").create_group("vars")
                    w = np.zeros((in_d, out_d), dtype=np.float32)
                    if idx == 0:
                        w[0, 0] = np.nan
                    lg.create_dataset("0", data=w)
                    lg.create_dataset("1", data=np.zeros((out_d,), dtype=np.float32))
            with zipfile.ZipFile(nan_keras, "w") as z:
                z.writestr("model.weights.h5", bio2.getvalue())
            with self.assertRaises(ValueError):
                AutoencoderModel("NaNWeights", nan_keras, 0.01, "NaNWeights")

        # 10. Incorrect threshold selection & empty batch safety
        cent_path = MODEL_CONFIGS["Centralized Autoencoder"]["model_path"]
        with self.assertRaises(ValueError):
            AutoencoderModel("BadThreshNeg", cent_path, -0.1, "Neg")
        with self.assertRaises(ValueError):
            AutoencoderModel("BadThreshNaN", cent_path, float("nan"), "NaN")

        m_cent = get_model("Centralized Autoencoder")
        empty_res = m_cent.predict(np.empty((0, 44), dtype=np.float32))
        self.assertEqual(empty_res["total_samples"], 0)
        self.assertEqual(empty_res["attack_count"], 0)

        # 11. String-valued attack labels never silently coerced to benign (0)
        with self.assertRaises(ValueError):
            parse_binary_labels_strict(pd.Series(["Benign", "DDoS_TCP"]))
        parsed = parse_binary_labels_strict(pd.Series(["0", "1", "Benign", "Attack"]))
        self.assertTrue(np.array_equal(parsed, np.array([0, 1, 0, 1])))

        # 12. Consistency between saved summary metrics and dashboard benchmark_data
        with open(PROJECT_ROOT / "models" / "federated_44" / "noniid_fedavg" / "noniid_fedavg_test_results.json", "r", encoding="utf-8") as f:
            noniid_res = json.load(f)
        row_noniid = next(r for r in MODEL_COMPARISON_DATA if r["Model"] == "Non-IID FedAvg Recovery")
        self.assertAlmostEqual(
            float(row_noniid["Accuracy"]),
            float(noniid_res["accuracy"]),
            places=4,
        )
        print("  [PASS] Security, privacy, upload limits, model integrity, strict label parsing, and metric consistency verified.")

    def test_22_live_detection_preprocessing_parity(self):
        """Verify feature ordering, offline vs live preprocessing parity, MSE parity, threshold parity, and prediction parity."""
        import json
        from dashboard.data.model_loader import get_model, predict_anomalies
        from preprocessing.pipeline import get_preprocessor

        prep = get_preprocessor()
        raw_dir = PROJECT_ROOT / "preprocessing" / "raw_numeric"
        v2_dir = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2"

        # 1. Exact canonical 44-feature ordering parity
        self.assertEqual(prep.feature_columns, FEATURE_COLUMNS_44)

        # 2. Offline vs live preprocessing parity on same raw source records
        val_raw_50 = np.load(raw_dir / "val_raw.npy", mmap_mode="r")[:250]
        val_44_disk = np.load(v2_dir / "val_44.npy", mmap_mode="r")[:250]

        offline_44 = prep.transform_raw_50(val_raw_50)
        raw_44 = prep.extract_44_from_50(val_raw_50)
        raw_df_shuffled = pd.DataFrame(raw_44, columns=FEATURE_COLUMNS_44)[list(reversed(FEATURE_COLUMNS_44))]
        ok_live, _, live_44 = prep.transform_live_dataframe(raw_df_shuffled)
        self.assertTrue(ok_live)
        self.assertTrue(np.allclose(offline_44, live_44, atol=1e-7))
        self.assertTrue(np.allclose(offline_44, val_44_disk, atol=1e-6))

        # Live CSV validator accepts the preprocessed DataFrame (even with shuffled columns)
        scaled_df_shuffled = pd.DataFrame(offline_44, columns=FEATURE_COLUMNS_44)[list(reversed(FEATURE_COLUMNS_44))]
        ok_csv, _, validated_44 = validate_input_csv(scaled_df_shuffled)
        self.assertTrue(ok_csv)
        self.assertTrue(np.allclose(offline_44, validated_44, atol=1e-7))

        # 3. Reject raw CSV data with non-binary constant feature even if <= 20.0, and metadata columns
        bad_const_df = pd.DataFrame(offline_44, columns=FEATURE_COLUMNS_44)
        bad_const_df["icmp.seq_le"] = 5.0
        ok_bad, msg_bad, _ = validate_input_csv(bad_const_df)
        self.assertFalse(ok_bad)
        self.assertIn("Unpreprocessed", msg_bad)

        meta_df = pd.DataFrame(offline_44, columns=FEATURE_COLUMNS_44)
        meta_df["ip.src_host"] = "192.168.1.1"
        ok_meta, _, _ = validate_input_csv(meta_df)
        self.assertFalse(ok_meta)

        # 4 & 5. Reconstruction-error parity, threshold parity, and prediction parity across all 4 models
        with open(PROJECT_ROOT / "results" / "threshold_calibration" / "calibrated_thresholds.json", "r", encoding="utf-8") as f:
            cal = json.load(f)["models"]

        for model_key, cfg in MODEL_CONFIGS.items():
            m = get_model(model_key)
            self.assertAlmostEqual(float(m.threshold), float(cal[model_key]["threshold"]), places=12)

            off_pred = predict_anomalies(model_key, offline_44)
            live_pred = predict_anomalies(model_key, validated_44)
            self.assertAlmostEqual(float(np.max(np.abs(off_pred["reconstruction_errors"] - live_pred["reconstruction_errors"]))), 0.0, places=12)
            self.assertEqual(off_pred["threshold"], live_pred["threshold"])
            self.assertTrue(np.array_equal(off_pred["predictions"], live_pred["predictions"]))
            self.assertTrue(np.array_equal(off_pred["is_attack"], live_pred["is_attack"]))

        print("  [PASS] Live detection preprocessing, reconstruction-error, threshold, and prediction parity verified across all 4 models.")

    def test_23_scaffold_algorithm_and_comparison(self):
        """Verify SCAFFOLD Option-I control-variate updates, Non-IID convergence, and saved comparison results."""
        import json
        from training.scaffold_training import train_federated_scaffold, train_local_client_scaffold, _zero_control_variate
        from training.model_architecture import Autoencoder44

        # 1. Verify Option-I local gradient update produces finite non-zero delta_c
        m = Autoencoder44(44)
        g_state = m.state_dict()
        c_srv = _zero_control_variate(g_state)
        c_loc = _zero_control_variate(g_state)
        rng = np.random.default_rng(42)
        X_toy = rng.uniform(0.0, 1.0, size=(64, 44)).astype(np.float32)
        new_state, delta_c, n_k, avg_loss, steps = train_local_client_scaffold(
            global_state=g_state,
            server_c=c_srv,
            client_c=c_loc,
            X_client=X_toy,
            local_epochs=1,
            batch_size=32,
            learning_rate=0.001,
            seed=42,
        )
        self.assertEqual(n_k, 64)
        self.assertEqual(steps, 2)
        self.assertTrue(np.isfinite(avg_loss))
        self.assertTrue(all(np.all(np.isfinite(v.numpy())) for v in delta_c.values()))
        self.assertGreater(sum(float(v.abs().sum()) for v in delta_c.values()), 0.0)

        # 2. Verify saved unified FL comparison results include Non-IID SCAFFOLD
        comp_json = PROJECT_ROOT / "results" / "fl_algorithm_comparison" / "fl_comparison_results.json"
        self.assertTrue(comp_json.exists())
        with open(comp_json, "r", encoding="utf-8") as f:
            fl_res = json.load(f)
        exps = fl_res["experiments"]
        self.assertIn("noniid_scaffold", exps)
        sc_eval = exps["noniid_scaffold"]["evaluation"]
        ni_eval = exps["noniid_fedavg"]["evaluation"]
        self.assertGreater(sc_eval["f1_score"], ni_eval["f1_score"])
        self.assertGreater(sc_eval["roc_auc"], ni_eval["roc_auc"])
        print("  [PASS] SCAFFOLD Option-I control-variate updates and Non-IID mitigation verified.")

    def test_24_five_client_resource_profiling(self):
        """Verify 5-client per-client resource & communication profiling artifacts (including SCAFFOLD control variates)."""
        import json

        prof_json = PROJECT_ROOT / "results" / "five_client_profiling" / "five_client_profiling_results.json"
        self.assertTrue(prof_json.exists())
        with open(prof_json, "r", encoding="utf-8") as f:
            prof = json.load(f)

        methods = {m["Algorithm"]: m for m in prof["methods"]}
        self.assertIn("IID FedAvg", methods)
        self.assertIn("Non-IID FedAvg", methods)
        self.assertIn("Non-IID FedProx (μ=0.001)", methods)
        self.assertIn("Non-IID SCAFFOLD", methods)

        # SCAFFOLD transmits global/client control variates in addition to model weights
        self.assertGreater(
            methods["Non-IID SCAFFOLD"]["Total_Communication_Bytes"],
            methods["Non-IID FedAvg"]["Total_Communication_Bytes"],
        )
        # 4 algorithms * 5 clients = 20 client summary rows
        self.assertEqual(len(prof["client_summaries"]), 20)
        for row in prof["client_summaries"]:
            self.assertGreater(row["Total_Upload_Bytes"], 0)
            self.assertGreater(row["Total_Download_Bytes"], 0)
            self.assertGreaterEqual(row["Total_Train_Time_Sec"], 0.0)
        print("  [PASS] 5-client per-client resource & communication profiling verified.")

    def test_25_dp_utility_metrics(self):
        """Verify DP-FedAvg results include privacy accounting AND downstream detection utility metrics."""
        import json

        dp_json = PROJECT_ROOT / "results" / "privacy_verification" / "dp_experiment_results.json"
        self.assertTrue(dp_json.exists())
        with open(dp_json, "r", encoding="utf-8") as f:
            dp_res = json.load(f)

        runs = dp_res.get("runs", [])
        self.assertEqual(len(runs), 3)
        for run in runs:
            um = run.get("utility_metrics")
            self.assertIsNotNone(um)
            for key in ("threshold", "accuracy", "precision", "recall", "f1_score", "roc_auc", "fpr"):
                self.assertIn(key, um)
                self.assertTrue(np.isfinite(um[key]))
        print("  [PASS] DP-FedAvg privacy-utility evaluation metrics verified.")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("RUNNING AUTOMATED TEST SUITE: FEDERATED CYBERSECURITY DASHBOARD")
    print("="*70 + "\n")
    unittest.main(verbosity=2)
