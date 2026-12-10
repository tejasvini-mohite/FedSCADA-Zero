# Phase 1 Completion Report — FedSCADA-Zero

**Phase:** Phase 1 — Dataset & Preprocessing Validation  
**Date:** 2026-12-08  
**Overall Status:** **PARTIALLY COMPLETE** (All pipeline, artifact, test, and checkpoint-compatibility criteria met; raw-CSV-dependent items and temporal re-splitting blocked by absence of original raw Edge-IIoTset CSV in workspace)

---

## 1. Completion Criteria Checklist

| Criterion | Status | Evidence |
| :--- | :--- | :--- |
| Reproducible preprocessing pipeline | **MET** | [preprocessing/pipeline.py](file:///c:/Users/tejas/OneDrive/Desktop/Major%20project/Federated%20Learning%20Project-20261112T101218Z-1-001/Federated%20Learning%20Project/preprocessing/pipeline.py), [phase1_validation/preprocessing_pipeline.py](file:///c:/Users/tejas/OneDrive/Desktop/Major%20project/Federated%20Learning%20Project-20261112T101218Z-1-001/Federated%20Learning%20Project/phase1_validation/preprocessing_pipeline.py); `val_44` regeneration max abs diff `1.192e-07` (`1` float32 ULP). |
| 90-to-44 feature mapping documented & justified | **MET (with documented gaps)** | [phase1_validation/feature_mapping.csv](file:///c:/Users/tejas/OneDrive/Desktop/Major%20project/Federated%20Learning%20Project-20261112T101218Z-1-001/Federated%20Learning%20Project/phase1_validation/feature_mapping.csv) and [phase1_validation/phase1_preprocessing_audit.md](file:///c:/Users/tejas/OneDrive/Desktop/Major%20project/Federated%20Learning%20Project-20261112T101218Z-1-001/Federated%20Learning%20Project/phase1_validation/phase1_preprocessing_audit.md). Original raw CSV & legacy `enhanced_col_90` formula unavailable and explicitly reported. |
| Consistent 44-feature ordering | **MET** | `FEATURE_COLUMNS_44` matches `transformation_metadata.json` and `feature_columns_44.json` identically; reordered DataFrames are canonically reordered (`test_03`). |
| Missing & infinite values handled | **MET** | `_impute_nonfinite()` replaces both `NaN` and `±Inf` using training medians only (`test_04`, `test_05`); `processed_{train,val,test}_44` have `0` NaNs and `0` Infs. |
| Training-only preprocessing fitting | **MET** | `fit()` rejects non-benign labels and fits medians, constant baselines, and `MinMaxScaler(clip=False)` strictly on benign training data (`test_08`). |
| Data leakage checks completed | **MET** | [phase1_validation/data_leakage_audit.md](file:///c:/Users/tejas/OneDrive/Desktop/Major%20project/Federated%20Learning%20Project-20261112T101218Z-1-001/Federated%20Learning%20Project/phase1_validation/data_leakage_audit.md) documents `0` index overlap, `1,126` conflicting-label 44-feature vectors (`670,822` rows), and random-interleaved benign split limitation. |
| Benign-only training & validation datasets | **MET** | `train_labels.npy`: `1,130,950` benign (`0` attacks); `val_labels.npy`: `242,346` benign (`0` attacks) (`test_13`, `test_14`). |
| Existing model checkpoint compatibility verified | **MET** | All trained `.keras` checkpoints (`centralized_autoencoder_44.keras`, `iid_fedavg_checkpoints/round_030_global.keras`, `noniid_fedavg_final.keras`, plus `MODEL_CONFIGS` FedProx) share `44 -> 32 -> 16 -> 32 -> 44` (`3,964` params) and execute cleanly (`test_12`, `test_dashboard.py`). |
| Automated tests pass | **MET** | `phase1_validation/test_preprocessing.py`: **15/15 passed** (`test_01`–`test_15`, including per-feature verification of all 9 constant features); `tests/test_dashboard.py`: **20/20 passed**. |
| All reports & artifacts saved | **MET** | All deliverables saved under `phase1_validation/`. |

---

## 2. Verification Evidence

- **`python phase1_validation/preprocessing_pipeline.py`** — Exited with code `0`; generated `phase1_validation/preprocessing_artifacts/`, `phase1_validation/processed_data/processed_data_manifest.json`, `phase1_validation/feature_mapping.csv`, and `phase1_validation/feature_validation_report.json` (`val_regeneration_max_abs_diff = 1.1920928955078125e-07`).
- **9 Constant-Feature Verification (`raw_numeric` vs `scaled_numeric_v2`):** All 9 constant features (`icmp.seq_le`, `icmp.transmit_timestamp`, `icmp.unused`, `http.content_length`, `http.response`, `http.tls_port`, `dns.qry.name.len`, `dns.qry.type`, `mqtt.msg_decoded_as`) have `baseline = 0.0`, `0` deviations in `train_raw`, `val_raw`, `test_raw`, and `0` mismatches against `test_44.npy`; binary-deviation logic (`x != baseline -> 1.0`) is verified per feature in `test_15_nine_constant_features_verification`.
- **`python phase1_validation/test_preprocessing.py`** — Exited with code `0`; **15/15 tests passed**.
- **`python tests/test_dashboard.py`** — Exited with code `0`; **20/20 tests passed**.

---

## 3. Unresolved Issues & Blocking External Factors
1. **Original raw Edge-IIoTset CSV is not present in the workspace:** Full raw-CSV-to-`raw_numeric` re-extraction, session/timestamp re-splitting (`frame.time`, `ip.src_host`), and per-record 14-class `Attack_type` label recovery for all `603,558` test attacks cannot be performed without the external raw CSV.
2. **Legacy 90-feature test inconsistencies (`38,093` and `227` diffs) — UNRESOLVED:** Observed `col1=1.0, col44=0.0` (`38,093` attack rows) and `col50=0.0, col55=1.0` (`227` MITM rows) in `cleaned_project_data/baseline_test.npy`, as well as `77` unmapped legacy-90 indices and `enhanced_col_90` construction, cannot be traced to source because the original 90-feature extraction script and raw CSV are absent.
3. **Conflicting-label 44-feature collisions (`1,126` vectors / `670,822` test rows) — UNRESOLVED LIMITATION:** Inherent to the stateless 44-feature numeric projection; cannot be resolved without raw payload/URI or flow-level features from the original CSV.
