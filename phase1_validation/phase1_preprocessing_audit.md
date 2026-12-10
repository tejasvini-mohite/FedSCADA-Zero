# Phase 1: Preprocessing Audit — FedSCADA-Zero

**Date:** 2026-12-08  
**Project:** FedSCADA-Zero: Privacy-Preserving Zero-Day Attack Detection in SCADA / ICS Networks  
**Status:** PARTIALLY COMPLETE (with documented raw-CSV & temporal-split limitations; canonical 44-feature pipeline validated)

---

## 1. Existing Pipeline Analysis

### 1.1 Dataset Lineage in the Workspace
The workspace contains three generations of Edge-IIoTset artifacts (`2,219,201` total records):

1. **Original Edge-IIoTset Schema (63 columns, not present as raw CSV):**
   - Documented in `preprocessing/feature_mapping_notes.json`: `61` feature columns + `2` label columns (`Attack_label`, `Attack_type`).
   - **Critical Availability Gap:** The original raw Edge-IIoTset CSV file is **not** present in the workspace. The earliest numeric matrices available are `preprocessing/raw_numeric/{train_raw.npy, val_raw.npy, test_raw.npy}` (`50` numeric columns) and `cleaned_project_data/{baseline_*.npy, enhanced_*.npy}` (`90` and `92` columns).
2. **Legacy Preprocessed Matrices (`cleaned_project_data/`, 90 & 92 features):**
   - `baseline_train.npy` `(1,130,950, 90)`, `baseline_val.npy` `(242,346, 90)`, `baseline_test.npy` `(845,905, 90)`
   - `enhanced_train.npy` `(1,130,950, 92)`, `enhanced_val.npy` `(242,346, 92)`, `enhanced_test.npy` `(845,905, 92)`
   - These matrices suffer from mixed-type duplicate encodings (`11` duplicate column groups in `feature_structure_audit.json`), test-only inconsistencies on feature pairs `(1, 44)` (`38,093` diffs) and `(50, 55)` (`227` MITM diffs), and `2` attack-only enhanced columns (`90`, `91`).
3. **Intermediate Raw Numeric Matrices (`preprocessing/raw_numeric/`, 50 features):**
   - `train_raw.npy` `(1,130,950, 50)`, `val_raw.npy` `(242,346, 50)`, `test_raw.npy` `(845,905, 50)` (`float32`).
   - Extracted from `50` numeric/coercible columns (`final_feature_selection.json`), excluding `10` direct identifier / payload / label columns (`frame.time`, `ip.src_host`, `ip.dst_host`, `arp.dst.proto_ipv4`, `arp.src.proto_ipv4`, `tcp.options`, `tcp.payload`, `mqtt.msg`, `Attack_label`, `Attack_type`) and `3` string columns (`mqtt.conack.flags`, `mqtt.protoname`, `mqtt.topic`).
4. **Canonical 44-Feature Pipeline (`preprocessing/scaled_numeric_v2/` & `preprocessing/pipeline.py`):**
   - Drops `6` mixed HTTP string/numeric columns (`http.file_data`, `http.request.method`, `http.request.version`, `http.request.full_uri`, `http.request.uri.query`, `http.referer`) that contained `570` to `44,397` invalid text strings in test (`numeric_extraction_invalid_audit.json`) while being constant `0.0` in benign training.
   - Retains `44` canonical features (`35` variable + `9` constant benign features):
     - `9` constant benign features: binary deviation `(x != train_baseline) -> {0.0, 1.0}`.
     - `35` variable features: `log1p(max(x, 0))` followed by `MinMaxScaler(feature_range=(0, 1), clip=False)` fitted on benign training data only (`1,130,950` rows).
   - Preserves `float32` output without clipping (`test_44.npy` max `1.0000`, `val_44.npy` max `1.001316`, `heldout_attack_demo.csv` max `2.9872` with `944` values `> 1.0`).

---

## 2. Investigation of the 90-to-44 Feature Reduction

### 2.1 Why Legacy 90-Feature Matrices Were Superseded
- **11 Duplicate Feature Groups (`feature_structure_audit.json`):** Legacy 90-feature preprocessing created redundant columns from mixed numeric/one-hot encodings of identical Edge-IIoTset fields (e.g., cols `[7, 60, 62, 68, 71]` all mapping to `mqtt.conflag.cleansess`; `[1, 44]` mapping to `tcp.connection.rst`; `[2, 43]` mapping to `tcp.connection.syn`; `[3, 47]` mapping to `tcp.connection.synack`).
- **Feature Pair `(1, 44)` (`38,093` test differences) — UNRESOLVED:** All `38,093` differing rows in `cleaned_project_data/baseline_test.npy` have **`col1 = 1.0, col44 = 0.0`**. Both indices matched `tcp.connection.rst` on an aligned 10,000-row training sample (`feature_mapping_notes.json`), and the test differences occur exclusively in attack categories (`DDoS_TCP`: `20,910`, `Port_Scanning`: `9,987`, `Uploading`: `5,655`, `Backdoor`: `827`, `Ransomware`: `572`, `Fingerprinting`: `135`, `DDoS_HTTP`: `7`). **Cause status: UNRESOLVED** — the original raw CSV and legacy 90-feature extraction script are absent from the workspace, so the exact cause of why `col44` is `0.0` while `col1` is `1.0` on these attack rows cannot be established. Neither value was overwritten or deleted.
- **Feature Pair `(50, 55)` (`227` test differences) — UNRESOLVED:** All `227` differing rows in `cleaned_project_data/baseline_test.npy` have **`col50 = 0.0, col55 = 1.0`**, belonging exclusively to the `MITM` attack category (`attack_category_audit.json`). **Cause status: UNRESOLVED** — both indices are unmapped in the legacy 90-feature dataset and the original 90-feature extraction script is absent, so the root cause cannot be established. Neither value was overwritten or deleted.
- **Missing-Value Handling Trace (`raw_numeric` -> `scaled_numeric_v2`):** In `preprocessing/raw_numeric/`, all `1,274` `NaN`s in `train_raw.npy` and all `287` `NaN`s in `val_raw.npy` occur exclusively in `dns.qry.name.len` (`test_raw.npy` has `0` `NaN`s). `FedSCADAPreprocessor` imputes them with `training_medians["dns.qry.name.len"] = 0.0` (fitted strictly on benign training data), followed by `binary_deviation(x != 0.0) -> 0.0`. All final `train_44.npy`, `val_44.npy`, and `test_44.npy` arrays are verified 100% finite (`0` NaNs, `0` Infs).
- **Enhanced Features `90` and `91`:**
  - `enhanced_train[:, 90]` has `2` nonzero entries (max `1.0`); `enhanced_train[:, 91]` is identically `0.0`.
  - `enhanced_test[:, 90]` has `117,006` nonzero entries (scaled discrete values, max `1.0233`); `enhanced_test[:, 91]` has `128,127` nonzero entries matching `log1p(integer_count)` (`expm1` distance to integer `<= 0.03125`, sample integers `1..15`).
  - **Exact original script generating cols `90` and `91` is not present in the workspace** (limitation reported rather than invented). Both columns are excluded from the canonical `44`-feature pipeline because they encode attack-only test artifacts.

### 2.2 Correlated Features in the Canonical 44-Feature Set
Pearson correlation analysis on `train_44.npy` (`1,130,950 x 44`) identified `10` pairs with `|r| >= 0.95` among the `35` non-constant features:
- `mqtt.conflag.cleansess`, `mqtt.conflags`, `mqtt.proto_len`, `mqtt.ver` (pairwise `r = 1.0` in benign traffic)
- `tcp.ack_raw` vs `tcp.flags.ack` (`r = 0.9944`)
- `arp.opcode` vs `arp.hw.size` (`r = 0.9853`)
- `mbtcp.len` vs `mbtcp.trans_id` (`r = 0.9808`)
- `mqtt.hdrflags` vs `mqtt.msgtype` (`r = 0.9668`)

**Retention Decision:** None of these features are deleted. They represent **distinct network protocol fields** (e.g., MQTT version vs protocol length vs clean-session flag) that happen to co-occur in normal traffic, but can diverge during protocol-malformation or fuzzing attacks. Retaining all `44` features also preserves exact input compatibility with all trained `44 -> 32 -> 16 -> 32 -> 44` Autoencoder checkpoints.

---

## 3. Issues Discovered & Corrections Performed

| Issue Found | Severity | Correction Performed |
| :--- | :--- | :--- |
| **`FedSCADAPreprocessor` did not handle `±Inf`** (`_impute_nans` checked `np.isnan` only; `fit()` did not mask `±Inf` before `np.nanmedian`) | High | Replaced `_impute_nans` with `_impute_nonfinite` (`~np.isfinite`) in `preprocessing/pipeline.py`, and masked `±Inf` to `NaN` inside `fit()` before computing training medians. |
| **Duplicate preprocessing implementation in `training/preprocessing_pipeline.py`** (`raw_50_to_scaled_44` used `!= 0.0` instead of `constant_baselines` and skipped NaN/Inf imputation) | Medium | Refactored `raw_50_to_scaled_44` to delegate directly to `get_preprocessor().transform_raw_50()`, eliminating divergent logic. |
| **Missing duplicate-column, label-column, and extra-column guards in `FedSCADAPreprocessor.transform_live_dataframe`** | Medium | Added strict checks rejecting duplicate headers, forbidden ground-truth label columns, and unexpected extra columns (`allow_extra_columns=False`). |
| **`scikit-learn` pickle version mismatch warning** (`scaler.joblib` pickled with `1.6.1`, runtime `1.9.1`) | Low-Medium | Added `export_scaler_params()` in `preprocessing/pipeline.py` and saved version-independent `scaler_params.json` + freshly fitted `scaler.joblib` (`1.9.1`) in `phase1_validation/preprocessing_artifacts/` (verified parity `<= 1.192e-07`). |
| **Misaligned legacy `test_labels.npy`** (`345,674` mismatches vs `test_labels_corrected.npy`) | High (Previously Fixed, Verified) | Verified `test_labels_corrected.npy` matches `np.isin(test_indices, attack_indices)` (`0` mismatches); documented `test_labels.npy` as deprecated in `processed_data_manifest.json`. |

---

## 4. Remaining Limitations

1. **Missing Raw Edge-IIoTset CSV:** Original raw CSV with string/categorical columns (`ip.src_host`, `frame.time`, `tcp.payload`, `Attack_type`) is absent from the workspace; therefore, raw CSV-to-`raw_numeric` extraction cannot be re-executed from scratch, and per-sample 14-class `Attack_type` string labels for all `603,558` test attacks cannot be recovered.
2. **Legacy 90/92 Feature Origins:** Because the legacy 90/92 feature generation script is absent, the exact formula for `enhanced_col_90` remains unrecovered (only `enhanced_col_91 ≈ log1p(integer_count)` is empirically established). Both are excluded from the canonical 44-feature pipeline.
3. **Random Row-Level Benign Splitting:** Benign indices `0..1,615,642` in `cleaned_project_data/data_split.npz` were randomly interleaved across train, validation, and normal test without session/timestamp grouping (see `data_leakage_audit.md`).
