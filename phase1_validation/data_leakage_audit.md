# Phase 1: Data Leakage Audit — FedSCADA-Zero

**Date:** 2026-12-08  
**Scope:** Split integrity, preprocessing fitting isolation, target/label leakage, duplicate & conflicting-label vectors, and temporal/session splitting in `Edge-IIoTset` (`2,219,201` total records).

---

## 1. Leakage Checks & Findings Summary

| Check | Status | Quantitative Finding | Severity |
| :--- | :--- | :--- | :--- |
| **Train/Val/Test sample-index disjointness** | PASS | `train_val = 0`, `train_test = 0`, `val_test = 0` overlaps across `data_split.npz` (`1,130,950` / `242,346` / `845,905`). | None |
| **Benign-only training & validation** | PASS | `train_labels.npy`: `0` attacks (`1,130,950` benign); `val_labels.npy`: `0` attacks (`242,346` benign). | None |
| **Train-only preprocessing fitting** | PASS | Imputation medians, `9` constant baselines, and `MinMaxScaler` are fitted strictly on benign training data (`test_08` verified). | None |
| **Target / label-derived features** | PASS (in 44-feat) | Legacy attack-only `enhanced_col_90` (`117,006` nonzero in test) and `enhanced_col_91` (`128,127` nonzero in test) are excluded from the 44-feature pipeline. Live CSV validators reject label columns. | None |
| **Test label alignment** | FIXED / PASS | Legacy `test_labels.npy` had `345,674` misaligned labels; `test_labels_corrected.npy` matches `np.isin(test_idx, attack_idx)` with `0` mismatches. | Resolved |
| **Exact duplicate 44-feature vectors & conflicting labels** | DOCUMENTED LIMITATION | `train_44`: `90,668` internal duplicate vectors (`1,040,282` unique). `val_44`: `5,328` internal duplicates (`237,018` unique). `test_44`: `671,360` duplicate rows (`174,545` unique), including **`1,126` unique vectors with conflicting benign/attack labels** (`192,579` benign + `478,243` attack = `670,822` rows). Cross-split exact vector collisions: `train-val = 35,035`, `train-test = 24,852`, `val-test = 5,352`. | **High (Research Limitation)** |
| **Session / temporal-order splitting** | DOCUMENTED LIMITATION | Benign indices `0..1,615,642` in `data_split.npz` are randomly interleaved across train (`0..1,615,641`), val (`2..1,615,640`), and normal test (`5..1,615,642`). | **Medium-High (Research Limitation)** |

---

## 2. Detailed Analysis of High-Impact Findings

### 2.1 Why `1,126` Vectors Have Conflicting Labels (`670,822` Test Rows)
When the `61`-feature Edge-IIoTset schema is projected onto `44` numeric packet-header/length/flag features:
- Direct network identifiers (`ip.src_host`, `ip.dst_host`, `frame.time`) and payload/URI strings (`tcp.payload`, `http.file_data`, `http.request.full_uri`, `http.request.uri.query`, `http.request.method`, `http.referer`, `mqtt.msg`, `mqtt.topic`) are excluded to prevent host memorization and handle non-numeric payloads.
- Consequently, application-layer attacks (e.g., SQL injection or XSS carried in HTTP URI/payload with standard TCP ACK headers) collapse onto the **exact same 44-feature numeric vector** as benign HTTP/TCP packets.
- **Why records were NOT deleted:** Removing duplicate 44-feature packet-header vectors would distort the true network traffic volume distribution and artificially deflate false-positive / false-negative counts. Instead, this finding is explicitly documented as an **irreducible Bayes-error floor** of stateless 44-feature packet-level numeric representation.

### 2.2 Random Interleaved Splitting Across Benign Indices (`0..1,615,642`)
- In `cleaned_project_data/data_split.npz`, `train_indices`, `val_indices`, and `normal_test_indices` are shuffled draws across the contiguous benign block `[0, 1,615,642]`, whereas `attack_indices` occupy `[1,615,643, 2,219,200]`.
- Because `frame.time` and session/device IDs are not present in the workspace, we cannot re-split by capture session or timestamp. Random packet-level splitting across a time-ordered capture contributes to the `24,852` exact benign vector collisions between `train_44` and `test_44`.

---

## 3. Corrective Actions Taken & Recommendations

1. **Enforced Train-Only Fitting:** `FedSCADAPreprocessor.fit()` rejects any non-benign label (`y_train != 0`), computes medians ignoring `±Inf`, and fits `MinMaxScaler(clip=False)` strictly on benign training data.
2. **Eliminated Label & Extra-Column Leakage in Live Inference:** `FedSCADAPreprocessor.transform_live_dataframe()` and `validate_input_csv()` both reject forbidden label columns (`Attack_label`, `Attack_type`, `label`, `target`, `class`, `y`, `is_attack`), duplicate columns, and unexpected extra columns.
3. **Excluded Attack-Only Legacy Features:** Legacy `enhanced_col_90` and `enhanced_col_91` remain strictly excluded.
4. **Recommendation for Future Work (if raw PCAP/CSV is re-acquired):** Perform **session/flow-grouped or chronological splitting** on `frame.time` / `(ip.src_host, ip.dst_host)` and include safe payload-length/entropy statistics (fitted on benign train) to resolve the `1,126` conflicting-label vector collisions.
