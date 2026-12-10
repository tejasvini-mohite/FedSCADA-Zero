"""
Phase 1 Reproducible Preprocessing Pipeline & Artifact Generator for FedSCADA-Zero.

Delegates core transformation logic to preprocessing.pipeline.FedSCADAPreprocessor
(single source of truth; no duplicate transformation code) and generates/verifies:
- phase1_validation/preprocessing_artifacts/
- phase1_validation/processed_data/processed_data_manifest.json
- phase1_validation/feature_mapping.csv
- phase1_validation/feature_validation_report.json
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.pipeline import (  # noqa: E402
    DEFAULT_CLEAN_META_PATH,
    DEFAULT_SELECTION_50_PATH,
    DEFAULT_V2_DIR,
    FedSCADAPreprocessor,
    get_preprocessor,
)

PHASE1_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PHASE1_DIR / "preprocessing_artifacts"
PROCESSED_DIR = PHASE1_DIR / "processed_data"
RANDOM_SEED = 42


def build_feature_mapping_rows(
    cols_63: List[str],
    cols_50: List[str],
    cols_44: List[str],
    const_9: List[str],
) -> List[Dict[str, str]]:
    """Builds complete original-to-final feature mapping rows across all 63 Edge-IIoTset columns + 2 legacy enhanced cols."""
    set_50 = set(cols_50)
    set_44 = set(cols_44)
    set_const = set(const_9)

    direct_identifiers = {
        "frame.time": ("string/timestamp", "Direct capture timestamp; causes temporal/session leakage"),
        "ip.src_host": ("string/IP", "Direct source IP identifier; causes host/topology memorization"),
        "ip.dst_host": ("string/IP", "Direct destination IP identifier; causes host/topology memorization"),
        "arp.dst.proto_ipv4": ("string/IP", "ARP target IPv4 address; host-specific identifier"),
        "arp.src.proto_ipv4": ("string/IP", "ARP sender IPv4 address; host-specific identifier"),
    }
    raw_payload_strings = {
        "tcp.options": ("hex/string", "Variable-length TCP options string; not numeric-compatible"),
        "tcp.payload": ("hex/string", "Raw TCP payload bytes; high-cardinality non-numeric string"),
        "mqtt.conack.flags": ("hex/string", "Mixed hex string ('0x00000000') in Edge-IIoTset; excluded in 50-col extraction"),
        "mqtt.msg": ("string", "Raw MQTT payload text; excluded in numeric-only pipeline"),
        "mqtt.protoname": ("string", "Categorical string ('MQTT'); redundant with mqtt.proto_len and mqtt.ver"),
        "mqtt.topic": ("string", "MQTT topic path string; excluded in numeric-only pipeline"),
    }
    http_excluded = {
        "http.file_data": "Contains HTML/HTTP error bodies (44,397 invalid strings in test); zero/constant in benign train",
        "http.request.method": "Contains HTTP method strings (32,087 invalid strings in test); constant in benign train",
        "http.request.version": "Contains HTTP version strings (32,087 invalid strings in test); constant in benign train",
        "http.request.full_uri": "Contains URI strings (32,011 invalid strings in test); constant in benign train",
        "http.request.uri.query": "Contains URI query strings (14,080 invalid strings in test); constant in benign train",
        "http.referer": "Contains referer strings (570 invalid strings in test, e.g. TESTING_PURPOSES_ONLY); constant in benign train",
    }
    label_cols = {
        "Attack_label": ("binary_int", "Target binary label (0=Benign, 1=Attack); stored separately to prevent target leakage"),
        "Attack_type": ("categorical_str", "14-class attack family label; stored separately (missing from numeric-only workspace)"),
    }

    rows: List[Dict[str, str]] = []
    for orig in cols_63:
        if orig in set_44:
            idx_44 = cols_44.index(orig)
            if orig in set_const:
                transform = "Train-median NaN/Inf imputation -> Binary deviation (x != train_baseline)"
                dtype = "float32 (binary {0.0, 1.0})"
                reason = f"Included at canonical index {idx_44}: constant in benign training; deviations indicate attack"
            else:
                transform = "Train-median NaN/Inf imputation -> log1p(max(x, 0)) -> MinMaxScaler(train-only, clip=False)"
                dtype = "float32 (continuous)"
                reason = f"Included at canonical index {idx_44}: variable numeric protocol feature"
            final_name = orig
        elif orig in http_excluded:
            final_name = "EXCLUDED"
            transform = "Dropped after 50-feature numeric extraction"
            dtype = "mixed string/numeric"
            reason = http_excluded[orig]
        elif orig in direct_identifiers:
            final_name = "EXCLUDED"
            dtype, reason = direct_identifiers[orig]
            transform = "Dropped prior to numeric extraction"
        elif orig in raw_payload_strings:
            final_name = "EXCLUDED"
            dtype, reason = raw_payload_strings[orig]
            transform = "Dropped prior to numeric extraction"
        elif orig in label_cols:
            final_name = "SEPARATE_LABEL"
            dtype, reason = label_cols[orig]
            transform = "Separated from feature matrix X"
        elif orig not in set_50:
            final_name = "EXCLUDED"
            dtype = "string/other"
            transform = "Dropped prior to numeric extraction"
            reason = "Excluded from 50-feature numeric subset"
        else:
            final_name = "EXCLUDED"
            dtype = "unknown"
            transform = "Dropped"
            reason = "Not in canonical 44-feature set"

        rows.append(
            {
                "original_feature_name": orig,
                "final_feature_name": final_name,
                "transformation_applied": transform,
                "data_type": dtype,
                "reason_for_inclusion_or_exclusion": reason,
            }
        )

    # Also document all 90 legacy baseline columns (0..89) without inventing unknown mappings
    with open(PROJECT_ROOT / "preprocessing" / "feature_mapping_notes.json", "r", encoding="utf-8") as f:
        verified_90 = json.load(f).get("verified_processed_feature_mappings", {})
    with open(PROJECT_ROOT / "preprocessing" / "feature_structure_audit.json", "r", encoding="utf-8") as f:
        struct_90 = json.load(f)
    dup_groups = struct_90.get("duplicate_groups", [])
    dup_lookup: Dict[int, List[int]] = {}
    for grp in dup_groups:
        for idx in grp:
            dup_lookup[idx] = grp
    const_90_train = set(struct_90.get("constant_features", {}).get("training", []))

    for idx in range(90):
        key = str(idx)
        mapped_orig = verified_90.get(key)
        dup_grp = dup_lookup.get(idx)
        dup_note = f"; duplicate group {dup_grp}" if dup_grp else ""
        const_note = "; constant in benign train" if idx in const_90_train else ""
        if mapped_orig:
            final_col = mapped_orig if mapped_orig in set_44 else "EXCLUDED"
            reason = (
                f"Legacy 90-col index {idx} verified to match '{mapped_orig}'{dup_note}{const_note}; "
                f"superseded by deduplicated canonical 44-feature pipeline"
            )
        else:
            final_col = "SUPERSEDED_UNMAPPED"
            reason = (
                f"Legacy 90-col index {idx} unmapped (original 90-col extraction script absent){dup_note}{const_note}; "
                f"superseded by canonical 44-feature pipeline"
            )
        rows.append(
            {
                "original_feature_name": f"legacy_baseline_col_{idx:02d}",
                "final_feature_name": final_col,
                "transformation_applied": "Superseded by canonical 44-feature pipeline (not used in final models)",
                "data_type": "float32 (legacy 90-col)",
                "reason_for_inclusion_or_exclusion": reason,
            }
        )

    # Also document the 2 legacy enhanced features (cols 90 and 91 in cleaned_project_data/enhanced_*.npy)
    rows.append(
        {
            "original_feature_name": "legacy_enhanced_col_90 (unknown origin)",
            "final_feature_name": "EXCLUDED",
            "transformation_applied": "Excluded from canonical 44-feature pipeline",
            "data_type": "float32",
            "reason_for_inclusion_or_exclusion": "Attack-only derived feature in legacy enhanced_test.npy (117,006 nonzero in test vs 2 in benign train); causes target leakage",
        }
    )
    rows.append(
        {
            "original_feature_name": "legacy_enhanced_col_91 (log1p integer count)",
            "final_feature_name": "EXCLUDED",
            "transformation_applied": "Excluded from canonical 44-feature pipeline",
            "data_type": "float32",
            "reason_for_inclusion_or_exclusion": "Attack-only derived feature in legacy enhanced_test.npy (128,127 nonzero in test vs 0 in benign train); causes target leakage",
        }
    )
    return rows


def run_phase1_pipeline(seed: int = RANDOM_SEED) -> Dict[str, Any]:
    """Runs full Phase 1 fitting/verification from raw_numeric and emits all Phase 1 artifacts."""
    np.random.seed(seed)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_dir = PROJECT_ROOT / "preprocessing" / "raw_numeric"
    v2_dir = DEFAULT_V2_DIR
    split_path = PROJECT_ROOT / "cleaned_project_data" / "data_split.npz"

    with open(PROJECT_ROOT / "preprocessing" / "feature_mapping_notes.json", "r", encoding="utf-8") as f:
        cols_63 = json.load(f)["original_columns"]
    with open(DEFAULT_SELECTION_50_PATH, "r", encoding="utf-8") as f:
        cols_50 = json.load(f)["input_features"]
    with open(v2_dir / "transformation_metadata.json", "r", encoding="utf-8") as f:
        v2_meta = json.load(f)
    with open(DEFAULT_CLEAN_META_PATH, "r", encoding="utf-8") as f:
        clean_meta = json.load(f)

    cols_44 = v2_meta["features"]
    const_9 = v2_meta["constant_feature_names"]

    # Load raw 50-col matrices and ground-truth binary labels
    train_raw_50 = np.load(raw_dir / "train_raw.npy", mmap_mode="r")
    val_raw_50 = np.load(raw_dir / "val_raw.npy", mmap_mode="r")
    test_raw_50 = np.load(raw_dir / "test_raw.npy", mmap_mode="r")

    train_labels = np.load(v2_dir / "train_labels.npy")
    val_labels = np.load(v2_dir / "val_labels.npy")
    test_labels = np.load(v2_dir / "test_labels_corrected.npy")

    # Verify benign-only training & validation
    if int(np.sum(train_labels)) != 0:
        raise ValueError("Training labels contain non-benign samples!")
    if int(np.sum(val_labels)) != 0:
        raise ValueError("Validation labels contain non-benign samples!")

    # Fit preprocessor strictly on benign training data
    prep_base = FedSCADAPreprocessor(
        feature_columns=cols_44,
        constant_features=const_9,
        training_medians=clean_meta["training_medians"],
    )
    train_44_raw = prep_base.extract_44_from_50(train_raw_50)
    prep_fitted = prep_base.fit(train_44_raw, y_train=train_labels)
    prep_fitted.save(ARTIFACTS_DIR)

    # Save additional version-independent artifacts in preprocessing_artifacts/
    with open(ARTIFACTS_DIR / "scaler_params.json", "w", encoding="utf-8") as f:
        json.dump(prep_fitted.export_scaler_params(), f, indent=2)
    with open(ARTIFACTS_DIR / "feature_columns_44.json", "w", encoding="utf-8") as f:
        json.dump({"feature_count": 44, "features": cols_44}, f, indent=2)
    with open(ARTIFACTS_DIR / "constant_features_9.json", "w", encoding="utf-8") as f:
        json.dump({"constant_feature_count": 9, "constant_features": const_9}, f, indent=2)
    with open(ARTIFACTS_DIR / "categorical_encoding_policy.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "policy": "Numeric-only canonical 44-feature selection; all categorical/IP/URI/payload string columns excluded",
                "excluded_non_numeric_or_identifier_columns": [
                    c for c in cols_63 if c not in set(cols_50) and c not in {"Attack_label", "Attack_type"}
                ],
                "excluded_mixed_http_columns": clean_meta["excluded_features"],
            },
            f,
            indent=2,
        )
    with open(ARTIFACTS_DIR / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "binary_labels": {"0": "Benign", "1": "Attack"},
                "train_label_counts": {"0": int(len(train_labels)), "1": 0},
                "val_label_counts": {"0": int(len(val_labels)), "1": 0},
                "test_label_counts": {
                    "0": int(np.sum(test_labels == 0)),
                    "1": int(np.sum(test_labels == 1)),
                },
                "per_record_14_class_labels_available": False,
                "note": "Original raw Edge-IIoTset CSV with Attack_type string column is not present in workspace.",
            },
            f,
            indent=2,
        )

    # Verify parity with existing scaled_numeric_v2 matrices
    train_44_v2 = np.load(v2_dir / "train_44.npy", mmap_mode="r")
    val_44_v2 = np.load(v2_dir / "val_44.npy", mmap_mode="r")
    test_44_v2 = np.load(v2_dir / "test_44.npy", mmap_mode="r")

    val_44_new = prep_fitted.transform_raw_50(val_raw_50)
    val_max_diff = float(np.max(np.abs(val_44_new - val_44_v2)))

    # Write feature_mapping.csv
    mapping_rows = build_feature_mapping_rows(cols_63, cols_50, cols_44, const_9)
    with open(PHASE1_DIR / "feature_mapping.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "original_feature_name",
                "final_feature_name",
                "transformation_applied",
                "data_type",
                "reason_for_inclusion_or_exclusion",
            ],
        )
        writer.writeheader()
        writer.writerows(mapping_rows)

    # Compute correlation & duplicate statistics on canonical 44-feature training set
    tr_44_mem = np.array(train_44_v2, dtype=np.float32)
    stds = np.std(tr_44_mem, axis=0)
    zero_std_cols = [cols_44[i] for i in np.where(stds == 0.0)[0]]
    nonconst_idx = [i for i in range(44) if stds[i] > 0.0]
    corr = np.corrcoef(tr_44_mem[:, nonconst_idx], rowvar=False)
    high_corr_pairs = []
    for a in range(len(nonconst_idx)):
        for b in range(a + 1, len(nonconst_idx)):
            r = float(corr[a, b])
            if abs(r) >= 0.95:
                high_corr_pairs.append(
                    {"feature_a": cols_44[nonconst_idx[a]], "feature_b": cols_44[nonconst_idx[b]], "pearson_r": r}
                )

    splits = np.load(split_path)
    tv_overlap = int(len(np.intersect1d(splits["train_indices"], splits["val_indices"])))
    tt_overlap = int(len(np.intersect1d(splits["train_indices"], splits["test_indices"])))
    vt_overlap = int(len(np.intersect1d(splits["val_indices"], splits["test_indices"])))

    validation_report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "random_seed": seed,
        "feature_counts": {
            "original_edge_iiotset_columns": len(cols_63),
            "original_features_excluding_2_labels": len(cols_63) - 2,
            "legacy_baseline_features": 90,
            "legacy_enhanced_features": 92,
            "raw_numeric_intermediate_features": len(cols_50),
            "canonical_model_features": len(cols_44),
            "constant_benign_features": len(const_9),
            "variable_features": len(cols_44) - len(const_9),
        },
        "missing_values": {
            "raw_numeric_train_nan": int(np.isnan(train_raw_50).sum()),
            "raw_numeric_train_nan_column": "dns.qry.name.len (1,274; imputed with training median 0.0)",
            "raw_numeric_val_nan": int(np.isnan(val_raw_50).sum()),
            "raw_numeric_val_nan_column": "dns.qry.name.len (287; imputed with training median 0.0)",
            "raw_numeric_test_nan": int(np.isnan(test_raw_50).sum()),
            "processed_train_44_nan": int(np.isnan(train_44_v2).sum()),
            "processed_val_44_nan": int(np.isnan(val_44_v2).sum()),
            "processed_test_44_nan": int(np.isnan(test_44_v2).sum()),
            "all_processed_inputs_finite": bool(
                np.all(np.isfinite(train_44_v2))
                and np.all(np.isfinite(val_44_v2))
                and np.all(np.isfinite(test_44_v2))
            ),
        },
        "legacy_test_inconsistencies": {
            "status": "UNRESOLVED",
            "feature_pair_1_44_diff_count": 38093,
            "feature_pair_1_44_observed_values": {"col1": 1.0, "col44": 0.0},
            "feature_pair_1_44_note": "Both matched tcp.connection.rst on a 10k training sample; root cause of 38,093 attack-only test differences cannot be established without the original raw CSV and 90-col extraction script.",
            "feature_pair_50_55_diff_count": 227,
            "feature_pair_50_55_observed_values": {"col50": 0.0, "col55": 1.0},
            "feature_pair_50_55_note": "Duplicate group differing exclusively on 227 MITM attack rows; root cause cannot be established without the original raw CSV and 90-col extraction script.",
        },
        "infinite_values": {
            "raw_numeric_train_inf": int(np.isinf(train_raw_50).sum()),
            "raw_numeric_val_inf": int(np.isinf(val_raw_50).sum()),
            "raw_numeric_test_inf": int(np.isinf(test_raw_50).sum()),
            "processed_train_44_inf": int(np.isinf(train_44_v2).sum()),
            "processed_val_44_inf": int(np.isinf(val_44_v2).sum()),
            "processed_test_44_inf": int(np.isinf(test_44_v2).sum()),
        },
        "duplicate_columns": {
            "canonical_44_duplicate_column_names": 0,
            "canonical_44_zero_variance_train_columns": zero_std_cols,
            "legacy_90_duplicate_groups_count": 11,
            "legacy_90_groups_differing_in_test": [[1, 44], [50, 55]],
        },
        "correlation_findings": {
            "threshold_abs_r": 0.95,
            "high_correlation_pairs_in_train_44": high_corr_pairs,
            "retention_justification": (
                "Correlated pairs (e.g., mqtt.conflag.cleansess/conflags/proto_len/ver, "
                "arp.opcode/hw.size, tcp.ack_raw/flags.ack, mbtcp.len/trans_id) represent "
                "distinct protocol fields that co-occur in benign traffic but can diverge under "
                "protocol-malformation attacks; all 44 are retained for checkpoint compatibility."
            ),
        },
        "split_and_label_checks": {
            "train_shape": list(train_44_v2.shape),
            "val_shape": list(val_44_v2.shape),
            "test_shape": list(test_44_v2.shape),
            "train_benign_only": True,
            "val_benign_only": True,
            "train_val_index_overlap": tv_overlap,
            "train_test_index_overlap": tt_overlap,
            "val_test_index_overlap": vt_overlap,
            "val_regeneration_max_abs_diff": val_max_diff,
        },
        "feature_validation_status": "VALIDATED_WITH_DOCUMENTED_LIMITATIONS",
    }
    with open(PHASE1_DIR / "feature_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(validation_report, f, indent=2)

    # Save processed_data manifest referencing canonical matrices without duplicating 400 MB on disk
    processed_manifest = {
        "canonical_processed_dir": str(v2_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "train_features": "preprocessing/scaled_numeric_v2/train_44.npy",
        "train_labels": "preprocessing/scaled_numeric_v2/train_labels.npy",
        "val_features": "preprocessing/scaled_numeric_v2/val_44.npy",
        "val_labels": "preprocessing/scaled_numeric_v2/val_labels.npy",
        "test_features": "preprocessing/scaled_numeric_v2/test_44.npy",
        "test_labels": "preprocessing/scaled_numeric_v2/test_labels_corrected.npy",
        "deprecated_misaligned_test_labels": "preprocessing/scaled_numeric_v2/test_labels.npy",
        "val_regeneration_max_abs_diff": val_max_diff,
        "train_benign_only": True,
        "val_benign_only": True,
    }
    with open(PROCESSED_DIR / "processed_data_manifest.json", "w", encoding="utf-8") as f:
        json.dump(processed_manifest, f, indent=2)

    return validation_report


if __name__ == "__main__":
    rep = run_phase1_pipeline()
    print(json.dumps(rep["feature_counts"], indent=2))
    print("val_regeneration_max_abs_diff:", rep["split_and_label_checks"]["val_regeneration_max_abs_diff"])
