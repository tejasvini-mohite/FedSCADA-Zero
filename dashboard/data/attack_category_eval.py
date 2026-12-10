"""
Dynamic Attack Category Evaluation Engine for FedSCADA-Zero.

Discovers attack categories from actual dataset telemetry, executes batch inference
across Centralized, IID FedAvg, and Non-IID FedAvg Autoencoders using their
independently calibrated thresholds, and computes category-wise anomaly metrics.
"""
import json
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from dashboard.config.app_config import (
    ATTACK_DEMO_PATH,
    FEATURE_COLUMNS_44,
    MODEL_CONFIGS,
)
from dashboard.data.model_loader import get_model, validate_input_csv
from dashboard.data.zeroday_experiment import (
    assign_protocol_attack_families,
    load_zeroday_results,
)

_EVAL_CACHE: Dict[str, Dict[str, Any]] = {}


def evaluate_attack_categories(
    heldout_family: Optional[str] = None,
    experiment_id: str = "zeroday_benign_only_v1",
) -> Dict[str, Any]:
    """
    Dynamically evaluates all 3 trained Autoencoders across all discovered attack
    categories in the verified 44-feature held-out attack dataset.
    """
    cache_key = f"{heldout_family}_{experiment_id}"
    if cache_key in _EVAL_CACHE:
        return _EVAL_CACHE[cache_key]

    if not ATTACK_DEMO_PATH.exists():
        raise FileNotFoundError(f"Held-out attack dataset not found at: {ATTACK_DEMO_PATH}")

    a_df = pd.read_csv(ATTACK_DEMO_PATH)
    ok, msg, X_attack = validate_input_csv(a_df)
    if not ok:
        raise ValueError(f"Attack dataset validation failed: {msg}")

    # Discover categories from actual dataset
    if "Attack_type" in a_df.columns:
        raw_cats = a_df["Attack_type"].fillna("Unknown").astype(str).to_numpy()
        category_source = "Dataset Attack_type Column"
    else:
        y_ones = np.ones(len(X_attack), dtype=np.int8)
        raw_cats = assign_protocol_attack_families(X_attack, y_ones)
        category_source = "Protocol-Signature Taxonomy (Attack_type absent in handover archive)"

    unique_cats = sorted(np.unique(raw_cats).tolist(), key=lambda c: -int(np.sum(raw_cats == c)))

    # Determine training exclusion status from saved zero-day experiment config
    try:
        zd_payload = load_zeroday_results()
        if heldout_family is None and zd_payload.get("experiments"):
            heldout_family = next(iter(zd_payload["experiments"].keys()))
    except Exception:
        pass

    per_model_rows: List[Dict[str, Any]] = []
    wide_rows: List[Dict[str, Any]] = []

    model_keys = list(MODEL_CONFIGS.keys())
    model_outputs = {}
    for m_key in model_keys:
        model = get_model(m_key)
        model_outputs[m_key] = model.predict(X_attack)

    for cat in unique_cats:
        mask = (raw_cats == cat)
        n_total = int(np.sum(mask))
        if n_total == 0:
            continue

        if heldout_family and cat == heldout_family:
            train_status = "Excluded (Held-Out Zero-Day Target)"
        else:
            train_status = "Excluded (Benign-Only Training)"

        wide_entry: Dict[str, Any] = {
            "Category": cat,
            "Test_Samples": n_total,
            "Training_Status": train_status,
        }

        for m_key in model_keys:
            out = model_outputs[m_key]
            cat_errs = out["reconstruction_errors"][mask]
            cat_preds = out["is_attack"][mask]
            thresh = float(out["threshold"])

            n_detected = int(np.sum(cat_preds))
            n_missed = n_total - n_detected
            recall = float(n_detected / n_total)
            fnr = float(n_missed / n_total)
            avg_mse = float(np.mean(cat_errs))
            med_mse = float(np.median(cat_errs))

            per_model_rows.append({
                "Attack_Category": cat,
                "Training_Status": train_status,
                "Model_Name": m_key,
                "Total_Samples": n_total,
                "Detected_Samples": n_detected,
                "Missed_Samples": n_missed,
                "Recall": round(recall, 6),
                "FNR": round(fnr, 6),
                "Average_MSE": avg_mse,
                "Median_MSE": med_mse,
                "Threshold": thresh,
                "Experiment_ID": experiment_id,
            })

            if m_key == "Centralized Autoencoder":
                wide_entry["Centralized_Recall"] = recall
                wide_entry["Centralized_Avg_MSE"] = avg_mse
            elif m_key == "IID Federated FedAvg":
                wide_entry["IID_FedAvg_Recall"] = recall
                wide_entry["IID_Avg_MSE"] = avg_mse
            elif m_key == "Non-IID FedAvg Recovery":
                wide_entry["NonIID_FedAvg_Recall"] = recall
                wide_entry["NonIID_Avg_MSE"] = avg_mse

        wide_rows.append(wide_entry)

    result = {
        "experiment_id": experiment_id,
        "heldout_family": heldout_family,
        "category_source": category_source,
        "discovered_categories": unique_cats,
        "total_attack_samples": int(len(X_attack)),
        "per_model_df": pd.DataFrame(per_model_rows),
        "wide_df": pd.DataFrame(wide_rows),
    }
    _EVAL_CACHE[cache_key] = result
    return result
