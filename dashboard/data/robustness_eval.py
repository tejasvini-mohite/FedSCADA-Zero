"""
Dynamic Gaussian Noise Robustness Evaluation Engine for FedSCADA-Zero.

Evaluates all available trained Autoencoders (Centralized, IID FedAvg, Non-IID FedAvg,
and Non-IID FedProx) across 0%, 1%, 5%, and 10% additive Gaussian noise using
fixed benign-validation calibrated thresholds and deterministic random seeds.
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from dashboard.config.app_config import (
    BASE_DIR,
    BENIGN_DEMO_PATH,
    ATTACK_DEMO_PATH,
    FEATURE_COLUMNS_44,
    MODEL_CONFIGS,
)
from dashboard.data.model_loader import get_model, validate_input_csv
from dashboard.data.zeroday_experiment import assign_protocol_attack_families

DYNAMIC_ROBUSTNESS_DIR = BASE_DIR / "results" / "dynamic_robustness"

NOISE_LEVELS = [
    {"label": "0% (Clean)", "std": 0.00},
    {"label": "1% Noise",   "std": 0.01},
    {"label": "5% Noise",   "std": 0.05},
    {"label": "10% Noise",  "std": 0.10},
]

_ROBUSTNESS_CACHE: Dict[int, Dict[str, Any]] = {}


def inject_gaussian_noise(X_clean: np.ndarray, noise_std: float, seed: int = 42) -> np.ndarray:
    """
    Applies reproducible zero-mean Gaussian noise N(0, noise_std^2) to features
    with non-negative lower bound clamping (>= 0.0) without truncating > 1.0
    out-of-range attack excursions. Does not mutate X_clean.
    """
    if noise_std <= 0.0:
        return X_clean.copy()
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=noise_std, size=X_clean.shape).astype(np.float32)
    return np.maximum(X_clean + noise, 0.0).astype(np.float32)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, errors: np.ndarray) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    fpr = float(fp / max(1, fp + tn))
    fnr = float(1.0 - rec)
    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, errors)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_true, errors)) if has_both else float("nan")
    return {
        "Accuracy": round(acc, 6),
        "Precision": round(prec, 6),
        "Recall": round(rec, 6),
        "F1-Score": round(f1, 6),
        "FPR": round(fpr, 6),
        "FNR": round(fnr, 6),
        "TPR": round(rec, 6),
        "ROC-AUC": round(roc_auc, 6) if np.isfinite(roc_auc) else None,
        "PR-AUC": round(pr_auc, 6) if np.isfinite(pr_auc) else None,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def run_dynamic_robustness_evaluation(
    seed: int = 42,
    save_outputs: bool = True,
    heldout_family: str = "TCP SYN / RST Floods & Scans",
) -> Dict[str, Any]:
    """
    Runs real inference across all available models and noise levels (0%, 1%, 5%, 10%)
    using fixed benign-validation calibrated thresholds and identical perturbed inputs.
    """
    if seed in _ROBUSTNESS_CACHE:
        return _ROBUSTNESS_CACHE[seed]

    b_df = pd.read_csv(BENIGN_DEMO_PATH)
    a_df = pd.read_csv(ATTACK_DEMO_PATH)
    ok_b, msg_b, X_benign = validate_input_csv(b_df)
    ok_a, msg_a, X_attack = validate_input_csv(a_df)
    if not ok_b:
        raise RuntimeError(f"Benign dataset error: {msg_b}")
    if not ok_a:
        raise RuntimeError(f"Attack dataset error: {msg_a}")

    X_clean = np.vstack([X_benign, X_attack]).astype(np.float32)
    y_clean = np.array([0] * len(X_benign) + [1] * len(X_attack), dtype=np.int8)
    families = assign_protocol_attack_families(X_clean, y_clean)

    benign_mask = (y_clean == 0)
    heldout_mask = (families == heldout_family)
    known_mask = (y_clean == 1) & (~heldout_mask)
    zd_eval_mask = benign_mask | heldout_mask
    known_eval_mask = benign_mask | known_mask

    summary_rows: List[Dict[str, Any]] = []
    subset_breakdown: Dict[str, Dict[str, Any]] = {}

    for nl in NOISE_LEVELS:
        lvl_label = nl["label"]
        sigma = nl["std"]
        X_noisy = inject_gaussian_noise(X_clean, sigma, seed=seed)

        for m_key in MODEL_CONFIGS.keys():
            model = get_model(m_key)
            res = model.predict(X_noisy)
            preds = res["predictions"]
            errs = res["reconstruction_errors"]
            thresh = float(res["threshold"])

            m_all = _compute_metrics(y_clean, preds, errs)
            m_zd = _compute_metrics((families[zd_eval_mask] == heldout_family).astype(int), preds[zd_eval_mask], errs[zd_eval_mask])
            m_known = _compute_metrics(y_clean[known_eval_mask], preds[known_eval_mask], errs[known_eval_mask])
            benign_fpr = float(np.mean(preds[benign_mask]))

            row = {
                "Model": m_key,
                "Noise_Level": lvl_label,
                "Noise_Std": sigma,
                "Random_Seed": seed,
                "Test_Samples": int(len(y_clean)),
                "Threshold": thresh,
                "Average_MSE": round(float(np.mean(errs)), 8),
                "Median_MSE": round(float(np.median(errs)), 8),
                **m_all,
            }
            summary_rows.append(row)

            subset_breakdown[f"{m_key}||{lvl_label}"] = {
                "benign_only": {
                    "samples": int(np.sum(benign_mask)),
                    "fpr": round(benign_fpr, 6),
                    "tnr": round(1.0 - benign_fpr, 6),
                    "mean_mse": round(float(np.mean(errs[benign_mask])), 8),
                },
                "known_attacks_vs_benign": m_known,
                "heldout_zeroday_vs_benign": m_zd,
                "combined_dataset": m_all,
            }

    summary_df = pd.DataFrame(summary_rows)
    payload = {
        "experiment": "Dynamic Gaussian Noise Robustness Evaluation",
        "timestamp": datetime.now().isoformat(),
        "random_seed": seed,
        "noise_definition": "Additive zero-mean Gaussian N(0, sigma^2) on [0, 1] normalized features, clipped to [0, 1].",
        "heldout_family_reference": heldout_family,
        "test_sample_count": int(len(y_clean)),
        "benign_sample_count": int(np.sum(benign_mask)),
        "attack_sample_count": int(np.sum(y_clean == 1)),
        "models_evaluated": list(MODEL_CONFIGS.keys()),
        "summary_df": summary_df,
        "subset_breakdown": subset_breakdown,
    }

    if save_outputs:
        DYNAMIC_ROBUSTNESS_DIR.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(DYNAMIC_ROBUSTNESS_DIR / "dynamic_robustness_metrics.csv", index=False)
        json_payload = {k: v for k, v in payload.items() if k != "summary_df"}
        json_payload["results"] = summary_rows
        with open(DYNAMIC_ROBUSTNESS_DIR / "dynamic_robustness_results.json", "w", encoding="utf-8") as f:
            json.dump(json_payload, f, indent=4)

    _ROBUSTNESS_CACHE[seed] = payload
    return payload
