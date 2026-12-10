"""
Runs the Optional Client-Level DP-FedAvg Experiment & Federated Privacy Boundary Audit.

Saves results separately to results/privacy_verification/dp_experiment_results.json
without modifying any baseline FedAvg or FedProx models.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.config.app_config import ATTACK_DEMO_PATH, BENIGN_DEMO_PATH, FEATURE_COLUMNS_44
from training.differential_privacy import run_dp_fedavg_experiment


def main() -> None:
    val_path = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2" / "val_44.npy"
    b_df = pd.read_csv(BENIGN_DEMO_PATH)
    a_df = pd.read_csv(ATTACK_DEMO_PATH)
    X_train = b_df[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32)
    X_eval = np.vstack([
        b_df[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32),
        a_df[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32),
    ])
    y_eval = np.concatenate([
        np.zeros(len(b_df), dtype=int),
        np.ones(len(a_df), dtype=int),
    ])

    if val_path.exists():
        X_val = np.load(val_path)[:2000]
    else:
        X_val = X_train[:200]

    runs = []
    configs = [
        ("FedAvg (Clipped, σ=0.0, Non-Private)", 1.0, 0.0),
        ("DP-FedAvg (C=1.0, σ=1.0)", 1.0, 1.0),
        ("DP-FedAvg (C=1.0, σ=2.0)", 1.0, 2.0),
    ]

    for label, clip_c, sigma in configs:
        res = run_dp_fedavg_experiment(
            X_train_benign=X_train,
            X_val_benign=X_val,
            num_clients=5,
            rounds=10,
            clip_norm=clip_c,
            noise_multiplier=sigma,
            delta=1e-5,
            local_epochs=1,
            batch_size=64,
            seed=42,
            X_eval=X_eval,
            y_eval=y_eval,
            threshold_percentile=99.0,
        )
        eps = res["privacy_accounting"]["epsilon"]
        eps_str = "∞ (Non-Private)" if not np.isfinite(eps) else f"{eps:.4f}"
        um = res.get("utility_metrics") or {}
        print(
            f"[{label}] eps={eps_str} | delta=1e-5 | final_val_mse={res['final_val_mse']:.6e} | "
            f"acc={um.get('accuracy', 0)*100:.2f}% | f1={um.get('f1_score', 0)*100:.2f}% | "
            f"roc_auc={um.get('roc_auc', 0):.4f} | audits_passed={res['all_payload_audits_passed']}"
        )
        runs.append({
            "label": label,
            "config": res["config"],
            "privacy_accounting": {
                k: (None if (isinstance(v, float) and not np.isfinite(v)) else v)
                for k, v in res["privacy_accounting"].items()
            },
            "final_val_mse": res["final_val_mse"],
            "utility_metrics": um,
            "all_payload_audits_passed": res["all_payload_audits_passed"],
            "round_history": res["round_history"],
        })

    out_dir = PROJECT_ROOT / "results" / "privacy_verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dp_experiment_results.json"

    payload = {
        "timestamp": datetime.now().isoformat(),
        "scope_note": (
            "Optional experimental DP-FedAvg run evaluated separately from baseline "
            "FedAvg and FedProx production models. Baseline models do NOT use DP or Secure Aggregation."
        ),
        "baseline_protection_status": {
            "Local Raw Data Isolation (On-Device Training)": "Implemented",
            "Model Parameter Update Exchange Only (state_dict + n_k)": "Implemented",
            "Secure Aggregation (Cryptographic Masking / MPC)": "Not Implemented (Future Work)",
            "Differential Privacy in Baseline FedAvg / FedProx": "Not Implemented",
            "Optional Client-Level DP-FedAvg + RDP Accountant": "Implemented (Optional Experiment)",
        },
        "runs": runs,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved DP & privacy verification results -> {out_path}")


if __name__ == "__main__":
    main()
