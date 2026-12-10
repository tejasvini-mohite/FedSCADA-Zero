"""
Reproducible Noise Robustness Evaluation Script for SCADA/IIoT Anomaly Detection.

Protocol:
1. Loads trained Autoencoders (Centralized, IID FedAvg, Non-IID FedAvg) and calibrated thresholds.
2. Injects controlled zero-mean Gaussian noise N(0, sigma^2) with sigma in [0.00, 0.01, 0.05, 0.10].
3. Features are clipped to [0, 1] to maintain valid normalized input boundaries.
4. Evaluates row-wise MSE reconstruction errors against calibrated decision thresholds.
5. Computes Accuracy, Precision, Recall (TPR), F1-Score, False Positive Rate (FPR), False Negative Rate (FNR), and ROC-AUC.
6. Outputs results to a dedicated standalone directory (results/reproduced_robustness/) without altering benchmark files.
"""
import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data.model_loader import get_model, MODEL_CONFIGS

NOISE_LEVELS = [
    {"label": "0% (Clean)", "std": 0.00},
    {"label": "1% Noise",   "std": 0.01},
    {"label": "5% Noise",   "std": 0.05},
    {"label": "10% Noise",  "std": 0.10},
]


def run_robustness_evaluation(data_source: str = "demo", seed: int = 42, output_dir: str = "results/reproduced_robustness"):
    """Executes the standard noise robustness experiment protocol."""
    np.random.seed(seed)
    out_path = PROJECT_ROOT / output_dir
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("REPRODUCIBLE NOISE ROBUSTNESS EVALUATION PROTOCOL")
    print(f"Data Source: {data_source} | Random Seed: {seed}")
    print(f"Output Directory: {out_path}")
    print("=" * 70)

    # 1. Load Data
    if data_source == "demo":
        b_path = PROJECT_ROOT / "dashboard" / "demo_data" / "benign_validation_demo.csv"
        a_path = PROJECT_ROOT / "dashboard" / "demo_data" / "heldout_attack_demo.csv"
        b_df = pd.read_csv(b_path)
        a_df = pd.read_csv(a_path)
        X = np.vstack([b_df.values, a_df.values])
        y = np.array([0] * len(b_df) + [1] * len(a_df))
        print(f"Loaded demo dataset: {len(b_df)} benign + {len(a_df)} attack = {len(X)} total samples.")
    else:
        raise ValueError(f"Unknown data source: {data_source}")

    results = []

    # 2. Iterate across models and noise levels
    for m_key, m_meta in MODEL_CONFIGS.items():
        model = get_model(m_key)
        print(f"\n--- Model: {model.name} (Threshold: {model.threshold:.6e}) ---")

        for nl in NOISE_LEVELS:
            lvl_name = nl["label"]
            sigma = nl["std"]

            # Set reproducible seed per perturbation pass
            np.random.seed(seed)
            if sigma > 0:
                noise = np.random.normal(loc=0.0, scale=sigma, size=X.shape)
                X_eval = np.clip(X + noise, 0.0, 1.0)
            else:
                X_eval = X.copy()

            # Execute forward pass and threshold comparison
            res = model.predict(X_eval)
            preds = res["predictions"]
            errors = res["reconstruction_errors"]

            # Metrics
            acc = accuracy_score(y, preds)
            rec = recall_score(y, preds)
            prec = precision_score(y, preds, zero_division=0)
            f1 = f1_score(y, preds, zero_division=0)
            
            neg_mask = (y == 0)
            fpr = float(np.mean(preds[neg_mask])) if np.sum(neg_mask) > 0 else 0.0
            fnr = 1.0 - rec

            try:
                auc = roc_auc_score(y, errors)
            except Exception:
                auc = float("nan")

            row = {
                "Model": model.name,
                "Model_Key": m_key,
                "Noise_Level": lvl_name,
                "Noise_Std": sigma,
                "Accuracy": round(float(acc), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1-Score": round(float(f1), 4),
                "FPR": round(float(fpr), 4),
                "FNR": round(float(fnr), 4),
                "ROC-AUC": round(float(auc), 4),
                "Mean_Reconstruction_Error": round(float(np.mean(errors)), 6)
            }
            results.append(row)
            print(f"  [{lvl_name:<10}] Rec: {rec*100:6.2f}% | Prec: {prec*100:6.2f}% | F1: {f1:.4f} | FPR: {fpr*100:6.2f}% | AUC: {auc:.4f}")

    # 3. Save Output Artifacts
    res_df = pd.DataFrame(results)
    csv_file = out_path / "reproduced_noise_robustness.csv"
    res_df.to_csv(csv_file, index=False)

    json_file = out_path / "reproduced_noise_robustness.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "Gaussian Noise Robustness Evaluation",
            "seed": seed,
            "data_source": data_source,
            "sample_count": len(X),
            "results": results
        }, f, indent=4)

    print(f"\n[DONE] Experiment completed successfully. Results saved to:")
    print(f"  CSV:  {csv_file}")
    print(f"  JSON: {json_file}")
    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Noise Robustness Evaluation Experiment.")
    parser.add_argument("--source", type=str, default="demo", help="Dataset source (default: demo)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default="results/reproduced_robustness", help="Output directory")
    args = parser.parse_args()

    run_robustness_evaluation(data_source=args.source, seed=args.seed, output_dir=args.output)
