"""
Reproducible FedAvg vs. FedProx Experimental Comparison Runner.

Runs 5 experiments under identical architecture, preprocessing, seed=42,
5 simulated clients, 30 communication rounds, and 1 local epoch/round:
  1. IID FedAvg (mu=0)
  2. Non-IID FedAvg (mu=0)
  3. Non-IID FedProx (mu=0.001)
  4. Non-IID FedProx (mu=0.01)
  5. Non-IID FedProx (mu=0.1)

Selects the best Non-IID FedProx mu strictly by benign validation loss (never test data),
evaluates all models on the verified 44-feature held-out dataset, and saves JSON + CSV results.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.config.app_config import BASE_DIR, BENIGN_DEMO_PATH, ATTACK_DEMO_PATH, FEATURE_COLUMNS_44
from dashboard.data.model_loader import AutoencoderModel
from training.preprocessing_pipeline import raw_50_to_scaled_44
from training.fedprox_training import train_federated_fedprox

RAW_NUMERIC_DIR = BASE_DIR / "preprocessing" / "raw_numeric"
SCALED_V2_DIR = BASE_DIR / "preprocessing" / "scaled_numeric_v2"


def evaluate_saved_model(model_path: Path, threshold: float, X_eval: np.ndarray, y_eval: np.ndarray, name: str) -> dict:
    ae = AutoencoderModel(name=name, model_path=model_path, threshold=threshold, description=name)
    out = ae.predict(X_eval)
    preds = out["predictions"]
    errs = out["reconstruction_errors"]
    neg_mask = (y_eval == 0)

    return {
        "accuracy": round(float(accuracy_score(y_eval, preds)), 6),
        "precision": round(float(precision_score(y_eval, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_eval, preds, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_eval, preds, zero_division=0)), 6),
        "fpr": round(float(np.mean(preds[neg_mask])), 6),
        "roc_auc": round(float(roc_auc_score(y_eval, errs)), 6),
        "pr_auc": round(float(average_precision_score(y_eval, errs)), 6),
        "mean_eval_mse": round(float(np.mean(errs)), 6),
    }


def main():
    parser = argparse.ArgumentParser(description="Run FedAvg vs FedProx Experiments")
    parser.add_argument("--train-samples", type=int, default=100000)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="results/fedprox_experiments")
    args = parser.parse_args()

    out_root = PROJECT_ROOT / args.output
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("FEDSCADA-ZERO: FEDAVG VS. FEDPROX (NON-IID) EXPERIMENTAL SUITE")
    print("=" * 72)

    # 1. Load benign training and validation data
    train_raw = np.load(RAW_NUMERIC_DIR / "train_raw.npy", mmap_mode="r")
    n_train = min(args.train_samples, len(train_raw))
    X_train_benign = raw_50_to_scaled_44(train_raw[:n_train])
    X_val_benign = np.load(SCALED_V2_DIR / "val_44.npy").astype(np.float32)

    # 2. Load held-out evaluation dataset (benign + unseen attacks)
    b_df = pd.read_csv(BENIGN_DEMO_PATH)
    a_df = pd.read_csv(ATTACK_DEMO_PATH)
    X_eval = np.vstack([b_df[FEATURE_COLUMNS_44].values, a_df[FEATURE_COLUMNS_44].values]).astype(np.float32)
    y_eval = np.array([0] * len(b_df) + [1] * len(a_df), dtype=np.int8)

    configs = [
        {"id": "iid_fedavg", "label": "IID FedAvg (μ=0)", "partition": "iid", "mu": 0.0},
        {"id": "noniid_fedavg", "label": "Non-IID FedAvg (μ=0)", "partition": "noniid", "mu": 0.0},
        {"id": "noniid_fedprox_0.001", "label": "Non-IID FedProx (μ=0.001)", "partition": "noniid", "mu": 0.001},
        {"id": "noniid_fedprox_0.01", "label": "Non-IID FedProx (μ=0.01)", "partition": "noniid", "mu": 0.01},
        {"id": "noniid_fedprox_0.1", "label": "Non-IID FedProx (μ=0.1)", "partition": "noniid", "mu": 0.1},
    ]

    results_map = {}
    table_rows = []

    for cfg in configs:
        print(f"\nRunning {cfg['label']} ({args.rounds} rounds, 5 clients, {n_train:,} train samples)...")
        exp_dir = out_root / cfg["id"]
        train_res = train_federated_fedprox(
            X_train_benign=X_train_benign,
            X_val_benign=X_val_benign,
            partition_type=cfg["partition"],
            mu=cfg["mu"],
            num_clients=5,
            rounds=args.rounds,
            local_epochs=1,
            batch_size=1024,
            learning_rate=0.001,
            seed=args.seed,
            output_dir=exp_dir,
            model_filename=f"{cfg['id']}.keras",
        )
        eval_res = evaluate_saved_model(
            model_path=Path(train_res["model_path"]),
            threshold=train_res["threshold"],
            X_eval=X_eval,
            y_eval=y_eval,
            name=cfg["label"],
        )

        results_map[cfg["id"]] = {
            "label": cfg["label"],
            "partition_type": cfg["partition"],
            "mu": cfg["mu"],
            "model_path": str(Path(train_res["model_path"]).relative_to(PROJECT_ROOT)),
            "threshold": train_res["threshold"],
            "final_val_loss": train_res["final_val_loss"],
            "partition_summary": train_res["partition_summary"],
            "history": train_res["history"],
            "evaluation": eval_res,
        }

        table_rows.append({
            "Experiment": cfg["label"],
            "Partition": cfg["partition"].upper(),
            "Mu": cfg["mu"],
            "Val_Loss": round(train_res["final_val_loss"], 8),
            "Threshold": train_res["threshold"],
            **eval_res,
        })
        print(
            f"  Done | Val Loss: {train_res['final_val_loss']:.6e} | Acc: {eval_res['accuracy']*100:.2f}% | "
            f"F1: {eval_res['f1_score']*100:.2f}% | FPR: {eval_res['fpr']*100:.2f}% | ROC-AUC: {eval_res['roc_auc']:.4f}"
        )

    # Select best Non-IID FedProx mu strictly by lowest benign validation loss
    fedprox_candidates = [v for k, v in results_map.items() if k.startswith("noniid_fedprox_")]
    best_fedprox = min(fedprox_candidates, key=lambda x: x["final_val_loss"])

    payload = {
        "experiment": "FedAvg vs FedProx Non-IID Comparison",
        "timestamp": datetime.now().isoformat(),
        "seed": args.seed,
        "train_samples": n_train,
        "val_samples": int(len(X_val_benign)),
        "eval_samples": int(len(X_eval)),
        "num_clients": 5,
        "rounds": args.rounds,
        "local_epochs": 1,
        "best_fedprox_by_val_loss": {
            "label": best_fedprox["label"],
            "mu": best_fedprox["mu"],
            "model_path": best_fedprox["model_path"],
            "threshold": best_fedprox["threshold"],
            "final_val_loss": best_fedprox["final_val_loss"],
            "evaluation": best_fedprox["evaluation"],
        },
        "experiments": results_map,
    }

    with open(out_root / "fedprox_comparison_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)
    pd.DataFrame(table_rows).to_csv(out_root / "fedprox_comparison_table.csv", index=False)

    print(f"\nBest Non-IID FedProx by Validation Loss: {best_fedprox['label']} (val_loss={best_fedprox['final_val_loss']:.6e})")
    print(f"Saved all artifacts to: {out_root}")


if __name__ == "__main__":
    main()
