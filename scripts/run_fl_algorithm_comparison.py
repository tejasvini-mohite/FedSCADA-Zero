"""
Unified IID/Non-IID comparison: FedAvg, FedProx, SCAFFOLD.

Identical conditions across algorithms:
- Same train subset (seeded), same val set, same eval set
- Same architecture (44->32->16->32->44), rounds, local epochs, batch size, LR, seed
- Thresholds calibrated on benign validation only
- Metrics: accuracy, precision, recall, F1, FPR, AUROC, AUPRC + communication-ish update size

Does not overwrite production models/ checkpoints. Writes to results/fl_algorithm_comparison/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.config.app_config import FEATURE_COLUMNS_44, BASE_DIR
from dashboard.data.model_loader import AutoencoderModel
from training.config import RANDOM_SEED
from training.eval_metrics import binary_detection_metrics
from training.fedprox_training import train_federated_fedprox
from training.scaffold_training import train_federated_scaffold
from training.preprocessing_pipeline import raw_50_to_scaled_44

RAW_NUMERIC_DIR = BASE_DIR / "preprocessing" / "raw_numeric"
SCALED_V2 = BASE_DIR / "preprocessing" / "scaled_numeric_v2"
OUT_ROOT = BASE_DIR / "results" / "fl_algorithm_comparison"


def _load_eval_set(max_eval: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Load identical evaluation set for all algorithms (demo or scaled subset)."""
    demo_b = BASE_DIR / "dashboard" / "demo_data" / "benign_validation_demo.csv"
    demo_a = BASE_DIR / "dashboard" / "demo_data" / "heldout_attack_demo.csv"
    if demo_b.exists() and demo_a.exists():
        b = pd.read_csv(demo_b)[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32)
        a = pd.read_csv(demo_a)[FEATURE_COLUMNS_44].to_numpy(dtype=np.float32)
        X = np.concatenate([b, a], axis=0)
        y = np.concatenate([np.zeros(len(b)), np.ones(len(a))]).astype(int)
        return X, y

    X_test = np.load(SCALED_V2 / "test_44.npy", mmap_mode="r")
    y_test = np.load(SCALED_V2 / "test_labels_corrected.npy")
    rng = np.random.default_rng(seed)
    n = min(max_eval, len(X_test))
    idx = rng.choice(len(X_test), size=n, replace=False)
    return np.asarray(X_test[idx], dtype=np.float32), np.asarray(y_test[idx], dtype=int)


def _evaluate_keras(model_path: Path, threshold: float, X: np.ndarray, y: np.ndarray, name: str) -> Dict[str, Any]:
    ae = AutoencoderModel(name=name, model_path=model_path, threshold=threshold, description=name)
    out = ae.predict(X)
    return binary_detection_metrics(y, out["reconstruction_errors"], threshold)


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified FedAvg / FedProx / SCAFFOLD comparison")
    parser.add_argument("--train-samples", type=int, default=20000)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--max-eval", type=int, default=1000)
    parser.add_argument("--output", type=str, default=str(OUT_ROOT))
    args = parser.parse_args()

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 72)
    print("FEDSCADA-ZERO: UNIFIED FL ALGORITHM COMPARISON")
    print("=" * 72)

    train_raw = np.load(RAW_NUMERIC_DIR / "train_raw.npy", mmap_mode="r")
    n_train = min(args.train_samples, len(train_raw))
    X_train = raw_50_to_scaled_44(train_raw[:n_train])

    val_path = SCALED_V2 / "val_44.npy"
    X_val_full = np.load(val_path, mmap_mode="r")
    # Use a fixed benign val subset for speed while keeping calibration honest
    n_val = min(10000, len(X_val_full))
    X_val = np.asarray(X_val_full[:n_val], dtype=np.float32)

    X_eval, y_eval = _load_eval_set(args.max_eval, args.seed)
    print(f"Train samples: {len(X_train):,} | Val (benign): {len(X_val):,} | Eval: {len(X_eval):,}")
    print(f"Rounds: {args.rounds} | Seed: {args.seed}")

    experiments = [
        {"id": "iid_fedavg", "label": "IID FedAvg", "algo": "fedprox", "partition": "iid", "mu": 0.0},
        {"id": "noniid_fedavg", "label": "Non-IID FedAvg", "algo": "fedprox", "partition": "noniid", "mu": 0.0},
        {"id": "noniid_fedprox_0.001", "label": "Non-IID FedProx (μ=0.001)", "algo": "fedprox", "partition": "noniid", "mu": 0.001},
        {"id": "noniid_scaffold", "label": "Non-IID SCAFFOLD", "algo": "scaffold", "partition": "noniid", "mu": None},
    ]

    results: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "train_samples": int(n_train),
            "val_samples": int(n_val),
            "eval_samples": int(len(X_eval)),
            "eval_benign": int(np.sum(y_eval == 0)),
            "eval_attack": int(np.sum(y_eval == 1)),
            "rounds": int(args.rounds),
            "local_epochs": 1,
            "batch_size": 1024,
            "learning_rate": 0.001,
            "num_clients": 5,
            "seed": int(args.seed),
            "architecture": "44->32->16->32->44",
            "threshold_policy": "99th percentile on benign validation only",
            "identical_eval_set": True,
        },
        "experiments": {},
    }

    rows = []
    for exp in experiments:
        exp_dir = out_root / exp["id"]
        exp_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n>>> Training {exp['label']} ...")
        t0 = time.perf_counter()

        if exp["algo"] == "fedprox":
            train_out = train_federated_fedprox(
                X_train_benign=X_train,
                X_val_benign=X_val,
                partition_type=exp["partition"],
                mu=float(exp["mu"]),
                num_clients=5,
                rounds=args.rounds,
                local_epochs=1,
                batch_size=1024,
                learning_rate=0.001,
                seed=args.seed,
                output_dir=exp_dir,
                model_filename=f"{exp['id']}.keras",
            )
            history = train_out["history"]
            # Normalize history keys for SCAFFOLD-compatible plotting
            if "mean_recon_loss" not in history:
                history["mean_recon_loss"] = history.get("mean_client_loss", [])
        else:
            train_out = train_federated_scaffold(
                X_train_benign=X_train,
                X_val_benign=X_val,
                partition_type=exp["partition"],
                num_clients=5,
                rounds=args.rounds,
                local_epochs=1,
                batch_size=1024,
                learning_rate=0.001,
                seed=args.seed,
                output_dir=exp_dir,
                model_filename=f"{exp['id']}.keras",
            )
            history = train_out["history"]
            history["mean_recon_loss"] = history.get("mean_client_loss", [])

        wall = time.perf_counter() - t0
        evaluation = _evaluate_keras(
            Path(train_out["model_path"]),
            train_out["threshold"],
            X_eval,
            y_eval,
            exp["label"],
        )

        # Communication overhead proxy: serialized state_dict bytes * clients * rounds * 2 (up+down)
        from training.communication_profiler import serialize_payload_bytes
        from training.model_architecture import Autoencoder44
        tmp = Autoencoder44()
        model_bytes = serialize_payload_bytes(tmp.state_dict())
        # Approx: each round each client downloads global + uploads local
        total_comm = model_bytes * 5 * args.rounds * 2

        payload = {
            "label": exp["label"],
            "partition_type": exp["partition"],
            "mu": exp["mu"],
            "algorithm": "SCAFFOLD" if exp["algo"] == "scaffold" else ("FedProx" if exp["mu"] else "FedAvg"),
            "threshold": train_out["threshold"],
            "final_val_loss": train_out["final_val_loss"],
            "wall_clock_sec": round(wall, 4),
            "serialized_model_bytes": int(model_bytes),
            "approx_total_comm_bytes": int(total_comm),
            "history": {
                "rounds": history["rounds"],
                "val_loss": history["val_loss"],
                "mean_recon_loss": history.get("mean_recon_loss", history.get("mean_client_loss")),
                "client_losses_per_round": history.get("client_losses_per_round", []),
            },
            "evaluation": evaluation,
            "model_path": train_out["model_path"],
        }
        results["experiments"][exp["id"]] = payload

        rows.append({
            "Experiment": exp["label"],
            "Partition": exp["partition"].upper(),
            "Mu": exp["mu"] if exp["mu"] is not None else "",
            "Algorithm": payload["algorithm"],
            "Val_Loss": payload["final_val_loss"],
            "Wall_Clock_Sec": payload["wall_clock_sec"],
            "Model_Bytes": payload["serialized_model_bytes"],
            "Approx_Comm_Bytes": payload["approx_total_comm_bytes"],
            **{k: evaluation[k] for k in [
                "accuracy", "precision", "recall", "f1_score", "fpr", "roc_auc", "pr_auc"
            ]},
        })
        print(
            f"    val_loss={payload['final_val_loss']:.6f} | "
            f"F1={evaluation['f1_score']:.4f} | ROC-AUC={evaluation['roc_auc']:.4f} | "
            f"wall={wall:.1f}s"
        )

    with open(out_root / "fl_comparison_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame(rows).to_csv(out_root / "fl_comparison_table.csv", index=False)

    # Environment fingerprint for reproducibility
    import platform
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "seed": args.seed,
        "timestamp": datetime.now().isoformat(),
    }
    with open(out_root / "environment.json", "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2)

    print("\nSaved:", out_root / "fl_comparison_results.json")
    print("Saved:", out_root / "fl_comparison_table.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
