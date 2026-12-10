"""
Reproducible Communication & Resource Overhead Benchmark Runner.

Executes IID FedAvg, Non-IID FedAvg, and Non-IID FedProx (mu=0.001) under identical
settings (5 clients, 30 rounds, 1 local epoch, batch_size=1024, seed=42) using
training.communication_profiler and exports actual measured payloads & timings
to results/communication_measurements/.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.config.app_config import BASE_DIR
from training.communication_profiler import run_profiled_federated_training
from training.preprocessing_pipeline import raw_50_to_scaled_44

RAW_NUMERIC_DIR = BASE_DIR / "preprocessing" / "raw_numeric"
OUTPUT_DIR = BASE_DIR / "results" / "communication_measurements"


def main():
    parser = argparse.ArgumentParser(description="Measure actual FL communication & resource overhead")
    parser.add_argument("--train-samples", type=int, default=100000)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw = np.load(RAW_NUMERIC_DIR / "train_raw.npy", mmap_mode="r")
    n_train = min(args.train_samples, len(train_raw))
    X_train_benign = raw_50_to_scaled_44(train_raw[:n_train])

    # Load actual measured evaluation metrics from FedProx/FedAvg runs for Cost-vs-Performance
    perf_map = {}
    fp_json = BASE_DIR / "results" / "fedprox_experiments" / "fedprox_comparison_results.json"
    if fp_json.exists():
        with open(fp_json, "r", encoding="utf-8") as f:
            fp_data = json.load(f)
        for exp_id, exp_v in fp_data.get("experiments", {}).items():
            perf_map[exp_id] = exp_v.get("evaluation", {})

    methods = [
        {"id": "iid_fedavg", "name": "IID FedAvg", "partition": "iid", "mu": 0.0},
        {"id": "noniid_fedavg", "name": "Non-IID FedAvg", "partition": "noniid", "mu": 0.0},
        {"id": "noniid_fedprox_0.001", "name": "Non-IID FedProx (μ=0.001)", "partition": "noniid", "mu": 0.001},
    ]

    summaries = []
    all_rounds = []

    print("=" * 72)
    print("FEDSCADA-ZERO: ACTUAL COMMUNICATION & RESOURCE OVERHEAD BENCHMARK")
    print("=" * 72)

    for m in methods:
        print(f"Profiling {m['name']} ({args.rounds} rounds, 5 clients, {n_train:,} samples)...")
        prof = run_profiled_federated_training(
            algorithm_name=m["name"],
            X_train_benign=X_train_benign,
            partition_type=m["partition"],
            mu=m["mu"],
            num_clients=5,
            rounds=args.rounds,
            local_epochs=1,
            batch_size=1024,
            learning_rate=0.001,
            seed=args.seed,
        )
        s = prof["summary"]
        ev = perf_map.get(m["id"], {})
        s["Eval_ROC_AUC"] = ev.get("roc_auc", None)
        s["Eval_Accuracy"] = ev.get("accuracy", None)
        s["Eval_F1"] = ev.get("f1_score", None)
        summaries.append(s)
        all_rounds.extend(prof["round_logs"])
        print(
            f"  Total={s['Total_Communication_MB']:.4f} MB ({s['Total_Communication_Bytes']:,} B) | "
            f"Time={s['Total_Training_Time_Sec']:.2f}s | Agg={s['Server_Aggregation_Time_Sec']:.4f}s | "
            f"PeakMem={s['Peak_Memory_MB']:.2f} MB"
        )

    summary_df = pd.DataFrame(summaries)
    rounds_df = pd.DataFrame(all_rounds)

    summary_df.to_csv(out_dir / "communication_overhead_summary.csv", index=False)
    rounds_df.to_csv(out_dir / "communication_round_logs.csv", index=False)

    payload = {
        "experiment": "Actual Federated Communication & Resource Overhead Measurement",
        "timestamp": datetime.now().isoformat(),
        "seed": args.seed,
        "train_samples": n_train,
        "serialization_method": "torch.save (PyTorch binary zip archive of state_dict + round/client metadata)",
        "excluded_overhead": (
            "Network transport protocol overhead (TCP/IP headers, TLS 1.3 handshakes, "
            "HTTP/gRPC framing, and wireless retransmissions) is NOT included because "
            "training executes in a simulated local process."
        ),
        "methods": summaries,
        "round_logs": all_rounds,
    }
    with open(out_dir / "communication_overhead_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)

    print(f"\nSaved measured communication artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
