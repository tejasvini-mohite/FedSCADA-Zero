"""
Five-client CPU / RAM / training-time / communication profiling runner.

Writes measured per-client and per-round artifacts to
results/five_client_profiling/ without overwriting prior communication_measurements.
"""
from __future__ import annotations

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
from training.client_resource_profiler import run_five_client_resource_profile
from training.preprocessing_pipeline import raw_50_to_scaled_44

RAW_NUMERIC_DIR = BASE_DIR / "preprocessing" / "raw_numeric"
OUT_DIR = BASE_DIR / "results" / "five_client_profiling"


def main() -> int:
    parser = argparse.ArgumentParser(description="Five-client resource profiling")
    parser.add_argument("--train-samples", type=int, default=10000)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=str(OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw = np.load(RAW_NUMERIC_DIR / "train_raw.npy", mmap_mode="r")
    n_train = min(args.train_samples, len(train_raw))
    X_train = raw_50_to_scaled_44(train_raw[:n_train])

    methods = [
        {"name": "IID FedAvg", "partition": "iid", "mu": 0.0, "scaffold": False},
        {"name": "Non-IID FedAvg", "partition": "noniid", "mu": 0.0, "scaffold": False},
        {"name": "Non-IID FedProx (μ=0.001)", "partition": "noniid", "mu": 0.001, "scaffold": False},
        {"name": "Non-IID SCAFFOLD", "partition": "noniid", "mu": 0.0, "scaffold": True},
    ]

    payload = {
        "timestamp": datetime.now().isoformat(),
        "seed": args.seed,
        "train_samples": n_train,
        "rounds": args.rounds,
        "serialization_method": "torch.save BytesIO state_dict (+ metadata)",
        "excluded_overhead": "TCP/IP, TLS, gRPC framing, retransmissions",
        "methods": [],
        "client_summaries": [],
        "per_client_round_logs": [],
        "round_logs": [],
    }

    print("=" * 72)
    print("FEDSCADA-ZERO: FIVE-CLIENT RESOURCE PROFILING")
    print("=" * 72)

    for m in methods:
        print(f"Profiling {m['name']} ...")
        res = run_five_client_resource_profile(
            algorithm_name=m["name"],
            X_train_benign=X_train,
            partition_type=m["partition"],
            mu=m["mu"],
            use_scaffold=m["scaffold"],
            num_clients=5,
            rounds=args.rounds,
            seed=args.seed,
        )
        payload["methods"].append(res["summary"])
        for cs in res["client_summary"]:
            row = {"Algorithm": m["name"], **cs}
            payload["client_summaries"].append(row)
        payload["per_client_round_logs"].extend(res["per_client_round_logs"])
        payload["round_logs"].extend(res["round_logs"])

    with open(out_dir / "five_client_profiling_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    pd.DataFrame(payload["methods"]).to_csv(out_dir / "method_summary.csv", index=False)
    pd.DataFrame(payload["client_summaries"]).to_csv(out_dir / "per_client_summary.csv", index=False)
    pd.DataFrame(payload["per_client_round_logs"]).to_csv(out_dir / "per_client_round_logs.csv", index=False)
    pd.DataFrame(payload["round_logs"]).to_csv(out_dir / "round_logs.csv", index=False)

    print("Saved:", out_dir / "five_client_profiling_results.json")
    print("Saved:", out_dir / "per_client_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
