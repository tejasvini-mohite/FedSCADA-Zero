"""
Federated Learning (FedAvg) Training Script.

Reproduces sequential simulated Federated Learning across 5 edge clients:
- Fresh random initialization (centralized weights NOT used)
- 30 communication rounds, 1 local epoch per round, 100% client participation
- Sample-count-weighted FedAvg aggregation (training/fedavg_aggregation.py)
- Supports both IID and Non-IID (MiniBatchKMeans) client partitioning
- Validates strictly on benign validation data and calibrates 99th-percentile threshold

By default, writes artifacts to results/reproduced_training/federated_<partition>/
so existing trained models in models/ are never overwritten.
"""
import argparse
import copy
import json
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from training.config import (
    RANDOM_SEED,
    TRAINING_SETTINGS,
    FEDERATED_SETTINGS,
    DEMO_BENIGN_PATH,
    VAL_44_PATH,
    DEFAULT_OUTPUT_DIR,
)
from training.client_partitioning import partition_iid, partition_noniid_kmeans, summarize_partitions
from training.fedavg_aggregation import fedavg_aggregate
from training.model_architecture import Autoencoder44, export_to_keras_archive
from training.threshold_calibration import calibrate_threshold_percentile, compute_reconstruction_mse


def train_local_client(
    global_state: dict,
    X_client: np.ndarray,
    local_epochs: int = FEDERATED_SETTINGS["local_epochs"],
    batch_size: int = TRAINING_SETTINGS["batch_size"],
    learning_rate: float = TRAINING_SETTINGS["learning_rate"],
    seed: int = RANDOM_SEED,
):
    """Performs local SGD/Adam updates on a single client partition without sharing raw data."""
    local_model = Autoencoder44(input_dim=X_client.shape[1])
    local_model.load_state_dict(copy.deepcopy(global_state))
    local_model.train()

    optimizer = torch.optim.Adam(local_model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    dataset = TensorDataset(torch.from_numpy(X_client.astype(np.float32)))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)

    total_loss = 0.0
    total_samples = 0
    for _ in range(local_epochs):
        for (batch_x,) in loader:
            optimizer.zero_grad()
            recon = local_model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_x)
            total_samples += len(batch_x)

    avg_loss = total_loss / max(1, total_samples)
    return local_model.state_dict(), len(X_client), avg_loss


def train_federated_fedavg(
    X_train_benign: np.ndarray,
    X_val_benign: np.ndarray,
    partition_type: str = "iid",
    num_clients: int = FEDERATED_SETTINGS["num_clients"],
    rounds: int = FEDERATED_SETTINGS["communication_rounds"],
    local_epochs: int = FEDERATED_SETTINGS["local_epochs"],
    batch_size: int = TRAINING_SETTINGS["batch_size"],
    learning_rate: float = TRAINING_SETTINGS["learning_rate"],
    seed: int = RANDOM_SEED,
    output_dir: Path = None,
):
    """Executes sequential simulated FedAvg training and exports global model & metrics."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR / f"federated_{partition_type}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Partition benign training data across simulated clients
    if partition_type == "iid":
        client_datasets = partition_iid(X_train_benign, num_clients=num_clients, seed=seed)
    elif partition_type == "noniid":
        client_datasets = partition_noniid_kmeans(X_train_benign, num_clients=num_clients, seed=seed)
    else:
        raise ValueError(f"Unsupported partition_type: {partition_type}")

    part_summary = summarize_partitions(client_datasets)
    print(f"[FedAvg-{partition_type.upper()}] Client partition sizes: {part_summary['client_sizes']}")

    # 2. Initialize fresh global model
    global_model = Autoencoder44(input_dim=X_train_benign.shape[1])
    history = {"rounds": [], "mean_client_loss": [], "val_loss": []}

    # 3. Communication rounds
    for r in range(1, rounds + 1):
        global_state = global_model.state_dict()
        client_states = []
        client_counts = []
        client_losses = []

        for c_idx, X_client in enumerate(client_datasets):
            if len(X_client) == 0:
                continue
            c_state, n_k, c_loss = train_local_client(
                global_state=global_state,
                X_client=X_client,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                seed=seed + r * 100 + c_idx,
            )
            client_states.append(c_state)
            client_counts.append(n_k)
            client_losses.append(c_loss)

        # Sample-count-weighted FedAvg aggregation
        new_global_state = fedavg_aggregate(client_states, client_counts)
        global_model.load_state_dict(new_global_state)

        val_errors = compute_reconstruction_mse(global_model, X_val_benign)
        val_mse = float(np.mean(val_errors))
        mean_c_loss = float(np.mean(client_losses))

        history["rounds"].append(r)
        history["mean_client_loss"].append(mean_c_loss)
        history["val_loss"].append(val_mse)

        if r == 1 or r % 5 == 0 or r == rounds:
            print(f"[FedAvg-{partition_type.upper()}] Round {r:02d}/{rounds:02d} | Client Loss: {mean_c_loss:.6f} | Val Loss: {val_mse:.6f}")

    # 4. Calibrate threshold strictly on benign validation split
    calib = calibrate_threshold_percentile(global_model, X_val_benign)
    print(f"[FedAvg-{partition_type.upper()}] Calibrated 99th-percentile threshold: {calib['threshold']:.6e}")

    # 5. Export Keras-compatible archive & metadata
    export_to_keras_archive(global_model, output_dir / f"global_model_round_{rounds}.keras")
    with open(output_dir / "fedavg_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)
    with open(output_dir / "partition_metadata.json", "w", encoding="utf-8") as f:
        json.dump(part_summary, f, indent=4)

    thresh_meta = {k: v for k, v in calib.items() if k != "validation_errors"}
    with open(output_dir / "threshold_metadata.json", "w", encoding="utf-8") as f:
        json.dump(thresh_meta, f, indent=4)
    np.save(output_dir / "threshold.npy", np.array(calib["threshold"], dtype=np.float64))

    print(f"[FedAvg-{partition_type.upper()}] Saved artifacts to {output_dir}")
    return global_model, history, calib


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Federated Autoencoder via FedAvg")
    parser.add_argument("--partition", choices=["iid", "noniid"], default="iid")
    parser.add_argument("--mode", choices=["demo", "val_split"], default="demo")
    parser.add_argument("--rounds", type=int, default=FEDERATED_SETTINGS["communication_rounds"])
    parser.add_argument("--local-epochs", type=int, default=FEDERATED_SETTINGS["local_epochs"])
    parser.add_argument("--batch-size", type=int, default=TRAINING_SETTINGS["batch_size"])
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.mode == "demo":
        df = pd.read_csv(DEMO_BENIGN_PATH)
        X = df.to_numpy(dtype=np.float32)
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
    else:
        X = np.load(VAL_44_PATH).astype(np.float32)
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]

    train_federated_fedavg(
        X_train_benign=X_train,
        X_val_benign=X_val,
        partition_type=args.partition,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=Path(args.output) if args.output else None,
    )
