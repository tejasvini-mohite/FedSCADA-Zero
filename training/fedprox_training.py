"""
FedProx Federated Learning Training Module for FedSCADA-Zero.

Implements the FedProx local objective:
    L_k(w) = F_k(w) + (mu / 2) * ||w - w_global||^2
where w_global is a frozen snapshot of global model parameters at the start of
the communication round, F_k(w) is local MSE reconstruction loss, and mu >= 0 is
the proximal regularization coefficient.
"""
import copy
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from training.config import (
    RANDOM_SEED,
    TRAINING_SETTINGS,
    FEDERATED_SETTINGS,
)
from training.client_partitioning import partition_iid, partition_noniid_kmeans, summarize_partitions
from training.fedavg_aggregation import fedavg_aggregate
from training.model_architecture import Autoencoder44, export_to_keras_archive
from training.threshold_calibration import calibrate_threshold_percentile, compute_reconstruction_mse


def compute_proximal_term(
    local_model: nn.Module,
    global_params_snapshot: List[torch.Tensor],
) -> torch.Tensor:
    """
    Computes sum(||w - w_global||^2) across all trainable parameters relative to
    the frozen round-start global parameter snapshot.
    """
    prox = torch.tensor(0.0, dtype=torch.float32)
    for p_local, p_global in zip(local_model.parameters(), global_params_snapshot):
        prox = prox + torch.sum((p_local - p_global) ** 2)
    return prox


def train_local_client_fedprox(
    global_state: dict,
    X_client: np.ndarray,
    mu: float = 0.01,
    local_epochs: int = FEDERATED_SETTINGS["local_epochs"],
    batch_size: int = TRAINING_SETTINGS["batch_size"],
    learning_rate: float = TRAINING_SETTINGS["learning_rate"],
    seed: int = RANDOM_SEED,
):
    """
    Trains a local client Autoencoder using the FedProx objective:
        L_k(w) = MSE(x, recon) + (mu / 2) * ||w - w_global||^2
    When mu == 0.0, the local objective is identical to FedAvg.
    """
    if mu < 0.0:
        raise ValueError(f"FedProx proximal coefficient mu must be >= 0.0, got {mu}")

    local_model = Autoencoder44(input_dim=X_client.shape[1])
    local_model.load_state_dict(copy.deepcopy(global_state))
    local_model.train()

    # Frozen snapshot of global parameters at the beginning of the round
    global_params_snapshot = [p.detach().clone() for p in local_model.parameters()]

    optimizer = torch.optim.Adam(local_model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    dataset = TensorDataset(torch.from_numpy(np.array(X_client, dtype=np.float32, copy=True)))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)

    total_obj_loss = 0.0
    total_recon_loss = 0.0
    total_prox_loss = 0.0
    total_samples = 0

    for _ in range(local_epochs):
        for (batch_x,) in loader:
            optimizer.zero_grad()
            recon = local_model(batch_x)
            recon_loss = criterion(recon, batch_x)
            prox_term = compute_proximal_term(local_model, global_params_snapshot)
            prox_penalty = 0.5 * float(mu) * prox_term
            total_loss = recon_loss + prox_penalty
            total_loss.backward()
            optimizer.step()

            bs = len(batch_x)
            total_obj_loss += float(total_loss.item()) * bs
            total_recon_loss += float(recon_loss.item()) * bs
            total_prox_loss += float(prox_penalty.item()) * bs
            total_samples += bs

    denom = max(1, total_samples)
    return (
        local_model.state_dict(),
        len(X_client),
        total_obj_loss / denom,
        total_recon_loss / denom,
        total_prox_loss / denom,
    )


def train_federated_fedprox(
    X_train_benign: np.ndarray,
    X_val_benign: np.ndarray,
    partition_type: str = "noniid",
    mu: float = 0.01,
    num_clients: int = FEDERATED_SETTINGS["num_clients"],
    rounds: int = FEDERATED_SETTINGS["communication_rounds"],
    local_epochs: int = FEDERATED_SETTINGS["local_epochs"],
    batch_size: int = TRAINING_SETTINGS["batch_size"],
    learning_rate: float = TRAINING_SETTINGS["learning_rate"],
    seed: int = RANDOM_SEED,
    output_dir: Optional[Path] = None,
    model_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes sequential simulated FedProx training across simulated clients,
    aggregates updates via sample-count-weighted FedAvg, calibrates threshold on
    benign validation data, and saves model + full round/client history.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    if output_dir is None:
        output_dir = Path("results/fedprox_experiments") / f"{partition_type}_mu_{mu}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if model_filename is None:
        model_filename = f"{partition_type}_fedprox_mu_{mu}.keras"

    if partition_type == "iid":
        client_datasets = partition_iid(X_train_benign, num_clients=num_clients, seed=seed)
    elif partition_type == "noniid":
        client_datasets = partition_noniid_kmeans(X_train_benign, num_clients=num_clients, seed=seed)
    else:
        raise ValueError(f"Unsupported partition_type: {partition_type}")

    part_summary = summarize_partitions(client_datasets)
    global_model = Autoencoder44(input_dim=X_train_benign.shape[1])

    history = {
        "rounds": [],
        "mean_client_loss": [],
        "mean_recon_loss": [],
        "mean_prox_loss": [],
        "val_loss": [],
        "client_losses_per_round": [],
    }

    for r in range(1, rounds + 1):
        global_state = global_model.state_dict()
        client_states = []
        client_counts = []
        c_obj_losses = []
        c_recon_losses = []
        c_prox_losses = []
        round_client_map = {}

        for c_idx, X_client in enumerate(client_datasets):
            if len(X_client) == 0:
                continue
            c_state, n_k, obj_l, rec_l, prox_l = train_local_client_fedprox(
                global_state=global_state,
                X_client=X_client,
                mu=mu,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                seed=seed + r * 100 + c_idx,
            )
            client_states.append(c_state)
            client_counts.append(n_k)
            c_obj_losses.append(obj_l)
            c_recon_losses.append(rec_l)
            c_prox_losses.append(prox_l)
            round_client_map[f"client_{c_idx + 1}"] = round(rec_l, 8)

        new_global_state = fedavg_aggregate(client_states, client_counts)
        global_model.load_state_dict(new_global_state)

        val_errors = compute_reconstruction_mse(global_model, X_val_benign)
        val_mse = float(np.mean(val_errors))

        history["rounds"].append(r)
        history["mean_client_loss"].append(float(np.mean(c_obj_losses)))
        history["mean_recon_loss"].append(float(np.mean(c_recon_losses)))
        history["mean_prox_loss"].append(float(np.mean(c_prox_losses)))
        history["val_loss"].append(val_mse)
        history["client_losses_per_round"].append(round_client_map)

    calib = calibrate_threshold_percentile(global_model, X_val_benign)

    model_path = export_to_keras_archive(global_model, output_dir / model_filename)
    config_payload = {
        "algorithm": "FedProx" if mu > 0 else "FedAvg (FedProx mu=0)",
        "partition_type": partition_type,
        "mu": float(mu),
        "num_clients": num_clients,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "random_seed": seed,
        "train_samples": int(len(X_train_benign)),
        "val_samples": int(len(X_val_benign)),
        "architecture": "44 -> 32 -> 16 -> 32 -> 44 (3,964 parameters)",
    }

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=4)
    with open(output_dir / "fedprox_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)
    with open(output_dir / "partition_metadata.json", "w", encoding="utf-8") as f:
        json.dump(part_summary, f, indent=4)

    thresh_meta = {k: v for k, v in calib.items() if k != "validation_errors"}
    with open(output_dir / "threshold_metadata.json", "w", encoding="utf-8") as f:
        json.dump(thresh_meta, f, indent=4)
    np.save(output_dir / "threshold.npy", np.array(calib["threshold"], dtype=np.float64))

    return {
        "model_path": str(model_path),
        "config": config_payload,
        "partition_summary": part_summary,
        "history": history,
        "threshold": float(calib["threshold"]),
        "final_val_loss": float(history["val_loss"][-1]),
    }
