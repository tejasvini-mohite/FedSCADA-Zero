"""
SCAFFOLD Federated Learning for FedSCADA-Zero.

Implements Karimireddy et al. (2020) SCAFFOLD control-variate correction for
reducing client drift under Non-IID partitions.

Local step (gradient correction):
    g_corrected = ∇F_k(θ) - c_k + c
where c_k is the client control variate and c is the server control variate.

Client control update (Option II approximation via parameter displacement):
    c_k_new = c_k - c + (x - y_k) / (η * τ)
where τ = local_epochs * num_batches, η is the learning rate, x is the round-start
global model, and y_k is the locally updated model.

Server:
    x ← sample-count-weighted average of y_k
    c ← c + (1/N) * Σ (c_k_new - c_k)

Notes:
- Optimizer: Adam with SCAFFOLD gradient correction (same LR/batch settings as FedAvg/FedProx).
- Aggregation of model weights remains sample-count-weighted FedAvg.
- Does not overwrite production checkpoints under models/.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, OrderedDict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from training.client_partitioning import (
    partition_iid,
    partition_noniid_kmeans,
    summarize_partitions,
)
from training.config import FEDERATED_SETTINGS, RANDOM_SEED, TRAINING_SETTINGS
from training.fedavg_aggregation import fedavg_aggregate
from training.model_architecture import Autoencoder44, export_to_keras_archive
from training.threshold_calibration import calibrate_threshold_percentile, compute_reconstruction_mse


def _zero_control_variate(state: Dict[str, torch.Tensor]) -> OrderedDict:
    return OrderedDict((k, torch.zeros_like(v, dtype=torch.float32)) for k, v in state.items())


def _state_sub(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> OrderedDict:
    return OrderedDict((k, a[k].detach().float() - b[k].detach().float()) for k in a.keys())


def _state_add(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], scale: float = 1.0) -> OrderedDict:
    return OrderedDict((k, a[k].detach().float() + scale * b[k].detach().float()) for k in a.keys())


def _state_scale(a: Dict[str, torch.Tensor], scale: float) -> OrderedDict:
    return OrderedDict((k, a[k].detach().float() * scale) for k in a.keys())


def train_local_client_scaffold(
    global_state: Dict[str, torch.Tensor],
    server_c: Dict[str, torch.Tensor],
    client_c: Dict[str, torch.Tensor],
    X_client: np.ndarray,
    local_epochs: int = FEDERATED_SETTINGS["local_epochs"],
    batch_size: int = TRAINING_SETTINGS["batch_size"],
    learning_rate: float = TRAINING_SETTINGS["learning_rate"],
    seed: int = RANDOM_SEED,
) -> Tuple[Dict[str, torch.Tensor], OrderedDict, int, float, int]:
    """
    SCAFFOLD local training with control-variate corrected gradients.

    Returns:
        local_state, delta_c (c_k_new - c_k), n_samples, avg_recon_loss, local_steps
    """
    local_model = Autoencoder44(input_dim=X_client.shape[1])
    local_model.load_state_dict(copy.deepcopy(global_state))
    local_model.train()

    # Align control variates to current parameter keys/devices
    c_server = OrderedDict((k, server_c[k].detach().clone().float()) for k in global_state.keys())
    c_local = OrderedDict((k, client_c[k].detach().clone().float()) for k in global_state.keys())

    optimizer = torch.optim.Adam(local_model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    dataset = TensorDataset(torch.from_numpy(X_client.astype(np.float32)))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)

    total_loss = 0.0
    total_samples = 0
    local_steps = 0

    # Accumulate exact local gradients for Option-I control variate update:
    # c_k_new = (1 / τ) * Σ ∇F_k(θ)
    grad_sum = _zero_control_variate(global_state)

    for _ in range(local_epochs):
        for (batch_x,) in loader:
            optimizer.zero_grad()
            recon = local_model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()

            with torch.no_grad():
                for (name, param) in local_model.named_parameters():
                    if param.grad is None:
                        continue
                    # Record unperturbed local gradient ∇F_k(θ) before SCAFFOLD correction
                    grad_sum[name].add_(param.grad.detach())
                    # SCAFFOLD correction: g <- g - c_k + c
                    param.grad.data.add_(c_server[name] - c_local[name])

            optimizer.step()
            bs = len(batch_x)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            local_steps += 1

    local_state = local_model.state_dict()
    tau = max(1, local_steps)
    c_new = OrderedDict()
    delta_c = OrderedDict()
    for k in global_state.keys():
        c_new[k] = grad_sum[k] / float(tau)
        delta_c[k] = c_new[k] - c_local[k]

    avg_loss = total_loss / max(1, total_samples)
    return local_state, delta_c, len(X_client), avg_loss, local_steps


def train_federated_scaffold(
    X_train_benign: np.ndarray,
    X_val_benign: np.ndarray,
    partition_type: str = "noniid",
    num_clients: int = FEDERATED_SETTINGS["num_clients"],
    rounds: int = FEDERATED_SETTINGS["communication_rounds"],
    local_epochs: int = FEDERATED_SETTINGS["local_epochs"],
    batch_size: int = TRAINING_SETTINGS["batch_size"],
    learning_rate: float = TRAINING_SETTINGS["learning_rate"],
    seed: int = RANDOM_SEED,
    output_dir: Optional[Path] = None,
    model_filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Sequential simulated SCAFFOLD training with benign-val threshold calibration."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    if output_dir is None:
        output_dir = Path("results/scaffold_experiments") / f"{partition_type}_scaffold"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if model_filename is None:
        model_filename = f"{partition_type}_scaffold.keras"

    if partition_type == "iid":
        client_datasets = partition_iid(X_train_benign, num_clients=num_clients, seed=seed)
    elif partition_type == "noniid":
        client_datasets = partition_noniid_kmeans(X_train_benign, num_clients=num_clients, seed=seed)
    else:
        raise ValueError(f"Unsupported partition_type: {partition_type}")

    part_summary = summarize_partitions(client_datasets)
    global_model = Autoencoder44(input_dim=X_train_benign.shape[1])
    server_c = _zero_control_variate(global_model.state_dict())
    client_controls = [_zero_control_variate(global_model.state_dict()) for _ in range(num_clients)]

    history: Dict[str, Any] = {
        "rounds": [],
        "mean_client_loss": [],
        "val_loss": [],
        "client_losses_per_round": [],
        "mean_local_steps": [],
    }

    for r in range(1, rounds + 1):
        global_state = copy.deepcopy(global_model.state_dict())
        client_states: List[Dict[str, torch.Tensor]] = []
        client_counts: List[int] = []
        client_losses: List[float] = []
        delta_cs: List[OrderedDict] = []
        local_steps_list: List[int] = []
        round_client_map: Dict[str, float] = {}

        for c_idx, X_client in enumerate(client_datasets):
            if len(X_client) == 0:
                continue
            c_state, delta_c, n_k, loss_k, steps_k = train_local_client_scaffold(
                global_state=global_state,
                server_c=server_c,
                client_c=client_controls[c_idx],
                X_client=X_client,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                seed=seed + r * 100 + c_idx,
            )
            # Apply client control update
            client_controls[c_idx] = _state_add(client_controls[c_idx], delta_c, scale=1.0)
            client_states.append(c_state)
            client_counts.append(n_k)
            client_losses.append(loss_k)
            delta_cs.append(delta_c)
            local_steps_list.append(steps_k)
            round_client_map[f"client_{c_idx + 1}"] = round(loss_k, 8)

        new_global_state = fedavg_aggregate(client_states, client_counts)
        global_model.load_state_dict(new_global_state)

        # Server control update: c <- c + (1/N) Σ Δc_k
        n_part = max(1, len(delta_cs))
        for k in server_c.keys():
            acc = torch.zeros_like(server_c[k])
            for dc in delta_cs:
                acc += dc[k]
            server_c[k] = server_c[k] + acc / float(n_part)

        val_errors = compute_reconstruction_mse(global_model, X_val_benign)
        val_mse = float(np.mean(val_errors))

        history["rounds"].append(r)
        history["mean_client_loss"].append(float(np.mean(client_losses)))
        history["val_loss"].append(val_mse)
        history["client_losses_per_round"].append(round_client_map)
        history["mean_local_steps"].append(float(np.mean(local_steps_list)))

    calib = calibrate_threshold_percentile(global_model, X_val_benign)
    model_path = export_to_keras_archive(global_model, output_dir / model_filename)

    config_payload = {
        "algorithm": "SCAFFOLD",
        "partition_type": partition_type,
        "num_clients": num_clients,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "random_seed": seed,
        "train_samples": int(len(X_train_benign)),
        "val_samples": int(len(X_val_benign)),
        "architecture": "44 -> 32 -> 16 -> 32 -> 44 (3,964 parameters)",
        "control_variate_update": "Option-I exact accumulated local gradient mean",
        "optimizer": "Adam + SCAFFOLD gradient correction",
    }

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=4)
    with open(output_dir / "scaffold_history.json", "w", encoding="utf-8") as f:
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
