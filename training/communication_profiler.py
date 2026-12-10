"""
Actual Communication & Resource Overhead Profiler for FedSCADA-Zero.

Instruments simulated Federated Learning (IID FedAvg, Non-IID FedAvg, Non-IID FedProx)
to measure actual serialized payload bytes exchanged between clients and the coordinator,
along with wall-clock training time, server aggregation time, CPU time, and peak memory.
"""
import io
import time
import tracemalloc
from datetime import datetime
from typing import Dict, Any, List
import numpy as np
import torch

from training.client_partitioning import partition_iid, partition_noniid_kmeans
from training.fedavg_aggregation import fedavg_aggregate
from training.fedprox_training import train_local_client_fedprox
from training.model_architecture import Autoencoder44
from training.config import RANDOM_SEED, TRAINING_SETTINGS, FEDERATED_SETTINGS


def serialize_payload_bytes(payload: Any) -> int:
    """Serializes an actual transmitted payload via torch.save into an in-memory buffer and returns exact byte length."""
    buf = io.BytesIO()
    torch.save(payload, buf)
    return int(buf.getbuffer().nbytes)


def run_profiled_federated_training(
    algorithm_name: str,
    X_train_benign: np.ndarray,
    partition_type: str = "iid",
    mu: float = 0.0,
    num_clients: int = FEDERATED_SETTINGS["num_clients"],
    rounds: int = FEDERATED_SETTINGS["communication_rounds"],
    local_epochs: int = FEDERATED_SETTINGS["local_epochs"],
    batch_size: int = TRAINING_SETTINGS["batch_size"],
    learning_rate: float = TRAINING_SETTINGS["learning_rate"],
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Executes federated training with fresh per-run instrumentation to measure
    actual serialized upload/download bytes, training time, aggregation time,
    CPU time, and peak Python memory usage.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    if partition_type == "iid":
        client_datasets = partition_iid(X_train_benign, num_clients=num_clients, seed=seed)
    elif partition_type == "noniid":
        client_datasets = partition_noniid_kmeans(X_train_benign, num_clients=num_clients, seed=seed)
    else:
        raise ValueError(f"Unsupported partition_type: {partition_type}")

    global_model = Autoencoder44(input_dim=X_train_benign.shape[1])
    param_count = global_model.count_parameters()
    single_model_bytes = serialize_payload_bytes(global_model.state_dict())

    round_logs: List[Dict[str, Any]] = []
    total_upload_bytes = 0
    total_download_bytes = 0
    total_client_train_sec = 0.0
    total_agg_sec = 0.0

    tracemalloc.start()
    cpu_start = time.process_time()
    wall_start = time.perf_counter()

    try:
        for r in range(1, rounds + 1):
            r_wall_start = time.perf_counter()
            global_state = global_model.state_dict()

            round_down_bytes = 0
            round_up_bytes = 0
            round_client_train_sec = 0.0

            client_states = []
            client_counts = []

            for c_idx, X_client in enumerate(client_datasets):
                if len(X_client) == 0:
                    continue

                # Measure server-to-client distribution payload
                down_payload = {"round": r, "state_dict": global_state}
                round_down_bytes += serialize_payload_bytes(down_payload)

                # Local client training
                c_t0 = time.perf_counter()
                c_state, n_k, obj_l, rec_l, _ = train_local_client_fedprox(
                    global_state=global_state,
                    X_client=X_client,
                    mu=mu,
                    local_epochs=local_epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    seed=seed + r * 100 + c_idx,
                )
                round_client_train_sec += time.perf_counter() - c_t0

                # Measure client-to-server update payload
                up_payload = {
                    "round": r,
                    "client_id": c_idx + 1,
                    "num_samples": n_k,
                    "local_loss": rec_l,
                    "state_dict": c_state,
                }
                round_up_bytes += serialize_payload_bytes(up_payload)

                client_states.append(c_state)
                client_counts.append(n_k)

            # Server aggregation timing
            agg_t0 = time.perf_counter()
            new_global_state = fedavg_aggregate(client_states, client_counts)
            global_model.load_state_dict(new_global_state)
            r_agg_sec = time.perf_counter() - agg_t0

            r_wall_sec = time.perf_counter() - r_wall_start
            round_total = round_up_bytes + round_down_bytes

            total_upload_bytes += round_up_bytes
            total_download_bytes += round_down_bytes
            total_client_train_sec += round_client_train_sec
            total_agg_sec += r_agg_sec

            round_logs.append({
                "Algorithm": algorithm_name,
                "Round": r,
                "Participating_Clients": len(client_states),
                "Upload_Bytes": round_up_bytes,
                "Download_Bytes": round_down_bytes,
                "Total_Bytes": round_total,
                "Client_Train_Time_Sec": round(round_client_train_sec, 6),
                "Aggregation_Time_Sec": round(r_agg_sec, 6),
                "Round_Time_Sec": round(r_wall_sec, 6),
            })

        total_wall_sec = time.perf_counter() - wall_start
        total_cpu_sec = time.process_time() - cpu_start
        _, peak_mem_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    total_comm_bytes = total_upload_bytes + total_download_bytes
    n_participations = max(1, sum(r["Participating_Clients"] for r in round_logs))

    summary = {
        "Algorithm": algorithm_name,
        "Partition": partition_type.upper(),
        "Mu": float(mu),
        "Clients": int(num_clients),
        "Rounds": int(rounds),
        "Local_Epochs": int(local_epochs),
        "Model_Parameters": int(param_count),
        "Serialized_Model_Bytes": int(single_model_bytes),
        "Bytes_Uploaded_Per_Client_Per_Round": round(total_upload_bytes / n_participations, 2),
        "Bytes_Downloaded_Per_Client_Per_Round": round(total_download_bytes / n_participations, 2),
        "Avg_Bytes_Per_Round": round(total_comm_bytes / max(1, rounds), 2),
        "Total_Uploaded_Bytes": int(total_upload_bytes),
        "Total_Downloaded_Bytes": int(total_download_bytes),
        "Total_Communication_Bytes": int(total_comm_bytes),
        "Total_Communication_MB": round(total_comm_bytes / (1024 * 1024), 6),
        "Total_Training_Time_Sec": round(total_wall_sec, 4),
        "Avg_Client_Train_Time_Per_Round_Sec": round(total_client_train_sec / max(1, rounds), 4),
        "Server_Aggregation_Time_Sec": round(total_agg_sec, 6),
        "Avg_Round_Time_Sec": round(total_wall_sec / max(1, rounds), 4),
        "CPU_Time_Sec": round(total_cpu_sec, 4),
        "CPU_Usage_Pct": round((total_cpu_sec / max(1e-6, total_wall_sec)) * 100.0, 2),
        "Peak_Memory_MB": round(peak_mem_bytes / (1024 * 1024), 3),
        "Timestamp": datetime.now().isoformat(),
    }

    return {
        "summary": summary,
        "round_logs": round_logs,
    }
