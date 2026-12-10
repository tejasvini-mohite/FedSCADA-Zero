"""
Per-client CPU / RAM / training-time / communication profiler for 5-client FL.

Extends process-level profiling with per-client measurements:
- Local training wall duration
- Optional psutil RSS samples (falls back to tracemalloc if psutil missing)
- Upload / download serialized payload sizes
- Per-round execution duration

Does not claim network/TLS overhead.
"""
from __future__ import annotations

import time
import tracemalloc
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from training.client_partitioning import partition_iid, partition_noniid_kmeans
from training.communication_profiler import serialize_payload_bytes
from training.config import FEDERATED_SETTINGS, RANDOM_SEED, TRAINING_SETTINGS
from training.fedavg_aggregation import fedavg_aggregate
from training.fedprox_training import train_local_client_fedprox
from training.model_architecture import Autoencoder44
from training.scaffold_training import train_local_client_scaffold, _zero_control_variate

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    psutil = None
    PSUTIL_AVAILABLE = False


def _rss_mb() -> Optional[float]:
    if not PSUTIL_AVAILABLE:
        return None
    return float(psutil.Process().memory_info().rss) / (1024 * 1024)


def run_five_client_resource_profile(
    algorithm_name: str,
    X_train_benign: np.ndarray,
    partition_type: str = "iid",
    mu: float = 0.0,
    use_scaffold: bool = False,
    num_clients: int = 5,
    rounds: int = 5,
    local_epochs: int = 1,
    batch_size: int = TRAINING_SETTINGS["batch_size"],
    learning_rate: float = TRAINING_SETTINGS["learning_rate"],
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Profile each of 5 clients across communication rounds."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    if partition_type == "iid":
        client_datasets = partition_iid(X_train_benign, num_clients=num_clients, seed=seed)
    elif partition_type == "noniid":
        client_datasets = partition_noniid_kmeans(X_train_benign, num_clients=num_clients, seed=seed)
    else:
        raise ValueError(partition_type)

    global_model = Autoencoder44(input_dim=X_train_benign.shape[1])
    param_count = global_model.count_parameters()
    model_bytes = serialize_payload_bytes(global_model.state_dict())

    server_c = _zero_control_variate(global_model.state_dict()) if use_scaffold else None
    client_controls = (
        [_zero_control_variate(global_model.state_dict()) for _ in range(num_clients)]
        if use_scaffold
        else None
    )

    client_accum: Dict[int, Dict[str, float]] = {
        i: {
            "client_id": i + 1,
            "samples": int(len(client_datasets[i])),
            "train_time_sec": 0.0,
            "upload_bytes": 0.0,
            "download_bytes": 0.0,
            "peak_rss_mb": 0.0,
            "cpu_time_sec": 0.0,
            "rounds_participated": 0,
        }
        for i in range(num_clients)
    }
    round_logs: List[Dict[str, Any]] = []
    per_client_round_rows: List[Dict[str, Any]] = []

    tracemalloc.start()
    wall_start = time.perf_counter()
    cpu_start = time.process_time()

    try:
        for r in range(1, rounds + 1):
            r0 = time.perf_counter()
            global_state = global_model.state_dict()
            client_states = []
            client_counts = []
            delta_cs = []

            for c_idx, X_client in enumerate(client_datasets):
                if len(X_client) == 0:
                    continue

                down_payload = {"round": r, "state_dict": global_state}
                if use_scaffold:
                    down_payload["server_control"] = server_c
                down_bytes = serialize_payload_bytes(down_payload)
                rss_before = _rss_mb()
                c_cpu0 = time.process_time()
                c_t0 = time.perf_counter()

                if use_scaffold:
                    c_state, delta_c, n_k, loss_k, _steps = train_local_client_scaffold(
                        global_state=global_state,
                        server_c=server_c,
                        client_c=client_controls[c_idx],
                        X_client=X_client,
                        local_epochs=local_epochs,
                        batch_size=batch_size,
                        learning_rate=learning_rate,
                        seed=seed + r * 100 + c_idx,
                    )
                    client_controls[c_idx] = {
                        k: client_controls[c_idx][k] + delta_c[k] for k in delta_c.keys()
                    }
                    delta_cs.append(delta_c)
                else:
                    c_state, n_k, _obj, loss_k, _prox = train_local_client_fedprox(
                        global_state=global_state,
                        X_client=X_client,
                        mu=mu,
                        local_epochs=local_epochs,
                        batch_size=batch_size,
                        learning_rate=learning_rate,
                        seed=seed + r * 100 + c_idx,
                    )

                train_sec = time.perf_counter() - c_t0
                cpu_sec = time.process_time() - c_cpu0
                rss_after = _rss_mb()
                up_payload = {
                    "round": r,
                    "client_id": c_idx + 1,
                    "num_samples": n_k,
                    "local_loss": loss_k,
                    "state_dict": c_state,
                }
                if use_scaffold:
                    up_payload["delta_control"] = delta_c
                up_bytes = serialize_payload_bytes(up_payload)

                peak_rss = max(x for x in [rss_before or 0.0, rss_after or 0.0])
                client_accum[c_idx]["train_time_sec"] += train_sec
                client_accum[c_idx]["upload_bytes"] += up_bytes
                client_accum[c_idx]["download_bytes"] += down_bytes
                client_accum[c_idx]["cpu_time_sec"] += cpu_sec
                client_accum[c_idx]["peak_rss_mb"] = max(client_accum[c_idx]["peak_rss_mb"], peak_rss)
                client_accum[c_idx]["rounds_participated"] += 1

                per_client_round_rows.append({
                    "Algorithm": algorithm_name,
                    "Round": r,
                    "Client": c_idx + 1,
                    "Samples": int(n_k),
                    "Train_Time_Sec": round(train_sec, 6),
                    "CPU_Time_Sec": round(cpu_sec, 6),
                    "Upload_Bytes": int(up_bytes),
                    "Download_Bytes": int(down_bytes),
                    "RSS_MB": None if rss_after is None else round(rss_after, 3),
                    "Local_Loss": round(float(loss_k), 8),
                })

                client_states.append(c_state)
                client_counts.append(n_k)

            agg0 = time.perf_counter()
            new_state = fedavg_aggregate(client_states, client_counts)
            global_model.load_state_dict(new_state)
            if use_scaffold and delta_cs:
                n_part = max(1, len(delta_cs))
                for k in server_c.keys():
                    acc = torch.zeros_like(server_c[k])
                    for dc in delta_cs:
                        acc += dc[k]
                    server_c[k] = server_c[k] + acc / float(n_part)
            agg_sec = time.perf_counter() - agg0
            round_sec = time.perf_counter() - r0

            rows_r = [row for row in per_client_round_rows if row["Round"] == r]
            round_logs.append({
                "Algorithm": algorithm_name,
                "Round": r,
                "Participating_Clients": len(client_states),
                "Round_Time_Sec": round(round_sec, 6),
                "Aggregation_Time_Sec": round(agg_sec, 6),
                "Client_Train_Time_Sec": round(sum(row["Train_Time_Sec"] for row in rows_r), 6),
                "Upload_Bytes": int(sum(row["Upload_Bytes"] for row in rows_r)),
                "Download_Bytes": int(sum(row["Download_Bytes"] for row in rows_r)),
            })

        total_wall = time.perf_counter() - wall_start
        total_cpu = time.process_time() - cpu_start
        _, peak_mem = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    client_summary = []
    for i in range(num_clients):
        c = client_accum[i]
        rounds_p = max(1, int(c["rounds_participated"]))
        client_summary.append({
            "Client": c["client_id"],
            "Samples": c["samples"],
            "Rounds_Participated": c["rounds_participated"],
            "Total_Train_Time_Sec": round(c["train_time_sec"], 4),
            "Avg_Train_Time_Per_Round_Sec": round(c["train_time_sec"] / rounds_p, 4),
            "Total_CPU_Time_Sec": round(c["cpu_time_sec"], 4),
            "Peak_RSS_MB": round(c["peak_rss_mb"], 3) if c["peak_rss_mb"] else None,
            "Total_Upload_Bytes": int(c["upload_bytes"]),
            "Total_Download_Bytes": int(c["download_bytes"]),
            "Avg_Upload_Bytes_Per_Round": round(c["upload_bytes"] / rounds_p, 2),
            "Avg_Download_Bytes_Per_Round": round(c["download_bytes"] / rounds_p, 2),
            "Model_Update_Size_Bytes": int(model_bytes),
        })

    total_up = int(sum(c["Total_Upload_Bytes"] for c in client_summary))
    total_down = int(sum(c["Total_Download_Bytes"] for c in client_summary))

    return {
        "summary": {
            "Algorithm": algorithm_name,
            "Partition": partition_type.upper(),
            "Mu": float(mu),
            "Use_SCAFFOLD": bool(use_scaffold),
            "Clients": int(num_clients),
            "Rounds": int(rounds),
            "Model_Parameters": int(param_count),
            "Serialized_Model_Bytes": int(model_bytes),
            "Total_Upload_Bytes": total_up,
            "Total_Download_Bytes": total_down,
            "Total_Communication_Bytes": total_up + total_down,
            "Total_Training_Time_Sec": round(total_wall, 4),
            "CPU_Time_Sec": round(total_cpu, 4),
            "Peak_Tracemalloc_MB": round(peak_mem / (1024 * 1024), 3),
            "psutil_available": PSUTIL_AVAILABLE,
            "Timestamp": datetime.now().isoformat(),
        },
        "client_summary": client_summary,
        "per_client_round_logs": per_client_round_rows,
        "round_logs": round_logs,
    }
