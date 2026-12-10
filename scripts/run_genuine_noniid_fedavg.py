"""
Genuine 5-Client, 30-Round Non-IID FedAvg Experiment for FedSCADA-Zero.

Uses the verified 44-feature preprocessing outputs:
- preprocessing/scaled_numeric_v2/train_44.npy (1,130,950 benign records)
- preprocessing/scaled_numeric_v2/val_44.npy (242,346 benign records)
- preprocessing/scaled_numeric_v2/test_44.npy (845,905 test records)
- preprocessing/scaled_numeric_v2/test_labels_corrected.npy

Saves all Non-IID artifacts separately under models/federated_44/noniid_fedavg/
without modifying any IID FedAvg artifacts.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.config.app_config import FEATURE_COLUMNS_44
from dashboard.data.model_loader import AutoencoderModel
from training.config import FEDERATED_SETTINGS, RANDOM_SEED, THRESHOLD_PERCENTILE, TRAINING_SETTINGS
from training.fedavg_aggregation import fedavg_aggregate
from training.model_architecture import Autoencoder44, export_to_keras_archive
from training.threshold_calibration import calibrate_threshold_from_errors


def _independent_fedavg_check(client_states: list[dict], client_counts: list[int], agg_state: dict) -> float:
    """Independently computes weighted average and returns max abs diff vs fedavg_aggregate."""
    total = float(sum(client_counts))
    max_diff = 0.0
    for k in agg_state.keys():
        ref = torch.zeros_like(agg_state[k], dtype=torch.float64)
        for st, n_k in zip(client_states, client_counts):
            ref += st[k].detach().double() * (float(n_k) / total)
        diff = float(torch.max(torch.abs(ref - agg_state[k].detach().double())).item())
        max_diff = max(max_diff, diff)
    return max_diff


def _train_local_vectorized(
    global_state: dict,
    X_tensor: torch.Tensor,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> tuple[dict, int, float]:
    """Trains local Autoencoder44 on a single client's in-memory tensor shard."""
    local_model = Autoencoder44(input_dim=X_tensor.shape[1])
    local_model.load_state_dict(copy.deepcopy(global_state))
    local_model.train()

    optimizer = torch.optim.Adam(local_model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    gen = torch.Generator().manual_seed(int(seed))
    n = int(X_tensor.shape[0])

    total_loss = 0.0
    total_samples = 0
    for _ in range(local_epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bx = X_tensor[idx]
            optimizer.zero_grad()
            recon = local_model(bx)
            loss = criterion(recon, bx)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * int(bx.shape[0])
            total_samples += int(bx.shape[0])

    return local_model.state_dict(), n, total_loss / max(1, total_samples)


def main() -> None:
    t_start = time.perf_counter()
    v2_dir = PROJECT_ROOT / "preprocessing" / "scaled_numeric_v2"
    out_dir = PROJECT_ROOT / "models" / "federated_44" / "noniid_fedavg"
    part_dir = out_dir / "partitions"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    part_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    num_clients = int(FEDERATED_SETTINGS["num_clients"])
    rounds = int(FEDERATED_SETTINGS["communication_rounds"])
    local_epochs = int(FEDERATED_SETTINGS["local_epochs"])
    batch_size = int(TRAINING_SETTINGS["batch_size"])
    lr = float(TRAINING_SETTINGS["learning_rate"])
    seed = int(RANDOM_SEED)

    np.random.seed(seed)
    torch.manual_seed(seed)

    # 1. Load verified benign train, benign val, and test matrices
    X_train = np.load(v2_dir / "train_44.npy")
    y_train = np.load(v2_dir / "train_labels.npy")
    X_val = np.load(v2_dir / "val_44.npy")
    y_val = np.load(v2_dir / "val_labels.npy")
    X_test = np.load(v2_dir / "test_44.npy")
    y_test = np.load(v2_dir / "test_labels_corrected.npy")

    assert int(np.sum(y_train)) == 0, "Training data contains non-benign labels!"
    assert int(np.sum(y_val)) == 0, "Validation data contains non-benign labels!"

    # 2. Genuine 5-client Non-IID partitioning via MiniBatchKMeans (k=5, seed=42)
    rng = np.random.default_rng(seed)
    fit_size = min(int(FEDERATED_SETTINGS["noniid_kmeans_fit_sample_size"]), len(X_train))
    fit_idx = rng.choice(len(X_train), size=fit_size, replace=False)

    kmeans = MiniBatchKMeans(n_clusters=num_clients, random_state=seed, batch_size=4096, n_init="auto")
    kmeans.fit(X_train[fit_idx])
    cluster_labels = kmeans.predict(X_train)

    client_indices = [np.where(cluster_labels == c)[0].astype(np.int64) for c in range(num_clients)]
    for c, idx_arr in enumerate(client_indices):
        np.save(part_dir / f"client_{c}_indices.npy", idx_arr)

    # Verify zero overlap & complete coverage
    all_assigned = np.concatenate(client_indices)
    assert len(all_assigned) == len(X_train), "Partition does not cover all training samples!"
    assert len(np.unique(all_assigned)) == len(X_train), "Partition contains overlapping client indices!"

    # Compute client distribution statistics
    client_stats = []
    client_tensors = []
    for c, idx_arr in enumerate(client_indices):
        shard = np.ascontiguousarray(X_train[idx_arr], dtype=np.float32)
        client_tensors.append(torch.from_numpy(shard))
        feat_means = shard.mean(axis=0)
        client_stats.append({
            "client_id": c,
            "sample_count": int(len(shard)),
            "proportion": float(len(shard) / len(X_train)),
            "overall_feature_mean": float(feat_means.mean()),
            "overall_feature_std": float(shard.std()),
            "top_mean_features": {
                FEATURE_COLUMNS_44[i]: float(feat_means[i])
                for i in np.argsort(feat_means)[::-1][:5]
            },
        })

    # Pairwise L2 distances between client feature centroids (heterogeneity proof)
    centroids = np.array([X_train[idx].mean(axis=0) for idx in client_indices], dtype=np.float64)
    pairwise_l2 = [
        [float(np.linalg.norm(centroids[i] - centroids[j])) for j in range(num_clients)]
        for i in range(num_clients)
    ]

    with open(part_dir / "partition_metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "strategy": "MiniBatchKMeans",
            "num_clients": num_clients,
            "random_seed": seed,
            "fit_sample_size": fit_size,
            "total_training_samples": int(len(X_train)),
            "benign_only": True,
            "overlap_count": 0,
            "client_stats": client_stats,
            "pairwise_centroid_l2_distances": pairwise_l2,
        }, f, indent=2)

    # 3. Execute genuine 30-round Non-IID FedAvg training (fresh random init)
    global_model = Autoencoder44(input_dim=44)
    X_val_t = torch.from_numpy(np.ascontiguousarray(X_val, dtype=np.float32))
    history = {
        "rounds": [],
        "mean_client_loss": [],
        "val_loss": [],
        "client_losses_per_round": [],
        "max_agg_verification_diff": [],
    }
    log_lines = []

    for r in range(1, rounds + 1):
        global_state = copy.deepcopy(global_model.state_dict())
        client_states = []
        client_counts = []
        client_losses = {}

        for c in range(num_clients):
            st_c, n_c, loss_c = _train_local_vectorized(
                global_state=global_state,
                X_tensor=client_tensors[c],
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=lr,
                seed=seed + r * 100 + c,
            )
            client_states.append(st_c)
            client_counts.append(n_c)
            client_losses[f"client_{c}"] = float(loss_c)

        agg_state = fedavg_aggregate(client_states, client_counts)
        agg_diff = _independent_fedavg_check(client_states, client_counts, agg_state)
        assert agg_diff < 1e-5, f"FedAvg verification failed at round {r}: {agg_diff}"
        global_model.load_state_dict(agg_state)

        global_model.eval()
        with torch.no_grad():
            val_loss = float(torch.mean((X_val_t - global_model(X_val_t)) ** 2).item())

        mean_c_loss = float(np.mean(list(client_losses.values())))
        history["rounds"].append(r)
        history["mean_client_loss"].append(mean_c_loss)
        history["val_loss"].append(val_loss)
        history["client_losses_per_round"].append(client_losses)
        history["max_agg_verification_diff"].append(agg_diff)

        export_to_keras_archive(global_model, ckpt_dir / f"round_{r:03d}_global.keras")
        msg = f"Round {r:02d}/{rounds} | mean_client_loss={mean_c_loss:.6f} | val_mse={val_loss:.6f} | agg_diff={agg_diff:.2e}"
        log_lines.append(msg)
        if r in (1, 5, 10, 15, 20, 25, 30):
            print(f"[Non-IID FedAvg] {msg}")

    final_model_path = out_dir / "noniid_fedavg_final.keras"
    export_to_keras_archive(global_model, final_model_path)

    # 4. Verify Non-IID weights differ from IID Round 30 weights
    iid_ae = AutoencoderModel(
        "IID",
        PROJECT_ROOT / "models" / "federated_44" / "iid_fedavg_checkpoints" / "round_030_global.keras",
        threshold=0.0,
        description="IID",
    )
    noniid_ae = AutoencoderModel("NonIID", final_model_path, threshold=0.0, description="NonIID")
    layer_diffs = [
        float(np.max(np.abs(w1 - w2)) + np.max(np.abs(b1 - b2)))
        for (w1, b1), (w2, b2) in zip(iid_ae.weights, noniid_ae.weights)
    ]
    assert max(layer_diffs) > 1e-3, f"Non-IID weights too close to IID: {layer_diffs}"
    print(f"[VERIFIED] Non-IID vs IID max layer weight diffs: {[round(d, 4) for d in layer_diffs]}")

    # 5. Calibrate threshold strictly on benign validation data (float64 99th percentile)
    _, val_errors = noniid_ae.compute_reconstruction_error(X_val)
    calib = calibrate_threshold_from_errors(val_errors, percentile=float(THRESHOLD_PERCENTILE), y_val=y_val)
    tau = float(calib["threshold"])
    noniid_ae.threshold = tau

    np.save(out_dir / "noniid_threshold_44.npy", np.array(tau, dtype=np.float64))
    with open(out_dir / "noniid_threshold_metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "model": "Non-IID FedAvg Round 30 (Genuine)",
            "validation_records": calib["validation_records"],
            "validation_labels": "benign_only",
            "threshold_method": calib["threshold_method"],
            "percentile": calib["percentile"],
            "threshold": tau,
            "validation_false_positive_rate": calib["validation_false_positive_rate"],
            "test_data_accessed": False,
        }, f, indent=2)

    # 6. Evaluate on full 845,905 test set
    pred_out = noniid_ae.predict(X_test)
    test_errs = pred_out["reconstruction_errors"]
    y_pred = pred_out["predictions"]
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_test, y_pred).ravel()]

    test_results = {
        "model": "Non-IID FedAvg Round 30 (Genuine)",
        "test_records": int(len(y_test)),
        "benign_records": int(np.sum(y_test == 0)),
        "attack_records": int(np.sum(y_test == 1)),
        "threshold": tau,
        "threshold_source": "benign_validation_99th_percentile",
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, test_errs)),
        "pr_auc": float(average_precision_score(y_test, test_errs)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "test_used_for_threshold_tuning": False,
        "max_weight_diff_vs_iid": layer_diffs,
        "total_training_seconds": float(time.perf_counter() - t_start),
    }

    with open(out_dir / "noniid_fedavg_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "Genuine Non-IID Federated Learning - FedAvg",
            "architecture": {"input_features": 44, "layers": [44, 32, 16, 32, 44], "trainable_parameters": 3964},
            "federated_settings": {"algorithm": "FedAvg", "num_clients": num_clients, "communication_rounds": rounds, "local_epochs": local_epochs, "aggregation": "sample_count_weighted_average"},
            "training_settings": {"optimizer": "Adam", "learning_rate": lr, "batch_size": batch_size, "loss": "mean_squared_error", "random_seed": seed},
            "created_at": datetime.now().isoformat(),
        }, f, indent=2)
    with open(out_dir / "noniid_fedavg_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "noniid_fedavg_test_results.json", "w", encoding="utf-8") as f:
        json.dump(test_results, f, indent=2)
    with open(out_dir / "training_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    print(
        f"[FINAL TEST] Acc={test_results['accuracy']*100:.2f}% | Prec={test_results['precision']*100:.2f}% | "
        f"Rec={test_results['recall']*100:.2f}% | F1={test_results['f1']*100:.2f}% | "
        f"ROC-AUC={test_results['roc_auc']:.4f} | PR-AUC={test_results['pr_auc']:.4f} | "
        f"tau={tau:.6e}"
    )


if __name__ == "__main__":
    main()
