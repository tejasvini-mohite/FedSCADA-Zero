"""
Federated Client Partitioning Module.

Reproduces the two verified client partitioning schemes across 5 simulated SCADA clients:
1. IID Partitioning: Random permutation followed by equal array split (seed=42).
2. Non-IID Partitioning: Feature-space clustering via MiniBatchKMeans (k=5, random_state=42)
   without accessing training labels or test data.
"""
from typing import List, Dict, Any
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from training.config import RANDOM_SEED, FEDERATED_SETTINGS


def partition_iid(
    X_train: np.ndarray,
    num_clients: int = FEDERATED_SETTINGS["num_clients"],
    seed: int = RANDOM_SEED,
) -> List[np.ndarray]:
    """
    Partitions benign training data into `num_clients` equal-sized IID shards.
    Matches models/federated_44/iid_5_clients/partition_metadata.json.
    """
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X_train))
    client_splits = np.array_split(indices, num_clients)
    return [X_train[idx] for idx in client_splits]


def partition_noniid_kmeans(
    X_train: np.ndarray,
    num_clients: int = FEDERATED_SETTINGS["num_clients"],
    fit_sample_size: int = FEDERATED_SETTINGS["noniid_kmeans_fit_sample_size"],
    seed: int = RANDOM_SEED,
) -> List[np.ndarray]:
    """
    Partitions benign training data into `num_clients` Non-IID clusters via MiniBatchKMeans.
    Matches models/federated_44/noniid_analysis/candidate_k5_metadata.json.
    """
    rng = np.random.default_rng(seed)
    n_samples = len(X_train)
    fit_size = min(fit_sample_size, n_samples)
    fit_indices = rng.choice(n_samples, size=fit_size, replace=False)

    kmeans = MiniBatchKMeans(
        n_clusters=num_clients,
        random_state=seed,
        batch_size=4096,
        n_init="auto",
    )
    kmeans.fit(X_train[fit_indices])
    cluster_labels = kmeans.predict(X_train)

    return [X_train[cluster_labels == c] for c in range(num_clients)]


def summarize_partitions(client_datasets: List[np.ndarray]) -> Dict[str, Any]:
    """Returns sample counts and proportions across client partitions."""
    counts = [int(len(c)) for c in client_datasets]
    total = max(1, sum(counts))
    return {
        "num_clients": len(client_datasets),
        "total_samples": total,
        "client_sizes": counts,
        "client_proportions": [c / total for c in counts],
    }
