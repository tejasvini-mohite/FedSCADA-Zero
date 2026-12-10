"""
Federated Averaging (FedAvg) Aggregation Module.

Implements sample-count-weighted parameter aggregation:
    w_global = sum_{k=1..K} (n_k / N) * w_k
Matches models/federated_44/iid_fedavg_config.json ("sample_count_weighted_average").
"""
from collections import OrderedDict
from typing import List, Dict
import torch


def fedavg_aggregate(
    client_state_dicts: List[Dict[str, torch.Tensor]],
    client_sample_counts: List[int],
) -> OrderedDict:
    """
    Aggregates client model state_dicts weighted by each client's local sample count.
    """
    if not client_state_dicts or len(client_state_dicts) != len(client_sample_counts):
        raise ValueError("client_state_dicts and client_sample_counts must be non-empty and equal length.")

    total_samples = sum(client_sample_counts)
    if total_samples <= 0:
        raise ValueError("Total sample count across participating clients must be > 0.")

    aggregated_state = OrderedDict()
    param_keys = client_state_dicts[0].keys()

    for key in param_keys:
        weighted_sum = torch.zeros_like(client_state_dicts[0][key], dtype=torch.float32)
        for state_dict, n_k in zip(client_state_dicts, client_sample_counts):
            weight = float(n_k) / float(total_samples)
            weighted_sum += state_dict[key].float() * weight
        aggregated_state[key] = weighted_sum

    return aggregated_state
