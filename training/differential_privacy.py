"""
Privacy Verification, Optional Client-Level DP-FedAvg, and Exact RDP Accountant.

Note on Scope:
- The baseline FedAvg and FedProx models in FedSCADA-Zero do NOT use Differential Privacy
  or Secure Aggregation. This module provides:
  1. Runtime payload & export auditing to verify raw SCADA/ICS records never leave clients.
  2. An optional, experimental Client-Level DP-FedAvg implementation (L2 update clipping
     + calibrated Gaussian noise) paired with an exact Rényi Differential Privacy (RDP)
     accountant (Mironov 2017) for full client participation (q = 1.0).
"""
from __future__ import annotations

import copy
import math
from collections import OrderedDict
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from training.client_partitioning import partition_iid
from training.config import RANDOM_SEED, TRAINING_SETTINGS
from training.federated_training import train_local_client
from training.model_architecture import Autoencoder44


def audit_transmitted_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Audits a client-to-server payload dictionary to verify that only model parameter
    tensors and scalar metadata (sample count / round / loss) are present — never raw
    feature matrices, labels, or client record identifiers.
    """
    allowed_scalar_keys = {"client_id", "round", "num_samples", "avg_loss"}
    forbidden_keys = {"X", "X_client", "features", "raw_data", "labels", "y", "records", "ip", "src_ip"}

    keys = set(payload.keys())
    exposed_forbidden = sorted(keys.intersection(forbidden_keys))
    has_state_dict = "state_dict" in payload and isinstance(payload["state_dict"], dict)

    tensor_count = 0
    param_count = 0
    if has_state_dict:
        for v in payload["state_dict"].values():
            if isinstance(v, torch.Tensor):
                tensor_count += 1
                param_count += int(v.numel())

    unexpected_keys = sorted(keys - allowed_scalar_keys - {"state_dict"})
    passed = (len(exposed_forbidden) == 0) and (len(unexpected_keys) == 0) and has_state_dict and (param_count == 3964)

    return {
        "audit_passed": passed,
        "transmitted_keys": sorted(keys),
        "unexpected_keys": unexpected_keys,
        "exposed_forbidden_keys": exposed_forbidden,
        "tensor_count": tensor_count,
        "param_count": param_count,
    }


def clip_client_update(
    local_state: Dict[str, torch.Tensor],
    global_state: Dict[str, torch.Tensor],
    clip_norm: float,
) -> Tuple[OrderedDict, float]:
    """
    Computes update delta = local_state - global_state and clips its global L2 norm to `clip_norm`.
    Returns (clipped_delta, pre_clip_l2_norm).
    """
    if clip_norm <= 0.0:
        raise ValueError(f"clip_norm must be > 0; got {clip_norm}")

    deltas = OrderedDict()
    sq_norm = 0.0
    for key in global_state.keys():
        d = local_state[key].detach().float() - global_state[key].detach().float()
        deltas[key] = d
        sq_norm += float(torch.sum(d * d).item())

    l2_norm = math.sqrt(sq_norm)
    scale = min(1.0, float(clip_norm) / max(l2_norm, 1e-12))
    clipped = OrderedDict((k, v * scale) for k, v in deltas.items())
    return clipped, l2_norm


def dp_fedavg_aggregate(
    global_state: Dict[str, torch.Tensor],
    client_states: List[Dict[str, torch.Tensor]],
    clip_norm: float = 1.0,
    noise_multiplier: float = 1.0,
    seed: int | None = None,
) -> Tuple[OrderedDict, Dict[str, float]]:
    """
    Client-level DP-FedAvg aggregation with uniform client weights (1/K):
        w_new = w_global + (1/K) * sum_k clip(w_k - w_global, C) + N(0, (sigma * C / K)^2 I)
    Sensitivity of the uniform average is exactly S = clip_norm / K.
    """
    if not client_states:
        raise ValueError("client_states must be non-empty.")
    if noise_multiplier < 0.0:
        raise ValueError(f"noise_multiplier must be >= 0; got {noise_multiplier}")

    num_clients = len(client_states)
    clipped_updates: List[OrderedDict] = []
    pre_clip_norms: List[float] = []

    for st in client_states:
        c_delta, norm_val = clip_client_update(st, global_state, clip_norm=clip_norm)
        clipped_updates.append(c_delta)
        pre_clip_norms.append(norm_val)

    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(int(seed))

    noise_std = float(noise_multiplier) * float(clip_norm) / float(num_clients)
    new_state = OrderedDict()

    for key in global_state.keys():
        avg_delta = torch.zeros_like(global_state[key], dtype=torch.float32)
        for c_delta in clipped_updates:
            avg_delta += c_delta[key] / float(num_clients)

        if noise_std > 0.0:
            noise = torch.normal(
                mean=0.0,
                std=noise_std,
                size=avg_delta.shape,
                generator=gen,
                dtype=torch.float32,
            )
            avg_delta = avg_delta + noise

        new_state[key] = global_state[key].detach().float() + avg_delta

    stats = {
        "mean_pre_clip_norm": float(np.mean(pre_clip_norms)),
        "max_pre_clip_norm": float(np.max(pre_clip_norms)),
        "clipped_fraction": float(np.mean([n > clip_norm for n in pre_clip_norms])),
        "noise_std_per_param": noise_std,
    }
    return new_state, stats


class PrivacyAccountant:
    """
    Round-composed Mironov (2017) RDP accountant for client-level Gaussian DP-FedAvg
    under full participation (q=1.0).

    Tracks cumulative privacy budget after each aggregation round. Does not claim
    end-to-end DP for baseline FedAvg/FedProx models that do not use this module.
    """

    def __init__(self, noise_multiplier: float, delta: float = 1e-5):
        if noise_multiplier < 0.0:
            raise ValueError(f"noise_multiplier must be >= 0; got {noise_multiplier}")
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1); got {delta}")
        self.noise_multiplier = float(noise_multiplier)
        self.delta = float(delta)
        self.rounds_composed = 0
        self.history: List[Dict[str, float]] = []

    def step(self) -> Dict[str, float]:
        """Compose one additional Gaussian aggregation round and return current (ε, δ)."""
        self.rounds_composed += 1
        budget = rdp_to_dp(
            rounds=self.rounds_composed,
            noise_multiplier=self.noise_multiplier,
            delta=self.delta,
        )
        record = {
            "round": float(self.rounds_composed),
            "epsilon": float(budget["epsilon"]),
            "delta": float(budget["delta"]),
            "optimal_alpha": float(budget["optimal_alpha"]),
            "noise_multiplier": self.noise_multiplier,
        }
        self.history.append(record)
        return record

    def current_budget(self) -> Dict[str, float]:
        if self.rounds_composed <= 0:
            return {
                "epsilon": 0.0,
                "delta": self.delta,
                "optimal_alpha": float("nan"),
                "sampling_rate_q": 1.0,
                "accountant": "Exact RDP Accountant (Mironov 2017, Proposition 3, q=1.0)",
                "rounds_composed": 0,
            }
        budget = rdp_to_dp(
            rounds=self.rounds_composed,
            noise_multiplier=self.noise_multiplier,
            delta=self.delta,
        )
        budget["rounds_composed"] = int(self.rounds_composed)
        return budget


def suggest_clip_norm_from_update_norms(norms: List[float], quantile: float = 0.5) -> float:
    """Suggest an L2 clip bound from observed pre-clip update norms (median by default)."""
    if not norms:
        return 1.0
    q = float(np.quantile(np.asarray(norms, dtype=np.float64), quantile))
    return float(max(q, 1e-6))


def compute_rdp_gaussian(rounds: int, noise_multiplier: float, alpha: float) -> float:
    """
    Exact Rényi Differential Privacy (RDP) of order `alpha > 1` for `rounds` sequential
    applications of the Gaussian Mechanism under full participation (q = 1.0):
        eps_RDP(alpha) = rounds * alpha / (2 * sigma^2)
    Reference: Mironov (2017), "Rényi Differential Privacy", IEEE CSF.
    """
    if alpha <= 1.0:
        raise ValueError(f"RDP order alpha must be > 1; got {alpha}")
    if noise_multiplier <= 0.0:
        return float("inf")
    if rounds <= 0:
        return 0.0
    return float(rounds) * float(alpha) / (2.0 * (float(noise_multiplier) ** 2))


def rdp_to_dp(rounds: int, noise_multiplier: float, delta: float = 1e-5) -> Dict[str, float]:
    """
    Converts T-round Gaussian Mechanism RDP to (epsilon, delta)-DP by minimizing over alpha > 1:
        eps(delta) = min_{alpha > 1} ( T * alpha / (2 * sigma^2) + ln(1 / delta) / (alpha - 1) )
    Reference: Mironov (2017), Proposition 3.
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1); got {delta}")
    if noise_multiplier <= 0.0:
        return {"epsilon": float("inf"), "delta": float(delta), "optimal_alpha": float("nan")}
    if rounds <= 0:
        return {"epsilon": 0.0, "delta": float(delta), "optimal_alpha": float("nan")}

    # Closed-form optimal order alpha* > 1 for full-participation Gaussian RDP
    opt_alpha = 1.0 + math.sqrt(2.0 * (float(noise_multiplier) ** 2) * math.log(1.0 / float(delta)) / float(rounds))
    eps_opt = compute_rdp_gaussian(rounds, noise_multiplier, opt_alpha) + math.log(1.0 / float(delta)) / (opt_alpha - 1.0)
    return {
        "epsilon": float(eps_opt),
        "delta": float(delta),
        "optimal_alpha": float(opt_alpha),
        "sampling_rate_q": 1.0,
        "accountant": "Exact RDP Accountant (Mironov 2017, Proposition 3, q=1.0)",
    }


def run_dp_fedavg_experiment(
    X_train_benign: np.ndarray,
    X_val_benign: np.ndarray,
    num_clients: int = 5,
    rounds: int = 10,
    clip_norm: float = 1.0,
    noise_multiplier: float = 1.0,
    delta: float = 1e-5,
    local_epochs: int = 1,
    batch_size: int = TRAINING_SETTINGS["batch_size"],
    learning_rate: float = TRAINING_SETTINGS["learning_rate"],
    seed: int = RANDOM_SEED,
    X_eval: Optional[np.ndarray] = None,
    y_eval: Optional[np.ndarray] = None,
    threshold_percentile: float = 99.0,
) -> Dict[str, Any]:
    """
    Runs an isolated optional DP-FedAvg training run (client-level clipping + Gaussian noise)
    and computes exact RDP privacy accounting alongside validation MSE.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    client_datasets = partition_iid(X_train_benign, num_clients=num_clients, seed=seed)
    global_model = Autoencoder44(input_dim=X_train_benign.shape[1])

    round_history = []
    for r in range(1, rounds + 1):
        global_state = copy.deepcopy(global_model.state_dict())
        client_states = []
        client_losses = []
        audits_passed = True

        for c_idx, X_client in enumerate(client_datasets):
            if len(X_client) == 0:
                continue
            st, n_k, loss_k = train_local_client(
                global_state=global_state,
                X_client=X_client,
                local_epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                seed=seed + r * 100 + c_idx,
            )
            audit = audit_transmitted_payload(
                {"client_id": c_idx, "round": r, "num_samples": n_k, "avg_loss": loss_k, "state_dict": st}
            )
            audits_passed = audits_passed and audit["audit_passed"]
            client_states.append(st)
            client_losses.append(loss_k)

        new_state, dp_stats = dp_fedavg_aggregate(
            global_state=global_state,
            client_states=client_states,
            clip_norm=clip_norm,
            noise_multiplier=noise_multiplier,
            seed=seed + r * 1000,
        )
        global_model.load_state_dict(new_state)

        # Validation MSE
        global_model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(np.asarray(X_val_benign, dtype=np.float32))
            val_mse = float(torch.mean((xv - global_model(xv)) ** 2).item())

        round_history.append({
            "round": r,
            "mean_client_loss": float(np.mean(client_losses)),
            "val_mse": val_mse,
            "audits_passed": audits_passed,
            **dp_stats,
        })

    dp_budget = rdp_to_dp(rounds=rounds, noise_multiplier=noise_multiplier, delta=delta)

    utility_metrics: Optional[Dict[str, Any]] = None
    if X_eval is not None and y_eval is not None:
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

        global_model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(np.asarray(X_val_benign, dtype=np.float32))
            val_errors = torch.mean((xv - global_model(xv)) ** 2, dim=1).numpy()
            threshold = float(np.percentile(val_errors, threshold_percentile))

            xe = torch.from_numpy(np.asarray(X_eval, dtype=np.float32))
            eval_errors = torch.mean((xe - global_model(xe)) ** 2, dim=1).numpy()

        ye = np.asarray(y_eval, dtype=int)
        y_pred = (eval_errors > threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(ye, y_pred, labels=[0, 1]).ravel()
        utility_metrics = {
            "threshold_percentile": float(threshold_percentile),
            "threshold": float(threshold),
            "eval_samples": int(len(ye)),
            "accuracy": float(accuracy_score(ye, y_pred)),
            "precision": float(precision_score(ye, y_pred, zero_division=0)),
            "recall": float(recall_score(ye, y_pred, zero_division=0)),
            "f1_score": float(f1_score(ye, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(ye, eval_errors)) if len(np.unique(ye)) > 1 else 0.0,
            "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }

    return {
        "config": {
            "num_clients": int(num_clients),
            "rounds": int(rounds),
            "local_epochs": int(local_epochs),
            "clip_norm": float(clip_norm),
            "noise_multiplier": float(noise_multiplier),
            "delta": float(delta),
            "seed": int(seed),
        },
        "privacy_accounting": dp_budget,
        "final_val_mse": float(round_history[-1]["val_mse"]),
        "utility_metrics": utility_metrics,
        "all_payload_audits_passed": all(r["audits_passed"] for r in round_history),
        "round_history": round_history,
    }
