"""
Shared Autoencoder Architecture (44 -> 32 -> 16 -> 32 -> 44) & Keras-Compatible Exporter.

Architecture matches models/federated_44/iid_fedavg_config.json:
- Input: 44 features
- Encoder: Linear(44, 32) + ReLU -> Linear(32, 16) + ReLU
- Decoder: Linear(16, 32) + ReLU -> Linear(32, 44) + Linear
- Total Trainable Parameters: 3,964
"""
import io
import json
import zipfile
from pathlib import Path
from typing import OrderedDict

import h5py
import numpy as np
import torch
import torch.nn as nn


class Autoencoder44(nn.Module):
    """Symmetric 4-layer Dense Autoencoder with 3,964 trainable parameters."""

    def __init__(self, input_dim: int = 44):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def export_to_keras_archive(model: Autoencoder44, output_path: Path) -> Path:
    """
    Exports PyTorch Autoencoder44 weights to a .keras zip archive containing
    model.weights.h5 in Keras 3 Dense layer format (layers/dense[_i]/vars/{0,1}),
    ensuring 100% loading compatibility with dashboard.data.model_loader.AutoencoderModel.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Extract linear layers in forward order
    linear_layers = [
        model.encoder[0],  # 44 -> 32
        model.encoder[2],  # 32 -> 16
        model.decoder[0],  # 16 -> 32
        model.decoder[2],  # 32 -> 44
    ]
    keras_names = ["dense", "dense_1", "dense_2", "dense_3"]

    h5_bio = io.BytesIO()
    with h5py.File(h5_bio, "w") as h5f:
        layers_grp = h5f.create_group("layers")
        for k_name, layer in zip(keras_names, linear_layers):
            l_grp = layers_grp.create_group(k_name)
            vars_grp = l_grp.create_group("vars")
            # Keras Dense weights are (in_features, out_features); PyTorch Linear is (out, in)
            w = layer.weight.detach().cpu().numpy().T.astype(np.float32)
            b = layer.bias.detach().cpu().numpy().astype(np.float32)
            vars_grp.create_dataset("0", data=w)
            vars_grp.create_dataset("1", data=b)

    metadata = {
        "keras_version": "3.0.0",
        "exported_from": "PyTorch Autoencoder44",
        "trainable_parameters": model.count_parameters(),
    }

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.json", json.dumps(metadata, indent=2))
        zf.writestr("model.weights.h5", h5_bio.getvalue())

    return output_path
