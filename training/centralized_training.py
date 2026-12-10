"""
Centralized Autoencoder Training Script.

Reproduces the Centralized Baseline Autoencoder (44 -> 32 -> 16 -> 32 -> 44, 3,964 params)
trained strictly on 100% benign network telemetry using Adam (lr=0.001), MSE loss,
batch_size=1024, 30 epochs, and 99th-percentile validation threshold calibration.

By default, writes artifacts to results/reproduced_training/centralized/ so existing
trained models in models/ are never overwritten.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from training.config import (
    RANDOM_SEED,
    TRAINING_SETTINGS,
    DEMO_BENIGN_PATH,
    VAL_44_PATH,
    DEFAULT_OUTPUT_DIR,
)
from training.model_architecture import Autoencoder44, export_to_keras_archive
from training.threshold_calibration import calibrate_threshold_percentile, compute_reconstruction_mse


def set_reproducibility_seed(seed: int = RANDOM_SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_centralized_autoencoder(
    X_train_benign: np.ndarray,
    X_val_benign: np.ndarray,
    epochs: int = TRAINING_SETTINGS["epochs"],
    batch_size: int = TRAINING_SETTINGS["batch_size"],
    learning_rate: float = TRAINING_SETTINGS["learning_rate"],
    seed: int = RANDOM_SEED,
    output_dir: Path = DEFAULT_OUTPUT_DIR / "centralized",
):
    """Trains the Centralized Autoencoder and exports model, history, and calibrated threshold."""
    set_reproducibility_seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = Autoencoder44(input_dim=X_train_benign.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    dataset = TensorDataset(torch.from_numpy(X_train_benign.astype(np.float32)))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)

    history = {"loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        total_samples = 0
        for (batch_x,) in loader:
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(batch_x)
            total_samples += len(batch_x)

        train_mse = epoch_loss / max(1, total_samples)
        val_errors = compute_reconstruction_mse(model, X_val_benign)
        val_mse = float(np.mean(val_errors))

        history["loss"].append(train_mse)
        history["val_loss"].append(val_mse)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"[Centralized] Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_mse:.6f} | Val Loss: {val_mse:.6f}")

    # Threshold calibration strictly on benign validation data
    calib = calibrate_threshold_percentile(model, X_val_benign)
    print(f"[Centralized] Calibrated 99th-percentile threshold: {calib['threshold']:.6e}")

    # Export Keras-compatible archive & metadata
    model_path = export_to_keras_archive(model, output_dir / "centralized_autoencoder.keras")
    with open(output_dir / "centralized_training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)

    thresh_meta = {k: v for k, v in calib.items() if k != "validation_errors"}
    with open(output_dir / "centralized_threshold_metadata.json", "w", encoding="utf-8") as f:
        json.dump(thresh_meta, f, indent=4)
    np.save(output_dir / "centralized_threshold.npy", np.array(calib["threshold"], dtype=np.float64))

    print(f"[Centralized] Saved artifacts to {output_dir}")
    return model, history, calib


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Centralized Autoencoder (Benign Telemetry Only)")
    parser.add_argument("--mode", choices=["demo", "val_split"], default="demo",
                        help="'demo' runs a fast check on 500 benign demo samples; 'val_split' uses preprocessing/scaled_numeric_v2/val_44.npy")
    parser.add_argument("--epochs", type=int, default=TRAINING_SETTINGS["epochs"])
    parser.add_argument("--batch-size", type=int, default=TRAINING_SETTINGS["batch_size"])
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_DIR / "centralized"))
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

    train_centralized_autoencoder(
        X_train_benign=X_train,
        X_val_benign=X_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        output_dir=Path(args.output),
    )
