"""
CardioAI - 1D Convolutional Neural Network (1D-CNN) Module
File: src/models/deep_learning_cnn.py

Purpose:
    Defines, trains, and evaluates a deep 1D Convolutional Neural Network
    (CardioNet-1D) for multilabel cardiac abnormality classification directly
    from 12-lead filtered ECG waveforms (100 Hz, shape: B x 12 x 1000).
    Leverages Apple Silicon MPS GPU acceleration and patient-stratified folds.

Academic Disclaimer:
    This software is an academic research and decision-support prototype.
    It is not a clinically validated diagnostic device and must never replace
    professional medical evaluation.
"""

import sys
from pathlib import Path

# --- Ensure Project Root is in sys.path ---
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
# ------------------------------------------

import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score, f1_score

from src.preprocessing.load_data import (
    SUPERCLASSES,
    load_metadata_with_superclasses,
    load_raw_signals,
)
from src.preprocessing.ecg_processing import preprocess_ecg_batch


# ------------------------------------------------------------------------------
# 1. PyTorch Dataset for 12-Lead ECG Signals
# ------------------------------------------------------------------------------
class ECGSignalDataset(Dataset):
    """
    PyTorch Dataset wrapping 12-lead ECG signals.
    Transposes input from (N, 1000, 12) to (N, 12, 1000) for PyTorch Conv1d.
    """
    def __init__(self, signals: np.ndarray, labels: np.ndarray):
        # Permute from (N, timesteps, leads) to (N, leads, timesteps)
        self.signals = torch.from_numpy(signals.transpose(0, 2, 1)).float()
        self.labels = torch.from_numpy(labels).float()

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        return self.signals[idx], self.labels[idx]


# ------------------------------------------------------------------------------
# 2. CardioNet-1D Architecture
# ------------------------------------------------------------------------------
class ConvBlock1D(nn.Module):
    """Convolutional block: Conv1D -> BatchNorm1D -> ReLU -> MaxPool1D."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, pool: bool = True):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2) if pool else nn.Identity()

    def forward(self, x):
        return self.pool(self.relu(self.bn(self.conv(x))))


class CardioNet1D(nn.Module):
    """
    Deep 1D Convolutional Neural Network for 12-Lead ECG Classification.
    Input Shape:  (Batch, 12, 1000)
    Output Shape: (Batch, 5) logits for NORM, MI, STTC, CD, HYP.
    """
    def __init__(self, num_classes: int = 5, in_channels: int = 12):
        super().__init__()

        # Stem: Large kernel to capture wide QRS/P wave structures
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),  # Output: (B, 32, 250)
        )

        # Hierarchical Feature Extraction Blocks
        self.block1 = nn.Sequential(
            ConvBlock1D(32, 64, kernel_size=7, pool=False),
            ConvBlock1D(64, 64, kernel_size=7, pool=True),  # Output: (B, 64, 125)
        )
        self.block2 = nn.Sequential(
            ConvBlock1D(64, 128, kernel_size=5, pool=False),
            ConvBlock1D(128, 128, kernel_size=5, pool=True),  # Output: (B, 128, 62)
        )
        self.block3 = nn.Sequential(
            ConvBlock1D(128, 256, kernel_size=3, pool=False),
            ConvBlock1D(256, 256, kernel_size=3, pool=False),  # Output: (B, 256, 62)
        )

        # Classification Head
        self.global_pool = nn.AdaptiveAvgPool1d(1)  # Output: (B, 256, 1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_pool(x)
        logits = self.classifier(x)
        return logits


# ------------------------------------------------------------------------------
# 3. Data Loading & Preprocessing Cache
# ------------------------------------------------------------------------------
def load_and_cache_clean_signals():
    """
    Loads raw 12-lead waveforms, applies zero-phase bandpass filter + normalization,
    and caches the clean array to data/processed/preprocessed_signals_100hz.npy.
    """
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_path = processed_dir / "preprocessed_signals_100hz.npy"

    df_meta = load_metadata_with_superclasses(filter_diagnostic_only=True)
    y = df_meta[SUPERCLASSES].values.astype(np.float32)
    strat_fold = df_meta["strat_fold"].values

    if cache_path.exists():
        print(f"[+] Loading cached preprocessed ECG signals: {cache_path.name}...")
        signals = np.load(cache_path)
    else:
        print("[+] Processing 21,388 raw ECG waveforms (Bandpass 0.5-40 Hz + Normalization)...")
        raw_signals = load_raw_signals(df_meta, sampling_rate=100)
        signals = preprocess_ecg_batch(raw_signals, sampling_rate=100, normalize=True)
        np.save(cache_path, signals)
        print(f"[+] Cached clean signals to: {cache_path.resolve()}")

    return signals, y, strat_fold


# ------------------------------------------------------------------------------
# 4. Training, Validation & Evaluation Functions
# ------------------------------------------------------------------------------
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device):
    """Evaluates model across loader and returns Macro ROC-AUC and probabilities."""
    model.eval()
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(batch_y.numpy())

    y_true = np.vstack(all_targets)
    y_pred = np.vstack(all_probs)

    macro_auc = roc_auc_score(y_true, y_pred, average="macro")
    macro_f1 = f1_score(y_true, (y_pred >= 0.5).astype(int), average="macro", zero_division=0)

    per_class_auc = {}
    for i, sc in enumerate(SUPERCLASSES):
        per_class_auc[sc] = roc_auc_score(y_true[:, i], y_pred[:, i])

    return macro_auc, macro_f1, per_class_auc, y_true, y_pred


def train_deep_learning_model(
    epochs: int = 8,
    batch_size: int = 64,
    learning_rate: float = 1e-3
):
    print("=" * 75)
    print(" CARDIOAI: 1D-CNN (CARDIONET-1D) DEEP LEARNING TRAINING")
    print("=" * 75)

    # 1. Select Device (Apple Silicon GPU MPS)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        device_name = "Apple Silicon GPU (Metal Performance Shaders - MPS)"
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = "NVIDIA CUDA GPU"
    else:
        device = torch.device("cpu")
        device_name = "CPU"
    print(f"\n[+] Compute Device: {device_name}")

    # 2. Load Data
    signals, y, strat_fold = load_and_cache_clean_signals()

    train_mask = strat_fold <= 8
    val_mask = strat_fold == 9
    test_mask = strat_fold == 10

    train_dataset = ECGSignalDataset(signals[train_mask], y[train_mask])
    val_dataset = ECGSignalDataset(signals[val_mask], y[val_mask])
    test_dataset = ECGSignalDataset(signals[test_mask], y[test_mask])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"[+] Dataset Partitioning (Patient-Stratified):")
    print(f" - Train Set (Folds 1-8): {len(train_dataset):,} samples")
    print(f" - Val Set   (Fold 9)   : {len(val_dataset):,} samples")
    print(f" - Test Set  (Fold 10)  : {len(test_dataset):,} samples")

    # 3. Class Imbalance Pos-Weight Calculation
    train_labels = y[train_mask]
    pos_counts = train_labels.sum(axis=0)
    neg_counts = len(train_labels) - pos_counts
    pos_weights = torch.tensor(neg_counts / (pos_counts + 1e-5), dtype=torch.float).to(device)

    # 4. Initialize Model, Loss, Optimizer, Scheduler
    model = CardioNet1D(num_classes=len(SUPERCLASSES), in_channels=12).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[+] Model Architecture: CardioNet-1D ({total_params:,} trainable parameters)")

    # 5. Training Loop
    print("\n" + "-" * 75)
    print(f" Starting Training Loop for {epochs} Epochs...")
    print("-" * 75)

    best_val_auc = 0.0
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / "cardionet_1dcnn_best.pt"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(batch_y)

        train_loss = running_loss / len(train_dataset)
        val_auc, val_f1, _, _, _ = evaluate_model(model, val_loader, device)
        scheduler.step(val_auc)
        elapsed = time.time() - t0

        print(
            f" Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Macro ROC-AUC: {val_auc:.4f} | "
            f"Val Macro F1: {val_f1:.4f}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_auc": val_auc,
                    "superclasses": SUPERCLASSES,
                },
                best_model_path,
            )

    print(f"\n[+] Best Validation Model checkpoint saved: {best_model_path.resolve()}")

    # 6. Final Evaluation on Held-Out Test Set (Fold 10)
    print("\n" + "=" * 75)
    print(" EVALUATION ON HELD-OUT TEST SET (PTB-XL FOLD 10)")
    print("=" * 75)

    # Load best weights
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_auc, test_f1, per_class_auc, y_true, y_pred = evaluate_model(model, test_loader, device)

    print(f"Deep Learning (CardioNet 1D-CNN) Test Set Performance:")
    print(f" - Macro ROC-AUC : {test_auc:.4f}")
    print(f" - Macro F1-Score: {test_f1:.4f}")
    print("\nPer-Class ROC-AUC:")
    for sc in SUPERCLASSES:
        print(f" - {sc:<5}: {per_class_auc[sc]:.4f}")

    print("\n" + "=" * 75)
    print(" 1D-CNN TRAINING & EVALUATION COMPLETE")
    print("=" * 75)


if __name__ == "__main__":
    train_deep_learning_model(epochs=8, batch_size=64, learning_rate=1e-3)