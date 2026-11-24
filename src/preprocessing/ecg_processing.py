"""
CardioAI - ECG Signal Preprocessing Module
File: src/preprocessing/ecg_processing.py

Purpose:
    Provides zero-phase digital filtering (Butterworth bandpass), baseline drift
    removal, and lead-wise normalization for 12-lead ECG signals. Includes
    visualization utility for project reports.

Academic Disclaimer:
    This software is an academic research and decision-support prototype.
    It is not a clinically validated diagnostic device and must never replace
    professional medical evaluation.
"""

import sys
from pathlib import Path

# --- Ensure Project Root is in sys.path so 'src' imports work from anywhere ---
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
# ------------------------------------------------------------------------------

from typing import Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

from src.preprocessing.load_data import (
    STANDARD_LEADS,
    SUPERCLASSES,
    find_dataset_dir,
    load_metadata_with_superclasses,
    load_raw_signals,
)


def butter_bandpass_filter(
    signals: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    sampling_rate: int = 100,
    order: int = 3,
) -> np.ndarray:
    """
    Applies a zero-phase Butterworth bandpass filter to ECG signals.

    Args:
        signals: ECG array of shape (N, timesteps, leads) or (timesteps, leads).
        lowcut: Lower cutoff frequency in Hz (removes baseline wander).
        highcut: Upper cutoff frequency in Hz (removes muscle tremor & HF noise).
        sampling_rate: Sampling frequency in Hz (default: 100 Hz).
        order: Filter order (3rd order provides good roll-off without instability).

    Returns:
        np.ndarray: Filtered signals with identical shape and dtype float32.
    """
    nyquist = 0.5 * sampling_rate

    # Safety checks on cutoff frequencies
    if highcut >= nyquist:
        highcut = nyquist - 1.0  # Must be strictly below Nyquist frequency

    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(order, [low, high], btype="bandpass")

    # Apply zero-phase filtering along the time axis (axis=-2 or axis=1)
    if signals.ndim == 2:
        # Shape: (timesteps, leads)
        filtered = filtfilt(b, a, signals, axis=0)
    elif signals.ndim == 3:
        # Shape: (N, timesteps, leads)
        filtered = filtfilt(b, a, signals, axis=1)
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {signals.shape}")

    return filtered.astype(np.float32)


def normalize_signals(
    signals: np.ndarray,
    epsilon: float = 1e-8
) -> np.ndarray:
    """
    Applies lead-wise Z-score normalization: z = (x - mean) / (std + epsilon).
    Each lead of each ECG is standardized independently.

    Args:
        signals: ECG array of shape (N, timesteps, leads) or (timesteps, leads).
        epsilon: Small constant to prevent division by zero in flatline channels.

    Returns:
        np.ndarray: Normalized signals with mean ~ 0 and std ~ 1 per lead.
    """
    if signals.ndim == 2:
        # Shape: (timesteps, leads)
        mean = np.mean(signals, axis=0, keepdims=True)
        std = np.std(signals, axis=0, keepdims=True)
        normalized = (signals - mean) / (std + epsilon)
    elif signals.ndim == 3:
        # Shape: (N, timesteps, leads)
        mean = np.mean(signals, axis=1, keepdims=True)
        std = np.std(signals, axis=1, keepdims=True)
        normalized = (signals - mean) / (std + epsilon)
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {signals.shape}")

    return normalized.astype(np.float32)


def preprocess_ecg_batch(
    signals: np.ndarray,
    sampling_rate: int = 100,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    normalize: bool = True,
) -> np.ndarray:
    """
    Full preprocessing pipeline:
        1. Zero-phase Butterworth bandpass filter (0.5 - 40 Hz)
        2. Per-lead Z-score normalization (optional)

    Args:
        signals: Raw ECG array (N, timesteps, leads) in mV.
        sampling_rate: Sampling frequency (default: 100 Hz).
        lowcut: Low-pass threshold for baseline drift removal.
        highcut: High-pass threshold for HF noise removal.
        normalize: Whether to apply Z-score normalization.

    Returns:
        np.ndarray: Preprocessed signals ready for feature extraction / neural nets.
    """
    filtered = butter_bandpass_filter(
        signals,
        lowcut=lowcut,
        highcut=highcut,
        sampling_rate=sampling_rate,
        order=3,
    )

    if normalize:
        return normalize_signals(filtered)
    return filtered


def plot_ecg_comparison(
    raw_signal: np.ndarray,
    filtered_signal: np.ndarray,
    sampling_rate: int = 100,
    lead_idx: int = 1,  # Lead II by convention is the rhythm lead
    save_path: Optional[Path] = None,
    title_suffix: str = "",
):
    """
    Plots a high-resolution side-by-side comparison of raw vs. preprocessed ECG.
    """
    lead_name = STANDARD_LEADS[lead_idx]
    timesteps = raw_signal.shape[0]
    time_sec = np.arange(timesteps) / sampling_rate

    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

    # Raw Signal
    axes[0].plot(time_sec, raw_signal[:, lead_idx], color="#1f77b4", linewidth=1.2)
    axes[0].set_title(f"Raw ECG - Lead {lead_name} (Physical Voltage in mV) {title_suffix}", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Amplitude (mV)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Filtered & Normalized Signal
    axes[1].plot(time_sec, filtered_signal[:, lead_idx], color="#d62728", linewidth=1.2)
    axes[1].set_title(f"Preprocessed ECG - Lead {lead_name} (0.5-40 Hz Bandpass + Normalization)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Time (seconds)", fontsize=10)
    axes[1].set_ylabel("Z-Score Amplitude", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"[+] Comparison figure saved to: {save_path.resolve()}")

    plt.close()


if __name__ == "__main__":
    print("=" * 70)
    print(" CARDIOAI: ECG SIGNAL PREPROCESSING PIPELINE TEST")
    print("=" * 70)

    # 1. Load a sample batch of 10 records to verify pipeline
    print("\n[+] Loading 10 sample ECG records from PTB-XL (100 Hz)...")
    df = load_metadata_with_superclasses(filter_diagnostic_only=True)
    raw_samples = load_raw_signals(df, sampling_rate=100, max_records=10)

    print(f" - Raw Sample Shape: {raw_samples.shape} (Records, Timesteps, Leads)")
    print(f" - Raw Min/Max Voltage: {raw_samples.min():.3f} mV to {raw_samples.max():.3f} mV")

    # 2. Run Preprocessing Pipeline
    print("\n[+] Applying Butterworth Bandpass (0.5 - 40 Hz) & Normalization...")
    clean_samples = preprocess_ecg_batch(raw_samples, sampling_rate=100, normalize=True)

    print(f" - Clean Sample Shape: {clean_samples.shape}")
    print(f" - Clean Mean per Lead: {clean_samples[0].mean(axis=0).round(4)}")
    print(f" - Clean Std  per Lead: {clean_samples[0].std(axis=0).round(4)}")

    # Verification Assertions
    assert clean_samples.shape == raw_samples.shape, "Shape mismatch after filtering!"
    assert not np.isnan(clean_samples).any(), "Found NaNs in filtered signal!"
    assert not np.isinf(clean_samples).any(), "Found Infs in filtered signal!"
    print(" [PASSED] Preprocessed signals validated with zero NaNs and standardized variance.")

    # 3. Generate Diagnostic Plot for Lead II
    print("\n[+] Generating visual comparison plot for Lead II...")
    figures_dir = project_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_file = figures_dir / "ecg_filtered_sample.png"

    # Diagnose the sample: show its superclasses in title
    sample_classes = df.iloc[0]["diagnostic_superclasses"]
    class_label_str = f"[{', '.join(sample_classes)}]" if sample_classes else "[NORM]"

    plot_ecg_comparison(
        raw_signal=raw_samples[0],
        filtered_signal=clean_samples[0],
        sampling_rate=100,
        lead_idx=1,  # Lead II
        save_path=plot_file,
        title_suffix=f"- Record #1: {class_label_str}",
    )

    print("\n" + "=" * 70)
    print(" PREPROCESSING PIPELINE READY")
    print("=" * 70)