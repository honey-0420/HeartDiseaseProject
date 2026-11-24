"""
CardioAI - Data Loading Module
File: src/preprocessing/load_data.py

Purpose:
    Loads PTB-XL metadata, maps diagnostic SCP codes to binary superclass
    targets (NORM, MI, STTC, CD, HYP), loads 12-lead raw ECG signals using WFDB,
    and provides leakage-free patient-level Train/Validation/Test splits.

Academic Disclaimer:
    This software is an academic research and decision-support prototype.
    It is not a clinically validated diagnostic device and must never replace
    professional medical evaluation.
"""

import ast
import sys
from pathlib import Path
from typing import Tuple, List, Optional, Dict

import numpy as np
import pandas as pd
import wfdb


# Standard 12 ECG leads in standard clinical order
STANDARD_LEADS: List[str] = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

# The 5 PTB-XL Diagnostic Superclasses
SUPERCLASSES: List[str] = ["NORM", "MI", "STTC", "CD", "HYP"]


def find_dataset_dir(base_dir: Optional[Path] = None) -> Path:
    """
    Locates the raw PTB-XL directory from project root.
    """
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent.parent

    candidates = [
        base_dir / "data" / "raw" / "ptb-xl",
        base_dir / "data" / "raw",
        base_dir / "data" / "raw" / "ptb-xl-1.0.3",
    ]
    for path in candidates:
        if (path / "ptbxl_database.csv").exists():
            return path

    raise FileNotFoundError(
        "Could not locate 'ptbxl_database.csv' in expected directories."
    )


def load_metadata_with_superclasses(
    data_dir: Optional[Path] = None,
    filter_diagnostic_only: bool = True
) -> pd.DataFrame:
    """
    Loads ptbxl_database.csv and scp_statements.csv, then maps diagnostic
    statements to the 5 diagnostic superclasses (NORM, MI, STTC, CD, HYP).

    Args:
        data_dir: Path to raw dataset directory. If None, auto-detected.
        filter_diagnostic_only: If True, drops records with no diagnostic superclass.

    Returns:
        pd.DataFrame: Metadata DataFrame with binary columns for each superclass
                      and a list column 'diagnostic_superclasses'.
    """
    if data_dir is None:
        data_dir = find_dataset_dir()

    meta_file = data_dir / "ptbxl_database.csv"
    scp_file = data_dir / "scp_statements.csv"

    if not meta_file.exists() or not scp_file.exists():
        raise FileNotFoundError("Missing ptbxl_database.csv or scp_statements.csv")

    df_meta = pd.read_csv(meta_file, index_col="ecg_id")
    df_scp = pd.read_csv(scp_file, index_col=0)

    # 1. Parse stringified dicts in 'scp_codes'
    df_meta["scp_dict"] = df_meta["scp_codes"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else {}
    )

    # 2. Build mapping from SCP code to diagnostic superclass
    diag_scp = df_scp[df_scp["diagnostic"] == 1]
    code_to_class: Dict[str, str] = diag_scp["diagnostic_class"].dropna().to_dict()

    # 3. Map codes for each ECG to unique superclasses
    def extract_superclasses(scp_dict: dict) -> List[str]:
        classes = set()
        for code in scp_dict.keys():
            if code in code_to_class:
                classes.add(code_to_class[code])
        return sorted(list(classes))

    df_meta["diagnostic_superclasses"] = df_meta["scp_dict"].apply(extract_superclasses)

    # 4. Create one-hot / multi-hot binary indicator columns (0 or 1)
    for sc in SUPERCLASSES:
        df_meta[sc] = df_meta["diagnostic_superclasses"].apply(lambda classes: 1 if sc in classes else 0)

    df_meta["num_superclasses"] = df_meta[SUPERCLASSES].sum(axis=1)

    # 5. Optionally filter out records with 0 diagnostic superclasses
    if filter_diagnostic_only:
        initial_count = len(df_meta)
        df_meta = df_meta[df_meta["num_superclasses"] > 0].copy()
        dropped = initial_count - len(df_meta)
        print(f"[INFO] Filtered {dropped} non-diagnostic records. Remaining: {len(df_meta):,}")

    return df_meta


def load_raw_signals(
    df_meta: pd.DataFrame,
    data_dir: Optional[Path] = None,
    sampling_rate: int = 100,
    max_records: Optional[int] = None
) -> np.ndarray:
    """
    Loads raw 12-lead ECG signals from disk using WFDB.

    Args:
        df_meta: Metadata DataFrame containing 'filename_lr' or 'filename_hr'.
        data_dir: Path to raw dataset directory. If None, auto-detected.
        sampling_rate: 100 for low-res (1000 samples) or 500 for high-res (5000 samples).
        max_records: If set, only loads the first N records (useful for debugging).

    Returns:
        np.ndarray: 3D float32 array of shape (N, num_timesteps, 12).
                    Voltages are scaled in millivolts (mV).
    """
    if data_dir is None:
        data_dir = find_dataset_dir()

    if sampling_rate == 100:
        path_column = "filename_lr"
        expected_samples = 1000
    elif sampling_rate == 500:
        path_column = "filename_hr"
        expected_samples = 5000
    else:
        raise ValueError("sampling_rate must be 100 or 500.")

    if path_column not in df_meta.columns:
        raise KeyError(f"Column '{path_column}' not found in metadata.")

    records_to_load = df_meta[path_column]
    if max_records is not None:
        records_to_load = records_to_load.iloc[:max_records]

    n_records = len(records_to_load)
    print(f"[INFO] Loading {n_records:,} ECG signals ({sampling_rate} Hz, 12 leads)...")

    # Pre-allocate array: (N, timesteps, 12) float32
    signals = np.empty((n_records, expected_samples, 12), dtype=np.float32)

    for idx, rel_path in enumerate(records_to_load):
        full_record_path = str(data_dir / rel_path)
        # wfdb.rdsamp returns (signal_array, metadata_dict)
        # signal_array is in mV
        data, _ = wfdb.rdsamp(full_record_path)
        signals[idx] = data

        if (idx + 1) % 5000 == 0 or (idx + 1) == n_records:
            print(f"       -> Loaded {idx + 1:,} / {n_records:,} records")

    return signals


def get_patient_splits(
    df_meta: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits metadata using PTB-XL's official patient-stratified folds:
        - Folds 1-8: Training
        - Fold 9:   Validation
        - Fold 10:  Test

    Prevents patient-level data leakage.

    Returns:
        Tuple of (df_train, df_val, df_test)
    """
    df_train = df_meta[df_meta["strat_fold"] <= 8].copy()
    df_val = df_meta[df_meta["strat_fold"] == 9].copy()
    df_test = df_meta[df_meta["strat_fold"] == 10].copy()

    # Leakage sanity check: verify no patient ID overlaps across splits
    train_patients = set(df_train["patient_id"])
    val_patients = set(df_val["patient_id"])
    test_patients = set(df_test["patient_id"])

    assert len(train_patients.intersection(val_patients)) == 0, "LEAKAGE: Train & Val share patients!"
    assert len(train_patients.intersection(test_patients)) == 0, "LEAKAGE: Train & Test share patients!"
    assert len(val_patients.intersection(test_patients)) == 0, "LEAKAGE: Val & Test share patients!"

    return df_train, df_val, df_test


if __name__ == "__main__":
    print("=" * 70)
    print(" CARDIOAI: DATA LOADING & SPLIT PIPELINE VERIFICATION")
    print("=" * 70)

    # 1. Load Metadata with Superclasses
    df = load_metadata_with_superclasses(filter_diagnostic_only=True)
    print(f"\n[+] Total Diagnostic Records: {len(df):,}")
    print("\nSuperclass Binary Target Distribution:")
    for sc in SUPERCLASSES:
        count = df[sc].sum()
        pct = (count / len(df)) * 100
        print(f" - {sc:<5}: {count:>6,} positive samples ({pct:>5.1f}%)")

    # 2. Verify Patient-Level Leakage-Free Splits
    print("\n[+] Splitting by strat_fold (Patient-Level)...")
    train_df, val_df, test_df = get_patient_splits(df)
    print(f" - Train set records : {len(train_df):,} ({len(train_df['patient_id'].unique()):,} patients)")
    print(f" - Val set records   : {len(val_df):,} ({len(val_df['patient_id'].unique()):,} patients)")
    print(f" - Test set records  : {len(test_df):,} ({len(test_df['patient_id'].unique()):,} patients)")
    print(" [PASSED] Zero patient overlap detected between Train, Val, and Test.")

    # 3. Test WFDB Signal Loading on a sample batch of 100 records
    print("\n[+] Testing WFDB Signal Loader (Sample: first 100 records at 100 Hz)...")
    sample_signals = load_raw_signals(df, sampling_rate=100, max_records=100)

    print(f" - Loaded Signal Shape : {sample_signals.shape} (Records, Timesteps, Leads)")
    print(f" - Data Type           : {sample_signals.dtype}")
    print(f" - Memory Usage        : {sample_signals.nbytes / (1024 * 1024):.2f} MB")
    print(f" - Lead 0 (I) Voltage  : Min = {sample_signals[:, :, 0].min():.3f} mV, Max = {sample_signals[:, :, 0].max():.3f} mV")

    # Quick check for any NaNs or Infs in raw signals
    assert not np.isnan(sample_signals).any(), "Found NaNs in loaded signals!"
    assert not np.isinf(sample_signals).any(), "Found Infs in loaded signals!"
    print(" [PASSED] Raw signals loaded cleanly with valid physical voltages.")

    print("\n" + "=" * 70)
    print(" DATA LOADER READY FOR PREPROCESSING AND MODEL TRAINING")
    print("=" * 70)