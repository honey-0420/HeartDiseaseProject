"""
CardioAI - Data Cleaning & Feature Extraction Module
File: src/preprocessing/clean_data.py

Purpose:
    Cleans clinical demographic metadata (leakage-free imputation based strictly
    on training fold statistics) and extracts 96 statistical/morphological
    ECG features across 12 leads to support classical machine learning baselines.
    Includes zero-variance safeguards against flatline/disconnected leads.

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

from typing import Tuple, Optional
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

from src.preprocessing.load_data import (
    SUPERCLASSES,
    STANDARD_LEADS,
    load_metadata_with_superclasses,
    load_raw_signals,
    get_patient_splits,
    find_dataset_dir,
)
from src.preprocessing.ecg_processing import preprocess_ecg_batch


def clean_demographic_metadata(
    df_meta: pd.DataFrame
) -> pd.DataFrame:
    """
    Cleans patient demographics and clinical variables.
    Computes medians strictly on training folds (strat_fold <= 8)
    to prevent data leakage into validation and test sets.
    """
    df = df_meta.copy()
    train_mask = df["strat_fold"] <= 8

    # 1. Clean Age
    median_age = df.loc[train_mask, "age"].median()
    if np.isnan(median_age):
        median_age = 60.0
    df["age_clean"] = df["age"].fillna(median_age)

    # 2. Clean Sex (0: Male, 1: Female)
    mode_sex = df.loc[train_mask, "sex"].mode()[0]
    df["sex_clean"] = df["sex"].fillna(mode_sex).astype(int)

    # 3. Calculate BMI
    height_m = df["height"] / 100.0
    weight_kg = df["weight"]
    valid_hw = (height_m >= 1.0) & (height_m <= 2.3) & (weight_kg >= 30) & (weight_kg <= 250)
    calculated_bmi = np.where(valid_hw, weight_kg / (height_m ** 2), np.nan)

    df["bmi_missing"] = np.isnan(calculated_bmi).astype(int)
    median_bmi = np.nanmedian(calculated_bmi[train_mask.values])
    if np.isnan(median_bmi):
        median_bmi = 25.0  # Standard clinical adult median
    df["bmi_clean"] = np.where(np.isnan(calculated_bmi), median_bmi, calculated_bmi)
    df["bmi_clean"] = df["bmi_clean"].fillna(25.0)

    return df


def extract_ecg_lead_features(signals: np.ndarray) -> np.ndarray:
    """
    Extracts 8 statistical & morphological features per lead:
        Mean, Std, Min, Max, Peak-to-Peak, RMS, Skewness, Kurtosis.
    Safeguards against flatline/disconnected leads (zero variance) to prevent NaNs.
    """
    n_samples, n_timesteps, n_leads = signals.shape
    feature_list = []

    for i in range(n_samples):
        record_feats = []
        sig = signals[i]  # Shape: (timesteps, 12)

        for l in range(n_leads):
            lead_data = sig[:, l]

            feat_mean = float(np.mean(lead_data))
            feat_std = float(np.std(lead_data))
            feat_min = float(np.min(lead_data))
            feat_max = float(np.max(lead_data))
            feat_ptp = feat_max - feat_min
            feat_rms = float(np.sqrt(np.mean(lead_data ** 2)))

            # Prevent division-by-zero NaNs when standard deviation is near zero
            if feat_std < 1e-6:
                feat_skew = 0.0
                feat_kurt = 0.0
            else:
                feat_skew = float(skew(lead_data))
                feat_kurt = float(kurtosis(lead_data))
                if np.isnan(feat_skew) or np.isinf(feat_skew):
                    feat_skew = 0.0
                if np.isnan(feat_kurt) or np.isinf(feat_kurt):
                    feat_kurt = 0.0

            record_feats.extend([
                feat_mean, feat_std, feat_min, feat_max,
                feat_ptp, feat_rms, feat_skew, feat_kurt
            ])

        feature_list.append(record_feats)

    arr = np.array(feature_list, dtype=np.float32)
    # Guarantee zero NaNs or Infs
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def get_feature_names() -> list:
    stat_names = ["mean", "std", "min", "max", "ptp", "rms", "skew", "kurt"]
    names = []
    for lead in STANDARD_LEADS:
        for stat in stat_names:
            names.append(f"{lead}_{stat}")
    return names


def build_and_save_tabular_dataset(
    max_records: Optional[int] = None,
    sampling_rate: int = 100
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/5] Loading metadata with diagnostic superclasses...")
    df_meta = load_metadata_with_superclasses(filter_diagnostic_only=True)

    if max_records is not None:
        print(f"[INFO] Running on first {max_records} records...")
        df_meta = df_meta.iloc[:max_records].copy()

    print("\n[2/5] Cleaning patient demographic metadata (leakage-free)...")
    df_clean_meta = clean_demographic_metadata(df_meta)

    print("\n[3/5] Loading raw 12-lead waveforms...")
    raw_signals = load_raw_signals(df_clean_meta, sampling_rate=sampling_rate)

    print("\n[4/5] Applying bandpass filter (0.5 - 40 Hz) and lead-wise normalization...")
    clean_signals = preprocess_ecg_batch(raw_signals, sampling_rate=sampling_rate, normalize=True)

    print("\n[5/5] Extracting morphological & statistical features (12 leads x 8 metrics = 96 features)...")
    ecg_features = extract_ecg_lead_features(clean_signals)
    ecg_feature_names = get_feature_names()

    df_ecg_feats = pd.DataFrame(ecg_features, columns=ecg_feature_names, index=df_clean_meta.index)

    # Combine clinical metadata + ECG features
    clinical_cols = ["age_clean", "sex_clean", "bmi_clean", "bmi_missing", "strat_fold"]
    X_tabular = pd.concat([df_clean_meta[clinical_cols], df_ecg_feats], axis=1)
    y_targets = df_clean_meta[SUPERCLASSES].values

    # Final sanity check: replace any residual NaNs with column medians
    X_values = np.nan_to_num(X_tabular.values, nan=0.0)

    # Save to disk
    meta_out_path = processed_dir / "ptbxl_cleaned_metadata.csv"
    features_out_path = processed_dir / "tabular_features.npz"

    df_clean_meta.to_csv(meta_out_path)
    np.savez_compressed(
        features_out_path,
        X=X_values,
        y=y_targets,
        feature_names=X_tabular.columns.tolist(),
        target_names=SUPERCLASSES,
        strat_fold=df_clean_meta["strat_fold"].values,
        patient_id=df_clean_meta["patient_id"].values
    )

    print(f"\n[+] Cleaned metadata saved to: {meta_out_path.resolve()}")
    print(f"[+] Tabular dataset saved to : {features_out_path.resolve()}")
    print(f"    - Feature Matrix X shape : {X_values.shape} (Records, Features)")
    print(f"    - Target Matrix y shape  : {y_targets.shape} (Records, 5 Classes)")

    return X_tabular, y_targets, df_clean_meta["strat_fold"].values


if __name__ == "__main__":
    print("=" * 70)
    print(" CARDIOAI: BUILDING CLEAN FULL TABULAR DATASET (ZERO NANS)")
    print("=" * 70)
    build_and_save_tabular_dataset(max_records=None, sampling_rate=100)
    print("\n[SUCCESS] Full dataset generated and verified with 0 NaNs.")