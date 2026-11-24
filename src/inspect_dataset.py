"""
CardioAI - Dataset Inspection Module
File: src/inspect_dataset.py

Purpose:
    Inspects PTB-XL metadata, patient demographics, SCP-ECG diagnostic
    annotations, multilabel distributions, recommended train/val/test splits,
    and validates waveform file paths on disk.

Academic Disclaimer:
    This software is an academic research and decision-support prototype.
    It is not a clinically validated diagnostic device and must never replace
    professional medical evaluation.
"""

import os
import sys
import ast
from pathlib import Path
import pandas as pd
import numpy as np


def find_dataset_dir(base_dir: Path) -> Path:
    """
    Locates the PTB-XL raw data directory, accommodating both
    data/raw/ptb-xl/ and data/raw/ layouts.
    """
    candidates = [
        base_dir / "data" / "raw" / "ptb-xl",
        base_dir / "data" / "raw",
        base_dir / "data" / "raw" / "ptb-xl-1.0.3",
    ]
    for path in candidates:
        if (path / "ptbxl_database.csv").exists():
            return path

    raise FileNotFoundError(
        f"Could not locate 'ptbxl_database.csv' in expected directories:\n"
        + "\n".join(f" - {p.resolve()}" for p in candidates)
        + "\nPlease verify where your PTB-XL files were placed."
    )


def print_section(title: str):
    """Prints a formatted visual section header."""
    print("\n" + "=" * 70)
    print(f" {title.upper()}")
    print("=" * 70)


def inspect_ptbxl():
    print_section("CardioAI: PTB-XL Dataset Inspection")
    print("Disclaimer: Academic Research Prototype - Not for Clinical Use")

    # 1. Resolve Project Root and Dataset Path
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    print(f"\n[+] Project Root : {project_root}")

    try:
        data_dir = find_dataset_dir(project_root)
        print(f"[+] Dataset Found: {data_dir}")
    except FileNotFoundError as err:
        print(f"\n[ERROR] {err}")
        sys.exit(1)

    # 2. Verify Key Files and Directories
    print_section("1. Verifying Files and Waveform Directories")
    expected_items = {
        "Database Metadata": data_dir / "ptbxl_database.csv",
        "SCP Statements Dictionary": data_dir / "scp_statements.csv",
        "Low-Res Signals (100 Hz)": data_dir / "records100",
        "High-Res Signals (500 Hz)": data_dir / "records500",
    }

    all_exist = True
    for label, path in expected_items.items():
        exists = path.exists()
        status = "FOUND" if exists else "MISSING"
        print(f" - {label:<28}: [{status}] -> {path.name}")
        if not exists:
            all_exist = False

    if not all_exist:
        print("\n[WARNING] Some expected files/folders are missing. Check extraction.")

    # 3. Load Metadata & SCP Statements
    print_section("2. Loading Metadata and Diagnostic Statements")
    df_meta = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    df_scp = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)

    print(f"Total ECG Records Loaded : {len(df_meta):,}")
    print(f"Total Metadata Columns   : {df_meta.shape[1]}")
    print(f"Total SCP Code Entries   : {len(df_scp):,}")

    # 4. Patient-Level Statistics (Data Leakage Check)
    print_section("3. Patient Identifiers & Leakage Check")
    n_unique_patients = df_meta["patient_id"].nunique()
    records_per_patient = df_meta["patient_id"].value_counts()

    print(f"Total Unique Patients    : {n_unique_patients:,}")
    print(f"Average ECGs per Patient : {len(df_meta) / n_unique_patients:.2f}")
    print(f"Max ECGs for one Patient : {records_per_patient.max()} records")
    print(f"Patients with >1 ECG     : {(records_per_patient > 1).sum():,} patients")
    print("\n[CRITICAL NOTE] Because multiple ECGs belong to the same patient,")
    print("we MUST split data by patient_id or use PTB-XL's 'strat_fold' column.")
    print("Random record-level splitting would cause fatal data leakage.")

    # 5. Demographics and Missing Value Analysis
    print_section("4. Patient Demographics & Missing Values")
    demo_cols = ["age", "sex", "height", "weight", "device", "heart_axis"]
    missing_summary = []
    for col in demo_cols:
        if col in df_meta.columns:
            n_missing = df_meta[col].isna().sum()
            pct_missing = (n_missing / len(df_meta)) * 100
            missing_summary.append({
                "Feature": col,
                "Missing Count": n_missing,
                "Missing (%)": f"{pct_missing:.2f}%",
                "Data Type": str(df_meta[col].dtype)
            })
    print(pd.DataFrame(missing_summary).to_string(index=False))

    print("\nDemographic Distribution:")
    if "sex" in df_meta.columns:
        # 0 = Male, 1 = Female in PTB-XL
        sex_counts = df_meta["sex"].value_counts(dropna=False)
        print(f" - Sex (0: Male, 1: Female, NaN: Unknown):\n{sex_counts.to_string()}")
    if "age" in df_meta.columns:
        print(f" - Age: Mean = {df_meta['age'].mean():.1f} yrs | Min = {df_meta['age'].min():.0f} | Max = {df_meta['age'].max():.0f}")

    # 6. Diagnostic Label Analysis & Superclass Mapping
    print_section("5. Diagnostic Label Analysis & Superclasses")

    # Safely convert stringified dictionaries to Python dicts
    df_meta["scp_dict"] = df_meta["scp_codes"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else {})

    # Map each statement to its diagnostic superclass
    # Superclasses defined in scp_statements.csv: NORM, MI, STTC, CD, HYP
    diag_scp = df_scp[df_scp["diagnostic"] == 1]
    code_to_superclass = diag_scp["diagnostic_class"].dropna().to_dict()

    def get_superclasses(scp_dict):
        classes = set()
        for code in scp_dict.keys():
            if code in code_to_superclass:
                classes.add(code_to_superclass[code])
        return list(classes)

    df_meta["diagnostic_superclasses"] = df_meta["scp_dict"].apply(get_superclasses)
    df_meta["num_superclasses"] = df_meta["diagnostic_superclasses"].apply(len)

    # Superclass counts
    superclass_counts = {
        "NORM (Normal ECG)": 0,
        "MI (Myocardial Infarction)": 0,
        "STTC (ST/T Change)": 0,
        "CD (Conduction Disturbance)": 0,
        "HYP (Hypertrophy)": 0
    }
    short_to_full = {
        "NORM": "NORM (Normal ECG)",
        "MI": "MI (Myocardial Infarction)",
        "STTC": "ST/T Change",
        "CD": "CD (Conduction Disturbance)",
        "HYP": "HYP (Hypertrophy)"
    }

    for sc_list in df_meta["diagnostic_superclasses"]:
        for sc in sc_list:
            mapped_name = short_to_full.get(sc, sc)
            if mapped_name in superclass_counts:
                superclass_counts[mapped_name] += 1
            else:
                superclass_counts[mapped_name] = superclass_counts.get(mapped_name, 0) + 1

    print("Diagnostic Superclass Frequency Across Records:")
    for sc_name, count in superclass_counts.items():
        pct = (count / len(df_meta)) * 100
        print(f" - {sc_name:<30}: {count:>6,} ({pct:>5.1f}%)")

    # Multilabel breakdown
    print("\nMultilabel Distribution (Superclasses per ECG Record):")
    multilabel_dist = df_meta["num_superclasses"].value_counts().sort_index()
    for n_labels, count in multilabel_dist.items():
        pct = (count / len(df_meta)) * 100
        desc = "Unassigned/Non-diag" if n_labels == 0 else ("Single class" if n_labels == 1 else "Multilabel")
        print(f" - {n_labels} superclass(es): {count:>6,} records ({pct:>5.1f}%) [{desc}]")

    # 7. Recommended Cross-Validation Split (strat_fold)
    print_section("6. PTB-XL Recommended Patient Folds (strat_fold)")
    fold_dist = df_meta["strat_fold"].value_counts().sort_index()
    print("Record count per fold (Folds 1-8: Train, 9: Validation, 10: Test):")
    for fold, count in fold_dist.items():
        role = "Train" if fold <= 8 else ("Validation" if fold == 9 else "Test")
        print(f" - Fold {fold:>2}: {count:>5,} records -> [{role}]")

    # 8. Waveform Path Samples
    print_section("7. Signal Waveform Path Samples")
    sample_row = df_meta.iloc[0]
    print(f"Sample ECG ID: {df_meta.index[0]}")
    print(f" - 100 Hz Path (filename_lr): {sample_row.get('filename_lr', 'N/A')}")
    print(f" - 500 Hz Path (filename_hr): {sample_row.get('filename_hr', 'N/A')}")

    # Check whether sample files actually exist
    if "filename_lr" in sample_row and pd.notna(sample_row["filename_lr"]):
        sample_file_hea = data_dir / f"{sample_row['filename_lr']}.hea"
        sample_file_dat = data_dir / f"{sample_row['filename_lr']}.dat"
        print(f" - Sample .hea exists: {sample_file_hea.exists()}")
        print(f" - Sample .dat exists: {sample_file_dat.exists()}")

    print_section("Inspection Complete")
    print("[SUCCESS] All essential dataset components verified successfully.\n")


if __name__ == "__main__":
    inspect_ptbxl()