"""
CardioAI - Baseline Model Training Module
File: src/models/train_model.py

Purpose:
    Trains and compares classical ML baseline models (Logistic Regression &
    Random Forest) on tabular clinical + ECG features for 5-class multilabel
    cardiac abnormality classification. Incorporates SimpleImputer and
    StandardScaler fitted strictly on training folds.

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

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

from src.preprocessing.clean_data import build_and_save_tabular_dataset
from src.preprocessing.load_data import SUPERCLASSES


def load_or_create_features(force_recompute: bool = False):
    """
    Loads pre-extracted tabular features from data/processed/tabular_features.npz.
    Guarantees no NaNs exist in the loaded matrix.
    """
    npz_path = project_root / "data" / "processed" / "tabular_features.npz"

    if not npz_path.exists() or force_recompute:
        print("[INFO] Building tabular dataset...")
        build_and_save_tabular_dataset(max_records=None, sampling_rate=100)

    data = np.load(npz_path, allow_pickle=True)
    X = data["X"]
    y = data["y"]
    strat_fold = data["strat_fold"]
    feature_names = data["feature_names"]

    # Sanitize any legacy NaN values directly in memory
    if np.isnan(X).any():
        print("[INFO] Replacing residual NaNs with finite zeros...")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    return X, y, strat_fold, feature_names


def prepare_train_val_test_splits(X: np.ndarray, y: np.ndarray, strat_fold: np.ndarray):
    """
    Partitions data according to PTB-XL official patient folds:
        - Folds 1-8: Training
        - Fold 9:   Validation
        - Fold 10:  Test
    Imputes and scales features strictly using training-set statistics.
    """
    train_idx = np.where(strat_fold <= 8)[0]
    val_idx = np.where(strat_fold == 9)[0]
    test_idx = np.where(strat_fold == 10)[0]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # 1. Median Imputation (Fit on Train only)
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_val_imp = imputer.transform(X_val)
    X_test_imp = imputer.transform(X_test)

    # 2. Standard Scaling (Fit on Train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_val_scaled = scaler.transform(X_val_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    # Save preprocessing transformers for the Streamlit inference pipeline
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(imputer, models_dir / "tabular_imputer.joblib")
    joblib.dump(scaler, models_dir / "tabular_scaler.joblib")

    return (
        (X_train_scaled, y_train),
        (X_val_scaled, y_val),
        (X_test_scaled, y_test),
        scaler,
    )


def evaluate_multilabel_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    threshold: float = 0.5
) -> dict:
    y_pred_binary = (y_pred_probs >= threshold).astype(int)

    macro_auc = roc_auc_score(y_true, y_pred_probs, average="macro")
    macro_f1 = f1_score(y_true, y_pred_binary, average="macro", zero_division=0)

    per_class_auc = {}
    for i, sc in enumerate(SUPERCLASSES):
        try:
            score = roc_auc_score(y_true[:, i], y_pred_probs[:, i])
            per_class_auc[sc] = score
        except ValueError:
            per_class_auc[sc] = np.nan

    return {
        "model": model_name,
        "macro_roc_auc": macro_auc,
        "macro_f1": macro_f1,
        "per_class_auc": per_class_auc,
    }


def train_baseline_models():
    print("=" * 75)
    print(" CARDIOAI: MULTILABEL BASELINE MODEL TRAINING & COMPARISON")
    print("=" * 75)

    # 1. Load Data
    X, y, strat_fold, feature_names = load_or_create_features()
    print(f"\n[+] Total Records Loaded : {X.shape[0]:,}")
    print(f"[+] Total Features       : {X.shape[1]}")
    print(f"[+] Diagnostic Targets   : {SUPERCLASSES}")

    # 2. Split Data (Leakage-Free)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te), scaler = prepare_train_val_test_splits(
        X, y, strat_fold
    )
    print(f"\n[+] Data Partition Summary:")
    print(f" - Training Set   (Folds 1-8): {X_tr.shape[0]:,} samples")
    print(f" - Validation Set (Fold 9)   : {X_val.shape[0]:,} samples")
    print(f" - Test Set       (Fold 10)  : {X_te.shape[0]:,} samples")

    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    results = []

    # -------------------------------------------------------------------------
    # Baseline 1: Logistic Regression (One-vs-Rest)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 75)
    print("[1/2] Training Baseline 1: Logistic Regression (One-vs-Rest, Balanced)...")
    base_lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42
    )
    clf_lr = OneVsRestClassifier(base_lr, n_jobs=-1)
    clf_lr.fit(X_tr, y_tr)

    val_probs_lr = clf_lr.predict_proba(X_val)
    test_probs_lr = clf_lr.predict_proba(X_te)

    eval_val_lr = evaluate_multilabel_model("Logistic Regression (Val)", y_val, val_probs_lr)
    eval_test_lr = evaluate_multilabel_model("Logistic Regression (Test)", y_te, test_probs_lr)
    results.append(eval_test_lr)

    joblib.dump(clf_lr, models_dir / "logistic_regression_baseline.joblib")
    print("      -> Saved to: models/logistic_regression_baseline.joblib")

    # -------------------------------------------------------------------------
    # Baseline 2: Random Forest Classifier
    # -------------------------------------------------------------------------
    print("\n" + "-" * 75)
    print("[2/2] Training Baseline 2: Random Forest Classifier (100 Trees, Balanced)...")
    clf_rf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        max_depth=15,
        random_state=42,
        n_jobs=-1,  # Uses all Apple M5 cores
    )
    clf_rf.fit(X_tr, y_tr)

    val_probs_rf_list = clf_rf.predict_proba(X_val)
    test_probs_rf_list = clf_rf.predict_proba(X_te)

    val_probs_rf = np.column_stack([probs[:, 1] for probs in val_probs_rf_list])
    test_probs_rf = np.column_stack([probs[:, 1] for probs in test_probs_rf_list])

    eval_val_rf = evaluate_multilabel_model("Random Forest (Val)", y_val, val_probs_rf)
    eval_test_rf = evaluate_multilabel_model("Random Forest (Test)", y_te, test_probs_rf)
    results.append(eval_test_rf)

    joblib.dump(clf_rf, models_dir / "random_forest_baseline.joblib")
    print("      -> Saved to: models/random_forest_baseline.joblib")

    # -------------------------------------------------------------------------
    # Performance Comparison Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print(" BASELINE MODEL PERFORMANCE COMPARISON ON HELD-OUT TEST SET (FOLD 10)")
    print("=" * 75)

    summary_rows = []
    for res in [eval_test_lr, eval_test_rf]:
        row = {
            "Model": res["model"].replace(" (Test)", ""),
            "Macro ROC-AUC": f"{res['macro_roc_auc']:.4f}",
            "Macro F1": f"{res['macro_f1']:.4f}",
        }
        for sc in SUPERCLASSES:
            row[f"AUC: {sc}"] = f"{res['per_class_auc'][sc]:.4f}"
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    print(df_summary.to_string(index=False))

    print("\nValidation Set Check (Generalization Gap):")
    print(f" - Logistic Regression : Val ROC-AUC = {eval_val_lr['macro_roc_auc']:.4f} | Test ROC-AUC = {eval_test_lr['macro_roc_auc']:.4f}")
    print(f" - Random Forest        : Val ROC-AUC = {eval_val_rf['macro_roc_auc']:.4f} | Test ROC-AUC = {eval_test_rf['macro_roc_auc']:.4f}")

    print("\n" + "=" * 75)
    print(" BASELINE TRAINING COMPLETE & ARTIFACTS SAVED IN models/")
    print("=" * 75)


if __name__ == "__main__":
    train_baseline_models()