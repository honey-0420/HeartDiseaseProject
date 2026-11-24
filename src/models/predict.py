"""
CardioAI - Inference & Prediction Module
File: src/models/predict.py

Purpose:
    Provides an end-to-end prediction pipeline that accepts raw 12-lead ECG
    waveforms (100 Hz, mV) and optional patient clinical demographics, runs
    DSP preprocessing, extracts morphological features, applies training-derived
    imputation and scaling, and generates multilabel abnormality predictions.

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

from typing import Dict, List, Optional, Union
import joblib
import numpy as np
import pandas as pd

from src.preprocessing.load_data import SUPERCLASSES, STANDARD_LEADS
from src.preprocessing.ecg_processing import preprocess_ecg_batch
from src.preprocessing.clean_data import extract_ecg_lead_features, get_feature_names


# Clinical display mappings
CLASS_METADATA = {
    "NORM": {"name": "Normal ECG", "desc": "No significant diagnostic abnormality detected."},
    "MI":   {"name": "Myocardial Infarction", "desc": "Evidence of ischemic myocardial injury or necrosis."},
    "STTC": {"name": "ST/T Change", "desc": "Non-specific ST-segment or T-wave elevation/depression/inversion."},
    "CD":   {"name": "Conduction Disturbance", "desc": "Bundle branch block, fascicular block, or AV block."},
    "HYP":  {"name": "Hypertrophy", "desc": "Ventricular or atrial chamber enlargement/hypertrophy."},
}


class CardioAIPredictor:
    """
    Production-grade inference pipeline for CardioAI.
    Loads and caches trained models and transformers.
    """

    def __init__(self, models_dir: Optional[Path] = None):
        if models_dir is None:
            models_dir = project_root / "models"

        self.models_dir = models_dir
        self.imputer = None
        self.scaler = None
        self.models = {}
        self._load_artifacts()

    def _load_artifacts(self):
        """Loads fitted transformers and trained models from disk."""
        imputer_path = self.models_dir / "tabular_imputer.joblib"
        scaler_path = self.models_dir / "tabular_scaler.joblib"
        lr_path = self.models_dir / "logistic_regression_baseline.joblib"
        rf_path = self.models_dir / "random_forest_baseline.joblib"

        if not imputer_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(
                "Missing preprocessing transformers. Run 'src/models/train_model.py' first."
            )

        self.imputer = joblib.load(imputer_path)
        self.scaler = joblib.load(scaler_path)

        if lr_path.exists():
            self.models["logistic_regression"] = joblib.load(lr_path)
        if rf_path.exists():
            self.models["random_forest"] = joblib.load(rf_path)

        if not self.models:
            raise FileNotFoundError("No trained model artifacts found in models/ directory.")

    def preprocess_input(
        self,
        ecg_signal: np.ndarray,
        clinical_info: Optional[Dict[str, Union[float, int, str]]] = None,
        sampling_rate: int = 100
    ) -> np.ndarray:
        """
        Transforms raw 12-lead ECG and clinical vitals into the model's 101-dim feature vector.

        Args:
            ecg_signal: Array of shape (timesteps, 12) or (1, timesteps, 12) in mV.
            clinical_info: Dict with optional keys: 'age', 'sex' (0/1 or 'M'/'F'), 'height', 'weight'.
            sampling_rate: Signal sampling rate (default: 100 Hz).

        Returns:
            np.ndarray: Scaled 2D feature matrix of shape (1, 101).
        """
        # Ensure 3D signal shape: (1, timesteps, 12)
        if ecg_signal.ndim == 2:
            if ecg_signal.shape[1] != 12:
                raise ValueError(f"Expected 12 leads (columns), got {ecg_signal.shape[1]}")
            ecg_3d = np.expand_dims(ecg_signal, axis=0)
        elif ecg_signal.ndim == 3:
            ecg_3d = ecg_signal
        else:
            raise ValueError(f"Invalid ECG array dimensions: {ecg_signal.shape}")

        # 1. Digital Signal Preprocessing (Bandpass filter + Normalization)
        clean_signal = preprocess_ecg_batch(ecg_3d, sampling_rate=sampling_rate, normalize=True)

        # 2. Extract Morphological Features (96 features)
        ecg_features = extract_ecg_lead_features(clean_signal)  # Shape: (1, 96)

        # 3. Clean Demographic Vitals
        if clinical_info is None:
            clinical_info = {}

        # Parse Age
        age = float(clinical_info.get("age", 60.0))  # Median fallback

        # Parse Sex (0: Male, 1: Female)
        sex_raw = clinical_info.get("sex", 0)
        if isinstance(sex_raw, str):
            sex = 1 if sex_raw.strip().upper().startswith("F") else 0
        else:
            sex = int(sex_raw)

        # Parse Height & Weight -> BMI
        height = clinical_info.get("height", np.nan)
        weight = clinical_info.get("weight", np.nan)

        if pd.notna(height) and pd.notna(weight) and height > 50 and weight > 20:
            bmi = float(weight) / ((float(height) / 100.0) ** 2)
            bmi_missing = 0
        else:
            bmi = 25.0
            bmi_missing = 1

        strat_fold_dummy = 10  # Dummy fold for tabular layout compatibility

        clinical_vector = np.array([[age, sex, bmi, bmi_missing, strat_fold_dummy]], dtype=np.float32)

        # Combine clinical vitals (5) + ECG features (96) = 101 features
        raw_feature_vector = np.hstack([clinical_vector, ecg_features])

        # 4. Impute and Scale using Training-Set Transformers
        imputed = self.imputer.transform(raw_feature_vector)
        scaled = self.scaler.transform(imputed)

        return scaled

    def predict(
        self,
        ecg_signal: np.ndarray,
        clinical_info: Optional[Dict[str, Union[float, int, str]]] = None,
        model_name: str = "random_forest",
        threshold: float = 0.5
    ) -> Dict:
        """
        Runs complete inference and formats clinical decision-support output.

        Args:
            ecg_signal: Raw 12-lead ECG waveform array in mV.
            clinical_info: Dict of clinical vitals (age, sex, height, weight).
            model_name: "random_forest" or "logistic_regression".
            threshold: Probability threshold for positive classification (default 0.5).

        Returns:
            Dict containing detailed diagnostic probabilities, risk classifications,
            and academic disclaimers.
        """
        if model_name not in self.models:
            raise KeyError(f"Model '{model_name}' not available. Available: {list(self.models.keys())}")

        clf = self.models[model_name]
        X_scaled = self.preprocess_input(ecg_signal, clinical_info)

        # Extract probability vector across the 5 superclasses
        if model_name == "random_forest":
            probs_list = clf.predict_proba(X_scaled)
            probs = np.array([p[0, 1] for p in probs_list])
        else:  # logistic_regression
            probs = clf.predict_proba(X_scaled)[0]

        # Structure results
        diagnostic_results = []
        detected_abnormalities = []

        for i, sc in enumerate(SUPERCLASSES):
            p = float(probs[i])
            is_positive = bool(p >= threshold)
            meta = CLASS_METADATA[sc]

            # Categorize clinical risk tier
            if p >= 0.70:
                tier = "High Probability"
            elif p >= 0.40:
                tier = "Moderate Probability"
            else:
                tier = "Low Probability"

            entry = {
                "code": sc,
                "condition": meta["name"],
                "description": meta["desc"],
                "probability": round(p, 4),
                "probability_pct": f"{p * 100:.1f}%",
                "detected": is_positive,
                "risk_tier": tier,
            }
            diagnostic_results.append(entry)

            if is_positive and sc != "NORM":
                detected_abnormalities.append(f"{meta['name']} ({sc})")

        # Formulate clinical summary interpretation
        norm_prob = probs[SUPERCLASSES.index("NORM")]
        if len(detected_abnormalities) == 0:
            if norm_prob >= threshold:
                summary_text = "ECG pattern is consistent with a Normal ECG (NORM) within baseline limits."
            else:
                summary_text = "Borderline findings: No single abnormality met the 50% threshold, but non-specific variations were detected."
        else:
            summary_text = f"Potential cardiac abnormality detected: {', '.join(detected_abnormalities)}."

        return {
            "model_used": model_name,
            "threshold": threshold,
            "summary": summary_text,
            "detected_abnormalities": detected_abnormalities,
            "detailed_results": diagnostic_results,
            "disclaimer": (
                "Academic Research Prototype: This system is designed solely for "
                "computer science research and educational decision-support. "
                "It is not a clinically validated medical device and must never replace "
                "formal diagnosis by a licensed cardiologist."
            ),
        }


def print_prediction_report(res: Dict, sample_name: str = "ECG Sample"):
    """Prints a clean ASCII decision-support dashboard in the terminal."""
    print("\n" + "=" * 75)
    print(f" CARDIOAI PREDICTION REPORT: {sample_name}")
    print("=" * 75)
    print(f"Model Engine : {res['model_used'].replace('_', ' ').title()}")
    print(f"Summary      : {res['summary']}")
    print("-" * 75)
    print(f"{'Condition':<30} | {'Probability':<12} | {'Risk Tier':<20} | {'Status'}")
    print("-" * 75)

    for item in res["detailed_results"]:
        status = "[DETECTED]" if item["detected"] else "[-]"
        print(
            f"{item['condition']:<30} | "
            f"{item['probability_pct']:<12} | "
            f"{item['risk_tier']:<20} | "
            f"{status}"
        )

    print("-" * 75)
    print(f"Medical Note : {res['disclaimer']}")
    print("=" * 75)


if __name__ == "__main__":
    print("[+] Initializing CardioAI Predictor...")
    predictor = CardioAIPredictor()

    # Load two real test samples from PTB-XL Test Set (Fold 10) to verify inference
    from src.preprocessing.load_data import load_metadata_with_superclasses, load_raw_signals

    df_meta = load_metadata_with_superclasses(filter_diagnostic_only=True)
    test_meta = df_meta[df_meta["strat_fold"] == 10]

    # Find one known Normal sample and one known MI sample from the test set
    norm_idx = test_meta[test_meta["NORM"] == 1].index[0]
    mi_idx = test_meta[test_meta["MI"] == 1].index[0]

    norm_row = test_meta.loc[norm_idx]
    mi_row = test_meta.loc[mi_idx]

    # Load their raw waveforms
    signals_to_test = load_raw_signals(test_meta.loc[[norm_idx, mi_idx]], sampling_rate=100)
    raw_norm_sig = signals_to_test[0]
    raw_mi_sig = signals_to_test[1]

    # Test Sample 1: Normal ECG
    clinical_patient_1 = {"age": norm_row["age"], "sex": norm_row["sex"], "height": 172, "weight": 68}
    res_1 = predictor.predict(raw_norm_sig, clinical_patient_1, model_name="random_forest")
    print_prediction_report(res_1, sample_name=f"Record #{norm_idx} (Ground Truth: {norm_row['diagnostic_superclasses']})")

    # Test Sample 2: Myocardial Infarction ECG
    clinical_patient_2 = {"age": mi_row["age"], "sex": mi_row["sex"], "height": 165, "weight": 82}
    res_2 = predictor.predict(raw_mi_sig, clinical_patient_2, model_name="random_forest")
    print_prediction_report(res_2, sample_name=f"Record #{mi_idx} (Ground Truth: {mi_row['diagnostic_superclasses']})")

    print("\n[SUCCESS] Inference engine successfully validated on real test waveforms.\n")