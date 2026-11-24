"""
CardioAI - Multimodal Cardiac Abnormality Classification System
File: app/main.py

Purpose:
    Interactive Streamlit web application providing dual-mode input (PDF/Image
    report OCR + 12-lead ECG signals), real-time deep learning abnormality
    classification, interactive waveform visualization, and downloadable reports.
    Optimized for zero external network calls and native macOS dark/light mode.

Academic Disclaimer:
    This software is an academic research and decision-support prototype.
    It is not a clinically validated diagnostic device and must never replace
    professional medical evaluation.
"""

import sys
from pathlib import Path

# --- Ensure Project Root is in sys.path ---
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
# ------------------------------------------

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch

from src.preprocessing.load_data import SUPERCLASSES, STANDARD_LEADS
from src.preprocessing.ecg_processing import preprocess_ecg_batch
from src.models.predict import CardioAIPredictor, CLASS_METADATA
from src.models.deep_learning_cnn import CardioNet1D
from src.utils.report_extractor import ClinicalReportExtractor


# ------------------------------------------------------------------------------
# Page Configuration
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="CardioAI | Cardiac Abnormality Classification",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------------------
# Cached Resource Loaders
# ------------------------------------------------------------------------------
@st.cache_resource
def load_predictor():
    return CardioAIPredictor()


@st.cache_resource
def load_deep_learning_model():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_path = project_root / "models" / "cardionet_1dcnn_best.pt"
    if not model_path.exists():
        return None, device

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = CardioNet1D(num_classes=5, in_channels=12).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device


@st.cache_resource
def load_report_extractor():
    return ClinicalReportExtractor()


@st.cache_data
def load_sample_signals():
    sig_path = project_root / "data" / "processed" / "preprocessed_signals_100hz.npy"
    tab_path = project_root / "data" / "processed" / "tabular_features.npz"

    if not sig_path.exists() or not tab_path.exists():
        return None

    signals = np.load(sig_path)
    with np.load(tab_path, allow_pickle=True) as tab_data:
        strat_fold = tab_data["strat_fold"]
        y = tab_data["y"]
        test_idx = np.where(strat_fold == 10)[0]
        norm_idx = test_idx[np.where(y[test_idx, 0] == 1)[0][0]]
        mi_idx = test_idx[np.where(y[test_idx, 1] == 1)[0][0]]

    return {
        "Normal ECG (NORM)": signals[norm_idx],
        "Myocardial Infarction (MI)": signals[mi_idx],
    }


# ------------------------------------------------------------------------------
# Sidebar Navigation (100% Local, Zero External URLs)
# ------------------------------------------------------------------------------
with st.sidebar:
    st.title("🫀 CardioAI")
    st.caption("AI-Powered Cardiac Abnormality Classification")
    st.markdown("---")

    nav_selection = st.radio(
        "Navigation",
        [
            "🏠 Clinical Overview",
            "📑 Report OCR & Extraction",
            "💓 12-Lead ECG Classification",
            "📊 Model Benchmarks",
            "ℹ️ Academic Disclaimer",
        ]
    )

    st.markdown("---")
    st.subheader("System Info")
    device_status = "Apple Silicon MPS (GPU)" if torch.backends.mps.is_available() else "CPU Mode"
    st.success(f"Compute: {device_status}")
    st.info("Dataset: PTB-XL (12-Lead)")


# ------------------------------------------------------------------------------
# Page 1: Clinical Overview
# ------------------------------------------------------------------------------
if nav_selection == "🏠 Clinical Overview":
    st.title("🫀 CardioAI: Clinical Decision-Support System")
    st.subheader("Multimodal 12-Lead ECG Waveform Interpretation & Medical Report Analysis")

    st.warning("⚠️ **Academic Prototype Notice**: CardioAI is developed exclusively as an academic research and decision-support prototype. It is NOT a medically certified diagnostic device and does not replace professional clinical evaluation.")

    col1, col2 = st.columns([3, 2])

    with col1:
        st.markdown("### 🎯 System Purpose & Engineering Highlights")
        st.write("""
        **CardioAI** bridges classical cardiology and modern deep learning by providing:
        - **12-Lead Waveform Representation Learning**: End-to-end temporal 1D-CNN (**CardioNet-1D**, **0.9043 ROC-AUC**) analyzing voltage channels across all 12 standard leads.
        - **Document Ingestion (OCR)**: Fast parsing of patient vitals (`Age`, `Sex`, `BMI`) and intervals from PDF reports with a strict **Data Leakage Shield**.
        - **Multilabel Abnormality Classification**: Simultaneously predicting the 5 standardized SCP-ECG diagnostic superclasses.
        """)

        st.markdown("### 🫀 Diagnostic Superclasses")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("- **`NORM`**: Normal ECG within baseline limits.")
            st.markdown("- **`MI`**: Myocardial Infarction (Heart Attack / Ischemia).")
            st.markdown("- **`STTC`**: ST-segment & T-wave Changes.")
        with c2:
            st.markdown("- **`CD`**: Conduction Disturbance (Bundle Branch Blocks).")
            st.markdown("- **`HYP`**: Hypertrophy (Chamber Enlargement).")

    with col2:
        st.markdown("### 🚀 Quick Start Guide")
        st.info("""
        1. **📑 Report OCR Tab**:
           Upload a report or click **Load Sample Report** to test demographic parsing.
        2. **💓 ECG Classification Tab**:
           Select an ECG waveform preset, inspect the 12 leads, and generate real-time AI risk scores.
        3. **📊 Model Benchmarks Tab**:
           Review quantitative comparison metrics across Logistic Regression, Random Forest, and 1D-CNN.
        """)


# ------------------------------------------------------------------------------
# Page 2: Report OCR & Extraction
# ------------------------------------------------------------------------------
elif nav_selection == "📑 Report OCR & Extraction":
    st.title("📑 Clinical Report Ingestion & OCR Extraction")
    st.subheader("Extract patient vitals from PDF/Image reports with Data Leakage Shield")

    extractor = load_report_extractor()

    c_upload, c_sample = st.columns([3, 1])
    with c_upload:
        uploaded_file = st.file_uploader("Upload Medical Report (PDF, PNG, JPG)", type=["pdf", "png", "jpg", "jpeg"])
    with c_sample:
        st.write("")
        st.write("")
        use_sample = st.button("📄 Load Sample Report")

    report_to_process = None
    if uploaded_file is not None:
        temp_dir = project_root / "data" / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / uploaded_file.name
        temp_path.write_bytes(uploaded_file.getbuffer())
        report_to_process = temp_path
    elif use_sample:
        sample_path = project_root / "reports" / "sample_clinical_ecg_report.pdf"
        if sample_path.exists():
            report_to_process = sample_path
        else:
            st.warning("Sample report not found. Run 'python src/utils/report_extractor.py' first.")

    if report_to_process:
        with st.spinner("Analyzing document with PyMuPDF & Regex parser..."):
            extracted_data = extractor.process_report(report_to_process)

        st.success(f"Processed: **{extracted_data['source_file']}** ({extracted_data['extraction_mode']})")

        col_dem, col_intervals = st.columns(2)

        with col_dem:
            st.subheader("👤 Patient Demographics")
            vitals = extracted_data["extracted_vitals"]

            age_val = st.number_input("Age (years)", value=int(vitals.get("age") or 60), min_value=1, max_value=120)
            sex_options = ["Male", "Female"]
            default_sex_idx = 0 if vitals.get("sex") == "Male" else 1
            sex_val = st.selectbox("Sex", sex_options, index=default_sex_idx)

            height_val = st.number_input("Height (cm)", value=float(vitals.get("height") or 175.0), min_value=50.0, max_value=250.0)
            weight_val = st.number_input("Weight (kg)", value=float(vitals.get("weight") or 75.0), min_value=20.0, max_value=250.0)

            calc_bmi = round(weight_val / ((height_val / 100.0) ** 2), 1)
            st.metric("Computed BMI", f"{calc_bmi} kg/m²")

        with col_intervals:
            st.subheader("⏱️ Machine ECG Intervals")
            st.write(f"- **Heart Rate**: `{vitals.get('heart_rate') or 'N/A'}` bpm")
            st.write(f"- **PR Interval**: `{vitals.get('pr_interval') or 'N/A'}` ms")
            st.write(f"- **QRS Duration**: `{vitals.get('qrs_duration') or 'N/A'}` ms")
            st.write(f"- **QT / QTc**: `{vitals.get('qt_interval') or 'N/A'}` / `{vitals.get('qtc_interval') or 'N/A'}` ms")
            st.write(f"- **Blood Pressure**: `{vitals.get('blood_pressure') or 'N/A'}` mmHg")

            st.markdown("---")
            st.subheader("🛡️ Data Leakage Shield")
            shield = extracted_data["data_leakage_shield"]
            st.info(shield["status"])
            if shield["quarantined_diagnoses"]:
                with st.expander("View Quarantined Diagnostic Statements"):
                    for q in shield["quarantined_diagnoses"]:
                        st.write(f"🚫 *\"{q}\"*")

        st.session_state["clinical_info"] = {
            "age": age_val,
            "sex": 0 if sex_val == "Male" else 1,
            "height": height_val,
            "weight": weight_val,
            "bmi": calc_bmi,
        }
        st.success("✅ Vitals saved to session! Navigate to '💓 12-Lead ECG Classification' tab to test inference.")


# ------------------------------------------------------------------------------
# Page 3: 12-Lead ECG Classification
# ------------------------------------------------------------------------------
elif nav_selection == "💓 12-Lead ECG Classification":
    st.title("💓 12-Lead ECG Abnormality Classification")
    st.subheader("Deep Learning Temporal Feature Extraction across all 12 Standard Leads")

    predictor = load_predictor()
    cnn_model, device = load_deep_learning_model()
    sample_signals_dict = load_sample_signals()

    col_ctrl, col_info = st.columns([2, 1])

    with col_ctrl:
        st.subheader("1. Select ECG Input")
        signal_source = st.selectbox(
            "Choose ECG Waveform Source",
            ["Preset: Myocardial Infarction Case (MI)", "Preset: Normal ECG Case (NORM)"]
        )

        selected_key = "Myocardial Infarction (MI)" if "Myocardial" in signal_source else "Normal ECG (NORM)"
        if sample_signals_dict and selected_key in sample_signals_dict:
            raw_ecg = sample_signals_dict[selected_key]
        else:
            raw_ecg = np.zeros((1000, 12), dtype=np.float32)

        model_choice = st.selectbox(
            "Classification Architecture",
            ["CardioNet 1D-CNN (Deep Learning - Best)", "Random Forest (Ensemble)", "Logistic Regression (Linear)"]
        )

    with col_info:
        st.subheader("2. Patient Context")
        clinical_info = st.session_state.get("clinical_info", {"age": 64, "sex": 0, "height": 178, "weight": 84, "bmi": 26.5})
        st.write(f"- **Age**: `{clinical_info['age']}` years")
        st.write(f"- **Sex**: `{'Male' if clinical_info['sex'] == 0 else 'Female'}`")
        st.write(f"- **BMI**: `{clinical_info.get('bmi', 25.0)}` kg/m²")

    st.markdown("---")
    st.subheader("3. 12-Lead Waveform Inspection (Key Leads: II, V1, V5)")

    fig, axes = plt.subplots(3, 1, figsize=(14, 5), sharex=True)
    time_sec = np.arange(1000) / 100.0

    axes[0].plot(time_sec, raw_ecg[:, 1], color="#1976d2", linewidth=1.2)
    axes[0].set_ylabel("Lead II (mV)")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(time_sec, raw_ecg[:, 6], color="#d32f2f", linewidth=1.2)
    axes[1].set_ylabel("Lead V1 (mV)")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].plot(time_sec, raw_ecg[:, 10], color="#388e3c", linewidth=1.2)
    axes[2].set_ylabel("Lead V5 (mV)")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    if st.button("🩺 Run Cardiac Abnormality Classification", type="primary"):
        with st.spinner("Running inference through neural network..."):
            if "1D-CNN" in model_choice and cnn_model is not None:
                input_tensor = torch.from_numpy(raw_ecg.transpose(1, 0)).unsqueeze(0).float().to(device)
                with torch.no_grad():
                    logits = cnn_model(input_tensor)
                    probs = torch.sigmoid(logits).cpu().numpy()[0]

                diagnostic_results = []
                detected = []
                for i, sc in enumerate(SUPERCLASSES):
                    p = float(probs[i])
                    meta = CLASS_METADATA[sc]
                    diagnostic_results.append({
                        "code": sc,
                        "condition": meta["name"],
                        "probability": p,
                        "detected": p >= 0.5,
                        "risk_tier": "High Probability" if p >= 0.7 else ("Moderate Probability" if p >= 0.4 else "Low Probability"),
                    })
                    if p >= 0.5 and sc != "NORM":
                        detected.append(meta["name"])

                summary = f"Detected: {', '.join(detected)}" if detected else "Normal ECG pattern within baseline limits."
                result = {
                    "model_used": "CardioNet 1D-CNN (PyTorch MPS)",
                    "summary": summary,
                    "detailed_results": diagnostic_results,
                }
            else:
                model_key = "random_forest" if "Random Forest" in model_choice else "logistic_regression"
                result = predictor.predict(raw_ecg, clinical_info, model_name=model_key)

        st.markdown("### 📋 Classification Results & Risk Tiers")
        st.markdown(f"**Interpretation**: `{result['summary']}`")

        cols = st.columns(5)
        for idx, item in enumerate(result["detailed_results"]):
            with cols[idx]:
                prob_pct = item["probability"] * 100
                st.metric(label=item["code"], value=f"{prob_pct:.1f}%")

                if item["detected"]:
                    st.error(f"⚠️ {item['risk_tier']}")
                elif prob_pct >= 40:
                    st.warning(f"⚡ {item['risk_tier']}")
                else:
                    st.success(f"✓ {item['risk_tier']}")

                st.caption(item["condition"])

        st.markdown("---")
        report_text = f"""============================================================
CARDIOAI CLINICAL DECISION-SUPPORT REPORT (ACADEMIC PROTOTYPE)
============================================================
Timestamp      : {time.strftime('%Y-%m-%d %H:%M:%S')}
Model Engine   : {result['model_used']}
Summary        : {result['summary']}
------------------------------------------------------------
DIAGNOSTIC ABNORMALITY PROBABILITIES:
"""
        for item in result["detailed_results"]:
            report_text += f" - {item['code']} ({item['condition']}): {item['probability']*100:.1f}% [{item['risk_tier']}]\n"

        report_text += f"""------------------------------------------------------------
PATIENT VITALS:
 - Age: {clinical_info['age']} yrs | Sex: {'Male' if clinical_info['sex'] == 0 else 'Female'} | BMI: {clinical_info.get('bmi', 25.0)}
============================================================
DISCLAIMER: Academic Research Prototype. Must not replace
clinical evaluation by a licensed physician.
"""
        st.download_button(
            label="📥 Download Clinical Analysis Summary (.txt)",
            data=report_text,
            file_name="cardioai_analysis_report.txt",
            mime="text/plain"
        )


# ------------------------------------------------------------------------------
# Page 4: Model Benchmarks
# ------------------------------------------------------------------------------
elif nav_selection == "📊 Model Benchmarks":
    st.title("📊 Model Benchmarks & Validation Results")
    st.subheader("Evaluation on PTB-XL Held-Out Test Set (Fold 10: 2,158 ECG Records)")

    benchmark_chart = project_root / "figures" / "model_benchmark_comparison.png"
    if benchmark_chart.exists():
        st.image(str(benchmark_chart), caption="Classical ML vs. Deep Learning ROC-AUC across all Superclasses")

    st.markdown("### 🏆 Quantitative Benchmark Table")
    benchmark_data = {
        "Model": ["Logistic Regression (Linear)", "Random Forest (Ensemble)", "CardioNet 1D-CNN (Deep Learning)"],
        "Macro ROC-AUC": [0.8021, 0.8086, 0.9043],
        "Macro F1": [0.5728, 0.4834, 0.6948],
        "AUC: NORM": [0.8568, 0.8653, 0.9361],
        "AUC: MI": [0.7655, 0.7891, 0.9099],
        "AUC: STTC": [0.8228, 0.8191, 0.9287],
        "AUC: CD": [0.8091, 0.8133, 0.9206],
        "AUC: HYP": [0.7563, 0.7559, 0.8260],
    }
    st.table(pd.DataFrame(benchmark_data))

    st.markdown("### 🔍 Key Engineering Insights")
    st.markdown("""
    - **Deep Learning Decisive Advantage**: CardioNet 1D-CNN achieves a **+10% absolute gain in Macro ROC-AUC (0.9043 vs. 0.8086)** over Random Forest.
    - **Ischemia (`MI`) & ST/T Changes (`STTC`)**: The 1D-CNN jumped to **0.9099 (+12%)** on Myocardial Infarction and **0.9287 (+11%)** on ST/T segment changes.
    - **Hardware Acceleration**: The 1D-CNN trained at **3.8 seconds per epoch** on Apple Silicon M5 using Metal Performance Shaders (MPS).
    """)


# ------------------------------------------------------------------------------
# Page 5: Academic Disclaimer
# ------------------------------------------------------------------------------
elif nav_selection == "ℹ️ Academic Disclaimer":
    st.title("ℹ️ Academic Integrity & Ethical Disclaimer")

    st.markdown("""
    ### 📜 Research Scope & Intent
    This software is developed as part of a **B.Tech Computer Science Engineering with Artificial Intelligence** degree.
    It is intended strictly as an educational and technical exploration of:
    - Digital signal processing (zero-phase Butterworth filtering).
    - Multilabel time-series representation learning with 1D-CNNs.
    - Document understanding and OCR feature extraction.

    ### ⚠️ Medical Disclaimer
    1. **Not a Medical Device**: CardioAI has not been evaluated or certified by the FDA, CE, CDSCO, or any medical regulatory authority.
    2. **Decision Support Only**: It is designed to assist clinical researchers, not to make independent diagnostic determinations.
    3. **Cardiologist Primacy**: Any diagnostic finding must always be confirmed by a licensed medical practitioner.
    4. **Zero Data Leakage**: Clinical diagnoses present on uploaded reports are strictly quarantined by the system's Data Leakage Shield and never fed as input features into predictive models.
    """)