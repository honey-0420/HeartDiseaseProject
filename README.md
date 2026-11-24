# CardioAI: Multimodal Cardiac Abnormality Classification System

[![Python 3.14](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![PyTorch MPS](https://img.shields.io/badge/PyTorch-Apple%20Silicon%20MPS-orange.svg)](https://pytorch.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Interactive%20UI-red.svg)](https://streamlit.io/)
[![License: Academic](https://img.shields.io/badge/License-Academic%20Research-green.svg)](#disclaimer)

> **B.Tech Computer Science Engineering with Artificial Intelligence Capstone Project**  
> An advanced academic Machine Learning and Deep Learning system for multimodal 12-lead ECG waveform interpretation, clinical document OCR, and cardiac abnormality classification.

---

## 🫀 Project Overview

**CardioAI** addresses the clinical need for rapid, multimodal cardiac risk triage by combining:
1. **12-Lead Continuous Waveform Representation Learning**: End-to-end temporal 1D Convolutional Neural Network (**CardioNet-1D**, **0.9043 Macro ROC-AUC**) directly analyzing voltage channels across all 12 standard clinical leads (`I, II, III, aVR, aVL, aVF, V1-V6`).
2. **Clinical Document Ingestion (OCR)**: Automated extraction of patient demographics (`Age`, `Sex`, `BMI`) and intervals from PDF and image medical reports with an integrated **Data Leakage Shield**.
3. **Multilabel Diagnostic Classification**: Predicting 5 standardized SCP-ECG diagnostic superclasses simultaneously rather than a generic binary diagnosis.

---

## 🎯 Target Diagnostic Superclasses (PTB-XL)

- **`NORM`**: Normal ECG within standard limits.
- **`MI`**: Myocardial Infarction (Ischemia / Necrosis).
- **`STTC`**: ST-segment & T-wave Changes (Repolarization abnormalities).
- **`CD`**: Conduction Disturbance (Bundle Branch Blocks, AV Blocks).
- **`HYP`**: Hypertrophy (Chamber Enlargement).

---

## 📊 Quantitative Benchmark Results (Held-Out Test Set Fold 10)

| Model Architecture | Input Representation | Macro ROC-AUC | Macro F1-Score | AUC: NORM | AUC: MI | AUC: STTC | AUC: CD | AUC: HYP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 101 Handcrafted Features | 0.8021 | 0.5728 | 0.8568 | 0.7655 | 0.8228 | 0.8091 | 0.7563 |
| **Random Forest** | 101 Handcrafted Features | 0.8086 | 0.4834 | 0.8653 | 0.7891 | 0.8191 | 0.8133 | 0.7559 |
| **CardioNet 1D-CNN** | **Raw 12-Lead Waveforms** | **0.9043** | **0.6948** | **0.9361** | **0.9099** | **0.9287** | **0.9206** | **0.8260** |

*Hardware: Apple Silicon M5 GPU acceleration via Metal Performance Shaders (MPS) achieving 3.8s/epoch.*

---

## 🚀 How to Run

```bash
# 1. Activate virtual environment
source venv/bin/activate

# 2. Launch the Streamlit Web Application
streamlit run app/main.py
```

---

## ⚠️ Academic & Medical Disclaimer
This software is an academic research and decision-support prototype developed for educational purposes. It is **not** a clinically validated diagnostic device, has not received regulatory clearance, and must never replace evaluation by a licensed cardiologist.