# CardioAI: Baseline Model Evaluation Report

**Dataset**: PTB-XL (PhysioNet v1.0.3)
**Evaluation Partition**: Fold 10 (Strictly Held-Out Patient-Stratified Test Set)
**Test Sample Count**: 2,158 ECG records

> [!IMPORTANT]
> **Academic Research Prototype**: This system is developed for academic research
> and decision-support purposes. It is NOT a medically certified diagnostic device.

---

## 1. Overall Model Performance Summary

| Model | Macro ROC-AUC | Macro F1-Score | Macro Precision | Macro Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8021** | 0.5728 | 0.4934 | 0.7090 |
| **Random Forest** | **0.8086** | 0.4834 | 0.6064 | 0.4403 |

---

## 2. Per-Class Detailed Performance Breakdown

### Logistic Regression - Per-Class Metrics

| Class Code | Condition Name | Test Positives | ROC-AUC | Precision | Recall (Sens.) | F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `NORM` | Normal ECG (NORM) | 963 | **0.8568** | 0.7274 | 0.8204 | 0.7711 |
| `MI` | Myocardial Infarction (MI) | 550 | **0.7655** | 0.4498 | 0.6927 | 0.5455 |
| `STTC` | ST/T Change (STTC) | 521 | **0.8228** | 0.4883 | 0.7217 | 0.5825 |
| `CD` | Conduction Disturbance (CD) | 496 | **0.8091** | 0.5473 | 0.6653 | 0.6005 |
| `HYP` | Hypertrophy (HYP) | 262 | **0.7563** | 0.2541 | 0.6450 | 0.3646 |

### Random Forest - Per-Class Metrics

| Class Code | Condition Name | Test Positives | ROC-AUC | Precision | Recall (Sens.) | F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `NORM` | Normal ECG (NORM) | 963 | **0.8653** | 0.8975 | 0.2638 | 0.4077 |
| `MI` | Myocardial Infarction (MI) | 550 | **0.7891** | 0.5835 | 0.4509 | 0.5087 |
| `STTC` | ST/T Change (STTC) | 521 | **0.8191** | 0.5289 | 0.6507 | 0.5835 |
| `CD` | Conduction Disturbance (CD) | 496 | **0.8133** | 0.6545 | 0.5766 | 0.6131 |
| `HYP` | Hypertrophy (HYP) | 262 | **0.7559** | 0.3676 | 0.2595 | 0.3043 |

---

## 3. Analysis & Key Takeaways for Month 2

- **Normal ECG (`NORM`) & Myocardial Infarction (`MI`)**: Strong baseline separation achieved via tabular morphological features.
- **Conduction Disturbance (`CD`)**: High recall due to wide QRS duration features (captured via Kurtosis and RMS metrics).
- **ST/T Changes (`STTC`) & Hypertrophy (`HYP`)**: Lower relative F1 score in tabular models, highlighting the need for raw waveform spatial-temporal feature extraction using **1D Convolutional Neural Networks (1D-CNN)** in Month 2.
- **Zero Leakage**: Guaranteed patient separation through PTB-XL stratified fold protocol.