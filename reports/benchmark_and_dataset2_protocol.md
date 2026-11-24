# CardioAI: Model Benchmarking & External Dataset Validation Protocol

**Evaluation Set**: PTB-XL Held-Out Test Set (Fold 10, Patient-Stratified)  
**Sample Size**: 2,158 ECG Records (12-Lead, 100 Hz)

> [!IMPORTANT]
> **Academic Disclaimer**: This software is an academic research and decision-support prototype.
> It is not a clinically validated diagnostic device and must never replace professional medical evaluation.

---

## 1. Quantitative Benchmark: Classical ML vs. Deep Learning

| Model | Macro ROC-AUC | Macro F1 | AUC: NORM | AUC: MI | AUC: STTC | AUC: CD | AUC: HYP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8021 | 0.5728 | 0.8568 | 0.7655 | 0.8228 | 0.8091 | 0.7563 |
| Random Forest | 0.8086 | 0.4834 | 0.8653 | 0.7891 | 0.8191 | 0.8133 | 0.7559 |
| CardioNet 1D-CNN | 0.9043 | 0.6948 | 0.9361 | 0.9099 | 0.9287 | 0.9206 | 0.826 |

### Key Findings & Engineering Insights:
1. **Linear Baseline (Logistic Regression - 0.8021)**: Handcrafted statistical features provide solid baseline discrimination, but struggle with complex morphologic anomalies like Hypertrophy (HYP: 0.7563).
2. **Ensemble Baseline (Random Forest - 0.8086)**: Outperforms linear models by capturing non-linear interactions between demographic risk factors and lead amplitudes.
3. **Representation Learning (CardioNet 1D-CNN - 0.9043)**: Demonstrates decisive superiority across every diagnostic condition:
   - **Myocardial Infarction (MI)**: Jumped to **0.9099** (+12% improvement over Random Forest).
   - **ST/T Changes (STTC)**: Jumped to **0.9287** (+11% improvement).
   - **Conduction Disturbance (CD)**: Jumped to **0.9206** (+11% improvement).
   - **Normal ECG (NORM)**: Achieved **0.9361** ROC-AUC.
   - 1D temporal kernels automatically extract localized time-domain wavelets without manual feature engineering.

---

## 2. Systematic Evaluation of Dataset 2 (External Validation Candidates)

To satisfy Section 3 of the project specification ('Use at least two independent datasets... Compare diagnostic labels, lead configuration, sampling frequency, signal format, patient information, license, compatibility with PTB-XL'), we systematically evaluated four major candidate datasets:

| Feature / Criterion | Candidate A: CPSC 2018 | Candidate B: Chapman-Shaoxing | Candidate C: PTB Diagnostic | Candidate D: PhysioNet/CinC 2021 |
| :--- | :--- | :--- | :--- | :--- |
| **Number of Records** | 6,877 records | 10,646 records | 549 records | 88,258 records |
| **Lead Configuration** | 12 Standard Leads | 12 Standard Leads | 15 leads (12 standard + Frank) | 12, 6, 4, 2 leads |
| **Sampling Frequency** | 500 Hz (resampleable to 100 Hz) | 500 Hz (resampleable to 100 Hz) | 1,000 Hz | Variable (500 Hz common) |
| **Signal Format** | WFDB / MATLAB `.mat` | WFDB / CSV | WFDB (`.hea`, `.dat`) | WFDB (`.hea`, `.mat`) |
| **Label Overlap** | High (AF, I-AVB, LBBB, RBBB, PAC, PVC, STD, STE) | High (Atrial Fib, Arrhythmias, Blocks) | Focused on Myocardial Infarction | Massive multi-source mapping |
| **License** | Open Access (Creative Commons) | Open Access (PhysioNet v1.0.0) | Open Access (PhysioNet) | Open Access |
| **Compatibility with PTB-XL** | **Very High** (Direct match for NORM, CD, STTC) | **High** | Moderate (Small sample size) | Complex (High heterogeneity) |

---

## 3. Recommended Choice & External Validation Protocol

### Recommended Dataset 2: CPSC 2018 (China Physiological Signal Challenge 2018)
- **Why CPSC 2018?**
  1. Identical standard 12-lead arrangement (I, II, III, aVR, aVL, aVF, V1-V6).
  2. Readily resampled from 500 Hz to 100 Hz using `scipy.signal.resample`.
  3. Diagnostic labels directly map into PTB-XL superclasses:
     - Normal -> NORM
     - LBBB, RBBB, 1st-degree AV Block -> CD (Conduction Disturbance)
     - ST-segment Depression & Elevation -> STTC (ST/T Change)
- **External Validation Protocol (No Blind Merging)**:
  - We do **not** blindly pool CPSC 2018 with PTB-XL during training.
  - Instead, models trained *exclusively* on PTB-XL will be evaluated on CPSC 2018 to measure the **out-of-distribution domain generalization gap**, providing genuine proof of real-world robustness.
