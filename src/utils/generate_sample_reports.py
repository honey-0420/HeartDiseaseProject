"""
CardioAI - Clinical Report Suite Generator
File: src/utils/generate_sample_reports.py
Generates 5 distinct clinical PDF reports matching the 5 PTB-XL superclasses.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import fitz  # PyMuPDF

reports_dir = project_root / "reports"
cases_dir = reports_dir / "patient_cases"
reports_dir.mkdir(parents=True, exist_ok=True)
cases_dir.mkdir(parents=True, exist_ok=True)

PATIENT_CASES = [
    {
        "filename": "Case_1_Myocardial_Infarction_MI.pdf",
        "name": "Harrison, James",
        "age": "64 yrs",
        "sex": "Male",
        "height": "178 cm",
        "weight": "84 kg",
        "bp": "142/90 mmHg",
        "hr": "82 bpm",
        "pr": "172 ms",
        "qrs": "112 ms",
        "qt_qtc": "418 / 452 ms",
        "diagnosis": "- Acute ST-elevation Myocardial Infarction (MI)\n- Reciprocal ST depression in inferior leads\n- Abnormal ECG",
    },
    {
        "filename": "Case_2_Normal_Sinus_Rhythm_NORM.pdf",
        "name": "Sharma, Priya",
        "age": "28 yrs",
        "sex": "Female",
        "height": "165 cm",
        "weight": "58 kg",
        "bp": "116/74 mmHg",
        "hr": "68 bpm",
        "pr": "148 ms",
        "qrs": "88 ms",
        "qt_qtc": "382 / 404 ms",
        "diagnosis": "- Normal Sinus Rhythm\n- Normal electrical axis and baseline intervals\n- No diagnostic abnormality (NORM)",
    },
    {
        "filename": "Case_3_Conduction_Disturbance_CD.pdf",
        "name": "O'Connor, Robert",
        "age": "72 yrs",
        "sex": "Male",
        "height": "172 cm",
        "weight": "79 kg",
        "bp": "136/82 mmHg",
        "hr": "74 bpm",
        "pr": "210 ms",
        "qrs": "142 ms",
        "qt_qtc": "436 / 468 ms",
        "diagnosis": "- Conduction Disturbance (CD)\n- Complete Left Bundle Branch Block (LBBB)\n- Prolonged PR interval (1st-degree AV block)",
    },
    {
        "filename": "Case_4_ST_T_Changes_STTC.pdf",
        "name": "Venkatesh, Lakshmi",
        "age": "58 yrs",
        "sex": "Female",
        "height": "158 cm",
        "weight": "67 kg",
        "bp": "148/94 mmHg",
        "hr": "86 bpm",
        "pr": "160 ms",
        "qrs": "94 ms",
        "qt_qtc": "408 / 442 ms",
        "diagnosis": "- ST-segment and T-wave changes (STTC)\n- Non-specific lateral T-wave inversions (V5-V6)\n- Suspected subendocardial ischemia",
    },
    {
        "filename": "Case_5_Ventricular_Hypertrophy_HYP.pdf",
        "name": "Dubois, Henri",
        "age": "66 yrs",
        "sex": "Male",
        "height": "182 cm",
        "weight": "96 kg",
        "bp": "162/102 mmHg",
        "hr": "76 bpm",
        "pr": "178 ms",
        "qrs": "108 ms",
        "qt_qtc": "426 / 458 ms",
        "diagnosis": "- Left Ventricular Hypertrophy (HYP) by Sokolow-Lyon voltage criteria\n- Left ventricular strain pattern\n- Secondary to chronic arterial hypertension",
    },
]

for case in PATIENT_CASES:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    text = f"""============================================================
           CARDIOVASCULAR DIAGNOSTIC EXAMINATION
              12-LEAD RESTING ECG CLINICAL REPORT
============================================================
PATIENT RECORD: #CARD-{hash(case['name']) % 900000 + 100000}       DATE: 2026-11-26
PATIENT NAME  : {case['name']}
AGE           : {case['age']}                          SEX: {case['sex']}
HEIGHT        : {case['height']}                       WEIGHT: {case['weight']}
BLOOD PRESSURE: {case['bp']}               DEVICE: Philips PageWriter TC70

MEASURED ECG INTERVALS:
------------------------------------------------------------
Ventricular Rate  : {case['hr']}
PR Interval       : {case['pr']}
QRS Duration      : {case['qrs']}
QT / QTc Interval : {case['qt_qtc']}

PRELIMINARY MACHINE INTERPRETATION (CLINICIAN VERIFICATION REQUIRED):
{case['diagnosis']}
============================================================
Academic Prototype: Computer interpretation must be confirmed by attending cardiologist.
"""

    rect = fitz.Rect(50, 50, 545, 790)
    page.insert_textbox(rect, text, fontsize=9.5, fontname="Courier")

    out_file = reports_dir / case["filename"]
    out_file_cases = cases_dir / case["filename"]
    doc.save(out_file)
    doc.save(out_file_cases)
    doc.close()
    print(f"[+] Generated: reports/{out_file.name} & reports/patient_cases/{out_file.name}")

print("\n[SUCCESS] Generated 5 distinct clinical patient reports directly in reports/ and reports/patient_cases/")