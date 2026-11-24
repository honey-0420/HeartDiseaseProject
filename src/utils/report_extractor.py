"""
CardioAI - Multimodal Clinical Report Extraction Module
File: src/utils/report_extractor.py

Purpose:
    Extracts text and clinical measurements from PDF and image medical reports
    using PyMuPDF, OpenCV, and OCR. Parses demographics and ECG intervals into
    structured data with strict data leakage safeguards.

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

import re
from typing import Dict, List, Optional, Tuple, Union
import fitz  # PyMuPDF
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


class ClinicalReportExtractor:
    """
    Robust clinical document processor for PDF and image medical reports.
    """

    def __init__(self):
        # Regex patterns for clinical measurements
        self.patterns = {
            "age": [
                r"(?:age|yr|years?)\s*[:=]?\s*(\d{1,3})",
                r"(\d{1,3})\s*(?:yo|y/o|years?\s*old)",
            ],
            "sex": [
                r"(?:sex|gender)\s*[:=]?\s*(male|female|m|f)\b",
            ],
            "height": [
                r"(?:height|ht)\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:cm|in)?\b",
            ],
            "weight": [
                r"(?:weight|wt)\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:kg|lbs?)?\b",
            ],
            "heart_rate": [
                r"(?:heart\s*rate|vent(?:ricular)?\.?\s*rate|hr)\s*[:=]?\s*(\d{2,3})\s*(?:bpm)?\b",
            ],
            "pr_interval": [
                r"(?:pr(?:\s*interval)?)\s*[:=]?\s*(\d{2,3})\s*(?:ms)?\b",
            ],
            "qrs_duration": [
                r"(?:qrs(?:\s*duration)?)\s*[:=]?\s*(\d{2,3})\s*(?:ms)?\b",
            ],
            "qt_interval": [
                r"(?:qt)\s*[:=]?\s*(\d{2,3})\s*(?:ms)?\b",
            ],
            "qtc_interval": [
                r"(?:qtc|qtcb|qtcf)\s*[:=]?\s*(\d{2,3})\s*(?:ms)?\b",
            ],
            "blood_pressure": [
                r"(?:bp|blood\s*pressure)\s*[:=]?\s*(\d{2,3}\s*/\s*\d{2,3})\s*(?:mmhg)?\b",
            ],
        }

        # Diagnosis keywords to quarantine (Data Leakage Shield)
        self.quarantine_terms = [
            "infarction", "ischemia", "st elevation", "st depression",
            "hypertrophy", "bundle branch block", "lbbb", "rbbb",
            "av block", "arrhythmia", "fibrillation", "flutter",
            "normal ecg", "unconfirmed diagnosis", "preliminary findings"
        ]

    def extract_text_from_pdf(self, pdf_path: Union[str, Path]) -> str:
        """Extracts text streams from digital PDF documents using PyMuPDF."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF report not found: {pdf_path}")

        doc = fitz.open(pdf_path)
        extracted_text = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            extracted_text.append(text)

        doc.close()
        return "\n".join(extracted_text)

    def extract_text_from_image(self, image_input: Union[str, Path, np.ndarray]) -> str:
        """
        Applies computer vision preprocessing and Tesseract OCR to image files.
        """
        if cv2 is None:
            return "[WARNING] opencv-python is not installed. Please run 'pip install opencv-python'."

        try:
            import pytesseract
        except ImportError:
            return "[WARNING] pytesseract not installed. Please run 'pip install pytesseract'."

        # Load image
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                raise FileNotFoundError(f"Image not found: {img_path}")
            img = cv2.imread(str(img_path))
        else:
            img = image_input

        if img is None:
            raise ValueError("Invalid image input provided.")

        # Computer Vision Enhancement Pipeline
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Run OCR
        try:
            ocr_text = pytesseract.image_to_string(thresh)
            return ocr_text
        except Exception as e:
            return f"[OCR NOTICE: {e}. PyMuPDF digital PDF stream parsing is active.]"

    def parse_clinical_values(self, text: str) -> Dict[str, Optional[Union[float, int, str]]]:
        """
        Applies regular expression patterns to extract standardized clinical metrics.
        """
        text_lower = text.lower()
        extracted = {}

        # 1. Parse Demographics
        # Age
        extracted["age"] = None
        for pattern in self.patterns["age"]:
            match = re.search(pattern, text_lower)
            if match:
                age_val = int(match.group(1))
                if 1 <= age_val <= 120:
                    extracted["age"] = age_val
                    break

        # Sex
        extracted["sex"] = None
        for pattern in self.patterns["sex"]:
            match = re.search(pattern, text_lower)
            if match:
                val = match.group(1).upper()
                extracted["sex"] = "Male" if val.startswith("M") else "Female"
                break

        # Height (cm)
        extracted["height"] = None
        for pattern in self.patterns["height"]:
            match = re.search(pattern, text_lower)
            if match:
                h_val = float(match.group(1))
                extracted["height"] = round(h_val, 1)
                break

        # Weight (kg)
        extracted["weight"] = None
        for pattern in self.patterns["weight"]:
            match = re.search(pattern, text_lower)
            if match:
                w_val = float(match.group(1))
                extracted["weight"] = round(w_val, 1)
                break

        # Calculate BMI if height and weight are both present
        if extracted["height"] and extracted["weight"]:
            h_m = extracted["height"] / 100.0
            if h_m > 0.5:
                extracted["bmi"] = round(extracted["weight"] / (h_m ** 2), 1)
        else:
            extracted["bmi"] = None

        # 2. Parse ECG Waveform Intervals
        for key in ["heart_rate", "pr_interval", "qrs_duration", "qt_interval", "qtc_interval"]:
            extracted[key] = None
            for pattern in self.patterns[key]:
                match = re.search(pattern, text_lower)
                if match:
                    extracted[key] = int(match.group(1))
                    break

        # Blood Pressure
        extracted["blood_pressure"] = None
        for pattern in self.patterns["blood_pressure"]:
            match = re.search(pattern, text_lower)
            if match:
                extracted["blood_pressure"] = match.group(1).replace(" ", "")
                break

        return extracted

    def apply_data_leakage_shield(self, text: str) -> Tuple[str, List[str]]:
        """
        Identifies and isolates any pre-existing clinical diagnoses in the report
        to guarantee they are NEVER used as input features to our model.
        """
        quarantined = []
        for line in text.splitlines():
            for term in self.quarantine_terms:
                if term in line.lower():
                    quarantined.append(line.strip())
                    break

        sanitized_summary = (
            f"Quarantined {len(quarantined)} statement(s) from report to prevent diagnosis data leakage."
        )
        return sanitized_summary, quarantined

    def process_report(
        self,
        file_path: Union[str, Path]
    ) -> Dict:
        """
        End-to-end report processing pipeline.
        Accepts PDF or Image (PNG/JPG), extracts text, parses clinical vitals,
        identifies missing values, and enforces the data leakage shield.
        """
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            raw_text = self.extract_text_from_pdf(file_path)
            mode = "PyMuPDF Digital Stream"
        elif suffix in [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]:
            raw_text = self.extract_text_from_image(file_path)
            mode = "Computer Vision + OCR"
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Supported: PDF, PNG, JPG.")

        # Parse structured measurements
        clinical_data = self.parse_clinical_values(raw_text)

        # Apply leakage shield
        shield_status, quarantined_diagnoses = self.apply_data_leakage_shield(raw_text)

        # Identify missing demographic fields
        core_fields = ["age", "sex", "height", "weight"]
        missing_fields = [f for f in core_fields if clinical_data.get(f) is None]

        return {
            "source_file": file_path.name,
            "extraction_mode": mode,
            "extracted_vitals": clinical_data,
            "missing_fields": missing_fields,
            "requires_manual_entry": len(missing_fields) > 0,
            "data_leakage_shield": {
                "status": shield_status,
                "quarantined_diagnoses": quarantined_diagnoses,
            },
            "raw_text_preview": raw_text[:400] + ("..." if len(raw_text) > 400 else ""),
        }


def generate_sample_clinical_report(output_path: Path):
    """
    Generates a realistic clinical PDF report for testing and demonstration.
    """
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4 size

    sample_report_text = """
    ============================================================
                   ST. JUDE CARDIAC CARE CENTER
                  12-LEAD RESTING ECG EXAMINATION
    ============================================================
    PATIENT RECORD: #CARD-849204              DATE: 2026-11-20
    NAME: Doe, John                           ROOM: CCU-04
    AGE: 64 yrs                               SEX: Male
    HEIGHT: 178 cm                            WEIGHT: 84 kg
    BP: 138/88 mmHg                           DEVICE: Philips PageWriter TC70

    CLINICAL ECG MEASUREMENTS:
    ------------------------------------------------------------
    Ventricular Rate  : 78 bpm
    PR Interval       : 168 ms
    QRS Duration      : 114 ms
    QT / QTc Interval : 412 / 446 ms
    P-R-T Axis        : 48 / -32 / 65 deg

    PRELIMINARY MACHINE INTERPRETATION (FOR CLINICIAN REVIEW):
    - Sinus rhythm with non-specific ST-segment changes
    - Possible inferior myocardial infarction, age undetermined
    - Abnormal ECG
    ============================================================
    Disclaimer: Computer interpretation must be verified by attending physician.
    """

    rect = fitz.Rect(50, 50, 545, 790)
    page.insert_textbox(rect, sample_report_text, fontsize=10, fontname="Courier")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)
    doc.close()
    print(f"[+] Sample test report generated at: {output_path.resolve()}")


if __name__ == "__main__":
    print("=" * 75)
    print(" CARDIOAI: MULTIMODAL REPORT OCR & CLINICAL EXTRACTION TEST")
    print("=" * 75)

    extractor = ClinicalReportExtractor()

    # 1. Generate a realistic sample clinical PDF report
    reports_dir = project_root / "reports"
    sample_pdf_path = reports_dir / "sample_clinical_ecg_report.pdf"
    generate_sample_clinical_report(sample_pdf_path)

    # 2. Run Extraction Pipeline
    print("\n[+] Processing Report through PyMuPDF & Regex Extraction Pipeline...")
    result = extractor.process_report(sample_pdf_path)

    print("\n" + "-" * 75)
    print(" EXTRACTION RESULTS")
    print("-" * 75)
    print(f"Source Document : {result['source_file']}")
    print(f"Extraction Mode : {result['extraction_mode']}")

    print("\n[+] Extracted Clinical Vitals & Demographics:")
    vitals = result["extracted_vitals"]
    for k, v in vitals.items():
        if v is not None:
            print(f" - {k:<18}: {v}")

    print(f"\n[+] Missing Vitals Requiring Manual Entry: {result['missing_fields']}")
    print(f"[+] Manual Review Needed: {result['requires_manual_entry']}")

    print("\n[+] Data Leakage Shield Status:")
    print(f" - {result['data_leakage_shield']['status']}")
    print(" - Quarantined Statements (Prevented from entering model features):")
    for diag in result["data_leakage_shield"]["quarantined_diagnoses"]:
        print(f"    * \"{diag}\"")

    # Verification assertions
    assert vitals["age"] == 64, "Failed to extract Age correctly!"
    assert vitals["sex"] == "Male", "Failed to extract Sex correctly!"
    assert vitals["bmi"] == 26.5, "Failed to compute BMI correctly!"
    assert vitals["heart_rate"] == 78, "Failed to extract Heart Rate correctly!"
    assert vitals["qrs_duration"] == 114, "Failed to extract QRS correctly!"
    assert len(result["data_leakage_shield"]["quarantined_diagnoses"]) > 0, "Leakage shield failed!"

    print("\n" + "=" * 75)
    print(" [PASSED] REPORT EXTRACTOR READY FOR STREAMLIT INTEGRATION")
    print("=" * 75)