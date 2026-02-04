# # Aadhar_Ocr_Service.py

import easyocr
import cv2
import numpy as np
import requests
import json
import re
from datetime import datetime
from typing import Dict, Any, Union
import os

# Boilerplate lines to ignore
AADHAAR_COMMON_LINES = [
    "GOVERNMENT OF INDIA", "Government of India",
    "INDIA", "आधार", "मेरी पहचान", "MERA AADHAAR",
    "CARD", "आधार कार्ड", "Aadhaar", "UIDAI"
]

# Words indicating labels or relations (to filter out)
AADHAAR_RELATION_WORDS = ["mother", "father", "address", "year", "birth", "name", "dob", "sex", "gender"]

reader = easyocr.Reader(['en'], gpu=False)

def extract_text_front(image: Union[str, bytes, bytearray]) -> str:
    if isinstance(image, (str, os.PathLike)):
        with open(image, "rb") as f:
            image_bytes = f.read()
    else:
        image_bytes = bytes(image)
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to load image")
    lines = reader.readtext(img, detail=0, paragraph=False)
    print("lines", lines)
    return "\n".join(lines)

def cleanup_line(line: str) -> str:
    # Keep slashes, hyphens, digits, letters, spaces
    line = re.sub(r"[^A-Za-z0-9\s:/\-.]", " ", line)
    line = re.sub(r"\s+", " ", line)
    return line.strip()

def filter_lines(lines: [str]) -> [str]:
    filtered = []
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        low = s.lower()
        # Skip boilerplate
        if any(common.lower() in low for common in AADHAAR_COMMON_LINES):
            continue
        # Skip lines with label words (likely not actual name)
        if any(rel in low for rel in AADHAAR_RELATION_WORDS):
            continue
        # Skip if too noisy (many non-alphanumeric)
        non_alph = sum(1 for c in s if not (c.isalnum() or c.isspace() or c in "/-:."))
        if non_alph > len(s) * 0.4:
            continue
        filtered.append(cleanup_line(s))
    return filtered

def sanitize_aadhaar_no(aadhaar_str: str) -> str:
    if not aadhaar_str:
        return ""
    return re.sub(r"\D", "", aadhaar_str)

def extract_dob_from_lines(lines: [str]) -> str:
    dob_pattern = re.compile(r"(\d{2})[\/\-\.\s](\d{2})[\/\-\.\s](\d{4})")
    # First, prefer lines containing “dob” or “doB” etc.
    for line in lines:
        low = line.lower()
        if "dob" in low or "birth" in low:
            m = dob_pattern.search(line)
            if m:
                dd, mm, yyyy = m.groups()
                d, mo = int(dd), int(mm)
                if 1 <= d <= 31 and 1 <= mo <= 12:
                    return f"{dd}/{mm}/{yyyy}"
    # Fallback: any line
    for line in lines:
        m = dob_pattern.search(line)
        if m:
            dd, mm, yyyy = m.groups()
            d, mo = int(dd), int(mm)
            if 1 <= d <= 31 and 1 <= mo <= 12:
                return f"{dd}/{mm}/{yyyy}"
    return ""

def fallback_name_from_lines(lines: [str]) -> str:
    candidates = []
    for idx, line in enumerate(lines):
        # Only letters and spaces
        if re.search(r"[^A-Za-z\s]", line):
            continue
        words = line.split()
        if len(words) < 2 or len(words) > 4:
            continue
        # Each word title case: first uppercase, rest lowercase
        ok = True
        for w in words:
            if len(w) < 2 or not (w[0].isupper() and w[1:].islower()):
                ok = False
                break
        if not ok:
            continue
        # Score by earlier lines (lower idx better), closeness to 3 words, line length
        score = (-idx, -abs(len(words) - 3), len(line))
        candidates.append((score, line))
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]
    return ""

def heuristic_extract(ocr_text: str) -> Dict[str, Any]:
    result = {
        "DocumentType": "Aadhaar Card",
        "Name": "",
        "DateOfBirth": "",
        "Gender": "",
        "AadhaarNo": ""
    }
    lines = ocr_text.split("\n")

    # Aadhaar number
    m_adh = re.search(r"\b\d{4}\s?\d{4}\s?\d{4}\b", ocr_text)
    if m_adh:
        result["AadhaarNo"] = sanitize_aadhaar_no(m_adh.group())

    # Date of Birth
    dob = extract_dob_from_lines(lines)
    result["DateOfBirth"] = dob

    # Gender
    m_gen = re.search(r"\b(Male|Female|MALE|FEMALE)\b", ocr_text)
    if m_gen:
        g = m_gen.group().capitalize()
        if g in ("Male", "Female"):
            result["Gender"] = g

    # Name
    filtered = filter_lines(lines)
    nm = fallback_name_from_lines(filtered)
    result["Name"] = nm

    return result

def parse_aadhaar_card(full_text: str,
                       api_url: str = "http://localhost:11434/api/generate",
                       model: str = "gemma3:4b") -> Dict[str, Any]:
    raw_lines = [line.strip() for line in full_text.split("\n") if line.strip()]
    filtered = filter_lines(raw_lines)
    cleaned_text = "\n".join(filtered)

    prompt = (
        "You are given cleaned OCR text from an Aadhaar card front side. "
        "Ignore any boilerplate lines (e.g. 'Government of India', 'आधार', etc.).\n"
        "Extract exactly these fields in valid JSON — no extra keys or text:\n"
        "DocumentType (always 'Aadhaar Card'), Name, DateOfBirth, Gender, AadhaarNo.\n"
        "Constraints:\n"
        "- Name: only alphabetic characters and spaces (no digits or special symbols)\n"
        "- DateOfBirth: must be in the format DD/MM/YYYY\n"
        "- Gender: one of 'Male' or 'Female'\n"
        "- AadhaarNo: exactly 12 digits (you may accept it spaced as 'XXXX XXXX XXXX')\n"
        "Respond with only the JSON object, with no explanatory text.\n\n"
        f"OCR_TEXT:\n{cleaned_text}\n\nJSON:"
    )

    try:
        resp = requests.post(api_url, json={"model": model, "prompt": prompt}, timeout=30)
        text = resp.text.strip()
        # Strip markdown fences or leading “json”
        if text.startswith("```") and text.endswith("```"):
            text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[len("json"):].strip()
        data = json.loads(text)
        # Sanitize AadhaarNo
        if "AadhaarNo" in data:
            data["AadhaarNo"] = sanitize_aadhaar_no(data["AadhaarNo"])
        # Normalize DOB
        dob = data.get("DateOfBirth", "")
        if dob:
            for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
                try:
                    dt = datetime.strptime(dob, fmt)
                    data["DateOfBirth"] = dt.strftime("%d/%m/%Y")
                    break
                except:
                    pass
        if "DocumentType" not in data:
            data["DocumentType"] = "Aadhaar Card"
        return data
    except Exception:
        # fallback
        return heuristic_extract(full_text)

# Example usage
if __name__ == "__main__":
    sample_lines = [
        '8RT HTT', 'Government of India', '33T9Tr',
        'Tuj?r vujra Falasarr', '1', 'Ganesh Hanmant Nimbalkar',
        '577', 'TRa/DoB: 11/01/1999', '[', '9o/ MALE', '8',
        '…', '3445 0157 9413'
    ]
    ocr = "\n".join(sample_lines)
    parsed = parse_aadhaar_card(ocr, api_url="http://localhost:11434/api/generate", model="gemma3:4b")
    print(json.dumps(parsed, indent=2))

