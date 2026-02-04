import easyocr
import cv2
import numpy as np
import requests
import json
import re
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ==============================
# CONFIG
# ==============================
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma3:4b"


# ==============================
# OCR EXTRACTION
# ==============================
def extract_text_voter_front(image_bytes: bytes, gpu: bool = False) -> str:
    """
    Extract OCR text from Voter ID image bytes using EasyOCR
    """
    logger.info("VOTER OCR | Initializing EasyOCR")

    reader = easyocr.Reader(["en"], gpu=gpu)

    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image bytes")

    lines = reader.readtext(img, detail=0, paragraph=False)
    cleaned_lines = [ln.strip() for ln in lines if isinstance(ln, str)]
    ocr_text = "\n".join(cleaned_lines)

    logger.info(f"VOTER OCR | Extracted {len(cleaned_lines)} lines")

    # Print OCR text for debugging
    print("\n=== RAW OCR TEXT ===")
    print(ocr_text)
    print("====================\n")

    return ocr_text


# ==============================
# TEXT CLEANUP (OPTIONAL)
# ==============================
def cleanup_text(text: str) -> str:
    """
    Clean OCR text before sending to LLM
    """
    text = re.sub(r"[^A-Za-z0-9\s:/\-,.]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ==============================
# LLM PARSER (OLLAMA)
# ==============================
def parse_voter_id(ocr_text: str) -> dict:
    """
    Send OCR text to Ollama and return structured Voter ID JSON
    """
    logger.info("VOTER PARSER | Sending text to Ollama")

    prompt = f"""
You are an information extraction assistant.

I will provide you raw OCR text from an Indian Voter Identity Card
(Election Commission of India).

Your tasks:
1. Correct OCR errors (example: "TIONA OMMISSIUNOF INIMA" → "Election Commission of India").
2. Extract the following fields:
   - DocumentType
   - ElectorName
   - FatherName
   - CardNumber
   - Gender
3. If a field is missing or unclear, return an empty string.
4. Respond ONLY with valid JSON. No explanation. No markdown.

OCR TEXT:
{ocr_text}

JSON FORMAT:
{{
  "DocumentType": "Voter ID Card",
  "ElectorName": "",
  "FatherName": "",
  "CardNumber": "",
  "Gender": ""
}}
"""

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=60)
    response.raise_for_status()

    raw_output = response.json().get("response", "").strip()

    # Remove markdown code fences if present
    if raw_output.startswith("```"):
        raw_output = re.sub(r"^```[a-zA-Z]*\n?", "", raw_output)
        raw_output = re.sub(r"```$", "", raw_output)
        raw_output = raw_output.strip()

    # Print raw LLM output
    print("\n=== RAW LLM OUTPUT ===")
    print(raw_output)
    print("======================\n")

    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        logger.error("VOTER PARSER | Invalid JSON from LLM")
        return {
            "DocumentType": "Voter ID Card",
            "ElectorName": "",
            "FatherName": "",
            "CardNumber": "",
            "Gender": ""
        }

    return validate_output(parsed)


# ==============================
# POST VALIDATION
# ==============================
def validate_output(data: dict) -> dict:
    """
    Validate and normalize extracted fields
    """

    card_no = data.get("CardNumber", "")
    if card_no:
        # Accept as-is, only check length
        if not (9 <= len(card_no) <= 12):
            logger.warning(f"CardNumber '{card_no}' length invalid, but keeping original.")
            # Keep original value anyway

    gender = data.get("Gender", "")
    if gender:
        g = gender.lower()
        if g.startswith("m"):
            data["Gender"] = "Male"
        elif g.startswith("f"):
            data["Gender"] = "Female"
        else:
            data["Gender"] = ""

    data["DocumentType"] = "Voter ID Card"

    logger.info("VOTER PARSER | Validation completed")

    # Print final structured JSON
    print("\n=== FINAL STRUCTURED JSON ===")
    print(json.dumps(data, indent=2))
    print("=============================\n")

    return data
