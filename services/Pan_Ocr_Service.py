import easyocr
import cv2
import numpy as np
import requests
import json
import re
import os

# 1. OCR extraction from image bytes or image path
def extract_text(image, langs="en", gpu=False):
    """
    Extracts text lines from an image using EasyOCR.
    Accepts image as bytes or file path.
    """
    # Load image bytes if path is provided
    if isinstance(image, (str, os.PathLike)):
        image_path = str(image)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image path does not exist: {image_path}")
        with open(image_path, "rb") as f:
            image_bytes = f.read()
    elif isinstance(image, (bytes, bytearray)):
        image_bytes = bytes(image)
    else:
        try:
            image_bytes = image.read()
            if isinstance(image_bytes, str):
                image_bytes = image_bytes.encode()
        except Exception:
            raise ValueError("`image` must be a file path or bytes-like object")

    # Initialize OCR reader
    reader = easyocr.Reader(langs.split(","), gpu=gpu)

    # Decode bytes into an image array
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image bytes")

    # OCR: detail=0 returns just text, paragraph=False keeps lines separate
    lines = reader.readtext(img, detail=0, paragraph=False)
    print("lines", lines)

    # Trim each line and filter out any empty strings
    cleaned = [ln.strip() for ln in lines if isinstance(ln, str)]
    
    print("cleaned", cleaned)
    # Join with newline, preserving order
    return "\n".join(cleaned)

# 2. Cleanup extracted OCR text before parsing
def cleanup_text(text: str) -> str:
    """
    Cleans up OCR text before passing it to the LLM.
    """
    # Remove stray characters but keep letters, digits, spaces, and common separators
    text = re.sub(r"[^A-Za-z0-9\s:/\-,.]", " ", text)
    # Collapse multiple spaces/newlines into single space
    text = re.sub(r"\s+", " ", text)
    print("text", text)
    return text.strip()

# 3. Call model API to parse OCR text into JSON
def parse_pan_card(text: str, api_url="http://localhost:11434/api/generate", model="gemma3:4b"):
    print("text",text)
    """
    Sends cleaned OCR text to the model API and returns parsed JSON output.
    """
    prompt = (
        "You are given the full raw OCR text from a PAN card (no filtering, includes all lines and noise). "
        "From this full text, you should:\n"
        "1. Ignore boilerplate lines like “INCOME TAX DEPARTMENT”, “GOVT. OF INDIA”, “Permanent Account Number”, etc., *internally*, but keep the full context.\n"
        "2. Detect and extract the following fields: DocumentType, PAN_Number, Name, FatherName, DateOfBirth (in DD-MM-YYYY format).\n"
        "3. To decide DocumentType, if you find a valid PAN number or references like “Permanent Account Number”, set DocumentType = \"PAN Card\".\n"
        "4. For PAN_Number: only accept strings that match the pattern 5 uppercase letters + 4 digits + 1 uppercase letter. after Peranent Account Number Card and total length is of string is 10  Otherwise leave as empty string.\n"
        "5. If you cannot reliably extract a field, set it to an empty string.\n"
        "Respond with **only** the JSON object—no explanation, no markdown fences.\n\n"
        "OCR_TEXT:\n"
        f"{text}\n\n"
        "JSON:"
    )

    data = {"model": model, "prompt": prompt}
    response = requests.post(api_url, json=data, stream=True, timeout=20)

    buffer = ""
    for line in response.iter_lines():
        if not line:
            continue
        try:
            out = json.loads(line.decode())
        except json.JSONDecodeError:
            continue
        if "response" in out:
            buffer += out["response"]

    buffer = buffer.strip()

    if buffer.startswith("```") and buffer.endswith("```"):
        inner = buffer.strip("`")
        inner = inner.replace("json", "", 1).strip()
        buffer = inner

    if not buffer:
        raise ValueError("Empty response from model API")

    try:
        return json.loads(buffer)
    except json.JSONDecodeError:
        return {
            "DocumentType": "Permanent Account Number Card",
            "PAN_Number": "",
            "Name": "",
            "FatherName": "",
            "DateOfBirth": ""
        }
