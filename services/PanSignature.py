import os
import cv2
import tempfile
from ultralytics import YOLO
from io import BytesIO

from config import PAN_MODEL_PATH

# Load YOLO model once
model = YOLO(str(PAN_MODEL_PATH))
CONF_THRESH = 0.5


def pansignature(file_bytes: bytes, filename: str) -> BytesIO | None:
    """
    Detects the signature in a PAN card image and returns the cropped signature as a BytesIO stream.
    
    Args:
        file_bytes (bytes): The image bytes from UploadFile.
        filename (str): The original file name (to preserve extension for temp file).

    Returns:
        BytesIO | None: The cropped signature as PNG image stream or None if not found.
    """
    suffix = os.path.splitext(filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        # Load image using OpenCV
        img = cv2.imread(tmp_path)
        if img is None:
            return None

        # Predict using YOLO
        results = model.predict(tmp_path, conf=CONF_THRESH)[0]

        # Iterate over detected objects
        for box, cls_id in zip(results.boxes.xyxy.cpu().numpy(),
                               results.boxes.cls.cpu().numpy().astype(int)):

            x1, y1, x2, y2 = map(int, box)
            cls_name = model.names[cls_id].lower()

            if cls_name == "signature":
                crop = img[y1:y2, x1:x2]

                # Encode cropped signature to PNG in memory
                success, buffer = cv2.imencode(".png", crop)
                if success:
                    signature_stream = BytesIO(buffer.tobytes())
                    signature_stream.seek(0)
                    return signature_stream

        return None  # No signature found

    finally:
        # Clean up temporary file
        os.unlink(tmp_path)
