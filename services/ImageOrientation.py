# #C:\Users\user\Downloads\pythonUatCode\pythonUatCode\services\ImageOrintation.py
# from fastapi import FastAPI, UploadFile, File, HTTPException
# from fastapi.responses import StreamingResponse
# from ultralytics import YOLO
# import cv2
# import numpy as np
# import os
# import uuid
# import io  # IMPORT MISSING!
# from PIL import Image

# app = FastAPI()

# # Load the model
# model = YOLO(r"D:\AI_ML\imageOriantation\dataset\runs\classify\train\best.pt")

# ROTATION_MAP = {
#     "0": None,
#     "90": cv2.ROTATE_90_COUNTERCLOCKWISE,
#     "180": cv2.ROTATE_180,
#     "270": cv2.ROTATE_90_CLOCKWISE
# }

# UPLOAD_DIR = "temp_uploads"
# os.makedirs(UPLOAD_DIR, exist_ok=True)

# @app.post("/classifyAndRotate")
# async def classify_and_rotate(file: UploadFile = File(...)):
#     """
#     Uses PIL to load image (matches Tkinter's PIL.Image.open)
#     Returns: Rotated image as JPEG
#     """
    
#     # 1. Save image to disk (same as Tkinter)
#     ext = os.path.splitext(file.filename)[1]
#     temp_filename = f"{uuid.uuid4()}{ext}"
#     image_path = os.path.join(UPLOAD_DIR, temp_filename)

#     with open(image_path, "wb") as f:
#         f.write(await file.read())

#     # 2. Load with PIL (EXACTLY like Tkinter)
#     pil_image = Image.open(image_path)
    
#     # 3. Convert PIL to numpy array (RGB format)
#     img_array = np.array(pil_image)
    
#     # 4. If image has 4 channels (RGBA), convert to 3 (RGB)
#     if img_array.shape[-1] == 4:
#         pil_image = pil_image.convert('RGB')
#         img_array = np.array(pil_image)
    
#     # 5. Classify (pass RGB image to model)
#     result = model(img_array)[0]
#     predicted_class = result.names[result.probs.top1]
    
#     # Debug print to verify
#     print(f"PIL-loaded prediction: {predicted_class}")
    
#     # 6. Convert RGB to BGR for OpenCV rotation
#     img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
#     # 7. Rotate if needed
#     rotate_code = ROTATION_MAP.get(predicted_class)
#     if rotate_code is not None:
#         img_bgr = cv2.rotate(img_bgr, rotate_code)
    
#     # 8. Convert to bytes for response
#     _, buffer = cv2.imencode(".jpg", img_bgr)
    
#     # 9. Cleanup
#     os.remove(image_path)
    
#     # 10. Return image
#     return StreamingResponse(
#         io.BytesIO(buffer.tobytes()),
#         media_type="image/jpeg"
#     )
# services/ImageOrientation.py
import cv2
import numpy as np
import os
from ultralytics import YOLO
from PIL import Image

# -------------------------------------------------
# Resolve model path safely
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "MLmodel", "ImgOrgModel.pt")

# -------------------------------------------------
# Load model ONCE
# -------------------------------------------------
model = YOLO(MODEL_PATH)

# -------------------------------------------------
# Class → rotation angle (USED BY PIPELINE)
# -------------------------------------------------
ROTATION_CLASS_MAP = {
    "0": 0,
    "90": 90,
    "180": 180,
    "270": 270,
}


def predict_orientation(pil_image: Image.Image) -> int:
    """
    Predict orientation of the image.

    Input  : PIL Image (RGB)
    Output : int → 0 / 90 / 180 / 270
    """

    # PIL → numpy (RGB)
    img_array = np.array(pil_image)

    # YOLO classification
    result = model(img_array)[0]

    # YOLO gives class index → name
    predicted_label = result.names[result.probs.top1]

    # Convert to angle
    angle = ROTATION_CLASS_MAP.get(predicted_label, 0)

    return angle
