# # #C:\Users\alpha\Downloads\pythonUatCode_2\pythonUatCode\pythonUatCode\services\AutoCrop.py
# # import cv2
# # import numpy as np
# # from ultralytics import YOLO
# # from PIL import Image
# # import io

# # from config import CROP_MODEL_PATH

# # model = YOLO(str(CROP_MODEL_PATH))


# # def crop_image(image_stream: io.BytesIO):
# #     """
# #     Accepts a BytesIO stream of the image, returns cropped image as BytesIO and error message if any.
# #     """
# #     try:
# #         # Load image using PIL and convert to OpenCV format
# #         image = Image.open(image_stream).convert("RGB")
# #         image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

# #         # Run YOLOv8 detection
# #         results = model(image_cv)
# #         boxes = results[0].boxes

# #         if not boxes or len(boxes) == 0:
# #             return None, "No document detected"

# #         # Take the first detected bounding box
# #         x1, y1, x2, y2 = boxes[0].xyxy[0].cpu().numpy().astype(int)
# #         crop = image_cv[y1:y2, x1:x2]

# #         # Convert cropped image to PIL
# #         crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

# #         # Save to BytesIO stream
# #         img_io = io.BytesIO()
# #         crop_pil.save(img_io, format='JPEG')
# #         img_io.seek(0)

# #         return img_io, None

# #     except Exception as e:
# #         return None, f"Processing error: {str(e)}"
# import cv2
# import numpy as np
# from ultralytics import YOLO
# from PIL import Image
# import io
# from config import CROP_MODEL_PATH

# # -------------------------
# # Load model ONCE
# # -------------------------
# crop_model = YOLO(str(CROP_MODEL_PATH))


# def run_autocrop(pil_image: Image.Image):
#     """
#     Input  : PIL Image (already correctly oriented)
#     Output : BytesIO (cropped image) OR (None, error_msg)
#     """

#     try:
#         # PIL → OpenCV
#         image_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

#         # YOLO inference
#         results = crop_model(image_cv)[0]

#         if results.boxes is None or len(results.boxes) == 0:
#             return None, "No document detected"

#         # Take highest confidence box
#         idx = results.boxes.conf.argmax()
#         x1, y1, x2, y2 = results.boxes.xyxy[idx].cpu().numpy().astype(int)

#         crop = image_cv[y1:y2, x1:x2]

#         if crop.size == 0:
#             return None, "Invalid crop region"

#         # Convert back to PIL
#         crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

#         buf = io.BytesIO()
#         crop_pil.save(buf, format="JPEG")
#         buf.seek(0)

#         return buf, None

#     except Exception as e:
#         return None, f"AutoCrop error: {str(e)}"

import cv2
import numpy as np
import io
import os
from ultralytics import YOLO
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "MLmodel", "best.pt")

CONF_THRES = 0.30
EXPAND_RATIO = 0.05

model = YOLO(MODEL_PATH)


# ---------------- GEOMETRY ----------------
def order_points(pts):
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(diff)],
        pts[np.argmax(s)],
        pts[np.argmax(diff)]
    ], dtype="float32")


def expand_box(pts, ratio):
    center = pts.mean(axis=0)
    return center + (pts - center) * (1 + ratio)


def perspective_crop(image, pts):
    pts = order_points(pts)
    w = int(max(np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[2] - pts[1]), np.linalg.norm(pts[3] - pts[0])))

    dst = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(image, M, (w, h))


# ---------------- SEGMENTATION CROP ----------------
def obb_crop(image_bytes: bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    result = model(image_cv, conf=CONF_THRES)[0]

    if result.obb is None or len(result.obb) == 0:
        return None, "No document detected"

    idx = result.obb.conf.argmax()
    pts = result.obb.xyxyxyxy[idx].cpu().numpy().reshape(4, 2)

    pts = expand_box(pts, EXPAND_RATIO)
    cropped = perspective_crop(image_cv, pts)

    out = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    out.save(buf, format="JPEG")
    buf.seek(0)

    return buf, None
