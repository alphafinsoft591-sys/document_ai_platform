# #C:\Users\alpha\Downloads\pythonUatCode_2\pythonUatCode\pythonUatCode\services\AadharMasks.py
# import cv2
# import torch
# from ultralytics import YOLO
# from PIL import Image
# import numpy as np
# import io
# import logging
# from config import AADHAAR_MASK_MODEL_PATH
# from logging_config import setup_logging  # adjust name if needed

# logger = setup_logging()

# device = "cuda" if torch.cuda.is_available() else "cpu"
# logger.info(f"Using device: {device}")

# model = YOLO(str(AADHAAR_MASK_MODEL_PATH)).to(device)
# logger.info("Aadhaar mask YOLO model loaded successfully")

# def mask(image_bytes: bytes):
#     """
#     Returns:
#       - BytesIO : Aadhaar detected
#       - str     : AadhaarNo not detected
#       - None    : Error
#     """
#     try:
#         logger.info("Aadhaar masking process started")

#         image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
#         img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

#         results = model(img)[0]

#         if results.boxes is None or len(results.boxes) == 0:
#             logger.warning("No objects detected in image")
#             return "AadhaarNo not detected"

#         detected = False

#         for box in results.boxes:
#             cls = int(box.cls[0])
#             label = results.names.get(cls, "")
#             logger.debug(f"Detected label: {label}")

#             if label.lower() == "aadhaarno":
#                 detected = True
#                 x1, y1, x2, y2 = map(int, box.xyxy[0])
#                 mask_w = int((x2 - x1) * 0.66)

#                 cv2.rectangle(
#                     img,
#                     (x1, y1),
#                     (x1 + mask_w, y2),
#                     (0, 0, 0),
#                     -1
#                 )

#                 logger.info("Aadhaar number masked successfully")

#         if not detected:
#             logger.warning("Aadhaar number not detected in image")
#             return "AadhaarNo not detected"

#         out = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
#         buf = io.BytesIO()
#         out.save(buf, format="PNG")
#         buf.seek(0)

#         logger.info("Masked image generated successfully")
#         return buf

#     except Exception:
#         logger.exception("Error occurred in Aadhaar mask service")
#         return None


# # import cv2
# # import torch
# # from ultralytics import YOLO
# # from PIL import Image
# # import numpy as np
# # import io
# # from config import AADHAAR_MASK_MODEL_PATH

# # device = "cuda" if torch.cuda.is_available() else "cpu"
# # model = YOLO(str(AADHAAR_MASK_MODEL_PATH)).to(device)

# # def mask(image_bytes: bytes):
# #     """
# #     Returns:
# #       - BytesIO : Aadhaar detected
# #       - str     : AadhaarNo not detected
# #       - None    : Error
# #     """
# #     try:
# #         image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
# #         img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

# #         results = model(img)[0]

# #         if results.boxes is None or len(results.boxes) == 0:
# #             return "AadhaarNo not detected"

# #         detected = False

# #         for box in results.boxes:
# #             cls = int(box.cls[0])
# #             label = results.names.get(cls, "")

# #             if label.lower() == "aadhaarno":
# #                 detected = True
# #                 x1, y1, x2, y2 = map(int, box.xyxy[0])
# #                 mask_w = int((x2 - x1) * 0.66)
# #                 cv2.rectangle(img, (x1, y1), (x1 + mask_w, y2), (0, 0, 0), -1)

# #         if not detected:
# #             return "AadhaarNo not detected"

# #         out = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
# #         buf = io.BytesIO()
# #         out.save(buf, format="PNG")
# #         buf.seek(0)

# #         return buf

# #     except Exception as e:
# #         print("[MASK ERROR]:", e)
# #         return None
import cv2
import torch
from ultralytics import YOLO
from PIL import Image
import numpy as np
import io
import logging
from config import AADHAAR_MASK_MODEL_PATH
from logging_config import setup_logging

logger = setup_logging()

device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {device}")

mask_model = YOLO(str(AADHAAR_MASK_MODEL_PATH)).to(device)
logger.info("Aadhaar mask YOLO model loaded successfully")


def run_aadhaar_mask(pil_image: Image.Image):
    """
    Input  : PIL Image (already correctly oriented)
    Output : BytesIO (masked image) OR str message
    """

    try:
        img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        results = mask_model(img)[0]

        if results.boxes is None or len(results.boxes) == 0:
            return "AadhaarNo not detected"

        detected = False

        for box in results.boxes:
            cls = int(box.cls[0])
            label = results.names.get(cls, "").lower()

            if label == "aadhaarno":
                detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                mask_w = int((x2 - x1) * 0.66)

                cv2.rectangle(
                    img,
                    (x1, y1),
                    (x1 + mask_w, y2),
                    (0, 0, 0),
                    -1
                )

        if not detected:
            return "AadhaarNo not detected"

        out = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        buf.seek(0)

        return buf

    except Exception:
        logger.exception("Error in Aadhaar mask service")
        return None
