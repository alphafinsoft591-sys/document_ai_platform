import cv2
import numpy as np


def enhance_for_detection(img_bgr):
    """
    Safe enhancement for YOLO-OBB (does NOT harm good images)
    """

    # 1. Resize floor (very important for small images)
    h, w = img_bgr.shape[:2]
    if max(h, w) < 900:
        scale = 900 / max(h, w)
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale)

    # 2. Light denoise (blur-safe)
    img_bgr = cv2.fastNlMeansDenoisingColored(
        img_bgr, None, 5, 5, 7, 21
    )

    # 3. Contrast enhancement (CLAHE)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    enhanced = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    return enhanced
