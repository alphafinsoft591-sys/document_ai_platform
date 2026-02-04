
import cv2
import numpy as np
from io import BytesIO
from ultralytics import YOLO
from config import FACE_MODEL_PATH

model = YOLO(str(FACE_MODEL_PATH))


def face_crop(image_bytes: bytes) -> BytesIO | None:
    """
    Takes image bytes, detects face, crops it, and returns a BytesIO image of the cropped face.
    """
    # Convert bytes to NumPy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        print("Error decoding image")
        return None

    try:
        results = model.predict(source=image, save=False)
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cropped_face = image[y1:y2, x1:x2]

                # Encode image to bytes
                success, buffer = cv2.imencode('.jpg', cropped_face)
                if success:
                    return BytesIO(buffer.tobytes())

    except Exception as e:
        print(f"Error during face detection: {e}")
        return None

    return None
