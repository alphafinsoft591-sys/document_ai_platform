import io
import logging
import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps
from fastapi.responses import StreamingResponse

# Configure logging
logger = logging.getLogger(__name__)

# --- Configuration ---
# Minimum width/height to trigger upscaling
MIN_DIMENSION_FOR_OCR = 1000 
# Tesseract configuration for Orientation & Script Detection (OSD)
# psm 0 = Orientation and script detection (OSD) only.
TESSERACT_CONFIG = r'--psm 0'

def upscale_image(cv_image: np.ndarray) -> np.ndarray:
    """
    Upscales the image if it is too small for accurate OCR.
    Uses cubic interpolation for better text clarity.
    """
    height, width = cv_image.shape[:2]
    
    if width < MIN_DIMENSION_FOR_OCR or height < MIN_DIMENSION_FOR_OCR:
        scale_factor = 2.0
        # Check if 2x is enough, otherwise go bigger
        if width * 2 < MIN_DIMENSION_FOR_OCR:
            scale_factor = 3.0
            
        logger.info(f"Upscaling image by factor {scale_factor}x for better OCR")
        
        # INTER_CUBIC is slower but better for text than INTER_LINEAR
        upscaled = cv2.resize(cv_image, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
        return upscaled
    
    return cv_image

def detect_visual_orientation(cv_image: np.ndarray) -> int:
    """
    Uses Tesseract OSD (Orientation and Script Detection) to find 
    rotation angle based on text direction.
    Returns: 0, 90, 180, or 270
    """
    try:
        # Tesseract expects RGB, OpenCV uses BGR
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        
        # Get OSD data
        results = pytesseract.image_to_osd(rgb_image, config=TESSERACT_CONFIG)
        
        # Parse the result string to find "Rotate: X"
        rotation_needed = 0
        for line in results.split('\n'):
            if 'Rotate' in line:
                rotation_needed = int(line.split(':')[1].strip())
                break
                
        logger.info(f"Visual OSD detected rotation needed: {rotation_needed}°")
        return rotation_needed
    except Exception as e:
        logger.warning(f"OSD detection failed (image might have no text): {e}")
        return 0

def rotate_image(cv_image: np.ndarray, angle: int) -> np.ndarray:
    """
    Rotates an OpenCV image by the specified angle (90, 180, 270).
    """
    if angle == 90:
        return cv2.rotate(cv_image, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(cv_image, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(cv_image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return cv_image

async def image_orientation(image_buffer: io.BytesIO) -> StreamingResponse:
    """
    Main service function:
    1. Fixes EXIF orientation (metadata)
    2. Upscales small images
    3. Detects visual text orientation (OCR)
    4. Returns corrected image
    """
    try:
        # --- Step 1: Load and fix EXIF metadata ---
        # We use PIL first because it handles EXIF better than OpenCV
        with Image.open(image_buffer) as pil_img:
            # Apply EXIF rotation (fastest fix)
            pil_img = ImageOps.exif_transpose(pil_img)
            
            # Convert PIL to OpenCV format (numpy array) for heavy processing
            # Convert RGB to BGR for OpenCV compatibility
            cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        # --- Step 2: Upscale if necessary ---
        processed_img = upscale_image(cv_img)

        # --- Step 3: Deep Orientation Detection (Visual/OCR) ---
        # This checks if the text itself is upside down
        rotation_angle = detect_visual_orientation(processed_img)
        
        if rotation_angle != 0:
            processed_img = rotate_image(processed_img, rotation_angle)

        # --- Step 4: Encode and Return ---
        # Encode back to JPEG in memory
        is_success, buffer_arr = cv2.imencode(".jpg", processed_img)
        if not is_success:
            raise ValueError("Could not encode image")
            
        io_buf = io.BytesIO(buffer_arr)
        
        # Add analysis headers
        headers = {
            "X-Orientation-Rotation": str(rotation_angle),
            "X-Upscaled": "True" if processed_img.shape[0] > cv_img.shape[0] else "False",
            "X-Detected-Type": "Document" # Placeholder for Indian ID logic
        }

        return StreamingResponse(io_buf, media_type="image/jpeg", headers=headers)

    except Exception as e:
        logger.error(f"Error in image_orientation service: {str(e)}")
        raise e