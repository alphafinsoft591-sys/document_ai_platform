# from PIL import Image
# import io

# from services.ImageOrientation import predict_orientation
# from pythonUatCode.pythonUatCode.services.DocumentSegmentation import run_autocrop
# from services.AadharMasks import run_aadhaar_mask
# from config import ROTATION_MAP


# def rotate_image(pil_image, angle):
#     if angle == 0:
#         return pil_image
#     return pil_image.rotate(-angle, expand=True)


# def process_document(image_bytes: bytes):
#     """
#     FULL PIPELINE:
#     Orientation → Rotation → Segmentation / Masking
#     """

#     # -------------------------
#     # Load image
#     # -------------------------
#     image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

#     # -------------------------
#     # Orientation
#     # -------------------------
#     orientation_class = predict_orientation(image)
#     rotation_angle = ROTATION_MAP[orientation_class]

#     corrected_image = rotate_image(image, rotation_angle)

#     # -------------------------
#     # Segmentation
#     # -------------------------
#     crop_buf, crop_err = run_autocrop(corrected_image)

#     # -------------------------
#     # Aadhaar masking (optional)
#     # -------------------------
#     masked_buf = run_aadhaar_mask(corrected_image)

#     return {
#         "orientation_class": orientation_class,
#         "rotation_angle": rotation_angle,
#         "cropped_image": crop_buf,
#         "crop_error": crop_err,
#         "masked_image": masked_buf
#     }
from services.ImageOrientation import correct_orientation
from services.DocumentSegmentation import obb_crop
from services.AadharMasks import mask
from services.FaceExtract import face_crop
from services.PanSignature import pansignature


def preprocess_image(image_bytes: bytes) -> bytes:
    return correct_orientation(image_bytes)


def pipeline_crop(image_bytes: bytes):
    oriented = preprocess_image(image_bytes)
    return obb_crop(oriented)


def pipeline_aadhar_mask(image_bytes: bytes):
    oriented = preprocess_image(image_bytes)
    return mask(oriented)


def pipeline_face_crop(image_bytes: bytes):
    oriented = preprocess_image(image_bytes)
    return face_crop(oriented)


def pipeline_pan_signature(image_bytes: bytes, filename: str):
    oriented = preprocess_image(image_bytes)
    return pansignature(oriented, filename)
