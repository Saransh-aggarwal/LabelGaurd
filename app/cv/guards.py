import io
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.config import (
    BLUR_HARD_REJECT_THRESHOLD,
    BLUR_LAPLACIAN_THRESHOLD,
    MAX_IMAGE_BYTES,
)

MAX_IMAGE_PIXELS: int = 25_000_000
MAX_IMAGE_EDGE: int = 10_000


class ImageValidationError(ValueError):
    """Raised when uploaded file fails format, size, or readability guards."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def check_magic_bytes(data: bytes) -> str:
    """Validate image magic bytes without trusting filename or Content-Type."""
    if len(data) < 12:
        raise ImageValidationError("File is too small to be a valid image.")
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ImageValidationError("Unsupported image format. Upload JPEG, PNG, or WEBP.")


def compute_blur_score(bgr_img: np.ndarray) -> float:
    """Compute Laplacian variance as a sharpness metric."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)


def validate_and_decode_image(data: bytes) -> tuple[np.ndarray, str, float, bool]:
    """Run size, magic-byte, header bomb, decode, dimension, and blur guards."""
    if not data:
        raise ImageValidationError("Empty file uploaded.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageValidationError(
            f"Image exceeds {MAX_IMAGE_BYTES / 1_000_000:.1f} MB upload limit.",
            status_code=413,
        )

    mime_type = check_magic_bytes(data)

    try:
        with Image.open(io.BytesIO(data)) as pil_img:
            pil_w, pil_h = pil_img.size
            pil_fmt = (pil_img.format or "").upper()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ImageValidationError("Corrupt or unreadable image data.") from exc

    if pil_fmt not in {"JPEG", "PNG", "WEBP"}:
        raise ImageValidationError("Unsupported image format. Upload JPEG, PNG, or WEBP.")
    if pil_w < 120 or pil_h < 120:
        raise ImageValidationError(
            f"Image resolution ({pil_w}x{pil_h}) is too small. Minimum 120x120 required."
        )
    if pil_w > MAX_IMAGE_EDGE or pil_h > MAX_IMAGE_EDGE or (pil_w * pil_h) > MAX_IMAGE_PIXELS:
        raise ImageValidationError(
            f"Image dimensions ({pil_w}x{pil_h}) exceed maximum supported size."
        )

    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageValidationError("Corrupt or unreadable image data.")

    h, w = img.shape[:2]
    if w < 120 or h < 120:
        raise ImageValidationError(
            f"Image resolution ({w}x{h}) is too small. Minimum 120x120 required."
        )

    blur_score = compute_blur_score(img)
    if blur_score < BLUR_HARD_REJECT_THRESHOLD:
        raise ImageValidationError(
            f"Image is severely blurred (sharpness={blur_score:.1f} < {BLUR_HARD_REJECT_THRESHOLD}). "
            "Please upload a clearer photo of the packaging label.",
            status_code=422,
        )

    is_blurry = blur_score < BLUR_LAPLACIAN_THRESHOLD
    return img, mime_type, blur_score, is_blurry
