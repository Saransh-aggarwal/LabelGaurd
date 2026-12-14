import cv2
import numpy as np

from app.config import MAX_IMAGE_DIM


def resize_for_pipeline(bgr_img: np.ndarray, max_dim: int = MAX_IMAGE_DIM) -> np.ndarray:
    """Downscale image so longest edge <= max_dim while preserving aspect ratio."""
    h, w = bgr_img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return bgr_img
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def enhance_contrast_clahe(bgr_img: np.ndarray) -> np.ndarray:
    """Apply CLAHE on luminance channel to normalize uneven label lighting."""
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def encode_jpeg_bytes(bgr_img: np.ndarray, quality: int = 82) -> bytes:
    """Encode image to compact JPEG bytes for Gemini multimodal input."""
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG image.")
    return buf.tobytes()
