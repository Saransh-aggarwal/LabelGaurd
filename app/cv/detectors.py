from dataclasses import dataclass, field
import time
import cv2
import numpy as np

from app.cv.guards import validate_and_decode_image
from app.cv.preprocess import encode_jpeg_bytes, enhance_contrast_clahe, resize_for_pipeline


@dataclass
class CVRegion:
    id: str
    kind: str  # "panel" | "text" | "symbol"
    bbox: tuple[int, int, int, int]  # normalized 0..1000 (x1, y1, x2, y2)


@dataclass
class CVAnalysis:
    mime_type: str
    blur_score: float
    is_blurry: bool
    width: int
    height: int
    jpeg_bytes: bytes
    som_jpeg_bytes: bytes
    regions: list[CVRegion] = field(default_factory=list)
    text_density: float = 0.0
    cv_ms: float = 0.0
    edge_map: np.ndarray | None = None

    @property
    def has_packaging_signals(self) -> bool:
        return len(self.regions) >= 3


def _norm_box(x: int, y: int, w: int, h: int, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(999, int(round((x / img_w) * 1000))))
    y1 = max(0, min(999, int(round((y / img_h) * 1000))))
    x2 = max(x1 + 1, min(1000, int(round(((x + w) / img_w) * 1000))))
    y2 = max(y1 + 1, min(1000, int(round(((y + h) / img_h) * 1000))))
    return (x1, y1, x2, y2)


def box_edge_density(cv: CVAnalysis, bbox: tuple[int, int, int, int]) -> float:
    """Measure interior Canny edge density of a normalized 0..1000 box to reject blank space."""
    if cv.edge_map is None:
        return 1.0
    h, w = cv.edge_map.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox[0] * w / 1000.0))))
    y1 = max(0, min(h - 1, int(round(bbox[1] * h / 1000.0))))
    x2 = max(x1 + 1, min(w, int(round(bbox[2] * w / 1000.0))))
    y2 = max(y1 + 1, min(h, int(round(bbox[3] * h / 1000.0))))
    if (x2 - x1) >= 10:
        x1 += 2
        x2 -= 2
    if (y2 - y1) >= 10:
        y1 += 2
        y2 -= 2
    roi = cv.edge_map[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    return float(np.count_nonzero(roi)) / float(roi.size)


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float((a[2] - a[0]) * (a[3] - a[1]))
    area_b = float((b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _propose_panels(enhanced_bgr: np.ndarray) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """Pass A: Bordered panels / structured tables (e.g. Nutrition Facts)."""
    h_img, w_img = enhanced_bgr.shape[:2]
    img_area = float(h_img * w_img)
    gray = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)
    inv = cv2.bitwise_not(gray)
    bw = cv2.adaptiveThreshold(
        inv, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, -2
    )

    h_len = max(25, w_img // 18)
    v_len = max(25, h_img // 18)
    horiz = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    )
    vert = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    )
    grid = cv2.add(horiz, vert)
    grid = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)

    contours, _ = cv2.findContours(grid, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out: list[tuple[str, float, tuple[int, int, int, int]]] = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        x, y, w, h = cv2.boundingRect(cnt)
        area = float(w * h)
        if area < img_area * 0.025 or area > img_area * 0.65:
            continue
        h_lines = cv2.countNonZero(horiz[y : y + h, x : x + w])
        v_lines = cv2.countNonZero(vert[y : y + h, x : x + w])
        if h_lines > w * 1.2 and v_lines > h * 0.6:
            out.append(("panel", area, _norm_box(x, y, w, h, w_img, h_img)))
    return out


def _propose_text_and_barcodes(enhanced_bgr: np.ndarray) -> tuple[list[tuple[str, float, tuple[int, int, int, int]]], float]:
    """Pass B: Text blocks & 1D/2D barcode candidates (horizontal + vertical close)."""
    h_img, w_img = enhanced_bgr.shape[:2]
    img_area = float(h_img * w_img)
    gray = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    grad = cv2.morphologyEx(
        gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    h_close = cv2.morphologyEx(
        bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    )
    v_close = cv2.morphologyEx(
        bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
    )

    candidates: list[tuple[str, float, tuple[int, int, int, int]]] = []
    covered_area = 0.0
    for idx, mask in enumerate((h_close, v_close)):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = float(w * h)
            if area < img_area * 0.0008 or area > img_area * 0.45:
                continue
            if w < 18 or h < 8:
                continue
            ix = min(3, w // 6)
            iy = min(3, h // 6)
            interior = edges[y + iy : y + h - iy, x + ix : x + w - ix]
            if interior.size == 0 or (np.count_nonzero(interior) / float(interior.size)) < 0.010:
                continue
            if idx == 0:
                covered_area += area
            candidates.append(("text", area, _norm_box(x, y, w, h, w_img, h_img)))

    density = round(min(1.0, covered_area / img_area), 3)
    return candidates, density


def _propose_symbols(bgr_img: np.ndarray) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """Pass C: Isolated square/icon candidates (e.g. Veg/Non-Veg mark, recycle/cert logos)."""
    h_img, w_img = bgr_img.shape[:2]
    img_area = float(h_img * w_img)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 180)
    closed = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )

    out: list[tuple[str, float, tuple[int, int, int, int]]] = []
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if min(w, h) < 16:
            continue
        box_area = float(w * h)
        if box_area < img_area * 0.0003 or box_area > img_area * 0.025:
            continue
        aspect = w / float(h)
        if not (0.72 <= aspect <= 1.38):
            continue
        cnt_area = cv2.contourArea(cnt)
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        is_quad = len(approx) == 4 and (cnt_area / box_area) >= 0.55
        if is_quad or (cnt_area / box_area) >= 0.45:
            out.append(("symbol", box_area, _norm_box(x, y, w, h, w_img, h_img)))
    return out


def _is_contained(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
    return (
        inner[0] >= outer[0] - 4
        and inner[1] >= outer[1] - 4
        and inner[2] <= outer[2] + 4
        and inner[3] <= outer[3] + 4
    )


def propose_regions(
    resized_bgr: np.ndarray,
    enhanced_bgr: np.ndarray,
    limit: int = 24,
) -> tuple[list[CVRegion], float]:
    """Generate unlabeled Set-of-Mark candidate regions across panels, text/barcodes, and symbols."""
    panels = sorted(_propose_panels(enhanced_bgr), key=lambda x: -x[1])
    texts, density = _propose_text_and_barcodes(enhanced_bgr)
    texts = sorted(texts, key=lambda x: -x[1])
    symbols = sorted(_propose_symbols(resized_bgr), key=lambda x: -x[1])

    kept: list[tuple[str, tuple[int, int, int, int]]] = []

    def _add_filtered(
        items: list[tuple[str, float, tuple[int, int, int, int]]],
        max_add: int,
        skip_if_in_panel: bool = False,
    ) -> None:
        added = 0
        for kind, _area, bbox in items:
            if len(kept) >= limit or added >= max_add:
                break
            if any(_bbox_iou(bbox, prev_bbox) > 0.65 for _, prev_bbox in kept):
                continue
            if skip_if_in_panel and any(
                k == "panel" and _is_contained(bbox, prev_bbox) for k, prev_bbox in kept
            ):
                continue
            kept.append((kind, bbox))
            added += 1

    _add_filtered(panels, max_add=4)
    _add_filtered(texts, max_add=15)
    _add_filtered(symbols, max_add=max(4, limit - len(kept)), skip_if_in_panel=True)

    # Reading order (band-quantized top-to-bottom, left-to-right)
    kept.sort(key=lambda item: (item[1][1] // 80, item[1][0]))
    regions = [
        CVRegion(id=f"R{i + 1}", kind=kind, bbox=bbox)
        for i, (kind, bbox) in enumerate(kept)
    ]
    return regions, density


def render_som_overlay(bgr_img: np.ndarray, regions: list[CVRegion]) -> bytes:
    """Draw thin numbered Set-of-Mark overlays onto image for Gemini region classification."""
    canvas = bgr_img.copy()
    h, w = canvas.shape[:2]
    colors = {
        "panel": (220, 90, 30),    # blue
        "symbol": (30, 175, 50),   # green
        "text": (0, 140, 240),     # orange
    }

    for idx, reg in enumerate(regions, start=1):
        x1 = int(reg.bbox[0] * w / 1000)
        y1 = int(reg.bbox[1] * h / 1000)
        x2 = int(reg.bbox[2] * w / 1000)
        y2 = int(reg.bbox[3] * h / 1000)
        color = colors.get(reg.kind, (0, 140, 240))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        tag = str(idx)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        px1 = max(0, x1)
        py1 = max(0, y1 - th - 6)
        px2 = min(w, px1 + tw + 8)
        py2 = min(h, py1 + th + 6)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), color, -1)
        cv2.putText(
            canvas,
            tag,
            (px1 + 4, py2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return encode_jpeg_bytes(canvas, quality=78)


def run_cv_pipeline(image_bytes: bytes) -> CVAnalysis:
    """Execute OpenCV guards, preprocessing, and Set-of-Mark region proposals."""
    t0 = time.perf_counter()
    raw_img, mime_type, blur_score, is_blurry = validate_and_decode_image(image_bytes)
    resized = resize_for_pipeline(raw_img)
    enhanced = enhance_contrast_clahe(resized)
    jpeg_bytes = encode_jpeg_bytes(resized, quality=80)

    regions, text_density = propose_regions(resized, enhanced)
    som_jpeg_bytes = render_som_overlay(resized, regions)
    edge_map = cv2.Canny(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), 50, 150)

    h, w = resized.shape[:2]
    cv_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return CVAnalysis(
        mime_type=mime_type,
        blur_score=blur_score,
        is_blurry=is_blurry,
        width=w,
        height=h,
        jpeg_bytes=jpeg_bytes,
        som_jpeg_bytes=som_jpeg_bytes,
        regions=regions,
        text_density=text_density,
        cv_ms=cv_ms,
        edge_map=edge_map,
    )
