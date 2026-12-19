"""Image preprocessing: page detection, perspective correction, shadow removal, contrast.

All functions take/return OpenCV BGR or grayscale numpy arrays, except the
PIL conversions at the edges. Nothing here depends on the network.
"""
from __future__ import annotations

import cv2
import numpy as np

MAX_SIDE = 2600  # cap for OCR quality vs. memory


def _order_quad(pts) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype="float32",
    )


def _quad_from_contour(c, area_min: float, area_max: float = 0.0):
    peri = cv2.arcLength(c, True)

    def ok(q) -> bool:
        a = cv2.contourArea(q)
        return a >= area_min and (area_max <= 0 or a <= area_max)

    for eps in (0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx) and ok(approx):
            return _order_quad(approx.reshape(4, 2))
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect).astype("float32")
    # the rotated-rect fallback must not be mostly bigger than the contour it wraps:
    # that is how a desk or a table edge becomes the "page"
    if ok(box) and cv2.contourArea(c) >= 0.8 * cv2.contourArea(box):
        return _order_quad(box)
    return None


def detect_document_corners(bgr: np.ndarray, min_area_ratio: float = 0.20):
    """Return 4 corners (TL,TR,BR,BL) in original pixel coords, or None."""
    h, w = bgr.shape[:2]
    # never upscale: for an image already under 1000 px the factor stays 1.0, so the
    # corners returned below are in the same coordinate space as the input
    scale = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    sh, sw = small.shape[:2]
    area_min = min_area_ratio * sh * sw
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    area_max = 0.95 * sh * sw
    candidates = []
    # 1) edge based: stop at the strictest setting that already found a page
    for lo, hi in ((50, 150), (75, 200), (30, 90)):
        edges = cv2.Canny(gray, lo, hi)
        edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
        edges = cv2.erode(edges, np.ones((3, 3), np.uint8), iterations=1)
        cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
            q = _quad_from_contour(c, area_min, area_max)
            if q is not None:
                candidates.append(q)
        if candidates:
            break
    # 2) brightness based (paper is the bright blob)
    if not candidates:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
            q = _quad_from_contour(c, area_min, area_max)
            if q is not None:
                candidates.append(q)

    if not candidates:
        return None
    # prefer the largest quad
    best = max(candidates, key=lambda q: cv2.contourArea(q.reshape(-1, 1, 2)))
    return (best / scale).astype("float32")


def warp_perspective(bgr: np.ndarray, quad, max_side: int = MAX_SIDE) -> np.ndarray:
    """Flatten the quad to a rectangle. Output size follows the real page ratio."""
    tl, tr, br, bl = _order_quad(quad)
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    # keep a sane A4-ish ratio if the quad is degenerate
    if width < 40 or height < 40:
        raise ValueError("quad too small to warp")
    scale = min(1.0, max_side / max(width, height))
    w, h = int(round(width * scale)), int(round(height * scale))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    m = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype="float32"), dst)
    return cv2.warpPerspective(bgr, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _cap_side(bgr: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = bgr.shape[:2]
    if max(h, w) <= max_side:
        return bgr
    s = max_side / float(max(h, w))
    return cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def remove_shadow(bgr: np.ndarray) -> np.ndarray:
    """Flatten uneven lighting: divide each channel by its own blurred background."""
    planes = []
    for ch in cv2.split(bgr):
        dilated = cv2.dilate(ch, np.ones((7, 7), np.uint8))
        bg = cv2.medianBlur(dilated, 21)
        diff = 255 - cv2.absdiff(ch, bg)
        planes.append(cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX))
    return cv2.merge(planes)


def enhance_contrast(gray: np.ndarray, clip: float = 2.0) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    return clahe.apply(gray)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Ink=255 on paper=0, adaptive, good for line/table detection."""
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )


def process_page(bgr: np.ndarray, quad=None, do_shadow: bool = True, do_contrast: bool = True):
    """Full page pipeline. Returns dict with stages for the UI + the OCR-ready image."""
    stages = {"original": bgr}
    auto = False
    if quad is None:
        quad = detect_document_corners(bgr)
        auto = quad is not None
    if quad is not None:
        warped = warp_perspective(bgr, quad)
    else:
        # no page found: still cap the size, or a 12 MP phone photo goes into OCR whole
        warped = _cap_side(bgr, MAX_SIDE)
    stages["warped"] = warped
    flat = remove_shadow(warped) if do_shadow else warped
    stages["flat"] = flat
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    # Tesseract binarises better on plain grayscale than on a CLAHE-boosted image,
    # so the contrast pass is applied for display only and kept out of OCR input.
    display = enhance_contrast(gray) if do_contrast else gray
    stages["final"] = display
    return {
        "stages": stages,
        "ocr_image": gray,
        "display_image": display,
        "corners": None if quad is None else np.asarray(quad, dtype="float32").tolist(),
        "auto_detected": auto,
        "rotation_hint": 0,
    }
