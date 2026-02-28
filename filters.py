"""
Image processing filters for the camera stream.
Each filter takes a BGR numpy array and returns a BGR numpy array.
"""

import cv2
import numpy as np


FILTER_REGISTRY = {}


def register(name, description):
    def decorator(fn):
        FILTER_REGISTRY[name] = {"fn": fn, "description": description}
        return fn
    return decorator


# ── Passthrough ──────────────────────────────────────────────────────────────

@register("none", "No filter – raw camera output")
def filter_none(frame):
    return frame


# ── Color / tone ─────────────────────────────────────────────────────────────

@register("grayscale", "Convert to grayscale")
def filter_grayscale(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@register("invert", "Invert colors")
def filter_invert(frame):
    return cv2.bitwise_not(frame)


@register("sepia", "Warm sepia tone")
def filter_sepia(frame):
    kernel = np.array([
        [0.272, 0.534, 0.131],
        [0.349, 0.686, 0.168],
        [0.393, 0.769, 0.189],
    ])
    sepia = cv2.transform(frame.astype(np.float32), kernel)
    return np.clip(sepia, 0, 255).astype(np.uint8)


@register("saturate", "Boost color saturation")
def filter_saturate(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.8, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


@register("warm", "Warm color temperature")
def filter_warm(frame):
    lut = np.arange(256, dtype=np.uint8)
    b_lut = np.clip(lut * 0.85, 0, 255).astype(np.uint8)
    r_lut = np.clip(lut * 1.15, 0, 255).astype(np.uint8)
    b, g, r = cv2.split(frame)
    return cv2.merge([
        cv2.LUT(b, b_lut),
        g,
        cv2.LUT(r, r_lut),
    ])


@register("cool", "Cool color temperature")
def filter_cool(frame):
    lut = np.arange(256, dtype=np.uint8)
    b_lut = np.clip(lut * 1.15, 0, 255).astype(np.uint8)
    r_lut = np.clip(lut * 0.85, 0, 255).astype(np.uint8)
    b, g, r = cv2.split(frame)
    return cv2.merge([
        cv2.LUT(b, b_lut),
        g,
        cv2.LUT(r, r_lut),
    ])


# ── Blur / sharpen ────────────────────────────────────────────────────────────

@register("blur", "Gaussian blur")
def filter_blur(frame):
    return cv2.GaussianBlur(frame, (15, 15), 0)


@register("sharpen", "Unsharp mask sharpening")
def filter_sharpen(frame):
    blurred = cv2.GaussianBlur(frame, (0, 0), 3)
    return cv2.addWeighted(frame, 1.5, blurred, -0.5, 0)


@register("median", "Median blur (noise reduction)")
def filter_median(frame):
    return cv2.medianBlur(frame, 7)


# ── Edge / structure ──────────────────────────────────────────────────────────

@register("edges", "Canny edge detection (white on black)")
def filter_edges(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


@register("edges_color", "Canny edges overlaid on color frame")
def filter_edges_color(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    mask = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(frame, 0.7, mask, 0.3, 0)


@register("emboss", "Emboss / relief effect")
def filter_emboss(frame):
    kernel = np.array([
        [-2, -1,  0],
        [-1,  1,  1],
        [ 0,  1,  2],
    ])
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    embossed = cv2.filter2D(gray, -1, kernel) + 128
    return cv2.cvtColor(np.clip(embossed, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


@register("laplacian", "Laplacian edge sharpening")
def filter_laplacian(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap = np.uint8(np.absolute(lap))
    return cv2.cvtColor(lap, cv2.COLOR_GRAY2BGR)


# ── Stylize ───────────────────────────────────────────────────────────────────

@register("cartoon", "Cartoon / cel-shading effect")
def filter_cartoon(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray_blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY, 9, 9,
    )
    color = cv2.bilateralFilter(frame, 9, 300, 300)
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.bitwise_and(color, edges_bgr)


@register("pixelate", "Pixelate / mosaic effect")
def filter_pixelate(frame):
    h, w = frame.shape[:2]
    block = 16
    small = cv2.resize(frame, (w // block, h // block), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


@register("threshold", "Binary threshold (black & white)")
def filter_threshold(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)


# ── Exposure ──────────────────────────────────────────────────────────────────

@register("brighten", "Increase brightness and contrast")
def filter_brighten(frame):
    return cv2.convertScaleAbs(frame, alpha=1.3, beta=30)


@register("darken", "Decrease brightness")
def filter_darken(frame):
    return cv2.convertScaleAbs(frame, alpha=0.7, beta=-20)


@register("equalize", "Histogram equalization (per channel)")
def filter_equalize(frame):
    channels = cv2.split(frame)
    eq = [cv2.equalizeHist(c) for c in channels]
    return cv2.merge(eq)


@register("clahe", "CLAHE adaptive contrast enhancement")
def filter_clahe(frame):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def list_filters():
    """Return a sorted list of (name, description) tuples."""
    return sorted((k, v["description"]) for k, v in FILTER_REGISTRY.items())


def apply(name, frame):
    """Apply a named filter to a BGR frame. Falls back to 'none' if unknown."""
    entry = FILTER_REGISTRY.get(name, FILTER_REGISTRY["none"])
    return entry["fn"](frame)
