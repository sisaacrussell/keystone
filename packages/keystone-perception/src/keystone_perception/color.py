"""Dominant paint and clothing colors in normalized (left, top, right, bottom) boxes."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

_Box = tuple[float, float, float, float]
_NAMES = (
    "black",
    "gray",
    "white",
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
)
_BLACK, _GRAY, _WHITE, _RED = range(4)
_PINK = _NAMES.index("pink")
_BROWN = _NAMES.index("brown")

# D65 relative luminance Y at CIELAB lightness L* = 22 and 81.
_BLACK_Y = ((22 + 16) / 116) ** 3
_WHITE_Y = ((81 + 16) / 116) ** 3
_SRGB = np.arange(256, dtype=np.float32) / 255
_LINEAR = np.where(_SRGB <= 0.04045, _SRGB / 12.92, ((_SRGB + 0.055) / 1.055) ** 2.4)

_VEHICLE_BODY = (0.15, 0.30, 0.85, 0.78)  # excludes windshield and wheels
_PERSON_TORSO = (0.22, 0.22, 0.78, 0.58)  # excludes head, arms and legs
_PERSON_LEGS = (0.28, 0.62, 0.72, 0.92)
_OBJECT_CORE = (0.20, 0.20, 0.80, 0.80)


def _color_labels(
    image: Image.Image | np.ndarray, bbox: _Box, band: _Box
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Per-pixel color-name indices, HSV value and neutral mask for one band, or None when too small."""
    if isinstance(image, Image.Image):
        w, h = image.size
    elif (
        isinstance(image, np.ndarray)
        and image.ndim == 3
        and image.shape[2] == 3
        and image.dtype == np.uint8
    ):
        h, w = image.shape[:2]
    else:
        return None
    if len(bbox) != 4 or not all(math.isfinite(v) for v in bbox):
        return None
    left, top, right, bottom = (min(1.0, max(0.0, v)) for v in bbox)
    bw, bh = (right - left) * w, (bottom - top) * h
    if min(bw, bh) < 24 - 1e-6:
        return None
    x1 = round(left * w + band[0] * bw)
    y1 = round(top * h + band[1] * bh)
    x2 = round(left * w + band[2] * bw)
    y2 = round(top * h + band[3] * bh)
    # Nearest sampling preserves paint hues at boundaries and caps work on 4K frames.
    size = min(32, x2 - x1), min(32, y2 - y1)
    if isinstance(image, Image.Image):
        patch = image.resize(size, Image.Resampling.NEAREST, box=(x1, y1, x2, y2))
    else:
        xs = x1 + ((np.arange(size[0]) + 0.5) * (x2 - x1) / size[0]).astype(int)
        ys = y1 + ((np.arange(size[1]) + 0.5) * (y2 - y1) / size[1]).astype(int)
        patch = Image.fromarray(image[ys[:, None], xs])
    patch = patch.convert("RGB")
    hsv = np.asarray(patch.convert("HSV"))
    hue, sat, val = hsv.reshape(-1, 3).T  # PIL uses 0..255 for all three channels
    # Hue boundaries in PIL units (red wraps around 0); refine warm hues by tone.
    labels = np.digitize(hue, [9, 32, 48, 128, 177, 224, 246]) + _RED
    labels[hue >= 246] = _RED
    labels[(hue < 32) & (hue >= 4) & (val < 175)] = _BROWN
    labels[((hue >= 224) | (hue < 7)) & (val > 175) & (sat < 120)] = _PINK
    neutral = sat <= 40
    if neutral.any():
        red, green, blue = _LINEAR[np.asarray(patch).reshape(-1, 3)[neutral]].T
        luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        labels[neutral] = np.where(
            luminance < _BLACK_Y, _BLACK, np.where(luminance >= _WHITE_Y, _WHITE, _GRAY)
        )
    labels[val <= 40] = _BLACK
    return labels, val, neutral


def _classify(image: Image.Image | np.ndarray, bbox: _Box, band: _Box) -> tuple[str, int] | None:
    sampled = _color_labels(image, bbox, band)
    if sampled is None:
        return None
    labels, val, neutral = sampled
    # Broad variations in an almost monochrome crop (common under IR illumination)
    # give little evidence of a single surface tone. Uniform neutrals remain eligible.
    if neutral.mean() > 0.95 and np.std(val) > 43:
        return None
    counts = np.bincount(labels, minlength=len(_NAMES))
    winner = int(counts.argmax())
    share = counts[winner] / labels.size
    return (_NAMES[winner], round(100 * share)) if share >= 0.56 else None


def classify_vehicle_color(
    image_rgb_or_pil: Image.Image | np.ndarray, bbox: _Box
) -> tuple[str, int] | None:
    """Estimate paint color from the central body band, excluding windshield and wheels."""
    return _classify(image_rgb_or_pil, bbox, _VEHICLE_BODY)


def classify_person_color(
    image_rgb_or_pil: Image.Image | np.ndarray, bbox: _Box
) -> tuple[str, int] | None:
    """Estimate upper clothing color from the torso, excluding head, arms and legs."""
    return _classify(image_rgb_or_pil, bbox, _PERSON_TORSO)


def _is_monochrome(image: Image.Image | np.ndarray) -> bool:
    """True when the whole frame lacks color (grayscale or IR), so color cues are unavailable."""
    if isinstance(image, Image.Image):
        thumb = np.asarray(image.resize((64, 36), Image.Resampling.NEAREST).convert("RGB"), dtype=np.int16)
    elif (
        isinstance(image, np.ndarray)
        and image.ndim == 3
        and image.shape[2] == 3
        and image.dtype == np.uint8
    ):
        h, w = image.shape[:2]
        if h == 0 or w == 0:
            return True
        xs = np.linspace(0, w - 1, min(64, w), dtype=int)
        ys = np.linspace(0, h - 1, min(36, h), dtype=int)
        thumb = image[ys[:, None], xs].astype(np.int16)
    else:
        return True
    chroma = thumb.max(axis=2) - thumb.min(axis=2)
    return bool(np.percentile(chroma, 99) <= 12)


def appearance_signature(
    image_rgb_or_pil: Image.Image | np.ndarray, bbox: _Box, object_type: str
) -> np.ndarray | None:
    """Color-name shares for the bands that best tell objects of one type apart.

    People get separate torso and leg histograms; other types use their body band. Returns None
    when the frame is monochrome (infrared) or the box is too small to sample.
    """
    if _is_monochrome(image_rgb_or_pil):
        return None
    if object_type == "person":
        bands = (_PERSON_TORSO, _PERSON_LEGS)
    elif object_type == "vehicle":
        bands = (_VEHICLE_BODY,)
    else:
        bands = (_OBJECT_CORE,)
    parts = []
    for band in bands:
        sampled = _color_labels(image_rgb_or_pil, bbox, band)
        if sampled is None:
            return None
        labels = sampled[0]
        parts.append(np.bincount(labels, minlength=len(_NAMES)) / labels.size)
    return np.concatenate(parts)


def appearance_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Histogram intersection averaged over bands: 1.0 for identical color shares, 0.0 for disjoint."""
    bands = len(a) // len(_NAMES)
    return float(np.minimum(a, b).sum() / bands)


# Broad color words a model uses when it can't see the exact paint, and the colors each covers.
_COLOR_FAMILIES: dict[str, frozenset[str]] = {
    "light colored": frozenset({"white", "silver", "tan", "beige"}),
    "dark colored": frozenset({"black", "brown"}),
    "gray": frozenset({"silver"}),
}


def normalize_color(value: str) -> str:
    """Lowercase a color name, spell "grey" as "gray" and "light-colored" as "light colored"."""
    color = " ".join(value.lower().replace("-", " ").replace("_", " ").split())
    return "gray" if color == "grey" else color


def compatible_colors(a: str, b: str) -> bool:
    """Whether two color names can describe the same subject ("light colored" and "white")."""
    a, b = normalize_color(a), normalize_color(b)
    return a == b or b in _COLOR_FAMILIES.get(a, ()) or a in _COLOR_FAMILIES.get(b, ())
