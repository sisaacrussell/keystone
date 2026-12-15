"""Exposure-compensated rejection of translucent reflections (IR glare, window reflections).

Pure Pillow/NumPy. A reflection brightens a surface while its fine texture stays visible; an
opaque subject replaces that texture. Exposure changes are fitted once over the whole frame.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter

Region = tuple[float, float, float, float]  # normalized (x1, y1, x2, y2)

# Global exposure is fitted on this (rows, cols) luma grid, the same grid motion gates use.
EXPOSURE_GRID_SHAPE = (90, 160)

# Reflection checks use 8-bit luma. Require enough changed pixels for a meaningful
# comparison and avoid interpreting low-contrast sensor noise as background detail.
_REFLECTION_DELTA = 15
_REFLECTION_MIN_PIXELS = 64
_REFLECTION_MIN_GAIN = 20
_REFLECTION_MIN_TEXTURE_STD = 2.5
_REFLECTION_MIN_CORRELATION = 0.60


def _is_reflection(
    current: Image.Image, reference: Image.Image, gain: float = 1.0, shift: float = 0.0,
) -> bool:
    """An IR reflection brightens the ground while leaving its fine detail visible."""
    blur = ImageFilter.GaussianBlur(2.6)
    now = np.asarray(current.filter(blur), dtype=np.float32)
    before = np.asarray(reference.filter(blur), dtype=np.float32)
    delta = now - (gain * before + shift)
    # A moving reflection can also darken its previous position. Require more
    # brightened pixels and measure texture only where the reflection arrived. Including
    # the unchanged surroundings would make small opaque animals look transparent.
    bright = delta > _REFLECTION_DELTA
    count = np.count_nonzero(bright)
    if count < _REFLECTION_MIN_PIXELS or count <= np.count_nonzero(delta < -_REFLECTION_DELTA):
        return False
    if delta[bright].mean() < _REFLECTION_MIN_GAIN:
        return False
    texture = (np.asarray(current) - now)[bright]
    background = (np.asarray(reference) - before)[bright]
    # Flat or saturated areas cannot establish that the same texture survived.
    if min(texture.std(), background.std()) < _REFLECTION_MIN_TEXTURE_STD:
        return False
    return bool(np.corrcoef(texture, background)[0, 1] >= _REFLECTION_MIN_CORRELATION)


def _reflection_luma(frame: Image.Image, size: tuple[int, int]) -> Image.Image:
    # JPEG can decode luma and downsample directly at power-of-two scales.
    frame.draft("L", size)
    gray = frame if frame.mode == "L" else frame.convert("L")
    return gray if gray.size == size else gray.resize(size)


def _reflection_indices(image: bytes, reference: bytes, boxes: Sequence[Region]) -> set[int]:
    """Return the indices of ``boxes`` that are translucent reflections, not opaque subjects."""
    try:
        with Image.open(BytesIO(image)) as current, Image.open(BytesIO(reference)) as quiet:
            # An idle detector frame and an active snapshot can have different widths.
            # Compare on the smaller grid, allowing for FFmpeg's even-height rounding.
            size = min(current.size, quiet.size)
            if abs(current.height / current.width - quiet.height / quiet.width) * size[0] > 2:
                return set()
            now = _reflection_luma(current, size)
            before = _reflection_luma(quiet, size)
            # Estimate exposure once over the whole scene. A small animal can fill its
            # motion box, but cannot dominate the global median.
            grid = EXPOSURE_GRID_SHAPE[::-1]
            curr_grid = np.asarray(now.resize(grid, Image.Resampling.BILINEAR), dtype=np.float32)
            ref_grid = np.asarray(before.resize(grid, Image.Resampling.BILINEAR), dtype=np.float32)
            gain = exposure_gain(ref_grid, curr_grid)
            shift = float(np.median(curr_grid - gain * ref_grid))
            bounds = [roi_bounds(size[::-1], box) for box in boxes]
            return {
                i for i, rect in enumerate(bounds)
                if _is_reflection(now.crop(rect), before.crop(rect), gain, shift)
            }
    except OSError:
        # A missing pixel comparison should not disable the model or start its retry timer.
        return set()


def roi_bounds(
    shape: tuple[int, int], box_norm: tuple[float, float, float, float]
) -> tuple[int, int, int, int]:
    """Clamp normalized [x1, y1, x2, y2] box to non-empty pixel indices on a (h, w) map."""
    h, w = shape
    x1 = max(0, min(w - 1, int(box_norm[0] * w)))
    y1 = max(0, min(h - 1, int(box_norm[1] * h)))
    x2 = max(x1 + 1, min(w, int(math.ceil(box_norm[2] * w))))
    y2 = max(y1 + 1, min(h, int(math.ceil(box_norm[3] * h))))
    return x1, y1, x2, y2


def exposure_gain(previous: np.ndarray, current: np.ndarray) -> float:
    """Fit a global luma gain only when the corresponding pixels support it."""
    x = previous[::3, ::3]
    y = current[::3, ::3]
    fit_x, fit_y = x, y
    for refit in (False, True):
        centered = fit_x - fit_x.mean()
        variance = np.mean(centered ** 2)
        if variance < 25.0:
            return 1.0
        gain = float(np.mean(centered * (fit_y - fit_y.mean())) / variance)
        residual = y - gain * x
        error = np.abs(residual - np.median(residual))
        support = np.mean(error <= 5.0)
        if refit or support >= 0.95:
            break
        # Refit once without local outliers, such as an object arriving during the ramp.
        inliers = error <= max(5.0, 3.0 * np.median(error))
        fit_x, fit_y = x[inliers], y[inliers]

    if support < 0.80 or gain <= 0 or abs(gain - 1.0) * math.sqrt(variance) < 0.5:
        return 1.0
    delta = y - x
    # Cap outlier influence when comparing the affine and additive models.
    additive_error = np.abs(delta - np.median(delta))
    if np.minimum(error, 5.0).mean() < 0.95 * np.minimum(additive_error, 5.0).mean():
        return gain
    return 1.0
