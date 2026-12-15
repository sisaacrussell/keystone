"""Frame-differencing moving-subject detector: pure Pillow/NumPy, no ML model.

For chronological stills that arrive without detector boxes (clip frames, cloud snapshots),
it finds what moved against a still background, which also catches small animals that
general object detectors miss. Boxes are labelled ``motion`` and linked into tracks.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter

from .config import DetectorConfig
from .reflection import EXPOSURE_GRID_SHAPE, exposure_gain
from .types import BoundingBox

MOTION_LABEL = "motion"
# Greatest normalized center distance between one frame's box and the next on the same track.
_MAX_TRACK_STEP = 0.25


def _luma_grid(image: bytes, grid: tuple[int, int]) -> np.ndarray:
    rows, cols = grid
    with Image.open(BytesIO(image)) as frame:
        frame.draft("L", (cols * 2, rows * 2))
        gray = frame.convert("L").resize((cols, rows), Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32)


def _clean(mask: np.ndarray) -> np.ndarray:
    """Remove single-cell noise, then close small gaps inside a subject."""
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    img = img.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    return np.asarray(img) > 0


def _components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Return (x1, y1, x2, y2, cells) for each 4-connected region of ``mask``."""
    seen = np.zeros_like(mask, dtype=bool)
    rows, cols = mask.shape
    found: list[tuple[int, int, int, int, int]] = []
    for y0, x0 in zip(*np.nonzero(mask), strict=True):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        stack = [(int(y0), int(x0))]
        x1 = x2 = int(x0)
        y1 = y2 = int(y0)
        cells = 0
        while stack:
            y, x = stack.pop()
            cells += 1
            x1, x2, y1, y2 = min(x1, x), max(x2, x), min(y1, y), max(y2, y)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < rows and 0 <= nx < cols and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        found.append((x1, y1, x2 + 1, y2 + 1, cells))
    return found


def link_tracks(per_frame: list[list[BoundingBox]]) -> list[list[BoundingBox]]:
    """Give each box the track of the nearest same-label box in the previous frame, or a new track."""
    linked: list[list[BoundingBox]] = []
    previous: list[BoundingBox] = []
    next_id = 1
    for boxes in per_frame:
        current: list[BoundingBox] = []
        free = list(previous)
        for box in sorted(boxes, key=lambda b: -(b.x2 - b.x1) * (b.y2 - b.y1)):
            cy = (box.y1 + box.y2) / 2
            nearest = min(
                (p for p in free if p.label == box.label),
                key=lambda p: (p.center_x - box.center_x) ** 2 + ((p.y1 + p.y2) / 2 - cy) ** 2,
                default=None,
            )
            if nearest is not None and (
                abs(nearest.center_x - box.center_x) <= _MAX_TRACK_STEP
                and abs((nearest.y1 + nearest.y2) / 2 - cy) <= _MAX_TRACK_STEP
            ):
                free.remove(nearest)
                track = nearest.track_id
            else:
                track, next_id = next_id, next_id + 1
            current.append(replace(box, track_id=track))
        linked.append(current)
        previous = current
    return linked


def track_displacement(per_frame: Sequence[Sequence[BoundingBox]], track_id: int) -> tuple[float, float] | None:
    """Normalized (dx, dy) of a track's center from its first to its last box."""
    centers = [
        (b.center_x, (b.y1 + b.y2) / 2) for boxes in per_frame for b in boxes if b.track_id == track_id
    ]
    if len(centers) < 2:
        return None
    return (centers[-1][0] - centers[0][0], centers[-1][1] - centers[0][1])


class MotionDiffDetector:
    """:class:`~keystone_perception.adapters.ObjectDetector` that boxes what moved.

    The background is ``reference`` (an idle frame) when given, else the per-pixel median of
    three or more frames. A single frame without a reference yields no boxes. Exposure changes
    are compensated with the same global gain fit the reflection check uses.
    """

    def __init__(
        self,
        config: DetectorConfig | None = None,
        *,
        reference: bytes | None = None,
        grid: tuple[int, int] = EXPOSURE_GRID_SHAPE,
    ) -> None:
        self.config = config or DetectorConfig(kind="motion_diff")
        self.reference = reference
        self.grid = grid

    async def detect(self, frames: Sequence[bytes]) -> list[list[BoundingBox]]:
        return await asyncio.to_thread(self.detect_sync, frames)

    def detect_sync(self, frames: Sequence[bytes]) -> list[list[BoundingBox]]:
        lumas = [_luma_grid(frame, self.grid) for frame in frames]
        if self.reference is not None:
            background = _luma_grid(self.reference, self.grid)
        elif len(lumas) >= 3:
            background = np.median(np.stack(lumas), axis=0)
        else:
            return [[] for _ in frames]
        rows, cols = self.grid
        min_cells = max(2, round(self.config.min_area * rows * cols))
        threshold = float(self.config.diff_threshold)
        per_frame: list[list[BoundingBox]] = []
        for luma in lumas:
            gain = exposure_gain(background, luma)
            predicted = gain * background
            delta = np.abs(luma - predicted - float(np.median(luma - predicted)))
            boxes = []
            for x1, y1, x2, y2, cells in _components(_clean(delta > threshold)):
                if cells < min_cells:
                    continue
                strength = float(delta[y1:y2, x1:x2].mean()) / (2 * threshold)
                confidence = min(1.0, strength)
                if confidence < self.config.min_confidence:
                    continue
                boxes.append(BoundingBox(MOTION_LABEL, x1 / cols, y1 / rows, x2 / cols, y2 / rows, confidence))
            per_frame.append(boxes)
        return link_tracks(per_frame)
