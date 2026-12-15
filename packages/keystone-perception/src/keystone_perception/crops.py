"""Frame preparation: resized JPEGs, labelled frame strips, time-aligned detail close-ups and
single-track movement hints."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from typing import NamedTuple

from PIL import Image, ImageDraw, ImageFont

DETAIL_SIZE = 384
DETAIL_PADDING = 3

Region = tuple[float, float, float, float]  # normalized (x1, y1, x2, y2)


def prepare_image_jpeg(image_bytes: bytes, max_side: int = 960, quality: int = 85) -> bytes:
    """Resize an image to fit within max_side x max_side and encode as RGB JPEG."""
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out = BytesIO()
        rgb.save(out, format="JPEG", quality=quality)
        return out.getvalue()


def _detail_crop(
    raw: bytes,
    box: Region,
    max_side: int,
    *,
    size: int = DETAIL_SIZE,
    padding: float = DETAIL_PADDING,
) -> bytes:
    """Leave context around a moving subject, even at the frame edge."""
    with Image.open(BytesIO(raw)) as image:
        left, top, right, bottom = box
        w, h = image.size
        side = min(w, h, max(64, round(padding * max((right - left) * w, (bottom - top) * h))))
        x = max(0, min(w - side, round(((left + right) * w - side) / 2)))
        y = max(0, min(h - side, round(((top + bottom) * h - side) / 2)))
        detail = image.crop((x, y, x + side, y + side)).convert("RGB")
        out_side = min(size, max_side)
        out = BytesIO()
        detail.resize((out_side, out_side), Image.Resampling.LANCZOS).save(out, format="JPEG", quality=90)
        return out.getvalue()


def _badge_font(tile_w: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    size = max(11, min(22, tile_w // 22))
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_frame_strip(
    images: Sequence[bytes],
    *,
    tile_width: int = 512,
    quality: int = 85,
    labels: Sequence[str] | None = None,
    gap: int = 2,
) -> bytes:
    """Tile chronological frames horizontally into one RGB JPEG with F1/F2/F3 corner badges."""
    if not images:
        raise ValueError("At least one image is required")
    max_tile_w = max(16, int(tile_width))
    tiles: list[Image.Image] = []
    for raw in images:
        with Image.open(BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w > max_tile_w:
                new_h = max(1, round(h * (max_tile_w / w)))
                rgb = rgb.resize((max_tile_w, new_h), Image.Resampling.LANCZOS)
            tiles.append(rgb)

    sep = max(0, int(gap))
    total_w = sum(t.width for t in tiles) + sep * max(0, len(tiles) - 1)
    total_h = max(t.height for t in tiles)
    canvas = Image.new("RGB", (total_w, total_h), (16, 16, 16))
    draw = ImageDraw.Draw(canvas)

    x_off = 0
    for idx, tile in enumerate(tiles):
        y_off = (total_h - tile.height) // 2
        canvas.paste(tile, (x_off, y_off))
        label = labels[idx] if labels and idx < len(labels) else f"F{idx + 1}"
        if label:
            font = _badge_font(tile.width)
            pad = max(2, min(6, tile.width // 64))
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            bx1 = x_off + pad
            by1 = y_off + pad
            bx2 = min(x_off + tile.width - 1, bx1 + tw + pad * 2)
            by2 = min(y_off + tile.height - 1, by1 + th + pad * 2)
            if bx2 > bx1 and by2 > by1:
                draw.rectangle((bx1, by1, bx2, by2), fill=(0, 0, 0))
                draw.text(
                    (bx1 + pad - bbox[0], by1 + pad - bbox[1]),
                    label,
                    fill=(255, 255, 255),
                    font=font,
                )
        x_off += tile.width + sep

    out = BytesIO()
    canvas.save(out, format="JPEG", quality=int(quality))
    return out.getvalue()


class TrackObservation(NamedTuple):
    """One detector box: which tracked subject, when, where, and how confidently."""

    subject: str  # "person" | "vehicle" | "animal" | "package"
    track_id: int
    timestamp_ms: int
    box: Region
    confidence: float
    area: float | None = None  # Tie-break between equally confident boxes; defaults to box area


@dataclass(slots=True)
class CaptionEvidence:
    details: dict[int, Region] = field(default_factory=dict)
    single_subject: str | None = None
    centers: dict[int, float] = field(default_factory=dict)

    def _xs(self, timestamps: Sequence[int]) -> list[float]:
        return [self.centers[ts] for ts in timestamps if ts in self.centers]

    def direction(self, timestamps: Sequence[int]) -> str | None:
        """'left to right' or 'right to left' when a single track moves steadily on screen."""
        xs = self._xs(timestamps)
        if len(xs) < 2 or max(xs) - min(xs) < 0.1:
            return None
        if xs == sorted(xs) or xs == sorted(xs, reverse=True):
            return "left to right" if xs[-1] > xs[0] else "right to left"
        return None

    def position_hint(self, timestamps: Sequence[int]) -> str:
        """Describe a single track's on-screen movement from image coordinates alone."""
        if len(self._xs(timestamps)) < 2:
            return ""
        # A single track supplies image coordinates, never an inferred arrival or departure.
        hint = "These observations track one subject. Count others only if clearly visible together."
        if direction := self.direction(timestamps):
            return f"{hint} The track moves {direction} on screen. Verify visually."
        return hint


def select_caption_evidence(
    observations: Iterable[TrackObservation],
    timestamps: Sequence[int],
    max_side: int,
    *,
    detail_size: int = DETAIL_SIZE,
    detail_padding: float = DETAIL_PADDING,
) -> CaptionEvidence:
    """Pick up to two exact-time crops that add resolution. Never borrow a box from a nearby frame."""
    best: dict[int, tuple[float, float, tuple[str, int], Region]] = {}
    tracks: set[tuple[str, int]] = set()
    for obs in observations:
        tracks.add((obs.subject, obs.track_id))
        ts = obs.timestamp_ms
        if ts not in timestamps:
            continue
        x1, y1, x2, y2 = obs.box
        area = obs.area if obs.area is not None else (x2 - x1) * (y2 - y1)
        if ts not in best or (obs.confidence, area) > best[ts][:2]:
            best[ts] = (obs.confidence, area, (obs.subject, obs.track_id), obs.box)
    evidence = CaptionEvidence()
    if best and len(tracks) == 1:
        evidence.single_subject = next(iter(tracks))[0]
        evidence.centers = {ts: (box[0] + box[2]) / 2 for ts, (_, _, _, box) in best.items()}
    # Skip boxes whose padded extent already has at least as many pixels in the overview.
    limit = min(detail_size, max_side) / (max(1, max_side) * detail_padding)
    small = [ts for ts, (_, _, _, (x, y, right, bottom)) in best.items() if max(right - x, bottom - y) < limit]
    if small:
        first = min(small)
        last = max(small, key=lambda ts: (best[ts][2] != best[first][2], ts))
        evidence.details = {ts: best[ts][3] for ts in (first, last)}
    return evidence


def encode_jpeg(image: Image.Image, max_side: int) -> tuple[bytes, int, int]:
    """``image`` as RGB JPEG bytes no larger than ``max_side``, with the encoded width and height."""
    rgb = image.convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    out = BytesIO()
    rgb.save(out, format="JPEG", quality=85)
    return out.getvalue(), rgb.width, rgb.height


def crop_jpegs(image: bytes, regions: Sequence[Region], max_side: int) -> list[bytes]:
    """JPEG crops of normalized ``regions`` of one encoded frame."""
    with Image.open(BytesIO(image)) as frame:
        rgb = frame.convert("RGB")
    crops = []
    for x1, y1, x2, y2 in regions:
        box = (int(x1 * rgb.width), int(y1 * rgb.height), int(x2 * rgb.width), int(y2 * rgb.height))
        crops.append(encode_jpeg(rgb.crop(box), max_side)[0])
    return crops
