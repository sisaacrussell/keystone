"""Single entrypoint: :func:`analyze_event` turns one event's frames into a PerceptionResult."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from io import BytesIO
from itertools import count
from typing import Any, Protocol

import aiohttp
from PIL import Image

from .adapters import MultimodalEmbedder, ObjectDetector, Region
from .config import DetectorConfig, EngineConfig
from .crops import (
    CaptionEvidence,
    TrackObservation,
    crop_jpegs,
    encode_jpeg,
    select_caption_evidence,
)
from .motion_detector import MotionDiffDetector, link_tracks
from .reflection import _reflection_indices
from .taxonomy import DELIVERY_TOKENS, parcel_carrier
from .text_utils import tokenize_words
from .types import (
    AnimalAssessment,
    BoundingBox,
    PerceptionRequest,
    PerceptionResult,
    PrimarySubject,
    VehicleAssessment,
)
from .vlm import PERCEPTION_MODES, SUBJECT_TYPES, VisionResult
from .wildlife import (
    PREDATORS,
    WildlifeClassifier,
    WildlifeResult,
    assess_animal_detail,
    consolidate_wildlife_crops,
    corroborated_species,
    extract_vlm_animals,
    reconcile_wildlife_with_vlm,
    with_detected_animals,
)

LOG = logging.getLogger(__name__)

# Unreadable frames (PIL raises OSError), unreachable media or a failed remote call: retrying without
# local models won't help. A ValueError comes from the model's own output, such as a non-finite embedding.
_REQUEST_ERRORS = (OSError, aiohttp.ClientError, RuntimeError)

_Media = tuple[list[bytes], bytes | None]


class _AdapterFailure(Exception):
    """A local detector or embedder failed on its own, not because of the request or the vision call."""

    def __init__(self, kind: str, media: _Media) -> None:
        super().__init__(kind)
        self.media = media  # Already fetched, so describing the frames again never fetches them twice.


@contextmanager
def _adapter_failure(kind: str, media: _Media) -> Iterator[None]:
    # ONNX Runtime raises plain Exceptions, which a service can recover from by skipping the model.
    try:
        yield
    except _REQUEST_ERRORS:
        raise
    except Exception as exc:
        raise _AdapterFailure(kind, media) from exc

HEADLINE_MAX_WORDS = 8
# Media fetched for one frame (media_url) may not exceed this many bytes.
MAX_MEDIA_BYTES = 16 * 1024 * 1024
_SUBJECT_PRIORITY = ("person", "vehicle", "animal", "package")
_ATTRIBUTE_KEYS = {
    "person": ("clothing", "accessories", "carrier"),
    "vehicle": ("vehicle_color", "vehicle_make", "vehicle_type", "carrier"),
    "package": ("carrier",),
}
_CLAUSE_BREAK_RE = re.compile(r"[,;:]\s|\s[-\u2013\u2014]\s")
_DANGLING_WORDS = frozenset(
    "a an the and or for as of at by in on to into onto from with near over under through across toward "
    "towards beside behind around along past".split()
)
# Words that place a vehicle at rest, and words for anything it might be doing instead.
_PARKED_WORDS = frozenset({"parked", "stationary"})


def _posture_patterns(*, mixed: bool) -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    # Sitting and resting can describe a person or animal in a mixed scene.
    posture = "parked|stationary|stopped|positioned|stationed|idling"
    singular, plural = "idles", "idle"
    if not mixed:
        posture += r"|sitting|resting|at\s+rest"
        singular += "|sits|rests"
        plural += "|sit"

    def bare(auxiliary: str, verbs: str) -> re.Pattern[str]:
        return re.compile(rf"\b(?:(?:{auxiliary})\s+(?:{posture})|{verbs})\b(?=\s*(?:[.,;!]|$))", re.IGNORECASE)

    token = re.compile(
        rf"(?P<neg>(?:\b(?:not|never)|n['\u2019]t)\s+)?\b"
        rf"(?:(?:is|are)\s+(?:positioned|stationed)|(?:sits?|idles?|rests?)\s+(?:{posture})|"
        rf"{posture}|{singular}|{plural})\b", re.IGNORECASE
    )
    return bare("is|remains|stays|sits", singular), bare("are|remain|stay|sit", plural), token


_VEHICLE_POSTURE = _posture_patterns(mixed=False)
_MIXED_POSTURE = _posture_patterns(mixed=True)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;!])")
_MOVING_WORDS = frozenset(
    "pass passes passing passed drove arrive arrives arrived arriving depart departs departing "
    "leave leaves leaving drive drives driving pull pulls "
    "pulling move moves moving enter enters entering exit exits exiting approach approaches approaching "
    "stop stops stopping reverse reverses reversing turn turns turning deliver delivers delivering "
    "unload unloads unloading".split()
)
# Greatest center move and box size change (fractions of the frame) of a parked vehicle's track.
_STATIC_CENTER_MOVE = 0.02
_STATIC_SIZE_CHANGE = 0.05
# Tiles of a high-resolution frame are encoded no larger than this before detection.
_TILE_MAX_SIDE = 1280


class VisionDescriber(Protocol):
    """What the pipeline needs from :class:`keystone_perception.vlm.VisionClient`."""

    async def describe(self, images: list[bytes], **kwargs: Any) -> VisionResult: ...


def headline_from(description: str, max_words: int = HEADLINE_MAX_WORDS) -> str:
    """A short caption as is; else its first clause when that is short, else its first words."""
    words = description.split()
    if len(words) <= max_words:
        return " ".join(words)
    clause = _CLAUSE_BREAK_RE.split(description, maxsplit=1)[0].split()
    head = clause if 2 <= len(clause) <= max_words else words[:max_words]
    # A cut must not end mid-phrase ("... across the mulch near").
    while len(head) > 1 and head[-1].rstrip(".,;:!").casefold() in _DANGLING_WORDS:
        head.pop()
    return " ".join(head).rstrip(".,;:!")


def _primary_subject(
    subjects: Sequence[str],
    attributes: Mapping[str, Any],
    animal: AnimalAssessment | None,
    detections: Sequence[BoundingBox],
    frame_detections: Sequence[Sequence[BoundingBox]] | None = None,
) -> PrimarySubject | None:
    kind = next((s for s in _SUBJECT_PRIORITY if s in subjects), None)
    if kind is None:
        return None
    tracked = len({d.track_id for d in detections if d.label == kind and d.track_id is not None})
    simultaneous = max((sum(1 for d in fb if d.label == kind) for fb in frame_detections or ()), default=0)
    subject_count = max(tracked, simultaneous)
    entity = kind
    if kind == "animal" and animal is not None and animal.species:
        entity = animal.species
    elif kind == "vehicle" and attributes.get("vehicle_type"):
        entity = str(attributes["vehicle_type"])
    attrs = tuple(str(attributes[k]) for k in _ATTRIBUTE_KEYS.get(kind, ()) if attributes.get(k))
    low = kind == "animal" and (animal is None or animal.evidence != "clear")
    return PrimarySubject(
        kind=kind, entity=entity, attributes=attrs, count="several" if subject_count > 1 else "one",
        confidence="low" if low else "high",
    )


def result_from_vision(
    vision: VisionResult,
    *,
    tags: Iterable[str] | None = None,
    wildlife: Mapping[str, WildlifeResult] | None = None,
    clip_species: Collection[str] = (),
    detections: Sequence[BoundingBox] = (),
    frame_detections: Sequence[Sequence[BoundingBox]] | None = None,
    evidence_frame_id: str | None = None,
    direction: str | None = None,
    single_subject: str | None = None,
    timings_ms: Mapping[str, float] | None = None,
    rejection_reason: str | None = None,
) -> PerceptionResult:
    """Build the canonical result from a parsed VLM answer and the event's grounding.

    ``tags`` defaults to the VLM's tags; hosts pass the tags they actually published.
    ``wildlife`` is the reconciled species set. ``direction`` is a single track's on-screen
    movement and applies to the vehicle only when that track is the vehicle.
    """
    subjects = tuple(vision.subjects or ())
    attributes = vision.attributes or {}
    if carrier := parcel_carrier(tokenize_words(vision.description)):
        # "A UPS package on the porch" is a parcel; the carrier doesn't make it a vehicle.
        subjects = tuple(dict.fromkeys("package" if s == "vehicle" else s for s in subjects))
        attributes = {"carrier": carrier, **attributes}
    species = next(iter(wildlife or {}), None) or next(iter(vision.animals or ()), None)
    animal = None
    if "animal" in subjects or species:
        evidence = vision.animal_evidence or ("clear" if species else "uncertain")
        animal = AnimalAssessment(
            species=species,
            evidence=evidence,
            basis=vision.evidence_basis,
            clip_species=next(iter(clip_species), None),
            is_predator=bool(species and species in PREDATORS),
        )
    vehicle = None
    if "vehicle" in subjects:
        vehicle = VehicleAssessment(
            body_type=attributes.get("vehicle_type"),
            color=attributes.get("vehicle_color"),
            make=attributes.get("vehicle_make"),
            carrier=attributes.get("carrier"),
            interaction=vision.vehicle_interaction or "unknown",
            direction=direction if single_subject == "vehicle" else None,
        )
    empty = vision.subjects is not None and not subjects
    return PerceptionResult(
        scene_empty=empty or rejection_reason is not None,
        rejection_reason=rejection_reason or ("empty" if empty else None),
        evidence_frame_id=evidence_frame_id,
        headline=headline_from(vision.headline or vision.description),
        caption=vision.description,
        subjects=subjects,
        primary_subject=_primary_subject(subjects, attributes, animal, detections, frame_detections),
        animal=animal,
        vehicle=vehicle,
        tags=tuple(vision.tags if tags is None else tags),
        detections=tuple(detections),
        timings_ms=dict(timings_ms or {}),
    )


async def _fetch(session: aiohttp.ClientSession, url: str) -> bytes:
    async with session.get(url) as resp:
        resp.raise_for_status()
        data = bytearray()
        async for chunk in resp.content.iter_chunked(1 << 16):
            data += chunk
            if len(data) > MAX_MEDIA_BYTES:
                raise ValueError(f"Media at {url} exceeds {MAX_MEDIA_BYTES} bytes")
        return bytes(data)


async def _load_images(
    req: PerceptionRequest, session: aiohttp.ClientSession | None
) -> tuple[list[bytes], bytes | None]:
    inline_frames = [f.inline_bytes() for f in req.frames]
    reference = req.idle_reference()
    urls = [f.media_url for f, data in zip(req.frames, inline_frames, strict=True) if data is None and f.media_url]
    if reference is None and req.idle_reference_url:
        urls.append(req.idle_reference_url)
    fetched: dict[str, bytes] = {}
    if urls:
        own = session is None
        session = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        try:
            fetched = dict(zip(urls, await asyncio.gather(*(_fetch(session, u) for u in urls)), strict=True))
        finally:
            if own:
                await session.close()
    images = []
    for frame, data in zip(req.frames, inline_frames, strict=True):
        if data is None:
            if not frame.media_url:
                raise ValueError(f"Frame {frame.id!r} has no image_bytes, image_base64 or media_url")
            data = fetched[frame.media_url]
        images.append(data)
    if reference is None and req.idle_reference_url:
        reference = fetched[req.idle_reference_url]
    return images, reference


def _subject_of(label: str, trigger_labels: Collection[str]) -> str | None:
    if label in SUBJECT_TYPES:
        return label
    # A class-agnostic box (frame differencing) belongs to the event's only trigger class.
    triggers = [t for t in trigger_labels if t in SUBJECT_TYPES]
    return triggers[0] if len(triggers) == 1 else None


def _spread(count: int, limit: int) -> list[int]:
    """Up to ``limit`` indices of ``count`` frames, spread from the first to the last."""
    if count <= limit:
        return list(range(count))
    if limit <= 1:
        return [0]
    return sorted({round(i * (count - 1) / (limit - 1)) for i in range(limit)})


def _subject_frames(
    boxes: Sequence[Sequence[BoundingBox]], limit: int, trigger_labels: Collection[str]
) -> list[int]:
    """Up to ``limit`` frames spread over the stretch where the detector saw a subject.

    A short stretch is padded with its nearest neighbors, so a subject that crosses the view in two
    frames of eight is still shown moving, and then gone, rather than once beside empty frames.
    """
    seen = [i for i, fb in enumerate(boxes) if any(_subject_of(b.label, trigger_labels) for b in fb)]
    if not seen:
        return _spread(len(boxes), limit)
    first, last = seen[0], seen[-1]
    if last - first + 1 >= limit:
        return [first + i for i in _spread(last - first + 1, limit)]
    # Ties go to the later frame, which shows where the subject went.
    nearest = sorted(range(len(boxes)), key=lambda i: (max(first - i, i - last, 0), i < first))
    return sorted(nearest[:limit])


def _drop_reflections(
    images: Sequence[bytes], reference: bytes, boxes: list[list[BoundingBox]]
) -> tuple[list[list[BoundingBox]], int]:
    kept: list[list[BoundingBox]] = []
    rejected = 0
    for image, frame_boxes in zip(images, boxes, strict=True):
        glare = _reflection_indices(image, reference, [b.xyxy for b in frame_boxes]) if frame_boxes else set()
        rejected += len(glare)
        kept.append([b for i, b in enumerate(frame_boxes) if i not in glare])
    return kept, rejected


def _overlap(a: BoundingBox, b: BoundingBox) -> float:
    """Intersection over the smaller box, so a tile's cut-off copy of a box also counts as one."""
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    smaller = min((a.x2 - a.x1) * (a.y2 - a.y1), (b.x2 - b.x1) * (b.y2 - b.y1))
    return w * h / smaller if w > 0 and h > 0 and smaller > 0 else 0.0


def _middle_out(indices: Sequence[int], limit: int) -> list[int]:
    """Up to ``limit`` of ``indices``, nearest their middle first; ties go to the later frame."""
    if limit <= 0 or not indices:
        return []
    start = max(0, (len(indices) - limit + 1) // 2)
    return list(indices[start : start + limit])


async def _detect_tiled_animals(
    detector: ObjectDetector,
    images: Sequence[bytes],
    boxes: list[list[BoundingBox]],
    cfg: DetectorConfig,
    indices: Collection[int],
) -> list[list[BoundingBox]]:
    """Add the animals a detector finds in 2x2 overlapping tiles of high-resolution frames in ``indices``.

    At most ``cfg.tile_max_frames`` frames are tiled, those nearest the middle. New boxes are untracked.
    """
    span = (1 + cfg.tile_overlap) / 2
    regions = [(x, y, x + span, y + span) for y in (0.0, 1 - span) for x in (0.0, 1 - span)]

    def tile_frames() -> list[tuple[int, list[bytes]]]:
        large = []
        for i in sorted(indices):
            with Image.open(BytesIO(images[i])) as frame:
                if max(frame.size) >= cfg.tile_min_side:
                    large.append(i)
        return [(i, crop_jpegs(images[i], regions, _TILE_MAX_SIDE)) for i in _middle_out(large, cfg.tile_max_frames)]

    tiled = await asyncio.to_thread(tile_frames)
    if not tiled:
        return boxes
    found = await detector.detect([tile for _, tiles in tiled for tile in tiles])
    merged = [list(frame_boxes) for frame_boxes in boxes]
    for n, (i, _) in enumerate(tiled):
        animals = [
            BoundingBox(
                "animal", x1 + b.x1 * (x2 - x1), y1 + b.y1 * (y2 - y1), x1 + b.x2 * (x2 - x1), y1 + b.y2 * (y2 - y1),
                b.confidence, subclass=b.subclass,
            )
            for (x1, y1, x2, y2), tile_boxes in zip(regions, found[n * len(regions):(n + 1) * len(regions)], strict=True)
            for b in tile_boxes
            if b.label == "animal"
        ]
        kept: list[BoundingBox] = []
        for box in sorted(animals, key=lambda b: -b.confidence):
            if all(_overlap(box, other) < 0.5 for other in kept):
                kept.append(box)
        merged[i].extend(kept)
    return merged


def _stationary(track: Sequence[BoundingBox]) -> bool:
    first = track[0]
    return all(
        max(abs(b.center_x - first.center_x), abs(b.y1 + b.y2 - first.y1 - first.y2) / 2) < _STATIC_CENTER_MOVE
        and max(abs((b.x2 - b.x1) - (first.x2 - first.x1)), abs((b.y2 - b.y1) - (first.y2 - first.y1)))
        < _STATIC_SIZE_CHANGE
        for b in track[1:]
    )


def _all_vehicles_stationary(detections: Sequence[BoundingBox], trigger_labels: Collection[str]) -> bool:
    """Require every vehicle to have a stationary track across multiple frames."""
    tracks: dict[int | None, list[BoundingBox]] = defaultdict(list)
    for box in detections:
        if _subject_of(box.label, trigger_labels) == "vehicle":
            tracks[box.track_id].append(box)
    return bool(tracks) and None not in tracks and all(len(t) >= 2 and _stationary(t) for t in tracks.values())


def _without_parked_claims(vision: VisionResult) -> VisionResult:
    """Remove unsupported claims that a vehicle is at rest."""

    mixed = {"person", "animal"}.intersection(vision.subjects or ())
    singular, plural, token = _MIXED_POSTURE if mixed else _VEHICLE_POSTURE

    def strip(text: str) -> str:
        cleaned, n1 = singular.subn("is in view", text)
        cleaned, n2 = plural.subn("are in view", cleaned)
        changed = bool(n1 or n2)

        def drop(match: re.Match[str]) -> str:
            nonlocal changed
            if match.group("neg"):
                return match.group(0)
            changed = True
            return ""

        cleaned = token.sub(drop, cleaned)
        if not changed:
            return text
        cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", _MULTI_SPACE_RE.sub(" ", cleaned)).strip()
        return cleaned[:1].upper() + cleaned[1:] if text[:1].isupper() else cleaned

    return replace(
        vision,
        description=strip(vision.description),
        headline=strip(vision.headline) if vision.headline else vision.headline,
        tags=[tag for tag in vision.tags if not token.search(tag)],
    )


def _tracked_through_view(
    boxes: Sequence[Sequence[BoundingBox]], kinds: Collection[str], trigger_labels: Collection[str]
) -> bool:
    """Whether the detector tracked one of ``kinds`` moving while it entered or left the view.

    Both are needed: night footage drops a parked car from single frames, or splits it into
    shifting partial boxes while it stays in view; neither alone shows a subject passing through.
    """
    for kind in kinds:
        tracks: dict[int, list[BoundingBox]] = defaultdict(list)
        missing = False
        for frame_boxes in boxes:
            found = [b for b in frame_boxes if _subject_of(b.label, trigger_labels) == kind]
            missing = missing or not found
            for box in found:
                if box.track_id is not None:
                    tracks[box.track_id].append(box)
        if missing and any(len(t) >= 2 and not _stationary(t) for t in tracks.values()):
            return True
    return False


def _names_a_species(vision: VisionResult, english: bool) -> bool:
    return bool(vision.animals) or (english and extract_vlm_animals(vision.description, vision.tags).has_specific_animal)


def _rejected(reason: str, detections: Sequence[BoundingBox], timings: dict[str, float]) -> PerceptionResult:
    """An empty or static event: no headline or caption, so hosts never publish scenery."""
    return PerceptionResult(
        scene_empty=True, rejection_reason=reason, detections=tuple(detections), timings_ms=timings
    )


async def analyze_event(
    req: PerceptionRequest,
    *,
    vision_client: VisionDescriber,
    detector: ObjectDetector | None = None,
    embedder: MultimodalEmbedder | None = None,
    config: EngineConfig | None = None,
    session: aiohttp.ClientSession | None = None,
    classifier: WildlifeClassifier | None = None,
    _slots: _InferenceSlots | None = None,
    _media: _Media | None = None,
) -> PerceptionResult:
    """Perceive one event: align frames, ground the VLM in close-ups, reconcile wildlife.

    ``vision_client`` is usually a :class:`~keystone_perception.vlm.VisionClient`. ``detector``
    fills in boxes when no frame carries any; the engine links them into tracks.
    ``embedder`` enables the CLIP-style species cross-check. ``session`` is reused to fetch
    ``media_url`` frames.
    """
    if not req.frames:
        raise ValueError("A perception request needs at least one frame")
    if req.mode not in PERCEPTION_MODES:
        raise ValueError(f"mode must be one of {PERCEPTION_MODES} (got {req.mode!r})")
    cfg = config or EngineConfig()
    timings: dict[str, float] = {}
    started = time.monotonic()

    def lap(name: str, since: float) -> float:
        now = time.monotonic()
        timings[name] = round((now - since) * 1000, 1)
        return now

    frames = tuple(sorted(req.frames, key=lambda f: f.timestamp_ms))
    req = replace(req, frames=frames)
    media = await _load_images(req, session) if _media is None else _media
    images, reference = media
    mark = lap("fetch", started)

    triggers = {t for t in req.trigger_labels if t in SUBJECT_TYPES}
    boxes = [list(f.boxes) for f in frames]
    if detector is None and req.options.detector == "motion_diff":
        motion = MotionDiffDetector(replace(cfg.detector, kind="motion_diff"), reference=reference)
        detector = _ServiceDetector(motion, _slots) if _slots is not None else motion
    inner_detector = detector.detector if isinstance(detector, _ServiceDetector) else detector
    detect = detector is not None and not any(boxes)
    if detect:
        with _adapter_failure("detector", media):
            boxes = [list(b) for b in await detector.detect(images)]
        mark = lap("detect", mark)
    # The frames the model will see (respecting both EngineConfig and VisionClient's own cap).
    vision_max_frames = getattr(getattr(vision_client, "config", None), "max_frames", cfg.vision.max_frames)
    max_frames = max(1, min(cfg.vision.max_frames, vision_max_frames))
    if req.mode == "live_fast":
        keep = [0]
    elif req.mode == "vehicle_delta":
        keep = sorted({0, len(frames) - 1})[:max_frames]
    else:
        keep = _subject_frames(boxes, max_frames, req.trigger_labels)
    if (
        detect
        and "animal" in triggers
        and cfg.detector.tile_min_side
        and cfg.detector.tile_max_frames > 0
        and not isinstance(inner_detector, MotionDiffDetector)
        and not any(_subject_of(b.label, req.trigger_labels) == "animal" for fb in boxes for b in fb)
    ):
        with _adapter_failure("detector", media):
            boxes = await _detect_tiled_animals(detector, images, boxes, cfg.detector, keep)
        mark = lap("detect_tiles", mark)

    if req.options.run_reflection_check and reference is not None and any(boxes):
        boxes, rejected = _drop_reflections(images, reference, boxes)
        mark = lap("reflection", mark)
        if rejected and not any(boxes):
            lap("total", started)
            return _rejected("reflection", (), timings)
    if detect and (
        getattr(inner_detector, "relink_tracks", False)
        or not any(b.track_id is not None for fb in boxes for b in fb)
    ):
        # Stateless detector boxes become tracks here, once glare is gone and with frame timestamps.
        boxes = link_tracks(boxes, [f.timestamp_ms for f in frames])

    all_boxes = boxes
    detections = [b for frame_boxes in boxes for b in frame_boxes]
    # From here on, keep only the frames the model will see, so close-ups, offsets and its
    # 1-based frame numbers all refer to them.
    frames = tuple(frames[i] for i in keep)
    images = [images[i] for i in keep]
    boxes = [boxes[i] for i in keep]

    timestamps = [f.timestamp_ms for f in frames]
    frame_keys = list(range(len(frames)))
    evidence = CaptionEvidence()
    if cfg.crops.enabled and req.mode == "full":
        untracked_obs = count(-1, -1)
        observations = [
            TrackObservation(
                subject, b.track_id if b.track_id is not None else next(untracked_obs), frame_idx, b.xyxy, b.confidence
            )
            for frame_idx, frame_boxes in enumerate(boxes)
            for b in frame_boxes
            if (subject := _subject_of(b.label, req.trigger_labels)) is not None
        ]
        evidence = select_caption_evidence(
            observations, frame_keys, cfg.vision.max_image_side,
            detail_size=cfg.crops.detail_size, detail_padding=cfg.crops.detail_padding,
        )
    regions = dict(evidence.details)
    # An animal track with no other trigger class (or no trigger labels at all).
    single_animal = evidence.single_subject == "animal" and triggers <= {"animal"}

    camera = (req.camera_hint or "").strip().rstrip(".")
    hint = " ".join(filter(None, (camera and f"Camera: {camera}.", *req.cross_camera_hints)))
    if position := evidence.position_hint(frame_keys):
        hint = f"{hint} {position}".strip()

    # Optional species cross-check on each animal box, independent of the VLM.
    clip_by_crop: dict[tuple[int, int], WildlifeResult] = {}
    if embedder is not None and cfg.wildlife.enabled:
        classifier = classifier or WildlifeClassifier(embedder, config=cfg.wildlife)
        untracked_clip = count(-1, -1)
        for i, (image, frame_boxes) in enumerate(zip(images, boxes, strict=True)):
            animals = [b for b in frame_boxes if _subject_of(b.label, req.trigger_labels) == "animal"]
            if not animals:
                continue
            with _adapter_failure("embedder", media):
                await classifier.warm()
                vectors = await embedder.embed_image_crops(image, [b.xyxy for b in animals])
                for box, vector in zip(animals, vectors, strict=True):
                    if (match := await classifier.classify(vector)) is not None:
                        clip_by_crop[box.track_id if box.track_id is not None else next(untracked_clip), i] = match
        mark = lap("embed", mark)
    clip_by_crop, clip_species = consolidate_wildlife_crops(clip_by_crop)
    if clip_species and not (regions and single_animal):
        labels = [w.species + (" (predator)" if w.is_predator else " (non-predator)") for w in clip_species.values()]
        hint = (
            f"{hint} Animal crop classifier suggests {', '.join(labels)} "
            "(verify visually and ignore if a different species is visible)."
        ).strip()

    common: dict[str, Any] = {
        "hint": hint,
        "people": [i.name for i in req.known_identities if i.kind == "person"],
        "vehicles": [i.name for i in req.known_identities if i.kind == "vehicle"],
        "mode": req.mode,
        "redact_pii": req.options.redact_pii,
        "language": req.options.language,
        "frame_layout": req.options.frame_layout,
        "focus_objects": list(req.trigger_labels),
    }
    if req.mode == "live_fast":
        vision = await vision_client.describe(images, summary_only=True, **common)
    else:
        vision = await vision_client.describe(
            images,
            frame_offsets_s=[(ts - timestamps[0]) / 1000.0 for ts in timestamps],
            **common,
            **(
                {
                    "detail_regions": regions,
                    "detail_size": cfg.crops.detail_size,
                    "detail_padding": cfg.crops.detail_padding,
                    "single_animal": single_animal,
                }
                if regions
                else {}
            ),
        )
    mark = lap("vision", mark)
    if req.options.redact_pii:
        vision = vision.redacted()
    direction = evidence.direction(frame_keys)
    subjects = set(vision.subjects or ())
    vehicle_subject = "vehicle" in subjects
    vehicle_frames = [
        i for i, frame in enumerate(all_boxes)
        if vehicle_subject and any(_subject_of(b.label, req.trigger_labels) == "vehicle" for b in frame)
    ]
    # A brief appearance between empty samples is itself movement, even without a second track point.
    transient = len(all_boxes) > 1 and len(vehicle_frames) == 1
    words = set(tokenize_words(vision.description)) if vehicle_subject else set()
    activity = bool(vision.attributes.get("carrier") or words & DELIVERY_TOKENS or words & _MOVING_WORDS)
    # A carrier or a described action keeps the event even when the vehicle stays put.
    parked_only = (
        req.mode == "full"
        and len(vehicle_frames) >= 2
        and not activity
        and not words.isdisjoint(_PARKED_WORDS)
        and subjects == {"vehicle"}
        and vision.vehicle_interaction in (None, "none")
        and _all_vehicles_stationary(detections, req.trigger_labels)
    )
    if vision.scene_empty or (vision.subjects == [] and not vision.animals):
        reason = "empty"
    elif parked_only or (
        vision.evidence_frame == 0 and not transient
        and not _tracked_through_view(all_boxes, subjects, req.trigger_labels)
    ):
        reason = "static_scene"
    else:
        reason = None
    if reason is not None:
        lap("total", started)
        return _rejected(reason, detections, timings)

    # With no detector or supplied boxes, only the model can compare the frames.
    sparse_vehicle = (
        vehicle_subject
        and (detect or bool(detections))
        and len(vehicle_frames) <= 1
        and not direction
        and not activity
    )
    if (vehicle_subject and len(frames) == 1) or sparse_vehicle:
        vision = _without_parked_claims(vision)

    english = req.options.language.strip().casefold() in {"", "en", "english"}
    language = "" if english else req.options.language
    confirmed = None
    if not clip_species and vision.animal_evidence != "absent" and set(vision.subjects or ()) == {"animal"}:
        animals = [b for frame in boxes for b in frame if b.label == "animal"]
        subclasses = {b.subclass for b in animals if b.subclass and b.confidence >= 0.45}
        if subclasses:
            confirmed, pet_tie = corroborated_species(
                subclasses,
                vision.animals or (),
                vision.description if english else "",
                vision.tags,
                animal_evidence=vision.animal_evidence,
            )
            # Only break a pet tie for a single track. Discard conflicting prose and tags together.
            if pet_tie:
                tracks = {b.track_id for b in animals}
                if english and (len(animals) == 1 or (len(tracks) == 1 and None not in tracks)):
                    vision = replace(
                        vision, description=f"{confirmed.capitalize()} in view.", headline=None,
                        tags=[confirmed], animals=[confirmed],
                    )
                else:
                    confirmed = None
    if regions and single_animal:
        outcome = assess_animal_detail(
            vision.animal_evidence, vision.animals, vision.subjects,
            vision.description if english else "", vision.tags, {confirmed} if confirmed else set(clip_species),
            features=vision.visible_features, basis=vision.evidence_basis,
            supporting_frames=vision.supporting_frames,
        )
        if outcome in ("uncertain", "conflict", "absent"):
            clip_by_crop.clear()
            clip_species.clear()
            confirmed = None
            vision = vision.without_species(absent=outcome == "absent", language=language)
    elif (
        set(vision.subjects or ()) == {"animal"} and not clip_species
        and not confirmed and _names_a_species(vision, english)
    ):
        # No close-up or embedder backs the species, so the model must name the anatomy it saw.
        outcome = assess_animal_detail(
            vision.animal_evidence, vision.animals, vision.subjects,
            vision.description if english else "", vision.tags, set(),
            features=vision.visible_features, basis=vision.evidence_basis,
        )
        if outcome != "clear" or vision.evidence_basis != "anatomy":
            vision = vision.without_species(absent=False, language=language)
    reconciled = reconcile_wildlife_with_vlm(
        clip_species=clip_species,
        by_crop=clip_by_crop,
        description=vision.description,
        vlm_tags=vision.tags,
        vision_enabled=True,
        has_animal_detection="animal" in triggers or any(b.label == "animal" for b in detections),
        vocab=None,
        vlm_animals=vision.animals,
        vlm_subjects=vision.subjects,
        description_is_english=english,
    )
    if confirmed and not reconciled.species and not vision.animals:
        vision = replace(vision, animals=[confirmed])
    vision.description = with_detected_animals(vision.description, reconciled.append_species)

    detail_idx = min(evidence.details, default=None)
    if vision.evidence_frame and vision.evidence_frame <= len(frames):
        evidence_index = vision.evidence_frame - 1
    elif transient and vehicle_frames[0] in keep:
        evidence_index = keep.index(vehicle_frames[0])
    elif detail_idx is not None:
        evidence_index = detail_idx
    else:
        evidence_index = len(frames) // 2
    lap("total", started)
    result = result_from_vision(
        vision,
        wildlife=reconciled.species,
        clip_species=clip_species,
        detections=detections,
        frame_detections=boxes,
        evidence_frame_id=frames[evidence_index].id,
        direction=direction,
        single_subject=evidence.single_subject,
        timings_ms=timings,
    )
    return _rejected(result.rejection_reason or "empty", detections, timings) if result.scene_empty else result


class UnsupportedAdapterError(ValueError):
    """A request named a detector or embedder this service does not offer."""


class _InferenceSlots:
    """Allow at most ``limit`` model calls at once (0: no limit).

    A slot stays taken until the call's work finishes, even when the request awaiting it is
    cancelled: ONNX Runtime cannot stop a thread mid-inference, so freeing the slot then would let
    abandoned inference pile up behind it.
    """

    def __init__(self, limit: int) -> None:
        if limit < 0:
            raise ValueError("The concurrency limit must be 0 (none) or positive")
        self._semaphore = asyncio.Semaphore(limit) if limit else None
        self._in_flight: set[asyncio.Task[Any]] = set()

    async def run(self, call: Callable[[], Awaitable[Any]]) -> Any:
        semaphore = self._semaphore
        if semaphore is None:
            return await call()
        await semaphore.acquire()
        try:
            coro = call()
        except BaseException:
            semaphore.release()
            raise

        async def guarded() -> Any:
            try:
                return await coro
            finally:
                self._in_flight.discard(task)
                semaphore.release()

        task = asyncio.ensure_future(guarded())
        self._in_flight.add(task)
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        return await asyncio.shield(task)

    async def drain(self) -> None:
        """Wait for any still-running shielded inference tasks to finish."""
        while pending := [task for task in self._in_flight if not task.done()]:
            await asyncio.gather(*pending, return_exceptions=True)


class _ServiceDetector:
    """Serialize only the first inference, whether from warm-up or an event."""

    def __init__(self, detector: ObjectDetector, slots: _InferenceSlots) -> None:
        self.detector = detector
        self.slots = slots
        self._init: asyncio.Task[list[list[BoundingBox]]] | None = None
        self.ready = False

    async def _detect(self, frames: Sequence[bytes]) -> list[list[BoundingBox]]:
        return await self.slots.run(lambda: self.detector.detect(frames))

    def _start_init(self, frames: Sequence[bytes]) -> asyncio.Task[list[list[BoundingBox]]]:
        async def run() -> list[list[BoundingBox]]:
            try:
                boxes = await self._detect(frames)
                self.ready = True
                return boxes
            finally:
                if self._init is task:
                    self._init = None

        task = asyncio.ensure_future(run())
        self._init = task
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        return task

    async def _await_init(self) -> None:
        if self._init is None:
            return
        try:
            await asyncio.shield(self._init)
        except Exception:
            # A failed cold load does not taint waiting callers; they retry.
            return

    async def detect(self, frames: Sequence[bytes]) -> list[list[BoundingBox]]:
        while not self.ready:
            if self._init is not None:
                await self._await_init()
                continue
            return await asyncio.shield(self._start_init(frames))
        return await self._detect(frames)

    async def warm(self) -> None:
        while not self.ready:
            if self._init is not None:
                await self._await_init()
                continue
            jpeg, _, _ = encode_jpeg(Image.new("RGB", (64, 64)), 64)
            await asyncio.shield(self._start_init([jpeg]))
            return

    async def drain(self) -> None:
        while (task := self._init) is not None and not task.done():
            await asyncio.gather(task, return_exceptions=True)


class _ServiceEmbedder:
    """An embedder whose calls share the service's inference slots."""

    def __init__(self, embedder: MultimodalEmbedder, slots: _InferenceSlots) -> None:
        self.embedder = embedder
        self.slots = slots

    async def embed_text(self, text: str) -> list[float]:
        return await self.slots.run(lambda: self.embedder.embed_text(text))

    async def embed_image_crops(self, image: bytes, regions: list[Region]) -> list[list[float]]:
        return await self.slots.run(lambda: self.embedder.embed_image_crops(image, regions))


class PerceptionService:
    """Run :func:`analyze_event` with the detector and embedder each request's options name.

    ``motion_diff`` and ``none`` are built in. ``detectors`` and ``embedders`` map further names
    (``workers_ai_detr``, ``yolox``, ``clip``, ``workers_ai``) to factories, called once on
    first use so heavy local models load lazily. ``max_concurrent_analyses`` (0: no limit) caps how
    many requests run detection or crop embedding at once; vision model calls are not limited.
    """

    def __init__(
        self,
        vision_client: VisionDescriber,
        *,
        config: EngineConfig | None = None,
        detectors: Mapping[str, Callable[[], ObjectDetector]] | None = None,
        embedders: Mapping[str, Callable[[], MultimodalEmbedder]] | None = None,
        session: aiohttp.ClientSession | None = None,
        max_concurrent_analyses: int = 0,
    ) -> None:
        self.vision_client = vision_client
        self.config = config
        self.session = session
        self.max_concurrent_analyses = max_concurrent_analyses
        self._slots = _InferenceSlots(max_concurrent_analyses)
        self._factories: dict[str, Mapping[str, Callable[[], Any]]] = {
            "detector": dict(detectors or {}), "embedder": dict(embedders or {}),
        }
        self._built: dict[tuple[str, str], Any] = {}
        # Species prompt embeddings, kept per embedder so each event doesn't re-embed them.
        self._classifiers: dict[str, WildlifeClassifier] = {}
        self.preloaded: dict[str, list[str]] = {"detectors": [], "embedders": []}

    @property
    def available_detectors(self) -> list[str]:
        return ["none", "motion_diff", *self._factories["detector"]]

    @property
    def available_embedders(self) -> list[str]:
        return ["none", *self._factories["embedder"]]

    def _adapter(self, kind: str, name: str) -> Any:
        if name == "none" or (kind == "detector" and name == "motion_diff"):
            return None  # analyze_event builds motion_diff itself, with the request's idle frame
        factories = self._factories[kind]
        if name not in factories:
            available = self.available_detectors if kind == "detector" else self.available_embedders
            raise UnsupportedAdapterError(f"{kind} {name!r} is not available (available: {available})")
        if (kind, name) not in self._built:
            # Factories are synchronous. The detector and classifier lock their own lazy loads.
            adapter = factories[name]()
            if kind == "detector":
                adapter = _ServiceDetector(adapter, self._slots)
            else:
                wildlife = (self.config or EngineConfig()).wildlife
                # Prompt embeddings are a one-off per process (or cached on disk), so they skip the slots.
                self._classifiers[name] = WildlifeClassifier(adapter, config=wildlife)
                adapter = _ServiceEmbedder(adapter, self._slots)
            self._built[kind, name] = adapter
        return self._built[kind, name]

    async def warm(self, detectors: Sequence[str] = (), embedders: Sequence[str] = ()) -> dict[str, Any]:
        requested = {"detector": list(dict.fromkeys(detectors)), "embedder": list(dict.fromkeys(embedders))}
        for kind, names in requested.items():
            for name in names:
                if name not in self._factories[kind]:
                    raise UnsupportedAdapterError(f"Cannot warm {kind} {name!r}")
        timings = {}
        for kind, names in requested.items():
            for name in names:
                start = time.monotonic()
                adapter = self._adapter(kind, name)
                if kind == "detector":
                    await adapter.warm()
                else:
                    await self._classifiers[name].warm()
                warmed = self.preloaded[kind + "s"]
                if name not in warmed:
                    warmed.append(name)
                timings[name] = round((time.monotonic() - start) * 1000, 2)
        return {
            "warmed_detectors": requested["detector"],
            "warmed_embedders": requested["embedder"],
            "timings_ms": timings,
        }

    async def analyze(self, req: PerceptionRequest) -> PerceptionResult:
        name = req.options.embedder
        embedder = self._adapter("embedder", name)
        detector = self._adapter("detector", req.options.detector)
        run = partial(
            analyze_event, vision_client=self.vision_client, config=self.config, session=self.session,
            _slots=self._slots,
        )
        try:
            classifier = self._classifiers.get(name)
            return await run(req, detector=detector, embedder=embedder, classifier=classifier)
        except _AdapterFailure as failure:
            # A broken local model must not take the caption down with it. Local models run before
            # the vision call, so describing the frames again never bills it twice.
            LOG.exception("Perception adapters failed; describing the frames without them")
            media = failure.media
        plain = replace(req, options=replace(req.options, detector="none", embedder="none"))
        result = await run(plain, detector=None, embedder=None, classifier=None, _media=media)
        adapters = (("detector", req.options.detector), ("embedder", name))
        return replace(result, degraded=tuple(kind for kind, used in adapters if used != "none"))

    async def close(self) -> None:
        """Wait for in-flight inference, then close the adapters this service built."""
        await self._slots.drain()
        for adapter in tuple(self._built.values()):
            if isinstance(adapter, _ServiceDetector):
                await adapter.drain()
        for adapter in self._built.values():
            target = adapter.detector if isinstance(adapter, _ServiceDetector) else adapter.embedder
            if (close := getattr(target, "close", None)) is not None:
                await close()
        self._built.clear()
        self._classifiers.clear()
        for names in self.preloaded.values():
            names.clear()
