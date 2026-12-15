"""Single entrypoint: :func:`analyze_event` turns one event's frames into a PerceptionResult."""

from __future__ import annotations

import asyncio
import re
import time
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from io import BytesIO
from itertools import count
from typing import Any, Protocol

import aiohttp
from PIL import Image

from .adapters import MultimodalEmbedder, ObjectDetector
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
_MOVING_WORDS = frozenset(
    "arrive arrives arriving depart departs departing leave leaves leaving drive drives driving pull pulls "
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


async def _detect_tiled_animals(
    detector: ObjectDetector,
    images: Sequence[bytes],
    boxes: list[list[BoundingBox]],
    cfg: DetectorConfig,
    indices: Collection[int],
) -> list[list[BoundingBox]]:
    """Add the animals a detector finds in 2x2 overlapping tiles of each high-resolution frame in ``indices``."""
    span = (1 + cfg.tile_overlap) / 2
    regions = [(x, y, x + span, y + span) for y in (0.0, 1 - span) for x in (0.0, 1 - span)]

    def tile_frames() -> list[tuple[int, list[bytes]]]:
        tiled = []
        for i in sorted(indices):
            with Image.open(BytesIO(images[i])) as frame:
                large = max(frame.size) >= cfg.tile_min_side
            if large:
                tiled.append((i, crop_jpegs(images[i], regions, _TILE_MAX_SIDE)))
        return tiled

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
    return link_tracks(merged)


def _stationary(track: Sequence[BoundingBox]) -> bool:
    first = track[0]
    return all(
        max(abs(b.center_x - first.center_x), abs(b.y1 + b.y2 - first.y1 - first.y2) / 2) < _STATIC_CENTER_MOVE
        and max(abs((b.x2 - b.x1) - (first.x2 - first.x1)), abs((b.y2 - b.y1) - (first.y2 - first.y1)))
        < _STATIC_SIZE_CHANGE
        for b in track[1:]
    )


def _parked_vehicles_only(
    vision: VisionResult, detections: Sequence[BoundingBox], trigger_labels: Collection[str]
) -> bool:
    """Whether the answer only describes parked vehicles, and every vehicle track stayed put.

    A carrier's vehicle, any described movement, or any vehicle seen in only one frame keeps the event.
    """
    words = set(tokenize_words(vision.description))
    if (
        set(vision.subjects or ()) != {"vehicle"}
        or vision.vehicle_interaction not in (None, "none")
        or vision.attributes.get("carrier")
        or words & DELIVERY_TOKENS
        or not words & _PARKED_WORDS
        or words & _MOVING_WORDS
    ):
        return False
    tracks: dict[int | None, list[BoundingBox]] = defaultdict(list)
    for box in detections:
        if _subject_of(box.label, trigger_labels) == "vehicle":
            tracks[box.track_id].append(box)
    return bool(tracks) and None not in tracks and all(len(t) >= 2 and _stationary(t) for t in tracks.values())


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
) -> PerceptionResult:
    """Perceive one event: align frames, ground the VLM in close-ups, reconcile wildlife.

    ``vision_client`` is usually a :class:`~keystone_perception.vlm.VisionClient`. ``detector``
    fills in boxes when no frame carries any. ``embedder`` enables the CLIP-style species
    cross-check. ``session`` is reused to fetch ``media_url`` frames.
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
    images, reference = await _load_images(req, session)
    mark = lap("fetch", started)

    triggers = {t for t in req.trigger_labels if t in SUBJECT_TYPES}
    boxes = [list(f.boxes) for f in frames]
    if detector is None and req.options.detector == "motion_diff":
        detector = MotionDiffDetector(replace(cfg.detector, kind="motion_diff"), reference=reference)
    detect = detector is not None and not any(boxes)
    if detect:
        boxes = [list(b) for b in await detector.detect(images)]
        mark = lap("detect", mark)
    # The frames the model will see.
    if req.mode == "live_fast":
        keep = [0]
    elif req.mode == "vehicle_delta":
        keep = sorted({0, len(frames) - 1})
    else:
        keep = _subject_frames(boxes, cfg.vision.max_frames, req.trigger_labels)
    if (
        detect
        and "animal" in triggers
        and cfg.detector.tile_min_side
        and not isinstance(detector, MotionDiffDetector)
        and not any(_subject_of(b.label, req.trigger_labels) == "animal" for fb in boxes for b in fb)
    ):
        boxes = await _detect_tiled_animals(detector, images, boxes, cfg.detector, keep)
        mark = lap("detect_tiles", mark)

    if req.options.run_reflection_check and reference is not None and any(boxes):
        boxes, rejected = _drop_reflections(images, reference, boxes)
        mark = lap("reflection", mark)
        if rejected and not any(boxes):
            lap("total", started)
            return _rejected("reflection", (), timings)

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

    hint = " ".join(filter(None, (req.camera_hint or "", *req.cross_camera_hints)))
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
    # Nothing there, or only static objects, lighting changes or shadows: nothing to report.
    if vision.scene_empty or (vision.subjects == [] and not vision.animals):
        reason = "empty"
    elif (
        vision.evidence_frame == 0 and not _tracked_through_view(all_boxes, vision.subjects or (), req.trigger_labels)
    ) or (req.mode == "full" and _parked_vehicles_only(vision, detections, req.trigger_labels)):
        reason = "static_scene"
    else:
        reason = None
    if reason is not None:
        lap("total", started)
        return _rejected(reason, detections, timings)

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
        direction=evidence.direction(frame_keys),
        single_subject=evidence.single_subject,
        timings_ms=timings,
    )
    return _rejected(result.rejection_reason or "empty", detections, timings) if result.scene_empty else result


class UnsupportedAdapterError(ValueError):
    """A request named a detector or embedder this service does not offer."""


class _ServiceDetector:
    """Serialize only the first inference, whether from warm-up or an event."""

    def __init__(self, detector: ObjectDetector) -> None:
        self.detector = detector
        self.lock = asyncio.Lock()
        self.ready = False

    async def detect(self, frames: Sequence[bytes]) -> list[list[BoundingBox]]:
        if not self.ready:
            async with self.lock:
                if not self.ready:
                    boxes = await self.detector.detect(frames)
                    self.ready = True
                    return boxes
        return await self.detector.detect(frames)

    async def warm(self) -> None:
        async with self.lock:
            if not self.ready:
                jpeg, _, _ = encode_jpeg(Image.new("RGB", (64, 64)), 64)
                await self.detector.detect([jpeg])
                self.ready = True


class PerceptionService:
    """Run :func:`analyze_event` with the detector and embedder each request's options name.

    ``motion_diff`` and ``none`` are built in. ``detectors`` and ``embedders`` map further names
    (``workers_ai_detr``, ``yolox``, ``clip``, ``workers_ai``) to factories, called once on
    first use so heavy local models load lazily.
    """

    def __init__(
        self,
        vision_client: VisionDescriber,
        *,
        config: EngineConfig | None = None,
        detectors: Mapping[str, Callable[[], ObjectDetector]] | None = None,
        embedders: Mapping[str, Callable[[], MultimodalEmbedder]] | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self.vision_client = vision_client
        self.config = config
        self.session = session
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
                adapter = _ServiceDetector(adapter)
            else:
                wildlife = (self.config or EngineConfig()).wildlife
                self._classifiers[name] = WildlifeClassifier(adapter, config=wildlife)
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
        return await analyze_event(
            req,
            vision_client=self.vision_client,
            detector=detector,
            embedder=embedder,
            config=self.config,
            session=self.session,
            classifier=self._classifiers.get(name),
        )

    async def close(self) -> None:
        """Close the adapters this service built (those with an async ``close()``)."""
        for adapter in self._built.values():
            target = adapter.detector if isinstance(adapter, _ServiceDetector) else adapter
            if (close := getattr(target, "close", None)) is not None:
                await close()
        self._built.clear()
        self._classifiers.clear()
        for names in self.preloaded.values():
            names.clear()
