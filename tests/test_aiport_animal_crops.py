"""Small-object motion crops, tracker pause-following, zone masking, and CLIP wildlife spotting."""

import asyncio
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from PIL import Image

from keystone.aiport import AiPortService, MotionCrops, PairedCameraState
from keystone.aiport_animal import _WILDLIFE_POSITIVE_PROMPTS, ClipAnimalSpotter, _is_reflection
from keystone.aiport_detector import (
    MOTION_GRID_SHAPE,
    Detection,
    MotionGate,
    SmartDetectTracker,
    SmartZone,
    build_motion_zone_mask,
    center_crop_box,
)
from keystone.config import AiPortConfig, Config, EmbeddingsConfig
from keystone.embedder import CLIP_DIM, OllamaTextEmbedder

SIZE = (640 / 1920, 640 / 1080)  # a model-input crop of a 1920 x 1080 snapshot frame
SQUIRREL = (0.685, 0.375, 0.715, 0.425)  # box around a 30-pixel blob at (0.7, 0.4)


def _jpeg(pixels: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _scene(*blobs: tuple[float, float, int], size: tuple[int, int] = (960, 540)) -> bytes:
    """Static textured frame with bright squares of ``blob_size`` pixels (at 960w scale) at normalized centers."""
    w, h = size
    y, x = np.indices((h, w))
    sx, sy = w / 960.0, h / 540.0
    pixels = 40 + (17 * (x // max(1, round(24 * sx))) + 29 * (y // max(1, round(18 * sy)))) % 60
    for bx, by, blob_size in blobs:
        cx, cy = round(bx * w), round(by * h)
        hx, hy = max(1, round(blob_size * sx / 2)), max(1, round(blob_size * sy / 2))
        pixels[max(0, cy - hy):min(h, cy + hy), max(0, cx - hx):min(w, cx + hx)] = 200
    return _jpeg(pixels)


def _gate(*frames: bytes) -> MotionGate:
    gate = MotionGate()
    gate.has_motion(_scene())
    for frame in (_scene(), _scene(), *frames):
        assert not gate.has_motion(frame)
    return gate


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def test_motion_blobs_find_compact_foreground_movers_and_drop_wakes_and_noise():
    gate = _gate(_scene((0.7, 0.4, 30)))
    [blob] = gate.motion_blobs(2)
    assert _center(blob) == pytest.approx((0.7, 0.4), abs=0.02)
    crop = center_crop_box(blob, *SIZE)
    assert (crop[2] - crop[0], crop[3] - crop[1]) == pytest.approx(SIZE)
    assert _center(crop) == pytest.approx((0.7, 0.4), abs=0.02)
    assert gate.motion_blobs(2, exclude=[SQUIRREL]) == []
    assert gate.motion_blobs(0) == []
    assert MotionGate().motion_blobs(1) == []

    # When an object vacates its old spot, the disoccluded wake has frame-to-frame motion
    # without background foreground and is dropped rather than stealing a crop slot.
    assert not gate.has_motion(_scene((0.3, 0.6, 30)))
    blobs = gate.motion_blobs(2)
    assert len(blobs) == 1
    assert _center(blobs[0]) == pytest.approx((0.3, 0.6), abs=0.02)

    # Two nearby movers produce two distinct tight boxes (never straddled onto dropped crop edges).
    two = _gate(_scene((0.25, 0.35, 30), (0.55, 0.35, 30))).motion_blobs(2)
    assert sorted(_center(b) for b in two) == [
        pytest.approx((0.25, 0.35), abs=0.02),
        pytest.approx((0.55, 0.35), abs=0.02),
    ]

    # Clamping near a frame corner keeps the centered crop inside [0, 1].
    [corner_blob] = _gate(_scene((0.97, 0.95, 30))).motion_blobs(1)
    assert center_crop_box(corner_blob, *SIZE) == pytest.approx((1 - SIZE[0], 1 - SIZE[1], 1.0, 1.0))

    # Scattered isolated single-cell speckles (16 cells total, none contiguous) do not trigger.
    scattered = _gate(_scene((0.7, 0.4, 30)))
    delta = np.zeros(MOTION_GRID_SHAPE, dtype=np.float32)
    for row in range(10, 90, 20):
        for col in range(10, 160, 40):
            delta[row, col] = 40.0
    scattered._last_local_delta = delta
    scattered._last_bg_delta = delta.copy()
    scattered._local_shift = 0.0
    assert scattered.motion_blobs(1, min_cells=8) == []
    assert scattered.motion_blobs(1, min_cells=0) != []  # min_cells <= 0 clamped safely


def test_motion_zone_mask_honors_smart_and_exclude_zones():
    gate = _gate(_scene((0.2, 0.2, 30), (0.7, 0.6, 30)))
    # Exclude zone covering top-left hides the (0.2, 0.2) mover, leaving only (0.7, 0.6).
    excl = [SmartZone(zone_id=1, polygon=[(0, 0), (400, 0), (400, 400), (0, 400)], object_types={"animal"})]
    mask = build_motion_zone_mask(MOTION_GRID_SHAPE, None, excl, {"animal"})
    blobs = gate.motion_blobs(2, mask=mask)
    assert len(blobs) == 1
    assert _center(blobs[0]) == pytest.approx((0.7, 0.6), abs=0.02)

    # Smart zone covering only the bottom-right half restricts motion proposals when no lines/loiter exist.
    smart = [SmartZone(zone_id=2, polygon=[(500, 400), (1000, 400), (1000, 1000), (500, 1000)], object_types={"animal"})]
    mask_smart = build_motion_zone_mask(MOTION_GRID_SHAPE, smart, [], {"animal"})
    blobs_smart = gate.motion_blobs(2, mask=mask_smart)
    assert len(blobs_smart) == 1
    assert _center(blobs_smart[0]) == pytest.approx((0.7, 0.6), abs=0.02)

    # A small mover straddling a smart-zone boundary whose bottom-center enters the zone keeps
    # all its motion cells intact instead of being clipped below min_cells.
    boundary_gate = _gate(_scene((0.7, 0.485, 30)))
    boundary_zone = [SmartZone(zone_id=3, polygon=[(500, 500), (1000, 500), (1000, 1000), (500, 1000)], object_types={"animal"})]
    boundary_mask = build_motion_zone_mask(MOTION_GRID_SHAPE, boundary_zone, [], {"animal"})
    boundary_blobs = boundary_gate.motion_blobs(2, mask=boundary_mask)
    assert len(boundary_blobs) == 1
    assert _center(boundary_blobs[0]) == pytest.approx((0.7, 0.485), abs=0.02)

    # An exclude zone covering the blob's center still rejects it even when its bottom-center enters an allow zone.
    center_excl = [SmartZone(zone_id=4, polygon=[(500, 400), (1000, 400), (1000, 505), (500, 505)], object_types={"animal"})]
    both_mask = build_motion_zone_mask(MOTION_GRID_SHAPE, boundary_zone, center_excl, {"animal"})
    assert boundary_gate.motion_blobs(2, mask=both_mask) == []

    # With tripwires/loiter zones active, smart zones do not suppress outside-zone motion.
    mask_lines = build_motion_zone_mask(MOTION_GRID_SHAPE, smart, [], {"animal"}, has_lines_or_loiter=True)
    assert mask_lines is None


class _CropDetector:
    def __init__(self, crop_finds: list[Detection], *, whole_finds: list[Detection] | None = None) -> None:
        self.crop_finds = crop_finds
        self.nms_threshold = 0.45
        self.detect = AsyncMock(return_value=list(whole_finds or []))
        self.detect_crops = AsyncMock(
            side_effect=lambda _image, _crops, **_kwargs: list(self.crop_finds)
        )

    async def prepare(self) -> None:
        return None

    def crop_size_for_dimensions(self, _w: int, _h: int) -> tuple[float, float]:
        return SIZE

    def crop_size(self, _image: bytes) -> tuple[float, float]:
        return SIZE


def _service(tmp_path, detector, *, motion_crops=1, crop_types=None, clip_animals=False, embedder=None):
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.enabled = True
    cfg.aiport.motion_crops = motion_crops
    if crop_types is not None:
        cfg.aiport.motion_crop_types = list(crop_types)
    cfg.aiport.motion_crop_clip_animals = clip_animals
    cfg.aiport.snapshot_max_width = 0
    cfg.acceleration.ffmpeg_hwaccel = "none"
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=detector, embedder=embedder)
    cam = PairedCameraState(device_id="COOP", stream_url="rtsp://localhost/coop")
    cam.tracker = SmartDetectTracker(device_id=cam.device_id, snapshots=svc.snapshots)
    svc._cameras[cam.device_id] = cam
    return svc, cam


def _det(box, confidence=0.70, kind="animal", *, from_crop=True, clip_verified=False):
    x1, y1, x2, y2 = box
    box_1000 = (round(x1 * 1000), round(y1 * 1000), max(1, round((x2 - x1) * 1000)), max(1, round((y2 - y1) * 1000)))
    return Detection(kind, confidence, box_1000, box, from_crop=from_crop, clip_verified=clip_verified)


def test_tracker_rejects_static_foreground_crop_but_confirms_moving_then_pausing_and_abrupt_stop():
    tracker = SmartDetectTracker(device_id="COOP", snapshots=SimpleNamespace(put=lambda *a: None))
    jpeg = _scene()
    # 1. Static foreground object (never moved: box_motion=False, box_fg=True) NEVER confirms, even at conf=0.95!
    static_box = (0.2, 0.2, 0.24, 0.28)
    evs = tracker.update(
        [_det(static_box, confidence=0.95, from_crop=True)],
        jpeg,
        wall_ms=1000,
        stream_ms=1000,
        box_motion_fn=lambda _b: False,
        box_foreground_fn=lambda _b: True,
    )
    assert evs == []
    assert tracker.crop_focus_boxes({"animal"}, 2) == []

    # 2. Moving crop animal (conf=0.65 < instant_confirm_conf=0.80) pauses on frame 2 -> confirms!
    evs1 = tracker.update(
        [_det(SQUIRREL, confidence=0.65, from_crop=True)],
        jpeg,
        wall_ms=2000,
        stream_ms=2000,
        box_motion_fn=lambda _b: True,
        box_foreground_fn=lambda _b: True,
    )
    assert evs1 == []  # tentative hit 1
    assert tracker.crop_focus_boxes({"animal"}, 2) == [SQUIRREL]

    evs2 = tracker.update(
        [_det(SQUIRREL, confidence=0.68, from_crop=True)],
        jpeg,
        wall_ms=2500,
        stream_ms=2500,
        box_motion_fn=lambda _b: False,  # paused!
        box_foreground_fn=lambda _b: True,
    )
    assert [e["edgeType"] for e in evs2] == ["enter"]
    tid = evs2[0]["descriptors"][0]["trackerID"]

    # 3. 1-frame miss during leave_grace retains crop focus so the next frame still scans it.
    tracker.update([], jpeg, wall_ms=3000, stream_ms=3000, box_motion_fn=lambda _b: False, box_foreground_fn=lambda _b: True)
    assert tracker.crop_focus_boxes({"animal"}, 2) == [SQUIRREL]

    # 4. Fast sprint then abrupt stop stays on the SAME tracker ID instead of flying past the gate.
    jumped = (0.50, 0.30, 0.53, 0.35)
    tracker.update(
        [_det(jumped, confidence=0.72, from_crop=True)],
        jpeg,
        wall_ms=3500,
        stream_ms=3500,
        box_motion_fn=lambda _b: True,
        box_foreground_fn=lambda _b: True,
    )
    evs_stop = tracker.update(
        [_det(jumped, confidence=0.74, from_crop=True)],
        jpeg,
        wall_ms=4000,
        stream_ms=4000,
        box_motion_fn=lambda _b: False,
        box_foreground_fn=lambda _b: True,
    )
    assert evs_stop and evs_stop[0]["descriptors"][0]["trackerID"] == tid

    # 5. Once stationary_timeout expires (2x for moved animal = 24s), focus clears and leave emits.
    leave = tracker.update(
        [_det(jumped, confidence=0.74, from_crop=True)],
        jpeg,
        wall_ms=30_000,
        stream_ms=30_000,
        box_motion_fn=lambda _b: False,
        box_foreground_fn=lambda _b: True,
    )
    assert any(e["edgeType"] == "leave" for e in leave)
    assert tracker.crop_focus_boxes({"animal"}, 2) == []


def test_abrupt_stop_fallback_does_not_steal_whole_frame_person_id_and_waking_baseline_keeps_crop_focus():
    jpeg = _scene()
    # C1: Two whole-frame person tracks crossing paths — person 2 stepping into person 1's old box
    # must keep its own tracker ID rather than stealing person 1's ID via overlap fallback.
    tracker = SmartDetectTracker(device_id="COOP", snapshots=SimpleNamespace(put=lambda *a: None))
    p1_boxes = [(0.10, 0.30, 0.16, 0.70), (0.20, 0.30, 0.26, 0.70), (0.30, 0.30, 0.36, 0.70)]
    p2_boxes = [(0.00, 0.30, 0.06, 0.70), (0.10, 0.30, 0.16, 0.70), (0.20, 0.30, 0.26, 0.70)]
    tids_by_frame = []
    for step in range(3):
        evs = tracker.update(
            [
                _det(p1_boxes[step], 0.90, kind="person", from_crop=False),
                _det(p2_boxes[step], 0.90, kind="person", from_crop=False),
            ],
            jpeg,
            wall_ms=1000 + step * 500,
            stream_ms=1000 + step * 500,
        )
        tids_by_frame.append({tuple(d["coord"]): d["trackerID"] for e in evs for d in e["descriptors"]})
    # On step 3, person 1 leaves view and person 2 steps straight into person 1's step-2 spot (0.30..0.36).
    tracker.update(
        [_det((0.30, 0.30, 0.36, 0.70), 0.90, kind="person", from_crop=False)],
        jpeg,
        wall_ms=2500,
        stream_ms=2500,
    )
    p1_tid = tids_by_frame[0][(100, 300, 60, 400)]
    p2_tid = tids_by_frame[0][(0, 300, 60, 400)]
    assert tracker._tracks[p2_tid].missed_frames == 0
    assert tracker._tracks[p2_tid].box_norm == (0.30, 0.30, 0.36, 0.70)
    assert tracker._tracks[p1_tid].missed_frames == 1

    # C3: A baseline (whole-frame) stationary track woken by a crop detection retains from_crop=True
    # so crop_focus_boxes keeps following it if it pauses again.
    wake_tracker = SmartDetectTracker(device_id="COOP", snapshots=SimpleNamespace(put=lambda *a: None))
    wake_tracker.seed_baseline([_det(SQUIRREL, 0.90, from_crop=False)], wall_ms=1000)
    # Shift half a box width: IoU = 0.333 (> 0.25 match gate, < 0.45 immediate wake).
    shifted = (SQUIRREL[0] + 0.015, SQUIRREL[1], SQUIRREL[2] + 0.015, SQUIRREL[3])
    evs_wake = wake_tracker.update(
        [_det(shifted, 0.75, from_crop=True)],
        jpeg,
        wall_ms=1500,
        stream_ms=1500,
    )
    assert [e["edgeType"] for e in evs_wake] == ["enter"]
    assert wake_tracker.crop_focus_boxes({"animal"}, 2) == [shifted]


async def test_crop_pass_filters_types_dedupes_by_iou_and_passes_highres_to_verifier(tmp_path):
    hen = _det((0.30, 0.50, 0.45, 0.80), 0.9, from_crop=False)
    # hen_shifted overlaps hen with IoU = 0.483 >= 0.45 even though its center (0.4525) sits outside hen's x2 (0.45).
    hen_shifted = _det((0.305, 0.50, 0.60, 0.80), 0.7)
    person = _det(SQUIRREL, 0.8, kind="person")
    detector = _CropDetector([_det(SQUIRREL, 0.72), person, hen_shifted], whole_finds=[hen])
    svc, cam = _service(tmp_path, detector, motion_crops=1, crop_types=["animal"])
    svc.config.aiport.animal_clip_verify = True
    seen_verify_frames: list[bytes] = []

    async def spy_filter(frame_bytes, dets, recent, now, *, filter_fn=None):
        seen_verify_frames.append(frame_bytes)
        return dets

    svc.animal_verifier.filter = spy_filter  # type: ignore[method-assign]
    gate = _gate(_scene((0.7, 0.4, 30)))
    hi_res = _scene((0.7, 0.4, 30), size=(1920, 1080))
    crops = MotionCrops(gate, hi_res, SIZE, (1920, 1080), frozenset({"animal"}))

    dets = await svc._detect_objects(cam, b"lowres-960", 1.0, [], crops)
    assert [d.box_norm for d in dets] == [hen.box_norm, SQUIRREL]
    assert seen_verify_frames == [hi_res, hi_res]

    # C5: A whole-frame false-positive animal rejected by the verifier must not suppress a valid crop.
    fp_cover = _det((0.65, 0.34, 0.75, 0.46), 0.70, from_crop=False)
    crop_squirrel = _det(SQUIRREL, 0.74, from_crop=True)
    detector_fp = _CropDetector([crop_squirrel], whole_finds=[fp_cover])
    svc_fp, cam_fp = _service(tmp_path, detector_fp, motion_crops=1, crop_types=["animal"])
    svc_fp.config.aiport.animal_clip_verify = True

    async def reject_whole_only(_frame, candidates, _recent, _now, *, filter_fn=None):
        return [d for d in candidates if d.from_crop]

    svc_fp.animal_verifier.filter = reject_whole_only  # type: ignore[method-assign]
    found_after_fp = await svc_fp._detect_objects(cam_fp, b"lowres-960", 1.0, [], crops)
    assert [d.box_norm for d in found_after_fp] == [SQUIRREL]
    assert detector_fp.detect_crops.await_count == 1

    # Opting into motion_crop_types=["animal", "person"] keeps person detections too.
    crops_both = MotionCrops(gate, hi_res, SIZE, (1920, 1080), frozenset({"animal", "person"}))
    extra_both = await svc._detect_in_motion_crops(cam, crops_both, [hen])
    assert sorted(d.object_type for d in extra_both) == ["animal", "person"]


def _unit_vec(index: int) -> list[float]:
    vec = [0.0] * CLIP_DIM
    vec[index] = 1.0
    return vec


class _FakeClipEmbedder:
    model_name = "fake-clip"
    dimensions = CLIP_DIM

    def __init__(self, image_vecs: dict[bytes, list[float]]) -> None:
        self.image_vecs = image_vecs
        self.calls = 0

    async def prepare(self) -> None:
        return None

    async def embed_text(self, text: str) -> list[float]:
        return [await self.embed_texts_batch([text])][0][0]

    async def embed_texts_batch(self, texts, *, batch_size: int = 128):
        pos = set(_WILDLIFE_POSITIVE_PROMPTS)
        return [_unit_vec(0) if t in pos else _unit_vec(1) for t in texts]

    async def embed_image_crops(self, image_bytes: bytes, regions):
        self.calls += 1
        return [self.image_vecs[image_bytes] for _ in regions]

    async def close(self) -> None:
        return None


async def test_clip_animal_spotter_detects_wildlife_rejects_unchanged_foliage_and_skips_verifier():
    # Squirrel crop aligns strongly with positive prompt axis 0; quiet reference is axis 1 (background).
    squirrel_vec = [0.60, 0.20] + [0.0] * (CLIP_DIM - 2)
    foliage_vec = [0.40, 0.30] + [0.0] * (CLIP_DIM - 2)
    bg_vec = [0.10, 0.90] + [0.0] * (CLIP_DIM - 2)
    # Foliage looks almost identical to its quiet reference (cos_bg ~ 1.0, gain ~ 0).
    embedder = _FakeClipEmbedder({b"squirrel": squirrel_vec, b"bg": bg_vec, b"foliage": foliage_vec, b"foliage_bg": foliage_vec})
    cfg = AiPortConfig(motion_crops=1, motion_crop_types=["animal"], motion_crop_clip_animals=True)
    spotter = ClipAnimalSpotter(cfg, embedder)
    assert spotter.enabled is True

    [det] = await spotter.spot(b"squirrel", b"bg", [SQUIRREL], img_size=(1920, 1080))
    assert det.object_type == "animal"
    assert det.from_crop is True and det.clip_verified is True
    assert 0.58 <= det.confidence <= 0.75  # strictly below instant_confirm_conf (0.80)

    # Unchanged scenery / swaying foliage matching its quiet reference is rejected.
    assert await spotter.spot(b"foliage", b"foliage_bg", [SQUIRREL], img_size=(1920, 1080)) == []
    assert spotter.matched == 1 and spotter.rejected == 1

    # C6: Two nearby blobs on one animal share overlapping padded CLIP crops -> emit only one detection,
    # while two distant animals still emit two detections.
    nearby_a = (0.50, 0.50, 0.512, 0.520)
    nearby_b = (0.52, 0.50, 0.532, 0.520)
    distant = (0.10, 0.10, 0.115, 0.125)
    deduped = await spotter.spot(b"squirrel", b"bg", [nearby_a, nearby_b], img_size=(1920, 1080))
    assert len(deduped) == 1
    assert deduped[0].box_norm == nearby_a
    separate = await spotter.spot(b"squirrel", b"bg", [nearby_a, distant], img_size=(1920, 1080))
    assert len(separate) == 2

    # Text-only or missing embedder gracefully disables spotting.
    assert ClipAnimalSpotter(cfg, None).enabled is False
    assert ClipAnimalSpotter(cfg, OllamaTextEmbedder(EmbeddingsConfig(backend="ollama"))).enabled is False

    # AnimalVerifier skips detections already marked clip_verified=True (no redundant CLIP pass).
    verify_cfg = AiPortConfig(animal_clip_verify=True, animal_clip_positive_prompts=["a dog"], animal_clip_negative_prompts=["a leaf"])
    from keystone.aiport_animal import AnimalVerifier

    verify_embedder = _FakeClipEmbedder({b"squirrel": bg_vec})  # would reject if called
    verifier = AnimalVerifier(verify_cfg, verify_embedder)
    kept = await verifier.filter(b"squirrel", [det], [], 1.0)
    assert kept == [det]
    assert verify_embedder.calls == 0


def _clip_vec(pos: float, neg: float, *, shared_ortho: float | None = None) -> list[float]:
    """Unit CLIP vector with exact positive (axis 0) and negative (axis 1) dot products."""
    vec = [0.0] * CLIP_DIM
    vec[0] = pos
    vec[1] = neg
    rem = max(0.0, 1.0 - pos * pos - neg * neg)
    if shared_ortho is not None:
        vec[2] = shared_ortho
        vec[3] = max(0.0, rem - shared_ortho * shared_ortho) ** 0.5
    else:
        vec[2] = rem ** 0.5
    return vec


async def test_clip_animal_spotter_rejects_shadow_shifts_and_strictly_gates_missing_reference():
    # Sun-to-shadow shift over a static rock/bush drops cos_bg below 0.92 and raises margin_gain,
    # yet positive animal likeness decreases (gain < 0) -> must be rejected unconditionally.
    rock_sun_ref = _clip_vec(0.23, 0.225)
    rock_shaded = _clip_vec(0.22, 0.175, shared_ortho=0.80)
    # Slight positive gain (+0.01) with weak margin_gain (+0.005 < 0.02) is also rejected.
    weak_ref = _clip_vec(0.21, 0.18)
    weak_curr = _clip_vec(0.22, 0.185, shared_ortho=0.80)
    # Without a quiet reference, ambiguous rock/shadow scores fail the stricter threshold while
    # an unambiguous wildlife crop still passes.
    ambiguous_unref = _clip_vec(0.22, 0.18)
    clear_unref = _clip_vec(0.26, 0.18)
    # Real wildlife entering a scene improves both pos (+0.02) and margin (+0.04) over reference.
    real_ref = _clip_vec(0.20, 0.20)
    real_curr = _clip_vec(0.22, 0.18, shared_ortho=0.80)

    embedder = _FakeClipEmbedder({
        b"rock_sun_ref": rock_sun_ref,
        b"rock_shaded": rock_shaded,
        b"weak_ref": weak_ref,
        b"weak_curr": weak_curr,
        b"ambiguous_unref": ambiguous_unref,
        b"clear_unref": clear_unref,
        b"real_ref": real_ref,
        b"real_curr": real_curr,
    })
    cfg = AiPortConfig(motion_crops=1, motion_crop_types=["animal"], motion_crop_clip_animals=True)
    spotter = ClipAnimalSpotter(cfg, embedder)

    assert await spotter.spot(b"rock_shaded", b"rock_sun_ref", [SQUIRREL], img_size=(1920, 1080)) == []
    assert await spotter.spot(b"weak_curr", b"weak_ref", [SQUIRREL], img_size=(1920, 1080)) == []
    assert await spotter.spot(b"ambiguous_unref", None, [SQUIRREL], img_size=(1920, 1080)) == []
    assert len(await spotter.spot(b"clear_unref", None, [SQUIRREL], img_size=(1920, 1080))) == 1
    assert len(await spotter.spot(b"real_curr", b"real_ref", [SQUIRREL], img_size=(1920, 1080))) == 1


@pytest.mark.parametrize(("current_scale", "ref_scale"), [(1, 1), (2, 1), (1, 2)])
async def test_clip_spotter_rejects_translucent_glare_but_keeps_opaque_animal_in_same_frame(current_scale, ref_scale):
    # Both patches brighten by the same amount and pass the CLIP checks. Only the
    # reflection preserves the texture of the ground in the changed pixels.
    rng = np.random.default_rng(23)
    ground = rng.integers(25, 85, size=(360, 640))
    frame = ground.copy()
    # At the original resolution the overlapping context crops would keep only the first match.
    frame[100:130, 100:130] += 55
    frame[100:130, 145:175] = rng.integers(80, 140, size=(30, 30))
    # An ONVIF idle reference can be a detector frame paired with a larger snapshot.
    ref = _jpeg(ground.repeat(ref_scale, axis=0).repeat(ref_scale, axis=1))
    image = _jpeg(frame.repeat(current_scale, axis=0).repeat(current_scale, axis=1))
    glare = (95 / 640, 95 / 360, 135 / 640, 135 / 360)
    animal = (140 / 640, 95 / 360, 180 / 640, 135 / 360)
    embedder = _FakeClipEmbedder({ref: _unit_vec(1), image: _unit_vec(0)})
    spotter = ClipAnimalSpotter(AiPortConfig(motion_crops=2), embedder)

    found = await spotter.spot(image, ref, [glare, animal], img_size=(640 * current_scale, 360 * current_scale))
    assert [d.box_norm for d in found] == [animal]
    assert (spotter.checked, spotter.rejected, spotter.matched, spotter.skipped) == (2, 1, 1, 0)
    assert spotter.status()["reflections"] == 1
    assert embedder.calls == 2


@pytest.mark.parametrize(("gain", "shift"), [(1, 45), (1.5, 0)])
async def test_clip_spotter_keeps_dark_animal_during_exposure_increase(gain, shift):
    ground = np.random.default_rng(17).integers(25, 85, size=(360, 640))
    ground[:180, :240] += 70  # Brighter than the scene median, so a gain needs more than a fixed offset.
    frame = ground * gain + shift
    # Brightened ground around a small opaque animal still has the reference texture.
    frame[110:130, 110:130] = 20
    ref, image = _jpeg(ground), _jpeg(frame)
    animal = (100 / 640, 100 / 360, 140 / 640, 140 / 360)
    embedder = _FakeClipEmbedder({ref: _unit_vec(1), image: _unit_vec(0)})
    spotter = ClipAnimalSpotter(AiPortConfig(motion_crops=1), embedder)
    found = await spotter.spot(image, ref, [animal], img_size=(640, 360))
    assert [d.box_norm for d in found] == [animal]
    assert spotter.status()["reflections"] == 0


def test_reflection_requires_brightening_and_resolved_texture_in_the_changed_pixels():
    pixels = np.random.default_rng(5).integers(60, 140, size=(80, 80), dtype=np.uint8)
    reference = Image.fromarray(pixels)
    frame = pixels.copy()
    frame[26:54, 26:54] = 230  # Opaque white animal against otherwise identical ground.
    assert not _is_reflection(Image.fromarray(frame), reference)
    assert not _is_reflection(Image.fromarray(pixels - 40), reference)
    assert not _is_reflection(Image.fromarray(pixels + 8), reference)
    assert not _is_reflection(Image.new("L", (80, 80), 130), Image.new("L", (80, 80), 50))
    assert not _is_reflection(Image.fromarray(pixels[:6, :6] + 60), reference.crop((0, 0, 6, 6)))


def test_reflection_moves_across_a_reference_already_containing_glare():
    ground = np.random.default_rng(8).integers(30, 95, size=(64, 64), dtype=np.uint8)
    previous = ground.copy()
    previous[:, :24] += 60
    current = ground.copy()
    current[:, 28:] += 50
    assert _is_reflection(Image.fromarray(current), Image.fromarray(previous))


async def test_spotter_keeps_matches_without_comparable_reference_pixels():
    image = _scene((0.7, 0.4, 30))
    different_aspect = _scene(size=(640, 480))
    embedder = _FakeClipEmbedder({image: _unit_vec(0), different_aspect: _unit_vec(1), b"invalid": _unit_vec(1)})
    spotter = ClipAnimalSpotter(AiPortConfig(motion_crops=1), embedder)
    for ref in (None, different_aspect, b"invalid"):
        assert len(await spotter.spot(image, ref, [SQUIRREL], img_size=(960, 540))) == 1
    assert spotter.status()["reflections"] == 0


async def test_baseline_seeds_quiet_ref_for_windy_rtsp_camera(tmp_path, monkeypatch):
    """Non-ONVIF RTSP cameras seed quiet_ref on baseline frame 1 so frame 2 never runs unreferenced."""
    detector = _CropDetector([])
    embedder = _FakeClipEmbedder({})
    svc, cam = _service(tmp_path, detector, motion_crops=1, clip_animals=True, embedder=embedder)
    seen_refs: list[bytes | None] = []

    async def spy_spot(image, ref_image, boxes, *, img_size):
        seen_refs.append(ref_image)
        return []

    svc.animal_spotter.spot = spy_spot  # type: ignore[method-assign]
    still = _scene()
    # Same pixels as `still` with a distinct JPEG COM marker so byte equality distinguishes the refresh.
    still_later = still[:2] + b"\xff\xfe\x00\x07later" + still[2:]
    moved = _scene((0.7, 0.4, 30))
    # Frame 1 seeds quiet_ref=still; frame 2 jumps past quiet_ref_interval + forced_infer while a
    # small animal blob arrives (must NOT overwrite quiet_ref with `moved`); frame 3 is a genuinely
    # quiet forced-inference frame that refreshes quiet_ref to `still_later`; frame 4 sees the refresh.
    frames_seq = [
        (10.0, still),
        (100.0, moved),
        (200.0, still_later),
        (201.0, moved),
    ]
    idx = 0
    mono = [10.0]

    async def read(_size):
        nonlocal idx
        if idx >= len(frames_seq):
            svc._cameras.clear()
            return b""
        mono[0], frame = frames_seq[idx]
        idx += 1
        return frame

    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr("keystone.aiport.time.monotonic", lambda: mono[0])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    monkeypatch.setattr("keystone.aiport.build_analyzer_ffmpeg_args", lambda **kw: ["ffmpeg"])
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=2)
    assert seen_refs == [still, still_later]

    # C1: Even when raw motion_blobs(1) is empty on a forced-inference frame (e.g. a detected
    # object's mask splits/exposes a compact wildlife blob inside _detect_in_motion_crops),
    # CLIP must still compare against the prior clean quiet_ref rather than the current frame.
    person_box = (0.10, 0.10, 0.45, 0.90)
    person_det = _det(person_box, confidence=0.90, kind="person", from_crop=False)
    detector2 = _CropDetector([], whole_finds=[person_det])
    svc2, cam2 = _service(tmp_path / "c1", detector2, motion_crops=1, clip_animals=True, embedder=embedder)
    seen_c1_refs: list[bytes | None] = []

    async def spy_spot_c1(image, ref_image, boxes, *, img_size):
        seen_c1_refs.append(ref_image)
        return []

    svc2.animal_spotter.spot = spy_spot_c1  # type: ignore[method-assign]
    # Simulate a forced-inference frame where raw motion_blobs(1) without exclude returns [],
    # while excluding the detected person box exposes the squirrel blob.
    def fake_blobs(self, limit, exclude=(), **kw):
        return [SQUIRREL] if exclude else []

    monkeypatch.setattr(MotionGate, "motion_blobs", fake_blobs)
    c1_seq = [(10.0, still), (100.0, still_later)]
    c1_idx = 0
    c1_mono = [10.0]

    async def read_c1(_size):
        nonlocal c1_idx
        if c1_idx >= len(c1_seq):
            svc2._cameras.clear()
            return b""
        c1_mono[0], f = c1_seq[c1_idx]
        c1_idx += 1
        return f

    proc2 = SimpleNamespace(
        stdout=SimpleNamespace(read=read_c1), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr("keystone.aiport.time.monotonic", lambda: c1_mono[0])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc2))
    await asyncio.wait_for(svc2._analyze_camera_loop(cam2), timeout=2)
    assert seen_c1_refs == [still]


@pytest.mark.parametrize("motion_crops", [0, 1])
async def test_small_motion_triggers_crops_without_touching_snapshot_pipe_on_idle_frames(
    tmp_path, monkeypatch, motion_crops
):
    # Confidence 0.70 < 0.80 proves multi-frame confirmation (moving frame 4 -> paused frame 5)!
    detector = _CropDetector([_det(SQUIRREL, confidence=0.70)])
    svc, cam = _service(tmp_path, detector, motion_crops=motion_crops, clip_animals=False)
    still = _scene()
    moved = _scene((0.7, 0.4, 30))
    frames = iter([still, still, still, moved, moved])

    async def read(_size):
        frame = next(frames, b"")
        if not frame:
            svc._cameras.clear()
        return frame

    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
    )
    emit = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    monkeypatch.setattr(svc, "_emit_smart_event", emit)

    # Wire a stub AnalyzerSnapshotFrames to prove idle frames NEVER await it and inferred frames await it ONCE.
    svc.config.aiport.snapshot_max_width = 1920
    hi_moved = _scene((0.7, 0.4, 30), size=(1920, 1080))
    snap_calls: list[int] = []

    class _FakeSnapFrames:
        write_fd = 99

        async def start(self):
            return None

        def advance(self, _idx):
            return None

        def retain(self, _idx):
            return None

        async def frame(self, idx, timeout=1.0):
            snap_calls.append(idx)
            return hi_moved

        def close(self):
            return None

    monkeypatch.setattr("keystone.aiport.AnalyzerSnapshotFrames", _FakeSnapFrames)
    monkeypatch.setattr("keystone.aiport.build_analyzer_ffmpeg_args", lambda **kw: ["ffmpeg"])
    # Create a real pipe only if needed? Our fake ffmpeg doesn't use pass_fds if we strip it in create_subprocess_exec.
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=2)

    if motion_crops:
        # Frame 1 seeds baseline; frames 2 & 3 are idle (zero snapshot pipe fetches!);
        # frame 4 (moving) + frame 5 (paused) infer and confirm on frame 5, each fetching snapshot once.
        assert detector.detect.await_count == 3
        assert detector.detect_crops.await_count == 2
        assert snap_calls == [4, 5]
        events = [call.args[1] for call in emit.await_args_list]
        assert [(e["edgeType"], [d["objectType"] for d in e["descriptors"]]) for e in events] == [
            ("enter", ["animal"])
        ]
    else:
        assert detector.detect.await_count == 1
        assert detector.detect_crops.await_count == 0
        assert snap_calls == []
        assert emit.await_count == 0


async def test_onvif_alarm_mode_captures_quiet_ref_and_direct_rtsp_lag_sheds_crops(tmp_path, monkeypatch):
    # C4: In ONVIF alarm mode (idle frames followed by an active alarm), ClipAnimalSpotter still receives
    # a quiet reference frame captured from the last idle frame instead of None.
    detector = _CropDetector([])
    embedder = _FakeClipEmbedder({})
    svc, cam = _service(tmp_path, detector, motion_crops=1, clip_animals=True, embedder=embedder)
    seen_refs: list[bytes | None] = []

    async def spy_spot(image, ref_image, boxes, *, img_size):
        seen_refs.append(ref_image)
        return []

    svc.animal_spotter.spot = spy_spot  # type: ignore[method-assign]
    still = _scene()
    moved = _scene((0.7, 0.4, 30))
    # Frames 1-2: ONVIF idle (subscribed, camera_motion=False); frame 3: alarm active.
    cam.camera_motion_selected = True
    cam.motion_subscription = "subscribed"
    cam.tracker.camera_motion = False
    seq = [(still, False), (still, False), (moved, True)]
    idx = 0

    async def read_onvif(_size):
        nonlocal idx
        if idx >= len(seq):
            svc._cameras.clear()
            return b""
        frame, alarm = seq[idx]
        idx += 1
        cam.tracker.camera_motion = alarm
        return frame

    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=read_onvif), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    monkeypatch.setattr("keystone.aiport.build_analyzer_ffmpeg_args", lambda **kw: ["ffmpeg"])
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=2)
    assert seen_refs == [still]

    # C7: Direct RTSP analysis (no local FLV relay or replay) sheds optional crops when inference lag exceeds 4s.
    lag_detector = _CropDetector([_det(SQUIRREL, 0.72)])
    mono = [100.0]

    async def slow_detect(_frame, **_kwargs):
        # Simulate slow inference (7s at 1 fps -> 5s lag by frame 3) with frames ready in stdout.
        mono[0] += 7.0
        return []

    lag_detector.detect = AsyncMock(side_effect=slow_detect)
    svc_lag, cam_lag = _service(tmp_path, lag_detector, motion_crops=1, clip_animals=False)
    monkeypatch.setattr("keystone.aiport.time.monotonic", lambda: mono[0])
    lag_frames = iter([still, still, moved])

    async def read_lag(_size):
        frame = next(lag_frames, b"")
        if not frame:
            svc_lag._cameras.clear()
            return b""
        return frame

    proc_lag = SimpleNamespace(
        stdout=SimpleNamespace(read=read_lag), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc_lag))
    monkeypatch.setattr(svc_lag, "_emit_smart_event", AsyncMock())
    await asyncio.wait_for(svc_lag._analyze_camera_loop(cam_lag), timeout=2)
    assert lag_detector.detect_crops.await_count == 0


def test_motion_blobs_reject_sparse_spiderweb_trails_but_keep_small_and_compact_blobs():
    gate = _gate(_scene())
    # A diagonal spiderweb strand across 25x25 cells has only 25/625 = 4% fill -> rejected.
    delta = np.zeros(MOTION_GRID_SHAPE, dtype=np.float32)
    for k in range(25):
        delta[10 + k, 20 + k] = 40.0
    gate._last_local_delta = delta
    gate._last_bg_delta = delta.copy()
    gate._local_shift = 0.0
    assert gate.motion_blobs(2) == []

    # An axis-aligned 1x40 strand fills 100% of its bbox (40/40) but has 40:1 aspect ratio -> rejected.
    vert_delta = np.zeros(MOTION_GRID_SHAPE, dtype=np.float32)
    vert_delta[5:45, 40] = 40.0
    gate._last_local_delta = vert_delta
    gate._last_bg_delta = vert_delta.copy()
    assert gate.motion_blobs(2) == []

    # A small 8-cell L-shape (bbox 4x4 = 16 < 20 cells) is still accepted for tiny distant wildlife.
    l_delta = np.zeros(MOTION_GRID_SHAPE, dtype=np.float32)
    for row in range(30, 34):
        l_delta[row, 50] = 40.0
    for col in range(50, 54):
        l_delta[33, col] = 40.0
    l_delta[32, 51] = 40.0
    gate._last_local_delta = l_delta
    gate._last_bg_delta = l_delta.copy()
    assert len(gate.motion_blobs(2)) == 1


async def test_clip_spotter_skips_static_focus_boxes_and_disjoint_yolox_lookalikes(tmp_path):
    # 1. A disjoint static lookalike (e.g. a garden light elsewhere in the 640x640 crop) is dropped,
    # while a detection overlapping the motion blob is kept.
    disjoint_light = _det((0.476, 0.266, 0.485, 0.283), confidence=0.59, from_crop=True)
    overlapping_animal = _det(SQUIRREL, confidence=0.71, from_crop=True)
    detector = _CropDetector([disjoint_light, overlapping_animal])
    svc, cam = _service(tmp_path, detector, motion_crops=1, crop_types=["animal"])
    gate = _gate(_scene((0.7, 0.4, 30)))
    hi_res = _scene((0.7, 0.4, 30), size=(1920, 1080))
    crops = MotionCrops(gate, hi_res, SIZE, (1920, 1080), frozenset({"animal"}))
    extra = await svc._detect_in_motion_crops(cam, crops, [])
    assert [d.box_norm for d in extra] == [SQUIRREL]

    # 2. A tentative CLIP-spotted track in crop_focus_boxes must NOT be re-sent to ClipAnimalSpotter
    # when the next frame has no fresh motion blobs (only static foreground), preventing 1-frame
    # shadow/flare blips from self-confirming. YOLOX detect_crops still scans the paused focus box.
    spot_detector = _CropDetector([])
    svc2, cam2 = _service(
        tmp_path / "focus", spot_detector, motion_crops=1, clip_animals=True, embedder=_FakeClipEmbedder({}),
    )
    assert cam2.tracker is not None
    # Seed a tentative CLIP-spotted track on frame 1 (moved).
    cam2.tracker.update(
        [_det(SQUIRREL, confidence=0.62, from_crop=True, clip_verified=True)],
        hi_res,
        wall_ms=1000,
        stream_ms=1000,
        box_motion_fn=lambda _b: True,
        box_foreground_fn=lambda _b: True,
    )
    assert cam2.tracker.crop_focus_boxes({"animal"}, 1) == [SQUIRREL]

    # Frame 2: static foreground (paused/settled) -> motion_blobs() is empty, box_has_foreground() is True.
    paused_gate = _gate(_scene((0.7, 0.4, 30)))
    paused_gate.has_motion(_scene((0.7, 0.4, 30)))
    assert paused_gate.motion_blobs(1) == []
    assert paused_gate.box_has_foreground(SQUIRREL) is True
    spot_calls: list[list[tuple[float, float, float, float]]] = []

    async def spy_spot(_img, _ref, boxes, *, img_size):
        spot_calls.append(list(boxes))
        return []

    svc2.animal_spotter.spot = spy_spot  # type: ignore[method-assign]
    paused_crops = MotionCrops(paused_gate, hi_res, SIZE, (1920, 1080), frozenset({"animal"}), quiet_ref=b"ref")
    assert await svc2._detect_in_motion_crops(cam2, paused_crops, []) == []
    assert spot_detector.detect_crops.await_count == 1
    assert spot_calls == []

    # 3. Tracker boundary: even if a CLIP-only detection arrives without local motion on frame 2,
    # it must NOT confirm via the paused-crop exception (only YOLOX crops may pause-confirm).
    tracker = SmartDetectTracker(device_id="COOP", snapshots=SimpleNamespace(put=lambda *a: None))
    assert tracker.update(
        [_det(SQUIRREL, confidence=0.65, from_crop=True, clip_verified=True)],
        hi_res,
        wall_ms=1000,
        stream_ms=1000,
        box_motion_fn=lambda _b: True,
        box_foreground_fn=lambda _b: True,
    ) == []
    assert tracker.update(
        [_det(SQUIRREL, confidence=0.65, from_crop=True, clip_verified=True)],
        hi_res,
        wall_ms=1500,
        stream_ms=1500,
        box_motion_fn=lambda _b: False,
        box_foreground_fn=lambda _b: True,
    ) == []

    # 4. A stationary track cannot be woken on a single shifted CLIP-only detection (nor without
    # fresh local motion); it requires two fresh-motion CLIP detections to wake and emit enter.
    wake_tracker = SmartDetectTracker(device_id="COOP", snapshots=SimpleNamespace(put=lambda *a: None))
    wake_tracker.seed_baseline([_det(SQUIRREL, 0.90, from_crop=False)], wall_ms=1000)
    shifted = (SQUIRREL[0] + 0.015, SQUIRREL[1], SQUIRREL[2] + 0.015, SQUIRREL[3])
    assert wake_tracker.update(
        [_det(shifted, 0.72, from_crop=True, clip_verified=True)],
        hi_res,
        wall_ms=1500,
        stream_ms=1500,
        box_motion_fn=lambda _b: True,
    ) == []
    # A CLIP detection without local motion resets wake progress instead of waking.
    assert wake_tracker.update(
        [_det(shifted, 0.72, from_crop=True, clip_verified=True)],
        hi_res,
        wall_ms=2000,
        stream_ms=2000,
        box_motion_fn=lambda _b: False,
    ) == []
    # Two fresh-motion CLIP detections wake the stationary track on the second hit.
    assert wake_tracker.update(
        [_det(shifted, 0.72, from_crop=True, clip_verified=True)],
        hi_res,
        wall_ms=2500,
        stream_ms=2500,
        box_motion_fn=lambda _b: True,
    ) == []
    evs = wake_tracker.update(
        [_det(shifted, 0.72, from_crop=True, clip_verified=True)],
        hi_res,
        wall_ms=3000,
        stream_ms=3000,
        box_motion_fn=lambda _b: True,
    )
    assert [e["edgeType"] for e in evs] == ["enter"]


async def test_clip_animal_spotter_rejects_oversized_blobs_high_bg_cos_and_borderline_margins():
    ref_vec = _clip_vec(0.20, 0.20)
    # Near-identical illumination/flare flicker (cos_bg ~ 0.996 > 0.95) even with gain=+0.025 and margin=+0.030.
    flare_vec = _clip_vec(0.225, 0.195)
    # Borderline margin (+0.020 < 0.022) even with low cos_bg and high gain/margin_gain.
    borderline_ref = _clip_vec(0.18, 0.20)
    borderline_curr = _clip_vec(0.22, 0.20, shared_ortho=0.75)
    # Genuine wildlife arrival (margin=+0.045, cos_bg ~ 0.85).
    wildlife_curr = _clip_vec(0.23, 0.185, shared_ortho=0.80)

    embedder = _FakeClipEmbedder({
        b"ref": ref_vec,
        b"flare": flare_vec,
        b"border_ref": borderline_ref,
        b"border_curr": borderline_curr,
        b"wildlife": wildlife_curr,
    })
    cfg = AiPortConfig(motion_crops=1, motion_crop_types=["animal"], motion_crop_clip_animals=True)
    spotter = ClipAnimalSpotter(cfg, embedder)

    # Oversized blob (0.30 x 0.30 = 9% > 4% max area) is rejected before invoking CLIP.
    huge_blob = (0.10, 0.10, 0.40, 0.40)
    assert await spotter.spot(b"wildlife", b"ref", [huge_blob], img_size=(1920, 1080)) == []
    assert embedder.calls == 0
    assert spotter.checked == 1 and spotter.rejected == 1

    # Two oversized blobs ahead of a small blob must not starve the eligible 3rd blob (motion_crops >= 3).
    huge_blob_2 = (0.50, 0.10, 0.80, 0.40)
    spotted = await spotter.spot(b"wildlife", b"ref", [huge_blob, huge_blob_2, SQUIRREL], img_size=(1920, 1080))
    assert [d.box_norm for d in spotted] == [SQUIRREL]
    assert embedder.calls == 2  # current crop + quiet ref crop for the 1 eligible blob
    assert spotter.checked == 4 and spotter.rejected == 3

    # High-similarity flare/illumination shift (cos_bg > 0.95) is rejected unconditionally.
    assert await spotter.spot(b"flare", b"ref", [SQUIRREL], img_size=(1920, 1080)) == []
    # Borderline margin (< 0.022) is rejected.
    assert await spotter.spot(b"border_curr", b"border_ref", [SQUIRREL], img_size=(1920, 1080)) == []
    # Genuine wildlife passes.
    assert len(await spotter.spot(b"wildlife", b"ref", [SQUIRREL], img_size=(1920, 1080))) == 1


async def test_stale_quiet_ref_expires_on_continuously_windy_camera(tmp_path, monkeypatch):
    detector = _CropDetector([])
    embedder = _FakeClipEmbedder({})
    svc, cam = _service(tmp_path, detector, motion_crops=1, clip_animals=True, embedder=embedder)
    seen_refs: list[bytes | None] = []

    async def spy_spot(_image, ref_image, _boxes, *, img_size):
        seen_refs.append(ref_image)
        return []

    svc.animal_spotter.spot = spy_spot  # type: ignore[method-assign]
    still = _scene()
    moved_a = _scene((0.7, 0.4, 30))
    moved_b = _scene((0.3, 0.6, 30))
    # Frame 1 seeds quiet_ref at t=10; frame 2 at t=100 (<180s) still sees `still`;
    # frame 3 at t=250 (>=180s without any quiet frame) expires the stale ref and passes None.
    seq = [(10.0, still), (100.0, moved_a), (250.0, moved_b)]
    idx = 0
    mono = [10.0]

    async def read(_size):
        nonlocal idx
        if idx >= len(seq):
            svc._cameras.clear()
            return b""
        mono[0], frame = seq[idx]
        idx += 1
        return frame

    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr("keystone.aiport.time.monotonic", lambda: mono[0])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    monkeypatch.setattr("keystone.aiport.build_analyzer_ffmpeg_args", lambda **kw: ["ffmpeg"])
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=2)
    assert seen_refs == [still, None]
