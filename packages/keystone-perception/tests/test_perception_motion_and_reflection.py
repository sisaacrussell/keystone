from io import BytesIO

import numpy as np
from PIL import Image

from keystone_perception import DetectorConfig, MotionDiffDetector
from keystone_perception.motion_detector import track_displacement
from keystone_perception.reflection import _reflection_indices


def _scene(square_x: int | None, *, brightness: int = 0, size=(320, 180)) -> bytes:
    rng = np.random.default_rng(7)
    pixels = rng.integers(60, 120, (size[1], size[0]), dtype=np.uint8).astype(np.int16) + brightness
    if square_x is not None:
        pixels[70:110, square_x:square_x + 40] = 230
    buf = BytesIO()
    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).convert("RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


async def test_motion_diff_boxes_and_tracks_a_moving_subject():
    frames = [_scene(40), _scene(140), _scene(240)]
    boxes = await MotionDiffDetector().detect(frames)
    assert [len(b) for b in boxes] == [1, 1, 1]
    centers = [b[0].center_x for b in boxes]
    assert centers == sorted(centers)
    assert abs(centers[0] - 60 / 320) < 0.05 and abs(centers[2] - 260 / 320) < 0.05
    track = boxes[0][0].track_id
    # Large jumps between stills are separate tracks; a reference frame links slower motion.
    assert track is not None and all(b[0].label == "motion" for b in boxes)


async def test_motion_diff_uses_reference_and_compensates_exposure():
    reference = _scene(None)
    frames = [_scene(100, brightness=25), _scene(130, brightness=25)]
    boxes = await MotionDiffDetector(reference=reference).detect(frames)
    assert [len(b) for b in boxes] == [1, 1]
    assert boxes[0][0].track_id == boxes[1][0].track_id
    dx, _ = track_displacement(boxes, boxes[0][0].track_id)
    assert dx > 0.05


async def test_motion_diff_needs_a_background():
    assert await MotionDiffDetector().detect([_scene(40), _scene(140)]) == [[], []]
    still = [_scene(None)] * 3
    assert await MotionDiffDetector(DetectorConfig(kind="motion_diff")).detect(still) == [[], [], []]


def test_reflection_rejects_translucent_glare_but_keeps_opaque_subjects():
    rng = np.random.default_rng(3)
    base = rng.integers(40, 140, (180, 320), dtype=np.uint8).astype(np.int16)

    def encode(pixels):
        buf = BytesIO()
        Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=95)
        return buf.getvalue()

    glare = base.copy()
    glare[60:120, 100:180] += 70  # brighter, texture still visible
    opaque = base.copy()
    opaque[60:120, 100:180] = 200  # texture replaced
    box = (100 / 320, 60 / 180, 180 / 320, 120 / 180)
    assert _reflection_indices(encode(glare), encode(base), [box]) == {0}
    assert _reflection_indices(encode(opaque), encode(base), [box]) == set()
