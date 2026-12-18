"""Track linking for fast vehicles, and what it tells the caption: count, direction and hint."""

from io import BytesIO

import pytest
from PIL import Image

from keystone_perception import BoundingBox, FrameInput, PerceptionRequest, analyze_event
from keystone_perception.crops import CaptionEvidence
from keystone_perception.motion_detector import link_tracks
from keystone_perception.vlm import VisionResult


def _car(cx: float, cy: float = 0.27, w: float = 0.18, h: float = 0.13, label: str = "vehicle") -> BoundingBox:
    return BoundingBox(label, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, 0.9)


def _tracks(per_frame, timestamps=None) -> list[list[int | None]]:
    return [[b.track_id for b in frame] for frame in link_tracks(per_frame, timestamps)]


@pytest.mark.parametrize(
    ("per_frame", "expected"),
    [
        # A fast pass sampled sparsely: one wide step, or one step after a frame the detector missed.
        ([[_car(0.20)], [_car(0.91)]], [[1], [1]]),
        ([[_car(0.57)], [_car(0.20, h=0.08)], [_car(0.09, h=0.05)]], [[1], [1], [1]]),
        ([[_car(0.20)], [], [_car(0.60)]], [[1], [], [1]]),
        ([[_car(0.20)], [_car(0.45)], [], [_car(0.91)]], [[1], [1], [], [1]]),
        # A parked car the detector misses once does not move enough to bridge the gap.
        ([[_car(0.40)], [], [_car(0.43)]], [[1], [], [2]]),
        # Two missed frames in a row end the track.
        ([[_car(0.20)], [], [], [_car(0.60)]], [[1], [], [], [2]]),
    ],
)
def test_a_sole_vehicle_keeps_its_track_across_wide_steps(per_frame, expected):
    assert _tracks(per_frame) == expected


@pytest.mark.parametrize(
    "per_frame",
    [
        [[_car(0.20, cy=0.25, h=0.06)], [_car(0.80, cy=0.65, h=0.30)]],  # distant road car, then a driveway car
        [[_car(0.20, h=0.06)], [_car(0.80, h=0.18)]],  # same band, three times the size
        [[_car(0.20, cy=0.25, h=0.10)], [_car(0.80, cy=0.45, h=0.10)]],  # same size, two box heights lower
    ],
)
def test_wide_steps_need_the_same_vertical_band_and_scale(per_frame):
    assert _tracks(per_frame) == [[1], [2]]


def test_large_perspective_changes_need_close_adjacent_samples_of_one_vehicle():
    far = _car(0.2, cy=0.25, h=0.0615)
    near = _car(0.8, cy=0.34, h=0.1567)
    for first, last in ((far, near), (near, far)):
        pair = [[first], [last]]
        assert _tracks(pair, [0, 1300]) == [[1], [1]]
        assert _tracks(pair, [0, 3000]) == [[1], [2]]
        assert _tracks(pair) == [[1], [2]]
        assert _tracks([[first], [], [last]], [0, 650, 1300]) == [[1], [], [2]]
    assert _tracks([[far], [_car(0.8, h=0.17)]], [0, 1300]) == [[1], [2]]
    assert _tracks([[far, _car(0.4)], [near]], [0, 1300]) == [[1, 2], [3]]


def test_vehicles_seen_together_never_share_a_track():
    # A second car arrives while the first is in view, then only one car remains far away.
    assert _tracks([[_car(0.20)], [_car(0.25), _car(0.90)], [_car(0.92)]]) == [[1], [1, 2], [2]]
    # One car of two remains: the wide rule needs a sole vehicle in the earlier frame too.
    assert _tracks([[_car(0.20), _car(0.60)], [_car(0.91)]]) == [[1, 2], [3]]
    # Two cars in a frame never continue one sole track.
    assert _tracks([[_car(0.20)], [_car(0.70), _car(0.90)]]) == [[1], [2, 3]]


def test_a_reversal_across_the_view_starts_a_new_track_and_claims_no_direction():
    xs = [0.35, 0.55, 0.74, 0.35]
    assert _tracks([[_car(x)] for x in xs]) == [[1], [1], [1], [2]]
    evidence = CaptionEvidence(single_subject="vehicle", centers=dict(enumerate(xs)))
    assert evidence.direction(range(4)) is None
    assert "moves" not in evidence.position_hint(range(4))


def test_timestamps_bound_a_wide_step_and_stay_optional():
    per_frame = [[_car(0.20)], [_car(0.91)]]
    assert _tracks(per_frame, [0, 2_790]) == [[1], [1]]
    assert _tracks(per_frame, [0, 30_000]) == [[1], [2]]  # likely a different car
    assert _tracks(per_frame) == [[1], [1]]


def test_other_labels_keep_the_short_step():
    people = [[_car(0.20, label="person")], [_car(0.91, label="person")]]
    assert _tracks(people) == [[1], [2]]
    assert _tracks([[_car(0.20, label="person")], [], [_car(0.30, label="person")]]) == [[1], [], [2]]


# --- Through the pipeline -------------------------------------------------------------------

def _jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (640, 360), (90, 90, 90)).save(buf, format="JPEG")
    return buf.getvalue()


class Detector:
    """Returns canned boxes, tracked the way the built-in adapters track (without timestamps)."""

    relink_tracks = True

    def __init__(self, per_frame):
        self.per_frame = per_frame

    async def detect(self, frames):
        return link_tracks([self.per_frame[i] for i in range(len(frames))])


class Vision:
    def __init__(self):
        self.hints: list[str] = []

    async def describe(self, images, **kwargs):
        self.hints.append(kwargs["hint"])
        return VisionResult(description="A car drives along the street.", subjects=["vehicle"])


def _request(timestamps):
    return PerceptionRequest(
        frames=tuple(FrameInput(id=f"f{i + 1}", timestamp_ms=t, image_bytes=_jpeg()) for i, t in enumerate(timestamps)),
        trigger_labels=("vehicle",),
    )


@pytest.mark.parametrize(("gap_ms", "start", "end"), [
    (2790, _car(0.20), _car(0.91)),
    (1300, _car(0.20, cy=0.25, h=0.0615), _car(0.80, cy=0.34, h=0.1567)),
])
async def test_a_fast_single_vehicle_pass_gets_one_subject_and_a_direction(gap_ms, start, end):
    vision = Vision()
    result = await analyze_event(
        _request([0, gap_ms]), vision_client=vision, detector=Detector([[start], [end]])
    )
    assert {b.track_id for b in result.detections} == {1}
    assert result.primary_subject.count == "one"
    assert result.vehicle.direction == "left to right"
    assert "The track moves left to right on screen." in vision.hints[0]


async def test_far_apart_sightings_stay_separate_vehicles():
    vision = Vision()
    result = await analyze_event(
        _request([0, 40_000]), vision_client=vision, detector=Detector([[_car(0.20)], [_car(0.91)]])
    )
    assert len({b.track_id for b in result.detections}) == 2
    assert result.primary_subject.count == "several" and result.vehicle.direction is None
    assert "moves" not in vision.hints[0]


async def test_custom_detector_track_ids_are_preserved():
    class CustomTracker:
        async def detect(self, frames):
            return [
                [BoundingBox("vehicle", 0.11, 0.20, 0.29, 0.33, 0.9, track_id=42)],
                [BoundingBox("vehicle", 0.82, 0.20, 1.00, 0.33, 0.9, track_id=42)],
            ]

    vision = Vision()
    result = await analyze_event(_request([0, 40_000]), vision_client=vision, detector=CustomTracker())
    assert [b.track_id for b in result.detections] == [42, 42]
    assert result.primary_subject.count == "one"
    assert result.vehicle.direction == "left to right"
