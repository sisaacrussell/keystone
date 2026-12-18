"""Empty scenery, parked vehicles, small wildlife in large frames, species evidence and headlines."""

import json
from io import BytesIO

import aiohttp
import numpy as np
import pytest
from PIL import Image

from keystone_perception import BoundingBox, FrameInput, PerceptionRequest, analyze_event
from keystone_perception import vlm as perception_vlm
from keystone_perception.cloud_adapters import WorkersAiDetrDetector
from keystone_perception.config import DetectorConfig, EngineConfig, VisionConfig
from keystone_perception.pipeline import _middle_out, headline_from
from keystone_perception.vlm import (
    _EVENT_SCHEMA,
    _LIVE_JSON_SCHEMA,
    STATIC_VEHICLE_RULE,
    VisionClient,
)


def _jpeg(size=(320, 180), square=None) -> bytes:
    """A gray frame, optionally with a bright square at normalized (x1, y1, x2, y2)."""
    pixels = np.full((size[1], size[0], 3), 90, dtype=np.uint8)
    if square:
        x1, y1, x2, y2 = square
        pixels[round(y1 * size[1]):round(y2 * size[1]), round(x1 * size[0]):round(x2 * size[0])] = 250
    buf = BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


class Transport:
    def __init__(self, answer: dict) -> None:
        self.answer = answer
        self.calls: list[dict] = []

    async def generate(self, system_prompt, user_prompt, images, *, schema, max_tokens):
        self.calls.append({"system": system_prompt, "user": user_prompt, "schema": schema})
        return json.dumps(self.answer)


def _client(answer: dict) -> tuple[VisionClient, Transport]:
    transport = Transport(answer)
    return VisionClient(VisionConfig(provider="local"), transport=transport), transport


def _frames(n: int, *, size=(320, 180), square=None) -> tuple[FrameInput, ...]:
    return tuple(
        FrameInput(id=f"f{i}", timestamp_ms=i * 500, image_bytes=_jpeg(size, square)) for i in range(n)
    )


class Boxes:
    """A detector that returns the same canned boxes for every frame, or per-frame boxes."""

    def __init__(self, per_frame):
        self.per_frame = per_frame

    async def detect(self, frames):
        return [list(self.per_frame[i]) for i in range(len(frames))]


# --- Empty scenery --------------------------------------------------------------------------

def test_both_grounded_schemas_ask_whether_the_scene_is_empty():
    assert {"scene_empty", "subjects"} <= set(_LIVE_JSON_SCHEMA["required"])
    assert "scene_empty" in _EVENT_SCHEMA["properties"]


SCENERY = {
    "scene_empty": False, "headline": "Empty driveway at the gate",
    "description": "The paved driveway is covered in fallen leaves and debris near the gate.", "subjects": [],
}


@pytest.mark.parametrize("mode", ["live_fast", "full"])
@pytest.mark.parametrize("answer", [SCENERY, {**SCENERY, "scene_empty": True, "subjects": ["vehicle"]}])
async def test_empty_scenery_is_rejected_without_a_caption(mode, answer):
    client, transport = _client(answer)
    req = PerceptionRequest(mode=mode, frames=_frames(2), trigger_labels=("motion",))
    result = await analyze_event(req, vision_client=client)
    assert "Never describe empty scenery as an event." in transport.calls[0]["system"]
    assert result.scene_empty and result.rejection_reason == "empty"
    assert result.headline == "" and result.caption == "" and result.primary_subject is None


async def test_static_scene_rejections_carry_no_caption():
    client, _ = _client({"description": "A parked car under shifting headlights.", "subjects": ["vehicle"],
                         "evidence_frame": 0})
    result = await analyze_event(PerceptionRequest(frames=_frames(3)), vision_client=client)
    assert result.rejection_reason == "static_scene" and result.headline == "" and result.caption == ""


async def test_a_missing_subjects_list_is_not_an_empty_scene():
    client, _ = _client({"description": "A white dog walks across the yard.", "tags": ["dog"]})
    result = await analyze_event(PerceptionRequest(frames=_frames(2)), vision_client=client)
    assert not result.scene_empty and result.caption.startswith("A white dog")


# --- Parked vehicles ------------------------------------------------------------------------

@pytest.mark.parametrize(("triggers", "ruled"), [(("motion",), True), (("vehicle",), False), ((), False)])
@pytest.mark.parametrize("mode", ["live_fast", "full"])
async def test_events_no_vehicle_triggered_treat_parked_vehicles_as_background(triggers, ruled, mode):
    client, transport = _client({"description": "A person walks by.", "subjects": ["person"]})
    await analyze_event(PerceptionRequest(mode=mode, frames=_frames(2), trigger_labels=triggers), vision_client=client)
    assert (STATIC_VEHICLE_RULE in transport.calls[0]["user"]) is ruled


async def test_describe_without_a_mode_never_adds_the_parked_vehicle_rule():
    client, transport = _client({"description": "A car."})
    await client.describe([_jpeg(), _jpeg()], focus_objects=["motion"])
    assert STATIC_VEHICLE_RULE not in transport.calls[0]["user"]


def _vehicle_tracks(*moves):
    """Two vehicle tracks over three frames; ``moves`` shifts each frame's boxes to the right."""
    return [
        [
            BoundingBox("vehicle", 0.1 + dx, 0.4, 0.4 + dx, 0.8, 0.9, track_id=1),
            BoundingBox("vehicle", 0.6 + dx, 0.4, 0.9 + dx, 0.8, 0.9, track_id=2),
        ]
        for dx in moves
    ]


PARKED = {"description": "A red car and a white car are parked in the garage.", "subjects": ["vehicle"],
          "vehicle_interaction": "none"}


@pytest.mark.parametrize(
    ("answer", "moves", "rejected"),
    [
        (PARKED, (0.0, 0.005, 0.01), True),
        (PARKED, (0.0, 0.05, 0.1), False),  # the cars moved
        ({**PARKED, "description": "An Amazon van is parked at the gate."}, (0.0, 0.0, 0.0), False),
        ({**PARKED, "description": "A white garbage truck stops at the gate."}, (0.0, 0.0, 0.0), False),
        ({**PARKED, "vehicle_interaction": "passing"}, (0.0, 0.0, 0.0), False),
        ({**PARKED, "subjects": ["vehicle", "person"]}, (0.0, 0.0, 0.0), False),
    ],
)
async def test_parked_vehicles_whose_tracks_never_move_are_a_static_scene(answer, moves, rejected):
    client, _ = _client(answer)
    req = PerceptionRequest(frames=_frames(3), trigger_labels=("motion",))
    result = await analyze_event(req, vision_client=client, detector=Boxes(_vehicle_tracks(*moves)))
    assert result.scene_empty is rejected
    assert (result.rejection_reason == "static_scene") is rejected


async def test_one_frame_vehicle_events_are_never_dropped_as_parked():
    client, _ = _client(PARKED)
    for mode, n in (("full", 1), ("live_fast", 3)):
        req = PerceptionRequest(mode=mode, frames=_frames(n), trigger_labels=("vehicle",))
        result = await analyze_event(req, vision_client=client, detector=Boxes(_vehicle_tracks(*[0.0] * n)))
        assert not result.scene_empty and result.primary_subject.kind == "vehicle"



@pytest.mark.parametrize(
    ("caption", "expected"),
    [
        ("A dark sedan is parked on the asphalt driveway.", "A dark sedan is on the asphalt driveway."),
        ("A parked white car in the driveway.", "A white car in the driveway."),
        ("Parked car at the gate", "Car at the gate"),
        ("A car is parked.", "A car is in view."),
        ("A car remains parked.", "A car is in view."),
        ("Two cars remain stationary.", "Two cars are in view."),
        ("A silver SUV remains stationary near the gate.", "A silver SUV remains near the gate."),
        ("A silver hatchback is positioned on the driveway near the trees.",
         "A silver hatchback on the driveway near the trees."),
        ("A sedan sits on the driveway.", "A sedan on the driveway."),
        ("A van is stationed near the gate.", "A van near the gate."),
        ("A truck is sitting beside a wall.", "A truck is beside a wall."),
        ("A resting vehicle nearby.", "A vehicle nearby."),
        ("A sedan idles.", "A sedan is in view."),
        ("A van is idling.", "A van is in view."),
        ("Two cars are at rest.", "Two cars are in view."),
        ("A sedan at rest near the curb.", "A sedan near the curb."),
        ("A truck is stopped near the gate.", "A truck is near the gate."),
        ("A car is not parked.", "A car is not parked."),
        ("A car isn't parked.", "A car isn't parked."),
    ],
)
async def test_one_still_never_claims_a_vehicle_is_parked(caption, expected):
    client, _ = _client({
        "description": caption, "headline": caption, "subjects": ["vehicle"],
        "tags": ["car", "parked", "parked car", "stationary vehicle"],
    })
    req = PerceptionRequest(mode="live_fast", frames=_frames(2), trigger_labels=("vehicle",))
    result = await analyze_event(req, vision_client=client)
    assert result.caption == expected
    assert result.tags == ("car",)
    if "not parked" not in caption and "isn't parked" not in caption:
        assert "parked" not in result.headline.casefold()


async def test_vehicle_cleanup_keeps_a_persons_posture():
    client, _ = _client({"description": "A person sits beside a parked van.", "subjects": ["vehicle", "person"]})
    req = PerceptionRequest(mode="live_fast", frames=_frames(1))
    assert (await analyze_event(req, vision_client=client)).caption == "A person sits beside a van."


@pytest.mark.parametrize(("subject", "action", "tag"), [
    ("person", "A person is sitting", "sitting"),
    ("person", "Two people sit", "sit"),
    ("animal", "A dog rests", "rests"),
    ("animal", "Two dogs are resting", "resting"),
    ("animal", "A cat is at rest", "at rest"),
])
async def test_mixed_scene_preserves_posture_in_caption_headline_and_tags(subject, action, tag):
    client, _ = _client({
        "description": f"{action}. A parked van is nearby.",
        "headline": action,
        "subjects": ["vehicle", subject],
        "tags": [tag, f"{subject} {tag}", "parked van", "idling"],
    })
    req = PerceptionRequest(mode="live_fast", frames=_frames(1))
    result = await analyze_event(req, vision_client=client)
    assert result.caption == f"{action}. A van is nearby."
    assert result.headline == action
    assert result.tags == (tag, f"{subject} {tag}")


async def test_vehicle_delta_with_client_max_frames_1_strips_parked_claims():
    transport = Transport({"description": "A white sedan is parked on the driveway.", "subjects": ["vehicle"]})
    client = VisionClient(VisionConfig(provider="local", max_frames=1), transport=transport)
    req = PerceptionRequest(mode="vehicle_delta", frames=_frames(3), trigger_labels=("vehicle",))
    result = await analyze_event(req, vision_client=client)
    assert result.caption == "A white sedan is on the driveway."


async def test_parked_wording_stays_when_frames_can_show_it_or_no_vehicle_is_the_subject():
    caption = "A dark sedan is parked on the driveway."
    client, _ = _client({"description": caption, "subjects": ["vehicle"]})
    req = PerceptionRequest(frames=_frames(2), trigger_labels=("vehicle",))
    assert (await analyze_event(req, vision_client=client)).caption == caption
    caption = "A person walks past a parked car."
    client, _ = _client({"description": caption, "subjects": ["person"]})
    req = PerceptionRequest(mode="live_fast", frames=_frames(1), trigger_labels=("person",))
    assert (await analyze_event(req, vision_client=client)).caption == caption


async def test_full_mode_with_max_frames_1_still_rejects_stationary_parked_vehicles():
    client, _ = _client(PARKED)
    req = PerceptionRequest(frames=_frames(3), trigger_labels=("motion",))
    cfg = EngineConfig(vision=VisionConfig(max_frames=1))
    result = await analyze_event(req, vision_client=client, detector=Boxes(_vehicle_tracks(0.0, 0.0, 0.0)), config=cfg)
    assert result.scene_empty and result.rejection_reason == "static_scene"


def _car(x: float, track: int) -> BoundingBox:
    return BoundingBox("vehicle", x, 0.25, x + 0.2, 0.4, 0.9, track_id=track)


PARKED_AT_EDGE = {"description": "A dark sedan is parked on the driveway.", "subjects": ["vehicle"],
                  "vehicle_interaction": "none", "evidence_frame": 0}


@pytest.mark.parametrize(("count", "index"), [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
async def test_a_vehicle_in_one_sample_overrides_static_scene(count, index):
    client, _ = _client({**PARKED_AT_EDGE, "headline": "Sedan sits near gate",
                         "tags": ["sedan", "at rest", "idling car", "positioned"]})
    req = PerceptionRequest(frames=_frames(count), trigger_labels=("vehicle",))
    boxes = [[_car(0.3, 1)] if i == index else [] for i in range(count)]
    result = await analyze_event(req, vision_client=client, detector=Boxes(boxes))
    assert not result.scene_empty and result.evidence_frame_id == f"f{index}"
    assert result.caption == "A dark sedan is on the driveway."
    assert result.headline == "Sedan near gate"
    assert result.tags == ("sedan",)
    assert result.vehicle.direction is None


@pytest.mark.parametrize(("caption", "attributes", "expected"), [
    ("A van is positioned nearby.", {}, "A van nearby."),
    ("A van passes a parked car.", {}, "A van passes a parked car."),
    ("A van is parked nearby.", {"carrier": "ups"}, "A van is parked nearby."),
])
async def test_sparse_vehicle_caption_respects_motion_and_carriers(caption, attributes, expected):
    client, _ = _client({"description": caption, "subjects": ["vehicle"], "attributes": attributes})
    req = PerceptionRequest(frames=_frames(2), trigger_labels=("vehicle",))
    for boxes in ([[], []], [[_car(0.1, 1), _car(0.6, 2)], []]):
        result = await analyze_event(req, vision_client=client, detector=Boxes(boxes))
        assert result.caption == expected


async def test_stopping_across_frames_keeps_the_caption():
    caption = "A sedan stops and sits near the gate."
    client, _ = _client({"description": caption, "subjects": ["vehicle"]})
    req = PerceptionRequest(frames=_frames(3), trigger_labels=("vehicle",))
    boxes = [[_car(x, 1)] for x in (0.1, 0.5, 0.5)]
    assert (await analyze_event(req, vision_client=client, detector=Boxes(boxes))).caption == caption


@pytest.mark.parametrize("mode", ["live_fast", "full"])
async def test_vehicle_prompts_require_evidence_of_stopping(mode):
    client, transport = _client(PARKED)
    req = PerceptionRequest(mode=mode, frames=_frames(2), trigger_labels=("vehicle",))
    await analyze_event(req, vision_client=client)
    prompt = transport.calls[0]["system"]
    assert "positioned" in prompt and "entering and coming to a stop" in prompt
    if mode == "full":
        assert "other frames are empty is passing through" in prompt


async def test_the_model_sees_the_frames_where_the_detector_found_the_subject():
    # A car crosses in the first two of four frames; three frames spread evenly would show it once.
    client, transport = _client(PARKED_AT_EDGE)
    req = PerceptionRequest(frames=_frames(4), trigger_labels=("vehicle",))
    await analyze_event(req, vision_client=client, detector=Boxes([[_car(0.65, 1)], [_car(0.58, 1)], [], []]))
    assert "t=+0.5s" in transport.calls[0]["user"] and "t=+1.5s" not in transport.calls[0]["user"]


@pytest.mark.parametrize(
    ("boxes", "rejected"),
    [
        ([[_car(0.65, 1)], [_car(0.58, 1)], []], False),  # drives across, then leaves the view
        ([[_car(0.40, 1)], [], [_car(0.40, 1)]], True),  # a parked car the detector misses once
        # A parked car stays in view while a partial box of it shifts.
        ([[_car(0.40, 1)], [_car(0.40, 1), _car(0.30, 2)], [_car(0.40, 1), _car(0.36, 2)]], True),
    ],
)
async def test_a_static_answer_yields_to_a_tracked_subject_entering_or_leaving(boxes, rejected):
    client, _ = _client(PARKED_AT_EDGE)
    req = PerceptionRequest(frames=_frames(3), trigger_labels=("vehicle",))
    result = await analyze_event(req, vision_client=client, detector=Boxes(boxes))
    assert (result.rejection_reason == "static_scene") is rejected
    assert result.scene_empty is rejected


# --- Small animals in large frames ----------------------------------------------------------

class Downscaling:
    """A detector that, like a 640 px model, misses a small bright square in a large frame."""

    def __init__(self) -> None:
        self.sizes: list[tuple[int, int]] = []

    async def detect(self, frames):
        out = []
        for frame in frames:
            image = Image.open(BytesIO(frame)).convert("L")
            self.sizes.append(image.size)
            ys, xs = np.nonzero(np.asarray(image) > 200)
            if max(image.size) >= 1500 or not len(xs):
                out.append([])
                continue
            w, h = image.size
            out.append([BoundingBox("animal", xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h, 0.7)])
        return out


@pytest.mark.parametrize(
    "square",
    [
        (0.05, 0.60, 0.08, 0.65),  # inside one tile
        (0.46, 0.10, 0.50, 0.15),  # in the overlap of two tiles: one box after merging
    ],
)
async def test_animal_triggers_tile_large_frames_to_find_small_animals(square):
    detector = Downscaling()
    client, transport = _client({"description": "A squirrel runs along the mulch.", "subjects": ["animal"]})
    req = PerceptionRequest(frames=_frames(2, size=(1920, 1080), square=square), trigger_labels=("animal",))
    result = await analyze_event(req, vision_client=client, detector=detector)
    assert len(detector.sizes) == 2 + 8  # two full frames, then four tiles of each
    assert all(max(size) <= 1280 for size in detector.sizes[2:])
    assert len(result.detections) == 2 and {b.track_id for b in result.detections} == {1}
    for box in result.detections:
        assert box.label == "animal" and box.xyxy == pytest.approx(square, abs=0.004)
    assert "Zoom F1" in transport.calls[0]["user"]  # the found animal gets a close-up
    assert "detect_tiles" in result.timings_ms


@pytest.mark.parametrize(
    ("triggers", "size", "config"),
    [
        (("person",), (1920, 1080), EngineConfig()),
        (("animal",), (960, 540), EngineConfig()),
        (("animal",), (1920, 1080), EngineConfig(detector=DetectorConfig(tile_min_side=0))),
    ],
)
async def test_tiles_only_for_animal_triggers_on_large_frames(triggers, size, config):
    detector = Downscaling()
    client, _ = _client({"description": "A squirrel.", "subjects": ["animal"]})
    req = PerceptionRequest(frames=_frames(1, size=size, square=(0.05, 0.6, 0.08, 0.65)), trigger_labels=triggers)
    await analyze_event(req, vision_client=client, detector=detector, config=config)
    assert len(detector.sizes) == 1


@pytest.mark.parametrize(
    ("cap", "tiled", "zooms"), [(2, 2, ("F2", "F3")), (3, 3, ("F1", "F3")), (0, 0, ())]
)
async def test_tiling_covers_at_most_tile_max_frames_nearest_the_middle(cap, tiled, zooms):
    detector = Downscaling()
    client, transport = _client({"description": "A squirrel.", "subjects": ["animal"]})
    req = PerceptionRequest(
        frames=_frames(3, size=(1920, 1080), square=(0.05, 0.6, 0.08, 0.65)), trigger_labels=("animal",)
    )
    config = EngineConfig(detector=DetectorConfig(tile_max_frames=cap))
    result = await analyze_event(req, vision_client=client, detector=detector, config=config)
    assert len(detector.sizes) == 3 + 4 * tiled
    assert len(result.detections) == tiled
    user = transport.calls[0]["user"]
    assert all(f"Zoom {frame}" in user for frame in zooms) and ("Zoom" in user) is bool(zooms)


@pytest.mark.parametrize(
    ("indices", "limit", "expected"),
    [([0, 1, 2], 2, [1, 2]), ([0, 1, 2, 3], 2, [1, 2]), ([0, 1], 1, [1]), ([4], 2, [4]), ([0, 1, 2], 0, [])],
)
def test_middle_out_prefers_the_middle_then_later_frames(indices, limit, expected):
    assert _middle_out(indices, limit) == expected


async def test_live_fast_tiles_only_the_frame_it_describes():
    detector = Downscaling()
    client, _ = _client({"description": "A squirrel.", "subjects": ["animal"]})
    req = PerceptionRequest(
        mode="live_fast", frames=_frames(3, size=(1920, 1080), square=(0.05, 0.6, 0.08, 0.65)),
        trigger_labels=("animal",),
    )
    result = await analyze_event(req, vision_client=client, detector=detector)
    assert len(detector.sizes) == 3 + 4 and len(result.detections) == 1


# --- Species without corroboration ----------------------------------------------------------

SMALL_DOG = {"description": "A small dog walks near the driveway.", "subjects": ["animal"], "animals": ["dog"]}


@pytest.mark.parametrize(
    ("answer", "species"),
    [
        (SMALL_DOG, None),
        ({**SMALL_DOG, "evidence_basis": "markings", "animal_evidence": "clear",
          "visible_features": "white patches"}, None),
        ({**SMALL_DOG, "evidence_basis": "anatomy", "animal_evidence": "clear",
          "visible_features": "a small dog"}, None),  # circular
        ({**SMALL_DOG, "evidence_basis": "anatomy", "animal_evidence": "clear",
          "visible_features": "floppy ears, long muzzle, curled tail"}, "dog"),
    ],
)
@pytest.mark.parametrize("mode", ["live_fast", "full"])
async def test_wide_view_species_need_named_anatomy(answer, species, mode):
    client, transport = _client(answer)
    req = PerceptionRequest(mode=mode, frames=_frames(2), trigger_labels=("animal",))
    result = await analyze_event(req, vision_client=client)
    assert "evidence_basis" in transport.calls[0]["schema"]["properties"]
    assert result.animal.species == species
    assert (result.caption == "Animal in view.") is (species is None)



@pytest.mark.parametrize("mode", ["live_fast", "full"])
async def test_animal_events_ask_for_the_evidence_the_species_gate_reads(mode):
    fields = {"animals", "visible_features", "evidence_basis", "animal_evidence"}
    client, transport = _client(SMALL_DOG)
    await analyze_event(PerceptionRequest(mode=mode, frames=_frames(2), trigger_labels=("animal",)), vision_client=client)
    await analyze_event(PerceptionRequest(mode=mode, frames=_frames(2), trigger_labels=("person",)), vision_client=client)
    await client.describe([_jpeg(), _jpeg()], focus_objects=["animal"])  # no mode: prompts stay as they were
    animal, person, legacy = transport.calls
    assert fields <= set(animal["schema"]["required"]) and '"visible_features"' in animal["system"]
    for call in (person, legacy):
        assert not fields & set(call["schema"].get("required", ())) and '"visible_features"' not in call["system"]


async def test_generic_animal_captions_and_mixed_scenes_keep_their_wording():
    client, _ = _client({"description": "A small animal moves across the mulch.", "subjects": ["animal"]})
    result = await analyze_event(PerceptionRequest(frames=_frames(2)), vision_client=client)
    assert result.caption == "A small animal moves across the mulch."
    client, _ = _client({"description": "A person walks a dog.", "subjects": ["person", "animal"], "animals": ["dog"]})
    result = await analyze_event(PerceptionRequest(frames=_frames(2)), vision_client=client)
    assert result.caption == "A person walks a dog." and result.animal.species == "dog"


# --- Headlines ------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("caption", "headline"),
    [
        ("A small animal moves across the mulch near the gate entrance.", "A small animal moves across the mulch"),
        ("A person in a gray hoodie walks toward the front door.", "A person in a gray hoodie walks"),
        ("A car pulls in", "A car pulls in"),  # short captions are kept whole
    ],
)
def test_cut_headlines_never_end_on_a_dangling_word(caption, headline):
    assert headline_from(caption) == headline


# --- Workers AI resilience ------------------------------------------------------------------

class FlakySession:
    """Drops the first connection, then answers each POST from ``replies`` (status, body[, headers])."""

    closed = False

    def __init__(self, *replies, drop_first=True) -> None:
        self.replies = list(replies)
        self.drop_first = drop_first
        self.posts = 0
        self.returned: list[Reply] = []

    async def post(self, url, json, headers):
        self.posts += 1
        if self.drop_first and self.posts == 1:
            raise aiohttp.ServerDisconnectedError()
        item = self.replies.pop(0)
        status, body, *rest = item
        reply = Reply(status, body, rest[0] if rest else None)
        self.returned.append(reply)
        return reply


class Reply:
    def __init__(self, status, body, headers=None) -> None:
        self.status = status
        self.body = body
        self.headers = headers or {}
        self.released = False

    def release(self) -> None:
        self.released = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def json(self):
        return self.body

    async def text(self):
        return str(self.body)


CAT = {"result": [{"label": "cat", "score": 0.9, "box": {"xmin": 40, "ymin": 40, "xmax": 80, "ymax": 80}}]}


async def test_workers_ai_calls_retry_a_dropped_connection_once():
    session = FlakySession((200, CAT))
    detector = WorkersAiDetrDetector(base_url="http://ai.test/run", session=session)
    [[box]] = await detector.detect([_jpeg((400, 200))])
    assert session.posts == 2 and box.label == "animal"


async def test_workers_ai_vlm_retries_429_and_503_with_backoff(monkeypatch):
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(perception_vlm.asyncio, "sleep", fake_sleep)
    ok_body = {"result": {"choices": [{"message": {"content": json.dumps({
        "description": "Black sedan passes the gate.",
        "subjects": ["vehicle"],
        "scene_empty": False,
    })}}]}}
    session = FlakySession(
        (429, "Capacity temporarily exceeded"),
        (503, "Service unavailable", {"Retry-After": "12"}),
        (200, ok_body),
        drop_first=False,
    )
    client = VisionClient(
        VisionConfig(
            provider="workers-ai",
            model="@cf/google/gemma-4-26b-a4b-it",
            base_url="http://ai.test/run",
        )
    )
    client._session = session
    result = await client.describe([_jpeg()], summary_only=True, mode="live_fast")
    assert result.description == "Black sedan passes the gate."
    assert session.posts == 3
    assert [r.released for r in session.returned] == [True, True, False]
    assert len(delays) == 2
    assert 0.4 <= delays[0] <= 0.6
    assert delays[1] == 3.0  # Retry-After=12 clamped to max_retry_after_s=3.0


async def test_workers_ai_retries_exhaust_after_two_backoff_attempts(monkeypatch):
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(perception_vlm.asyncio, "sleep", fake_sleep)
    session = FlakySession(
        (429, "Capacity temporarily exceeded"),
        (429, "Capacity temporarily exceeded"),
        (429, "Capacity temporarily exceeded"),
        drop_first=False,
    )
    detector = WorkersAiDetrDetector(base_url="http://ai.test/run", session=session)
    with pytest.raises(RuntimeError, match="Workers AI HTTP 429"):
        await detector.detect([_jpeg((400, 200))])
    assert session.posts == 3
    assert len(delays) == 2 and 0.4 <= delays[0] <= 0.6 and 0.8 <= delays[1] <= 1.0


async def test_detr_keeps_the_frames_that_succeed():
    session = FlakySession((200, CAT), (500, "upstream error"), drop_first=False)
    detector = WorkersAiDetrDetector(base_url="http://ai.test/run", session=session)
    per_frame = await detector.detect([_jpeg((400, 200)), _jpeg((400, 200))])
    assert sorted(len(boxes) for boxes in per_frame) == [0, 1]

    session = FlakySession((500, "down"), (500, "down"), drop_first=False)
    detector = WorkersAiDetrDetector(base_url="http://ai.test/run", session=session)
    with pytest.raises(RuntimeError, match="HTTP 500"):
        await detector.detect([_jpeg((400, 200)), _jpeg((400, 200))])


async def test_grounded_person_prompts_report_an_empty_scene_instead_of_describing_it():
    for mode, describes in (("full", False), (None, True)):
        client, transport = _client({"description": "A person walks by.", "subjects": ["person"]})
        await client.describe([_jpeg(), _jpeg()], focus_objects=["person"], mode=mode)
        assert ("describe the scene" in transport.calls[0]["user"]) is describes
