"""ONVIF alarm boundaries and native AI Port payloads, entirely in memory."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from keystone.aiport_detector import (
    Detection,
    SmartDetectTracker,
    SnapshotRingBuffer,
    parse_protect_lines,
    parse_protect_loiter_zones,
)
from keystone.face import ARCFACE_TEMPLATE, DetectedFace, FaceDetection

DEVICE = "00005E005301"


@pytest.fixture
def frame():
    data = BytesIO()
    Image.new("RGB", (100, 100), "navy").save(data, "JPEG")
    return data.getvalue()


def tracker(**options):
    return SmartDetectTracker(DEVICE, SnapshotRingBuffer(), **options)


def edge(t, active, wall):
    return t.set_camera_motion(active, wall_ms=wall, stream_ms=wall - 900)


def update(t, objects, frame, wall, **options):
    return t.update(objects, frame, wall_ms=wall, stream_ms=wall - 900, **options)


def object_box(kind, *, x=100, y=100, w=400, h=700, score=0.95):
    return Detection(
        kind, score, (x, y, w, h), (x / 1000, y / 1000, (x + w) / 1000, (y + h) / 1000)
    )


def face(frame, *, score=0.95, sharpness=100):
    vector = np.zeros(512, dtype=np.float32)
    vector[0] = 1
    det = FaceDetection(
        (17, 15, 35, 33),
        score,
        ARCFACE_TEMPLATE * (18 / 112) + [17, 15],
        (100, 100),
        embedding=vector,
        sharpness=sharpness,
        quality_ok=True,
    )
    return DetectedFace(det, frame)


def test_classes_and_linked_face_share_one_camera_episode(frame):
    t = tracker(allowed_types={"person", "vehicle", "face"}, leave_grace_ms=800)
    assert t.camera_motion is None
    assert edge(t, True, 1000) == [] and t.camera_motion is True
    assert update(t, [], frame, 1100) == []
    (enter,) = update(t, [object_box("vehicle")], frame, 2000)
    assert (enter["edgeType"], enter["clockWall"], enter["clockStream"]) == ("enter", 1000, 100)
    (v,) = enter["descriptors"]
    assert (v["firstShownTimeMs"], v["timestamp"]) == (2000, 2000)
    assert update(t, [], frame, 3500) == []
    (moving,) = update(t, [object_box("person")], frame, 5000, faces=[face(frame)])
    assert moving["edgeType"] == "moving"
    person, linked = moving["descriptors"]
    assert [person["objectType"], linked["objectType"]] == ["person", "face"]
    assert update(t, [], frame, 6000) == []

    ((func, leave),) = edge(t, False, 8000)
    assert (func, leave["edgeType"], leave["clockWall"], leave["clockStream"]) == (
        "EventSmartDetect",
        "leave",
        8000,
        7100,
    )
    ids = {d["objectType"]: d["trackerID"] for d in leave["descriptors"]}
    assert ids == {
        "vehicle": v["trackerID"],
        "person": person["trackerID"],
        "face": linked["trackerID"],
    }
    assert leave["trackerIDAttrMap"][str(ids["face"])]["linkedPersonTrackerID"] == ids["person"]
    for snap in leave["smartDetectSnapshots"]:
        assert snap["clockBestWall"] == (2000 if snap["trackerID"] == ids["vehicle"] else 5000)
        with Image.open(BytesIO(t.snapshots.get(snap["smartDetectSnapshot"]))) as img:
            img.load()
            assert img.format == "JPEG"
    assert {d["duration"] for d in leave["descriptors"]} == {500}
    assert edge(t, False, 8050) == [] and t.camera_motion is False
    assert update(t, [], frame, 8100) == []


def test_live_face_publishes_once_in_camera_episode_and_resets_on_clear(frame):
    t = tracker(allowed_types={"person", "vehicle", "face"}, leave_grace_ms=800)
    other = BytesIO()
    Image.new("RGB", (100, 100), "forestgreen").save(other, "JPEG")
    upgraded_frame = other.getvalue()
    weak = face(frame, score=0.70, sharpness=30)
    strong = face(upgraded_frame)
    person = object_box("person")

    # Episode 1: face appears on backdated enter, upgrades silently on moving, closes on clear.
    assert edge(t, True, 1000) == []
    (enter,) = update(t, [person], frame, 1500, faces=[weak])
    assert (enter["edgeType"], enter["clockWall"], enter["clockStream"]) == ("enter", 1000, 100)
    person_desc, face_desc = enter["descriptors"]
    (live_snap,) = enter["smartDetectSnapshots"]
    live_name = live_snap["smartDetectSnapshot"]
    assert live_name == f"smartdetectsnap_face_{DEVICE}_{face_desc['trackerID']}_1500.jpg"
    assert (live_snap["clockBestWall"], live_snap["clockBestMonotonic"]) == (1500, 600)
    assert enter["trackerIDAttrMap"][str(person_desc["trackerID"])]["associatedFaceTrackerID"] == face_desc["trackerID"]
    assert enter["trackerIDAttrMap"][str(face_desc["trackerID"])]["linkedPersonTrackerID"] == person_desc["trackerID"]
    assert t.snapshots.get(live_name) == weak.crop_jpeg()

    (moving,) = update(t, [person], upgraded_frame, 2100, faces=[strong])
    assert moving["edgeType"] == "moving"
    assert moving["smartDetectSnapshots"] is None and moving["trackerIDAttrMap"] is None

    ((_, leave),) = edge(t, False, 3000)
    leave_face = next(s for s in leave["smartDetectSnapshots"] if s["smartDetectSnapshotType"] == "face")
    assert leave_face["smartDetectSnapshot"] == live_name
    assert t.snapshots.get(live_name) == strong.crop_jpeg()

    # Episode 2: clear reset published face IDs, so a face arriving on moving publishes live once.
    assert edge(t, True, 4000) == []
    (enter2,) = update(t, [object_box("vehicle")], frame, 4200)
    assert enter2["smartDetectSnapshots"] is None and enter2["trackerIDAttrMap"] is None
    (moving2,) = update(t, [person], frame, 5000, faces=[face(frame)])
    assert moving2["edgeType"] == "moving"
    assert len(moving2["smartDetectSnapshots"]) == 1
    assert moving2["smartDetectSnapshots"][0]["smartDetectSnapshotType"] == "face"
    (moving3,) = update(t, [person], frame, 5600)
    assert moving3["smartDetectSnapshots"] is None and moving3["trackerIDAttrMap"] is None


def test_motion_only_is_one_ordered_pair_on_the_real_edges(frame):
    t = tracker(zones=[])  # a low-confidence/out-of-zone guess is not a smart event
    assert edge(t, False, 1000) == []
    assert edge(t, True, 2000) == []
    assert update(t, [object_box("animal", score=0.55)], frame, 2200) == []
    assert edge(t, True, 2500) == []
    messages = edge(t, False, 3500)
    assert [func for func, _ in messages] == ["EventSmartMotion", "EventSmartMotion"]
    for (_, p), expected, wall in zip(messages, ("start", "stop"), (2000, 3500), strict=True):
        assert p["edgeType"] == expected and p["deviceID"] == DEVICE and p["eventType"] == "motion"
        assert p["clockWall"] == p["clockBestWall"] == wall
        assert p["clockStream"] == p["clockMonotonic"] == p["clockBestMonotonic"] == wall - 900
        assert p["clockStreamRate"] == 1000 and isinstance(p["eventId"], int)
        assert p["motionHeatmap"] == p["motionSnapshot"] == ""
        assert "descriptors" not in p
    assert edge(t, False, 3600) == []
    assert edge(t, True, 3550) == [] and t.camera_motion is False  # stale ON after a repeated idle state
    assert edge(t, False, 3700) == []


def test_missing_or_discontinuous_clocks_cannot_make_a_basic_motion_pair():
    t = tracker()
    assert t.set_camera_motion(True, wall_ms=1000, stream_ms=-1) == [] and t.camera_motion is None
    assert t.set_camera_motion(True, wall_ms=1100, stream_ms=150) == []
    assert t.set_camera_motion(False, wall_ms=1200, stream_ms=0) == []
    assert t.camera_motion is False


def test_long_alarm_with_no_intervening_detections_emits_the_observed_pair():
    t = tracker(max_event_ms=2000)
    edge(t, True, 1000)
    assert [payload["clockWall"] for _, payload in edge(t, False, 7000)] == [1000, 7000]
    assert t.camera_motion is False


@pytest.mark.parametrize("ending", [False, None])
def test_idle_or_fault_preserves_preexisting_native_event(frame, ending):
    t = tracker(leave_grace_ms=800)
    (enter,) = update(t, [object_box("vehicle")], frame, 1000)
    assert enter["edgeType"] == "enter" and t.camera_motion is None
    assert edge(t, False, 1100) == []  # initial property state does not close a running smart track
    assert edge(t, True, 1200) == []
    assert edge(t, ending, 1300) == []
    (moving,) = update(t, [object_box("vehicle")], frame, 1600)
    assert moving["edgeType"] == "moving"
    assert enter["descriptors"][0]["trackerID"] == moving["descriptors"][0]["trackerID"]
    (leave,) = update(t, [], frame, 3000)
    assert leave["edgeType"] == "leave"
    assert edge(t, False, 3200) == []


def test_clear_retires_reported_tracks_but_idle_still_reports_real_objects(frame):
    t = tracker(leave_grace_ms=3500)
    edge(t, True, 1000)
    (enter,) = update(t, [object_box("person")], frame, 1500)
    ((func, leave),) = edge(t, False, 1600)  # still within native leave grace
    assert (func, leave["edgeType"]) == ("EventSmartDetect", "leave")
    assert update(t, [], frame, 1650) == []  # stale track cannot reopen the closed episode
    (fresh,) = update(t, [object_box("animal")], frame, 2000)
    assert fresh["edgeType"] == "enter" and fresh["clockWall"] == 2000
    assert fresh["descriptors"][0]["trackerID"] != enter["descriptors"][0]["trackerID"]


def test_basic_interval_does_not_discard_unrelated_pending_classification(frame):
    t = tracker(confirm_hits=2)
    vehicle = object_box("vehicle", score=0.65)
    assert update(t, [vehicle], frame, 1000) == []
    edge(t, True, 1100)
    assert [p["edgeType"] for _, p in edge(t, False, 1200)] == ["start", "stop"]
    (enter,) = update(t, [vehicle], frame, 1300)
    assert enter["edgeType"] == "enter" and enter["descriptors"][0]["firstShownTimeMs"] == 1000


def test_subscription_loss_rearms_without_an_unobserved_motion_only_interval(frame):
    t = tracker(leave_grace_ms=500)
    edge(t, True, 2000)
    assert (
        edge(t, False, 1900) == [] and t.camera_motion is True
    )  # delayed clear from an older interval
    assert edge(t, None, 2100) == [] and t.camera_motion is None
    assert edge(t, False, 2200) == []
    edge(t, True, 3000)
    (enter,) = update(t, [object_box("vehicle")], frame, 3100)
    assert enter["clockWall"] == 3000
    assert update(t, [], frame, 4000) == []
    ((func, leave),) = edge(
        t, None, 4100
    )  # the camera was the only reason this episode remained open
    assert (func, leave["edgeType"]) == ("EventSmartDetect", "leave")
    assert edge(t, False, 4200) == [] and update(t, [], frame, 4300) == []


def test_long_on_keeps_camera_control_across_smart_segments(frame):
    t = tracker(max_event_ms=2000)
    edge(t, True, 1000)
    vehicle = object_box("vehicle")
    (enter,) = update(t, [vehicle, object_box("person", x=550, w=200)], frame, 1250)
    assert enter["clockWall"] == 1000
    leave, next_enter = update(t, [vehicle], frame, 3000)
    assert (leave["edgeType"], next_enter["edgeType"], next_enter["clockWall"]) == (
        "leave",
        "enter",
        3000,
    )
    continued, = next_enter["descriptors"]
    assert (continued["objectType"], continued["firstShownTimeMs"]) == ("vehicle", 3000)
    assert leave["smartDetectSnapshots"][0]["clockBestWall"] == 1250
    assert t.camera_motion is True
    assert edge(t, True, 3100) == [] and t.camera_motion is True
    ((function, stop),) = edge(t, False, 3200)
    assert (function, stop["edgeType"], stop["clockWall"]) == ("EventSmartDetect", "leave", 3200)
    descriptor, = stop["descriptors"]
    snapshot, = stop["smartDetectSnapshots"]
    assert descriptor["trackerID"] == snapshot["trackerID"] == continued["trackerID"]
    assert t.camera_motion is False
    assert edge(t, True, 3300) == [] and t.camera_motion is True


def test_long_empty_alarm_only_publishes_at_an_observed_clear(frame):
    t = tracker(max_event_ms=2000)
    edge(t, True, 1000)
    assert update(t, [], frame, 3500) == [] and t.camera_motion is True
    assert edge(t, True, 4000) == [] and t.camera_motion is True
    assert [p["clockWall"] for _, p in edge(t, False, 5000)] == [1000, 5000]
    edge(t, True, 6000)
    assert [p["edgeType"] for _, p in edge(t, False, 6100)] == ["start", "stop"]


@pytest.mark.parametrize("clear_in_gap", [False, True])
def test_smart_segment_deadline_during_decoder_gap(frame, clear_in_gap):
    t = tracker()
    edge(t, True, 100_000)
    enter, = update(t, [object_box("person")], frame, 100_000)
    assert enter["edgeType"] == "enter"
    assert update(t, [], frame, 145_000) == []
    if clear_in_gap:
        ((function, leave),) = edge(t, False, 190_000)
        assert function == "EventSmartDetect"
        assert update(t, [], frame, 195_000) == []
    else:
        leave, = update(t, [], frame, 195_000)
        assert edge(t, False, 196_000) == []
    assert (leave["edgeType"], leave["clockWall"], leave["clockStream"]) == ("leave", 160_000, 159_100)
    assert leave["smartDetectSnapshots"][0]["clockBestWall"] == 100_000


def test_native_split_survives_missed_frames_and_camera_clear_requires_a_new_sighting(frame):
    person = object_box("person")
    t = tracker(max_event_ms=10_000, stationary_timeout_ms=0)
    native = []
    for sec in range(19):
        boxes = [person] if sec < 10 or sec in (13, 14) else []
        native.extend(update(t, boxes, frame, 100_000 + sec * 1000))
    edges = [e for e in native if e["edgeType"] != "moving"]
    assert [(e["edgeType"], e["clockWall"]) for e in edges] == [
        ("enter", 100_000), ("leave", 110_000), ("enter", 110_000), ("leave", 118_000),
    ]
    assert all(e["smartDetectSnapshots"] for e in edges if e["edgeType"] == "leave")
    carried, = edges[-1]["descriptors"]
    assert (carried["firstShownTimeMs"], carried["duration"]) == (110_000, 8000)
    assert edges[-1]["smartDetectSnapshots"][0]["clockBestWall"] == 113_000

    t = tracker(max_event_ms=10_000, stationary_timeout_ms=0)
    edge(t, True, 1000)
    for sec in range(1, 11):
        update(t, [person], frame, sec * 1000)
    (_, leave), = edge(t, False, 12_000)
    assert leave["clockWall"] == 11_000 and leave["smartDetectSnapshots"]
    assert not [ev for sec in range(12, 16) for ev in update(t, [], frame, sec * 1000)]


def test_delayed_clear_cannot_put_a_leave_before_a_real_snapshot(frame):
    t = tracker(leave_grace_ms=400)
    edge(t, True, 1000)
    update(t, [object_box("vehicle")], frame, 2000)
    assert edge(t, False, 1900) == [] and t.camera_motion is False
    (leave,) = update(t, [], frame, 2500)
    assert leave["edgeType"] == "leave" and leave["clockWall"] == 2500
    assert leave["smartDetectSnapshots"][0]["clockBestWall"] == 2000


def test_recording_clock_break_requires_reacquisition_during_frame_fallback(frame):
    t = tracker(leave_grace_ms=3500)
    person = object_box("person")
    before, after = object(), object()
    enter, = update(t, [person], frame, 10_000, clock_epoch=before, camera_source=True)
    track_id = enter["descriptors"][0]["trackerID"]
    leave, = update(t, [], frame, 4000, clock_epoch=after, camera_source=True)
    assert (leave["edgeType"], leave["clockWall"]) == ("leave", 10_000)
    assert update(t, [], frame, 4500, clock_epoch=after, camera_source=True) == []
    fresh, = update(t, [person], frame, 5000, clock_epoch=after, camera_source=True)
    desc, = fresh["descriptors"]
    assert (fresh["edgeType"], desc["trackerID"], desc["firstShownTimeMs"]) == ("enter", track_id, 5000)


@pytest.mark.parametrize("return_score", [0.90, 0.99])
def test_stationary_wake_keeps_one_person_snapshot_and_the_earlier_face(frame, return_score):
    t = tracker(allowed_types={"person", "face"}, stationary_timeout_ms=500)
    person = object_box("person")
    edge(t, True, 1000)
    (enter,) = update(t, [person], frame, 1100, faces=[face(frame)])
    old_person, old_face = [d["trackerID"] for d in enter["descriptors"]]
    for wall in range(1700, 20_000, 500):
        assert update(t, [person], frame, wall) == []
    (moved,) = update(t, [object_box("person", x=280, score=return_score)], frame, 20_500)
    new_person = moved["descriptors"][0]["trackerID"]
    assert new_person != old_person
    ((_, leave),) = edge(t, False, 21_000)
    best_person = new_person if return_score > person.confidence else old_person
    assert [s["trackerID"] for s in leave["smartDetectSnapshots"]] == [best_person, old_face]
    assert leave["trackerIDAttrMap"][str(old_face)]["linkedPersonTrackerID"] == best_person


def test_camera_alarm_holds_a_mixed_visit_across_the_native_reentry_deadline(frame):
    t = tracker(leave_grace_ms=200, reentry_ms=1500)
    edge(t, True, 1000)
    (enter,) = update(t, [object_box("vehicle")], frame, 1200)
    assert enter["clockWall"] == 1000
    assert update(t, [], frame, 1800) == []
    assert update(t, [], frame, 3500) == []
    (moving,) = update(t, [object_box("person")], frame, 3800)
    assert moving["edgeType"] == "moving"
    ((_, leave),) = edge(t, False, 4000)
    assert leave["clockWall"] == 4000
    assert {s["smartDetectSnapshotType"] for s in leave["smartDetectSnapshots"]} == {"vehicle", "person"}


@pytest.mark.parametrize("expired", [False, True])
def test_on_takes_over_only_an_unexpired_native_hold(frame, expired):
    t = tracker(leave_grace_ms=200, reentry_ms=2000)
    (enter,) = update(t, [object_box("vehicle")], frame, 1000)
    assert update(t, [], frame, 1600) == [] and t.active and not t.needs_inference
    start = 3200 if expired else 2000
    previous = edge(t, True, start)
    if expired:
        assert [(fn, p["edgeType"]) for fn, p in previous] == [("EventSmartDetect", "leave")]
        assert [fn for fn, _ in edge(t, False, start + 500)] == ["EventSmartMotion", "EventSmartMotion"]
    else:
        assert previous == []
        assert t.needs_inference and update(t, [], frame, 3500) == []
        ((_, leave),) = edge(t, False, 4000)
        assert leave["edgeType"] == "leave" and leave["clockWall"] == 4000
        assert leave["smartDetectSnapshots"][0]["trackerID"] == enter["descriptors"][0]["trackerID"]


@pytest.mark.parametrize("geometry", ["line", "loiter"])
def test_geometry_keeps_its_own_trigger_and_leave_time(frame, geometry):
    t = tracker(zones=[], leave_grace_ms=500)
    if geometry == "line":
        t.set_lines(parse_protect_lines({"2": {"coord": [0, 500, 1000, 500, 500, 400]}}))
        status = "linesStatus"
    else:
        t.set_loiter_zones(
            parse_protect_loiter_zones(
                {"2": {"coord": [0, 0, 1000, 0, 1000, 1000, 0, 1000], "loiterTriggerTime": 1000}}
            )
        )
        status = "loiterZonesStatus"
    edge(t, True, 1000)
    assert update(t, [object_box("person", y=270, h=200)], frame, 1200) == []
    (enter,) = update(t, [object_box("person", y=340, h=200)], frame, 2400)
    assert (enter["edgeType"], enter["clockWall"], enter[status]["2"]["status"]) == (
        "enter",
        2400,
        "enter",
    )
    assert enter["zonesStatus"] == {}
    (moving,) = update(t, [], frame, 3100)
    assert moving["edgeType"] == "moving" and moving[status]["2"]["status"] == "leave"
    assert moving["descriptors"] == [] and moving["zonesStatus"] == {}
    ((_, leave),) = edge(t, False, 3400)
    assert leave["edgeType"] == "leave" and not leave[status]
