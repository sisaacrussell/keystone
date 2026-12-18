from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from keystone import aiport_detector
from keystone.aiport_detector import (
    Detection,
    SmartDetectTracker,
    SmartLine,
    SmartZone,
    SnapshotRingBuffer,
    crop_detection_jpeg,
    parse_protect_lines,
)


def _frame(color):
    buf = BytesIO()
    Image.new("RGB", (320, 180), color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.parametrize("kind", ["person", "vehicle", "animal"])
def test_event_color_tracks_best_snapshot(kind):
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    box = (100, 100, 700, 700)
    norm = (0.1, 0.1, 0.8, 0.8)
    for t, hue, score, edge in [(1000, "blue", 0.86, "enter"), (2000, "red", 0.92, "moving")]:
        det = Detection(kind, score, box, norm)
        (payload,) = tracker.update([det], _frame(hue), wall_ms=t, stream_ms=t)
        assert payload["edgeType"] == edge
        expected = None if kind == "animal" else {"val": hue, "confidence": 100}
        assert payload["descriptors"][0]["attributes"]["color"] == expected
    (leave,) = tracker.update([], b"", wall_ms=7000, stream_ms=7000)
    desc = leave["descriptors"][0]
    assert desc["attributes"]["color"] == expected
    assert leave["trackerIDAttrMap"][str(desc["trackerID"])].get("color") == expected


def test_unavailable_crop_preserves_enter_event():
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    det = Detection("person", 0.95, (0, 0, 500, 500), (0, 0, 0.5, 0.5))
    (enter,) = tracker.update([det], b"", wall_ms=1000, stream_ms=0)
    assert enter["descriptors"][0]["attributes"]["color"] is None


def _person(x, y=0.25, w=0.13, h=0.5):
    return Detection("person", 0.92, tuple(round(v * 1000) for v in (x, y, w, h)), (x, y, x + w, y + h))


def test_published_box_moves_at_detection_frame_cadence():
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    for offset, x, edge in [(0, 0.10, "enter"), (167, 0.12, "moving"), (333, 0.14, "moving")]:
        person = _person(x)
        (payload,) = tracker.update([person], b"", wall_ms=1000 + offset, stream_ms=offset)
        assert payload["edgeType"] == edge
        assert (payload["clockWall"], payload["clockStream"]) == (1000 + offset, offset)
        (desc,) = payload["descriptors"]
        assert desc["coord"] == list(person.box_1000)
        assert desc["firstShownTimeMs"] == 1000

    # A missed detection and unchanged published coordinates keep the 500 ms cadence.
    assert tracker.update([], b"", wall_ms=1500, stream_ms=500) == []
    same_box = replace(person, box_norm=(0.1401, 0.25, 0.2701, 0.75))
    assert tracker.update([same_box], b"", wall_ms=1667, stream_ms=667) == []
    (heartbeat,) = tracker.update([same_box], b"", wall_ms=1833, stream_ms=833)
    assert heartbeat["edgeType"] == "moving"
    assert heartbeat["descriptors"][0]["coord"] == list(person.box_1000)


@pytest.mark.parametrize("positions", [
    [(100 + step * 120, 700 - step * 120) for step in range(6)],  # walk past one another
    [(100 + step * 100, 250 + step * 100) for step in range(4)],  # parallel, one box apart
])
def test_two_walkers_keep_distinct_ids_and_snapshots(positions):
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    frame = _frame("blue")
    for step, (first_x, second_x) in enumerate(positions):
        first, second = _person(first_x / 1000), _person(second_x / 1000)
        people = [second, first] if step % 2 else [first, second]
        t = 1000 + step * 500
        (payload,) = tracker.update(people, frame, wall_ms=t, stream_ms=t)
        boxes = {d["trackerID"]: d["coord"] for d in payload["descriptors"]}
        if step == 0:
            first_id, second_id = sorted(boxes, key=boxes.get)
        assert boxes == {first_id: list(first.box_1000), second_id: list(second.box_1000)}

    (leave,) = tracker.update([], frame, wall_ms=7500, stream_ms=7500)
    assert {s["trackerID"] for s in leave["smartDetectSnapshots"]} == {first_id, second_id}


def test_walking_person_reacquired_after_one_missing_sample():
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    frame = _frame("blue")
    for t, boxes in [(1000, [100]), (1500, [210]), (2000, []), (2500, [430])]:
        (payload,) = tracker.update([_person(x / 1000) for x in boxes], frame, wall_ms=t, stream_ms=t)
        assert len(payload["descriptors"]) == 1
    (leave,) = tracker.update([], frame, wall_ms=7000, stream_ms=7000)
    assert len(leave["smartDetectSnapshots"]) == 1


def test_walker_who_turns_back_keeps_one_snapshot():
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    frame = _frame("blue")
    for step, x in enumerate([100, 200, 300, 400, 500, 420, 340, 260]):
        tracker.update([_person(x / 1000)], frame, wall_ms=1000 + step * 500, stream_ms=1000 + step * 500)
    (leave,) = tracker.update([], frame, wall_ms=12_000, stream_ms=12_000)
    # The reversal falls outside the constant-velocity prediction; the leave merges the two fragments.
    assert len(leave["smartDetectSnapshots"]) == 1


def _vehicle(left, top, right, bottom):
    coords = (left, top, right - left, bottom - top)
    return Detection("vehicle", 0.92, coords, tuple(v / 1000 for v in (left, top, right, bottom)))


_PARKED = _vehicle(200, 200, 600, 600)
_PARTIAL = _vehicle(205, 385, 455, 607)


@pytest.mark.parametrize(("baseline", "changed"), [
    (_PARKED, _PARTIAL),
    (_vehicle(410, 120, 700, 310), _vehicle(180, 125, 695, 450)),  # more becomes visible
    (_vehicle(100, 500, 200, 580), _vehicle(140, 502, 202, 579)),  # distant, side occluded
    (_vehicle(300, 200, 700, 600), _vehicle(302, 205, 697, 460)),  # lower edge lost
])
def test_partial_vehicle_views_do_not_wake_a_parked_track(baseline, changed):
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer())
    tracker.seed_baseline([baseline], wall_ms=0)
    for step, detections in enumerate([[changed], [], [changed], [changed], [baseline]], 1):
        assert tracker.update(detections, b"", wall_ms=step * 500, stream_ms=step * 500) == []
    assert not tracker.active


def test_partial_views_allow_parking_and_a_real_departure():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), stationary_timeout_ms=2000)
    edges = []
    for step, det in enumerate([_PARKED, _PARTIAL] * 2 + [_PARTIAL, _PARKED] * 2):
        ms = 1000 + step * 500
        for event in tracker.update([det], b"", wall_ms=ms, stream_ms=ms):
            if event["edgeType"] != "moving":
                edges.append((ms, event["edgeType"]))
    assert edges == [(1000, "enter"), (3000, "leave")]
    (departure,) = tracker.update([_vehicle(360, 200, 760, 600)], b"", wall_ms=5000, stream_ms=5000)
    assert departure["edgeType"] == "enter"


def test_resize_alone_cannot_confirm_a_vehicle_matching_the_background():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer())
    for step, det in enumerate([_PARTIAL, _PARKED, _PARTIAL, _PARKED, _vehicle(350, 200, 750, 600)], 1):
        events = tracker.update(
            [det], b"", wall_ms=step * 500, stream_ms=step * 500,
            box_motion_fn=lambda _: True, box_foreground_fn=lambda _: False,
        )
        assert [e["edgeType"] for e in events] == (["enter"] if step == 5 else [])


@pytest.mark.parametrize(("parked", "moving"), [
    (_vehicle(300, 300, 500, 500), _vehicle(220, 220, 580, 580)),  # approaching head-on
    (_vehicle(0, 300, 180, 500), _vehicle(0, 300, 420, 500)),  # moving into view
    (_vehicle(600, 400, 900, 1000), _vehicle(600, 720, 900, 1000)),  # leaving the frame
])
def test_perspective_and_frame_clipping_still_wake_vehicles(parked, moving):
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer())
    tracker.seed_baseline([parked], wall_ms=0)
    events = tracker.update([moving], b"", wall_ms=500, stream_ms=500)
    assert [e["edgeType"] for e in events] == ["enter"]


def test_vehicle_translation_with_slight_size_jitter_still_wakes():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer())
    tracker.seed_baseline([_PARKED], wall_ms=0)
    moved = _vehicle(248, 200, 656, 600)
    assert tracker.update([moved], b"", wall_ms=500, stream_ms=500) == []
    (event,) = tracker.update([moved], b"", wall_ms=1000, stream_ms=1000)
    assert event["edgeType"] == "enter"


def test_another_vehicle_can_arrive_beside_a_partially_visible_one():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer())
    tracker.seed_baseline([_PARKED], wall_ms=0)
    other = _vehicle(550, 300, 900, 650)
    (event,) = tracker.update([other, _PARTIAL], b"", wall_ms=500, stream_ms=500)
    assert [d["coord"] for d in event["descriptors"]] == [list(other.box_1000)]


def test_vehicle_that_parks_and_drives_off_is_reported_once():
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())
    frame = _frame("blue")
    for step, t in enumerate(range(1000, 30_000, 500)):
        pacing = 50 + 20 * (step % 10 if (step // 10) % 2 == 0 else 10 - step % 10)
        x = 0.5 if t < 22_000 else 0.5 + 0.05 * (t - 22_000) / 500
        car = Detection("vehicle", 0.95, (round(x * 1000), 600, 250, 150), (x, 0.6, x + 0.25, 0.75), "car")
        tracker.update([_person(pacing / 1000), car], frame, wall_ms=t, stream_ms=t)
    (leave,) = tracker.update([], frame, wall_ms=40_000, stream_ms=40_000)
    # Waking from stationary gives the car a new tracker ID within the same event: still one car.
    types = sorted(s["smartDetectSnapshotType"] for s in leave["smartDetectSnapshots"])
    assert types == ["person", "vehicle"]


def _scene(*objects):
    """Gray frame with each (detection, color) painted as a solid box."""
    img = Image.new("RGB", (960, 540), (128, 128, 128))
    draw = ImageDraw.Draw(img)
    for det, color in objects:
        x1, y1, x2, y2 = det.box_norm
        draw.rectangle((x1 * 960, y1 * 540, x2 * 960, y2 * 540), fill=color)
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _left_view(tracker, *people):
    """``people`` ((detection, color)) are seen at 1 s, then nothing; the event waits for them."""
    (enter,) = tracker.update([d for d, _ in people], _scene(*people), wall_ms=1000, stream_ms=1000)
    assert tracker.update([], _scene(), wall_ms=5000, stream_ms=5000) == []
    return {color: desc["trackerID"] for (_, color), desc in zip(people, enter["descriptors"], strict=True)}


def test_returning_person_who_looks_the_same_keeps_their_event():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    ids = _left_view(tracker, (_person(0.85), "red"))
    back = _person(0.84, y=0.3)
    (moving,) = tracker.update([back], _scene((back, "red")), wall_ms=6000, stream_ms=6000)
    assert moving["edgeType"] == "moving"
    assert moving["descriptors"][0]["trackerID"] == ids["red"]
    assert tracker.update([], _scene(), wall_ms=13_000, stream_ms=13_000) == []  # waiting again
    (leave,) = tracker.update([], _scene(), wall_ms=14_000, stream_ms=14_000)  # 8 s after the last sighting
    assert [s["trackerID"] for s in leave["smartDetectSnapshots"]] == [ids["red"]]


def test_people_who_return_together_get_their_own_ids_back():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    right, bottom = _person(0.85), _person(0.40, y=0.48)
    ids = _left_view(tracker, (right, "red"), (bottom, "blue"))
    back = [(_person(0.41, y=0.47), "blue"), (_person(0.86, y=0.27), "red")]
    (moving,) = tracker.update([d for d, _ in back], _scene(*back), wall_ms=6000, stream_ms=6000)
    assert moving["edgeType"] == "moving"
    assert {d["trackerID"]: d["coord"] for d in moving["descriptors"]} == {
        ids[color]: list(det.box_1000) for det, color in back
    }


def test_unconfirmed_arrival_is_checked_for_reentry_before_confirmation():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    ids = _left_view(tracker, (_person(0.5), "red"))
    first = replace(_person(0.52), confidence=0.78)
    assert tracker.update([first], _scene((first, "blue")), wall_ms=6000, stream_ms=6000) == []
    (arrival,) = tracker._tracks.values()
    assert not arrival.confirmed and tracker.needs_inference

    back = _person(0.48)
    (moving,) = tracker.update([back], _scene((back, "red")), wall_ms=6500, stream_ms=6500)
    assert moving["edgeType"] == "moving"
    assert moving["descriptors"][0]["trackerID"] == ids["red"]
    assert list(tracker._tracks) == [ids["red"]]
    (leave,) = tracker.update([], _scene(), wall_ms=14_500, stream_ms=14_500)
    assert [s["trackerID"] for s in leave["smartDetectSnapshots"]] == [ids["red"]]


@pytest.mark.parametrize(("first_x", "first_width", "initial_similarity"), [
    (0.95, 0.05, 0.47),  # clipped, despite above-threshold detector confidence
    (0.86, 0.10, 0.60),  # first sampled after the clipped box, still in poor light
])
def test_border_arrival_has_time_to_step_into_view(monkeypatch, first_x, first_width, initial_similarity):
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=15_000)
    ids = _left_view(tracker, (_person(0.85, w=0.14, h=0.30), "red"))
    scores = iter([initial_similarity, 0.60, 0.66, 0.74, 0.79, 0.89])
    monkeypatch.setattr(aiport_detector, "appearance_similarity", lambda *_: next(scores))

    arrivals = [_person(first_x, w=first_width, h=0.30)] + [
        _person(x, h=0.30) for x in (0.86, 0.79, 0.73, 0.67, 0.60)
    ]
    for i, det in enumerate(arrivals[:-1]):
        t = 6000 + i * 500
        assert tracker.update([det], _scene((det, "red")), wall_ms=t, stream_ms=t) == []
        assert tracker.active and tracker.needs_inference

    back = arrivals[-1]
    assert not tracker._returns_where_it_left(tracker._event_tracks[ids["red"]], back.box_norm)
    (moving,) = tracker.update([back], _scene((back, "red")), wall_ms=8500, stream_ms=8500)
    assert moving["edgeType"] == "moving"
    assert moving["descriptors"][0]["trackerID"] == ids["red"]
    assert list(tracker._tracks) == [ids["red"]]


@pytest.mark.parametrize("lost", [False, True])
def test_different_clipped_person_starts_new_event_after_review(lost):
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=15_000, stationary_timeout_ms=500)
    ids = _left_view(tracker, (_person(0.85), "red"))
    clipped = _person(0.95, w=0.05)
    back = _person(0.85)
    for t, det in [(6000, clipped), (6500, back), (7000, back)]:
        assert tracker.update([det], _scene((det, "blue")), wall_ms=t, stream_ms=t) == []
    t = 7500 if lost else 8500
    dets = [] if lost else [back]
    leave, enter = tracker.update(dets, _scene((back, "blue")), wall_ms=t, stream_ms=t)
    assert [leave["edgeType"], enter["edgeType"]] == ["leave", "enter"]
    assert [s["trackerID"] for s in leave["smartDetectSnapshots"]] == [ids["red"]]
    (new,) = enter["descriptors"]
    assert new["trackerID"] != ids["red"] and new["firstShownTimeMs"] == 6000


@pytest.mark.parametrize("arrivals", [
    [(0.84, "blue")],  # same spot, different colors
    [(0.02, "red")],  # same colors, but in through another edge
    [(0.84, "blue"), (0.05, "green")],
])
def test_arrival_that_differs_or_comes_in_elsewhere_starts_a_new_event(arrivals):
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    ids = _left_view(tracker, (_person(0.85), "red"))
    people = [(_person(x), color) for x, color in arrivals]
    leave, enter = tracker.update([d for d, _ in people], _scene(*people), wall_ms=6000, stream_ms=6000)
    assert [leave["edgeType"], enter["edgeType"]] == ["leave", "enter"]
    assert [s["trackerID"] for s in leave["smartDetectSnapshots"]] == [ids["red"]]
    new_ids = {d["trackerID"] for d in enter["descriptors"]}
    assert len(new_ids) == len(arrivals) and ids["red"] not in new_ids


def test_return_without_color_evidence_starts_a_new_event():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    ids = _left_view(tracker, (_person(0.85), "red"))
    leave, enter = tracker.update([_person(0.85)], b"", wall_ms=6000, stream_ms=6000)
    assert [leave["edgeType"], enter["edgeType"]] == ["leave", "enter"]
    assert enter["descriptors"][0]["trackerID"] != ids["red"]


def test_wait_for_return_ends_at_deadline():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    ids = _left_view(tracker, (_person(0.85), "red"))
    assert tracker.active and not tracker.needs_inference
    assert not tracker.hold_due(8500, 8500, None)
    assert tracker.update([], _scene(), wall_ms=8500, stream_ms=8500) == []
    assert tracker.hold_due(9000, 9000, None)
    (leave,) = tracker.update([], _scene(), wall_ms=9000, stream_ms=9000)
    assert leave["edgeType"] == "leave" and not tracker.active and not tracker.needs_inference
    assert not tracker.hold_due(9000, 9000, None)
    again = _person(0.85)
    (enter,) = tracker.update([again], _scene((again, "red")), wall_ms=9500, stream_ms=9500)
    assert enter["edgeType"] == "enter" and enter["descriptors"][0]["trackerID"] != ids["red"]


def test_same_person_at_hold_deadline_starts_new_event():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    person = _person(0.85)
    ids = _left_view(tracker, (person, "red"))
    leave, enter = tracker.update([person], _scene((person, "red")), wall_ms=9000, stream_ms=9000)
    assert [leave["edgeType"], enter["edgeType"]] == ["leave", "enter"]
    (snapshot,) = leave["smartDetectSnapshots"]
    assert snapshot["trackerID"] == ids["red"] and snapshot["clockBestWall"] == 1000
    assert enter["descriptors"][0]["trackerID"] != ids["red"]


def test_parked_vehicle_in_every_frame_does_not_interrupt_the_wait():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=25_000)
    person = _person(0.85)
    parked = Detection("vehicle", 0.95, (100, 300, 200, 100), (0.10, 0.30, 0.30, 0.40), "car")
    tracker.seed_baseline([parked], wall_ms=1000)
    events = []
    for ms in range(1000, 39_000, 500):
        here = ms <= 2500 or ms == 11_500
        scene = _scene((parked, "white"), (person, "red")) if here else _scene((parked, "white"))
        events.extend(tracker.update([parked, person] if here else [parked], scene, wall_ms=ms, stream_ms=ms))
        if ms == 8500:
            assert tracker.active and not tracker.needs_inference
    assert [e["edgeType"] for e in events if e["edgeType"] != "moving"] == ["enter", "leave"]
    (snapshot,) = events[-1]["smartDetectSnapshots"]
    assert snapshot["smartDetectSnapshotType"] == "person"


def test_merged_vehicle_fragments_keep_recognized_plate():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), allowed_types={"person", "vehicle", "licensePlate"})
    frame = _frame("blue")
    # Two fragments of the same parked-then-departing vehicle; only the lower-confidence one has a plate.
    car1 = Detection("vehicle", 0.96, (500, 600, 250, 150), (0.5, 0.6, 0.75, 0.75), "car")
    car2 = Detection("vehicle", 0.85, (580, 600, 250, 150), (0.58, 0.6, 0.83, 0.75), "car")
    for step, t in enumerate(range(1000, 16_000, 500)):
        pacing = 50 + 20 * (step % 5)
        tracker.update([_person(pacing / 1000), car1], frame, wall_ms=t, stream_ms=t)
    tracker.update([_person(0.1), car2], frame, wall_ms=16_500, stream_ms=16_500)
    woken_tid = next(tid for tid, tr in tracker._tracks.items() if tr.object_type == "vehicle")
    tracker.set_plate(woken_tid, "ABC1234", 0.92, [("ABC1234", 0.92)])
    (leave,) = tracker.update([], frame, wall_ms=25_000, stream_ms=25_000)
    (veh_snap,) = [s for s in leave["smartDetectSnapshots"] if s["smartDetectSnapshotType"] == "vehicle"]
    assert veh_snap["smartDetectSnapshotName"] == "ABC1234"
    assert leave["trackerIDAttrMap"][str(veh_snap["trackerID"])]["matchedName"] == "ABC1234"


def test_buffered_frames_use_frame_timeline_for_motion_matching():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer())
    frame = _frame("blue")
    # Two consecutive 1 fps car boxes read 20 ms apart in wall time, 1000 ms apart on the stream timeline.
    car1 = Detection("vehicle", 0.92, (200, 300, 160, 100), (0.20, 0.30, 0.36, 0.40), "car")
    car2 = Detection("vehicle", 0.92, (280, 300, 160, 100), (0.28, 0.30, 0.44, 0.40), "car")
    (enter,) = tracker.update([car1], frame, wall_ms=100_000, stream_ms=0, frame_timeline_ms=0)
    tid = enter["descriptors"][0]["trackerID"]
    tracker.update([car2], frame, wall_ms=100_020, stream_ms=20, frame_timeline_ms=1000)
    assert list(tracker._tracks) == [tid]


def test_reattaching_provisional_person_preserves_line_crossing():
    line = SmartLine(
        line_id=1, p1=(920.0, 0.0), p2=(920.0, 1000.0), point_a=(980.0, 500.0), direction="none",
        object_types={"person"},
    )
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=15_000, lines=[line])
    ids = _left_view(tracker, (_person(0.85, w=0.14, h=0.30), "red"))
    # Border arrival starts on one side of x=920, crosses it while under reentry review, then matches color.
    p1 = _person(0.95, w=0.05, h=0.30)  # center x=975 (>920)
    p2 = _person(0.86, w=0.10, h=0.30)  # center x=910 (<920) -> crosses line!
    p3 = _person(0.79, w=0.12, h=0.30)
    assert tracker.update([p1], _scene((p1, "blue")), wall_ms=6000, stream_ms=6000) == []
    assert tracker.update([p2], _scene((p2, "blue")), wall_ms=6500, stream_ms=6500) == []
    (moving,) = tracker.update([p3], _scene((p3, "red")), wall_ms=7000, stream_ms=7000)
    assert moving["descriptors"][0]["trackerID"] == ids["red"]
    assert moving["linesStatus"]["1"]["person"]["crosslineA2BAdd"] == 1


def test_simultaneous_return_and_new_arrival_do_not_reuse_old_snapshot():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    ids = _left_view(tracker, (_person(0.85), "red"))
    returning = replace(_person(0.84, y=0.30), confidence=0.86)
    newcomer = _person(0.10, y=0.30)
    leave1, enter2 = tracker.update(
        [returning, newcomer],
        _scene((returning, "red"), (newcomer, "blue")),
        wall_ms=6000,
        stream_ms=6000,
    )
    assert [leave1["edgeType"], enter2["edgeType"]] == ["leave", "enter"]
    (snap1,) = leave1["smartDetectSnapshots"]
    assert snap1["trackerID"] == ids["red"] and snap1["clockBestWall"] == 1000
    enter_by_tid = {d["trackerID"]: d for d in enter2["descriptors"]}
    assert enter_by_tid[ids["red"]]["firstShownTimeMs"] == 6000
    (leave2,) = tracker.update([], _scene(), wall_ms=20_000, stream_ms=20_000)
    by_tid = {s["trackerID"]: s for s in leave2["smartDetectSnapshots"]}
    assert by_tid[ids["red"]]["clockBestWall"] == 6000


def test_reentry_hold_respects_max_event_ms():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=25_000, max_event_ms=60_000)
    p = _person(0.5)
    frame = _scene((p, "red"))
    # Keep event alive until 54 s, then let track expire at 58 s (last_seen=54 s).
    for t in range(0, 54_500, 1000):
        x = 0.2 + 0.05 * (t // 1000 % 10)
        d = _person(x)
        tracker.update([d], _scene((d, "red")), wall_ms=t, stream_ms=t)
    assert tracker.update([], frame, wall_ms=58_000, stream_ms=58_000) == []
    assert tracker.hold_due(60_000, 60_000, None)
    (leave,) = tracker.update([], frame, wall_ms=60_000, stream_ms=60_000)
    assert leave["edgeType"] == "leave" and not tracker.active


def test_monochrome_return_starts_new_event():
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), reentry_ms=8000)
    p = _person(0.85)
    gray = _scene((p, (180, 180, 180)))
    (enter1,) = tracker.update([p], gray, wall_ms=1000, stream_ms=1000)
    first_tid = enter1["descriptors"][0]["trackerID"]
    assert tracker.update([], _scene(), wall_ms=5000, stream_ms=5000) == []
    leave, enter2 = tracker.update([p], gray, wall_ms=6000, stream_ms=6000)
    assert [leave["edgeType"], enter2["edgeType"]] == ["leave", "enter"]
    assert enter2["descriptors"][0]["trackerID"] != first_tid


def test_return_does_not_cross_a_line_while_out_of_view():
    lines = parse_protect_lines({"1": {"coord": [700, 620, 1000, 620, 800, 500], "objectTypes": ["person"]}})
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), lines=lines, reentry_ms=8000)
    before = _person(0.85)
    ids = _left_view(tracker, (before, "red"))

    # Back through the same edge, with the ground anchor now on the other side of the line.
    after = _person(0.85, y=0.08)
    (moving,) = tracker.update([after], _scene((after, "red")), wall_ms=6000, stream_ms=6000)
    assert moving["edgeType"] == "moving" and moving["linesStatus"] is None
    assert moving["descriptors"][0]["trackerID"] == ids["red"]

    # A crossing observed subsequently in frame still counts.
    (crossed,) = tracker.update([before], _scene((before, "red")), wall_ms=6500, stream_ms=6500)
    assert crossed["linesStatus"]["1"]["person"]["crosslineA2BAdd"] == 1


def _canvas(rect: tuple[int, int, int, int], size: tuple[int, int] = (1920, 1080)) -> bytes:
    img = Image.new("RGB", size, "black")
    img.paste("white", rect)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _norm(rect, size=(1920, 1080)):
    x1, y1, x2, y2 = rect
    return (x1 / size[0], y1 / size[1], x2 / size[0], y2 / size[1])


@pytest.mark.parametrize(
    ("rect", "size", "side", "region"),
    [
        ((900, 300, 1000, 800), (1920, 1080), 512, 650),  # tall person: 1.3 x 500px square, capped at 512
        ((1850, 700, 1910, 900), (1920, 1080), 260, 260),  # at the right edge: shifted inside, never squashed
        ((800, 0, 1200, 1080), (1920, 1080), 512, 1080),  # taller than the frame: clamped to the frame height
        ((612, 552, 660, 600), (1920, 1080), 256, 256),  # tiny 48x48 animal expands to 256x256 context square
        ((1880, 370, 1920, 418), (1920, 1080), 256, 256),  # tiny edge box expands and shifts cleanly inside
        ((400, 300, 436, 336), (1280, 720), 180, 180),  # 720p caps the context floor at short_side // 4
    ],
)
def test_detection_snapshot_is_square_around_whole_box(rect, size, side, region):
    jpeg, w, h = crop_detection_jpeg(_canvas(rect, size=size), _norm(rect, size=size))
    assert (w, h) == (side, side)
    with Image.open(BytesIO(jpeg)) as img:
        assert img.size == (side, side)
        white = float((np.asarray(img.convert("L")) > 128).mean())
    # The whole box is inside the square, at its true aspect ratio (no stretching).
    box_area = (rect[2] - rect[0]) * (rect[3] - rect[1])
    assert white == pytest.approx(box_area / region**2, abs=0.02)


def test_leave_snapshots_are_square_and_full_fov_keeps_frame_resolution():
    snapshots = SnapshotRingBuffer()
    tracker = SmartDetectTracker(device_id="CAM", snapshots=snapshots)
    rect = (900, 300, 1000, 800)
    det = Detection("person", 0.95, (468, 277, 52, 463), _norm(rect))
    tracker.update([det], _canvas(rect), wall_ms=1000, stream_ms=0)
    (leave,) = tracker.update([], b"", wall_ms=7000, stream_ms=6000)
    (snap,) = leave["smartDetectSnapshots"]
    assert (snap["smartDetectSnapshotWidth"], snap["smartDetectSnapshotHeight"]) == (512, 512)
    with Image.open(BytesIO(snapshots.get(snap["smartDetectSnapshot"]))) as img:
        assert img.size == (512, 512)
    assert (leave["smartDetectSnapshotFullFoVWidth"], leave["smartDetectSnapshotFullFoVHeight"]) == (1920, 1080)


@pytest.mark.parametrize(
    ("settings", "expected", "winning_color"),
    [
        ({}, [("person", 66), ("animal", 75), ("vehicle", 98), ("vehicle", 97)], "red"),
        ({"thumbnail_priority": ()}, [("vehicle", 98), ("vehicle", 97), ("vehicle", 96), ("vehicle", 95)], "blue"),
        (
            {"thumbnail_priority": ("person", "animal", "person", "vehicle")},
            [("person", 66), ("animal", 75), ("vehicle", 98), ("vehicle", 97)],
            "red",
        ),
    ],
    ids=["default", "disabled", "duplicate-type"],
)
def test_thumbnail_priority_applies_before_track_cap(settings, expected, winning_color):
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), confirm_hits=1, **settings)
    vehicles = [
        replace(_person(x, w=0.10), object_type="vehicle", confidence=score)
        for x, score in zip((0.07, 0.27, 0.47, 0.67), (0.95, 0.96, 0.97, 0.98), strict=True)
    ]
    person = replace(_person(0.84), confidence=0.66)
    animal = replace(_person(0.27, y=0.76, h=0.14), object_type="animal", confidence=0.75)
    tracker.update(vehicles, _frame("blue"), wall_ms=1000, stream_ms=0)
    (moving,) = tracker.update([*vehicles, person, animal], _frame("red"), wall_ms=1500, stream_ms=500)
    assert len(moving["descriptors"]) == 6
    (leave,) = tracker.update([], b"", wall_ms=7000, stream_ms=6000)
    descriptors = leave["descriptors"]
    snapshots = leave["smartDetectSnapshots"]
    assert [(desc["objectType"], desc["confidenceLevel"]) for desc in descriptors] == expected
    assert [snap["smartDetectSnapshotType"] for snap in snapshots] == [kind for kind, _ in expected]
    assert [snap["trackerID"] for snap in snapshots] == [desc["trackerID"] for desc in descriptors]
    assert tracker.snapshots.get(leave["smartDetectSnapshotFullFoV"]) == _frame(winning_color)


@pytest.mark.parametrize("settings", [{}, {"thumbnail_priority": ()}, {"thumbnail_priority": ("person", "animal")}])
def test_thumbnail_priority_keeps_package_ahead_of_unranked_vehicle(settings):
    tracker = SmartDetectTracker("CAM", SnapshotRingBuffer(), allowed_types={"package", "vehicle"}, **settings)
    vehicle = replace(_person(0.67), object_type="vehicle", confidence=0.95)
    package = replace(_person(0.27, h=0.12), object_type="package", confidence=0.58)
    tracker.update([vehicle, package], _frame("blue"), wall_ms=1000, stream_ms=0)
    (leave,) = tracker.update([], b"", wall_ms=7000, stream_ms=6000)
    assert [snap["smartDetectSnapshotType"] for snap in leave["smartDetectSnapshots"]] == ["package", "vehicle"]


def test_thumbnail_priority_keeps_line_crossing_tiebreaker_within_type():
    line = SmartLine(7, (500, 0), (500, 1000), (400, 500), direction="A2B", object_types={"person"})
    tracker = SmartDetectTracker(
        "CAM", SnapshotRingBuffer(), confirm_hits=1, lines=[line], thumbnail_priority=("person", "vehicle")
    )
    vehicle = replace(_person(0.67), object_type="vehicle", confidence=0.98)
    other_person = replace(_person(0.10), confidence=0.90)
    for wall_ms, x in [(1000, 0.415), (1500, 0.455)]:
        crosser = replace(_person(x), confidence=0.73)
        tracker.update([vehicle, other_person, crosser], _frame("blue"), wall_ms=wall_ms, stream_ms=wall_ms - 1000)
    (leave,) = tracker.update([], b"", wall_ms=7000, stream_ms=6000)
    assert [(d["objectType"], d["confidenceLevel"], d["lines"]) for d in leave["descriptors"]] == [
        ("person", 73, [7]), ("person", 90, []), ("vehicle", 98, []),
    ]


def test_thumbnail_priority_retains_package_snapshot_and_closes_all_zones():
    person_zone = SmartZone(zone_id=1, polygon=[(0, 0), (600, 0), (600, 1000), (0, 1000)])
    package_zone = SmartZone(zone_id=2, polygon=[(600, 0), (1000, 0), (1000, 1000), (600, 1000)])
    tracker = SmartDetectTracker(
        "CAM",
        SnapshotRingBuffer(),
        allowed_types={"person", "package"},
        zones=[person_zone, package_zone],
        confirm_hits=1,
    )
    people = [
        replace(_person(x, w=0.08), confidence=score)
        for x, score in zip((0.05, 0.18, 0.31, 0.44), (0.81, 0.85, 0.90, 0.94), strict=True)
    ]
    package = replace(_person(0.75, w=0.10, h=0.12), object_type="package", confidence=0.58)
    (enter,) = tracker.update([*people, package], _frame("blue"), wall_ms=1000, stream_ms=0)
    assert set(enter["zonesStatus"]) == {"1", "2"}
    (leave,) = tracker.update([], b"", wall_ms=7000, stream_ms=6000)
    assert set(leave["zonesStatus"]) == {"1", "2"}
    assert all(entry["status"] == "leave" for entry in leave["zonesStatus"].values())
    assert [(s["smartDetectSnapshotType"], d["confidenceLevel"]) for s, d in zip(
        leave["smartDetectSnapshots"], leave["descriptors"], strict=True
    )] == [("person", 94), ("person", 90), ("person", 85), ("package", 58)]


@pytest.mark.parametrize(
    ("priority", "expected_order", "winning_color"),
    [
        (("licensePlate", "person", "vehicle"), [("vehicle", "ABC123"), ("person", ""), ("vehicle", "")], "blue"),
        (("person", "licensePlate"), [("person", ""), ("vehicle", "ABC123"), ("vehicle", "")], "red"),
        (("person", "animal", "package", "vehicle"), [("person", ""), ("vehicle", ""), ("vehicle", "ABC123")], "red"),
    ],
)
def test_thumbnail_priority_applies_license_plate_rank_to_plated_vehicle(priority, expected_order, winning_color):
    tracker = SmartDetectTracker(
        "CAM",
        SnapshotRingBuffer(),
        allowed_types={"person", "vehicle", "licensePlate"},
        confirm_hits=1,
        thumbnail_priority=priority,
    )
    plated_vehicle = replace(_person(0.67, w=0.12), object_type="vehicle", confidence=0.88)
    plain_vehicle = replace(_person(0.84, w=0.12), object_type="vehicle", confidence=0.96)
    person = replace(_person(0.15), confidence=0.72)
    (enter,) = tracker.update([plated_vehicle], _frame("blue"), wall_ms=1000, stream_ms=0)
    vehicle_tid = enter["descriptors"][0]["trackerID"]
    assert tracker.set_plate(vehicle_tid, "ABC123", 0.95, [("ABC123", 0.95)])
    tracker.update([plated_vehicle, plain_vehicle, person], _frame("red"), wall_ms=1500, stream_ms=500)
    (leave,) = tracker.update([], b"", wall_ms=7000, stream_ms=6000)
    assert [(d["objectType"], d["name"]) for d in leave["descriptors"]] == expected_order
    assert tracker.snapshots.get(leave["smartDetectSnapshotFullFoV"]) == _frame(winning_color)


def test_leave_clock_best_wall_matches_published_track_timestamps():
    """Every leave snapshot's clockBestWall must match an emitted enter/moving descriptor timestamp."""
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer(), moving_interval_ms=500)
    frame = _canvas((612, 552, 660, 600))
    box_a = (0.319, 0.511, 0.344, 0.555)
    box_b = (0.700, 0.511, 0.725, 0.555)

    def det_a(conf: float) -> Detection:
        return Detection("animal", conf, (319, 511, 25, 44), box_a, from_crop=True)

    def det_b(conf: float) -> Detection:
        return Detection("animal", conf, (700, 511, 25, 44), box_b, from_crop=True)

    published: dict[int, set[int]] = {}

    def record(events):
        for ev in events:
            if ev["edgeType"] in {"enter", "moving"}:
                for desc in ev["descriptors"]:
                    published.setdefault(desc["trackerID"], set()).add(desc["timestamp"])
        return events

    # 1. Tentative hit 1 (higher conf=0.72 at t=1000) confirms on hit 2 (lower conf=0.65 at t=1500):
    # best_wall_ms must re-anchor to the published enter timestamp (1500), not unpublished 1000.
    assert record(tracker.update([det_a(0.72)], frame, wall_ms=1000, stream_ms=1000)) == []
    evs_enter = record(tracker.update([det_a(0.65)], frame, wall_ms=1500, stream_ms=1500))
    assert [e["edgeType"] for e in evs_enter] == ["enter"]
    tid_a = evs_enter[0]["descriptors"][0]["trackerID"]

    # 2. Confidence upgrade on the identical box at +490ms (< moving_interval_ms=500) must emit
    # moving so clockBestWall=1990 is present in Protect's smartDetectTracks.
    evs_up = record(tracker.update([det_a(0.75)], frame, wall_ms=1990, stream_ms=1990))
    assert [e["edgeType"] for e in evs_up] == ["moving"]
    assert evs_up[0]["descriptors"][0]["timestamp"] == 1990

    # 3. A second track confirming and joining the open event < 500ms after the last moving event
    # must emit moving immediately with its own published timestamp (2200).
    record(tracker.update([det_a(0.66), det_b(0.70)], frame, wall_ms=2050, stream_ms=2050))
    evs_join = record(tracker.update([det_a(0.66), det_b(0.64)], frame, wall_ms=2200, stream_ms=2200))
    assert [e["edgeType"] for e in evs_join] == ["moving"]

    (leave,) = tracker.update([], b"", wall_ms=8000, stream_ms=8000)
    assert leave["edgeType"] == "leave"
    snaps = {s["trackerID"]: s["clockBestWall"] for s in leave["smartDetectSnapshots"]}
    assert snaps[tid_a] == 1990
    assert len(snaps) == 2
    for tid, best_wall in snaps.items():
        assert best_wall in published[tid], (tid, best_wall, published)


def test_reanchoring_on_monochrome_confirm_preserves_reentry_appearance():
    """Re-anchoring best_wall_ms on first publish must not lose a tentative frame's color signature."""
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer(), reentry_ms=8000)
    base1 = _person(0.85)
    base2 = _person(0.80)
    p1 = Detection("person", 0.75, base1.box_1000, base1.box_norm)
    p2 = Detection("person", 0.70, base2.box_1000, base2.box_norm)
    color_frame = _scene((p1, "red"))
    gray_frame = _scene((p2, (180, 180, 180)))

    # Tentative hit 1 in color, confirming hit 2 in monochrome -> enter published at t=1500.
    assert tracker.update([p1], color_frame, wall_ms=1000, stream_ms=1000) == []
    (enter,) = tracker.update([p2], gray_frame, wall_ms=1500, stream_ms=1500)
    assert enter["edgeType"] == "enter"
    tid = enter["descriptors"][0]["trackerID"]

    # Person leaves view and enters the reentry hold, then returns in color -> must keep same ID!
    assert tracker.update([], _scene(), wall_ms=5500, stream_ms=5500) == []
    evs_return = tracker.update([_person(0.85)], color_frame, wall_ms=6500, stream_ms=6500)
    assert [e["edgeType"] for e in evs_return] == ["moving"]
    assert evs_return[0]["descriptors"][0]["trackerID"] == tid
