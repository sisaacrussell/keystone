"""Protect 7.3.74 AI Port line crossing (smartDetectLines) and loitering zones (smartDetectLoiterZones)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_detector import (
    Detection,
    SmartDetectTracker,
    SmartZone,
    SnapshotRingBuffer,
    parse_protect_lines,
    parse_protect_loiter_zones,
    segments_intersect,
)
from keystone.config import Config


def _jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 180), (90, 120, 150)).save(buf, format="JPEG")
    return buf.getvalue()


FRAME = _jpeg()


def _det(
    obj: str,
    cx: float,
    bottom: float,
    *,
    w: float = 0.10,
    h: float = 0.20,
    conf: float = 0.90,
) -> Detection:
    """Detection whose bottom-center (ground anchor) sits at (cx, bottom) in 0..1 coords."""
    x1, y1, x2, y2 = cx - w / 2, bottom - h, cx + w / 2, bottom
    box_1000 = (round(x1 * 1000), round(y1 * 1000), round(w * 1000), round(h * 1000))
    return Detection(obj, conf, box_1000, (x1, y1, x2, y2), "car" if obj == "vehicle" else None)


def _tracker(**kw: Any) -> SmartDetectTracker:
    kw.setdefault("confirm_hits", 1)
    kw.setdefault("moving_interval_ms", 60_000)  # crossings must still be reported immediately
    return SmartDetectTracker(device_id="AABBCCDDEEFF", snapshots=SnapshotRingBuffer(64), **kw)


# Horizontal tripwire across the middle; PointA above the line (smaller y) => Side A is "up".
LINE_RAW = {
    "1": {
        "coord": [100, 500, 900, 500, 500, 400],
        "crosslineDirection": "none",
        "sensitivity": 50,
        "objectTypes": ["person", "vehicle"],
        "triggerLight": False,
    }
}


def _run(tracker: SmartDetectTracker, frames: list[list[Detection]], *, t0: int = 1_000, step: int = 400):
    events: list[dict[str, Any]] = []
    t = t0
    for dets in frames:
        events.extend(tracker.update(dets, FRAME, wall_ms=t, stream_ms=t))
        t += step
    return events, t


def _line_events(events: list[dict[str, Any]], line_id: str = "1") -> list[dict[str, Any]]:
    return [e["linesStatus"][line_id] for e in events if e.get("linesStatus") and line_id in e["linesStatus"]]


# ---------------------------------------------------------------- parsing


def test_parse_protect_lines_formats_and_validation():
    lines = parse_protect_lines(
        {
            "1": LINE_RAW["1"],
            "2": {"coord": [0, 0, 1000, 0], "crosslineDirection": "a2b", "objectTypes": ["vehicle"]},
            "3": {"coord": [100, 100, 900, 900, 0, 1000], "crosslineDirection": "B2A"},
            "4": {"coord": [1, 2, 3]},  # malformed length
            "5": {"coord": [5, 5, 5, 5]},  # zero length
            "6": {"coord": ["x", 1, 2, 3]},  # non-numeric
            "bad": {"coord": [0, 0, 10, 10]},  # non-int id
            "7": "nope",
            "8": {"coord": [0, 500, 1000, 500, 300, 500]},  # PointA on the line -> default perpendicular
        }
    )
    assert [ln.line_id for ln in lines] == [1, 2, 3, 8]
    l1, l2, l3, l8 = lines
    assert l1.point_a == (500.0, 400.0)
    assert l1.direction == "none" and l1.object_types == {"person", "vehicle"}
    assert l1.signed_distance(500, 300) * l1.side_a > 0  # above the line is Side A
    assert l1.signed_distance(500, 700) * l1.side_a < 0
    assert l2.direction == "A2B" and l2.object_types == {"vehicle"}
    # 4-coord fallback: PointA is the midpoint shifted along a perpendicular, off the line
    assert l2.point_a[0] == 500.0 and abs(l2.point_a[1]) > 1
    assert l3.direction == "B2A" and l3.point_a == (0.0, 1000.0) and l3.object_types is None
    assert abs(l8.signed_distance(*l8.point_a)) > 1
    assert parse_protect_lines({}) == []
    assert parse_protect_lines(None) == []


def test_segments_intersect_finite():
    assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))
    assert not segments_intersect((0, 0), (1, 1), (5, 0), (5, 10))
    assert segments_intersect((5, 0), (5, 5), (0, 5), (10, 5))  # touching endpoint


def test_parse_protect_loiter_zones_trigger_maps():
    zones = parse_protect_loiter_zones(
        {
            "1": {
                "coord": [0, 0, 1000, 0, 1000, 1000, 0, 1000],
                "sensitivity": 50,
                "objectTypes": ["person", "vehicle"],
                # Protect: Object.assign({}, loiterTriggers.map(e => e.serialize()))
                "loiterTriggerTimeMaps": {
                    "0": {"objectType": "person", "loiterTriggerTime": 5000},
                    "1": {"objectType": "vehicle", "loiterTriggerTime": 30000},
                },
            },
            "2": {
                "coord": [0, 0, 500, 0, 500, 500],
                "objectTypes": ["person"],
                "loiterTriggerTimeMaps": [
                    {"objectType": "person", "triggerTime": 200},  # clamped up to 1000 ms
                    {"objectType": "animal", "loiterTriggerTime": "junk"},
                    "garbage",
                ],
            },
            "3": {"coord": [0, 0, 10, 10]},  # not a polygon
            "4": {"coord": [0, 0, 100, 0, 100, 100]},  # no trigger map -> defaults
        }
    )
    assert [z.zone_id for z in zones] == [1, 2, 4]
    z1, z2, z4 = zones
    assert z1.trigger_ms_for("person") == 5000
    assert z1.trigger_ms_for("vehicle") == 30000
    assert z1.trigger_ms_for("animal") == 5000  # default
    assert z1.object_types == {"person", "vehicle"}
    assert z2.trigger_ms == {"person": 1000}
    assert z4.object_types is None and z4.trigger_ms_for("person") == 5000
    assert parse_protect_loiter_zones({}) == []


# ---------------------------------------------------------------- line crossing


def _walk(start: float, end: float, steps: int, cx: float = 0.5, obj: str = "person") -> list[list[Detection]]:
    return [[_det(obj, cx, start + (end - start) * i / (steps - 1))] for i in range(steps)]


def test_a2b_crossing_reported_immediately_with_counts():
    tr = _tracker(lines=parse_protect_lines(LINE_RAW))
    ev_enter = tr.update([_det("person", 0.5, 0.30)], FRAME, wall_ms=1_000, stream_ms=1_000)
    assert [e["edgeType"] for e in ev_enter] == ["enter"]
    assert ev_enter[0]["linesStatus"] is None  # nothing crossed yet

    events, _ = _run(tr, _walk(0.35, 0.75, 6), t0=1_400)
    lines = _line_events(events)
    assert len(lines) > 1
    st = lines[0]
    assert st["status"] == "enter" and 1 <= st["level"] <= 99
    assert st["person"] == {"crosslineA2B": 1, "crosslineB2A": 0, "crosslineA2BAdd": 1, "crosslineB2AAdd": 0}
    for update in lines[1:]:
        assert update["status"] == "moving"
        assert update["person"] == {"crosslineA2B": 1, "crosslineB2A": 0, "crosslineA2BAdd": 0, "crosslineB2AAdd": 0}
    crossing_ev = next(e for e in events if e.get("linesStatus"))
    assert crossing_ev["edgeType"] == "moving"
    assert crossing_ev["descriptors"][0]["lines"] == [1]
    assert crossing_ev["zonesStatus"]["1"]["status"] == "moving"  # zone reporting unchanged


def test_slow_crossing_confirms_weak_person_on_second_observation():
    tracker = _tracker(lines=parse_protect_lines(LINE_RAW), confirm_hits=2)
    events, _ = _run(tracker, [[_det("person", 0.5, y, conf=0.65)] for y in (0.49, 0.51)])
    assert _line_events(events)[0]["person"]["crosslineA2BAdd"] == 1


def test_b2a_crossing_and_direction_filter():
    tr = _tracker(lines=parse_protect_lines(LINE_RAW))
    events, _ = _run(tr, _walk(0.75, 0.30, 8))
    st = _line_events(events)[0]
    assert st["person"]["crosslineB2A"] == 1 and st["person"]["crosslineB2AAdd"] == 1
    assert st["person"]["crosslineA2B"] == 0

    only_a2b = {"1": dict(LINE_RAW["1"], crosslineDirection="A2B")}
    tr2 = _tracker(lines=parse_protect_lines(only_a2b))
    events2, _ = _run(tr2, _walk(0.75, 0.30, 8))
    assert _line_events(events2) == []  # B2A ignored on an A2B-only line


def test_object_type_filter_on_line():
    raw = {"1": dict(LINE_RAW["1"], objectTypes=["vehicle"])}
    tr = _tracker(lines=parse_protect_lines(raw))
    events, _ = _run(tr, _walk(0.30, 0.75, 8))
    assert _line_events(events) == []


def test_cumulative_and_delta_counts_across_two_objects():
    tr = _tracker(lines=parse_protect_lines(LINE_RAW), leave_grace_ms=1_000)
    events, t = _run(tr, _walk(0.30, 0.75, 8, cx=0.3))
    assert _line_events(events)[0]["person"]["crosslineA2B"] == 1
    # Track disappears -> line leave
    leave_events, t = _run(tr, [[], [], [], [], []], t0=t)
    leave_st = _line_events(leave_events)
    assert leave_st and leave_st[-1]["status"] == "leave"
    assert leave_st[-1]["person"]["crosslineA2BAdd"] == 0
    leave_ev = next(e for e in leave_events if e["edgeType"] == "leave")
    assert leave_ev["descriptors"][0]["lines"] == [1]
    assert leave_ev["trackerIDAttrMap"][str(leave_ev["descriptors"][0]["trackerID"])]["zone"] == [1]

    # Second person crosses later: cumulative 2, add 1
    events2, _ = _run(tr, _walk(0.30, 0.75, 8, cx=0.7), t0=t)
    st = _line_events(events2)[0]
    assert st["status"] == "enter"
    assert st["person"] == {"crosslineA2B": 2, "crosslineB2A": 0, "crosslineA2BAdd": 1, "crosslineB2AAdd": 0}


def test_jitter_and_bounce_do_not_double_count():
    tr = _tracker(lines=parse_protect_lines(LINE_RAW))
    # Hovering inside the hysteresis band around y=500 never counts
    hover = [[_det("person", 0.5, b)] for b in (0.48, 0.497, 0.503, 0.498, 0.502, 0.499)]
    events, t = _run(tr, hover)
    assert _line_events(events) == []

    # Real crossing, then a bounce back across within the cooldown, then forward again
    path = [0.42, 0.47, 0.53, 0.47, 0.53, 0.58, 0.62]
    events, t = _run(tr, [[_det("person", 0.5, b)] for b in path], t0=t, step=200)
    st = _line_events(events)
    adds = [s["person"]["crosslineA2BAdd"] + s["person"]["crosslineB2AAdd"] for s in st]
    assert sum(adds) == 1, st
    assert st[-1]["person"]["crosslineA2B"] == 1 and st[-1]["person"]["crosslineB2A"] == 0


def test_trajectory_missing_finite_segment_is_not_a_crossing():
    raw = {"1": {"coord": [400, 500, 600, 500, 500, 400], "crosslineDirection": "none"}}
    tr = _tracker(lines=parse_protect_lines(raw))
    events, _ = _run(tr, _walk(0.30, 0.75, 8, cx=0.15))  # passes left of the segment
    assert _line_events(events) == []


def test_line_only_track_outside_smart_zones():
    # Smart zone covers only the right edge; the tripwire is on the left.
    zone = SmartZone(zone_id=1, polygon=[(900, 0), (1000, 0), (1000, 1000), (900, 1000)])
    raw = {"2": {"coord": [0, 500, 400, 500, 200, 400], "crosslineDirection": "none"}}
    tr = _tracker(zones=[zone], lines=parse_protect_lines(raw), leave_grace_ms=1_000)
    events, t = _run(tr, _walk(0.30, 0.75, 8, cx=0.2))
    assert events and events[0]["edgeType"] == "enter"  # opened by the crossing, not a zone
    assert events[0]["zonesStatus"] == {}
    assert events[0]["linesStatus"]["2"]["status"] == "enter"
    assert events[0]["descriptors"][0]["zones"] == []
    assert events[0]["descriptors"][0]["lines"] == [2]
    leave, _ = _run(tr, [[], [], [], [], []], t0=t)
    leave_ev = [e for e in leave if e["edgeType"] == "leave"]
    assert len(leave_ev) == 1
    assert leave_ev[0]["linesStatus"]["2"]["status"] == "leave"
    assert leave_ev[0]["smartDetectSnapshots"]


def test_set_lines_clears_on_empty():
    tr = _tracker(lines=parse_protect_lines(LINE_RAW))
    _run(tr, _walk(0.30, 0.75, 8))
    assert tr._line_counts
    tr.set_lines(parse_protect_lines({}))
    assert tr.lines == [] and tr._line_counts == {} and tr._line_open == set()


# ---------------------------------------------------------------- loitering

LOITER_RAW = {
    "1": {
        "coord": [0, 0, 600, 0, 600, 1000, 0, 1000],  # left 60% of the frame
        "sensitivity": 50,
        "objectTypes": ["person"],
        "loiterTriggerTimeMaps": {"0": {"objectType": "person", "loiterTriggerTime": 5000}},
    }
}


def _loiter_events(events: list[dict[str, Any]], zid: str = "1") -> list[dict[str, Any]]:
    return [e for e in events if e.get("loiterZonesStatus") and zid in e["loiterZonesStatus"]]


def test_loiter_enter_moving_leave():
    tr = _tracker(loiter_zones=parse_protect_loiter_zones(LOITER_RAW), leave_grace_ms=1_000, moving_interval_ms=2_000)
    # Person pacing inside the zone for 8s
    frames = [[_det("person", 0.2 + 0.01 * (i % 4), 0.6)] for i in range(17)]
    events, t = _run(tr, frames, step=500)
    loiter = _loiter_events(events)
    statuses = [e["loiterZonesStatus"]["1"]["status"] for e in loiter]
    assert statuses[0] == "enter" and "moving" in statuses[1:]
    trig = loiter[0]
    assert trig["clockWall"] - 1_000 >= 5_000  # fired once dwell reached the trigger time
    assert trig["clockWall"] - 1_000 < 5_600  # ...and immediately, not on the 2s moving cadence
    desc = trig["descriptors"][0]
    assert desc["loiterZones"] == [1]
    assert desc["idleSinceTimeMs"] == 1_000 and desc["firstShownTimeMs"] == 1_000

    # Walks out of the loiter zone (still inside the default smart zone) -> loiter leave mid-event
    walk_out = [[_det("person", 0.23 + 0.04 * i, 0.6)] for i in range(1, 13)]
    events2, t = _run(tr, walk_out, t0=t, step=300)
    loiter2 = _loiter_events(events2)
    left = [e for e in loiter2 if e["loiterZonesStatus"]["1"]["status"] == "leave"]
    assert len(left) == 1 and left[0]["edgeType"] == "moving"  # reported immediately, event stays open
    assert left[0]["descriptors"][0]["loiterZones"] == []
    assert left[0]["descriptors"][0]["idleSinceTimeMs"] == 0
    assert len(tr._tracks) == 1

    # Disappears -> event leave carries the loiter history on the snapshot descriptor
    events3, _ = _run(tr, [[], [], [], []], t0=t, step=500)
    leave = next(e for e in events3 if e["edgeType"] == "leave")
    assert leave["loiterZonesStatus"] is None  # already closed
    assert leave["descriptors"][0]["loiterZones"] == [1]


def test_loiter_leave_on_disappearance():
    tr = _tracker(loiter_zones=parse_protect_loiter_zones(LOITER_RAW), leave_grace_ms=1_000)
    frames = [[_det("person", 0.2 + 0.01 * (i % 4), 0.6)] for i in range(13)]
    events, t = _run(tr, frames, step=500)
    assert _loiter_events(events)
    events2, _ = _run(tr, [[], [], [], []], t0=t, step=500)
    leave = next(e for e in events2 if e["edgeType"] == "leave")
    assert leave["loiterZonesStatus"] == {"1": {"status": "leave", "level": 90}}


def test_reentry_wait_does_not_extend_a_loiter_alarm():
    tr = _tracker(loiter_zones=parse_protect_loiter_zones(LOITER_RAW), reentry_ms=25_000)
    person = _det("person", 0.055, 0.6)  # within the loiter zone, at the left edge
    events, next_ms = _run(tr, [[person]] * 12, step=500)
    assert _loiter_events(events)[0]["loiterZonesStatus"]["1"]["status"] == "enter"
    events, _ = _run(tr, [[]] * 10, t0=next_ms, step=500)
    (leave,) = [e for e in events if e["edgeType"] == "leave"]
    assert leave["loiterZonesStatus"] == {"1": {"status": "leave", "level": 90}}
    assert leave["clockWall"] == next_ms + tr.leave_grace_ms


def test_exit_before_trigger_does_not_fire():
    tr = _tracker(loiter_zones=parse_protect_loiter_zones(LOITER_RAW))
    inside = [[_det("person", 0.3 + 0.01 * (i % 2), 0.6)] for i in range(6)]  # 2.5s inside
    out_xs = [0.31 + 0.04 * i for i in range(1, 12)] + [0.75] * 4  # ~1s to exit, then 2s outside
    back_xs = [0.75 - 0.04 * i for i in range(1, 9)]  # walks back in; dwell restarts from zero
    outside = [[_det("person", x, 0.6)] for x in out_xs]
    back_in = [[_det("person", x, 0.6)] for x in back_xs]
    events, _ = _run(tr, inside + outside + back_in, step=250)
    assert len(tr._tracks) == 1  # same track throughout
    assert _loiter_events(events) == []


def test_stationary_suppression_spares_loiterer_but_not_parked_car():
    loiter_raw = {
        "1": {
            "coord": [0, 0, 500, 0, 500, 1000, 0, 1000],
            "objectTypes": ["person"],
            "loiterTriggerTimeMaps": {"0": {"objectType": "person", "loiterTriggerTime": 30000}},
        }
    }
    tr = _tracker(
        loiter_zones=parse_protect_loiter_zones(loiter_raw),
        stationary_timeout_ms=12_000,
        moving_interval_ms=5_000,
    )
    person = _det("person", 0.25, 0.7)  # perfectly still inside the loiter zone
    parked_car = _det("vehicle", 0.80, 0.8, w=0.2, h=0.15)  # outside any loiter zone
    car_in_person_zone = _det("vehicle", 0.30, 0.3, w=0.15, h=0.1)  # loiter zone is person-only

    events, _ = _run(tr, [[person, parked_car, car_in_person_zone]] * 90, step=500)  # 45s

    loiter = _loiter_events(events)
    assert loiter, "person standing still in a loiter zone must trigger loitering"
    assert loiter[0]["loiterZonesStatus"]["1"]["status"] == "enter"
    trigger_ms = loiter[0]["clockWall"]
    assert 31_000 <= trigger_ms < 32_000  # 30s dwell from t=1s, never cut short by the 12s timeout

    tracks = {t.object_type + str(t.box_norm[0] > 0.5): t for t in tr._tracks.values()}
    assert tracks["vehicleTrue"].stationary is True  # parked car outside loiter zone suppressed
    assert tracks["vehicleFalse"].stationary is True  # vehicle in a person-only loiter zone suppressed
    # Cars dropped out of live payloads after 12s while the loiterer kept the event alive
    live_late = [e for e in events if 14_000 <= e["clockWall"] and e["edgeType"] != "leave"]
    assert live_late and all({d["objectType"] for d in e["descriptors"]} == {"person"} for e in live_late)

    # A frozen loiterer is released to stationary suppression one full timeout after the trigger
    leave = [e for e in events if e["edgeType"] == "leave"]
    assert len(leave) == 1
    assert leave[0]["clockWall"] == trigger_ms + 12_000
    assert leave[0]["loiterZonesStatus"] == {"1": {"status": "leave", "level": 90}}
    assert tr.active is False
    assert tr.update([person, parked_car, car_in_person_zone], FRAME, wall_ms=60_000, stream_ms=60_000) == []


def test_parked_car_without_loiter_zone_still_suppressed():
    tr = _tracker(lines=parse_protect_lines(LINE_RAW), stationary_timeout_ms=12_000)
    car = _det("vehicle", 0.8, 0.3, w=0.2, h=0.15)
    events, _ = _run(tr, [[car]] * 40, step=500)
    assert events[-1]["edgeType"] == "leave"
    assert tr.active is False


# ---------------------------------------------------------------- AiPortService wiring


class _FakeDetector:
    async def prepare(self) -> None:
        return None

    async def detect(
        self, image_bytes: bytes, *, confidence_threshold: float | None = None
    ) -> list[Detection]:
        return []


def _svc(tmp_path: Path) -> AiPortService:
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    return AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]


def test_features_advertise_lines_and_loiter(tmp_path: Path):
    feats = _svc(tmp_path)._features_payload()
    assert feats["smartDetectLines"] is True
    assert feats["smartDetectLoiterZones"] is True
    assert feats["smartDetectZones"] is True
    # Protect 7.3.74 maps hasLineCrossing/hasLineCrossingCounting from smartDetect tokens
    # and excludeZones from the singular excludeZone capability dict.
    assert "lineCrossing" in feats["smartDetect"]
    assert "lineCrossingCounting" in feats["smartDetect"]
    assert feats["excludeZone"] == {"maxZones": 16, "rectangleOnly": False}


async def test_smart_detect_settings_wire_lines_and_loiter(tmp_path: Path):
    svc = _svc(tmp_path)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    cam.tracker = _tracker()
    svc._cameras["CAM1"] = cam

    svc._handle_smart_detect_settings(
        {"deviceID": "cam1", "lines": LINE_RAW, "loiterZones": LOITER_RAW, "zones": {"1": {"coord": []}}}
    )
    assert [ln.line_id for ln in cam.lines] == [1]
    assert [z.zone_id for z in cam.loiter_zones] == [1]
    assert [ln.line_id for ln in cam.tracker.lines] == [1]
    assert [z.zone_id for z in cam.tracker.loiter_zones] == [1]

    # Settings push without the keys leaves them untouched
    svc._handle_smart_detect_settings({"deviceID": "CAM1", "objectTypes": ["person"]})
    assert cam.lines and cam.tracker.loiter_zones

    # Protect sends {} when all lines / loiter zones are deleted
    svc._handle_smart_detect_settings({"deviceID": "CAM1", "lines": {}, "loiterZones": {}})
    assert cam.lines == [] and cam.loiter_zones == []
    assert cam.tracker.lines == [] and cam.tracker.loiter_zones == []

    # A tracker created later by _ensure_analyzer picks up the camera's current config
    svc._handle_smart_detect_settings({"deviceID": "CAM1", "lines": LINE_RAW, "loiterZones": LOITER_RAW})
    cam.tracker = None
    svc._ensure_analyzer(cam)
    try:
        assert [ln.line_id for ln in cam.tracker.lines] == [1]
        assert [z.zone_id for z in cam.tracker.loiter_zones] == [1]
    finally:
        await svc._stop_camera_pipelines(cam)
