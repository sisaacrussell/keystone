"""Protect receives ordinary motion confirmation times; the sensor retains its original edges."""

import pytest

from keystone.aiport_basic_motion import BasicMotionDelivery, BasicMotionPolicy
from keystone.aiport_detector import SmartDetectTracker, SnapshotRingBuffer


def policy(start=1000, stop=3000, zone_ids=(7,)):
    return BasicMotionPolicy.from_settings(
        {"enable": True, "lingerEventStartMSec": start, "lingerEventStopMSec": stop}, zone_ids
    )


def interval(start, stop):
    tracker = SmartDetectTracker(device_id="00005E005301", snapshots=SnapshotRingBuffer())
    assert tracker.set_camera_motion(True, wall_ms=start, stream_ms=start - 1000) == []
    ((_, on), (_, off)) = tracker.set_camera_motion(False, wall_ms=stop, stream_ms=stop - 1000)
    return on, off


@pytest.mark.parametrize("minimum,quiet,duration", [(1000, 3000, 12_976), (1000, 3000, 10_414), (2500, 750, 5000), (0, 0, 57)])
def test_confirmation_clocks_and_recorder_padding(minimum, quiet, duration):
    delivery = BasicMotionDelivery()
    selected = policy(minimum, quiet)
    on, off = interval(10_000, 10_000 + duration)
    delivery.begin(selected)
    delivery.enqueue(on, off, selected)
    end = off["clockWall"] + quiet
    stream_end = off["clockStream"] + quiet
    assert not list(delivery.ready(end - 1, stream_end))
    assert not list(delivery.ready(end, stream_end - 1))
    ((wire_on, wire_off),) = delivery.ready(end, stream_end)
    for raw, wire, delay in ((on, wire_on, minimum), (off, wire_off, quiet)):
        for key in ("clockWall", "clockBestWall", "clockStream", "clockMonotonic", "clockBestMonotonic"):
            assert wire[key] == raw[key] + delay
        assert wire["clockStreamRate"] == raw["clockStreamRate"] == 1000
        assert wire["levels"] == {"7": 1} and "levels" not in raw
    # Model the recorder's confirmation adjustment and its own 2 s pre/post padding.
    assert wire_on["clockWall"] - minimum - 2000 == 8000
    assert wire_off["clockWall"] - quiet + 2000 == 12_000 + duration
    assert (on["clockWall"], off["clockWall"]) == (10_000, 10_000 + duration)
    assert not list(delivery.ready(end + 10_000, stream_end + 10_000))


def test_missing_fields_are_zero_and_invalid_fields_do_not_authorize_motion():
    assert BasicMotionPolicy.from_settings({"enable": True}, (8, 7)) == BasicMotionPolicy((7, 8), 0, 0)
    assert BasicMotionPolicy.from_settings({"enable": False}, (7,)) is None
    assert policy(zone_ids=()) is None
    for invalid in (-1, True, "1000", 2.5, None):
        assert policy(invalid, 0) is None
        assert policy(0, invalid) is None


def test_minimum_measures_observed_activity_and_includes_exact_threshold():
    selected = policy(1000, 0)
    delivery = BasicMotionDelivery()
    for span in (999, 1000):
        on, off = interval(10_000, 10_000 + span)
        delivery.begin(selected)
        delivery.enqueue(on, off, selected)
        ready = list(delivery.ready(12_000, 11_000))
        assert len(ready) == int(span >= 1000)
        if ready:
            start, stop = ready[0]
            assert start["clockWall"] == stop["clockWall"] == 11_000


def test_nearby_intervals_stay_separate_and_ordered_even_with_overlapping_wire_times():
    selected = policy()
    delivery = BasicMotionDelivery()
    for first, last in ((10_000, 12_000), (12_200, 14_000), (14_050, 14_300)):
        delivery.begin(selected)
        delivery.enqueue(*interval(first, last), selected)
    assert not list(delivery.ready(14_999, 13_999))
    first, = delivery.ready(15_000, 14_000)
    second, = delivery.ready(17_000, 16_000)
    assert [[edge["clockWall"] for edge in pair] for pair in (first, second)] == [
        [11_000, 15_000], [13_200, 17_000],
    ]
    assert not delivery.pending  # The third pulse did not reach its own start threshold.


def test_invalidated_policy_never_replays_queued_or_unfinished_pair():
    selected = policy()
    delivery = BasicMotionDelivery()
    on, off = interval(10_000, 15_000)
    delivery.begin(selected)
    delivery.enqueue(on, off, selected)
    delivery.begin(selected)
    delivery.clear()
    delivery.enqueue(on, off, selected)
    assert not list(delivery.ready(20_000, 19_000))
    delivery.begin(selected)
    delivery.enqueue(on, off, policy(500, 3000))
    assert not delivery.pending


def test_ordinary_interval_before_first_media_timestamp():
    tracker = SmartDetectTracker(device_id="00005E005301", snapshots=SnapshotRingBuffer())
    tracker.set_camera_motion(True, wall_ms=10000, stream_ms=0)
    ((_, start), (_, stop)) = tracker.set_camera_motion(False, wall_ms=15000, stream_ms=0)
    delivery = BasicMotionDelivery()
    selected = policy()
    delivery.begin(selected)
    delivery.enqueue(start, stop, selected)
    assert not list(delivery.ready(17999, 0))
    (pair,) = delivery.ready(18000, 0)
    assert [(p["clockWall"], p["clockStream"]) for p in pair] == [(11000, 0), (18000, 0)]
