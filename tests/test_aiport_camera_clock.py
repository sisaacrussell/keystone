import asyncio
import struct

from keystone.aiport_camera_clock import CameraClock


def _probe_packet(uptime_seconds: int, pts_seconds: int) -> bytes:
    return struct.pack(">IIQQ", 0x01000018, 1, (2_208_988_800 + uptime_seconds) << 32, pts_seconds * 90_000)


async def test_camera_clock_preserves_timing_when_inference_falls_behind():
    clock = CameraClock()
    for uptime, pts, arrival in [(100, 0, 1_005_400), (101, 1, 1_006_200), (102, 2, 1_007_250)]:
        clock.observe(_probe_packet(uptime, pts), arrival)

    stderr = asyncio.StreamReader()
    stderr.feed_data(b"some warning\nkeystone_frame 3 1/1\nkeystone_frame 4 1/1\n")
    stderr.feed_eof()
    assert await clock.read_stderr(stderr) == b"some warning\n"

    wall_ms, epoch = await clock.frame_timestamp(1_023_000, 1_022_950)
    assert wall_ms == 1_008_250
    assert epoch is not None
    assert await clock.frame_timestamp(1_041_000, 1_040_950) == (1_009_250, epoch)


async def test_camera_clock_recalibrates_after_reference_goes_backward():
    clock = CameraClock()
    for t in range(12):
        clock.observe(_probe_packet(100 + t, t), 1_005_000 + t * 1000)
    assert clock.samples == 12

    # A reordered packet with an older PTS does not trigger a reset.
    clock.observe(_probe_packet(110, 10), 1_016_500)
    assert clock.resets == 0

    clock.observe(_probe_packet(1, 12), 1_037_000)
    assert clock.resets == 1
    assert clock.samples == 1
    assert clock._calibration_for_pts(12_000) is None
    clock.observe(_probe_packet(2, 13), 1_037_800)
    clock.observe(_probe_packet(3, 14), 1_038_800)

    # A second reset can be observed before any queued JPEG has been analyzed.
    for pts in range(15, 18):
        clock.observe(_probe_packet(pts - 14, pts), 1_040_000 + (pts - 15) * 1000)
    assert clock.resets == 2
    for pts_ms in (11_000, 14_000, 15_000, 16_000):
        clock.frame_times.put_nowait(pts_ms)
    first = await clock.frame_timestamp(1_050_000, 1_050_000)
    second = await clock.frame_timestamp(1_051_000, 1_051_000)
    third = await clock.frame_timestamp(1_052_000, 1_052_000)
    assert [first[0], second[0], third[0]] == [1_016_000, 1_038_800, 1_040_000]
    assert None not in (first[1], second[1], third[1])
    assert len({first[1], second[1], third[1]}) == 3
    assert await clock.frame_timestamp(1_053_000, 1_053_000) == (1_041_000, third[1])


async def test_late_read_time_does_not_pin_calibrated_frames():
    clock = CameraClock()
    clock.frame_times.put_nowait(0)
    assert await clock.frame_timestamp(1_040_000, 1_040_000) == (1_040_000, None)

    for pts in range(3):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)
    clock.frame_times.put_nowait(3_000)
    wall_ms, epoch = await clock.frame_timestamp(1_041_000, 1_041_000)
    assert wall_ms == 1_008_000
    assert epoch is not None


async def test_camera_clock_falls_back_when_packet_pts_rewinds():
    clock = CameraClock()
    for pts in range(12):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)
    assert clock.calibrated

    clock.frame_times.put_nowait(11_000)
    for pts in range(3):
        clock.observe(_probe_packet(1 + pts, pts), 1_017_000 + pts * 1000)
    assert not clock.calibrated
    assert await clock.frame_timestamp(1_040_000, 1_040_000) == (1_040_000, None)
    assert await clock.frame_timestamp(1_041_000, 1_041_000) == (1_041_000, None)


def test_rolling_clock_origin_follows_drift_without_stepping():
    clock = CameraClock()
    for pts in range(4):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)
    assert clock.origin_mono_ms == 905_000

    for pts in range(4, 181):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_500 + pts * 1000)
    assert clock.origin_mono_ms == 905_000

    # Once the original minimum expires, a 500 ms change is slewed at 1 ms/s.
    clock.observe(_probe_packet(281, 181), 1_186_500)
    clock.observe(_probe_packet(282, 182), 1_187_500)
    clock.observe(_probe_packet(283, 183), 1_188_500)
    assert clock.origin_mono_ms == 905_001
    clock.observe(_probe_packet(284, 184), 1_188_980)
    assert clock.origin_mono_ms == 905_000


async def test_probe_drains_after_malformed_box():
    clock = CameraClock()
    stream = asyncio.StreamReader()
    stream.feed_data(struct.pack(">I4s", 4, b"mdat"))
    stream.feed_data(b"bytes following invalid box")
    stream.feed_eof()
    await clock.read_probe(stream, "GATE")
    assert clock.failed
    assert stream.at_eof()


async def test_camera_clock_propagates_material_wall_clock_correction():
    clock = CameraClock()
    for pts in range(3):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)
    for pts_ms in (3_000, 4_000, 5_000, 6_000):
        clock.frame_times.put_nowait(pts_ms)

    wall_ms, epoch = await clock.frame_timestamp(1_050_000, 1_020_000)
    assert wall_ms == 1_038_000
    assert await clock.frame_timestamp(1_050_000, 1_020_005) == (1_038_995, epoch)

    corrected_ms, corrected_epoch = await clock.frame_timestamp(1_020_000, 1_020_000)
    assert corrected_ms == 1_010_000
    assert corrected_epoch is not epoch
    assert await clock.frame_timestamp(1_021_000, 1_021_000) == (1_011_000, corrected_epoch)

    clock.frame_times.put_nowait(7_000)
    wall_ms, forward_epoch = await clock.frame_timestamp(1_052_000, 1_022_000)
    assert wall_ms == 1_042_000
    assert forward_epoch is not corrected_epoch


async def test_camera_clock_discards_large_dropped_burst_without_overflow():
    clock = CameraClock()
    for pts in range(3):
        clock.observe(_probe_packet(100 + pts, pts), 1_005_000 + pts * 1000)

    stderr = asyncio.StreamReader()
    reader = asyncio.create_task(clock.read_stderr(stderr))
    try:
        # Frame 1 analyzed normally.
        stderr.feed_data(b"keystone_frame 10 1/1\n")
        clock.retain_frame(1)
        wall_ms, epoch = await clock.frame_timestamp(1_020_000, 1_020_000)
        assert wall_ms == 1_015_000 and epoch is not None

        # Simulate 80 (> MAX_PENDING_FRAMES = 64) frames dropped while inference is busy.
        for frame_index in range(2, 83):
            if frame_index > 2:
                clock.discard_before(frame_index)
            stderr.feed_data(f"keystone_frame {9 + frame_index} 1/1\n".encode())
            await asyncio.sleep(0)

        assert not clock.failed
        assert clock.frame_times.qsize() <= 2
        clock.retain_frame(82)
        wall_ms, next_epoch = await clock.frame_timestamp(1_110_000, 1_110_000)
        assert wall_ms == 1_096_000 and next_epoch is epoch
        assert clock.frame_times.empty() and not clock.failed

        # Also cover stdout running ahead of stderr for >64 dropped frames.
        clock.discard_before(160)
        stderr.feed_data(b"".join(f"keystone_frame {9 + idx} 1/1\n".encode() for idx in range(83, 161)))
        stderr.feed_eof()
        await reader
        assert not clock.failed
        clock.retain_frame(160)
        wall_ms, final_epoch = await clock.frame_timestamp(1_190_000, 1_190_000)
        assert wall_ms == 1_174_000 and final_epoch is epoch
        assert clock.frame_times.empty() and not clock.failed
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
