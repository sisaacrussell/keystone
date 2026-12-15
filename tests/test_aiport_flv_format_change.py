"""In-band SPS size changes make the FLV relay reconnect so Protect re-initializes live view."""

from __future__ import annotations

import asyncio
import struct
from types import SimpleNamespace

import pytest

from keystone import aiport_flv

# SPS NAL units produced by libx264 (yuv420p) at the given sizes; they include emulation-prevention bytes.
SPS_640x360_BASELINE = bytes.fromhex("6742c016d900a02ff970110000030001000003001e0f162e48")
SPS_1920x1080_HIGH = bytes.fromhex("67640028acd940780227e5c044000003000400000300783c60c658")
SPS_1152x864_MAIN = bytes.fromhex("674d4020eca024036d8088000003000800000300f078c18cb0")
PPS = b"\x68\xce\x3c\x80"


def _sequence_header(sps: bytes) -> bytes:
    return (
        b"\x17\x00\x00\x00\x00\x01" + sps[1:4] + b"\xff"
        + b"\xe1" + struct.pack(">H", len(sps)) + sps
        + b"\x01" + struct.pack(">H", len(PPS)) + PPS
    )


def _keyframe(*nals: bytes) -> bytes:
    return b"\x17\x01\x00\x00\x00" + b"".join(struct.pack(">I", len(nal)) + nal for nal in nals)


IDR = b"\x65\x88\x84"


@pytest.mark.parametrize(
    ("sps", "expected"),
    [
        (SPS_640x360_BASELINE, (640, 360)),
        (SPS_1920x1080_HIGH, (1920, 1080)),
        (SPS_1152x864_MAIN, (1152, 864)),
    ],
)
def test_h264_sps_dimensions(sps, expected):
    assert aiport_flv.h264_sps_dimensions(sps) == expected


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\x67",
        b"\x68\x00\x00\x00",
        b"\x67\x64\x00\x28",
        # High profile with chroma_format_idc=4 (> 3) followed by a valid 16x16 body.
        bytes.fromhex("67640028973a7a"),
        # Baseline profile with poc_type=3 (> 2) followed by a valid 16x16 body.
        bytes.fromhex("6742001ec89e80"),
        # Baseline profile with poc_type=1 and num_ref_frames_in_pic_order_cnt_cycle=256 (> 255).
        bytes.fromhex("6742001ed30080" + "ff" * 32 + "a7a0"),
    ],
)
def test_h264_sps_dimensions_rejects_non_sps_or_truncated(data):
    assert aiport_flv.h264_sps_dimensions(data) is None


def test_sequence_and_inband_dimensions():
    assert aiport_flv.avc_sequence_dimensions(_sequence_header(SPS_640x360_BASELINE)) == (640, 360)
    assert aiport_flv.inband_sps_dimensions(_keyframe(SPS_1920x1080_HIGH, PPS, IDR)) == (1920, 1080)
    # Keyframes without an in-band SPS, inter frames and malformed payloads report nothing.
    assert aiport_flv.inband_sps_dimensions(_keyframe(IDR)) is None
    assert aiport_flv.inband_sps_dimensions(b"\x27\x01\x00\x00\x00\x00\x00\x00\x02\x41\x9a") is None
    assert aiport_flv.inband_sps_dimensions(b"\x17\x01\x00\x00\x00\x00\x00\x00\xff\x65") is None


async def _ingest_server():
    """A stand-in for Protect's FLV ingest that accepts and discards data."""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while await reader.read(65536):
                pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


def _flv(*tags: tuple[bytes, int]) -> bytes:
    head = b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00"
    return head + b"".join(aiport_flv.build_flv_tag(9, body, ts, extended=False) for body, ts in tags)


async def _run_relay(monkeypatch, sessions: list[bytes], *, settle: float = 0.2):
    """Run a relay against live fake FFmpeg sessions; return the relay and session count."""
    started: list[int] = []

    async def fake_exec(*_args, **_kwargs):
        index = len(started)
        started.append(index)
        stdout = asyncio.StreamReader()
        stdout.feed_data(sessions[min(index, len(sessions) - 1)])
        # Leave stdout open on every session so reconnects happen only from _VideoFormatChange.
        stderr = asyncio.StreamReader()
        stderr.feed_eof()
        return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    server, port = await _ingest_server()
    relay = aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_SIZE", rtsp_url="rtsp://192.0.2.10/stream",
        destination=f"tcp://127.0.0.1:{port}", stream_name="CAM_SIZE_0", include_audio=False,
    )
    relay.start()
    try:
        async with asyncio.timeout(3):
            while len(started) < len(sessions):
                await asyncio.sleep(0.01)
        await asyncio.sleep(settle)
        return relay, len(started)
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


async def test_relay_reconnects_once_when_inband_sps_changes_size(monkeypatch):
    ramped = _flv(
        (_sequence_header(SPS_640x360_BASELINE), 0),
        (_keyframe(SPS_640x360_BASELINE, PPS, IDR), 33),
        (_keyframe(SPS_1920x1080_HIGH, PPS, IDR), 66),
    )
    fresh = _flv((_sequence_header(SPS_1920x1080_HIGH), 0), (_keyframe(SPS_1920x1080_HIGH, PPS, IDR), 66))
    relay, sessions = await _run_relay(monkeypatch, [ramped, fresh])
    assert sessions == 2
    assert relay._last_format_restart_mono is not None
    assert relay._consecutive_failures == 0


async def test_relay_does_not_loop_when_new_connection_is_still_stale(monkeypatch):
    stale = _flv((_sequence_header(SPS_640x360_BASELINE), 0), (_keyframe(SPS_1920x1080_HIGH, PPS, IDR), 66))
    # The second connection still carries the stale header; the cooldown keeps it streaming.
    relay, sessions = await _run_relay(monkeypatch, [stale, stale], settle=0.5)
    assert sessions == 2
    assert relay._last_format_restart_mono is not None
    assert relay._consecutive_failures == 0
