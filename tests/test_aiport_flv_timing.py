import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from keystone import aiport_flv

_VIDEO = 9
_AUDIO = 8
_FLV_HEADER = b"FLV\x01\x05\x00\x00\x00\x09\x00\x00\x00\x00"
_AVC_SEQUENCE = b"\x17\x00\x00\x00\x00\x01\x42\x00\x1e\xff\xe1\x00\x02\x67\x42\x01\x00\x01\x68"
_KEYFRAME = b"\x17\x01\x00\x00\x00\x00\x00\x00\x01\x65"
_INTERFRAME = b"\x27\x01\x00\x00\x00\x00\x00\x00\x01\x41"


class FakeFfmpeg:
    def __init__(self, args: tuple[str, ...]) -> None:
        self.args = args
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self.returncode: int | None = None
        self.terminate = Mock(side_effect=self.exit)

    def tag(self, tag_type: int, payload: bytes, ts_ms: int) -> None:
        self.stdout.feed_data(aiport_flv.build_flv_tag(tag_type, payload, ts_ms, extended=False))

    def exit(self, returncode: int = 0) -> None:
        self.returncode = returncode
        self.stdout.feed_eof()
        self.stderr.feed_eof()

    async def wait(self) -> int | None:
        return self.returncode


@pytest.fixture
def ffmpeg_launches(monkeypatch):
    launches: asyncio.Queue[FakeFfmpeg] = asyncio.Queue()

    async def launch(*args, **kwargs):
        proc = FakeFfmpeg(args)
        launches.put_nowait(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    return launches


def make_relay(**kwargs) -> aiport_flv.FlvStreamRelay:
    return aiport_flv.FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id="CAM_TIMING", rtsp_url="rtsp://192.0.2.10/stream", **kwargs,
    )


async def test_video_clocks_fall_back_to_legacy_clock(monkeypatch):
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(time=lambda: 100.0))
    relay = make_relay(clock_offset_ms=lambda: 125)
    relay.last_stream_clock_ms = 3_000
    assert relay.current_video_clocks() == relay.current_clocks() == (100_125, 3_000)

    relay.last_wall_clock_ms = 99_125
    assert relay.current_video_clocks() == relay.current_clocks() == (100_125, 4_000)


async def test_video_clocks_and_frame_anchors_survive_audio_skew_and_camera_pause(
    monkeypatch, ffmpeg_launches,
):
    now_ms = 110_000
    monkeypatch.setattr(
        aiport_flv, "time", SimpleNamespace(time=lambda: now_ms / 1000, monotonic=lambda: now_ms / 1000),
    )
    relay = make_relay()
    video = relay.subscribe_local()
    audio = relay.subscribe_local(video=False, audio=True)
    try:
        async with asyncio.timeout(2):
            proc = await ffmpeg_launches.get()
            assert proc.args[proc.args.index("-c:a") + 1] == "aac"  # Legacy default.
            proc.stdout.feed_data(_FLV_HEADER)
            proc.tag(_VIDEO, _AVC_SEQUENCE, 1_000)
            proc.tag(_AUDIO, b"\xaf\x00\x11\x88", 0)
            assert await audio.read() is not None
            assert relay.last_video_wall_clock_ms == 0
            assert video.frame_wall_ms(10_000) is None

            proc.tag(_VIDEO, _KEYFRAME, 10_000)
            assert await video.read() is not None
            now_ms = 110_500
            proc.tag(_VIDEO, _INTERFRAME, 10_500)
            assert await video.read() is not None

            now_ms = 110_750
            proc.tag(_AUDIO, b"\xaf\x01\x01", 8_000)
            assert await audio.read() is not None
            assert relay.current_clocks() == (110_750, 8_000)
            assert relay.current_video_clocks() == (110_750, 10_750)
            assert video.frame_wall_ms(10_500) == 110_500
            assert relay.last_video_wall_clock_ms == 110_500

            now_ms = 110_250  # A wall clock correction cannot move the video clock backward.
            assert relay.current_video_clocks() == (110_250, 10_500)

            now_ms = 116_000
            proc.tag(_VIDEO, _INTERFRAME, 11_000)
            assert await video.read() is not None
            cached = relay.subscribe_local()
            assert await cached.read() is not None
            for subscription in (video, cached):
                assert subscription.frame_wall_ms(10_000) == 110_000
                assert subscription.frame_wall_ms(10_500) == 110_500
                assert subscription.frame_wall_ms(10_750) == 110_750
                assert subscription.frame_wall_ms(11_000) == 116_000
                assert subscription.frame_wall_ms(11_250) == 116_250
            assert audio.frame_wall_ms(8_000) is None

            now_ms = 116_500
            proc.tag(_VIDEO, _KEYFRAME, 11_500)
            assert await video.read() is not None
            assert relay._gop_anchors == [(11_500, 116_500)]
            now_ms = 116_750
            proc.tag(_VIDEO, _AVC_SEQUENCE + b"\x00", 0)
            assert await video.read() is not None
            assert not relay._gop_anchors
            # The new sequence header did not replace the most recent video media clock.
            assert relay.current_video_clocks() == (116_750, 11_750)
            proc.tag(_VIDEO, _KEYFRAME, 11_750)
            assert await video.read() is not None
            assert relay._gop_anchors == [(11_750, 116_750)]
    finally:
        await relay.stop()
    assert not relay._gop_anchors


async def test_frame_wall_uses_anchor_cadence_and_clamps_at_next_anchor():
    subscription = aiport_flv.LocalFlvSubscription(make_relay(), _VIDEO)
    assert subscription.frame_wall_ms(500) is None
    subscription.record_wall_anchor(500, 100)
    assert subscription.frame_wall_ms(300) == 0
    assert subscription.frame_wall_ms(450) == 50
    subscription.record_wall_anchor(999, 550)  # Offset shift is below 50 ms.
    assert subscription.frame_wall_ms(999) == 599
    subscription.record_wall_anchor(1_000, 551)  # 500 ms since the first anchor.
    assert subscription.frame_wall_ms(999) == 551
    subscription.record_wall_anchor(1_100, 701)  # 50 ms offset shift before the cadence.
    assert subscription.frame_wall_ms(1_050) == 601
    assert subscription.frame_wall_ms(1_100) == 701


async def test_frame_wall_restarts_anchors_on_timestamp_rewind():
    subscription = aiport_flv.LocalFlvSubscription(make_relay(), _VIDEO)
    subscription.mark_live(10_000, wall_ms=110_000)
    subscription.mark_live(11_000, wall_ms=116_000)
    subscription.mark_live(100, wall_ms=200_000)
    assert subscription.frame_wall_ms(50) == 199_950
    assert subscription.frame_wall_ms(150) == 200_050
    assert subscription.frame_wall_ms(10_000) == 209_900


async def test_bootstrap_ignores_anchors_for_a_different_gop(monkeypatch):
    relay = make_relay()
    monkeypatch.setattr(relay, "start", lambda: None)
    relay._avc_sequence = _AVC_SEQUENCE
    relay._gop = [(42, aiport_flv.build_flv_tag(_VIDEO, _KEYFRAME, 42))]
    relay._gop_anchors = [(10, 110_000)]
    video = relay.subscribe_local()
    assert video.initialized
    assert video.frame_wall_ms(42) is None


@pytest.mark.parametrize("init_error", [False, True], ids=["header-timeout", "early-eof"])
async def test_audio_not_wanted_does_not_trigger_audio_fallback(ffmpeg_launches, init_error):
    unavailable = asyncio.Event()
    relay = make_relay(
        audio_wanted=lambda: False, video_header_timeout=0.05, audio_header_timeout=30,
        max_consecutive_failures=1, on_unavailable=unavailable.set,
    )
    relay.subscribe_local()
    try:
        async with asyncio.timeout(2):
            proc = await ffmpeg_launches.get()
            assert "-an" in proc.args and "-c:a" not in proc.args
            assert not relay._stream_has_audio
            if init_error:
                proc.stderr.feed_data(b"Error initializing output stream 0:1\n")
                proc.exit(1)
            await unavailable.wait()
        assert relay._use_audio
        assert relay._audio_header_failures == 0
        assert relay._next_audio_retry_mono == 0
    finally:
        await relay.stop()


@pytest.mark.parametrize("trigger", ["refresh", "sink", "launch-race"])
async def test_video_only_relay_reconnects_immediately_with_audio(monkeypatch, ffmpeg_launches, trigger):
    wanted = False
    sleep = AsyncMock(wraps=asyncio.sleep)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    relay = make_relay(
        audio_wanted=lambda: wanted, local_consumers_wanted=lambda: True, max_consecutive_failures=1,
    )
    monkeypatch.setattr(relay, "_maybe_start_sink_connect", Mock())
    if trigger == "launch-race":
        launch = asyncio.create_subprocess_exec

        async def launch_while_demand_changes(*args, **kwargs):
            nonlocal wanted
            proc = await launch(*args, **kwargs)
            wanted = True
            relay.refresh_audio()
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", launch_while_demand_changes)

    video = relay.subscribe_local()
    try:
        async with asyncio.timeout(2):
            video_only = await ffmpeg_launches.get()
            assert "-an" in video_only.args and "-c:a" not in video_only.args
            if trigger == "sink":
                # Upgrade an established stream as well as one still waiting for the header.
                video_only.stdout.feed_data(_FLV_HEADER)
                video_only.tag(_VIDEO, _AVC_SEQUENCE, 0)
                video_only.tag(_VIDEO, _KEYFRAME, 0)
                assert await video.read() is not None
                assert relay.set_channel("video1", "tcp://192.0.2.20:7550", "CAM_TIMING_0")
            elif trigger == "refresh":
                wanted = True
                relay.refresh_audio()
                relay.refresh_audio()  # Repeated notifications coalesce into one upgrade.

            with_audio = await ffmpeg_launches.get()
            assert with_audio.args[with_audio.args.index("-c:a") + 1] == "aac"
            assert "-an" not in with_audio.args
            assert relay._stream_has_audio
            wanted = False
            relay.refresh_audio()
            with_audio.terminate.assert_not_called()
        video_only.terminate.assert_called_once()
        sleep.assert_awaited_once_with(0.0)
        assert relay._consecutive_failures == 0
        assert relay._audio_header_failures == 0
        assert relay.last_error is None
        assert not relay.unavailable
    finally:
        await relay.stop()


async def test_audio_refresh_preserves_header_failure_cooldown(monkeypatch, ffmpeg_launches):
    wanted = True
    relay = make_relay(
        audio_wanted=lambda: wanted, local_consumers_wanted=lambda: True, audio_retry_cooldown=60,
    )
    monkeypatch.setattr(relay, "_maybe_start_sink_connect", Mock())
    relay.subscribe_local()
    try:
        async with asyncio.timeout(2):
            with_audio = await ffmpeg_launches.get()
            assert "-c:a" in with_audio.args
            wanted = False  # Startup failure classification follows the command that was launched.
            with_audio.stderr.feed_data(b"Error initializing output stream 0:1\n")
            with_audio.exit(1)
            video_only = await ffmpeg_launches.get()
            assert "-an" in video_only.args
            assert relay._audio_header_failures == 1
            retry_at = relay._next_audio_retry_mono
            assert retry_at > aiport_flv.time.monotonic()

            wanted = True
            relay.refresh_audio()
            assert relay.set_channel("video1", "tcp://192.0.2.20:7550", "CAM_TIMING_0")
            video_only.terminate.assert_not_called()
            assert relay._next_audio_retry_mono == retry_at
    finally:
        await relay.stop()


async def test_video_only_fallback_retries_audio_while_healthy(monkeypatch, ffmpeg_launches):
    real_sleep = asyncio.sleep

    async def no_wait(_delay: float) -> None:
        await real_sleep(0)

    sleep = AsyncMock(side_effect=no_wait)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    relay = make_relay(audio_header_timeout=0.05, audio_retry_cooldown=0, local_consumers_wanted=lambda: True)
    relay.subscribe_local()
    try:
        async with asyncio.timeout(5):
            for failures in range(1, aiport_flv._LIVE_AUDIO_RETRY_LIMIT + 2):
                with_audio = await ffmpeg_launches.get()
                assert "-c:a" in with_audio.args  # No audio header ever arrives, so the relay falls back.
                video_only = await ffmpeg_launches.get()
                assert "-an" in video_only.args
                assert relay._audio_header_failures == failures
                # Healthy video: without a live retry this stream would never come back with audio.
                video_only.stdout.feed_data(_FLV_HEADER)
                video_only.tag(_VIDEO, _AVC_SEQUENCE, 0)
                video_only.tag(_VIDEO, _KEYFRAME, 0)
                video_only.tag(_VIDEO, _INTERFRAME, 50)
                video_only.tag(_VIDEO, _KEYFRAME, 100)  # The retry waits for the next GOP.
            # Past the limit a camera with no usable audio keeps its stream; reconnects still retry.
            video_only.tag(_VIDEO, _INTERFRAME, 150)
            await real_sleep(0.1)
        assert ffmpeg_launches.empty()
        video_only.terminate.assert_not_called()
        assert sleep.await_args_list.count(((0.0,),)) == aiport_flv._LIVE_AUDIO_RETRY_LIMIT
    finally:
        await relay.stop()


async def test_relay_reconnects_when_video_stops_but_audio_continues(monkeypatch, ffmpeg_launches):
    now = 100.0
    monkeypatch.setattr(aiport_flv, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    relay = make_relay()
    audio = relay.subscribe_local(video=False, audio=True)

    async def feed(at: float, *tags: tuple[int, bytes]) -> None:
        nonlocal now
        now = at
        for tag_type, payload in tags:
            proc.tag(tag_type, payload, int((at - 100) * 1000))
        assert await audio.read() is not None

    try:
        async with asyncio.timeout(2):
            proc = await ffmpeg_launches.get()
            proc.stdout.feed_data(_FLV_HEADER)
            await feed(100, (_VIDEO, _AVC_SEQUENCE), (_AUDIO, b"\xaf\x00\x11\x88"))
            await feed(125, (_AUDIO, b"\xaf\x01\x01"))  # A long wait for the first keyframe is not a stall.
            await feed(125, (_VIDEO, _KEYFRAME), (_AUDIO, b"\xaf\x01\x01"))
            await feed(140, (_VIDEO, _INTERFRAME), (_AUDIO, b"\xaf\x01\x01"))
            await feed(159, (_AUDIO, b"\xaf\x01\x01"))
            assert not relay.restarts

            now = 161.0
            proc.tag(_AUDIO, b"\xaf\x01\x01", 61_000)
            while not relay.restarts:
                await asyncio.sleep(0.01)
        assert relay.last_error == "TimeoutError: no video for 20s while audio continues"
        proc.terminate.assert_called_once()
    finally:
        await relay.stop()
