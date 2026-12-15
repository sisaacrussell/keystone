"""Opt-in experiment for timing native Protect camera detections."""

from __future__ import annotations

import asyncio
import logging
import struct
import time
from collections import deque
from fractions import Fraction

LOG = logging.getLogger(__name__)
NTP_UNIX_SECONDS = 2_208_988_800
INITIAL_CALIBRATION_MS = 6000
CALIBRATION_WINDOW_MS = 180_000
ORIGIN_SLEW_PER_MS = 0.001
MIN_CALIBRATION_SAMPLES = 3
VIDEO_TIMESCALE = 90_000
MAX_PENDING_FRAMES = 64
CLOCK_STEP_TOLERANCE_MS = 1000


def frame_clock_changed(
    previous: tuple[int, int, object | None] | None, wall_ms: int, stream_ms: int, epoch: object | None,
) -> bool:
    """Whether a frame can no longer be compared with the preceding frame's timestamps."""
    return previous is not None and (
        epoch is not previous[2]
        or previous[0] - wall_ms > CLOCK_STEP_TOLERANCE_MS
        or previous[1] - stream_ms > CLOCK_STEP_TOLERANCE_MS
    )


class CameraClock:
    """Estimate a monotonic-clock origin from a stream-copy output."""

    def __init__(self) -> None:
        self.frame_times: asyncio.Queue[int] = asyncio.Queue(maxsize=MAX_PENDING_FRAMES)
        self._next_frame_index = 1
        self._discard_before = 1
        self._retained_index: int | None = None
        self.origin_mono_ms: float | None = None
        self._offset_minima: deque[tuple[int, int]] = deque()
        self.reference_at_zero_ms: int | None = None
        self.epoch = object()
        self.calibration_history: deque[tuple[int, int, int, object]] = deque(maxlen=MAX_PENDING_FRAMES)
        self._output_calibration_epoch: object | None = None
        self._output_epoch = object()
        self._output_wall_offset_ms = 0
        self._output_wall_ms = 0
        self.failed = False
        self.samples = 0
        self.last_reference_ms: int | None = None
        self.last_pts_ms: int | None = None
        self.calibration_pts_ms = 0
        self.resets = 0

    @property
    def calibrated(self) -> bool:
        return not self.failed and self.samples >= MIN_CALIBRATION_SAMPLES

    @staticmethod
    def ffmpeg_args(args: list[str], probe_fd: int) -> list[str]:
        """Use the same input timeline for the packet probe and JPEG sampler."""
        args = args.copy()
        args.insert(1, "-copyts")
        output = args.index("-an")
        args[output:output] = CameraClock.probe_output_args(probe_fd)
        return CameraClock.frame_stats_args(args)

    @staticmethod
    def probe_output_args(probe_fd: int) -> list[str]:
        return [
            "-map", "0:v:0", "-c:v", "copy",
            "-avoid_negative_ts", "make_non_negative",
            "-movflags", "+empty_moov+frag_every_frame",
            "-video_track_timescale", str(VIDEO_TIMESCALE), "-write_prft", "wallclock",
            "-flush_packets", "1", "-f", "mp4", f"pipe:{probe_fd}",
        ]

    @staticmethod
    def frame_stats_args(args: list[str]) -> list[str]:
        args = args.copy()
        args[-1:-1] = ["-stats_mux_pre", "pipe:2", "-stats_mux_pre_fmt", "keystone_frame {pts} {tb}"]
        return args

    def observe(self, payload: bytes, arrival_mono_ms: int) -> None:
        if self.failed:
            return
        version_flags, _track, ntp, pts = struct.unpack(">IIQQ", payload)
        if version_flags >> 24 != 1:
            return
        reference_ms = (ntp * 1000 >> 32) - NTP_UNIX_SECONDS * 1000
        # This experiment targets relative clocks. The muxer can synthesize
        # an absolute reference from its local clock when RTCP is missing.
        if not 0 < reference_ms < 10 * 365 * 86_400_000:
            return
        pts_ms = pts * 1000 // VIDEO_TIMESCALE
        at_zero = reference_ms - pts_ms

        reference_shift = (
            self.reference_at_zero_ms is not None
            and abs(at_zero - self.reference_at_zero_ms) > 250
        )
        if self.last_pts_ms is not None and pts_ms <= self.last_pts_ms:
            # B-frames can arrive out of order while staying on the same clock.
            if not reference_shift and self.last_pts_ms - pts_ms <= 2000:
                return
            # An overlapping PTS range cannot identify the epoch of queued JPEGs.
            # Keep analyzing them with read timestamps until FFmpeg reconnects.
            self.failed = True
            LOG.warning("AI Port camera clock media PTS rewound; using read timestamps until reconnect")
            return
        if reference_shift or (
            self.last_reference_ms is not None and reference_ms < self.last_reference_ms
        ):
            if self.calibrated:
                assert self.origin_mono_ms is not None and self.reference_at_zero_ms is not None
                self.calibration_history.append((
                    self.calibration_pts_ms, pts_ms, round(self.origin_mono_ms) + self.reference_at_zero_ms, self.epoch,
                ))
            self.epoch = object()
            self.reference_at_zero_ms = None
            self.origin_mono_ms = None
            self._offset_minima.clear()
            self.samples = 0
            self.resets += 1
        elapsed_pts_ms = 0 if self.last_pts_ms is None else pts_ms - self.last_pts_ms
        self.last_pts_ms = pts_ms
        self.last_reference_ms = reference_ms

        if self.reference_at_zero_ms is None:
            self.reference_at_zero_ms = at_zero
            self.calibration_pts_ms = pts_ms
        self._update_origin(pts_ms, arrival_mono_ms - reference_ms, elapsed_pts_ms)
        self.samples += 1

    def _update_origin(self, pts_ms: int, offset_ms: int, elapsed_pts_ms: int) -> None:
        # Keep only candidates that can still become the minimum as older samples expire.
        while self._offset_minima and self._offset_minima[0][0] <= pts_ms - CALIBRATION_WINDOW_MS:
            self._offset_minima.popleft()
        while self._offset_minima and self._offset_minima[-1][1] >= offset_ms:
            self._offset_minima.pop()
        self._offset_minima.append((pts_ms, offset_ms))
        target_ms = self._offset_minima[0][1]
        if self.origin_mono_ms is None or pts_ms - self.calibration_pts_ms < INITIAL_CALIBRATION_MS:
            self.origin_mono_ms = target_ms
        else:
            # Let the origin follow oscillator drift without stepping when a low-delay
            # sample expires or a stalled RTSP pipeline catches up.
            limit_ms = elapsed_pts_ms * ORIGIN_SLEW_PER_MS
            delta_ms = target_ms - self.origin_mono_ms
            self.origin_mono_ms += max(-limit_ms, min(delta_ms, limit_ms))

    async def read_probe(self, stream: asyncio.StreamReader, device_id: str) -> None:
        try:
            while True:
                size, kind = struct.unpack(">I4s", await stream.readexactly(8))
                header_size = 8
                if size == 1:
                    size, = struct.unpack(">Q", await stream.readexactly(8))
                    header_size = 16
                remaining = size - header_size
                if remaining < 0:
                    self.failed = True
                    # The box boundary is lost. Drain the pipe so the JPEG output can continue.
                    while await stream.read(65536):
                        pass
                    return
                if kind == b"prft" and remaining == 24:
                    resets = self.resets
                    samples = self.samples
                    self.observe(await stream.readexactly(24), time.monotonic_ns() // 1_000_000)
                    if self.resets != resets:
                        LOG.info("AI Port camera clock reset cam=%s; recalibrating", device_id)
                    if self.samples == MIN_CALIBRATION_SAMPLES and samples != self.samples:
                        LOG.info("AI Port camera clock calibrated cam=%s originMonoMs=%d", device_id, self.origin_mono_ms)
                    continue
                while remaining:
                    chunk = await stream.readexactly(min(remaining, 65536))
                    remaining -= len(chunk)
        except asyncio.IncompleteReadError:
            pass
        finally:
            LOG.info(
                "AI Port camera clock probe cam=%s samples=%d originMonoMs=%s valid=%s",
                device_id, self.samples, self.origin_mono_ms, not self.failed and self.samples > 0,
            )

    def _prune_discarded(self) -> None:
        if self._retained_index is not None:
            return
        while not self.frame_times.empty() and self._next_frame_index < self._discard_before:
            self.frame_times.get_nowait()
            self._next_frame_index += 1

    def discard_before(self, frame_index: int) -> None:
        """Drop queued PTS entries superseded by a newer live JPEG."""
        if frame_index > self._discard_before:
            self._discard_before = frame_index
        self._prune_discarded()

    def retain_frame(self, frame_index: int) -> None:
        """Hold PTS pruning while fetching the timestamp for ``frame_index``."""
        self._retained_index = frame_index

    async def read_stderr(self, stream: asyncio.StreamReader) -> bytes:
        tail = bytearray()
        while line := await stream.readline():
            if line.startswith(b"keystone_frame "):
                if not self.failed:
                    try:
                        _, ticks, time_base = line.split()
                        pts_ms = round(int(ticks) * Fraction(time_base.decode()) * 1000)
                        self._prune_discarded()
                        self.frame_times.put_nowait(pts_ms)
                        self._prune_discarded()
                    except (ValueError, ZeroDivisionError, asyncio.QueueFull):
                        self.failed = True
            else:
                tail.extend(line)
                del tail[:-4096]
        return bytes(tail)

    async def frame_timestamp(
        self, read_wall_ms: int, read_mono_ms: int, *, pts_source: CameraClock | None = None,
    ) -> tuple[int, object | None]:
        """Return the timestamp and its calibration identity, or None for read time."""
        source = self if pts_source is None else pts_source
        target = source._retained_index
        try:
            if not source.failed:
                if target is not None and source._next_frame_index > target:
                    source.failed = True
                else:
                    try:
                        async with asyncio.timeout(0.5):
                            if target is not None:
                                while source._next_frame_index < target:
                                    await source.frame_times.get()
                                    source._next_frame_index += 1
                            pts_ms = await source.frame_times.get()
                            source._next_frame_index += 1
                    except TimeoutError:
                        # Losing one PTS makes the remaining FIFO association unsafe.
                        source.failed = True
                    else:
                        calibration = None if self.failed else self._calibration_for_pts(pts_ms)
                        if calibration is not None:
                            pts_origin_ms, epoch = calibration
                            # Arrival calibration stays on the monotonic clock. Apply host
                            # and Protect wall-clock corrections only when stamping the frame.
                            wall_offset_ms = read_wall_ms - read_mono_ms
                            wall_ms = min(pts_origin_ms + pts_ms + wall_offset_ms, read_wall_ms)
                            return self._timestamp_in_protect_clock(wall_ms, epoch, wall_offset_ms)
            # Read timestamps can be far ahead of the camera timeline during a backlog.
            return read_wall_ms, None
        finally:
            if target is not None:
                source._retained_index = None
                source._prune_discarded()

    def _timestamp_in_protect_clock(
        self, wall_ms: int, calibration_epoch: object, wall_offset_ms: int,
    ) -> tuple[int, object]:
        if (
            calibration_epoch is not self._output_calibration_epoch
            or abs(wall_offset_ms - self._output_wall_offset_ms) > CLOCK_STEP_TOLERANCE_MS
        ):
            self._output_calibration_epoch = calibration_epoch
            self._output_epoch = object()
            self._output_wall_offset_ms = wall_offset_ms
        else:
            wall_ms = max(self._output_wall_ms, wall_ms)
        self._output_wall_ms = wall_ms
        return wall_ms, self._output_epoch

    def _calibration_for_pts(self, pts_ms: int) -> tuple[int, object] | None:
        if pts_ms >= self.calibration_pts_ms:
            if self.calibrated:
                assert self.origin_mono_ms is not None and self.reference_at_zero_ms is not None
                return round(self.origin_mono_ms) + self.reference_at_zero_ms, self.epoch
            return None
        for start_ms, end_ms, origin_ms, epoch in reversed(self.calibration_history):
            if start_ms <= pts_ms < end_ms:
                return origin_ms, epoch
        return None
