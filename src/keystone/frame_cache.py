"""Bounded, process-local storage for recent Protect event keyframes."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from threading import Lock

from PIL import Image

_MAX_FRAME_BYTES = 250 * 1024


def _jpeg(data: bytes) -> bytes:
    with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
        if image.format == "JPEG" and len(data) <= _MAX_FRAME_BYTES:
            return data
        image.draft("RGB", (768, 768))
        image.thumbnail((768, 768))
        rgb = image.convert("RGB")
        while True:
            output = BytesIO()
            rgb.save(output, "JPEG", quality=75)
            if output.tell() <= _MAX_FRAME_BYTES:
                return output.getvalue()
            rgb.thumbnail((max(1, rgb.width // 2), max(1, rgb.height // 2)))


@dataclass(frozen=True, slots=True)
class _Entry:
    expires: float
    frames: tuple[tuple[int, bytes], ...]
    size: int


class EventFrameCache:
    """Store timestamped JPEGs. Reads update LRU order without extending expiry."""

    def __init__(
        self,
        *,
        max_events: int = 120,
        max_frames_per_event: int = 8,
        max_total_bytes: int = 24 * 1024 * 1024,
        ttl_seconds: float = 86400,
    ) -> None:
        if min(max_events, max_frames_per_event, max_total_bytes, ttl_seconds) <= 0:
            raise ValueError("Frame cache limits must be positive")
        self._max_events = max_events
        self._frame_limit = max_frames_per_event
        self._byte_limit = max_total_bytes
        self._ttl = ttl_seconds
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    def _expire(self, now: float) -> None:
        for key in [key for key, entry in self._entries.items() if entry.expires <= now]:
            self._bytes -= self._entries.pop(key).size

    def _sample(self, frames: Mapping[int, bytes]) -> list[int]:
        times = sorted(frames)
        if len(times) <= self._frame_limit:
            return times
        if self._frame_limit == 1:
            return [times[len(times) // 2]]
        return [
            times[round(i * (len(times) - 1) / (self._frame_limit - 1))]
            for i in range(self._frame_limit)
        ]

    def put(self, event_id: str, frames: Mapping[int, bytes]) -> None:
        """Merge decoded frames keyed by epoch milliseconds, sampling across the sequence."""
        if not event_id.strip() or len(event_id) > 128:
            return
        prepared = {}
        for ts in self._sample(frames):
            try:
                jpeg = _jpeg(frames[ts])
            except (OSError, ValueError, Image.DecompressionBombError):
                continue
            if len(jpeg) <= self._byte_limit:
                prepared[ts] = jpeg
        if not prepared:
            return

        with self._lock:
            now = time.monotonic()
            self._expire(now)
            previous = self._entries.get(event_id)
            combined = dict(previous.frames) | prepared if previous else prepared
            selected = tuple((ts, combined[ts]) for ts in self._sample(combined))
            size = sum(len(data) for _, data in selected)
            if size > self._byte_limit:
                return
            if previous:
                self._bytes -= self._entries.pop(event_id).size
            while len(self._entries) >= self._max_events or self._bytes + size > self._byte_limit:
                self._bytes -= self._entries.popitem(last=False)[1].size
            self._entries[event_id] = _Entry(now + self._ttl, selected, size)
            self._bytes += size

    def get(self, event_id: str) -> tuple[tuple[int, bytes], ...]:
        if not event_id.strip() or len(event_id) > 128:
            return ()
        with self._lock:
            self._expire(time.monotonic())
            if entry := self._entries.get(event_id):
                self._entries.move_to_end(event_id)
                return entry.frames
            return ()

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._expire(time.monotonic())
            return {"events": len(self._entries), "bytes": self._bytes}
