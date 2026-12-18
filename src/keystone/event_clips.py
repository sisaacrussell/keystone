"""Short-lived Protect exports for dashboard clients, with optional bearer authentication."""

from __future__ import annotations

import asyncio
import hmac
import subprocess
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from aiohttp import web

from .homebrew import resolve_tool

_MAX_BYTES = 96 * 1024 * 1024
_MAX_CLIP = 8 * 1024 * 1024
_TTL = 180


@dataclass(frozen=True, slots=True)
class Export:
    start_ms: int
    data: bytes


def _silent_mp4(ffmpeg: str, data: bytes) -> tuple[bytes, int]:
    """Only encode on a cache hit. The original export may include private audio."""
    with tempfile.TemporaryDirectory(prefix="keystone-playback-") as folder:
        source = Path(folder) / "source.mp4"
        target = Path(folder) / "video.mp4"
        source.write_bytes(data)
        subprocess.run(
            [
                ffmpeg, "-nostdin", "-loglevel", "error", "-threads", "2",
                "-f", "mov", "-i", str(source), "-map", "0:v:0", "-an",
                "-map_metadata", "-1", "-map_chapters", "-1", "-t", "40",
                "-vf", "scale=w=1280:h=720:force_original_aspect_ratio=decrease:force_divisible_by=2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "2",
                "-preset", "veryfast", "-crf", "22", "-maxrate", "1400k", "-bufsize", "1800k",
                "-movflags", "+faststart", str(target),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=24,
        )
        if not 0 < target.stat().st_size <= _MAX_CLIP:
            raise ValueError("Invalid playback size")
        duration = subprocess.check_output(
            [resolve_tool("ffprobe") or "ffprobe", "-v", "error", "-show_entries",
             "format=duration", "-of", "csv=p=0", str(target)],
            stderr=subprocess.DEVNULL, timeout=3,
        )
        duration_ms = round(float(duration) * 1000)
        if not 0 < duration_ms <= 41_000:
            raise ValueError("Invalid playback duration")
        return target.read_bytes(), duration_ms


class EventClips:
    """Owned by the worker and dashboard's shared event loop."""

    def __init__(self, token: str, ffmpeg: str) -> None:
        self._authorization = f"Bearer {token}".encode() if token else None
        self._ffmpeg = ffmpeg
        self._exports: OrderedDict[str, tuple[Export, asyncio.TimerHandle]] = OrderedDict()
        self._encoding = asyncio.Semaphore(2)

    def _remove(self, event: str) -> None:
        if old := self._exports.pop(event, None):
            old[1].cancel()

    def put(self, event: str, start_ms: int, data: bytes) -> None:
        if not event.strip() or len(event) > 128 or start_ms <= 0 or not 0 < len(data) <= _MAX_BYTES // 2:
            return
        self._remove(event)
        while len(self._exports) >= 32 or sum(
            len(item.data) for item, _ in self._exports.values()
        ) + len(data) > _MAX_BYTES:
            self._remove(next(iter(self._exports)))
        timer = asyncio.get_running_loop().call_later(_TTL, self._remove, event)
        self._exports[event] = Export(start_ms, data), timer

    def authorize(self, request: web.Request) -> bool:
        """Reject invalid credentials and report whether a bearer token was required."""
        if self._authorization is not None and not hmac.compare_digest(
            request.headers.get("Authorization", "").encode(), self._authorization
        ):
            raise web.HTTPUnauthorized(headers={"Cache-Control": "no-store", "WWW-Authenticate": "Bearer"})
        return self._authorization is not None

    async def serve(self, request: web.Request) -> web.Response:
        self.authorize(request)
        headers = {"Cache-Control": "no-store"}
        event = request.match_info["event_id"]
        if event not in self._exports:
            raise web.HTTPNotFound(headers=headers)
        if self._encoding.locked():
            raise web.HTTPServiceUnavailable(headers={**headers, "Retry-After": "2"})
        async with self._encoding:
            export, _ = self._exports[event]
            try:
                body, duration = await asyncio.to_thread(_silent_mp4, self._ffmpeg, export.data)
            except (OSError, ValueError, OverflowError, subprocess.SubprocessError):
                raise web.HTTPServiceUnavailable(headers=headers) from None
        headers["X-Clip-Start-Ms"] = str(export.start_ms)
        headers["X-Clip-End-Ms"] = str(export.start_ms + duration)
        return web.Response(body=body, content_type="video/mp4", headers=headers)
