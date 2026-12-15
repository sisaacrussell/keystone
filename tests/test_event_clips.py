import asyncio
import shutil
import subprocess
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from keystone import event_clips
from keystone.app import KeystoneRuntime
from keystone.config import Config
from keystone.event_clips import EventClips
from keystone.web_ui import create_status_app

AUTH = {"Authorization": "Bearer fixture"}
PATH = "/api/events/evt/clip.mp4"


@pytest.mark.parametrize(("allowed", "status"), [([], 200), (["127.0.0.1"], 200), (["192.0.2.1"], 403)])
async def test_default_clips_follow_dashboard_access(tmp_path, monkeypatch, allowed, status):
    monkeypatch.delenv("KEYSTONE_EVENT_CLIP_TOKEN", raising=False)
    monkeypatch.setattr(event_clips, "_silent_mp4", lambda _, data: (data, 3020))
    runtime = KeystoneRuntime(Config(state_dir=tmp_path), embedder=AsyncMock(), vision=AsyncMock())
    try:
        assert runtime.event_clips is not None
        runtime.event_clips.put("evt", 3000, b"clip")
        app = create_status_app(dict, list, event_clips=runtime.event_clips, allowed_clients=allowed)
        async with TestClient(TestServer(app)) as client:
            response = await client.get(PATH)
            assert response.status == status
            if status == 200:
                assert await response.read() == b"clip"
    finally:
        await runtime.stop()


async def test_clip_token_cannot_override_dashboard_access():
    clips = EventClips("fixture", "ffmpeg")
    app = create_status_app(dict, list, event_clips=clips, allowed_clients=["192.0.2.1"])
    async with TestClient(TestServer(app)) as client:
        assert (await client.get(PATH, headers=AUTH)).status == 403


async def test_clip_auth_bounds_expiration_and_timing(monkeypatch):
    monkeypatch.setattr(event_clips, "_MAX_BYTES", 8)
    monkeypatch.setattr(event_clips, "_TTL", 0.2)
    monkeypatch.setattr(event_clips, "_silent_mp4", lambda _, data: (data, 3020))
    clips = EventClips("fixture", "ffmpeg")
    async with TestClient(TestServer(create_status_app(dict, list))) as client:
        assert (await client.get(PATH, headers=AUTH)).status == 404
    app = create_status_app(dict, list, event_clips=clips)
    async with TestClient(TestServer(app)) as client:
        clips.put("old", 1000, b"old")
        clips.put("two", 2000, b"two")
        clips.put("evt", 3000, b"clip")
        assert (await client.get(PATH)).status == 401
        assert (await client.get(PATH, headers={"Authorization": "Bearer wrong"})).status == 401
        assert (await client.get(PATH.replace("evt", "old"), headers=AUTH)).status == 404
        response = await client.get(PATH, headers=AUTH)
        assert await response.read() == b"clip"
        assert response.headers["Cache-Control"] == "no-store"
        assert response.headers["X-Clip-Start-Ms"] == "3000"
        assert response.headers["X-Clip-End-Ms"] == "6020"
        assert response.content_type == "video/mp4"
        await asyncio.sleep(0.25)
        assert (await client.get(PATH, headers=AUTH)).status == 404


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires ffmpeg")
def test_clip_strips_audio_and_measures_video(tmp_path):
    path = tmp_path / "recording.mp4"
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=160x90:r=25",
        "-f", "lavfi", "-i", "sine", "-t", "1.2", "-c:v", "libx264", "-c:a", "aac", str(path),
    ], check=True)
    data, duration = event_clips._silent_mp4("ffmpeg", path.read_bytes())
    assert duration == 1200
    assert subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0", "-",
    ], input=data).strip() == b"h264"
