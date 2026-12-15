import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone.config import Config
from keystone.frame_cache import EventFrameCache
from keystone.ram_tags import RamTagVocabulary
from keystone.vlm import VisionResult
from keystone.web_ui import create_status_app
from keystone.worker import MediaClip, WorkerService


@pytest.fixture
def jpeg():
    output = BytesIO()
    Image.new("RGB", (12, 12), "green").save(output, "JPEG")
    return output.getvalue()


def test_lru_byte_budget_and_atomic_replacement(jpeg):
    cache = EventFrameCache(max_events=2, max_total_bytes=3 * len(jpeg))
    cache.put("first", {1: jpeg})
    cache.put("second", {2: jpeg})
    assert cache.get("first") == ((1, jpeg),)
    cache.put("third", {3: jpeg})
    assert not cache.get("second")
    cache.put("third", {3: jpeg, 4: jpeg, 5: jpeg})
    assert not cache.get("first")
    assert cache.stats() == {"events": 1, "bytes": 3 * len(jpeg)}
    cache.put("third", {6: jpeg})
    assert [ts for ts, _ in cache.get("third")] == [3, 4, 5]


def test_expiry_independent_of_reads(jpeg, monkeypatch):
    now = Mock(return_value=100)
    monkeypatch.setattr("keystone.frame_cache.time", Mock(monotonic=now))
    cache = EventFrameCache(ttl_seconds=5)
    cache.put("old", {1: jpeg})
    now.return_value = 104
    cache.put("new", {2: jpeg})
    assert cache.get("old")
    now.return_value = 105
    assert cache.stats() == {"events": 1, "bytes": len(jpeg)}
    assert not cache.get("old")
    assert cache.get("new")


def test_even_sampling_and_concurrent_updates(jpeg):
    cache = EventFrameCache()
    cache.put("video", {i: jpeg for i in reversed(range(22))})
    assert [ts for ts, _ in cache.get("video")] == list(range(0, 22, 3))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda ts: cache.put("video", {ts: jpeg}), range(22, 42)))
    times = [ts for ts, _ in cache.get("video")]
    assert times == sorted(times) and times[0] == 0 and times[-1] == 41
    assert cache.stats() == {"events": 1, "bytes": 8 * len(jpeg)}


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_reencode_and_skip_bad_frames(fmt):
    source = BytesIO()
    Image.effect_noise((1400, 1400), 100).save(source, fmt, quality=95)
    assert source.tell() > 250 * 1024
    cache = EventFrameCache()
    cache.put("event", {1: b"corrupt", 2: source.getvalue()})
    ((ts, data),) = cache.get("event")
    assert ts == 2 and len(data) <= 250 * 1024
    with Image.open(BytesIO(data)) as image:
        assert image.format == "JPEG" and max(image.size) <= 768
        image.load()


async def test_frames_http(jpeg):
    cache = EventFrameCache()
    event_id = "a" * 128
    start = 1796876991850
    cache.put(event_id, {start + 2000: jpeg, start: jpeg})
    app = create_status_app(dict, list, frame_cache=cache, allowed_clients=["127.0.0.1"])
    async with TestClient(TestServer(app)) as client:
        response = await client.get(f"/api/events/{event_id}/frames")
        assert response.status == 200
        assert response.headers["Cache-Control"] == "no-store"
        assert await response.json() == {
            "eventId": event_id,
            "frames": [
                {
                    "timestampMs": start + offset,
                    "offsetMs": offset,
                    "contentType": "image/jpeg",
                    "dataUrl": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
                }
                for offset in (0, 2000)
            ],
        }
        for invalid in ("unknown", "a" * 129, "", "%20"):
            response = await client.get(f"/api/events/{invalid}/frames")
            assert response.status == 404
            assert await response.json() == {"error": "Event frames not found"}

    denied = create_status_app(dict, list, frame_cache=cache, allowed_clients=["192.0.2.1"])
    async with TestClient(TestServer(denied)) as client:
        assert (await client.get(f"/api/events/{event_id}/frames")).status == 403
    async with TestClient(TestServer(create_status_app(dict, list))) as client:
        response = await client.get(f"/api/events/{event_id}/frames")
        assert response.status == 404
        assert await response.json() == {"error": "Event frames not found"}


@pytest.fixture
def worker(tmp_path, jpeg):
    config = Config(state_dir=tmp_path)
    config.controller.host = "192.0.2.1"
    config.vision.max_frames = 3
    config.embeddings.enabled = False
    service = WorkerService(
        config,
        Mock(),
        Mock(enabled=False),
        Mock(),
        RamTagVocabulary(),
        AsyncMock(),
        client_ssl_context=None,
        media_fingerprint="",
        frame_cache=EventFrameCache(),
    )
    service._fetch_bytes = AsyncMock(return_value=jpeg)
    service._extract_frame = AsyncMock(return_value=jpeg)
    service._post_ram_callback = AsyncMock()
    return service


async def recognize(worker, ram_type):
    start = 1796876991850
    await worker.submit(
        {
            "command": "recognizeKeyFrames",
            "payload": {
                "event": "event",
                "camera": "cam",
                "ramType": ram_type,
                "reqUrl": "/media",
                "start": start,
                "end": start + 6000,
                "keyMoment": start + 3000,
                "keyMoments": [start + 3000],
            },
        }
    )
    job = worker._queue.get_nowait()
    await worker._execute(job)
    worker._post_ram_callback.assert_awaited_once()
    await job.frame_write
    return [ts - start for ts, _ in worker.frame_cache.get("event")]


@pytest.mark.parametrize(
    ("ram_type", "offsets"),
    [
        ("video", [2000, 3000, 4000]),
        ("image", [3000]),
    ],
)
async def test_recognition_caches_extracted_frames(worker, ram_type, offsets):
    assert await recognize(worker, ram_type) == offsets
    assert worker.recent_activity[0]["thumbnail"].startswith("data:image/jpeg;base64,")


async def test_slow_failing_write_does_not_delay_callback(worker, monkeypatch):
    loop = asyncio.get_running_loop()
    write_started = asyncio.Event()
    callback = Event()
    write_saw_callback = []

    def failing_put(*args):
        loop.call_soon_threadsafe(write_started.set)
        write_saw_callback.append(callback.wait(timeout=2))
        raise RuntimeError("cache failed")

    async def deliver(*args, **kwargs):
        await asyncio.wait_for(write_started.wait(), timeout=2)
        callback.set()

    worker._post_ram_callback.side_effect = deliver
    monkeypatch.setattr(worker.frame_cache, "put", failing_put)
    assert await recognize(worker, "image") == []
    assert write_saw_callback == [True]


async def test_late_clip_clamps_cached_frame_timestamps(worker):
    clip = MediaClip(b"mp4")
    clip.lead_s = -3.5
    worker._fetch_bytes.return_value = clip
    assert await recognize(worker, "video") == [3500, 4000]


async def test_frames_are_cached_before_event_is_published(worker, monkeypatch):
    seen_in_notify = []
    original_put = worker.frame_cache.put

    def slow_put(event_id, frames):
        Event().wait(0.05)
        original_put(event_id, frames)

    async def notify(**kwargs):
        seen_in_notify.append(
            (bool(worker.recent_events), len(worker.frame_cache.get(kwargs["event_id"])))
        )

    monkeypatch.setattr(worker.frame_cache, "put", slow_put)
    worker.notifier.notify = AsyncMock(side_effect=notify)
    assert await recognize(worker, "video") == [2000, 3000, 4000]
    assert seen_in_notify == [(True, 3)]


@pytest.mark.parametrize("event_id", ["summary", ""])
async def test_on_demand_summary_frames(worker, jpeg, event_id):
    start = 1796876991850
    worker._fetch_bytes.return_value = b"video"
    worker.vision.describe = AsyncMock(return_value=VisionResult(description="A person arrived."))
    worker._post_json_callback = AsyncMock()
    await worker.submit(
        {
            "command": "RequestAI",
            "payload": {
                "targetUri": ":7968/on_demand_inference",
                "resUrl": "/result",
                "payload": {
                    "eventId": event_id,
                    "cameraId": "cam",
                    "videoUrl": f"/export?start={start}&end={start + 12000}",
                    "timestamp": start + 8000,
                },
            },
        }
    )
    job = worker._queue.get_nowait()
    await worker._execute(job)
    worker._post_json_callback.assert_awaited_once()
    if event_id:
        await job.frame_write
        assert worker.frame_cache.get(event_id) == ((start + 8000, jpeg),)
    else:
        assert job.frame_write is None
        assert worker.frame_cache.stats() == {"events": 0, "bytes": 0}
