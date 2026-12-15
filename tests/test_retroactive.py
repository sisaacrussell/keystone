"""UniFi Protect 7.3.74 Retroactive Processing (supportRetroactiveProcessing / multipleImages)."""

from __future__ import annotations

import asyncio
import json
import socket
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pytest
from aiohttp import web
from PIL import Image

from keystone import worker as worker_module
from keystone.aiport import AiPortService
from keystone.config import Config, EmbeddingsConfig, load_config
from keystone.control import (
    PROTECT_RETRO_BUDGET_PER_PROCESSOR,
    ControlService,
    DeviceStateStore,
    build_task_queue_info,
)
from keystone.embedder import CLIP_DIM, CLIP_MODEL_NAME, ClipOnnxEmbedder
from keystone.ram_tags import RamTagVocabulary
from keystone.worker import (
    MediaFetchError,
    WorkerService,
    _QueuedJob,
    protect_attributes_to_tag_inputs,
)

CONTROLLER = "protect.local"


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


def _jpeg(color: tuple[int, int, int] = (200, 30, 30), size: tuple[int, int] = (96, 64)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _vec(seed: float) -> list[float]:
    v = [0.0] * CLIP_DIM
    v[0] = seed
    v[1] = (1 - seed * seed) ** 0.5
    return v


class _Store:
    mac = "02AABBCCDDEE"


class _Notifier:
    async def notify(self, **_: Any) -> None:
        return None


class _Vision:
    enabled = False


class _BatchEmbedder:
    """CLIP stand-in with embed_images_batch; undecodable bytes map to None like the real one."""

    model_name = CLIP_MODEL_NAME
    dimensions = CLIP_DIM

    def __init__(self) -> None:
        self.batch_calls: list[int] = []
        self.crop_calls = 0

    async def prepare(self) -> None:
        return None

    async def embed_text(self, text: str) -> list[float]:
        return _vec(1.0)

    async def embed_image_crops(self, image_bytes, regions):
        self.crop_calls += 1
        return [_vec(0.6) for _ in regions]

    async def embed_images_batch(self, images: list[bytes]) -> list[list[float] | None]:
        self.batch_calls.append(len(images))
        out: list[list[float] | None] = []
        for data in images:
            try:
                with Image.open(BytesIO(data)) as img:
                    img.load()
                out.append(_vec(0.6))
            except Exception:
                out.append(None)
        return out

    async def close(self) -> None:
        return None


class _CropOnlyEmbedder:
    """Legacy/custom Embedder without embed_images_batch (protocol fallback path)."""

    model_name = CLIP_MODEL_NAME
    dimensions = CLIP_DIM

    def __init__(self) -> None:
        self.crop_calls = 0

    async def prepare(self) -> None:
        return None

    async def embed_text(self, text: str) -> list[float]:
        return _vec(1.0)

    async def embed_image_crops(self, image_bytes, regions):
        self.crop_calls += 1
        with Image.open(BytesIO(image_bytes)) as img:
            img.load()
        return [_vec(0.8) for _ in regions]

    async def close(self) -> None:
        return None


def _config(tmp_path: Path, **emb: Any) -> Config:
    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = CONTROLLER
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.embeddings.retroactive_processing = True
    for key, val in emb.items():
        setattr(cfg.embeddings, key, val)
    cfg.resolve_defaults()
    return cfg


def _worker(cfg: Config, embedder: Any | None = None) -> WorkerService:
    return WorkerService(
        cfg,
        _Store(),  # type: ignore[arg-type]
        _Vision(),  # type: ignore[arg-type]
        embedder or _BatchEmbedder(),
        RamTagVocabulary(),
        _Notifier(),  # type: ignore[arg-type]
        client_ssl_context=None,  # type: ignore[arg-type]
        media_fingerprint="",
    )


def _retro_envelope(event: str, images: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "command": "recognizeKeyFrames",
        "payload": {
            "resUrl": "/internal/aiprocessors/recognize-anything",
            "ramType": "multipleImages",
            "format": "jpeg",
            "camera": "cam1",
            "event": event,
            "channel": 0,
            "start": 1_000,
            "end": 5_000,
            "type": "rotating",
            "images": images if images is not None else [],
        },
    }


def _live_video(event: str) -> dict[str, Any]:
    return {
        "command": "recognizeKeyFrames",
        "payload": {"camera": "cam1", "event": event, "ramType": "video", "start": 1, "end": 2},
    }


def _live_image(event: str) -> dict[str, Any]:
    return {
        "command": "recognizeKeyFrames",
        "payload": {"camera": "cam1", "event": event, "ramType": "image", "reqUrl": "/x.jpg"},
    }


def _on_demand(event: str) -> dict[str, Any]:
    return {
        "command": "RequestAI",
        "payload": {
            "targetUri": ":7968/on_demand_inference",
            "resUrl": "/internal/camera-upload/tok",
            "payload": {"cameraId": "cam1", "eventId": event},
        },
    }


def _event_of(job: _QueuedJob) -> str:
    return str(job.payload.get("event") or job.payload.get("eventId"))


# ---------------------------------------------------------------------------
# Config & feature flag
# ---------------------------------------------------------------------------


def test_retroactive_defaults_stay_opt_in(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "s")
    assert cfg.embeddings.retroactive_processing is False
    assert cfg.embeddings.retroactive_max_queued == 50
    assert cfg.embeddings.retroactive_batch_delay_ms == 0
    assert cfg.embeddings.retroactive_max_queued < cfg.max_queue_size


def test_retroactive_yaml_env_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "c.yaml"
    path.write_text(
        f"state_dir: {tmp_path / 's'}\ncontroller:\n  host: 127.0.0.1\ndevice:\n"
        "  advertise_ip: 127.0.0.1\nembeddings:\n  retroactive_processing: true\n"
        "  retroactive_max_queued: 8\n  retroactive_batch_delay_ms: 150\n"
    )
    cfg = load_config(path)
    assert cfg.embeddings.retroactive_processing is True
    assert cfg.embeddings.retroactive_max_queued == 8
    assert cfg.embeddings.retroactive_batch_delay_ms == 150

    monkeypatch.setenv("KEYSTONE_EMBEDDINGS_RETROACTIVE_MAX_QUEUED", "12")
    monkeypatch.setenv("KEYSTONE_EMBEDDINGS_RETROACTIVE_BATCH_DELAY_MS", "40")
    cfg = load_config(path)
    assert cfg.embeddings.retroactive_max_queued == 12
    assert cfg.embeddings.retroactive_batch_delay_ms == 40

    bad = Config(state_dir=tmp_path / "s2")
    bad.device.advertise_ip = "127.0.0.1"
    bad.embeddings.retroactive_max_queued = 0
    with pytest.raises(ValueError, match="retroactive_max_queued"):
        bad.resolve_defaults()
    bad.embeddings.retroactive_max_queued = 4
    bad.embeddings.retroactive_batch_delay_ms = -1
    with pytest.raises(ValueError, match="retroactive_batch_delay_ms"):
        bad.resolve_defaults()


def _control(cfg: Config, worker: WorkerService | None = None) -> ControlService:
    return ControlService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        client_ssl_context=None,  # type: ignore[arg-type]
        expected_fingerprint="0" * 64,
        job_handler=worker.submit if worker else (lambda _: None),  # type: ignore[arg-type]
        queue_status=worker.status if worker else (lambda: {}),
    )


def test_feature_flag_requires_opt_in_and_clip(tmp_path: Path):
    cfg = _config(tmp_path)
    flag = _control(cfg).get_info()["featureFlags"]["supportRetroactiveProcessing"]
    assert flag == {"enabled": True, "version": "v1"}
    cfg.embeddings.retroactive_processing = False
    assert _control(cfg).get_info()["featureFlags"]["supportRetroactiveProcessing"]["enabled"] is False
    cfg.embeddings.retroactive_processing = True
    cfg.embeddings.backend = "ollama"
    assert _control(cfg).get_info()["featureFlags"]["supportRetroactiveProcessing"]["enabled"] is False


async def test_multiple_images_rejected_without_clip(tmp_path: Path):
    cfg = _config(tmp_path)
    cfg.embeddings.backend = "ollama"
    with pytest.raises(ValueError, match="CLIP"):
        await _worker(cfg).submit(_retro_envelope("e1"))


# ---------------------------------------------------------------------------
# Priority & isolation
# ---------------------------------------------------------------------------


async def test_full_retro_queue_never_rejects_live_jobs(tmp_path: Path):
    cfg = _config(tmp_path, retroactive_max_queued=4)
    cfg.max_queue_size = 6
    worker = _worker(cfg)

    # Hard queue capacity always absorbs at least one full idle Protect batch (50).
    for i in range(PROTECT_RETRO_BUDGET_PER_PROCESSOR):
        assert (await worker.submit(_retro_envelope(f"r{i}")))["operation"] == "indexImages"
    with pytest.raises(RuntimeError, match="Retroactive queue is full"):
        await worker.submit(_retro_envelope("r-overflow"))

    # Every live slot is still free while the retroactive queue is full.
    ops = [
        (await worker.submit(_live_video("v1")))["operation"],
        (await worker.submit(_live_image("i1")))["operation"],
        (await worker.submit(_on_demand("o1")))["operation"],
    ]
    assert ops == ["recognizeKeyFrames", "describeImage", "on_demand"]
    st = worker.status()
    assert st["liveQueued"] == 3
    assert st["retroactiveQueued"] == PROTECT_RETRO_BUDGET_PER_PROCESSOR
    assert st["queued"] == PROTECT_RETRO_BUDGET_PER_PROCESSOR + 3
    assert st["retroactiveCapacity"] == 4

    # A retroactive overflow never steals live capacity and vice versa.
    for i in range(3):
        await worker.submit(_live_video(f"v-extra{i}"))
    with pytest.raises(RuntimeError, match="Worker queue is full"):
        await worker.submit(_live_video("v-overflow"))
    assert worker.status()["retroactiveQueued"] == PROTECT_RETRO_BUDGET_PER_PROCESSOR


async def test_live_jobs_always_run_before_queued_retro_jobs(tmp_path: Path):
    cfg = _config(tmp_path, retroactive_max_queued=8)
    worker = _worker(cfg)
    order: list[str] = []

    async def fake_execute(job: _QueuedJob) -> None:
        order.append(f"{job.operation}:{_event_of(job)}")
        await asyncio.sleep(0)

    worker._execute = fake_execute  # type: ignore[method-assign]

    for i in range(3):
        await worker.submit(_retro_envelope(f"r{i}"))
    await worker.submit(_live_video("v1"))
    await worker.submit(_on_demand("o1"))
    await worker.submit(_live_image("i1"))

    task = asyncio.create_task(worker._worker_loop())
    try:
        for _ in range(100):
            if len(order) == 6:
                break
            await asyncio.sleep(0.01)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    # on_demand (priority 0) first, then the other live jobs, then retro FIFO.
    assert order[0] == "on_demand:o1"
    assert set(order[1:3]) == {"recognizeKeyFrames:v1", "describeImage:i1"}
    assert order[3:] == ["indexImages:r0", "indexImages:r1", "indexImages:r2"]
    st = worker.status()
    assert st["retroactiveCompleted"] == 3
    assert st["completed"] == 6
    assert st["queued"] == 0


async def test_only_one_retro_job_runs_and_live_jobs_get_a_free_worker(tmp_path: Path):
    cfg = _config(tmp_path, retroactive_max_queued=8)
    worker = _worker(cfg)
    release_retro = asyncio.Event()
    running: list[str] = []
    live_done = asyncio.Event()

    async def fake_execute(job: _QueuedJob) -> None:
        running.append(f"{job.operation}:{_event_of(job)}")
        if job.operation == "indexImages":
            await release_retro.wait()
        else:
            live_done.set()

    worker._execute = fake_execute  # type: ignore[method-assign]
    tasks = [asyncio.create_task(worker._worker_loop()) for _ in range(3)]
    try:
        for i in range(3):
            await worker.submit(_retro_envelope(f"r{i}"))
        await asyncio.sleep(0.05)
        # Three idle workers but only one retroactive job in flight.
        assert running == ["indexImages:r0"]
        assert worker.status()["retroactiveActive"] == 1

        await worker.submit(_live_video("v1"))
        await asyncio.wait_for(live_done.wait(), timeout=1)
        assert running[-1] == "recognizeKeyFrames:v1"
        assert worker.status()["retroactiveActive"] == 1

        release_retro.set()
        for _ in range(100):
            if worker.status()["retroactiveCompleted"] == 3:
                break
            await asyncio.sleep(0.01)
        assert worker.status()["retroactiveCompleted"] == 3
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_retro_jobs_do_not_expire_while_waiting_behind_live_work(tmp_path: Path):
    cfg = _config(tmp_path)
    worker = _worker(cfg)
    ran: list[str] = []

    async def fake_execute(job: _QueuedJob) -> None:
        ran.append(job.operation)

    worker._execute = fake_execute  # type: ignore[method-assign]
    await worker.submit(_retro_envelope("old"))
    worker._retro_queue._queue[0].deadline = 0.0  # type: ignore[attr-defined]  # long wait
    task = asyncio.create_task(worker._worker_loop())
    try:
        for _ in range(50):
            if ran:
                break
            await asyncio.sleep(0.01)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert ran == ["indexImages"]
    assert worker.status()["retroactiveFailed"] == 0


async def test_invalid_retroactive_thumbnail_limit_releases_backfill_slot(tmp_path: Path):
    cfg = _config(tmp_path)
    cfg.embeddings.max_objects_per_event = "auto"  # type: ignore[assignment]
    worker = _worker(cfg)
    worker._retro_embed_batch = 2
    await worker.submit(_retro_envelope("r1"))
    await worker.submit(_retro_envelope("r2"))

    task = asyncio.create_task(worker._worker_loop())
    try:
        await asyncio.wait_for(worker._retro_queue.join(), timeout=1)
        assert worker.retro_active == 0
        assert worker.retro_failed == 2
        assert not task.done()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_batch_delay_paces_retro_jobs_without_blocking_live(tmp_path: Path, advance_clock):
    cfg = _config(tmp_path, retroactive_batch_delay_ms=200)
    worker = _worker(cfg)
    ran: list[str] = []

    async def fake_execute(job: _QueuedJob) -> None:
        ran.append(f"{job.operation}:{_event_of(job)}")

    worker._execute = fake_execute  # type: ignore[method-assign]
    tasks = [asyncio.create_task(worker._worker_loop()) for _ in range(2)]
    try:
        await worker.submit(_retro_envelope("r0"))
        await worker.submit(_retro_envelope("r1"))
        await advance_clock(0)  # let the first job enter its 200 ms pacing delay
        await advance_clock(0.19)
        assert ran == ["indexImages:r0"]  # r1 waits for the pacing delay
        assert worker.status()["active"] == 0  # pausing is not reported as active work
        await worker.submit(_live_video("v1"))
        await advance_clock(0)
        assert ran[-1] == "recognizeKeyFrames:v1"  # live work is not delayed
        await advance_clock(0.02)
        assert ran[-1] == "indexImages:r1"
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


# ---------------------------------------------------------------------------
# Backpressure reporting (getTaskQueueInfo)
# ---------------------------------------------------------------------------


def test_task_queue_info_without_retroactive_reports_true_backlog():
    out = build_task_queue_info({"queued": 3, "active": 2}, retroactive_enabled=False)
    assert out["UI_AUTO_RAM"] == 5
    assert out["UI_TASK_NUM"] == 5
    assert out["UI_AUDIO_RAM"] == 0
    # Legacy callers / tests that pass {} still work.
    assert build_task_queue_info({}, retroactive_enabled=True)["UI_TASK_NUM"] == 0


@pytest.mark.parametrize(
    ("counts", "expected_task_num"),
    [
        pytest.param({"retroactiveCapacity": 50}, 0, id="idle-default"),
        pytest.param(
            {"retroactiveCapacity": 32, "retroactiveQueued": 0, "retroactiveActive": 0, "liveQueued": 0},
            0,
            id="idle-legacy",
        ),
        pytest.param(
            {"active": 1, "retroactiveCapacity": 32, "liveQueued": 0},
            1,
            id="live-active-only",
        ),
        pytest.param(
            {"active": 1, "retroactiveActive": 1, "retroactiveCapacity": 32},
            18,
            id="retro-active-only",
        ),
        pytest.param(
            {"queued": 10, "active": 1, "retroactiveCapacity": 32, "retroactiveQueued": 10},
            28,
            id="retro-queued",
        ),
        pytest.param(
            {"queued": 32, "active": 1, "retroactiveCapacity": 32, "retroactiveQueued": 32},
            50,
            id="retro-full-legacy",
        ),
        pytest.param(
            {"queued": 50, "active": 1, "retroactiveCapacity": 50, "retroactiveQueued": 50},
            51,
            id="retro-full-default-with-active",
        ),
        pytest.param(
            {"queued": 1, "active": 2, "liveQueued": 1, "retroactiveCapacity": 32},
            50,
            id="live-queued",
        ),
    ],
)
def test_task_queue_info_paces_protect_to_free_retro_slots(counts, expected_task_num):
    out = build_task_queue_info(counts, retroactive_enabled=True)
    assert out["UI_TASK_NUM"] == expected_task_num
    assert out["UI_AUTO_RAM"] == counts.get("queued", 0) + counts.get("active", 0)


async def test_get_task_queue_info_tracks_worker_queue(tmp_path: Path):
    cfg = _config(tmp_path)
    worker = _worker(cfg)
    ctrl = _control(cfg, worker)

    info = await ctrl._dispatch_command("getTaskQueueInfo", {})
    assert info["UI_TASK_NUM"] == info["UI_AUTO_RAM"] == 0

    # Simulate Protect's batch: it dispatches exactly the budget it computed.
    for i in range(PROTECT_RETRO_BUDGET_PER_PROCESSOR - info["UI_TASK_NUM"]):
        reply = await ctrl._dispatch_command("recognizeKeyFrames", _retro_envelope(f"r{i}")["payload"])
        assert reply == {"status": "queued", "operation": "indexImages"}
    info = await ctrl._dispatch_command("getTaskQueueInfo", {})
    assert worker.status()["retroactiveQueued"] == 50
    assert info["UI_TASK_NUM"] == info["UI_AUTO_RAM"] == 50

    # Live work still admitted, and reported honestly in UI_AUTO_RAM.
    reply = await ctrl._dispatch_command("recognizeKeyFrames", _live_video("v1")["payload"])
    assert reply == {"status": "queued", "operation": "recognizeKeyFrames"}
    info = await ctrl._dispatch_command("getTaskQueueInfo", {})
    assert info["UI_TASK_NUM"] == info["UI_AUTO_RAM"] == 51

    cfg.embeddings.retroactive_processing = False
    info = await ctrl._dispatch_command("getTaskQueueInfo", {})
    assert info["UI_TASK_NUM"] == info["UI_AUTO_RAM"] == 51


async def test_get_task_queue_info_tracks_legacy_retroactive_queue(tmp_path: Path):
    cfg = _config(tmp_path, retroactive_max_queued=32)
    worker = _worker(cfg)
    ctrl = _control(cfg, worker)

    info = await ctrl._dispatch_command("getTaskQueueInfo", {})
    assert worker.status()["retroactiveCapacity"] == 32
    assert info["UI_TASK_NUM"] == info["UI_AUTO_RAM"] == 0

    for i in range(10):
        await ctrl._dispatch_command("recognizeKeyFrames", _retro_envelope(f"r{i}")["payload"])
    info = await ctrl._dispatch_command("getTaskQueueInfo", {})
    assert info["UI_AUTO_RAM"] == 10
    assert PROTECT_RETRO_BUDGET_PER_PROCESSOR - info["UI_TASK_NUM"] == 22

    # Even with a legacy 32-slot config, a full 50-job Protect idle burst is accepted without
    # rejection and pauses subsequent polls until the queue drains below 32.
    worker2 = _worker(cfg)
    ctrl2 = _control(cfg, worker2)
    idle_info = await ctrl2._dispatch_command("getTaskQueueInfo", {})
    assert idle_info["UI_TASK_NUM"] == 0
    for i in range(PROTECT_RETRO_BUDGET_PER_PROCESSOR - idle_info["UI_TASK_NUM"]):
        reply = await ctrl2._dispatch_command(
            "recognizeKeyFrames", _retro_envelope(f"burst-{i}")["payload"]
        )
        assert reply == {"status": "queued", "operation": "indexImages"}
    full_info = await ctrl2._dispatch_command("getTaskQueueInfo", {})
    assert worker2.status()["retroactiveQueued"] == PROTECT_RETRO_BUDGET_PER_PROCESSOR
    assert full_info["UI_TASK_NUM"] >= PROTECT_RETRO_BUDGET_PER_PROCESSOR


# ---------------------------------------------------------------------------
# _run_index_images resilience
# ---------------------------------------------------------------------------


def _index_env(tmp_path: Path, media: dict[str, Any], embedder: Any | None = None, **emb: Any):
    cfg = _config(tmp_path, **emb)
    worker = _worker(cfg, embedder)
    fetched: list[str] = []
    posted: list[tuple[str, dict[str, Any]]] = []

    async def fake_fetch(url: str) -> bytes:
        fetched.append(url)
        path = urlsplit(url).path
        result = media.get(path.lstrip("/"))
        if isinstance(result, Exception):
            raise result
        if result is None:
            raise MediaFetchError(path, 404)
        return result

    async def fake_post(url: str, payload: dict[str, Any], images=None) -> None:
        posted.append((url, payload))

    worker._fetch_bytes = fake_fetch  # type: ignore[method-assign]
    worker._post_ram_callback = fake_post  # type: ignore[method-assign]
    return worker, fetched, posted


def _job(images: list[Any], event: str = "evt1") -> _QueuedJob:
    body = _retro_envelope(event, images)["payload"]
    return _QueuedJob(3, 0, "indexImages", body, f"https://{CONTROLLER}/res", 0.0, 1e12)


async def test_index_images_prefers_req_url_and_skips_bad_thumbnails(tmp_path: Path):
    media = {
        "internal/aiprocessors/image/crop-a": _jpeg(),
        "internal/aiprocessors/image/crop-c": b"\xff\xd8\xff truncated garbage",
        "internal/aiprocessors/image/crop-e": _jpeg((10, 10, 200)),
        # crop-b missing -> 404 (pruned); crop-d -> 410 gone
        "internal/aiprocessors/image/crop-d": MediaFetchError("/internal/aiprocessors/image/crop-d", 410),
        "internal/aiprocessors/image/crop-f": RuntimeError("connection reset"),
    }
    embedder = _BatchEmbedder()
    worker, fetched, posted = _index_env(tmp_path, media, embedder)
    images = [
        {
            "reqUrl": "/internal/aiprocessors/image/crop-a",
            "imageId": "ignored-when-reqUrl-present",
            "keyMoment": 1_500,
            "confidence": 91,
            "objectType": "vehicle",
            "attributes": {
                "color": {"val": "red", "confidence": 88},
                "vehicleType": {"val": "suv", "confidence": 90},
                "licensePlate": {"val": "ABC123", "confidence": 99},
            },
            "trackerId": 11,
        },
        {"imageId": "crop-b", "keyMoment": 1_600, "objectType": "person", "trackerId": 12},
        {"imageId": "crop-c", "keyMoment": 1_700, "objectType": "person", "trackerId": 13},
        {"imageId": "crop-d", "keyMoment": 1_800, "objectType": "person", "trackerId": 14},
        {
            # Foreign-host reqUrl is refused, falls back to the controller imageId URL.
            "reqUrl": "https://evil.example/steal",
            "imageId": "crop-e",
            "keyMoment": 1_900,
            "objectType": "animal",
            "trackerId": 15,
        },
        {"imageId": "crop-f", "objectType": "person", "trackerId": 16},
        {"imageId": "no-tracker", "objectType": "person"},
        {"imageId": "str-tracker", "objectType": "person", "trackerId": "17"},
        {"imageId": "bool-tracker", "objectType": "person", "trackerId": True},
        {"objectType": "person", "trackerId": 18},  # no image reference at all
        "not-a-dict",
    ]
    deliveries: list[float] = []
    worker.on_indexed_delivery = deliveries.append
    await worker._run_index_images(_job(images))

    assert len(deliveries) == 1
    assert all("evil.example" not in u for u in fetched)
    assert fetched[0].endswith("/internal/aiprocessors/image/crop-a")
    assert not any("ignored-when-reqUrl-present" in u for u in fetched)
    assert not any("tracker" in u for u in fetched)

    assert len(posted) == 1
    url, payload = posted[0]
    assert url == f"https://{CONTROLLER}/res"
    assert payload["status"] == "success"
    assert payload["cameraId"] == "cam1" and payload["eventId"] == "evt1"
    assert payload["description"] == "" and payload["keyMomentsTags"] == []
    assert payload["inferBoxMs"] == 0 and payload["inferTxtMs"] == 0
    tags = payload["thumbnailTags"]
    assert [t["trackerID"] for t in tags] == [11, 15]
    assert [t["keyMomentMs"] for t in tags] == [1_500, 1_900]
    assert all(len(t["imgEmbed"]) == CLIP_DIM for t in tags)
    vehicle_tags = {t["tag"] for t in tags[0]["tags"]}
    assert {"vehicle", "red", "suv"} <= vehicle_tags
    assert "abc123" not in vehicle_tags
    assert "animal" in {t["tag"] for t in tags[1]["tags"]}

    assert embedder.batch_calls == ([2, 1] if sys.platform == "darwin" else [3])
    assert embedder.crop_calls == 0
    st = worker.status()
    assert st["retroactiveImagesIndexed"] == 2
    assert st["retroactiveImagesSkipped"] == 9


async def test_retroactive_batches_yield_to_live_detection_and_queued_jobs(tmp_path: Path, monkeypatch):
    embedder = _BatchEmbedder()
    first_batch = asyncio.Event()
    release_batch = asyncio.Event()
    detection_started = asyncio.Event()
    release_detection = asyncio.Event()
    monkeypatch.setattr(worker_module, "_MACOS_RETRO_FOREGROUND_WAIT_S", 5.0)

    async def embed_batch(images):
        if not first_batch.is_set():
            first_batch.set()
            await release_batch.wait()
        return await original_embed_batch(images)

    original_embed_batch = embedder.embed_images_batch
    monkeypatch.setattr(embedder, "embed_images_batch", embed_batch)
    config = _config(tmp_path)
    worker = _worker(config, embedder)
    worker._retro_embed_batch = 2
    aiport = AiPortService(config, expected_fingerprint="0" * 64)
    worker.wait_for_live_detection = aiport.wait_for_detection_idle

    async def detect():
        with aiport._live_detection():
            detection_started.set()
            await release_detection.wait()

    frame = _jpeg()
    backfill = asyncio.create_task(worker._embed_retro_thumbnails([frame] * 5))
    detection = None
    try:
        await asyncio.wait_for(first_batch.wait(), timeout=5)
        detection = asyncio.create_task(detect())
        await asyncio.wait_for(detection_started.wait(), timeout=5)
        release_batch.set()
        await asyncio.sleep(0)
        assert embedder.batch_calls == [2]
        assert not backfill.done()
        await worker.submit(_live_image("new-event"))
        release_detection.set()
        await asyncio.wait_for(detection, timeout=5)
        assert embedder.batch_calls == [2]
        taken = worker._take_job()
        assert taken is not None and _event_of(taken[0]) == "new-event"
        assert len(await asyncio.wait_for(backfill, timeout=5)) == 5
        assert embedder.batch_calls == [2, 2, 1]
    finally:
        release_detection.set()
        backfill.cancel()
        if detection is not None:
            await asyncio.gather(detection, return_exceptions=True)
        await asyncio.gather(backfill, return_exceptions=True)


async def test_retroactive_batches_progress_under_sustained_live_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_module, "_MACOS_RETRO_FOREGROUND_WAIT_S", 0.005)
    config = _config(tmp_path)
    worker = _worker(config)
    worker._retro_embed_batch = 2
    aiport = AiPortService(config, expected_fingerprint="0" * 64)
    worker.wait_for_live_detection = aiport.wait_for_detection_idle

    with aiport._live_detection():
        vectors = await asyncio.wait_for(worker._embed_retro_thumbnails([_jpeg()] * 3), timeout=5)
    assert len(vectors) == 3


async def test_index_images_empty_or_all_pruned_still_posts_success(tmp_path: Path):
    worker, fetched, posted = _index_env(tmp_path, {})
    deliveries: list[float] = []
    worker.on_indexed_delivery = deliveries.append
    await worker._run_index_images(_job([], event="empty"))
    await worker._run_index_images(
        _job([{"imageId": "gone", "trackerId": 1, "objectType": "person"}], event="pruned")
    )
    job = _job([], event="no-images-key")
    job.payload.pop("images")
    await worker._run_index_images(job)

    assert not deliveries
    assert [p["eventId"] for _u, p in posted] == ["empty", "pruned", "no-images-key"]
    for _u, payload in posted:
        assert payload["status"] == "success"
        assert payload["thumbnailTags"] == []
    assert len(fetched) == 1


async def test_index_images_fallback_embedder_without_batch_method(tmp_path: Path):
    media = {
        "internal/aiprocessors/image/a": _jpeg(),
        "internal/aiprocessors/image/bad": b"not an image",
        "internal/aiprocessors/image/b": _jpeg((0, 200, 0)),
    }
    embedder = _CropOnlyEmbedder()
    worker, _fetched, posted = _index_env(tmp_path, media, embedder)
    images = [
        {"imageId": "a", "trackerId": 1, "objectType": "person", "keyMoment": 10},
        {"imageId": "bad", "trackerId": 2, "objectType": "person", "keyMoment": 20},
        {"imageId": "b", "trackerId": 3, "objectType": "vehicle", "keyMoment": 30},
    ]
    await worker._run_index_images(_job(images))
    tags = posted[0][1]["thumbnailTags"]
    assert [t["trackerID"] for t in tags] == [1, 3]
    assert tags[0]["imgEmbed"][0] == pytest.approx(0.8)
    assert embedder.crop_calls == 3


async def test_index_images_caps_objects_by_confidence(tmp_path: Path):
    media = {f"internal/aiprocessors/image/i{i}": _jpeg() for i in range(5)}
    worker, fetched, posted = _index_env(tmp_path, media, max_objects_per_event=2)
    images = [
        {"imageId": f"i{i}", "trackerId": i, "objectType": "person", "confidence": c}
        for i, c in enumerate([10, 95, 50, 80, 20])
    ]
    await worker._run_index_images(_job(images))
    assert sorted(t["trackerID"] for t in posted[0][1]["thumbnailTags"]) == [1, 3]
    assert len(fetched) == 2
    assert worker.status()["retroactiveImagesSkipped"] == 3


def test_protect_attribute_flattening():
    attrs = {
        "color": {"val": "white", "confidence": 90},
        "vehicleType": "pickup",
        "make": {"value": "Ford"},
        "colors": [{"val": "blue", "confidence": 0.8}, {"val": "green", "confidence": 0.2}],
        "faceMask": {"val": "no", "confidence": 99},
        "licensePlate": {"val": "XYZ987"},
        "zone": [1, 2],
        "lowConf": {"val": "red", "confidence": 99},
        "bodyColor": {"val": "black", "confidence": 12},
    }
    assert protect_attributes_to_tag_inputs(attrs) == {
        "color": "white",
        "vehicleType": "pickup",
        "make": "Ford",
        "colors": ["blue"],
    }
    assert protect_attributes_to_tag_inputs(None) == {}
    assert protect_attributes_to_tag_inputs(["red"]) == {}


# ---------------------------------------------------------------------------
# Batched CLIP embedding in ClipOnnxEmbedder
# ---------------------------------------------------------------------------


class _FakeVisionSession:
    def __init__(self) -> None:
        self.batches: list[tuple[int, ...]] = []

    def get_inputs(self):
        return [SimpleNamespace(name="pixel_values", shape=["batch", 3, 224, 224])]

    def get_outputs(self):
        return [SimpleNamespace(name="image_embeds")]

    def run(self, outputs, inputs):
        batch = inputs["pixel_values"]
        assert outputs == ["image_embeds"]
        assert batch.dtype == np.float32 and batch.shape[1:] == (3, 224, 224)
        self.batches.append(batch.shape)
        out = np.zeros((batch.shape[0], CLIP_DIM), dtype=np.float32)
        out[:, 0] = 3.0
        out[:, 1] = 4.0
        return [out]


def _ready_clip(tmp_path: Path) -> tuple[ClipOnnxEmbedder, _FakeVisionSession]:
    emb = ClipOnnxEmbedder(EmbeddingsConfig(model_dir=str(tmp_path / "clip")))
    sess = _FakeVisionSession()
    emb._vision_sess = sess
    emb._ready = True
    return emb, sess


def test_clip_encode_images_sync_batches_and_skips_corrupt(tmp_path: Path):
    emb, sess = _ready_clip(tmp_path)
    out = emb._encode_images_sync([_jpeg(), b"\x89PNG broken", _jpeg(size=(30, 300)), b""])
    assert sess.batches == [(2, 3, 224, 224)]  # one forward pass for both valid images
    assert out[1] is None and out[3] is None
    for vec in (out[0], out[2]):
        assert vec is not None and len(vec) == CLIP_DIM
        assert vec[0] == pytest.approx(0.6) and vec[1] == pytest.approx(0.8)


def test_clip_encode_images_sync_matches_single_crop_path(tmp_path: Path):
    emb, _sess = _ready_clip(tmp_path)
    img = _jpeg(size=(120, 80))
    [single] = emb._encode_image_crops_sync(img, [(0.0, 0.0, 1.0, 1.0)])
    [batched] = emb._encode_images_sync([img])
    assert batched == pytest.approx(single)


async def test_clip_embed_images_batch_chunks_large_batches(tmp_path: Path):
    emb, sess = _ready_clip(tmp_path)
    out = await emb.embed_images_batch([_jpeg()] * 20)
    assert [b[0] for b in sess.batches] == [16, 4]
    assert len(out) == 20 and all(v is not None for v in out)
    assert await emb.embed_images_batch([]) == []


async def test_clip_embedder_wired_into_index_images(tmp_path: Path):
    emb, sess = _ready_clip(tmp_path)
    media = {
        "internal/aiprocessors/image/a": _jpeg(),
        "internal/aiprocessors/image/b": b"corrupt",
        "internal/aiprocessors/image/c": _jpeg(),
    }
    worker, _f, posted = _index_env(tmp_path, media, emb)
    await worker._run_index_images(
        _job([{"imageId": k, "trackerId": i, "objectType": "person"} for i, k in enumerate("abc")])
    )
    one_image = (1, 3, 224, 224)
    assert sess.batches == ([one_image, one_image] if sys.platform == "darwin" else [(2, 3, 224, 224)])
    assert [t["trackerID"] for t in posted[0][1]["thumbnailTags"]] == [0, 2]


# ---------------------------------------------------------------------------
# Synthetic end-to-end loopback against a mock Protect media/callback host
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_e2e_multiple_images_loopback(tmp_path: Path):
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    from keystone.tls import (
        build_client_ssl_context,
        build_server_ssl_context,
        cert_fingerprint_sha256,
        ensure_device_certificate,
    )

    ctrl_cert, ctrl_key = ensure_device_certificate(tmp_path / "ctrl", "021122334455", "127.0.0.1")
    ctrl_ssl = build_server_ssl_context(ctrl_cert, ctrl_key)
    ctrl_fp = cert_fingerprint_sha256(
        x509.load_pem_x509_certificate(ctrl_cert.read_bytes()).public_bytes(
            serialization.Encoding.DER
        )
    )
    dev_cert, dev_key = ensure_device_certificate(tmp_path / "dev", "02AABBCCDDEE", "127.0.0.1")

    image_hits: list[str] = []
    received: list[dict[str, Any]] = []
    got_all = asyncio.Event()

    async def image(request: web.Request) -> web.Response:
        image_id = request.match_info["image_id"]
        image_hits.append(image_id)
        assert request.headers.get("x-ident") == "02AABBCCDDEE"
        if image_id.startswith("pruned"):
            return web.Response(status=404)
        return web.Response(body=_jpeg(), content_type="image/jpeg")

    async def recognize_anything(request: web.Request) -> web.Response:
        reader = await request.multipart()
        parts: dict[str, bytes] = {}
        while (part := await reader.next()) is not None:
            parts[part.name] = await part.read()
        assert set(parts) == {"ram"}
        received.append(json.loads(parts["ram"]))
        if len(received) == 2:
            got_all.set()
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_get("/internal/aiprocessors/image/{image_id}", image)
    app.router.add_post("/internal/aiprocessors/recognize-anything", recognize_anything)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    media_port = _free_port()
    await web.TCPSite(runner, "127.0.0.1", media_port, ssl_context=ctrl_ssl).start()

    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "127.0.0.1"
    cfg.controller.media_port = media_port
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.embeddings.retroactive_processing = True
    cfg.resolve_defaults()

    class _StoreE2E:
        mac = "02AABBCCDDEE"

    worker = WorkerService(
        cfg,
        _StoreE2E(),  # type: ignore[arg-type]
        _Vision(),  # type: ignore[arg-type]
        _BatchEmbedder(),
        RamTagVocabulary(),
        _Notifier(),  # type: ignore[arg-type]
        client_ssl_context=build_client_ssl_context(dev_cert, dev_key),
        media_fingerprint=ctrl_fp,
    )
    ctrl = _control(cfg, worker)
    await worker.start()
    try:
        assert ctrl.get_info()["featureFlags"]["supportRetroactiveProcessing"]["enabled"] is True
        q = await ctrl._dispatch_command("getTaskQueueInfo", {})
        budget = PROTECT_RETRO_BUDGET_PER_PROCESSOR - q["UI_TASK_NUM"]
        assert budget == cfg.embeddings.retroactive_max_queued

        payloads = [
            {
                "resUrl": "/internal/aiprocessors/recognize-anything",
                "ramType": "multipleImages",
                "format": "jpeg",
                "camera": "cam_drive",
                "event": "hist_evt_1",
                "channel": 0,
                "start": 1_700_000_000_000,
                "end": 1_700_000_008_000,
                "type": "rotating",
                "images": [
                    {
                        "reqUrl": "/internal/aiprocessors/image/crop-vehicle",
                        "imageId": "crop-vehicle",
                        "keyMoment": 1_700_000_003_000,
                        "confidence": 92,
                        "objectType": "vehicle",
                        "attributes": {"color": {"val": "white", "confidence": 90}},
                        "trackerId": 7,
                    },
                    {
                        "reqUrl": "/internal/aiprocessors/image/pruned-person",
                        "imageId": "pruned-person",
                        "keyMoment": 1_700_000_004_000,
                        "confidence": 80,
                        "objectType": "person",
                        "attributes": {},
                        "trackerId": 8,
                    },
                ],
            },
            {
                "resUrl": "/internal/aiprocessors/recognize-anything",
                "ramType": "multipleImages",
                "format": "jpeg",
                "camera": "cam_drive",
                "event": "hist_evt_2",
                "channel": 0,
                "start": 1_700_000_100_000,
                "end": 1_700_000_101_000,
                "type": "rotating",
                "images": [
                    {
                        "reqUrl": "/internal/aiprocessors/image/pruned-only",
                        "imageId": "pruned-only",
                        "keyMoment": 1_700_000_100_500,
                        "confidence": 70,
                        "objectType": "person",
                        "trackerId": 9,
                    }
                ],
            },
        ]
        for body in payloads[:budget]:
            resp = await ctrl._dispatch_command("recognizeKeyFrames", body)
            assert resp == {"status": "queued", "operation": "indexImages"}

        await asyncio.wait_for(got_all.wait(), timeout=15)
        # Counters update right after the callback returns; let the worker loop finish.
        for _ in range(200):
            if worker.status()["retroactiveCompleted"] == 2:
                break
            await asyncio.sleep(0.01)
    finally:
        await worker.stop()
        await runner.cleanup()

    by_event = {r["eventId"]: r for r in received}
    first = by_event["hist_evt_1"]
    assert first["cameraId"] == "cam_drive"
    assert first["status"] == "success"
    assert first["description"] == ""
    assert first["keyMomentsTags"] == []
    assert len(first["thumbnailTags"]) == 1
    thumb = first["thumbnailTags"][0]
    assert thumb["trackerID"] == 7
    assert thumb["keyMomentMs"] == 1_700_000_003_000
    assert len(thumb["imgEmbed"]) == CLIP_DIM
    assert {"vehicle", "white"} <= {t["tag"] for t in thumb["tags"]}
    for key in ("inferBoxMs", "inferTagMs", "inferTxtMs", "preProcessMs", "timeElapsedMs"):
        assert isinstance(first[key], int)

    # Every thumbnail pruned: Protect still gets its success callback and closes the task.
    second = by_event["hist_evt_2"]
    assert second["status"] == "success"
    assert second["thumbnailTags"] == []

    assert sorted(image_hits) == ["crop-vehicle", "pruned-only", "pruned-person"]
    st = worker.status()
    assert st["retroactiveCompleted"] == 2
    assert st["retroactiveFailed"] == 0
    assert st["retroactiveImagesIndexed"] == 1
    assert st["retroactiveImagesSkipped"] == 2
