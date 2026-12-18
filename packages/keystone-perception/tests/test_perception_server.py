import asyncio
import base64
import threading
from io import BytesIO

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone_perception import BoundingBox, PerceptionService
from keystone_perception import pipeline as pipeline_module
from keystone_perception import server as server_module
from keystone_perception.server import ServerSettings, build_service, create_app, main
from keystone_perception.types import ENGINE_VERSION, PerceptionRequest
from keystone_perception.vlm import VisionResult


def _jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (320, 180), (90, 90, 90)).save(buf, format="JPEG")
    return buf.getvalue()


class FakeVision:
    def __init__(self, result: VisionResult | Exception) -> None:
        self.result = result
        self.calls: list[dict] = []
        self.closed = False

    async def describe(self, images, **kwargs):
        self.calls.append({"images": images, **kwargs})
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    async def close(self):
        self.closed = True


class FakeDetector:
    def __init__(self) -> None:
        self.frames = 0
        self.closed = False

    async def detect(self, frames):
        self.frames += len(frames)
        return [[BoundingBox("person", 0.4, 0.3, 0.5, 0.9, 0.9, track_id=1)] for _ in frames]

    async def close(self):
        self.closed = True


async def _still(request: web.Request) -> web.Response:
    return web.Response(body=_jpeg(), content_type="image/jpeg")


def _request(**overrides) -> dict:
    frame = base64.b64encode(_jpeg()).decode("ascii")
    return {
        "schema_version": "1",
        "mode": "full",
        "frames": [{"id": f"f{i}", "timestamp_ms": i * 500, "image_base64": frame} for i in range(2)],
        "trigger_labels": ["person"],
        "options": {"detector": "workers_ai_detr"},
        **overrides,
    }


@pytest.fixture
async def served():
    detector = FakeDetector()
    built: list[FakeDetector] = []

    def make_detector():
        built.append(detector)
        return detector

    vision = FakeVision(VisionResult(
        description="A person in a red jacket walks to the door.", tags=["person"], subjects=["person"],
        headline="Person walks to the door", evidence_frame=2,
    ))
    service = PerceptionService(vision, detectors={"workers_ai_detr": make_detector})
    settings = ServerSettings(provider="workers-ai", model="@cf/google/gemma-4-26b-a4b-it")
    client = TestClient(TestServer(create_app(service, settings)))
    await client.start_server()
    try:
        yield client, vision, detector, built
    finally:
        await client.close()
    assert vision.closed and all(d.closed for d in built)


async def test_healthz_reports_engine_and_adapters(served):
    client, *_ = served
    resp = await client.get("/healthz")
    assert resp.status == 200
    assert await resp.json() == {
        "ok": True,
        "engine_version": ENGINE_VERSION,
        "provider": "workers-ai",
        "model": "@cf/google/gemma-4-26b-a4b-it",
        "available_detectors": ["none", "motion_diff", "workers_ai_detr"],
        "available_embedders": ["none"],
        "preloaded": {"detectors": [], "embedders": []},
    }


async def test_analyze_runs_the_requested_detector_and_returns_a_result(served):
    client, vision, detector, built = served
    for _ in range(2):
        resp = await client.post("/v1/analyze", json=_request())
        assert resp.status == 200, await resp.text()
    body = await resp.json()
    assert len(built) == 1 and detector.frames == 4  # built once, reused
    assert body["schema_version"] == "1" and body["engine_version"] == ENGINE_VERSION
    assert body["headline"] == "Person walks to the door" and body["evidence_frame_id"] == "f1"
    assert body["primary_subject"]["kind"] == "person" and len(body["detections"]) == 2
    assert vision.calls[0]["mode"] == "full" and vision.calls[0]["redact_pii"] is False
    assert set(body["timings_ms"]) >= {"fetch", "detect", "vision", "total"}


async def test_analyze_fetches_media_urls(served):
    client, vision, *_ = served
    media = web.Application()
    media.router.add_get("/still.jpg", _still)
    async with TestServer(media) as media_server:
        url = str(media_server.make_url("/still.jpg"))
        resp = await client.post("/v1/analyze", json=_request(
            frames=[{"id": "m1", "timestamp_ms": 0, "media_url": url}], options={"detector": "none"},
        ))
    assert resp.status == 200, await resp.text()
    assert vision.calls[0]["images"] == [_jpeg()]


async def test_oversized_media_is_rejected(served, monkeypatch):
    client, *_ = served
    monkeypatch.setattr(pipeline_module, "MAX_MEDIA_BYTES", 100)
    media = web.Application()
    media.router.add_get("/big.jpg", _still)
    async with TestServer(media) as media_server:
        resp = await client.post("/v1/analyze", json=_request(
            frames=[{"id": "m1", "timestamp_ms": 0, "media_url": str(media_server.make_url("/big.jpg"))}],
        ))
    assert resp.status == 400 and "exceeds 100 bytes" in (await resp.json())["error"]


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (_request(options={"detector": "yolox"}), "detector 'yolox' is not available"),
        (_request(options={"embedder": "clip"}), "embedder 'clip' is not available"),
        (_request(schema_version="2"), "Unsupported schema_version"),
        (_request(mode="slow"), "mode must be one of"),
        (_request(frames=[]), "at least one frame"),
        (_request(frames=[{"timestamp_ms": 0}]), "Invalid perception request"),
        ([1, 2], "JSON object"),
    ],
)
async def test_bad_requests_get_400(served, body, error):
    client, *_ = served
    resp = await client.post("/v1/analyze", json=body)
    assert resp.status == 400 and error in (await resp.json())["error"]


async def test_non_json_body_gets_400(served):
    client, *_ = served
    resp = await client.post("/v1/analyze", data=b"not json")
    assert resp.status == 400


async def test_invalid_image_bytes_get_400():
    class Transport:
        async def generate(self, system_prompt, user_prompt, images, *, schema, max_tokens):
            return '{"description":"ok"}'

    from keystone_perception.config import VisionConfig
    from keystone_perception.vlm import VisionClient

    service = PerceptionService(VisionClient(VisionConfig(provider="workers-ai", model="m"), transport=Transport()))
    bad_b64 = base64.b64encode(b"not a jpeg image").decode("ascii")
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as client:
        resp = await client.post("/v1/analyze", json=_request(
            frames=[{"id": "f1", "timestamp_ms": 0, "image_base64": bad_b64}],
            options={"detector": "none"},
        ))
        assert resp.status == 400


async def test_model_failures_get_502():
    service = PerceptionService(FakeVision(RuntimeError("Workers AI HTTP 500: boom")))
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as client:
        resp = await client.post("/v1/analyze", json=_request(options={}))
        assert resp.status == 502 and "boom" in (await resp.json())["error"]


async def test_broken_local_model_still_describes_the_frames():
    class BrokenDetector(FakeDetector):
        async def detect(self, frames):
            raise Exception("NchwcConv: unexpected weight layout")  # noqa: TRY002 - ONNX Runtime's base

    vision = FakeVision(VisionResult(
        description="A brown UPS truck drives past.", tags=["truck"], subjects=["vehicle"], evidence_frame=1,
    ))
    fetches = []

    async def still(request):
        fetches.append(request.path)
        return await _still(request)

    media = web.Application()
    media.router.add_get("/still.jpg", still)
    service = PerceptionService(vision, detectors={"yolox": BrokenDetector})
    async with (
        TestServer(media) as media_server,
        TestClient(TestServer(create_app(service, ServerSettings()))) as client,
    ):
        resp = await client.post("/v1/analyze", json=_request(
            frames=[{"id": "m1", "timestamp_ms": 0, "media_url": str(media_server.make_url("/still.jpg"))}],
            trigger_labels=["vehicle"], options={"detector": "yolox"},
        ))
        body = await resp.json()
        assert resp.status == 200 and resp.headers["X-Perception-Degraded"] == "detector"
        assert body["caption"] == "A brown UPS truck drives past." and body["degraded"] == ["detector"]
        # The retry describes the frames already fetched; a signed URL may not serve them twice.
        assert len(vision.calls) == 1 and vision.calls[0]["images"] == [_jpeg()] and fetches == ["/still.jpg"]


@pytest.mark.parametrize("error", [
    Exception("CLIP graph cannot run here"),  # ONNX Runtime's base
    ValueError("Embedding contains non-finite values"),
])
async def test_broken_embedder_still_describes_the_frames(error):
    class AnimalDetector(FakeDetector):
        async def detect(self, frames):
            return [[BoundingBox("animal", 0.4, 0.5, 0.5, 0.6, 0.9, track_id=1)] for _ in frames]

    class BrokenEmbedder:
        async def embed_texts(self, texts):
            raise error

    vision = FakeVision(VisionResult(description="A fox crosses the lawn.", subjects=["animal"], evidence_frame=1))
    service = PerceptionService(vision, detectors={"yolox": AnimalDetector}, embedders={"clip": BrokenEmbedder})
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as client:
        resp = await client.post("/v1/analyze", json=_request(
            trigger_labels=["animal"], options={"detector": "yolox", "embedder": "clip"},
        ))
        assert resp.status == 200 and resp.headers["X-Perception-Degraded"] == "detector,embedder"
        assert len(vision.calls) == 1


async def test_unexpected_failures_name_the_error_class_and_never_repeat_the_vision_call():
    class Corrupt(Exception):
        pass

    # A failure after inference, such as an unparseable reply, is not a broken local model.
    vision = FakeVision(Corrupt("camera 192.0.2.7 frame"))
    service = PerceptionService(vision, detectors={"yolox": FakeDetector})
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as client:
        resp = await client.post("/v1/analyze", json=_request(options={"detector": "yolox"}))
        assert resp.status == 500
        assert (await resp.json())["error"] == "Perception analysis failed: Corrupt"
        assert len(vision.calls) == 1


def test_settings_from_environment():
    settings = ServerSettings.from_env({
        "PERCEPTION_VLM_PROVIDER": "Workers-AI",
        "CLOUDFLARE_ACCOUNT_ID": "acct",
        "PERCEPTION_CF_API_TOKEN": "cf-token",
        "CLOUDFLARE_API_TOKEN": "ignored",
        "PERCEPTION_DETR_BASE_URL": " http://detect.internal/ai/run ",
    })
    vision = settings.vision_config()
    assert vision.provider == "workers-ai" and vision.model == "@cf/google/gemma-4-26b-a4b-it"
    assert vision.base_url == "https://api.cloudflare.com/client/v4/accounts/acct/ai/run"
    assert vision.api_key == "cf-token" and settings.detr_base_url == "http://detect.internal/ai/run"

    gemini = ServerSettings.from_env({"PERCEPTION_VLM_PROVIDER": "gemini", "GEMINI_API_KEY": "g"}).vision_config()
    assert gemini.model == "gemini-2.5-flash-lite" and gemini.api_key == "g"
    assert gemini.base_url == "https://generativelanguage.googleapis.com/v1beta"

    assert ServerSettings.from_env({}).vision_config().provider == "ollama"
    with pytest.raises(ValueError, match="PERCEPTION_VLM_MODEL"):
        ServerSettings.from_env({"PERCEPTION_VLM_PROVIDER": "openai"}).vision_config()


def test_build_service_offers_configured_adapters(monkeypatch, tmp_path):
    vision = FakeVision(VisionResult(description="x"))
    bare = build_service(ServerSettings(), vision_client=vision)
    assert bare.available_detectors == ["none", "motion_diff"] and bare.available_embedders == ["none"]

    seen = []

    def local_models(model_dir):
        seen.append(model_dir)
        return {"detectors": {"yolox": FakeDetector}, "embedders": {"clip": object}}

    settings = ServerSettings(cf_account_id="acct", embed_model="@cf/e", model_dir=str(tmp_path))
    monkeypatch.setattr(server_module, "onnx_available", lambda: False)
    without_onnx = build_service(settings, vision_client=vision, local_models=[local_models])
    assert without_onnx.available_detectors == ["none", "motion_diff", "workers_ai_detr"]
    assert without_onnx.available_embedders == ["none", "workers_ai"] and not seen

    monkeypatch.setattr(server_module, "onnx_available", lambda: True)
    full = build_service(settings, vision_client=vision, local_models=[local_models])
    assert full.available_detectors == ["none", "motion_diff", "workers_ai_detr", "yolox"]
    assert full.available_embedders == ["none", "workers_ai", "clip"] and seen == [tmp_path]


def test_cli_overrides_environment(monkeypatch):
    started = {}
    monkeypatch.setenv("PERCEPTION_VLM_PROVIDER", "gemini")
    monkeypatch.setenv("PERCEPTION_VLM_API_KEY", "k")
    monkeypatch.setattr(server_module.web, "run_app", lambda app, **kw: started.update(kw, app=app))
    main(["--port", "9999", "--model", "gemini-x", "--preload", "clip", "--cache-dir", "cache"])
    assert started["host"] == "127.0.0.1" and started["port"] == 9999
    settings = started["app"][server_module.SETTINGS]
    assert settings.provider == "gemini" and settings.model == "gemini-x"
    assert settings.preload == "clip" and settings.cache_dir == "cache"


async def test_warm_defaults_validation_and_health(served):
    client, _, detector, built = served
    first, second = await asyncio.gather(client.post("/v1/warm"), client.post("/v1/warm", json={}))
    for response in (first, second):
        assert response.status == 200
        body = await response.json()
        assert body.pop("timings_ms")["workers_ai_detr"] >= 0
        assert body == {"ok": True, "cache_dir": None, "warmed_detectors": ["workers_ai_detr"], "warmed_embedders": []}
    health = await (await client.get("/healthz")).json()
    assert health["preloaded"] == {"detectors": ["workers_ai_detr"], "embedders": []}
    assert detector.frames == 1 and built == [detector]
    for invalid in ([], {"detectors": "bad"}, {"embedders": [1]}, {"detectors": ["none"]}, {"other": []}):
        assert (await client.post("/v1/warm", json=invalid)).status == 400
    assert (await client.post("/v1/warm", data=b"{")).status == 400


async def test_preload_and_analysis_share_first_load(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    class SlowDetector(FakeDetector):
        async def detect(self, frames):
            if not started.is_set():
                assert Image.open(BytesIO(frames[0])).size == (64, 64)
                started.set()
                await release.wait()
            else:
                assert release.is_set()
            return await super().detect(frames)

    built = []

    def factory():
        built.append(SlowDetector())
        return built[-1]

    vision = FakeVision(VisionResult(description="A person.", subjects=["person"]))
    service = PerceptionService(vision, detectors={"workers_ai_detr": factory, "unused": FakeDetector})
    settings = ServerSettings(preload="workers_ai_detr", cache_dir=str(tmp_path))
    async with TestClient(TestServer(create_app(service, settings))) as client:
        await asyncio.wait_for(started.wait(), 2)
        analysis = asyncio.ensure_future(client.post("/v1/analyze", json=_request()))
        health = await (await client.get("/healthz")).json()
        assert health["preloaded"]["detectors"] == []
        release.set()
        assert (await analysis).status == 200
        warmed = await (await client.post("/v1/warm")).json()
        assert warmed["warmed_detectors"] == ["workers_ai_detr"] and warmed["cache_dir"] == str(tmp_path)
        assert len(built) == 1 and built[0].frames == 3


async def test_cancel_preload_on_shutdown():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    class Blocked:
        async def embed_texts(self, prompts):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

    service = PerceptionService(FakeVision(VisionResult("x")), embedders={"clip": Blocked})
    async with TestClient(TestServer(create_app(service, ServerSettings(preload="clip")))):
        await asyncio.wait_for(started.wait(), 2)
    assert cancelled.is_set()


def test_embedding_proxy_and_threshold_overrides(monkeypatch):
    env = {"PERCEPTION_VLM_PROVIDER": "workers-ai", "PERCEPTION_VLM_BASE_URL": "https://example.org/run",
           "PERCEPTION_EMBED_MODEL": "@cf/google/embeddinggemma-2", "PERCEPTION_WILDLIFE_MIN_SCORE": "0.1",
           "PERCEPTION_WILDLIFE_MIN_BG_MARGIN": "0", "PERCEPTION_WILDLIFE_MIN_SPECIES_MARGIN": "0.01"}
    settings = ServerSettings.from_env(env)
    assert settings.resolved_embed_base_url() == settings.base_url
    service = build_service(settings, vision_client=FakeVision(VisionResult("x")))
    assert "workers_ai" in service.available_embedders
    cfg = service.config.wildlife
    assert (cfg.min_score, cfg.min_background_margin, cfg.min_species_margin) == (0.1, 0, 0.01)
    assert ServerSettings.from_env(dict(env, PERCEPTION_EMBED_BASE_URL="explicit")).resolved_embed_base_url() == "explicit"
    assert not ServerSettings.from_env(dict(env, PERCEPTION_VLM_PROVIDER="ollama")).resolved_embed_base_url()

    # CLI --provider and --base-url overrides must propagate to resolved_embed_base_url().
    started = {}
    monkeypatch.setenv("PERCEPTION_EMBED_MODEL", "@cf/google/embeddinggemma-2")
    monkeypatch.delenv("PERCEPTION_EMBED_BASE_URL", raising=False)
    monkeypatch.delenv("PERCEPTION_VLM_PROVIDER", raising=False)
    monkeypatch.delenv("PERCEPTION_VLM_BASE_URL", raising=False)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("PERCEPTION_CF_ACCOUNT_ID", raising=False)
    monkeypatch.setattr(server_module.web, "run_app", lambda app, **kw: started.update(kw, app=app))
    main(["--provider", "workers-ai", "--base-url", "http://proxy.local/ai/run"])
    cli_service = started["app"][server_module.SERVICE]
    assert "workers_ai" in cli_service.available_embedders
    assert cli_service._adapter("embedder", "workers_ai").embedder._model.url == (
        "http://proxy.local/ai/run/@cf/google/embeddinggemma-2"
    )


async def test_explicit_embedder_warm_retries_failed_load(tmp_path):
    class RetryEmbedder:
        calls = 0

        async def embed_texts(self, texts):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("offline")
            return [[0, 1]] * len(texts)

    settings = ServerSettings.from_env({"PERCEPTION_CACHE_DIR": str(tmp_path)})
    embedder = RetryEmbedder()
    service = PerceptionService(FakeVision(VisionResult("x")), detectors={"unused": FakeDetector},
                                embedders={"test": lambda: embedder})
    async with TestClient(TestServer(create_app(service, settings))) as client:
        body = {"embedders": ["test", "test"]}
        assert (await client.post("/v1/warm", json=body)).status == 502
        assert not service.preloaded["embedders"]
        result = await (await client.post("/v1/warm", json=body)).json()
        assert result["warmed_detectors"] == [] and result["warmed_embedders"] == ["test"]
        assert service.preloaded["embedders"] == ["test"] and embedder.calls == 2


# --- Inference concurrency --------------------------------------------------------------------

class ThreadedDetector:
    """Detection in a worker thread that, like ONNX Runtime, cannot be interrupted once it starts."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.started = 0
        self.finished = 0
        self.running = 0
        self.peak = 0

    def _work(self, n: int) -> list[list[BoundingBox]]:
        with self.lock:
            self.started += 1
            self.running += 1
            self.peak = max(self.peak, self.running)
        self.release.wait(5)
        with self.lock:
            self.running -= 1
            self.finished += 1
        return [[] for _ in range(n)]

    async def detect(self, frames):
        return await asyncio.to_thread(self._work, len(frames))


async def _until(condition, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not condition():
        assert loop.time() < deadline, "timed out"
        await asyncio.sleep(0.005)


def _analysis(service: PerceptionService) -> asyncio.Task:
    req = PerceptionRequest.from_dict({**_request(), "options": {"detector": "yolox"}})
    return asyncio.create_task(service.analyze(req))


@pytest.mark.parametrize(("limit", "peak"), [(0, 2), (1, 1)])
async def test_concurrent_analyses_share_the_inference_limit(limit, peak):
    detector = ThreadedDetector()
    service = PerceptionService(
        FakeVision(VisionResult("x")), detectors={"yolox": lambda: detector}, max_concurrent_analyses=limit
    )
    service._adapter("detector", "yolox").ready = True  # skip the serialized first load
    tasks = [_analysis(service), _analysis(service)]
    await _until(lambda: detector.started == peak)
    await asyncio.sleep(0.05)
    assert detector.started == peak
    detector.release.set()
    await asyncio.gather(*tasks)
    assert detector.started == 2 and detector.peak == peak


async def test_a_cancelled_request_holds_its_slot_until_its_inference_thread_finishes():
    detector = ThreadedDetector()
    service = PerceptionService(
        FakeVision(VisionResult("x")), detectors={"yolox": lambda: detector}, max_concurrent_analyses=1
    )
    first = _analysis(service)
    await _until(lambda: detector.started == 1)
    first.cancel()  # the client gave up mid-inference
    with pytest.raises(asyncio.CancelledError):
        await first
    second = _analysis(service)
    await asyncio.sleep(0.05)
    assert detector.started == 1 and detector.running == 1  # the abandoned thread still owns the slot
    detector.release.set()
    await second
    assert detector.started == detector.finished == 2 and detector.peak == 1


async def test_a_failed_call_frees_its_slot():
    class Failing:
        async def detect(self, frames):
            raise RuntimeError("model crashed")

    service = PerceptionService(
        FakeVision(VisionResult("x")), detectors={"yolox": Failing}, max_concurrent_analyses=1
    )
    for _ in range(2):
        with pytest.raises(RuntimeError, match="model crashed"):
            await _analysis(service)


async def test_motion_diff_shares_the_service_inference_slots(monkeypatch):
    detector = ThreadedDetector()
    motion_started = threading.Event()
    real_detect_sync = pipeline_module.MotionDiffDetector.detect_sync

    def tracked_motion_diff(self, frames):
        motion_started.set()
        return real_detect_sync(self, frames)

    monkeypatch.setattr(pipeline_module.MotionDiffDetector, "detect_sync", tracked_motion_diff)
    service = PerceptionService(
        FakeVision(VisionResult("x")), detectors={"yolox": lambda: detector}, max_concurrent_analyses=1
    )
    service._adapter("detector", "yolox").ready = True
    yolox_task = _analysis(service)
    await _until(lambda: detector.started == 1)

    motion_req = PerceptionRequest.from_dict({**_request(), "options": {"detector": "motion_diff"}})
    motion_task = asyncio.create_task(service.analyze(motion_req))
    await asyncio.sleep(0.05)
    assert not motion_started.is_set()
    detector.release.set()
    await asyncio.gather(yolox_task, motion_task)
    assert motion_started.is_set()


async def test_close_drains_abandoned_inference_before_closing_adapter():
    events: list[str] = []

    class ClosingThreadedDetector(ThreadedDetector):
        def _work(self, n: int) -> list[list[BoundingBox]]:
            out = super()._work(n)
            events.append("finished")
            return out

        async def close(self) -> None:
            events.append("closed")

    detector = ClosingThreadedDetector()
    service = PerceptionService(
        FakeVision(VisionResult("x")), detectors={"yolox": lambda: detector}, max_concurrent_analyses=1
    )
    first = _analysis(service)
    await _until(lambda: detector.started == 1)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    closing = asyncio.create_task(service.close())
    await asyncio.sleep(0.05)
    assert events == []
    detector.release.set()
    await closing
    assert events == ["finished", "closed"]


async def test_cancelling_cold_load_still_serializes_follow_up_detect():
    detector = ThreadedDetector()
    service = PerceptionService(
        FakeVision(VisionResult("x")), detectors={"yolox": lambda: detector}, max_concurrent_analyses=0
    )
    first = _analysis(service)
    await _until(lambda: detector.started == 1)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    second = _analysis(service)
    await asyncio.sleep(0.05)
    assert detector.started == 1 and detector.running == 1
    detector.release.set()
    await second
    assert detector.started == detector.finished == 2 and detector.peak == 1


def test_concurrency_and_tiling_settings_from_environment():
    settings = ServerSettings.from_env({"PERCEPTION_MAX_CONCURRENT_ANALYSES": "2", "PERCEPTION_TILE_MAX_FRAMES": "0"})
    assert settings.max_concurrent_analyses == 2 and settings.tile_max_frames == 0
    service = build_service(settings, vision_client=FakeVision(VisionResult("x")))
    assert service.max_concurrent_analyses == 2 and service.config.detector.tile_max_frames == 0

    defaults = ServerSettings.from_env({})
    assert defaults.max_concurrent_analyses == 0 and defaults.tile_max_frames == 2
    for name in ("PERCEPTION_MAX_CONCURRENT_ANALYSES", "PERCEPTION_TILE_MAX_FRAMES"):
        for bad in ("-1", "two", "1.5"):
            with pytest.raises(ValueError, match=name):
                ServerSettings.from_env({name: bad})
