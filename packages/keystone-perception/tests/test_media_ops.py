import asyncio
import base64
import io
import shutil
import subprocess
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone_perception import BoundingBox, PerceptionService, media_ops
from keystone_perception.server import ServerSettings, create_app
from keystone_perception.vlm import VisionClient, VisionConfig


def jpeg():
    output = io.BytesIO()
    Image.new("RGB", (320, 160)).save(output, "JPEG")
    return output.getvalue()


IMAGE = base64.b64encode(jpeg()).decode()
VIDEO = {"video_base64": "YQ==", "timestamp_sec": 0}
PERSON = BoundingBox("person", 0.25, 0.25, 0.75, 0.75, 0.9)
HINT = {"x": 0, "y": 0, "w": 0.25, "h": 0.25}


@pytest.fixture
async def client():
    detector = AsyncMock()
    detector.detect.side_effect = lambda frames: [[PERSON] for _ in frames]
    vision = VisionClient(VisionConfig())
    service = PerceptionService(vision, detectors={"yolox": Mock(return_value=detector)})
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as http:
        yield http, detector, vision


async def test_diff(client):
    http, detector, _ = client
    body = {"current_image_base64": IMAGE}
    first = await (await http.post("/v1/detect-diff", json=body)).json()
    assert first["active_subjects"][0]["kind"] == "person"
    assert first["static_subjects"] == [] and first["duration_ms"] >= 0
    body["baseline_image_base64"] = IMAGE
    result = await (await http.post("/v1/detect-diff", json=body)).json()
    assert result["static_subjects"] == first["active_subjects"]
    detector.detect.assert_awaited_with([jpeg(), jpeg()])


@pytest.mark.parametrize(
    "path,body",
    [
        ("detect-diff", {}),
        ("detect-diff", {"current_image_base64": "YQ=="}),
        ("detect-diff", {"current_image_base64": IMAGE, "iou_threshold": 0.96}),
        (
            "detect-diff",
            {"current_image_base64": IMAGE, "baseline_media_url": "http://media.internal.example/"},
        ),
        ("detect-diff", {"current_media_url": "http://media.internal@example.com/"}),
        ("extract-frame", {**VIDEO, "media_url": "file:///clip"}),
        ("extract-frame", {**VIDEO, "timestamp_sec": 601}),
        ("extract-frame", {**VIDEO, "max_width": 160.1}),
        ("extract-frame", {**VIDEO, "crop_padding": 0.51}),
        ("extract-frame", {**VIDEO, "subject_kind": []}),
        ("extract-frame", {**VIDEO, "return_subject_crop": 1}),
        ("extract-frame", {**VIDEO, "hint_box": {**HINT, "h": 0}}),
    ],
)
async def test_invalid_media(client, path, body):
    assert (await client[0].post("/v1/" + path, json=body)).status == 400


@pytest.mark.parametrize("limit", [media_ops.IMAGE_LIMIT, media_ops.VIDEO_LIMIT])
def test_limit(limit):
    with pytest.raises(ValueError):
        media_ops.decode_media(base64.b64encode(bytes(limit + 1)).decode(), limit)


async def test_internal_url():
    session = Mock()
    response = AsyncMock()
    session.get.return_value = response
    response.__aenter__.return_value.status = 302
    url = "http://media.internal/video"
    with pytest.raises(media_ops.web.HTTPBadGateway):
        await media_ops.read_media(session, {"media_url": url}, "", 32)
    session.get.assert_called_once_with(url, allow_redirects=False)


@pytest.mark.parametrize(
    "kind,expected", [("person", (240, 120)), ("package", (100, 50)), (None, (100, 50))]
)
async def test_crop(client, monkeypatch, kind, expected):
    run = AsyncMock(return_value=(0, jpeg()))
    monkeypatch.setattr(media_ops, "run_process", run)
    body = {**VIDEO, "hint_box": HINT, "return_subject_crop": True, "crop_padding": 0.25}
    if kind:
        body["subject_kind"] = kind
    result = await (await client[0].post("/v1/extract-frame", json=body)).json()
    args = run.await_args.args[0]
    assert args[args.index("-protocol_whitelist") + 1] == "file"
    assert ("thumbnail_region" in result) == bool(kind)
    assert result.get("thumbnail_region") == (
        {"x": 0.25, "y": 0.25, "w": 0.5, "h": 0.5} if kind == "person" else None
    )
    assert result["image_base64"] == IMAGE
    assert (result["subject_crop_width"], result["subject_crop_height"]) == expected
    with Image.open(io.BytesIO(base64.b64decode(result["subject_crop_base64"]))) as crop:
        assert crop.size == expected and crop.format == "JPEG"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_real_clip(client, tmp_path):
    path = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=320x160:duration=1",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
    )
    body = {
        "timestamp_sec": 0.1,
        "video_base64": base64.b64encode(path.read_bytes()).decode(),
        "max_width": 160,
    }
    result = await (await client[0].post("/v1/extract-frame", json=body)).json()
    assert (result["width"], result["height"]) == (160, 80)
    assert "subject_crop_base64" not in result and "thumbnail_region" not in result


@pytest.mark.parametrize(
    "override",
    [
        {"prompt": ""},
        {"prompt": " "},
        {"prompt": "a" * 32001},
        {"prompt": 42},
        {"images": [{}] * 13},
        {"images": {}},
        {"images": [{"image_base64": "!"}]},
        {"images": [{"image_base64": IMAGE, "label": 2}]},
        {"schema": []},
        {"schema": None},
        {"max_tokens": 63},
        {"max_tokens": 8193},
        {"max_tokens": 64.5},
        {"temperature": True},
        {"temperature": 2.01},
        {"system_prompt": None},
        {"schema_name": 1},
    ],
)
async def test_invalid_json(client, override):
    assert (await client[0].post("/v1/vlm/json", json={"prompt": "test", **override})).status == 400


@pytest.mark.parametrize(
    "provider", ["ollama", "openai", "openai-compatible", "anthropic", "gemini", "workers-ai"]
)
async def test_json_providers(client, provider):
    http, _, vision = client
    vision.config.provider = provider
    vision.config.model = "gemma-test"
    vision.config.base_url = "https://example.com/v1"
    vision._api_key = "test"
    answer = '<think>thinking</think>\n```json\n{"ok":true}\n```'
    data = {
        "ollama": {"message": {"content": answer}, "prompt_eval_count": 5, "eval_count": 3},
        "anthropic": {
            "content": [{"type": "text", "text": answer}],
            "usage": {"input_tokens": 5, "output_tokens": 3},
        },
        "gemini": {
            "candidates": [{"content": {"parts": [{"text": answer}]}}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3},
        },
        "workers-ai": {
            "result": {"response": answer, "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
        },
    }.get(
        provider,
        {
            "choices": [{"message": {"content": answer}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        },
    )
    post = AsyncMock(return_value=data)
    vision._post_json = vision._post_openai = post
    body = {
        "prompt": "check",
        "schema": {"type": "object"},
        "images": [{"image_base64": IMAGE, "label": "Before"}],
        "temperature": 0.3,
        "max_tokens": 333,
    }
    result = await (await http.post("/v1/vlm/json", json=body)).json()
    assert result.pop("duration_ms") >= 0
    assert result == {
        "data": {"ok": True},
        "model": vision.config.model,
        "provider": provider,
        "usage": {"input_tokens": 5, "output_tokens": 3},
    }
    payload = post.await_args.args[1 if provider.startswith("openai") else 2]
    assert "Image 1: Before" in str(payload)
    settings = payload.get("options", payload.get("generationConfig", payload))
    assert settings["temperature"] == 0.3 and 333 in settings.values()
    if provider.startswith("openai"):
        assert payload["response_format"]["json_schema"]["name"] == "daymark_response"
    if provider == "ollama":
        assert payload["format"] == body["schema"]

    del body["schema"]
    assert (await http.post("/v1/vlm/json", json=body)).status == 200
    payload = post.await_args.args[1 if provider.startswith("openai") else 2]
    if provider == "ollama":
        assert payload["format"] == "json"
    elif provider == "gemini":
        assert payload["generationConfig"]["responseMimeType"] == "application/json"
        assert "responseJsonSchema" not in payload["generationConfig"]
    else:
        assert "response_format" not in payload


@pytest.mark.parametrize("failure", [RuntimeError("private"), {"message": {"content": "bad"}}])
async def test_upstream(client, failure):
    http, _, vision = client
    vision._post_json = AsyncMock(side_effect=[failure])
    response = await http.post("/v1/vlm/json", json={"prompt": "check"})
    assert response.status == 502 and "private" not in await response.text()


async def test_unconfigured_models(client):
    http, _, vision = client
    vision.config.provider = "workers-ai"
    assert (await http.post("/v1/vlm/json", json={"prompt": "count"})).status == 503
    service = PerceptionService(vision)
    async with TestClient(TestServer(create_app(service, ServerSettings()))) as empty:
        response = await empty.post("/v1/detect-diff", json={"current_image_base64": IMAGE})
        assert response.status == 503


async def test_grounding_miss_keeps_null_region(client, monkeypatch):
    http, detector, _ = client
    detector.detect.side_effect = lambda frames: [[] for _ in frames]
    extract = AsyncMock(return_value=jpeg())
    monkeypatch.setattr(media_ops, "extract_jpeg_at", extract)
    monkeypatch.setattr(media_ops, "media_duration", AsyncMock(return_value=3))
    body = {**VIDEO, "subject_kind": "animal", "return_subject_crop": True}
    result = await (await http.post("/v1/extract-frame", json=body)).json()
    assert extract.await_count == 2
    assert result["thumbnail_region"] is None and "subject_crop_base64" not in result
    body["hint_box"] = HINT
    result = await (await http.post("/v1/extract-frame", json=body)).json()
    assert result["thumbnail_region"] is None and result["subject_crop_width"] == 92


@pytest.mark.parametrize("status", [401, 403])
async def test_json_recovers_after_auth_error(client, status):
    http, _, vision = client
    attempts = 0

    async def upstream(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return web.Response(status=status)
        return web.json_response({"message": {"content": '["<think>literal</think>"]'}})

    app = web.Application()
    app.router.add_post("/api/chat", upstream)
    async with TestServer(app) as server:
        vision.config.base_url = str(server.make_url("/"))
        assert (await http.post("/v1/vlm/json", json={"prompt": "test"})).status == 502
        assert vision.auth_error
        response = await http.post("/v1/vlm/json", json={"prompt": "test"})
        assert (await response.json())["data"] == ["<think>literal</think>"]
        assert not vision.auth_error


async def test_truncated_jpeg_rejected_before_inference(client):
    http, detector, vision = client
    vision._post_json = AsyncMock()
    truncated = base64.b64encode(jpeg()[:-32]).decode()
    for path, body in [
        ("/v1/detect-diff", {"current_image_base64": truncated}),
        ("/v1/vlm/json", {"prompt": "test", "images": [{"image_base64": truncated}]}),
    ]:
        assert (await http.post(path, json=body)).status == 400
    detector.detect.assert_not_awaited()
    vision._post_json.assert_not_awaited()


async def test_bounded_frame_extraction(client, monkeypatch):
    active = peak = 0

    async def run(command):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.03)
        active -= 1
        return 0, jpeg()

    monkeypatch.setattr(media_ops, "run_process", run)
    replies = await asyncio.gather(*(client[0].post("/v1/extract-frame", json=VIDEO) for _ in range(6)))
    assert all(reply.status == 200 for reply in replies)
    assert peak == 2
