import base64
import json
from io import BytesIO

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from keystone_perception.cloud_adapters import (
    WorkersAiDetrDetector,
    WorkersAiEmbedder,
    normalize_detr_boxes,
    workers_ai_base_url,
)
from keystone_perception.config import VisionConfig
from keystone_perception.vlm import _JSON_SCHEMA, VisionClient, sanitize_json_schema

CAPTION = {"description": "A fox crosses the lawn.", "tags": ["fox"], "subjects": ["animal"], "animals": ["fox"]}


def _jpeg(size=(400, 200)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (90, 90, 90)).save(buf, format="JPEG")
    return buf.getvalue()


class Upstream:
    """A local HTTP server that records requests and replies from a queue."""

    def __init__(self, route: str) -> None:
        self.requests: list[tuple[web.Request, dict]] = []
        self.replies: list[dict] = []
        app = web.Application(client_max_size=32 * 1024 * 1024)
        app.router.add_post(route, self.handle)
        self.server = TestServer(app)

    async def handle(self, request: web.Request) -> web.Response:
        self.requests.append((request, await request.json()))
        return web.json_response(self.replies.pop(0) if len(self.replies) > 1 else self.replies[0])

    def url(self, path: str = "") -> str:
        return str(self.server.make_url(path))

    async def __aenter__(self) -> "Upstream":
        await self.server.start_server()
        return self

    async def __aexit__(self, *exc) -> None:
        await self.server.close()


# --- Gemini ---------------------------------------------------------------------------------

async def test_gemini_sends_a_json_schema_and_skips_thought_parts():
    async with Upstream("/v1beta/models/{name}") as upstream:
        upstream.replies.append({"candidates": [{
            "content": {"parts": [
                {"text": "The animal has a bushy tail", "thought": True}, {"text": json.dumps(CAPTION)},
            ]},
            "finishReason": "STOP",
        }]})
        client = VisionClient(VisionConfig(
            provider="gemini", model="gemini-2.5-flash-lite", base_url=upstream.url("/v1beta"), api_key="k",
        ))
        try:
            result = await client.describe([_jpeg(), _jpeg()])
        finally:
            await client.close()
    request, payload = upstream.requests[0]
    assert request.path == "/v1beta/models/gemini-2.5-flash-lite:generateContent"
    assert request.headers["x-goog-api-key"] == "k"
    config = payload["generationConfig"]
    assert config["responseMimeType"] == "application/json" and config["responseJsonSchema"] == _JSON_SCHEMA
    assert config["maxOutputTokens"] == 220
    assert "Analyze security camera frames" in payload["systemInstruction"]["parts"][0]["text"]
    parts = payload["contents"][0]["parts"]
    assert "chronological frames" in parts[0]["text"]
    assert [p["inlineData"]["mimeType"] for p in parts[1:]] == ["image/jpeg", "image/jpeg"]
    assert result.description == "A fox crosses the lawn." and result.animals == ["fox"]


async def test_gemini_retries_when_thinking_used_the_budget():
    async with Upstream("/v1beta/models/{name}") as upstream:
        upstream.replies += [
            {"candidates": [{"content": {"parts": [{"text": "hmm", "thought": True}]}, "finishReason": "MAX_TOKENS"}]},
            {"candidates": [{"content": {"parts": [{"text": json.dumps(CAPTION)}]}, "finishReason": "STOP"}]},
        ]
        client = VisionClient(VisionConfig(provider="gemini", model="m", base_url=upstream.url("/v1beta"), api_key="k"))
        try:
            assert (await client.describe([_jpeg()])).animals == ["fox"]
        finally:
            await client.close()
    budgets = [payload["generationConfig"]["maxOutputTokens"] for _, payload in upstream.requests]
    assert budgets == [220, 2048]


async def test_gemini_reports_blocked_prompts():
    async with Upstream("/v1beta/models/{name}") as upstream:
        upstream.replies.append({"promptFeedback": {"blockReason": "SAFETY"}})
        client = VisionClient(VisionConfig(provider="gemini", model="m", base_url=upstream.url("/v1beta"), api_key="k"))
        try:
            with pytest.raises(RuntimeError, match="SAFETY"):
                await client.describe([_jpeg()])
        finally:
            await client.close()


# --- Workers AI VLM -------------------------------------------------------------------------

async def test_workers_ai_gemma_uses_a_sanitized_schema_without_thinking():
    async with Upstream("/client/v4/accounts/acct/ai/run/{model:.+}") as upstream:
        # JSON-schema output may come back already parsed, inside the REST envelope.
        upstream.replies.append({"success": True, "result": {
            "choices": [{"message": {"content": CAPTION}, "finish_reason": "stop"}],
        }})
        client = VisionClient(VisionConfig(
            provider="workers-ai", model="@cf/google/gemma-4-26b-a4b-it",
            base_url=upstream.url("/client/v4/accounts/acct/ai/run"), api_key="token",
        ))
        try:
            result = await client.describe([_jpeg()], mode="full")
        finally:
            await client.close()
    request, payload = upstream.requests[0]
    assert request.path == "/client/v4/accounts/acct/ai/run/@cf/google/gemma-4-26b-a4b-it"
    assert request.headers["Authorization"] == "Bearer token"
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["response_format"]["type"] == "json_schema"
    assert "headline" in payload["response_format"]["json_schema"]["properties"]
    [message] = payload["messages"]
    text, image = message["content"]
    assert message["role"] == "user" and text["text"].startswith("Analyze security camera frames")
    assert image["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert payload["max_tokens"] == 220
    assert result.animals == ["fox"]


async def test_workers_ai_other_models_use_json_mode_and_legacy_replies():
    async with Upstream("/proxy/{model:.+}") as upstream:
        upstream.replies.append({"result": {"response": json.dumps(CAPTION)}})
        client = VisionClient(VisionConfig(provider="workers-ai", model="@cf/meta/llama-vision", base_url=upstream.url("/proxy")))
        try:
            result = await client.describe([_jpeg()])
        finally:
            await client.close()
    request, payload = upstream.requests[0]
    assert "Authorization" not in request.headers  # a proxy holds the credentials
    assert payload["response_format"] == {"type": "json_object"} and "chat_template_kwargs" not in payload
    assert result.description == "A fox crosses the lawn."


async def test_workers_ai_needs_a_base_url():
    client = VisionClient(VisionConfig(provider="workers-ai", model="m"))
    with pytest.raises(ValueError, match="base_url"):
        await client.describe([_jpeg()])


def test_xgrammar_schema_sanitizer():
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {
            "when": {"type": "string", "format": "date-time", "pattern": "^2", "maxLength": 30},
            "plate": {"type": "string", "pattern": "^[A-Z]+$", "minLength": 2},
            "note": {"type": "string", "format": "custom", "maxLength": 40},
            "tags": {"type": "array", "items": {"type": "string", "format": "x", "minLength": 1}},
        },
    }
    clean = sanitize_json_schema(schema)
    assert "$schema" not in clean and "$schema" in schema  # the input is not changed
    props = clean["properties"]
    assert props["when"] == {"type": "string", "format": "date-time"}
    assert props["plate"] == {"type": "string", "pattern": "^[A-Z]+$"}
    assert props["note"] == {"type": "string", "maxLength": 40}
    assert props["tags"]["items"] == {"type": "string", "minLength": 1}
    assert sanitize_json_schema(_JSON_SCHEMA) == _JSON_SCHEMA


# --- Workers AI DETR and embeddings ---------------------------------------------------------

def test_detr_boxes_are_normalized_and_filtered():
    result = [
        {"label": "car", "score": 0.9, "box": {"xmin": 100, "ymin": 50, "xmax": 300, "ymax": 150}},
        {"label": "dog", "score": 0.8, "box": {"xmin": 0.1, "ymin": 0.2, "xmax": 0.3, "ymax": 0.4}},
        {"label": "suitcase", "score": 0.7, "box": {"xmin": 380, "ymin": 150, "xmax": 450, "ymax": 260}},
        {"label": "person", "score": 0.2, "box": {"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}},
        {"label": "potted plant", "score": 0.99, "box": {"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}},
        {"label": "person", "score": 0.9, "box": {"xmin": 50, "ymin": 50, "xmax": 50, "ymax": 60}},
    ]
    boxes = normalize_detr_boxes(result, 400, 200, min_confidence=0.5)
    assert [(b.label, b.xyxy) for b in boxes] == [
        ("vehicle", (0.25, 0.25, 0.75, 0.75)),
        ("animal", (0.1, 0.2, 0.3, 0.4)),
        ("package", (0.95, 0.75, 1.0, 1.0)),
    ]
    assert normalize_detr_boxes({"error": "x"}, 400, 200) == []


async def test_detr_detector_calls_workers_ai_per_frame_and_links_tracks():
    async with Upstream("/run/{model:.+}") as upstream:
        upstream.replies += [
            {"result": [{"label": "cat", "score": 0.9, "box": {"xmin": 40, "ymin": 40, "xmax": 80, "ymax": 80}}]},
            {"result": [{"label": "cat", "score": 0.9, "box": {"xmin": 60, "ymin": 40, "xmax": 100, "ymax": 80}}]},
        ]
        detector = WorkersAiDetrDetector(base_url=upstream.url("/run"), api_token="t", max_side=200)
        try:
            per_frame = await detector.detect([_jpeg((400, 200)), _jpeg((400, 200))])
        finally:
            await detector.close()
    request, payload = upstream.requests[0]
    assert request.path == "/run/@cf/facebook/detr-resnet-50"
    assert request.headers["Authorization"] == "Bearer t"
    sent = Image.open(BytesIO(bytes(payload["image"])))
    assert sent.size == (200, 100)  # downscaled before sending; boxes are relative to it
    [first], [second] = per_frame
    assert first.label == "animal" and first.xyxy == (0.2, 0.4, 0.4, 0.8)
    assert first.subclass == second.subclass == "cat"
    assert first.track_id == second.track_id == 1


async def test_workers_ai_legacy_embedder_keeps_text_and_image_contract():
    async with Upstream("/run/{model:.+}") as upstream:
        upstream.replies.append({"result": {"shape": [1, 2], "data": [[3.0, 4.0]]}})
        upstream.replies.append({"result": {"data": [[3, 4]]}})
        upstream.replies.append({"result": {"data": [[0, 4]]}})
        embedder = WorkersAiEmbedder(model="@cf/some/embedder", base_url=upstream.url("/run"), dimensions=2)
        try:
            assert await embedder.embed_text("a fox") == pytest.approx([0.6, 0.8])
            assert await embedder.embed_image_crops(b"", []) == []
            vectors = await embedder.embed_image_crops(_jpeg(), [(0.0, 0.0, 0.5, 0.5), (0.5, 0.5, 1.0, 1.0)])
        finally:
            await embedder.close()
    assert vectors == [[0.6, 0.8], [0, 1]]
    text, crop1, crop2 = upstream.requests
    assert text[1] == {"text": ["a fox"]}
    for _, payload in (crop1, crop2):
        crop = Image.open(BytesIO(bytes(payload["image"])))
        assert crop.format == "JPEG" and crop.size == (200, 100)


async def test_embeddinggemma_uses_input_for_text_and_messages_for_images():
    async with Upstream("/run/{model:.+}") as upstream:
        upstream.replies.extend([
            {"result": {"data": [{"embedding": [1, 0]}] * 32}},
            {"result": {"data": [{"embedding": [0, 1]}]}},
            {"result": {"data": [{"index": 1, "embedding": [0, 4]}, {"index": 0, "embedding": [3, 4]}]}},
            {"data": [{"index": 0, "embedding": [1]}, {"index": 0, "embedding": [2]}]},
        ])
        embedder = WorkersAiEmbedder(model="@cf/google/embeddinggemma-2", base_url=upstream.url("/run"))
        try:
            prompts = [str(i) for i in range(33)]
            assert await embedder.embed_texts(prompts) == [[1, 0]] * 32 + [[0, 1]]
            vectors = await embedder.embed_image_crops(_jpeg(), [(0.0, 0.0, 0.5, 0.5), (0.5, 0.5, 1.0, 1.0)])
            assert vectors == [[0.6, 0.8], [0, 1]]
            with pytest.raises(RuntimeError, match="index"):
                await embedder.embed_texts(["a", "b"])
        finally:
            await embedder.close()
    first, second, images, _ = upstream.requests
    assert first[1] == {"input": prompts[:32]}
    assert second[1] == {"input": prompts[32:]}
    assert "input" not in images[1] and len(images[1]["messages"]) == 2
    for conversation in images[1]["messages"]:
        assert len(conversation) == 1 and conversation[0]["role"] == "user"
        part = conversation[0]["content"][0]
        assert part["type"] == "image_url"
        prefix, data = part["image_url"]["url"].split(",")
        assert prefix == "data:image/jpeg;base64"
        crop = Image.open(BytesIO(base64.b64decode(data, validate=True)))
        assert crop.format == "JPEG" and crop.size == (200, 100)


def test_workers_ai_rest_url():
    assert workers_ai_base_url(" acct ") == "https://api.cloudflare.com/client/v4/accounts/acct/ai/run"
    with pytest.raises(ValueError):
        workers_ai_base_url("")

