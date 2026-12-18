"""Optional HTTP adapters for Cloudflare Workers AI: DETR object detection and embeddings.

They call the Workers AI REST API, or ``base_url`` when the host routes model calls through its
own proxy (for example a Worker that forwards a container's outbound requests to ``env.AI``).
The model name is appended to the base URL either way. Only aiohttp and Pillow are needed.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from collections.abc import Sequence
from io import BytesIO
from typing import Any
from urllib.parse import quote

import aiohttp
from PIL import Image

from .adapters import Region, l2_normalize
from .crops import crop_jpegs, encode_jpeg
from .motion_detector import link_tracks
from .types import BoundingBox
from .vlm import TRANSIENT_HTTP_STATUSES, post_with_retry

LOG = logging.getLogger(__name__)

WORKERS_AI_API = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run"
DETR_MODEL = "@cf/facebook/detr-resnet-50"

# The COCO labels DETR returns, by the subject class the pipeline uses.
_COCO_SUBJECTS: dict[str, str] = {
    "person": "person",
    **dict.fromkeys(("bicycle", "car", "motorcycle", "bus", "truck"), "vehicle"),
    **dict.fromkeys(
        ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"), "animal"
    ),
    **dict.fromkeys(("suitcase", "backpack", "handbag"), "package"),
}


def workers_ai_base_url(account_id: str) -> str:
    """The Workers AI REST ``.../ai/run`` URL for a Cloudflare account."""
    if not account_id.strip():
        raise ValueError("The Workers AI REST API needs a Cloudflare account ID (or a proxy base_url)")
    return WORKERS_AI_API.format(account_id=quote(account_id.strip(), safe=""))


class _WorkersAiModel:
    """POSTs JSON to one Workers AI model and unwraps the REST ``result`` envelope."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None,
        account_id: str,
        api_token: str,
        timeout_s: float,
        session: aiohttp.ClientSession | None,
    ) -> None:
        self.url = f"{(base_url or workers_ai_base_url(account_id)).rstrip('/')}/{model}"
        self._headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)
        self._session = session
        self._own_session = session is None

    async def run(self, payload: dict[str, Any]) -> Any:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
        async with await post_with_retry(
            self._session,
            self.url,
            payload,
            self._headers,
            retry_statuses=TRANSIENT_HTTP_STATUSES,
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Workers AI HTTP {resp.status}: {(await resp.text())[:300]}")
            data = await resp.json()
        return data["result"] if isinstance(data, dict) and "result" in data else data

    async def close(self) -> None:
        if self._own_session and self._session is not None and not self._session.closed:
            await self._session.close()


def normalize_detr_boxes(
    result: Any, width: int, height: int, *, min_confidence: float = 0.0
) -> list[BoundingBox]:
    """Turn DETR ``[{label, score, box: {xmin, ymin, xmax, ymax}}]`` into [0, 1] subject boxes.

    Pixel boxes are divided by the image size; fractional boxes are kept. Labels outside the
    pipeline's subjects are dropped.
    """
    boxes: list[BoundingBox] = []
    for item in result if isinstance(result, list) else ():
        if not isinstance(item, dict):
            continue
        coco = str(item.get("label", "")).strip().lower()
        label = _COCO_SUBJECTS.get(coco)
        score = float(item.get("score") or 0.0)
        box = item.get("box") or {}
        if label is None or score < min_confidence:
            continue
        coords = [float(box.get(key) or 0.0) for key in ("xmin", "ymin", "xmax", "ymax")]
        if max(coords) > 1.0:
            coords = [coords[0] / width, coords[1] / height, coords[2] / width, coords[3] / height]
        x1, y1, x2, y2 = (min(1.0, max(0.0, c)) for c in coords)
        if x2 > x1 and y2 > y1:
            boxes.append(BoundingBox(label, x1, y1, x2, y2, score, subclass=coco if label == "animal" else None))
    return boxes


class WorkersAiDetrDetector:
    """:class:`~keystone_perception.adapters.ObjectDetector` over Workers AI DETR (ResNet-50)."""

    relink_tracks = True

    def __init__(
        self,
        *,
        base_url: str | None = None,
        account_id: str = "",
        api_token: str = "",
        model: str = DETR_MODEL,
        min_confidence: float = 0.5,
        max_side: int = 800,
        timeout_s: float = 30.0,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._model = _WorkersAiModel(
            model, base_url=base_url, account_id=account_id, api_token=api_token,
            timeout_s=timeout_s, session=session,
        )
        self.min_confidence = min_confidence
        self.max_side = max_side

    async def _detect_one(self, frame: bytes) -> list[BoundingBox]:
        with Image.open(BytesIO(frame)) as image:
            jpeg, width, height = encode_jpeg(image, self.max_side)
        result = await self._model.run({"image": list(jpeg)})
        return normalize_detr_boxes(result, width, height, min_confidence=self.min_confidence)

    async def detect(self, frames: Sequence[bytes]) -> list[list[BoundingBox]]:
        """Boxes per frame; a frame whose request fails gets none, unless every frame fails."""
        results = await asyncio.gather(*(self._detect_one(f) for f in frames), return_exceptions=True)
        errors = [r for r in results if isinstance(r, BaseException)]
        if errors and len(errors) == len(results):
            raise errors[0]
        for error in errors:
            LOG.warning("DETR detection failed for one of %d frames: %s", len(results), type(error).__name__)
        return link_tracks([[] if isinstance(r, BaseException) else r for r in results])

    async def close(self) -> None:
        await self._model.close()


EMBEDDINGGEMMA_MODEL = "@cf/google/embeddinggemma-2"


class WorkersAiEmbedder:
    """Text and JPEG crops in a shared Workers AI embedding space.

    Uses ``input`` for text and ``messages`` (``image_url`` data URIs) for EmbeddingGemma models,
    and preserves the legacy ``{"text": [...]}`` / ``{"image": [bytes]}`` contract for other models.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str | None = None,
        account_id: str = "",
        api_token: str = "",
        dimensions: int | None = None,
        max_side: int = 384,
        timeout_s: float = 30.0,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._model = _WorkersAiModel(
            model, base_url=base_url, account_id=account_id, api_token=api_token,
            timeout_s=timeout_s, session=session,
        )
        self._multimodal_messages = "embeddinggemma" in model.lower()
        self.cache_id = f"workers-ai:{model}"
        self.dimensions = dimensions
        self.max_side = max_side

    def _parse_vectors(self, result: Any, expected: int) -> list[list[float]]:
        rows = result.get("data") if isinstance(result, dict) else result
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("Workers AI returned no embedding")
        if isinstance(rows[0], (int, float)):
            rows = [rows]
        if len(rows) != expected:
            raise RuntimeError("Workers AI returned the wrong embedding count")
        ordered: dict[int, list[float]] = {}
        for i, row in enumerate(rows):
            index = row.get("index", i) if isinstance(row, dict) else i
            vector = row.get("embedding") if isinstance(row, dict) else row
            if not isinstance(index, int) or not 0 <= index < len(rows) or index in ordered:
                raise RuntimeError("Invalid Workers AI embedding index")
            if not isinstance(vector, list):
                raise RuntimeError("Invalid Workers AI embedding")
            ordered[index] = l2_normalize(vector, self.dimensions)
        return [ordered[i] for i in range(len(rows))]

    async def _embed_payload(self, payload: dict[str, Any], expected: int) -> list[list[float]]:
        result = await self._model.run(payload)
        return self._parse_vectors(result, expected)

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self._multimodal_messages:
            return [await self.embed_text(text) for text in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 32):
            batch = list(texts[start:start + 32])
            payload: dict[str, Any] = {"input": batch}
            if self.dimensions in (128, 256, 512, 768):
                payload["dimensions"] = self.dimensions
            vectors.extend(await self._embed_payload(payload, len(batch)))
        return vectors

    async def embed_text(self, text: str) -> list[float]:
        if self._multimodal_messages:
            return (await self.embed_texts([text]))[0]
        return (await self._embed_payload({"text": [text]}, 1))[0]

    async def embed_image_crops(self, image: bytes, regions: list[Region]) -> list[list[float]]:
        if not regions:
            return []
        crops = await asyncio.to_thread(crop_jpegs, image, regions, self.max_side)
        if not self._multimodal_messages:
            results = await asyncio.gather(*(self._model.run({"image": list(crop)}) for crop in crops))
            return [self._parse_vectors(result, 1)[0] for result in results]
        vectors: list[list[float]] = []
        for start in range(0, len(crops), 16):
            batch = crops[start:start + 16]
            messages = [
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(crop).decode("ascii")},
                            }
                        ],
                    }
                ]
                for crop in batch
            ]
            payload: dict[str, Any] = {"messages": messages}
            if self.dimensions in (128, 256, 512, 768):
                payload["dimensions"] = self.dimensions
            vectors.extend(await self._embed_payload(payload, len(batch)))
        return vectors

    async def close(self) -> None:
        await self._model.close()
