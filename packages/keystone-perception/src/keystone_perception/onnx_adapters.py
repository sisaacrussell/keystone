"""Optional ``[onnx]`` adapters for hosts that run YOLOX and CLIP locally with ONNX Runtime.

:func:`keystone_perception.local_models.local_models` downloads the pinned weights and
builds the sessions. These adapters only translate a per-image detector and a CLIP
model to the :mod:`keystone_perception.adapters` protocols, so the core never imports
ONNX Runtime.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from typing import Any, Protocol

from .adapters import Region, l2_normalize
from .motion_detector import link_tracks
from .types import BoundingBox

_MISSING = object()


def onnx_available() -> bool:
    """Whether the ``[onnx]`` extra (ONNX Runtime) is installed."""
    # A module already in sys.modules is installed. find_spec rejects a module
    # object that has no __spec__, which is how tests stand in for ONNX Runtime.
    module = sys.modules.get("onnxruntime", _MISSING)
    if module is None:
        return False
    if module is not _MISSING:
        return True
    return importlib.util.find_spec("onnxruntime") is not None


def _require_onnx() -> None:
    if not onnx_available():
        raise ImportError("ONNX adapters need the onnx extra: pip install 'keystone-perception[onnx]'")


class _Detection(Protocol):
    object_type: str
    confidence: float
    box_norm: tuple[float, float, float, float]


class _ImageDetector(Protocol):
    async def detect(self, image_bytes: bytes) -> Sequence[_Detection]: ...


class _ClipModel(Protocol):
    async def embed_text(self, text: str) -> list[float]: ...

    async def embed_image_crops(self, image: bytes, regions: list[Region]) -> list[list[float]]: ...


class YoloxOnnxDetector:
    """:class:`~keystone_perception.adapters.ObjectDetector` over a per-image YOLOX detector."""

    relink_tracks = True

    def __init__(self, detector: _ImageDetector, *, min_confidence: float = 0.0) -> None:
        _require_onnx()
        self.detector = detector
        self.min_confidence = min_confidence

    async def detect(self, frames: Sequence[bytes]) -> list[list[BoundingBox]]:
        out: list[list[BoundingBox]] = []
        for frame in frames:
            out.append([
                BoundingBox(
                    d.object_type, *d.box_norm, confidence=float(d.confidence), subclass=getattr(d, "subclass", None)
                )
                for d in await self.detector.detect(frame)
                if d.confidence >= self.min_confidence
            ])
        return link_tracks(out)


class ClipOnnxEmbedder:
    """:class:`~keystone_perception.adapters.MultimodalEmbedder` over a CLIP ONNX model,
    returning unit vectors of the model's dimension."""

    def __init__(self, model: _ClipModel, *, dimensions: int | None = None) -> None:
        _require_onnx()
        self.model = model
        self.cache_id = getattr(model, "cache_id", None) or getattr(model, "model_name", None)
        self.dimensions = dimensions

    async def close(self) -> None:
        if close := getattr(self.model, "close", None):
            await close()

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if batch := getattr(self.model, "embed_texts_batch", None):
            return [l2_normalize(v, self.dimensions) for v in await batch(texts)]
        return [await self.embed_text(text) for text in texts]

    async def embed_text(self, text: str) -> list[float]:
        return l2_normalize(await self.model.embed_text(text), self.dimensions)

    async def embed_image_crops(self, image: bytes, regions: list[Region]) -> list[list[float]]:
        vectors: list[Any] = await self.model.embed_image_crops(image, regions)
        return [l2_normalize(v, self.dimensions) for v in vectors]
