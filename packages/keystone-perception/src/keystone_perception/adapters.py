"""Pluggable adapter interfaces, so each host picks the lightest runtime for its environment.

A local host can plug in ONNX YOLOX/CLIP and Ollama/OpenVINO; a cloud host can plug in
frame differencing, hosted detectors and hosted VLMs. The pipeline only sees these protocols.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from typing import Any, Protocol, runtime_checkable

from .types import BoundingBox

Region = tuple[float, float, float, float]  # normalized (x1, y1, x2, y2)


def l2_normalize(values: Any, expected_dim: int | None = None) -> list[float]:
    """Return ``values`` as a finite unit vector, optionally checking its dimension."""
    arr = [float(v) for v in values]
    if expected_dim is not None and len(arr) != expected_dim:
        raise ValueError(f"Expected {expected_dim}-dim vector, got {len(arr)}")
    if any(not math.isfinite(v) for v in arr):
        raise ValueError("Embedding contains non-finite values")
    norm = math.sqrt(math.fsum(v * v for v in arr))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("Embedding has zero norm")
    return [v / norm for v in arr]


@runtime_checkable
class ObjectDetector(Protocol):
    """Return boxes for each chronological frame (same order and length as ``frames``)."""

    async def detect(self, frames: Sequence[bytes]) -> list[list[BoundingBox]]: ...


@runtime_checkable
class MultimodalEmbedder(Protocol):
    """Joint text/image embedding space, used for the optional wildlife species cross-check."""

    async def embed_text(self, text: str) -> list[float]: ...

    async def embed_image_crops(self, image: bytes, regions: list[Region]) -> list[list[float]]: ...


@runtime_checkable
class VisionTransport(Protocol):
    """Send prepared JPEGs and prompts to a vision model and return its raw text answer.

    :class:`keystone_perception.vlm.VisionClient` speaks Ollama, OpenAI-compatible and
    Anthropic APIs itself. A transport serves any other provider (a built-in local model, a
    hosted inference binding). It may also define ``prepare()``, ``close()``,
    ``begin_shutdown()``, ``state`` and ``last_error``; the client calls them when present.
    """

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[bytes],
        *,
        schema: dict[str, Any],
        max_tokens: int,
    ) -> str: ...


@runtime_checkable
class TagVocabulary(Protocol):
    """Tags a host can publish. Species tags fall back to ``animal`` when a name is missing."""

    @property
    def tags(self) -> Collection[str]: ...
