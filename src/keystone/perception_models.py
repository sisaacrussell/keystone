"""Keystone's local YOLOX and CLIP models for the keystone-perception HTTP server.

Registered as the ``keystone_perception.local_models`` entry point, so
``python -m keystone_perception.server`` offers the ``yolox`` detector and ``clip`` embedder
when it runs from a Keystone install with ``PERCEPTION_MODEL_DIR`` set. Weights download on first
use and are checked against Keystone's pinned SHA-256 digests.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from keystone_perception.onnx_adapters import ClipOnnxEmbedder, YoloxOnnxDetector

from .aiport_detector import YoloxDetector
from .config import AiPortConfig, EmbeddingsConfig
from .embedder import CLIP_DIM, create_embedder


def local_models(model_dir: Path, *, cache_dir: Path | None = None) -> dict[str, dict[str, Callable[[], Any]]]:
    """Factories for the server's ``yolox`` detector and ``clip`` embedder under ``model_dir``."""

    def yolox() -> YoloxOnnxDetector:
        return YoloxOnnxDetector(
            YoloxDetector(model_dir=model_dir / "yolox", variant=AiPortConfig.detector_variant, cache_dir=cache_dir)
        )

    def clip() -> ClipOnnxEmbedder:
        # int8 CLIP keeps a perception container small.
        config = EmbeddingsConfig(model_dir=str(model_dir / "clip"), quantization="int8", lazy_text_model=True)
        return ClipOnnxEmbedder(create_embedder(config, cache_dir=cache_dir), dimensions=CLIP_DIM)

    return {"detectors": {"yolox": yolox}, "embedders": {"clip": clip}}
