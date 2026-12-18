"""YOLOX and int8 CLIP factories for the perception HTTP server.

Registered as the ``keystone_perception.local_models`` entry point by this package, so
``pip install 'keystone-perception[onnx]'`` serves ``yolox`` and ``clip`` when
``PERCEPTION_MODEL_DIR`` is set. Weights download on first use.

``PERCEPTION_YOLOX_VARIANT``
    ``yolox_tiny``, ``yolox_s``, ``yolox_m`` (default) or ``yolox_l``.
``PERCEPTION_ORT_THREADS``
    ONNX Runtime intra-op threads for each model (default 2).
``PERCEPTION_ORT_SPINNING``
    ``0`` stops idle ONNX Runtime threads from busy-waiting. It defaults to ``0`` with one
    thread and ``1`` otherwise.

``session_factory`` replaces the CPU session builder. Keystone passes its own so an
installed OpenVINO provider is still used.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .model_assets import YOLOX_URLS
from .onnx_adapters import ClipOnnxEmbedder, YoloxOnnxDetector
from .onnx_models import (
    ClipLocalEmbedder,
    ClipModelConfig,
    SessionFactory,
    YoloxLocalDetector,
)

DEFAULT_ORT_THREADS = 2
DEFAULT_YOLOX_VARIANT = "yolox_m"
_BOOLEANS = {
    "1": True, "true": True, "yes": True, "on": True,
    "0": False, "false": False, "no": False, "off": False,
}


def _runtime_settings(env: Mapping[str, str]) -> tuple[str, int, bool]:
    variant = env.get("PERCEPTION_YOLOX_VARIANT", "").strip() or DEFAULT_YOLOX_VARIANT
    if variant not in YOLOX_URLS:
        raise ValueError(f"PERCEPTION_YOLOX_VARIANT must be one of {sorted(YOLOX_URLS)} (got {variant!r})")
    raw = env.get("PERCEPTION_ORT_THREADS", "").strip()
    if raw and not (raw.isdigit() and int(raw) >= 1):
        raise ValueError(f"PERCEPTION_ORT_THREADS must be a positive integer (got {raw!r})")
    threads = int(raw or DEFAULT_ORT_THREADS)
    raw = env.get("PERCEPTION_ORT_SPINNING", "").strip().lower()
    if raw and raw not in _BOOLEANS:
        raise ValueError(f"PERCEPTION_ORT_SPINNING must be 0 or 1 (got {raw!r})")
    return variant, threads, _BOOLEANS[raw] if raw else threads > 1


def local_models(
    model_dir: Path,
    *,
    cache_dir: Path | None = None,
    env: Mapping[str, str] = os.environ,
    session_factory: SessionFactory | None = None,
) -> dict[str, dict[str, Callable[[], Any]]]:
    """Factories for the server's ``yolox`` detector and ``clip`` embedder under ``model_dir``."""
    variant, threads, spinning = _runtime_settings(env)

    def yolox() -> YoloxOnnxDetector:
        return YoloxOnnxDetector(YoloxLocalDetector(
            model_dir=model_dir / "yolox", variant=variant, threads=threads, allow_spinning=spinning,
            cache_dir=cache_dir, session_factory=session_factory,
        ))

    def clip() -> ClipOnnxEmbedder:
        config = ClipModelConfig(model_dir=str(model_dir / "clip"), threads=threads)
        model = ClipLocalEmbedder(
            config, cache_dir=cache_dir, allow_spinning=spinning, session_factory=session_factory,
        )
        return ClipOnnxEmbedder(model, dimensions=ClipLocalEmbedder.dimensions)

    return {"detectors": {"yolox": yolox}, "embedders": {"clip": clip}}
