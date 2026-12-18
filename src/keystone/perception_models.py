"""Keystone's entry point for the perception server's local YOLOX and CLIP models.

The models live in :mod:`keystone_perception.local_models`. This wrapper keeps the
``keystone.perception_models:local_models`` entry point and runs those weights through
Keystone's ONNX session builder, so an installed OpenVINO, CUDA or MIGraphX provider
is still selected the way it was before the loaders moved.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from keystone_perception.local_models import local_models as _local_models


def local_models(
    model_dir: Path, *, cache_dir: Path | None = None, env: Mapping[str, str] = os.environ
) -> dict[str, dict[str, Callable[[], Any]]]:
    """Factories for the server's ``yolox`` detector and ``clip`` embedder under ``model_dir``."""
    from .ort_runtime import create_onnx_session

    def session_factory(
        path: Path, *, threads: int, allow_spinning: bool, cache_dir: Path | None, label: str, kind: str,
    ) -> Any:
        # Text inputs vary in length, which would recompile a MIGraphX program per call.
        session, _provider = create_onnx_session(
            path,
            threads=threads,
            allow_spinning=allow_spinning,
            graph_cache_dir=cache_dir,
            label=label,
            allow_cuda=True,
            allow_migraphx=kind != "clip-text",
            allow_openvino=True,
            openvino_require_finite=kind.startswith("clip"),
        )
        return session

    return _local_models(model_dir, cache_dir=cache_dir, env=env, session_factory=session_factory)
