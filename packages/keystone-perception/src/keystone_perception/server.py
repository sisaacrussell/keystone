"""Stateless HTTP perception server: ``POST /v1/analyze`` and ``GET /healthz``.

Run it with ``python -m keystone_perception.server --host 127.0.0.1 --port 8799``. Settings come
from environment variables, and the main ones can be overridden on the command line:

``PERCEPTION_VLM_PROVIDER``
    ``workers-ai``, ``gemini``, ``openai``, ``openai-compatible``, ``ollama`` (default) or ``anthropic``.
``PERCEPTION_VLM_MODEL``, ``PERCEPTION_VLM_BASE_URL``, ``PERCEPTION_VLM_API_KEY``
    The model, its endpoint and key. The key falls back to ``OPENAI_API_KEY``,
    ``GEMINI_API_KEY`` or ``ANTHROPIC_API_KEY``; Workers AI uses the Cloudflare token.
``PERCEPTION_CF_ACCOUNT_ID`` / ``CLOUDFLARE_ACCOUNT_ID``, ``PERCEPTION_CF_API_TOKEN`` / ``CLOUDFLARE_API_TOKEN``
    Workers AI REST credentials, for the VLM, the ``workers_ai_detr`` detector and embeddings.
``PERCEPTION_DETR_BASE_URL``, ``PERCEPTION_EMBED_BASE_URL``
    Optional proxies for those Workers AI calls (for example a container's outbound handler).
``PERCEPTION_EMBED_MODEL``
    A Workers AI multimodal embedding model; enables the ``workers_ai`` embedder.
``PERCEPTION_MODEL_DIR``
    Where local ONNX models live; enables ``yolox`` and ``clip`` when ONNX Runtime is installed
    and a ``keystone_perception.local_models`` entry point provides them. This package registers
    one with the ``[onnx]`` extra (see :mod:`keystone_perception.local_models`). It reads
    ``PERCEPTION_YOLOX_VARIANT``, ``PERCEPTION_ORT_THREADS`` and ``PERCEPTION_ORT_SPINNING``.
``PERCEPTION_MAX_CONCURRENT_ANALYSES``
    How many requests may run detection or crop embedding at once (default 0: no limit).
``PERCEPTION_TILE_MAX_FRAMES``
    How many frames of an animal event may get the 2x2 tiled detector pass (default 2, 0 turns it off).
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
import os
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
from PIL import UnidentifiedImageError

from .cloud_adapters import WorkersAiDetrDetector, WorkersAiEmbedder, workers_ai_base_url
from .config import (
    DEFAULT_OLLAMA_URL,
    DEFAULT_VISION_MODEL,
    DetectorConfig,
    EngineConfig,
    VisionConfig,
    WildlifeConfig,
)
from .media_ops import register_routes
from .onnx_adapters import onnx_available
from .pipeline import PerceptionService, UnsupportedAdapterError
from .types import ENGINE_VERSION, SCHEMA_VERSION, PerceptionRequest
from .vlm import GEMINI_BASE_URL, VisionClient

LOG = logging.getLogger(__name__)

DEFAULT_PORT = 8799
MAX_REQUEST_BYTES = 64 * 1024 * 1024  # inline base64 frames
MEDIA_TIMEOUT_S = 15.0
LOCAL_MODELS_GROUP = "keystone_perception.local_models"

_DEFAULT_MODELS = {
    "workers-ai": "@cf/google/gemma-4-26b-a4b-it",
    "gemini": "gemini-2.5-flash-lite",
    "ollama": DEFAULT_VISION_MODEL,
}
_DEFAULT_BASE_URLS = {
    "ollama": DEFAULT_OLLAMA_URL,
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": GEMINI_BASE_URL,
}
_PROVIDER_KEYS = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}

# Returned by a local-models entry point: {"detectors": {name: factory}, "embedders": {...}}.
LocalModels = Callable[..., Mapping[str, Mapping[str, Callable[[], Any]]]]


@dataclass(frozen=True)
class ServerSettings:
    provider: str = "ollama"
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    cf_account_id: str = ""
    cf_api_token: str = ""
    detr_base_url: str = ""
    embed_base_url: str = ""
    embed_model: str = ""
    model_dir: str = ""
    cache_dir: str = ""
    preload: str = ""
    max_concurrent_analyses: int = 0
    tile_max_frames: int = DetectorConfig.tile_max_frames
    wildlife: WildlifeConfig = field(default_factory=WildlifeConfig)

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> ServerSettings:
        def get(*names: str) -> str:
            return next((env[n].strip() for n in names if env.get(n, "").strip()), "")

        def count(name: str, default: int) -> int:
            raw = get(name)
            if not raw:
                return default
            if not raw.isdigit():
                raise ValueError(f"{name} must be 0 or a positive integer (got {raw!r})")
            return int(raw)

        provider = get("PERCEPTION_VLM_PROVIDER").lower() or "ollama"
        return cls(
            provider=provider,
            model=get("PERCEPTION_VLM_MODEL"),
            base_url=get("PERCEPTION_VLM_BASE_URL"),
            api_key=get("PERCEPTION_VLM_API_KEY", _PROVIDER_KEYS.get(provider, "")),
            cf_account_id=get("PERCEPTION_CF_ACCOUNT_ID", "CLOUDFLARE_ACCOUNT_ID"),
            cf_api_token=get("PERCEPTION_CF_API_TOKEN", "CLOUDFLARE_API_TOKEN"),
            detr_base_url=get("PERCEPTION_DETR_BASE_URL"),
            embed_base_url=get("PERCEPTION_EMBED_BASE_URL"),
            embed_model=get("PERCEPTION_EMBED_MODEL"),
            cache_dir=get("PERCEPTION_CACHE_DIR"),
            preload=get("PERCEPTION_PRELOAD"),
            max_concurrent_analyses=count("PERCEPTION_MAX_CONCURRENT_ANALYSES", 0),
            tile_max_frames=count("PERCEPTION_TILE_MAX_FRAMES", DetectorConfig.tile_max_frames),
            wildlife=WildlifeConfig(
                min_score=float(get("PERCEPTION_WILDLIFE_MIN_SCORE") or WildlifeConfig.min_score),
                min_background_margin=float(get("PERCEPTION_WILDLIFE_MIN_BG_MARGIN") or WildlifeConfig.min_background_margin),
                min_species_margin=float(get("PERCEPTION_WILDLIFE_MIN_SPECIES_MARGIN") or WildlifeConfig.min_species_margin),
            ),
            model_dir=get("PERCEPTION_MODEL_DIR"),
        )

    def resolved_embed_base_url(self) -> str:
        """Explicit embedding proxy URL, or the Workers AI VLM proxy when using ``workers-ai``."""
        if self.embed_base_url:
            return self.embed_base_url
        if self.provider == "workers-ai" and self.embed_model:
            return self.base_url
        return ""

    def vision_config(self) -> VisionConfig:
        model = self.model or _DEFAULT_MODELS.get(self.provider)
        if not model:
            raise ValueError(f"Set PERCEPTION_VLM_MODEL for provider {self.provider!r}")
        base_url = self.base_url or _DEFAULT_BASE_URLS.get(self.provider, "")
        api_key = self.api_key
        if self.provider == "workers-ai":
            base_url = base_url or workers_ai_base_url(self.cf_account_id)
            api_key = api_key or self.cf_api_token
        return VisionConfig(provider=self.provider, model=model, base_url=base_url, api_key=api_key)


def _entry_point_models() -> list[LocalModels]:
    loaded = []
    for ep in entry_points(group=LOCAL_MODELS_GROUP):
        try:
            loaded.append(ep.load())
        except Exception as exc:  # noqa: BLE001 - one broken plugin must not stop the server
            LOG.warning("Skipping local models from %s: %s", ep.value, exc)
    return loaded


def build_service(
    settings: ServerSettings,
    *,
    vision_client: Any = None,
    local_models: Iterable[LocalModels] | None = None,
) -> PerceptionService:
    """The service with every adapter the settings make available."""
    detectors: dict[str, Callable[[], Any]] = {}
    embedders: dict[str, Callable[[], Any]] = {}
    cloudflare = {"account_id": settings.cf_account_id, "api_token": settings.cf_api_token}
    if settings.detr_base_url or settings.cf_account_id:
        detectors["workers_ai_detr"] = lambda: WorkersAiDetrDetector(
            base_url=settings.detr_base_url or None, **cloudflare
        )
    embed_base_url = settings.resolved_embed_base_url()
    if settings.embed_model and (embed_base_url or settings.cf_account_id):
        embedders["workers_ai"] = lambda: WorkersAiEmbedder(
            model=settings.embed_model, base_url=embed_base_url or None,
            dimensions=768 if settings.embed_model == "@cf/google/embeddinggemma-2" else None, **cloudflare,
        )
    if settings.model_dir and onnx_available():
        for provide in _entry_point_models() if local_models is None else local_models:
            kwargs = {}
            if settings.cache_dir and "cache_dir" in inspect.signature(provide).parameters:
                kwargs["cache_dir"] = Path(settings.cache_dir)
            models = provide(Path(settings.model_dir), **kwargs)
            detectors.update(models.get("detectors", {}))
            embedders.update(models.get("embedders", {}))
    vision = settings.vision_config()
    client = vision_client or VisionClient(vision)
    # The engine picks frames by the same vision limits the client applies.
    wildlife = replace(settings.wildlife, cache_dir=settings.cache_dir or None)
    config = EngineConfig(
        vision=vision, wildlife=wildlife, detector=DetectorConfig(tile_max_frames=settings.tile_max_frames)
    )
    return PerceptionService(
        client, config=config, detectors=detectors, embedders=embedders,
        max_concurrent_analyses=settings.max_concurrent_analyses,
    )


SERVICE = web.AppKey("service", PerceptionService)
SETTINGS = web.AppKey("settings", ServerSettings)


def _error(status: int, message: str) -> web.Response:
    return web.json_response({"error": message}, status=status)


async def healthz(request: web.Request) -> web.Response:
    service = request.app[SERVICE]
    settings = request.app[SETTINGS]
    return web.json_response({
        "ok": True,
        "engine_version": ENGINE_VERSION,
        "provider": settings.provider,
        "model": settings.model or _DEFAULT_MODELS.get(settings.provider, ""),
        "available_detectors": service.available_detectors,
        "available_embedders": service.available_embedders,
        "preloaded": service.preloaded,
    })


def _warm_targets(service: PerceptionService, preload: str) -> dict[str, list[str]]:
    names = [part.strip() for part in preload.split(",") if part.strip()]
    detectors = [name for name in service.available_detectors if name not in {"none", "motion_diff"}]
    embedders = [name for name in service.available_embedders if name != "none"]
    if names:
        unknown = set(names) - set(detectors) - set(embedders)
        if unknown:
            raise UnsupportedAdapterError(f"Unavailable preload adapters: {sorted(unknown)}")
        detectors = [name for name in names if name in detectors]
        embedders = [name for name in names if name in embedders]
    return {"detectors": detectors, "embedders": embedders}


async def warm(request: web.Request) -> web.Response:
    service = request.app[SERVICE]
    settings = request.app[SETTINGS]
    try:
        body = await request.json() if await request.read() else {}
    except ValueError:
        return _error(400, "Request body must be JSON")
    if (not isinstance(body, dict) or body.keys() - {"detectors", "embedders"}
            or any(not isinstance(v, list) or not all(isinstance(n, str) for n in v) for v in body.values())):
        return _error(400, "Expected detectors and/or embedders as arrays of names")
    try:
        result = await service.warm(**(body or _warm_targets(service, settings.preload)))
    except UnsupportedAdapterError as exc:
        return _error(400, str(exc))
    except Exception:
        LOG.exception("Adapter warm-up failed")
        return _error(502, "Adapter warm-up failed")
    return web.json_response({"ok": True, "cache_dir": settings.cache_dir or None, **result})


async def analyze(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except ValueError:
        return _error(400, "Request body must be JSON")
    if not isinstance(body, dict):
        return _error(400, "Request body must be a JSON object")
    try:
        req = PerceptionRequest.from_dict(body)
    except (KeyError, TypeError, ValueError) as exc:
        return _error(400, f"Invalid perception request: {exc}")
    if req.schema_version != SCHEMA_VERSION:
        return _error(400, f"Unsupported schema_version {req.schema_version!r}; expected {SCHEMA_VERSION!r}")
    try:
        result = await request.app[SERVICE].analyze(req)
    except (ValueError, UnidentifiedImageError) as exc:  # bad frames, mode, adapter or oversized media
        return _error(400, str(exc))
    except (aiohttp.ClientError, TimeoutError, RuntimeError) as exc:
        LOG.warning("Perception request failed: %s", exc)
        return _error(502, f"Upstream request failed: {type(exc).__name__}: {exc}"[:400])
    except Exception as exc:
        # Name the class only: callers log it, and messages can echo request details.
        LOG.exception("Perception analysis failed")
        return _error(500, f"Perception analysis failed: {type(exc).__name__}")
    response = web.json_response(result.to_dict())
    if result.degraded:
        response.headers["X-Perception-Degraded"] = ",".join(result.degraded)
    return response


def create_app(service: PerceptionService, settings: ServerSettings) -> web.Application:
    app = web.Application(client_max_size=MAX_REQUEST_BYTES)
    register_routes(app, service)
    app[SERVICE] = service
    app[SETTINGS] = settings
    app.router.add_get("/healthz", healthz)
    app.router.add_post("/v1/analyze", analyze)
    app.router.add_post("/v1/warm", warm)

    async def preload() -> None:
        try:
            await service.warm(**_warm_targets(service, settings.preload))
        except Exception:
            LOG.exception("Startup preload failed")

    async def lifecycle(app: web.Application) -> AsyncIterator[None]:
        # media_url frames are fetched with a bounded timeout (and pipeline.MAX_MEDIA_BYTES).
        service.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=MEDIA_TIMEOUT_S))
        task = asyncio.create_task(preload()) if settings.preload else None
        yield
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await service.session.close()
        await service.close()
        if (close := getattr(service.vision_client, "close", None)) is not None:
            await close()

    app.cleanup_ctx.append(lifecycle)
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m keystone_perception.server", description="Stateless keystone-perception HTTP server."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--provider", help="overrides PERCEPTION_VLM_PROVIDER")
    parser.add_argument("--model", help="overrides PERCEPTION_VLM_MODEL")
    parser.add_argument("--base-url", dest="base_url", help="overrides PERCEPTION_VLM_BASE_URL")
    parser.add_argument("--model-dir", dest="model_dir", help="overrides PERCEPTION_MODEL_DIR")
    parser.add_argument("--cache-dir", help="overrides PERCEPTION_CACHE_DIR")
    parser.add_argument("--preload", help="overrides PERCEPTION_PRELOAD")
    args = parser.parse_args(argv)
    overrides = {f.name: getattr(args, f.name) for f in fields(ServerSettings) if getattr(args, f.name, None)}
    settings = replace(ServerSettings.from_env(), **overrides)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    service = build_service(settings)
    LOG.info(
        "keystone-perception %s: provider=%s detectors=%s embedders=%s",
        ENGINE_VERSION, settings.provider, service.available_detectors, service.available_embedders,
    )
    web.run_app(create_app(service, settings), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
