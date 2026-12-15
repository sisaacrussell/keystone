"""Keystone's vision client: :mod:`keystone_perception.vlm` plus the built-in OpenVINO model.

Every other name is served from :mod:`keystone_perception.vlm`, so existing imports keep working.
"""

from __future__ import annotations

from typing import Any

from keystone_perception import vlm as _vlm

from .brand import USER_AGENT
from .config import AccelerationConfig, VisionConfig


class VisionClient(_vlm.VisionClient):
    """Adds ``vision.provider: openvino`` (the built-in caption model) and Keystone's User-Agent."""

    def __init__(self, config: VisionConfig, *, acceleration: AccelerationConfig | None = None) -> None:
        transport = None
        if config.captions_enabled and config.provider.lower() == "openvino":
            from .vlm_openvino import OpenVinoCaptioner

            transport = OpenVinoCaptioner(config, acceleration)
        super().__init__(config, transport=transport, user_agent=USER_AGENT)


def __getattr__(name: str) -> Any:
    return getattr(_vlm, name)
