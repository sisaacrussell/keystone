"""Optional OpenAI-compatible second read of plate crops from AI Key events."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from io import BytesIO
from typing import TYPE_CHECKING, Any

import aiohttp
from keystone_perception.vlm import (
    _OPENAI_FIXES,
    _openai_answer,
    _openai_chat_urls,
    _openai_fix,
    _strip_think_and_fences,
)
from PIL import Image

from .enhancer import enhance_plate_crop
from .lpr import LPR_TOP_K, PlateDetection, is_small_plate_crop, normalize_plate_text

if TYPE_CHECKING:
    from .config import LprConfig

LOG = logging.getLogger(__name__)

_MAX_TOKENS = 1024
_PROMPT = (
    'Read the license plate in the image. Return only JSON: {"plate": "<letters and digits in order>"} '
    "with no spaces or dashes. Ignore state names, slogans, frames, and stickers. Do not guess: if any "
    "character is partly hidden, cut off, blurred, or could be another character, or no plate is visible, "
    'return {"plate": null}.'
)


def _image_url(crop: bytes) -> str:
    """Data URL for one stored JPEG crop. Small plates are sent upscaled and sharpened, as local
    OCR reads them: vision models misread small crops far more often at their native size."""
    with Image.open(BytesIO(crop)) as img:
        if not is_small_plate_crop(img):
            return "data:image/jpeg;base64," + base64.b64encode(crop).decode("ascii")
        buf = BytesIO()
        enhance_plate_crop(img).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class OpenAIPlateReader:
    def __init__(self, config: LprConfig) -> None:
        self.config = config
        self._url, self._fallback_url = _openai_chat_urls(config.openai_base_url)
        self._last_url: str | None = None
        self._fixes: set[str] = set()
        self._headers = (
            {"Authorization": f"Bearer {config.openai_api_key}"} if config.openai_api_key else {}
        )
        self._session: aiohttp.ClientSession | None = None
        self._requests = 0
        self._errors = 0
        self._last_error: str | None = None
        self._outcomes: Counter[str] = Counter()

    def status(self) -> dict[str, Any]:
        return {
            "reader": "openai",
            "openaiModel": self.config.openai_model,
            "openaiRequests": self._requests,
            "openaiErrors": self._errors,
            "openaiLastError": self._last_error,
            "openaiOutcomes": dict(self._outcomes),
        }

    def start(self) -> None:
        if self._session is None:
            self._session = self._new_session()

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    def _new_session(self) -> aiohttp.ClientSession:
        return aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.config.openai_timeout_seconds),
        )

    async def read(self, local: PlateDetection) -> PlateDetection | None:
        crops = local.vote_crops or ((local.crop_jpeg,) if local.crop_jpeg else ())
        if not crops:
            return local
        # Direct reads outside a started worker own their session for the duration of the read.
        async with (
            nullcontext(self._session) if self._session is not None else self._new_session()
        ) as session:
            results = await asyncio.gather(
                *(self._read_crop(session, crop) for crop in crops[: self.config.openai_max_crops])
            )
        errors = [error for _, error in results if error]
        legible = {text for text, _ in results if text}
        plate = local
        if len(errors) == len(results):
            outcome = "fallback"
            LOG.warning(
                "OpenAI plate reader failed for %s (%s); keeping local read", local.text, errors[-1]
            )
        elif len(legible) != 1:
            outcome = "conflict" if legible else "unreadable"
            plate = None
        else:
            text = legible.pop()
            outcome = "confirmed" if text == local.text else "corrected"
            if text != local.text:
                candidates = [(text, local.confidence), (local.text, local.confidence)]
                candidates.extend(
                    candidate
                    for candidate in local.candidates
                    if candidate[0] not in {text, local.text}
                )
                plate = replace(local, text=text, candidates=candidates[:LPR_TOP_K])

        self._outcomes[outcome] += 1
        if plate is not None and plate.text != local.text:
            LOG.info("OpenAI plate reader %s %s -> %s", outcome, local.text, plate.text)
        else:
            LOG.info("OpenAI plate reader %s for %s", outcome, local.text)
        return plate

    async def _read_crop(
        self, session: aiohttp.ClientSession, crop: bytes
    ) -> tuple[str, str | None]:
        payload = {
            "model": self.config.openai_model,
            "temperature": 0,
            "max_tokens": _MAX_TOKENS,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read this license plate."},
                        {
                            "type": "image_url",
                            "image_url": {"url": await asyncio.to_thread(_image_url, crop)},
                        },
                    ],
                },
            ],
        }
        for fix in self._fixes:
            _OPENAI_FIXES[fix][1](payload)
        url, fallback_url = self._url, self._fallback_url
        if fallback_url is not None and fallback_url == self._last_url:
            url, fallback_url = fallback_url, url
        fixes: list[str] = []
        try:
            while True:
                self._requests += 1
                async with session.post(
                    url, json=payload, headers=self._headers, allow_redirects=False
                ) as reply:
                    if reply.status == 200:
                        text, error = await self._parse_plate(reply)
                        self._last_url = url
                        self._fixes.update(fixes)
                        if error is None:
                            return text, None
                        break
                    if reply.status == 404 and fallback_url is not None:
                        url, fallback_url = fallback_url, None
                        continue
                    body = await reply.text(errors="replace")
                    if reply.status in {400, 422}:
                        fix = _openai_fix(body, payload)
                        if fix is not None:
                            _OPENAI_FIXES[fix][1](payload)
                            fixes.append(fix)
                            continue
                    error = f"HTTP {reply.status}{self._error_detail(body)}"
                    break
        except TimeoutError:
            error = "request timed out"
        except aiohttp.ClientError as exc:
            # Provider bodies and exception strings can contain request credentials.
            error = type(exc).__name__

        self._errors += 1
        self._last_error = error
        return "", error

    def _error_detail(self, body: str) -> str:
        """The provider's error message, such as an unknown model, with the configured key redacted."""
        try:
            message = json.loads(body)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            return ""
        if not isinstance(message, str) or not message.strip():
            return ""
        if self.config.openai_api_key:
            message = message.replace(self.config.openai_api_key, "[redacted]")
        return f": {message.strip()[:200]}"

    async def _parse_plate(self, reply: aiohttp.ClientResponse) -> tuple[str, str | None]:
        """The normalized plate ("" when unreadable), or an error when the answer was cut off."""
        try:
            text, cut_off = _openai_answer(await reply.json(content_type=None))
            if cut_off:
                # A model that reasons until the limit says nothing about the plate.
                return "", f"model used all {_MAX_TOKENS} output tokens before answering"
            result = json.loads(_strip_think_and_fences(text))
        except (ValueError, AttributeError, KeyError, TypeError, RuntimeError):
            return "", None
        plate = result.get("plate") if isinstance(result, dict) else None
        if not isinstance(plate, str):
            return "", None
        plate = normalize_plate_text(
            plate,
            min_chars=self.config.min_plate_chars,
            max_chars=self.config.max_plate_chars,
        )
        return plate, None
