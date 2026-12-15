"""Verify YOLOX animal candidates and spot small wildlife with the shared search CLIP encoder."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence

import numpy as np
from keystone_perception.reflection import _is_reflection, _reflection_indices  # noqa: F401 - re-exported

from .aiport_detector import (
    Detection,
    _iou_norm,
    box_norm_to_1000,
    center_crop_box,
)
from .aiport_motion import Box
from .aiport_package import pad_box_norm
from .config import AiPortConfig
from .embedder import Embedder, OllamaTextEmbedder, l2_normalize

LOG = logging.getLogger(__name__)
AnimalDecision = tuple[float, Box, bool]

_WILDLIFE_POSITIVE_PROMPTS: tuple[str, ...] = (
    "a photo of a squirrel",
    "a photo of a bird",
    "a photo of a cat",
    "a photo of a dog",
    "a photo of a rabbit",
    "a photo of a raccoon",
    "a photo of a fox",
    "a photo of a deer",
    "a photo of a small wild animal",
)
_WILDLIFE_NEGATIVE_PROMPTS: tuple[str, ...] = (
    "a photo of a person",
    "a photo of a car or vehicle",
    "a photo of tree branches and green leaves",
    "a photo of a tree trunk and bark",
    "a photo of shrubs, bushes, and rocks",
    "a photo of empty ground, mulch, or dirt",
    "a photo of shadows and sunlight",
    "a photo of shadows on concrete, pavement, or patio tiles",
    "a photo of sunlight glare or lens flare",
    "a photo of outdoor patio furniture or a fence",
    "a photo of a roof, shed, or house wall",
    "a photo of a garden light or yard object",
    "a photo of a spiderweb or cobweb",
    "a photo of a dark empty yard at night",
)
_SPOTTER_MIN_POS = 0.20
_SPOTTER_MIN_MARGIN = 0.022
_SPOTTER_MAX_BG_COS = 0.92
# Crops >= 95% CLIP-similar to the quiet background are illumination or flare shifts, not arrivals.
_SPOTTER_MAX_BG_COS_HARD = 0.95
_SPOTTER_MIN_BG_GAIN = 0.015
# Even when moving clouds or tree shadows lower visual similarity below _SPOTTER_MAX_BG_COS,
# a real animal entering the crop must make it more animal-like than the quiet background.
_SPOTTER_MIN_REF_GAIN = 0.005
_SPOTTER_MIN_REF_MARGIN_GAIN = 0.020
# Without a quiet reference (e.g. right after a scene transition on a windy camera), require a
# strong animal match so static rocks, railings, and shadows cannot trigger blindly.
_SPOTTER_UNREF_MIN_POS = 0.24
_SPOTTER_UNREF_MIN_MARGIN = 0.050
# CLIP spotting targets small non-COCO wildlife YOLOX misses; larger blobs are usually lighting
# shifts, lens flare, or close-up spiderwebs (common large animals are detected by YOLOX directly).
_SPOTTER_MAX_AREA_FRAC = 0.04
_SPOTTER_MIN_CROP_PX = 112
_SPOTTER_PAD_SCALE = 1.5
# Cap below SmartDetectTracker.instant_confirm_conf (0.80) so CLIP-only finds always need 2 frames.
_SPOTTER_CONF_FLOOR = 0.58
_SPOTTER_CONF_CEIL = 0.75

def _square_context_crop(
    box: Box, img_size: tuple[int, int], *, pad_scale: float = _SPOTTER_PAD_SCALE, min_px: int = _SPOTTER_MIN_CROP_PX,
) -> Box:
    """Square normalized crop centered on ``box`` with enough context for CLIP."""
    img_w, img_h = img_size
    if img_w <= 0 or img_h <= 0:
        return box
    x1, y1, x2, y2 = box
    side = max(float(min_px), max((x2 - x1) * img_w, (y2 - y1) * img_h) * pad_scale)
    side = min(side, float(img_w), float(img_h))
    return center_crop_box(box, side / img_w, side / img_h)


async def _encode_prompts(embedder: Embedder, texts: Sequence[str]) -> np.ndarray:
    batch = getattr(embedder, "embed_texts_batch", None)
    rows = await batch(texts) if batch else [await embedder.embed_text(text) for text in texts]
    if len(rows) != len(texts):
        raise ValueError("Missing CLIP text embeddings")
    return np.asarray([l2_normalize(row) for row in rows], dtype=np.float32)


class AnimalVerifier:
    def __init__(self, config: AiPortConfig, embedder: Embedder | None) -> None:
        self.config = config
        self.embedder = embedder
        self._prompts: np.ndarray | None = None
        self._pending: asyncio.Task[list[bool] | None] | None = None
        self._retry_after = 0.0
        self.checked = self.rejected = self.cached = self.unverified = 0

    def status(self) -> dict[str, int | bool]:
        return {
            "enabled": self.config.animal_clip_verify, "promptsReady": self._prompts is not None,
            "checked": self.checked, "rejected": self.rejected, "cached": self.cached, "unverified": self.unverified,
        }

    async def close(self) -> None:
        if self._pending is not None:
            # Cancelling to_thread would leave its native encoder using a closing session.
            await asyncio.shield(self._pending)

    async def _check(self, frame: bytes, boxes: list[Box], recent: list[AnimalDecision], now: float) -> list[bool] | None:
        assert self.embedder is not None
        split = len(self.config.animal_clip_positive_prompts)
        try:
            if self._prompts is None:
                texts = self.config.animal_clip_positive_prompts + self.config.animal_clip_negative_prompts
                self._prompts = await _encode_prompts(self.embedder, texts)
            crops = await self.embedder.embed_image_crops(frame, [pad_box_norm(box, margin=0.25) for box in boxes])
            if len(crops) != len(boxes):
                raise ValueError("Missing CLIP image embeddings")
            scores = np.asarray([l2_normalize(row) for row in crops], dtype=np.float32) @ self._prompts.T
            margin = scores[:, :split].max(axis=1) - scores[:, split:].max(axis=1)
            keep = (margin >= self.config.animal_clip_min_margin).tolist()
            if self.config.animal_clip_cache_seconds:
                recent.extend((now, box, vote) for box, vote in zip(boxes, keep, strict=True))
                del recent[:-16]
            self.checked += len(keep)
            self.rejected += keep.count(False)
            return keep
        except Exception as exc:
            self._retry_after = time.monotonic() + 60
            LOG.warning("CLIP animal verification unavailable (%s); retrying in 60s", type(exc).__name__)
            return None
        finally:
            self._pending = None

    async def filter(
        self, frame: bytes, detections: list[Detection], recent: list[AnimalDecision], now: float,
        *, filter_fn: Callable[[Detection], bool] | None = None,
    ) -> list[Detection]:
        """Use only the current camera's cached decisions. Excess or late candidates pass through."""
        if not self.config.animal_clip_verify:
            return detections
        animals = [i for i, det in enumerate(detections)
                   if det.object_type == "animal" and not det.clip_verified
                   and (filter_fn is None or filter_fn(det))]
        if not animals:
            return detections
        if self.embedder is None or isinstance(self.embedder, OllamaTextEmbedder):
            self.unverified += len(animals)
            return detections

        rejected, pending = set(), []
        for i in animals:
            vote = next((keep for stamp, box, keep in reversed(recent)
                         if 0 <= now - stamp < self.config.animal_clip_cache_seconds
                         and _iou_norm(box, detections[i].box_norm) >= 0.8), None)
            if vote is None:
                pending.append(i)
            else:
                self.cached += 1
                if not vote:
                    rejected.add(i)

        if pending and self._pending is None and time.monotonic() >= self._retry_after:
            batch = pending[:2]
            self._pending = asyncio.create_task(self._check(frame, [detections[i].box_norm for i in batch], recent, now))
            try:
                # The encoder may still be running in a thread after the caller times out.
                # Keep its slot until completion so other cameras never queue behind it.
                votes = await asyncio.wait_for(asyncio.shield(self._pending), self.config.animal_clip_timeout_seconds)
            except TimeoutError:
                votes = None
            if votes is not None:
                rejected.update(i for i, keep in zip(batch, votes, strict=True) if not keep)
                pending = pending[len(batch):]
        self.unverified += len(pending)
        return [d for i, d in enumerate(detections) if i not in rejected] if rejected else detections


class ClipAnimalSpotter:
    """Classify small unexplained foreground-motion blobs with CLIP to catch non-COCO wildlife."""

    def __init__(self, config: AiPortConfig, embedder: Embedder | None) -> None:
        self.config = config
        self.embedder = embedder
        self._prompts: np.ndarray | None = None
        self._pending: asyncio.Task[list[Detection] | None] | None = None
        self._retry_after = 0.0
        self.checked = self.matched = self.rejected = self.skipped = 0
        self.reflections = 0

    @property
    def enabled(self) -> bool:
        return bool(
            self.config.motion_crops
            and self.config.motion_crop_clip_animals
            and "animal" in self.config.motion_crop_types
            and self.embedder is not None
            and not isinstance(self.embedder, OllamaTextEmbedder)
        )

    def status(self) -> dict[str, int | bool]:
        return {
            "enabled": self.enabled,
            "promptsReady": self._prompts is not None,
            "checked": self.checked,
            "matched": self.matched,
            "rejected": self.rejected,
            "reflections": self.reflections,
            "skipped": self.skipped,
        }

    async def close(self) -> None:
        if self._pending is not None:
            await asyncio.shield(self._pending)

    async def _run(
        self, image: bytes, ref_image: bytes | None, boxes: list[Box], img_size: tuple[int, int],
    ) -> list[Detection] | None:
        assert self.embedder is not None
        split = len(_WILDLIFE_POSITIVE_PROMPTS)
        try:
            if self._prompts is None:
                self._prompts = await _encode_prompts(
                    self.embedder, _WILDLIFE_POSITIVE_PROMPTS + _WILDLIFE_NEGATIVE_PROMPTS
                )
            padded = [_square_context_crop(box, img_size) for box in boxes]
            curr_rows = await self.embedder.embed_image_crops(image, padded)
            if len(curr_rows) != len(boxes):
                raise ValueError("Missing CLIP image embeddings")
            ref_rows = await self.embedder.embed_image_crops(ref_image, padded) if ref_image else None
            if ref_rows is not None and len(ref_rows) != len(boxes):
                ref_rows = None

            curr_vecs = np.asarray([l2_normalize(row) for row in curr_rows], dtype=np.float32)
            curr_scores = curr_vecs @ self._prompts.T
            ref_vecs = (
                np.asarray([l2_normalize(row) for row in ref_rows], dtype=np.float32)
                if ref_rows is not None else None
            )
            ref_scores = ref_vecs @ self._prompts.T if ref_vecs is not None else None

            candidates: list[tuple[float, int, Box]] = []
            for idx, box in enumerate(boxes):
                self.checked += 1
                curr_pos = float(curr_scores[idx, :split].max())
                margin = curr_pos - float(curr_scores[idx, split:].max())
                if ref_vecs is not None and ref_scores is not None:
                    cos_bg = float(curr_vecs[idx] @ ref_vecs[idx])
                    ref_pos = float(ref_scores[idx, :split].max())
                    ref_margin = ref_pos - float(ref_scores[idx, split:].max())
                    gain = curr_pos - ref_pos
                    margin_gain = margin - ref_margin
                    # Unchanged scenery stays close to reference; moving shadows, lens flare, or
                    # wind-shaken bushes/rocks also fail to increase animal likeness over quiet bg.
                    if (
                        cos_bg > _SPOTTER_MAX_BG_COS_HARD
                        or (cos_bg > _SPOTTER_MAX_BG_COS and gain < _SPOTTER_MIN_BG_GAIN)
                        or gain < _SPOTTER_MIN_REF_GAIN
                        or margin_gain < _SPOTTER_MIN_REF_MARGIN_GAIN
                    ):
                        self.rejected += 1
                        continue
                    min_pos, min_margin = _SPOTTER_MIN_POS, _SPOTTER_MIN_MARGIN
                else:
                    min_pos, min_margin = _SPOTTER_UNREF_MIN_POS, _SPOTTER_UNREF_MIN_MARGIN
                if curr_pos < min_pos or margin < min_margin:
                    self.rejected += 1
                    continue
                conf = min(
                    _SPOTTER_CONF_CEIL,
                    max(_SPOTTER_CONF_FLOOR, _SPOTTER_CONF_FLOOR + (margin - _SPOTTER_MIN_MARGIN) * 3.0),
                )
                candidates.append((conf, idx, box))
            # Only decode the frames again for likely animals. Check the original motion
            # boxes before deduplication so glare cannot displace a nearby real animal.
            if candidates and ref_image and ref_vecs is not None:
                glare = await asyncio.to_thread(
                    _reflection_indices, image, ref_image, [box for _, _, box in candidates],
                )
                self.rejected += len(glare)
                self.reflections += len(glare)
                candidates = [item for i, item in enumerate(candidates) if i not in glare]

            # Two nearby blobs on one animal can share overlapping padded CLIP crops; keep only
            # the strongest detection per overlapping context crop so one animal gets one track.
            candidates.sort(key=lambda item: item[0], reverse=True)
            kept_crops: list[Box] = []
            found: list[Detection] = []
            for conf, idx, box in candidates:
                crop = padded[idx]
                if any(_iou_norm(crop, prev) >= 0.15 for prev in kept_crops):
                    continue
                kept_crops.append(crop)
                found.append(
                    Detection("animal", conf, box_norm_to_1000(box), box, from_crop=True, clip_verified=True)
                )
            self.matched += len(found)
            return found
        except Exception as exc:
            self._retry_after = time.monotonic() + 60
            LOG.warning("CLIP small-animal spotting unavailable (%s); retrying in 60s", type(exc).__name__)
            return None
        finally:
            self._pending = None

    async def spot(
        self, image: bytes, ref_image: bytes | None, boxes: Sequence[Box], *, img_size: tuple[int, int],
    ) -> list[Detection]:
        """Classify up to two small candidate boxes; skips rather than queueing when CLIP is busy."""
        if not boxes or not self.enabled:
            return []
        batch: list[Box] = []
        for box in boxes:
            if max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]) > _SPOTTER_MAX_AREA_FRAC:
                self.checked += 1
                self.rejected += 1
            else:
                batch.append(box)
                if len(batch) == 2:
                    break
        if not batch:
            return []
        if self._pending is not None or time.monotonic() < self._retry_after:
            self.skipped += len(batch)
            return []
        self._pending = asyncio.create_task(self._run(image, ref_image, batch, img_size))
        try:
            result = await asyncio.wait_for(asyncio.shield(self._pending), self.config.animal_clip_timeout_seconds)
        except TimeoutError:
            self.skipped += len(batch)
            return []
        return result or []
