"""CPU YOLOX and int8 CLIP ONNX models for :func:`keystone_perception.local_models.local_models`.

ONNX Runtime and ``tokenizers`` load on first use, so importing this module does not
require the ``[onnx]`` extra. A host can pass ``session_factory`` to run the same
weights through its own execution providers (Keystone does, for OpenVINO).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import platform
import tempfile
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .model_assets import (
    CLIP_DIM,
    CLIP_HF_REPO,
    CLIP_HF_REVISION,
    CLIP_IMAGE_SIZE,
    CLIP_INT8_SHA256,
    YOLOX_SHA256,
    YOLOX_URLS,
)

LOG = logging.getLogger(__name__)

CPU_EP = "CPUExecutionProvider"
_CLIP_CONTEXT = 77
_CLIP_EOS_ID = 49407
_CLIP_MEAN = np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
_CLIP_STD = np.array((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)
_REF_ANALYZE_WIDTH = 960.0
_MIN_BOX_PX_AT_REF_WIDTH = 12.0

# COCO-80 class index -> (label, optional vehicle or animal subclass)
_COCO_LABELS: dict[int, tuple[str, str | None]] = {
    0: ("person", None),
    1: ("vehicle", "bike"),
    2: ("vehicle", "car"),
    3: ("vehicle", "motorcycle"),
    5: ("vehicle", "bus"),
    7: ("vehicle", "truck"),
    14: ("animal", "bird"),
    15: ("animal", "cat"),
    16: ("animal", "dog"),
    17: ("animal", "horse"),
    18: ("animal", "sheep"),
    19: ("animal", "cow"),
    21: ("animal", "bear"),
}

# Instruction sets that change the kernels and blocked weight layouts ONNX Runtime bakes into an
# ORT_ENABLE_ALL graph. Such a graph can load on a CPU without them and then fail every run.
_GRAPH_ISA_FLAGS = frozenset({
    "sse4_1", "sse4_2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512dq", "avx512vl",
    "avx512_vnni", "avx512_bf16", "avx512_fp16", "avx_vnni", "amx_tile", "amx_int8", "amx_bf16",
    "asimd", "asimddp", "i8mm", "bf16", "sve", "sve2",
})
_PROBE_DTYPES = {
    "tensor(float)": "float32", "tensor(float16)": "float16", "tensor(double)": "float64",
    "tensor(int64)": "int64", "tensor(int32)": "int32", "tensor(int8)": "int8", "tensor(uint8)": "uint8",
    "tensor(bool)": "bool",
}

SessionFactory = Callable[..., Any]


def download_verified(url: str, dest: Path, expected_sha256: str, *, timeout: float = 120) -> None:
    """Download ``url`` to ``dest`` and reject anything whose SHA-256 is not ``expected_sha256``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
    hasher = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as handle:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                hasher.update(chunk)
                handle.write(chunk)
        digest = hasher.hexdigest()
        if digest != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {digest}")
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _user_agent() -> str:
    from keystone_perception import __version__

    return f"keystone-perception/{__version__}"


def cpu_session(
    path: Path, *, threads: int, allow_spinning: bool, cache_dir: Path | None,
) -> Any:
    """An ONNX Runtime CPU session, reusing an optimized graph in ``cache_dir`` when it runs here."""
    import onnxruntime as ort

    return _cached_session(ort, path, threads, cache_dir, allow_spinning=allow_spinning)


def open_session(
    path: Path,
    *,
    threads: int,
    allow_spinning: bool,
    cache_dir: Path | None,
    label: str,
    kind: str,
    session_factory: SessionFactory | None,
) -> Any:
    if session_factory is None:
        return cpu_session(path, threads=threads, allow_spinning=allow_spinning, cache_dir=cache_dir)
    return session_factory(
        path, threads=threads, allow_spinning=allow_spinning, cache_dir=cache_dir, label=label, kind=kind,
    )


def _make_session_options(ort: Any, threads: int, *, allow_spinning: bool) -> Any:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    if not allow_spinning:
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opt_level = getattr(ort, "GraphOptimizationLevel", None)
    if opt_level is not None and hasattr(opt_level, "ORT_ENABLE_ALL"):
        opts.graph_optimization_level = opt_level.ORT_ENABLE_ALL
    return opts


@lru_cache(maxsize=1)
def _cpu_isa() -> str:
    """The CPU features an optimized graph depends on, so a disk cache moved to another host misses."""
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return platform.processor()
    for line in cpuinfo.splitlines():
        name, _, value = line.partition(":")
        if name.strip() in {"flags", "Features"}:
            return " ".join(sorted(_GRAPH_ISA_FLAGS.intersection(value.split())))
    return platform.processor()


def _probe_run(session: Any) -> None:
    """Run one zero-filled inference so a cached graph that loads but cannot run here is rebuilt."""
    feed = {}
    for node in session.get_inputs():
        dtype = _PROBE_DTYPES.get(node.type)
        if dtype is None:
            return
        shape = [dim if isinstance(dim, int) and dim > 0 else 1 for dim in node.shape]
        feed[node.name] = np.zeros(shape, dtype=dtype)
    session.run(None, feed)


def _cached_session(
    ort: Any, path: Path, threads: int, cache_dir: Path | None, *, allow_spinning: bool,
) -> Any:
    """Keep optimized CPU graphs specific to the source model, runtime and CPU."""
    providers = {"providers": [CPU_EP]}

    def load(source: Path, output: Path | None = None) -> Any:
        opts = _make_session_options(ort, threads, allow_spinning=allow_spinning)
        if output:
            opts.optimized_model_filepath = str(output)
        return ort.InferenceSession(str(source), opts, **providers)

    if cache_dir is None:
        return load(path)
    try:
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, platform.machine(), _cpu_isa(), providers)
        suffix = hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        graph = cache_dir / f"{path.stem}-{ort.__version__}-{suffix}.onnx"
        if graph.is_file():
            try:
                session = load(graph)
                _probe_run(session)
                return session
            except Exception:
                session = None
                LOG.warning("Rebuilding unusable optimized model %s", graph.name)
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
            output = Path(tmp) / graph.name
            session = load(path, output)
            try:
                output.replace(graph)
            except OSError:
                LOG.debug("Could not publish optimized model %s", graph.name)
            return session
    except Exception:
        LOG.debug("Optimized model cache unavailable for %s", path.name, exc_info=True)
    return load(path)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thresh]
    return keep


def _build_yolox_grids(input_size: int) -> tuple[np.ndarray, np.ndarray]:
    grids: list[np.ndarray] = []
    strides: list[np.ndarray] = []
    for stride in (8, 16, 32):
        side = input_size // stride
        yv, xv = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
        grid = np.stack((xv, yv), axis=2).reshape(1, -1, 2).astype(np.float32)
        grids.append(grid)
        strides.append(np.full((1, grid.shape[1], 1), stride, dtype=np.float32))
    return np.concatenate(grids, axis=1), np.concatenate(strides, axis=1)


@dataclass(frozen=True)
class Detection:
    object_type: str
    confidence: float
    box_norm: tuple[float, float, float, float]
    subclass: str | None = None


class YoloxLocalDetector:
    """Apache-2.0 YOLOX ONNX detector. Weights download on the first ``detect`` call."""

    def __init__(
        self,
        *,
        model_dir: Path,
        variant: str = "yolox_m",
        threads: int = 2,
        allow_spinning: bool = True,
        cache_dir: Path | None = None,
        confidence_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        session_factory: SessionFactory | None = None,
    ) -> None:
        if variant not in YOLOX_URLS:
            raise ValueError(f"Unsupported YOLOX variant {variant!r}; expected {sorted(YOLOX_URLS)}")
        self.model_dir = model_dir
        self.variant = variant
        self.url, self.input_size = YOLOX_URLS[variant]
        self.threads = max(1, threads)
        self.allow_spinning = allow_spinning
        self.cache_dir = cache_dir
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self._session_factory = session_factory
        self._session: Any = None
        self._input_name = "images"
        self._grids, self._strides = _build_yolox_grids(self.input_size)
        self._lock = asyncio.Lock()

    @property
    def model_path(self) -> Path:
        return self.model_dir / f"{self.variant}.onnx"

    async def detect(self, image_bytes: bytes) -> list[Detection]:
        async with self._lock:
            if self._session is None:
                await asyncio.to_thread(self._load_sync)
        return await asyncio.to_thread(self._detect_sync, image_bytes)

    def _load_sync(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        if not self.model_path.is_file():
            LOG.info("Downloading Apache-2.0 %s ONNX model -> %s", self.variant, self.model_path)
            download_verified(self.url, self.model_path, YOLOX_SHA256[self.variant])
        self._session = open_session(
            self.model_path, threads=self.threads, allow_spinning=self.allow_spinning,
            cache_dir=self.cache_dir, label=f"yolox:{self.variant}", kind="yolox",
            session_factory=self._session_factory,
        )
        self._input_name = self._session.get_inputs()[0].name

    def _detect_sync(self, image_bytes: bytes) -> list[Detection]:
        with Image.open(BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
        width, height = rgb.size
        if width <= 0 or height <= 0:
            return []
        ratio = min(self.input_size / width, self.input_size / height)
        new_w = max(1, int(round(width * ratio)))
        new_h = max(1, int(round(height * ratio)))
        resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114.0, dtype=np.float32)
        canvas[:new_h, :new_w, :] = np.asarray(resized, dtype=np.float32)[:, :, ::-1]
        blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None, ...])
        raw = self._session.run(None, {self._input_name: blob})[0]
        return self._decode(raw, ratio, width, height)

    def _decode(self, raw: np.ndarray, ratio: float, width: int, height: int) -> list[Detection]:
        preds = raw.copy()
        preds[..., :2] = (preds[..., :2] + self._grids) * self._strides
        preds[..., 2:4] = np.exp(np.clip(preds[..., 2:4], -10.0, 10.0)) * self._strides
        pred = preds[0]
        scores_mat = pred[:, 4:5] * pred[:, 5:]
        cls_ids = scores_mat.argmax(axis=1)
        scores = scores_mat[np.arange(scores_mat.shape[0]), cls_ids]
        mask = scores >= self.confidence_threshold
        if not np.any(mask):
            return []
        pred_f = pred[mask]
        cls_f = cls_ids[mask]
        scores_f = scores[mask]
        cx, cy, bw, bh = pred_f[:, 0], pred_f[:, 1], pred_f[:, 2], pred_f[:, 3]
        boxes = np.stack((
            np.clip((cx - bw * 0.5) / ratio, 0.0, width),
            np.clip((cy - bh * 0.5) / ratio, 0.0, height),
            np.clip((cx + bw * 0.5) / ratio, 0.0, width),
            np.clip((cy + bh * 0.5) / ratio, 0.0, height),
        ), axis=1)
        grouped: dict[str, list[int]] = {}
        for idx, cid in enumerate(cls_f.tolist()):
            mapped = _COCO_LABELS.get(int(cid))
            if mapped is not None:
                grouped.setdefault(mapped[0], []).append(idx)
        min_side = _MIN_BOX_PX_AT_REF_WIDTH * min(1.0, width / _REF_ANALYZE_WIDTH)
        out: list[Detection] = []
        for indices in grouped.values():
            idx_arr = np.array(indices, dtype=np.int64)
            for k in _nms(boxes[idx_arr], scores_f[idx_arr], self.nms_threshold):
                orig = int(idx_arr[k])
                x1, y1, x2, y2 = boxes[orig].tolist()
                if (x2 - x1) < min_side or (y2 - y1) < min_side:
                    continue
                _label, subtype = _COCO_LABELS[int(cls_f[orig])]
                out.append(Detection(
                    object_type=_label,
                    confidence=float(scores_f[orig]),
                    box_norm=(x1 / width, y1 / height, x2 / width, y2 / height),
                    subclass=subtype if _label == "animal" else None,
                ))
        return out


@dataclass(frozen=True)
class ClipModelConfig:
    model_dir: str
    quantization: str = "int8"
    threads: int = 2
    lazy_text_model: bool = True


def _clip_text_inputs(sess: Any) -> tuple[Any, Any]:
    inputs = {inp.name: inp for inp in sess.get_inputs()}
    mask = inputs.pop("attention_mask", None)
    return next(iter(inputs.values())), mask


def _clip_text_feed(
    inputs: tuple[Any, Any], sequences: Sequence[Sequence[int]], *, pad_id: int, min_length: int = 1,
) -> dict[str, np.ndarray]:
    tokens, attention_mask = inputs
    length = tokens.shape[1]
    if not isinstance(length, int):
        length = max(min_length, max(map(len, sequences)))
    ids_dtype = np.int32 if tokens.type == "tensor(int32)" else np.int64
    ids = np.full((len(sequences), length), pad_id, dtype=ids_dtype)
    mask = None
    if attention_mask is not None:
        mask_dtype = np.int32 if attention_mask.type == "tensor(int32)" else np.int64
        mask = np.zeros(ids.shape, dtype=mask_dtype)
    for row, seq in enumerate(sequences):
        width = min(len(seq), length)
        ids[row, :width] = seq[:width]
        if len(seq) > length:
            ids[row, length - 1] = seq[-1]  # Preserve EOS if a custom graph has a shorter context.
        if mask is not None:
            mask[row, :width] = 1
    feed = {tokens.name: ids}
    if mask is not None:
        feed[attention_mask.name] = mask
    return feed


def _preprocess_clip(img: Image.Image) -> np.ndarray:
    rgb = img.convert("RGB")
    w, h = rgb.size
    scale = CLIP_IMAGE_SIZE / min(w, h)
    rgb = rgb.resize(
        (max(CLIP_IMAGE_SIZE, round(w * scale)), max(CLIP_IMAGE_SIZE, round(h * scale))),
        Image.Resampling.BICUBIC,
    )
    rw, rh = rgb.size
    left = (rw - CLIP_IMAGE_SIZE) // 2
    top = (rh - CLIP_IMAGE_SIZE) // 2
    rgb = rgb.crop((left, top, left + CLIP_IMAGE_SIZE, top + CLIP_IMAGE_SIZE))
    pixels = (np.asarray(rgb, dtype=np.float32) / 255.0 - _CLIP_MEAN) / _CLIP_STD
    return pixels.transpose(2, 0, 1)


class ClipLocalEmbedder:
    """int8 CLIP ViT-L/14. The text encoder loads on the first text call, not at startup."""

    model_name = "clip-ViT-L-14"
    dimensions = CLIP_DIM
    cache_id = f"clip:{CLIP_HF_REPO}:openai-vit-l-14:int8"
    quantization = "int8"

    def __init__(
        self,
        config: ClipModelConfig,
        *,
        cache_dir: Path | None = None,
        allow_spinning: bool = True,
        session_factory: SessionFactory | None = None,
    ) -> None:
        if config.quantization != "int8":
            raise ValueError(f"perception CLIP quantization must be int8 (got {config.quantization!r})")
        self.config = config
        self.cache_dir = cache_dir
        self.allow_spinning = allow_spinning
        self.model_dir = Path(config.model_dir)
        self._session_factory = session_factory
        self._tokenizer_path = self.model_dir / "tokenizer.json"
        self._text_path = self.model_dir / "onnx/text_model_int8.onnx"
        self._vision_path = self.model_dir / "onnx/vision_model_int8.onnx"
        self._tokenizer: Any = None
        self._text_sess: Any = None
        self._vision_sess: Any = None
        self._lock = asyncio.Lock()
        self._text_lock = asyncio.Lock()
        self._ready = False

    @property
    def text_model_loaded(self) -> bool:
        return self._text_sess is not None

    async def prepare(self) -> None:
        if self._ready:
            return
        async with self._lock:
            if self._ready:
                return
            await asyncio.to_thread(self._load_vision_sync)
            self._ready = True

    def _ensure_files_sync(self) -> None:
        for rel, digest in CLIP_INT8_SHA256.items():
            target = self.model_dir / rel
            if not target.is_file():
                url = f"https://huggingface.co/{CLIP_HF_REPO}/resolve/{CLIP_HF_REVISION}/{rel}"
                download_verified(url, target, digest, timeout=600)

    def _open(self, path: Path, *, kind: str) -> Any:
        return open_session(
            path, threads=self.config.threads, allow_spinning=self.allow_spinning, cache_dir=self.cache_dir,
            label=f"clip:{kind}", kind=f"clip-{kind}", session_factory=self._session_factory,
        )

    def _load_vision_sync(self) -> None:
        self._ensure_files_sync()
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(_CLIP_CONTEXT)
        self._vision_sess = self._open(self._vision_path, kind="vision")
        if not self.config.lazy_text_model:
            self._text_sess = self._open(self._text_path, kind="text")

    async def embed_text(self, text: str) -> list[float]:
        return (await self.embed_texts_batch([text]))[0]

    async def embed_texts_batch(self, texts: Sequence[str], *, batch_size: int = 128) -> list[list[float]]:
        if not texts:
            return []
        sess = await self._acquire_text_session()
        return await asyncio.to_thread(self._encode_texts_sync, list(texts), sess, batch_size)

    async def _acquire_text_session(self) -> Any:
        await self.prepare()
        async with self._text_lock:
            if self._text_sess is None:
                self._text_sess = await asyncio.to_thread(self._open, self._text_path, kind="text")
            return self._text_sess

    def _encode_texts_sync(self, texts: list[str], sess: Any, batch_size: int) -> list[list[float]]:
        inputs = _clip_text_inputs(sess)
        output_name = _output_name(sess, "text_embeds")
        token_to_id = getattr(self._tokenizer, "token_to_id", None)
        eos_id = token_to_id("<|endoftext|>") if callable(token_to_id) else None
        if eos_id is None:
            eos_id = _CLIP_EOS_ID
        encode_batch = getattr(self._tokenizer, "encode_batch", None)
        step = 1 if inputs[0].shape[0] == 1 else max(1, int(batch_size))
        rows: list[list[float]] = []
        for start in range(0, len(texts), step):
            chunk = [str(text).lower() for text in texts[start : start + step]]
            encodings = encode_batch(chunk) if callable(encode_batch) else [self._tokenizer.encode(text) for text in chunk]
            embeds = sess.run([output_name], _clip_text_feed(inputs, [enc.ids for enc in encodings], pad_id=eos_id))[0]
            rows.extend(row.tolist() for row in embeds)
        return rows

    async def embed_image_crops(
        self, image_bytes: bytes, regions: list[tuple[float, float, float, float]],
    ) -> list[list[float]]:
        await self.prepare()
        return await asyncio.to_thread(self._encode_crops_sync, image_bytes, regions)

    def _encode_crops_sync(
        self, image_bytes: bytes, regions: list[tuple[float, float, float, float]],
    ) -> list[list[float]]:
        with Image.open(BytesIO(image_bytes)) as img:
            img.load()
            w, h = img.size
            tensors = []
            for x1, y1, x2, y2 in regions or [(0.0, 0.0, 1.0, 1.0)]:
                left = max(0, min(w - 1, int(x1 * w)))
                top = max(0, min(h - 1, int(y1 * h)))
                right = max(left + 1, min(w, round(x2 * w)))
                bottom = max(top + 1, min(h, round(y2 * h)))
                tensors.append(_preprocess_clip(img.crop((left, top, right, bottom))))
        return [row.tolist() for row in self._run_vision(np.stack(tensors).astype(np.float32))]

    def _run_vision(self, batch: np.ndarray) -> np.ndarray:
        sess = self._vision_sess
        image_input = sess.get_inputs()[0]
        output_name = _output_name(sess, "image_embeds")
        provider = str(getattr(sess, "provider", ""))
        if len(batch) > 1 and (image_input.shape[0] == 1 or "MIGraphX" in provider):
            return np.concatenate([
                sess.run([output_name], {image_input.name: image[None]})[0] for image in batch
            ])
        return sess.run([output_name], {image_input.name: batch})[0]

    async def close(self) -> None:
        self._text_sess = None
        self._vision_sess = None
        self._tokenizer = None
        self._ready = False


def _output_name(sess: Any, preferred: str) -> str:
    names = [out.name for out in sess.get_outputs()]
    return preferred if preferred in names else names[0]
