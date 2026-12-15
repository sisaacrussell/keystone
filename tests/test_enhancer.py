"""Non-face crop enhancement and optional Real-ESRGAN lifecycle."""

import weakref
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from keystone import enhancer
from keystone.config import EnhanceConfig
from keystone.ort_runtime import CPU_EP, OPENVINO_EP, guard_session


def _crop():
    img = Image.new("RGB", (80, 24), (120, 120, 120))
    ImageDraw.Draw(img).text((4, 5), "8PQT803", fill=(85, 85, 85))
    buf = BytesIO()
    img.save(buf, "PNG")
    return img, buf.getvalue()


def test_plate_helper_increases_local_contrast_and_preserves_source():
    img, data = _crop()
    result = enhancer.enhance_plate_crop(img)
    assert result.size == (240, 72)
    assert result.tobytes() == enhancer.enhance_plate_crop(data).tobytes()
    plain = img.resize(result.size, Image.Resampling.LANCZOS)
    assert np.ptp(np.asarray(result)) > np.ptp(np.asarray(plain))
    assert img.tobytes() == Image.open(BytesIO(data)).tobytes()


@pytest.mark.parametrize("kind", ["plate", "object"])
async def test_optional_sr_works_offline_with_cooldown(tmp_path, monkeypatch, kind):
    cfg = EnhanceConfig(model_dir=str(tmp_path), auto_download=True)
    e = enhancer.ImageEnhancer(cfg, plate_sr=True)
    attempts = []

    def offline(url, dest):
        attempts.append(url)
        raise OSError("offline")

    monkeypatch.setattr(enhancer, "_download", offline)
    _, data = _crop()
    first = await e.enhance(data, kind=kind)
    assert first == e.enhance_sync(data, kind=kind)
    assert Image.open(BytesIO(first)).size == (240, 72)
    assert attempts == [enhancer.PLATE_SR_X4.url]
    assert not e.loaded and e.fallbacks == 2
    assert not list(tmp_path.rglob("*.part"))


def test_sr_model_is_opt_in_and_shared_across_threads(tmp_path, monkeypatch):
    _, data = _crop()
    cfg = EnhanceConfig(model_dir=str(tmp_path), auto_download=False)
    sessions = []

    class Session:
        def run(self, outputs, feeds):
            x = feeds["input"]
            assert x.shape == (1, 3, 24, 80) and x.dtype == np.float32
            return [x.repeat(4, axis=2).repeat(4, axis=3)]

    def load(path, **kwargs):
        assert kwargs["allow_openvino"]
        sessions.append(path)
        return guard_session(Session(), label=kwargs["label"], provider=CPU_EP), CPU_EP

    monkeypatch.setattr(enhancer, "create_onnx_session", load)
    monkeypatch.setattr(enhancer, "ensure_enhance_model", lambda spec, path, **kw: path / spec.filename)
    offline = enhancer.ImageEnhancer(cfg)
    offline.enhance_sync(data, kind="plate")
    assert not sessions
    runner = enhancer.ImageEnhancer(cfg, plate_sr=True)
    with ThreadPoolExecutor(2) as pool:
        images = list(pool.map(lambda kind: runner.enhance_sync(data, kind=kind), ["plate", "object"]))
    assert len(sessions) == 1 and runner.loads == 1
    assert images[0] == images[1] and Image.open(BytesIO(images[0])).size == (320, 96)
    assert runner.status()["plateSrLoaded"] and not runner.status()["modelLoaded"]
    assert runner.unload_if_idle(now=runner._last_used + runner.idle_unload_seconds + 1)
    assert not runner.loaded


def test_openvino_inference_failure_retries_and_reuses_cpu(monkeypatch, tmp_path):
    runner = enhancer.ImageEnhancer(EnhanceConfig(model_dir=str(tmp_path)), plate_sr=True)
    attempts = []
    failed_refs = []
    released_before_cpu = None

    class Session:
        def __init__(self, gpu):
            self.gpu = gpu

        def run(self, outputs, feeds):
            if self.gpu:
                raise RuntimeError("device failed at inference")
            return [feeds["input"].repeat(4, axis=2).repeat(4, axis=3)]

    def load(path, *, allow_openvino, **kwargs):
        nonlocal released_before_cpu
        attempts.append(allow_openvino)
        if not allow_openvino and failed_refs:
            released_before_cpu = tuple(ref() is None for ref in failed_refs)
        provider = f"{OPENVINO_EP}(GPU)" if allow_openvino else CPU_EP
        raw = Session(allow_openvino)
        guarded = guard_session(raw, label=kwargs["label"], provider=provider)
        if allow_openvino:
            failed_refs.extend((weakref.ref(guarded), weakref.ref(raw)))
        return guarded, provider

    monkeypatch.setattr(enhancer, "create_onnx_session", load)
    monkeypatch.setattr(enhancer, "ensure_enhance_model", lambda spec, path, **kw: path / spec.filename)
    _, data = _crop()
    for _ in range(2):
        runner.enhance_sync(data, kind="plate")
    assert attempts == [True, False] and runner.fallbacks == 0
    assert released_before_cpu == (True, True)
    assert runner.status()["plateSrProvider"] == CPU_EP
    assert runner._sr_session.requested_provider == f"{OPENVINO_EP}(GPU)"
    assert runner._sr_session.fallback_reason == "Inference failed: device failed at inference"
