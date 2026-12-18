import hashlib
import sys
import types
from importlib.metadata import PackageNotFoundError, distribution, entry_points
from pathlib import Path

import numpy as np
import pytest

from keystone_perception.local_models import local_models
from keystone_perception.onnx_adapters import onnx_available
from keystone_perception.onnx_models import (
    ClipLocalEmbedder,
    YoloxLocalDetector,
    _make_session_options,
    download_verified,
)


@pytest.mark.skipif(not onnx_available(), reason="constructing the adapters checks for the onnx extra")
def test_factories_do_not_download_or_need_a_session(tmp_path):
    models = local_models(tmp_path, env={})
    detector = models["detectors"]["yolox"]()
    embedder = models["embedders"]["clip"]()
    assert isinstance(detector.detector, YoloxLocalDetector)
    assert detector.detector.model_path == tmp_path / "yolox" / "yolox_m.onnx"
    assert isinstance(embedder.model, ClipLocalEmbedder)
    assert embedder.model.quantization == "int8"
    assert embedder.model.config.threads == detector.detector.threads == 2
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("env", "variant", "threads", "spinning"),
    [
        ({"PERCEPTION_YOLOX_VARIANT": "yolox_s", "PERCEPTION_ORT_THREADS": "1"}, "yolox_s", 1, False),
        ({"PERCEPTION_ORT_SPINNING": "0"}, "yolox_m", 2, False),
    ],
)
@pytest.mark.skipif(not onnx_available(), reason="constructing the adapters checks for the onnx extra")
def test_environment_sizes_the_models(tmp_path, env, variant, threads, spinning):
    models = local_models(tmp_path, env=env)
    yolox = models["detectors"]["yolox"]().detector
    clip = models["embedders"]["clip"]().model
    assert yolox.variant == variant and yolox.threads == clip.config.threads == threads
    assert yolox.allow_spinning is clip.allow_spinning is spinning


def test_bad_environment_fails_at_startup(tmp_path):
    with pytest.raises(ValueError, match="PERCEPTION_YOLOX_VARIANT"):
        local_models(tmp_path, env={"PERCEPTION_YOLOX_VARIANT": "yolox_x"})


def test_package_entry_point_is_registered_when_this_distribution_is_installed():
    try:
        dist = distribution("keystone-perception")
    except PackageNotFoundError:
        pytest.skip("keystone-perception is not installed as its own distribution")
    names = {ep.value for ep in dist.entry_points if ep.group == "keystone_perception.local_models"}
    assert "keystone_perception.local_models:local_models" in names
    # The same group is visible to the server.
    visible = {ep.value for ep in entry_points(group="keystone_perception.local_models")}
    assert "keystone_perception.local_models:local_models" in visible


def test_download_verified_checks_sha256(tmp_path, monkeypatch):
    body = b"weights"

    class Resp:
        def __init__(self):
            self._left = body

        def read(self, _n):
            chunk, self._left = self._left, b""
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr("keystone_perception.onnx_models.urllib.request.urlopen", lambda *_a, **_k: Resp())
    dest = tmp_path / "model.onnx"
    digest = hashlib.sha256(body).hexdigest()
    download_verified("https://example.invalid/model.onnx", dest, digest)
    assert dest.read_bytes() == body
    with pytest.raises(RuntimeError, match="SHA-256"):
        download_verified("https://example.invalid/model.onnx", tmp_path / "other.onnx", "0" * 64)
    assert not (tmp_path / "other.onnx").exists()
    assert not list(tmp_path.glob("*.part"))


def test_yolox_decode_keeps_a_person_and_an_animal_subclass():
    det = YoloxLocalDetector(model_dir=Path("/nonexistent"), variant="yolox_tiny")
    count = det._grids.shape[1]
    raw = np.zeros((1, count, 85), dtype=np.float32)
    raw[0, 0, 0:4] = (10, 10, np.log(20), np.log(20))
    raw[0, 0, 4] = 0.9
    raw[0, 0, 5] = 1.0  # COCO person
    raw[0, 1, 0:4] = (20, 20, np.log(10), np.log(10))
    raw[0, 1, 4] = 0.8
    raw[0, 1, 5 + 16] = 1.0  # COCO dog
    found = {item.object_type: item for item in det._decode(raw, 1.0, 416, 416)}
    assert found["person"].subclass is None and found["person"].confidence == pytest.approx(0.9)
    assert found["animal"].subclass == "dog"
    assert found["person"].box_norm[2] == pytest.approx(160 / 416)


def test_cpu_session_options_can_disable_spinning():
    ort = pytest.importorskip("onnxruntime")
    quiet = _make_session_options(ort, 1, allow_spinning=False)
    assert quiet.intra_op_num_threads == 1
    assert quiet.get_session_config_entry("session.intra_op.allow_spinning") == "0"


@pytest.mark.skipif(not onnx_available(), reason="needs the onnx extra")
async def test_clip_loads_vision_before_text(tmp_path, monkeypatch):
    loaded: list[str] = []

    class Session:
        def __init__(self, path, opts=None, providers=None):
            loaded.append(Path(path).name)
            self.is_text = Path(path).name.startswith("text_model")

        def get_inputs(self):
            if self.is_text:
                return [
                    types.SimpleNamespace(name="input_ids", shape=["batch", "sequence"], type="tensor(int64)"),
                    types.SimpleNamespace(name="attention_mask", shape=["batch", "sequence"], type="tensor(int64)"),
                ]
            return [types.SimpleNamespace(name="pixel_values", shape=["batch", 3, 224, 224], type="tensor(float)")]

        def get_outputs(self):
            name = "text_embeds" if self.is_text else "image_embeds"
            return [types.SimpleNamespace(name=name)]

        def run(self, outputs, feed):
            if self.is_text:
                ids = feed["input_ids"]
                vec = np.ones((len(ids), ClipLocalEmbedder.dimensions), dtype=np.float32)
                return [vec]
            n = feed["pixel_values"].shape[0]
            return [np.ones((n, ClipLocalEmbedder.dimensions), dtype=np.float32)]

    class Options:
        intra_op_num_threads = 1
        inter_op_num_threads = 1
        log_severity_level = 0

        def add_session_config_entry(self, _key, _value):
            return None

    fake = types.SimpleNamespace(
        __version__="test",
        SessionOptions=Options,
        InferenceSession=Session,
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=_Tokenizer))
    for rel in ("tokenizer.json", "onnx/text_model_int8.onnx", "onnx/vision_model_int8.onnx"):
        target = tmp_path / "clip" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")

    model = local_models(tmp_path, cache_dir=tmp_path / "cache", env={})["embedders"]["clip"]()
    await model.model.prepare()
    assert loaded == ["vision_model_int8.onnx"] and model.model.text_model_loaded is False
    vector = await model.embed_text("a dog")
    assert len(vector) == ClipLocalEmbedder.dimensions
    assert loaded[1].startswith("text_model")
    await model.model.close()


class _Tokenizer:
    @classmethod
    def from_file(cls, _path):
        return cls()

    def no_padding(self):
        return None

    def enable_truncation(self, _n):
        return None

    def encode(self, text):
        return types.SimpleNamespace(ids=[49406, 49407])
