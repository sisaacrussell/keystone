from importlib.metadata import entry_points
from types import SimpleNamespace

import pytest
from keystone_perception.model_assets import CLIP_DIM
from keystone_perception.onnx_adapters import ClipOnnxEmbedder, YoloxOnnxDetector
from keystone_perception.onnx_models import ClipLocalEmbedder, YoloxLocalDetector

from keystone.aiport_detector import YoloxDetector
from keystone.perception_models import local_models


def test_local_models_wrap_yolox_and_clip_without_loading_them(tmp_path):
    models = local_models(tmp_path, env={})
    detector = models["detectors"]["yolox"]()
    embedder = models["embedders"]["clip"]()
    assert isinstance(detector, YoloxOnnxDetector) and isinstance(detector.detector, YoloxLocalDetector)
    assert detector.detector.model_path == tmp_path / "yolox" / "yolox_m.onnx"
    assert isinstance(embedder, ClipOnnxEmbedder) and isinstance(embedder.model, ClipLocalEmbedder)
    assert embedder.dimensions == CLIP_DIM and embedder.model.quantization == "int8"
    assert detector.detector.threads == embedder.model.config.threads == 2
    assert detector.detector.allow_spinning and embedder.model.allow_spinning
    assert not any(tmp_path.iterdir())  # weights download on first use, not here


@pytest.mark.parametrize(
    ("env", "variant", "threads", "spinning"),
    [
        ({"PERCEPTION_YOLOX_VARIANT": "yolox_s", "PERCEPTION_ORT_THREADS": "1"}, "yolox_s", 1, False),
        ({"PERCEPTION_YOLOX_VARIANT": " yolox_tiny ", "PERCEPTION_ORT_THREADS": "4"}, "yolox_tiny", 4, True),
        ({"PERCEPTION_ORT_SPINNING": "0"}, "yolox_m", 2, False),
        ({"PERCEPTION_ORT_THREADS": "1", "PERCEPTION_ORT_SPINNING": "on"}, "yolox_m", 1, True),
    ],
)
def test_environment_sizes_the_local_models(tmp_path, env, variant, threads, spinning):
    models = local_models(tmp_path, env=env)
    yolox = models["detectors"]["yolox"]().detector
    clip = models["embedders"]["clip"]().model
    assert yolox.variant == variant and yolox.model_path.name == f"{variant}.onnx"
    assert yolox.threads == clip.config.threads == threads
    assert yolox.allow_spinning is clip.allow_spinning is spinning


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PERCEPTION_YOLOX_VARIANT", "yolox_x"),
        ("PERCEPTION_ORT_THREADS", "0"),
        ("PERCEPTION_ORT_THREADS", "two"),
        ("PERCEPTION_ORT_SPINNING", "maybe"),
    ],
)
def test_bad_environment_fails_at_startup(tmp_path, name, value):
    with pytest.raises(ValueError, match=name):
        local_models(tmp_path, env={name: value})


def test_yolox_sessions_get_threads_and_spinning(tmp_path, monkeypatch):
    seen = {}

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="images")]

    def create(path, **kwargs):
        seen.update(kwargs)
        return Session(), "CPUExecutionProvider"

    monkeypatch.setattr("keystone.aiport_detector.create_onnx_session", create)
    (tmp_path / "yolox_s.onnx").write_bytes(b"model")
    YoloxDetector(model_dir=tmp_path, variant="yolox_s", threads=1, allow_spinning=False)._load_sync()
    assert seen["threads"] == 1 and seen["allow_spinning"] is False


def test_session_options_turn_off_spinning():
    import onnxruntime as ort

    from keystone.ort_runtime import _make_session_options

    quiet = _make_session_options(ort, 1, allow_spinning=False)
    assert quiet.intra_op_num_threads == 1
    assert quiet.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    with pytest.raises(RuntimeError):  # ORT's default (spinning) leaves the entry unset
        _make_session_options(ort, 2).get_session_config_entry("session.intra_op.allow_spinning")


def test_local_models_entry_point_is_registered():
    names = {ep.value for ep in entry_points(group="keystone_perception.local_models")}
    assert "keystone.perception_models:local_models" in names


def test_perception_package_pins_the_same_int8_clip_and_yolox_weights():
    from keystone_perception.model_assets import CLIP_HF_REPO, CLIP_INT8_SHA256
    from keystone_perception.model_assets import CLIP_HF_REVISION as revision
    from keystone_perception.model_assets import YOLOX_SHA256 as pinned_sha
    from keystone_perception.model_assets import YOLOX_URLS as pinned_urls

    from keystone.aiport_detector import YOLOX_SHA256, YOLOX_URLS
    from keystone.embedder import CLIP_FILE_SHA256, CLIP_HF_REVISION, DEFAULT_CLIP_HF_REPO

    assert YOLOX_URLS is pinned_urls and YOLOX_SHA256 is pinned_sha
    assert DEFAULT_CLIP_HF_REPO == CLIP_HF_REPO and CLIP_HF_REVISION == revision
    for name, digest in CLIP_INT8_SHA256.items():
        assert CLIP_FILE_SHA256[name] == digest


def test_graph_cache_hit_corruption_version_and_unwritable_directory(tmp_path):
    from pathlib import Path
    from types import SimpleNamespace

    from keystone.ort_runtime import _cached_session

    raw = tmp_path / "model.onnx"
    raw.write_bytes(b"raw")
    cache = tmp_path / "cache"

    def session(path, opts, **kwargs):
        source = Path(path)
        if source.read_bytes() == b"broken":
            raise RuntimeError("bad graph")
        if output := getattr(opts, "optimized_model_filepath", None):
            Path(output).write_bytes(b"optimized")
        return source

    ort = SimpleNamespace(__version__="1", InferenceSession=session, SessionOptions=SimpleNamespace)
    assert _cached_session(ort, raw, 1, cache) == raw
    [graph] = cache.glob("*.onnx")
    assert _cached_session(ort, raw, 1, cache) == graph
    graph.write_bytes(b"broken")
    assert _cached_session(ort, raw, 1, cache) == raw
    assert graph.read_bytes() == b"optimized"
    ort.__version__ = "2"
    assert _cached_session(ort, raw, 1, cache) == raw
    assert _cached_session(ort, raw, 1, graph) == raw


def test_graph_cache_is_per_cpu_and_rebuilds_a_graph_that_cannot_run(tmp_path, monkeypatch):
    """A container snapshot can carry a graph optimized for another CPU: it loads, then every run fails."""
    from pathlib import Path

    from keystone import ort_runtime
    from keystone.ort_runtime import CPU_EP, _cached_session

    raw = tmp_path / "model.onnx"
    raw.write_bytes(b"raw")
    cache = tmp_path / "cache"
    runnable = {b"raw", b"optimized"}

    class Session:
        def __init__(self, path, opts, **kwargs):
            self.path = Path(path)
            if output := getattr(opts, "optimized_model_filepath", None):
                Path(output).write_bytes(b"optimized")

        def get_inputs(self):
            return [SimpleNamespace(name="images", type="tensor(float)", shape=[1, 3, "h", None])]

        def run(self, outputs, feed):
            assert feed["images"].shape == (1, 3, 1, 1)
            if self.path.read_bytes() not in runnable:
                raise Exception("NchwcConv: unexpected weight layout")  # noqa: TRY002 - ORT's own base class

    ort = SimpleNamespace(__version__="1", InferenceSession=Session, SessionOptions=SimpleNamespace)
    cpu = {"providers": [CPU_EP]}
    monkeypatch.setattr(ort_runtime, "_cpu_isa", lambda: "avx avx2 avx512f")
    assert _cached_session(ort, raw, 1, cache, **cpu).path == raw
    [graph] = cache.glob("*.onnx")
    graph.write_bytes(b"other-cpu-layout")
    rebuilt = _cached_session(ort, raw, 1, cache, **cpu)
    assert rebuilt.path == raw and graph.read_bytes() == b"optimized"
    assert _cached_session(ort, raw, 1, cache, **cpu).path == graph

    monkeypatch.setattr(ort_runtime, "_cpu_isa", lambda: "avx avx2")
    assert _cached_session(ort, raw, 1, cache, **cpu).path == raw
    assert len(list(cache.glob("*.onnx"))) == 2
