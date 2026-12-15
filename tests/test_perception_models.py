from importlib.metadata import entry_points

from keystone_perception.onnx_adapters import ClipOnnxEmbedder, YoloxOnnxDetector

from keystone.aiport_detector import YoloxDetector
from keystone.embedder import CLIP_DIM
from keystone.embedder import ClipOnnxEmbedder as KeystoneClip
from keystone.perception_models import local_models


def test_local_models_wrap_keystone_yolox_and_clip_without_loading_them(tmp_path):
    models = local_models(tmp_path)
    detector = models["detectors"]["yolox"]()
    embedder = models["embedders"]["clip"]()
    assert isinstance(detector, YoloxOnnxDetector) and isinstance(detector.detector, YoloxDetector)
    assert detector.detector.model_path == tmp_path / "yolox" / "yolox_m.onnx"
    assert isinstance(embedder, ClipOnnxEmbedder) and isinstance(embedder.model, KeystoneClip)
    assert embedder.dimensions == CLIP_DIM and embedder.model.quantization == "int8"
    assert not any(tmp_path.iterdir())  # weights download on first use, not here


def test_local_models_entry_point_is_registered():
    names = {ep.value for ep in entry_points(group="keystone_perception.local_models")}
    assert "keystone.perception_models:local_models" in names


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
