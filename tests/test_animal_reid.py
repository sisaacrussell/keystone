import json
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from keystone import animal_reid as reid
from keystone.config import Config, load_config

X, Y = np.eye(2, 512)


def gallery_file(path, refs):
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "model_sha256": reid.MODEL_SHA256,
                "identities": {"one": refs, "two": [Y.tolist()] * 3},
            }
        )
    )
    return reid.AnimalShadow(Config(state_dir=path.parent.parent)).store.gallery()


@pytest.mark.parametrize("bad", [[1], [0] * 512, [np.inf] * 512, [np.nan] * 512, [[1]] * 512])
def test_bad_embeddings(tmp_path, bad):
    with pytest.raises(ValueError):
        gallery_file(tmp_path / "animal-reid" / "gallery.json", [bad] * 3)


def test_confirmed_gallery_only(tmp_path):
    gallery = gallery_file(tmp_path / "animal-reid" / "gallery.json", [X.tolist()] * 2)
    assert list(gallery) == ["two"]


def test_top_three_and_open_set(tmp_path):
    gallery = gallery_file(
        tmp_path / "animal-reid" / "gallery.json", [v.tolist() for v in (-X, 2 * X, Y, X)]
    )

    def match(query, threshold, margin):
        return reid.identify(
            gallery, query, {"": dict(min_similarity=threshold, min_margin=margin)}
        )

    decision = match(3 * X, 0.6, 0.2)
    assert decision["identity"] == "one"
    assert decision["score"] == pytest.approx(2 / 3)
    assert decision["margin"] == decision["score"]
    assert match(X, 0.7, 0.2)["identity"] == "unknown"
    assert match(X + 0.9 * Y, 0.5, 0.1)["identity"] == "unknown"
    assert match(X + Y, 0.5, 0)["identity"] == "unknown"
    assert match(-Y, 0.5, 0.1)["identity"] == "unknown"
    assert match(Y, 0.5, 0.1)["identity"] == "two"


async def test_session_reuse_errors_and_local_output(tmp_path, monkeypatch, caplog):
    cfg = tmp_path / "local.yaml"
    cfg.write_text(
        f"state_dir: {tmp_path}\nanimal_reid:\n  shadow: true\n  min_similarity: 0.6\n  min_margin: 0.1\n"
    )
    config = load_config(cfg, use_env=False)
    assert config.animal_reid.shadow is True
    shadow = reid.AnimalShadow(config)
    shadow.directory.mkdir()
    gallery = shadow.directory / "gallery.json"
    gallery_file(gallery, [X.tolist()] * 3)
    original = gallery.read_bytes()
    model = shadow.directory / "model.onnx"
    model.write_bytes(b"test")
    monkeypatch.setattr(
        reid.hashlib, "file_digest", lambda *args: Mock(hexdigest=lambda: reid.MODEL_SHA256)
    )
    session = Mock()
    session.get_providers.return_value = ["CPUExecutionProvider"]
    session.run.side_effect = [RuntimeError("private data"), [np.zeros((1, 512))], [X[None]]]
    factory = Mock(return_value=(session, "CPUExecutionProvider"))
    monkeypatch.setattr(reid, "create_onnx_session", factory)
    buf = BytesIO()
    Image.new("RGB", (100, 100), "red").save(buf, "JPEG")
    for ts in (100, 200):
        for tracker in range(3):
            shadow.submit("event", "cam", tracker, ts, buf.getvalue(), (0, 0, 0.5, 0.5))
    await shadow.close()
    factory.assert_called_once()
    assert session.run.call_count == 3
    tensor = session.run.call_args.args[1]["input"]
    assert tensor.shape == (1, 3, 224, 224) and tensor.dtype == np.float32
    assert tensor[0, :, 0, 0] == pytest.approx([2.232, -2.036, -1.804], abs=0.01)
    path = shadow.directory / "results.jsonl"
    assert path.stat().st_mode & 0o777 == 0o600
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert [r["error"] for r in rows] == ["inference: RuntimeError", "inference: ValueError", None]
    assert [r["identity"] for r in rows] == [None, None, "one"]
    assert rows[-1]["keyMomentMs"] == 100
    assert "private data" not in path.read_text() + caplog.text
    assert gallery.read_bytes() == original


async def test_checksum_before_session(tmp_path, monkeypatch):
    cfg = Config(state_dir=tmp_path)
    cfg.animal_reid.min_similarity = cfg.animal_reid.min_margin = 0.3
    shadow = reid.AnimalShadow(cfg)
    shadow.directory.mkdir()
    gallery_file(shadow.directory / "gallery.json", [X.tolist()] * 3)
    (shadow.directory / "model.onnx").write_bytes(b"wrong")
    factory = Mock()
    monkeypatch.setattr(reid, "create_onnx_session", factory)
    buf = BytesIO()
    Image.new("RGB", (50, 50)).save(buf, "JPEG")
    shadow.submit("event", "cam", 1, 100, buf.getvalue(), (0, 0, 0.5, 0.5))
    await shadow.close()
    factory.assert_not_called()
    assert (
        json.loads((shadow.directory / "results.jsonl").read_text())["error"] == "load: ValueError"
    )
