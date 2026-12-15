from dataclasses import dataclass

import pytest

from keystone_perception import MultimodalEmbedder, ObjectDetector
from keystone_perception.onnx_adapters import ClipOnnxEmbedder, YoloxOnnxDetector, onnx_available

pytestmark = pytest.mark.skipif(not onnx_available(), reason="needs the onnx extra")


@dataclass
class _Det:
    object_type: str
    confidence: float
    box_norm: tuple[float, float, float, float]


async def test_yolox_adapter_converts_detections():
    class Yolox:
        async def detect(self, image_bytes):
            return [_Det("person", 0.9, (0.1, 0.2, 0.3, 0.4)), _Det("animal", 0.2, (0, 0, 1, 1))]

    adapter = YoloxOnnxDetector(Yolox(), min_confidence=0.3)
    assert isinstance(adapter, ObjectDetector)
    [[box]] = await adapter.detect([b"jpeg"])
    assert (box.label, box.xyxy, box.confidence) == ("person", (0.1, 0.2, 0.3, 0.4), 0.9)
    assert box.track_id is not None

    [f1, f2] = await adapter.detect([b"jpeg1", b"jpeg2"])
    assert f1[0].track_id == f2[0].track_id


async def test_clip_adapter_normalizes_and_checks_dimensions():
    class Clip:
        async def embed_text(self, text):
            return [3.0, 4.0]

        async def embed_image_crops(self, image, regions):
            return [[0.0, 2.0] for _ in regions]

    adapter = ClipOnnxEmbedder(Clip(), dimensions=2)
    assert isinstance(adapter, MultimodalEmbedder)
    assert await adapter.embed_text("x") == [0.6, 0.8]
    assert await adapter.embed_image_crops(b"", [(0, 0, 1, 1)]) == [[0.0, 1.0]]
    with pytest.raises(ValueError):
        await ClipOnnxEmbedder(Clip(), dimensions=3).embed_text("x")
