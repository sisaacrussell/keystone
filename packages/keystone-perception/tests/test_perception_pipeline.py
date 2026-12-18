from io import BytesIO

import numpy as np
import pytest
from aiohttp import web
from PIL import Image

from keystone_perception import (
    BoundingBox,
    EngineConfig,
    FrameInput,
    IdentityHint,
    MotionDiffDetector,
    PerceptionRequest,
    VisionConfig,
    analyze_event,
)
from keystone_perception.config import CropConfig
from keystone_perception.vlm import VisionClient, VisionResult
from keystone_perception.wildlife import species_ram_tags


def _jpeg(color=(80, 90, 100), size=(640, 360)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


class FakeVision:
    def __init__(self, result: VisionResult) -> None:
        self.result = result
        self.calls: list[tuple[list[bytes], dict]] = []

    async def describe(self, images, **kwargs):
        self.calls.append((images, kwargs))
        return self.result


def _animal_frames(xs):
    return tuple(
        FrameInput(
            id=f"f{i}", timestamp_ms=1000 + 500 * i, image_bytes=_jpeg(),
            boxes=(BoundingBox("animal", x, 0.5, x + 0.05, 0.55, 0.8, track_id=4),),
        )
        for i, x in enumerate(xs)
    )


async def test_small_tracked_animal_gets_close_ups_and_a_direction():
    vision = FakeVision(VisionResult(
        description="A fox walks across the lawn.", tags=["fox", "animal"], subjects=["animal"],
        animals=["fox"], animal_evidence="clear",
    ))
    req = PerceptionRequest(
        frames=tuple(reversed(_animal_frames([0.1, 0.4, 0.7]))),  # sorted by time internally
        trigger_labels=("animal",),
        camera_hint="Backyard camera.",
        known_identities=(IdentityHint("Alex"), IdentityHint("ABC123", kind="vehicle")),
    )
    result = await analyze_event(req, vision_client=vision)
    images, kwargs = vision.calls[0]
    assert len(images) == 3
    assert kwargs["frame_offsets_s"] == [0.0, 0.5, 1.0]
    assert set(kwargs["detail_regions"]) == {0, 2} and kwargs["single_animal"] is True
    assert kwargs["people"] == ["Alex"] and kwargs["vehicles"] == ["ABC123"]
    assert kwargs["hint"].startswith("Camera: Backyard camera. These observations track one subject.")
    assert "moves left to right" in kwargs["hint"]
    assert result.evidence_frame_id == "f0"
    assert result.animal.species == "fox" and result.animal.is_predator
    assert result.primary_subject.entity == "fox" and result.primary_subject.confidence == "high"
    assert result.headline == "A fox walks across the lawn."
    assert len(result.detections) == 3 and "vision" in result.timings_ms


async def test_uncertain_close_up_drops_the_species():
    vision = FakeVision(VisionResult(
        description="A fox walks across the lawn.", tags=["fox"], subjects=["animal"],
        animals=["fox"], animal_evidence="uncertain",
    ))
    req = PerceptionRequest(frames=_animal_frames([0.1, 0.4]), trigger_labels=("animal",))
    result = await analyze_event(req, vision_client=vision)
    assert result.animal is not None and result.animal.species is None
    assert result.caption == "Animal in view."
    assert result.primary_subject.confidence == "low"


async def test_custom_crops_off_and_live_fast_send_one_summary_frame():
    vision = FakeVision(VisionResult(description="A car.", subjects=["vehicle"], attributes={"vehicle_type": "sedan"}))
    req = PerceptionRequest(mode="live_fast", frames=_animal_frames([0.1, 0.4]))
    result = await analyze_event(req, vision_client=vision, config=EngineConfig(crops=CropConfig(enabled=False)))
    images, kwargs = vision.calls[0]
    assert len(images) == 1 and kwargs["summary_only"] is True and "detail_regions" not in kwargs
    assert result.vehicle.body_type == "sedan" and result.primary_subject.entity == "sedan"


async def test_empty_scene_and_reflection_rejection():
    # The animal box gets the close-up schema, whose answer says whether an animal is there.
    vision = FakeVision(VisionResult(description="No subjects visible.", subjects=[], animal_evidence="absent"))
    result = await analyze_event(PerceptionRequest(frames=_animal_frames([0.2])), vision_client=vision)
    assert vision.calls[0][1]["single_animal"] is True
    assert result.scene_empty and result.rejection_reason == "empty"

    rng = np.random.default_rng(1)
    base = rng.integers(40, 140, (180, 320), dtype=np.uint8).astype(np.int16)
    glare = base.copy()
    glare[60:120, 100:180] += 70

    def encode(pixels):
        buf = BytesIO()
        Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=95)
        return buf.getvalue()

    box = BoundingBox("animal", 100 / 320, 60 / 180, 180 / 320, 120 / 180, 0.7)
    req = PerceptionRequest(
        frames=(FrameInput(id="f1", timestamp_ms=0, image_bytes=encode(glare), boxes=(box,)),),
        idle_reference_bytes=encode(base),
    )
    vision.calls.clear()
    result = await analyze_event(req, vision_client=vision)
    assert result.rejection_reason == "reflection" and result.scene_empty
    assert not vision.calls


async def test_detector_fills_in_boxes_and_media_urls_are_fetched():
    def scene(x):
        pixels = np.full((180, 320), 90, dtype=np.uint8)
        pixels[80:90, x:x + 10] = 230
        buf = BytesIO()
        Image.fromarray(pixels).save(buf, format="JPEG", quality=95)
        return buf.getvalue()

    stills = {f"/f{i}.jpg": scene(x) for i, x in enumerate((40, 70, 100))}

    async def serve(request):
        return web.Response(body=stills[request.path], content_type="image/jpeg")

    app = web.Application()
    app.router.add_get("/{name}", serve)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        vision = FakeVision(VisionResult(description="A squirrel runs.", subjects=["animal"], animals=["squirrel"]))
        req = PerceptionRequest(
            frames=tuple(
                FrameInput(id=f"f{i}", timestamp_ms=i * 400, media_url=f"http://127.0.0.1:{port}/f{i}.jpg")
                for i in range(3)
            ),
            trigger_labels=("animal",),
        )
        result = await analyze_event(req, vision_client=vision, detector=MotionDiffDetector())
    finally:
        await runner.cleanup()
    _, kwargs = vision.calls[0]
    assert kwargs["single_animal"] is True and set(kwargs["detail_regions"]) == {0, 2}
    assert result.detections and all(d.label == "motion" for d in result.detections)
    assert "detect" in result.timings_ms


async def test_embedder_cross_check_feeds_the_hint():
    dim = 8

    class Embedder:
        async def embed_text(self, text):
            vec = [0.0] * dim
            vec[0 if "deer" in text else 1 + hash(text) % (dim - 1)] = 1.0
            return vec

        async def embed_image_crops(self, image, regions):
            return [[1.0] + [0.0] * (dim - 1) for _ in regions]

    vision = FakeVision(VisionResult(description="A deer grazes.", subjects=["animal"], animals=["deer"]))
    big = FrameInput(
        id="f1", timestamp_ms=0, image_bytes=_jpeg(),
        boxes=(BoundingBox("animal", 0.1, 0.1, 0.9, 0.9, 0.9, track_id=1),),
    )
    result = await analyze_event(PerceptionRequest(frames=(big,)), vision_client=vision, embedder=Embedder())
    assert "Animal crop classifier suggests deer" in vision.calls[0][1]["hint"]
    assert result.animal.clip_species == "deer" and result.animal.species == "deer"


async def test_requires_frames():
    with pytest.raises(ValueError):
        await analyze_event(PerceptionRequest(), vision_client=FakeVision(VisionResult(description="")))


def test_species_tags_without_a_host_vocabulary():
    assert species_ram_tags("fox", None) == ("fox",)

    class Vocab:
        tags = frozenset({"bird", "animal"})

    assert species_ram_tags("hawk", Vocab()) == ("bird",)
    assert species_ram_tags("fox", Vocab()) == ("animal",)


async def test_vision_client_uses_a_host_transport_for_other_providers():
    class Transport:
        state = "loading"
        last_error = "still loading"

        def __init__(self):
            self.calls = []

        async def generate(self, system_prompt, user_prompt, images, *, schema, max_tokens):
            self.calls.append((images, max_tokens))
            return '{"description":"A cat sits.","tags":["cat"],"subjects":["animal"],"animals":["cat"]}'

    transport = Transport()
    client = VisionClient(VisionConfig(provider="workers-ai", model="m"), transport=transport, user_agent="test/1")
    assert not client.ready and client.last_error == "still loading"
    transport.state = "ready"
    assert client.ready
    result = await client.describe([_jpeg()])
    assert result.animals == ["cat"] and transport.calls[0][1] == 220
    await client.prepare()  # transports without lifecycle methods are fine
    await client.close()


async def test_duplicate_timestamps_keep_close_up_on_its_own_frame():
    vision = FakeVision(VisionResult(
        description="A fox walks across the lawn.", subjects=["animal"], animals=["fox"],
        animal_evidence="clear", evidence_basis="anatomy",
    ))
    box = BoundingBox("animal", 0.1, 0.5, 0.15, 0.55, 0.85, track_id=1)
    frames = (
        FrameInput(id="first", timestamp_ms=0, image_bytes=_jpeg(), boxes=(box,)),
        FrameInput(id="second", timestamp_ms=0, image_bytes=_jpeg(), boxes=()),
    )
    result = await analyze_event(PerceptionRequest(frames=frames), vision_client=vision)
    assert vision.calls[0][1]["detail_regions"] == {0: box.xyxy}
    assert result.evidence_frame_id == "first"
    assert result.animal is not None and result.animal.basis == "anatomy"


async def test_untracked_boxes_do_not_fake_movement_and_count_simultaneous_subjects():
    vision = FakeVision(VisionResult(description="Two cars on the road.", subjects=["vehicle"]))
    frames = (
        FrameInput(
            id="f1", timestamp_ms=1000, image_bytes=_jpeg(),
            boxes=(
                BoundingBox("vehicle", 0.05, 0.4, 0.12, 0.48, 0.9),
                BoundingBox("vehicle", 0.55, 0.4, 0.62, 0.48, 0.9),
            ),
        ),
        FrameInput(
            id="f2", timestamp_ms=2000, image_bytes=_jpeg(),
            boxes=(BoundingBox("vehicle", 0.8, 0.4, 0.87, 0.48, 0.9),),
        ),
    )
    result = await analyze_event(PerceptionRequest(frames=frames), vision_client=vision)
    assert "moves " not in vision.calls[0][1]["hint"]
    assert result.vehicle is not None and result.vehicle.direction is None
    assert result.primary_subject is not None and result.primary_subject.count == "several"


async def test_multiple_untracked_animals_in_one_frame_keep_both_clip_matches():
    dim = 8

    class Embedder:
        async def embed_text(self, text):
            vec = [0.0] * dim
            if "deer" in text:
                vec[0] = 1.0
            elif "fox" in text:
                vec[1] = 1.0
            else:
                vec[2 + hash(text) % (dim - 2)] = 1.0
            return vec

        async def embed_image_crops(self, image, regions):
            return [[1.0] + [0.0] * (dim - 1), [0.0, 1.0] + [0.0] * (dim - 2)][: len(regions)]

    vision = FakeVision(VisionResult(description="Animals in yard.", subjects=["animal"]))
    frame = FrameInput(
        id="f1", timestamp_ms=0, image_bytes=_jpeg(),
        boxes=(
            BoundingBox("animal", 0.1, 0.1, 0.4, 0.4, 0.9),
            BoundingBox("animal", 0.5, 0.1, 0.8, 0.4, 0.9),
        ),
    )
    await analyze_event(PerceptionRequest(frames=(frame,)), vision_client=vision, embedder=Embedder())
    hint = vision.calls[0][1]["hint"]
    assert "deer" in hint and "fox" in hint


async def test_crop_config_overrides_reach_detail_crop_rendering():
    captured_sizes: list[tuple[int, int]] = []

    class Transport:
        async def generate(self, system_prompt, user_prompt, images, *, schema, max_tokens):
            for raw in images[1:]:
                with Image.open(BytesIO(raw)) as img:
                    captured_sizes.append(img.size)
            return '{"description":"A fox sits.","tags":["fox"],"subjects":["animal"],"animals":["fox"],"animal_evidence":"clear"}'

    client = VisionClient(VisionConfig(provider="workers-ai", model="m"), transport=Transport())
    box = BoundingBox("animal", 0.45, 0.45, 0.5, 0.5, 0.9, track_id=1)
    frame = FrameInput(id="f1", timestamp_ms=1000, image_bytes=_jpeg(size=(640, 360)), boxes=(box,))
    cfg = EngineConfig(crops=CropConfig(detail_size=256, detail_padding=2.0))
    await analyze_event(PerceptionRequest(frames=(frame,)), vision_client=client, config=cfg)
    assert captured_sizes == [(256, 256)]
