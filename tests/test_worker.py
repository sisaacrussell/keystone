import asyncio
import logging
import time
from contextlib import asynccontextmanager, closing
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call
from urllib.parse import parse_qs, urlsplit

import pytest
from PIL import Image

from keystone.config import Config
from keystone.face import Identity
from keystone.history import HistoryStore
from keystone.history_query import HistoryQuery, query_history
from keystone.ram_tags import RamTagVocabulary
from keystone.vlm import VisionResult
from keystone.wildlife import WildlifeResult
from keystone.worker import (
    MediaClip,
    MediaFetchError,
    WorkerService,
    caption_evidence,
    count_person_trackers,
    event_detection_types,
    export_lead_seconds,
)

VECTOR = [1.0] + [0.0] * 767


@pytest.fixture
def worker(tmp_path, request):
    config = Config(state_dir=tmp_path)
    config.controller.host = "controller.local"
    config.vision.max_frames = 1
    config.vision.max_concurrency = getattr(request, "param", config.vision.max_concurrency)
    service = WorkerService(
        config,
        SimpleNamespace(mac="abc"),
        SimpleNamespace(
            enabled=True,
            describe=AsyncMock(return_value=VisionResult(description="Motion in the yard.")),
        ),
        SimpleNamespace(
            embed_image_crops=AsyncMock(side_effect=lambda frame, boxes: [VECTOR for _ in boxes])
        ),
        RamTagVocabulary(),
        SimpleNamespace(notify=AsyncMock()),
        client_ssl_context=None,
        media_fingerprint="00" * 32,
    )
    service._post_ram_callback = AsyncMock()
    service._post_json_callback = AsyncMock()
    service._fetch_bytes = AsyncMock(return_value=b"media")
    service._extract_frame = AsyncMock(return_value=b"frame")
    return service


async def execute(worker, command, payload):
    await worker.submit({"command": command, "payload": payload})
    job = worker._queue.get_nowait()
    await worker._execute(job)


@pytest.mark.parametrize("video", [True, False])
async def test_segment_routes(worker, video):
    if video:
        target = ":7445/segment-video"
        payload = {
            "videoUrl": "/internal/aiprocessors/video/export?start=10000&format=ubv",
            "timestamp": 12500,
        }
    else:
        target = ":7445/segment-url"
        payload = {"imageUrl": "/internal/files/image"}
        worker.detector = SimpleNamespace(
            detect=AsyncMock(
                return_value=[
                    SimpleNamespace(object_type="person", box_norm=(0.1019, 0.2, 0.4, 0.9)),
                    SimpleNamespace(object_type="vehicle", box_norm=(0.0, 0.0, 1.0, 1.0)),
                    SimpleNamespace(object_type="animal", box_norm=(0.5, 0.6, 0.7, 0.8)),
                ]
            )
        )
    await execute(
        worker, "RequestAI", {"targetUri": target, "resUrl": "/result", "payload": payload}
    )
    url, data = worker._post_json_callback.await_args.args
    assert url.endswith("/result")
    assert len(data["results"]) == 1
    person = data["results"][0]
    assert set(person) == {"embedding", "bbox", "contour", "contours", "objectType"}
    assert person["embedding"] == [50.0] + [0.0] * 1023
    assert person["objectType"] == "person"
    assert person["contours"] == [person["contour"]]
    assert all(type(coord) is int for coord in person["bbox"])
    if video:
        worker._extract_frame.assert_awaited_once_with(b"media", 2.5)
        assert "format=mp4" in worker._fetch_bytes.await_args.args[0]
        assert person["bbox"] == [0, 0, 1000, 1000]
        assert person["contour"] == [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]
        worker.embedder.embed_image_crops.assert_awaited_once_with(
            b"frame", [(0.0, 0.0, 1.0, 1.0)]
        )
    else:
        worker._extract_frame.assert_not_awaited()
        assert person["bbox"] == [101, 200, 400, 900]
        assert person["contour"] == [[101, 200], [400, 200], [400, 900], [101, 900]]
        worker.embedder.embed_image_crops.assert_awaited_once_with(
            b"media", [(0.1019, 0.2, 0.4, 0.9)]
        )


async def test_person_scan_vectors_match_the_indexed_person_space(worker):
    boxes = [(0.1, 0.2, 0.4, 0.9), (0.5, 0.1, 0.9, 0.8)]
    vectors = [[3.0, 4.0] + [0.0] * 766, [0.0, 2.0] + [0.0] * 766]
    worker.detector = SimpleNamespace(detect=AsyncMock(return_value=[
        SimpleNamespace(object_type="person", box_norm=box) for box in boxes
    ]))
    worker.embedder.embed_image_crops.side_effect = None
    worker.embedder.embed_image_crops.return_value = vectors
    await execute(worker, "RequestAI", {
        "targetUri": ":7445/segment-url",
        "resUrl": "/result",
        "payload": {"imageUrl": "/image"},
    })
    results = worker._post_json_callback.await_args.args[1]["results"]
    assert len(results) == 2
    assert [r["bbox"] for r in results] == [[100, 200, 400, 900], [500, 100, 900, 800]]
    assert results[0]["embedding"] == [30.0, 40.0] + [0.0] * 1022
    assert results[1]["embedding"] == [0.0, 50.0] + [0.0] * 1022
    # The paused-frame query and event indexing must use identical vectors,
    # including scaling, padding and normalization of non-unit CLIP output.
    for result, vector in zip(results, vectors, strict=True):
        assert result["embedding"] == worker._thumbnail_reid("person", vector)["reidEmbed"]
    worker.embedder.embed_image_crops.assert_awaited_once_with(b"media", boxes)


EXPORT_START = 1_700_000_010_000
EXPORT_PATH = "/internal/aiprocessors/video/export"
EXPORT_URL = f"{EXPORT_PATH}?camera=cam&start={EXPORT_START}&end={EXPORT_START + 15_000}&format=ubv"


@pytest.fixture
def seeks(monkeypatch):
    """Stand in for ffmpeg and record where each frame extraction seeks to."""
    seen = []

    async def fake_ffmpeg(*args, **_kwargs):
        seen.append(args[args.index("-ss") + 1])
        mp4 = Path(args[args.index("-i") + 1]).read_bytes()
        Path(args[-1]).write_bytes(b"frame:" + mp4)
        return SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))

    monkeypatch.setattr("keystone.worker.asyncio.create_subprocess_exec", fake_ffmpeg)
    return seen


@pytest.mark.parametrize(
    ("first_frame", "lead"),
    [
        (str(EXPORT_START - 3656), 3.656),  # the keyframe before the requested start
        (str(EXPORT_START), 0.0),
        (str(EXPORT_START + 3000), -3.0),  # the recording itself begins after the start
        (None, 0.0),
        ("soon", 0.0),
        (str(EXPORT_START + 15_000), 0.0),  # not inside the requested window
        (str(EXPORT_START // 1000), 0.0),  # a clock in seconds
    ],
)
def test_export_lead_seconds(first_frame, lead):
    headers = {} if first_frame is None else {"x-start-timestamp": first_frame}
    assert export_lead_seconds(EXPORT_URL, headers) == pytest.approx(lead)
    assert export_lead_seconds("/internal/files/image", headers) == 0.0


async def test_only_video_exports_carry_a_lead(worker):
    del worker._fetch_bytes
    worker._fetch_media = AsyncMock(
        return_value=(b"data", {"x-start-timestamp": str(EXPORT_START - 4000)})
    )
    clip = await worker._fetch_bytes(f"https://controller.local{EXPORT_URL}")
    assert clip == b"data" and clip.lead_s == 4.0
    assert type(await worker._fetch_bytes("https://controller.local/internal/files/image")) is bytes


async def test_extract_frame_seeks_from_the_clips_first_frame(worker, seeks):
    del worker._extract_frame
    late = MediaClip(b"mp4")
    late.lead_s = -3.0
    await worker._extract_frame(late, 2.0)  # before the first frame: the nearest one there is
    await worker._extract_frame(late, 4.5)
    await worker._extract_frame(b"mp4", 2.0)
    assert seeks == ["0.000", "1.500", "2.000"]


async def test_end_of_clip_fallback_is_only_a_wide_view(worker, monkeypatch):
    del worker._extract_frame

    async def fake_ffmpeg(*args, **_kwargs):
        if "-sseof" in args:
            Path(args[-1]).write_bytes(b"fallback")
        return SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))

    monkeypatch.setattr("keystone.worker.asyncio.create_subprocess_exec", fake_ffmpeg)
    await _run_detail_event(worker)
    request = worker.vision.describe.await_args
    assert request.args[0] == [b"fallback"]
    assert "detail_regions" not in request.kwargs
    for request in worker.embedder.embed_image_crops.await_args_list:
        assert request.args[1] == [(0.0, 0.0, 1.0, 1.0)]
    extra = await worker._fetch_extra_frames(
        EXPORT_URL, [EXPORT_START + 2000], "evt", deadline=time.monotonic() + 10,
        purpose="caption", detail_times=frozenset({EXPORT_START + 2000}),
    )
    assert not extra


async def test_recognize_decodes_key_moments_at_their_real_time(worker, seeks):
    del worker._fetch_bytes, worker._extract_frame
    worker._fetch_media = AsyncMock(
        return_value=(b"mp4", {"x-start-timestamp": str(EXPORT_START - 4000)})
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": EXPORT_URL,
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt",
            "start": EXPORT_START,
            "end": EXPORT_START + 15_000,
            "keyMoments": [EXPORT_START + 3000],
        },
    )
    # 3 s into the event is 7 s into a clip that starts 4 s early.
    assert seeks == ["7.000"]


@pytest.fixture
def long_recognize_event():
    return {
        "ramType": "video",
        "reqUrl": f"{EXPORT_PATH}?camera=cam&start={EXPORT_START}&end={EXPORT_START + 30_000}&format=ubv",
        "resUrl": "/result",
        "camera": "cam",
        "event": "evt",
        "start": EXPORT_START,
        "end": EXPORT_START + 30_000,
        "keyMoments": [EXPORT_START + 4000, EXPORT_START + 23_000],
        "thumbnailMeta": [
            object_meta(1, EXPORT_START + 3500, "animal"),
            object_meta(2, EXPORT_START + 14_804, "animal"),
            object_meta(3, EXPORT_START + 15_523, "person"),
        ],
    }


@pytest.mark.parametrize(
    ("late_source", "fail_first_extra"),
    [("thumbnailMeta", False), ("roiMeta", False), ("roiMeta", True)],
)
async def test_caption_frames_span_distant_detections(worker, long_recognize_event, late_source, fail_first_extra):
    worker.config.vision.max_frames = 3
    # The thumbnail variant also checks that indexing reuses the caption's extra frames.
    worker.config.embeddings.enabled = late_source == "thumbnailMeta"
    start = EXPORT_START
    body = long_recognize_event
    body["keyMoments"] = [start + 2000]
    body["thumbnailMeta"] = [object_meta(1, start + ts, "vehicle") for ts in (0, 2000, 4000, 7290)]
    body.setdefault(late_source, []).extend(
        [object_meta(2, start + 25_607, "person"), object_meta(3, start + 29_599, "person")]
    )
    worker._fetch_bytes.side_effect = [
        b"main", MediaFetchError(EXPORT_PATH, 404) if fail_first_extra else b"first person", b"last person",
    ]
    worker._extract_frame.side_effect = lambda clip, _: clip

    await execute(worker, "recognizeKeyFrames", body)

    assert [export_window(c.args[0]) for c in worker._fetch_bytes.await_args_list] == [
        (start, start + 15_000),
        (start + 25_107, start + 26_107),
        (start + 29_099, start + 30_000),
    ]
    frames = [b"main", b"last person"] if fail_first_extra else [b"main", b"first person", b"last person"]
    offsets = [0.0, 29.599] if fail_first_extra else [0.0, 25.607, 29.599]
    assert worker.vision.describe.await_args.args[0] == frames
    assert worker.vision.describe.await_args.kwargs["frame_offsets_s"] == offsets
    if worker.config.embeddings.enabled:
        assert {c.args[0] for c in worker.embedder.embed_image_crops.await_args_list} >= set(frames)


def object_meta(tracker, ts, kind=None, confidence=0.9):
    roi = {"trackerId": tracker, "coord": [200, 100, 300, 400], "confidence": confidence}
    if kind is not None:
        roi["objectType"] = kind
    return {"ts": ts, "roi": roi}


def export_window(url):
    query = parse_qs(urlsplit(url).query)
    assert query["format"] == ["mp4"]
    return int(query["start"][0]), int(query["end"][0])


async def test_recognize_indexes_the_full_event_and_logs_callback(worker, seeks, long_recognize_event, caplog):
    body = long_recognize_event
    body["thumbnailMeta"] += [
        object_meta(4, EXPORT_START + 16_019, "animal"),
        object_meta(5, EXPORT_START + 29_000, "animal", confidence=0.1),
    ]
    body["roiMeta"] = [object_meta(True, EXPORT_START + 4000, "person")]
    worker.config.embeddings.max_objects_per_event = 4
    worker.vision.describe.return_value = VisionResult(
        description="A person and three animals cross the driveway.", tags=["driveway"]
    )
    worker.wildlife.classify = AsyncMock(return_value=None)
    del worker._fetch_bytes, worker._extract_frame
    extra_start = EXPORT_START + 15_023
    worker._fetch_media = AsyncMock(side_effect=[
        (b"main", {"x-start-timestamp": str(EXPORT_START - 4000)}),
        (b"extra", {"x-start-timestamp": str(extra_start - 1250)}),
    ])

    deliveries: list[float] = []
    worker.on_indexed_delivery = deliveries.append
    with caplog.at_level(logging.DEBUG, logger="keystone.worker"):
        await execute(worker, "recognizeKeyFrames", body)

    assert len(deliveries) == 1
    assert [export_window(c.args[0]) for c in worker._fetch_media.await_args_list] == [
        (EXPORT_START, EXPORT_START + 15_000),
        (extra_start, EXPORT_START + 16_519),
    ]
    # VLM seek and both in-window object seeks use the primary lead. Both extra targets share
    # one export, and their seeks use its start and its own lead instead.
    assert seeks == ["8.000", "1.750", "2.246", "7.500", "18.804"]
    assert worker.vision.describe.await_args.args[0] == [b"frame:main"]
    assert worker.vision.describe.await_args.kwargs["frame_offsets_s"] == [4.0]
    assert [c.args[0] for c in worker.embedder.embed_image_crops.await_args_list] == [
        b"frame:main", b"frame:main", b"frame:extra", b"frame:extra",
    ]
    assert worker.wildlife.classify.await_count == 3
    assert {s.object_class for s in worker._recent_sightings} == {"person", "animal"}
    payload = worker._post_ram_callback.await_args.args[1]
    tags = payload["thumbnailTags"]
    assert [(t["trackerID"], t["keyMomentMs"]) for t in tags] == [
        (i, meta["ts"]) for i, meta in enumerate(body["thumbnailMeta"][:4], start=1)
    ]
    assert "person" in {tag["tag"] for tag in tags[2]["tags"]}
    assert "driveway" in {tag["tag"] for tag in payload["keyMomentsTags"][0]["tags"]}
    assert all("driveway" not in {tag["tag"] for tag in t["tags"]} for t in tags)
    assert "recognizeKeyFrames metadata event=evt cam=cam ramType=video" in caplog.text
    assert f"start={EXPORT_START} end={EXPORT_START + 30_000} duration_ms=30000" in caplog.text
    assert f"keyMoments={body['keyMoments']}" in caplog.text
    assert f"thumbnailMeta=[(1, {EXPORT_START + 3500}, 'animal')" in caplog.text
    assert "region_counts={'thumbnailMeta': 5, 'roiMeta': 0, 'personMeta': 0, 'vehicleMeta': 0}" in caplog.text
    assert "skipped_malformed={'roiMeta': {'tracker_or_coord': 1}}" in caplog.text
    assert f"window=({EXPORT_START}, {EXPORT_START + 15_000})" in caplog.text
    assert f"(3, {EXPORT_START + 15_523}, 'person', 'existing')" in caplog.text
    assert "outside_window=2" in caplog.text
    assert "capped=1 max_objects_per_event=4" in caplog.text
    summary = [(t["trackerID"], t["keyMomentMs"], len(t["tags"])) for t in tags]
    assert f"callback event=evt cam=cam delivered=True thumbnailTags={summary} searchSnapshots=[]" in caplog.text


@pytest.mark.parametrize("failure", ["fetch", "extract"])
async def test_recognize_extra_slice_failure_preserves_caption_and_other_objects(
    worker, long_recognize_event, caplog, failure
):
    body = long_recognize_event
    surviving_ts = EXPORT_START + (26_000 if failure == "fetch" else 16_019)
    body["thumbnailMeta"].append(object_meta(4, surviving_ts, "person"))
    if failure == "fetch":
        worker._fetch_bytes.side_effect = [b"main", MediaFetchError(EXPORT_PATH, 404), b"extra"]
    else:
        worker._fetch_bytes.side_effect = [b"main", b"extra"]

    async def extract(clip, offset):
        if failure == "extract" and clip == b"extra" and offset == 0.5:
            raise RuntimeError("invalid MP4")
        return b"frame"

    worker._extract_frame.side_effect = extract
    await execute(worker, "recognizeKeyFrames", body)

    worker.vision.describe.assert_awaited_once()
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "Motion in the yard."
    assert [(t["trackerID"], t["keyMomentMs"]) for t in payload["thumbnailTags"]] == [
        (1, EXPORT_START + 3500), (2, EXPORT_START + 14_804), (4, surviving_ts)
    ]
    warning = "Skipping index slice" if failure == "fetch" else "Skipping index frame"
    assert f"{warning} event=evt" in caplog.text


async def test_recognize_preserves_thumbnail_timestamps_just_outside_event(worker, long_recognize_event):
    body = long_recognize_event
    body["thumbnailMeta"] = [
        object_meta(1, body["start"] - 23, "person"),
        object_meta(2, body["end"] + 31, "person"),
        object_meta(3, body["end"] + 10_000, "person"),
    ]
    await execute(worker, "recognizeKeyFrames", body)

    payload = worker._post_ram_callback.await_args.args[1]
    assert [(t["trackerID"], t["keyMomentMs"]) for t in payload["thumbnailTags"]] == [
        (1, body["start"] - 23), (2, body["end"] + 31),
    ]
    assert worker._fetch_bytes.await_count == 3
    assert worker._extract_frame.await_args_list[-2:] == [call(b"media", 0.5), call(b"media", 0.5)]


@pytest.mark.parametrize("backend", ["clip", "ollama"])
@pytest.mark.parametrize(("person_kind", "vehicle_kind"), [(None, " VeHiClE "), ("PeRsOn", None)])
async def test_recognize_fallback_snapshots_use_typed_metadata_and_extra_frames(
    worker, long_recognize_event, caplog, backend, person_kind, vehicle_kind
):
    worker.config.embeddings.backend = backend
    worker.embedder.embed_text = AsyncMock(return_value=VECTOR)
    body = long_recognize_event
    body["thumbnailMeta"] = []
    person_ts, vehicle_ts = EXPORT_START + 25_000, EXPORT_START + 25_700
    body["personMeta"] = [object_meta(1, person_ts, person_kind)]
    body["vehicleMeta"] = [object_meta(2, vehicle_ts, vehicle_kind)]
    worker._fetch_bytes.side_effect = [b"main", b"extra"]
    frame = BytesIO()
    Image.new("RGB", (100, 100), "red").save(frame, format="JPEG")
    worker._extract_frame.side_effect = [b"caption frame", frame.getvalue(), frame.getvalue()]

    with caplog.at_level(logging.DEBUG, logger="keystone.worker"):
        await execute(worker, "recognizeKeyFrames", body)

    assert worker._extract_frame.await_args_list == [call(b"main", 4.0), call(b"extra", 0.5), call(b"extra", 1.2)]
    assert worker.embedder.embed_text.await_count == (1 if backend == "ollama" else 0)
    kwargs = worker._post_ram_callback.await_args.kwargs
    payload = worker._post_ram_callback.await_args.args[1]
    tags = [tag for tag in payload["keyMomentsTags"] if "searchSnapshots" in tag]
    assert [
        (t["keyMomentMs"], s["trackerID"], s["smartDetectSnapshotType"])
        for t in tags for s in t["searchSnapshots"]
    ] == [(person_ts, 1, "person"), (vehicle_ts, 2, "vehicle")]
    assert [name for name, _ in kwargs["images"]] == ["1", "2"]
    assert all(Image.open(BytesIO(data)).size == (36, 48) for _, data in kwargs["images"])
    summary = [(1, person_ts, len(tags[0]["tags"])), (2, vehicle_ts, len(tags[1]["tags"]))]
    assert f"thumbnailTags=[] searchSnapshots={summary}" in caplog.text


async def test_describe_image_logs_index_metadata_and_callback(worker, caplog):
    with caplog.at_level(logging.DEBUG, logger="keystone.worker"):
        await execute(worker, "recognizeKeyFrames", {
            "ramType": "image", "reqUrl": "/image", "event": "evt", "camera": "cam",
            "start": 1000, "end": 2000, "keyMoment": 1600,
            "thumbnailMeta": [object_meta(1, 1600, "person")],
            "vehicleMeta": [{"ts": True, "roi": {}}, object_meta(2, 1600)],
        })

    assert "describeImage metadata event=evt cam=cam ramType=image" in caplog.text
    assert "start=1000 end=2000 duration_ms=1000 keyMoments=[1600]" in caplog.text
    assert "thumbnailMeta=[(1, 1600, 'person')]" in caplog.text
    assert "region_counts={'thumbnailMeta': 1, 'roiMeta': 0, 'personMeta': 0, 'vehicleMeta': 1}" in caplog.text
    assert "skipped_malformed={'vehicleMeta': {'timestamp': 1}} window=None" in caplog.text
    assert "describeImage indexing event=evt cam=cam selected=[]" in caplog.text
    assert "describeImage callback event=evt cam=cam delivered=True thumbnailTags=[] searchSnapshots=[]" in caplog.text


@pytest.mark.parametrize("with_person", [False, True], ids=["vehicle-only", "mixed"])
async def test_describe_image_splits_protect_identity_labels(worker, with_person):
    vehicle = object_meta(2, 3000, "vehicle")
    vehicle["roi"]["matchedName"] = "14T734"
    body = caption_request("native-identities", "image")["payload"]
    body["vehicleMeta"] = [vehicle]
    expected_people = []
    if with_person:
        person = object_meta(1, 3000, "person")
        person["roi"]["matchedName"] = "Maya"
        body["personMeta"] = [person]
        expected_people = ["Maya (identified by UniFi Protect)"]

    await execute(worker, "recognizeKeyFrames", body)

    kwargs = worker.vision.describe.await_args.kwargs
    assert kwargs["people"] == expected_people
    assert kwargs["vehicles"] == ["14T734 (vehicle identified by UniFi Protect license plate)"]


@pytest.mark.parametrize("max_frames", [1, 3])
async def test_recognize_out_of_window_object_does_not_inherit_caption_attributes(
    worker, long_recognize_event, max_frames,
):
    worker.config.vision.max_frames = max_frames
    body = long_recognize_event
    body["thumbnailMeta"] = [
        object_meta(1, EXPORT_START + 3500, "vehicle"),
        object_meta(2, EXPORT_START + 25_000, "vehicle"),
    ]
    worker.vision.describe.return_value = VisionResult(
        description="Red Tesla sedan drives up the driveway.",
        tags=["red", "tesla", "driveway"],
        attributes={"vehicle_color": "red", "vehicle_make": "Tesla"},
    )
    await execute(worker, "recognizeKeyFrames", body)

    tags_by_id = {
        t["trackerID"]: {tag["tag"] for tag in t["tags"]}
        for t in worker._post_ram_callback.await_args.args[1]["thumbnailTags"]
    }
    assert tags_by_id[2] == {"vehicle"}
    if max_frames == 1:
        assert {"vehicle", "red", "tesla"} <= tags_by_id[1]
    else:
        assert worker.vision.describe.await_args.kwargs["frame_offsets_s"] == [3.5, 25.0]
        assert tags_by_id[1] == {"vehicle"}


async def test_failed_caption_slice_retries_for_indexing_and_keeps_motion_bracket(worker, long_recognize_event):
    worker.config.vision.max_frames = 3
    start = EXPORT_START
    body = long_recognize_event
    body["keyMoments"] = [start + 2000]
    body["thumbnailMeta"] = [
        object_meta(1, start, "vehicle"), object_meta(2, body["end"], "person"),
    ]
    worker._fetch_bytes.side_effect = [b"main", MediaFetchError(EXPORT_PATH, 404), b"index"]

    await execute(worker, "recognizeKeyFrames", body)

    assert [export_window(c.args[0]) for c in worker._fetch_bytes.await_args_list] == [
        (start, start + 15_000),
        (body["end"] - 500, body["end"]),
        (body["end"] - 500, body["end"] + 500),
    ]
    assert worker.vision.describe.await_args.kwargs["frame_offsets_s"] == [0.2, 2.0, 4.2]
    assert [t["trackerID"] for t in worker._post_ram_callback.await_args.args[1]["thumbnailTags"]] == [1, 2]


async def test_object_type_filter_skips_extra_caption_exports_but_indexes_late_detection(
    worker, long_recognize_event,
):
    worker.config.vision.max_frames = 3
    worker.config.vision.caption_object_types = ["person"]
    start = EXPORT_START
    body = long_recognize_event
    body["keyMoments"] = [start + 2000]
    body["thumbnailMeta"] = [object_meta(1, start, "vehicle"), object_meta(2, body["end"], "vehicle")]
    worker._fetch_bytes.side_effect = [b"main", b"index"]

    await execute(worker, "recognizeKeyFrames", body)

    worker.vision.describe.assert_not_awaited()
    assert [export_window(c.args[0]) for c in worker._fetch_bytes.await_args_list] == [
        (start, start + 15_000),
        (body["end"] - 500, body["end"] + 500),
    ]
    assert [t["trackerID"] for t in worker._post_ram_callback.await_args.args[1]["thumbnailTags"]] == [1, 2]


async def test_distant_caption_person_counts_toward_identity_guard(worker, long_recognize_event):
    worker.config.vision.max_frames = 3
    worker.config.embeddings.max_objects_per_event = 1
    start = EXPORT_START
    body = long_recognize_event
    body["keyMoments"] = [start + 2000]
    first = object_meta(1, start + 2000, "person", confidence=1.0)
    first["roi"]["attributes"] = {"matchedName": "Alice"}
    body["thumbnailMeta"] = [first, object_meta(2, start + 25_000, "person")]
    worker.vision.describe.return_value = VisionResult(description="Two people walk through the yard.")

    await execute(worker, "recognizeKeyFrames", body)

    assert worker.vision.describe.await_args.kwargs["frame_offsets_s"] == [2.0, 25.0]
    assert [t["trackerID"] for t in worker._post_ram_callback.await_args.args[1]["thumbnailTags"]] == [1]
    assert worker._recent_sightings
    assert all(not s.identities for s in worker._recent_sightings)


async def test_recognize_failed_extra_export_backfills_and_falls_back_to_snapshot(worker, long_recognize_event):
    # Cap=1: high-confidence out-of-window thumbnail fails -> backfills with in-window thumbnail.
    body = {
        **long_recognize_event,
        "thumbnailMeta": [
            object_meta(1, EXPORT_START + 25_000, "person", confidence=0.95),
            object_meta(2, EXPORT_START + 3500, "person", confidence=0.5),
        ],
    }
    worker.config.embeddings.max_objects_per_event = 1
    worker._fetch_bytes.side_effect = [b"main", MediaFetchError(EXPORT_PATH, 404)]
    await execute(worker, "recognizeKeyFrames", body)

    payload = worker._post_ram_callback.await_args.args[1]
    assert [(t["trackerID"], t["keyMomentMs"]) for t in payload["thumbnailTags"]] == [
        (2, EXPORT_START + 3500)
    ]

    # Unavailable boundary thumbnail -> falls back to usable in-window ROI snapshot.
    worker._post_ram_callback.reset_mock()
    worker._fetch_bytes.side_effect = [b"main", MediaFetchError(EXPORT_PATH, 404)]
    frame = BytesIO()
    Image.new("RGB", (100, 100), "blue").save(frame, format="JPEG")
    worker._extract_frame.return_value = frame.getvalue()
    body_fb = {
        **long_recognize_event,
        "thumbnailMeta": [object_meta(1, EXPORT_START - 200, "person", confidence=0.9)],
        "roiMeta": [object_meta(9, EXPORT_START + 3500, "person", confidence=0.8)],
    }
    await execute(worker, "recognizeKeyFrames", body_fb)

    fb_payload = worker._post_ram_callback.await_args.args[1]
    assert "thumbnailTags" not in fb_payload
    snaps = [s for km in fb_payload["keyMomentsTags"] for s in km.get("searchSnapshots", ())]
    assert [(s["trackerID"], s["smartDetectSnapshotType"]) for s in snaps] == [(9, "person")]


async def test_recognize_skips_late_starting_extra_export_frame(worker, seeks, long_recognize_event, caplog):
    body = long_recognize_event
    early_ts, late_ts = EXPORT_START + 20_000, EXPORT_START + 21_500
    body["thumbnailMeta"] = [
        object_meta(1, EXPORT_START + 3500, "animal"),
        object_meta(2, early_ts, "person"),
        object_meta(3, late_ts, "person"),
    ]
    del worker._fetch_bytes, worker._extract_frame
    # Extra slice requests [19_500, 22_000], but Protect's recording starts at 21_000 (1s after early_ts).
    worker._fetch_media = AsyncMock(side_effect=[
        (b"main", {"x-start-timestamp": str(EXPORT_START)}),
        (b"extra", {"x-start-timestamp": str(EXPORT_START + 21_000)}),
    ])
    await execute(worker, "recognizeKeyFrames", body)

    payload = worker._post_ram_callback.await_args.args[1]
    assert [(t["trackerID"], t["keyMomentMs"]) for t in payload["thumbnailTags"]] == [
        (1, EXPORT_START + 3500),
        (3, late_ts),
    ]
    assert f"Skipping late index frame event=evt ts={early_ts}" in caplog.text


async def test_recognize_skips_extra_exports_when_deadline_is_tight(worker, long_recognize_event, caplog):
    body = long_recognize_event
    body["thumbnailMeta"] = [
        object_meta(1, EXPORT_START + 3500, "animal"),
        object_meta(2, EXPORT_START + 25_000, "person"),
    ]
    await worker.submit({"command": "recognizeKeyFrames", "payload": body})
    job = worker._queue.get_nowait()
    job.deadline = time.monotonic() + 10.0  # below headroom -> skip optional extra export
    await worker._execute(job)

    assert worker._fetch_bytes.await_count == 1
    payload = worker._post_ram_callback.await_args.args[1]
    assert [(t["trackerID"], t["keyMomentMs"]) for t in payload["thumbnailTags"]] == [
        (1, EXPORT_START + 3500)
    ]
    assert "extra-export budget exhausted" in caplog.text


async def test_multi_person_identity_guard_counts_untyped_person_meta_and_boundary_thumbnails(
    worker, long_recognize_event
):
    assert count_person_trackers(
        {"personMeta": [object_meta(1, 1000), object_meta(2, 1200)]}, 0, 5000
    ) == 2

    # Recognized person inside clip + second person at boundary thumbnail must not seed identity propagation.
    body = {
        **long_recognize_event,
        "thumbnailMeta": [
            {
                "ts": EXPORT_START + 3500,
                "roi": {
                    "trackerId": 1,
                    "coord": [200, 100, 300, 400],
                    "objectType": "person",
                    "attributes": {"matchedName": "Alice"},
                },
            },
            object_meta(2, EXPORT_START - 200, "person"),
        ],
    }
    await execute(worker, "recognizeKeyFrames", body)
    assert all(s.identities == () for s in worker._recent_sightings)


async def test_recognize_preserves_out_of_window_wildlife_during_vlm_reconciliation(
    worker, long_recognize_event
):
    body = {
        **long_recognize_event,
        "thumbnailMeta": [
            object_meta(1, EXPORT_START + 3500, "animal"),
            object_meta(2, EXPORT_START + 25_000, "animal"),
        ],
    }
    worker.wildlife.classify = AsyncMock(side_effect=[
        WildlifeResult("dog", 0.45, False, ("dog", "animal")),
        WildlifeResult("coyote", 0.42, True, ("coyote", "animal")),
    ])
    worker.vision.describe.return_value = VisionResult(
        description="A dog crosses the driveway.",
        tags=["dog", "driveway"],
        animals=["dog"],
    )
    await execute(worker, "recognizeKeyFrames", body)

    tags_by_id = {
        t["trackerID"]: {tag["tag"] for tag in t["tags"]}
        for t in worker._post_ram_callback.await_args.args[1]["thumbnailTags"]
    }
    assert "dog" in tags_by_id[1] and "coyote" not in tags_by_id[1]
    assert "coyote" in tags_by_id[2] and "dog" not in tags_by_id[2]


async def test_recognize_person_and_wildlife(worker):
    worker.wildlife.classify = AsyncMock(return_value=WildlifeResult("hawk", 0.35, True, ("bird",)))
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": [
                        {"trackerId": i, "coord": [500 * i, 0, 400, 400], "objectType": kind}
                        for i, kind in enumerate(("person", "animal"))
                    ],
                }
            ],
        },
    )
    worker.wildlife.classify.assert_awaited_once_with(VECTOR)
    assert "hawk (predator)" in worker.vision.describe.await_args.kwargs["hint"]
    payload = worker._post_ram_callback.await_args.args[1]
    person, animal = payload["thumbnailTags"]
    assert person["reidEmbed"] == [50.0] + [0.0] * 1023
    assert "reidEmbed" not in animal
    assert "bird" in {t["tag"] for t in animal["tags"]}
    assert "bird" not in {t["tag"] for t in person["tags"]}
    assert "bird" in {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    assert "hawk" in payload["description"]
    assert worker.recent_activity[0]["wildlife"] == [{"species": "hawk", "isPredator": True}]


@pytest.mark.parametrize("kinds", [[], ["vehicle", "animal", "package"]])
async def test_no_people_posts_empty_segment_results(worker, kinds):
    worker.detector = SimpleNamespace(detect=AsyncMock(return_value=[
        SimpleNamespace(object_type=kind, box_norm=(0.0, 0.0, 1.0, 1.0)) for kind in kinds
    ]))
    await execute(
        worker,
        "RequestAI",
        {
            "targetUri": ":7445/segment-url",
            "resUrl": "/segments",
            "payload": {"imageUrl": "/image"},
        },
    )
    worker.embedder.embed_image_crops.assert_not_awaited()
    assert worker._post_json_callback.await_args.args[1] == {"results": []}


@pytest.mark.parametrize("use_roi", [True, False])
# With vision off there is no VLM caption to localize, so vision.language must not drop the suffix.
@pytest.mark.parametrize("language", ["", "French"])
async def test_animal_without_indexed_animal_thumbnail(worker, use_roi, language):
    worker.wildlife.classify = AsyncMock(return_value=WildlifeResult("deer", 0.4, False, ("deer",)))
    worker.vision.enabled = False
    worker.config.vision.language = language
    body = {
        "ramType": "video",
        "reqUrl": "/export",
        "camera": "cam",
        "event": "evt",
        "start": 1000,
        "end": 5000,
        "keyMoments": [3000],
        "smartDetectTypes": ["animal"],
        "thumbnailMeta": [
            {"ts": 3000, "roi": {"objectType": "person", "trackerId": 1, "coord": [0, 0, 400, 400]}}
        ],
    }
    if use_roi:
        body["roiMeta"] = [
            {
                "ts": 3200,
                "roi": {"objectType": "animal", "trackerId": 2, "coord": [600, 0, 400, 400]},
            }
        ]
    await execute(worker, "recognizeKeyFrames", body)
    worker.wildlife.classify.assert_awaited_once_with(VECTOR)
    payload = worker._post_ram_callback.await_args.args[1]
    assert "deer" in payload["description"]
    assert "deer" not in {t["tag"] for t in payload["thumbnailTags"][0]["tags"]}
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_vlm_species_overrides_contradicting_clip_wildlife(worker):
    """Regression: CLIP guessing bobcat must not override a VLM caption identifying a deer."""
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("bobcat", 0.29, True, ("animal",), runner_up="deer", margin=0.025)
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Deer stands still on right side of driveway.",
            tags=["deer", "driveway", "stand"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-deer",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [620, 220, 120, 160], "objectType": "animal"},
                }
            ],
        },
    )
    assert "verify visually" in worker.vision.describe.await_args.kwargs["hint"]
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "Deer stands still on right side of driveway."
    assert "bobcat" not in payload["description"].lower()
    scene_tags = {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    thumb_tags = {t["tag"] for t in payload["thumbnailTags"][0]["tags"]}
    assert "deer" in scene_tags
    assert "deer" in thumb_tags
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_vlm_species_prevents_conflicting_clip_ram_tags(worker):
    """CLIP misclassifying a deer as coyote must not leak a coyote tag into scene or thumbnail tags."""
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("coyote", 0.30, True, ("coyote",))
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Person watches a deer on the driveway.",
            tags=["person", "deer", "driveway"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-mixed",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": [
                        {"trackerId": 0, "coord": [0, 0, 300, 400], "objectType": "person"},
                        {"trackerId": 1, "coord": [500, 0, 300, 400], "objectType": "animal"},
                    ],
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "Person watches a deer on the driveway."
    scene_tags = {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    person, animal = payload["thumbnailTags"]
    assert "coyote" not in scene_tags
    assert "coyote" not in {t["tag"] for t in animal["tags"]}
    assert "deer" in {t["tag"] for t in animal["tags"]}
    assert "deer" not in {t["tag"] for t in person["tags"]}
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_plural_vlm_species_does_not_append_redundant_detected_animal(worker):
    worker.wildlife.classify = AsyncMock(return_value=WildlifeResult("dog", 0.34, False, ("dog",)))
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Two dogs walk past the driveway.",
            tags=["dog", "driveway"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-dogs",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [500, 0, 300, 300], "objectType": "animal"},
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "Two dogs walk past the driveway."
    assert worker.recent_activity[0]["wildlife"] == [{"species": "dog", "isPredator": False}]


async def test_empty_vlm_scene_discards_clip_wildlife_false_positive(worker):
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("raccoon", 0.30, True, ("raccoon",))
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="No vehicles, people, or animals detected in frames.",
            tags=["driveway", "animal"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-empty",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [500, 0, 300, 300], "objectType": "animal"},
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "No vehicles, people, or animals detected in frames."
    assert "raccoon" not in {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    assert "wildlife" not in worker.recent_activity[0]


@pytest.mark.parametrize("subjects,expected_person", [([], False), (None, True), (["person"], True)])
async def test_person_thumbnail_tag_respects_explicit_empty_scene(worker, subjects, expected_person):
    worker.vision.describe.return_value = VisionResult(
        description="No person visible in the yard." if subjects == [] else "View of the yard.",
        subjects=subjects,
    )
    await execute(worker, "recognizeKeyFrames", {
        "ramType": "video", "reqUrl": "/export", "resUrl": "/result", "camera": "cam",
        "event": "evt", "start": 1000, "end": 5000, "keyMoments": [3000],
        "thumbnailMeta": [{"ts": 3000, "roi": {
            "trackerId": 1, "coord": [300, 300, 300, 400], "objectType": "person",
        }}],
    })
    payload = worker._post_ram_callback.await_args.args[1]
    scene_tags = {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    assert "yard" in scene_tags
    assert "person" not in scene_tags
    thumbnail = payload["thumbnailTags"][0]
    assert ("person" in {t["tag"] for t in thumbnail["tags"]}) == expected_person
    assert thumbnail["imgEmbed"] == VECTOR


async def test_tiny_animal_crop_skips_clip_wildlife_classification(worker):
    worker.wildlife.classify = AsyncMock(
        return_value=WildlifeResult("bobcat", 0.29, True, ("animal",))
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-tiny",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [500, 200, 20, 20], "objectType": "animal"},
                }
            ],
        },
    )
    worker.wildlife.classify.assert_not_awaited()
    payload = worker._post_ram_callback.await_args.args[1]
    assert "bobcat" not in payload["description"].lower()


async def test_multi_frame_same_tracker_consolidates_before_vlm_hint(worker):
    worker.wildlife.classify = AsyncMock(
        side_effect=[
            WildlifeResult("deer", 0.31, False, ("deer",)),
            WildlifeResult("deer", 0.29, False, ("deer",)),
            WildlifeResult("bobcat", 0.27, True, ("animal",)),
        ]
    )
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(description="An animal stands on the driveway.", tags=["animal"])
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-track",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": ts,
                    "roi": {"trackerId": 9, "coord": [500, 100, 200, 200], "objectType": "animal"},
                }
                for ts in (1500, 2500, 3500)
            ],
        },
    )
    hint = worker.vision.describe.await_args.kwargs["hint"]
    assert "deer (non-predator)" in hint
    assert "bobcat" not in hint
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "An animal stands on the driveway. Detected animal: deer."
    assert worker.recent_activity[0]["wildlife"] == [{"species": "deer", "isPredator": False}]


async def test_structured_vlm_subjects_and_vehicle_interaction_drive_worker_logic(worker):
    from keystone.worker import (
        _description_mentions_class,
        _is_empty_description,
        _is_plausible_vehicle_person_link,
    )

    # Structured subjects=[] marks quiet non-standard captions empty without regex matching.
    assert _is_empty_description("Quiet driveway at night.", subjects=[]) is True
    assert _is_empty_description("Quiet driveway at night.", subjects=["animal"]) is False

    # Multi-subject scenes still require the caption/tags to mention a class before storing it.
    assert (
        _description_mentions_class(
            "White Tesla sedan exits the driveway.",
            ["white", "tesla", "sedan"],
            None,
            "person",
            subjects=["vehicle", "person"],
        )
        is False
    )
    assert (
        _description_mentions_class(
            "White Tesla sedan exits the driveway.",
            ["white", "tesla", "sedan"],
            None,
            "vehicle",
            subjects=["vehicle", "person"],
        )
        is True
    )
    # Fallback vocabulary preserves vehicle types and plural animals without subjects.
    assert _description_mentions_class("Red coupe exits.", [], None, "vehicle") is True
    assert _description_mentions_class("Blue hatchback parks.", [], None, "vehicle") is True
    assert _description_mentions_class("Two foxes walk alongside a man.", [], None, "animal") is True
    assert _description_mentions_class("Raccoons near the porch.", [], None, "animal") is True

    # Structured vehicle_interaction overrides prose verb matching; fallback uses whole tokens.
    assert (
        _is_plausible_vehicle_person_link(
            "Person climbs out of the parked SUV.",
            face_inside_vehicle=False,
            vehicle_interaction="occupant",
        )
        is True
    )
    assert (
        _is_plausible_vehicle_person_link(
            "Person walks past the driver side of the car.",
            face_inside_vehicle=False,
            vehicle_interaction="passing",
        )
        is False
    )
    assert (
        _is_plausible_vehicle_person_link(
            "A person stands on the doorstep in front of a parked car.",
            face_inside_vehicle=False,
        )
        is False
    )

    # Structured animals=["fox squirrel"] resolves to squirrel, appends it to generic prose, and tags thumbnail.
    worker.wildlife.classify = AsyncMock(return_value=None)
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="Animal stands still near the right edge of the driveway.",
            tags=["driveway"],
            subjects=["animal"],
            animals=["fox squirrel"],
            vehicle_interaction="none",
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "video",
            "reqUrl": "/export",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-structured",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [600, 200, 150, 180], "objectType": "animal"},
                }
            ],
        },
    )
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == (
        "Animal stands still near the right edge of the driveway. Detected animal: squirrel."
    )
    assert "squirrel" in {t["tag"] for t in payload["thumbnailTags"][0]["tags"]}
    assert worker.recent_activity[0]["wildlife"] == [{"species": "squirrel", "isPredator": False}]
    # Cross-camera sighting also carries the reconciled species for downstream cameras.
    assert "Detected animal: squirrel." in worker._recent_sightings[-1].description

    hint = worker._build_context_hint(
        camera_id="next", start_ms=5100, end_ms=5200, queries=[("animal", VECTOR)]
    )
    assert "animal (species=squirrel)" in hint

    # describeImage path also consumes structured animals into description, tags, and sightings.
    worker.vision.describe = AsyncMock(
        return_value=VisionResult(
            description="An animal crosses the driveway.",
            tags=["driveway"],
            subjects=["animal"],
            animals=["deer"],
        )
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": "image",
            "reqUrl": "/snapshot.jpg",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt-desc-img",
            "start": 6000,
            "end": 6000,
            "keyMoment": 6000,
            "thumbnailMeta": [
                {"ts": 6000, "roi": {"trackerId": i, "coord": [50, 50, 200, 200], "objectType": kind}}
                for i, kind in enumerate(("animal", "vehicle", "vehicle"), start=1)
            ],
        },
    )
    desc_payload = worker._post_ram_callback.await_args.args[1]
    assert desc_payload["description"] == "An animal crosses the driveway. Detected animal: deer."
    assert "deer" in {t["tag"] for t in desc_payload["keyMomentsTags"][0]["tags"]}
    assert "Detected animal: deer." in worker._recent_sightings[-1].description
    assert worker._recent_sightings[-1].class_tracker_count == 1
    for query_class in ("animal", None):
        hint = worker._build_context_hint(
            camera_id="next", start_ms=6200, end_ms=6300, queries=[(query_class, VECTOR)]
        )
        assert "animal (species=deer)" in hint



def test_localized_mixed_class_sightings_use_structured_subjects(worker):
    worker.config.vision.language = "French"
    worker._record_sightings(
        camera_id="cam",
        start_ms=1000,
        end_ms=5000,
        description="Une personne marche près d'une voiture brune.",
        queries=[("person", VECTOR), ("vehicle", VECTOR), ("animal", VECTOR)],
        tags=["driveway"],
        attributes={"vehicle_color": "brown"},
        subjects=["person", "vehicle"],
    )

    assert {s.object_class for s in worker._recent_sightings} == {"person", "vehicle"}
    assert all(s.event_classes == {"person", "vehicle"} for s in worker._recent_sightings)


def test_localized_sightings_without_subjects_ignore_prose_class_words(worker):
    worker.config.vision.language = "French"
    worker._record_sightings(
        camera_id="cam",
        start_ms=1000,
        end_ms=5000,
        # French "car" means "because"; it must not mark the caption as a vehicle sighting.
        description="Une femme marche vers la porte car il pleut.",
        queries=[("person", VECTOR), ("vehicle", VECTOR)],
        tags=["person"],
        attributes={"clothing": "red coat"},
    )

    assert {s.object_class for s in worker._recent_sightings} == {"person"}


def test_vision_allowed_cameras_prevents_unlisted_sightings_from_being_stored(worker):
    worker.config.vision.allowed_cameras = ["AA-bb"]
    for camera_id in ("unlisted", "aa:BB"):
        worker._record_sightings(
            camera_id=camera_id,
            start_ms=1000,
            end_ms=5000,
            description="A person walks past the doorway.",
            queries=[("person", VECTOR)],
        )

    assert [sighting.camera_id for sighting in worker._recent_sightings] == ["aa:BB"]


@pytest.mark.parametrize("ram_type", ["video", "image"])
async def test_localized_description_uses_structured_ram_tags(worker, ram_type):
    worker.config.vision.language = "  French "
    worker.wildlife.classify = AsyncMock(return_value=None)
    description = "Un cerf longe une voiture brune car la voie est fermée pour travaux."
    worker.vision.describe.return_value = VisionResult(
        description=description,
        tags=["driveway"],
        attributes={"vehicle_color": "brown"},
        subjects=["animal", "vehicle"],
        animals=["deer"],
    )
    await execute(
        worker,
        "recognizeKeyFrames",
        {
            "ramType": ram_type,
            "reqUrl": "/media",
            "resUrl": "/result",
            "camera": "cam",
            "event": "evt",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [
                {
                    "ts": 3000,
                    "roi": {"trackerId": 1, "coord": [600, 200, 150, 180], "objectType": "animal"},
                }
            ],
        },
    )

    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == description
    scene_tags = {t["tag"] for t in payload["keyMomentsTags"][0]["tags"]}
    assert {"driveway", "brown", "deer"} <= scene_tags
    assert {"car", "pour"}.isdisjoint(scene_tags)
    if ram_type == "video":
        thumbnail_tags = {t["tag"] for t in payload["thumbnailTags"][0]["tags"]}
        assert {"driveway", "deer"} <= thumbnail_tags
        assert {"car", "pour"}.isdisjoint(thumbnail_tags)


@asynccontextmanager
async def running(worker):
    await worker.start()
    try:
        yield
    finally:
        await worker.stop()


def caption_request(event, ram_type="video"):
    return {
        "command": "recognizeKeyFrames",
        "payload": {
            "event": event,
            "camera": f"cam-{event}",
            "ramType": ram_type,
            "reqUrl": "/export",
            "start": 1000,
            "end": 5000,
            "keyMoments": [3000],
            "thumbnailMeta": [{
                "ts": 3000,
                "roi": {"trackerId": 1, "coord": [200, 100, 300, 400], "objectType": "person"},
            }],
        },
    }


@pytest.mark.parametrize("has_event_start", [True, False])
async def test_video_notification_uses_event_start_and_middle_frame(worker, has_event_start):
    worker.config.vision.max_frames = 3
    worker.config.caption_window_ms = 6000
    worker.config.embeddings.enabled = False
    frames = [b"first frame", b"middle frame", b"last frame"]
    worker._extract_frame.side_effect = frames
    start = EXPORT_START
    body = caption_request("evt")["payload"]
    body.update(start=start, end=start + 15_000, keyMoments=[start + 10_000], thumbnailMeta=[])
    body["reqUrl"] = EXPORT_URL
    if not has_event_start:
        del body["start"]

    await execute(worker, "recognizeKeyFrames", body)

    media_url = worker._fetch_bytes.await_args.args[0]
    assert parse_qs(urlsplit(media_url).query)["start"] == [str(start + 7000)]
    assert worker.vision.describe.await_args.args[0] == frames
    worker.notifier.notify.assert_awaited_once()
    notification = worker.notifier.notify.await_args.kwargs
    assert notification["event_timestamp_ms"] == (start if has_event_start else None)
    assert notification["thumbnail_jpeg"] == frames[1]


async def test_video_caption_preserves_key_moments_when_start_missing_from_payload_and_url(worker):
    worker.config.vision.max_frames = 1
    worker.config.embeddings.enabled = False
    worker._extract_frame.side_effect = [b"key-moment-frame"]
    end_ms = EXPORT_START + 15_000
    key_moment_ms = end_ms - 11_000
    body = caption_request("evt-no-start")["payload"]
    body.update(
        end=end_ms,
        keyMoments=[key_moment_ms],
        thumbnailMeta=[{
            "ts": key_moment_ms,
            "roi": {"trackerId": 1, "coord": [200, 100, 300, 400], "objectType": "person"},
        }],
    )
    body["reqUrl"] = "/proxy/protect/api/video/export"
    del body["start"]

    await execute(worker, "recognizeKeyFrames", body)

    payload = worker._post_ram_callback.await_args.args[1]
    assert [m["keyMomentMs"] for m in payload["keyMomentsTags"]] == [key_moment_ms]
    worker.notifier.notify.assert_awaited_once()
    assert worker.notifier.notify.await_args.kwargs["event_timestamp_ms"] is None


def on_demand_request(event="manual"):
    return {
        "command": "RequestAI",
        "payload": {
            "targetUri": ":7968/on_demand_inference",
            "timeoutMs": 15_000,
            "resUrl": "/result",
            "payload": {"cameraId": "cam", "eventId": event, "videoUrl": "/export"},
        },
    }


async def test_vision_allowed_cameras_summary_denial_leaves_caption_health_alone(worker):
    worker.config.vision.allowed_cameras = ["AA-bb"]
    worker._record_job_failure("on_demand", "cam", "provider down")

    async with running(worker):
        await worker.submit(on_demand_request())
        await asyncio.wait_for(worker._queue.join(), 1)

    status = worker.status()
    assert (status["completed"], status["captionsSkipped"]["camera"]) == (1, 1)
    assert (status["captionConsecutiveFailed"], status["captionLastSuccessAt"]) == (1, None)


@pytest.mark.parametrize("ram_type", ["video", "image"])
@pytest.mark.parametrize("object_types", [[], ["vehicle"]])
async def test_vision_allowed_cameras_skips_event_before_object_filter(worker, caplog, ram_type, object_types):
    worker.config.vision.allowed_cameras = ["AA-bb"]
    worker.config.vision.caption_object_types = object_types
    worker._vlm_gate.caption = Mock(side_effect=AssertionError("Unlisted cameras must not reserve a vision slot"))
    request = caption_request("unlisted", ram_type)

    with caplog.at_level(logging.INFO, logger="keystone.worker"):
        await execute(worker, request["command"], request["payload"])

    worker._vlm_gate.caption.assert_not_called()
    worker.vision.describe.assert_not_awaited()
    worker._post_ram_callback.assert_awaited_once()
    payload = worker._post_ram_callback.await_args.args[1]
    assert (payload["eventId"], payload["status"], payload["description"]) == ("unlisted", "success", "")
    if ram_type == "video":
        assert payload["thumbnailTags"][0]["imgEmbed"] == VECTOR
    assert worker.status()["captionsSkipped"] == {"camera": 1, "object_type": 0}
    assert caplog.text.count("Skipping caption event=unlisted cam=cam-unlisted objects=['person'] reason=camera") == 1


async def test_vision_allowed_cameras_count_no_skips_with_vision_disabled(worker):
    worker.vision.enabled = False
    worker.config.vision.allowed_cameras = ["AA-bb"]
    request = caption_request("unlisted")

    await execute(worker, request["command"], request["payload"])

    worker.vision.describe.assert_not_awaited()
    assert worker.status()["captionsSkipped"] == {"camera": 0, "object_type": 0}
    assert worker.caption_count == 1


@pytest.mark.parametrize("ram_type", ["video", "image"])
async def test_vision_allowed_cameras_passes_normalized_camera_id_to_event_describe(worker, ram_type):
    worker.config.vision.allowed_cameras = ["AA-bb"]
    request = caption_request("allowed", ram_type)
    request["payload"]["camera"] = "aa:BB"

    await execute(worker, request["command"], request["payload"])

    worker.vision.describe.assert_awaited_once()
    assert worker.vision.describe.await_args.kwargs["camera_id"] == "aa:BB"
    assert worker._post_ram_callback.await_args.args[1]["description"] == "Motion in the yard."


@pytest.mark.parametrize(
    ("body", "camera"),
    [
        ({"cameraId": "unlisted", "camera": "aa:BB", "videoUrl": "/export?camera=aa:BB"}, "unlisted"),
        ({"reqUrls": ["", "/export?camera=unlisted", "/export?camera=aa:BB"]}, "unlisted"),
        ({"videoUrl": "/export"}, "?"),
    ],
)
async def test_vision_allowed_cameras_blocks_summary_before_media(worker, caplog, body, camera):
    worker.config.vision.allowed_cameras = ["AA-bb"]
    worker._scan_faces_images = AsyncMock(return_value=None)
    worker._vlm_gate.summary = Mock(side_effect=AssertionError("Unlisted cameras must not reserve a vision slot"))
    request = on_demand_request()
    request["payload"]["payload"] = {**body, "eventId": "manual"}

    with caplog.at_level(logging.INFO, logger="keystone.worker"):
        await execute(worker, request["command"], request["payload"])

    worker._fetch_bytes.assert_not_awaited()
    worker._extract_frame.assert_not_awaited()
    worker._scan_faces_images.assert_not_awaited()
    worker._vlm_gate.summary.assert_not_called()
    worker.vision.describe.assert_not_awaited()
    worker._post_json_callback.assert_awaited_once()
    assert worker._post_json_callback.await_args.args[1] == {
        "description": "AI Summary is turned off for this camera in Keystone.",
    }
    assert worker.status()["captionsSkipped"] == {"camera": 1, "object_type": 0}
    assert worker.caption_count == 0
    assert caplog.text.count(f"Skipping AI Summary event=manual cam={camera} reason=camera") == 1


@pytest.mark.parametrize(
    ("body", "selected"),
    [
        (
            {"cameraId": "aa:BB", "camera": "unlisted", "videoUrl": "/preferred?camera=unlisted",
             "reqUrls": ["/unused"], "reqUrl": "/unused"},
            "/preferred?camera=unlisted",
        ),
        ({"camera": "aa:BB", "reqUrl": "/fallback?camera=unlisted"}, "/fallback?camera=unlisted"),
        ({"reqUrls": ["", "/selected?camera=aa:BB", "/unused?camera=unlisted"]}, "/selected?camera=aa:BB"),
    ],
)
async def test_vision_allowed_cameras_preserves_summary_camera_and_url_precedence(worker, body, selected):
    worker.config.vision.allowed_cameras = ["AA-bb"]
    request = on_demand_request()
    request["payload"]["payload"] = {**body, "eventId": "manual"}

    await execute(worker, request["command"], request["payload"])

    worker._fetch_bytes.assert_awaited_once_with(worker.media_origin + selected)
    worker.vision.describe.assert_awaited_once()
    assert worker.vision.describe.await_args.kwargs["camera_id"] == "aa:BB"
    assert worker._post_json_callback.await_args.args[1] == {"description": "Motion in the yard."}


@pytest.mark.parametrize(("ram_type", "object_type"), [("video", "vehicle"), ("video", None), ("image", "vehicle")])
async def test_caption_object_type_skip_preserves_callback_and_latency(worker, caplog, ram_type, object_type):
    worker.config.vision.caption_object_types = ["person", "animal"]
    worker._vlm_gate.caption = Mock(side_effect=AssertionError("Skipped captions must not reserve a vision slot"))
    worker.caption_count, worker.caption_total_ms, worker.last_caption_ms = 2, 37, 19
    request = caption_request("filtered", ram_type)
    request["payload"]["thumbnailMeta"] = [object_meta(1, 3000, object_type)] if object_type else []

    with caplog.at_level(logging.INFO, logger="keystone.worker"):
        await execute(worker, request["command"], request["payload"])

    worker._vlm_gate.caption.assert_not_called()
    worker.vision.describe.assert_not_awaited()
    worker._post_ram_callback.assert_awaited_once()
    payload = worker._post_ram_callback.await_args.args[1]
    assert (payload["eventId"], payload["status"], payload["description"]) == ("filtered", "success", "")
    if ram_type == "video" and object_type:
        assert payload["thumbnailTags"][0]["imgEmbed"] == VECTOR
        assert "vehicle" in {tag["tag"] for tag in payload["thumbnailTags"][0]["tags"]}
    assert not worker._recent_sightings
    assert (worker.caption_count, worker.caption_total_ms, worker.last_caption_ms) == (2, 37, 19)
    assert worker.status()["captionsSkipped"] == {"camera": 0, "object_type": 1}
    assert next(e for e in worker.recent_activity if e["eventId"] == "filtered")["captionSkipped"] == "object_type"
    objects = [object_type] if object_type else []
    assert caplog.text.count(f"Skipping caption event=filtered cam=cam-filtered objects={objects} reason=object_type") == 1


async def test_caption_skips_leave_the_caption_health_streak_alone(worker):
    worker.config.vision.caption_object_types = ["animal"]
    worker._record_job_failure("recognizeKeyFrames", "cam-x", "provider down")

    async with running(worker):
        await worker.submit(caption_request("skipped"))
        await asyncio.wait_for(worker._queue.join(), 1)

    status = worker.status()
    assert (status["completed"], status["captionsSkipped"]) == (1, {"camera": 0, "object_type": 1})
    assert (status["captionConsecutiveFailed"], status["captionLastSuccessAt"]) == (1, None)


@pytest.mark.parametrize("wildlife_promotion", [False, True])
async def test_caption_object_type_matches_mixed_events_and_wildlife(worker, wildlife_promotion):
    worker.config.vision.caption_object_types = ["animal" if wildlife_promotion else "person"]
    body = caption_request("allowed")["payload"]
    if wildlife_promotion:
        body["smartDetectTypes"] = ["animal"]
        worker.wildlife.classify = AsyncMock(return_value=WildlifeResult("deer", 0.4, False, ("deer",)))
    else:
        body["thumbnailMeta"].append(object_meta(2, 3000, "vehicle"))

    await execute(worker, "recognizeKeyFrames", body)

    worker.vision.describe.assert_awaited_once()
    focus = worker.vision.describe.await_args.kwargs["focus_objects"]
    assert focus == (["person", "animal"] if wildlife_promotion else ["person", "vehicle"])
    assert worker.status()["captionsSkipped"] == {"camera": 0, "object_type": 0}
    assert worker.caption_count == 1


@pytest.mark.parametrize("source", ["personMeta", "smartDetectTypes"])
async def test_caption_object_types_see_detections_beyond_thumbnails(worker, source):
    # The thumbnails list only a vehicle; the person appears in other Protect metadata.
    worker.config.vision.caption_object_types = ["person"]
    body = caption_request("hidden-person")["payload"]
    body["thumbnailMeta"] = [object_meta(1, 3000, "vehicle")]
    body[source] = [object_meta(2, 3000)] if source == "personMeta" else ["vehicle", "person"]

    await execute(worker, "recognizeKeyFrames", body)

    worker.vision.describe.assert_awaited_once()
    assert worker.status()["captionsSkipped"] == {"camera": 0, "object_type": 0}


def test_event_detection_types_reads_all_metadata_and_smart_types():
    body = {
        "thumbnailMeta": [object_meta(1, 3000, "vehicle")],
        "vehicleMeta": [object_meta(2, 3000)],
        "faceMeta": [object_meta(3, 3000)],
        "smartDetectTypes": ["licensePlate", "Animal", "smoke"],
    }
    assert event_detection_types(body) == {"vehicle", "person", "animal"}
    assert event_detection_types({"smartDetectTypes": ["face", "package"]}) == {"person", "package"}
    assert event_detection_types({}) == set()


async def test_caption_object_types_do_not_filter_on_demand_summary(worker):
    worker.config.vision.caption_object_types = ["animal"]
    request = on_demand_request()

    await execute(worker, request["command"], request["payload"])

    assert worker.vision.describe.await_args.kwargs["summary_only"]
    assert worker._post_json_callback.await_args.args[1] == {"description": "Motion in the yard."}
    assert worker.status()["captionsSkipped"] == {"camera": 0, "object_type": 0}


async def test_on_demand_summary_passes_remembered_lpr_identity_as_vehicle(worker):
    worker._remember_event_identities(
        "manual", [Identity("ABC123", "lpr", kind="vehicle", plate="ABC123")],
    )
    request = on_demand_request()
    await execute(worker, request["command"], request["payload"])

    kwargs = worker.vision.describe.await_args.kwargs
    assert kwargs["summary_only"] is True
    assert kwargs["people"] == []
    assert kwargs["vehicles"] == ["the vehicle with license plate ABC123 (read by license plate recognition)"]


@pytest.mark.parametrize("vision_enabled", [False, True])
async def test_non_clip_indexing_embeds_trigger_types_without_caption(worker, vision_enabled):
    worker.vision.enabled = vision_enabled
    worker.config.vision.caption_object_types = ["person"]
    worker.config.embeddings.backend = "ollama"
    worker.embedder.embed_text = AsyncMock(return_value=VECTOR)
    body = caption_request("vehicle")["payload"]
    body["thumbnailMeta"] = [object_meta(1, 3000, "vehicle")]

    await execute(worker, "recognizeKeyFrames", body)

    worker.vision.describe.assert_not_awaited()
    worker.embedder.embed_text.assert_awaited_once_with("vehicle")
    assert worker._post_ram_callback.await_args.args[1]["thumbnailTags"][0]["imgEmbed"] == VECTOR
    assert worker.status()["captionsSkipped"] == {"camera": 0, "object_type": int(vision_enabled)}
    assert worker.caption_count == int(not vision_enabled)


async def test_non_clip_indexing_embeds_untyped_metadata_classes(worker):
    worker.config.vision.caption_object_types = ["person"]
    worker.config.embeddings.backend = "ollama"
    worker.embedder.embed_text = AsyncMock(return_value=VECTOR)
    body = caption_request("untyped")["payload"]
    body["thumbnailMeta"] = []
    body["vehicleMeta"] = [object_meta(1, 3000)]
    frame = BytesIO()
    Image.new("RGB", (100, 100), "red").save(frame, format="JPEG")
    worker._extract_frame.return_value = frame.getvalue()

    await execute(worker, "recognizeKeyFrames", body)

    worker.vision.describe.assert_not_awaited()
    worker.embedder.embed_text.assert_awaited_once_with("vehicle")


@pytest.fixture
async def worker_clock(monkeypatch):
    # Advance admission and asyncio's timeout clock together, keeping real I/O responsive.
    loop = asyncio.get_running_loop()
    real_time = loop.time
    clock = SimpleNamespace(elapsed=0)
    monkeypatch.setattr(loop, "time", lambda: real_time() + clock.elapsed)
    monkeypatch.setattr("keystone.worker.time", SimpleNamespace(monotonic=loop.time, time=time.time))
    return clock


async def test_on_demand_admission_logs_timeout(worker, caplog):
    with caplog.at_level(logging.INFO, logger="keystone.worker"):
        await worker.submit(on_demand_request())

    assert "Admitted on_demand (camera=cam event=manual queue=1) timeout=15.0s" in caplog.text


async def test_on_demand_success_logs_phase_timings(worker, worker_clock, caplog):
    async def fetch_media(_url):
        worker_clock.elapsed += 0.3
        return b"media"

    async def describe(*args, **kwargs):
        worker_clock.elapsed += 8.1
        return VisionResult(description="Motion in the yard.")

    async def callback(*args, **kwargs):
        worker_clock.elapsed += 0.1

    worker._fetch_bytes.side_effect = fetch_media
    worker.vision.describe.side_effect = describe
    worker._post_json_callback.side_effect = callback

    with caplog.at_level(logging.INFO, logger="keystone.worker"):
        await worker.submit(on_demand_request())
        worker_clock.elapsed = 1
        async with running(worker):
            await asyncio.wait_for(worker._queue.join(), 1)

    assert (worker.completed, worker.failed) == (1, 0)
    assert (
        "On-demand AI Summary event=manual cam=cam in 8.5s: 'Motion in the yard.' "
        "(timeout=15.0s queued=1.0s media=0.3s vlm_wait=0.0s inference=8.1s callback=0.1s)"
    ) in caplog.text


async def test_on_demand_timeout_logs_in_progress_vlm_wait(worker, worker_clock, caplog):
    frame_ready = asyncio.Event()

    async def extract_frame(*args):
        worker_clock.elapsed = 3.6
        frame_ready.set()
        return b"frame"

    worker._extract_frame.side_effect = extract_frame
    async with worker._vlm_gate.caption("cam-busy", "busy"), running(worker):
        await worker.submit(on_demand_request())
        await asyncio.wait_for(frame_ready.wait(), 1)
        worker_clock.elapsed = 15.01
        await asyncio.wait_for(worker._queue.join(), 1)

    assert (worker.completed, worker.failed) == (0, 1)
    assert worker.caption_last_error == "on_demand (camera=cam): TimeoutError"
    worker.vision.describe.assert_not_awaited()
    worker._post_json_callback.assert_not_awaited()
    assert (
        "Job on_demand failed (camera=cam event=manual): TimeoutError after 15.0s "
        "(timeout=15.0s queued=0.0s media=3.6s vlm_wait=11.4s+ (in progress) "
        "inference=skipped callback=skipped)"
    ) in caplog.text


@pytest.mark.parametrize("retain", [True, False])
async def test_caption_burst_shares_one_vision_slot(worker, worker_clock, retain):
    worker.config.vision.process_past_deadline = retain
    started = [asyncio.Event(), asyncio.Event()]
    finish = [asyncio.Event(), asyncio.Event()]

    async def describe(*args, **kwargs):
        idx = worker.vision.describe.await_count - 1
        started[idx].set()
        await finish[idx].wait()
        return VisionResult(description="Person walking.")

    worker.vision.describe.side_effect = describe
    async with running(worker):
        await worker.submit(caption_request("first"))
        await asyncio.wait_for(started[0].wait(), 1)
        worker_clock.elapsed = 18
        await worker.submit(caption_request("second"))
        await asyncio.sleep(0)
        assert not started[1].is_set()
        worker_clock.elapsed = 96
        finish[0].set()
        await asyncio.wait_for(started[1].wait(), 1)
        # The second caption needs 60s of inference, but its admission deadline is t=138.
        worker_clock.elapsed = 156
        asyncio.get_running_loop().call_later(0.001, finish[1].set)
        await asyncio.wait_for(worker._queue.join(), 1)

    expected = ["first", "second"] if retain else ["first"]
    posted = [call.args[1] for call in worker._post_ram_callback.await_args_list]
    assert [payload["eventId"] for payload in posted] == expected
    assert all(payload["thumbnailTags"][0]["imgEmbed"] == VECTOR for payload in posted)
    assert [row["eventId"] for row in reversed(worker.recent_activity)] == expected
    assert (worker.completed, worker.failed) == (len(expected), 2 - len(expected))
    if not retain:
        assert "TimeoutError" in worker.caption_last_error


@pytest.mark.parametrize("ram_type", ["videoWithRecognition", "image"])
async def test_expired_caption_survives_callback_rejection(worker, ram_type, tmp_path):
    with closing(HistoryStore(tmp_path / "history.sqlite")) as history:
        worker.history = history
        deliveries: list[float] = []
        worker.on_indexed_delivery = deliveries.append
        worker._post_ram_callback.side_effect = RuntimeError("RAM callback HTTP 410")
        await worker.submit(caption_request("late", ram_type))
        worker._queue._queue[0].deadline = time.monotonic() - 1
        async with running(worker):
            await asyncio.wait_for(worker._queue.join(), 2)

        worker._post_ram_callback.assert_awaited_once()
        assert not deliveries
        assert (worker.completed, worker.failed) == (1, 0)
        [row] = query_history(history, HistoryQuery.parse({"q": "motion in the yard"}))["items"]
        assert row["eventId"] == "late" and row["protectCallbackDelivered"] is False
        if ram_type == "videoWithRecognition":
            assert row["indexedObjects"] == 0
            worker.notifier.notify.assert_awaited_once()


async def test_on_time_caption_callback_failure_surfaces(worker):
    worker._post_ram_callback.side_effect = RuntimeError("RAM callback HTTP 401")
    with pytest.raises(RuntimeError, match="HTTP 401"):
        await execute(worker, "recognizeKeyFrames", caption_request("early")["payload"])


async def test_expired_on_demand_summary_keeps_its_deadline(worker):
    await worker.submit({
        "command": "RequestAI",
        "payload": {"targetUri": ":7968/on_demand_inference", "resUrl": "/result"},
    })
    worker._queue._queue[0].deadline = time.monotonic() - 1
    async with running(worker):
        await asyncio.wait_for(worker._queue.join(), 1)

    assert (worker.completed, worker.failed) == (0, 1)
    assert "expired before it could run" in worker.caption_last_error
    worker.vision.describe.assert_not_awaited()


async def test_expired_on_demand_summary_logs_queue_time(worker, worker_clock, caplog):
    await worker.submit(on_demand_request())
    worker_clock.elapsed = 16
    with caplog.at_level(logging.WARNING, logger="keystone.worker"):
        async with running(worker):
            await asyncio.wait_for(worker._queue.join(), 1)

    assert (
        "Dropping expired on_demand job (camera=cam event=manual) "
        "(timeout=15.0s queued=16.0s media=skipped"
    ) in caplog.text


@pytest.mark.parametrize("ram_type", ["image", "videoWithRecognition"])
async def test_expired_caption_without_vision_keeps_original_deadline(worker, ram_type):
    worker.vision.enabled = False
    await worker.submit(caption_request("late", ram_type))
    worker._queue._queue[0].deadline = time.monotonic() - 1
    async with running(worker):
        await asyncio.wait_for(worker._queue.join(), 1)

    assert (worker.completed, worker.failed) == (0, 1)
    assert "expired before it could run" in worker.caption_last_error
    worker._fetch_bytes.assert_not_awaited()
    worker._post_ram_callback.assert_not_awaited()


async def test_on_demand_preempts_caption_during_caption_burst(worker, worker_clock):
    started = asyncio.Queue()
    finish = asyncio.Queue()

    async def describe(*args, summary_only=False, **kwargs):
        started.put_nowait("summary" if summary_only else "caption")
        await finish.get()
        return VisionResult(description="Person walking.")

    worker.vision.describe.side_effect = describe
    for event in ("first", "second", "third"):
        await worker.submit(caption_request(event))

    async with running(worker):
        assert await asyncio.wait_for(started.get(), 1) == "caption"
        worker_clock.elapsed = 70
        finish.put_nowait(None)
        assert await asyncio.wait_for(started.get(), 1) == "caption"
        worker_clock.elapsed = 135
        await worker.submit(on_demand_request())
        assert await asyncio.wait_for(started.get(), 1) == "summary"
        worker_clock.elapsed = 140
        finish.put_nowait(None)
        assert await asyncio.wait_for(started.get(), 1) == "caption"
        worker_clock.elapsed = 143
        finish.put_nowait(None)
        assert await asyncio.wait_for(started.get(), 1) == "caption"
        worker_clock.elapsed = 213
        finish.put_nowait(None)
        await asyncio.wait_for(worker._queue.join(), 1)

    assert (worker.completed, worker.failed) == (4, 0)
    assert [item["eventId"] for item in reversed(worker.recent_activity)] == [
        "first", "manual", "second", "third",
    ]


@pytest.mark.parametrize("ram_type", ["video", "image"])
async def test_on_demand_preempts_and_retries_caption(worker, caplog, ram_type):
    caption_started = asyncio.Event()
    caption_stopped = asyncio.Event()
    active = 0

    async def describe(*args, summary_only=False, **kwargs):
        nonlocal active
        active += 1
        try:
            assert active == 1
            if summary_only:
                assert caption_stopped.is_set()
                return VisionResult(description="Requested summary.")
            if not caption_started.is_set():
                caption_started.set()
                try:
                    await asyncio.Future()
                finally:
                    caption_stopped.set()
            return VisionResult(description="Retried caption.")
        finally:
            active -= 1

    worker.vision.describe.side_effect = describe
    with caplog.at_level(logging.INFO, logger="keystone.worker"):
        async with running(worker):
            await worker.submit(caption_request("automatic", ram_type))
            await asyncio.wait_for(caption_started.wait(), 1)
            await worker.submit(on_demand_request())
            await asyncio.wait_for(worker._queue.join(), 1)

    first, summary, retry = worker.vision.describe.await_args_list
    assert first == retry and summary.kwargs["summary_only"]
    worker._post_json_callback.assert_awaited_once_with(
        "https://controller.local:7444/result", {"description": "Requested summary."}
    )
    worker._post_ram_callback.assert_awaited_once()
    assert worker._post_ram_callback.await_args.args[1]["description"] == "Retried caption."
    assert [item["eventId"] for item in reversed(worker.recent_activity)] == ["manual", "automatic"]
    assert caplog.text.count(
        "Paused caption event=automatic cam=cam-automatic for on-demand summary event=manual"
    ) == 1


async def test_on_demand_jobs_keep_fifo_order_without_preempting_each_other(worker):
    inference_started = asyncio.Event()
    finish_inference = asyncio.Event()

    async def describe(*args, **kwargs):
        assert kwargs["summary_only"]
        if not inference_started.is_set():
            inference_started.set()
            await finish_inference.wait()
        return VisionResult(description="Requested summary.")

    worker.vision.describe.side_effect = describe
    async with running(worker):
        await worker.submit(on_demand_request("first"))
        await asyncio.wait_for(inference_started.wait(), 1)
        await worker.submit(on_demand_request("second"))
        await worker.submit(on_demand_request("third"))
        await asyncio.sleep(0)
        assert worker.vision.describe.await_count == 1
        finish_inference.set()
        await asyncio.wait_for(worker._queue.join(), 1)

    assert [item["eventId"] for item in reversed(worker.recent_activity)] == [
        "first", "second", "third",
    ]
    assert worker._post_json_callback.await_count == worker.vision.describe.await_count == 3


async def test_on_demand_waits_until_caption_reaches_describe(worker):
    scanning = asyncio.Event()
    finish_scan = asyncio.Event()
    summary_frame_ready = asyncio.Event()

    async def scan_caption(*args, **kwargs):
        scanning.set()
        await finish_scan.wait()

    async def scan_summary(*args):
        summary_frame_ready.set()

    async def describe(*args, summary_only=False, **kwargs):
        if not summary_only and worker.vision.describe.await_count == 1:
            await asyncio.Future()
        return VisionResult(description="Motion in the yard.")

    worker.faces = SimpleNamespace(
        ready=True,
        gallery=SimpleNamespace(names=[], mentioned_names=lambda _: set(), redact_names=lambda text: text),
    )
    worker._scan_faces = AsyncMock(return_value=None)
    worker._scan_faces_for_vehicle_propagation = scan_caption
    worker._scan_faces_images = scan_summary
    worker._find_identity_propagation_with_origin = lambda **kwargs: (Identity("Alex", "propagated"), 0, 0.0)
    worker.vision.describe.side_effect = describe
    async with running(worker):
        await worker.submit(caption_request("automatic"))
        await asyncio.wait_for(scanning.wait(), 1)
        await worker.submit(on_demand_request())
        await asyncio.wait_for(summary_frame_ready.wait(), 1)
        worker.vision.describe.assert_not_awaited()
        finish_scan.set()
        await asyncio.wait_for(worker._queue.join(), 1)

    assert (worker.completed, worker.failed) == (2, 0)
    assert worker.vision.describe.await_count == 3


async def test_on_demand_timeout_on_lent_slot_resumes_caption(worker, worker_clock):
    caption_started = asyncio.Event()
    summary_started = asyncio.Event()

    async def describe(*args, summary_only=False, **kwargs):
        if summary_only:
            summary_started.set()
            await asyncio.Future()
        if not caption_started.is_set():
            caption_started.set()
            await asyncio.Future()
        return VisionResult(description="Retried caption.")

    worker.vision.describe.side_effect = describe
    async with running(worker):
        await worker.submit(caption_request("automatic"))
        await asyncio.wait_for(caption_started.wait(), 1)
        await worker.submit(on_demand_request())
        await asyncio.wait_for(summary_started.wait(), 1)
        worker_clock.elapsed = 16
        await asyncio.wait_for(worker._queue.join(), 1)

    assert (worker.completed, worker.failed) == (1, 1)
    assert worker.vision.describe.await_count == 3
    worker._post_json_callback.assert_not_awaited()
    worker._post_ram_callback.assert_awaited_once()


async def test_caption_cancelled_while_parked_keeps_slot_reserved_until_summary_finishes(worker):
    caption_started = asyncio.Event()
    summary_started = asyncio.Event()
    finish_summary = asyncio.Event()
    active_summary_task = None
    caption_task = None

    async def fetch_media(_url):
        nonlocal caption_task
        if caption_task is None:
            caption_task = asyncio.current_task()
        return b"media"

    async def describe(*args, summary_only=False, **kwargs):
        nonlocal active_summary_task
        if not summary_only:
            caption_started.set()
            await asyncio.Future()
        assert active_summary_task is None
        active_summary_task = asyncio.current_task()
        try:
            summary_started.set()
            await finish_summary.wait()
            return VisionResult(description="Requested summary.")
        finally:
            active_summary_task = None

    worker._fetch_bytes.side_effect = fetch_media
    worker.vision.describe.side_effect = describe
    async with running(worker):
        await worker.submit(caption_request("automatic"))
        await asyncio.wait_for(caption_started.wait(), 1)
        await worker.submit(on_demand_request("first"))
        await asyncio.wait_for(summary_started.wait(), 1)
        assert caption_task is not None
        caption_task.cancel()
        await asyncio.gather(caption_task, return_exceptions=True)
        # Replace the cancelled worker so another job can contend for the loaned slot.
        worker._tasks.append(asyncio.create_task(worker._worker_loop()))
        await worker.submit(on_demand_request("second"))
        await asyncio.sleep(0)
        assert worker.vision.describe.await_count == 2
        finish_summary.set()
        await asyncio.wait_for(worker._queue.join(), 1)

    assert [item["eventId"] for item in reversed(worker.recent_activity)] == ["first", "second"]
    worker._post_ram_callback.assert_not_awaited()
    assert worker._post_json_callback.await_count == 2


@pytest.mark.parametrize("worker", [2], indirect=True)
async def test_on_demand_uses_free_slot_then_preempts_newest_caption(worker, caplog):
    started = asyncio.Queue()
    finish_captions = asyncio.Event()
    active = 0

    async def describe(*args, summary_only=False, **kwargs):
        nonlocal active
        active += 1
        try:
            assert active <= 2
            started.put_nowait(summary_only)
            if not summary_only:
                await finish_captions.wait()
            return VisionResult(description="Motion in the yard.")
        finally:
            active -= 1

    worker.vision.describe.side_effect = describe
    with caplog.at_level(logging.INFO, logger="keystone.worker"):
        async with running(worker):
            await worker.submit(caption_request("older"))
            assert await asyncio.wait_for(started.get(), 1) is False
            await worker.submit(on_demand_request("free-slot"))
            assert await asyncio.wait_for(started.get(), 1) is True
            await worker.submit(caption_request("newer"))
            assert await asyncio.wait_for(started.get(), 1) is False
            await worker.submit(on_demand_request("contention"))
            assert await asyncio.wait_for(started.get(), 1) is True
            assert await asyncio.wait_for(started.get(), 1) is False
            finish_captions.set()
            await asyncio.wait_for(worker._queue.join(), 1)

    assert (worker.completed, worker.failed) == (4, 0)
    [pause] = [line for line in caplog.messages if line.startswith("Paused caption")]
    assert "event=newer cam=cam-newer for on-demand summary event=contention" in pause
    assert worker._post_json_callback.await_count == worker._post_ram_callback.await_count == 2


async def test_waiting_caption_leaves_worker_available_for_speech(worker):
    caption_started = asyncio.Event()
    finish_caption = asyncio.Event()
    speech_started = asyncio.Event()
    order = []

    async def execute_job(job):
        order.append(job.payload["event"])
        if job.payload["event"] == "first":
            caption_started.set()
            await finish_caption.wait()
        if job.operation == "speechToText":
            speech_started.set()

    worker._execute = execute_job
    worker.stt = AsyncMock()
    async with running(worker):
        await worker.submit(caption_request("first"))
        await asyncio.wait_for(caption_started.wait(), 1)
        await worker.submit(caption_request("queued"))
        await worker.submit({
            "command": "speechToText",
            "payload": {"event": "speech", "camera": "cam", "reqUrl": "/export"},
        })
        await asyncio.wait_for(speech_started.wait(), 1)
        finish_caption.set()
        await asyncio.wait_for(worker._queue.join(), 1)

    assert order == ["first", "speech", "queued"]


async def test_playback_extends_export_without_shifting_caption(worker, seeks):
    del worker._fetch_bytes, worker._extract_frame
    worker.event_clips = Mock()
    worker._fetch_media = AsyncMock(
        return_value=(b"mp4", {"x-start-timestamp": str(EXPORT_START - 4000)})
    )
    await execute(worker, "recognizeKeyFrames", {
        "ramType": "video", "reqUrl": EXPORT_URL, "resUrl": "/result", "camera": "cam",
        "event": "evt", "start": EXPORT_START, "end": EXPORT_START + 15_000,
        "keyMoments": [EXPORT_START + 3000],
    })
    assert f"start={EXPORT_START - 3000}" in worker._fetch_media.await_args.args[0]
    worker.event_clips.put.assert_called_once_with("evt", EXPORT_START - 4000, b"mp4")
    assert seeks == ["7.000"]


@pytest.mark.parametrize("reason", ["rejected", "stalled", "tight_deadline"])
async def test_playback_fallback_uses_original_export_clock(worker, seeks, monkeypatch, reason):
    del worker._fetch_bytes, worker._extract_frame
    worker.event_clips = Mock()
    monkeypatch.setattr("keystone.worker._EXTRA_EXPORT_FETCH_TIMEOUT_S", 0.05)
    original = EXPORT_START - 1000
    requests = []

    async def fetch(url):
        start = int(parse_qs(urlsplit(url).query)["start"][0])
        requests.append(start)
        if start != original:
            if reason == "stalled":
                await asyncio.Event().wait()
            raise MediaFetchError(EXPORT_PATH, 400)
        return b"mp4", {"x-start-timestamp": str(EXPORT_START - 4000)}

    worker._fetch_media = fetch
    await worker.submit({"command": "recognizeKeyFrames", "payload": {
        "ramType": "video", "reqUrl": EXPORT_URL.replace(str(EXPORT_START), str(original)),
        "resUrl": "/result", "camera": "cam", "event": "evt", "start": EXPORT_START,
        "end": EXPORT_START + 15_000, "keyMoments": [EXPORT_START + 3000],
    }})
    job = worker._queue.get_nowait()
    if reason == "tight_deadline":
        job.deadline = time.monotonic() + 10
    async with asyncio.timeout(2):
        await worker._execute(job)
    assert requests == ([original] if reason == "tight_deadline" else [EXPORT_START - 3000, original])
    worker._post_ram_callback.assert_awaited_once()
    worker.event_clips.put.assert_called_once_with("evt", EXPORT_START - 4000, b"mp4")
    assert seeks == ["7.000"]


async def _run_detail_event(worker, clip_species=None, kind="animal"):
    worker.wildlife.classify = AsyncMock(return_value=(
        WildlifeResult(clip_species, 0.33, False, (clip_species,)) if clip_species else None
    ))
    await execute(worker, "recognizeKeyFrames", {
        "ramType": "video", "reqUrl": "/export", "resUrl": "/result",
        "camera": "cam", "event": "test", "start": 1000, "end": 5000, "keyMoments": [3000],
        "thumbnailMeta": [{"ts": 3000, "roi": {
            "trackerId": 1, "coord": [500, 200, 70, 80], "objectType": kind,
        }}],
    })


@pytest.mark.parametrize(
    "evidence,clip_species,accepted",
    [
        ("clear", None, True),
        ("uncertain", None, False),
        ("clear", "dog", False),
        ("uncertain", "squirrel", True),
        (None, None, False),
    ],
)
async def test_animal_detail_reconciled_before_indexing(worker, evidence, clip_species, accepted):
    worker.vision.describe = AsyncMock(return_value=VisionResult(
        description="Squirrel on path.", tags=["squirrel"], subjects=["animal"],
        animals=["squirrel"], animal_evidence=evidence,
    ))
    await _run_detail_event(worker, clip_species)
    worker.vision.describe.assert_awaited_once()
    args = worker.vision.describe.await_args.kwargs
    assert "suggests" not in args["hint"]
    assert args["detail_regions"][0] == pytest.approx((0.50, 0.20, 0.57, 0.28))
    worker._extract_frame.assert_awaited_once_with(b"media", 2.0, max_side=4096)
    payload = worker._post_ram_callback.await_args.args[1]
    activity = worker.recent_activity[0]
    assert payload["description"] == activity["description"] == worker.notifier.notify.await_args.kwargs["description"]
    assert activity.get("wildlife", []) == ([{"species": "squirrel", "isPredator": False}] if accepted else [])
    assert payload["description"] == ("Squirrel on path." if accepted else "Animal in view.")
    for item in [*payload["keyMomentsTags"], *payload["thumbnailTags"]]:
        names = {t["tag"] for t in item["tags"]}
        assert ("squirrel" in names) is accepted
        assert "dog" not in names


def test_detail_selection_requires_exact_frames_and_accounts_for_other_tracks():
    def roi(tracker, ts, coord, kind="animal"):
        return {"ts": ts, "roi": {"trackerId": tracker, "coord": coord, "objectType": kind}}

    body = {"roiMeta": [roi(1, 1000, [900, 0, 60, 80]), roi(1, 2000, [0, 0, 500, 500])]}
    assert not caption_evidence(body, [1001, 2000], 960).details
    evidence = caption_evidence(body, [1000], 960)
    assert set(evidence.details) == {1000} and evidence.single_subject == "animal"
    assert not caption_evidence(body, [1000], 1920).details
    body["thumbnailMeta"] = [roi(2, 1000, [10, 10, 30, 60])]
    assert caption_evidence(body, [1000], 960).single_subject is None
    body["thumbnailMeta"] = [roi(2, 1500, [10, 10, 30, 60], "person"), roi(1, 1600, [10, 10, 30, 60])]
    evidence = caption_evidence(body, [1000, 1500, 1600], 960)
    assert set(evidence.details) == {1000, 1500} and not evidence.position_hint([1000, 1500, 1600])


def test_position_hint_requires_consistent_motion_on_one_track():
    body = {"vehicleMeta": [{"ts": ts, "roi": {"trackerId": 1, "coord": [x, 0, 200, 200]}}
                            for ts, x in enumerate([50, 60, 600, 300])]}
    evidence = caption_evidence(body, [0, 1, 2, 3], 960)
    assert not evidence.details
    assert "left to right" in evidence.position_hint([0, 1, 2])
    assert "right to left" in evidence.position_hint([2, 3])
    assert "moves" not in evidence.position_hint([0, 1, 2, 3])
    assert "moves" not in evidence.position_hint([0, 1])
    assert not evidence.position_hint([0, 4])


@pytest.mark.parametrize("kind", ["person", "vehicle", "package"])
async def test_small_subject_detail_keeps_normal_caption_and_tags(worker, kind):
    worker.vision.describe.return_value = VisionResult(
        description="Object on path.", tags=[kind], subjects=[kind],
    )
    await _run_detail_event(worker, kind=kind)
    args = worker.vision.describe.await_args.kwargs
    assert args["detail_regions"][0] == pytest.approx((0.5, 0.2, 0.57, 0.28))
    assert not args["single_animal"]
    assert worker._post_ram_callback.await_args.args[1]["description"] == "Object on path."


@pytest.mark.parametrize(("evidence", "caption"), [
    ("absent", "Aucun animal visible."),
    ("uncertain", "Un animal est visible."),
    ("clear", "Un animal est visible."),  # Independent classifier disagrees.
])
async def test_localized_animal_fallback_reaches_activity_and_callback(worker, evidence, caption):
    worker.config.vision.language = "French"
    animals = [] if evidence == "absent" else ["dog"]
    worker.vision.describe.return_value = VisionResult(
        description="Un chien." if animals else caption,
        tags=animals, subjects=["animal"] if animals else [], animals=animals, animal_evidence=evidence,
    )
    await _run_detail_event(worker, "fox" if evidence == "clear" else None)
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == worker.recent_activity[0]["description"] == caption
    assert worker.notifier.notify.await_args.kwargs["description"] == caption
    assert not worker.recent_activity[0].get("wildlife")
    assert not {"dog", "fox", "chien"} & set(worker.recent_activity[0]["tags"])


async def test_animal_shadow_isolated_from_callbacks(worker, caplog):
    def detection(tracker, kind, size, confidence):
        return dict(trackerID=tracker, objectType=kind, coord=[100, 100, size, size], confidence=confidence)

    body = {
        "ramType": "video", "reqUrl": "/export", "resUrl": "/result", "camera": "cam",
        "event": "evt", "start": 1000, "end": 5000, "keyMoments": [3000],
        "thumbnailMeta": [{"ts": 3000, "roi": [
            detection(1, "animal", 200, .8), detection(1, "animal", 300, .9),
            detection(2, "animal", 20, .95), detection(3, "vehicle", 200, .8),
        ]}],
    }
    assert worker.animal_reid is None
    await execute(worker, "recognizeKeyFrames", body)
    assert not (worker.config.state_dir / "animal-reid").exists()
    worker.animal_reid = Mock()
    worker.animal_reid.submit.side_effect = RuntimeError("private data")
    await execute(worker, "recognizeKeyFrames", body)
    worker.animal_reid.submit.assert_called_once_with(
        "evt", "cam", 1, 3000, b"frame", pytest.approx((.07, .07, .43, .43))
    )
    assert worker._post_ram_callback.await_count == 2
    assert worker.notifier.notify.await_count == 2
    assert "Animal shadow submission failed" in caplog.text
    assert "private data" not in caplog.text


@pytest.fixture
def animal_summary(worker):
    import json

    import numpy as np

    from keystone.animal_reid import AnimalShadow

    cfg = worker.config
    cfg.animal_reid.shadow = True
    cfg.animal_reid.min_similarity = 0.6
    cfg.animal_reid.min_margin = 0.1
    shadow = worker.animal_reid = AnimalShadow(cfg)
    shadow.directory.mkdir()
    x, y = np.eye(2, 512)
    with shadow.store.transaction() as db:
        for key, name, vector in (("pet-one", "Maple", x), ("pet-two", "Pippin", y)):
            db.execute("INSERT INTO animals VALUES(?,?,'cat')", (key, name))
            for i in range(3):
                db.execute("INSERT INTO refs VALUES(?,?,?,NULL,NULL)", (key + str(i), key, json.dumps(vector.tolist())))
    shadow.store.configure(dict(
        expected=shadow.store.integration._asdict(),
        integration=dict(enabled=True, shadow=False, publish=True),
    ))
    shadow.protect_allowed = lambda camera: camera == "cam-pets"
    shadow._session = Mock()
    shadow._embed = Mock(side_effect=lambda _, row: {1: x, 2: y, 3: x, 4: (x+y)/2}[row["trackerID"]])
    image = BytesIO()
    Image.new("RGB", (200, 200)).save(image, "JPEG")
    worker._fetch_bytes.return_value = worker._extract_frame.return_value = image.getvalue()
    worker._classify_animal = AsyncMock(return_value=None)
    worker.record_activity = AsyncMock()

    async def describe(*args, **kwargs):
        await shadow.close()
        return VisionResult(description="Original text!  ", tags=["cat"])

    worker.vision.describe.side_effect = describe
    return shadow


def animal_body(*trackers, kind="image"):
    return caption_request("pets", kind)["payload"] | dict(
        keyMoment=3000, postVLM=True, thumbnailMeta=[object_meta(i, 3000, "animal") for i in trackers]
    )


@pytest.mark.parametrize("kind", ["image", "video"])
async def test_animal_summary_only_in_callback(worker, animal_summary, kind):
    body = animal_body(1, 2, 3, 4, kind=kind)
    worker.config.vision.language = "nl"
    await execute(worker, "recognizeKeyFrames", body)
    payload = worker._post_ram_callback.await_args.args[1]
    assert payload["description"] == "Original text!  Herkende huisdieren: Maple, Pippin."
    assert "Maple" not in repr(payload["keyMomentsTags"])
    assert worker.record_activity.await_args.args[0]["description"] == "Original text!  "
    if kind == "video":
        assert "Pippin" not in repr(payload["thumbnailTags"])
        assert worker.notifier.notify.await_args.kwargs["description"] == "Original text!  "
    worker.config.vision.language = "en"
    await execute(worker, "recognizeKeyFrames", body)
    assert worker._post_ram_callback.await_args.args[1]["description"].endswith("Recognized pets: Maple, Pippin.")
    assert animal_summary._embed.call_count == 4
    assert len(animal_summary.store.snapshot()["detections"]) == 4
    assert worker._post_ram_callback.await_count == 2


async def test_animal_summary_review_scope_and_profiles(worker, animal_summary):
    s = animal_summary.store

    async def caption(body):
        await execute(worker, "recognizeKeyFrames", body)
        return worker._post_ram_callback.await_args.args[1]["description"]

    original = "Original text!  "
    assert await caption(animal_body(1, 3)) == original + "Recognized pet: Maple."
    assert await caption(animal_body(4)) == original
    rejected = next(d for d in s.snapshot()["detections"] if d["trackerID"] == 4)
    assert rejected["identity"] == "unknown" and rejected["bestCandidate"]
    row = next(d for d in s.snapshot()["detections"] if d["trackerID"] == 1)
    for review in ("unsure", "invalid", "foreign", "pet-two"):
        s.change(dict(action="review", id=row["id"], review=review))
        assert await caption(animal_body(1)) == original + ("Recognized pet: Pippin." if review == "pet-two" else "")
    assert await caption(animal_body(3)) == original + "Recognized pet: Maple."
    s.change(dict(action="rename", id="pet-two", name="Pippin Jr.", species="cat"))
    assert await caption(animal_body(1)) == original + "Recognized pet: Pippin Jr."
    req = on_demand_request("pets")["payload"]
    req["payload"].update(cameraId="cam-pets", timestamp=3000, trackerID=1)
    for extra in ({}, {"timestamp": 3001}, {"eventId": "other"}, {"cameraId": "other"}, {"trackerID": 99}):
        await execute(worker, "RequestAI", req | {"payload": req["payload"] | extra})
        assert worker._post_json_callback.await_args.args[1]["description"] == (
            original if extra else original + "Recognized pet: Pippin Jr."
        )
    s.change(dict(action="delete", id="pet-two", confirm=True))
    assert await caption(animal_body(1)) == original
    assert animal_summary._embed.call_count == 3
    assert next(d for d in s.snapshot()["detections"] if d["id"] == row["id"])["identity"] == "pet-one"


async def test_animal_summary_corrected_unknown(worker, animal_summary):
    store = animal_summary.store
    await execute(worker, "recognizeKeyFrames", animal_body(4))
    first = worker._post_ram_callback.await_args.args[1]
    assert first["description"] == "Original text!  "
    (miss,) = store.snapshot()["detections"]
    assert miss["identity"] == "unknown"
    store.change(dict(action="review", id=miss["id"], review="pet-one"))

    req = on_demand_request("pets")["payload"]
    req["payload"].update(cameraId="cam-pets", timestamp=3000, trackerID=4)
    await execute(worker, "RequestAI", req)
    assert worker._post_json_callback.await_args.args[1]["description"] == "Original text!  Recognized pet: Maple."
    assert first["description"] == "Original text!  "
    assert store.snapshot()["detections"] == [miss | {"review": "pet-one"}]


async def test_animal_summary_permission_and_budget(worker, animal_summary):
    s = animal_summary.store
    body = animal_body(1)
    for enabled, shadow, publish, post in [
        (False, False, True, True), (True, True, True, True), (True, False, False, True),
        (True, False, True, None), (True, False, True, False), (True, False, True, "true"),
    ]:
        s.configure(dict(expected=s.integration._asdict(), integration=dict(
            enabled=enabled, shadow=shadow, publish=publish,
        )))
        await execute(worker, "recognizeKeyFrames", body | {"postVLM": post})
        assert worker._post_ram_callback.await_args.args[1]["description"] == "Original text!  "
        if not enabled:
            animal_summary._embed.assert_not_called()
    assert animal_summary._embed.call_count == 1
    assert await animal_summary.description("text", "pets", "cam-pets", time.monotonic(), moment=3000) == "text"
    worker.config.vision.allowed_cameras = ["other"]
    await execute(worker, "recognizeKeyFrames", body)
    assert "Maple" not in worker._post_ram_callback.await_args.args[1]["description"]


async def test_animal_summary_no_vision_and_stored_repeat(worker, animal_summary):
    from keystone.animal_reid import AnimalShadow

    worker.vision.enabled = False
    worker.config.vision.language = "Nederlands"
    await execute(worker, "recognizeKeyFrames", animal_body(1))
    assert worker._post_ram_callback.await_args.args[1]["description"] == "Herkend huisdier: Maple."
    other = worker.animal_reid = AnimalShadow(worker.config)
    other.store.prune()
    other._session = Mock()
    other._embed = Mock(side_effect=AssertionError)
    other.protect_allowed = animal_summary.protect_allowed
    await execute(worker, "recognizeKeyFrames", animal_body(1))
    assert worker._post_ram_callback.await_args.args[1]["description"] == "Herkend huisdier: Maple."
    other._embed.assert_not_called()
    assert worker._post_ram_callback.await_count == 2


@pytest.mark.parametrize("mode", ["late", "failed", "full", "cold"])
async def test_animal_summary_fallback(worker, animal_summary, mode):
    from threading import Event

    gate = Event()
    original = animal_summary._embed.side_effect
    if mode == "late":
        animal_summary._embed.side_effect = lambda *a: gate.wait(2) and original(*a)
        worker.vision.describe.side_effect = None
    elif mode == "failed":
        animal_summary._embed.side_effect = RuntimeError("model unavailable")
    elif mode == "cold":
        animal_summary._session = None
    else:
        animal_summary._pending.extend([None] * 8)
    try:
        await execute(worker, "recognizeKeyFrames", animal_body(1))
        assert "Maple" not in worker._post_ram_callback.await_args.args[1]["description"]
    finally:
        gate.set()
        await animal_summary.close()
    assert worker._post_ram_callback.await_count == 1
    assert animal_summary._embed.call_count == (0 if mode == "full" else 1)
    assert len(animal_summary.store.snapshot()["detections"]) == int(mode in ("late", "cold"))


async def test_animal_summary_no_vision_timeout_keeps_local_result(worker, animal_summary):
    from threading import Event

    gate = Event()
    embed = animal_summary._embed.side_effect
    animal_summary._embed.side_effect = lambda *a: gate.wait(3) and embed(*a)
    worker.vision.enabled = False
    try:
        async with asyncio.timeout(1):
            await execute(worker, "recognizeKeyFrames", animal_body(1))
        assert not animal_summary._task.done()
        assert worker._post_ram_callback.await_args.args[1]["description"] == ""
    finally:
        gate.set()
        await animal_summary.close()
    assert animal_summary.store.snapshot()["detections"][0]["identity"] == "pet-one"
    assert worker._post_ram_callback.await_count == animal_summary._embed.call_count == 1


async def test_animal_summary_shadow_changed_during_lookup(worker, animal_summary, monkeypatch):
    s = animal_summary.store
    lookup = animal_summary._names

    def change(*args):
        names = lookup(*args)
        assert names == ["Maple"]
        old = s.integration._asdict()
        s.configure(dict(expected=old, integration=old | {"shadow": True}))
        return names

    monkeypatch.setattr(animal_summary, "_names", change)
    await execute(worker, "recognizeKeyFrames", animal_body(1))
    assert s.integration.shadow
    assert worker._post_ram_callback.await_args.args[1]["description"] == "Original text!  "


@pytest.mark.parametrize("cold", [False, True])
async def test_animal_reid_skips_box_before_first_video_frame(worker, animal_summary, cold):
    if cold:
        animal_summary._session = None
    clip = MediaClip(b"mp4")
    clip.lead_s = -3.0  # First frame at 4000 ms, after the detection at 3000 ms.
    worker._fetch_bytes.return_value = clip
    await execute(worker, "recognizeKeyFrames", animal_body(1, kind="video"))
    await animal_summary.close()
    animal_summary._embed.assert_not_called()
    assert worker._post_ram_callback.await_args.args[1]["description"] == worker.notifier.notify.await_args.kwargs["description"]


@pytest.mark.parametrize("visible", [True, False])
async def test_animal_summary_respects_detail_review(worker, animal_summary, visible):
    body = animal_body(1, kind="video")
    body["thumbnailMeta"][0]["roi"].update(coord=[500, 200, 70, 80], subclass="cat")

    async def describe(*args, **kwargs):
        await animal_summary.close()
        return VisionResult(
            description="Cat in view." if visible else "No animal visible.",
            subjects=["animal"] if visible else [], animals=["cat"] if visible else [],
            animal_evidence="clear" if visible else "absent",
        )

    worker.vision.describe.side_effect = describe
    await execute(worker, "recognizeKeyFrames", body)
    assert worker.vision.describe.await_args.kwargs["single_animal"]
    animal_summary._embed.assert_called_once()
    summary = worker._post_ram_callback.await_args.args[1]["description"]
    assert summary == ("Cat in view. Recognized pet: Maple." if visible else "No animal visible.")


@pytest.mark.parametrize("worker", [1], indirect=True)
async def test_dashboard_json_shares_caption_and_summary_capacity(worker):
    from aiohttp.test_utils import TestClient, TestServer
    from keystone_perception import PerceptionService

    from keystone.web_ui import create_status_app

    entered, release = asyncio.Event(), asyncio.Event()

    async def generate(*args, **kwargs):
        entered.set()
        await release.wait()
        return {"data": []}

    async def run_summary():
        async with worker._vlm_gate.summary("event"):
            assert release.is_set()

    worker.vision.json_ready = True
    worker.vision.generate_json = generate
    app = create_status_app(
        dict, list, perception=PerceptionService(worker.vision), vision_slot=worker.dashboard_vision_slot,
    )
    async with TestClient(TestServer(app)) as http, asyncio.timeout(3):
        request = asyncio.ensure_future(http.post("/v1/vlm/json", json={"prompt": "Count"}))
        try:
            await entered.wait()
            waiting = asyncio.create_task(run_summary())
            await asyncio.sleep(0)
            assert not waiting.done()
        finally:
            release.set()
        assert (await request).status == 200
        await waiting
