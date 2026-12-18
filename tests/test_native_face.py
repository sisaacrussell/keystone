"""Native UniFi Protect Face Recognition (AI Key supportFaceRecognition + AI Port "face")."""

from __future__ import annotations

import io
import json
import ssl
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_detector import (
    Detection,
    SmartDetectTracker,
    SnapshotRingBuffer,
    YoloxDetector,
)
from keystone.config import CameraContextConfig, Config, FacesConfig, load_config
from keystone.control import ControlService, DeviceStateStore
from keystone.face import (
    ARCFACE_TEMPLATE,
    DetectedFace,
    FaceDetection,
    FaceEventResult,
    FaceRecognizer,
    crop_square_face_jpeg,
    estimate_face_pose,
)
from keystone.native_face import (
    FACE_TRACKER_ID_BASE,
    build_face_inference_payload,
    build_face_track_attributes,
    deduplicate_event_faces,
    link_person_tracker,
)
from keystone.worker import WorkerService, _QueuedJob

FRAME_W, FRAME_H = 640, 480


def _jpeg(w: int = FRAME_W, h: int = FRAME_H, colour: tuple[int, int, int] = (90, 120, 150)) -> bytes:
    img = Image.new("RGB", (w, h), colour)
    for x in range(0, w, 16):  # some texture so JPEG/crops are non-trivial
        img.paste((x % 255, 40, 200), (x, 0, x + 4, h))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _unit(seed: int, base: np.ndarray | None = None, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=512)
    if base is not None:
        v = base + noise * v / np.linalg.norm(v)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _face(
    bbox: tuple[float, float, float, float],
    embedding: np.ndarray,
    *,
    ts: int | None = 1_000,
    image: bytes | None = None,
    score: float = 0.9,
    sharpness: float = 150.0,
) -> DetectedFace:
    x1, y1, x2, y2 = bbox
    side = x2 - x1
    kps = ARCFACE_TEMPLATE / 112.0 * side + np.array([x1, y1])
    det = FaceDetection(
        bbox=bbox,
        score=score,
        landmarks=kps,
        image_size=(FRAME_W, FRAME_H),
        embedding=embedding,
        sharpness=sharpness,
        yaw=0.0,
        quality_ok=True,
    )
    return DetectedFace(det, image if image is not None else _jpeg(), ts)


# ------------------------------------------------------------------------------ schema


def _assert_int(v: Any) -> None:
    assert isinstance(v, int) and not isinstance(v, bool), v


def _assert_face_embed(vec: Any) -> None:
    assert isinstance(vec, list) and len(vec) == 512
    assert all(isinstance(x, float) for x in vec)
    assert abs(float(np.linalg.norm(np.asarray(vec))) - 1.0) < 1e-4


def validate_face_inference_schema(p: dict[str, Any]) -> None:
    """Strict mirror of Protect 7.4.112 ``faceInferenceSchema`` + ``saveFaceRecognition`` needs."""
    required = {
        "cameraId", "eventId", "eventTracks", "faceAttrs", "faceSnapshots",
        "inferMs", "preProcessMs", "status", "timeElapsedMs",
    }
    assert required <= set(p)
    assert isinstance(p["cameraId"], str) and p["cameraId"]
    assert isinstance(p["eventId"], str) and p["eventId"]
    assert p["status"] == "ok"
    for k in ("inferMs", "preProcessMs", "timeElapsedMs"):
        _assert_int(p[k])
    assert isinstance(p["eventTracks"], list) and p["eventTracks"]
    for track in p["eventTracks"]:
        _assert_int(track["timestamp"])
        for d in track["descriptors"]:
            assert d["objectType"] == "face"
            assert d["attributes"]["faceMask"]["val"] == "face"
            _assert_int(d["attributes"]["faceMask"]["confidence"])
            assert d["boxColor"] == "#ffffff"
            _assert_int(d["confidenceLevel"])
            assert len(d["coord"]) == 4 and all(isinstance(c, int) and 0 <= c <= 1000 for c in d["coord"])
            assert d["coord3d"] == [0, 0, 0]
            assert d["lines"] == [] and isinstance(d["zones"], list)
            assert d["name"] == "" and d["tag"] == "" and d["stationary"] is False
            _assert_int(d["trackerID"])
            assert str(d["trackerID"]) in p["faceAttrs"]
    assert isinstance(p["faceAttrs"], dict) and p["faceAttrs"]
    for tid, a in p["faceAttrs"].items():
        assert int(tid) >= FACE_TRACKER_ID_BASE
        _assert_face_embed(a["faceEmbed"])
        assert a["faceMask"]["val"] == "face"
        _assert_int(a["faceMask"]["confidence"])
        assert isinstance(a["matchedName"], str)
        assert a["namesTopK"] == [] and a["topKCandidate"] == []
        assert a["objectType"] == "face"
        if "linkedPersonTrackerID" in a:
            _assert_int(a["linkedPersonTrackerID"])
        assert isinstance(a["blurness"], float) and a["blurness"] > 0
        assert set(a["facePose"]) == {"yaw", "pitch", "roll"}
        _assert_int(a["qualityScore"])
        assert 0 <= a["qualityScore"] <= 100
    for snap in p["faceSnapshots"]:
        _assert_int(snap["trackerID"])
        assert snap["smartDetectSnapshotType"] == "face"
        assert snap["smartDetectSnapshot"] == f"{snap['trackerID']}.jpg"
        _assert_int(snap["clockBestWall"])
        _assert_int(snap["clockBestMonotonic"])
        assert snap["smartDetectHeatmap"] == "" and snap["smartDetectSnapshotName"] == ""
        assert str(snap["trackerID"]) in p["faceAttrs"]


def test_face_inference_payload_matches_protect_schema():
    alice = _unit(1)
    img = _jpeg()
    faces = [
        _face((300, 100, 360, 160), alice, ts=1_000, image=img),
        _face((100, 120, 150, 170), _unit(2), ts=1_000, image=img),
    ]
    person_boxes = [(1_000, 7, [450, 180, 150, 700])]  # contains face 1 (x 469..562)
    tracks = deduplicate_event_faces(faces, person_boxes=person_boxes)
    payload, images = build_face_inference_payload("cam1", "evt1", tracks, infer_ms=120, pre_process_ms=15)
    validate_face_inference_schema(payload)
    assert payload["cameraId"] == "cam1" and payload["eventId"] == "evt1"
    assert payload["timeElapsedMs"] == 135
    tids = sorted(int(t) for t in payload["faceAttrs"])
    assert tids == [FACE_TRACKER_ID_BASE + 1, FACE_TRACKER_ID_BASE + 2]
    linked = {a.get("linkedPersonTrackerID") for a in payload["faceAttrs"].values()}
    assert linked == {7, None}
    # One JPEG per face, multipart field name == str(trackerID); square, <= 320 px.
    assert sorted(n for n, _ in images) == [str(t) for t in tids]
    for _name, jpeg in images:
        with Image.open(io.BytesIO(jpeg)) as im:
            assert im.format == "JPEG" and im.size[0] == im.size[1] <= 320
    json.dumps(payload)  # JSON-serializable


def test_face_track_attributes_match_attribute_schema():
    face = _face((300, 100, 360, 160), _unit(3), score=0.88)
    a = build_face_track_attributes(1005, face, linked_person_tracker_id=1001, zones=[1])
    assert a["trackerId"] == 1005 and a["objectType"] == "face" and a["confidence"] == 88
    assert a["faceMask"] == {"confidence": 88, "val": "face"}
    _assert_face_embed(a["faceEmbed"])
    assert a["linkedPersonTrackerID"] == 1001 and a["zone"] == [1]
    assert isinstance(a["blurness"], float) and set(a["facePose"]) == {"yaw", "pitch", "roll"}
    assert 0 <= a["qualityScore"] <= 100
    assert "linkedPersonTrackerID" not in build_face_track_attributes(1005, face)


# ------------------------------------------------------------------------------ helpers


def test_pose_and_square_crop():
    kps = ARCFACE_TEMPLATE * 2.0 + np.array([100.0, 50.0])
    pose = estimate_face_pose(kps)
    assert abs(pose["yaw"]) < 3 and abs(pose["pitch"]) < 3 and abs(pose["roll"]) < 1
    turned = kps.copy()
    turned[2, 0] += 40  # nose shifted toward the image right
    assert estimate_face_pose(turned)["yaw"] > 20
    tilted = kps.copy()
    tilted[1, 1] += 30  # right eye lower -> positive roll
    assert estimate_face_pose(tilted)["roll"] > 10

    jpeg = crop_square_face_jpeg(_jpeg(), (600, 440, 640, 480), padding=1.7)  # at the corner
    with Image.open(io.BytesIO(jpeg)) as im:
        assert im.size[0] == im.size[1] == 68  # clamped inside the frame, not squashed
    big = crop_square_face_jpeg(_jpeg(1920, 1080), (800, 300, 1100, 600), padding=1.7)
    with Image.open(io.BytesIO(big)) as im:
        assert im.size == (320, 320)


def test_link_person_tracker_containment_and_ambiguity():
    face = (480, 220, 60, 60)
    boxes = [
        (1_000, 1, [450, 180, 150, 700]),  # contains face
        (1_000, 2, [0, 0, 200, 500]),  # elsewhere
        (5_000, 3, [450, 180, 150, 700]),  # too far in time
    ]
    assert link_person_tracker(face, 1_100, boxes) == 1
    assert link_person_tracker(face, 1_100, boxes[1:2]) is None
    # Two identical overlapping person boxes -> ambiguous -> omitted
    assert link_person_tracker(face, 1_000, [(1_000, 1, [450, 180, 150, 700]), (1_000, 4, [450, 180, 150, 700])]) is None
    # Nearest timestamp per tracker wins
    moving = [(900, 5, [0, 0, 100, 100]), (1_050, 5, [450, 180, 150, 700])]
    assert link_person_tracker(face, 1_000, moving) == 5


def test_dedup_collapses_same_person_keeps_sharpest():
    alice = _unit(10)
    frames = [_jpeg(colour=(i * 40, 50, 50)) for i in range(3)]
    faces = [
        _face((300, 100, 360, 160), _unit(11, alice, 0.6), ts=1_000, image=frames[0], sharpness=30),
        _face((310, 105, 370, 165), _unit(12, alice, 0.6), ts=1_500, image=frames[1], sharpness=200),
        _face((320, 110, 380, 170), _unit(13, alice, 0.6), ts=2_000, image=frames[2], sharpness=60),
        _face((100, 100, 150, 150), _unit(99), ts=1_500, image=frames[1]),  # a different person
    ]
    person_boxes = [(1_500, 42, [470, 150, 150, 700]), (1_500, 43, [140, 180, 120, 700])]
    tracks = deduplicate_event_faces(faces, person_boxes=person_boxes)
    assert len(tracks) == 2
    a = next(t for t in tracks if len(t.observations) == 3)
    assert a.best.frame_ts == 1_500 and a.best.detection.sharpness == 200
    assert a.linked_person_tracker_id == 42
    other = next(t for t in tracks if t is not a)
    assert other.linked_person_tracker_id == 43
    assert {t.tracker_id for t in tracks} == {FACE_TRACKER_ID_BASE + 1, FACE_TRACKER_ID_BASE + 2}
    payload, images = build_face_inference_payload("c", "e", tracks)
    assert len(images) == 2 and len(payload["faceSnapshots"]) == 2
    assert [t["timestamp"] for t in payload["eventTracks"]] == [1_000, 1_500, 2_000]
    np.testing.assert_allclose(
        payload["faceAttrs"][str(a.tracker_id)]["faceEmbed"], a.best.embedding, atol=1e-5
    )


# ------------------------------------------------------------------------------ recognizer


class _FakeAnalyzer:
    model_id = "fake"

    def __init__(self, embedding: np.ndarray) -> None:
        self.embedding = embedding
        self.prepared = 0
        self.regions: list[Any] = []

    @property
    def ready(self) -> bool:
        return self.prepared > 0

    def prepare_sync(self) -> None:
        self.prepared += 1

    def detect(self, img, *, regions=None, full_frame=True, rotations=()):
        self.regions.append(list(regions or []))
        kps = ARCFACE_TEMPLATE + np.array([200.0, 100.0])
        return [
            FaceDetection((200, 100, 312, 212), 0.92, kps, img.size, yaw=0.0),
            FaceDetection((10, 10, 30, 30), 0.92, kps / 6, img.size, yaw=0.0),  # tiny -> rejected
        ]

    def embed_detections(self, img, dets, *, quality_only=True):
        for d in dets:
            d.sharpness = 120.0
            d.quality_ok = d.face_px >= 40
            d.reject_reason = "" if d.quality_ok else "small"
            if d.quality_ok:
                d.embedding = self.embedding


def _recognizer(tmp_path: Path) -> tuple[FaceRecognizer, _FakeAnalyzer]:
    cfg = FacesConfig(enabled=True, gallery_dir=str(tmp_path / "faces-missing"), model_dir=str(tmp_path / "m"))
    rec = FaceRecognizer(cfg)
    fake = _FakeAnalyzer(_unit(5))
    rec.analyzer = fake  # type: ignore[assignment]
    rec.gallery.analyzer = fake  # type: ignore[assignment]
    return rec, fake


async def test_recognizer_works_with_empty_gallery(tmp_path):
    rec, fake = _recognizer(tmp_path)
    assert not Path(rec.config.gallery_dir).exists()
    await rec.prepare()
    assert rec.ready and fake.prepared == 1 and rec.gallery.people == {}
    img = _jpeg()
    faces = rec.detect_faces_in_frame(img, [(0.1, 0.1, 0.6, 0.9)])
    assert len(faces) == 1 and faces[0].match is None and faces[0].embedding is not None
    assert faces[0].image is img and fake.regions[-1] == [(0.1, 0.1, 0.6, 0.9)]
    assert rec.detect_and_embed_frame == rec.detect_faces_in_frame
    result = rec.analyze_frames_sync([(1_000, img, []), (1_500, img, [])])
    assert result.quality_faces == 2 and result.unknown_quality_faces == 2 and not result.matches
    assert [f.frame_ts for f in result.faces] == [1_000, 1_500]
    assert result.rejected_reasons == {"small": 2}


# ------------------------------------------------------------------------------ AI Key


def _control(tmp_path: Path, *, enabled: bool, native: bool) -> ControlService:
    cfg = Config(state_dir=tmp_path)
    cfg.faces.enabled = enabled
    cfg.faces.native_protect = native
    cfg.resolve_defaults()

    async def handler(envelope):
        return {}

    return ControlService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        client_ssl_context=ssl.create_default_context(),
        expected_fingerprint="00",
        job_handler=handler,
        queue_status=dict,
    )


@pytest.mark.parametrize(
    ("enabled", "native", "expected"),
    [(True, True, True), (True, False, False), (False, True, False), (False, False, False)],
)
def test_get_info_support_face_recognition(tmp_path, enabled, native, expected):
    info = _control(tmp_path, enabled=enabled, native=native).get_info()
    assert info["featureFlags"]["supportFaceRecognition"] == {"enabled": expected, "version": "v1"}


def test_native_protect_config_env(monkeypatch):
    assert FacesConfig().native_protect is True
    monkeypatch.setenv("KEYSTONE_FACES_NATIVE_PROTECT", "false")
    assert load_config().faces.native_protect is False


class _ScriptedRecognizer:
    """Returns pre-built faces bound to the actual frame bytes the worker scanned."""

    def __init__(self, cfg: FacesConfig) -> None:
        self.config = cfg
        self.ready = True
        self.last_error = None
        self.gallery = type("G", (), {"redact_names": staticmethod(lambda t: t)})()
        self.calls = 0

    async def analyze_frames(self, frames, *, rotations=()):
        self.calls += 1
        result = FaceEventResult(frames_scanned=len(frames))
        alice = _unit(21)
        for i, (ts, data, _regions) in enumerate(frames[:2]):
            face = _face((300, 100, 360, 160), _unit(30 + i, alice, 0.5), ts=ts, image=data, sharpness=100 + 50 * i)
            result.faces.append(face)
            result.quality_faces += 1
            result.unknown_quality_faces += 1
        return result


class _NoVision:
    enabled = False


class _Vocab:
    def map_event_tags(self, **_: Any) -> list[dict]:
        return []


class _Notifier:
    async def notify(self, **_: Any) -> None:
        return None


class _Embedder:
    async def embed_image_crops(self, image_bytes, regions):
        return [[1.0] + [0.0] * 767 for _ in regions]

    async def embed_text(self, text):
        return [1.0] + [0.0] * 767


class _Store:
    mac = "02AABBCCDDEE"


def _roi(tracker: int, ts: int, coord: list[float], kind: str) -> dict:
    """Protect personMeta / thumbnailMeta item shape."""
    return {"ts": ts, "roi": {"trackerId": tracker, "coord": coord, "objectType": kind, "confidence": 90}}


async def _run_keyframes(tmp_path: Path, body_extra: dict[str, Any], *, native: bool = True):
    received: list[Any] = []

    async def handler(request: web.Request) -> web.Response:
        form = await request.post()
        parts = {}
        for name, value in form.items():
            parts[name] = value.file.read() if hasattr(value, "file") else value
        received.append((dict(request.headers), parts))
        return web.json_response({})

    app = web.Application(client_max_size=32 * 1024 * 1024)
    app.router.add_post("/internal/aiprocessors/recognize-anything", handler)
    server = TestServer(app)
    await server.start_server()

    config = Config(state_dir=tmp_path / "state")
    config.faces.enabled = True
    config.faces.native_protect = native
    config.embeddings.enabled = True
    config.embeddings.backend = "clip"
    config.cameras = {}
    config.resolve_defaults()
    recognizer = _ScriptedRecognizer(config.faces)
    worker = WorkerService(
        config, _Store(), _NoVision(), _Embedder(), _Vocab(), _Notifier(),  # type: ignore[arg-type]
        client_ssl_context=None, media_fingerprint="", faces=recognizer,  # type: ignore[arg-type]
    )

    async def fake_fetch(url):
        return b"mp4"

    async def fake_extract(mp4, offset):
        return _jpeg(colour=(int(offset * 50) % 255, 80, 80))

    worker._fetch_bytes = fake_fetch  # type: ignore[method-assign]
    worker._extract_frame = fake_extract  # type: ignore[method-assign]
    worker._session = aiohttp.ClientSession()
    start = 1_796_230_000_000
    body = {
        "camera": "cam-g4",
        "event": "evt-42",
        "start": start,
        "end": start + 3000,
        "keyMoments": [start + 500],
        "reqUrl": "/internal/aiprocessors/video/export?camera=x&start=1&end=2&format=ubv",
        "personMeta": [_roi(12345, start + 500, [450, 180, 150, 700], "person")],
        **body_extra,
    }
    try:
        job = _QueuedJob(2, 0, "recognizeKeyFrames", body, str(server.make_url("/internal/aiprocessors/recognize-anything")), 0.0, 1e12)
        await worker._run_recognize_keyframes(job)
    finally:
        await worker._session.close()
        await server.close()
    return received


async def test_recognize_keyframes_uploads_ram_face_and_jpegs_together(tmp_path):
    received = await _run_keyframes(tmp_path, {"ramType": "videoWithRecognition"})
    assert len(received) == 1
    _headers, parts = received[0]
    ram = json.loads(parts["ram"])
    face = json.loads(parts["face"])
    validate_face_inference_schema(face)
    assert ram["eventId"] == face["eventId"] == "evt-42"
    assert face["cameraId"] == "cam-g4"
    # Same person across two frames -> one face track, linked to Protect's person tracker.
    assert list(face["faceAttrs"]) == [str(FACE_TRACKER_ID_BASE + 1)]
    attrs = face["faceAttrs"][str(FACE_TRACKER_ID_BASE + 1)]
    assert attrs["linkedPersonTrackerID"] == 12345
    # ram searchSnapshots tracker IDs never collide with face tracker IDs
    ram_tids = {
        s["trackerID"] for km in ram["keyMomentsTags"] for s in km.get("searchSnapshots", [])
    }
    assert ram_tids == {12345}
    assert not ram_tids & {int(t) for t in face["faceAttrs"]}
    face_jpeg = parts[str(FACE_TRACKER_ID_BASE + 1)]
    with Image.open(io.BytesIO(face_jpeg)) as im:
        assert im.format == "JPEG" and im.size[0] == im.size[1]
    assert "12345" in parts  # the regular person snapshot is still uploaded


async def test_recognize_keyframes_without_native_faces_keeps_legacy_upload(tmp_path):
    received = await _run_keyframes(tmp_path, {}, native=False)
    _headers, parts = received[0]
    assert "face" not in parts and str(FACE_TRACKER_ID_BASE + 1) not in parts
    assert "ram" in parts


# ------------------------------------------------------------------------------ AI Port


class _FakeDetector:
    async def detect(self, frame, *, confidence_threshold: float | None = None):
        return []


class _FakeFaceRecognizer:
    def __init__(self, faces: list[DetectedFace] | None = None) -> None:
        self.ready = True
        self.faces = faces or []
        self.calls: list[Any] = []

    def detect_faces_in_frame(self, frame, regions, *, rotations=()):
        self.calls.append((frame, list(regions)))
        return list(self.faces)


def _aiport(tmp_path: Path, *, recognizer: Any = None, native: bool = True) -> AiPortService:
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.faces.enabled = True
    cfg.faces.native_protect = native
    cfg.resolve_defaults()
    return AiPortService(
        cfg, expected_fingerprint="0" * 64, detector=_FakeDetector(), face_recognizer=recognizer,  # type: ignore[arg-type]
    )


def _assert_live_face(payload, snapshots, expected: DetectedFace) -> str:
    person, face = payload["descriptors"]
    person_tid, face_tid = person["trackerID"], face["trackerID"]
    attrs = payload["trackerIDAttrMap"]
    assert attrs is not None
    assert set(attrs) == {str(person_tid), str(face_tid)}
    assert attrs[str(person_tid)] == {
        "objectType": "person",
        "confidence": person["confidenceLevel"],
        "zone": person["zones"],
        "trackerId": person_tid,
        "associatedFaceTrackerID": face_tid,
    }
    face_attr = attrs[str(face_tid)]
    assert face_attr["objectType"] == "face" and face_attr["trackerId"] == face_tid
    assert face_attr["linkedPersonTrackerID"] == person_tid
    _assert_face_embed(face_attr["faceEmbed"])
    np.testing.assert_allclose(face_attr["faceEmbed"], expected.embedding, atol=1e-5)

    (snapshot,) = payload["smartDetectSnapshots"]
    filename = snapshot["smartDetectSnapshot"]
    assert filename == f"smartdetectsnap_face_{payload['deviceID']}_{face_tid}_{face['firstShownTimeMs']}.jpg"
    assert snapshot["trackerID"] == face_tid and snapshot["smartDetectSnapshotType"] == "face"
    assert snapshot["clockBestWall"] == payload["clockWall"]
    assert snapshot["clockBestMonotonic"] == payload["clockStream"]
    assert snapshot["boundingBox"] == list(expected.box_1000())
    assert snapshot["smartDetectHeatmap"] == ""
    crop = snapshots.get(filename)
    assert crop is not None
    with Image.open(io.BytesIO(crop)) as im:
        assert im.format == "JPEG" and im.width == im.height
        assert im.size == (snapshot["smartDetectSnapshotWidth"], snapshot["smartDetectSnapshotHeight"])
    assert crop == expected.crop_jpeg()
    return filename


def test_aiport_features_advertise_face_only_when_enabled(tmp_path):
    assert "face" in _aiport(tmp_path / "a", recognizer=_FakeFaceRecognizer())._features_payload()["smartDetect"]
    assert "face" not in _aiport(tmp_path / "b", recognizer=None)._features_payload()["smartDetect"]
    assert "face" not in _aiport(tmp_path / "c", recognizer=_FakeFaceRecognizer(), native=False)._features_payload()["smartDetect"]


async def test_aiport_face_db_request_and_smart_detect_settings(tmp_path, caplog):
    svc = _aiport(tmp_path, recognizer=_FakeFaceRecognizer())
    caplog.set_level("DEBUG", logger="keystone.aiport")
    assert await svc._dispatch_rpc("UpdateFaceDBRequest", {"faces": []}) == {"status": "ok"}
    assert "unhandled" not in caplog.text

    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    assert cam.enabled_types == {"person", "vehicle", "animal"}
    svc._cameras["CAM1"] = cam
    svc._ensure_analyzer = lambda c: None  # type: ignore[method-assign]
    await svc._dispatch_rpc("ChangeSmartDetectSettings", {"deviceID": "CAM1", "objectTypes": ["person", "face", "bogus"]})
    assert cam.enabled_types == {"person", "face"}

    off = _aiport(tmp_path / "off", recognizer=None)
    cam2 = PairedCameraState(device_id="CAM2", stream_url="rtsp://127.0.0.1/s2")
    off._cameras["CAM2"] = cam2
    off._handle_smart_detect_settings({"deviceID": "CAM2", "objectTypes": ["person", "face"]})
    assert cam2.enabled_types == {"person"}


def test_aiport_publishes_moved_face_with_unchanged_person_box():
    frame = _jpeg()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    first = _face((300, 100, 350, 150), _unit(50), ts=None, image=frame)
    moved = _face((305, 100, 355, 150), _unit(50), ts=None, image=frame)
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())

    (enter,) = tracker.update([person], frame, wall_ms=1000, stream_ms=0, faces=[first])
    (moving,) = tracker.update([person], frame, wall_ms=1167, stream_ms=167, faces=[moved])
    assert moving["edgeType"] == "moving"
    _, face = moving["descriptors"]
    assert face["trackerID"] == enter["descriptors"][1]["trackerID"]
    assert face["coord"] == list(moved.box_1000())
    assert tracker.update([person], frame, wall_ms=1333, stream_ms=333) == []


async def test_aiport_publishes_first_face_during_moving(tmp_path, monkeypatch, caplog):
    svc = _aiport(tmp_path)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    tracker = SmartDetectTracker(device_id=cam.device_id, snapshots=svc.snapshots, allowed_types=cam.enabled_types)
    frame = _jpeg()
    person = Detection("person", 0.95, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    moved = Detection("person", 0.88, (460, 180, 150, 700), (0.46, 0.18, 0.61, 0.88))
    face = _face((305, 100, 355, 150), _unit(50), ts=1600, image=frame)
    sent = []

    async def send(message_type, payload):
        sent.append((message_type, payload))
        return True

    monkeypatch.setattr(svc, "_send_msg", send)
    caplog.set_level("INFO", logger="keystone.aiport")
    (enter,) = tracker.update([person], frame, wall_ms=1000, stream_ms=0)
    assert enter["edgeType"] == "enter"
    assert enter["trackerIDAttrMap"] is None and enter["smartDetectSnapshots"] is None
    await svc._emit_smart_event(cam, enter)
    activity = list(svc.recent_activity)
    assert len(activity) == 1

    (moving,) = tracker.update([moved], frame, wall_ms=1600, stream_ms=600, faces=[face])
    assert moving["edgeType"] == "moving"
    _assert_live_face(moving, tracker.snapshots, face)
    assert moving["smartDetectSnapshotFullFoV"] == ""
    assert "smartDetectSnapshotFullFoVWidth" not in moving and "smartDetectSnapshotFullFoVHeight" not in moving
    await svc._emit_smart_event(cam, moving)

    (later,) = tracker.update([moved], frame, wall_ms=2200, stream_ms=1200)
    assert later["edgeType"] == "moving"
    assert later["trackerIDAttrMap"] is None and later["smartDetectSnapshots"] is None
    await svc._emit_smart_event(cam, later)
    assert sent == [("EventSmartDetect", payload) for payload in (enter, moving, later)]
    assert caplog.text.count("AI Port EventSmartDetect moving") == 1
    assert "AI Port EventSmartDetect moving cam=CAM1 objects=['face', 'person'] snaps=1" in caplog.text
    assert list(svc.recent_activity) == activity


async def test_aiport_emits_face_track_with_embedding_and_crop(tmp_path):
    frame = _jpeg()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    # Face box inside the person's head area (pixels in a 640x480 frame)
    upgraded_frame = _jpeg(colour=(30, 170, 55))
    good = _face((300, 100, 350, 150), _unit(50), ts=None, image=upgraded_frame, score=0.9, sharpness=150)
    weak = _face((300, 100, 350, 150), _unit(51, _unit(50), 0.3), ts=None, image=frame, score=0.7, sharpness=30)
    rec = _FakeFaceRecognizer([weak])
    svc = _aiport(tmp_path, recognizer=rec)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(device_id="CAM1", snapshots=svc.snapshots, allowed_types=set(cam.enabled_types))
    svc.snapshots = cam.tracker.snapshots
    tracker = cam.tracker

    # No person -> no scan; person -> scan with head-and-shoulders region
    assert await svc._maybe_scan_faces(cam, [], frame, 100.0) is None
    faces = await svc._maybe_scan_faces(cam, [person], frame, 100.0)
    assert faces == [weak] and len(rec.calls) == 1
    (x1, y1, x2, y2), = rec.calls[0][1]
    assert x1 < 0.45 and x2 > 0.60 and y1 < 0.18 and y2 < 0.88
    # Rate limited within 1.5 s
    assert await svc._maybe_scan_faces(cam, [person], frame, 101.0) is None

    ev = tracker.update([person], frame, wall_ms=1_000, stream_ms=10, faces=faces)
    assert [e["edgeType"] for e in ev] == ["enter"]
    enter_types = [d["objectType"] for d in ev[0]["descriptors"]]
    assert enter_types == ["person", "face"]
    person_tid = ev[0]["descriptors"][0]["trackerID"]
    face_desc = ev[0]["descriptors"][1]
    face_tid = face_desc["trackerID"]
    assert face_tid != person_tid
    assert face_desc["attributes"]["faceMask"]["val"] == "face"
    assert face_desc["coord"] == list(good.box_1000())
    live_filename = _assert_live_face(ev[0], svc.snapshots, weak)
    live_crop = svc.snapshots.get(live_filename)

    # A sharper frame of the same face upgrades the track (same face tracker ID)
    rec.faces = [good]
    faces2 = await svc._maybe_scan_faces(cam, [person], upgraded_frame, 102.0)
    (moving,) = tracker.update([person], upgraded_frame, wall_ms=1_600, stream_ms=610, faces=faces2)
    assert moving["edgeType"] == "moving"
    assert moving["smartDetectSnapshots"] is None and moving["trackerIDAttrMap"] is None
    assert svc.snapshots.get(live_filename) == live_crop
    assert tracker._tracks[person_tid].face is good
    assert tracker._tracks[person_tid].face_tracker_id == face_tid
    # Sharp frontal face captured -> stop re-scanning this person
    assert good.quality_score >= tracker.face_good_quality
    assert await svc._maybe_scan_faces(cam, [person], frame, 110.0) is None

    leave = tracker.update([], frame, wall_ms=6_000, stream_ms=5_000)
    assert [e["edgeType"] for e in leave] == ["leave"]
    payload = leave[0]
    snaps = {s["trackerID"]: s for s in payload["smartDetectSnapshots"]}
    face_snap = snaps[face_tid]
    assert face_snap["smartDetectSnapshotType"] == "face"
    assert face_snap["clockBestWall"] == 1_600
    assert face_snap["boundingBox"] == list(good.box_1000())
    assert face_snap["smartDetectSnapshot"] == live_filename
    crop = svc.snapshots.get(face_snap["smartDetectSnapshot"])
    assert crop is not None
    assert crop == good.crop_jpeg() and crop != live_crop
    with Image.open(io.BytesIO(crop)) as im:
        assert im.size[0] == im.size[1]
    attrs = payload["trackerIDAttrMap"]
    face_attr = attrs[str(face_tid)]
    assert face_attr["objectType"] == "face" and face_attr["trackerId"] == face_tid
    _assert_face_embed(face_attr["faceEmbed"])
    np.testing.assert_allclose(face_attr["faceEmbed"], good.embedding, atol=1e-5)
    assert face_attr["linkedPersonTrackerID"] == person_tid
    assert face_attr["faceMask"] == {"confidence": 90, "val": "face"}
    assert attrs[str(person_tid)]["associatedFaceTrackerID"] == face_tid
    assert {d["objectType"] for d in payload["descriptors"]} == {"person", "face"}


def test_aiport_face_support_preserves_person_only_event():
    frame = _jpeg()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    normal = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer(), allowed_types={"person"})
    face_enabled = SmartDetectTracker(
        device_id="CAM", snapshots=SnapshotRingBuffer(), allowed_types={"person", "face"},
    )
    for detections, wall_ms, edge in [([person], 1000, "enter"), ([person], 1600, "moving"), ([], 6000, "leave")]:
        (actual,) = face_enabled.update(detections, frame, wall_ms=wall_ms, stream_ms=wall_ms - 1000, faces=[])
        assert [actual] == normal.update(detections, frame, wall_ms=wall_ms, stream_ms=wall_ms - 1000)
        assert actual["edgeType"] == edge
        if edge != "leave":
            assert actual["trackerIDAttrMap"] is None and actual["smartDetectSnapshots"] is None


def test_aiport_face_snapshots_from_cameras_sharing_a_cache_do_not_collide():
    shared = SnapshotRingBuffer()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    published = {}
    for device_id, colour in (("CAM1", (90, 120, 150)), ("CAM2", (30, 170, 55))):
        frame = _jpeg(colour=colour)
        face = _face((300, 100, 350, 150), _unit(50), ts=1000, image=frame)
        tracker = SmartDetectTracker(device_id=device_id, snapshots=shared, allowed_types={"person", "face"})
        (enter,) = tracker.update([person], frame, wall_ms=1000, stream_ms=0, faces=[face])
        (snapshot,) = enter["smartDetectSnapshots"]
        published[device_id] = (snapshot["trackerID"], snapshot["smartDetectSnapshot"], face.crop_jpeg())

    (tid1, name1, crop1), (tid2, name2, crop2) = published.values()
    assert tid1 == tid2 and name1 != name2  # both cameras number tracks from the same start
    assert shared.get(name1) == crop1 and shared.get(name2) == crop2 and crop1 != crop2


async def test_aiport_face_scan_requires_face_type_enabled(tmp_path):
    rec = _FakeFaceRecognizer()
    svc = _aiport(tmp_path, recognizer=rec)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x")  # default: no "face"
    cam.tracker = SmartDetectTracker(device_id="CAM1", snapshots=SnapshotRingBuffer())
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    assert await svc._maybe_scan_faces(cam, [person], _jpeg(), 100.0) is None
    assert rec.calls == []
    # Person events without faces are unchanged
    ev = cam.tracker.update([person], _jpeg(), wall_ms=1_000, stream_ms=0)
    assert [d["objectType"] for d in ev[0]["descriptors"]] == ["person"]


async def test_aiport_face_scan_cadence_resists_arrival_jitter(tmp_path):
    rec = _FakeFaceRecognizer([])
    svc = _aiport(tmp_path, recognizer=rec)
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    frame = _jpeg()

    # At 2 fps (stride=3), early arrival jitter (~40-60 ms) still scans every 3rd frame (1.5 s),
    # rather than slipping to every 4th frame (~2.0 s).
    svc.config.aiport.detect_fps = 2.0
    cam_2fps = PairedCameraState(device_id="CAM_2FPS", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam_2fps.tracker = SmartDetectTracker(
        device_id="CAM_2FPS", snapshots=SnapshotRingBuffer(), allowed_types=set(cam_2fps.enabled_types)
    )
    scanned_2fps = []
    for idx, ts in enumerate((100.02, 100.51, 101.03, 101.46, 101.98, 102.49, 102.93), start=1):
        cam_2fps.frames_analyzed = idx
        if await svc._maybe_scan_faces(cam_2fps, [person], frame, ts) is not None:
            scanned_2fps.append(idx)
    assert scanned_2fps == [1, 4, 7]

    # At the default 1 fps (stride=ceil(1.5)=2), cadence stays every 2nd frame (2.0 s), unchanged.
    svc.config.aiport.detect_fps = 1.0
    cam_1fps = PairedCameraState(device_id="CAM_1FPS", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam_1fps.tracker = SmartDetectTracker(
        device_id="CAM_1FPS", snapshots=SnapshotRingBuffer(), allowed_types=set(cam_1fps.enabled_types)
    )
    scanned_1fps = []
    for idx, ts in enumerate((100.02, 101.01, 101.96, 102.99, 103.94), start=1):
        cam_1fps.frames_analyzed = idx
        if await svc._maybe_scan_faces(cam_1fps, [person], frame, ts) is not None:
            scanned_1fps.append(idx)
    assert scanned_1fps == [1, 3, 5]

    # Parked-decoder gap: only 1 frame decoded after 30 s idle -> wall-clock fallback triggers scan.
    cam_1fps.frames_analyzed = 6
    assert await svc._maybe_scan_faces(cam_1fps, [person], frame, 133.94) == []

    # Direct callers that do not advance frames_analyzed still respect the 1.5 s wall-clock interval.
    cam_direct = PairedCameraState(device_id="CAM_DIR", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam_direct.tracker = SmartDetectTracker(
        device_id="CAM_DIR", snapshots=SnapshotRingBuffer(), allowed_types=set(cam_direct.enabled_types)
    )
    assert await svc._maybe_scan_faces(cam_direct, [person], frame, 100.0) == []
    assert await svc._maybe_scan_faces(cam_direct, [person], frame, 101.4) is None
    assert await svc._maybe_scan_faces(cam_direct, [person], frame, 101.5) == []


async def test_aiport_face_scan_rotations_per_camera_and_default_off(tmp_path):
    class _SpyRecognizer:
        ready = True

        def __init__(self) -> None:
            self.calls: list[tuple[int, tuple[int, ...]]] = []

        def detect_faces_in_frame(self, frame, regions, *, rotations=()):
            self.calls.append((len(regions), tuple(rotations)))
            return []

    rec = _SpyRecognizer()
    svc = _aiport(tmp_path, recognizer=rec)
    svc.config.cameras["02:11:22:33:44:AA"] = CameraContextConfig(
        name="Corner MAC", face_scan_rotations=[90]
    )
    svc.config.cameras["6b039e9301c6cf03e415a5a9"] = CameraContextConfig(
        name="Corner Protect ID", face_scan_rotations=[60, 90]
    )
    svc._update_camera_names(
        [{"id": "6b039e9301c6cf03e415a5a9", "mac": "02:11:22:33:44:BB", "name": "Corner"}]
    )

    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    frame = _jpeg()
    for dev_id in ("0211223344CC", "0211223344AA", "0211223344BB"):
        cam = PairedCameraState(device_id=dev_id, stream_url="rtsp://x", enabled_types={"person", "face"})
        cam.tracker = SmartDetectTracker(device_id=dev_id, snapshots=SnapshotRingBuffer(), allowed_types=set(cam.enabled_types))
        await svc._maybe_scan_faces(cam, [person], frame, 100.0)

    # Unconfigured camera gets empty tuple (); MAC-keyed gets (90,); Protect-ID-keyed gets (60, 90).
    assert rec.calls == [(1, ()), (1, (90,)), (1, (60, 90))]


def test_yolox_detector_confidence_threshold_override_leaves_default_unchanged(tmp_path):
    det = YoloxDetector(model_dir=tmp_path, auto_download=False, confidence_threshold=0.45)

    class _FakeSession:
        def run(self, _out, _inp):
            # Three cells: person 0.40, car (vehicle) 0.75, dog (animal) 0.70.
            arr = np.zeros((1, det._grids.shape[1], 85), dtype=np.float32)
            # Cell 0: COCO 0 (person) -> 0.80 * 0.50 = 0.40
            arr[0, 0, 0:2] = 2.0
            arr[0, 0, 2:4] = 2.5
            arr[0, 0, 4] = 0.80
            arr[0, 0, 5 + 0] = 0.50
            # Cell 1: COCO 2 (car -> vehicle) -> 0.90 * 0.8333 = 0.75
            arr[0, 1, 0:2] = 6.0
            arr[0, 1, 2:4] = 2.5
            arr[0, 1, 4] = 0.90
            arr[0, 1, 5 + 2] = 0.75 / 0.90
            # Cell 2: COCO 16 (dog -> animal) -> 0.80 * 0.875 = 0.70
            arr[0, 2, 0:2] = 10.0
            arr[0, 2, 2:4] = 2.5
            arr[0, 2, 4] = 0.80
            arr[0, 2, 5 + 16] = 0.70 / 0.80
            return [arr]

    det._session = _FakeSession()
    frame = _jpeg(640, 480)
    # Default 0.45 keeps vehicle (0.75) and animal (0.70), drops person (0.40).
    assert sorted(d.object_type for d in det._detect_sync(frame)) == ["animal", "vehicle"]

    # Scalar override 0.35 keeps all three.
    found = det._detect_sync(frame, confidence_threshold=0.35)
    assert sorted(d.object_type for d in found) == ["animal", "person", "vehicle"]
    person_det = next(d for d in found if d.object_type == "person")
    assert abs(person_det.confidence - 0.40) < 1e-5

    # Per-type override: lower person to 0.35, raise vehicle to 0.85, omit animal (falls back to 0.45).
    per_type = {"person": 0.35, "vehicle": 0.85}
    typed = det._detect_sync(frame, confidence_threshold=per_type)
    assert sorted(d.object_type for d in typed) == ["animal", "person"]
    typed_crop = det._detect_crops_sync(
        frame, [(0.0, 0.0, 1.0, 1.0)], confidence_threshold=per_type
    )
    assert sorted(d.object_type for d in typed_crop) == ["animal", "person"]

    # Per-type override covering all 3 types above default drops everything below each class floor.
    strict = {"person": 0.35, "vehicle": 0.85, "animal": 0.85}
    assert [d.object_type for d in det._detect_sync(frame, confidence_threshold=strict)] == ["person"]
    assert det._detect_sync(frame, confidence_threshold={"person": 0.80, "vehicle": 0.85, "animal": 0.85}) == []

    # Empty mapping falls back to default 0.45; detector default itself is unchanged.
    assert sorted(d.object_type for d in det._detect_sync(frame, confidence_threshold={})) == [
        "animal",
        "vehicle",
    ]
    assert det.confidence_threshold == 0.45
    assert sorted(d.object_type for d in det._detect_sync(frame)) == ["animal", "vehicle"]


@pytest.mark.parametrize("override", [{"person": 0.35}, {"vehicle": 0.85}])
def test_yolox_per_type_threshold_includes_exact_float32_cutoff(tmp_path, override):
    det = YoloxDetector(model_dir=tmp_path, auto_download=False, confidence_threshold=0.35)

    class _FakeSession:
        def run(self, _out, _inp):
            arr = np.zeros((1, det._grids.shape[1], 85), dtype=np.float32)
            arr[0, 0, :6] = [2, 2, 2.5, 2.5, 1, 0.35]  # person at the cutoff
            return [arr]

    det._session = _FakeSession()
    frame = _jpeg()
    expected = det._detect_sync(frame)
    assert [d.object_type for d in expected] == ["person"]
    assert det._detect_sync(frame, confidence_threshold=override) == expected


async def test_aiport_per_camera_confidence_threshold_and_mac_protect_precedence(tmp_path):
    class _SpyDetector:
        nms_threshold = 0.45

        def __init__(self) -> None:
            self.calls: list[tuple[str, float | dict[str, float] | None]] = []

        async def detect(
            self,
            image_bytes: bytes,
            *,
            confidence_threshold: float | dict[str, float] | None = None,
        ):
            self.calls.append(("detect", confidence_threshold))
            return []

    frame = _jpeg()
    det = _SpyDetector()
    svc = _aiport(tmp_path, recognizer=_FakeFaceRecognizer([]))
    svc.detector = det  # type: ignore[assignment]
    # Dual-key camera: MAC sets per-type map; Protect ID sets rotations=[90] and scalar 0.40.
    # Each option resolves independently with MAC taking precedence over Protect ID.
    svc.config.cameras["02:11:22:33:44:AA"] = CameraContextConfig(
        confidence_threshold={"person": 0.35, "vehicle": 0.85, "animal": 0.85}
    )
    svc.config.cameras["6b039e9301c6cf03e415a5aa"] = CameraContextConfig(
        face_scan_rotations=[90], confidence_threshold=0.40
    )
    svc.config.cameras["6b039e9301c6cf03e415a5bb"] = CameraContextConfig(confidence_threshold=0.42)
    svc._update_camera_names(
        [
            {"id": "6b039e9301c6cf03e415a5aa", "mac": "02:11:22:33:44:AA", "name": "Dual"},
            {"id": "6b039e9301c6cf03e415a5bb", "mac": "02:11:22:33:44:BB", "name": "ProtectOnly"},
        ]
    )

    assert svc._camera_confidence_threshold("0211223344AA") == {
        "person": 0.35,
        "vehicle": 0.85,
        "animal": 0.85,
    }
    assert svc._camera_face_scan_rotations("0211223344AA") == (90,)
    assert svc._camera_confidence_threshold("0211223344BB") == 0.42
    assert svc._camera_confidence_threshold("0211223344CC") is None

    for dev_id in ("0211223344CC", "0211223344AA", "0211223344BB"):
        cam = PairedCameraState(device_id=dev_id, stream_url="rtsp://x", enabled_types={"person"})
        await svc._detect_objects(cam, frame, 100.0, [])
    assert det.calls == [
        ("detect", None),
        ("detect", {"person": 0.35, "vehicle": 0.85, "animal": 0.85}),
        ("detect", 0.42),
    ]
