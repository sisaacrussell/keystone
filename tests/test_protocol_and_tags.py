"""Unit tests for UCP4 framing, UDP discovery, VLM parsing, ramTags, and time filters."""

from __future__ import annotations

import struct
import time
import zlib
from collections import Counter

import pytest

from keystone.discovery import build_discovery_response, parse_discovery_query
from keystone.ram_tags import RamTagVocabulary
from keystone.search import parse_time_window
from keystone.ucp4 import UCP4Error, decode_message, encode_message, make_request, make_response
from keystone.vlm import VisionClient, parse_vision_output
from keystone.worker import (
    extract_meta_regions,
    resolve_caption_moments,
    rewrite_export_to_mp4,
    select_vlm_timestamps,
)


def test_ucp4_roundtrip():
    req_id, wire = make_request("timeSync", {"t0": 1700000000000})
    msg = decode_message(wire)
    assert msg.header["id"] == req_id
    assert msg.header["type"] == "request"
    assert msg.header["action"] == "timeSync"
    assert msg.body == {"t0": 1700000000000}

    resp_wire = make_response(req_id, {"t0": 1, "t1": 2, "t2": 3})
    resp = decode_message(resp_wire)
    assert resp.header["type"] == "response"
    assert resp.header["errorCode"] == 0
    assert resp.header["error"] is None
    assert resp.body == {"t0": 1, "t1": 2, "t2": 3}


def test_ucp4_rejects_bad_framing_and_nan():
    with pytest.raises(UCP4Error):
        encode_message({"id": "1"}, {"score": float("nan")})
    with pytest.raises(UCP4Error):
        decode_message(b"\x01\x01\x00\x00")


def test_ucp4_decodes_string_and_compressed_records():
    hdr = b'{"id":"1","type":"error","errorCode":1001,"error":"boom"}'
    body_str = b""
    frame_str = (
        struct.pack(">BBBBI", 1, 1, 0, 0, len(hdr))
        + hdr
        + struct.pack(">BBBBI", 2, 2, 0, 0, len(body_str))
        + body_str
    )
    msg = decode_message(frame_str)
    assert msg.header["type"] == "error"
    assert msg.body == {}

    body_z = zlib.compress(b'{"ok":true}')
    frame_z = (
        struct.pack(">BBBBI", 1, 1, 0, 0, len(hdr))
        + hdr
        + struct.pack(">BBBBI", 2, 1, 1, 0, len(body_z))
        + body_z
    )
    msg_z = decode_message(frame_z)
    assert msg_z.body == {"ok": True}


def test_discovery_query_and_response():
    mac = "02AABBCCDDEE"
    assert parse_discovery_query(struct.pack(">BBH", 1, 0, 0), mac) == 0
    assert parse_discovery_query(struct.pack(">BBH", 1, 4, 6) + bytes.fromhex(mac), mac) == 4
    assert parse_discovery_query(struct.pack(">BBH", 1, 4, 6) + b"\x00" * 6, mac) is None
    assert parse_discovery_query(struct.pack(">BBH", 2, 0, 0), mac) is None

    pkt = build_discovery_response(
        {"mac": mac, "uptime": 42, "sysid": "0xa5f0", "type": "UP-AI-KEY", "version": "2.2.8"},
        ip="192.0.2.10",
        hostname="keystone",
        adopted=False,
    )
    ver, cmd, plen = struct.unpack_from(">BBH", pkt)
    assert (ver, cmd) == (1, 0)
    assert len(pkt) == 4 + plen

    tlvs: dict[int, bytes] = {}
    offset = 4
    while offset < len(pkt):
        kind, length = struct.unpack_from(">BH", pkt, offset)
        offset += 3
        tlvs[kind] = pkt[offset : offset + length]
        offset += length

    expected_mac_ip = bytes.fromhex(mac) + bytes([192, 0, 2, 10])
    assert tlvs[0x02] == expected_mac_ip  # IPINFO
    assert tlvs[0x2F] == expected_mac_ip  # PRIMARY_ADDRESS (Protect 7.4+)
    assert tlvs[0x10] == b"\xf0\xa5"  # sysid 0xa5f0 little-endian
    assert tlvs[0x17] == struct.pack(">I", 1)  # factory-default / unadopted

    pkt_adopted = build_discovery_response(
        {"mac": mac, "uptime": 42, "sysid": "0xa5f0", "type": "UP-AI-KEY", "version": "2.2.8"},
        ip="192.0.2.10",
        hostname="keystone",
        adopted=True,
    )
    assert b"\x17\x00\x04\x00\x00\x00\x00" in pkt_adopted


def test_ram_tags_red_tesla_mapping():
    vocab = RamTagVocabulary()
    assert len(vocab.tags) > 5000
    assert "tesla" in vocab.tags
    assert "red" in vocab.tags

    mapped = vocab.map_event_tags(
        candidate_tags=["red", "tesla", "suv", "driveway", "nonexistent_foobar_xyz"],
        attributes={"vehicle_color": "red", "vehicle_make": "Tesla", "vehicle_type": "SUV"},
        description="Red Tesla Model Y pulling into the driveway.",
        object_class="vehicle",
    )
    tag_names = {entry["tag"] for entry in mapped}
    assert {"vehicle", "red", "tesla", "suv"} <= tag_names
    assert "nonexistent_foobar_xyz" not in tag_names

    qtags = vocab.match_query_tags("red tesla today")
    matched_flat = {t for item in qtags for t in item["tags"]}
    assert "red" in matched_flat
    assert "tesla" in matched_flat
    assert RamTagVocabulary.infer_object_types("red tesla today") == ["vehicle"]
    # Carrier / delivery brand names can match trucks, drivers, or packages — do not restrict to package-only
    assert RamTagVocabulary.infer_object_types("USPS") == []
    assert RamTagVocabulary.infer_object_types("ups") == []
    assert RamTagVocabulary.infer_object_types("FedEx") == []
    assert RamTagVocabulary.infer_object_types("amazon delivery") == []
    assert RamTagVocabulary.infer_object_types("USPS truck") == ["vehicle"]
    assert RamTagVocabulary.infer_object_types("USPS package") == ["package"]


def test_ram_tags_atomic_attributes_match_whole_labels_only():
    vocab = RamTagVocabulary()

    def tags_for(attributes):
        mapped = vocab.map_event_tags(attributes=attributes, mine_description=False)
        return {entry["tag"] for entry in mapped}

    # Negated, hedged, stopword-padded, and non-English values are not whole labels.
    for value in ("not a Ford", "maybe a Ford", "kein Ford", "pas une Ford", "night Ford"):
        assert "ford" not in tags_for({"vehicle_make": value})

    assert "ford" in tags_for({"vehicle_make": "Ford"})
    assert "landrover" in tags_for({"vehicle_make": "Land Rover"})
    assert "benz" in tags_for({"vehicle_make": "Mercedes-Benz"})
    assert "truck" in tags_for({"vehicle_type": "pickup truck"})
    assert {"cargo", "van", "vehicle"} <= tags_for({"vehicle_type": "cargo van"})
    assert {"navy", "blue"} <= tags_for({"vehicle_color": "navy blue"})
    assert {"light", "gray"} <= tags_for({"vehicle_color": "light grey"})

    # Other attributes keep the word mining they had.
    assert "hoodie" in tags_for({"clothing": "black hoodie, no hat"})


def test_parse_vision_output_variants():
    res = parse_vision_output(
        '```json\n{"description": "Red Tesla Model Y entering driveway.", '
        '"tags": ["Red", "Tesla", "SUV"], '
        '"attributes": {"vehicle_color": "red", "vehicle_make": "Tesla"}}\n```'
    )
    assert res.description == "Red Tesla Model Y entering driveway."
    assert res.tags == ["red", "tesla", "suv"]
    assert res.attributes["vehicle_make"] == "Tesla"

    plain = parse_vision_output("A brown dog walking across the lawn.")
    assert plain.description == "A brown dog walking across the lawn."


def test_parse_vision_output_drops_schema_placeholder_tag():
    # Regression for issue #155: a model that echoes the prompt's own schema example
    # (`"tags":["lowercase"]`) instead of a real answer must not get "lowercase" saved as a
    # tag, nor used as the caption through the empty-description fallback.
    res = parse_vision_output('{"description":"","tags":["lowercase"]}')
    assert res.tags == []
    assert res.description == "Motion detected in camera view."

    # A real tag that happens to also be named "lowercase" is just as rare as the placeholder
    # itself ever being a genuine answer, so it is dropped the same way; other real tags are not.
    mixed = parse_vision_output('{"description":"","tags":["lowercase","dog"]}')
    assert mixed.tags == ["dog"]
    assert mixed.description == "dog"


def test_meta_regions_and_mp4_rewrite():
    regions = extract_meta_regions([
        {
            "ts": 1700000005000,
            "roi": [
                {"trackerId": 7, "coord": [100, 200, 300, 400], "objectType": "vehicle", "confidence": 0.92}
            ],
        }
    ])
    assert len(regions) == 1
    assert regions[0][:2] == (7, 1700000005000)
    assert regions[0][3] == "vehicle"

    url = "https://192.168.1.1:7444/internal/aiprocessors/video/export?camera=abc&start=1000&end=9000&format=ubv&mute=true"
    rewritten = rewrite_export_to_mp4(url, window=(2000, 6000))
    assert "format=mp4" in rewritten
    assert "start=2000" in rewritten
    assert "end=6000" in rewritten


def test_meta_regions_accept_decimal_tracker_ids_and_clip_boundary_rounding():
    regions = extract_meta_regions([
        {
            "ts": 1000,
            "roi": [
                {"trackerId": "007", "coord": [-0.5, 20, 1000.5, 200]},
                {"trackerID": 8, "coord": [999, 999, 1.5, 2]},
            ],
        },
    ])
    assert regions == [
        (7, 1000, [0.0, 20.0, 1000.0, 200.0], None, 0.0),
        (8, 1000, [999.0, 999.0, 1.0, 1.0], None, 0.0),
    ]


@pytest.mark.parametrize(
    ("tracker", "coord"),
    [
        (True, [0, 0, 30, 40]),
        ("3.5", [0, 0, 30, 40]),
        (1, [True, 0, 30, 40]),
        (1, [0, float("nan"), 30, 40]),
        (1, [0, 0, float("inf"), 40]),
        (1, [0, 0, 0, 40]),
        (1, [0, 0, 30, -1]),
        (1, [1001, 0, 30, 40]),
        (1, [-1, 0, 0.5, 40]),
        (1, [-2, 0, 100, 40]),
        (1, [0, 0, 1002, 40]),
    ],
)
def test_meta_regions_reject_invalid_trackers_and_boxes(tracker, coord):
    malformed: Counter[str] = Counter()
    assert not extract_meta_regions([
        {"ts": 1000, "roi": {"trackerId": tracker, "coord": coord}},
    ], malformed=malformed)
    assert malformed == {"tracker_or_coord": 1}


def test_time_window_parsing():
    now = int(time.time() * 1000)
    win = parse_time_window("red tesla last 2 hours", now, "America/Los_Angeles")
    assert win["timeTag"] == "last_2_hours"
    assert 7_190_000 <= (win["endTime"] - win["startTime"]) <= 7_210_000


def test_select_vlm_timestamps_motion_brackets():
    # Single keyMoment in a 12.5s clip brackets +/- 1.0s around the anchor
    assert select_vlm_timestamps([4760], 0, 12527, 3) == [3760, 4760, 5760]

    # Long clip (>= 15s) with +/- 2.0s bracket spans 4 seconds for slow motion / gate stops
    assert select_vlm_timestamps([2000], 0, 9500, 3, bracket_ms=2000) == [200, 2000, 4200]

    # Single keyMoment near clip start shifts forward and preserves the anchor
    near_start = select_vlm_timestamps([300], 0, 8000, 3)
    assert len(near_start) == 3
    assert 300 in near_start
    assert near_start == sorted(near_start)
    assert near_start[0] >= 200 and near_start[-1] <= 7800

    # Single keyMoment near clip end shifts backward and preserves the anchor
    near_end = select_vlm_timestamps([7700], 0, 8000, 3)
    assert len(near_end) == 3
    assert 7700 in near_end
    assert near_end == sorted(near_end)
    assert near_end[0] >= 200 and near_end[-1] <= 7800

    # Two widely-spaced moments get a midpoint
    assert select_vlm_timestamps([3000, 7000], 0, 10000, 3) == [3000, 5000, 7000]

    # Already >= max_frames: evenly sampled without expanding
    assert select_vlm_timestamps([1000, 2000, 3000, 4000, 5000], 0, 6000, 3) == [1000, 3000, 5000]

    # Very short clip does not fabricate near-duplicate frames
    assert select_vlm_timestamps([200], 0, 400, 3) == [200]

    # Single-frame mode stays 1 frame
    assert select_vlm_timestamps([4760], 0, 12527, 1) == [4760]


@pytest.mark.parametrize(
    ("detections", "max_frames", "expected"),
    [
        # Active frames stay tight even in a much longer clip.
        ([(1000, "vehicle", 0.8), (4000, "vehicle", 0.9)], 3, [1000, 2500, 4000]),
        ([(1000, "vehicle", 0.8), (6000, "vehicle", 0.9)], 3, [1000, 6000]),
        # Sample both sides of a later phase without filling the idle gap.
        ([(0, "vehicle", 0.9), (7290, "vehicle", 0.8), (25_607, "person", 0.7),
          (29_599, "person", 0.9)], 3, [0, 25_607, 29_599]),
        ([(1000, "animal", 0.8), (2000, "animal", 0.9), (25_000, "animal", 0.6),
          (27_000, "animal", 0.7)], 3, [1000, 25_000, 27_000]),
        # Cover a distinct class even when the first and last timestamps have the same class.
        ([(1000, "animal", 0.9), (9000, "person", 0.5), (17_000, "animal", 0.9)], 3, [1000, 9000, 17_000]),
        ([(1000, "animal", 0.9), (9000, "person", 0.5), (17_000, "animal", 0.9)], 2, [1000, 9000]),
        # Ignore out-of-event detections and duplicate timestamps. Keep the single-frame anchor.
        ([(1000, "person", 0.8), (1000, "vehicle", 0.8), (1900, "vehicle", 0.9),
          (-100, "animal", 1.0), (35_000, "person", 1.0)], 3, [1000, 1450, 1900]),
        ([(1000, "animal", 0.9), (25_000, "person", 0.9)], 1, [3000]),
    ],
)
def test_vlm_selection_uses_active_detection_timestamps(detections, max_frames, expected):
    assert select_vlm_timestamps(
        [3000], 0, 30_000, max_frames, bracket_ms=2000,
        detections=list(reversed(detections)), window=(0, 15_000),
    ) == expected


@pytest.mark.parametrize(("window_ms", "expected"), [(15_000, (2200, 17_200)), (6000, (0, 6000))])
def test_resolve_caption_window_fits_detections_when_possible(window_ms, expected):
    detections = [(4000, "vehicle", 0.9), (17_000, "person", 0.8), (35_000, "animal", 1.0)]
    moments, window = resolve_caption_moments(
        [3000], [(ts, conf) for ts, _, conf in detections], 0, 30_000, window_ms,
    )
    assert moments == [3000]
    assert window == expected
    assert select_vlm_timestamps(moments, 0, 30_000, 3, detections=detections, window=window) == [4000, 17_000]


async def test_vision_describe_multiframe_prompt(monkeypatch):
    from io import BytesIO

    from PIL import Image

    from keystone.config import VisionConfig

    buf = BytesIO()
    Image.new("RGB", (64, 36), (255, 255, 255)).save(buf, format="JPEG")
    jpeg = buf.getvalue()

    captured: dict[str, object] = {}

    async def fake_ollama(self, system_prompt, user_prompt, b64_images, *, schema=None, max_tokens=None):
        captured["system_prompt"] = system_prompt
        captured["user_prompt"] = user_prompt
        captured["num_images"] = len(b64_images)
        return '{"description": "White sedan driving past the driveway.", "tags": ["vehicle", "driving"]}'

    monkeypatch.setattr(VisionClient, "_call_ollama", fake_ollama)
    client = VisionClient(VisionConfig(max_frames=3, max_image_side=960))
    res = await client.describe([jpeg, jpeg, jpeg], frame_offsets_s=[3.76, 4.76, 5.76])
    assert captured["num_images"] == 3
    assert "Frame 1 at t=0.0s, Frame 2 at t=+1.0s, Frame 3 at t=+2.0s" in str(captured["user_prompt"])
    assert "chronological frames" in str(captured["system_prompt"])
    assert "Model Y" not in str(captured["system_prompt"])
    assert res.description == "White sedan driving past the driveway."


def test_review_hardening_ucp4_config_cli_control(tmp_path):
    import yaml

    from keystone.cli import main as cli_main
    from keystone.config import Config, load_config
    from keystone.control import ControlService, DeviceStateStore
    from keystone.worker import _filter_attributes_for_object

    # #21: Bounded zlib decompression rejects oversized compressed record
    hdr = b'{"id":"1","type":"request","action":"ping"}'
    bomb = zlib.compress(b"A" * 5000)
    frame = (
        struct.pack(">BBBBI", 1, 1, 0, 0, len(hdr))
        + hdr
        + struct.pack(">BBBBI", 2, 2, 1, 0, len(bomb))
        + bomb
    )
    with pytest.raises(UCP4Error, match="exceeds size limit"):
        decode_message(frame, max_record_bytes=1024)

    # #22: Explicit missing config file raises FileNotFoundError instead of falling back to defaults
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does-not-exist.yaml")

    # #24: keystone init writes max_frames: 3
    out_cfg = tmp_path / "init.yaml"
    assert cli_main(["init", "-o", str(out_cfg)]) == 0
    written = yaml.safe_load(out_cfg.read_text(encoding="utf-8"))
    assert written["vision"]["max_frames"] == 3

    # #4 & #16: Custom password disables ubnt/ubnt; Ollama backend disables supportImageSearch
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.password = "CustomEnroll99!"
    cfg.embeddings.backend = "ollama"
    cfg.resolve_defaults()
    store = DeviceStateStore(cfg.state_dir)
    ctrl = ControlService(
        cfg,
        store,
        job_handler=lambda _: None,  # type: ignore[arg-type]
        queue_status=lambda: {},
        client_ssl_context=None,  # type: ignore[arg-type]
        expected_fingerprint="0" * 64,
    )
    assert ctrl._password_matches("ubnt", "CustomEnroll99!") is True
    assert ctrl._password_matches("ubnt", "ubnt") is False
    info = ctrl.get_info()
    assert info["featureFlags"]["supportImageSearch"]["enabled"] is False
    assert info["featureFlags"]["supportRetroactiveProcessing"]["enabled"] is False

    # #7: Per-object attribute filtering prevents cross-class tag contamination
    attrs = {"vehicle_color": "red", "vehicle_make": "Tesla", "clothing": "blue jacket", "accessories": "backpack"}
    assert _filter_attributes_for_object(attrs, "person") == {"clothing": "blue jacket", "accessories": "backpack"}
    assert _filter_attributes_for_object(attrs, "vehicle") == {"vehicle_color": "red", "vehicle_make": "Tesla"}


def test_caption_object_types_normalizes_yaml_and_env(tmp_path, monkeypatch):
    from keystone.config import load_config

    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        'vision:\n  caption_object_types: [" Person ", VEHICLE, "", person, " Package "]\n',
        encoding="utf-8",
    )
    assert load_config(use_env=False).vision.caption_object_types == []
    assert load_config(config_file, use_env=False).vision.caption_object_types == ["person", "vehicle", "package"]

    monkeypatch.setenv("KEYSTONE_VISION_CAPTION_OBJECT_TYPES", " Animal,, PERSON,animal, ")
    assert load_config(config_file).vision.caption_object_types == ["animal", "person"]

    config_file.write_text('vision:\n  caption_object_types: " Vehicle, package, vehicle "\n', encoding="utf-8")
    assert load_config(config_file, use_env=False).vision.caption_object_types == ["vehicle", "package"]

    monkeypatch.setenv("KEYSTONE_VISION_CAPTION_OBJECT_TYPES", "person, bogus")
    with pytest.raises(ValueError, match=r"vision\.caption_object_types.*bogus.*person, vehicle, animal, package"):
        load_config(config_file)


@pytest.mark.parametrize(
    ("value", "invalid"),
    [("[person, bogus]", "bogus"), ("[person, 42]", "42"), ("true", "True")],
)
def test_caption_object_types_rejects_invalid_yaml(tmp_path, value, invalid):
    from keystone.config import load_config

    config_file = tmp_path / "config.yaml"
    config_file.write_text(f"vision:\n  caption_object_types: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"vision\.caption_object_types.*{invalid}.*person, vehicle, animal, package"):
        load_config(config_file, use_env=False)


def test_camera_hints_and_cross_camera_clip_context(tmp_path):
    from keystone.config import CameraContextConfig, Config, load_config
    from keystone.control import DeviceStateStore
    from keystone.notifier import EventNotifier
    from keystone.worker import WorkerService

    cfg_file = tmp_path / "cameras.yaml"
    cfg_file.write_text(
        "cameras:\n"
        "  cam_gate:\n"
        "    name: Driveway Gate\n"
        "    hint: Bottom leads to house; top is the street.\n"
        "  cam_yard: House on left, uphill exit at top.\n"
        "vision:\n"
        "  cross_camera_context_seconds: 90\n"
        "  cross_camera_min_similarity: 0.65\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_file)
    assert loaded.cameras["cam_gate"] == CameraContextConfig(
        name="Driveway Gate", hint="Bottom leads to house; top is the street."
    )
    assert loaded.cameras["cam_yard"] == CameraContextConfig(
        name="", hint="House on left, uphill exit at top."
    )

    cfg = Config(state_dir=tmp_path / "state")
    cfg.cameras = loaded.cameras
    cfg.vision.cross_camera_context_seconds = 90
    cfg.vision.cross_camera_min_similarity = 0.65
    cfg.resolve_defaults()
    worker = WorkerService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        vision=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        vocab=RamTagVocabulary(),
        notifier=EventNotifier(cfg.notifier),
        client_ssl_context=None,  # type: ignore[arg-type]
        media_fingerprint="0" * 64,
    )

    # Record a white Tesla sighting on cam_gate at t=100s..110s
    tesla_vec = [0.8, 0.6, 0.0, 0.0]
    worker._record_sightings(
        camera_id="cam_gate",
        start_ms=100_000,
        end_ms=110_000,
        description="White Tesla sedan exiting through the gate.",
        queries=[("vehicle", tesla_vec)],
        attributes={"vehicle_color": "white", "vehicle_make": "Tesla", "vehicle_type": "sedan"},
    )

    # Same camera never self-references, only gets its own camera layout hint
    same_cam_hint = worker._build_context_hint(
        camera_id="cam_gate", start_ms=115_000, end_ms=120_000, queries=[("vehicle", tesla_vec)]
    )
    assert "Camera layout (Driveway Gate): Bottom leads to house; top is the street." in same_cam_hint
    assert "Related sighting" not in same_cam_hint

    # Different camera with matching vehicle CLIP vector within 90s gets BOTH hints
    similar_vec = [0.78, 0.625, 0.0, 0.0]  # cosine ~0.999
    other_cam_hint = worker._build_context_hint(
        camera_id="cam_yard", start_ms=125_000, end_ms=135_000, queries=[("vehicle", similar_vec)]
    )
    assert "Camera layout: House on left, uphill exit at top." in other_cam_hint
    assert "Related sighting on Driveway Gate (25s earlier): vehicle (vehicle color=white, vehicle make=tesla, vehicle type=sedan)" in other_cam_hint
    assert "exiting through the gate" not in other_cam_hint

    # Different object class (person vs vehicle) is rejected even with high vector similarity
    person_hint = worker._build_context_hint(
        camera_id="cam_yard", start_ms=125_000, end_ms=135_000, queries=[("person", similar_vec)]
    )
    assert "Related sighting" not in person_hint

    # Unrelated vehicle (low cosine similarity) is rejected
    unrelated_vec = [0.0, 0.0, 1.0, 0.0]
    unrelated_hint = worker._build_context_hint(
        camera_id="cam_yard", start_ms=125_000, end_ms=135_000, queries=[("vehicle", unrelated_vec)]
    )
    assert "Related sighting" not in unrelated_hint

    # Event outside the 90s gap window is rejected
    expired_hint = worker._build_context_hint(
        camera_id="cam_yard", start_ms=250_000, end_ms=260_000, queries=[("vehicle", similar_vec)]
    )
    assert "Related sighting" not in expired_hint

    # Mixed-class event whose caption only describes the vehicle must NOT pollute person sightings
    from keystone.worker import _is_usable_context_region, _pad_xywh_1000

    assert _is_usable_context_region(_pad_xywh_1000([200, 173, 20, 36])) is False
    assert _is_usable_context_region(_pad_xywh_1000([573, 699, 42, 93])) is True
    assert _is_usable_context_region(_pad_xywh_1000([793, 327, 203, 629])) is True

    person_vec = [0.0, 0.0, 0.8, 0.6]
    worker._record_sightings(
        camera_id="cam_doorbell",
        start_ms=300_000,
        end_ms=316_000,
        description="Man in dark shirt and shorts arrives at front door.",
        queries=[("person", [0.0, 0.0, 0.72, 0.69])],
        tags=["man", "person", "dark", "shirt"],
        attributes={"clothing": "black shirt, gray shorts"},
    )
    worker._record_sightings(
        camera_id="cam_front_yard",
        start_ms=290_000,
        end_ms=320_000,
        description="White Tesla sedan parked stationary on driveway near house.",
        queries=[("vehicle", tesla_vec), ("person", person_vec)],
        tags=["car", "sedan", "tesla", "white"],
    )
    # Empty-scene false positive must never be recorded
    worker._record_sightings(
        camera_id="cam_hall",
        start_ms=315_000,
        end_ms=322_000,
        description="No people or vehicles visible; interior remains static with no motion detected.",
        queries=[("person", person_vec)],
    )
    kitchen_hint = worker._build_context_hint(
        camera_id="cam_kitchen",
        start_ms=325_000,
        end_ms=340_000,
        queries=[("person", person_vec)],
    )
    assert "Related sighting on cam_doorbell" in kitchen_hint
    assert ": person (clothing=black shirt, gray shorts)" in kitchen_hint
    assert "arrives at front door" not in kitchen_hint
    assert "cam_front_yard" not in kitchen_hint
    assert "cam_hall" not in kitchen_hint


async def test_resolve_caption_moments_and_404_video_retry(tmp_path):
    from aiohttp import web

    from keystone.config import Config
    from keystone.control import DeviceStateStore
    from keystone.notifier import EventNotifier
    from keystone.worker import WorkerService

    # Short 11.7s AI Port clip: Protect keyMoment landed at leave tail (+9s), real person at +5s
    moments, window = resolve_caption_moments(
        [109_000],
        [(105_000, 92.0), (104_000, 87.0)],
        start_ms=100_000,
        end_ms=111_700,
        caption_window_ms=15_000,
    )
    assert moments == [105_000]
    assert window is None
    assert select_vlm_timestamps(moments, 100_000, 111_700, 3) == [104_000, 105_000, 106_000]

    # 16.7s clip: keyMoment at +14s, real person at +2s (within 15s window yet >2s away)
    moments_long, window_long = resolve_caption_moments(
        [114_000],
        [(102_000, 93.0)],
        start_ms=100_000,
        end_ms=116_700,
        caption_window_ms=15_000,
    )
    assert moments_long == [102_000]
    assert window_long == (100_000, 115_000)

    # Native camera clip: keyMoment within 1.2s of thumbnailMeta stays untouched
    moments_native, window_native = resolve_caption_moments(
        [109_400],
        [(108_200, 95.0)],
        start_ms=102_000,
        end_ms=114_000,
        caption_window_ms=15_000,
    )
    assert moments_native == [109_400]
    assert window_native is None

    # Transient HTTP 404 on /video/export retries and succeeds once Protect flushes the clip
    import aiohttp

    attempts = {"n": 0}

    async def export_handler(_request: web.Request) -> web.Response:
        attempts["n"] += 1
        if attempts["n"] < 2:
            return web.Response(status=404, text="not flushed yet")
        return web.Response(body=b"mp4-ok")

    app = web.Application()
    app.router.add_get("/internal/aiprocessors/video/export", export_handler)
    app.router.add_get("/internal/aiprocessors/image/img1", export_handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

    cfg = Config(state_dir=tmp_path / "state")
    cfg.resolve_defaults()
    worker = WorkerService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        vision=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        vocab=RamTagVocabulary(),
        notifier=EventNotifier(cfg.notifier),
        client_ssl_context=None,  # type: ignore[arg-type]
        media_fingerprint="0" * 64,
    )
    worker._export_retry_delays = (0.0, 0.01, 0.02)
    worker._session = aiohttp.ClientSession()
    try:
        url = f"http://127.0.0.1:{port}/internal/aiprocessors/video/export"
        data = await worker._fetch_bytes(url)
        assert data == b"mp4-ok"
        assert attempts["n"] == 2

        attempts["n"] = 0
        img_url = f"http://127.0.0.1:{port}/internal/aiprocessors/image/img1"
        with pytest.raises(RuntimeError, match="HTTP 404"):
            await worker._fetch_bytes(img_url)
        assert attempts["n"] == 1
    finally:
        await worker._session.close()
        await runner.cleanup()


def test_known_vehicles_plate_mapping(tmp_path):
    from keystone.config import load_config
    from keystone.face import extract_native_identities

    cfg_file = tmp_path / "vehicles.yaml"
    cfg_file.write_text(
        "vehicles:\n"
        "  'abc-1234': \"Alice's white sedan\"\n"
        "  'xyz 999': \"Bob's truck\"\n",
        encoding="utf-8",
    )
    loaded = load_config(cfg_file)
    assert loaded.vehicles == {
        "ABC1234": "Alice's white sedan",
        "XYZ999": "Bob's truck",
    }

    payload = {
        "thumbnailMeta": [
            {
                "ts": 1000,
                "roi": [
                    {"objectType": "vehicle", "matchedName": "ABC1234"},
                    {"objectType": "vehicle", "matchedName": "70457Z2"},
                ],
            }
        ]
    }
    ids = extract_native_identities(payload, known_vehicles=loaded.vehicles)
    assert [(i.name, i.kind, i.source) for i in ids] == [
        ("Alice's white sedan", "vehicle", "protect"),
        ("70457Z2", "vehicle", "protect"),
    ]


@pytest.mark.asyncio
async def test_reverify_pads_zero_width_window_and_matches_protect_schema(tmp_path):
    """_run_reverify pads start==end windows and posts Protect 7.3.74 result.verificationResults."""
    from keystone.config import Config
    from keystone.control import DeviceStateStore
    from keystone.notifier import EventNotifier
    from keystone.worker import WorkerService, _job_camera_event, _QueuedJob

    cfg = Config(state_dir=tmp_path / "state").resolve_defaults()
    cfg.controller.host = "192.168.1.1"
    cfg.embeddings.enabled = True
    cfg.embeddings.reverification = True
    cfg.embeddings.backend = "clip"

    class _FakeEmbedder:
        async def embed_text(self, prompt: str) -> list[float]:
            if prompt == "a photo of a person":
                return [1.0, 0.0, 0.0, 0.0]
            return [0.0, 1.0, 0.0, 0.0]

        async def embed_image_crops(self, _img: bytes, regions: list) -> list[list[float]]:
            return [[1.0, 0.0, 0.0, 0.0] for _ in regions]

    worker = WorkerService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        vision=None,  # type: ignore[arg-type]
        embedder=_FakeEmbedder(),  # type: ignore[arg-type]
        vocab=RamTagVocabulary(),
        notifier=EventNotifier(cfg.notifier),
        client_ssl_context=None,  # type: ignore[arg-type]
        media_fingerprint="0" * 64,
    )

    fetched_urls: list[str] = []
    extract_offsets: list[float] = []
    posted: list[tuple[str, dict]] = []

    async def fake_fetch(url: str) -> bytes:
        fetched_urls.append(url)
        return b"fake-mp4"

    async def fake_extract(_mp4: bytes, offset_s: float) -> bytes:
        extract_offsets.append(offset_s)
        return b"\xff\xd8\xff\xd9"

    async def fake_post(url: str, payload: dict) -> None:
        posted.append((url, payload))

    worker._fetch_bytes = fake_fetch  # type: ignore[method-assign]
    worker._extract_frame = fake_extract  # type: ignore[method-assign]
    worker._post_json_callback = fake_post  # type: ignore[method-assign]

    ts = 1796187420000
    payload = {
        "action": "classify",
        "params": {
            "reqUrl": (
                f"https://192.168.1.1:7444/internal/aiprocessors/video/export"
                f"?camera=cam1&event=ev1&channel=0&start={ts}&end={ts}&format=ubv"
            ),
            "camera": "cam1",
            "event": "ev1",
            "thumbnailMeta": [
                {
                    "ts": ts,
                    "roi": [
                        {
                            "trackerId": 42,
                            "objectType": "person",
                            "confidence": 85,
                            "coord": [100, 200, 120, 240],
                        }
                    ],
                }
            ],
        },
    }
    assert _job_camera_event(payload) == ("cam1", "ev1")

    job = _QueuedJob(
        priority=1,
        seq=0,
        operation="reverify",
        payload=payload,
        res_url="https://192.168.1.1:7444/internal/aiprocessors/reverification",
        admitted_at=0.0,
        deadline=100.0,
    )
    await worker._run_reverify(job)

    assert len(fetched_urls) == 1
    assert f"start={ts - 1500}" in fetched_urls[0]
    assert f"end={ts + 1500}" in fetched_urls[0]
    assert "format=mp4" in fetched_urls[0]
    assert extract_offsets == [pytest.approx(1.5)]

    assert len(posted) == 1
    url, body = posted[0]
    assert url.endswith("/internal/aiprocessors/reverification")
    assert body["action"] == "classify"
    assert isinstance(body["inference_time_ms"], int)
    res = body["result"]
    assert res["cameraId"] == "cam1"
    assert res["eventId"] == "ev1"
    assert res["status"] == "success"
    assert isinstance(res["preProcessMs"], int)
    assert isinstance(res["inferMs"], int)
    assert isinstance(res["timeElapsedMs"], int)
    assert len(res["verificationResults"]) == 1
    vr = res["verificationResults"][0]
    assert vr["thumbnailMs"] == ts
    assert vr["trackerID"] == 42
    assert vr["objectType"] == "person"
    assert vr["isValidDetection"] is True
    assert vr["detectedAs"] == "person"
    assert vr["detectionConfidence"] > 0.5


@pytest.mark.asyncio
async def test_describe_image_budget_and_exception_formatting(tmp_path):
    from keystone.config import Config
    from keystone.control import DeviceStateStore
    from keystone.notifier import EventNotifier
    from keystone.worker import WorkerService, _format_exc

    assert _format_exc(TimeoutError()) == "TimeoutError"
    assert _format_exc(RuntimeError("boom")) == "RuntimeError: boom"

    cfg = Config(state_dir=tmp_path / "state").resolve_defaults()
    worker = WorkerService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        vision=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        vocab=RamTagVocabulary(),
        notifier=EventNotifier(cfg.notifier),
        client_ssl_context=None,  # type: ignore[arg-type]
        media_fingerprint="0" * 64,
    )
    await worker.submit(
        {
            "command": "recognizeKeyFrames",
            "payload": {
                "ramType": "image",
                "camera": "cam1",
                "event": "ev-img",
                "reqUrl": "/internal/aiprocessors/image/1",
            },
        }
    )
    job = worker._queue.get_nowait()
    assert job.operation == "describeImage"
    assert job.deadline - job.admitted_at == pytest.approx(120.0)


def test_trigger_object_focus_prompt_and_face_reject_reasons():
    import numpy as np

    from keystone.config import FacesConfig
    from keystone.face import FaceDetection, FaceEventResult, FaceRecognizer
    from keystone.vlm import build_focus_line
    from keystone.worker import extract_trigger_objects

    person_only = {
        "thumbnailMeta": [
            {"ts": 1000, "roi": [{"trackerId": 1, "objectType": "person", "coord": [10, 10, 50, 100]}]}
        ],
        "vehicleMeta": [
            {"ts": 1000, "roi": [{"trackerId": 2, "objectType": "vehicle", "coord": [200, 200, 400, 300]}]}
        ],
    }
    assert extract_trigger_objects(person_only) == ["person"]
    person_hint = build_focus_line(["person"])
    assert "If a person is visible" in person_hint
    assert "If nobody is visible" in person_hint
    assert build_focus_line(["vehicle"]) == ""
    assert build_focus_line(["person", "vehicle"]) == ""
    animal_hint = build_focus_line(["animal"])
    assert "Describe the animal(s)" in animal_hint
    assert "any person with them" in animal_hint
    assert "ignore stationary background vehicles" in animal_hint
    assert "Focus your description on the package" in build_focus_line(["package"])

    # Verify FaceRecognizer aggregates reject_reason counts on FaceEventResult
    rec = FaceRecognizer(FacesConfig(enabled=True))
    rec.ready = True
    det1 = FaceDetection(
        bbox=(0, 0, 20, 20),
        score=0.55,
        landmarks=np.zeros((5, 2)),
        image_size=(640, 480),
        quality_ok=False,
        reject_reason="low_score,small,blurry",
    )
    det2 = FaceDetection(
        bbox=(0, 0, 22, 22),
        score=0.70,
        landmarks=np.zeros((5, 2)),
        image_size=(640, 480),
        quality_ok=False,
        reject_reason="small,profile",
    )
    rec.gallery.maybe_refresh = lambda: None  # type: ignore[method-assign]
    rec.analyzer.detect = lambda img, **kw: [det1, det2]  # type: ignore[method-assign]
    rec.analyzer.embed_detections = lambda img, dets, **kw: None  # type: ignore[method-assign]

    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (64, 64), (10, 10, 10)).save(buf, format="JPEG")
    res: FaceEventResult = rec.analyze_frames_sync([(1000, buf.getvalue(), [])])
    assert res.detections == 2
    assert res.quality_faces == 0
    assert res.rejected_reasons == {"blurry": 1, "low_score": 1, "profile": 1, "small": 2}
    assert res.to_dict()["rejectedReasons"] == {"blurry": 1, "low_score": 1, "profile": 1, "small": 2}
