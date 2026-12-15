import json

from keystone_perception import (
    AnimalAssessment,
    BoundingBox,
    FrameInput,
    IdentityHint,
    PerceptionOptions,
    PerceptionRequest,
    PerceptionResult,
    PrimarySubject,
    VehicleAssessment,
)


def test_request_round_trips_through_json():
    req = PerceptionRequest(
        mode="live_fast",
        frames=(
            FrameInput(
                id="f1", timestamp_ms=1000, image_bytes=b"\xff\xd8jpeg",
                boxes=(BoundingBox("animal", 0.1, 0.2, 0.3, 0.4, 0.9, track_id=7),),
            ),
            FrameInput(id="f2", timestamp_ms=2000, media_url="http://media.internal/f2.jpg"),
        ),
        idle_reference_bytes=b"idle",
        trigger_labels=("animal",),
        camera_hint="Driveway faces north.",
        known_identities=(IdentityHint("Alex", source="face"),),
        cross_camera_hints=("Front door saw a fox 20s earlier.",),
        options=PerceptionOptions(language="fr", redact_pii=True, detector="motion_diff"),
    )
    wire = json.loads(json.dumps(req.to_dict()))
    back = PerceptionRequest.from_dict(wire)
    assert back.frames[0].inline_bytes() == b"\xff\xd8jpeg"
    assert back.frames[0].boxes == req.frames[0].boxes
    assert back.frames[1].media_url == "http://media.internal/f2.jpg"
    assert back.idle_reference() == b"idle"
    assert back.known_identities == req.known_identities
    assert back.options == req.options
    assert back.to_dict() == wire


def test_result_round_trips_and_ignores_unknown_fields():
    result = PerceptionResult(
        evidence_frame_id="f1",
        headline="A fox crosses the driveway",
        caption="A fox crosses the driveway from left to right.",
        subjects=("animal",),
        primary_subject=PrimarySubject("animal", "fox", count="one"),
        animal=AnimalAssessment(species="fox", evidence="clear", is_predator=True),
        vehicle=VehicleAssessment(color="white", interaction="none"),
        tags=("fox", "animal"),
        detections=(BoundingBox("animal", 0.1, 0.2, 0.3, 0.4, 0.8, 3),),
        timings_ms={"vision": 812.0},
    )
    wire = json.loads(json.dumps(result.to_dict()))
    assert wire["schema_version"] == "1"
    assert wire["engine_version"] == "keystone-perception/0.1.0"
    wire["animal"]["future_field"] = "ignored"
    assert PerceptionResult.from_dict(wire) == result


def test_empty_result_defaults():
    wire = PerceptionResult().to_dict()
    assert wire["primary_subject"] is None and wire["animal"] is None and wire["vehicle"] is None
    assert PerceptionResult.from_dict({}) == PerceptionResult()


def test_subclass_is_optional_on_v1_boxes():
    box = BoundingBox("animal", 0, 0, 1, 1, 0.8)
    legacy = box.to_dict()
    assert "subclass" not in legacy
    assert BoundingBox.from_dict(legacy) == box
    enriched = dict(legacy, subclass="bird")
    assert BoundingBox.from_dict(enriched).to_dict() == enriched
