import json
from io import BytesIO

import pytest
from PIL import Image

from keystone_perception import (
    BoundingBox,
    FrameInput,
    PerceptionOptions,
    PerceptionRequest,
    PerceptionService,
    analyze_event,
)
from keystone_perception.color import compatible_colors
from keystone_perception.config import EngineConfig, VisionConfig
from keystone_perception.pipeline import headline_from, result_from_vision
from keystone_perception.vlm import (
    _JSON_SCHEMA,
    _LIVE_JSON_SCHEMA,
    CARRIER_RULE,
    DEFAULT_SYSTEM_PROMPT,
    IDENTIFIER_GUARD,
    VisionClient,
    VisionResult,
    parse_vision_output,
    redact_identifiers,
)
from keystone_perception.wildlife import assess_animal_detail


def _jpeg(size=(320, 180)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (90, 90, 90)).save(buf, format="JPEG")
    return buf.getvalue()


class Transport:
    """A host transport that records each prompt and answers with canned JSON."""

    def __init__(self, *answers: dict) -> None:
        self.answers = list(answers)
        self.calls: list[dict] = []

    async def generate(self, system_prompt, user_prompt, images, *, schema, max_tokens):
        self.calls.append({
            "system": system_prompt, "user": user_prompt, "images": images, "schema": schema,
            "max_tokens": max_tokens,
        })
        return json.dumps(self.answers.pop(0) if len(self.answers) > 1 else self.answers[0])


def _client(*answers: dict, **config) -> tuple[VisionClient, Transport]:
    transport = Transport(*answers)
    return VisionClient(VisionConfig(provider="local", **config), transport=transport), transport


def _frames(n: int, *, box: BoundingBox | None = None) -> tuple[FrameInput, ...]:
    return tuple(
        FrameInput(id=f"f{i}", timestamp_ms=i * 500, image_bytes=_jpeg(), boxes=(box,) if box else ())
        for i in range(n)
    )


# --- Two-frame anatomy and anti-circularity -------------------------------------------------

def _assess(features=None, basis=None, frames=None, clip=frozenset(), evidence="clear"):
    return assess_animal_detail(
        evidence, ["fox"], ["animal"], "A fox crosses the lawn.", ["fox"], set(clip),
        features=features, basis=basis, supporting_frames=frames,
    )


def test_anatomy_in_two_frames_supports_a_species():
    assert _assess("pointed ears, bushy tail with white tip", "anatomy", [1, 3]) == "clear"
    # Older models omit every new field and keep the earlier behavior.
    assert _assess() == "clear"
    assert assess_animal_detail("clear", ["fox"], ["animal"], "A fox.", ["fox"], set()) == "clear"


@pytest.mark.parametrize("features", ["a fox", "Two foxes near the fence", "FOX"])
def test_features_that_repeat_the_species_are_circular(features):
    assert _assess(features, "anatomy", [1, 2]) == "uncertain"
    # An independent embedder match still confirms the species.
    assert _assess(features, "anatomy", [1, 2], clip={"fox"}) == "agreement"


def test_species_word_inside_another_word_is_not_circular():
    assert _assess("foxglove-shaped ears and a long tail", "anatomy", [1, 2]) == "clear"


@pytest.mark.parametrize("basis", ["indistinct", "structure", "markings"])
def test_animals_need_an_anatomical_basis(basis):
    assert _assess("pointed ears", basis, [1, 2]) == "uncertain"
    assert _assess("pointed ears", basis, [1, 2], clip={"fox"}) == "uncertain"


@pytest.mark.parametrize("frames", [[], [2], [2, 2], [0, 0]])
def test_supporting_frames_must_name_two_distinct_frames(frames):
    assert _assess("pointed ears", "anatomy", frames) == "uncertain"


def test_parse_keeps_grounding_fields_and_drops_invalid_ones():
    result = parse_vision_output(json.dumps({
        "description": "A fox.", "visible_features": "  pointed   ears ", "evidence_basis": "anatomy",
        "supporting_frames": [1, "3", True, -1, "x"], "headline": " Fox on lawn ", "scene_empty": False,
        "evidence_frame": "2",
    }))
    assert result.visible_features == "pointed ears"
    assert result.evidence_basis == "anatomy" and result.supporting_frames == [1, 3]
    assert result.headline == "Fox on lawn" and result.scene_empty is False and result.evidence_frame == 2

    legacy = parse_vision_output('{"description":"A fox.","evidence_basis":"guess","scene_empty":"yes"}')
    assert legacy.evidence_basis is None and legacy.supporting_frames is None
    assert legacy.scene_empty is None and legacy.evidence_frame is None and legacy.headline is None


async def test_describe_limits_frame_numbers_to_the_frames_sent():
    answer = {"description": "A fox.", "animals": ["fox"], "animal_evidence": "clear",
              "visible_features": "ears", "supporting_frames": [1, 5], "evidence_frame": 7}
    client, _ = _client(answer)
    result = await client.describe([_jpeg(), _jpeg()])
    assert result.supporting_frames == [1] and result.evidence_frame is None
    # One frame cannot corroborate anything across frames, so the check does not apply.
    single = await client.describe([_jpeg()])
    assert single.supporting_frames is None


async def test_pipeline_drops_a_species_seen_in_only_one_frame():
    answer = {
        "description": "A fox crosses the lawn.", "tags": ["fox"], "subjects": ["animal"], "animals": ["fox"],
        "animal_evidence": "clear", "visible_features": "pointed ears, bushy tail",
        "evidence_basis": "anatomy", "supporting_frames": [2, 2],
    }
    client, transport = _client(answer)
    box = BoundingBox("animal", 0.4, 0.5, 0.45, 0.55, 0.8, track_id=1)
    req = PerceptionRequest(frames=_frames(3, box=box), trigger_labels=("animal",))
    result = await analyze_event(req, vision_client=client)
    assert "supporting_frames" in transport.calls[0]["schema"]["properties"]
    assert "without naming the species" in transport.calls[0]["user"]
    assert result.animal.species is None and result.caption == "Animal in view."

    transport.answers = [{**answer, "supporting_frames": [1, 3]}]
    result = await analyze_event(req, vision_client=client)
    assert result.animal.species == "fox" and result.primary_subject.confidence == "high"


# --- Empty and static scenes ----------------------------------------------------------------

@pytest.mark.parametrize(
    ("answer", "reason"),
    [({"scene_empty": True}, "empty"), ({"evidence_frame": 0, "subjects": ["vehicle"]}, "static_scene")],
)
async def test_static_or_empty_scenes_are_rejected(answer, reason):
    client, _ = _client({"description": "A parked car under shifting headlights.", "tags": [], **answer})
    result = await analyze_event(PerceptionRequest(frames=_frames(3)), vision_client=client)
    assert result.scene_empty and result.rejection_reason == reason
    assert result.evidence_frame_id is None and result.primary_subject is None and not result.subjects


async def test_evidence_frame_names_the_matching_frame():
    client, _ = _client({"description": "A person walks up.", "subjects": ["person"], "evidence_frame": 3})
    result = await analyze_event(PerceptionRequest(frames=_frames(3)), vision_client=client)
    assert not result.scene_empty and result.evidence_frame_id == "f2"


# --- Modes ----------------------------------------------------------------------------------

async def test_describe_without_a_mode_keeps_the_original_prompt():
    client, transport = _client({"description": "A car."})
    await client.describe([_jpeg(), _jpeg()])
    assert transport.calls[0]["system"] == DEFAULT_SYSTEM_PROMPT
    assert transport.calls[0]["schema"] == _JSON_SCHEMA


async def test_live_fast_sends_one_still_without_motion_guesses():
    client, transport = _client({
        "headline": "White van at the curb", "description": "A white van stops at the curb with its doors closed.",
        "subjects": ["vehicle"],
    })
    req = PerceptionRequest(mode="live_fast", frames=_frames(3))
    result = await analyze_event(req, vision_client=client)
    call = transport.calls[0]
    assert len(call["images"]) == 1 and call["schema"] == _LIVE_JSON_SCHEMA
    assert "Omit guesses about motion, direction or parking" in call["system"]
    assert CARRIER_RULE in call["system"] and call["max_tokens"] == 200
    assert result.headline == "White van at the curb" and result.evidence_frame_id == "f0"
    assert result.primary_subject.kind == "vehicle"


async def test_full_mode_adds_scene_and_carrier_grounding():
    client, transport = _client({"description": "A person walks up.", "subjects": ["person"]})
    await analyze_event(PerceptionRequest(frames=_frames(2)), vision_client=client)
    call = transport.calls[0]
    assert call["system"].startswith(DEFAULT_SYSTEM_PROMPT)
    assert "evidence_frame" in call["system"] and CARRIER_RULE in call["system"]
    assert {"headline", "scene_empty", "evidence_frame"} <= set(call["schema"]["properties"])
    assert IDENTIFIER_GUARD not in call["system"]


async def test_vehicle_delta_compares_the_first_and_last_frames():
    client, transport = _client({
        "description": "A USPS truck drives left to right past the house.", "subjects": ["vehicle"],
        "attributes": {"carrier": "usps", "vehicle_type": "truck"}, "evidence_frame": 2,
    })
    result = await analyze_event(PerceptionRequest(mode="vehicle_delta", frames=_frames(4)), vision_client=client)
    call = transport.calls[0]
    assert len(call["images"]) == 2
    assert "Refine one vehicle alert" in call["user"] and "F2 at t=+1.5s" in call["user"]
    assert "Passing" not in call["user"] and "does not establish a delivery" in call["system"]
    assert result.evidence_frame_id == "f3" and result.vehicle.carrier == "usps"


async def test_unknown_mode_is_rejected():
    client, _ = _client({"description": "x"})
    with pytest.raises(ValueError, match="mode"):
        await analyze_event(PerceptionRequest(mode="slow", frames=_frames(1)), vision_client=client)


# --- Private identifiers --------------------------------------------------------------------

async def test_redact_pii_guards_the_prompt_and_scrubs_the_answer():
    client, transport = _client({
        "headline": "Van with plate 7XYZ123", "description": "A white van, plate reads ABC 1234, call 555-123-4567.",
        "tags": ["van", "abc1234", "white"], "subjects": ["vehicle"], "attributes": {"vehicle_type": "van"},
    })
    req = PerceptionRequest(frames=_frames(2), options=PerceptionOptions(redact_pii=True))
    result = await analyze_event(req, vision_client=client)
    assert IDENTIFIER_GUARD in transport.calls[0]["system"]
    assert result.caption == "A white van, plate reads [redacted], call [redacted]."
    assert result.headline == "Van with plate [redacted]"
    assert result.tags == ("van", "white")

    # Keystone's default keeps the model's text untouched.
    transport.calls.clear()
    result = await analyze_event(PerceptionRequest(frames=_frames(2)), vision_client=client)
    assert IDENTIFIER_GUARD not in transport.calls[0]["system"] and "ABC 1234" in result.caption


    # Lowercase plate text after "plate ..." is also scrubbed in captions and headlines.
    lower = VisionResult(
        headline="Car with plate abc123",
        description="A car whose plate reads abc123 passes.",
        tags=["abc123", "car"],
    ).redacted()
    assert lower.headline == "Car with plate [redacted]"
    assert lower.description == "A car whose plate reads [redacted] passes."
    assert lower.tags == ["car"]


@pytest.mark.parametrize("text", ["A Ford F-150 passes.", "A G4 camera sees a 4K TV.", "A plate of food."])
def test_redaction_leaves_ordinary_text(text):
    assert redact_identifiers(text) == text


# --- Carrier parcels, headlines and colors --------------------------------------------------

def test_a_carrier_parcel_is_a_package_not_a_vehicle():
    result = result_from_vision(VisionResult(
        description="A UPS package sits on the porch.", subjects=["vehicle", "package"], tags=["ups"],
    ))
    assert result.primary_subject.kind == "package" and result.primary_subject.attributes == ("ups",)
    assert result.vehicle is None and result.subjects == ("package",)

    truck = result_from_vision(VisionResult(
        description="A UPS truck drops off a package.", subjects=["vehicle", "package"],
    ))
    assert truck.primary_subject.kind == "vehicle" and truck.vehicle is not None


def test_headline_falls_back_to_the_first_short_clause():
    assert headline_from("A fox walks across the lawn.") == "A fox walks across the lawn."
    assert headline_from(
        "A courier leaves a box at the door, then walks back to a white van."
    ) == "A courier leaves a box at the door"
    assert headline_from("A man in a red jacket and jeans walks his small dog slowly along the street") == (
        "A man in a red jacket and jeans"
    )


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("light colored", "white", True), ("Beige", "light-colored", True), ("grey", "silver", True),
        ("dark colored", "black", True), ("brown", "Dark Colored", True), ("Grey", "gray", True),
        ("light colored", "black", False), ("gray", "white", False), ("red", "blue", False),
    ],
)
def test_color_compatibility_groups(a, b, expected):
    assert compatible_colors(a, b) is expected


# --- Review follow-ups ----------------------------------------------------------------------

async def test_full_mode_sends_frames_spread_within_the_frame_limit():
    client, transport = _client({"description": "A person walks up.", "subjects": ["person"], "evidence_frame": 3})
    req = PerceptionRequest(frames=_frames(7))
    result = await analyze_event(req, vision_client=client, config=EngineConfig(vision=VisionConfig(max_frames=3)))
    call = transport.calls[0]
    assert len(call["images"]) == 3
    assert "Frame 2 at t=+1.5s" in call["user"] and "Frame 3 at t=+3.0s" in call["user"]
    assert result.evidence_frame_id == "f6"


async def test_request_language_and_layout_reach_the_model():
    client, transport = _client({"description": "Une personne marche.", "subjects": ["person"]})
    req = PerceptionRequest(
        frames=_frames(2), options=PerceptionOptions(language="fr", frame_layout="strip"),
    )
    await analyze_event(req, vision_client=client)
    call = transport.calls[0]
    assert "in French" in call["system"] and len(call["images"]) == 1  # one strip
    assert client.config.language == "" and client.config.frame_layout == "separate"


async def test_animal_boxes_without_trigger_labels_get_animal_grounding():
    client, transport = _client({
        "description": "A fox crosses the lawn.", "subjects": ["animal"], "animals": ["fox"],
        "animal_evidence": "clear", "visible_features": "a fox", "evidence_basis": "anatomy",
        "supporting_frames": [1, 2],
    })
    box = BoundingBox("animal", 0.4, 0.5, 0.45, 0.55, 0.8, track_id=1)
    result = await analyze_event(PerceptionRequest(frames=_frames(2, box=box)), vision_client=client)
    assert "animal_evidence" in transport.calls[0]["schema"]["required"]
    assert result.animal.species is None  # circular features no longer slip through


async def test_service_keeps_species_prompt_embeddings_between_events():
    class Embedder:
        texts = 0

        async def embed_text(self, text):
            Embedder.texts += 1
            return [1.0, 0.0]

        async def embed_image_crops(self, image, regions):
            return [[0.0, 1.0] for _ in regions]

    client, _ = _client({"description": "An animal.", "subjects": ["animal"]})
    service = PerceptionService(client, embedders={"test": Embedder})
    box = BoundingBox("animal", 0.1, 0.1, 0.9, 0.9, 0.9, track_id=1)
    req = PerceptionRequest(frames=_frames(1, box=box), options=PerceptionOptions(embedder="test"))
    await service.analyze(req)
    prompts = Embedder.texts
    await service.analyze(req)
    assert prompts > 0 and Embedder.texts == prompts


@pytest.mark.parametrize(("subclass", "species"), [
    ("dog", "dog"), ("cat", "cat"), ("bird", "bird"), ("bird", "crow"), ("bird", "sparrow"),
    ("horse", "horse"), ("cow", "cow"), ("sheep", "sheep"), ("bear", "bear"),
])
async def test_coco_confirms_matching_wide_view_species(subclass, species):
    client, _ = _client({"description": f"A {species} walks.", "animals": [species], "subjects": ["animal"]})
    for score, expected in [(0.45, species), (0.44, None)]:
        box = BoundingBox("animal", 0.1, 0.2, 0.8, 0.8, score, subclass=subclass)
        req = PerceptionRequest(mode="live_fast", frames=_frames(1, box=box), trigger_labels=("animal",))
        result = await analyze_event(req, vision_client=client)
        assert result.animal.species == expected
        assert result.animal.clip_species is None


async def test_pet_tie_and_wild_canid_protection():
    class Embedder:
        async def embed_text(self, text):
            return [1, 0] if "coyote" in text else [0, 1]

        async def embed_image_crops(self, image, regions):
            return [[1, 0] for _ in regions]

    box = BoundingBox("animal", 0.1, 0.1, 0.8, 0.8, 0.99, track_id=1, subclass="dog")
    req = PerceptionRequest(mode="live_fast", frames=_frames(1, box=box), trigger_labels=("animal",))
    pets, _ = _client({"description": "A cat or dog.", "animals": ["cat", "dog"], "subjects": ["animal"]})
    result = await analyze_event(req, vision_client=pets)
    assert result.animal.species == "dog" and "cat" not in result.caption
    # Two distinct animals interacting must not trigger pet tie-breaking (unlike "dog or cat").
    from keystone_perception.wildlife import corroborated_species

    assert corroborated_species({"dog"}, ["dog", "cat"], "A dog chases a cat across the patio.", []) == (None, False)
    assert corroborated_species(
        {"dog"}, ["dog", "cat"], "A dog chases a cat.", [], animal_evidence="clear",
    ) == (None, False)
    assert corroborated_species(
        {"dog"}, ["dog", "cat"], "A small pet crosses.", [], animal_evidence="uncertain",
    ) == ("dog", True)
    chase, _ = _client({
        "description": "A dog chases a cat across the patio.",
        "animals": ["dog", "cat"],
        "subjects": ["animal"],
        "animal_evidence": "clear",
    })
    chased = await analyze_event(req, vision_client=chase)
    assert chased.caption != "Dog in view."
    # Prose-only corroborated bird species must propagate to animal.species and primary_subject.entity.
    bird_box = BoundingBox("animal", 0.1, 0.1, 0.5, 0.5, 0.9, track_id=1, subclass="bird")
    sparrow, _ = _client({"description": "A sparrow lands on the rail.", "subjects": ["animal"]})
    bird_req = PerceptionRequest(mode="live_fast", frames=_frames(1, box=bird_box), trigger_labels=("animal",))
    bird_result = await analyze_event(bird_req, vision_client=sparrow)
    assert bird_result.animal.species == "sparrow"
    assert bird_result.primary_subject.entity == "sparrow"
    wildlife, _ = _client({"description": "A coyote.", "animals": ["coyote"], "subjects": ["animal"],
                           "animal_evidence": "clear", "evidence_basis": "anatomy", "visible_features": "long muzzle"})
    for embedder in (None, Embedder()):
        result = await analyze_event(req, vision_client=wildlife, embedder=embedder)
        assert result.animal.species == "coyote"
        assert result.animal.clip_species == ("coyote" if embedder else None)


async def test_prompt_cache_reuse_invalidation_and_repair(tmp_path):
    import asyncio

    from keystone_perception.config import WildlifeConfig
    from keystone_perception.wildlife import WildlifeClassifier

    class Batch:
        dimensions = 2
        cache_id = "test"
        batches = 0

        async def embed_texts(self, prompts):
            self.batches += 1
            await asyncio.sleep(0)
            return [[3, 4] + [0] * (self.dimensions - 2) for _ in prompts]

    embedder = Batch()
    cfg = WildlifeConfig(cache_dir=tmp_path)

    def fresh():
        return WildlifeClassifier(embedder, config=cfg)

    classifier = fresh()
    await asyncio.gather(classifier.warm(), classifier.warm(), classifier.classify([1, 0]))
    [cache] = tmp_path.glob("*.npz")
    matrix = await fresh().warm()
    assert embedder.batches == 1 and matrix[0].tolist() == [0.6, 0.8]
    cache.write_bytes(b"broken")
    await fresh().warm()
    await fresh().warm()
    assert embedder.batches == 2
    embedder.dimensions = 3
    await fresh().warm()
    embedder.cache_id = "other"
    await fresh().warm()
    assert embedder.batches == 4
    cfg.cache_dir = cache  # a file, not a directory
    await fresh().warm()
    assert embedder.batches == 5

    # Embedders without cache_id or model_name must not share a disk cache entry.
    class Anonymous:
        def __init__(self, vec):
            self.vec = vec
            self.calls = 0

        async def embed_texts(self, prompts):
            self.calls += 1
            return [self.vec for _ in prompts]

    anon_cfg = WildlifeConfig(cache_dir=tmp_path / "anon")
    first, second = Anonymous([1, 0]), Anonymous([0, 1])
    m1 = await WildlifeClassifier(first, config=anon_cfg).warm()
    m2 = await WildlifeClassifier(second, config=anon_cfg).warm()
    assert first.calls == 1 and second.calls == 1
    assert m1[0].tolist() == [1.0, 0.0] and m2[0].tolist() == [0.0, 1.0]
    assert not list((tmp_path / "anon").glob("*.npz"))
