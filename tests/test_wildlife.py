import asyncio
from unittest.mock import AsyncMock

import pytest
from keystone_perception import MultimodalEmbedder

from keystone.ram_tags import RamTagVocabulary
from keystone.wildlife import (
    MIN_SPECIES_MARGIN,
    SPECIES,
    WildlifeClassifier,
    WildlifeResult,
    consolidate_wildlife_crops,
    extract_vlm_animals,
    reconcile_wildlife_with_vlm,
    species_ram_tags,
)


def vector(i):
    result = [0.0] * 768
    result[i] = 1.0
    return result


@pytest.mark.parametrize(
    ("name", "tag", "predator"),
    [
        ("hawk", "bird", True),
        ("owl", "owl", True),
        ("chicken", "chicken", False),
        ("bobcat", "animal", True),
        ("deer", "deer", False),
    ],
)
async def test_classification_and_prompt_cache(name, tag, predator):
    embed = AsyncMock(spec=MultimodalEmbedder)
    embed.embed_text.side_effect = [vector(i) for i in range(len(SPECIES) + 3)]
    classifier = WildlifeClassifier(embed, RamTagVocabulary())
    crop = vector(SPECIES.index(name))
    a, b = await asyncio.gather(classifier.classify(crop), classifier.classify(crop))
    assert a == b
    assert (a.species, a.ram_tags, a.is_predator, a.confidence) == (name, (tag,), predator, 1)
    assert a.margin == pytest.approx(1.0)
    assert a.runner_up in SPECIES
    assert await classifier.classify(vector(767)) is None  # weak similarity
    ambiguous = crop.copy()
    ambiguous[(SPECIES.index(name) + 1) % len(SPECIES)] = 1.0
    assert await classifier.classify(ambiguous) is None
    crop[len(SPECIES)] = 1.0  # equally similar to an empty yard
    assert await classifier.classify(crop) is None
    assert embed.embed_text.await_count == len(SPECIES) + 3


async def test_classifier_abstains_on_narrow_species_margin():
    embed = AsyncMock(spec=MultimodalEmbedder)
    embed.embed_text.side_effect = [vector(i) for i in range(len(SPECIES) + 3)]
    classifier = WildlifeClassifier(embed, RamTagVocabulary())
    bobcat_idx = SPECIES.index("bobcat")
    deer_idx = SPECIES.index("deer")

    # Near-tie (~0.014 margin < MIN_SPECIES_MARGIN=0.02): must abstain
    narrow = [0.0] * 768
    narrow[bobcat_idx] = 0.30
    narrow[deer_idx] = 0.286
    narrow[700] = (1.0 - 0.30**2 - 0.286**2) ** 0.5
    assert MIN_SPECIES_MARGIN == 0.02
    assert await classifier.classify(narrow) is None

    # Clear lead (0.04 margin > MIN_SPECIES_MARGIN): accepted with runner-up metadata
    clear = [0.0] * 768
    clear[deer_idx] = 0.30
    clear[bobcat_idx] = 0.26
    clear[700] = (1.0 - 0.30**2 - 0.26**2) ** 0.5
    result = await classifier.classify(clear)
    assert result is not None
    assert result.species == "deer"
    assert result.runner_up == "bobcat"
    assert result.margin == pytest.approx(0.04, abs=1e-4)


def test_consolidate_wildlife_crops_votes_per_tracker():
    deer_1 = WildlifeResult("deer", 0.31, False, ("deer",))
    deer_2 = WildlifeResult("deer", 0.29, False, ("deer",))
    bobcat_blurry = WildlifeResult("bobcat", 0.27, True, ("animal",))

    crops, species = consolidate_wildlife_crops(
        {(7, 1000): deer_1, (7, 2000): deer_2, (7, 3000): bobcat_blurry}
    )
    assert list(species) == ["deer"]
    assert species["deer"] == deer_1
    assert all(m.species == "deer" for m in crops.values())


@pytest.mark.parametrize("vlm_animals", [["deer"], []])
def test_reconcile_wildlife_without_english_caption_suffix(vlm_animals):
    deer = WildlifeResult("deer", 0.4, False, ("deer",))
    reconciled = reconcile_wildlife_with_vlm(
        clip_species={"deer": deer},
        by_crop={(1, 3000): deer},
        # "mare" (French for pond) must not be read as the English horse alias.
        description="Un animal traverse la cour près de la mare.",
        vlm_tags=[],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=RamTagVocabulary(),
        vlm_animals=vlm_animals,
        vlm_subjects=["animal"],
        description_is_english=False,
    )

    assert reconciled.append_species == ()
    assert reconciled.species["deer"].ram_tags == ("deer",)


@pytest.mark.parametrize(
    ("desc", "tags", "expected_canonical", "expected_other", "expected_denies"),
    [
        ("Deer stands still on right side of driveway.", ["deer", "driveway"], ("deer",), (), False),
        ("Two dogs walk past the gate.", ["dog"], ("dog",), (), False),
        ("Golden retriever crosses the lawn.", [], ("dog",), (), False),
        ("A fawn grazes near the bushes.", [], ("deer",), (), False),
        ("Two foxes run across the driveway.", [], ("fox",), (), False),
        ("Chickens peck near the coop.", [], ("chicken",), (), False),
        ("A possum walks along the fence.", [], ("opossum",), (), False),
        ("Mountain lion walks across the driveway.", [], (), ("mountain lion",), False),
        ("A goose stands on the lawn.", [], (), ("goose",), False),
        ("An animal moves near the driveway.", ["animal"], (), (), False),
        ("Motion in the yard.", ["yard"], (), (), False),
        ("Person ducks under the gate wearing boxer shorts.", [], (), (), False),
        ("Driver does not stop a Ram pickup.", [], (), (), False),
        ("No vehicles, people, or animals detected in frames.", ["animal"], (), (), True),
        ("Empty scene with nothing visible.", [], (), (), True),
        ("No people or vehicles; deer stands on driveway.", [], ("deer",), (), False),
        ("No vehicles visible, only a coyote near the gate.", [], ("coyote",), (), False),
        ("No people are visible, and a deer crosses the driveway.", ["deer"], ("deer",), (), False),
        ("No people are visible and a deer crosses the driveway.", ["deer"], ("deer",), (), False),
        ("No people are visible, and an animal crosses the driveway.", ["animal"], (), (), False),
        ("No vehicles, people, or deer visible.", ["deer"], (), (), False),
        ("A hawk flies over the yard.", ["hawk", "bird", "yard"], ("hawk",), (), False),
        ("A hen pecks near the coop.", ["hen", "chicken", "bird"], ("hen",), (), False),
        ("A goose stands on the lawn.", ["goose", "bird"], (), ("goose",), False),
        ("A bobcat crosses the driveway.", ["bobcat", "cat"], ("bobcat",), (), False),
        ("A bobcat chases a cat across the yard.", ["bobcat", "cat"], ("bobcat", "cat"), (), False),
    ],
)
def test_extract_vlm_animals(desc, tags, expected_canonical, expected_other, expected_denies):
    extracted = extract_vlm_animals(desc, tags)
    assert extracted.canonical == expected_canonical
    assert extracted.other == expected_other
    assert extracted.denies_animals is expected_denies


def test_extract_vlm_animals_negation_scope():
    # Coordinated negated list still negates every species in the list.
    neg_list = extract_vlm_animals("No deer, coyotes, or foxes visible.", ["deer", "fox"])
    assert neg_list.canonical == ()
    assert neg_list.negated_canonical == ("coyote", "deer", "fox")

    # Separate positive clause after a negative clause must not inherit negation.
    split = extract_vlm_animals(
        "No people are visible, and a deer crosses the driveway.", ["deer", "driveway"]
    )
    assert split.canonical == ("deer",)
    assert split.negated_canonical == ()
    assert split.denies_animals is False


def test_reconcile_wildlife_vlm_overrides_contradicting_clip():
    vocab = RamTagVocabulary()
    bobcat = WildlifeResult("bobcat", 0.29, True, ("animal",))
    reconciled = reconcile_wildlife_with_vlm(
        clip_species={"bobcat": bobcat},
        by_crop={(1, 3000): bobcat},
        description="Deer stands still on right side of driveway.",
        vlm_tags=["deer", "driveway", "stand"],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
    )
    assert list(reconciled.species) == ["deer"]
    assert reconciled.species["deer"].is_predator is False
    assert reconciled.species["deer"].ram_tags == ("deer",)
    assert reconciled.species["deer"].source == "vlm"
    assert reconciled.by_crop[(1, 3000)].species == "deer"
    assert reconciled.append_species == ()
    assert reconciled.overridden_clip == ("bobcat",)


def test_reconcile_wildlife_vlm_other_species_suppresses_clip():
    vocab = RamTagVocabulary()
    bobcat = WildlifeResult("bobcat", 0.29, True, ("animal",))
    reconciled = reconcile_wildlife_with_vlm(
        clip_species={"bobcat": bobcat},
        by_crop={(1, 3000): bobcat},
        description="Mountain lion crosses the driveway at night.",
        vlm_tags=["driveway"],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
    )
    assert reconciled.species == {}
    assert reconciled.by_crop == {}
    assert reconciled.append_species == ()
    assert reconciled.overridden_clip == ("bobcat",)
    assert reconciled.vlm_species == ("mountain lion",)


def test_reconcile_wildlife_keeps_clip_when_vlm_generic_or_silent():
    vocab = RamTagVocabulary()
    hawk = WildlifeResult("hawk", 0.35, True, species_ram_tags("hawk", vocab))
    reconciled = reconcile_wildlife_with_vlm(
        clip_species={"hawk": hawk},
        by_crop={(1, 3000): hawk},
        description="An animal moves across the yard.",
        vlm_tags=["animal", "yard"],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
    )
    assert reconciled.species == {"hawk": hawk}
    assert reconciled.append_species == ("hawk",)
    assert reconciled.overridden_clip == ()


def test_reconcile_wildlife_discards_clip_when_vlm_negates_species():
    vocab = RamTagVocabulary()
    deer = WildlifeResult("deer", 0.30, False, ("deer",))
    reconciled = reconcile_wildlife_with_vlm(
        clip_species={"deer": deer},
        by_crop={(1, 3000): deer},
        description="No deer visible near the gate.",
        vlm_tags=["deer", "gate"],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
    )
    assert reconciled.species == {}
    assert reconciled.by_crop == {}
    assert reconciled.append_species == ()
    assert reconciled.overridden_clip == ("deer",)


def test_reconcile_wildlife_collapses_superclass_bird_tag():
    vocab = RamTagVocabulary()
    hawk = WildlifeResult("hawk", 0.35, True, species_ram_tags("hawk", vocab))
    reconciled = reconcile_wildlife_with_vlm(
        clip_species={"hawk": hawk},
        by_crop={(1, 3000): hawk},
        description="A hawk flies over the yard.",
        vlm_tags=["hawk", "bird", "yard"],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
    )
    assert list(reconciled.species) == ["hawk"]
    assert reconciled.species["hawk"] == hawk
    assert reconciled.append_species == ()
    assert reconciled.overridden_clip == ()


def test_reconcile_wildlife_preserves_positive_animal_after_negative_clause():
    vocab = RamTagVocabulary()
    deer = WildlifeResult("deer", 0.32, False, ("deer",))
    reconciled = reconcile_wildlife_with_vlm(
        clip_species={"deer": deer},
        by_crop={(1, 3000): deer},
        description="No people are visible, and a deer crosses the driveway.",
        vlm_tags=["deer", "driveway"],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
    )
    assert list(reconciled.species) == ["deer"]
    assert reconciled.species["deer"] == deer
    assert reconciled.append_species == ()
    assert reconciled.overridden_clip == ()


def test_reconcile_wildlife_uses_structured_vlm_animals_and_subjects():
    vocab = RamTagVocabulary()
    bobcat = WildlifeResult("bobcat", 0.29, True, ("animal",))

    # Structured unlisted species ("capybara") suppresses contradicting CLIP guess without hardcoding.
    unlisted = reconcile_wildlife_with_vlm(
        clip_species={"bobcat": bobcat},
        by_crop={(1, 3000): bobcat},
        description="Capybara sits by the pond.",
        vlm_tags=[],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
        vlm_animals=["capybara"],
        vlm_subjects=["animal"],
    )
    assert unlisted.species == {}
    assert unlisted.by_crop == {}
    assert unlisted.append_species == ()
    assert unlisted.overridden_clip == ("bobcat",)
    assert unlisted.vlm_species == ("capybara",)

    # Compound names like "fox squirrel" or "turkey vulture" resolve only to the head species.
    squirrel = reconcile_wildlife_with_vlm(
        clip_species={},
        by_crop={},
        description="Fox squirrel climbs the oak tree.",
        vlm_tags=[],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
        vlm_animals=["fox squirrel"],
        vlm_subjects=["animal"],
    )
    assert list(squirrel.species) == ["squirrel"]
    assert squirrel.species["squirrel"].is_predator is False

    vulture = reconcile_wildlife_with_vlm(
        clip_species={},
        by_crop={},
        description="Turkey vulture circles overhead.",
        vlm_tags=[],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
        vlm_animals=["turkey vulture"],
        vlm_subjects=["animal"],
    )
    assert vulture.species == {}
    assert vulture.vlm_species == ("vulture",)

    # Negative structured animal labels ("none detected", "no animals detected") deny animals
    # instead of being treated as unlisted species names.
    for neg_label in ("none detected", "no animals detected", "not visible"):
        neg = reconcile_wildlife_with_vlm(
            clip_species={"bobcat": bobcat},
            by_crop={(1, 3000): bobcat},
            description="Empty driveway at night.",
            vlm_tags=["driveway"],
            vision_enabled=True,
            has_animal_detection=True,
            vocab=vocab,
            vlm_animals=[neg_label],
            vlm_subjects=None,
        )
        assert neg.species == {}
        assert neg.append_species == ()
        assert neg.overridden_clip == ("bobcat",)

    # Placeholder/generic values ("unknown species", "small animal", "N/A") fall back cleanly.
    deer = WildlifeResult("deer", 0.34, False, ("deer",))
    for placeholder in ("unknown species", "small animal", "N/A"):
        fb = reconcile_wildlife_with_vlm(
            clip_species={"deer": deer},
            by_crop={(1, 3000): deer},
            description="Deer walks across the driveway.",
            vlm_tags=["deer"],
            vision_enabled=True,
            has_animal_detection=True,
            vocab=vocab,
            vlm_animals=[placeholder],
            vlm_subjects=["animal"],
        )
        assert list(fb.species) == ["deer"]
        assert fb.overridden_clip == ()

    # Generic prose caption + confirmed structured species appends species so Protect does not lose it.
    generic_prose = reconcile_wildlife_with_vlm(
        clip_species={"bobcat": bobcat},
        by_crop={(1, 3000): bobcat},
        description="An animal walks across the driveway.",
        vlm_tags=["animal", "driveway"],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
        vlm_animals=["bobcat"],
        vlm_subjects=["animal"],
    )
    assert list(generic_prose.species) == ["bobcat"]
    assert generic_prose.append_species == ("bobcat",)

    # Structured empty subjects=[] discards CLIP false positive even for non-standard wording.
    empty = reconcile_wildlife_with_vlm(
        clip_species={"bobcat": bobcat},
        by_crop={(1, 3000): bobcat},
        description="Quiet driveway at dusk.",
        vlm_tags=["driveway"],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
        vlm_animals=[],
        vlm_subjects=[],
    )
    assert empty.species == {}
    assert empty.append_species == ()
    assert empty.overridden_clip == ("bobcat",)

    # Structured subjects=["animal"] with generic/empty animals lets CLIP supply the species.
    generic = reconcile_wildlife_with_vlm(
        clip_species={"bobcat": bobcat},
        by_crop={(1, 3000): bobcat},
        description="Dark silhouette moves near bushes.",
        vlm_tags=["yard"],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
        vlm_animals=["animal"],
        vlm_subjects=["animal"],
    )
    assert generic.species == {"bobcat": bobcat}
    assert generic.append_species == ("bobcat",)
    assert generic.overridden_clip == ()

    # Structured animals=["hawk", "bird"] collapses superclass "bird".
    hawk = WildlifeResult("hawk", 0.35, True, species_ram_tags("hawk", vocab))
    collapsed = reconcile_wildlife_with_vlm(
        clip_species={"hawk": hawk},
        by_crop={(1, 3000): hawk},
        description="A hawk glides past the fence.",
        vlm_tags=[],
        vision_enabled=True,
        has_animal_detection=True,
        vocab=vocab,
        vlm_animals=["hawk", "bird"],
        vlm_subjects=["animal"],
    )
    assert list(collapsed.species) == ["hawk"]
    assert collapsed.append_species == ()
