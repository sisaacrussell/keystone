"""Wildlife species extraction, VLM reconciliation, and optional zero-shot crop classification
in a multimodal (CLIP-style) embedding space."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .adapters import MultimodalEmbedder, TagVocabulary, l2_normalize
from .config import WildlifeConfig
from .taxonomy import (
    BIGRAM_SPECIES_ALIASES,
    BIRD_SPECIES,
    OTHER_BIRD_BIGRAMS,
    OTHER_BIRD_SINGULARS,
    OTHER_NON_BIRD_BIGRAMS,
    OTHER_NON_BIRD_SINGULARS,
    SINGLE_SPECIES_ALIASES,
    SPECIES_SUPERCLASSES,
    TAG_ONLY_SUPERCLASSES,
    WILDLIFE_PREDATORS,
    WILDLIFE_SPECIES,
    singular_candidates,
)
from .text_utils import contains_token_sequence, fold_accents, tokenize_words

SPECIES = WILDLIFE_SPECIES
PREDATORS = WILDLIFE_PREDATORS

_BACKGROUND = ("an empty yard outdoors", "a person outdoors", "a vehicle outdoors")

# Conservative cosine gates for CLIP zero-shot crop classification.
# Margin 0.02 rejects low-res/IR near-ties (e.g. distant deer flipping to bobcat/wolf at ~0.01).
MIN_SCORE = WildlifeConfig.min_score
MIN_BG_MARGIN = WildlifeConfig.min_background_margin
MIN_SPECIES_MARGIN = WildlifeConfig.min_species_margin
_VLM_SPECIES_CONFIDENCE = 0.9

_GENERIC_ANIMAL_WORDS = frozenset(
    {
        "animal",
        "animals",
        "wildlife",
        "pet",
        "pets",
        "creature",
        "creatures",
        "critter",
        "critters",
        "predator",
        "predators",
    }
)
_EMPTY_ANIMAL_VALUES = frozenset(
    {"none", "no", "n", "a", "na", "null", "empty", "nothing", "unknown", "unspecified"}
)
_NEGATIVE_LABEL_STARTERS = frozenset({"no", "not", "none", "nothing", "without", "neither"})
_NON_SPECIFIC_ANIMAL_TOKENS = (
    _GENERIC_ANIMAL_WORDS
    | _EMPTY_ANIMAL_VALUES
    | frozenset(
        {
            "species",
            "mammal",
            "mammals",
            "beast",
            "vermin",
            "rodent",
            "rodents",
            "silhouette",
            "figure",
            "object",
            "subject",
            "unidentified",
            "unclear",
            "other",
            "misc",
            "generic",
            "detected",
            "visible",
            "present",
            "seen",
            "found",
            "observed",
            "shown",
            "identified",
            "small",
            "medium",
            "large",
            "big",
            "tiny",
            "dark",
            "light",
            "black",
            "white",
            "brown",
            "gray",
            "grey",
            "tan",
            "spotted",
            "striped",
            "wild",
            "stray",
            "domestic",
            "four",
            "legged",
            "furry",
            "fluffy",
            "blurry",
            "distant",
        }
    )
)

_DUCK_VERB_FOLLOWERS = frozenset({"under", "down", "behind", "into", "away", "out", "through"})
_NEGATION_WORDS = frozenset({"no", "not", "without", "neither", "nor"})
_CONTRAST_WORDS = frozenset(
    {"but", "however", "except", "only", "while", "whereas", "instead", "though", "although"}
)
_CLAUSE_PREDICATES = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "visible",
        "detected",
        "present",
        "seen",
        "found",
        "shown",
        "spotted",
        "observed",
        "identified",
        "moving",
        "walking",
        "standing",
        "running",
        "sitting",
        "parked",
        "passing",
        "crossing",
        "entering",
        "leaving",
        "approaching",
    }
)
_NEW_SUBJECT_STARTERS = frozenset(
    {"and", "a", "an", "the", "one", "two", "three", "several", "multiple", "some"}
)
EMPTY_SCENE_PHRASES = (
    "nothing visible",
    "empty scene",
    "no motion detected",
    "no subject visible",
    "no subjects visible",
    "no activity visible",
)
_SENTENCE_BREAKS = str.maketrans(".;!", "\n\n\n")


@dataclass(frozen=True)
class WildlifeResult:
    species: str
    confidence: float  # CLIP cosine similarity (or VLM confidence when source="vlm")
    is_predator: bool
    ram_tags: tuple[str, ...]
    runner_up: str = ""
    margin: float = 0.0
    source: str = "clip"


@dataclass(frozen=True)
class VlmAnimalExtraction:
    canonical: tuple[str, ...]
    other: tuple[str, ...]
    denies_animals: bool
    negated_canonical: tuple[str, ...] = ()

    @property
    def has_specific_animal(self) -> bool:
        return bool(self.canonical or self.other)


@dataclass(frozen=True)
class ReconciledWildlife:
    species: dict[str, WildlifeResult]
    by_crop: dict[tuple[int, int], WildlifeResult]
    append_species: tuple[str, ...]
    overridden_clip: tuple[str, ...]
    vlm_species: tuple[str, ...] = ()


def species_ram_tags(species: str, vocab: TagVocabulary | None) -> tuple[str, ...]:
    """Return the host vocabulary's tag for a canonical wildlife species.

    Without a vocabulary every species is publishable, so the species itself is the tag.
    """
    if vocab is None:
        return (species,)
    tag_options = (species, "bird", "eagle") if species == "hawk" else (species,)
    tag = next((t for t in (*tag_options, "animal") if t in vocab.tags), None)
    return (tag,) if tag else ()


def _match_single_token_species(tok: str) -> tuple[str | None, str | None, bool]:
    for cand in singular_candidates(tok):
        if cand in SINGLE_SPECIES_ALIASES:
            return SINGLE_SPECIES_ALIASES[cand], None, False
        if cand in OTHER_BIRD_SINGULARS:
            return None, cand, True
        if cand in OTHER_NON_BIRD_SINGULARS:
            return None, cand, False
    return None, None, False


def _match_token_species(
    tokens: list[str], idx: int
) -> tuple[str | None, str | None, bool, int]:
    """Match a canonical or known non-CLIP animal at ``tokens[idx]``.

    Returns ``(canonical, other, is_bird, consumed_tokens)``.
    """
    tok = tokens[idx]
    if idx + 1 < len(tokens):
        nxt_cands = singular_candidates(tokens[idx + 1])
        for nxt in nxt_cands:
            bg = (tok, nxt)
            if bg in BIGRAM_SPECIES_ALIASES:
                return BIGRAM_SPECIES_ALIASES[bg], None, False, 2
            if bg in OTHER_BIRD_BIGRAMS:
                return None, f"{tok} {nxt}", True, 2
            if bg in OTHER_NON_BIRD_BIGRAMS:
                return None, f"{tok} {nxt}", False, 2
        # Compound animal names like "fox squirrel" or "turkey vulture" use the first species
        # word as a modifier for the head noun at idx + 1; skip the modifier so only the head
        # species is emitted.
        nxt_can, nxt_oth, _ = _match_single_token_species(tokens[idx + 1])
        if nxt_can is not None or nxt_oth is not None:
            cur_can, cur_oth, _ = _match_single_token_species(tok)
            if cur_can is not None or cur_oth is not None:
                return None, None, False, 1

    if tok == "ducks" and idx + 1 < len(tokens) and tokens[idx + 1] in _DUCK_VERB_FOLLOWERS:
        return None, None, False, 1

    can, oth, is_bird = _match_single_token_species(tok)
    return can, oth, is_bird, 1


def _collapse_superclass_species(
    canonical: list[str],
    desc_canonical: set[str],
    *,
    has_other_bird: bool,
) -> list[str]:
    """Drop redundant generic species when a more specific subtype is already present."""
    present = set(canonical)
    to_drop: set[str] = set()
    if has_other_bird:
        to_drop.add("bird")
    for species in present:
        for parent in SPECIES_SUPERCLASSES.get(species, ()):
            to_drop.add(parent)
        for parent in TAG_ONLY_SUPERCLASSES.get(species, ()):
            if parent not in desc_canonical:
                to_drop.add(parent)
    return [species for species in canonical if species not in to_drop]


def _resolve_single_animal_label(
    tokens: list[str],
) -> tuple[str | None, str | None, bool]:
    """Resolve one structured ``VisionResult.animals`` entry to at most one species.

    Prefers trailing bigrams and the grammatical head noun (right-to-left) so compound names
    like "fox squirrel" or "turkey vulture" resolve to "squirrel" / "vulture" instead of both.
    """
    for i in range(len(tokens) - 2, -1, -1):
        for nxt in singular_candidates(tokens[i + 1]):
            bg = (tokens[i], nxt)
            if bg in BIGRAM_SPECIES_ALIASES:
                return BIGRAM_SPECIES_ALIASES[bg], None, False
            if bg in OTHER_BIRD_BIGRAMS:
                return None, f"{tokens[i]} {nxt}", True
            if bg in OTHER_NON_BIRD_BIGRAMS:
                return None, f"{tokens[i]} {nxt}", False
    for tok in reversed(tokens):
        can, oth, is_bird = _match_single_token_species(tok)
        if can is not None or oth is not None:
            return can, oth, is_bird
    return None, " ".join(tokens), False


def _extract_structured_animals(
    animals: Sequence[str],
    subjects: Sequence[str] | None,
) -> VlmAnimalExtraction:
    """Normalize structured ``VisionResult.animals`` / ``subjects`` without prose parsing."""
    canonical: list[str] = []
    other: list[str] = []
    has_other_bird = False
    explicit_negative = False

    for raw in animals:
        tokens = tokenize_words(str(raw or ""))
        if not tokens:
            continue
        if tokens[0] in _NEGATIVE_LABEL_STARTERS:
            explicit_negative = True
            continue
        if all(t in _NON_SPECIFIC_ANIMAL_TOKENS for t in tokens):
            continue
        can, oth, is_bird = _resolve_single_animal_label(tokens)
        if can is not None:
            if can not in canonical:
                canonical.append(can)
        elif oth is not None:
            if is_bird:
                has_other_bird = True
            if oth not in other:
                other.append(oth)

    # Collapse hierarchical pairs (e.g. ["hawk", "bird"] -> ["hawk"], ["hen", "chicken"] -> ["hen"]).
    canonical = _collapse_superclass_species(
        canonical, set(canonical), has_other_bird=has_other_bird
    )
    denies_animals = (
        not canonical
        and not other
        and (explicit_negative or (subjects is not None and "animal" not in subjects))
    )
    return VlmAnimalExtraction(
        canonical=tuple(canonical),
        other=tuple(other),
        denies_animals=denies_animals,
    )


def extract_vlm_animals(description: str, tags: Sequence[str] = ()) -> VlmAnimalExtraction:
    """Token-based fallback extractor for unstructured VLM captions (custom prompts / mocks)."""
    text = (description or "").strip()
    canonical: list[str] = []
    desc_canonical: set[str] = set()
    other: list[str] = []
    has_other_bird = False
    negated_canonical: set[str] = set()
    negated_other: set[str] = set()
    denies_animals = False

    for sentence in text.translate(_SENTENCE_BREAKS).splitlines():
        sentence_tokens = tokenize_words(sentence)
        if not sentence_tokens:
            continue
        if any(
            contains_token_sequence(sentence_tokens, phrase.split())
            for phrase in EMPTY_SCENE_PHRASES
        ):
            denies_animals = True

        negated = False
        saw_predicate = False
        for seg_idx, segment in enumerate(sentence.split(",")):
            tokens = tokenize_words(segment)
            if not tokens:
                continue
            if seg_idx > 0 and negated:
                if saw_predicate or (
                    tokens[0] not in ("or", "nor") and tokens[0] in _NEW_SUBJECT_STARTERS
                ):
                    negated = False
                    saw_predicate = False

            i = 0
            while i < len(tokens):
                tok = tokens[i]
                if tok in _NEGATION_WORDS:
                    negated = True
                    saw_predicate = False
                    i += 1
                    continue
                if tok in _CONTRAST_WORDS:
                    negated = False
                    saw_predicate = False
                    i += 1
                    continue
                if tok == "and" and negated and saw_predicate:
                    negated = False
                    saw_predicate = False
                    i += 1
                    continue
                if negated and tok in _CLAUSE_PREDICATES:
                    saw_predicate = True

                if tok in _GENERIC_ANIMAL_WORDS:
                    if negated:
                        denies_animals = True
                    i += 1
                    continue

                can, oth, is_bird, step = _match_token_species(tokens, i)
                if can is not None:
                    if negated:
                        negated_canonical.add(can)
                    else:
                        desc_canonical.add(can)
                        if can not in canonical:
                            canonical.append(can)
                elif oth is not None:
                    if negated:
                        negated_other.add(oth)
                    else:
                        if is_bird:
                            has_other_bird = True
                        if oth not in other:
                            other.append(oth)
                i += step

    # Also inspect VLM tags unless the description explicitly denied animals without naming one.
    if not (denies_animals and not canonical and not other):
        for raw_tag in tags:
            tokens = tokenize_words(str(raw_tag or ""))
            i = 0
            while i < len(tokens):
                can, oth, is_bird, step = _match_token_species(tokens, i)
                if can is not None and can not in canonical and can not in negated_canonical:
                    canonical.append(can)
                elif oth is not None and oth not in other and oth not in negated_other:
                    if is_bird:
                        has_other_bird = True
                    other.append(oth)
                i += step

    canonical = _collapse_superclass_species(
        canonical, desc_canonical, has_other_bird=has_other_bird
    )

    return VlmAnimalExtraction(
        canonical=tuple(canonical),
        other=tuple(other),
        denies_animals=denies_animals and not canonical and not other,
        negated_canonical=tuple(sorted(negated_canonical - set(canonical))),
    )


_BIRDS = BIRD_SPECIES | OTHER_BIRD_SINGULARS | {" ".join(pair) for pair in OTHER_BIRD_BIGRAMS} | {"bird"}
_PET_TIE_RE = re.compile(r"\b(?:dog|cat)\s*(?:or|/)\s*(?:a\s+|an\s+|small\s+)?(?:dog|cat)\b", re.IGNORECASE)


def corroborated_species(
    subclasses: set[str],
    animals: Sequence[str],
    description: str,
    tags: Sequence[str],
    *,
    animal_evidence: str | None = None,
) -> tuple[str | None, bool]:
    """Return a VLM name supported by COCO and whether it breaks a dog/cat tie.

    Never introduce a detector-only species. Wild canids often box as dogs.
    """
    named = _extract_structured_animals(animals, ["animal"])
    prose = extract_vlm_animals(description, tags)
    labels = set(named.canonical + named.other + prose.canonical + prose.other)
    if named.denies_animals or prose.denies_animals or labels.intersection(prose.negated_canonical):
        return None, False
    if "bird" in subclasses and labels <= _BIRDS:
        birds = labels - {"bird"} or labels
        if len(birds) == 1:
            return next(iter(birds)), False
    supported = labels & subclasses & {"dog", "cat", "horse", "cow", "sheep", "bear"}
    if len(supported) == 1:
        if len(labels) == 1:
            return next(iter(supported)), False
        prose_pets = set(prose.canonical) & {"dog", "cat"}
        if labels == {"dog", "cat"} and (
            _PET_TIE_RE.search(description) or (animal_evidence == "uncertain" and len(prose_pets) < 2)
        ):
            return next(iter(supported)), True
    return None, False


def assess_animal_detail(
    evidence: str | None,
    animals: Sequence[str] | None,
    subjects: Sequence[str] | None,
    description: str,
    tags: Sequence[str],
    clip_species: set[str],
    *,
    features: str | None = None,
    basis: str | None = None,
    supporting_frames: Sequence[int] | None = None,
) -> str:
    """Decide whether the independent close-up supports publishing a species.

    The optional grounding fields come from models that report them; older answers omit them
    and keep the earlier behavior. A species needs anatomy (``basis``) seen in two distinct
    frames (``supporting_frames``, already limited to frames that were sent). Features that
    only repeat the species name are circular, unless the embedder independently agrees.
    """
    named = _extract_structured_animals(animals or (), subjects)
    prose = extract_vlm_animals(description, tags)
    labels = set(named.canonical + named.other)
    if evidence == "absent" and not labels and not prose.has_specific_animal:
        return "absent"
    if len(labels) != 1 or (subjects is not None and "animal" not in subjects):
        return "uncertain"
    if prose.denies_animals or set(prose.canonical + prose.other) - labels:
        return "conflict"
    if (basis is not None and basis != "anatomy") or (
        supporting_frames is not None and len(set(supporting_frames)) < 2
    ):
        return "uncertain"
    if clip_species:
        return "agreement" if labels == clip_species and evidence != "absent" else "conflict"
    if features and _names_species(features, next(iter(labels))):
        return "uncertain"
    return "clear" if evidence == "clear" else "uncertain"


def _names_species(features: str, species: str) -> bool:
    """Whether ``features`` names ``species`` (or its plural) instead of only describing anatomy."""
    words = [
        species if species in singular_candidates(word) else word
        for word in tokenize_words(fold_accents(features))
    ]
    return contains_token_sequence(words, species.split())


def with_detected_animals(description: str, species: Sequence[str]) -> str:
    """Append confirmed species the caption's prose left out."""
    for name in species:
        description = f"{description} Detected animal: {name}.".strip()
    return description


def consolidate_wildlife_crops(
    by_crop: dict[tuple[int, int], WildlifeResult],
    scene_wildlife: WildlifeResult | None = None,
) -> tuple[dict[tuple[int, int], WildlifeResult], dict[str, WildlifeResult]]:
    """Resolve each trackerID to one consensus species and keep best confidence per species."""
    by_tracker: dict[int, list[tuple[tuple[int, int], WildlifeResult]]] = defaultdict(list)
    for key, match in by_crop.items():
        by_tracker[key[0]].append((key, match))

    consolidated_crops: dict[tuple[int, int], WildlifeResult] = {}
    species_best: dict[str, WildlifeResult] = {}

    for entries in by_tracker.values():
        grouped: dict[str, list[WildlifeResult]] = defaultdict(list)
        for _key, match in entries:
            grouped[match.species].append(match)
        winning_species = max(
            grouped,
            key=lambda sp: (
                len(grouped[sp]),
                sum(m.confidence for m in grouped[sp]),
                max(m.confidence for m in grouped[sp]),
            ),
        )
        winner = max(grouped[winning_species], key=lambda m: m.confidence)
        for key, match in entries:
            consolidated_crops[key] = match if match.species == winning_species else winner
        prev = species_best.get(winning_species)
        if prev is None or winner.confidence > prev.confidence:
            species_best[winning_species] = winner

    if scene_wildlife is not None:
        prev = species_best.get(scene_wildlife.species)
        if prev is None or scene_wildlife.confidence > prev.confidence:
            species_best[scene_wildlife.species] = scene_wildlife

    return consolidated_crops, species_best


def reconcile_wildlife_with_vlm(
    *,
    clip_species: dict[str, WildlifeResult],
    by_crop: dict[tuple[int, int], WildlifeResult],
    description: str,
    vlm_tags: Sequence[str],
    vision_enabled: bool,
    has_animal_detection: bool,
    vocab: TagVocabulary | None,
    vlm_animals: Sequence[str] | None = None,
    vlm_subjects: Sequence[str] | None = None,
    description_is_english: bool = True,
) -> ReconciledWildlife:
    """Reconcile zero-shot CLIP wildlife guesses against the VLM's multi-frame output.

    Prefers structured ``vlm_animals`` / ``vlm_subjects`` from the VLM JSON schema, falling back
    to token extraction only when a custom prompt or plain-text response omits structured fields.
    A localized VLM description (``description_is_english=False``) is never parsed with the English
    species matcher (French "mare" = pond) and gets no English ``append_species`` suffix.
    """
    if not vision_enabled:
        extracted = extract_vlm_animals(description, ())
        append = tuple(sp for sp in clip_species if sp not in extracted.canonical)
        return ReconciledWildlife(
            species=dict(clip_species),
            by_crop=dict(by_crop),
            append_species=append,
            overridden_clip=(),
        )

    prose = description if description_is_english else ""
    if vlm_animals is not None:
        extracted = _extract_structured_animals(vlm_animals, vlm_subjects)
        # If the VLM said an animal is present (or omitted subjects) but left animals=[], check
        # description/tags as a safety net so we still never contradict a species named in prose.
        if not extracted.has_specific_animal and not extracted.denies_animals:
            fallback = extract_vlm_animals(prose, vlm_tags)
            if fallback.has_specific_animal or fallback.denies_animals or fallback.negated_canonical:
                extracted = fallback
    elif vlm_subjects is not None and "animal" not in vlm_subjects:
        extracted = VlmAnimalExtraction(canonical=(), other=(), denies_animals=True)
    else:
        extracted = extract_vlm_animals(prose, vlm_tags)

    if extracted.has_specific_animal:
        overridden = tuple(sp for sp in clip_species if sp not in extracted.canonical)
        resolved: dict[str, WildlifeResult] = {}
        if has_animal_detection or clip_species:
            for sp in extracted.canonical:
                if sp in clip_species:
                    resolved[sp] = clip_species[sp]
                else:
                    resolved[sp] = WildlifeResult(
                        species=sp,
                        confidence=_VLM_SPECIES_CONFIDENCE,
                        is_predator=sp in PREDATORS,
                        ram_tags=species_ram_tags(sp, vocab),
                        source="vlm",
                    )

        resolved_crops: dict[tuple[int, int], WildlifeResult] = {}
        single_vlm = next(iter(resolved.values())) if len(resolved) == 1 else None
        for key, match in by_crop.items():
            if match.species in resolved:
                resolved_crops[key] = resolved[match.species]
            elif single_vlm is not None:
                resolved_crops[key] = single_vlm
        vlm_species = (*extracted.canonical, *extracted.other)
        # If the VLM only named the species in structured fields while keeping the prose caption
        # generic (e.g. "An animal crosses the driveway." + animals=["bobcat"]), append the
        # confirmed VLM species so Protect captions and notifications do not lose it.
        append_species: tuple[str, ...] = ()
        if (
            description_is_english
            and (has_animal_detection or clip_species)
            and not extract_vlm_animals(description, ()).has_specific_animal
        ):
            desc_tokens = tokenize_words(description)
            desc_singulars = {c for tok in desc_tokens for c in singular_candidates(tok)}
            append_species = tuple(
                sp
                for sp in vlm_species
                if not contains_token_sequence(desc_tokens, tokenize_words(sp))
                and not (len(sp.split()) == 1 and sp in desc_singulars)
            )
        return ReconciledWildlife(
            species=resolved,
            by_crop=resolved_crops,
            append_species=append_species,
            overridden_clip=overridden,
            vlm_species=vlm_species,
        )

    if extracted.denies_animals:
        return ReconciledWildlife(
            species={},
            by_crop={},
            append_species=(),
            overridden_clip=tuple(clip_species),
        )

    # VLM neither named a specific species nor denied animals (e.g. "Motion in the yard." or
    # "An animal walks across the driveway."): keep CLIP's classification as a fallback, except
    # any species the VLM explicitly negated (e.g. "No deer visible.").
    negated = set(extracted.negated_canonical)
    kept_species = {sp: match for sp, match in clip_species.items() if sp not in negated}
    kept_crops = {key: match for key, match in by_crop.items() if match.species not in negated}
    overridden = tuple(sp for sp in clip_species if sp in negated)
    return ReconciledWildlife(
        species=kept_species,
        by_crop=kept_crops,
        append_species=tuple(kept_species) if description_is_english else (),
        overridden_clip=overridden,
    )


_PROMPTS = [f"a security camera photo of a {sp} outdoors" for sp in SPECIES]
_PROMPTS.extend(f"a security camera photo of {bg}" for bg in _BACKGROUND)
_PROMPT_HASH = hashlib.sha256(json.dumps(_PROMPTS).encode()).hexdigest()


def _read_prompts(path: Path, dimensions: int | None) -> np.ndarray | None:
    try:
        with np.load(path, allow_pickle=False) as data:
            matrix = data["prompts"]
        if matrix.ndim != 2 or len(matrix) != len(_PROMPTS) or matrix.dtype != np.float64:
            return None
        if dimensions is not None and matrix.shape[1] != dimensions:
            return None
        if np.allclose(np.linalg.norm(matrix, axis=1), 1):
            return matrix
    except (OSError, ValueError, KeyError, EOFError, TypeError, zipfile.BadZipFile):
        pass
    return None


def _write_prompts(path: Path, matrix: np.ndarray) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            temp = Path(tmp) / path.name
            np.savez(temp, prompts=matrix)
            temp.replace(path)
    except OSError:
        pass  # A read-only or full cache must not prevent inference.


class WildlifeClassifier:
    def __init__(
        self,
        embedder: MultimodalEmbedder,
        vocab: TagVocabulary | None = None,
        config: WildlifeConfig | None = None,
    ) -> None:
        self.embedder = embedder
        self.vocab = vocab
        self.config = config or WildlifeConfig()
        self._prompts: np.ndarray | None = None
        self._lock = asyncio.Lock()

    async def warm(self) -> np.ndarray:
        async with self._lock:
            if self._prompts is not None:
                return self._prompts
            dimensions = getattr(self.embedder, "dimensions", None)
            identity = getattr(self.embedder, "cache_id", None) or getattr(self.embedder, "model_name", None)
            path = None
            if self.config.cache_dir and isinstance(identity, str) and identity.strip():
                cls = type(self.embedder)
                key = json.dumps([cls.__module__, cls.__qualname__, identity, dimensions, _PROMPT_HASH]).encode()
                path = Path(self.config.cache_dir) / f"wildlife-{hashlib.sha256(key).hexdigest()}.npz"
                self._prompts = await asyncio.to_thread(_read_prompts, path, dimensions)
                if self._prompts is not None:
                    return self._prompts

            batch = getattr(self.embedder, "embed_texts", None)
            vectors = await batch(_PROMPTS) if batch else [await self.embedder.embed_text(p) for p in _PROMPTS]
            if len(vectors) != len(_PROMPTS):
                raise ValueError("Expected one embedding per wildlife prompt")
            self._prompts = np.asarray([l2_normalize(vec, dimensions) for vec in vectors])
            if path:
                await asyncio.to_thread(_write_prompts, path, self._prompts)
            return self._prompts

    async def classify(self, embedding: list[float]) -> WildlifeResult | None:
        crop = l2_normalize(embedding)
        prompts = self._prompts if self._prompts is not None else await self.warm()
        scores = prompts @ crop
        candidates = scores[: len(SPECIES)]
        runner_up, best = np.argsort(candidates)[-2:]
        score = float(scores[best])
        margin = float(score - candidates[runner_up])
        # Conservative cosine gates. Abstain on weak, ambiguous, or background-like crops.
        if (
            score <= self.config.min_score
            or score - float(max(scores[len(SPECIES) :])) <= self.config.min_background_margin
            or margin <= self.config.min_species_margin
        ):
            return None
        species = SPECIES[best]
        return WildlifeResult(
            species,
            score,
            species in PREDATORS,
            species_ram_tags(species, self.vocab),
            runner_up=SPECIES[runner_up],
            margin=margin,
        )
