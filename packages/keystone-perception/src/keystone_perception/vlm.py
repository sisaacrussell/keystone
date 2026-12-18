"""Structured Vision-Language Model client (Ollama, OpenAI-compatible, Anthropic, or a
host-provided :class:`~keystone_perception.adapters.VisionTransport`)."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import random
import re
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any
from urllib.parse import quote, urlsplit

import aiohttp

from .adapters import VisionTransport
from .config import DEFAULT_OLLAMA_URL, LANGUAGE_NAMES, VisionConfig, caption_language
from .crops import (  # noqa: F401 - DETAIL_* are re-exported for vlm callers
    DETAIL_PADDING,
    DETAIL_SIZE,
    _detail_crop,
    make_frame_strip,
    prepare_image_jpeg,
)
from .taxonomy import (
    AMBIGUOUS_VEHICLE_MAKES,
    PROTECT_VEHICLE_MAKES,
    VEHICLE_MAKE_SHORT_NAMES,
    VEHICLE_TYPE_WORDS,
)
from .text_utils import contains_token_sequence, fold_accents, tokenize_words
from .types import ENGINE_VERSION

LOG = logging.getLogger(__name__)

_WORD_OR_STOP_RE = re.compile(r"[A-Za-z]+|[.!?]")
_UNAMBIGUOUS_VEHICLE_MAKES = PROTECT_VEHICLE_MAKES - AMBIGUOUS_VEHICLE_MAKES

VISION_FRAME_LAYOUTS = ("separate", "strip", "hybrid")
VISION_MULTIMODAL_CONTENT_ORDERS = ("text-first", "image-first")
VISION_STRUCTURED_OUTPUTS = ("json_object", "json_schema", "none")
SUBJECT_TYPES = ("person", "vehicle", "animal", "package")
VEHICLE_INTERACTIONS = ("none", "passing", "occupant")
_SUBJECT_SET = frozenset(SUBJECT_TYPES)
_VEHICLE_INTERACTION_SET = frozenset(VEHICLE_INTERACTIONS)


def normalize_frame_layout(value: str) -> str:
    """Return canonical vision.frame_layout ('separate' | 'strip' | 'hybrid') or raise."""
    key = str(value or "separate").strip().lower()
    if key not in VISION_FRAME_LAYOUTS:
        raise ValueError(
            f"vision.frame_layout must be one of {VISION_FRAME_LAYOUTS} (got {value!r})"
        )
    return key


def normalize_vision_option(option: str, value: str, choices: tuple[str, ...]) -> str:
    """Return the canonical value of vision.<option> from ``choices`` or raise."""
    key = value.strip().lower() if isinstance(value, str) else ""
    if key not in choices:
        raise ValueError(f"vision.{option} must be one of {choices} (got {value!r})")
    return key


NAME_RULES = (
    "Never guess, infer, or invent a person's name. Only if a 'Known people' line is provided may you "
    "refer to those listed people by name, and only for the "
    "person in the frames that the line refers to; describe everyone else generically.\n"
)

_OCCUPANCY_RULE = (
    "Mention occupants only if visible. Never call a moving vehicle empty, unoccupied, "
    'or say "no occupants" (even "no occupants visible"). Never infer absence through windows or panels.'
)

DEFAULT_SYSTEM_PROMPT = (
    "Analyze security camera frames. Return ONLY compact single-line JSON (no markdown).\n"
    "Compare chronological frames. If a vehicle changes position, describe its motion "
    "from visible displacement. Say parked only if stationary across all frames.\n"
    f"{_OCCUPANCY_RULE}\n"
    "Verify layout and sighting hints (vehicle make/model, carrier, clothing, species) visually. "
    "Count distinct subjects visible together. Omit guesses, night vision colors and unmarked brands.\n"
    f"{NAME_RULES}"
    'Schema: {"description":"<=22 word sentence","tags":["lowercase"],'
    '"subjects":["person"|"vehicle"|"animal"|"package"],'
    '"animals":["species"],"vehicle_interaction":"none"|"passing"|"occupant","attributes":{}}\n'
    "subjects: described classes ([] if empty). animals: visible species. "
    "vehicle_interaction for people: occupant (visible in/entering/exiting), passing (near vehicle), else none.\n"
    "attributes (vehicle_color, vehicle_make, vehicle_type, clothing, accessories, carrier): omit empty keys."
)

_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "subjects": {
            "type": "array",
            "items": {"type": "string", "enum": list(SUBJECT_TYPES)},
        },
        "animals": {"type": "array", "items": {"type": "string"}},
        "vehicle_interaction": {
            "type": "string",
            "enum": list(VEHICLE_INTERACTIONS),
        },
        "attributes": {
            "type": "object",
            "properties": {
                "vehicle_color": {"type": "string"},
                "vehicle_make": {"type": "string"},
                "vehicle_type": {"type": "string"},
                "clothing": {"type": "string"},
                "accessories": {"type": "string"},
                "carrier": {"type": "string"},
            },
        },
    },
    "required": ["description", "tags"],
}

EVIDENCE_BASES = ("anatomy", "structure", "markings", "indistinct")

_ANIMAL_SCHEMA = {
    **_JSON_SCHEMA,
    "properties": {
        "visible_features": {"type": "string"},
        "evidence_basis": {"type": "string", "enum": list(EVIDENCE_BASES)},
        "supporting_frames": {"type": "array", "items": {"type": "integer"}},
        "animal_evidence": {"type": "string", "enum": ["clear", "uncertain", "absent"]},
        **_JSON_SCHEMA["properties"],
    },
    "required": ["visible_features", "animal_evidence", "animals", *_JSON_SCHEMA["required"]],
}

# Request modes (PerceptionRequest.mode). Describe calls without a mode keep the prompts above.
PERCEPTION_MODES = ("live_fast", "full", "vehicle_delta")

CARRIER_RULE = (
    "Name a carrier (USPS, UPS, FedEx, Amazon, DHL) only from a legible logo or lettering, never from "
    "color or vehicle shape alone. A gold shield or the words Worldwide Services mean UPS (brown trucks), "
    "not a business name; USPS trucks are white with a blue eagle. "
    "A passing branded vehicle does not establish a delivery."
)
# Perception requests name the camera. Models otherwise place the subject "at the gate".
_VIEW_RULE = (
    "The Camera context names the camera that took the frames, not where the subject is: place the "
    "subject only by visible scenery (road, driveway, lawn, porch). Place a vehicle where its wheels "
    "meet the ground; one beyond the far edge of a driveway or lawn is on the road. When the ground "
    "under it is unclear, a vehicle that crosses the view without growing larger or coming closer is "
    "passing on the road, not entering or crossing the driveway. Fog, rain, glare and night vision wash out color: name a color only when "
    "it is clearly visible."
)
IDENTIFIER_GUARD = "Do not transcribe license plates, phone numbers or other private identifiers."

_EMPTY_SCENE_RULE = (
    "If no person, vehicle, animal or package is visible (only a driveway, yard, trees, foliage, leaves, "
    "a walkway, furniture, shadows, glare or a lighting change), set scene_empty true, subjects [] and "
    'description "". Never describe empty scenery as an event.'
)
_HEADLINE_RULE = 'Also return "headline": a complete, natural phrase of at most 8 words naming the subject and action.'
# Added to the user prompt (any mode) when the event's trigger labels name no vehicle.
STATIC_VEHICLE_RULE = (
    "No vehicle triggered this event: a vehicle in a garage or carport, a stored bicycle or bin, with no "
    "person or animal, is background, not activity (set scene_empty true and subjects []). A delivery or "
    "service vehicle at a gate, curb or driveway is still activity."
)
_SPECIES_RULE = (
    "Name an animal species only when visible anatomy (tail shape, ears, proportions) identifies it: then "
    "list that anatomy in visible_features without the species name, set evidence_basis to anatomy and "
    "animal_evidence to clear. Otherwise call it an animal."
)

_VEHICLE_POSTURE_RULE = (
    "From a single still never describe a vehicle as parked, stopped, stationary, positioned, stationed, "
    "sitting, resting, idling or at rest, or say it sits or idles. Describe its appearance and location. "
    "Never claim a vehicle arrived, stopped or parked unless frames show it entering and coming to a stop. "
)

_SCENE_RULES = (
    f"{_VEHICLE_POSTURE_RULE}"
    "A vehicle visible in only one frame while the other frames are empty is passing through. "
    "Report that frame as evidence of movement. Only describe a vehicle as stationary if it stays "
    "in the same place across multiple frames. "
    "Find the moving subject by comparing frames against the background. A parked vehicle, bicycle, bin or "
    "other static object that does not move across frames, with no person or animal interacting with it, is "
    "not activity, nor is one exposed by lighting, headlights or shadows. Set evidence_frame to the 1-based "
    "number of the clearest frame showing the moving subject, or 0 if nothing moves; when nothing moves, "
    "also set scene_empty true and subjects [].\n"
    f"{_EMPTY_SCENE_RULE}\n{_SPECIES_RULE}\n{CARRIER_RULE}\n{_VIEW_RULE}\n{_HEADLINE_RULE}"
)

_ANIMAL_EVIDENCE_FIELDS: dict[str, Any] = {
    "visible_features": {"type": "string"},
    "evidence_basis": {"type": "string", "enum": list(EVIDENCE_BASES)},
    "animal_evidence": {"type": "string", "enum": ["clear", "uncertain", "absent"]},
}
_GROUNDED_FIELDS: dict[str, Any] = {
    "headline": {"type": "string"},
    "scene_empty": {"type": "boolean"},
    "evidence_frame": {"type": "integer"},
    **_ANIMAL_EVIDENCE_FIELDS,
}


def _with_fields(schema: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    return {**schema, "properties": {**schema["properties"], **extra}}


_EVENT_SCHEMA = _with_fields(_JSON_SCHEMA, _GROUNDED_FIELDS)
_EVENT_ANIMAL_SCHEMA = _with_fields(_ANIMAL_SCHEMA, _GROUNDED_FIELDS)
# An animal-triggered event without close-ups: the species gate reads these fields, so ask for them.
_ANIMAL_EVIDENCE_REQUIRED = ["animals", *_ANIMAL_EVIDENCE_FIELDS]
_EVENT_ANIMAL_EVIDENCE_SCHEMA = {
    **_EVENT_SCHEMA, "required": [*_EVENT_SCHEMA["required"], *_ANIMAL_EVIDENCE_REQUIRED],
}
_ANIMAL_FIELDS_RULE = (
    'For animals also return "animals": the kind of animal visible anatomy shows (such as dog, bird or '
    'squirrel), else [], '
    '"visible_features":"anatomy seen, without the species name", '
    '"evidence_basis":"anatomy"|"structure"|"markings"|"indistinct" and '
    '"animal_evidence":"clear"|"uncertain"|"absent". evidence_basis is anatomy for identifying body '
    "parts (ears, snout, tail, beak, feathers, legs), structure for overall shape alone, markings for "
    "color pattern alone, else indistinct."
)

_ANIMAL_PROMPT = (
    " Follow one tracked animal. First list visible anatomy (tail shape, ears, proportions, "
    "markings) in visible_features without naming the species, or an empty string if indistinct. Set "
    "evidence_basis to anatomy, structure, markings or indistinct, and supporting_frames to the two F "
    "numbers where those features are clearest. Set animal_evidence to "
    "clear when these features identify a species, uncertain for an indistinct animal, or "
    "absent if no animal is visible. Size and color alone are insufficient. When uncertain, "
    "leave animals empty and avoid species guesses in description and tags."
)

_VEHICLE_DELTA_PROMPT = (
    "Refine one vehicle alert from these {n} chronological frames of the same scene, earliest first. "
    "Compare the vehicle's position in the earlier and later frames and describe only movement those "
    "changes support. Never claim parking, stopping, arrival or departure without clear evidence. "
    "Read logos and lettering to name a carrier, and give the most specific vehicle type visible."
)

# Never let a second free-form model field repeat a rejected identification.
# Render only the verified presence/absence, or keep metadata alone for other locales.
_ANIMAL_CAPTIONS = {
    "de": ("Ein Tier ist zu sehen.", "Kein Tier zu sehen."),
    "es": ("Se ve un animal.", "No se ve ningún animal."),
    "fr": ("Un animal est visible.", "Aucun animal visible."),
    "it": ("È visibile un animale.", "Nessun animale visibile."),
    "ja": ("動物が見えます。", "動物は見えません。"),
    "ko": ("동물이 보입니다.", "동물이 보이지 않습니다."),
    "nl": ("Een dier is zichtbaar.", "Geen dier zichtbaar."),
    "pt": ("Um animal está visível.", "Nenhum animal visível."),
    "ru": ("Видно животное.", "Животных не видно."),
    "zh": ("可以看到动物。", "未看到动物。"),
}
_LANGUAGE_CODES = {name.lower(): code for code, name in LANGUAGE_NAMES.items()}

_SUMMARY_SYSTEM_PROMPT = (
    "Analyze a security camera frame. Return ONLY compact single-line JSON (no markdown or extra whitespace/newlines).\n"
    "Write one concrete sentence (<= 22 words) describing clearly visible details: "
    "vehicle color/make/type, person clothing/accessories/action, or animal species/color. "
    "Do not guess parked vs moving from a single still. "
    f"{_VEHICLE_POSTURE_RULE}"
    f"{_OCCUPANCY_RULE} "
    "Use camera layout hints for direction and related-camera sightings to carry over specific details "
    "(vehicle make/model, carrier, clothing, species) when visually consistent.\n"
    f"{NAME_RULES}"
    'Schema: {"description":"..."}'
)

_SUMMARY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"description": {"type": "string"}},
    "required": ["description"],
}

# live_fast: one still, so no motion, direction or parking claims.
_LIVE_SYSTEM_PROMPT = (
    "Analyze one security camera still. Return ONLY compact single-line JSON (no markdown).\n"
    "Write a headline (a complete, natural phrase of at most 8 words) naming the subject and where it is, "
    "and one concrete sentence (<= 22 words) with clearly visible details: vehicle color and type, person "
    "clothing and action, or animal species. Omit guesses about motion, direction or parking. "
    f"{_VEHICLE_POSTURE_RULE}{_OCCUPANCY_RULE}\n{_EMPTY_SCENE_RULE}\n{_SPECIES_RULE}\n{CARRIER_RULE}\n{_VIEW_RULE}\n"
    "Use related-camera hints only when visually consistent.\n"
    f"{NAME_RULES}"
    'Schema: {"scene_empty":false,"headline":"...","description":"...",'
    '"subjects":["person"|"vehicle"|"animal"|"package"]}'
)

_LIVE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scene_empty": {"type": "boolean"},
        "headline": {"type": "string"},
        "description": {"type": "string"},
        "subjects": _JSON_SCHEMA["properties"]["subjects"],
        "animals": _JSON_SCHEMA["properties"]["animals"],
        **_ANIMAL_EVIDENCE_FIELDS,
    },
    "required": ["scene_empty", "description", "subjects"],
}
_LIVE_ANIMAL_SCHEMA = {
    **_LIVE_JSON_SCHEMA, "required": [*_LIVE_JSON_SCHEMA["required"], *_ANIMAL_EVIDENCE_REQUIRED],
}

# Workers AI decodes with xgrammar, which rejects string nodes that combine format, pattern or
# length limits. The answer is parsed (and checked) afterwards anyway.
_STANDARD_STRING_FORMATS = frozenset({
    "date-time", "date", "time", "duration", "email", "hostname", "ipv4", "ipv6", "uuid", "uri",
    "uri-reference",
})


def sanitize_json_schema(schema: Any) -> Any:
    """Copy a JSON schema into the subset Workers AI's xgrammar decoder accepts."""
    if isinstance(schema, list):
        return [sanitize_json_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    node = {key: sanitize_json_schema(value) for key, value in schema.items() if key != "$schema"}
    if node.get("type") == "string":
        standard = node.get("format") in _STANDARD_STRING_FORMATS
        node.pop("pattern" if standard else "format", None)
        if standard or "pattern" in node:
            node.pop("minLength", None)
            node.pop("maxLength", None)
    return node


REDACTED = "[redacted]"
# Phone numbers; plates named as such ("plate reads ABC 123"); and bare 5-9 character runs of
# capitals and digits with at least two of each ("7XYZ123").
_IDENTIFIER_RES = (
    (re.compile(r"(?<![\w+])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"), REDACTED),
    (
        re.compile(
            r"((?i:\bplates?(?:\s+(?:number|reads|reading|of|is))*:?)\s+)[\"']?"
            r"(?=[A-Za-z0-9 -]{0,10}\d)[A-Za-z0-9]{1,4}[ -]?[A-Za-z0-9]{1,5}\b[\"']?"
        ),
        rf"\1{REDACTED}",
    ),
    (
        re.compile(r"\b(?=[A-Z0-9-]{5,9}\b)(?=(?:[A-Z-]*\d){2})(?=(?:[0-9-]*[A-Z]){2})[A-Z0-9]+(?:-[A-Z0-9]+)?\b"),
        REDACTED,
    ),
)


def redact_identifiers(text: str) -> str:
    """Replace phone numbers and plate-like strings in model text with ``[redacted]``."""
    for pattern, replacement in _IDENTIFIER_RES:
        text = pattern.sub(replacement, text)
    return text


def _has_identifier(text: str) -> bool:
    # Tags and attributes are lowercase, so check them as uppercase plates too.
    return redact_identifiers(text.upper()) != text.upper()

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.IGNORECASE | re.DOTALL)


@dataclass
class VisionResult:
    description: str
    tags: list[str] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)
    subjects: list[str] | None = None
    animals: list[str] | None = None
    vehicle_interaction: str | None = None
    animal_evidence: str | None = None
    # Optional grounding fields. Models (and tests) that omit them leave them None.
    visible_features: str | None = None
    evidence_basis: str | None = None  # one of EVIDENCE_BASES
    supporting_frames: list[int] | None = None  # 1-based frame numbers
    headline: str | None = None
    scene_empty: bool | None = None
    evidence_frame: int | None = None  # 1-based, or 0 for no moving subject

    def redacted(self) -> VisionResult:
        """This result without phone numbers or plate-like strings in its text."""
        return replace(
            self,
            description=redact_identifiers(self.description),
            headline=redact_identifiers(self.headline) if self.headline else self.headline,
            tags=[tag for tag in self.tags if not _has_identifier(tag)],
            attributes={k: v for k, v in self.attributes.items() if not _has_identifier(str(v))},
        )

    def without_species(self, *, absent: bool, language: str) -> VisionResult:
        subjects = [s for s in self.subjects or () if s != "animal"]
        if not absent:
            subjects.append("animal")
        if language:
            key = language.strip().casefold().replace("_", "-").split("-")[0]
            captions = _ANIMAL_CAPTIONS.get(_LANGUAGE_CODES.get(key, key))
            description = captions[int(absent)] if captions else ""
        else:
            description = " and ".join(subjects).capitalize() + " in view." if subjects else "No animal visible."
        return VisionResult(description=description, subjects=subjects, animals=[], tags=subjects)


def _clean_prompt_labels(labels: list[str] | None) -> list[str]:
    return [" ".join(str(label).split()) for label in (labels or []) if str(label).strip()]


def build_people_line(people: list[str] | None) -> str:
    """Render the verified-identity line injected into the user prompt ('' when none)."""
    cleaned = _clean_prompt_labels(people)
    if not cleaned:
        return ""
    return (
        "Known people: " + "; ".join(cleaned) + ". Use the name naturally as the subject "
        "(e.g. 'NAME walks to the door') for that person; do not name anyone else."
    )


def build_vehicles_line(vehicles: list[str] | None) -> str:
    """Render vehicle labels separately from verified person names."""
    cleaned = _clean_prompt_labels(vehicles)
    if not cleaned:
        return ""
    return (
        "Known vehicles: " + "; ".join(cleaned) + ". Use the label naturally for that vehicle only; "
        "do not name any person unless listed under 'Known people'."
    )


def build_focus_line(focus_objects: list[str] | None, *, grounded: bool = False) -> str:
    """Guide the VLM toward non-vehicle trigger classes when no vehicle triggered the event.

    ``grounded`` (a request mode) reports an empty scene instead of describing it.
    """
    kinds = {str(k).strip().lower() for k in (focus_objects or []) if str(k).strip()}
    if not kinds or "vehicle" in kinds:
        return ""
    if "person" in kinds:
        return (
            "Check the frames for a possible person, including in the background. "
            "If a person is visible, describe them and any visible action. "
            + ("If nobody is visible, omit person tags." if grounded
               else "If nobody is visible, describe the scene and omit person tags.")
        )
    if "animal" in kinds:
        # Protect often flags only the animal when someone walks a dog; keep that person in the caption.
        return (
            "Detected subject: animal. Describe the animal(s) and their action, and also any person "
            "with them (list person in subjects); ignore stationary background vehicles or objects."
        )
    if "package" in kinds:
        return (
            "Detected subject: package. Focus your description on the package/delivery "
            "and any person handling it."
        )
    return ""


def _strip_think_and_fences(text: str) -> str:
    """Drop ``<think>`` blocks and Markdown code fences around a model answer."""
    return _FENCE_RE.sub("", _THINK_RE.sub("", text).strip()).strip()


def _ground_vehicle_makes(
    description: str, tags: list[str], attrs: dict[str, str], subjects: list[str] | None
) -> tuple[list[str], dict[str, str]]:
    """Drop vehicle makes the English description doesn't name, from tags and ``vehicle_make``.

    Small models fill tags and vehicle_make with plausible brands for unbadged cars
    (a "ford" tag on "A blue car drives past"). The sentence is the model's committed claim.
    """
    words = _make_words(description)
    named = set(words)
    tag_words = [set(_make_words(tag)) for tag in tags]
    vehicle_seen = (
        "vehicle" in (subjects or ())
        or any(key.startswith("vehicle_") and key != "vehicle_make" for key in attrs)
        or not VEHICLE_TYPE_WORDS.isdisjoint(named.union(*tag_words))
    )
    without_make = {k: v for k, v in attrs.items() if k != "vehicle_make"}
    if not vehicle_seen:  # "ram" on a sheep is not a make, and vehicle_make can't vouch for itself.
        return [
            tag for tag, ws in zip(tags, tag_words, strict=True) if ws & _UNAMBIGUOUS_VEHICLE_MAKES <= named
        ], without_make
    # A shared body type ("Ford SUV" on "silver SUV") is no support.
    make = _without_types(_make_words(attrs.get("vehicle_make", "")))
    if known := set(make) & PROTECT_VEHICLE_MAKES:
        # A known make must itself be named, and an ambiguous one as a name: "a Jaguar", not "a jaguar".
        supported = known <= named and known & AMBIGUOUS_VEHICLE_MAKES <= _proper_nouns(description)
    else:  # An unlisted make must be named in full: "Great Wall", not a brick wall.
        supported = contains_token_sequence(_without_types(words), make)
    if not supported:
        attrs = without_make
    # A rejected unlisted make takes its tags too: "great wall" is not one Protect tags.
    unnamed = set() if supported or known else set(make) - named
    return [
        tag
        for tag, ws in zip(tags, tag_words, strict=True)
        if ws & PROTECT_VEHICLE_MAKES <= named and ws.isdisjoint(unnamed)
    ], attrs


def _make_words(text: str) -> list[str]:
    """Words of ``text``, accents folded and make aliases spelled out ("Chevy" is "chevrolet").

    Protect writes two-word makes as one ("landrover"), so those pairs are added joined.
    """
    words = [VEHICLE_MAKE_SHORT_NAMES.get(word, word) for word in tokenize_words(fold_accents(text))]
    return words + [a + b for a, b in pairwise(words) if a + b in PROTECT_VEHICLE_MAKES]


def _proper_nouns(text: str) -> set[str]:
    """Words ``text`` capitalizes mid-sentence, lowercased: "jaguar" in "A Jaguar parks", not "Jaguar parks"."""
    nouns: set[str] = set()
    sentence_start = True
    for token in _WORD_OR_STOP_RE.findall(fold_accents(text)):
        if token in ".!?":
            sentence_start = True
            continue
        if not sentence_start and token[0].isupper():
            nouns.add(token.lower())
        sentence_start = False
    return nouns


def _without_types(words: list[str]) -> list[str]:
    return [word for word in words if word not in VEHICLE_TYPE_WORDS]


def parse_vision_output(raw_text: str, *, description_is_english: bool = True) -> VisionResult:
    """Parse structured JSON from VLM output, tolerating fenced JSON or plain text.

    Vehicle makes are checked against the description only when it is English.
    """
    raw = (raw_text or "").strip()
    if not raw:
        raise ValueError("Vision model returned empty output")

    cleaned = _FENCE_RE.sub("", raw).strip()
    try:
        direct = json.loads(cleaned)
    except ValueError:
        direct = None

    if isinstance(direct, dict):
        parsed: Any = direct
    else:
        cleaned = _strip_think_and_fences(raw)
        if not cleaned:
            raise ValueError("Vision model returned empty output")

        candidate = cleaned
        if not candidate.startswith("{"):
            start = candidate.find("{")
            end = candidate.rfind("}")
            if 0 <= start < end:
                candidate = candidate[start : end + 1]

        try:
            parsed = json.loads(candidate)
        except ValueError:
            # Graceful plain-text fallback
            summary = " ".join(cleaned.split())[:240]
            return VisionResult(description=summary)

        if not isinstance(parsed, dict):
            summary = " ".join(cleaned.split())[:240]
            return VisionResult(description=summary)

    desc = str(parsed.get("description") or "").strip()
    desc = " ".join(desc.split())[:300]
    raw_tags = parsed.get("tags") or []
    # "lowercase" is the schema's own placeholder value (the prompt's example literally shows
    # `"tags":["lowercase"]`), never a real descriptive tag. A model that echoes the schema back
    # instead of filling it in must not have that placeholder saved as a tag, nor used below as
    # the caption when description is also empty.
    tags = [
        str(t).strip().lower()
        for t in raw_tags
        if isinstance(t, str) and t.strip() and t.strip().lower() != "lowercase"
    ]
    raw_attrs = parsed.get("attributes")
    attrs = (
        {
            str(k): v.strip()
            for k, v in raw_attrs.items()
            if isinstance(v, str) and v.strip()
        }
        if isinstance(raw_attrs, dict)
        else {}
    )
    raw_subjects = parsed.get("subjects")
    subjects: list[str] | None = None
    if isinstance(raw_subjects, list):
        non_empty_entries = [
            item for item in raw_subjects if not (isinstance(item, str) and not item.strip())
        ]
        valid_subjects = list(
            dict.fromkeys(
                s
                for item in raw_subjects
                if isinstance(item, str)
                for s in (item.strip().lower(),)
                if s in _SUBJECT_SET
            )
        )
        # Only preserve an explicit empty list when the model actually returned no subjects;
        # unrecognized entries (e.g. ["deer"]) degrade to None so callers fall back safely.
        if valid_subjects or not non_empty_entries:
            subjects = valid_subjects
    raw_animals = parsed.get("animals")
    animals: list[str] | None = None
    if isinstance(raw_animals, list):
        animals = list(
            dict.fromkeys(
                a
                for item in raw_animals
                if isinstance(item, str)
                for a in (" ".join(item.strip().lower().split()),)
                if a
            )
        )
    raw_interaction = parsed.get("vehicle_interaction")
    vehicle_interaction: str | None = None
    if isinstance(raw_interaction, str):
        norm_interaction = raw_interaction.strip().lower()
        if norm_interaction in _VEHICLE_INTERACTION_SET:
            vehicle_interaction = norm_interaction
    if desc and description_is_english:
        tags, attrs = _ground_vehicle_makes(desc, tags, attrs, subjects)
    if not desc:
        desc = ", ".join(tags[:6]) if tags else "Motion detected in camera view."
    evidence = parsed.get("animal_evidence")
    raw_features = parsed.get("visible_features")
    features = " ".join(raw_features.split()) if isinstance(raw_features, str) else ""
    if evidence == "clear" and not features:
        evidence = "uncertain"
    basis = parsed.get("evidence_basis")
    raw_frames = parsed.get("supporting_frames")
    scene_empty = parsed.get("scene_empty")
    headline = " ".join(str(parsed.get("headline") or "").split())[:120]
    return VisionResult(
        description=desc,
        tags=tags,
        attributes=attrs,
        subjects=subjects,
        animals=animals,
        vehicle_interaction=vehicle_interaction,
        animal_evidence=evidence if evidence in ("clear", "uncertain", "absent") else None,
        visible_features=features or None,
        evidence_basis=basis if basis in EVIDENCE_BASES else None,
        supporting_frames=(
            [n for item in raw_frames if (n := _frame_number(item)) is not None]
            if isinstance(raw_frames, list) else None
        ),
        headline=headline or None,
        scene_empty=scene_empty if isinstance(scene_empty, bool) else None,
        evidence_frame=_frame_number(parsed.get("evidence_frame")),
    )


def _frame_number(value: Any) -> int | None:
    """A non-negative frame number from an int or digit string, else None."""
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _bound_frame_refs(result: VisionResult, n_frames: int) -> VisionResult:
    """Drop frame numbers outside the ``n_frames`` sent; one frame can't corroborate across frames."""
    if result.evidence_frame is not None and result.evidence_frame > n_frames:
        result.evidence_frame = None
    if result.supporting_frames is not None:
        result.supporting_frames = (
            [n for n in result.supporting_frames if 1 <= n <= n_frames] if n_frames >= 2 else None
        )
    return result


def _answer_cut_off(text: str) -> bool:
    """Whether a length-truncated answer is unusable: empty, or a JSON object that does not parse.

    Truncated plain text stays usable, so plain-text captions keep working.
    """
    answer = _strip_think_and_fences(text)
    if not answer.startswith("{"):
        return not answer
    try:
        return not isinstance(json.loads(answer), dict)
    except ValueError:
        return True


def _cut_off_kind(text: str, hit_limit: bool, reasoned: bool) -> str | None:
    """Classify an answer the token limit stopped: ``None`` when it is still usable,
    ``"reasoning"`` when the model was reasoning, otherwise ``"length"``."""
    if not hit_limit or not _answer_cut_off(text):
        return None
    return "reasoning" if reasoned or _THINK_RE.search(text) else "length"


def _openai_answer(data: dict[str, Any]) -> tuple[str, str | None]:
    """Return an OpenAI-style chat completion's answer text and its cut-off kind.

    Reasoning models report their thoughts in ``reasoning_content``/``reasoning``,
    as ``thinking`` content parts (e.g. Mistral Magistral), inline ``<think>`` tags,
    or as ``reasoning_tokens`` usage, all of which count against the token limit.
    """
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI-compatible provider returned no choices")
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        parts = [part for part in content if isinstance(part, dict)]
        text = "".join(str(part.get("text") or "") for part in parts if part.get("type") == "text")
    else:
        parts = []
        text = str(content or "")
    usage_details = (data.get("usage") or {}).get("completion_tokens_details") or {}
    reasoned = (
        any(part.get("type") in {"thinking", "reasoning"} for part in parts)
        or bool(message.get("reasoning_content") or message.get("reasoning"))
        or bool(usage_details.get("reasoning_tokens"))
    )
    return text, _cut_off_kind(text, choice.get("finish_reason") == "length", reasoned)


def _ollama_answer(data: dict[str, Any]) -> tuple[str, str | None]:
    """Return an Ollama chat response's answer text and its cut-off kind."""
    message = data.get("message") or {}
    text = str(message.get("content") or "")
    return text, _cut_off_kind(text, data.get("done_reason") == "length", bool(message.get("thinking")))


def _anthropic_answer(data: dict[str, Any]) -> tuple[str, str | None]:
    """Return an Anthropic Messages response's answer text and its cut-off kind."""
    blocks = [block for block in data.get("content") or [] if isinstance(block, dict)]
    text = "\n".join(str(block.get("text") or "") for block in blocks if block.get("type") == "text")
    reasoned = any(block.get("type") in {"thinking", "redacted_thinking"} for block in blocks)
    return text, _cut_off_kind(text, data.get("stop_reason") == "max_tokens", reasoned)


def _use_max_completion_tokens(payload: dict[str, Any]) -> None:
    if "max_tokens" in payload:
        payload["max_completion_tokens"] = payload.pop("max_tokens")


# Request changes an OpenAI-compatible server can ask for with a 400/422, as
# (log text, change). Each change is safe to apply again to a payload it already changed. OpenAI reasoning models (o-series, GPT-5) reject ``max_tokens``
# in favour of ``max_completion_tokens`` and only accept the default ``temperature``;
# other servers may reject ``response_format`` without naming it.
_OPENAI_FIXES: dict[str, tuple[str, Callable[[dict[str, Any]], None]]] = {
    "max_completion_tokens": ("with max_completion_tokens", _use_max_completion_tokens),
    "default_temperature": ("with the default temperature", lambda payload: payload.pop("temperature", None)),
    "no_response_format": ("without response_format", lambda payload: payload.pop("response_format", None)),
}


def _openai_fix(body: str, payload: dict[str, Any]) -> str | None:
    """Pick the request change from ``_OPENAI_FIXES`` that a rejection body asks for."""
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError):
        error = None
    if not isinstance(error, dict):
        error = {}
    param = error.get("param")
    if "max_tokens" in payload and (
        param == "max_tokens" or "max_completion_tokens" in str(error.get("message") or "")
    ):
        return "max_completion_tokens"
    if param == "temperature" and "temperature" in payload:
        return "default_temperature"
    if "response_format" in payload:
        return "no_response_format"
    return None


def _openai_chat_urls(base_url: str) -> tuple[str, str | None]:
    """Resolve the chat URL and, for a custom prefix, the legacy /v1 fallback."""
    base = urlsplit(base_url)._replace(fragment="")
    path = base.path.rstrip("/")
    chat_path = "/chat/completions"
    if path.endswith(chat_path):
        return base._replace(path=path).geturl(), None
    url = base._replace(path=f"{path or '/v1'}{chat_path}").geturl()
    if not path or path.endswith("/v1"):
        return url, None
    return url, base._replace(path=f"{path}/v1{chat_path}").geturl()


_API_KEY_PROVIDERS = frozenset({"openai", "openai-compatible", "anthropic", "gemini", "workers-ai"})
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def _gemini_answer(data: dict[str, Any]) -> tuple[str, str | None]:
    """Return a Gemini generateContent answer, without thought parts, and its cut-off kind."""
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason")
        raise RuntimeError(f"Gemini returned no candidates{f' ({reason})' if reason else ''}")
    candidate = candidates[0]
    parts = [p for p in (candidate.get("content") or {}).get("parts") or [] if isinstance(p, dict)]
    text = "".join(str(part.get("text") or "") for part in parts if not part.get("thought"))
    reasoned = any(part.get("thought") for part in parts) or bool(
        (data.get("usageMetadata") or {}).get("thoughtsTokenCount")
    )
    return text, _cut_off_kind(text, candidate.get("finishReason") == "MAX_TOKENS", reasoned)


@dataclass
class _JsonRequest:
    """Per-call settings and usage, never shared with concurrent caption jobs."""

    temperature: float
    schema_name: str
    usage: dict[str, int] = field(default_factory=dict)

    def record(self, data: dict[str, Any]) -> None:
        result = data.get("result") or data
        usage = result.get("usage") or data.get("usageMetadata") or data
        self.usage = {
            "input_tokens": int(usage.get("input_tokens") or usage.get("prompt_tokens")
                                or usage.get("promptTokenCount") or usage.get("prompt_eval_count") or 0),
            "output_tokens": int(usage.get("output_tokens") or usage.get("completion_tokens")
                                 or usage.get("candidatesTokenCount") or usage.get("eval_count") or 0),
        }


def _workers_ai_answer(data: dict[str, Any]) -> tuple[str, str | None]:
    """Return a Workers AI answer (REST ``result`` envelope or a direct binding reply)."""
    result = data["result"] if isinstance(data.get("result"), dict) else data
    if "choices" in result:
        for choice in result.get("choices") or []:
            message = choice.get("message") or {}
            # JSON-schema output can arrive already parsed.
            if isinstance(message.get("content"), dict):
                message["content"] = json.dumps(message["content"])
        return _openai_answer(result)
    response = result.get("response")
    text = json.dumps(response) if isinstance(response, dict) else str(response or "")
    return text, _cut_off_kind(text, False, False)


class CameraNotAllowedError(RuntimeError):
    """The vision allowlist excludes the requested camera."""


TRANSIENT_HTTP_STATUSES = frozenset({429, 503})
_HTTP_RETRY_ATTEMPTS = 2
_HTTP_RETRY_BASE_S = 0.4
_HTTP_RETRY_MAX_AFTER_S = 3.0


def _retry_delay_s(
    resp: aiohttp.ClientResponse, attempt: int, base_s: float, max_after_s: float
) -> float:
    headers = getattr(resp, "headers", None)
    raw = headers.get("Retry-After") if headers else None
    if raw is not None:
        try:
            parsed = float(str(raw).strip())
        except ValueError:
            parsed = math.nan
        if math.isfinite(parsed) and parsed >= 0:
            return min(parsed, max_after_s)
    return base_s * (2**attempt) + random.uniform(0.0, base_s * 0.5)


async def post_with_retry(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None,
    *,
    retry_statuses: Collection[int] = (),
    max_status_retries: int = _HTTP_RETRY_ATTEMPTS,
    backoff_base_s: float = _HTTP_RETRY_BASE_S,
    max_retry_after_s: float = _HTTP_RETRY_MAX_AFTER_S,
) -> aiohttp.ClientResponse:
    """Send a JSON POST, retrying once on dropped connections and with backoff on transient statuses."""
    retried_disconnect = False
    status_attempt = 0
    while True:
        try:
            resp = await session.post(url, json=payload, headers=headers)
        except aiohttp.ClientConnectorError:
            raise
        except (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError) as exc:
            if retried_disconnect:
                raise
            retried_disconnect = True
            # aiohttp error messages can include the full URL or partial response headers.
            error = type(exc).__name__
            if isinstance(exc, aiohttp.ClientOSError) and exc.errno is not None:
                error += f": {os.strerror(exc.errno)}"
            LOG.warning("Transient POST failure for %s (attempt 1/2): %s", urlsplit(url).path, error)
            continue
        if resp.status not in retry_statuses or status_attempt >= max_status_retries:
            return resp
        delay = _retry_delay_s(resp, status_attempt, backoff_base_s, max_retry_after_s)
        release = getattr(resp, "release", None)
        if release is not None:
            release()
        status_attempt += 1
        LOG.warning(
            "Transient HTTP %d for %s (attempt %d/%d); retrying in %.2fs",
            resp.status,
            urlsplit(url).path,
            status_attempt,
            max_status_retries + 1,
            delay,
        )
        await asyncio.sleep(delay)


class VisionClient:
    """Async VLM client: Ollama, OpenAI-compatible and Anthropic APIs, or a host transport.

    ``transport`` serves every other provider name, such as a built-in local model.
    """

    def __init__(
        self,
        config: VisionConfig,
        *,
        transport: VisionTransport | None = None,
        user_agent: str = ENGINE_VERSION,
    ) -> None:
        self.config = config
        self.local = transport
        self.user_agent = user_agent
        self.auth_error: str | None = None
        self._api_key = ""
        if self.enabled and config.provider.lower() in _API_KEY_PROVIDERS:
            self._api_key = config.resolved_api_key()
        self._session: aiohttp.ClientSession | None = None
        # Request changes each model's OpenAI-compatible server asked for, per response_format
        # sent (see _OPENAI_FIXES): a server can reject the event schema but accept the summary one.
        self._openai_fixes: dict[tuple[str, str], set[str]] = {}
        self._openai_last_url: str | None = None
        # A retry that reached the backend confirms it accepts the larger budget.
        self._reasoning_model: str | None = None

    @property
    def enabled(self) -> bool:
        return self.config.captions_enabled

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self._session = aiohttp.ClientSession(
                timeout=timeout,
                headers={"User-Agent": self.user_agent},
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
        if (close := getattr(self.local, "close", None)) is not None:
            close()

    def begin_shutdown(self) -> None:
        """Tell a built-in model load in its worker thread to stop at its next stage."""
        if (begin_shutdown := getattr(self.local, "begin_shutdown", None)) is not None:
            begin_shutdown()

    async def prepare(self) -> None:
        """Download and load the built-in model ahead of the first caption (no-op for remote providers)."""
        if (prepare := getattr(self.local, "prepare", None)) is not None:
            await prepare()

    @property
    def ready(self) -> bool:
        return self.enabled and not self.auth_error and getattr(self.local, "state", "ready") == "ready"

    @property
    def last_error(self) -> str | None:
        return self.auth_error or getattr(self.local, "last_error", None)

    async def describe(
        self,
        images: list[bytes],
        *,
        camera_id: str | None = None,
        frame_offsets_s: list[float] | None = None,
        hint: str = "",
        summary_only: bool = False,
        people: list[str] | None = None,
        vehicles: list[str] | None = None,
        focus_objects: list[str] | None = None,
        detail_regions: dict[int, tuple[float, float, float, float]] | None = None,
        detail_size: int = DETAIL_SIZE,
        detail_padding: float = DETAIL_PADDING,
        single_animal: bool = False,
        mode: str | None = None,
        redact_pii: bool = False,
        language: str | None = None,
        frame_layout: str | None = None,
    ) -> VisionResult:
        """Send 1..N JPEG frames to the configured VLM and return structured VisionResult.

        ``people`` lists verified person identities. ``vehicles`` lists vehicle labels,
        including plate reads. The prompt permits personal names only from ``people``.

        ``mode`` (one of PERCEPTION_MODES) adds the grounding rules and fields: a headline, empty and
        static scene checks and carrier precision. ``live_fast`` also needs ``summary_only``;
        ``vehicle_delta`` compares the given frames for vehicle movement, carrier and type. Without
        a mode the prompts stay as they were. ``redact_pii`` asks the model not to transcribe
        plates, phone numbers or other private identifiers. ``language`` and ``frame_layout``
        override vision.language and vision.frame_layout for this call.
        """
        if mode is not None and mode not in PERCEPTION_MODES:
            raise ValueError(f"mode must be one of {PERCEPTION_MODES} (got {mode!r})")
        if not self.enabled:
            raise RuntimeError("Vision provider is disabled")
        if not images:
            raise ValueError("At least one image is required")
        if not self.config.allows_camera(camera_id):
            raise CameraNotAllowedError(f"Camera {camera_id!r} is not allowed for vision")

        max_side = min(640, self.config.max_image_side) if summary_only else self.config.max_image_side
        max_frames = 1 if summary_only else self.config.max_frames
        # live_fast adds a headline, subjects and animal evidence to the summary answer.
        summary_tokens = 200 if mode == "live_fast" else 100
        max_tokens = min(summary_tokens, self.config.max_tokens) if summary_only else self.config.max_tokens
        selected = images[:max_frames]
        layout = (
            "separate"
            if summary_only
            else normalize_frame_layout(frame_layout or getattr(self.config, "frame_layout", "separate"))
        )

        n_frames = len(selected)
        animal_focus = mode is not None and "animal" in {str(k).strip().lower() for k in focus_objects or ()}
        if summary_only:
            prepared = [prepare_image_jpeg(selected[0], max_side=max_side)]
            if mode == "live_fast":
                system_prompt, schema = _LIVE_SYSTEM_PROMPT, _LIVE_JSON_SCHEMA
                if animal_focus:
                    system_prompt, schema = f"{system_prompt}\n{_ANIMAL_FIELDS_RULE}", _LIVE_ANIMAL_SCHEMA
            else:
                system_prompt, schema = _SUMMARY_SYSTEM_PROMPT, _SUMMARY_JSON_SCHEMA
            user_prompt = "Describe this security camera frame in one concise sentence."
        else:
            system_prompt = self.config.custom_prompt.strip() or DEFAULT_SYSTEM_PROMPT
            if mode is not None:
                system_prompt += f"\n{_SCENE_RULES}"
            schema = _EVENT_SCHEMA if mode is not None else _JSON_SCHEMA
            if animal_focus:
                system_prompt += f"\n{_ANIMAL_FIELDS_RULE}"
                schema = _EVENT_ANIMAL_EVIDENCE_SCHEMA
            has_offsets = bool(frame_offsets_s and len(frame_offsets_s) >= n_frames)

            def _offset_labels(prefix: str) -> str:
                assert frame_offsets_s is not None
                base_t = frame_offsets_s[0]
                return ", ".join(
                    f"{prefix}{idx + 1} at t={'0.0s' if idx == 0 else f'+{max(0.0, offset - base_t):.1f}s'}"
                    for idx, offset in enumerate(frame_offsets_s[:n_frames])
                )

            indices = [i for i in range(n_frames) if detail_regions and i in detail_regions]
            if mode == "vehicle_delta":
                prepared = [prepare_image_jpeg(img, max_side=max_side) for img in selected]
                user_prompt = _VEHICLE_DELTA_PROMPT.format(n=n_frames)
                if has_offsets:
                    user_prompt += f" Frames: {_offset_labels('F')}."
            elif indices and detail_regions:
                # One context view plus at most two close-ups, all in the same inference.
                chosen = sorted({indices[0], indices[-1]})[:max(1, max_frames - 1)]
                details = [
                    _detail_crop(selected[i], detail_regions[i], max_side, size=detail_size, padding=detail_padding)
                    for i in chosen
                ]
                labels = [f"F{i + 1}" for i in range(n_frames)]
                zooms = [f"Zoom F{i + 1}" for i in chosen]
                width = min(448, max_side)
                if layout == "strip" or max_frames == 1:
                    prepared = [make_frame_strip(selected + details, tile_width=width, labels=labels + zooms)]
                elif layout == "hybrid":
                    prepared = [
                        make_frame_strip(selected, tile_width=width),
                        make_frame_strip(details, tile_width=width, labels=zooms),
                    ]
                else:
                    prepared = [make_frame_strip(selected, tile_width=width), *details]
                timing = _offset_labels("F") if has_offsets else ", ".join(labels)
                user_prompt = (
                    f"Chronological wide views ({timing}), then close-ups in order: {', '.join(zooms)}. "
                    "Each zoom repeats part of its matching frame. Count subjects in the wide views only. "
                    "Use close-ups for distinguishing features."
                )
                if single_animal:
                    schema = _EVENT_ANIMAL_SCHEMA if mode is not None else _ANIMAL_SCHEMA
                    user_prompt += _ANIMAL_PROMPT
            elif n_frames >= 2 and layout == "strip":
                prepared = [make_frame_strip(selected, tile_width=min(512, max_side))]
                if has_offsets:
                    user_prompt = (
                        f"This horizontal strip shows {n_frames} chronological frames left-to-right "
                        f"({_offset_labels('F')}). Compare subject movement across panels and return "
                        "compact single-line JSON."
                    )
                else:
                    user_prompt = (
                        f"This horizontal strip shows {n_frames} chronological frames left-to-right "
                        f"(F1 to F{n_frames}, earliest to latest). Compare subject movement across "
                        "panels and return compact single-line JSON."
                    )
            elif n_frames >= 2 and layout == "hybrid":
                mid_idx = n_frames // 2
                prepared = [
                    make_frame_strip(selected, tile_width=min(448, max_side)),
                    prepare_image_jpeg(selected[mid_idx], max_side=max_side),
                ]
                if has_offsets:
                    user_prompt = (
                        f"Image 1 is a horizontal strip of {n_frames} chronological frames "
                        f"({_offset_labels('F')}) showing motion. Image 2 is the high-resolution "
                        f"keyframe (F{mid_idx + 1}) for fine detail. Compare movement across the "
                        "strip, read details from the keyframe, and return compact single-line JSON."
                    )
                else:
                    user_prompt = (
                        f"Image 1 is a horizontal strip of {n_frames} chronological frames "
                        f"(F1 to F{n_frames}, earliest to latest) showing motion. Image 2 is the "
                        f"high-resolution keyframe (F{mid_idx + 1}) for fine detail. Compare "
                        "movement across the strip, read details from the keyframe, and return "
                        "compact single-line JSON."
                    )
            else:
                prepared = [prepare_image_jpeg(img, max_side=max_side) for img in selected]
                if len(prepared) > 1:
                    if has_offsets:
                        user_prompt = (
                            f"These {len(prepared)} images are chronological frames from a security camera clip "
                            f"({_offset_labels('Frame ')}). Compare subject movement across frames and return the JSON object."
                        )
                    else:
                        user_prompt = (
                            f"These {len(prepared)} images are chronological frames from a security camera clip "
                            "(earliest to latest). Compare subject movement across frames and return the JSON object."
                        )
                else:
                    user_prompt = "Analyze this security camera event and return the JSON object."
        if redact_pii:
            system_prompt += f"\n{IDENTIFIER_GUARD}"
        if language is None:
            language = self.config.localized_description_language
        else:
            language = caption_language(language)
        if language:
            values = "description and headline values" if mode is not None else "description value"
            system_prompt += f"\nWrite the {values} in {language}."
            if not summary_only:
                system_prompt += (
                    " Keep JSON keys, tags, subjects, animals, vehicle_interaction, "
                    "and attribute values in lowercase English."
                )
        people_line = build_people_line(people)
        if people_line:
            user_prompt += f"\n{people_line}"
        vehicles_line = build_vehicles_line(vehicles)
        if vehicles_line:
            user_prompt += f"\n{vehicles_line}"
        focus_line = build_focus_line(focus_objects, grounded=mode is not None)
        if focus_line:
            user_prompt += f"\n{focus_line}"
        if mode is not None and focus_objects and "vehicle" not in {str(k).strip().lower() for k in focus_objects}:
            user_prompt += f"\n{STATIC_VEHICLE_RULE}"
        if hint.strip():
            user_prompt += f"\nContext: {hint.strip()}"
        if language and not summary_only:
            user_prompt += (
                f"\nFirst describe the scene in one natural sentence in {language} for the viewer. "
                'Put that sentence in "description". Then switch to lowercase English '
                'for the search metadata, including "tags".'
            )

        raw_text = await self._generate(system_prompt, user_prompt, prepared, schema, max_tokens)
        result = parse_vision_output(
            raw_text, description_is_english=not language
        )
        return _bound_frame_refs(result, n_frames)

    @property
    def json_ready(self) -> bool:
        provider = self.config.provider.lower()
        if not self.enabled or self.local is not None:
            return False
        if provider in {"openai", "anthropic", "gemini"} and not self._api_key:
            return False
        if provider == "workers-ai" and self.config.base_url.rstrip("/") == DEFAULT_OLLAMA_URL:
            return False
        return bool(self.config.base_url) and provider in _API_KEY_PROVIDERS | {"ollama"}

    async def generate_json(
        self, prompt: str, images: list[bytes], *, system_prompt: str,
        schema: dict[str, Any] | None, schema_name: str, max_tokens: int, temperature: float,
    ) -> dict[str, Any]:
        request = _JsonRequest(temperature, schema_name)
        instruction = "Return only valid JSON."
        if schema is not None:
            instruction += " Follow this JSON schema: " + json.dumps(schema, allow_nan=False)
        raw = await self._generate(
            f"{system_prompt}\n{instruction}".strip(), prompt, images,
            schema, max_tokens, request,
        )
        try:
            data = json.loads(raw.strip())
        except json.JSONDecodeError:
            data = json.loads(_strip_think_and_fences(raw))
        # json.loads also accepts NaN, Infinity and out-of-range exponents.
        json.dumps(data, allow_nan=False)
        return {"data": data, "model": self.config.model, "provider": self.config.provider.lower(),
                "usage": request.usage}

    async def _generate(
        self, system_prompt: str, user_prompt: str, prepared: list[bytes],
        schema: dict[str, Any] | None, max_tokens: int, request: _JsonRequest | None = None,
    ) -> str:
        provider = self.config.provider.lower()
        if self.local is not None and provider not in {"ollama", "openai", "openai-compatible", "anthropic"}:
            return await self.local.generate(
                system_prompt, user_prompt, prepared, schema=schema, max_tokens=max_tokens
            )

        providers = {
            "ollama": self._call_ollama,
            "openai": self._call_openai,
            "openai-compatible": self._call_openai,
            "anthropic": self._call_anthropic,
            "gemini": self._call_gemini,
            "workers-ai": self._call_workers_ai,
        }
        if provider not in providers:
            raise ValueError(f"Unsupported vision provider: {self.config.provider!r}")
        options: dict[str, Any] = {"max_tokens": max_tokens}
        if provider != "anthropic":
            options["schema"] = schema
        if request:
            options["request"] = request
        images = [base64.b64encode(img).decode("ascii") for img in prepared]
        return await providers[provider](system_prompt, user_prompt, images, **options)

    async def _call_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
        b64_images: list[str],
        *,
        schema: dict[str, Any] | None = _JSON_SCHEMA,
        max_tokens: int | None = None,
        request: _JsonRequest | None = None,
    ) -> str:
        base = self.config.base_url.rstrip("/")
        url = f"{base}/chat" if base.endswith("/api") else f"{base}/api/chat"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt, "images": b64_images},
            ],
            "format": schema if schema is not None else "json",
            "stream": False,
            "think": False,
            "keep_alive": self.config.keep_alive,
            "options": {
                "temperature": request.temperature if request else 0,
                "num_ctx": self.config.num_ctx,
            },
        }
        async def send(budget: int) -> dict[str, Any]:
            payload["options"]["num_predict"] = budget
            return await self._post_json("Ollama", url, payload)

        return await self._complete(send, _ollama_answer, max_tokens or self.config.max_tokens, request)

    async def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        b64_images: list[str],
        *,
        schema: dict[str, Any] | None = _JSON_SCHEMA,
        max_tokens: int | None = None,
        request: _JsonRequest | None = None,
    ) -> str:
        url, fallback_url = _openai_chat_urls(self.config.base_url)
        text: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        images: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            for b64 in b64_images
        ]
        content = images + text if self.config.multimodal_content_order == "image-first" else text + images

        response_format: dict[str, Any] | None = None
        if self.config.structured_output == "json_object" and not request:
            response_format = {"type": "json_object"}
        elif schema is not None and (request or self.config.structured_output == "json_schema"):
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": request.schema_name if request else "keystone_caption", "schema": schema},
            }

        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload: dict[str, Any] = {
            "temperature": 0,
            "response_format": response_format,
            **self.config.extra_body,
            **({"temperature": request.temperature, "response_format": response_format} if request else {}),
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        payload.pop("stream", None)
        if payload["response_format"] is None:
            payload.pop("response_format")
        fix_key = None if request else (self.config.model, json.dumps(payload.get("response_format"), sort_keys=True))

        async def send(budget: int) -> dict[str, Any]:
            payload["max_tokens"] = budget
            for fix in self._openai_fixes.get(fix_key, ()):
                _OPENAI_FIXES[fix][1](payload)
            return await self._post_openai(url, payload, headers, fix_key, fallback_url=fallback_url)

        return await self._complete(send, _openai_answer, max_tokens or self.config.max_tokens, request)

    async def _complete(
        self,
        send: Callable[[int], Awaitable[dict[str, Any]]],
        decode: Callable[[dict[str, Any]], tuple[str, str | None]],
        max_tokens: int,
        request: _JsonRequest | None = None,
    ) -> str:
        """Send with ``max_tokens`` and return the answer, retrying once with
        vision.reasoning_max_tokens when the model spent the budget on reasoning."""
        if request:
            # The caller's explicit budget takes precedence over caption retries.
            data = await send(max_tokens)
            request.record(data)
            text, _ = decode(data)
            return text
        reasoning_budget = self.config.reasoning_max_tokens
        if self.config.reasoning_first or self._reasoning_model == self.config.model:
            max_tokens = max(max_tokens, reasoning_budget)
        text, cut_off = decode(await send(max_tokens))
        if cut_off == "reasoning" and max_tokens < reasoning_budget:
            LOG.warning(
                "Vision model %s spent max_tokens=%d on reasoning; retrying with %d",
                self.config.model,
                max_tokens,
                reasoning_budget,
            )
            max_tokens = reasoning_budget
            text, cut_off = decode(await send(max_tokens))
            self._reasoning_model = self.config.model
        if cut_off == "reasoning":
            raise RuntimeError(
                f"Vision model {self.config.model} spent its max_tokens={max_tokens} budget on "
                "reasoning before finishing its answer; raise vision.reasoning_max_tokens, "
                "turn reasoning off for the model, or use a non-reasoning model"
            )
        if cut_off:
            raise RuntimeError(
                f"Vision model {self.config.model} spent its max_tokens={max_tokens} budget "
                "before finishing its answer; raise vision.max_tokens"
            )
        return text

    def _check_auth(self, label: str, status: int) -> None:
        if status in {401, 403}:
            # Some providers echo the rejected credential in the response body.
            hint = "check backend permissions" if label == "Ollama" else "check vision.api_key and backend permissions"
            self.auth_error = f"{label} HTTP {status}: {hint}"
            raise RuntimeError(self.auth_error)
        if status == 200:
            self.auth_error = None

    async def _post_json(
        self,
        label: str,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        *,
        retry_statuses: Collection[int] = (),
    ) -> dict[str, Any]:
        session = await self._get_session()
        async with await post_with_retry(
            session, url, payload, headers, retry_statuses=retry_statuses
        ) as resp:
            self._check_auth(label, resp.status)
            if resp.status != 200:
                body = (await resp.text())[:300]
                raise RuntimeError(f"{label} HTTP {resp.status}: {body}")
            return await resp.json()

    async def _post_openai(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        fix_key: tuple[str, str] | None,
        *,
        fallback_url: str | None,
    ) -> dict[str, Any]:
        session = await self._get_session()
        if fallback_url is not None and fallback_url == self._openai_last_url:
            url, fallback_url = fallback_url, url
        first_404: str | None = None
        fixes: list[str] = []
        while True:
            async with await post_with_retry(session, url, payload, headers) as resp:
                self._check_auth("OpenAI-compatible", resp.status)
                if resp.status == 200:
                    data = await resp.json()
                    self._openai_last_url = url
                    if fix_key is not None:
                        self._openai_fixes.setdefault(fix_key, set()).update(fixes)
                    return data
                body = await resp.text()
                if resp.status == 404:
                    if fallback_url is not None:
                        first_404 = body
                        url, fallback_url = fallback_url, None
                        continue
                    if first_404 is not None:
                        body = first_404
                fix = _openai_fix(body, payload) if resp.status in {400, 422} else None
                if fix is None:
                    raise RuntimeError(f"OpenAI-compatible HTTP {resp.status}: {body[:300]}")

                log_text, apply_fix = _OPENAI_FIXES[fix]
                apply_fix(payload)
                fixes.append(fix)
                LOG.warning("OpenAI-compatible HTTP %d; retrying %s", resp.status, log_text)

    def _provider_base_url(self, default: str | None) -> str:
        """vision.base_url, or ``default`` when it still holds the Ollama default."""
        base = self.config.base_url.rstrip("/")
        if base in {"", DEFAULT_OLLAMA_URL}:
            if default is None:
                raise ValueError(
                    f"vision.base_url must be set for provider {self.config.provider!r}"
                )
            return default
        return base

    async def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        b64_images: list[str],
        *,
        schema: dict[str, Any] | None,
        max_tokens: int,
        request: _JsonRequest | None = None,
    ) -> str:
        base = self._provider_base_url(GEMINI_BASE_URL)
        url = f"{base}/models/{quote(self.config.model, safe='')}:generateContent"
        generation: dict[str, Any] = {"temperature": request.temperature if request else 0}
        if request or self.config.structured_output != "none":
            generation["responseMimeType"] = "application/json"
            if schema is not None:
                generation["responseJsonSchema"] = schema
        payload: dict[str, Any] = {
            **self.config.extra_body,
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{
                "role": "user",
                "parts": [
                    {"text": user_prompt},
                    *({"inlineData": {"mimeType": "image/jpeg", "data": b64}} for b64 in b64_images),
                ],
            }],
            "generationConfig": generation,
        }
        headers = {"x-goog-api-key": self._api_key}

        async def send(budget: int) -> dict[str, Any]:
            generation["maxOutputTokens"] = budget
            return await self._post_json(
                "Gemini", url, payload, headers, retry_statuses=TRANSIENT_HTTP_STATUSES
            )

        return await self._complete(send, _gemini_answer, max_tokens, request)

    async def _call_workers_ai(
        self,
        system_prompt: str,
        user_prompt: str,
        b64_images: list[str],
        *,
        schema: dict[str, Any] | None,
        max_tokens: int,
        request: _JsonRequest | None = None,
    ) -> str:
        """Cloudflare Workers AI chat over REST (or a proxy), as one user message like the binding."""
        url = f"{self._provider_base_url(None)}/{self.config.model}"
        gemma = "gemma" in self.config.model.lower()
        payload: dict[str, Any] = {
            "temperature": 0,
            **self.config.extra_body,
            **({"temperature": request.temperature} if request else {}),
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": f"{system_prompt}\n{user_prompt}"},
                    *(
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                        for b64 in b64_images
                    ),
                ],
            }],
        }
        if schema is not None and (request or self.config.structured_output != "none"):
            payload["response_format"] = (
                {"type": "json_schema", "json_schema": sanitize_json_schema(schema)}
                if gemma else {"type": "json_object"}
            )
        if gemma:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else None

        async def send(budget: int) -> dict[str, Any]:
            payload["max_tokens"] = budget
            return await self._post_json(
                "Workers AI", url, payload, headers, retry_statuses=TRANSIENT_HTTP_STATUSES
            )

        return await self._complete(send, _workers_ai_answer, max_tokens, request)

    async def _call_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        b64_images: list[str],
        *,
        max_tokens: int | None = None,
        request: _JsonRequest | None = None,
    ) -> str:
        base = self.config.base_url.rstrip("/")
        url = f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"
        content: list[dict[str, Any]] = []
        for b64 in b64_images:
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                }
            )
        content.append({"type": "text", "text": user_prompt})
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": self.config.model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": content}],
        }

        if request:
            payload["temperature"] = request.temperature

        async def send(budget: int) -> dict[str, Any]:
            payload["max_tokens"] = budget
            return await self._post_json("Anthropic", url, payload, headers)

        return await self._complete(send, _anthropic_answer, max_tokens or self.config.max_tokens, request)
