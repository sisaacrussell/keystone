"""Protect 5,375-tag RAM vocabulary loader, longest-match n-gram mapper, and fallback helpers."""

from __future__ import annotations

from importlib import resources
from typing import Any

from keystone_perception.taxonomy import (
    CARRIER_SEARCH_WORDS,
    OBJECT_FILTER_WORDS,
    singular_candidates,
)
from keystone_perception.text_utils import tokenize_words
from PIL import ImageColor

# These attributes hold one label each. Mining them word by word turns a value
# like "not a Ford" or "kein Ford" into a confident ford tag.
_ATOMIC_ATTRIBUTE_KEYS = frozenset(
    {"vehicle_make", "vehicle_type", "vehicle_color", "carrier"}
)

# Minimal spelling/canonical normalizations — EVERY target tag MUST exist in Protect's ram_tags.txt.
_CANONICAL_NORMALIZATIONS: dict[str, list[str]] = {
    "grey": ["gray"],
    "silver": ["silver", "gray"],
    "pickup": ["truck"],
    "pick-up": ["truck"],
    "pickup truck": ["truck"],
    "van": ["van", "vehicle"],
    "delivery": ["deliver"],
    "delivery van": ["deliver", "van"],
    "delivery truck": ["deliver", "truck"],
    "delivery driver": ["deliver", "driver", "person"],
    "mail carrier": ["deliver", "mailbox", "person"],
    "parcel": ["package", "box"],
    "cardboard box": ["cardboard box", "box", "package"],
    "shipping box": ["cardboard box", "box", "package"],
    "bicycle": ["bicycle"],
    "bike": ["bicycle"],
    "motorbike": ["motorcycle"],
    "suv": ["suv", "car", "vehicle"],
    "sedan": ["sedan", "car", "vehicle"],
    "coupe": ["car", "vehicle"],
    "hatchback": ["car", "vehicle"],
    "minivan": ["van", "vehicle"],
    "tesla": ["tesla", "car", "vehicle"],
    "mercedes": ["benz"],
    "mercedes benz": ["benz"],
    "man": ["man", "person"],
    "woman": ["woman", "person"],
    "child": ["child", "person"],
    "kid": ["child", "person"],
    "boy": ["boy", "person"],
    "girl": ["girl", "person"],
    "hoodie": ["hoodie", "sweatshirt"],
    "sneakers": ["shoe"],
    "backpack": ["backpack", "bag"],
    "handbag": ["handbag", "bag"],
    "dog": ["dog", "animal"],
    "cat": ["cat", "animal"],
    "deer": ["deer", "animal"],
    "bird": ["bird", "animal"],
    "raccoon": ["raccoon", "animal"],
    "coyote": ["coyote", "animal"],
    "squirrel": ["squirrel", "animal"],
    "chicken": ["chicken", "bird", "animal"],
}

# Domain-specific security search expansions for ambiguous/non-visual concepts (e.g. carrier
# brands or "predator" which in general English collides with the sci-fi movie). Kept strictly
# out of observed event tags, and every target is validated against Protect's ram_tags.txt.
_DOMAIN_SEARCH_EXPANSIONS: dict[str, list[str]] = {
    **{word: ["truck", "van", "deliver", "box", "package"] for word in CARRIER_SEARCH_WORDS},
    "predator": ["coyote", "fox", "owl", "eagle", "raccoon", "wolf", "bear", "snake"],
    **{word: ["chicken", "hen", "bird"] for word in ("chicken", "chickens", "rooster")},
    "hawk": ["eagle", "falcon", "bird"],
    "bobcat": ["animal"],
    "skunk": ["animal"],
    "opossum": ["animal"],
    "semi": ["truck", "vehicle"],
    "ev": ["car", "vehicle"],
    "jacket": ["jacket", "coat"],
    "hat": ["hat", "cap"],
}

# Stopwords we never want to map into noisy RAM tags from free-form sentences.
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "into", "is", "it", "its", "near", "of", "on", "or", "out", "over", "the",
    "there", "this", "that", "to", "under", "up", "very", "was", "with", "walking",
    "driving", "parked", "standing", "sitting", "moving", "passing", "leaving",
    "entering", "arriving", "visible", "shown", "image", "frame", "scene", "view",
    "camera", "front", "back", "side", "left", "right", "top", "bottom", "one", "two",
    "wearing", "carrying", "holding", "pulling", "today", "yesterday", "last", "past",
    "hour", "hours", "night", "morning", "afternoon", "evening", "tonight", "minute",
})


class RamTagVocabulary:
    """Canonical Protect ramTags matcher (5,375 enabled tags)."""

    def __init__(self, tags: set[str] | None = None) -> None:
        if tags is None:
            data_file = resources.files("keystone.data").joinpath("ram_tags.txt")
            raw = data_file.read_text(encoding="utf-8")
            self.tags: frozenset[str] = frozenset(
                line.strip().lower() for line in raw.splitlines() if line.strip()
            )
        else:
            self.tags = frozenset(t.strip().lower() for t in tags if t.strip())
        self.max_ngram = max((len(t.split()) for t in self.tags), default=1)
        self.max_ngram = min(self.max_ngram, 4)
        # Protect labels visual objects in multiple colors (e.g. "black glove").
        self.colorable_labels = frozenset(
            noun for color, _, noun in (tag.partition(" ") for tag in self.tags)
            if noun and color in ImageColor.colormap
        )

    def recognizes_label(self, label: str) -> bool:
        """Match a complete normalized label or known alias, without mining individual words."""
        return (
            label in self.tags or label.replace("-", " ") in self.tags
            or any(tag in self.tags for tag in _CANONICAL_NORMALIZATIONS.get(label, ()))
        )

    def _exact_matches(self, phrase: str) -> list[str]:
        found: list[str] = []
        if phrase in self.tags:
            found.append(phrase)
        for syn in _CANONICAL_NORMALIZATIONS.get(phrase, []):
            if syn in self.tags and syn not in found:
                found.append(syn)
        return found

    def resolve_single(self, raw: str, *, whole_label: bool = False) -> list[str]:
        """Map one candidate tag/phrase to 0..N canonical Protect ramTag names.

        With whole_label, only the complete label (or its singular) counts.
        The word mining below stays for free-form tags and non-atomic attributes.
        """
        cleaned = " ".join(tokenize_words(raw))
        if not cleaned or cleaned in _STOPWORDS:
            return []

        if found := self._exact_matches(cleaned):
            return found

        for variant in singular_candidates(cleaned):
            if variant in self.tags and variant not in found:
                found.append(variant)
        if found:
            return found

        if whole_label:
            joined = cleaned.replace(" ", "")
            if joined in self.tags:
                return [joined]
            tokens = cleaned.split()
            # Two non-stopword tag tokens can name one label, as in "navy blue" or "light grey".
            if len(tokens) == 2 and all(tok not in _STOPWORDS for tok in tokens):
                pair = [self._exact_matches(tok) for tok in tokens]
                if all(pair):
                    return list(dict.fromkeys(tag for tags in pair for tag in tags))
            return []

        tokens = cleaned.split()
        if len(tokens) > 1:
            # Longest-match n-grams (up to 4 words, e.g. "black leather jacket") first.
            max_n = min(self.max_ngram, len(tokens))
            for n in range(max_n, 1, -1):
                for i in range(len(tokens) - n + 1):
                    gram = " ".join(tokens[i : i + n])
                    if gram in self.tags and gram not in found:
                        found.append(gram)
            for tok in tokens:
                if tok in _STOPWORDS or len(tok) < 2:
                    continue
                for variant in singular_candidates(tok):
                    if variant in self.tags and variant not in found:
                        found.append(variant)
                        break
                for syn in _CANONICAL_NORMALIZATIONS.get(tok, []):
                    if syn in self.tags and syn not in found:
                        found.append(syn)
        return found

    def map_event_tags(
        self,
        *,
        candidate_tags: list[str] | None = None,
        attributes: dict[str, Any] | None = None,
        description: str = "",
        object_class: str | None = None,
        max_tags: int = 20,
        exclude_tags: tuple[str, ...] = (),
        mine_description: bool = True,
    ) -> list[dict[str, Any]]:
        """Build Protect-compatible ``[{tag, confScore}, ...]`` list validated against ramTags."""
        scored: dict[str, float] = {}

        def add(tag: str, score: float) -> None:
            if tag in self.tags and tag not in exclude_tags:
                prev = scored.get(tag, 0.0)
                if score > prev:
                    scored[tag] = round(score, 4)

        if object_class:
            for resolved in self.resolve_single(object_class):
                add(resolved, 0.99)

        if isinstance(attributes, dict):
            for key, val in attributes.items():
                whole_label = key in _ATOMIC_ATTRIBUTE_KEYS
                if isinstance(val, str) and val.strip():
                    for resolved in self.resolve_single(val, whole_label=whole_label):
                        add(resolved, 0.96)
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, str) and item.strip():
                            for resolved in self.resolve_single(item, whole_label=whole_label):
                                add(resolved, 0.94)

        for raw_tag in candidate_tags or []:
            if isinstance(raw_tag, str) and raw_tag.strip():
                for resolved in self.resolve_single(raw_tag):
                    add(resolved, 0.92)

        if mine_description and description:
            tokens = tokenize_words(description)
            max_n = min(self.max_ngram, len(tokens))
            for n in range(max_n, 1, -1):
                for i in range(len(tokens) - n + 1):
                    gram = " ".join(tokens[i : i + n])
                    if gram in self.tags:
                        add(gram, 0.87 if n >= 3 else 0.85)
            for tok in tokens:
                if tok in _STOPWORDS or len(tok) < 3:
                    continue
                for variant in singular_candidates(tok):
                    if variant in self.tags:
                        add(variant, 0.82)
                        break

        ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:max_tags]
        return [{"tag": tag, "confScore": score} for tag, score in ranked]

    def vehicle_tags(self, nickname: str) -> list[str]:
        """Extract vehicle descriptors from a household name such as Smith's Truck."""
        tags = self.resolve_single("vehicle")
        for token in tokenize_words(nickname):
            if token in OBJECT_FILTER_WORDS["vehicle"]:
                tags.extend(self._query_tags(token))
        return list(dict.fromkeys(tags))

    def _query_tags(self, word: str) -> list[str]:
        tags = self.resolve_single(word)
        for variant in singular_candidates(word):
            tags.extend(tag for tag in _DOMAIN_SEARCH_EXPANSIONS.get(variant, []) if tag in self.tags)
        return list(dict.fromkeys(tags))

    def domain_expansion(self, phrase: str) -> list[str]:
        """Return validated domain-specific tags for ambiguous home-security terms."""
        cleaned = " ".join(tokenize_words(phrase))
        if not cleaned:
            return []
        tags: list[str] = []
        for variant in singular_candidates(cleaned):
            for tag in _DOMAIN_SEARCH_EXPANSIONS.get(variant, []):
                if tag in self.tags and tag not in tags:
                    tags.append(tag)
        return tags

    def match_exact_ngrams(self, query: str, *, max_entries: int = 8) -> list[dict[str, Any]]:
        """Greedy longest-match (4->1 word) lookup strictly against Protect's 5,375 ramTags."""
        tokens = tokenize_words(query or "")
        results: list[dict[str, Any]] = []
        seen_words: set[str] = set()
        i = 0
        while i < len(tokens) and len(results) < max_entries:
            matched_len = 0
            max_n = min(self.max_ngram, len(tokens) - i)
            for n in range(max_n, 1, -1):
                gram = " ".join(tokens[i : i + n])
                if gram in self.tags and gram not in seen_words:
                    seen_words.add(gram)
                    phrase_tags = [gram]
                    # Also include shorter valid sub-tags (e.g. "black leather jacket" -> "leather jacket", "jacket")
                    for sub_n in range(n - 1, 0, -1):
                        for j in range(n - sub_n + 1):
                            sub = " ".join(tokens[i + j : i + j + sub_n])
                            if sub not in _STOPWORDS and sub in self.tags and sub not in phrase_tags:
                                phrase_tags.append(sub)
                    results.append({"matchedWord": gram, "tags": phrase_tags})
                    matched_len = n
                    break
            if matched_len:
                i += matched_len
                continue

            tok = tokens[i]
            if tok not in _STOPWORDS and tok not in seen_words and len(tok) >= 2:
                matched = [v for v in singular_candidates(tok) if v in self.tags]
                if not matched:
                    matched = [
                        s
                        for s in _CANONICAL_NORMALIZATIONS.get(tok, [])
                        if s in self.tags
                    ]
                if matched:
                    seen_words.add(tok)
                    results.append({"matchedWord": tok, "tags": list(dict.fromkeys(matched))})
            i += 1
        return results[:max_entries]

    def match_query_tags(self, query: str, *, max_entries: int = 8) -> list[dict[str, Any]]:
        """Lexical fallback ``keyTags`` extraction (longest-match n-grams + domain expansions)."""
        tokens = tokenize_words(query or "")
        results: list[dict[str, Any]] = []
        seen_words: set[str] = set()

        i = 0
        while i < len(tokens) and len(results) < max_entries:
            matched_len = 0
            max_n = min(self.max_ngram, len(tokens) - i)
            for n in range(max_n, 1, -1):
                gram = " ".join(tokens[i : i + n])
                if (
                    gram in self.tags
                    or gram in _DOMAIN_SEARCH_EXPANSIONS
                    or gram in _CANONICAL_NORMALIZATIONS
                ) and gram not in seen_words:
                    seen_words.add(gram)
                    phrase_tags = self._query_tags(gram)
                    for sub_n in range(n - 1, 0, -1):
                        for j in range(n - sub_n + 1):
                            sub = " ".join(tokens[i + j : i + j + sub_n])
                            if sub not in _STOPWORDS:
                                for t in self._query_tags(sub):
                                    if t not in phrase_tags:
                                        phrase_tags.append(t)
                    if phrase_tags:
                        results.append({"matchedWord": gram, "tags": phrase_tags})
                    matched_len = n
                    break
            if matched_len:
                i += matched_len
                continue

            tok = tokens[i]
            if tok not in _STOPWORDS and tok not in seen_words and len(tok) >= 2:
                matched = self._query_tags(tok)
                if matched:
                    seen_words.add(tok)
                    results.append({"matchedWord": tok, "tags": matched})
            i += 1
        return results[:max_entries]

    @staticmethod
    def infer_object_types(query: str) -> list[str]:
        """Lexical fallback for Protect objectTypes (person/vehicle/animal/package)."""
        words = {v for w in tokenize_words(query or "") for v in singular_candidates(w)}
        return [
            kind
            for kind, vocab in OBJECT_FILTER_WORDS.items()
            if not words.isdisjoint(vocab)
        ]
