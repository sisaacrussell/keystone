"""Query language profiles and preservation of quoted text and identifiers."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache

from . import de, fr, nl, ru


@dataclass(frozen=True)
class SearchLanguage:
    name: str
    detect_visual: Callable[[str, bool], bool]
    detect_temporal: Callable[[str], bool]
    is_visual_term: Callable[[str], bool]
    has_negation: Callable[[str], bool]
    is_proper_name: Callable[[re.Match[str]], bool]
    temporal_aliases: Callable[[str], Iterator[tuple[int, int, str]]]
    strip_command: Callable[[str], str]
    translate_visual: Callable[[str], str]
    # Extra lowercase words, or elisions ending in an apostrophe, that join a proper name.
    name_joiners: tuple[str, ...] = ()
    # Step past a rejected leading word so a following multiword name stays protected.
    split_leading_name: bool = False


LANGUAGES = {
    "nl": SearchLanguage(
        nl.NAME,
        nl.detect_visual,
        nl.detect_temporal,
        nl.is_visual_term,
        nl.has_negation,
        nl.is_proper_name,
        nl.temporal_aliases,
        nl.strip_command,
        nl.translate_visual,
    ),
    "de": SearchLanguage(
        de.NAME,
        de.detect_visual,
        de.detect_temporal,
        de.is_visual_term,
        de.has_negation,
        de.is_proper_name,
        de.temporal_aliases,
        de.strip_command,
        de.translate_visual,
    ),
    "fr": SearchLanguage(
        fr.NAME,
        fr.detect_visual,
        fr.detect_temporal,
        fr.is_visual_term,
        fr.has_negation,
        fr.is_proper_name,
        fr.temporal_aliases,
        fr.strip_command,
        fr.translate_visual,
        name_joiners=fr.NAME_JOINERS,
    ),
    "ru": SearchLanguage(
        ru.NAME,
        ru.detect_visual,
        ru.detect_temporal,
        ru.is_visual_term,
        ru.has_negation,
        ru.is_proper_name,
        ru.temporal_aliases,
        ru.strip_command,
        ru.translate_visual,
        split_leading_name=True,
    ),
}
LANGUAGE_CODES = frozenset({"en", *LANGUAGES})

# Common separated Dutch/French (SIV) and Russian registration forms.
_RU_PLATE_CYR = "АВЕКМНОРСТУХ"
_RU_PLATE_LAT = "ABEKMHOPCTYX"
_RU_PLATE_CHAR = f"[{_RU_PLATE_CYR}{_RU_PLATE_LAT}]"
_PLATE = "|".join(
    (
        r"(?<![\w-])(?=[a-z0-9-]*[a-z])(?=[a-z0-9-]*[0-9])"
        r"[a-z0-9]{1,3}-[a-z0-9]{1,3}-[a-z0-9]{1,3}(?![\w-])",
        rf"(?<![\w-]){_RU_PLATE_CHAR}[0-9]{{3}}{_RU_PLATE_CHAR}{{2}} ?[0-9]{{2,3}}(?![\w-]|[:.][0-9])",
        rf"(?<![\w-])(?=[{_RU_PLATE_LAT}0-9 ]{{0,7}}[{_RU_PLATE_CYR}])"
        rf"{_RU_PLATE_CHAR} ?[0-9]{{3}} ?{_RU_PLATE_CHAR}{{2}} ?[0-9]{{2,3}}(?![\w-]|[:.][0-9])",
        rf"(?<![\w-])(?-i:[{_RU_PLATE_LAT}] [0-9]{{3}} [{_RU_PLATE_LAT}]{{2}} [0-9]{{2,3}})(?![\w-]|[:.][0-9])",
    )
)
_QUOTED = r""""[^"\n]+"|“[^”\n]+”|«[^»\n]+»|„[^“\n]+“|(?<!\w)'[^'\n]+'(?!\w)|‘[^’\n]+’"""

_TITLE_WORD = r"[A-ZÀ-ÖØ-ÞА-ЯЁ][\w’'-]*"
_NAME_JOINERS = ("van", "de", "der", "den", "het", "ten", "of", "the", "and")
# Inside a title name, only a joiner starts without a capital.
_JOINER = re.compile(r"\s(?![A-ZÀ-ÖØ-ÞА-ЯЁ])\w+?(?:\s+|['’])")
_LEAD_SPACE = re.compile(r"\s+")


@cache
def _title_name(extra: tuple[str, ...]) -> re.Pattern[str]:
    words = dict.fromkeys((*_NAME_JOINERS, *(j for j in extra if not j.endswith("'"))))
    joiner = rf"(?:{'|'.join(words)})[^\S\n]+"
    elisions = [re.escape(j[:-1]) + "['’]" for j in extra if j.endswith("'")]
    if elisions:
        # An elided joiner attaches to the next word: "Place d'Youville".
        joiner += "|" + "|".join(elisions)
    return re.compile(rf"(?<![\w-]){_TITLE_WORD}(?:[^\S\n]+(?:{joiner})*{_TITLE_WORD})+(?![\w-])")


def _protected_pattern(names: tuple[str, ...]) -> re.Pattern[str]:
    escaped_names = (
        re.escape(name.replace("’", "'")).replace("'", "['’]")
        for name in sorted(names, key=len, reverse=True)
        if name
    )
    nicknames = [rf"(?<!\w){name}(?!\w)" for name in escaped_names]
    return re.compile("|".join((_QUOTED, *nicknames, _PLATE)), re.IGNORECASE)


def protected_spans(
    query: str, names: tuple[str, ...], language: SearchLanguage
) -> Iterator[re.Match[str]]:
    """Keep quoted strings, known identifiers and likely full names together."""
    literals = list(_protected_pattern(names).finditer(query))
    by_position = iter(literals)
    literal = next(by_position, None)
    titles = []
    pattern = _title_name(language.name_joiners)
    title = pattern.search(query)
    while title is not None:
        resume = title.end()
        while literal is not None and literal.end() <= title.start():
            literal = next(by_position, None)
        if literal is None or title.end() <= literal.start():
            if language.is_proper_name(title):
                titles.append(title)
            elif language.name_joiners and (joiner := _JOINER.search(title[0])):
                # A description can lead to a name after a joiner: "Voiture de Jean Tremblay".
                resume = title.start() + joiner.end()
            elif language.split_leading_name and (space := _LEAD_SPACE.search(title[0])):
                # A capitalised leading word can precede a name: "Почтальон Иван Петров".
                resume = title.start() + space.end()
        title = pattern.search(query, resume)
    yield from sorted([*literals, *titles], key=lambda match: match.start())


CLAUSE_BREAK_TRAIL = (",", ";", ".", "!", "?", ":", ")", "]", "}")


def resolve_punct_alias(alias: str, raw_token: str) -> str | None:
    """Resolve a ``@punct`` alias against its trailing raw token, or pass other aliases through."""
    if not alias.startswith("@punct "):
        return alias
    if not raw_token.endswith(CLAUSE_BREAK_TRAIL):
        return None
    alias = alias.removeprefix("@punct ")
    if alias.startswith("@error "):
        raise ValueError(alias.removeprefix("@error "))
    return alias


def _evidence(profile: SearchLanguage, probe: str, *, visual_only: bool = False) -> int:
    """Characters of the query a profile reads as its own words or time phrases."""
    raw_tokens = probe.split()
    norm_tokens = [token.strip(",.!?;:()[]{}").lower() for token in raw_tokens]
    normalized = " ".join(norm_tokens)
    score = sum(len(word) for word in norm_tokens if profile.is_visual_term(word))
    if visual_only:
        return score
    temporal_score = 0
    try:
        for start, end, alias in profile.temporal_aliases(normalized):
            resolved = resolve_punct_alias(alias, raw_tokens[normalized[:end].count(" ")])
            if resolved is not None and resolved not in {normalized[start:end], "invalid_local_date"}:
                temporal_score += end - start
    except ValueError:
        return score
    return score + temporal_score


def select_language(
    query: str,
    configured: str,
    default: str,
    names: tuple[str, ...],
    *,
    visual_only: bool = False,
    command_source: str = "",
) -> SearchLanguage | None:
    if configured != "auto":
        return LANGUAGES.get(configured)
    # Several profiles can claim shared words or dates ("5 oktober", "2-3-2026"); the one that
    # reads more of the query wins. On equal evidence, a profile that recognises both the time
    # and the description beats one that only reads one; otherwise the first registered one wins.
    best, best_score = None, (-1, False)
    for profile in LANGUAGES.values():
        parts = []
        end = 0
        for literal in protected_spans(query, names, profile):
            # Keep pieces on either side of a name from joining into a phrase.
            parts.extend((query[end : literal.start()], " _ "))
            end = literal.end()
        parts.append(query[end:])
        probe = "".join(parts)
        command_hint = profile.strip_command(command_source) != command_source
        visual = profile.detect_visual(probe, command_hint)
        temporal = not visual_only and profile.detect_temporal(probe)
        if visual or temporal:
            score = (_evidence(profile, probe, visual_only=visual_only), temporal and visual)
            if score > best_score:
                best, best_score = profile, score
    return best or LANGUAGES.get(default)


def translate_dictionary(query: str, language: SearchLanguage, names: tuple[str, ...]) -> str:
    parts: list[str] = []
    end = 0
    for literal in protected_spans(query, names, language):
        parts.extend((language.translate_visual(query[end : literal.start()]), literal[0]))
        end = literal.end()
    parts.append(language.translate_visual(query[end:]))
    return "".join(parts)
