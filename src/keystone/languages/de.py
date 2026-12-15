"""German visual vocabulary and aliases for Keystone's temporal grammar."""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable, Iterator
from datetime import date

NAME = "German"

_PLAIN = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def _spellings(phrase: str) -> tuple[str, ...]:
    """Add the ae/oe/ue/ss spellings typed without a German keyboard."""
    return tuple(dict.fromkeys((phrase, phrase.translate(_PLAIN), phrase.replace("ß", "ss"))))


def _forms(words: str) -> list[str]:
    return [spelling for word in words.split() for spelling in _spellings(word)]


def _inflected(stems: str) -> str:
    # Endings are explicit so unknown words, identifiers and compounds stay intact.
    return " ".join(
        stem + end for stem in stems.split() for end in ("", "e", "er", "es", "en", "em")
    )


_OBJECTS = {
    "person": "person mensch jemand jemanden jemandem",
    "people": "personen menschen leute leuten",
    "man": "mann",
    "men": "männer männern",
    "woman": "frau dame",
    "women": "frauen damen",
    "child": "kind",
    "children": "kinder kindern",
    "girl": "mädchen",
    "vehicle": "fahrzeug",
    "vehicles": "fahrzeuge fahrzeugen",
    "car": "auto pkw wagen",
    "cars": "autos pkws",
    "van": "transporter kastenwagen kleintransporter kleinbus bulli",
    "vans": "transportern kleinbusse",
    "delivery van": "lieferwagen paketwagen lieferfahrzeug zustellfahrzeug",
    "truck": "lkw laster lastwagen",
    "trucks": "lkws lastern",
    "buses": "busse bussen",
    "bicycle": "fahrrad velo",
    "bicycles": "fahrräder fahrrädern velos",
    "cyclist": "radfahrer radfahrerin fahrradfahrer fahrradfahrerin radler radlerin",
    "cyclists": "radfahrern radfahrerinnen fahrradfahrern radlern",
    "motorcycle": "motorrad",
    "motorcycles": "motorräder motorrädern",
    "motorcyclist": "motorradfahrer motorradfahrerin",
    "scooter": "roller motorroller",
    "dog": "hund",
    "dogs": "hunde hunden",
    "cat": "katze kater",
    "cats": "katzen",
    "bird": "vogel",
    "birds": "vögel vögeln",
    "animal": "tier",
    "animals": "tiere tieren",
    "deer": "reh rehe hirsch",
    "fox": "fuchs",
    "foxes": "füchse",
    "hedgehog": "igel",
    "squirrel": "eichhörnchen",
    "wild boar": "wildschwein wildschweine",
    "package": "paket päckchen",
    "packages": "pakete paketen",
    "backpack": "rucksack",
    "backpacks": "rucksäcke rucksäcken",
    "delivery person": (
        "paketbote paketboten paketbotin postbote postboten postbotin zusteller zustellerin "
        "paketzusteller kurier kurierfahrer lieferant briefträger briefträgerin"
    ),
    "jacket": "jacke",
    "jackets": "jacken",
    "coat": "mantel",
    "rain jacket": "regenjacke",
    "hoodie": "kapuzenpulli kapuzenpullover hoodie",
    "sweater": "pullover pulli",
    "hat": "hut",
    "cap": "kappe cap basecap schirmmütze",
    "beanie": "mütze wollmütze",
    "helmet": "helm",
    "safety vest": "warnweste",
    "vest": "weste",
    "pants": "hose",
    "dress": "kleid",
    "glasses": "brille",
    "scarf": "schal",
    "gloves": "handschuhe",
    "bag": "tasche tüte",
    "bags": "taschen tüten",
    "box": "karton kiste schachtel",
    "boxes": "kartons kisten",
    "umbrella": "regenschirm schirm",
    "driveway": "einfahrt auffahrt hofeinfahrt",
    "door": "tür",
    "front door": "haustür eingangstür",
    "gate": "tor gartentor hoftor",
    "garage door": "garagentor",
    "garden": "garten gartens",
    "yard": "hof",
    "street": "straße",
    "sidewalk": "gehweg bürgersteig",
    "house": "haus hause hauses",
    "mailbox": "briefkasten",
    "fence": "zaun",
    "doorbell": "klingel",
    "trash can": "mülltonne",
    "trash cans": "mülltonnen",
}
_COLOR_FORMS = {
    "red": _inflected("rot"),
    "white": _inflected("weiß"),
    "black": _inflected("schwarz"),
    "blue": _inflected("blau"),
    "green": _inflected("grün"),
    "gray": _inflected("grau"),
    "yellow": _inflected("gelb"),
    "brown": _inflected("braun"),
    "orange": "orange orangene orangener orangenes orangenen orangenem "
    + _inflected("orangefarben"),
    "purple": "lila " + _inflected("violett"),
    "pink": "rosa " + _inflected("pink rosafarben"),
    "silver": "silber " + _inflected("silbern silberfarben silbergrau"),
    "gold": _inflected("golden goldfarben"),
    "beige": "beige " + _inflected("beigefarben"),
    "turquoise": _inflected("türkis"),
    "dark blue": _inflected("dunkelblau"),
    "light blue": _inflected("hellblau"),
    "dark gray": _inflected("dunkelgrau anthrazit anthrazitgrau anthrazitfarben"),
    "light gray": _inflected("hellgrau"),
    "maroon": _inflected("dunkelrot weinrot bordeauxrot"),
}
_RIDING = "riding a bicycle"
_CYCLING_FORMS = "radelt radeln radelte radelten radelnd"
_ACTIVITIES = {
    "walking": "läuft laufen lief liefen laufend geht gehen ging gingen gehend spaziert spazieren spazierte",
    "running": "rennt rennen rannte rannten rennend joggt joggen joggte",
    "driving": "fährt fahren fuhr fuhren fahrend",
    "parking": "parkt parken parkte parkten parkend",
    "parked": _inflected("geparkt"),
    "standing": "steht stehen stehend",
    "sitting": "sitzt sitzen saß saßen sitzend",
    "arriving": "ankommt ankommen ankam",
    "entering": "betritt betreten betrat hereinkommt reinkommt",
    "leaving": "verlässt verließ weggeht rausgeht hinausgeht",
    "walking away": "wegläuft",
    "driving away": "wegfährt losfährt",
    "walking past": "vorbeiläuft vorbeigeht",
    "driving past": "vorbeifährt",
    "approaching": "näherkommt",
    "carrying": "trägt tragen trug trugen tragend",
    "dropping off": "liefert liefern lieferte abliefert abstellt ablegt",
    "dropped off": "abgestellt abgelegt",
    "delivered": "geliefert",
    "picking up": "abholt",
    "ringing the doorbell": "klingelt klingeln klingelte",
}
_ADJECTIVES = {
    "big": _inflected("groß"),
    "small": _inflected("klein"),
    "old": _inflected("alt"),
}
_FUNCTION_WORDS = {
    "with": "mit",
    "without": "ohne",
    "next to": "neben",
    "behind": "hinter",
    "in front of": "vor",
    "towards": "richtung",
    "to": "zu",
    "to the": "zum zur",
    "near": "bei",
    "near the": "beim",
    "in the": "im",
    "at the": "am",
    "into the": "ins",
    "from": "von",
    "from the": "vom",
    "out of": "aus",
    "on": "auf",
    "over": "über",
    "through": "durch",
    "along": "entlang",
    "past": "vorbei",
    "not": "nicht",
    "no": "kein keine keinen keinem keiner keines",
    "nothing": "nichts",
    "nobody": "niemand niemanden",
    "never": "nie niemals",
    "nowhere": "nirgends nirgendwo",
    "the": "der die das den dem",
    "of the": "des",
    "a": "ein eine einen einem einer eines",
    "and": "und",
    "or": "oder",
}
_GROUPS = {**_OBJECTS, **_COLOR_FORMS, **_ACTIVITIES, **_ADJECTIVES, **_FUNCTION_WORDS}
_PHRASES = {
    **{
        f"{verb} {vehicle}": _RIDING
        for verb in ("fährt", "fahren", "fuhr")
        for vehicle in ("fahrrad", "rad")
    },
    **{
        f"{verb} mit dem {vehicle}": _RIDING
        for verb in ("fährt", "fahren", "fuhr")
        for vehicle in ("fahrrad", "rad")
    },
    **{
        f"{prep} {vehicle}": "on a bicycle"
        for prep in ("auf dem", "auf einem", "mit dem")
        for vehicle in ("fahrrad", "rad")
    },
    "auf dem motorrad": "on a motorcycle",
    "auf einem motorrad": "on a motorcycle",
    "kommt an": "arriving",
    "kommen an": "arriving",
    "kam an": "arriving",
    "fährt vor": "arriving",
    "kommt herein": "entering",
    "kommt rein": "entering",
    "geht hinein": "entering",
    "geht rein": "entering",
    "geht weg": "leaving",
    "gehen weg": "leaving",
    "ging weg": "leaving",
    "geht raus": "leaving",
    "geht hinaus": "leaving",
    "läuft weg": "walking away",
    "rennt weg": "running away",
    "fährt weg": "driving away",
    "fuhr weg": "driving away",
    "fährt los": "driving away",
    "fährt vorbei": "driving past",
    "fuhr vorbei": "driving past",
    "läuft vorbei": "walking past",
    "geht vorbei": "walking past",
    "radelt vorbei": f"{_RIDING} past",
    "nähert sich": "approaching",
    "kommt näher": "approaching",
    "liefert ab": "dropping off",
    "an der": "at the",
    "an dem": "at the",
    "an den": "at the",
    "an die": "to the",
    "vor der": "in front of the",
    "vor dem": "in front of the",
    "vor die": "in front of the",
    "aus dem": "out of the",
    "aus der": "out of the",
    "in der": "in the",
    "in die": "into the",
    "in das": "into the",
}
_VISUAL = {
    **{form: english for english, forms in _GROUPS.items() for form in _forms(forms)},
    **{form: _RIDING for form in _forms(_CYCLING_FORMS)},
    **{
        spelling: english for phrase, english in _PHRASES.items() for spelling in _spellings(phrase)
    },
}
# Longest phrases win. Apostrophes and hyphens extend the same token.
_VISUAL_TOKEN_CHARS = r"[\w'’\-]"
_VISUAL_PATTERN = re.compile(
    rf"(?<!{_VISUAL_TOKEN_CHARS})(?:"
    + "|".join(
        re.escape(phrase).replace(r"\ ", r"\s+")
        for phrase in sorted(_VISUAL, key=len, reverse=True)
    )
    + rf")(?!{_VISUAL_TOKEN_CHARS})",
    re.IGNORECASE,
)
# German nouns that are also English words, kept as typed after an English determiner.
_ENGLISH_NOUNS = frozenset("kind hut hose tier dame helm roller transporter mantel".split())
# These read as English unless a German word follows: "die Frau", "rote Jacke".
_NEEDS_GERMAN_FOLLOWER = frozenset({"die", "den", "des", "im", "rote", "gross", "alter"})
_ADJECTIVE_FORMS = frozenset({"gross", "alter"})
# English words, or German words that also read as English, are no evidence of German on their own.
_SHARED_WORDS = frozenset(
    {
        *(form for form, english in _VISUAL.items() if form == english),
        *_ENGLISH_NOUNS,
        *_NEEDS_GERMAN_FOLLOWER,
        *"auto am rot golden alt pullover bulli".split(),
    }
)
_COMMAND = re.compile(
    r"^(?:zeige?(?: mir)?|suche(?: nach)?|such nach|finde|wo (?:ist|sind|war|waren))"
    r"(?: (?:alle|den|die|das|dem|der|einen|eine|einem|einer|ein))?"
    r"(?: (?:ereignisse|aufnahmen|videos|bilder|clips) (?:von|mit))?(?:\s+|$)",
    re.IGNORECASE,
)

_COLORS = "|".join(sorted(_forms(" ".join(_COLOR_FORMS.values())), key=len, reverse=True))
_CLOTHING = "|".join(
    _forms(
        "jacke jacken mantel regenjacke kapuzenpulli kapuzenpullover hoodie pullover pulli hut kappe "
        "cap basecap schirmmütze mütze wollmütze helm warnweste weste hose kleid brille schal handschuhe"
    )
)
_ARTICLE_FREE = frozenset(_forms("brille hose handschuhe"))
_WEARING = re.compile(
    rf"\b(?P<wear>mit|trägt|tragen|trug|trugen|traegt)\s+(?:(?:einer|eine|einem|einen|ein|der|dem|den|die)\s+)?"
    rf"(?:(?P<color>{_COLORS})\s+)?(?P<item>{_CLOTHING})\b",
    re.IGNORECASE,
)
# Separable verbs put their particle at the end: "stellt ein Paket ab".
_SEPARABLE = re.compile(
    rf"(?<!{_VISUAL_TOKEN_CHARS})(?P<verb>stellt|stellen|stellte|legt|legen|legte|liefert|liefern|lieferte|holt|holen|holte)"
    rf"\s+(?P<object>[^,.;!?]{{1,60}}?)\s+ab(?!{_VISUAL_TOKEN_CHARS})",
    re.IGNORECASE,
)
_CLAUSE_VERBS = "|".join(
    sorted(
        _forms(" ".join((*_ACTIVITIES.values(), _CYCLING_FORMS))),
        key=len,
        reverse=True,
    )
)
# A German relative clause puts its verb last: "Person, die zur Haustür läuft".
_RELATIVE = re.compile(
    rf"(?P<comma>,)?\s+(?:der|die|das|welcher|welche|welches)\s+"
    rf"(?P<middle>(?:[^\s,.;!?]+\s+){{0,6}}?)(?P<verb>{_CLAUSE_VERBS})(?=\s*(?:[,.;!?]|$))",
    re.IGNORECASE,
)
_NEGATION_WORDS = frozenset(
    _forms(
        " ".join(
            _GROUPS[term]
            for term in ("not", "no", "nothing", "nobody", "never", "without", "nowhere")
        )
    )
)


# Only these move with the verb; "ohne Jacke" stays with its object.
_NOT_WORDS = frozenset(_forms(f"{_GROUPS['not']} {_GROUPS['never']}"))


def strip_command(query: str) -> str:
    return _COMMAND.sub("", query)


def _reorder_relative(match: re.Match[str]) -> str:
    words = match["middle"].split()
    if not match["comma"] and words and words[0][:1].isupper():
        # Without a comma, "und die Frau läuft" is a main clause, not a relative clause.
        return match[0]
    negation = [word for word in words if word.lower() in _NOT_WORDS]
    rest = [word for word in words if word.lower() not in _NOT_WORDS]
    return " " + " ".join((*negation, match["verb"], *rest))


def _is_mit_acronym(token: str, text: str) -> bool:
    return token == "MIT" and any(char.islower() for char in text)


def translate_visual(query: str) -> str:
    def wearing(match: re.Match[str]) -> str:
        if _is_mit_acronym(match["wear"], match.string):
            return match[0]
        # Translate the item here: the inserted English article would otherwise hide "Hut" or "Hose".
        item = match["item"].lower()
        words = ["wearing" if item in _ARTICLE_FREE else "wearing a"]
        if match["color"]:
            words.append(_VISUAL.get(match["color"].lower(), match["color"]))
        return " ".join((*words, _VISUAL.get(item, match["item"])))

    query = _WEARING.sub(wearing, query)

    def separable(match: re.Match[str]) -> str:
        action = "picking up" if match["verb"].lower().startswith("hol") else "dropping off"
        words = match["object"].split()
        # "stellt ein Paket nicht ab": the negation goes before the verb.
        negation = [words.pop()] if words[-1].lower() in _NOT_WORDS else []
        return " ".join((*negation, action, *words))

    query = _SEPARABLE.sub(separable, query)
    query = _RELATIVE.sub(_reorder_relative, query)

    def replace(match: re.Match[str]) -> str:
        return match[0] if _preserve_homograph(match) else _VISUAL.get(_phrase(match), match[0])

    return _VISUAL_PATTERN.sub(replace, query)


_NUMBERS = {
    word: number
    for number, words in enumerate(
        (
            "null",
            "eins ein eine einer einem einen",
            "zwei zwo",
            "drei",
            "vier",
            "fünf",
            "sechs",
            "sieben",
            "acht",
            "neun",
            "zehn",
            "elf",
            "zwölf",
            "dreizehn",
            "vierzehn",
            "fünfzehn",
            "sechzehn",
            "siebzehn",
            "achtzehn",
            "neunzehn",
            "zwanzig",
            "einundzwanzig",
            "zweiundzwanzig",
            "dreiundzwanzig",
        )
    )
    for word in _forms(words)
}
_WEEKDAYS = {
    **dict(
        zip(
            "montag dienstag mittwoch donnerstag freitag samstag sonntag".split(),
            "monday tuesday wednesday thursday friday saturday sunday".split(),
            strict=True,
        )
    ),
    "sonnabend": "saturday",
}
_MONTHS = {
    spelling: english
    for german, english in zip(
        "januar februar märz april mai juni juli august september oktober november dezember".split(),
        "january february march april may june july august september october november december".split(),
        strict=True,
    )
    for spelling in _spellings(german)
}
_MONTHS["jänner"] = _MONTHS["jaenner"] = "january"
_UNITS = {
    "minute": "minute",
    "minuten": "minutes",
    "stunde": "hour",
    "stunden": "hours",
    "tag": "day",
    "tage": "days",
    "tagen": "days",
    "woche": "week",
    "wochen": "weeks",
    "monat": "month",
    "monate": "months",
    "monaten": "months",
}
# Parts of the day after a clock or weekday, mapped to the English daypart they shift into.
_PARTS = {
    spelling: english
    for german, english in {
        "morgens": "morning",
        "früh": "morning",
        "vormittags": "morning",
        "am morgen": "morning",
        "am vormittag": "morning",
        "mittags": "afternoon",
        "nachmittags": "afternoon",
        "am nachmittag": "afternoon",
        "abends": "evening",
        "am abend": "evening",
        "nachts": "night",
        "in der nacht": "night",
    }.items()
    for spelling in _spellings(german)
}
_DAY_PARTS = {
    spelling: english
    for german, english in {
        "morgen": "morning",
        "früh": "morning",
        "vormittag": "morning",
        "mittag": "afternoon",
        "nachmittag": "afternoon",
        "abend": "evening",
        "nacht": "night",
    }.items()
    for spelling in _spellings(german)
}
_SPANS = {
    spelling: english
    for german, english in {
        "heute": "today",
        "gestern": "yesterday",
        "vorgestern": "2 days ago",
        "heute nacht": "recent_overnight",
        "diese nacht": "recent_overnight",
        "letzte nacht": "last night",
        "vergangene nacht": "last night",
        "gestern nacht": "last night",
        "in der letzten nacht": "last night",
        "letztes wochenende": "last weekend",
        "vergangenes wochenende": "last weekend",
        "am letzten wochenende": "last weekend",
        "am vergangenen wochenende": "last weekend",
        "dieses wochenende": "this weekend",
        "an diesem wochenende": "this weekend",
        "am wochenende": "weekend",
        "letzte woche": "last week",
        "vergangene woche": "last week",
        "vorige woche": "last week",
        "diese woche": "this week",
        "heute morgen": "this morning",
        "heute früh": "this morning",
        "heute vormittag": "this morning",
        "heute mittag": "this afternoon",
        "heute nachmittag": "this afternoon",
        "heute abend": "this evening",
        "gestern morgen": "yesterday morning",
        "gestern früh": "yesterday morning",
        "gestern vormittag": "yesterday morning",
        "gestern mittag": "yesterday afternoon",
        "gestern nachmittag": "yesterday afternoon",
        "gestern abend": "yesterday evening",
        **_PARTS,
    }.items()
    for spelling in _spellings(german)
}
_BOUNDS = {
    "um": "at",
    "gegen": "around",
    "circa": "around",
    "ca": "around",
    "etwa": "around",
    "seit": "since",
    "ab": "since",
    "nach": "after",
    "vor": "before",
    "bis": "until",
}
_DAY_MODIFIERS = {
    "am": "on ",
    "an": "on ",
    "seit": "@since ",
    "ab": "@since ",
    "vor": "@before ",
    "vor dem": "@before ",
    "nach": "@after ",
    "nach dem": "@after ",
    "bis": "@until ",
    "bis zum": "@until ",
    "letzten": "last ",
    "letzter": "last ",
    "vergangenen": "last ",
    "vorigen": "last ",
    "am letzten": "last ",
    "am vergangenen": "last ",
    "am vorigen": "last ",
    "diesen": "this ",
    "an diesem": "this ",
}
# Prepositions before a date. The @ cutoffs make "vor 2. März" everything before that day.
_DATE_PREPS = {
    "am": "on ",
    "vom": "on ",
    "seit": "@since ",
    "ab": "@since ",
    "vor": "@before ",
    "nach": "@after ",
    "bis": "@until ",
}
# Prepositions before "vor <n> <unit>": "bis vor 3 Tagen" ends three days ago.
_AGO_CUTOFFS = {term: _DATE_PREPS[term] for term in ("bis", "seit", "ab", "nach")}


def _alternatives(terms: Iterable[str]) -> str:
    return "(?:" + "|".join(sorted(terms, key=len, reverse=True)) + ")"


_QTY = rf"(?:(?:einer |einem |eine |ein )?halben?|[0-9]{{1,6}}|{_alternatives(_NUMBERS)})"
_UNIT = _alternatives(_UNITS)
_HOUR = rf"(?:[01]?[0-9]|2[0-3]|{_alternatives(_NUMBERS)})"
_PART = _alternatives(_PARTS)
_MINUTES = r"(?:[01]?[0-9]|2[0-3])[:.][0-5][0-9]"
_CLOCK = rf"(?:{_MINUTES}|halb {_HOUR}|{_HOUR})"
# A clock needs minutes, "halb", "Uhr" or a part of the day. A bare number can start a date
# ("vor 2. März") or a count, so it must not be taken as an hour.
_SURE_CLOCK = rf"(?:{_MINUTES}|halb {_HOUR}|{_HOUR}(?= uhr(?!\S)| {_PART}(?!\S)))"
_CLOCK_RANGE = (
    rf"(?:zwischen|von) (?P<start>{_CLOCK})(?: uhr)?(?: (?P<start_part>{_PART}))?"
    rf" (?:und|bis) (?P<end>{_SURE_CLOCK})(?: uhr)?(?: (?P<part>{_PART}))?"
)
_DURATION = (
    rf"(?:(?:in )?(?:den|der|die) )?(?:letzten|letzte|vergangenen|vergangene) (?:(?P<rolling>{_QTY}) )?(?P<rolling_unit>{_UNIT})"
    rf"|seit (?P<since>{_QTY}) (?P<since_unit>{_UNIT})"
    rf"|(?:(?P<ago_bound>{_alternatives(_AGO_CUTOFFS)}) )?vor (?P<ago>{_QTY}) (?P<ago_unit>{_UNIT})"
)
_CLOCK_BOUND = rf"(?P<bound>{_alternatives(_BOUNDS)}) (?P<clock>{_SURE_CLOCK})(?: uhr)?(?: (?P<clock_part>{_PART}))?"
_LONE_CLOCK = rf"(?P<lone>{_MINUTES}|{_HOUR}) uhr(?: (?P<lone_part>{_PART}))?"
_DMY = (
    rf"(?:(?P<dmy_prep>{_alternatives(_DATE_PREPS)})(?: dem| zum)? )?(?P<day>[0-9]{{1,2}})(?P<sep>[./-])(?P<month>[0-9]{{1,2}})"
    r"(?:(?P=sep)(?P<year>[0-9]{4}|[0-9]{2}))?(?! uhr)"
)
_SLASH_DATE = re.compile(r"[0-9]{1,2}/[0-9]{1,2}(?:/[0-9]{2,4})?")
_WEEKDAY = _alternatives(_WEEKDAYS)
_MONTH = _alternatives(_MONTHS)
# Day-first dates with dots; the hour-like "14.30" or "16.00" is no valid date.
_DOT_DATE = r"(?:0?[1-9]|[12][0-9]|3[01])\.(?:0?[1-9]|1[0-2])(?:\.(?:[0-9]{4}|[0-9]{2}))?"
_DOT_CLOCK = re.compile(r"(?:[01]?[0-9]|2[0-3])\.[0-5][0-9]")
_DOTTED_RANGE = (
    rf"(?:vom|von|zwischen(?: dem)?) (?P<first_dot>{_DOT_DATE}) (?:bis(?: zum)?|und(?: dem)?) "
    rf"(?P<last_dot>{_DOT_DATE})(?! uhr)"
)
_DATE_RANGE = (
    rf"(?:vom|von|zwischen(?: dem)?) (?P<first_day>[0-9]{{1,2}})(?: (?P<first_month>{_MONTH}))?"
    rf" (?:bis(?: zum)?|und(?: dem)?) (?P<last_day>[0-9]{{1,2}}) (?P<last_month>{_MONTH})"
    rf"(?P<range_year> [0-9]{{4}})?"
)
_WEEKDAY_RANGE = (
    rf"(?:(?:von|zwischen) )?(?P<first>{_WEEKDAY}) "
    rf"(?:bis einschließlich|bis einschliesslich|bis zum|bis|und) (?P<last>{_WEEKDAY})"
)
_DAY = (
    rf"(?:(?P<modifier>{_alternatives(_DAY_MODIFIERS)}) )?(?P<weekday>{_WEEKDAY})"
    rf"(?:(?P<glued>{_alternatives(_DAY_PARTS)})| (?P<day_part>{_alternatives(_DAY_PARTS)}))?"
)
_MONTH_DAY = (
    rf"(?:(?P<md_prep>{_alternatives(_DATE_PREPS)})(?: dem| zum)? )?(?P<month_day>[0-9]{{1,2}}) (?P<month_name>{_MONTH})"
    rf"(?P<date_year> [0-9]{{4}})?"
)
_MONTH_SPAN = rf"(?:im|in) (?P<span_month>{_MONTH})(?P<span_year> [0-9]{{4}})?"
_NAMED_SPAN = rf"(?:(?P<span_prep>seit|ab|bis|nach) )?(?P<span>{_alternatives(_SPANS)})"
_TEMPORAL_PATTERN = re.compile(
    r"(?<!\S)(?:"
    + "|".join(
        (
            _DATE_RANGE,
            _DOTTED_RANGE,
            _CLOCK_RANGE,
            _DURATION,
            _CLOCK_BOUND,
            _LONE_CLOCK,
            _WEEKDAY_RANGE,
            _MONTH_DAY,
            _MONTH_SPAN,
            _DMY,
            _NAMED_SPAN,
            _DAY,
        )
    )
    + r")(?!\S)"
)
_TIME_WORDS = frozenset(
    word
    for terms in (_SPANS, _PARTS, _DAY_PARTS, _WEEKDAYS, _MONTHS, _UNITS)
    for term in terms
    for word in term.split()
)
# The hours of a named part of the day ("heute Abend", "Montagabend"), as temporal.py checks them.
_DAYPART_HOURS = {
    "morning": range(5, 12),
    "afternoon": range(12, 18),
    "evening": range(18, 24),
    "night": (*range(18, 24), *range(6)),
}
# A part after the clock only says which half of the day it means: "um 4 Uhr morgens".
_CLOCK_PART_HOURS = {
    **_DAYPART_HOURS,
    "morning": range(12),
    "afternoon": range(12, 19),
    "evening": range(17, 24),
}
# temporal.py checks a clock against these parts when the alias marks them with @.
_QUALIFIED_PARTS = frozenset({"morning", "afternoon", "evening"})
_OVERNIGHT_SPANS = frozenset({"last night", "recent_overnight"})
_DAY_SPANS = frozenset({"today", "yesterday", "2 days ago"})
_BARE_DOTTED_DATE = re.compile(r"[0-9]{1,2}\.[0-9]{1,2}")


def _hour_minute(value: str) -> tuple[int, int]:
    half = value.startswith("halb ")
    if half:
        value = value[5:]
    hour_text, _, minute_text = value.replace(".", ":").partition(":")
    hour = int(_NUMBERS.get(hour_text, hour_text))
    if half:
        return (hour - 1) % 24, 30
    return hour, int(minute_text or 0)


def _clock_hour(
    value: str, daypart: str | None, *, strict: bool = True, range_end: bool = False
) -> tuple[int, int]:
    """Move a 12-hour clock into its part of the day; reject a clock outside it."""
    hour, minute = _hour_minute(value)
    if daypart is None:
        return hour, minute
    hours = (_DAYPART_HOURS if strict else _CLOCK_PART_HOURS)[daypart]
    if range_end and minute == 0:
        # A range may end on the hour that closes it: "heute Morgen zwischen 10 und 12 Uhr".
        hours = (*hours, (hours[-1] + 1) % 24)
    # A leading zero or an hour past 12 is an explicit 24-hour time: "heute Abend um 08:00".
    if not value.startswith("0") and hour <= 12:
        hour = next((h for h in hours if h % 12 == hour % 12), hour)
    if hour not in hours:
        raise ValueError(f"Explicit clock time conflicts with the {daypart} daypart")
    return hour, minute


def _clock(value: str, daypart: str | None, *, strict: bool = True) -> str:
    hour, minute = _clock_hour(value, daypart, strict=strict)
    return f"{hour}:{minute:02d}"


def _quantity(value: str | None) -> str:
    if value is None:
        return ""
    if "halb" in value:
        return "half an "
    return f"{_NUMBERS.get(value, value)} "


def _context(fields: dict[str, str | None]) -> str | None:
    """The part of the day a span or weekday names, which a clock without its own takes on."""
    if fields["span"]:
        span = _SPANS[fields["span"]]
        daypart = "night" if span in _OVERNIGHT_SPANS else span.rsplit(" ", 1)[-1]
    elif fields["weekday"] and (part := fields["glued"] or fields["day_part"]):
        daypart = _DAY_PARTS[part]
    else:
        return None
    return daypart if daypart in _DAYPART_HOURS else None


def _part(fields: dict[str, str | None], key: str, context: str | None) -> tuple[str | None, bool]:
    """A clock's part of the day and whether it is a named one ("heute Abend") or its own."""
    part = _PARTS[fields[key]] if fields[key] else None
    if part and context and part != context:
        raise ValueError("The search contains conflicting daypart qualifiers")
    return (context, True) if context else (part, False)


def _qualified(alias: str) -> str:
    """Mark a part of the day so temporal.py checks the clock against it: "yesterday @evening"."""
    prefix, space, part = alias.rpartition(" ")
    return f"{prefix}{space}@{part}" if part in _QUALIFIED_PARTS else alias


def _dot_date(value: str) -> str:
    """ "3.10.2026" as an ISO date, or "3.10" as "3 october"; raise ValueError for a bad date."""
    day, month, *year = (int(part) for part in value.split("."))
    if year:
        full_year = year[0] + (2000 if year[0] < 70 else 1900) if year[0] < 100 else year[0]
        return date(full_year, month, day).isoformat()
    date(2000, month, day)
    return f"{day} {calendar.month_name[month].lower()}"


def _has_day_context(fields: dict[str, str | None]) -> bool:
    return bool(
        _context(fields)
        or fields["weekday"]
        or (fields["span"] and _SPANS[fields["span"]] in _DAY_SPANS)
    )


def _dotted_date(
    match: re.Match[str], fields: dict[str, str | None], day_context: bool
) -> str | None:
    """After a date preposition, "vor 03.12." is a date unless "Uhr" or a day/part of the day goes
    with it: "bis 15.05 Uhr", "heute bis 15.05" and "heute Abend bis 9.10" are times."""
    clock = fields["clock"]
    if (
        day_context
        or not clock
        or fields["bound"] not in _DATE_PREPS
        or "." not in clock
        or fields["clock_part"]
        or match[0].endswith(" uhr")
    ):
        return None
    day, month = (int(part) for part in clock.split("."))
    try:
        date(2000, month, day)
    except ValueError:
        return None
    return f"{_DATE_PREPS[fields['bound']]}{day} {calendar.month_name[month].lower()}"


def _dotted_clocks(
    match: re.Match[str], fields: dict[str, str | None], day_context: bool
) -> bool:
    """With a day or part of the day, "gestern zwischen 9.10 und 10.10" names two times, while
    explicit date introducers ("vom 7.10. bis 9.10.") stay calendar ranges."""
    raw = match[0]
    if not day_context or raw.startswith("vom ") or " dem " in raw or " zum " in raw:
        return False
    return all(_DOT_CLOCK.fullmatch(fields[key] or "") for key in ("first_dot", "last_dot"))


def _is_clock(match: re.Match[str], fields: dict[str, str | None], day_context: bool) -> bool:
    return bool(
        fields["start"]
        or fields["lone"]
        or (fields["clock"] and not _dotted_date(match, fields, day_context))
        or _dotted_clocks(match, fields, day_context)
    )


def _date_prefix(prep: str | None) -> str:
    return _DATE_PREPS[prep] if prep else ""


def _clock_range(fields: dict[str, str | None], context: str | None) -> str:
    daypart, strict = _part(fields, "part", context)
    end_hour, end_minute = _clock_hour(fields["end"], daypart, strict=strict, range_end=True)
    if fields["start_part"] or strict:
        start_part, start_strict = _part(fields, "start_part", context)
        start_hour, start_minute = _clock_hour(fields["start"], start_part, strict=start_strict)
    else:
        # "zwischen 7 und 9 Uhr abends" puts both ends in the evening,
        # "zwischen 10 und 2 Uhr nachmittags" only the end.
        start_hour, start_minute = _hour_minute(fields["start"])
        if daypart is not None:
            try:
                shifted = _clock_hour(fields["start"], daypart, strict=False)
            except ValueError:
                shifted = None
            if shifted and (daypart == "night" or shifted <= (end_hour or 24, end_minute)):
                start_hour, start_minute = shifted
    return f"between {start_hour}:{start_minute:02d} and {end_hour}:{end_minute:02d}"


def _alias(
    query: str,
    match: re.Match[str],
    fields: dict[str, str | None],
    context: str | None,
    day_context: bool,
) -> str | None:
    """Canonical English syntax for one match, or None to leave it to the native parser."""
    if _dotted_clocks(match, fields, day_context):
        clock_fields = {"start": fields["first_dot"], "end": fields["last_dot"]}
        return _clock_range({**clock_fields, "start_part": None, "part": None}, context)
    if fields["last_dot"]:
        try:
            first, last = _dot_date(fields["first_dot"]), _dot_date(fields["last_dot"])
        except ValueError:
            return "invalid_local_date"
        return f"from {first} to {last}"
    if fields["last_day"]:
        year = fields["range_year"] or ""
        last_month = _MONTHS[fields["last_month"]]
        first_month = _MONTHS[fields["first_month"]] if fields["first_month"] else last_month
        return f"from {fields['first_day']} {first_month}{year} to {fields['last_day']} {last_month}{year}"
    if fields["start"]:
        return _clock_range(fields, context)
    if fields["rolling_unit"]:
        return f"last {_quantity(fields['rolling'])}{_UNITS[fields['rolling_unit']]}"
    if fields["since_unit"]:
        return f"last {_quantity(fields['since'])}{_UNITS[fields['since_unit']]}"
    if fields["ago_unit"]:
        cutoff = _AGO_CUTOFFS[fields["ago_bound"]] if fields["ago_bound"] else ""
        return f"{cutoff}{_quantity(fields['ago'])}{_UNITS[fields['ago_unit']]} ago"
    if fields["bound"]:
        if dotted := _dotted_date(match, fields, day_context):
            return dotted
        daypart, strict = _part(fields, "clock_part", context)
        return f"{_BOUNDS[fields['bound']]} {_clock(fields['clock'], daypart, strict=strict)}"
    if fields["lone"]:
        daypart, strict = _part(fields, "lone_part", context)
        return f"at {_clock(fields['lone'], daypart, strict=strict)}"
    if fields["first"]:
        return f"from {_WEEKDAYS[fields['first']]} to {_WEEKDAYS[fields['last']]}"
    if fields["month_name"]:
        # Without a preposition the alias stays "2 august", which English reads the same way.
        year = fields["date_year"] or ""
        month = _MONTHS[fields["month_name"]]
        return f"{_date_prefix(fields['md_prep'])}{fields['month_day']} {month}{year}"
    if fields["span_month"]:
        year = fields["span_year"] or ""
        return f"in {_MONTHS[fields['span_month']]}{year}"
    if fields["sep"]:
        # An English "on" marks a slash date for the native parser, even with German visual terms.
        before = query[max(0, match.start() - 4) : match.start()]
        if fields["sep"] == "/" and before in {"on ", " on "}:
            return None
        day, month, raw_year = int(fields["day"]), int(fields["month"]), fields["year"]
        year = int(raw_year) if raw_year else 2000
        if raw_year and len(raw_year) == 2:
            year += 2000 if year < 70 else 1900
        try:
            day_anchor = date(year, month, day)
        except ValueError:
            # A bad DMY token must not be reinterpreted as a US-style slash date.
            return "invalid_local_date"
        anchor = (
            day_anchor.isoformat() if raw_year else f"{day} {calendar.month_name[month].lower()}"
        )
        return _date_prefix(fields["dmy_prep"]) + anchor
    if fields["span"]:
        alias = _SPANS[fields["span"]]
        prep = fields["span_prep"]
        if alias == "night" and context:
            # "nachts zwischen 11 und 2 Uhr" is the most recent night.
            return "recent_overnight"
        if not prep or (context and alias not in _DAY_SPANS):
            # With a clock, "seit heute Morgen um 8 Uhr" is this morning at 8.
            return _qualified(alias)
        if alias in _DAY_SPANS:
            # "seit gestern" runs to now, "bis gestern" ends where yesterday begins.
            return _DATE_PREPS[prep] + alias
        # English reads "since last week" as that week, as before.
        return f"since {alias}" if prep in {"seit", "ab"} else alias
    part = fields["glued"] or fields["day_part"]
    alias = _DAY_MODIFIERS.get(fields["modifier"] or "", "") + _WEEKDAYS[fields["weekday"]]
    if part:
        daypart = _DAY_PARTS[part]
        if daypart in _QUALIFIED_PARTS:
            alias += " @" + daypart
        elif not (context and _context(fields)):
            # With a clock, "Montagnacht um 11 Uhr" carries the night in the clock.
            alias += " " + daypart
    return alias


def temporal_aliases(query: str) -> Iterator[tuple[int, int, str]]:
    """Yield source spans and canonical temporal syntax over normalized whitespace tokens."""
    found = [(match, match.groupdict()) for match in _TEMPORAL_PATTERN.finditer(query)]
    parts = {part for _, fields in found if (part := _context(fields))}
    day_context = any(_has_day_context(fields) for _, fields in found)
    clocks = [_is_clock(match, fields, day_context) for match, fields in found]
    context = None
    if any(clocks):
        if len(parts) > 1:
            raise ValueError("The search contains conflicting daypart qualifiers")
        context = next(iter(parts), None)
    # Without a day, "um 11 Uhr nachts" is the most recent night, as "nachts um 11 Uhr" is.
    anchored = not all(clocks)
    for (match, fields), clock in zip(found, clocks, strict=True):
        alias = _alias(query, match, fields, context, day_context)
        if alias is None:
            continue
        own_parts = (fields["start_part"], fields["part"], fields["clock_part"], fields["lone_part"])
        if clock and not anchored and any(part and _PARTS[part] == "night" for part in own_parts):
            alias = f"recent_overnight {alias}"
        yield match.start(), match.end(), alias


def _phrase(match: re.Match[str]) -> str:
    return " ".join(match[0].lower().split())


_ENGLISH_CONTEXT = {
    "auto": re.compile(r"\s+(?:parts|insurance|shop|repair|body)\b", re.IGNORECASE),
    "kind": re.compile(r"\s+(?:of|person|man|woman|child|and|to|enough)\b", re.IGNORECASE),
}
_NEXT_VISUAL_WORD = re.compile(rf"\s+(\w+(?:['’\-]\w+)*)(?!{_VISUAL_TOKEN_CHARS})")
_ENGLISH_DETERMINER = r"(?:a|an|the|this|that|my|his|her|their|our|your)"
_AFTER_ENGLISH_DETERMINER = re.compile(rf"\b{_ENGLISH_DETERMINER}\s+$", re.IGNORECASE)
_AFTER_ENGLISH_I = re.compile(r"\bi\s+$", re.IGNORECASE)
_GERMAN_NEGATION = re.compile(rf"\b{_alternatives(_NEGATION_WORDS)}\b", re.IGNORECASE)
_FUNCTION_FORMS = frozenset(_forms(" ".join(_FUNCTION_WORDS.values())))
_NAME_JOINERS = frozenset({"van", "de", "der", "den", "het", "ten", "of", "the", "and"})


def _preserve_homograph(match: re.Match[str]) -> bool:
    if _is_mit_acronym(match[0], match.string):
        return True
    phrase = _phrase(match)
    left = match.string[max(0, match.start() - 24) : match.start()]
    if phrase in _ENGLISH_NOUNS and _AFTER_ENGLISH_DETERMINER.search(left):
        return True
    if phrase == "am" and _AFTER_ENGLISH_I.search(left):
        return True
    if phrase.rsplit(" ", 1)[-1] in _NEEDS_GERMAN_FOLLOWER:
        following = _NEXT_VISUAL_WORD.match(match.string, match.end())
        if following is None:
            # A predicate adjective ends the query: "Hund ist gross".
            return phrase not in _ADJECTIVE_FORMS
        return not (following[1][:1].isupper() or following[1].lower() in _VISUAL)
    context = _ENGLISH_CONTEXT.get(phrase)
    return context is not None and context.match(match.string, match.end()) is not None


def is_visual_term(word: str) -> bool:
    word = word.lower()
    return _VISUAL.get(word, word) != word


def has_negation(query: str) -> bool:
    return _GERMAN_NEGATION.search(query) is not None


def is_proper_name(match: re.Match[str]) -> bool:
    words = [word for word in match[0].lower().split() if word not in _NAME_JOINERS]
    if any(word in _TIME_WORDS for word in words):
        return False
    # German capitalises every noun, so a known camera term marks a description, not a name.
    return not any(word in _VISUAL and word not in _FUNCTION_FORMS for word in words)


def detect_temporal(query: str) -> bool:
    normalized = " ".join(token.strip(",.!?;:()[]{}").lower() for token in query.split())
    try:
        aliases = list(temporal_aliases(normalized))
    except ValueError:
        # A contradictory German time is still German; parsing reports the conflict.
        return True
    for start, end, alias in aliases:
        source = normalized[start:end]
        if alias in {source, "invalid_local_date"} or _SLASH_DATE.fullmatch(source):
            continue
        # A bare "2.5" is a number as often as a date, so it is no evidence of German.
        if not _BARE_DOTTED_DATE.fullmatch(source):
            return True
    return False


def detect_visual(query: str, german_command: bool = False) -> bool:
    if _COMMAND.match(query):
        return True
    for match in _VISUAL_PATTERN.finditer(query):
        if _preserve_homograph(match):
            continue
        phrase = _phrase(match)
        if phrase not in _VISUAL:
            continue
        if phrase not in _SHARED_WORDS:
            return True
        if german_command and _VISUAL[phrase] != phrase:
            return True
    return False
