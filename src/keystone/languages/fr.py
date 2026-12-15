"""French visual vocabulary and aliases for Keystone's temporal grammar."""

from __future__ import annotations

import calendar
import itertools
import re
import unicodedata
from collections.abc import Iterable, Iterator
from datetime import date

from ..taxonomy import OBJECT_FILTER_WORDS, VEHICLE_MAKE_ALIASES, VEHICLE_MAKES

NAME = "French"
# Lowercase words, or elisions ending in an apostrophe, inside a name: "Place des Arts",
# "Rue de la Montagne", "Place d'Youville".
NAME_JOINERS = ("de", "du", "des", "la", "le", "les", "d'", "l'")


def _unaccented(text: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFD", text) if not unicodedata.combining(char)
    )


def _norm(text: str) -> str:
    """Visual lookup key: lowercase, straight apostrophes and single spaces."""
    return " ".join(text.lower().replace("’", "'").split())


def _key(text: str) -> str:
    """Temporal lookup key, which also ignores accents ("decembre", "a 15 h")."""
    return _unaccented(_norm(text))


# Unaccented spellings that would collide with another French or English word.
_NO_UNACCENTED = frozenset({"à", "à moustache", "garé"})


def _spellings(forms: str) -> Iterator[str]:
    """Yield each '|'-separated form and the unaccented spelling people often type."""
    for form in forms.split("|"):
        yield form
        if form not in _NO_UNACCENTED:
            yield _unaccented(form)


# Inflections are explicit so unknown words, identifiers and compounds stay intact.
# Forms are separated by '|' because many French nouns are multiword ("sac à dos").
# Québec usage is listed with standard French: char, tuque, coton ouaté, VUS, galerie.
_OBJECTS = {
    "person": "personne|individu|quelqu'un",
    "people": "personnes|gens|individus",
    "man": "homme|gars|monsieur",
    "men": "hommes|messieurs",
    "woman": "femme|dame",
    "women": "femmes|dames",
    "child": "enfant",
    "children": "enfants",
    "boy": "garçon",
    "boys": "garçons",
    "girl": "fille|fillette",
    "girls": "filles|fillettes",
    "pedestrian": "piéton|piétonne",
    "pedestrians": "piétons|piétonnes",
    "vehicle": "véhicule",
    "vehicles": "véhicules",
    "car": "voiture|auto|char|automobile|bagnole",
    "cars": "voitures|autos|chars|automobiles|bagnoles",
    "pickup truck": "pick-up|pickup|camionnette",
    "pickup trucks": "pick-ups|pickups|camionnettes",
    "truck": "camion",
    "trucks": "camions",
    "delivery truck": "camion de livraison",
    "delivery trucks": "camions de livraison",
    "garbage truck": "camion à ordures|camion de vidanges|camion de poubelles|camion-poubelle",
    "garbage trucks": "camions à ordures|camions de vidanges|camions de poubelles",
    "police car": "voiture de police|auto de police|char de police|auto-patrouille|autopatrouille",
    "police cars": "voitures de police|autos de police|chars de police|autos-patrouilles",
    "fire truck": "camion de pompier|camion de pompiers|camion d'incendie|camion-incendie",
    "fire trucks": "camions de pompiers|camions d'incendie",
    "school bus": "autobus scolaire|bus scolaire",
    "school buses": "autobus scolaires|bus scolaires",
    "tow truck": "dépanneuse|remorqueuse",
    "tow trucks": "dépanneuses|remorqueuses",
    "ambulance": "ambulance",
    "ambulances": "ambulances",
    "snowplow": "chasse-neige|déneigeuse|charrue|charrue à neige|gratte",
    "snowplows": "déneigeuses|charrues|grattes",
    "snowplow truck": "camion de déneigement|camion à neige|camion chasse-neige",
    "snowplow trucks": "camions de déneigement|camions à neige",
    "snow removal": "déneigement",
    "snowblower": "souffleuse|souffleuse à neige",
    "snowblowers": "souffleuses",
    "camper": "roulotte|caravane",
    "campers": "roulottes|caravanes",
    "ATV": "vtt|quatre-roues|quad",
    "snowmobile": "motoneige",
    "snowmobiles": "motoneiges",
    "scooter": "trottinette|scooter",
    "scooters": "trottinettes|scooters",
    "stroller": "poussette",
    "strollers": "poussettes",
    "lawn mower": "tondeuse|tondeuse à gazon",
    "van": "fourgon",
    "vans": "fourgons",
    "minivan": "fourgonnette|minifourgonnette",
    "minivans": "fourgonnettes|minifourgonnettes",
    "SUV": "vus",
    "bus": "autobus|bus",
    "taxi": "taxi",
    "motorcycle": "moto|motocyclette",
    "motorcycles": "motos|motocyclettes",
    "bicycle": "vélo|bicyclette",
    "bicycles": "vélos|bicyclettes",
    "cyclist": "cycliste",
    "cyclists": "cyclistes",
    "trailer": "remorque",
    "trailers": "remorques",
    "dog": "chien|chienne|toutou",
    "dogs": "chiens|chiennes",
    "puppy": "chiot",
    "cat": "chat|chatte|minou",
    "cats": "chats|chattes|minous",
    "bird": "oiseau",
    "birds": "oiseaux",
    "deer": "chevreuil|chevreuils|cerf|cerfs|biche|biches",
    "fox": "renard",
    "foxes": "renards",
    "raccoon": "raton laveur|raton",
    "raccoons": "ratons laveurs|ratons",
    "skunk": "mouffette|moufette",
    "skunks": "mouffettes|moufettes",
    "squirrel": "écureuil",
    "squirrels": "écureuils",
    "rabbit": "lapin|lièvre",
    "rabbits": "lapins|lièvres",
    "bear": "ours",
    "groundhog": "marmotte",
    "groundhogs": "marmottes",
    "coyote": "coyote",
    "coyotes": "coyotes",
    "moose": "orignal|orignaux",
    "wild turkey": "dinde sauvage|dindon sauvage",
    "wild turkeys": "dindes sauvages|dindons sauvages",
    "turkey": "dinde|dindon",
    "turkeys": "dindes|dindons",
    "crow": "corneille",
    "crows": "corneilles",
    "wolf": "loup",
    "porcupine": "porc-épic",
    "bat": "chauve-souris",
    "package": "colis|paquet",
    "packages": "paquets",
    "box": "boîte|carton",
    "boxes": "boîtes|cartons",
    "bag": "sac",
    "bags": "sacs",
    "handbag": "sac à main|sacoche",
    "handbags": "sacs à main|sacoches",
    "backpack": "sac à dos",
    "backpacks": "sacs à dos",
    "delivery person": "livreur|livreuse",
    "delivery people": "livreurs|livreuses",
    "postman": "facteur|factrice",
    "postmen": "facteurs|factrices",
    "coat": "manteau|anorak|parka",
    "coats": "manteaux",
    "jacket": "veste|blouson|coupe-vent",
    "jackets": "vestes|blousons",
    "raincoat": "imperméable|imper",
    "hoodie": "coton ouaté|kangourou|chandail à capuchon|sweat à capuche",
    "hood": "capuchon|capuche",
    "helmet": "casque",
    "bicycle helmet": "casque de vélo",
    "motorcycle helmet": "casque de moto",
    "mask": "masque",
    "shorts": "short|shorts|culotte courte|bermuda",
    "jeans": "jeans|jean",
    "beard": "barbe",
    "mustache": "moustache",
    "sweater": "chandail|pull|pull-over|tricot",
    "cap": "casquette",
    "caps": "casquettes",
    "beanie": "tuque|bonnet",
    "beanies": "tuques|bonnets",
    "hat": "chapeau",
    "hats": "chapeaux",
    "glasses": "lunettes",
    "sunglasses": "lunettes de soleil",
    "pants": "pantalon|pantalons",
    "dress": "robe",
    "skirt": "jupe",
    "boots": "bottes",
    "gloves": "gants|mitaines",
    "uniform": "uniforme",
    "umbrella": "parapluie",
    "driveway": "allée|entrée",
    "door": "porte",
    "front door": "porte d'entrée|porte avant",
    "garage door": "porte de garage",
    "garage": "garage",
    "gate": "barrière|portail",
    "fence": "clôture",
    "porch": "galerie|perron|porche",
    "balcony": "balcon",
    "yard": "cour|terrain",
    "backyard": "cour arrière",
    "garden": "jardin",
    "lawn": "pelouse|gazon",
    "street": "rue",
    "sidewalk": "trottoir",
    "parking lot": "stationnement|parking",
    "house": "maison",
    "window": "fenêtre",
    "mailbox": "boîte aux lettres|boîte à lettres",
    "trash can": "poubelle|bac à ordures|bac à déchets",
    "trash cans": "poubelles",
    "recycling bin": "bac de recyclage|bac bleu",
    "poster": "affiche",
    "posters": "affiches",
}
_COLOR_GROUPS = {
    "navy blue": "bleu marine",
    "red": "rouge|rouges",
    "white": "blanc|blanche|blancs|blanches",
    "black": "noir|noire|noirs|noires",
    "blue": "bleu|bleue|bleus|bleues",
    "green": "vert|verte|verts|vertes",
    "gray": "gris|grise|grises",
    "yellow": "jaune|jaunes",
    "brown": "brun|brune|bruns|brunes|marron",
    "orange": "orange|oranges",
    "purple": "violet|violette|violets|violettes|mauve|mauves",
    "pink": "rose|roses",
    "beige": "beige|beiges",
    "silver": "argenté|argentée|argentés|argentées",
    "gold": "doré|dorée|dorés|dorées",
}
# Shades follow the colour in French ("bleu foncé") and precede it in English.
_SHADE_GROUPS = {
    "dark": "foncé|foncée|foncés|foncées",
    "light": "clair|claire|clairs|claires|pâle|pâles",
}
_PARKED = "garé|garée|garés|garées|stationné|stationnée|stationnés|stationnées"
_BALD = "chauve|chauves"
_BEARDED = "barbu|barbus"
# Hair descriptions: "aux cheveux longs et blonds" -> "with long blond hair".
_HAIR_GROUPS = {
    "long": "long|longs",
    "short": "court|courts",
    "curly": "frisé|frisés|bouclé|bouclés",
    "blond": "blond|blonds|blonde|blondes",
    "brown": "brun|bruns|châtain|châtains",
    "black": "noir|noirs",
    "red": "roux",
    "gray": "gris|grisonnants",
    "white": "blanc|blancs",
}
_HAIR_WORDS = {
    _norm(spelling): english
    for english, forms in _HAIR_GROUPS.items()
    for spelling in _spellings(forms)
}
_GROUPS = {
    **_OBJECTS,
    **_COLOR_GROUPS,
    **_SHADE_GROUPS,
    "parked": _PARKED,
    "bald": _BALD,
    "bearded": _BEARDED,
    "with a beard": "à barbe",
    "with a mustache": "à moustache",
    "small": "petit|petite|petits|petites",
    "big": "gros|grosse|grosses|grand|grande|grands|grandes",
    "walking": "marche|marchent|marchant|promène|promènent|se promène",
    "running": "court|courent|en courant|jogge",
    "driving": "roule|roulent|conduit|conduisent",
    "parking": "stationne|stationnent|se stationne|se gare",
    "arriving": "arrive|arrivent|arrivant",
    "entering": "entre dans|entrent dans|entre chez|rentre|rentrent",
    "leaving": "sort|sortent|sortant|part|partent|s'en va|quitte|quittent",
    "approaching": "approche|approchent|s'approche|s'approchent|s'approchant"
    "|s'approche de|s'approchent de|approche de",
    "approaching the": "s'approche du|s'approchent du|approche du",
    "carrying": "transporte|transportent|transporté|portant|tient|tiennent|qui porte|qui portent",
    "dropping off": "dépose|déposent",
    "dropping off a package": "dépose un colis|livre un colis|laisse un colis",
    "ringing the doorbell": "sonne|sonne à la porte",
    "knocking": "cogne|frappe",
    "on a bicycle": "à vélo|en vélo",
    "on a motorcycle": "à moto|en moto",
    "on foot": "à pied",
    "with": "avec|qui a|qui ont",
    "without": "sans",
    "only": "seulement|uniquement",
    "next to": "à côté de|à côté des",
    "next to the": "à côté du",
    "near": "près de|près des|proche de",
    "near the": "près du|proche du",
    "behind": "derrière",
    "in front of": "devant",
    "towards": "vers",
    "in": "dans",
    "on": "sur",
    "under": "sous",
    "between": "entre",
    "at": "à",
    "at the": "au|aux",
    "of": "de",
    "of the": "du|de la",
    "the": "le|la|les",
    "a": "un|une",
    "their": "son|sa|ses|leur|leurs",
    "is": "est",
    "are": "sont",
    "and": "et",
    "or": "ou",
    "two": "deux",
    "three": "trois",
    "four": "quatre",
    "five": "cinq",
    "eight": "huit",
    "ten": "dix",
    "not": "pas|ne pas",
    "no": "aucun|aucune|pas de",
    "nothing": "rien",
    "nobody": "personne ne",
    "never": "jamais",
    "nowhere": "nulle part",
}
_DROP = "\0"

_VISUAL = {
    **{
        _norm(spelling): english
        for english, forms in _GROUPS.items()
        for spelling in _spellings(forms)
    },
    # Elided articles and pronouns end with an apostrophe and attach to the next word.
    "l'": "the ",
    "d'": "of ",
    "pas d'": "no ",
    "personne n'": "nobody ",
    "porte un": "carrying a",
    "porte une": "carrying a",
    "porte des": "carrying",
    "porte le": "carrying the",
    "porte la": "carrying the",
    "porte les": "carrying the",
    "porte son": "carrying their",
    "porte sa": "carrying their",
    "porte ses": "carrying their",
    "portent des": "carrying",
    # Words with no useful English equivalent for CLIP are removed with their spacing.
    "des": _DROP,
    "ne": _DROP,
    "n'": _DROP,
    "qu'": _DROP,
    # "homme qui marche" reads better for CLIP as "man walking" than "man who walking".
    "qui": _DROP,
    "s'": _DROP,
    # French phrases English borrowed whole stay as written, and are no evidence of French.
    "cul de sac": "cul de sac",
    "cul-de-sac": "cul-de-sac",
    "film noir": "film noir",
    "à la carte": "à la carte",
    "à la mode": "à la mode",
}


# Longest phrases win. Hyphens extend a token; apostrophes end an elision ("l'auto").
_VISUAL_TOKEN_CHARS = r"[\w\-]"


def _phrase_pattern(phrases: Iterable[str]) -> str:
    """Whole-phrase alternation; apostrophes match either form and spaces any whitespace."""
    alternatives = []
    for phrase in sorted(set(phrases), key=len, reverse=True):
        body = re.escape(phrase).replace("'", "['’]").replace(r"\ ", r"\s+")
        # An elided form ("l'") is followed directly by the next word.
        end = "" if phrase.endswith("'") else rf"(?!{_VISUAL_TOKEN_CHARS})"
        alternatives.append(body + end)
    return rf"(?<!{_VISUAL_TOKEN_CHARS})(?:" + "|".join(alternatives) + ")"


_VISUAL_PATTERN = re.compile(_phrase_pattern(_VISUAL), re.IGNORECASE)
# Words that are also common English, Dutch or German words are not evidence of French on
# their own.
_SHARED_WORDS = frozenset(
    {
        "anorak",
        "bermuda",
        "automobile",
        # Dutch or German words as well: "in de pantalon", "op het trottoir", "am Perron",
        # "in der Galerie", "vor der Barriere", "in der Allee", "in der Sonne", "het gazon",
        # "Autobus", "Blouson", Dutch "barrière", "individu", "tricot" and "pas" (only), and
        # German "Sa" (Saturday). Dutch "dans" and "vers" are in _NEEDS_FRENCH_DETERMINER.
        "allee",
        "allees",
        "autobus",
        "barriere",
        "barrière",
        "blouson",
        "blousons",
        "galerie",
        "gazon",
        "individu",
        "individus",
        "pantalon",
        "pantalons",
        "pas",
        "perron",
        "sa",
        "sonne",
        "tricot",
        "trottoir",
        "claire",
        "jean",
        "masque",
        "moustache",
        "quad",
        "short",
        "arrive",
        "au",
        "auto",
        "autos",
        "bonnet",
        "bonnets",
        "carton",
        "cartons",
        "char",
        "chars",
        "chat",
        "chats",
        "cloture",
        "conduit",
        "court",
        "de",
        "depose",
        "derriere",
        "des",
        "entree",
        "est",
        "et",
        "frappe",
        "grand",
        "grande",
        "grosse",
        "grosses",
        "impermeable",
        "la",
        "mauve",
        "mauves",
        "moto",
        "motos",
        "n'",
        "ne",
        "ours",
        "pale",
        "pales",
        "parka",
        "parking",
        "part",
        "passe",
        "petite",
        "pick-up",
        "pick-ups",
        "pickup",
        "pickups",
        "pull",
        "robe",
        "rue",
        "sans",
        "son",
        "sort",
        "sous",
        "terrain",
        "velo",
        "velos",
        "violet",
        "violette",
        "violettes",
    }
    # Words spelled the same in English ("taxi", "orange", "bus") are shared as well.
    | {phrase for phrase, english in _VISUAL.items() if phrase == english.lower()}
    | {"oranges", "rose", "roses", "beiges", "dame", "dames"}
)
# Articles are evidence of French only before another French word: "le chat", "l'auto", but
# not "le mans", "les paul" or "d'angelo".
_NEEDS_FRENCH_FOLLOWER = frozenset({"le", "les", "un", "une", "du", "de la", "aux", "l'", "d'"})
_COMMAND = re.compile(
    # "affiche de L'Oréal" is a poster and "montre de luxe" a watch: before a bare "de" or "d'"
    # these are nouns. The partitive "affiche de la neige", "affiche de l'eau" stays a command.
    r"^(?!(?:affiche|montre)\s+(?:de\s+(?!(?-i:la\s|l['’]))|d['’]))"
    r"(?:montre(?:-moi| moi)?|montrer|affiche(?:-moi| moi)?|afficher|trouve(?:-moi| moi)?|trouver"
    r"|cherche|chercher|recherche|rechercher|je cherche)"
    r"(?:\s+(?:tous les|toutes les|de la|les|des|du|un|une|le|la)(?=\s)|\s+(?:de\s+)?l['’](?=\w))?"
    r"(?:\s+(?:[ée]v[ée]nements|images|vid[ée]os|clips)\s+(?:de|avec|du|des|d['’](?=\w)))?"
    r"(?:\s+|$|(?<=['’]))",
    re.IGNORECASE,
)

_COLOR_FORMS = [spelling for forms in _COLOR_GROUPS.values() for spelling in _spellings(forms)]
_COLOR_WORDS = frozenset(_norm(form) for form in _COLOR_FORMS)
# Prepositions Dutch also has ("dans", "vers"), that join numbers ("2 à 3") or that English
# borrows ("sur ron", "entre nous"): French only before a French determiner or word, as in
# "chien dans la cour", "livreur à la porte" or "homme sur le toit".
_NEEDS_FRENCH_DETERMINER = frozenset({"dans", "vers", "à", "sur", "entre"})
_FRENCH_DETERMINERS = frozenset(
    "le la les l' un une du des au aux sa son ses leur leurs mon ma mes ce cet cette ces".split()
)
# English loanwords: French words English uses in names and set phrases ("pinot noir", "femme
# fatale", "mont blanc", "sur ron"). They are French only when corroborated, see detect_visual.
_LOANWORDS = (
    _COLOR_WORDS
    | frozenset(
        _norm(spelling)
        for spelling in _spellings(
            "camion|camions|petit|petits|gros|femme|femmes|homme|hommes|enfant|enfants"
            "|garçon|garçons|monsieur|messieurs|maison|sac|sacs|ou"
        )
    )
) - _SHARED_WORDS
# Words that only link French words, so they corroborate a loanword: "homme en noir".
_FRENCH_LINKS = frozenset("en il elle ils elles y très".split())
# Accents French uses and English, Dutch and German do not (Dutch and German diaereses excluded).
_FRENCH_ACCENTS = frozenset("éèêàâîôûùçœ")
_COLOR = _phrase_pattern(_COLOR_FORMS)
_SHADE = _phrase_pattern(
    spelling for forms in _SHADE_GROUPS.values() for spelling in _spellings(forms)
)
_OBJECT_FORMS = [spelling for forms in _OBJECTS.values() for spelling in _spellings(forms)]
_KNOWN_MAKES = VEHICLE_MAKES | VEHICLE_MAKE_ALIASES
# Vehicle makes and protected-name placeholders read as French around a loanword:
# "Tesla blanche", "<keep0> blanche".
_MAKE = re.compile(_phrase_pattern(_KNOWN_MAKES), re.IGNORECASE)
_KEPT = re.compile(r"<keep[0-9]+>")
_NOUN = _phrase_pattern([*_OBJECT_FORMS, *_KNOWN_MAKES])
# "camion rouge" -> "rouge camion", "voiture bleu foncé" -> "foncé bleu voiture",
# "chat noir et blanc" -> "noir et blanc chat", "auto garée" -> "garée auto",
# "homme chauve" -> "chauve homme".
_ADJECTIVE_AFTER_NOUN = re.compile(
    rf"(?P<noun>{_NOUN})\s+(?:(?P<color>{_COLOR})(?:\s+(?P<shade>{_SHADE}))?"
    rf"(?P<second>\s+et\s+{_COLOR})?"
    rf"|(?P<trait>{_phrase_pattern(_spellings('|'.join((_PARKED, _BALD, _BEARDED))))}))",
    re.IGNORECASE,
)
_CLOTHING = _phrase_pattern(
    spelling
    for english in (
        "coat",
        "jacket",
        "raincoat",
        "hoodie",
        "sweater",
        "cap",
        "beanie",
        "hat",
        "dress",
        "skirt",
        "uniform",
        "helmet",
        "bicycle helmet",
        "motorcycle helmet",
        "hood",
        "mask",
    )
    for spelling in _spellings(_OBJECTS[english])
)
# Items that take no "a" in English: "avec des lunettes" -> "wearing glasses".
_PLURAL_CLOTHING = _phrase_pattern(
    spelling
    for english in ("glasses", "sunglasses", "gloves", "boots", "pants", "jeans", "shorts")
    for spelling in _spellings(_OBJECTS[english])
)
_ONLY_WORD = r"(?P<only>(?:seulement|uniquement)\s+)?"
_WEARING_PLURAL = re.compile(
    rf"(?<![\w-])(?:qui\s+porte(?:nt)?|portant|porte(?:nt)?|avec|en|aux)\s+{_ONLY_WORD}"
    rf"(?:(?:des|les|ses|leurs|un|une|son|sa)\s+)?"
    rf"(?=(?:(?:{_SHADE})\s+)?(?:(?:{_COLOR})\s+)?{_PLURAL_CLOTHING})",
    re.IGNORECASE,
)
_HAIR = _phrase_pattern(_HAIR_WORDS)
_HAIR_PHRASE = re.compile(
    rf"(?<![\w-])(?P<with>(?:aux|avec\s+(?:des|les|de)|à|a)\s+)?cheveux\s+"
    rf"(?P<first>{_HAIR})(?:\s+(?:et\s+)?(?P<second>{_HAIR}))?",
    re.IGNORECASE,
)
_WEARING = re.compile(
    rf"(?<![\w-])(?:qui\s+porte(?:nt)?|portant|porte(?:nt)?|avec|en|au|à\s+la|a\s+la)\s+"
    rf"{_ONLY_WORD}(?:(?:un|une|le|la|son|sa)\s+)?(?=(?:(?:{_SHADE})\s+)?(?:(?:{_COLOR})\s+)?{_CLOTHING})",
    re.IGNORECASE,
)
# "personne en rouge" -> "person in red".
_DRESSED_IN = re.compile(rf"(?<![\w-])en(?=\s+{_COLOR})", re.IGNORECASE)
# The restrictive "ne ... que" means "only" and is not a negation: "il n'y a que des
# voitures" -> "seulement des voitures", "ne portant qu'un manteau" -> "portant seulement un
# manteau", "rien que des camions" -> "seulement des camions". A compound verb keeps only its
# participle: "n'a transporté qu'un sac" -> "transporté seulement un sac". "N'a pas qu'un sac"
# ("not only") stays a negation.
_ONLY = re.compile(
    r"(?<![\w-])(?:(?:il\s+)?n['’]\s*y\s+(?:a|avait|aura)"
    r"|(?:ne\s+|n['’]\s*)(?:(?:a|ont|avait|avaient|est|sont)\s+(?!(?:pas|plus|jamais|rien)\s))?"
    r"([^\W\d_][\w-]*)"
    r"|rien)\s+qu(?:e\s+|['’]\s*)",
    re.IGNORECASE,
)
# "qui ne porte pas de manteau" and "n'a plus de sac" keep their negation as "sans".
_NEGATED_HAVE = re.compile(
    r"(?<![\w-])(?:qui\s+)?(?:ne\s+|n['’]\s*)"
    r"(?:porte|portent|a|ont|transporte|transportent|tient|tiennent)\s+(?:pas|plus)"
    r"(?:\s+(?:de|du|des|un|une|le|la|les|son|sa|ses)\s+|\s+d['’]\s*)",
    re.IGNORECASE,
)
# "il n'y a plus de voiture" -> "pas de voiture".
_NO_MORE = re.compile(
    r"(?<![\w-])(?:il\s+)?n['’]\s*y\s+(?:a|avait)\s+plus\s+(?=de\s|d['’])", re.IGNORECASE
)
# "ne marche plus" is "no longer walking". On its own, "plus" would read as "more".
_NE_VERB_PLUS = re.compile(
    r"(?<![\w-])(?:ne\s+|n['’]\s*)([^\W\d_][\w-]*)\s+plus(?![\w-])", re.IGNORECASE
)
# The two-part negation "ne court pas" becomes "pas court" ("not running").
_NE_VERB_PAS = re.compile(
    r"(?<![\w-])(?:ne\s+|n['’]\s*)([^\W\d_][\w-]*)\s+(pas|jamais)(?![\w-])", re.IGNORECASE
)


def _swap_adjective(match: re.Match[str]) -> str:
    if match["trait"]:
        return f"{match['trait']} {match['noun']}"
    color = match["color"] + (match["second"] or "")
    if match["shade"]:
        color = f"{match['shade']} {color}"
    return f"{color} {match['noun']}"


def _hair(match: re.Match[str]) -> str:
    # IGNORECASE also matches Unicode case folds ("griſ", "LİVREUR") that are not keys; such a
    # word keeps its spelling.
    words = [
        _HAIR_WORDS.get(_norm(match[name]), match[name])
        for name in ("first", "second")
        if match[name]
    ]
    # English puts length before colour: "cheveux blonds et longs" -> "long blond hair".
    words.sort(key=lambda word: word not in {"long", "short"})
    return ("with " if match["with"] else "") + " ".join(words) + " hair"


def _only(match: re.Match[str]) -> str:
    return (f"{match[1]} " if match[1] else "") + "seulement "


def _wearing(match: re.Match[str], article: str) -> str:
    return "wearing " + ("only " if match["only"] else "") + article


def strip_command(query: str) -> str:
    return _COMMAND.sub("", query)


# Placeholders keep English produced by a rule from being read again as French
# ("cheveux courts" -> "short hair" must not become "shorts hair").
_HELD = re.compile("\x01([0-9]+)\x01")
# "a" from "un"/"une" before a vowel sound: "un parapluie" -> "an umbrella".
_INDEFINITE = re.compile(r"(?<![\w'’-])a(?=\s+(?:[aeioAEIO]|umbrella))")


def translate_visual(query: str) -> str:
    held: list[str] = []

    def hold(text: str) -> str:
        held.append(text)
        return f"\x01{len(held) - 1}\x01"

    query = _ONLY.sub(_only, query.replace("\x01", ""))
    query = _NO_MORE.sub("pas ", query)
    query = _NEGATED_HAVE.sub("sans ", query)
    query = _NE_VERB_PAS.sub(r"\2 \1", query)
    query = _NE_VERB_PLUS.sub(lambda match: f"{hold('no longer')} {match[1]}", query)
    query = _HAIR_PHRASE.sub(lambda match: hold(_hair(match)), query)
    query = _ADJECTIVE_AFTER_NOUN.sub(_swap_adjective, query)
    # Held, so the generated "a" is not read as an English determiner by the homograph rule.
    query = _WEARING_PLURAL.sub(lambda match: hold(_wearing(match, "")), query)
    query = _WEARING.sub(lambda match: hold(_wearing(match, "a ")), query)
    query = _DRESSED_IN.sub("in", query)

    def replace(match: re.Match[str]) -> str:
        phrase = _phrase(match)
        english = _VISUAL.get(phrase, phrase)
        return match[0] if english == phrase or _preserve_homograph(match) else english

    query = re.sub(rf"{_DROP}[^\S\n]*", "", _VISUAL_PATTERN.sub(replace, query))
    query = _HELD.sub(lambda match: held[int(match[1])], query)
    return _INDEFINITE.sub("an", query)


_NUMBERS = {
    word: number
    for number, word in enumerate(
        "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze "
        "quinze seize dix-sept dix-huit dix-neuf vingt vingt-et-un vingt-deux vingt-trois "
        "vingt-quatre".split()
    )
}
_NUMBERS.update(
    {
        "une": 1,
        "vingt et un": 21,
        "trente": 30,
        "quarante": 40,
        "quarante-cinq": 45,
        "cinquante": 50,
        "soixante": 60,
        "soixante-douze": 72,
    }
)
_WEEKDAYS = dict(
    zip(
        "lundi mardi mercredi jeudi vendredi samedi dimanche".split(),
        "monday tuesday wednesday thursday friday saturday sunday".split(),
        strict=True,
    )
)
_MONTHS = dict(
    zip(
        "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
        "january february march april may june july august september october november december".split(),
        strict=True,
    )
)
_MONTHS.update(
    {
        "janv": "january",
        "févr": "february",
        "fév": "february",
        "avr": "april",
        "juil": "july",
        "sept": "september",
        "oct": "october",
        "nov": "november",
        "déc": "december",
    }
)
_UNITS = {
    "minute": "minute",
    "minutes": "minute",
    "heure": "hour",
    "heures": "hour",
    "jour": "day",
    "jours": "day",
    "journée": "day",
    "journées": "day",
    "semaine": "week",
    "semaines": "week",
    "mois": "month",
}
# Abbreviations are only units after "il y a"; elsewhere "14 h" is a clock time.
_AGO_UNITS = {**_UNITS, "min": "minute", "h": "hour", "demi-heure": "half hour"}
_SPANS = {
    "aujourd'hui": "today",
    "hier": "yesterday",
    "avant-hier": "2 days ago",
    "avant hier": "2 days ago",
    "cette nuit": "recent_overnight",
    "nuit dernière": "last night",
    "nuit passée": "last night",
    "dernière nuit": "last night",
    "hier soir": "yesterday evening",
    "hier matin": "yesterday morning",
    "hier après-midi": "yesterday afternoon",
    "ce matin": "this morning",
    "cet après-midi": "this afternoon",
    "ce soir": "this evening",
    "cette semaine": "this week",
    "semaine dernière": "last week",
    "semaine passée": "last week",
    "ce week-end": "this weekend",
    "ce weekend": "this weekend",
    "cette fin de semaine": "this weekend",
    "week-end dernier": "last weekend",
    "weekend dernier": "last weekend",
    "week-end passé": "last weekend",
    "weekend passé": "last weekend",
    "fin de semaine dernière": "last weekend",
    "fin de semaine passée": "last weekend",
    # English parses "last month" as the previous elapsed month, not the calendar month.
    "mois dernier": "last month",
    "mois passé": "last month",
    "matin": "morning",
    "matinée": "morning",
    "après-midi": "afternoon",
    "soir": "evening",
    "soirée": "evening",
}
_BOUNDS = {
    "à": "at",
    "vers": "around",
    "autour de": "around",
    "aux alentours de": "around",
    "depuis": "since",
    "dès": "since",
    "à partir de": "since",
    "après": "after",
    "avant": "before",
    "jusqu'à": "until",
}


def _lookup(table: dict[str, str]) -> dict[str, str]:
    return {_key(word): value for word, value in table.items()}


def _alternatives(terms: Iterable[str]) -> str:
    spellings = {spelling for term in terms for spelling in (term, _unaccented(term))}
    return (
        "(?:"
        + "|".join(
            re.escape(term).replace("'", "['’]").replace(r"\ ", " ")
            for term in sorted(spellings, key=len, reverse=True)
        )
        + ")"
    )


_NUMBER_KEYS = {_key(word): number for word, number in _NUMBERS.items()}
# The first twelve entries of _MONTHS are the full names in calendar order.
_MONTH_NUMBERS = {english: number for number, english in enumerate(list(_MONTHS.values())[:12], 1)}
_WEEKDAY_KEYS = _lookup(_WEEKDAYS)
_MONTH_KEYS = _lookup(_MONTHS)
_UNIT_KEYS = _lookup(_AGO_UNITS)
_SPAN_KEYS = _lookup(_SPANS)
_BOUND_KEYS = _lookup(_BOUNDS)

_QTY = rf"(?:[0-9]{{1,6}}|quelques|{_alternatives(_NUMBERS)})"
_UNIT = _alternatives(_UNITS)
_AGO_UNIT = _alternatives(_AGO_UNITS)
_HOUR = rf"(?:[01]?[0-9]|2[0-3]|{_alternatives(w for w, n in _NUMBERS.items() if n <= 23)})"
# 15:30, 15h30, 15h, 15 h 30, 15 h, 15 heures, 15 heures 30, midi, minuit.
_CLOCK = (
    rf"(?:{_HOUR}(?::[0-5][0-9]| ?h(?: ?[0-5][0-9])?| heures?(?: [0-5][0-9])?)"
    r"|midi|minuit)"
)
_CLOCK_PARTS = re.compile(rf"(?P<hour>{_HOUR})(?:(?::| ?h ?| heures? ?)(?P<minute>[0-5][0-9])?)?")
_CLOCK_OR_HOUR = rf"(?:{_CLOCK}|{_HOUR})"
# "du soir" and "de l'après-midi" move 1-11 h to the afternoon; "du matin" and
# "de la nuit" keep them. They are part of the clock, so they never reach the visual text.
_MERIDIEM_WORDS = r"(?:du matin|du soir|de la nuit|de l['’]apr[eè]s-midi)"


def _meridiem(name: str) -> str:
    return rf"(?: (?P<{name}>{_MERIDIEM_WORDS}))?"


_RANGE_LINK = r"(?:et|à|a|au|jusqu['’]à|jusqu['’]a)"
# A range needs a clock marker ("h", "heures", ":", "midi", "du soir") on one side, so counts
# and dates are never clock times: "de deux à huit personnes", "du 2 au 5 mars".
_CLOCK_RANGE = (
    r"(?:entre|de|du) "
    rf"(?=(?:{_CLOCK}(?: {_MERIDIEM_WORDS})?|{_HOUR} {_MERIDIEM_WORDS}) {_RANGE_LINK} "
    rf"|{_HOUR} {_RANGE_LINK} (?:{_CLOCK}|{_HOUR} {_MERIDIEM_WORDS})(?!\S))"
    rf"(?P<start>{_CLOCK_OR_HOUR}){_meridiem('start_meridiem')} "
    rf"{_RANGE_LINK} (?P<end>{_CLOCK_OR_HOUR}){_meridiem('end_meridiem')}"
)
_CLOCK_BOUND = rf"(?P<bound>{_alternatives(_BOUNDS)}) (?P<clock>{_CLOCK}){_meridiem('meridiem')}"
# A compact clock is a time even without a preposition: "15h30", "15h", "15 h 30".
# A spaced hour needs a qualifier to be a time on its own: "9 h du matin".
_DIGIT_HOUR = r"(?:[01]?[0-9]|2[0-3])"
_BARE_CLOCK = (
    rf"(?P<bare>{_DIGIT_HOUR}h(?:[0-5][0-9])?|{_DIGIT_HOUR} h [0-5][0-9]){_meridiem('bare_meridiem')}"
    rf"|(?P<spaced>{_HOUR}(?: h| heures?)(?: [0-5][0-9])?) (?P<spaced_meridiem>{_MERIDIEM_WORDS})"
)
_LAST = r"derni(?:er|ers|ère|ères|ere|eres)"
_DURATION = (
    rf"il y a (?P<ago>{_QTY}) ?(?P<ago_unit>{_AGO_UNIT})"
    rf"|(?:(?:dans|pendant|durant|sur|depuis|au cours) )?(?:(?:les|des|ces) (?P<rolling>{_QTY})"
    rf"|(?:de )?(?:la|le)) {_LAST} (?P<rolling_unit>{_UNIT})"
    rf"|depuis (?P<since>{_QTY}) (?P<since_unit>{_UNIT})(?!(?: [0-9]| {_MERIDIEM_WORDS}))"
)
# Day-first numeric dates without a French word ("2-3-2026", "12/3") are no evidence of French.
_BARE_DMY = re.compile(r"[0-9]{1,2}([-/])[0-9]{1,2}(?:\1[0-9]{2,4})?")
_WEEKDAY = _alternatives(_WEEKDAYS)
_MONTH = _alternatives(_MONTHS)
_WEEKDAY_RANGE = (
    rf"(?:(?:de|du|entre) )?(?P<first>{_WEEKDAY}) (?:au|à|a|et|jusqu'à|jusqu'a|jusqu'au) "
    rf"(?P<last>{_WEEKDAY})"
)
_DAY = (
    # "Mardi gras" is a feast, also in English, not this week's Tuesday.
    rf"(?:(?P<modifier>le|ce) )?(?P<weekday>{_WEEKDAY})(?! gras(?!\S))"
    rf"(?: (?P<post>derni(?:er|ère|ere)|pass(?:é|e|ée|ee)))?"
)
_DAY_NUMBER = r"(?:1er|premier|[0-9]{1,2})"
# "du 2 au 5 mars", "entre le 28 novembre et le 1er décembre 2026", "du 28 décembre 2025 au
# 3 janvier 2026".
_DATE_RANGE = (
    rf"(?:du|de|entre(?: le)?) (?P<first_day>{_DAY_NUMBER})"
    rf"(?: (?P<first_month>{_MONTH})(?P<first_year> [0-9]{{4}})?)? "
    rf"(?:au|à|a|et(?: le)?|jusqu['’]au) (?P<last_day>{_DAY_NUMBER}) (?P<last_month>{_MONTH})"
    rf"(?P<range_year> [0-9]{{4}})?"
)
# Before a date these bound it instead of naming the day: "avant le 2 décembre".
_DATE_CUTOFFS = {
    **{
        term + article: _BOUNDS[term]
        for term in ("depuis", "dès", "après", "avant")
        for article in ("", " le")
    },
    "à partir du": "since",
    "à partir de": "since",
    "jusqu'au": "until",
    "jusqu'à": "until",
}
_DATE_CUTOFF_KEYS = _lookup(_DATE_CUTOFFS)
_DATE_CUTOFF = _alternatives(_DATE_CUTOFFS)
_MONTH_DAY = (
    rf"(?:(?P<date_bound>{_DATE_CUTOFF}) |le )?(?:{_WEEKDAY} )?"
    rf"(?P<month_day>{_DAY_NUMBER}) (?P<month_name>{_MONTH})(?P<date_year> [0-9]{{4}})?"
)
# Month forms English or German share are no evidence of French: "2 oct", "15 nov", "15 Mai".
_SHARED_MONTH_DAY = re.compile(r"[0-9]{1,2} (?:sept|oct|nov|dec|mai)(?: [0-9]{4})?")
_DMY = (
    rf"(?:(?P<dmy_bound>{_DATE_CUTOFF}) |le )?"
    r"(?P<day>[0-9]{1,2})(?P<sep>[-/])(?P<month>[0-9]{1,2})"
    r"(?:(?P=sep)(?P<year>[0-9]{4}|[0-9]{2}))?"
)
# Without a year, article or cutoff, a hyphenated pair before a unit or noun is a count:
# "il y a 2-3 jours", "2-3 personnes".
_QUANTITY_FOLLOWER = re.compile(rf" (?:{_AGO_UNIT}|{_NOUN})(?!\S)")
_MONTH_SPAN = (
    rf"(?P<prep>(?:en|durant|pendant|au mois de) |au mois d['’])(?P<span_month>{_MONTH})"
    rf"(?P<span_year> [0-9]{{4}})?"
)
# "depuis hier" runs to now. "avant hier" stays the day before yesterday, and "depuis hier
# soir" stays that evening.
_DAY_CUTOFF = (
    r"(?:(?P<day_bound>depuis|d[èe]s|apr[èe]s|avant(?! hier)|jusqu['’][àa]) "
    r"|(?P<day_from>[àa] partir d['’]))"
    r"(?P<bound_day>aujourd['’]hui|hier|avant-hier)"
    r"(?! (?:matin|soir|apr[èe]s-midi)(?!\S))"
)
_NAMED_SPAN = (
    # "depuis hier soir" is that evening, as English reads "since yesterday evening".
    r"(?P<span_since>(?:depuis|dès|[àa] partir de) |[àa] partir d['’])?"
    r"(?:(?:le|la|en|dans la|durant la|pendant la|au cours de la) |l['’])?"
    rf"(?P<span>{_alternatives(_SPANS)})"
)
_TEMPORAL_PATTERN = re.compile(
    r"(?<!\S)(?:"
    + "|".join(
        (
            _DATE_RANGE,
            _CLOCK_RANGE,
            # Before clock bounds, so "depuis 2 heures" is a duration and "depuis 14 h" a time.
            _DURATION,
            _CLOCK_BOUND,
            _WEEKDAY_RANGE,
            _MONTH_DAY,
            _MONTH_SPAN,
            _DMY,
            _DAY_CUTOFF,
            _NAMED_SPAN,
            _DAY,
            _BARE_CLOCK,
        )
    )
    + r")(?!\S)"
)
# The hours of a named part of the day ("hier soir", "cette nuit"), as temporal.py checks them.
_DAYPART_HOURS = {
    "morning": range(5, 12),
    "afternoon": range(12, 18),
    "evening": range(18, 24),
    "night": (*range(18, 24), *range(6)),
}


def _hour_minute(value: str) -> tuple[int, int, bool]:
    """Hour, minute and whether the hour is fixed: named, 24-hour or with a leading zero."""
    value = _key(value)
    if value in {"midi", "minuit"}:
        return (12 if value == "midi" else 0), 0, True
    parts = _CLOCK_PARTS.fullmatch(value)
    assert parts is not None
    hour = _NUMBER_KEYS.get(parts["hour"])
    hour = int(parts["hour"]) if hour is None else hour
    return hour, int(parts["minute"] or 0), parts["hour"].startswith("0") or not 1 <= hour <= 12


# The parts of the day each clock qualifier fits: "cette nuit à 3 h du matin" agrees,
# "cet après-midi à 3 h du soir" does not.
_QUALIFIER_PARTS = {
    "matin": ("morning", "night"),
    "apres-midi": ("afternoon",),
    "soir": ("evening", "night"),
    "nuit": ("night", "evening"),
}


def _qualifier(meridiem: str) -> str:
    return next(word for word in _QUALIFIER_PARTS if word in _key(meridiem))


def _resolve(
    value: str, meridiem: str | None = None, daypart: str | None = None, *, range_end: bool = False
) -> tuple[int, int]:
    """Read a clock in the half of the day its qualifier or the query's part of the day names."""
    hour, minute, fixed = _hour_minute(value)
    closing = range_end and minute == 0
    if meridiem:
        qualifier = _qualifier(meridiem)
        if daypart is not None and daypart not in _QUALIFIER_PARTS[qualifier]:
            raise ValueError("The search contains conflicting daypart qualifiers")
        # "8 h du soir" is 20:00 and "11 h de la nuit" 23:00. "8 h du matin", "3 h de la nuit",
        # "12 h du soir" and "0 h du soir" stay as written.
        later = qualifier in {"soir", "apres-midi"} or (
            qualifier == "nuit" and hour >= 6 and not (closing and hour == 6)
        )
        if later and 1 <= hour < 12:
            if fixed:
                # A leading zero is a 24-hour clock: "07:00 du soir" contradicts itself.
                raise ValueError("Explicit clock time conflicts with its daypart qualifier")
            hour += 12
        night_hours = (*_DAYPART_HOURS["night"], 6) if closing else _DAYPART_HOURS["night"]
        if (
            (qualifier == "matin" and hour > 12)
            or (qualifier == "apres-midi" and (hour > 18 or (hour == 18 and not closing)))
            or (qualifier == "soir" and 13 <= hour < 18)
            or (qualifier == "nuit" and hour not in night_hours)
        ):
            raise ValueError("Explicit clock time conflicts with its daypart qualifier")
    if daypart is not None:
        hours = _DAYPART_HOURS[daypart]
        # A range may end on the hour that closes the part: "ce matin entre 10 h et midi".
        allowed = (*hours, (hours[-1] + 1) % 24) if closing else hours
        if not (meridiem or fixed):
            # "hier soir à 8 h" is 20:00; "hier soir à 08 h" and "à 20 h" are explicit.
            hour = next((h for h in allowed if h % 12 == hour % 12), hour)
        if hour not in allowed:
            raise ValueError(f"Explicit clock time conflicts with the {daypart} daypart")
    return hour, minute


def _time(hour: int, minute: int) -> str:
    return f"{hour}:{minute:02d}"


def _quantity(value: str) -> tuple[str, bool]:
    """Return an English quantity and whether the unit is plural."""
    if value == "quelques":
        return "few ", True
    number = _NUMBER_KEYS.get(_key(value))
    number = int(value) if number is None else number
    return f"{number} ", number != 1


def _units(unit: str, plural: bool) -> str:
    english = _UNIT_KEYS[_key(unit)]
    return english + "s" if plural else english


def _day_number(value: str) -> int:
    return 1 if value in {"1er", "premier"} else int(value)


def _daypart(fields: dict[str, str | None]) -> str | None:
    """The part of the day a named span gives to a clock in the same query."""
    if not fields["span"]:
        return None
    alias = _SPAN_KEYS[_key(fields["span"])]
    if alias in {"last night", "recent_overnight"}:
        return "night"
    part = alias.rpartition(" ")[2]
    return part if part in _DAYPART_HOURS else None


def _is_clock(query: str, match: re.Match[str], fields: dict[str, str | None]) -> bool:
    if fields["bound"]:
        # Unaccented "a" is also English; accept it only before a numeric clock.
        return fields["bound"] != "a" or fields["clock"][0].isdigit()
    if fields["bare"]:
        # "2h ago" and "last 2h" are English durations, not a French time of day.
        before, after = query[: match.start()], query[match.end() :]
        return not (before.endswith(("last ", "past ")) or after.split(" ")[:2] == ["", "ago"])
    return bool(fields["start"] or fields["spaced"])


def _clock_range(fields: dict[str, str | None], daypart: str | None) -> str:
    start_meridiem, end_meridiem = fields["start_meridiem"], fields["end_meridiem"]
    end_hour, end_minute = _resolve(fields["end"], end_meridiem, daypart, range_end=True)
    start_hour, _, start_fixed = _hour_minute(fields["start"])
    if end_meridiem and not start_meridiem and not start_fixed:
        end_raw = _hour_minute(fields["end"])[0]
        if start_hour <= end_raw < 12:
            # One qualifier at the end covers both bounds in the same half of the day:
            # "entre 7 h et 9 h du soir" is 19:00-21:00, "entre 1 h et 3 h de la nuit" is
            # 01:00-03:00. A fixed start ("07:00", "23 h") or noon end ("midi") is read as written.
            start_meridiem = end_meridiem
        elif start_hour > end_raw and _qualifier(end_meridiem) in {"matin", "nuit"} and start_hour < 12:
            # A range that ends early in the morning starts the evening before: "entre 11 h et
            # 2 h de la nuit" is 23:00-02:00. "entre 11 h et 2 h de l'après-midi" is
            # 11:00-14:00.
            start_meridiem = "du soir"
    start_hour, start_minute = _resolve(fields["start"], start_meridiem, daypart)
    if (
        fields["start_meridiem"]
        and not end_meridiem
        and daypart is None
        and not _hour_minute(fields["end"])[2]
    ):
        # One qualifier at the start puts the end at its next occurrence: "de 7 h du soir à
        # 9 h" is 19:00-21:00, "de 10 h du soir à 2 h" ends at 02:00.
        end_hour = min(
            (end_hour % 12, end_hour % 12 + 12),
            key=lambda hour: ((hour - start_hour) * 60 + end_minute - start_minute - 1) % 1440,
        )
    return f"between {_time(start_hour, start_minute)} and {_time(end_hour, end_minute)}"


def _qualified(alias: str) -> str:
    """Mark a part of the day so temporal.py composes it with a clock: "yesterday @evening"."""
    prefix, space, part = alias.rpartition(" ")
    return f"{prefix}{space}@{part}" if part in {"morning", "afternoon", "evening"} else alias


def _alias(
    query: str, match: re.Match[str], fields: dict[str, str | None], daypart: str | None
) -> str:
    """Canonical English syntax for one match."""
    if fields["last_day"]:
        last_month = _MONTH_KEYS[_key(fields["last_month"])]
        first_month = _MONTH_KEYS[_key(fields["first_month"] or fields["last_month"])]
        first_year, last_year = fields["first_year"], fields["range_year"]
        # A range whose months run backwards crosses New Year: "du 28 décembre au 3 janvier
        # 2026" starts in 2025, "du 28 décembre 2025 au 3 janvier" ends in 2026.
        turn = int(_MONTH_NUMBERS[last_month] < _MONTH_NUMBERS[first_month])
        if last_year and not first_year:
            first_year = f" {int(last_year) - turn}"
        elif first_year and not last_year:
            last_year = f" {int(first_year) + turn}"
        first_day, last_day = _day_number(fields["first_day"]), _day_number(fields["last_day"])
        try:
            # A leap year stands in for a missing year, so "du 29 février" stays valid.
            date(int(first_year or 2000), _MONTH_NUMBERS[first_month], first_day)
            date(int(last_year or 2000), _MONTH_NUMBERS[last_month], last_day)
        except ValueError:
            # "du 31 novembre au 2 décembre" must not quietly search 2 December alone.
            return "invalid_local_date"
        return (
            f"from {first_day} {first_month}{first_year or ''} "
            f"to {last_day} {last_month}{last_year or ''}"
        )
    if fields["start"]:
        return _clock_range(fields, daypart)
    if fields["ago_unit"]:
        if _key(fields["ago_unit"]) == "demi-heure":
            return "half an hour ago"
        quantity, plural = _quantity(fields["ago"])
        return f"{quantity}{_units(fields['ago_unit'], plural)} ago"
    if fields["rolling_unit"]:
        if fields["rolling"]:
            quantity, plural = _quantity(fields["rolling"])
            return f"last {quantity}{_units(fields['rolling_unit'], plural)}"
        # "1" keeps "la dernière semaine" rolling instead of the calendar "last week".
        return f"last 1 {_units(fields['rolling_unit'], False)}"
    if fields["since_unit"]:
        quantity, plural = _quantity(fields["since"])
        return f"last {quantity}{_units(fields['since_unit'], plural)}"
    if fields["bound"]:
        bound = _BOUND_KEYS[_key(fields["bound"])]
        clock, meridiem = fields["clock"], fields["meridiem"]
        # "avant minuit" ends the day; 00:00 would be its start and leave no time.
        if bound in {"before", "until"} and _resolve(clock, meridiem) == (0, 0):
            clock, meridiem = "23:59", None
        return f"{bound} {_time(*_resolve(clock, meridiem, daypart))}"
    if fields["first"]:
        first, last = _WEEKDAY_KEYS[_key(fields["first"])], _WEEKDAY_KEYS[_key(fields["last"])]
        return f"from {first} to {last}"
    if fields["month_name"]:
        year = fields["date_year"] or ""
        day = f"{_day_number(fields['month_day'])} {_MONTH_KEYS[_key(fields['month_name'])]}{year}"
        cutoff = _DATE_CUTOFF_KEYS.get(_key(fields["date_bound"] or ""))
        return f"@{cutoff} {day}" if cutoff else f"on {day}"
    if fields["span_month"]:
        year = fields["span_year"] or ""
        return f"in {_MONTH_KEYS[_key(fields['span_month'])]}{year}"
    if fields["sep"]:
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
        # "avant le 03-12-2026" bounds the search as "avant le 3 décembre 2026" does.
        cutoff = _DATE_CUTOFF_KEYS.get(_key(fields["dmy_bound"] or ""))
        return f"@{cutoff} {anchor}" if cutoff else anchor
    if fields["bound_day"]:
        bound = "since" if fields["day_from"] else _BOUND_KEYS[_key(fields["day_bound"])]
        return f"@{bound} {_SPAN_KEYS[_key(fields['bound_day'])]}"
    if fields["span"]:
        alias = _SPAN_KEYS[_key(fields["span"])]
        if fields["span_since"] and alias != "recent_overnight":
            # English composes "since" with a plain part of the day, not with "@evening".
            return f"since {alias}"
        return _qualified(alias)
    if fields["weekday"]:
        weekday = _WEEKDAY_KEYS[_key(fields["weekday"])]
        if fields["post"]:
            return f"last {weekday}"
        return {None: "", "le": "on ", "ce": "this "}[fields["modifier"]] + weekday
    if fields["bare"]:
        return f"at {_time(*_resolve(fields['bare'], fields['bare_meridiem'], daypart))}"
    return f"at {_time(*_resolve(fields['spaced'], fields['spaced_meridiem'], daypart))}"


def _skipped(query: str, match: re.Match[str], fields: dict[str, str | None]) -> bool:
    """Whether a match is left to the native parser or to the visual text."""
    if fields["bound"] or fields["bare"]:
        return not _is_clock(query, match, fields)
    if fields["ago_unit"] and _key(fields["ago_unit"]) == "demi-heure":
        return _key(fields["ago"]) not in {"un", "une", "1"}
    if (
        fields["sep"] == "-"
        and not (fields["year"] or fields["dmy_bound"] or match[0].startswith("le "))
        and _QUANTITY_FOLLOWER.match(query, match.end())
    ):
        return True
    # An English "on" marks a slash date for the native parser, even with French visual terms.
    before = query[max(0, match.start() - 4) : match.start()]
    return fields["sep"] == "/" and before in {"on ", " on "}


def _aliases(query: str) -> Iterator[tuple[re.Match[str], str]]:
    found = [(match, match.groupdict()) for match in _TEMPORAL_PATTERN.finditer(query)]
    found = [(match, fields) for match, fields in found if not _skipped(query, match, fields)]
    daypart = None
    if any(_is_clock(query, match, fields) for match, fields in found):
        # A named part of the day sets the half of the day of a clock: "hier soir à 8 h". Two
        # of them leave the clock's day unknown, even when they agree: "hier soir et ce soir à
        # 8 h".
        parts = [part for _, fields in found if (part := _daypart(fields))]
        if len(parts) > 1:
            raise ValueError("The search contains conflicting daypart qualifiers")
        daypart = next(iter(parts), None)
    for match, fields in found:
        yield match, _alias(query, match, fields, daypart)


def temporal_aliases(query: str) -> Iterator[tuple[int, int, str]]:
    """Yield source spans and canonical temporal syntax over normalized whitespace tokens."""
    for match, alias in _aliases(query):
        yield match.start(), match.end(), alias


def _phrase(match: re.Match[str]) -> str:
    return _norm(match[0])


_ENGLISH_CONTEXT = {
    "auto": re.compile(r"\s+(?:parts|insurance|shop|repair|body)\b", re.IGNORECASE),
    "jean": re.compile(r"\s+(?:jackets?|shirts?|skirts?|vests?|shorts|overalls)\b", re.IGNORECASE),
    # "pickup truck" and "parking lot" are already English and must not become "pickup truck
    # truck" or "parking lot lot"; neither must "pickup parking lot".
    **dict.fromkeys(
        ("pickup", "pick-up"),
        re.compile(r"\s+(?:trucks?|parking|lots?|area|spot|zone)\b", re.IGNORECASE),
    ),
    "parking": re.compile(r"\s+(?:lots?|spaces?|spots?|garages?|meters?)\b", re.IGNORECASE),
}
# French words that are also English words stay English after an English determiner
# ("a jean jacket", "the court", "my son", "a robe"). French "il a" / "qui a" is not one.
_ENGLISH_HOMOGRAPHS = frozenset(
    {
        "anorak",
        "automobile",
        "bermuda",
        "bonnet",
        "bonnets",
        "carton",
        "cartons",
        "char",
        "chars",
        "chat",
        "chats",
        "claire",
        "cloture",
        "court",
        "dame",
        "dames",
        "derriere",
        "entree",
        "grand",
        "grande",
        "impermeable",
        "jean",
        "masque",
        "mauve",
        "ours",
        "pale",
        "pales",
        "parka",
        "parking",
        "part",
        "petite",
        "pull",
        "quad",
        "robe",
        "rose",
        "roses",
        "rue",
        "short",
        "son",
        "sort",
        "terrain",
        "violet",
    }
)
_AFTER_ENGLISH_DETERMINER = re.compile(
    r"(?<!\bqui )(?<!\bil )(?<!\belle )(?<!\bon )"
    r"\b(?:a|an|the|this|that|these|those|my|his|her|their|our|your|some)\s+$",
    re.IGNORECASE,
)
# English subjects before shared verbs keep them English ("they arrive").
_ENGLISH_BEFORE = {
    **{
        verb: re.compile(r"\b(?:who|she|he|they|we|you|i|to|will|can)\s+$", re.IGNORECASE)
        for verb in ("arrive", "court", "part", "passe", "sort", "conduit")
    },
    # The make-up: "woman wearing rouge". The colour follows a French noun instead.
    "rouge": re.compile(r"\b(?:wearing|wears|wore|with|and|some|her|the|a)\s+$", re.IGNORECASE),
}
_VEHICLE_WORDS = (
    OBJECT_FILTER_WORDS["vehicle"]
    | _KNOWN_MAKES
    | frozenset(
        _norm(spelling)
        for english in ("vehicle", "vehicles", "car", "cars", "truck", "trucks", "SUV")
        for spelling in _spellings(_OBJECTS[english])
    )
)
# A place word can start a real name ("Rue de la Montagne"); any other object before a joiner
# starts a description ("Camion de FedEx", "Livreur d'Amazon").
_PLACE_WORDS = frozenset(
    _norm(spelling)
    for english in (
        "driveway",
        "door",
        "garage",
        "gate",
        "fence",
        "porch",
        "balcony",
        "yard",
        "garden",
        "lawn",
        "street",
        "sidewalk",
        "parking lot",
        "house",
        "window",
    )
    for spelling in _spellings(_OBJECTS[english])
)
_OBJECT_WORDS = frozenset(_norm(form) for form in _OBJECT_FORMS)
# "Jean" is a first name before it is "jeans": "Jean de la Fontaine" is a name.
_DESCRIBED_WORDS = _OBJECT_WORDS - _PLACE_WORDS - {"jean"}
# Colours and traits that move before their noun: "L'Auto Rouge" is "L'Rouge Auto" by the
# time elisions are read.
_MOVED_WORDS = frozenset(
    _norm(spelling)
    for forms in (*_COLOR_GROUPS.values(), *_SHADE_GROUPS.values(), _PARKED, _BALD, _BEARDED)
    for spelling in _spellings(forms)
)


def _describes_object(text: str, start: int) -> bool:
    """Whether an object, perhaps after moved colours or traits, starts at ``start``."""
    while (word := _VISUAL_PATTERN.match(text, start)) is not None:
        if _phrase(word) in _OBJECT_WORDS:
            return True
        if _phrase(word) not in _MOVED_WORDS:
            return False
        start = len(text) - len(text[word.end() :].lstrip())
    return False


_NEGATION_WORDS = [
    *(
        spelling
        for term in ("not", "no", "nothing", "never", "without", "nowhere")
        for spelling in _spellings(_GROUPS[term])
    ),
    "ni",
    "ne",
]
_FRENCH_NEGATION = re.compile(
    rf"(?<![\w-])(?:{_alternatives(_NEGATION_WORDS)}(?![\w-])|n['’](?=\w))", re.IGNORECASE
)
_TEMPORAL_WORDS = frozenset(
    key for table in (_SPAN_KEYS, _WEEKDAY_KEYS, _MONTH_KEYS) for key in table if " " not in key
)
_ELISION = re.compile(r"^(?:[ldjnsc]|qu)'")
_LAST_WORD = re.compile(r"([\w'’-]+)\s+$")
_NAME_ELISION = re.compile(r"(?<![\w'’-])[ldLD]['’]$")


def _preserve_homograph(match: re.Match[str]) -> bool:
    phrase = _phrase(match)
    left = match.string[max(0, match.start() - 24) : match.start()]
    # The rest of a name after its elision stays too: "L'Est", "d'Est".
    if (
        match[0][:1].isupper()
        and _NAME_ELISION.search(left)
        and not _describes_object(match.string, match.start())
    ):
        return True
    # An elision before a capital belongs to a name ("d'Angelo", "L'Oréal"), unless the
    # capitalised word is French ("L'Auto", "D'Entrée") or a French word other than a joiner
    # comes before "d'": "livreur d'Amazon", but "près de d'Angelo". "L'" stays with its name:
    # "affiche de L'Oréal".
    if len(phrase) <= 3 and phrase.endswith("'"):
        if not match.string[match.end() : match.end() + 1].isupper():
            return False
        if _describes_object(match.string, match.end()):
            return False
        previous = _LAST_WORD.search(left)
        return (
            phrase == "l'"
            or previous is None
            or _norm(previous[1]) in NAME_JOINERS
            or not is_visual_term(previous[1])
        )
    if _key(phrase) in _ENGLISH_HOMOGRAPHS and _AFTER_ENGLISH_DETERMINER.search(left):
        return True
    before = _ENGLISH_BEFORE.get(phrase)
    if before is not None and before.search(left):
        return True
    context = _ENGLISH_CONTEXT.get(phrase)
    return context is not None and context.match(match.string, match.end()) is not None


def is_visual_term(word: str) -> bool:
    word = _norm(word)
    return _VISUAL.get(word, word) != word


def has_negation(query: str) -> bool:
    # "ne ... que" and "rien que" restrict ("only") rather than negate.
    return _FRENCH_NEGATION.search(_ONLY.sub(lambda m: f" {m[1] or ''} ", query)) is not None


def is_proper_name(match: re.Match[str]) -> bool:
    phrase = _norm(match[0])
    words = [_ELISION.sub("", word) for word in phrase.split()]
    if any(_key(word) in _TEMPORAL_WORDS for word in words):
        return False
    # Title Case descriptions are phrases, not names: "Voiture de Police", "Raton Laveur".
    # "en" only joins a colour ("L'HOMME EN NOIR"), so it is no name on its own either.
    if all(word in _VISUAL for word in words) or not {*_VISUAL_PATTERN.sub("", phrase).split()} - {
        "en"
    }:
        return False
    # A name does not begin inside a phrase: "Livraison de FedEx" in "Camion de Livraison de
    # FedEx".
    start = match.start()
    for known in _VISUAL_PATTERN.finditer(match.string, max(0, start - 40), match.end()):
        if known.start() < start < known.end():
            return False
    # A capitalised query often starts with its object: "Camion de FedEx", "Livreur d'Amazon".
    head = _VISUAL_PATTERN.match(phrase)
    if head and head[0] in _DESCRIBED_WORDS:
        following = match[0].split()[len(head[0].split()) :]
        if following and following[0][0].islower():
            return False
    # So does an object with its modifiers before a joiner: "Vélo Bleu de Jean Tremblay",
    # "Grand Camion de FedEx", "L'Auto de Jean Tremblay". A place word keeps its name: "Maison
    # de Jean Tremblay", "Petite Rue de la Gare".
    tokens = match[0].split()
    lead = [
        _ELISION.sub("", _norm(token))
        for token in itertools.takewhile(lambda token: token[0].isupper(), tokens)
    ]
    if (
        len(lead) < len(tokens)
        and all(word in _VISUAL or word in _KNOWN_MAKES for word in lead)
        and any(word in _DESCRIBED_WORDS or word in _KNOWN_MAKES for word in lead)
        and not any(word in _PLACE_WORDS for word in lead)
    ):
        return False
    # Colour descriptions of known vehicle makes remain visual phrases in either order.
    first, second = words[0], words[1]
    return not (
        (first in _COLOR_WORDS and second in _VEHICLE_WORDS)
        or (first in _VEHICLE_WORDS and second in _COLOR_WORDS)
    )


def detect_temporal(query: str) -> bool:
    normalized = " ".join(token.strip(",.!?;:()[]{}").lower() for token in query.split())
    try:
        found = list(_aliases(normalized))
    except ValueError:
        # A contradictory French time is still French; parsing reports the conflict.
        return True
    for match, alias in found:
        source = match[0]
        # Day-first dates ("2-3-2026", "12/3") also occur in Dutch, German and English, and "a
        # 15:30" in English, so they only parse selected French.
        if alias == source or _BARE_DMY.fullmatch(source) or source.startswith("a "):
            continue
        # So do a compact "2h" ("2h ago") and a month form English or German shares ("2 oct").
        if (match["bare"] and not match["bare_meridiem"]) or _SHARED_MONTH_DAY.fullmatch(source):
            continue
        # A lone "hier" is "here" in Dutch and German ("kat hier"); "hier soir" is French.
        # Unaccented "soiree" and "matinee" are English words.
        if source in {"hier", "soiree", "matinee"}:
            continue
        return True
    return False


def _strong(match: re.Match[str] | None) -> bool:
    """A French word that is evidence on its own: not shared, borrowed or a bare function word."""
    if match is None or _preserve_homograph(match):
        return False
    phrase = _phrase(match)
    return phrase in _VISUAL and not (
        phrase in _SHARED_WORDS
        or phrase in _LOANWORDS
        or phrase in _NEEDS_FRENCH_FOLLOWER
        or phrase in _NEEDS_FRENCH_DETERMINER
    )


_NEXT_TOKEN = re.compile(r"[^\W\d_]+['’]?")


def _all_french(query: str) -> bool:
    """Whether every word is French vocabulary, a French time, a number, a name or a link."""
    raw_tokens = [cleaned for token in query.split() if (cleaned := token.strip(',.!?;:()[]{}"«»'))]
    normalized = " ".join(token.lower() for token in raw_tokens)
    all_upper = query.isupper()
    covered = [
        match.span()
        for pattern in (_VISUAL_PATTERN, _HAIR_PHRASE, _MAKE, _KEPT)
        for match in pattern.finditer(normalized)
    ]
    try:
        covered += [match.span() for match, _ in _aliases(normalized)]
    except ValueError:
        pass
    for raw, token in zip(raw_tokens, re.finditer(r"\S+", normalized), strict=True):
        # select_language() replaces protected names and identifiers with "_". A French accent
        # marks a word the vocabulary lacks as French: "homme âgé", "sac oublié". Single-word
        # brands/acronyms ("FedEx", "UPS") are also kept as names when the query is not all-caps.
        if (
            token[0] in _FRENCH_LINKS
            or token[0] == "_"
            or token[0].isdigit()
            or not _FRENCH_ACCENTS.isdisjoint(token[0])
            or (not all_upper and raw.isalpha() and any(char.isupper() for char in raw[1:]))
        ):
            continue
        # A token may be covered by one match or by several: "l'allée" is "l'" and "allée".
        inside = sum(
            min(end, token.end()) - max(start, token.start())
            for start, end in covered
            if start < token.end() and token.start() < end
        )
        if inside < len(token[0]):
            return False
    return True


def detect_visual(query: str, french_command: bool = False) -> bool:
    # Three tiers: a strong French word is evidence; a shared word (_SHARED_WORDS) never is on
    # its own; an English loanword (_LOANWORDS) is evidence only when the whole query reads as
    # French ("homme en noir", "sac rouge"), not in "pinot noir bottle" or "femme fatale poster".
    if _COMMAND.match(query):
        return True
    loanword = False
    for match in _VISUAL_PATTERN.finditer(query):
        if _preserve_homograph(match):
            continue
        phrase = _phrase(match)
        if phrase not in _VISUAL:
            # A Unicode case fold of a known word ("ſac") is not a key.
            continue
        following = len(query) - len(query[match.end() :].lstrip())
        next_word = _VISUAL_PATTERN.match(query, following)
        if phrase in _NEEDS_FRENCH_FOLLOWER:
            if next_word is None:
                continue
            if _phrase(next_word) not in _LOANWORDS:
                return True
            # "le petit" in "le petit prince poster" needs corroboration like "petit" itself.
            loanword = True
            continue
        if phrase in _NEEDS_FRENCH_DETERMINER:
            next_token = _NEXT_TOKEN.match(query, following)
            if (next_token is not None and _norm(next_token[0]) in _FRENCH_DETERMINERS) or _strong(
                next_word
            ):
                return True
            continue
        if phrase in _LOANWORDS:
            loanword = True
            continue
        if phrase not in _SHARED_WORDS:
            return True
        if french_command and _VISUAL.get(phrase, phrase) != phrase:
            return True
    return loanword and _all_french(query)
