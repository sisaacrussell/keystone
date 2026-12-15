import unicodedata
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

from keystone.config import Config, SearchTranslationConfig, load_config
from keystone.languages import LANGUAGES, protected_spans, select_language, translate_dictionary
from keystone.ram_tags import RamTagVocabulary
from keystone.search import SearchService
from keystone.search_translation import _NEGATION as NEGATION
from keystone.search_translation import OllamaTranslator
from keystone.temporal import parse_time_window
from keystone.ucp4 import decode_message, make_request

TZ = ZoneInfo("America/Montreal")
FRENCH = LANGUAGES["fr"]
DUTCH = LANGUAGES["nl"]
GERMAN = LANGUAGES["de"]


def ms(value: str) -> int:
    stamp = datetime.fromisoformat(value)
    return int((stamp if stamp.tzinfo else stamp.replace(tzinfo=TZ)).timestamp() * 1000)


# Thursday 3 December 2026, 17:00 in Montréal.
NOW = ms("2026-12-03 17:00")


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # Adjectives follow the noun in French and precede it in English.
        ("camion rouge", "red truck"),
        ("voiture blanche", "white car"),
        ("voitures blanches", "white cars"),
        ("chats noirs et chiens bruns", "black cats and brown dogs"),
        ("voiture rouge et blanche", "red and white car"),
        ("char bleu foncé", "dark blue car"),
        ("VUS gris pâle", "light gray SUV"),
        ("fourgon bleu marine", "navy blue van"),
        ("Tesla blanche", "white Tesla"),
        ("moto garée", "parked motorcycle"),
        ("sac à dos rouge", "red backpack"),
        ("porte de garage verte", "green garage door"),
        ("petit chien brun", "small brown dog"),
        # Clothing.
        ("personne avec un manteau bleu", "person wearing a blue coat"),
        ("femme qui porte une tuque noire", "woman wearing a black beanie"),
        ("homme portant une casquette rouge", "man wearing a red cap"),
        ("homme en coton ouaté gris", "man wearing a gray hoodie"),
        ("personne au chandail rouge", "person wearing a red sweater"),
        ("homme à la casquette bleue", "man wearing a blue cap"),
        ("personne en rouge", "person in red"),
        # Québec and standard vocabulary, with or without accents.
        ("pick-up noir stationné dans la rue", "black pickup truck parked in the street"),
        ("camionnette", "pickup truck"),
        ("fourgonnette grise", "gray minivan"),
        ("autobus jaune", "yellow bus"),
        ("vehicule blanc", "white vehicle"),
        ("personne a velo", "person on a bicycle"),
        ("livreur avec un colis", "delivery person with a package"),
        ("facteur devant la porte d'entrée", "postman in front of the front door"),
        ("raton laveur près de la poubelle", "raccoon near the trash can"),
        ("mouffette dans la cour", "skunk in the yard"),
        ("chevreuil sur la pelouse", "deer on the lawn"),
        ("chat noir et blanc sur la galerie", "black and white cat on the porch"),
        ("souffleuse dans l'entree", "snowblower in the driveway"),
        ("deux chiens", "two dogs"),
        # Elision and actions.
        ("l'auto rouge", "the red car"),
        ("L’auto rouge", "the red car"),
        ("quelqu'un s'approche de la porte", "person approaching the door"),
        ("homme qui marche vers la porte", "man walking towards the door"),
        (
            "livreur dépose un colis sur la galerie",
            "delivery person dropping off a package on the porch",
        ),
        ("personne qui porte un sac", "person carrying a bag"),
        ("homme avec son chien", "man with their dog"),
        # Negation.
        ("personne sans casquette", "person without cap"),
        ("homme qui ne porte pas de manteau", "man without coat"),
        ("enfant qui n'a pas de sac à dos", "child without backpack"),
        ("personne qui ne court pas", "person not running"),
        ("pas de voiture dans l'allée", "no car in the driveway"),
        ("aucun colis", "no package"),
        ("personne n'est à la porte", "nobody is at the door"),
        # Names, identifiers, quotes and English words stay as written.
        ("voiture rouge près de Place des Arts", "red car near Place des Arts"),
        (
            "camion AB-123-CD devant Rue de la Montagne",
            "truck AB-123-CD in front of Rue de la Montagne",
        ),
        ('auto rouge "Chat Noir"', 'red car "Chat Noir"'),
        ("auto rouge «Chat Noir»", "red car «Chat Noir»"),
        ("camion rouge with my son", "red truck with my son"),
        ("auto parts", "auto parts"),
        ("a red car", "a red car"),
    ],
)
def test_dictionary(query, expected):
    assert translate_dictionary(query, FRENCH, ()) == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # Noun compounds are explicit phrases; the longest phrase wins.
        ("voiture de police", "police car"),
        ("auto de police blanche", "white police car"),
        ("char de police", "police car"),
        ("voitures de police", "police cars"),
        ("camion de pompiers", "fire truck"),
        ("camion d'incendie rouge", "red fire truck"),
        ("camion de livraison blanc", "white delivery truck"),
        ("camion à ordures", "garbage truck"),
        ("camion de vidanges", "garbage truck"),
        ("autobus scolaire jaune", "yellow school bus"),
        ("bus scolaire", "school bus"),
        ("déneigeuse dans la rue", "snowplow in the street"),
        ("charrue", "snowplow"),
        ("souffleuse", "snowblower"),
        ("dépanneuse", "tow truck"),
        ("remorqueuse devant la maison", "tow truck in front of the house"),
        ("ambulance", "ambulance"),
        ("taxi jaune", "yellow taxi"),
        ("remorque", "trailer"),
        ("roulotte dans l'entrée", "camper in the driveway"),
        ("VTT", "ATV"),
        ("quatre-roues", "ATV"),
        ("motoneige", "snowmobile"),
        ("trottinette", "scooter"),
        ("poussette sur le trottoir", "stroller on the sidewalk"),
        ("tondeuse sur la pelouse", "lawn mower on the lawn"),
        ("boîte aux lettres", "mailbox"),
        ("poubelle", "trash can"),
        ("bac de recyclage", "recycling bin"),
        # Hair and other person attributes.
        ("femme aux cheveux blonds", "woman with blond hair"),
        ("homme aux cheveux bruns", "man with brown hair"),
        ("enfant aux cheveux roux", "child with red hair"),
        ("homme aux cheveux gris", "man with gray hair"),
        ("femme aux cheveux blancs", "woman with white hair"),
        ("homme aux cheveux noirs", "man with black hair"),
        ("homme aux cheveux courts", "man with short hair"),
        ("femme aux cheveux longs et noirs", "woman with long black hair"),
        ("femme aux cheveux blonds et longs", "woman with long blond hair"),
        (
            "homme aux cheveux courts et gris avec un manteau noir",
            "man with short gray hair wearing a black coat",
        ),
        ("homme chauve", "bald man"),
        ("homme avec une barbe", "man with a beard"),
        ("homme à barbe", "man with a beard"),
        ("homme barbu avec une moustache", "bearded man with a mustache"),
        ("personne avec des lunettes de soleil", "person wearing sunglasses"),
        ("femme aux lunettes", "woman wearing glasses"),
        ("femme avec un sac à main", "woman with a handbag"),
        ("homme avec un parapluie", "man with an umbrella"),
        ("cycliste avec un casque", "cyclist wearing a helmet"),
        ("personne avec une capuche", "person wearing a hood"),
        ("homme portant un masque", "man wearing a mask"),
        ("personne avec des gants noirs", "person wearing black gloves"),
        ("femme avec des bottes brunes", "woman wearing brown boots"),
        ("homme en short", "man wearing shorts"),
        ("homme avec une culotte courte", "man wearing shorts"),
        ("femme en jupe", "woman wearing a skirt"),
        ("fille en robe rose", "girl wearing a pink dress"),
        ("homme en jeans", "man wearing jeans"),
        # Wildlife.
        ("écureuil", "squirrel"),
        ("ecureuil", "squirrel"),
        ("mouffette", "skunk"),
        ("marmotte", "groundhog"),
        ("lapin", "rabbit"),
        ("renard", "fox"),
        ("coyote", "coyote"),
        ("ours", "bear"),
        ("orignal", "moose"),
        ("dinde sauvage", "wild turkey"),
        ("oiseau", "bird"),
        ("corneille", "crow"),
        ("corneilles", "crows"),
    ],
)
def test_dictionary_compounds_attributes_and_wildlife(query, expected):
    assert translate_dictionary(query, FRENCH, ()) == expected


def test_dictionary_protects_vehicle_nicknames_case_insensitively():
    assert translate_dictionary("camion rouge à côté de Chat Noir", FRENCH, ("chat noir",)) == (
        "red truck next to Chat Noir"
    )


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("aujourd'hui", "12-03 00:00", "12-03 17:00"),
        ("aujourd’hui", "12-03 00:00", "12-03 17:00"),
        ("hier", "12-02 00:00", "12-03 00:00"),
        ("avant-hier", "12-01 00:00", "12-02 00:00"),
        ("ce matin", "12-03 05:00", "12-03 12:00"),
        ("cet après-midi", "12-03 12:00", "12-03 18:00"),
        ("cet apres-midi", "12-03 12:00", "12-03 18:00"),
        ("ce soir", "12-03 18:00", "12-04 00:00"),
        ("hier soir", "12-02 18:00", "12-03 00:00"),
        ("hier matin", "12-02 05:00", "12-02 12:00"),
        ("cette nuit", "12-02 18:00", "12-03 06:00"),
        ("la nuit dernière", "12-02 18:00", "12-03 06:00"),
        ("la nuit passée", "12-02 18:00", "12-03 06:00"),
        ("cette semaine", "11-30 00:00", "12-03 17:00"),
        ("la semaine dernière", "11-23 00:00", "11-30 00:00"),
        ("la semaine passée", "11-23 00:00", "11-30 00:00"),
        ("la fin de semaine dernière", "11-28 00:00", "11-30 00:00"),
        ("le week-end dernier", "11-28 00:00", "11-30 00:00"),
        ("le mois dernier", "11-03 17:00", "12-03 17:00"),
        ("il y a 3 jours", "11-30 00:00", "12-01 00:00"),
        ("il y a trois jours", "11-30 00:00", "12-01 00:00"),
        ("il y a une heure", "12-03 15:30", "12-03 16:30"),
        ("il y a 2h", "12-03 14:30", "12-03 15:30"),
        ("il y a 30 min", "12-03 16:20", "12-03 16:40"),
        ("il y a une demi-heure", "12-03 16:20", "12-03 16:40"),
        ("depuis 2 heures", "12-03 15:00", "12-03 17:00"),
        ("dans les 3 derniers jours", "11-30 17:00", "12-03 17:00"),
        ("au cours des 24 dernières heures", "12-02 17:00", "12-03 17:00"),
        ("dans la dernière heure", "12-03 16:00", "12-03 17:00"),
        ("la dernière semaine", "11-26 17:00", "12-03 17:00"),
        ("lundi dernier", "11-30 00:00", "12-01 00:00"),
        ("mardi passé", "12-01 00:00", "12-02 00:00"),
        ("ce jeudi", "12-03 00:00", "12-04 00:00"),
        ("lundi soir", "11-30 18:00", "12-01 00:00"),
        ("de lundi à mercredi", "11-30 00:00", "12-03 00:00"),
        ("du lundi au mercredi", "11-30 00:00", "12-03 00:00"),
        ("le 2 décembre", "12-02 00:00", "12-03 00:00"),
        ("le 2 decembre", "12-02 00:00", "12-03 00:00"),
        ("le jeudi 3 décembre", "12-03 00:00", "12-04 00:00"),
        ("le 1er décembre 2026", "12-01 00:00", "12-02 00:00"),
        ("en novembre", "11-01 00:00", "12-01 00:00"),
        ("au mois d'août", "08-01 00:00", "09-01 00:00"),
        ("le 03-12-2026", "12-03 00:00", "12-04 00:00"),
        ("03/12/2026", "12-03 00:00", "12-04 00:00"),
        ("03/12", "12-03 00:00", "12-04 00:00"),
        ("2026-12-01", "12-01 00:00", "12-02 00:00"),
        ("à 15 h 30", "12-03 15:25", "12-03 15:35"),
        ("à 15h30", "12-03 15:25", "12-03 15:35"),
        ("a 15:30", "12-03 15:25", "12-03 15:35"),
        ("15h30", "12-03 15:25", "12-03 15:35"),
        ("vers 8 h", "12-03 07:30", "12-03 08:30"),
        ("vers midi", "12-03 11:30", "12-03 12:30"),
        ("entre 14 h et 16 h", "12-03 14:00", "12-03 16:00"),
        ("entre 14 et 16 h", "12-03 14:00", "12-03 16:00"),
        ("de 9 h à 11 h 30", "12-03 09:00", "12-03 11:30"),
        ("entre midi et 14 h", "12-03 12:00", "12-03 14:00"),
        ("avant midi", "12-03 00:00", "12-03 12:00"),
        ("après 22 h", "12-03 22:00", "12-04 00:00"),
        ("depuis 14 h", "12-03 14:00", "12-03 17:00"),
        ("dès 7 h", "12-03 07:00", "12-03 17:00"),
        ("jusqu'à 9 h", "12-03 00:00", "12-03 09:00"),
        ("hier à 8 h du soir", "12-02 19:55", "12-02 20:05"),
        ("hier entre 23 h et 2 h", "12-02 23:00", "12-03 02:00"),
        ("hier à trois heures", "12-02 02:55", "12-02 03:05"),
    ],
)
def test_french_time_window(phrase, start, end):
    result = parse_time_window(f"Trouve un chien {phrase}", NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == "chien"
    assert result["startTime"] == ms(f"2026-{start}")
    assert result["endTime"] == ms(f"2026-{end}")
    assert result["timeTag"]


@pytest.mark.parametrize(
    ("query", "now", "start", "end"),
    [
        ("cette nuit", "2026-03-03 03:00", "2026-03-02 18:00", "2026-03-03 03:00"),
        ("cette nuit", "2026-03-03 21:00", "2026-03-03 18:00", "2026-03-03 21:00"),
        ("la nuit dernière", "2026-03-03 21:00", "2026-03-02 18:00", "2026-03-03 06:00"),
        ("08-03-2026", "2026-03-10 15:00", "2026-03-08 00:00-05:00", "2026-03-09 00:00-04:00"),
        ("01-11-2026", "2026-11-05 15:00", "2026-11-01 00:00-04:00", "2026-11-02 00:00-05:00"),
        (
            "il y a deux heures",
            "2026-03-08 04:15",
            "2026-03-08 00:45-05:00",
            "2026-03-08 01:45-05:00",
        ),
        (
            "dans les deux dernières heures",
            "2026-03-08 04:15",
            "2026-03-08 01:15-05:00",
            "2026-03-08 04:15-04:00",
        ),
        (
            "entre 2 h 30 et 3 h 30",
            "2026-03-08 15:00",
            "2026-03-08 03:00-04:00",
            "2026-03-08 03:30-04:00",
        ),
        (
            "entre 1 h 10 et 1 h 20",
            "2026-11-01 15:00",
            "2026-11-01 01:10-04:00",
            "2026-11-01 01:20-05:00",
        ),
        ("à 1 h 30", "2026-11-01 12:00", "2026-11-01 01:25-04:00", "2026-11-01 01:35-04:00"),
        ("cette nuit", "2026-11-01 12:00", "2026-10-31 18:00-04:00", "2026-11-01 06:00-05:00"),
        (
            "cette nuit entre 23 h et 4 h",
            "2026-03-08 12:00",
            "2026-03-07 23:00-05:00",
            "2026-03-08 04:00-04:00",
        ),
        (
            "la nuit dernière entre 23 h et 2 h",
            "2026-12-03 07:00",
            "2026-12-02 23:00",
            "2026-12-03 02:00",
        ),
        ("cette nuit vers 2 h 30", "2026-12-03 04:00", "2026-12-03 02:00", "2026-12-03 03:00"),
    ],
)
def test_night_and_clock_changes(query, now, start, end):
    result = parse_time_window(f"chien {query}", ms(now), TZ.key, language=FRENCH)
    assert result["visualQuery"] == "chien"
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


@pytest.mark.parametrize(
    ("query", "now"),
    [
        ("auto entre 2 h 10 et 2 h 20", "2026-03-08 12:00"),
        ("auto cette nuit entre 1 h et 3 h", "2026-12-03 19:00"),
    ],
)
def test_empty_explicit_window_is_reported(query, now):
    with pytest.raises(ValueError, match="time window"):
        parse_time_window(query, ms(now), TZ.key, language=FRENCH)


def test_unconsumed_and_named_temporal_text():
    query = 'auto rouge 31-02-2026 31/13 "hier" près de Samedi'
    assert parse_time_window(query, NOW, TZ.key, language=FRENCH, protected_names=("Samedi",)) == {
        "visualQuery": query
    }
    # Keep unmatched local aliases as typed, even when the parser selected another filter.
    assert (
        parse_time_window("chien la semaine dernière ce matin", NOW, TZ.key, language=FRENCH)[
            "visualQuery"
        ]
        == "chien ce matin"
    )


@pytest.mark.parametrize(
    ("query", "default", "expected"),
    [
        ("camion rouge", "en", FRENCH),
        ("voiture blanche hier", "en", FRENCH),
        ("vehicule blanc", "en", FRENCH),
        ("red car hier soir", "en", FRENCH),
        ("red car il y a 3 jours", "en", FRENCH),
        ("dog à 15 h 30", "en", FRENCH),
        ("trouve un chat", "en", FRENCH),
        ("VUS", "en", FRENCH),
        # A visual signal wins over a day-first date that Dutch also reads.
        ("voiture rouge 03-12-2026", "en", FRENCH),
        ("rode auto 03-12-2026", "en", DUTCH),
        ("rode auto", "en", DUTCH),
        ("rode auto gisteren", "en", DUTCH),
        # Shared or ambiguous words fall back to the configured default.
        ("auto", "en", None),
        ("auto", "fr", FRENCH),
        ("chat", "en", None),
        ("orange taxi", "en", None),
        ("bus", "en", None),
        ("pickup truck", "en", None),
        ("person a 15:30", "en", None),
        ("Place des Arts", "en", None),
        ('white van "Camion Rouge"', "en", None),
        ("person with a pull cart", "en", None),
        ("basketball court", "en", None),
        ("my son at the door", "en", None),
        ("woman in a midi skirt", "en", None),
        ("person who arrive at the door", "en", None),
        ("bear in the yard", "en", None),
        ("person in a violet parka", "en", None),
    ],
)
def test_auto_selection(query, default, expected):
    assert select_language(query, "auto", default, ()) is expected


# English, Dutch and German queries with language "auto" on unmodified upstream 07cb468 or
# b118cc7 (same search code), which have no French profile: the language selected for the time and for the visual text, the text
# sent to CLIP and the local time window at NOW. Registering French must not change any of them.
UPSTREAM_AUTO = [
    ('blue car yesterday', None, None, 'blue car', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('blue car 12/3', None, None, 'blue car', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('kind man in a van', None, None, 'kind man in a van', None),
    ('person who rode a bike', None, None, 'person who rode a bike', None),
    ('rode truck', 'nl', 'nl', 'red truck', None),
    ('red car gisteren?', 'nl', None, 'red car', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('red van 03-12-2026', 'nl', None, 'red van', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('white van "Rode Auto"', None, None, 'white van "Rode Auto"', None),
    ('Rode Auto', None, None, 'red car', None),
    ('AB-KAT-12', None, None, 'AB-KAT-12', None),
    ('auto', None, None, 'auto', None),
    ('rode', None, None, 'rode', None),
    ('person who rode past the house', None, None, 'person who rode past the house', None),
    ('zwarte kat gisteren', 'nl', 'nl', 'black cat', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('witte Tesla vorige week', 'nl', 'nl', 'white Tesla', ('2026-11-23 00:00', '2026-11-30 00:00')),
    ('hond afgelopen nacht', 'nl', 'nl', 'dog', ('2026-12-02 18:00', '2026-12-03 06:00')),
    ('fietser afgelopen twee uur', 'nl', 'nl', 'cyclist', ('2026-12-03 15:00', '2026-12-03 17:00')),
    ('rode auto gisteren tussen 14 en 16 uur', 'nl', None, 'red car', ('2026-12-02 14:00', '2026-12-02 16:00')),
    ('persoon bij Rode Kruis gisteren', 'nl', 'nl', 'person near Rode Kruis', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('persoon bij New Groene Poort', 'nl', 'nl', 'person near New Groene Poort', None),
    ('Rode auto naast witte Tesla NL-123-A', 'nl', 'nl', 'red car next to white Tesla NL-123-A', None),
    ('geen witte Tesla AB-123-C bij Jan de Vries', 'nl', 'nl', 'no white Tesla AB-123-C near Jan de Vries', None),
    ('persoon die niks draagt', 'nl', 'nl', 'person die nothing carrying', None),
    ("toon auto's", 'nl', 'nl', 'cars', None),
    ('zoek naar rode auto', 'nl', 'nl', 'red car', None),
    ('find a red car', None, None, 'a red car', None),
    ("cyclist rode Alice's bike yesterday", None, None, "cyclist rode Alice's bike", ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('the children rode motorcycles gisteren', 'nl', None, 'the children rode motorcycles', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('rode auto’s gisteren', 'nl', None, 'red cars', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('dog at 3 pm', None, None, 'dog', ('2026-12-03 14:55', '2026-12-03 15:05')),
    ('delivery at 15:30 on december 5', None, None, 'delivery', ('2025-12-05 15:25', '2025-12-05 15:35')),
    ('orange cat on the porch last week', None, None, 'orange cat on the porch', ('2026-11-23 00:00', '2026-11-30 00:00')),
    ('taxi in the driveway', None, None, 'taxi in the driveway', None),
    ('pink rose bush in the garden', None, None, 'pink rose bush in the garden', None),
    ('auto parts store', None, None, 'auto parts store', None),
    ('man in a robe near the garage', None, None, 'man in a robe near the garage', None),
    ('ambulance at the door', None, None, 'ambulance at the door', None),
    ('coyote in the yard', None, None, 'coyote in the yard', None),
    ('man in a mask', None, None, 'man in a mask', None),
    ('short man with a beard', None, None, 'short man with a beard', None),
    ('quad bike in the driveway', None, None, 'quad bike in the driveway', None),
    ('man with a moustache', None, None, 'man with a moustache', None),
    ('jeans and a hoodie', None, None, 'jeans and a hoodie', None),
    ('scooter on the sidewalk', None, None, 'scooter on the sidewalk', None),
    ('man with short hair yesterday', None, None, 'man with short hair', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('auto gisteren in le mans', 'nl', None, 'auto in le mans', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('red car 2h ago', None, None, 'red car 2h ago', None),
    ('red car last 2h', None, None, 'red car last 2h', None),
    ('delivery 2 oct', None, None, 'delivery', ('2026-10-02 00:00', '2026-10-03 00:00')),
    ('person 15 nov', None, None, 'person', ('2026-11-15 00:00', '2026-11-16 00:00')),
    ('car 10 sept', None, None, 'car', ('2026-09-10 00:00', '2026-09-11 00:00')),
    ('person 5 dec', None, None, 'person', ('2025-12-05 00:00', '2025-12-06 00:00')),
    ('kids in bonnets yesterday', None, None, 'kids in bonnets', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ("person near d'angelo yesterday", None, None, "person near d'angelo", ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('person at le mans yesterday', None, None, 'person at le mans', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('les paul guitar on the porch', None, None, 'les paul guitar on the porch', None),
    ('de la soul poster', None, None, 'de la soul poster', None),
    ('grosse auto', 'de', 'de', 'big car', None),
    ('grosses autos', 'de', 'de', 'big cars', None),
    ('des autos', 'de', 'de', 'of the cars', None),
    ('velo', 'de', 'de', 'bicycle', None),
    ('person between two and eight', None, None, 'person between two and eight', None),
    ('kat hier', 'nl', 'nl', 'cat hier', None),
    ('hond 03-12-2026', 'nl', 'nl', 'dog', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('person near the pickup truck yesterday', None, None, 'person near the pickup truck', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('person 2 december', None, None, 'person', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('delivery 15 april', None, None, 'delivery', ('2026-04-15 00:00', '2026-04-16 00:00')),
    ('person op 2 december', 'nl', None, 'person', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('delivery 15 mei', 'nl', None, 'delivery', ('2026-05-15 00:00', '2026-05-16 00:00')),
    ('person gisteren', 'nl', None, 'person', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('Auto hier', None, None, 'Auto hier', None),
    ('Hund hier', 'de', 'de', 'dog hier', None),
    ('rotes Auto gestern', 'de', 'de', 'red car', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('Paketbote gestern Abend', 'de', 'de', 'delivery person', ('2026-12-02 18:00', '2026-12-03 00:00')),
    ('Katze vor 3 Tagen', 'de', 'de', 'cat', ('2026-11-30 00:00', '2026-12-01 00:00')),
    ('Person am 2. Dezember', 'de', None, 'Person', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('man hier', None, None, 'man hier', None),
    ('Rad hier', None, None, 'Rad hier', None),
    # Second review: words and date forms French shares with Dutch, German or English.
    ('de rode auto hier 03-12-2026', 'nl', None, 'de red car hier', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('kat hier 2-3-2026', 'nl', 'nl', 'cat hier', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('Auto hier 2-3-2026', 'nl', None, 'Auto hier', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('Velo hier 03-12-2026', 'de', 'de', 'bicycle hier', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('grosse Autos hier 03-12-2026', 'de', 'de', 'big cars hier', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('Auto hier 15 Mai', 'de', None, 'Auto hier', ('2026-05-15 00:00', '2026-05-16 00:00')),
    ('man in de pantalon gisteren', 'nl', None, 'man in de pantalon', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('dames in de auto op 03-12-2026', 'nl', None, 'dames in de auto', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('Hund hier in der Galerie', 'de', 'de', 'dog hier in the Galerie', None),
    ('car parked in the cul de sac', None, None, 'car parked in the cul de sac', None),
    ('de auto hier 2-3-2026', 'nl', None, 'de auto hier', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('auto hier 03-12-2026', 'nl', None, 'auto hier', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('de dame hier 03-12-2026', 'de', None, 'de dame hier', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('dames hier 2-3-2026', 'nl', None, 'dames hier', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('Dame hier 2-3-2026', 'de', None, 'Dame hier', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('Velo hier 15 Mai', 'de', 'de', 'bicycle hier', ('2026-05-15 00:00', '2026-05-16 00:00')),
    ('Moto hier 15 Mai', 'de', None, 'Moto hier', ('2026-05-15 00:00', '2026-05-16 00:00')),
    ('taxi hier 03-12-2026', 'nl', None, 'taxi hier', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('kat hier 2-3', 'nl', 'nl', 'cat hier', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('de rode auto 2-3', 'nl', None, 'de red car', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('pantalon 03-12-2026', 'nl', None, 'pantalon', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('pantalon hier', None, None, 'pantalon hier', None),
    ('dame met pantalon hier 03-12-2026', 'de', None, 'dame met pantalon hier', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('man op de trottoir hier 03-12-2026', 'nl', None, 'man op de trottoir hier', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('trein op het perron hier', 'nl', 'nl', 'trein op the perron hier', None),
    ('Hund am Perron hier 2-3-2026', 'de', 'de', 'dog at the Perron hier', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('Auto vor der Barriere hier 03-12-2026', 'de', 'de', 'car in front of the Barriere hier', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('Autobus hier 03-12-2026', 'nl', None, 'Autobus hier', ('2026-12-03 00:00', '2026-12-04 00:00')),
    ('Galerie hier 2-3-2026', 'nl', None, 'Galerie hier', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('grosse Galerie', 'de', 'de', 'big Galerie', None),
    ('Bild in der Galerie 15 Mai', 'de', 'de', 'Bild in the Galerie', ('2026-05-15 00:00', '2026-05-16 00:00')),
    ('2-3 dogs hier', 'nl', None, 'dogs hier', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('car parked in a cul-de-sac yesterday', None, None, 'car parked in a cul-de-sac', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('dog in the cul de sac 2-3-2026', 'nl', None, 'dog in the cul de sac', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('Mardi Gras parade yesterday', None, None, 'Mardi Gras parade', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('people at the soiree', None, None, 'people at the soiree', None),
    ('people at the matinee', None, None, 'people at the matinee', None),
    ('woman wearing rouge', None, None, 'woman wearing rouge', None),
    ('film noir poster', None, None, 'film noir poster', None),
    ("L'Oreal poster yesterday", None, None, "L'Oreal poster", ('2026-12-02 00:00', '2026-12-03 00:00')),
    ("D'Angelo hier", None, None, "D'Angelo hier", None),
    ('person in a pickup parking lot', None, None, 'person in a pickup parking lot', None),
    ('Hund seit gestern Abend', 'de', 'de', 'dog', ('2026-12-02 18:00', '2026-12-03 00:00')),
    ('pie à la mode on the table', None, None, 'pie à la mode on the table', None),
    ('kat pas gisteren gezien', 'nl', 'nl', 'cat pas gezien', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('Mann im Blouson hier', 'de', 'de', 'man in the Blouson hier', None),
    ('2-3 personen bij de deur', 'nl', 'nl', 'people near de door', ('2026-03-02 00:00', '2026-03-03 00:00')),
    ('Auto hier 2. Mai', 'de', None, 'Auto hier', ('2026-05-02 00:00', '2026-05-03 00:00')),
    ('Hund des Nachbarn hier', 'de', 'de', 'dog of the Nachbarn hier', None),
    ('du bist hier', None, None, 'du bist hier', None),
    ('Auto hier um 15h30', None, None, 'Auto hier um 15h30', None),
    ('kat hier 2/3/2026', 'nl', 'nl', 'cat hier', ('2026-03-02 00:00', '2026-03-03 00:00')),
    # Dutch and German words French also has, and French names and set phrases in English.
    ('Auto in der Allee', 'de', 'de', 'car in the Allee', None),
    ('Auto in der Allee gestern', 'de', 'de', 'car in the Allee', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('man in de allee', None, None, 'man in de allee', None),
    ('man maait het gazon', 'nl', 'nl', 'man maait the gazon', None),
    ('meisjes dans in de tuin', 'nl', 'nl', 'meisjes dans in de garden', None),
    ('vers brood op tafel', None, None, 'vers brood op tafel', None),
    ('man met vers fruit gisteren', 'nl', None, 'man met vers fruit', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('auto vers gisteren', 'nl', None, 'auto vers', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('man dans yesterday', None, None, 'man dans', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('Sonne', None, None, 'Sonne', None),
    ('Allee', None, None, 'Allee', None),
    ('gazon', None, None, 'gazon', None),
    ('dans', None, None, 'dans', None),
    ('vers', None, None, 'vers', None),
    ('2 à 3 personen gisteren', 'nl', 'nl', '2 à 3 people', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('bleu cheese on the table', None, None, 'bleu cheese on the table', None),
    ('pinot noir bottle on the porch', None, None, 'pinot noir bottle on the porch', None),
    ('femme fatale poster', None, None, 'femme fatale poster', None),
    ('enfant terrible', None, None, 'enfant terrible', None),
    ('a garcon at the door', None, None, 'a garcon at the door', None),
    ('vert ramp skateboard', None, None, 'vert ramp skateboard', None),
    ('kid on the sur ron', None, None, 'kid on the sur ron', None),
    ('dog entre nous', None, None, 'dog entre nous', None),
    ('person ou cat', None, None, 'person ou cat', None),
    ('person with a petit dog yesterday', None, None, 'person with a petit dog', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('man with a sac yesterday', None, None, 'man with a sac', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('mont blanc pen', None, None, 'mont blanc pen', None),
    ('sauvignon blanc', None, None, 'sauvignon blanc', None),
    ('baton rouge shirt', None, None, 'baton rouge shirt', None),
    ('moulin rouge poster', None, None, 'moulin rouge poster', None),
    ('maison margiela bag', None, None, 'maison margiela bag', None),
    ('croque monsieur', None, None, 'croque monsieur', None),
    ('cordon bleu', None, None, 'cordon bleu', None),
    ('petit four', None, None, 'petit four', None),
    ('pour homme', None, None, 'pour homme', None),
    ('maillot jaune', None, None, 'maillot jaune', None),
    ('pinot gris', None, None, 'pinot gris', None),
    ('gros michel', None, None, 'gros michel', None),
    ('le petit prince poster', None, None, 'le petit prince poster', None),
    ('rouge lipstick on the counter', None, None, 'rouge lipstick on the counter', None),
    ('noir film poster', None, None, 'noir film poster', None),
    ('blanc de blancs bottle', None, None, 'blanc de blancs bottle', None),
    ('garcon apron', None, None, 'garcon apron', None),
    ('jaune sneakers', None, None, 'jaune sneakers', None),
    ('pinot noir', None, None, 'pinot noir', None),
    ('kat op het dak gisteren', 'nl', 'nl', 'cat op the dak', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('hond in de allee bij de deur', 'nl', 'nl', 'dog in de allee near de door', None),
    ('meisje dans op straat', 'nl', 'nl', 'meisje dans op street', None),
    ('vrouw met vers brood', 'nl', 'nl', 'woman with vers brood', None),
    ('Frau in der Sonne gestern', 'de', 'de', 'woman in the Sonne', ('2026-12-02 00:00', '2026-12-03 00:00')),
    ('Kind auf dem Rasen in der Sonne', 'de', 'de', 'child on the Rasen in the Sonne', None),
    ('Allee mit Bäumen', 'de', 'de', 'Allee with Bäumen', None),
    ('Hund sa im Garten', 'de', 'de', 'dog sa in the garden', None),
    ('individu met een tas', 'nl', 'nl', 'individu with a bag', None),
    ('man bij de barrière', 'nl', 'nl', 'man near de barrière', None),
    (
        'person with empty cartons yesterday',
        None,
        None,
        'person with empty cartons',
        ('2026-12-02 00:00', '2026-12-03 00:00'),
    ),
    ('man met een camion hier', 'nl', 'nl', 'man with a camion hier', None),
    ('roter Camion hier', 'de', 'de', 'red Camion hier', None),
]


@pytest.mark.parametrize(("query", "temporal", "visual", "clip", "window"), UPSTREAM_AUTO)
def test_registering_french_keeps_upstream_selection(
    query, temporal, visual, clip, window
):
    names = ("Rode Auto",)
    assert select_language(query, "auto", "en", names) is LANGUAGES.get(temporal)
    assert select_language(query, "auto", "en", names, visual_only=True) is LANGUAGES.get(visual)


@pytest.mark.parametrize(("query", "temporal", "visual", "clip", "window"), UPSTREAM_AUTO)
async def test_registering_french_keeps_upstream_pipeline(
    monkeypatch, query, temporal, visual, clip, window
):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = "auto"
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": query})
    embed.embed_text.assert_awaited_once_with(clip)
    expected = (ms(window[0]), ms(window[1])) if window else (None, None)
    assert (result.get("startTime"), result.get("endTime")) == expected


@pytest.mark.parametrize(
    ("word", "visual", "negation"),
    [
        ("Rouge", True, False),
        ("VUS", True, False),
        ("Sans", True, True),
        ("aucune", True, True),
        ("jamais", True, True),
        ("n'a", False, True),
        ("Tremblay", False, False),
    ],
)
def test_term_classification(word, visual, negation):
    assert FRENCH.is_visual_term(word) is visual
    assert FRENCH.has_negation(word) is negation


def service(config):
    embed = SimpleNamespace(
        embed_text=AsyncMock(return_value=[0.25] * 768), model_name="clip-ViT-L-14", dimensions=768
    )
    svc = SearchService(
        config,
        SimpleNamespace(timezone=TZ.key),
        embed,
        RamTagVocabulary(),
        client_ssl_context=None,
        search_fingerprint=None,
        media_fingerprint="",
    )
    return svc, embed


@pytest.mark.parametrize(
    ("query", "visual"),
    [
        ("chat noir hier", "black cat"),
        ("Tesla blanche la semaine dernière", "white Tesla"),
        ("chien la nuit dernière", "dog"),
        ("cycliste dans les deux dernières heures", "cyclist"),
        ("voiture rouge hier entre 14 h et 16 h", "red car"),
        ("montre-moi les camions blancs hier", "white trucks"),
        ("hier", ""),
    ],
)
async def test_french_nl_parse_wire(monkeypatch, query, visual):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = "fr"
    config.search.translation.enabled = True
    svc, embed = service(config)

    request_id, request = make_request("NL_PARSE", {"querySentence": query})
    response = decode_message(await svc.handle_frame(request))
    assert response.header["id"] == request_id
    assert response.header["errorCode"] == 0
    assert response.body["startTime"] < response.body["endTime"]
    assert {tag for row in response.body["keyTags"] for tag in row["tags"]} <= svc.vocab.tags
    if visual == "red car":
        assert response.body["objectTypes"] == ["vehicle"]
        assert response.body["startTime"] == ms("2026-12-02 14:00")
        assert response.body["endTime"] == ms("2026-12-02 16:00")
    embed.embed_text.assert_awaited_once_with(visual)


@pytest.mark.parametrize("language", ["fr", "auto"])
@pytest.mark.parametrize(
    ("query", "visual", "tag"),
    [
        # The time phrase takes its article with it, so no stray "the" reaches CLIP.
        ("char gris la semaine passée", "gray car", "last_week"),
        ("voiture rouge le mois dernier", "red car", "last_month"),
        ("chien la nuit dernière", "dog", "last_night"),
        ("colis la fin de semaine dernière", "package", "last_weekend"),
        ("la semaine passée char gris", "gray car", "last_week"),
        ("femme aux cheveux blonds hier soir", "woman with blond hair", "yesterday_evening"),
        ("voiture de police le mois passé", "police car", "last_month"),
    ],
)
async def test_pipeline_removes_articles_of_time_phrases(monkeypatch, language, query, visual, tag):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = language
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": query})
    assert result["timeTag"] == tag
    embed.embed_text.assert_awaited_once_with(visual)


async def test_nickname_resolved_before_semantic_tags():
    config = Config(vehicles={"ABC": "Chat Noir"})
    config.search.language = "fr"
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": "Chat Noir à côté du fourgon blanc"})
    assert result["keyTags"][0] == {"matchedWord": "Chat Noir", "tags": ["vehicle"]}
    assert result["objectTypes"] == ["vehicle"]
    embed.embed_text.assert_awaited_once_with("Chat Noir next to the white van")


@pytest.mark.parametrize(
    ("language", "enabled", "backend", "expected", "has_time"),
    [
        ("en", True, "dictionary", "auto rouge hier", False),
        ("fr", False, "dictionary", "auto rouge", True),
        ("fr", True, "none", "auto rouge", True),
        ("fr", True, "dictionary", "red car", True),
        ("auto", True, "dictionary", "red car", True),
    ],
)
async def test_language_and_translation_switches(language, enabled, backend, expected, has_time):
    config = Config()
    config.search.language = language
    config.search.translation.enabled = enabled
    config.search.translation.backend = backend
    svc, embed = service(config)
    result = await svc._handle_nl_parse({"querySentence": "auto rouge hier"})
    assert ("startTime" in result) == has_time
    embed.embed_text.assert_awaited_once_with(expected)


def test_yaml_and_env_search_config(tmp_path, monkeypatch):
    file = tmp_path / "config.yaml"
    file.write_text("search:\n  language: FR\n  translation:\n    enabled: true\n")
    config = load_config(file)
    assert config.search.language == "fr"
    assert config.search.translation.enabled

    monkeypatch.setenv("KEYSTONE_SEARCH_LANGUAGE", "auto")
    monkeypatch.setenv("KEYSTONE_SEARCH_AUTO_DEFAULT_LANGUAGE", " Fr ")
    config = load_config(file)
    assert config.search.language == "auto"
    assert config.search.auto_default_language == "fr"


def translator():
    return OllamaTranslator(
        "http://127.0.0.1:11434", "test-model", SearchTranslationConfig(cache_size=256)
    )


@pytest.mark.parametrize(
    ("source", "contradictory", "valid"),
    [
        ("personne sans sac à dos", "person carrying a backpack", "person without a backpack"),
        ("homme qui ne porte pas de manteau", "man in a coat", "man not wearing a coat"),
        ("aucun colis sur la galerie", "a package on the porch", "no package on the porch"),
        ("personne n'est à la porte", "someone at the door", "nobody at the door"),
        ("jamais de voiture", "a car", "never a car"),
    ],
)
async def test_ollama_validates_french_negation(monkeypatch, source, contradictory, valid):
    client = translator()
    request = AsyncMock(side_effect=[contradictory, valid])
    monkeypatch.setattr(client, "_request", request)
    assert await client.translate(source, FRENCH) is None
    assert await client.translate(source, FRENCH) == valid
    assert request.await_count == 2


@pytest.mark.parametrize(
    ("query", "masked", "model_output", "expected"),
    [
        (
            "voiture rouge près de Place des Arts",
            "voiture rouge près de <keep0>",
            "red car near <keep0>",
            "red car near Place des Arts",
        ),
        (
            "Tesla blanche AB-123-CD",
            "<keep0> blanche <keep1>",
            "white <keep0> <keep1>",
            "white Tesla AB-123-CD",
        ),
        (
            "Camion Rouge devant Rue Saint-Denis",
            "Camion Rouge devant <keep0>",
            "red truck in front of <keep0>",
            "red truck in front of Rue Saint-Denis",
        ),
    ],
)
async def test_ollama_masks_french_proper_names(monkeypatch, query, masked, model_output, expected):
    client = translator()
    request = AsyncMock(return_value=model_output)
    monkeypatch.setattr(client, "_request", request)
    assert await client.translate(query, FRENCH) == expected
    request.assert_awaited_once_with(masked, "French")


# Clock qualifiers: "du soir", "du matin", "de l'après-midi", "de la nuit".
@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("hier entre 7 h et 9 h du soir", "12-02 19:00", "12-02 21:00"),
        ("entre 7 et 9 du soir", "12-03 19:00", "12-03 21:00"),
        ("à 8 h du soir", "12-03 19:55", "12-03 20:05"),
        ("9 h du matin", "12-03 08:55", "12-03 09:05"),
        ("3 h de l'après-midi", "12-03 14:55", "12-03 15:05"),
        ("3 h de l'apres-midi", "12-03 14:55", "12-03 15:05"),
        ("3 h de l’après-midi", "12-03 14:55", "12-03 15:05"),
        ("vers 7 h du soir", "12-03 18:30", "12-03 19:30"),
        ("à 3 h de la nuit", "12-03 02:55", "12-03 03:05"),
        ("entre 11 h du matin et 2 h de l'après-midi", "12-03 11:00", "12-03 14:00"),
        # One qualifier at the end covers the start only in the same half of the day.
        ("entre 11 h et 2 h de l'après-midi", "12-03 11:00", "12-03 14:00"),
        ("entre 9 h du soir et 2 h du matin", "12-03 21:00", "12-04 02:00"),
        # 24-hour times, noon and midnight keep their meaning.
        ("à 19 h", "12-03 18:55", "12-03 19:05"),
        ("vers midi", "12-03 11:30", "12-03 12:30"),
        ("12 h du soir", "12-03 11:55", "12-03 12:05"),
        ("23 h du soir", "12-03 22:55", "12-03 23:05"),
        ("avant minuit", "12-03 00:00", "12-03 23:59"),
        ("hier jusqu'à minuit", "12-02 00:00", "12-02 23:59"),
    ],
)
def test_clock_qualifiers(phrase, start, end):
    result = parse_time_window(f"chien {phrase}", NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == "chien"
    assert (result["startTime"], result["endTime"]) == (ms(f"2026-{start}"), ms(f"2026-{end}"))


@pytest.mark.parametrize(
    "query", ["chien midi du soir", "chien 0 h du soir", "chien minuit du matin"]
)
def test_odd_clock_qualifiers_do_not_fail(query):
    assert "visualQuery" in parse_time_window(query, NOW, TZ.key, language=FRENCH)


@pytest.mark.parametrize("language", ["fr", "auto"])
async def test_pipeline_clock_qualifier(monkeypatch, language):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = language
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse(
        {"querySentence": "voiture rouge hier entre 7 h et 9 h du soir"}
    )
    assert (result["startTime"], result["endTime"]) == (
        ms("2026-12-02 19:00"),
        ms("2026-12-02 21:00"),
    )
    embed.embed_text.assert_awaited_once_with("red car")


# English text with French homographs or name elisions stays English.
@pytest.mark.parametrize(
    "query",
    [
        "person near d'Angelo yesterday",
        "woman wearing a jean jacket yesterday",
        "man near L'Oreal store",
        "a chat on the porch",
        "woman in a robe",
        "the court",
        "a pull cart in the driveway",
        "a grand piano on the porch",
        "a quad in the yard",
        "a petite woman at the door",
        "the terrain behind the house",
    ],
)
def test_english_homographs_are_not_french(query):
    assert select_language(query, "auto", "en", ()) is None
    assert select_language(query, "auto", "en", (), visual_only=True) is None


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("person near d'Angelo", "person near d'Angelo"),
        ("woman wearing a jean jacket", "woman wearing a jean jacket"),
        ("a chat on the porch", "a chat on the porch"),
        ("woman in a robe", "woman in a robe"),
        ("a pull cart", "a pull cart"),
        ("my son at the door", "my son at the door"),
        # French uses of the same words still translate.
        ("chat noir", "black cat"),
        ("femme en robe rouge", "woman wearing a red dress"),
        ("homme qui a son chien", "man with their dog"),
        ("personne qui court", "person running"),
        ("un jean bleu", "a blue jeans"),
        ("l'auto rouge", "the red car"),
    ],
)
def test_english_homographs_in_configured_french(query, expected):
    assert translate_dictionary(query, FRENCH, ()) == expected


@pytest.mark.parametrize("language", ["fr", "auto"])
@pytest.mark.parametrize(
    ("query", "visual"),
    [
        ("person near d'Angelo yesterday", "person near d'Angelo"),
        ("woman wearing a jean jacket yesterday", "woman wearing a jean jacket"),
    ],
)
async def test_pipeline_keeps_english_homographs(monkeypatch, language, query, visual):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = language
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": query})
    assert result["timeTag"] == "yesterday"
    embed.embed_text.assert_awaited_once_with(visual)


@pytest.mark.parametrize(
    "query",
    [
        "personne près de la Place d'Youville hier",
        "une personne hier soir",
        "véhicule près de l'entrée ce matin",
        "chat noir",
        "voiture de Jean Tremblay hier",
        "un jean bleu",
    ],
)
def test_french_queries_stay_french(query):
    assert select_language(query, "auto", "en", ()) is FRENCH


# "ne ... que" and "rien que" mean "only" and are not negations.
@pytest.mark.parametrize(
    ("query", "expected", "negation"),
    [
        ("il n'y a que des voitures", "only cars", False),
        ("personne ne portant qu'un manteau rouge", "person wearing only a red coat", False),
        ("rien que des camions", "only trucks", False),
        ("homme portant seulement une casquette", "man wearing only a cap", False),
        ("il n'y a pas que des voitures", None, True),
        ("pas de voiture", "no car", True),
        ("aucune personne", "no person", True),
        ("sans manteau", "without coat", True),
        ("personne ne passe", None, True),
    ],
)
def test_restrictive_ne_que(query, expected, negation):
    if expected is not None:
        assert translate_dictionary(query, FRENCH, ()) == expected
    assert FRENCH.has_negation(query) is negation


async def test_ollama_accepts_restrictive_without_negation(monkeypatch):
    client = translator()
    request = AsyncMock(return_value="only cars")
    monkeypatch.setattr(client, "_request", request)
    assert await client.translate("il n'y a que des voitures", FRENCH) == "only cars"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("camion de déneigement", "snowplow truck"),
        ("camion de deneigement", "snowplow truck"),
        ("camions de déneigement", "snowplow trucks"),
        ("camion à neige", "snowplow truck"),
        ("gratte dans la rue", "snowplow in the street"),
        ("déneigeuse", "snowplow"),
        ("deneigeuse", "snowplow"),
        ("chasse-neige", "snowplow"),
        ("chasse-neige jaune", "yellow snowplow"),
        ("déneigement", "snow removal"),
    ],
)
def test_snow_removal_vocabulary(query, expected):
    assert translate_dictionary(query, FRENCH, ()) == expected


# search.py normalizes to NFC, so decomposed accents behave like composed ones.
@pytest.mark.parametrize(
    "query",
    [
        "camion de déneigement hier après-midi",
        "véhicule près de l'entrée ce matin",
        "voiture rouge le 2 décembre",
        "personne à 15 h 30",
        "femme aux cheveux châtains",
    ],
)
def test_decomposed_accents_after_nfc(query):
    decomposed = unicodedata.normalize("NFD", query)
    assert decomposed != query
    composed = unicodedata.normalize("NFC", decomposed)
    assert select_language(composed, "auto", "en", ()) is FRENCH
    result = parse_time_window(composed, NOW, TZ.key, language=FRENCH)
    assert result == parse_time_window(query, NOW, TZ.key, language=FRENCH)
    assert translate_dictionary(result["visualQuery"], FRENCH, ()) == translate_dictionary(
        parse_time_window(query, NOW, TZ.key, language=FRENCH)["visualQuery"], FRENCH, ()
    )


@pytest.mark.parametrize("language", ["fr", "auto"])
async def test_pipeline_decomposed_accents(monkeypatch, language):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = language
    config.search.translation.enabled = True
    svc, embed = service(config)

    query = unicodedata.normalize("NFD", "camion de déneigement hier après-midi")
    result = await svc._handle_nl_parse({"querySentence": query})
    assert result["timeTag"] == "yesterday_afternoon"
    embed.embed_text.assert_awaited_once_with("snowplow truck")


# Review: counts and dates after "de ... à" or "entre ... et" are not clock times.
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("entre deux et huit personnes", "between two and eight people"),
        ("de deux à huit personnes", "of two at eight people"),
        ("chien entre 2 et 8 hommes", "dog between 2 and 8 men"),
        ("chien vers trois hommes", "dog towards three men"),
    ],
)
def test_review_quantity_ranges_are_not_clock_ranges(query, expected):
    assert parse_time_window(query, NOW, TZ.key, language=FRENCH) == {"visualQuery": query}
    assert translate_dictionary(query, FRENCH, ()) == expected


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("du 2 au 5 mars", "2026-03-02 00:00", "2026-03-06 00:00"),
        ("de 2 à 5 octobre", "2026-10-02 00:00", "2026-10-06 00:00"),
        ("entre le 2 et le 5 mars 2026", "2026-03-02 00:00", "2026-03-06 00:00"),
        ("du 28 novembre au 1er décembre", "2026-11-28 00:00", "2026-12-02 00:00"),
        # A clock marker on either side still makes a clock range.
        ("entre 14 et 16 heures", "2026-12-03 14:00", "2026-12-03 16:00"),
        ("de 14 h à 16", "2026-12-03 14:00", "2026-12-03 16:00"),
        ("entre deux et huit heures", "2026-12-03 02:00", "2026-12-03 08:00"),
    ],
)
def test_review_date_ranges_and_marked_clock_ranges(phrase, start, end):
    result = parse_time_window(f"chien {phrase}", NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == "chien"
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


# Review: a named part of the day sets the half of the day of a clock in the same query.
@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("hier soir à 8 h", "12-02 19:55", "12-02 20:05"),
        ("hier soir à 8 h 30", "12-02 20:25", "12-02 20:35"),
        ("hier soir à 20 h", "12-02 19:55", "12-02 20:05"),
        ("ce soir entre 7 h et 9 h", "12-03 19:00", "12-03 21:00"),
        ("ce soir entre 10 h et minuit", "12-03 22:00", "12-04 00:00"),
        ("ce matin entre 10 h et midi", "12-03 10:00", "12-03 12:00"),
        ("cet après-midi à 3 h", "12-03 14:55", "12-03 15:05"),
        ("lundi soir à 8 h", "11-30 19:55", "11-30 20:05"),
        ("hier soir avant minuit", "12-02 00:00", "12-02 23:59"),
        ("cette nuit entre 11 h et 2 h", "12-02 23:00", "12-03 02:00"),
        ("cette nuit à 3 h du matin", "12-03 02:55", "12-03 03:05"),
        ("cette nuit à minuit", "12-02 23:55", "12-03 00:05"),
        # A clock qualifier that cannot move the hour keeps it as written.
        ("0 h du soir", "12-02 23:55", "12-03 00:05"),
        # One qualifier at the start puts the end at its next occurrence.
        ("de 7 h du soir à 9 h", "12-03 19:00", "12-03 21:00"),
        ("de 10 h du soir à 2 h", "12-03 22:00", "12-04 02:00"),
        ("de 11 h du matin à 2 h", "12-03 11:00", "12-03 14:00"),
    ],
)
def test_review_daypart_clocks(phrase, start, end):
    result = parse_time_window(f"chien {phrase}", NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == "chien"
    assert (result["startTime"], result["endTime"]) == (ms(f"2026-{start}"), ms(f"2026-{end}"))


@pytest.mark.parametrize(
    "query",
    [
        "chien ce matin à 20 h",
        "chien hier soir à 08 h",
        "chien hier soir à 08:00",
        "chien ce matin à 8 h du soir",
        "chien hier soir entre 9 h et 7 h",
        "chien ce soir entre 07:00 et 21:00",
        "chien cette nuit à 14 h 30",
        "chien hier soir et ce matin à 8 h",
    ],
)
def test_review_rejects_clock_conflicting_with_daypart(query):
    with pytest.raises(ValueError, match="daypart|overnight"):
        parse_time_window(query, NOW, TZ.key, language=FRENCH)
    # A contradictory French time is still French.
    assert select_language(query, "auto", "en", ()) is FRENCH


@pytest.mark.parametrize("language", ["fr", "auto"])
async def test_review_conflicting_daypart_returns_correlated_protect_error(monkeypatch, language):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = language
    svc, embed = service(config)
    request_id, frame = make_request("NL_PARSE", {"querySentence": "chien ce matin à 20 h"})
    response = decode_message(await svc.handle_frame(frame))
    assert response.header["id"] == request_id
    assert response.header["errorCode"] == 5
    assert "daypart" in response.header["error"]
    embed.embed_text.assert_not_awaited()


@pytest.mark.parametrize("language", ["fr", "auto"])
@pytest.mark.parametrize(
    ("query", "start", "end"),
    [
        ("chien hier soir à 8 h", "2026-12-02 19:55", "2026-12-02 20:05"),
        ("chien ce soir entre 7 h et 9 h", "2026-12-03 19:00", "2026-12-03 21:00"),
        ("chien cette nuit entre 11 h et 2 h", "2026-12-02 23:00", "2026-12-03 02:00"),
        ("chien du 2 au 5 mars", "2026-03-02 00:00", "2026-03-06 00:00"),
    ],
)
async def test_review_pipeline_keeps_dayparts_out_of_visual_text(
    monkeypatch, language, query, start, end
):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = language
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": query})
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))
    embed.embed_text.assert_awaited_once_with("dog")


# Review: French is not selected on a form or a word it shares with English, Dutch or German.
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # A compact clock and the month abbreviations English shares.
        ("red car 2h ago", None),
        ("red car last 2h", None),
        ("red car 15h30", None),
        ("delivery 2 oct", None),
        ("person 15 nov", None),
        ("car 10 sept", None),
        ("person 5 dec", None),
        ("person le 2 oct", FRENCH),
        ("person 2 déc", FRENCH),
        ("person du 2 au 5 oct", FRENCH),
        ("person en oct", FRENCH),
        # An article needs a French word after it.
        ("auto gisteren in le mans", DUTCH),
        ("person at le mans yesterday", None),
        ("les paul guitar on the porch", None),
        ("de la soul poster", None),
        ("person near d'angelo yesterday", None),
        ("le chat", FRENCH),
        ("l'auto", FRENCH),
        ("un taxi", FRENCH),
        ("le tracteur dans la grange", FRENCH),
        # Words German also uses stay German without another French word.
        ("grosse auto", GERMAN),
        ("grosses autos", GERMAN),
        ("des autos", GERMAN),
        ("velo", GERMAN),
        ("grosse voiture", FRENCH),
        ("des chiens", FRENCH),
        ("velo rouge", FRENCH),
        ("vélo", FRENCH),
        ("kids in bonnets yesterday", None),
        # Neither a word French shares ("pantalon" is Dutch too) nor a day-first date is
        # evidence of French.
        ("pantalon gisteren", DUTCH),
        ("kat hier", DUTCH),
        # A lone "hier" is "here" in Dutch and German.
        ("Hund hier", GERMAN),
        ("man hier", None),
        ("red car hier", None),
        ("red car hier soir", FRENCH),
        ("chat hier", None),
        ("chat noir hier", FRENCH),
        ("pantalon 03-12-2026", DUTCH),
        ("pantalon rouge 03-12-2026", FRENCH),
        ("hond 03-12-2026", DUTCH),
    ],
)
def test_review_auto_selection_of_shared_forms(query, expected):
    assert select_language(query, "auto", "en", ()) is expected


@pytest.mark.parametrize("query", ["red car 2h ago", "red car last 2h"])
def test_review_english_durations_are_not_french_clock_times(query):
    assert parse_time_window(query, NOW, TZ.key, language=FRENCH) == {"visualQuery": query}


# Review: "ne ... plus" keeps its negation and "ne ... que" accepts a compound verb.
@pytest.mark.parametrize(
    ("query", "expected", "negation"),
    [
        ("personne qui ne marche plus", "person no longer walking", True),
        ("le chien ne court plus dans la cour", "the dog no longer running in the yard", True),
        ("homme qui n'a plus de manteau", "man without coat", True),
        ("il n'y a plus de voiture", "no car", True),
        ("la personne n'a transporté qu'un sac", "the person carrying only a bag", False),
        ("la personne n'a pas qu'un sac", None, True),
        ("la personne n'a plus qu'un sac", None, True),
    ],
)
def test_review_ne_plus_and_compound_ne_que(query, expected, negation):
    if expected is not None:
        translated = translate_dictionary(query, FRENCH, ())
        assert translated == expected
        # The dictionary and the negation check that guards Ollama agree.
        assert bool(NEGATION.search(translated)) is negation
    assert FRENCH.has_negation(query) is negation


async def test_review_ollama_accepts_compound_restrictive(monkeypatch):
    client = translator()
    request = AsyncMock(return_value="the person only carried a bag")
    monkeypatch.setattr(client, "_request", request)
    translated = await client.translate("la personne n'a transporté qu'un sac", FRENCH)
    assert translated == "the person only carried a bag"


async def test_review_ollama_validates_ne_plus(monkeypatch):
    client = translator()
    request = AsyncMock(side_effect=["person walking", "person no longer walking"])
    monkeypatch.setattr(client, "_request", request)
    assert await client.translate("personne qui ne marche plus", FRENCH) is None
    assert await client.translate("personne qui ne marche plus", FRENCH) == (
        "person no longer walking"
    )


# Review: a capitalised query or a Title Case compound is a description, not a proper name.
@pytest.mark.parametrize(
    ("query", "expected", "names"),
    [
        ("Livreur d'Amazon", "delivery person of Amazon", []),
        ("Camion de FedEx", "truck of FedEx", []),
        ("Camion de UPS", "truck of UPS", []),
        ("Voiture de Jean Tremblay", "car of Jean Tremblay", ["Jean Tremblay"]),
        ("Voiture de Police", "police car", []),
        ("Camion de Pompiers", "fire truck", []),
        ("Camion de Livraison", "delivery truck", []),
        ("Autobus Scolaire", "school bus", []),
        ("Raton Laveur", "raccoon", []),
        ("Coton Ouaté", "hoodie", []),
        ("Camion de Livraison de FedEx Canada", "delivery truck of FedEx Canada", ["FedEx Canada"]),
        ("Tesla Blanche de Jean Tremblay", "white Tesla of Jean Tremblay", ["Jean Tremblay"]),
        ("Chien de Marie Tremblay", "dog of Marie Tremblay", ["Marie Tremblay"]),
        # Real names are still kept whole.
        ("Rue de la Montagne", "Rue de la Montagne", ["Rue de la Montagne"]),
        ("Place d'Youville", "Place d'Youville", ["Place d'Youville"]),
        (
            "Voiture de Police devant Rue Saint-Denis",
            "police car in front of Rue Saint-Denis",
            ["Rue Saint-Denis"],
        ),
    ],
)
def test_review_capitalised_descriptions_are_translated(query, expected, names):
    assert [match[0] for match in protected_spans(query, (), FRENCH)] == names
    assert translate_dictionary(query, FRENCH, ()) == expected
    assert (select_language(query, "auto", "en", ()) is FRENCH) == (expected != query)


@pytest.mark.parametrize(
    ("query", "masked", "model_output", "expected"),
    [
        ("Voiture de Police", "Voiture de Police", "police car", "police car"),
        ("Camion de FedEx", "Camion de <keep0>", "<keep0> truck", "FedEx truck"),
        (
            "Voiture de Jean Tremblay",
            "Voiture de <keep0>",
            "car of <keep0>",
            "car of Jean Tremblay",
        ),
    ],
)
async def test_review_ollama_translates_capitalised_descriptions(
    monkeypatch, query, masked, model_output, expected
):
    client = translator()
    request = AsyncMock(return_value=model_output)
    monkeypatch.setattr(client, "_request", request)
    assert await client.translate(query, FRENCH) == expected
    request.assert_awaited_once_with(masked, "French")


def test_review_dutch_names_are_not_searched_after_a_joiner():
    # Only a profile with its own joiners looks for a name after a rejected description.
    query = "Witte Tesla van Jan de Wit"
    assert list(protected_spans(query, (), DUTCH)) == []
    assert translate_dictionary(query, DUTCH, ()) == "white Tesla van Jan de white"


# Review, optional items.
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("person near the pickup truck", "person near the pickup truck"),
        ("pickup trucks", "pickup trucks"),
        ("pickup rouge", "red pickup truck"),
        ("pick-up noir", "black pickup truck"),
        ("kids in the bonnets", "kids in the bonnets"),
        # Short make names take the colour like the full ones.
        ("Chevy rouge", "red Chevy"),
        ("VW blanche", "white VW"),
        ("Chevy Rouge", "red Chevy"),
    ],
)
def test_review_english_compounds_and_make_aliases(query, expected):
    assert translate_dictionary(query, FRENCH, ()) == expected


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("depuis hier", "2026-12-02 00:00", "2026-12-03 17:00"),
        ("depuis avant-hier", "2026-12-01 00:00", "2026-12-03 17:00"),
        ("à partir d'hier", "2026-12-02 00:00", "2026-12-03 17:00"),
        ("a partir d’aujourd’hui", "2026-12-03 00:00", "2026-12-03 17:00"),
        ("après hier", "2026-12-03 00:00", "2026-12-03 17:00"),
        ("jusqu'à hier", "1970-01-01 00:00+00:00", "2026-12-02 00:00"),
        ("avant le 2 décembre", "1970-01-01 00:00+00:00", "2026-12-02 00:00"),
        ("avant 2 décembre", "1970-01-01 00:00+00:00", "2026-12-02 00:00"),
        ("depuis le 1er novembre", "2026-11-01 00:00", "2026-12-03 17:00"),
        ("à partir du 15 novembre", "2026-11-15 00:00", "2026-12-03 17:00"),
        ("après le 15 novembre 2026", "2026-11-16 00:00", "2026-12-03 17:00"),
        ("jusqu'au 15 novembre", "1970-01-01 00:00+00:00", "2026-11-15 00:00"),
        # "avant hier" stays the day before yesterday, and an evening stays an evening.
        ("avant hier", "2026-12-01 00:00", "2026-12-02 00:00"),
        ("hier soir", "2026-12-02 18:00", "2026-12-03 00:00"),
    ],
)
def test_review_calendar_cutoffs(phrase, start, end):
    result = parse_time_window(f"chien {phrase}", NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == "chien"
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


def test_review_english_on_keeps_us_slash_date_order():
    result = parse_time_window("voiture rouge on 3/12/2026", NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == "voiture rouge"
    assert (result["startTime"], result["endTime"]) == (
        ms("2026-03-12 00:00"),
        ms("2026-03-13 00:00"),
    )
    day_first = parse_time_window("voiture rouge le 3/12/2026", NOW, TZ.key, language=FRENCH)
    assert day_first["startTime"] == ms("2026-12-03 00:00")


# The two behaviours docs/french-search.md describes for "cette nuit" and "le mois dernier".
@pytest.mark.parametrize(
    ("phrase", "now", "start", "end"),
    [
        ("cette nuit", "2026-12-03 17:00", "2026-12-02 18:00", "2026-12-03 06:00"),
        ("cette nuit", "2026-12-03 21:00", "2026-12-03 18:00", "2026-12-03 21:00"),
        ("le mois dernier", "2026-03-31 12:00", "2026-02-28 12:00", "2026-03-31 12:00"),
    ],
)
def test_review_documented_night_and_last_month(phrase, now, start, end):
    result = parse_time_window(f"chien {phrase}", ms(now), TZ.key, language=FRENCH)
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


# Second review, item 1: French still reads its own words and "hier" once it is the language.
@pytest.mark.parametrize(
    ("query", "configured", "start", "end", "visual"),
    [
        ("voiture rouge hier", "auto", "2026-12-02 00:00", "2026-12-03 00:00", "red car"),
        ("voiture rouge hier", "fr", "2026-12-02 00:00", "2026-12-03 00:00", "red car"),
        ("auto hier", "fr", "2026-12-02 00:00", "2026-12-03 00:00", "car"),
        ("chien 03-12-2026", "auto", "2026-12-03 00:00", "2026-12-04 00:00", "dog"),
        ("pantalon rouge 03-12-2026", "auto", "2026-12-03 00:00", "2026-12-04 00:00", "red pants"),
    ],
)
async def test_review2_french_keeps_shared_forms_when_selected(
    monkeypatch, query, configured, start, end, visual
):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = configured
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": query})
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))
    embed.embed_text.assert_awaited_once_with(visual)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("le 03-12-2026", FRENCH),
        ("avant le 03-12-2026", FRENCH),
        ("03-12-2026", DUTCH),
        ("15 Mai", GERMAN),
        ("le 15 mai", FRENCH),
        ("Mardi Gras parade", None),
        ("people at the soiree", None),
        ("chien en soirée", FRENCH),
        ("car parked in the cul de sac", None),
        ("L'Auto", FRENCH),
        ("L'Oréal", None),
    ],
)
def test_review2_auto_selection(query, expected):
    assert select_language(query, "auto", "en", ()) is expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("voiture dans le cul-de-sac", "car in the cul-de-sac"),
        ("voiture dans le cul de sac", "car in the cul de sac"),
        ("affiche de film noir", "poster of film noir"),
        ("menu à la carte", "menu à la carte"),
        ("woman wearing rouge", "woman wearing rouge"),
        ("woman with rouge", "woman with rouge"),
        ("une femme en rouge", "a woman in red"),
        ("manteau rouge", "red coat"),
        # Nit: "pickup" and "parking" before an English noun are already English.
        ("person in a pickup parking lot", "person in a pickup parking lot"),
        ("parking lot", "parking lot"),
        ("pickup rouge dans le parking", "red pickup truck in the parking lot"),
    ],
)
def test_review2_borrowed_and_english_phrases(query, expected):
    assert translate_dictionary(query, FRENCH, ()) == expected


def test_review2_mardi_gras_is_not_a_tuesday():
    query = "défilé du mardi gras"
    assert parse_time_window(query, NOW, TZ.key, language=FRENCH) == {"visualQuery": query}


# Second review, item 2: Unicode case folds match the patterns but are not dictionary keys.
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("un ſac rouge", "a red ſac"),
        ("LİVREUR", "LİVREUR"),
        ("femme aux cheveux griſ", "woman with griſ hair"),
        ("CHİEN NOİR", "CHİEN NOİR"),
        ("KAYAK", "KAYAK"),
    ],
)
def test_review2_unicode_case_folds_do_not_fail(query, expected):
    assert translate_dictionary(query, FRENCH, ()) == expected
    for profile in LANGUAGES.values():
        profile.detect_visual(query, True)
        profile.detect_temporal(query)
    select_language(query, "auto", "en", ())


@pytest.mark.parametrize("language", ["fr", "auto"])
async def test_review2_pipeline_unicode_case_fold(monkeypatch, language):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = language
    config.search.translation.enabled = True
    svc, embed = service(config)
    request_id, frame = make_request("NL_PARSE", {"querySentence": "un ſac rouge hier"})
    response = decode_message(await svc.handle_frame(frame))
    assert response.header["id"] == request_id
    assert response.header["error"] is None
    embed.embed_text.assert_awaited_once_with("a red ſac")


# Second review, item 3: a capitalised elision before a French word is still French.
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("L'Auto", "the car"),
        ("L'Auto Rouge", "the red car"),
        ("L’Auto Bleu Foncé", "the dark blue car"),
        ("L'Homme en Noir", "the man in black"),
        ("L'HOMME EN NOIR", "the man in black"),
        ("L'Entrée", "the driveway"),
        ("D'Entrée", "of driveway"),
        # Names keep their elision and the rest of their spelling.
        ("personne près de d'Angelo", "person near d'Angelo"),
        ("personne près de L'Oréal", "person near L'Oréal"),
        ("L'Est", "L'Est"),
        ("L'Orange", "L'Orange"),
        ("livreur d'Amazon", "delivery person of Amazon"),
    ],
)
def test_review2_capitalised_elisions(query, expected):
    assert translate_dictionary(query, FRENCH, ()) == expected


@pytest.mark.parametrize(
    ("query", "visual", "expected"),
    [
        # Before a bare "de", "affiche" is a poster and "montre" a watch, not a command.
        ("affiche de L'Oréal", "affiche de L'Oréal", "poster of L'Oréal"),
        ("montre de luxe", "montre de luxe", "montre of luxe"),
        ("affiche les chiens", "chiens", "dogs"),
        ("affiche des chiens", "chiens", "dogs"),
    ],
)
def test_review2_command_or_noun(query, visual, expected):
    result = parse_time_window(query, NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == visual
    assert translate_dictionary(visual, FRENCH, ()) == expected


# Second review, item 4: clock qualifiers and named parts of the day.
@pytest.mark.parametrize(
    "query",
    [
        "chien ce soir entre 07:00 et 9 h du soir",
        "chien cet après-midi à 3 h du soir",
        "chien hier soir et ce soir à 8 h",
        "chien hier soir et hier soir à 8 h",
        "chien à 07:00 du soir",
        "chien à 15 h du matin",
        "chien à 08 h de la nuit",
        "chien ce matin à 3 h de la nuit",
    ],
)
def test_review2_rejects_conflicting_clock_qualifiers(query):
    with pytest.raises(ValueError, match="daypart"):
        parse_time_window(query, NOW, TZ.key, language=FRENCH)


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("entre 11 h et 2 h de la nuit", "12-03 23:00", "12-04 02:00"),
        ("entre 11 h et 2 h du matin", "12-03 23:00", "12-04 02:00"),
        ("entre 10 h et 2 h du matin", "12-03 22:00", "12-04 02:00"),
        ("entre 1 h et 3 h de la nuit", "12-03 01:00", "12-03 03:00"),
        ("entre 11 h et 2 h de l'après-midi", "12-03 11:00", "12-03 14:00"),
        # A fixed start is read as written.
        ("entre 07:00 et 9 h du soir", "12-03 07:00", "12-03 21:00"),
        ("à 11 h de la nuit", "12-03 22:55", "12-03 23:05"),
        ("à 3 h de la nuit", "12-03 02:55", "12-03 03:05"),
        ("cette nuit à 11 h du soir", "12-02 22:55", "12-02 23:05"),
        ("ce soir à 11 h de la nuit", "12-03 22:55", "12-03 23:05"),
        ("cette nuit entre 11 h et 2 h du matin", "12-02 23:00", "12-03 02:00"),
        ("ce matin à 8 h du matin", "12-03 07:55", "12-03 08:05"),
        # "depuis" before a part of the day reads as English "since yesterday evening".
        ("depuis hier soir", "12-02 18:00", "12-03 00:00"),
        ("à partir d'hier soir", "12-02 18:00", "12-03 00:00"),
        ("depuis ce matin", "12-03 05:00", "12-03 12:00"),
    ],
)
def test_review2_clock_qualifier_windows(phrase, start, end):
    result = parse_time_window(f"chien {phrase}", NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == "chien"
    assert (result["startTime"], result["endTime"]) == (ms(f"2026-{start}"), ms(f"2026-{end}"))


# Second review, item 5 and the optional cutoffs: dates around New Year and numeric bounds.
@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("du 28 décembre au 3 janvier 2026", "2025-12-28 00:00", "2026-01-04 00:00"),
        ("du 28 décembre 2025 au 3 janvier 2026", "2025-12-28 00:00", "2026-01-04 00:00"),
        ("du 28 décembre 2025 au 3 janvier", "2025-12-28 00:00", "2026-01-04 00:00"),
        ("entre le 28 décembre 2025 et le 3 janvier 2026", "2025-12-28 00:00", "2026-01-04 00:00"),
        ("du 30 novembre au 2 décembre 2026", "2026-11-30 00:00", "2026-12-03 00:00"),
        ("jusqu'à 2 décembre", "1970-01-01 00:00+00:00", "2026-12-02 00:00"),
        ("à partir de 2 décembre", "2026-12-02 00:00", "2026-12-03 17:00"),
        ("avant le 03-12-2026", "1970-01-01 00:00+00:00", "2026-12-03 00:00"),
        ("depuis le 02/12/2026", "2026-12-02 00:00", "2026-12-03 17:00"),
        ("jusqu'au 02-12-2026", "1970-01-01 00:00+00:00", "2026-12-02 00:00"),
        ("après le 01-12-2026", "2026-12-02 00:00", "2026-12-03 17:00"),
        ("dès le 1-12", "2026-12-01 00:00", "2026-12-03 17:00"),
    ],
)
def test_review2_date_ranges_and_numeric_cutoffs(phrase, start, end):
    result = parse_time_window(f"chien {phrase}", NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == "chien"
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


@pytest.mark.parametrize(
    "query", ["chien du 31 novembre au 2 décembre", "chien du 29 février au 2 mars 2027"]
)
def test_review2_impossible_range_day_is_not_searched(query):
    assert "startTime" not in parse_time_window(query, NOW, TZ.key, language=FRENCH)


# Second review, optional: Title Case descriptions with modifiers before a name.
@pytest.mark.parametrize(
    ("query", "expected", "names"),
    [
        ("Vélo Bleu de Jean Tremblay", "blue bicycle of Jean Tremblay", ["Jean Tremblay"]),
        ("Fourgon Blanc de FedEx", "white van of FedEx", []),
        ("Chien Noir de Marie Tremblay", "black dog of Marie Tremblay", ["Marie Tremblay"]),
        ("Grand Camion de FedEx Canada", "big truck of FedEx Canada", ["FedEx Canada"]),
        ("L'Auto de Jean Tremblay", "the car of Jean Tremblay", ["Jean Tremblay"]),
        # A place word keeps its name, and "Jean" is a first name.
        ("Maison de Jean Tremblay", "Maison de Jean Tremblay", ["Maison de Jean Tremblay"]),
        ("Rue de la Montagne", "Rue de la Montagne", ["Rue de la Montagne"]),
        (
            "Petite Maison de Jean Tremblay",
            "Petite Maison de Jean Tremblay",
            ["Petite Maison de Jean Tremblay"],
        ),
        ("Jean de la Fontaine", "Jean de la Fontaine", ["Jean de la Fontaine"]),
        ("statue de Jean de la Fontaine", "statue of Jean de la Fontaine", ["Jean de la Fontaine"]),
    ],
)
def test_review2_title_case_descriptions_with_modifiers(query, expected, names):
    assert [match[0] for match in protected_spans(query, (), FRENCH)] == names
    assert translate_dictionary(query, FRENCH, ()) == expected


# Second review, adversarial pass: a day-first pair before a unit or an object is a count.
@pytest.mark.parametrize(
    ("query", "window", "visual"),
    [
        ("chien il y a 2-3 jours", None, "chien il y a 2-3 jours"),
        ("2-3 personnes hier", ("2026-12-02 00:00", "2026-12-03 00:00"), "2-3 personnes"),
        ("chien le 3-12 à 15 h", ("2026-12-03 14:55", "2026-12-03 15:05"), "chien"),
    ],
)
def test_review2_quantity_pairs_are_not_dates(query, window, visual):
    result = parse_time_window(query, NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == visual
    expected = (ms(window[0]), ms(window[1])) if window else (None, None)
    assert (result.get("startTime"), result.get("endTime")) == expected


# Third pass on auto: Dutch and German homographs and English loanwords stay with their
# language (UPSTREAM_AUTO), while French queries are still read as French.
@pytest.mark.parametrize(
    "query",
    [
        # Single words and colour + noun.
        "voiture",
        "chien",
        "femme",
        "camion",
        "rouge",
        "chien noir",
        "camion rouge",
        "voiture blanche",
        "sac rouge",
        "maison jaune",
        "Tesla blanche",
        "petit chien",
        "deux femmes",
        # Québec words.
        "char rouge",
        "tuque",
        "souffleuse",
        "pick-up dans l'entrée",
        "mouffette",
        # Sentences with prepositions.
        "homme en noir",
        "l'homme en noir",
        "le tracteur dans la grange",
        "chien dans la cour",
        "personne vers la porte",
        "livreur à la porte",
        "chat sur le gazon",
        "voiture dans l'allée",
        "homme sur le toit",
        "enfant sur un vélo",
        "entre les voitures",
        "garçon à vélo",
        "homme avec un sac",
        "femme aux cheveux blonds",
        # A loanword with a French word the vocabulary lacks.
        "sac oublié",
        "homme âgé",
        # French times.
        "femme hier soir",
        "femme en rouge hier",
    ],
)
def test_review3_auto_keeps_french_queries(query):
    assert select_language(query, "auto", "en", ()) is FRENCH


@pytest.mark.parametrize(
    ("query", "start", "end", "visual"),
    [
        ("red car hier soir", "2026-12-02 18:00", "2026-12-03 00:00", "red car"),
        ("dog à 15 h 30", "2026-12-03 15:25", "2026-12-03 15:35", "dog"),
        ("homme en noir hier soir", "2026-12-02 18:00", "2026-12-03 00:00", "man in black"),
        # The time is French, the loanwords reach CLIP untouched.
        ("femme fatale poster hier soir", "2026-12-02 18:00", "2026-12-03 00:00", "femme fatale poster"),
        ("pinot noir bottle à 15 h 30", "2026-12-03 15:25", "2026-12-03 15:35", "pinot noir bottle"),
    ],
)
async def test_review3_french_times_around_english_descriptions(
    monkeypatch, query, start, end, visual
):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = "auto"
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": query})
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))
    embed.embed_text.assert_awaited_once_with(visual)


@pytest.mark.parametrize(
    ("query", "start", "end", "visual"),
    [
        # Quantity guard applies only to bare hyphenated pairs, not slash or prefixed dates.
        ("03/12 chien", "2026-12-03 00:00", "2026-12-04 00:00", "chien"),
        ("le 03-12 chien", "2026-12-03 00:00", "2026-12-04 00:00", "chien"),
        ("avant le 03/12 chien", "1970-01-01 00:00+00:00", "2026-12-03 00:00", "chien"),
        ("avant le 03-12 chien", "1970-01-01 00:00+00:00", "2026-12-03 00:00", "chien"),
        # Qualified clocks take precedence over durations and resolve noon/night range bounds.
        ("chien depuis 8 heures du soir", "2026-12-02 20:00", "2026-12-03 17:00", "chien"),
        ("chien entre 11 h et midi de l'après-midi", "2026-12-03 11:00", "2026-12-03 12:00", "chien"),
        ("chien entre 11 h et 6 h de la nuit", "2026-12-03 23:00", "2026-12-04 06:00", "chien"),
        (
            "chien cette nuit entre 11 h et 6 h de la nuit",
            "2026-12-02 23:00",
            "2026-12-03 06:00",
            "chien",
        ),
        ("chien entre 14 h et 18 h de l'après-midi", "2026-12-03 14:00", "2026-12-03 18:00", "chien"),
    ],
)
def test_review3_numeric_dates_and_clock_qualifiers(query, start, end, visual):
    result = parse_time_window(query, NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == visual
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


@pytest.mark.parametrize(
    "query",
    [
        "chien à 15 h du soir",
        "chien à 20 h de l'après-midi",
        "chien à 18 h de l'après-midi",
    ],
)
def test_review3_rejects_contradictory_24h_qualifiers(query):
    with pytest.raises(ValueError, match="daypart"):
        parse_time_window(query, NOW, TZ.key, language=FRENCH)


def test_review3_determiner_name_joiner_and_partitive_command():
    assert select_language("chat sur ce parking", "auto", "en", ()) is FRENCH
    assert select_language("sac rouge ?", "auto", "en", ()) is FRENCH
    assert [match[0] for match in protected_spans("Jean Tremblay et Chien Noir", (), FRENCH)] == [
        "Jean Tremblay"
    ]
    assert (
        translate_dictionary("Jean Tremblay et Chien Noir", FRENCH, ())
        == "Jean Tremblay and black dog"
    )
    assert parse_time_window("affiche de la voiture", NOW, TZ.key, language=FRENCH) == {
        "visualQuery": "voiture"
    }
    assert parse_time_window("affiche de la neige", NOW, TZ.key, language=FRENCH) == {
        "visualQuery": "neige"
    }
    assert parse_time_window("affiche de l'eau", NOW, TZ.key, language=FRENCH) == {
        "visualQuery": "eau"
    }


def test_guillemets_preserve_quoted_phrase():
    result = parse_time_window("«voiture rouge» hier", NOW, TZ.key, language=FRENCH)
    assert result["visualQuery"] == "«voiture rouge»"
    assert (result["startTime"], result["endTime"]) == (
        ms("2026-12-02 00:00"),
        ms("2026-12-03 00:00"),
    )
    assert translate_dictionary("«voiture rouge»", FRENCH, ()) == "«voiture rouge»"
    assert select_language("«voiture rouge» hier", "auto", "en", ()) is None
    assert select_language('"voiture rouge" hier', "auto", "en", ()) is None
    assert select_language("«voiture rouge» hier soir", "auto", "en", ()) is FRENCH
