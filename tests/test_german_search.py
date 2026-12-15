from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

from keystone.config import Config, load_config
from keystone.languages import LANGUAGES, select_language, translate_dictionary
from keystone.ram_tags import RamTagVocabulary
from keystone.search import SearchService
from keystone.temporal import parse_time_window
from keystone.ucp4 import decode_message, make_request

TZ = ZoneInfo("Europe/Berlin")
GERMAN = LANGUAGES["de"]


def ms(value: str) -> int:
    stamp = datetime.fromisoformat(value)
    return int((stamp if stamp.tzinfo else stamp.replace(tzinfo=TZ)).timestamp() * 1000)


NOW = ms("2026-12-03 17:00")


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("rotes Auto", "red car"),
        ("weißer Transporter", "white van"),
        ("weisser Transporter", "white van"),
        ("Person mit blauer Jacke", "person wearing a blue jacket"),
        ("Frau trägt eine rote Jacke", "woman wearing a red jacket"),
        ("Frau mit Hut", "woman wearing a hat"),
        ("Mann mit Brille", "man wearing glasses"),
        ("Mann mit Rucksack", "man with backpack"),
        ("alter Hund", "old dog"),
        ("Hund gross", "dog big"),
        ("Paketbote mit Paket", "delivery person with package"),
        ("schwarze Katzen und braune Hunde", "black cats and brown dogs"),
        ("Kinder mit gelben Rucksäcken", "children with yellow backpacks"),
        ("Kinder mit gelben Rucksaecken", "children with yellow backpacks"),
        ("grüner Lkw fährt weg", "green truck driving away"),
        ("Radfahrer fährt vorbei", "cyclist driving past"),
        ("Person auf dem Fahrrad", "person on a bicycle"),
        ("Mann fährt Fahrrad", "man riding a bicycle"),
        ("geparktes Auto vor dem Haus", "parked car in front of the house"),
        ("Fuchs im Garten", "fox in the garden"),
        ("Reh an der Einfahrt", "deer at the driveway"),
        ("kein Auto in der Einfahrt", "no car in the driveway"),
        ("silbergraues Auto", "silver car"),
        ("anthrazitfarbener Wagen", "dark gray car"),
        ("Hund läuft über die STRASSE", "dog walking over the street"),
        ("red car outside MIT", "red car outside MIT"),
        ("person in MIT hoodie", "person in MIT hoodie"),
        ("KİNDER", "KİNDER"),
    ],
)
def test_dictionary(query, expected):
    assert translate_dictionary(query, GERMAN, ()) == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Person, die zur Haustür läuft", "person walking to the front door"),
        ("Person, die nicht klingelt", "person not ringing the doorbell"),
        ("person die ein paket trägt", "person carrying a package"),
        ("Mann und die Frau laufen", "man and the woman walking"),
        ("Paketbote stellt ein Paket ab", "delivery person dropping off a package"),
        ("Paketbote holt ein Paket ab", "delivery person picking up a package"),
        ("Paketbote stellt ein Paket nicht ab", "delivery person not dropping off a package"),
        ("Person, die vor der Tür nicht läuft", "person not walking in front of the door"),
        ("Person, die ohne Jacke läuft", "person walking without jacket"),
    ],
)
def test_word_order(query, expected):
    assert translate_dictionary(query, GERMAN, ()) == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # German capitalises nouns, so known camera terms are descriptions, not names.
        ("Weißer Tesla M-AB-123", "white Tesla M-AB-123"),
        ("Rotes Auto", "red car"),
        ('rotes Auto "Schwarze Katze"', 'red car "Schwarze Katze"'),
        ("Person mit „Hund“", "person with „Hund“"),
        ("a kind dog", "a kind dog"),
        ("the auto parts shop", "the auto parts shop"),
        ("person near the hut", "person near the hut"),
        ("rote cars", "rote cars"),
    ],
)
def test_names_and_english_homographs(query, expected):
    assert translate_dictionary(query, GERMAN, ()) == expected


def test_dictionary_protects_vehicle_nicknames():
    assert translate_dictionary("roter Transporter neben Rotes Auto", GERMAN, ("rotes auto",)) == (
        "red van next to Rotes Auto"
    )


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("heute", "12-03 00:00", "12-03 17:00"),
        ("gestern", "12-02 00:00", "12-03 00:00"),
        ("vorgestern", "12-01 00:00", "12-02 00:00"),
        ("heute Nacht", "12-02 18:00", "12-03 06:00"),
        ("letzte Nacht", "12-02 18:00", "12-03 06:00"),
        ("gestern Nacht", "12-02 18:00", "12-03 06:00"),
        ("heute Morgen", "12-03 05:00", "12-03 12:00"),
        ("heute früh", "12-03 05:00", "12-03 12:00"),
        ("heute Nachmittag", "12-03 12:00", "12-03 18:00"),
        ("heute Abend", "12-03 18:00", "12-04 00:00"),
        ("gestern Abend", "12-02 18:00", "12-03 00:00"),
        ("gestern frueh", "12-02 05:00", "12-02 12:00"),
        ("letzte Woche", "11-23 00:00", "11-30 00:00"),
        ("diese Woche", "11-30 00:00", "12-03 17:00"),
        ("letztes Wochenende", "11-28 00:00", "11-30 00:00"),
        ("in den letzten zwei Stunden", "12-03 15:00", "12-03 17:00"),
        ("in der letzten Stunde", "12-03 16:00", "12-03 17:00"),
        ("in der letzten halben Stunde", "12-03 16:30", "12-03 17:00"),
        ("seit 3 Stunden", "12-03 14:00", "12-03 17:00"),
        ("vor drei Tagen", "11-30 00:00", "12-01 00:00"),
        ("vor einer Stunde", "12-03 15:30", "12-03 16:30"),
        ("zwischen 14 und 16 Uhr", "12-03 14:00", "12-03 16:00"),
        ("von 14 bis 16 Uhr", "12-03 14:00", "12-03 16:00"),
        ("zwischen 7 und 9 Uhr abends", "12-03 19:00", "12-03 21:00"),
        ("zwischen 14.30 und 16:15", "12-03 14:30", "12-03 16:15"),
        ("gestern zwischen 14 und 16 Uhr", "12-02 14:00", "12-02 16:00"),
        ("gestern um 15:30", "12-02 15:25", "12-02 15:35"),
        ("gestern um 15.30 Uhr", "12-02 15:25", "12-02 15:35"),
        ("gestern um halb vier", "12-02 03:25", "12-02 03:35"),
        ("gestern um 8 Uhr abends", "12-02 19:55", "12-02 20:05"),
        ("gestern ab 20 Uhr", "12-02 20:00", "12-03 17:00"),
        ("letzten Montag", "11-30 00:00", "12-01 00:00"),
        ("am Montag", "11-30 00:00", "12-01 00:00"),
        ("Montagabend", "11-30 18:00", "12-01 00:00"),
        ("von Montag bis Mittwoch", "11-30 00:00", "12-03 00:00"),
        ("im November", "11-01 00:00", "12-01 00:00"),
        ("am 2. Dezember", "12-02 00:00", "12-03 00:00"),
        ("am 03.12.2026", "12-03 00:00", "12-04 00:00"),
        ("3.12.26", "12-03 00:00", "12-04 00:00"),
        ("03.12.", "12-03 00:00", "12-04 00:00"),
        ("03/12/2026", "12-03 00:00", "12-04 00:00"),
    ],
)
def test_german_time_window(phrase, start, end):
    result = parse_time_window(f"Suche nach einem Hund {phrase}", NOW, TZ.key, language=GERMAN)
    assert result["visualQuery"] == "Hund"
    assert result["startTime"] == ms(f"2026-{start}")
    assert result["endTime"] == ms(f"2026-{end}")
    assert result["timeTag"]


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("gestern Abend um 8 Uhr", "12-02 19:55", "12-02 20:05"),
        ("gestern Nachmittag um drei Uhr", "12-02 14:55", "12-02 15:05"),
        ("heute Abend zwischen 7 und 9 Uhr", "12-03 19:00", "12-03 21:00"),
        ("abends um halb neun", "12-03 20:25", "12-03 20:35"),
        ("Montagabend um 8 Uhr", "11-30 19:55", "11-30 20:05"),
        ("heute Morgen um 8 Uhr", "12-03 07:55", "12-03 08:05"),
        ("heute Abend zwischen 10 und 12 Uhr", "12-03 22:00", "12-04 00:00"),
        ("gestern Nacht um 11 Uhr", "12-02 22:55", "12-02 23:05"),
        ("nachts zwischen 11 und 2 Uhr", "12-02 23:00", "12-03 02:00"),
        ("um 12 Uhr nachts", "12-02 23:55", "12-03 00:05"),
        ("um 8.30 Uhr abends", "12-03 20:25", "12-03 20:35"),
        ("heute Morgen zwischen 10 und 12 Uhr", "12-03 10:00", "12-03 12:00"),
        ("um 11 Uhr nachts", "12-02 22:55", "12-02 23:05"),
        ("zwischen 11 und 2 Uhr nachts", "12-02 23:00", "12-03 02:00"),
        ("gestern um 11 Uhr nachts", "12-02 22:55", "12-02 23:05"),
        ("um 4 Uhr morgens", "12-03 03:55", "12-03 04:05"),
        ("um 5 Uhr abends", "12-03 16:55", "12-03 17:05"),
        ("heute Abend zwischen 9.10 und 10.10", "12-03 21:10", "12-03 22:10"),
        ("gestern zwischen 9.10 und 10.10", "12-02 09:10", "12-02 10:10"),
        ("heute bis 15.05", "12-03 00:00", "12-03 15:05"),
        ("zwischen 11 Uhr nachts und 2 Uhr", "12-02 23:00", "12-03 02:00"),
        ("seit heute Morgen um 8 Uhr", "12-03 07:55", "12-03 08:05"),
        ("gestern Mittag um 1 Uhr", "12-02 12:55", "12-02 13:05"),
    ],
)
def test_part_of_day_applies_to_the_clock(phrase, start, end):
    """A span's part of the day moves a 12-hour clock and is consumed with it."""
    result = parse_time_window(f"Hund {phrase}", NOW, TZ.key, language=GERMAN)
    assert result["visualQuery"] == "Hund"
    assert (result["startTime"], result["endTime"]) == (ms(f"2026-{start}"), ms(f"2026-{end}"))


@pytest.mark.parametrize(
    "phrase",
    [
        "heute Morgen um 20 Uhr",
        "heute Abend um 08:00",
        "heute Abend zwischen 07:00 und 21:00",
        "gestern Abend heute Morgen um 8 Uhr",
        "gestern Abend um 8 Uhr morgens",
        "heute Abend um 12 Uhr",
        "heute Abend um 13 Uhr",
        "heute Abend um 14:00",
        "heute Abend um 00:30",
        "heute Morgen um 02:00",
        "heute Morgen um 4 Uhr",
        "heute Nachmittag um 18:30",
        "gestern Abend zwischen 9 und 7 Uhr",
        "heute Abend zwischen 23 und 9 Uhr",
        "gestern Abend at 08:00",
        "um 20 Uhr heute Morgen",
        "um 9 Uhr nachmittags",
        "um 4 Uhr abends",
    ],
)
def test_clock_conflicting_with_part_of_day_is_rejected(phrase):
    """Like the Dutch profile, a contradiction is an error rather than a guessed window."""
    with pytest.raises(ValueError, match="daypart"):
        parse_time_window(f"Hund {phrase}", NOW, TZ.key, language=GERMAN)


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("am 2. Oktober", "10-02 00:00", "10-03 00:00"),
        ("von 2 bis 5 Oktober", "10-02 00:00", "10-06 00:00"),
        ("vom 2. bis 5. Oktober", "10-02 00:00", "10-06 00:00"),
        ("zwischen dem 2. und 5. Oktober", "10-02 00:00", "10-06 00:00"),
        ("vom 2. Oktober bis 5. Oktober", "10-02 00:00", "10-06 00:00"),
    ],
)
def test_bare_numbers_are_not_clock_times(phrase, start, end):
    """A number without Uhr, minutes or a part of the day starts a date, not a clock."""
    result = parse_time_window(f"Hund {phrase}", NOW, TZ.key, language=GERMAN)
    assert result["visualQuery"] == "Hund"
    assert (result["startTime"], result["endTime"]) == (ms(f"2026-{start}"), ms(f"2026-{end}"))


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("vor 2. März", "1970-01-01 00:00+00:00", "2026-03-02 00:00"),
        ("vor dem 2.3.2026", "1970-01-01 00:00+00:00", "2026-03-02 00:00"),
        ("bis 15. Mai", "1970-01-01 00:00+00:00", "2026-05-15 00:00"),
        ("bis zum 15. Mai", "1970-01-01 00:00+00:00", "2026-05-15 00:00"),
        ("seit 3. August", "2026-08-03 00:00", "2026-12-03 17:00"),
        ("ab 3.8.", "2026-08-03 00:00", "2026-12-03 17:00"),
        ("nach 2. Oktober", "2026-10-03 00:00", "2026-12-03 17:00"),
        ("seit gestern", "2026-12-02 00:00", "2026-12-03 17:00"),
        ("seit Montag", "2026-11-30 00:00", "2026-12-03 17:00"),
        ("bis vor 3 Tagen", "1970-01-01 00:00+00:00", "2026-11-30 00:00"),
        ("vor 3 Tagen", "2026-11-30 00:00", "2026-12-01 00:00"),
        ("vor 03.12.", "1970-01-01 00:00+00:00", "2026-12-03 00:00"),
        ("bis 15.05.", "1970-01-01 00:00+00:00", "2026-05-15 00:00"),
        ("seit 03.08.", "2026-08-03 00:00", "2026-12-03 17:00"),
        ("vor 2.10.", "1970-01-01 00:00+00:00", "2026-10-02 00:00"),
        ("bis gestern", "1970-01-01 00:00+00:00", "2026-12-02 00:00"),
        ("vor dem Montag", "1970-01-01 00:00+00:00", "2026-11-30 00:00"),
        ("nach Montag", "2026-12-01 00:00", "2026-12-03 17:00"),
    ],
)
def test_date_cutoffs(phrase, start, end):
    """vor/bis/seit/ab/nach before a date bound the search like the Dutch voor/tot/vanaf/na."""
    result = parse_time_window(f"Hund {phrase}", NOW, TZ.key, language=GERMAN)
    assert result["visualQuery"] == "Hund"
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("ab 14.30", "12-03 14:30", "12-03 17:00"),
        ("bis 15.05 Uhr", "12-03 00:00", "12-03 15:05"),
        ("um 03.12", "12-03 03:07", "12-03 03:17"),
    ],
)
def test_dotted_clock_needs_uhr_after_a_date_preposition(phrase, start, end):
    """After a date preposition "bis 15.05." is a date; Uhr, um or a bad date keep a clock."""
    result = parse_time_window(f"Hund {phrase}", NOW, TZ.key, language=GERMAN)
    assert result["visualQuery"] == "Hund"
    assert (result["startTime"], result["endTime"]) == (ms(f"2026-{start}"), ms(f"2026-{end}"))


@pytest.mark.parametrize(
    "phrase",
    [
        "vom 1.10. bis 5.10.",
        "von 1.10. bis 5.10.",
        "zwischen dem 1.10. und dem 5.10.",
        "vom 1.10. bis zum 5.10.",
        "vom 01.10.2026 bis 05.10.2026",
    ],
)
def test_dotted_date_range(phrase):
    result = parse_time_window(f"Hund {phrase}", NOW, TZ.key, language=GERMAN)
    assert result["visualQuery"] == "Hund"
    assert (result["startTime"], result["endTime"]) == (ms("2026-10-01"), ms("2026-10-06"))


def test_vom_dotted_date_range_stays_dates_with_daypart():
    result = parse_time_window("Hund vom 7.10. bis 9.10. abends", NOW, TZ.key, language=GERMAN)
    assert (result["startTime"], result["endTime"]) == (ms("2026-10-07"), ms("2026-10-10"))


def test_dotted_times_are_not_a_date_range():
    """An impossible date or "Uhr" keeps "von 10.30 bis 11.45" a clock range."""
    for phrase, start, end in (
        ("von 10.30 bis 11.45", "10:30", "11:45"),
        ("von 9.10 bis 10.10 Uhr", "09:10", "10:10"),
    ):
        result = parse_time_window(f"Hund {phrase}", NOW, TZ.key, language=GERMAN)
        assert (result["startTime"], result["endTime"]) == (
            ms(f"2026-12-03 {start}"),
            ms(f"2026-12-03 {end}"),
        )


def test_night_after_the_clock_is_the_most_recent_night():
    """At 17:00, "um 11 Uhr nachts" is last night, not tonight in the future."""
    result = parse_time_window("Hund um 11 Uhr nachts", NOW, TZ.key, language=GERMAN)
    assert result["timeTag"] == "last_night"


def test_bare_number_after_um_stays_text():
    assert parse_time_window("Hund um 3", NOW, TZ.key, language=GERMAN) == {
        "visualQuery": "Hund um 3"
    }


def test_overnight_clock_range():
    result = parse_time_window(
        "Fuchs letzte Nacht zwischen 23 und 2 Uhr", NOW, TZ.key, language=GERMAN
    )
    assert (result["startTime"], result["endTime"]) == (
        ms("2026-12-02 23:00"),
        ms("2026-12-03 02:00"),
    )


def test_invalid_date_sets_no_time_filter():
    assert "startTime" not in parse_time_window("Auto 31.02.2026", NOW, TZ.key, language=GERMAN)


def test_clock_is_not_read_as_a_date():
    result = parse_time_window("Auto 14.30 Uhr Hund", NOW, TZ.key, language=GERMAN)
    assert (result["startTime"], result["endTime"]) == (
        ms("2026-12-03 14:25"),
        ms("2026-12-03 14:35"),
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("blue car yesterday", None),
        ("kind man in a van", None),
        ("person in a hoodie", None),
        ("find red car", None),
        ("die hard", None),
        ("person near the hut", None),
        ("car 2 august", None),
        ("Auto", None),
        ("rotes Auto", GERMAN),
        ("red car gestern", GERMAN),
        ("Person mit Hund", GERMAN),
        ("Person mit „Hund“", GERMAN),
        ("zeig mir alles", GERMAN),
        ("rode auto gisteren", LANGUAGES["nl"]),
        ("white van 2.5 TDI yesterday", None),
        ("person 99.9", None),
        ("van 14.30", None),
        ("person in Die Hard shirt yesterday", None),
        ("red car near Des Moines", None),
        ("red car near Place des Arts", None),
        ("im looking for a red car", None),
        ("gross car", None),
        ("alter ego", None),
        ("Fuchs im Garten", GERMAN),
        ("großes Auto", GERMAN),
        ("Auto vom 2. bis 5. Oktober", GERMAN),
        ("rotes Auto vom 2. bis 5. Oktober", GERMAN),
        ("Auto vor 2-3-2026", GERMAN),
        ("auto voor 2-3-2026", LANGUAGES["nl"]),
        ("um 20 Uhr heute Morgen", GERMAN),
        ("red car outside MIT yesterday", None),
        ("person in MIT hoodie yesterday", None),
        ("vogel 14.30", LANGUAGES["nl"]),
        ("personen 99.9", LANGUAGES["nl"]),
    ],
)
def test_auto_selection(query, expected):
    assert select_language(query, "auto", "en", ()) is expected


def test_auto_visual_only_ignores_temporal_evidence():
    assert select_language("vogel 14.30", "auto", "en", (), visual_only=True) is LANGUAGES["nl"]


@pytest.mark.parametrize("query", ["personne près des voitures hier", "rode auto 5 oktober"])
def test_auto_leaves_other_languages_alone(query):
    """German shares "des" and month names, which must not take another language's query."""
    assert select_language(query, "auto", "en", ()) is not GERMAN


def test_auto_default_language_can_be_german():
    assert select_language("Auto", "auto", "de", ()) is GERMAN


@pytest.mark.parametrize(
    ("query", "negated"),
    [
        ("kein Auto", True),
        ("Person ohne Jacke", True),
        ("niemand an der Tür", True),
        ("rotes Auto", False),
    ],
)
def test_negation(query, negated):
    assert GERMAN.has_negation(query) is negated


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
    ("language", "query", "visual", "object_types"),
    [
        ("de", "silbernes Auto gestern", "silver car", ["vehicle"]),
        ("de", "Weißer Tesla gestern", "white Tesla", ["vehicle"]),
        ("de", "Person auf dem Fahrrad gestern", "person on a bicycle", ["person", "vehicle"]),
        ("auto", "Paketbote mit Paket gestern", "delivery person with package", None),
        ("auto", "schwarze Katze gestern", "black cat", None),
    ],
)
async def test_german_query_matches_english_wire(
    monkeypatch, language, query, visual, object_types
):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = language
    config.search.translation.enabled = True
    svc, embed = service(config)
    responses = []
    for text in (query, f"{visual} yesterday"):
        request_id, request = make_request("NL_PARSE", {"querySentence": text})
        response = decode_message(await svc.handle_frame(request))
        assert response.header["id"] == request_id
        assert response.header["errorCode"] == 0
        responses.append(response.body)
        embed.embed_text.assert_awaited_with(visual)

    assert responses[0] == responses[1]
    if object_types is not None:
        assert responses[0]["objectTypes"] == object_types
    assert responses[0]["startTime"] == ms("2026-12-02 00:00")
    assert responses[0]["endTime"] == ms("2026-12-03 00:00")


async def test_german_time_with_translation_off():
    config = Config()
    config.search.language = "de"
    svc, embed = service(config)
    result = await svc._handle_nl_parse({"querySentence": "rotes Auto gestern"})
    assert "startTime" in result
    embed.embed_text.assert_awaited_once_with("rotes Auto")


def test_yaml_and_env_select_german(tmp_path, monkeypatch):
    file = tmp_path / "config.yaml"
    file.write_text("search:\n  language: DE\n  translation:\n    enabled: true\n")
    assert load_config(file).search.language == "de"

    monkeypatch.setenv("KEYSTONE_SEARCH_LANGUAGE", "auto")
    monkeypatch.setenv("KEYSTONE_SEARCH_AUTO_DEFAULT_LANGUAGE", "de")
    config = load_config(file)
    assert (config.search.language, config.search.auto_default_language) == ("auto", "de")
