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

TZ = ZoneInfo("Europe/Moscow")
DST_TZ = ZoneInfo("Europe/Berlin")
RUSSIAN = LANGUAGES["ru"]
DUTCH = LANGUAGES["nl"]
GERMAN = LANGUAGES["de"]
FRENCH = LANGUAGES["fr"]


def ms(value: str, tz: ZoneInfo = TZ) -> int:
    stamp = datetime.fromisoformat(value)
    return int((stamp if stamp.tzinfo else stamp.replace(tzinfo=tz)).timestamp() * 1000)


# Thursday 3 December 2026, 17:00 in Moscow.
NOW = ms("2026-12-03 17:00")


def service(config: Config):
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


def translator() -> OllamaTranslator:
    return OllamaTranslator(
        "http://127.0.0.1:11434", "test-model", SearchTranslationConfig(cache_size=256)
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # Core examples and inflections.
        ("красная машина", "red car"),
        ("красный грузовик", "red truck"),
        ("красное пальто", "red coat"),
        ("красные машины", "red cars"),
        ("красного фургона", "red van"),
        ("красной куртке", "red jacket"),
        ("красную машину", "red car"),
        ("красным фургоном", "red van"),
        ("красными машинами", "red cars"),
        ("красных машин", "red cars"),
        ("красном пальто", "red coat"),
        ("человек в красной куртке", "person wearing a red jacket"),
        ("человек в синей куртке", "person wearing a blue jacket"),
        ("человек в тёмно-синей куртке", "person wearing a dark blue jacket"),
        ("человек в темно-синей куртке", "person wearing a dark blue jacket"),
        ("светло-серый фургон", "light gray van"),
        ("голубой автомобиль", "light blue car"),
        ("чёрно-белый кот", "black and white cat"),
        ("черно-белый кот", "black and white cat"),
        ("женщина с сумкой", "woman with a bag"),
        ("женщина с красной сумкой", "woman with a red bag"),
        ("мужчина без шапки", "man without hat"),
        ("мужчина без красной шапки", "man without red hat"),
        ("курьер с коробкой у двери", "delivery person with a box at the door"),
        ("собака во дворе", "dog in the yard"),
        ("человек у ворот", "person at the gate"),
        ("собака возле машины", "dog near car"),
        ("курьер на крыльце", "delivery person on the porch"),
        ("машина на парковке", "car in the parking lot"),
        ("человек с собакой", "person with a dog"),
        ("мужчина с зонтом", "man with an umbrella"),
        ("женщина в оранжевой куртке", "woman wearing an orange jacket"),
        ("человек в красном", "person in red"),
        # ё and е spellings everywhere.
        ("чёрный пёс и ёж в саду", "black dog and hedgehog in the garden"),
        ("черный пес и еж в огороде", "black dog and hedgehog in the garden"),
        ("жёлтый автобус", "yellow bus"),
        ("желтый автобус", "yellow bus"),
        ("зелёный трактор", "green tractor"),
        ("зеленый трактор", "green tractor"),
        ("ребёнок с рюкзаком", "child with a backpack"),
        ("ребенок с рюкзаком", "child with a backpack"),
        # Negation.
        ("нет машины во дворе", "no car in the yard"),
        ("нет машин во дворе", "no cars in the yard"),
        ("человек не бежит", "person not running"),
        ("никого у двери", "nobody at the door"),
        ("ничего на крыльце", "nothing on the porch"),
        ("ни одной машины", "no car"),
        # Relative clauses and prepositional phrases.
        ("человек, который идёт к двери", "person walking towards the door"),
        ("люди, которые стоят у ворот", "people standing at the gate"),
        ("человек подходит к двери", "person approaching the door"),
        ("машина подъезжает к воротам", "car approaching the gate"),
        ("человек в газели", "person in van"),
    ],
)
def test_dictionary(query, expected):
    assert translate_dictionary(query, RUSSIAN, ()) == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # People.
        ("люди на улице", "people on the street"),
        ("дети во дворе", "children in the yard"),
        ("мальчик и девочка", "boy and girl"),
        ("доставщик с посылкой", "delivery person with a package"),
        ("почтальон у почтового ящика", "postman at the mailbox"),
        ("полицейский у подъезда", "police officer at the entrance"),
        # Vehicles.
        ("легковушка у дома", "car at the house"),
        ("тачка на дороге", "car on the road"),
        ("авто в гараже", "car in the garage"),
        ("фура на дороге", "truck on the road"),
        ("микроавтобус у подъезда", "minivan at the entrance"),
        ("газель у ворот", "van at the gate"),
        ("белый пикап", "white pickup truck"),
        ("чёрный внедорожник", "black SUV"),
        ("серебристый джип", "silver SUV"),
        ("мотоцикл и мопед", "motorcycle and moped"),
        ("скутер и самокат", "scooter and scooter"),
        ("велосипед и велик", "bicycle and bicycle"),
        ("жёлтое такси", "yellow taxi"),
        ("полицейская машина у шлагбаума", "police car at the barrier"),
        ("скорая помощь у подъезда", "ambulance at the entrance"),
        ("скорая во дворе", "ambulance in the yard"),
        ("машина скорой помощи", "ambulance"),
        ("машины скорой помощи", "ambulances"),
        ("машину скорой помощи", "ambulance"),
        ("нет машины скорой помощи", "no ambulance"),
        ("нет белой машины скорой помощи", "no white ambulance"),
        ("без машины скорой помощи", "without ambulance"),
        ("нет машин скорой помощи", "no ambulances"),
        ("нет доставки еды", "no food delivery"),
        ("пожарная машина на улице", "fire truck on the street"),
        ("мусоровоз за забором", "garbage truck behind the fence"),
        ("эвакуатор на парковке", "tow truck in the parking lot"),
        ("снегоуборщик у гаража", "snowblower at the garage"),
        ("снегоуборочная машина на дороге", "snowplow truck on the road"),
        ("квадроцикл и снегоход", "ATV and snowmobile"),
        # Animals.
        ("птица и ворона", "bird and crow"),
        ("голубь на крыльце", "pigeon on the porch"),
        ("лиса у калитки", "fox at the gate"),
        ("белка и заяц в саду", "squirrel and rabbit in the garden"),
        ("олень и лось", "deer and moose"),
        ("кабан и медведь", "wild boar and bear"),
        ("крыса и мышь", "rat and mouse"),
        # Objects & clothing.
        ("человек с пакетом и тележкой", "person with a bag and cart"),
        ("женщина с коляской", "woman with a stroller"),
        ("женщина в шубе", "woman wearing a fur coat"),
        ("мужчина в пуховике и шапке", "man wearing a puffer jacket and hat"),
        ("человек в толстовке", "person wearing a sweatshirt"),
        ("парень в худи и кроссовках", "man wearing a hoodie and sneakers"),
        ("мужчина в свитере и джинсах", "man wearing a sweater and jeans"),
        ("человек в футболке и шортах", "person wearing a t-shirt and shorts"),
        ("мужчина в рубашке и брюках", "man wearing a shirt and pants"),
        ("человек в штанах и ботинках", "person wearing pants and boots"),
        ("рабочий в светоотражающем жилете и каске", "worker wearing a reflective vest and hard hat"),
        ("человек в жилете и кепке", "person wearing a vest and cap"),
        ("человек в капюшоне и маске", "person wearing a hood and mask"),
        ("велосипедист в шлеме и перчатках", "cyclist wearing a helmet and gloves"),
        ("женщина в очках и юбке", "woman wearing glasses and skirt"),
        ("женщина в солнцезащитных очках и платье", "woman wearing sunglasses and dress"),
        ("девушка в сапогах", "woman wearing boots"),
        ("мужчина в форме", "man wearing a uniform"),
        # Actions & states.
        ("человек идёт по улице", "person walking along street"),
        ("мужчина стоит у окна", "man standing at the window"),
        ("собака бежит во дворе", "dog running in the yard"),
        ("машина едет по дороге", "car driving along road"),
        ("фургон паркуется у дома", "van parking at the house"),
        ("припаркованная машина у забора", "parked car at the fence"),
        ("припаркованный грузовик", "parked truck"),
        ("курьер несёт коробку", "delivery person carrying box"),
        ("курьер звонит в дверь", "delivery person ringing the doorbell"),
        ("мужчина курит на крыльце", "man smoking on the porch"),
        ("собака лает у калитки", "dog barking at the gate"),
        ("кошка лежит на крыльце", "cat lying down on the porch"),
        ("человек сидит у подъезда", "person sitting at the entrance"),
        # Numerals with people and collective numerals.
        ("два человека", "two people"),
        ("несколько человек", "several people"),
        ("много людей", "many people"),
        ("двое мужчин", "two men"),
        ("трое детей", "three children"),
        ("четверо детей", "four children"),
        ("пять человек", "five people"),
        ("один человек", "one person"),
        ("2 человека", "2 people"),
        ("мало человек", "few people"),
        # Additional verbs and motion prepositions.
        ("дети играют во дворе", "children playing in the yard"),
        ("ребёнок играет", "child playing"),
        ("машина въезжает во двор", "car driving into the yard"),
        ("машина заезжает во двор", "car driving into the yard"),
        ("машина выезжает из гаража", "car driving out of the garage"),
        ("человек заходит в дом", "person entering the house"),
        ("человек входит в дом", "person entering the house"),
        ("человек выходит из дома", "person exiting the house"),
        ("мужчина приходил", "man arriving"),
        ("человек пришёл", "person arriving"),
        ("женщина пришла", "woman arriving"),
        ("люди приходили", "people arriving"),
        ("человек уходит", "person leaving"),
        ("мужчина ушёл", "man leaving"),
        ("женщина ушла", "woman leaving"),
        ("человек открывает ворота", "person opening gate"),
        ("человек закрывает дверь", "person closing door"),
        ("собака гуляет во дворе", "dog walking in the yard"),
        ("мужчина копает в саду", "man digging in the garden"),
        ("человек стучит", "person knocking"),
        ("человек стучит в дверь", "person knocking on the door"),
        ("мужчина ждёт у ворот", "man waiting at the gate"),
        ("человек перелезает через забор", "person climbing over the fence"),
        ("человек лезет через забор", "person climbing over the fence"),
        # Question words meaning a person.
        ("кто приходил", "person arriving"),
        ("кто стоял у ворот", "person standing at the gate"),
        ("кто-нибудь у двери", "person at the door"),
        # Country-house nouns, leashes, plates, delivery, neighbors, visitors, guards, builders.
        ("собака без поводка", "dog without a leash"),
        ("собака на поводке", "dog on a leash"),
        ("человек с поводком", "person with a leash"),
        ("ворона на крыше", "crow on the roof"),
        ("кошка на балконе", "cat on the balcony"),
        ("велосипедист на тротуаре", "cyclist on the sidewalk"),
        ("собака на газоне", "dog on the lawn"),
        ("человек у теплицы", "person at the greenhouse"),
        ("мужчина у сарая", "man at the shed"),
        ("человек у бани", "person at the bathhouse"),
        ("гости в беседке", "visitors in the gazebo"),
        ("человек у колодца", "person at the well"),
        ("дети у бассейна", "children at the pool"),
        ("ребёнок на качелях", "child on the swing"),
        ("машина номер А123ВС77", "car license plate А123ВС77"),
        ("машина с номером А123ВС77", "car with license plate А123ВС77"),
        ("машина госномер А123ВС77", "car license plate А123ВС77"),
        ("машина без номера", "car without license plate"),
        ("машина без госномера", "car without license plate"),
        ("доставка еды", "food delivery"),
        ("доставка у двери", "delivery at the door"),
        ("сосед у забора", "neighbor at the fence"),
        ("соседка с собакой", "neighbor with a dog"),
        ("соседи во дворе", "neighbors in the yard"),
        ("гость у двери", "visitor at the door"),
        ("охранник у ворот", "security guard at the gate"),
        ("строитель на крыше", "construction worker on the roof"),
        # Dropped unbounded recency adverbs vs kept "только".
        ("машина недавно", "car"),
        ("машина только что", "car"),
        ("только красная машина", "only red car"),
        # Hair.
        ("блондин у двери", "blond man at the door"),
        ("блондинка с сумкой", "blond woman with a bag"),
        ("женщина с длинными волосами", "woman with long hair"),
        ("женщина с длинными светлыми волосами", "woman with long blond hair"),
        ("лысый мужчина", "bald man"),
        ("бородатый мужчина с бородой и усами", "bearded man with a beard and mustache"),
        # Vehicle makes in Cyrillic.
        ("белая Тойота", "white Toyota"),
        ("чёрный Мерседес", "black Mercedes"),
        ("синий БМВ", "blue BMW"),
        ("серая Ауди", "gray Audi"),
        ("белый Фольксваген", "white Volkswagen"),
        ("красный Хендай", "red Hyundai"),
        ("синий Хёндэ", "blue Hyundai"),
        ("белая Киа", "white Kia"),
        ("серебристая Шкода", "silver Skoda"),
        ("зелёный Рено", "green Renault"),
        ("белая Тесла", "white Tesla"),
        ("синий Форд", "blue Ford"),
        ("чёрный Ниссан", "black Nissan"),
        ("красная Мазда", "red Mazda"),
        ("белая Лада", "white car"),
        ("зелёная Нива", "green SUV"),
        ("чёрный УАЗ", "black SUV"),
        ("оранжевый КамАЗ", "orange truck"),
        ("белая Газель", "white van"),
    ],
)
def test_dictionary_vocabulary_and_makes(query, expected):
    assert translate_dictionary(query, RUSSIAN, ()) == expected


@pytest.mark.parametrize(
    ("query", "expected", "spans"),
    [
        # Russian names and street names stay whole.
        ("красная машина возле Иван Петров", "red car near Иван Петров", ["Иван Петров"]),
        ("человек возле Улицы Ленина", "person near Улицы Ленина", ["Улицы Ленина"]),
        ("человек у Красной Площади", "person at Красной Площади", ["Красной Площади"]),
        ("Иван Белый", "Иван Белый", ["Иван Белый"]),
        # Quotes of all forms stay untouched.
        ('красная машина "Чёрная Кошка"', 'red car "Чёрная Кошка"', ['"Чёрная Кошка"']),
        ("красная машина «Чёрная Кошка»", "red car «Чёрная Кошка»", ["«Чёрная Кошка»"]),
        ("белый фургон „Красная Машина“", "white van „Красная Машина“", ["„Красная Машина“"]),
        # Russian registration plates in Cyrillic and Latin lookalikes.
        ("белая Тойота А123ВС77", "white Toyota А123ВС77", ["А123ВС77"]),
        ("чёрный БМВ а123вс 777", "black BMW а123вс 777", ["а123вс 777"]),
        ("серебристая Шкода А 123 ВС 77", "silver Skoda А 123 ВС 77", ["А 123 ВС 77"]),
        ("белая Газель A123BC77", "white van A123BC77", ["A123BC77"]),
        ("белая Газель a123bc 777", "white van a123bc 777", ["a123bc 777"]),
        ("белая Газель A 123 BC 77", "white van A 123 BC 77", ["A 123 BC 77"]),
        ("белая Газель А123BC77", "white van А123BC77", ["А123BC77"]),
        ("белая Газель A123ВС77", "white van A123ВС77", ["A123ВС77"]),
        ("белая Газель А 123 BC 77", "white van А 123 BC 77", ["А 123 BC 77"]),
        ("белая Газель A 123 ВС 77", "white van A 123 ВС 77", ["A 123 ВС 77"]),
        # Title Case descriptions still translate, keeping any following multiword name whole.
        ("Красная Машина", "red car", []),
        ("Белая Тойота", "white Toyota", []),
        ("Белая Tesla", "white Tesla", []),
        ("Полицейская Машина", "police car", []),
        ("Курьер Amazon", "delivery person Amazon", []),
        ("Почтальон Иван Петров", "postman Иван Петров", ["Иван Петров"]),
        ("почтальон Иван Петров", "postman Иван Петров", ["Иван Петров"]),
        ("Почтальон Иван Белый", "postman Иван Белый", ["Иван Белый"]),
        ("Почтальон Иван Сергеевич Петров", "postman Иван Сергеевич Петров", ["Иван Сергеевич Петров"]),
        ("Иван Сергеевич Петров", "Иван Сергеевич Петров", ["Иван Сергеевич Петров"]),
        ("Иван Иванович Петров", "Иван Иванович Петров", ["Иван Иванович Петров"]),
        ("Скорая Помощь Иван Петров", "ambulance Иван Петров", ["Иван Петров"]),
        ("Скорая Помощь Петрова", "ambulance Петрова", []),
        ("Курьер Яндекс Еда", "delivery person Яндекс Еда", ["Яндекс Еда"]),
    ],
)
def test_names_quotes_and_plates(query, expected, spans):
    assert [match[0] for match in protected_spans(query, (), RUSSIAN)] == spans
    assert translate_dictionary(query, RUSSIAN, ()) == expected


def test_lowercase_latin_phrases_are_not_russian_plates():
    for query in ("a 200 et 300", "a 100 at 15:00", "a 123 am 10"):
        assert list(protected_spans(query, (), LANGUAGES["fr"])) == []
        assert list(protected_spans(query, (), RUSSIAN)) == []


def test_dictionary_protects_vehicle_nicknames_case_insensitively():
    assert (
        translate_dictionary("белый фургон рядом с Красная Машина", RUSSIAN, ("красная машина",))
        == "white van next to Красная Машина"
    )


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        # Days and parts of the day.
        ("сегодня", "12-03 00:00", "12-03 17:00"),
        ("вчера", "12-02 00:00", "12-03 00:00"),
        ("позавчера", "12-01 00:00", "12-02 00:00"),
        ("сегодня утром", "12-03 05:00", "12-03 12:00"),
        ("сегодня днём", "12-03 12:00", "12-03 18:00"),
        ("сегодня днем", "12-03 12:00", "12-03 18:00"),
        ("сегодня вечером", "12-03 18:00", "12-04 00:00"),
        ("вчера утром", "12-02 05:00", "12-02 12:00"),
        ("вчера днём", "12-02 12:00", "12-02 18:00"),
        ("вчера вечером", "12-02 18:00", "12-03 00:00"),
        ("позавчера вечером", "12-01 18:00", "12-02 00:00"),
        ("ночью", "12-02 18:00", "12-03 06:00"),
        ("этой ночью", "12-02 18:00", "12-03 06:00"),
        ("прошлой ночью", "12-02 18:00", "12-03 06:00"),
        ("вчера ночью", "12-02 18:00", "12-03 06:00"),
        ("рано утром", "12-03 05:00", "12-03 12:00"),
        ("сегодня рано утром", "12-03 05:00", "12-03 12:00"),
        ("вчера рано утром", "12-02 05:00", "12-02 12:00"),
        ("поздно вечером", "12-03 18:00", "12-04 00:00"),
        ("вчера поздно вечером", "12-02 18:00", "12-03 00:00"),
        ("поздно ночью", "12-02 18:00", "12-03 06:00"),
        ("до обеда", "12-03 05:00", "12-03 12:00"),
        ("вчера до обеда", "12-02 05:00", "12-02 12:00"),
        ("после обеда", "12-03 12:00", "12-03 18:00"),
        ("вчера после обеда", "12-02 12:00", "12-02 18:00"),
        ("в обед", "12-03 12:00", "12-03 14:00"),
        ("вчера в обед", "12-02 12:00", "12-02 14:00"),
        ("в ночь на субботу", "11-27 18:00", "11-28 06:00"),
        ("в ночь с пятницы на субботу", "11-27 18:00", "11-28 06:00"),
        ("в ночь с пятницы на субботу с 2 до 4", "11-28 02:00", "11-28 04:00"),
        ("в ночь с воскресенья на понедельник", "11-29 18:00", "11-30 06:00"),
        ("в ночь на сегодня", "12-02 18:00", "12-03 06:00"),
        ("в ночь со вчера на сегодня", "12-02 18:00", "12-03 06:00"),
        # Weeks, weekends, weekdays, months.
        ("на этой неделе", "11-30 00:00", "12-03 17:00"),
        ("на прошлой неделе", "11-23 00:00", "11-30 00:00"),
        ("в выходные", "11-28 00:00", "11-30 00:00"),
        ("в прошлые выходные", "11-28 00:00", "11-30 00:00"),
        ("в этом месяце", "12-01 00:00", "12-03 17:00"),
        ("в прошлом месяце", "11-03 17:00", "12-03 17:00"),
        ("в понедельник", "11-30 00:00", "12-01 00:00"),
        ("в прошлый понедельник", "11-30 00:00", "12-01 00:00"),
        ("в этот четверг", "12-03 00:00", "12-04 00:00"),
        ("с понедельника по среду", "11-30 00:00", "12-03 00:00"),
        ("в понедельник ночью", "11-30 18:00", "12-01 00:00"),
        # Rolling durations (with and without "последние") and ago.
        ("за последний час", "12-03 16:00", "12-03 17:00"),
        ("за час", "12-03 16:00", "12-03 17:00"),
        ("за 5 минут", "12-03 16:55", "12-03 17:00"),
        ("за сутки", "12-02 17:00", "12-03 17:00"),
        ("за двое суток", "12-01 17:00", "12-03 17:00"),
        ("за 3 дня", "11-30 17:00", "12-03 17:00"),
        ("за неделю", "11-26 17:00", "12-03 17:00"),
        ("за месяц", "11-03 17:00", "12-03 17:00"),
        ("за последние 2 часа", "12-03 15:00", "12-03 17:00"),
        ("за последние два часа", "12-03 15:00", "12-03 17:00"),
        ("за последние 24 часа", "12-02 17:00", "12-03 17:00"),
        ("за последнюю неделю", "11-26 17:00", "12-03 17:00"),
        ("за последние полчаса", "12-03 16:30", "12-03 17:00"),
        ("3 дня назад", "11-30 00:00", "12-01 00:00"),
        ("три дня назад", "11-30 00:00", "12-01 00:00"),
        ("два часа назад", "12-03 14:30", "12-03 15:30"),
        ("двадцать минут назад", "12-03 16:30", "12-03 16:50"),
        ("двенадцать часов назад", "12-03 04:30", "12-03 05:30"),
        ("час назад", "12-03 15:30", "12-03 16:30"),
        ("полчаса назад", "12-03 16:20", "12-03 16:40"),
        ("минуту назад", "12-03 16:49", "12-03 17:00"),
        ("сутки назад", "12-02 00:00", "12-03 00:00"),
        # Clock times (24-hour, 12-hour with qualifiers, named).
        ("в 15:30", "12-03 15:25", "12-03 15:35"),
        ("в 15 часов", "12-03 14:55", "12-03 15:05"),
        ("в 15 часов 30 минут", "12-03 15:25", "12-03 15:35"),
        ("в 15.30", "12-03 15:25", "12-03 15:35"),
        ("в 3 часа дня", "12-03 14:55", "12-03 15:05"),
        ("в 8 вечера", "12-03 19:55", "12-03 20:05"),
        ("в 3 часа ночи", "12-03 02:55", "12-03 03:05"),
        ("в 7 утра", "12-03 06:55", "12-03 07:05"),
        ("в час дня", "12-03 12:55", "12-03 13:05"),
        ("в час ночи", "12-03 00:55", "12-03 01:05"),
        ("в 12 дня", "12-03 11:55", "12-03 12:05"),
        ("в 12 ночи", "12-02 23:55", "12-03 00:05"),
        ("в полдень", "12-03 11:55", "12-03 12:05"),
        ("в полночь", "12-02 23:55", "12-03 00:05"),
        ("около 8 вечера", "12-03 19:30", "12-03 20:30"),
        ("примерно в 15:30", "12-03 15:00", "12-03 16:00"),
        ("с 14:00", "12-03 14:00", "12-03 17:00"),
        ("после 22:00", "12-03 22:00", "12-04 00:00"),
        ("до 9:00", "12-03 00:00", "12-03 09:00"),
        ("до полуночи", "12-03 00:00", "12-04 00:00"),
        ("сегодня до полуночи", "12-03 00:00", "12-04 00:00"),
        ("вчера до полуночи", "12-02 00:00", "12-03 00:00"),
        ("вчера вечером до полуночи", "12-02 00:00", "12-03 00:00"),
        ("прошлой ночью до полуночи", "12-02 18:00", "12-03 00:00"),
        ("вчера с 00:00 до 24:00", "12-02 00:00", "12-03 00:00"),
        ("вчера с 00:00 до полуночи", "12-02 00:00", "12-03 00:00"),
        ("вчера с 0 до 24", "12-02 00:00", "12-03 00:00"),
        ("вчера с 22:00 до 24:00", "12-02 22:00", "12-03 00:00"),
        # Clock ranges and daypart-shifted clocks.
        ("с 14:00 до 16:00", "12-03 14:00", "12-03 16:00"),
        ("с 14 до 16 часов", "12-03 14:00", "12-03 16:00"),
        ("между 14:00 и 16:00", "12-03 14:00", "12-03 16:00"),
        ("между 14 и 16 часами", "12-03 14:00", "12-03 16:00"),
        ("вчера с 14:00 до 16:00", "12-02 14:00", "12-02 16:00"),
        ("с 7 до 9 вечера", "12-03 19:00", "12-03 21:00"),
        ("с 7 вечера до 9", "12-03 19:00", "12-03 21:00"),
        ("с 10 вечера до 2", "12-03 22:00", "12-04 02:00"),
        ("с 11 до 2 ночи", "12-03 23:00", "12-04 02:00"),
        ("с 11 до 2 дня", "12-03 11:00", "12-03 14:00"),
        ("вчера вечером в 8 часов", "12-02 19:55", "12-02 20:05"),
        ("сегодня вечером с 22:00 до полуночи", "12-03 22:00", "12-04 00:00"),
        ("сегодня утром с 10 до полудня", "12-03 10:00", "12-03 12:00"),
        ("ночью с 11 до 2 часов", "12-02 23:00", "12-03 02:00"),
        ("этой ночью в 2 часа", "12-03 01:55", "12-03 02:05"),
        # Bare hour ranges.
        ("с 10 до 12", "12-03 10:00", "12-03 12:00"),
        ("от 10 до 12", "12-03 10:00", "12-03 12:00"),
        ("между 10 и 12", "12-03 10:00", "12-03 12:00"),
        ("сегодня с 9 до 18", "12-03 09:00", "12-03 18:00"),
        ("ночью с 2 до 4", "12-03 02:00", "12-03 04:00"),
        ("с 10 до 12 вчера", "12-02 10:00", "12-02 12:00"),
        ("с 10 до 12 в понедельник", "11-30 10:00", "11-30 12:00"),
        ("с 7 до 9 вечером", "12-03 19:00", "12-03 21:00"),
        ("с 18 до 24", "12-03 18:00", "12-04 00:00"),
        ("с 10 до 12 вечера", "12-03 22:00", "12-04 00:00"),
        # Dates, ordinal dates, and month spans.
        ("03.12.2026", "12-03 00:00", "12-04 00:00"),
        ("3.12", "12-03 00:00", "12-04 00:00"),
        ("03/12/2026", "12-03 00:00", "12-04 00:00"),
        ("2026-12-01", "12-01 00:00", "12-02 00:00"),
        ("3 декабря", "12-03 00:00", "12-04 00:00"),
        ("1-го декабря", "12-01 00:00", "12-02 00:00"),
        ("1-е декабря", "12-01 00:00", "12-02 00:00"),
        ("3-го", "12-03 00:00", "12-04 00:00"),
        ("28-го", "11-28 00:00", "11-29 00:00"),
        ("3-го числа", "12-03 00:00", "12-04 00:00"),
        ("3 декабря 2026 года", "12-03 00:00", "12-04 00:00"),
        ("3 декабря 2026 г.", "12-03 00:00", "12-04 00:00"),
        ("в ноябре", "11-01 00:00", "12-01 00:00"),
        ("в ноябре 2026 года", "11-01 00:00", "12-01 00:00"),
        # Date ranges and dotted clock/date disambiguation.
        ("с 2 по 5 марта", "03-02 00:00", "03-06 00:00"),
        ("с 1-го по 3-е декабря", "12-01 00:00", "12-03 17:00"),
        ("с 1-го по 3-е", "12-01 00:00", "12-03 17:00"),
        ("с 1-го по 5-е числа", "11-01 00:00", "11-06 00:00"),
        ("с 2-го по 30-е", "11-02 00:00", "12-01 00:00"),
        ("с 28-го по 2-е", "11-28 00:00", "12-03 00:00"),
        ("с 2-го по 2-е", "12-02 00:00", "12-03 00:00"),
        ("с 1-го по 31-е", "10-01 00:00", "11-01 00:00"),
        ("с 31-го по 2-е", "10-31 00:00", "11-03 00:00"),
        ("с 01.10 по 05.10", "10-01 00:00", "10-06 00:00"),
        ("вчера до 15.05", "12-02 00:00", "12-02 15:05"),
        ("вчера с 9.10 до 10.10", "12-02 09:10", "12-02 10:10"),
    ],
)
def test_russian_time_window(phrase, start, end):
    result = parse_time_window(f"Найди собаку {phrase}", NOW, TZ.key, language=RUSSIAN)
    assert result["visualQuery"] == "собаку"
    assert result["startTime"] == ms(f"2026-{start}")
    assert result["endTime"] == ms(f"2026-{end}")
    assert result["timeTag"]


@pytest.mark.parametrize(
    ("phrase", "start", "end"),
    [
        ("с утра", "2026-12-03 05:00", "2026-12-03 17:00"),
        ("сегодня с утра", "2026-12-03 05:00", "2026-12-03 17:00"),
        ("с обеда", "2026-12-03 12:00", "2026-12-03 17:00"),
        ("со вчерашнего вечера", "2026-12-02 18:00", "2026-12-03 17:00"),
        ("со вчерашнего дня", "2026-12-02 00:00", "2026-12-03 17:00"),
        ("с 1 ноября", "2026-11-01 00:00", "2026-12-03 17:00"),
        ("с 1-го", "2026-12-01 00:00", "2026-12-03 17:00"),
        ("после 1-го", "2026-12-02 00:00", "2026-12-03 17:00"),
        ("до 3-го", "1970-01-01 00:00+00:00", "2026-12-03 00:00"),
        ("после 15 ноября", "2026-11-16 00:00", "2026-12-03 17:00"),
        ("до 2 декабря", "1970-01-01 00:00+00:00", "2026-12-02 00:00"),
        ("до 02.12", "1970-01-01 00:00+00:00", "2026-12-02 00:00"),
        ("с 01.11.2026", "2026-11-01 00:00", "2026-12-03 17:00"),
        ("с 2026-11-01", "2026-11-01 00:00", "2026-12-03 17:00"),
        ("с понедельника", "2026-11-30 00:00", "2026-12-03 17:00"),
        ("после понедельника", "2026-12-01 00:00", "2026-12-03 17:00"),
        ("до среды", "1970-01-01 00:00+00:00", "2026-12-02 00:00"),
        ("с 28 декабря по 3 января 2026", "2025-12-28 00:00", "2026-01-04 00:00"),
        ("с 28 декабря 2025 по 3 января 2026", "2025-12-28 00:00", "2026-01-04 00:00"),
    ],
)
def test_open_windows_and_cross_year_ranges(phrase, start, end):
    result = parse_time_window(f"собака {phrase}", NOW, TZ.key, language=RUSSIAN)
    assert result["visualQuery"] == "собака"
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


@pytest.mark.parametrize(
    ("query", "now", "tz", "start", "end"),
    [
        ("ночью", "2026-12-03 03:00", TZ, "2026-12-02 18:00", "2026-12-03 03:00"),
        ("этой ночью", "2026-12-03 21:00", TZ, "2026-12-03 18:00", "2026-12-03 21:00"),
        ("прошлой ночью", "2026-12-03 21:00", TZ, "2026-12-02 18:00", "2026-12-03 06:00"),
        ("с утра", "2026-12-03 03:00", TZ, "2026-12-02 05:00", "2026-12-03 03:00"),
        ("с обеда", "2026-12-03 03:00", TZ, "2026-12-02 12:00", "2026-12-03 03:00"),
        ("в ночь на субботу", "2026-12-04 10:00", TZ, "2026-11-27 18:00", "2026-11-28 06:00"),
        ("в ночь с пятницы на субботу", "2026-12-04 21:00", TZ, "2026-12-04 18:00", "2026-12-04 21:00"),
        ("в ночь с пятницы на субботу", "2026-12-05 03:00", TZ, "2026-12-04 18:00", "2026-12-05 03:00"),
        ("в ночь на субботу", "2026-12-05 10:00", TZ, "2026-12-04 18:00", "2026-12-05 06:00"),
        ("в прошлом месяце", "2026-03-31 12:00", TZ, "2026-02-28 12:00", "2026-03-31 12:00"),
        # DST spring-forward and fall-back transitions (in a DST timezone).
        ("29.03.2026", "2026-04-02 15:00", DST_TZ, "2026-03-29 00:00+01:00", "2026-03-30 00:00+02:00"),
        ("25.10.2026", "2026-11-02 15:00", DST_TZ, "2026-10-25 00:00+02:00", "2026-10-26 00:00+01:00"),
        (
            "29.03.2026 с 00:00 до 24:00",
            "2026-04-02 15:00",
            DST_TZ,
            "2026-03-29 00:00+01:00",
            "2026-03-30 00:00+02:00",
        ),
        (
            "25.10.2026 до полуночи",
            "2026-11-02 15:00",
            DST_TZ,
            "2026-10-25 00:00+02:00",
            "2026-10-26 00:00+01:00",
        ),
        # Bare day-of-month ranges across short months, leap/non-leap February, and year boundaries.
        ("с 29-го по 30-е", "2026-03-03 17:00", TZ, "2026-01-29 00:00", "2026-01-31 00:00"),
        ("с 30-го по 2-е", "2026-03-03 17:00", TZ, "2026-01-30 00:00", "2026-02-03 00:00"),
        ("с 29-го по 2-е", "2026-03-03 17:00", TZ, "2026-01-29 00:00", "2026-02-03 00:00"),
        ("с 1-го по 29-е", "2026-03-03 17:00", TZ, "2026-01-01 00:00", "2026-01-30 00:00"),
        ("с 29-го по 2-е", "2024-03-03 17:00", TZ, "2024-02-29 00:00", "2024-03-03 00:00"),
        ("с 1-го по 29-е", "2024-03-03 17:00", TZ, "2024-02-01 00:00", "2024-03-01 00:00"),
        ("с 28-го по 2-е", "2026-01-03 17:00", TZ, "2025-12-28 00:00", "2026-01-03 00:00"),
        (
            "за последние два часа",
            "2026-03-29 04:15",
            DST_TZ,
            "2026-03-29 01:15+01:00",
            "2026-03-29 04:15+02:00",
        ),
    ],
)
def test_overnight_last_month_and_dst(query, now, tz, start, end):
    result = parse_time_window(query, ms(now, tz), tz.key, language=RUSSIAN)
    assert (result["startTime"], result["endTime"]) == (ms(start, tz), ms(end, tz))


@pytest.mark.parametrize(
    "query",
    [
        "машина ночью с 2 до 4",
        "машина ночью в 3 часа",
        "машина ночью с 2:00 до 4:00",
        "машина этой ночью с 2 до 4",
        "машина сегодня ночью в 3 часа",
    ],
)
def test_evening_night_clock_in_small_hours_raises_error(query):
    evening = ms("2026-12-03 20:00")
    with pytest.raises(ValueError, match="non-empty overnight time window"):
        parse_time_window(query, evening, TZ.key, language=RUSSIAN)


@pytest.mark.parametrize(
    ("query", "start", "end"),
    [
        ("машина прошлой ночью с 2 до 4", "2026-12-03 02:00", "2026-12-03 04:00"),
        ("машина вчера ночью в 3 часа", "2026-12-03 02:55", "2026-12-03 03:05"),
    ],
)
def test_evening_previous_night_clock_in_small_hours_succeeds(query, start, end):
    evening = ms("2026-12-03 20:00")
    result = parse_time_window(query, evening, TZ.key, language=RUSSIAN)
    assert result["visualQuery"] == "машина"
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


@pytest.mark.parametrize(
    "query",
    [
        "собака сегодня утром в 20:00",
        "собака вчера вечером в 08:00",
        "собака сегодня утром в 8 вечера",
        "собака сегодня днём в 8 вечера",
        "собака сегодня вечером с 07:00 до 21:00",
        "собака вчера вечером с 9 до 7 часов",
        "собака вчера вечером и сегодня утром в 8 часов",
        "собака в 15 часов утра",
        "собака в 07:00 вечера",
        "собака в 14 часов ночи",
        "собака в 9 часов дня",
        "собака сегодня утром до полуночи",
        "машина вчера вечером с 02 до 04",
        "машина вчера вечером с 02 до 04, у дома",
        "машина вчера вечером и сегодня утром с 18 до 20, у дома",
    ],
)
def test_conflicting_daypart_and_clock_raises_error(query):
    with pytest.raises(ValueError, match="daypart|overnight"):
        parse_time_window(query, NOW, TZ.key, language=RUSSIAN)
    assert select_language(query, "auto", "en", ()) is RUSSIAN


def test_empty_midnight_clock_range_raises_error():
    with pytest.raises(ValueError, match="non-empty time window"):
        parse_time_window("машина вчера с 00:00 до 00:00", NOW, TZ.key, language=RUSSIAN)


@pytest.mark.parametrize("language", ["ru", "auto"])
@pytest.mark.parametrize(
    "query",
    ["собака сегодня утром в 20:00", "машина вчера вечером с 02 до 04, у дома"],
)
async def test_conflicting_daypart_returns_protect_error(monkeypatch, language, query):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = language
    svc, embed = service(config)
    request_id, frame = make_request("NL_PARSE", {"querySentence": query})
    response = decode_message(await svc.handle_frame(frame))
    assert response.header["id"] == request_id
    assert response.header["errorCode"] == 5
    assert "daypart" in response.header["error"]
    embed.embed_text.assert_not_awaited()


@pytest.mark.parametrize(
    ("query", "visual", "has_time"),
    [
        ("2-3 машины вчера", "2-3 машины", True),
        ("собака 3 дня", "собака 3 дня", False),
        ("собака в 3 подъезде", "собака в 3 подъезде", False),
        ("с 2 до 5 человек", "с 2 до 5 человек", False),
        ("с 3 до 5 подъезда", "с 3 до 5 подъезда", False),
        ("от 2 до 5 человек", "от 2 до 5 человек", False),
        ("с 7 до 9 человек ночью", "с 7 до 9 человек", True),
        ("машина у 3-го подъезда", "машина у 3-го подъезда", False),
        ("машина у 3-го подъезда ночью", "машина у 3-го подъезда", True),
        ("машина в ночь с пятницы на понедельник", "машина в ночь с пятницы на понедельник", False),
        ("собака 31.02.2026", "собака 31.02.2026", False),
        ("собака с 31 ноября по 2 декабря", "собака с 31 ноября по 2 декабря", False),
        ("собака «вчера»", "собака «вчера»", False),
        ("собака „сегодня“", "собака „сегодня“", False),
    ],
)
def test_non_temporal_and_invalid_dates_are_not_consumed(query, visual, has_time):
    result = parse_time_window(query, NOW, TZ.key, language=RUSSIAN)
    assert result["visualQuery"] == visual
    assert ("startTime" in result) is has_time


@pytest.mark.parametrize(
    ("query", "visual", "start", "end"),
    [
        ("машина с 10 до 12, у ворот", "машина у ворот", "2026-12-03 10:00", "2026-12-03 12:00"),
        ("с 10 до 12, машина", "машина", "2026-12-03 10:00", "2026-12-03 12:00"),
        ("машина (с 10 до 12) у ворот", "машина у ворот", "2026-12-03 10:00", "2026-12-03 12:00"),
        ("3-го, машина у ворот", "машина у ворот", "2026-12-03 00:00", "2026-12-04 00:00"),
        ("машина вчера вечером с 18 до 20, у дома", "машина у дома", "2026-12-02 18:00", "2026-12-02 20:00"),
        ("машина вчера вечером с 7 до 9, у дома", "машина у дома", "2026-12-02 19:00", "2026-12-02 21:00"),
        ("машина вчера с 02 до 04, у дома", "машина у дома", "2026-12-02 02:00", "2026-12-02 04:00"),
        ("машина вчера вечером с 02 до 04 человек", "машина с 02 до 04 человек", "2026-12-02 18:00", "2026-12-03 00:00"),
        ("машина с 1-го по 5-е, у дома", "машина у дома", "2026-11-01 00:00", "2026-11-06 00:00"),
    ],
)
def test_bare_ranges_and_ordinals_before_clause_punctuation(query, visual, start, end):
    assert RUSSIAN.detect_temporal(query)
    result = parse_time_window(query, NOW, TZ.key, language=RUSSIAN)
    assert result["visualQuery"] == visual
    assert (result["startTime"], result["endTime"]) == (ms(start), ms(end))


def test_non_temporal_bare_candidates_do_not_detect_temporal():
    assert not RUSSIAN.detect_temporal("с 2 до 5 человек")
    assert not RUSSIAN.detect_temporal("с 3 до 5 подъезда")
    assert not RUSSIAN.detect_temporal("машина у 3-го подъезда")


@pytest.mark.parametrize(
    ("query", "expected_visual"),
    [
        ("найди красную машину", "красную машину"),
        ("найти человека в синей куртке", "человека в синей куртке"),
        ("покажи собаку во дворе", "собаку во дворе"),
        ("покажи мне все события с собакой", "собакой"),
        ("показать курьера у двери", "курьера у двери"),
        ("ищи белый фургон", "белый фургон"),
        ("где была кошка", "кошка"),
        ("когда был курьер", "курьер"),
        ("пожалуйста покажи кошку", "кошку"),
    ],
)
def test_command_stripping(query, expected_visual):
    assert parse_time_window(query, NOW, TZ.key, language=RUSSIAN) == {
        "visualQuery": expected_visual
    }


@pytest.mark.parametrize(
    ("query", "default", "expected"),
    [
        ("красная машина вчера", "en", RUSSIAN),
        ("человек в синей куртке сегодня утром", "en", RUSSIAN),
        ("кошка 03.12.2026", "en", RUSSIAN),
        ("снеговик 03.12.2026", "en", RUSSIAN),
        ("снеговик 03-12-2026", "en", RUSSIAN),
        ("найди снеговика 03.12.2026", "en", RUSSIAN),
        ("Почтальон Иван Петров", "en", RUSSIAN),
        ("red car вчера вечером", "en", RUSSIAN),
        ("dog в 15:30", "en", RUSSIAN),
        # Latin-only queries never select Russian.
        ("red car yesterday", "en", None),
        ("red car", "en", None),
        ("03.12.2026", "en", GERMAN),
        ("3.12", "en", None),
        ("2026-12-03", "en", None),
        ("rotes Auto 03.12.2026", "en", GERMAN),
        ("rode auto gisteren", "en", DUTCH),
        ("voiture rouge hier soir", "en", FRENCH),
        ("white van A123BC77", "en", None),
        # Protected Cyrillic inside an English query does not switch to Russian.
        ("white van А123ВС77", "en", None),
        ("white van А123BC77", "en", None),
        ("white van A123ВС77", "en", None),
        ("white van А 123 BC 77", "en", None),
        ("white van A 123 ВС 77", "en", None),
        ("white van Ж123BC77", "en", RUSSIAN),
        ('white van "Красная Машина"', "en", None),
        ("white van «Красная Машина»", "en", None),
        ("white van near Иван Петров", "en", None),
        ("Иван Сергеевич Петров", "en", None),
        # Default fallback language.
        ("car", "ru", RUSSIAN),
    ],
)
def test_auto_selection(query, default, expected):
    assert select_language(query, "auto", default, ()) is expected


@pytest.mark.parametrize(
    ("word", "visual", "negation"),
    [
        ("Красная", True, False),
        ("БМВ", True, False),
        ("Без", True, True),
        ("нет", True, True),
        ("не", True, True),
        ("ни", True, True),
        ("никого", True, True),
        ("ничего", True, True),
        ("Петров", False, False),
        ("СДЭК", False, False),
    ],
)
def test_term_classification(word, visual, negation):
    assert RUSSIAN.is_visual_term(word) is visual
    assert RUSSIAN.has_negation(word) is negation


@pytest.mark.parametrize(
    ("query", "visual", "start", "end", "object_types"),
    [
        (
            "красная машина вчера",
            "red car",
            "2026-12-02 00:00",
            "2026-12-03 00:00",
            ["vehicle"],
        ),
        (
            "человек в синей куртке сегодня утром",
            "person wearing a blue jacket",
            "2026-12-03 05:00",
            "2026-12-03 12:00",
            ["person"],
        ),
        (
            "курьер с коробкой у двери",
            "delivery person with a box at the door",
            None,
            None,
            ["person", "package"],
        ),
        (
            "собака во дворе ночью",
            "dog in the yard",
            "2026-12-02 18:00",
            "2026-12-03 06:00",
            ["animal"],
        ),
        (
            "белый фургон за последние 2 часа",
            "white van",
            "2026-12-03 15:00",
            "2026-12-03 17:00",
            ["vehicle"],
        ),
        (
            "мужчина без шапки вчера с 14:00 до 16:00",
            "man without hat",
            "2026-12-02 14:00",
            "2026-12-02 16:00",
            ["person"],
        ),
        (
            "кошка 03.12.2026",
            "cat",
            "2026-12-03 00:00",
            "2026-12-04 00:00",
            ["animal"],
        ),
        (
            "red car вчера вечером",
            "red car",
            "2026-12-02 18:00",
            "2026-12-03 00:00",
            ["vehicle"],
        ),
        (
            "машина за сутки",
            "car",
            "2026-12-02 17:00",
            "2026-12-03 17:00",
            ["vehicle"],
        ),
        (
            "машина за двое суток",
            "car",
            "2026-12-01 17:00",
            "2026-12-03 17:00",
            ["vehicle"],
        ),
        (
            "машина с 10 до 12",
            "car",
            "2026-12-03 10:00",
            "2026-12-03 12:00",
            ["vehicle"],
        ),
        (
            "машина ночью с 2 до 4",
            "car",
            "2026-12-03 02:00",
            "2026-12-03 04:00",
            ["vehicle"],
        ),
        (
            "велосипед у забора с утра",
            "bicycle at the fence",
            "2026-12-03 05:00",
            "2026-12-03 17:00",
            ["vehicle"],
        ),
        (
            "машина в ночь с пятницы на субботу",
            "car",
            "2026-11-27 18:00",
            "2026-11-28 06:00",
            ["vehicle"],
        ),
        (
            "машина в этом месяце",
            "car",
            "2026-12-01 00:00",
            "2026-12-03 17:00",
            ["vehicle"],
        ),
        (
            "машина только что",
            "car",
            None,
            None,
            ["vehicle"],
        ),
        (
            "машина 1-го декабря",
            "car",
            "2026-12-01 00:00",
            "2026-12-02 00:00",
            ["vehicle"],
        ),
        (
            "кто приходил вчера",
            "person arriving",
            "2026-12-02 00:00",
            "2026-12-03 00:00",
            ["person"],
        ),
        (
            "человек перелезает через забор",
            "person climbing over the fence",
            None,
            None,
            ["person"],
        ),
        (
            "машина номер А123ВС77",
            "car license plate А123ВС77",
            None,
            None,
            ["vehicle"],
        ),
    ],
)
@pytest.mark.parametrize("language", ["ru", "auto"])
async def test_russian_nl_parse_wire(
    monkeypatch, language, query, visual, start, end, object_types
):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = language
    config.search.translation.enabled = True
    svc, embed = service(config)

    request_id, request = make_request("NL_PARSE", {"querySentence": query})
    response = decode_message(await svc.handle_frame(request))
    assert response.header["id"] == request_id
    assert response.header["errorCode"] == 0
    assert response.body["objectTypes"] == object_types
    assert {tag for row in response.body["keyTags"] for tag in row["tags"]} <= svc.vocab.tags
    expected_window = (ms(start), ms(end)) if start and end else (None, None)
    assert (response.body.get("startTime"), response.body.get("endTime")) == expected_window
    embed.embed_text.assert_awaited_once_with(visual)


@pytest.mark.parametrize(
    ("language", "enabled", "backend", "expected", "has_time"),
    [
        ("en", True, "dictionary", "красная машина вчера", False),
        ("ru", False, "dictionary", "красная машина", True),
        ("ru", True, "none", "красная машина", True),
        ("ru", True, "dictionary", "red car", True),
        ("auto", True, "dictionary", "red car", True),
    ],
)
async def test_language_and_translation_switches(language, enabled, backend, expected, has_time):
    config = Config()
    config.search.language = language
    config.search.translation.enabled = enabled
    config.search.translation.backend = backend
    svc, embed = service(config)
    result = await svc._handle_nl_parse({"querySentence": "красная машина вчера"})
    assert ("startTime" in result) == has_time
    embed.embed_text.assert_awaited_once_with(expected)


async def test_nickname_resolved_before_semantic_tags():
    config = Config(vehicles={"ABC": "Чёрная Кошка"})
    config.search.language = "ru"
    config.search.translation.enabled = True
    svc, embed = service(config)

    result = await svc._handle_nl_parse({"querySentence": "Чёрная Кошка рядом с белым фургоном"})
    assert result["keyTags"][0] == {"matchedWord": "Чёрная Кошка", "tags": ["vehicle"]}
    assert result["objectTypes"] == ["vehicle"]
    embed.embed_text.assert_awaited_once_with("Чёрная Кошка next to white van")


@pytest.mark.parametrize("language", ["ru", "auto"])
async def test_pipeline_decomposed_cyrillic_nfc(monkeypatch, language):
    monkeypatch.setattr("keystone.search.time.time", lambda: NOW / 1000)
    config = Config()
    config.search.language = language
    config.search.translation.enabled = True
    svc, embed = service(config)

    query = unicodedata.normalize("NFD", "чёрный пёс сегодня днём")
    assert query != "чёрный пёс сегодня днём"
    result = await svc._handle_nl_parse({"querySentence": query})
    assert (result["startTime"], result["endTime"]) == (
        ms("2026-12-03 12:00"),
        ms("2026-12-03 18:00"),
    )
    embed.embed_text.assert_awaited_once_with("black dog")


def test_yaml_and_env_search_config(tmp_path, monkeypatch):
    file = tmp_path / "config.yaml"
    file.write_text("search:\n  language: RU\n  translation:\n    enabled: true\n")
    config = load_config(file)
    assert config.search.language == "ru"
    assert config.search.translation.enabled

    monkeypatch.setenv("KEYSTONE_SEARCH_LANGUAGE", "auto")
    monkeypatch.setenv("KEYSTONE_SEARCH_AUTO_DEFAULT_LANGUAGE", " Ru ")
    config = load_config(file)
    assert config.search.language == "auto"
    assert config.search.auto_default_language == "ru"


@pytest.mark.parametrize(
    ("source", "contradictory", "valid"),
    [
        ("мужчина без шапки", "man in a hat", "man without a hat"),
        ("нет машины во дворе", "car in the yard", "no car in the yard"),
        ("человек не бежит", "person running", "person not running"),
        ("никого у двери", "someone at the door", "nobody at the door"),
        ("ничего на крыльце", "something on the porch", "nothing on the porch"),
    ],
)
async def test_ollama_validates_russian_negation(monkeypatch, source, contradictory, valid):
    client = translator()
    request = AsyncMock(side_effect=[contradictory, valid])
    monkeypatch.setattr(client, "_request", request)
    assert await client.translate(source, RUSSIAN) is None
    assert await client.translate(source, RUSSIAN) == valid
    assert request.await_count == 2
    assert bool(NEGATION.search(translate_dictionary(source, RUSSIAN, ())))


@pytest.mark.parametrize(
    ("query", "masked", "model_output", "expected"),
    [
        (
            "красная машина возле Иван Петров",
            "красная машина возле <keep0>",
            "red car near <keep0>",
            "red car near Иван Петров",
        ),
        (
            "белая Tesla А123ВС77",
            "белая <keep0> <keep1>",
            "white <keep0> <keep1>",
            "white Tesla А123ВС77",
        ),
        (
            "серебристая Шкода А 123 ВС 77",
            "серебристая Шкода <keep0>",
            "silver Skoda <keep0>",
            "silver Skoda А 123 ВС 77",
        ),
        (
            "курьер СДЭК у Улицы Ленина",
            "курьер <keep0> у <keep1>",
            "delivery person <keep0> at <keep1>",
            "delivery person СДЭК at Улицы Ленина",
        ),
        (
            "Красная Машина «Чёрная Кошка»",
            "Красная Машина <keep0>",
            "red car <keep0>",
            "red car «Чёрная Кошка»",
        ),
        (
            "Почтальон Иван Петров",
            "Почтальон <keep0>",
            "postman <keep0>",
            "postman Иван Петров",
        ),
        (
            "белый фургон А123BC77",
            "белый фургон <keep0>",
            "white van <keep0>",
            "white van А123BC77",
        ),
    ],
)
async def test_ollama_masks_russian_literals_and_passes_language_name(
    monkeypatch, query, masked, model_output, expected
):
    client = translator()
    request = AsyncMock(return_value=model_output)
    monkeypatch.setattr(client, "_request", request)
    assert await client.translate(query, RUSSIAN) == expected
    request.assert_awaited_once_with(masked, "Russian")


@pytest.mark.parametrize("query", ["KРАСНАЯ", "ſобака", "İван"])
def test_unicode_case_folds_do_not_fail(query):
    translate_dictionary(query, RUSSIAN, ())
    RUSSIAN.detect_visual(query, True)
    RUSSIAN.detect_temporal(query)
    select_language(query, "auto", "en", ())
