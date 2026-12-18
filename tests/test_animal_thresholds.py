import json

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone.animal_reid import AnimalShadow, identify
from keystone.config import Config
from keystone.web_ui import create_status_app

X, Y = np.eye(2, 512)
BASE = dict(min_similarity=0.3678912345678, min_margin=0.05, single_min_similarity=None)
INHERIT = dict.fromkeys(BASE)


def test_modes_and_winner_only():
    limits = {"": BASE}
    one = {"first": np.stack([X] * 3)}
    both = one | {"second": np.stack([Y] * 3)}
    assert not identify({}, X, limits)["recognitionAvailable"]
    result = identify(one, X, limits)
    assert not result["recognitionAvailable"] and result["margin"] is None
    limits[""] = BASE | {"single_min_similarity": 0.9}
    assert identify(one, X, limits)["identity"] == "first"
    assert identify(one, X + Y, limits)["identity"] == "unknown"
    limits["first"] = dict(single_min_similarity=0.6, min_margin=2)
    result = identify(one, X + Y, limits)
    assert result["identity"] == "first" and result["minMargin"] is None
    assert identify(both, X, limits)["identity"] == "unknown"
    limits["second"] = dict(min_similarity=-1, min_margin=0)
    limits["first"] = dict(min_similarity=0.98)
    result = identify(both, X + 0.7 * Y, limits)
    assert result["identity"] == "unknown" and result["bestCandidate"] == "first"
    assert result["minSimilarity"] == 0.98 and result["minMargin"] == BASE["min_margin"]
    limits["first"] = dict(min_margin=0.01)
    assert identify(both, X + 0.7 * Y, limits)["minSimilarity"] == BASE["min_similarity"]


@pytest.fixture
def shadow(tmp_path):
    cfg = Config(state_dir=tmp_path)
    cfg.animal_reid.shadow = True
    cfg.animal_reid.min_similarity = BASE["min_similarity"]
    cfg.animal_reid.min_margin = BASE["min_margin"]
    obj = AnimalShadow(cfg)
    obj.directory.mkdir()
    gallery = {"one": [X.tolist()] * 3, "two": [Y.tolist()] * 3}
    (obj.directory / "gallery.json").write_text(
        json.dumps(dict(model_sha256=obj.store.model, identities=gallery))
    )
    return obj


def test_persistence_and_independent_overrides(shadow):
    store = shadow.store
    assert store.snapshot()["limits"] == BASE
    store.change(dict(action="thresholds", id="", limits=BASE | dict(min_margin=0.11)))
    custom = INHERIT | dict(min_similarity=0.99)
    store.change(dict(action="thresholds", id="one", limits=custom))
    store.change(dict(action="rename", id="one", name="New", species="cat"))
    restarted = AnimalShadow(shadow.config).store
    gallery, _, limits = restarted.recognition()
    r = identify(gallery, X + 0.4 * Y, limits)
    assert limits["one"] == custom and limits[""]["min_similarity"] == BASE["min_similarity"]
    assert r["identity"] == "unknown" and r["minMargin"] == 0.11
    restarted.change(dict(action="thresholds", id="one", limits=INHERIT))
    gallery, _, limits = restarted.recognition()
    assert identify(gallery, X + 0.4 * Y, limits)["identity"] == "one"


@pytest.mark.parametrize(
    "field,value",
    [
        ("min_similarity", True),
        ("min_similarity", float("nan")),
        ("min_similarity", 1.01),
        ("min_margin", float("inf")),
        ("min_margin", -0.1),
        ("min_margin", 2.01),
        ("single_min_similarity", -1.1),
        ("min_similarity", "0.1"),
        ("min_similarity", None),
    ],
)
def test_bad_limit(shadow, field, value):
    with pytest.raises(ValueError):
        shadow.store.change(dict(action="thresholds", id="", limits=BASE | {field: value}))
    assert shadow.store.snapshot()["limits"] == BASE


def detection(store, key, **extra):
    d = dict(
        detectionId=key,
        eventId="event",
        trackerID=key,
        keyMomentMs=456,
        identity="one",
        score=0.6,
        margin=0.1,
    )
    store.record(d | extra, Image.new("RGB", (24, 24)), X)


def test_bulk_review_atomic_then_individual(shadow):
    s = shadow.store
    detection(s, "a")
    detection(s, "b")
    s.change(dict(action="review", id="b", review="one"))
    bulk = dict(
        action="reviewEvent", id="event", review="foreign", expected={"a": None, "b": "one"}
    )
    with pytest.raises(ValueError):
        s.change(bulk)
    s.change(bulk | dict(replace=True))
    with pytest.raises(ValueError):
        s.change(bulk | dict(replace=True))
    s.change(dict(action="review", id="b", review="two"))
    rows = s.snapshot()["detections"]
    assert {d["id"]: d["review"] for d in rows} == {"a": "foreign", "b": "two"}
    assert all(
        d["identity"] == "one"
        and d["margin"] == 0.1
        and d["score"] == 0.6
        and d["reference"] is None
        for d in rows
    )


async def test_preview_access_and_history(shadow):
    s = shadow.store
    detection(s, "a")
    detection(s, "b", identity="unknown")
    detection(s, "c", identity="unknown", bestCandidate="one", margin=0.02)
    detection(s, "d", galleryRevision="obsolete")
    for key in "abcd":
        s.change(dict(action="review", id=key, review="foreign"))
    before = s.snapshot()
    app = create_status_app(dict, list, animal_shadow=shadow)
    async with TestClient(TestServer(app)) as client:
        for action in ("thresholds", "reviewEvent", "preview"):
            assert (await client.post("/api/animals", json={"action": action})).status == 403
        for owner, limits in [
            ("", BASE | dict(min_similarity=0.8)),
            ("one", INHERIT | dict(min_margin=0)),
        ]:
            res = await client.post(
                "/api/animals",
                headers={"X-Keystone-Review": "1"},
                json=dict(action="preview", id=owner, limits=limits),
            )
            assert res.status == 200
            data = await res.json()
            assert data["skipped"] == 2
            assert {r["id"] for r in data["rows"]} == {"a", "c"}
            assert all(r["simulated"] == ("one" if owner else "unknown") for r in data["rows"])
    assert s.snapshot() == before


def test_stored_rejection_and_changed_gallery(shadow, monkeypatch):
    import io

    s = shadow.store
    s.change(dict(action="thresholds", id="one", limits=INHERIT | dict(min_similarity=0.99)))
    query = (X + 0.5 * Y) / np.linalg.norm(X + 0.5 * Y)
    monkeypatch.setattr(shadow, "_embed", lambda *_: query)
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, "PNG")
    shadow._process(
        dict(cameraId="cam", eventId="event", trackerID=1, keyMomentMs=456),
        buf.getvalue(),
        (0, 0, 0.5, 0.5),
    )
    d = s.snapshot()["detections"][0]
    assert d["identity"] == "unknown" and d["bestCandidate"] == "one"
    assert d["minSimilarity"] == 0.99 and d["minMargin"] == BASE["min_margin"]
    s.change(dict(action="review", id=d["id"], review="one"))
    proposal = dict(id="one", limits=INHERIT)
    assert shadow.preview(proposal)["rows"][0]["simulated"] == "one"
    detection(s, "legacy")
    s.change(dict(action="review", id="legacy", review="one"))
    assert shadow.preview(proposal)["legacy"] == 1
    s.upload("two", Y, b"test")
    assert shadow.preview(proposal)["skipped"] == 2


async def test_animal_integration_settings(shadow):
    app = create_status_app(dict, list, animal_shadow=shadow)
    url = "/api/animals"
    headers = {"X-Keystone-Review": "1"}
    async with TestClient(TestServer(app)) as c:
        data = await (await c.get(url)).json()
        old = data["integration"]
        assert old == dict(enabled=True, shadow=True, publish=False)
        assert not data["protectReady"]
        req = dict(action="integration", expected=old)
        for bad in (None, {}, {"enabled": True}, old | {"publish": 1}, old | {"shadow": "false"}):
            assert (await c.post(url, headers=headers, json=req | {"integration": bad})).status == 400
        new = dict(enabled=True, shadow=False, publish=True)
        req["integration"] = new
        assert (await c.post(url, json=req)).status == 403
        updated = await (await c.post(url, headers=headers, json=req)).json()
        assert updated["integration"] == new and updated["limits"] == data["limits"]
        assert (await c.post(url, headers=headers, json=req)).status == 400
    assert AnimalShadow(shadow.config).store.snapshot()["integration"] == new
