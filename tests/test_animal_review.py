import json
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from keystone.animal_reid import AnimalShadow
from keystone.config import Config
from keystone.web_ui import create_status_app

VECTOR = np.eye(1, 512)[0]
PHOTO = Image.new("RGB", (72, 81), "green")


@pytest.fixture
def shadow(tmp_path):
    cfg = Config(state_dir=tmp_path)
    cfg.animal_reid.shadow = True
    cfg.animal_reid.review_limit = 2
    return AnimalShadow(cfg)


def record(store, key):
    store.record(
        dict(
            detectionId=key,
            eventId="evt",
            trackerID=1,
            keyMomentMs=4500,
            cameraId="cam",
            identity="unknown",
            score=0.2,
            margin=0.01,
        ),
        PHOTO,
        VECTOR,
    )


async def test_dashboard_roundtrip(shadow, monkeypatch):
    app = create_status_app(dict, list, animal_shadow=shadow)
    headers = {"X-Keystone-Review": "1"}
    url = "/api/animals"
    async with TestClient(TestServer(app)) as client:
        assert (await client.post(url, json={})).status == 403
        assert (
            await client.post(url, headers=headers | {"Origin": "https://example.org"}, json={})
        ).status == 403

        async def change(action, status=200, **kwargs):
            res = await client.post(url, headers=headers, json=dict(action=action, **kwargs))
            assert res.status == status
            return await res.json()

        await change("create", 400, name="Test", species="other")
        state = await change("create", name="Test", species="dog")
        key = state["animals"][0]["id"]
        state = await change("rename", name="Edited", id=key, species="dog")
        assert state["animals"][0] == dict(
            name="Edited",
            id=key,
            species="dog",
            refs=[],
            limits=dict(min_similarity=None, min_margin=None, single_min_similarity=None),
        )
        record(shadow.store, "one")
        for review in ("unsure", "invalid", "foreign", key):
            state = await change("review", id="one", review=review)
            assert state["detections"][0]["identity"] == "unknown"
            assert state["detections"][0]["review"] == review
            assert not state["animals"][0]["refs"]
        assert "vector" not in json.dumps(state)
        embed = Mock(return_value=VECTOR)
        monkeypatch.setattr(shadow, "_embed", embed)
        state = await change("promote", id="one", animal=key)
        embed.assert_not_called()
        await change("promote", 400, id="one", animal=key)
        ref = state["animals"][0]["refs"][0]["id"]
        image = await client.get(url + "/refs/" + ref)
        assert image.headers["Cache-Control"] == "no-store"
        assert Image.open(BytesIO(await image.read())).tobytes() == PHOTO.tobytes()
        await change("remove", id=ref)
        assert (await client.get(url + "/refs/" + ref)).status == 404
        buf = BytesIO()
        PHOTO.save(buf, "PNG")
        for _ in range(3):
            assert (
                await client.post(url + "/" + key + "/photo", headers=headers, data=buf.getvalue())
            ).status == 200
        assert shadow.store.gallery()[key].shape == (3, 512)
        await change("delete", 400, id=key)
        assert not (await change("delete", id=key, confirm=True))["animals"]
        assert not shadow.store.gallery()


@pytest.mark.parametrize("proxied", [False, True])
async def test_animal_review_origin(shadow, proxied):
    if proxied:
        shadow.config.web.external_origin = "https://dashboard.example"
    app = create_status_app(dict, list, animal_shadow=shadow)
    async with TestClient(TestServer(app)) as client:
        async def post(origin, **headers):
            response = await client.post(
                "/api/animals", headers={"Host": "dashboard.example", "Origin": origin, **headers},
                json={"action": "create", "name": "Maple", "species": "cat"},
            )
            return response.status

        review = {"X-Keystone-Review": "1"}
        origin = "https://dashboard.example" if proxied else "http://dashboard.example"
        assert await post(origin) == 403
        assert await post(origin, **review) == 200
        assert await post(origin + ":8443", **review) == 403
        assert await post("null", **review) == 403
        spoofed = {
            "Forwarded": "host=other.example;proto=https",
            "X-Forwarded-Host": "other.example",
            "X-Forwarded-Proto": "https",
        }
        assert await post("https://other.example", **review, **spoofed) == 403
        if proxied:
            assert await post("http://dashboard.example", **review) == 403
        else:
            assert await post("https://dashboard.example", **review, **{"X-Forwarded-Proto": "https"}) == 403


async def test_network_allowlist_applies_to_animals(shadow):
    app = create_status_app(dict, list, animal_shadow=shadow, allowed_clients=["192.0.2.0/24"])
    async with TestClient(TestServer(app)) as client:
        assert (await client.get("/api/animals")).status == 403
        assert (await client.get("/api/animals/refs/test")).status == 403


def test_retention_and_revision(shadow):
    store = shadow.store
    store.change(dict(action="create", name="Pet", species="cat"))
    owner = store.snapshot()["animals"][0]["id"]
    record(store, "neg")
    store.change(dict(action="review", id="neg", review="foreign"))
    record(store, "positive")
    store.change(dict(action="review", id="positive", review=owner))
    with store.transaction() as db:
        db.execute("UPDATE detections SET model='different' WHERE id='positive'")
    with pytest.raises(ValueError):
        store.change(dict(action="promote", id="positive", animal=owner))
    with store.transaction() as db:
        db.execute("UPDATE detections SET model=? WHERE id='positive'", (store.model,))
    store.change(dict(action="promote", id="positive", animal=owner))
    for key in ("first", "second", "third"):
        record(store, key)
    assert store.photo("detections", "first") is None
    assert store.photo("detections", "second")
    with store.transaction() as db:
        db.execute("UPDATE detections SET created=1")
    store.prune()
    assert store.photo("detections", "neg")
    assert not store.photo("detections", "second")
    assert store.snapshot()["animals"][0]["refs"][0]["photo"]
    assert len(store.snapshot()["detections"]) == 2


def test_metadata_only_history_and_storage_error(shadow, monkeypatch):
    shadow.directory.mkdir()
    log = shadow.directory / "results.jsonl"
    log.write_text(
        json.dumps(dict(eventId="old", identity="unknown", keyMomentMs=2000000000000)) + "\n"
    )
    row = shadow.store.snapshot()["detections"][0]
    assert not row["photo"]
    monkeypatch.setattr(shadow, "_embed", lambda *_: VECTOR)
    monkeypatch.setattr(shadow.store, "record", Mock(side_effect=OSError("storage")))
    buf = BytesIO()
    PHOTO.save(buf, "PNG")
    shadow._process({"eventId": "new"}, buf.getvalue(), (0, 0, 0.5, 0.5))
    assert json.loads(log.read_text().splitlines()[-1])["identity"] == "unknown"
    assert len(AnimalShadow(shadow.config).store.snapshot()["detections"]) == 1
