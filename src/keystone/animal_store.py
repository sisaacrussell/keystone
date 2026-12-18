"""Local animal gallery, integration settings and review records."""

import hashlib
import io
import json
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

import numpy as np
from PIL import Image

from .config import AnimalReidConfig
from .embedder import l2_normalize

SCHEMA = """
CREATE TABLE IF NOT EXISTS animals(id TEXT PRIMARY KEY, name TEXT NOT NULL, species TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS refs(
 id TEXT PRIMARY KEY, animal TEXT REFERENCES animals ON DELETE CASCADE,
 vector TEXT NOT NULL, photo BLOB, source TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS detections(
 id TEXT PRIMARY KEY, created INTEGER NOT NULL, prediction TEXT NOT NULL,
 review TEXT, photo BLOB, vector TEXT, model TEXT);
CREATE TABLE IF NOT EXISTS settings(model TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS animal_integration(
 id INTEGER PRIMARY KEY CHECK(id=1), enabled INTEGER NOT NULL, shadow INTEGER NOT NULL, publish INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS animal_event ON detections(json_extract(prediction,'$.eventId'));
CREATE TABLE IF NOT EXISTS animal_thresholds(
 owner TEXT PRIMARY KEY, min_similarity REAL, min_margin REAL, single_min_similarity REAL);
"""


LIMITS = {"min_similarity": (-1, 1), "min_margin": (0, 2), "single_min_similarity": (-1, 1)}


def checked_limits(values, *, individual, active):
    if not isinstance(values, dict) or set(values) != set(LIMITS):
        raise ValueError("Expected all threshold fields")
    for field, (low, high) in LIMITS.items():
        value = values[field]
        if value is None and (
            individual or field == "single_min_similarity" or active[field] is None
        ):
            continue
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError("Invalid threshold")
    return values


def unit_vector(values: list[float] | np.ndarray) -> np.ndarray:
    if np.shape(values) != (512,):
        raise ValueError("Invalid animal embedding shape")
    return np.asarray(l2_normalize(values, expected_dim=512))


def load_gallery(path: Path, model: str) -> dict[str, list]:
    data = json.loads(path.read_text(encoding="utf-8"))
    identities = data["identities"]
    if data["model_sha256"] != model or not isinstance(identities, dict):
        raise ValueError("Expected matching model and an identity map")
    for name, refs in identities.items():
        if not name.strip() or name == "unknown" or not isinstance(refs, list):
            raise ValueError("Expected a named identity and reference list")
        for ref in refs:
            unit_vector(ref)
    return identities


def crop_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.info.clear()  # Do not keep camera metadata or embedded EXIF thumbnails.
    image.save(buf, format="PNG")
    if buf.tell() > 4 * 1024 * 1024:
        raise ValueError("Crop too large")
    return buf.getvalue()


def legacy_id(row: dict) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


class Integration(NamedTuple):
    enabled: bool
    shadow: bool
    publish: bool

    @property
    def publishing(self) -> bool:
        return self.enabled and not self.shadow and self.publish

    @classmethod
    def parse(cls, values):
        if not isinstance(values, dict) or set(values) != set(cls._fields) or any(
            type(value) is not bool for value in values.values()
        ):
            raise ValueError("Expected three integration switches")
        return cls(**values)


class AnimalStore:
    def __init__(self, directory: Path, config: AnimalReidConfig, model: str):
        self.directory = directory
        self.config = config
        self.model = model
        self.lock = threading.Lock()
        self.ready = False
        enabled = config.shadow if config.enabled is None else config.enabled
        self.integration = Integration(enabled is True, config.shadow is not False, False)
        self._gallery = None

    @contextmanager
    def transaction(self):
        with self.lock:
            self.directory.mkdir(mode=0o700, exist_ok=True, parents=True)
            path = self.directory / "animals.sqlite3"
            if not path.exists():
                path.touch(mode=0o600)
            with closing(sqlite3.connect(path)) as db:
                db.execute("PRAGMA foreign_keys=ON")
                if not self.ready:
                    db.executescript(SCHEMA)
                    with db:
                        self._initialize(db)
                    switches = db.execute("SELECT enabled,shadow,publish FROM animal_integration").fetchone()
                    if switches:
                        if all(value in (0, 1) for value in switches):
                            self.integration = Integration(*map(bool, switches))
                        else:
                            self.integration = Integration(False, True, False)
                    self.ready = True
                with db:
                    yield db

    def _initialize(self, db):
        model = db.execute("SELECT model FROM settings").fetchone()
        if model is None:
            path = self.directory / "gallery.json"
            if path.exists():
                for key, refs in load_gallery(path, self.model).items():
                    db.execute("INSERT INTO animals VALUES(?,?,?)", (key, key, ""))
                    db.executemany(
                        "INSERT INTO refs VALUES(?,?,?,NULL,NULL)",
                        [(uuid4().hex, key, json.dumps(v)) for v in refs],
                    )
            db.execute("INSERT INTO settings VALUES(?)", (self.model,))
        elif model[0] != self.model:
            raise ValueError("Incompatible model")
        # Old shadow logs contain metadata only. Never infer a frame or a vector.
        for filename in ("results.jsonl.1", "results.jsonl"):
            path = self.directory / filename
            if not path.exists():
                continue
            with path.open() as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                        if row.get("error") or "detectionId" in row:
                            continue
                        db.execute(
                            "INSERT OR IGNORE INTO detections(id,created,prediction) VALUES(?,?,?)",
                            (legacy_id(row), int(row["keyMomentMs"]) // 1000, line),
                        )
                    except (ValueError, KeyError, AttributeError, TypeError):
                        continue
        self._prune(db)

    def _limits(self, db):
        limits = {"": {field: getattr(self.config, field) for field in LIMITS}}
        for owner, *values in db.execute("SELECT * FROM animal_thresholds"):
            limits[owner] = dict(zip(LIMITS, values, strict=True))
        # A missing YAML limit leaves that recognition mode unavailable.
        for field, (low, high) in LIMITS.items():
            value = limits[""][field]
            if type(value) not in (int, float) or not low <= value <= high:
                limits[""][field] = None
        return limits

    def _proposal(self, db, data):
        owner = data["id"]
        if not isinstance(owner, str) or (
            owner and not db.execute("SELECT 1 FROM animals WHERE id=?", (owner,)).fetchone()
        ):
            raise ValueError("Unknown profile")
        return owner, checked_limits(
            data["limits"], individual=bool(owner), active=self._limits(db)[""]
        )

    def _recognition(self, db):
        if self._gallery is None:
            gallery = {}
            for key, vector in db.execute("SELECT animal,vector FROM refs ORDER BY rowid"):
                gallery.setdefault(key, []).append(json.loads(vector))
            self._gallery = {
                key: np.stack([unit_vector(v) for v in refs])
                for key, refs in gallery.items()
                if len(refs) >= 3
            }
            self._revision = self._fingerprint(gallery)
        return self._gallery, self._revision, self._limits(db)

    def _fingerprint(self, gallery):
        payload = json.dumps(gallery, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256((self.model + payload).encode()).hexdigest()

    def recognition(self):
        with self.transaction() as db:
            return self._recognition(db)

    def gallery(self):
        return self.recognition()[0]

    def preview_data(self, data):
        with self.transaction() as db:
            owner, values = self._proposal(db, data)
            gallery, revision, limits = self._recognition(db)
            proposed = limits | {owner: values}
            rows = db.execute("""SELECT id,prediction,review FROM detections
                WHERE review IS NOT NULL AND review NOT IN ('invalid','unsure')""")
            reviewed = [(i, json.loads(p), r) for i, p, r in rows]
            # Pre-version records can only be compared conservatively against
            # the original JSON gallery. Never reconstruct their missing winner.
            path = self.directory / "gallery.json"
            legacy_matches = False
            if any("galleryRevision" not in p for _, p, _ in reviewed) and path.is_file():
                try:
                    original = json.loads(path.read_text())
                    legacy_matches = (
                        original["model_sha256"] == self.model
                        and self._fingerprint(original["identities"]) == revision
                    )
                except (KeyError, ValueError, OSError, TypeError):
                    pass
            return gallery, revision, legacy_matches, limits, proposed, reviewed

    def _prune(self, db):
        days, limit = self.config.review_days, self.config.review_limit
        if type(days) is not int or days < 1 or type(limit) is not int or limit < 1:
            raise ValueError("Invalid animal retention")
        cutoff = time.time() - days * 86400
        # Keep reviewed labels and predictions for statistics. Foreign examples
        # have their own bounded, explicitly curated evaluation set.
        db.execute(
            """UPDATE detections SET photo=NULL,vector=NULL,model=NULL
            WHERE review IS NOT 'foreign' AND photo IS NOT NULL AND
            (created < ? OR id IN (SELECT id FROM detections WHERE photo IS NOT NULL
            AND review IS NOT 'foreign' ORDER BY created DESC,rowid DESC LIMIT -1 OFFSET ?))""",
            (cutoff, limit),
        )
        db.execute(
            "DELETE FROM detections WHERE review IS NULL AND photo IS NULL AND created < ?",
            (cutoff,),
        )

    def initialize(self):
        # Apply saved settings before accepting jobs, even with the web UI disabled.
        with self.transaction():
            pass

    def prune(self):
        with self.transaction() as db:
            self._prune(db)

    def record(self, row, image, vector):
        photo = crop_bytes(image)
        with self.transaction() as db:
            db.execute(
                "INSERT INTO detections VALUES(?,?,?,NULL,?,?,?)",
                (
                    row["detectionId"],
                    int(time.time()),
                    json.dumps(row),
                    photo,
                    json.dumps(vector.tolist()),
                    self.model,
                ),
            )
            self._prune(db)

    def configure(self, data):
        switches = Integration.parse(data["integration"])
        expected = Integration.parse(data["expected"])
        with self.transaction() as db:
            if expected != self.integration:
                raise ValueError("Integration settings changed")
            db.execute("INSERT OR REPLACE INTO animal_integration VALUES(1,?,?,?)", switches)
            db.commit()
            self.integration = switches

    @staticmethod
    def _event_rows(db, event, camera):
        rows = db.execute(
            """SELECT id,prediction,review FROM detections
               WHERE json_extract(prediction,'$.eventId')=? AND json_extract(prediction,'$.cameraId')=?
               ORDER BY rowid""", (event, camera)
        )
        return [(key, json.loads(raw), review) for key, raw, review in rows]

    def previous(self, row):
        with self.transaction() as db:
            return [
                key for key, old, _ in self._event_rows(db, row["eventId"], row["cameraId"])
                if old.get("trackerID") == row["trackerID"] and old.get("keyMomentMs") == row["keyMomentMs"]
                and old.get("box") == list(row["box"])
            ]

    def summary_data(self, event, camera):
        with self.transaction() as db:
            return (
                self._event_rows(db, event, camera),
                dict(db.execute("SELECT id,name FROM animals")),
                self._limits(db),
            )

    def snapshot(self):
        with self.transaction() as db:
            animals = {
                i: dict(id=i, name=n, species=s, refs=[])
                for i, n, s in db.execute("SELECT * FROM animals ORDER BY name")
            }
            for key, owner, photo in db.execute("SELECT id,animal,photo IS NOT NULL FROM refs"):
                animals[owner]["refs"].append(dict(id=key, photo=bool(photo)))
            rows = db.execute("""SELECT d.id,d.prediction,d.review,d.photo IS NOT NULL,
                r.animal FROM detections d LEFT JOIN refs r ON r.source=d.id
                ORDER BY d.created DESC,d.rowid DESC""")
            detections = [
                dict(json.loads(pred), id=i, review=review, photo=bool(photo), reference=ref)
                for i, pred, review, photo, ref in rows
            ]
            limits = self._limits(db)
            for animal in animals.values():
                animal["limits"] = limits.get(animal["id"], dict.fromkeys(LIMITS))
            return dict(
                animals=list(animals.values()), detections=detections, limits=limits[""],
                integration=self.integration._asdict(),
            )

    def photo(self, kind, key):
        query = (
            "SELECT photo FROM refs WHERE id=?"
            if kind == "refs"
            else "SELECT photo FROM detections WHERE id=?"
        )
        with self.transaction() as db:
            row = db.execute(query, (key,)).fetchone()
            return row[0] if row else None

    def upload(self, key, vector, photo):
        with self.transaction() as db:
            self._gallery = None
            db.execute(
                "INSERT INTO refs VALUES(?,?,?,?,NULL)",
                (uuid4().hex, key, json.dumps(vector.tolist()), photo),
            )

    def change(self, data):
        op, key = data.get("action"), data.get("id")
        with self.transaction() as db:
            if op in ("promote", "remove", "delete"):
                self._gallery = None
            if op == "thresholds":
                owner, values = self._proposal(db, data)
                if owner and all(v is None for v in values.values()):
                    db.execute("DELETE FROM animal_thresholds WHERE owner=?", (owner,))
                    return
                db.execute(
                    "INSERT OR REPLACE INTO animal_thresholds VALUES(?,?,?,?)",
                    (owner, *(values[k] for k in LIMITS)),
                )
                return
            if op in ("create", "rename"):
                name = data.get("name")
                species = data.get("species")
                if (
                    not isinstance(name, str)
                    or not 1 <= len(name.strip()) <= 80
                    or species not in ("cat", "dog")
                ):
                    raise ValueError("Supply a name and species")
                if op == "create":
                    db.execute(
                        "INSERT INTO animals VALUES(?,?,?)", (uuid4().hex, name.strip(), species)
                    )
                    return
                result = db.execute(
                    "UPDATE animals SET name=?,species=? WHERE id=?", (name.strip(), species, key)
                )
            elif op == "delete" and data.get("confirm") is True:
                result = db.execute("DELETE FROM animals WHERE id=?", (key,))
                if result.rowcount:
                    db.execute("DELETE FROM animal_thresholds WHERE owner=?", (key,))
            elif op == "remove":
                result = db.execute("DELETE FROM refs WHERE id=?", (key,))
            elif op in ("review", "reviewEvent"):
                value = data["review"]
                if value not in (None, "foreign", "unsure", "invalid"):
                    if not db.execute("SELECT 1 FROM animals WHERE id=?", (value,)).fetchone():
                        raise ValueError("Unknown animal")
                if op == "reviewEvent":
                    current = dict(
                        db.execute(
                            "SELECT id,review FROM detections WHERE json_extract(prediction,'$.eventId')=?",
                            (key,),
                        )
                    )
                    if not current or value is None or current != data.get("expected"):
                        raise ValueError("Event changed")
                    if (
                        any(v is not None and v != value for v in current.values())
                        and data.get("replace") is not True
                    ):
                        raise ValueError("Confirmation required")
                    result = db.executemany(
                        "UPDATE detections SET review=? WHERE id=?", [(value, i) for i in current]
                    )
                else:
                    result = db.execute("UPDATE detections SET review=? WHERE id=?", (value, key))
                if (
                    value == "foreign"
                    and db.execute(
                        "SELECT count(*) FROM detections WHERE review='foreign' AND photo IS NOT NULL"
                    ).fetchone()[0]
                    > 100
                ):
                    raise ValueError("Foreign example storage full")
            elif op == "promote":
                self._prune(db)
                result = db.execute(
                    """INSERT INTO refs
                    SELECT ?,a.id,d.vector,d.photo,d.id FROM detections d JOIN animals a ON a.id=d.review
                    WHERE d.id=? AND d.model=? AND d.photo IS NOT NULL AND a.id=?""",
                    (uuid4().hex, key, self.model, data["animal"]),
                )
            else:
                raise ValueError("Invalid change")
            if not result.rowcount:
                raise ValueError("Item unavailable or review changed")
