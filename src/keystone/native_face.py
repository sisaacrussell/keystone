"""Native UniFi Protect Face Recognition payloads (Protect 7.4.112 wire contracts).

Two delivery paths share Keystone's SCRFD + ArcFace :class:`~keystone.face.FaceRecognizer`:

* **AI Key** (``supportFaceRecognition``, legacy G4/G5 cameras via Legacy Camera Enhancement):
  the ``recognize-anything`` multipart callback gains a ``"face"`` JSON part validated by
  Protect's ``faceInferenceSchema`` plus one JPEG per face whose multipart field name is the
  face tracker ID (``saveFaceRecognition`` looks the bytes up via ``files[`${trackerID}`]``).
* **AI Port** (paired ONVIF cameras): ``EventSmartDetect`` carries ``objectType: "face"``
  descriptors, and the leave edge's ``trackerIDAttrMap`` entry (``attributeSchema``) carries the
  embedding so Protect's ``FaceRecognizer.publishFace`` feeds ``ubnt_ai_daemon``'s face DB.

``isRecognizable`` for faces requires a non-empty ``faceEmbed`` array and a tracker ID, so every
face published here carries a 512-dim L2-normalized ArcFace vector.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .face import FACE_EMBED_DIM, DetectedFace

# AI Key face tracker IDs live in their own range so they never collide with Protect's person
# tracker IDs reused in ``ram`` searchSnapshots, or with LPR tracker IDs (920_000+).
FACE_TRACKER_ID_BASE = 910_000
FACE_TRACKER_ID_LIMIT = 920_000

FACE_DEDUP_SIMILARITY = 0.55  # same-event faces at/above this cosine collapse into one track
PERSON_LINK_MIN_CONTAINMENT = 0.5  # share of the face box inside a person box
PERSON_LINK_MAX_DT_MS = 1500
MAX_EVENT_FACES = 8

# (timestamp_ms, tracker_id, [x, y, w, h] in 0..1000) person boxes from Protect personMeta.
PersonBox = tuple[int, int, Sequence[float]]


def embed_list(vec: np.ndarray | Sequence[float], *, digits: int = 6) -> list[float]:
    """512 L2-normalized floats rounded for JSON (re-normalized defensively)."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.shape != (FACE_EMBED_DIM,):
        raise ValueError(f"faceEmbed must be {FACE_EMBED_DIM}-dim, got {arr.shape}")
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("faceEmbed has zero or non-finite norm")
    return [round(float(v), digits) for v in arr / norm]


def face_mask(det_score: float) -> dict[str, Any]:
    return {"confidence": max(1, min(99, round(float(det_score) * 100))), "val": "face"}


def _xywh_to_xyxy(box: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, w, h = (float(v) for v in box[:4])
    return (x, y, x + w, y + h)


def face_containment(face_xywh: Sequence[float], person_xywh: Sequence[float]) -> float:
    """Fraction of the face box (0..1000 xywh) that lies inside the person box."""
    f = _xywh_to_xyxy(face_xywh)
    p = _xywh_to_xyxy(person_xywh)
    iw = max(0.0, min(f[2], p[2]) - max(f[0], p[0]))
    ih = max(0.0, min(f[3], p[3]) - max(f[1], p[1]))
    area = max(1e-6, (f[2] - f[0]) * (f[3] - f[1]))
    return (iw * ih) / area


def link_person_tracker(
    face_xywh: Sequence[float],
    face_ts: int | None,
    person_boxes: Sequence[PersonBox],
    *,
    min_containment: float = PERSON_LINK_MIN_CONTAINMENT,
    max_dt_ms: int = PERSON_LINK_MAX_DT_MS,
) -> int | None:
    """Person tracker whose box (nearest in time) unambiguously contains the face.

    Mirrors Protect's ``linkAiKeyFacesToPersons``: per tracker take the box closest to the face
    timestamp, require containment >= ``min_containment`` and prefer a box whose upper half holds
    the face centre. Two equally good candidates (overlapping people) -> ``None``.
    """
    nearest: dict[int, tuple[int, Sequence[float]]] = {}
    for ts, tracker, coord in person_boxes:
        dt = 0 if face_ts is None else abs(int(ts) - int(face_ts))
        if dt > max_dt_ms:
            continue
        if tracker not in nearest or dt < nearest[tracker][0]:
            nearest[tracker] = (dt, coord)
    fx, fy, fw, fh = (float(v) for v in face_xywh[:4])
    cx, cy = fx + fw / 2.0, fy + fh / 2.0
    ranked: list[tuple[float, int, int, int]] = []
    for tracker, (dt, coord) in nearest.items():
        cont = face_containment(face_xywh, coord)
        if cont < min_containment:
            continue
        px, py, pw, ph = (float(v) for v in coord[:4])
        upper = int(px <= cx <= px + pw and py <= cy <= py + 0.5 * ph)
        ranked.append((round(cont, 3), upper, -dt, int(tracker)))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    if len(ranked) > 1 and ranked[0][:3] == ranked[1][:3]:
        return None
    return ranked[0][3]


@dataclass
class EventFace:
    """One distinct face within an event: its best observation plus every sighting."""

    tracker_id: int
    best: DetectedFace
    observations: list[DetectedFace] = field(default_factory=list)
    linked_person_tracker_id: int | None = None

    @property
    def best_ts(self) -> int:
        return int(self.best.frame_ts) if self.best.frame_ts is not None else int(time.time() * 1000)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / max(1e-12, float(np.linalg.norm(a) * np.linalg.norm(b))))


def deduplicate_event_faces(
    faces: Sequence[DetectedFace],
    *,
    person_boxes: Sequence[PersonBox] = (),
    similarity: float = FACE_DEDUP_SIMILARITY,
    tracker_id_base: int = FACE_TRACKER_ID_BASE,
    max_faces: int = MAX_EVENT_FACES,
) -> list[EventFace]:
    """Collapse same-person faces across an event's frames into one track each.

    Faces are visited best-quality first; each joins the existing track whose best embedding has
    cosine >= ``similarity`` (two faces in the same frame never merge), otherwise starts a new
    track. The highest-quality observation stays the track's snapshot + embedding.
    """
    usable = [f for f in faces if f.embedding is not None]
    usable.sort(key=lambda f: (f.quality_score, f.detection.sharpness, f.score), reverse=True)
    tracks: list[EventFace] = []
    for face in usable:
        emb = np.asarray(face.embedding, dtype=np.float32)
        best_track: EventFace | None = None
        best_sim = similarity
        for tr in tracks:
            if any(o.frame_ts == face.frame_ts and o.image is face.image for o in tr.observations):
                continue
            sim = _cos(emb, np.asarray(tr.best.embedding, dtype=np.float32))
            if sim >= best_sim:
                best_sim, best_track = sim, tr
        if best_track is not None:
            best_track.observations.append(face)
            continue
        if len(tracks) >= max_faces:
            continue
        tracks.append(EventFace(tracker_id=0, best=face, observations=[face]))

    # Stable, chronological tracker IDs (first sighting order).
    def _first_ts(tr: EventFace) -> int:
        return min((o.frame_ts for o in tr.observations if o.frame_ts is not None), default=0)

    tracks.sort(key=_first_ts)
    for i, tr in enumerate(tracks, start=1):
        tid = tracker_id_base + i
        if tid >= FACE_TRACKER_ID_LIMIT:
            raise ValueError("face tracker ID range exhausted")
        tr.tracker_id = tid
        tr.observations.sort(key=lambda o: o.frame_ts if o.frame_ts is not None else 0)
        if person_boxes:
            tr.linked_person_tracker_id = link_person_tracker(
                tr.best.box_1000(), tr.best.frame_ts, person_boxes
            )
            for obs in tr.observations:
                if tr.linked_person_tracker_id is not None:
                    break
                tr.linked_person_tracker_id = link_person_tracker(
                    obs.box_1000(), obs.frame_ts, person_boxes
                )
    return tracks


def face_descriptor(
    tracker_id: int, face: DetectedFace, *, zones: Sequence[int] = ()
) -> dict[str, Any]:
    """``eventTracks[].descriptors[]`` entry for one face sighting."""
    return {
        "attributes": {"faceMask": face_mask(face.score)},
        "boxColor": "#ffffff",
        "confidenceLevel": max(1, min(99, round(face.score * 100))),
        "coord": [int(v) for v in face.box_1000()],
        "coord3d": [0, 0, 0],
        "lines": [],
        "name": "",
        "objectType": "face",
        "stationary": False,
        "tag": "",
        "trackerID": int(tracker_id),
        "zones": [int(z) for z in zones],
    }


def _face_quality_attrs(face: DetectedFace) -> dict[str, Any]:
    return {
        "blurness": face.blurness,
        "facePose": face.pose,
        "qualityScore": face.quality_score,
    }


def build_face_inference_payload(
    camera_id: str,
    event_id: str,
    event_faces: Sequence[EventFace],
    *,
    infer_ms: int = 0,
    pre_process_ms: int = 0,
    time_elapsed_ms: int | None = None,
) -> tuple[dict[str, Any], list[tuple[str, bytes]]]:
    """Protect 7.4.112 ``faceInferenceSchema`` JSON + ``(str(trackerID), jpeg)`` multipart files.

    ``eventId`` must equal the ``ram`` part's eventId; each snapshot is named ``<tid>.jpg`` and
    uploaded under multipart field ``str(tid)``.
    """
    by_ts: dict[int, list[dict[str, Any]]] = {}
    face_attrs: dict[str, dict[str, Any]] = {}
    snapshots: list[dict[str, Any]] = []
    images: list[tuple[str, bytes]] = []
    for tr in event_faces:
        tid = int(tr.tracker_id)
        for obs in tr.observations:
            ts = int(obs.frame_ts) if obs.frame_ts is not None else tr.best_ts
            by_ts.setdefault(ts, []).append(face_descriptor(tid, obs))
        attrs: dict[str, Any] = {
            "faceEmbed": embed_list(tr.best.embedding),  # type: ignore[arg-type]
            "faceMask": face_mask(tr.best.score),
            # Protect's own Known Faces own naming; local gallery names stay in captions only.
            "matchedName": "",
            "namesTopK": [],
            "objectType": "face",
            "topKCandidate": [],
            **_face_quality_attrs(tr.best),
        }
        if tr.linked_person_tracker_id is not None:
            attrs["linkedPersonTrackerID"] = int(tr.linked_person_tracker_id)
        face_attrs[str(tid)] = attrs
        snapshots.append(
            {
                "clockBestMonotonic": tr.best_ts,
                "clockBestWall": tr.best_ts,
                "smartDetectHeatmap": "",
                "smartDetectSnapshot": f"{tid}.jpg",
                "smartDetectSnapshotName": "",
                "smartDetectSnapshotType": "face",
                "trackerID": tid,
            }
        )
        images.append((str(tid), tr.best.crop_jpeg()))
    total = int(time_elapsed_ms) if time_elapsed_ms is not None else int(infer_ms) + int(pre_process_ms)
    payload: dict[str, Any] = {
        "cameraId": str(camera_id),
        "eventId": str(event_id),
        "eventTracks": [
            {"timestamp": ts, "descriptors": descs} for ts, descs in sorted(by_ts.items())
        ],
        "faceAttrs": face_attrs,
        "faceSnapshots": snapshots,
        "inferMs": int(infer_ms),
        "preProcessMs": int(pre_process_ms),
        "status": "ok",
        "timeElapsedMs": max(0, total),
    }
    return payload, images


def build_face_track_attributes(
    tracker_id: int,
    face: DetectedFace,
    *,
    linked_person_tracker_id: int | None = None,
    zones: Sequence[int] = (1,),
) -> dict[str, Any]:
    """Build the face's ``trackerIDAttrMap`` entry for an AI Port ``EventSmartDetect`` payload."""
    conf = max(1, min(99, round(face.score * 100)))
    entry: dict[str, Any] = {
        "trackerId": int(tracker_id),
        "objectType": "face",
        "confidence": conf,
        "faceEmbed": embed_list(face.embedding),  # type: ignore[arg-type]
        "faceMask": face_mask(face.score),
        **_face_quality_attrs(face),
        "zone": [int(z) for z in zones],
    }
    if linked_person_tracker_id is not None:
        entry["linkedPersonTrackerID"] = int(linked_person_tracker_id)
    return entry
