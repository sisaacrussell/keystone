"""Canonical v1 wire contract: perception requests and results with JSON-safe serialization."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

SCHEMA_VERSION = "1"
ENGINE_VERSION = "keystone-perception/0.1.0"


def _tuple(value: Any) -> tuple[Any, ...]:
    return tuple(value or ())


def _known(cls: type, data: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the keys ``cls`` declares, so newer senders can add fields."""
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in names}


@dataclass(frozen=True)
class BoundingBox:
    """A detection in normalized [0, 1] image coordinates."""

    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    track_id: int | None = None
    subclass: str | None = None

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label, "x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2,
            "confidence": self.confidence, "track_id": self.track_id,
            **({"subclass": self.subclass} if self.subclass is not None else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BoundingBox:
        track = data.get("track_id")
        return cls(
            label=str(data["label"]),
            x1=float(data["x1"]), y1=float(data["y1"]), x2=float(data["x2"]), y2=float(data["y2"]),
            confidence=float(data.get("confidence", 0.0)),
            track_id=None if track is None else int(track),
            subclass=str(data["subclass"]) if data.get("subclass") is not None else None,
        )


@dataclass(frozen=True)
class FrameInput:
    """One still. Supply ``image_bytes`` or ``image_base64`` inline, or a ``media_url`` to fetch."""

    id: str
    timestamp_ms: int
    image_bytes: bytes | None = None
    media_url: str | None = None
    image_base64: str | None = None
    mime_type: str = "image/jpeg"
    boxes: tuple[BoundingBox, ...] = ()

    def inline_bytes(self) -> bytes | None:
        if self.image_bytes is not None:
            return self.image_bytes
        return base64.b64decode(self.image_base64) if self.image_base64 else None

    def to_dict(self) -> dict[str, Any]:
        # Raw bytes are never put on the wire: they travel as base64.
        b64 = self.image_base64
        if b64 is None and self.image_bytes is not None:
            b64 = base64.b64encode(self.image_bytes).decode("ascii")
        return {
            "id": self.id, "timestamp_ms": self.timestamp_ms, "media_url": self.media_url,
            "image_base64": b64, "mime_type": self.mime_type,
            "boxes": [b.to_dict() for b in self.boxes],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrameInput:
        return cls(
            id=str(data["id"]),
            timestamp_ms=int(data.get("timestamp_ms", 0)),
            media_url=data.get("media_url"),
            image_base64=data.get("image_base64"),
            mime_type=str(data.get("mime_type") or "image/jpeg"),
            boxes=tuple(BoundingBox.from_dict(b) for b in data.get("boxes") or ()),
        )


@dataclass(frozen=True)
class IdentityHint:
    """A verified identity the caption may name (face, plate, or host-provided)."""

    name: str
    kind: str = "person"  # "person" | "vehicle"
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "source": self.source}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IdentityHint:
        return cls(**_known(cls, data))


@dataclass(frozen=True)
class PerceptionOptions:
    language: str = "en"
    redact_pii: bool = False
    detector: str = "none"  # "none" | "motion_diff" | "workers_ai_detr" | "yolox"
    embedder: str = "none"  # "none" | "clip" | "workers_ai"
    run_reflection_check: bool = True
    frame_layout: str = "separate"  # "separate" | "strip" | "hybrid"

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PerceptionOptions:
        return cls(**_known(cls, data))


@dataclass(frozen=True)
class PerceptionRequest:
    schema_version: str = SCHEMA_VERSION
    mode: str = "full"  # "live_fast" | "full" | "vehicle_delta"
    frames: tuple[FrameInput, ...] = ()
    idle_reference_bytes: bytes | None = None
    idle_reference_url: str | None = None
    idle_reference_base64: str | None = None
    trigger_labels: tuple[str, ...] = ()
    camera_hint: str | None = None
    known_identities: tuple[IdentityHint, ...] = ()
    cross_camera_hints: tuple[str, ...] = ()
    options: PerceptionOptions = field(default_factory=PerceptionOptions)

    def idle_reference(self) -> bytes | None:
        if self.idle_reference_bytes is not None:
            return self.idle_reference_bytes
        return base64.b64decode(self.idle_reference_base64) if self.idle_reference_base64 else None

    def to_dict(self) -> dict[str, Any]:
        idle_b64 = self.idle_reference_base64
        if idle_b64 is None and self.idle_reference_bytes is not None:
            idle_b64 = base64.b64encode(self.idle_reference_bytes).decode("ascii")
        return {
            "schema_version": self.schema_version,
            "mode": self.mode,
            "frames": [f.to_dict() for f in self.frames],
            "idle_reference_url": self.idle_reference_url,
            "idle_reference_base64": idle_b64,
            "trigger_labels": list(self.trigger_labels),
            "camera_hint": self.camera_hint,
            "known_identities": [i.to_dict() for i in self.known_identities],
            "cross_camera_hints": list(self.cross_camera_hints),
            "options": self.options.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PerceptionRequest:
        return cls(
            schema_version=str(data.get("schema_version") or SCHEMA_VERSION),
            mode=str(data.get("mode") or "full"),
            frames=tuple(FrameInput.from_dict(f) for f in data.get("frames") or ()),
            idle_reference_url=data.get("idle_reference_url"),
            idle_reference_base64=data.get("idle_reference_base64"),
            trigger_labels=_tuple(data.get("trigger_labels")),
            camera_hint=data.get("camera_hint"),
            known_identities=tuple(IdentityHint.from_dict(i) for i in data.get("known_identities") or ()),
            cross_camera_hints=_tuple(data.get("cross_camera_hints")),
            options=PerceptionOptions.from_dict(data.get("options") or {}),
        )


@dataclass(frozen=True)
class PrimarySubject:
    kind: str  # "person" | "vehicle" | "animal" | "package"
    entity: str
    attributes: tuple[str, ...] = ()
    count: str = "one"  # "one" | "several"
    confidence: str = "high"  # "high" | "low"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "entity": self.entity, "attributes": list(self.attributes),
            "count": self.count, "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PrimarySubject:
        values = _known(cls, data)
        values["attributes"] = _tuple(values.get("attributes"))
        return cls(**values)


@dataclass(frozen=True)
class AnimalAssessment:
    species: str | None = None
    evidence: str = "uncertain"  # "clear" | "uncertain" | "absent"
    basis: str | None = None
    clip_species: str | None = None
    is_predator: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnimalAssessment:
        return cls(**_known(cls, data))


@dataclass(frozen=True)
class VehicleAssessment:
    body_type: str | None = None
    color: str | None = None
    make: str | None = None
    carrier: str | None = None
    interaction: str = "unknown"  # "none" | "passing" | "occupant" | "unknown"
    direction: str | None = None  # "left to right" | "right to left"

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VehicleAssessment:
        return cls(**_known(cls, data))


@dataclass(frozen=True)
class PerceptionResult:
    schema_version: str = SCHEMA_VERSION
    engine_version: str = ENGINE_VERSION
    scene_empty: bool = False
    rejection_reason: str | None = None  # "reflection" | "static_scene" | "empty" | None
    evidence_frame_id: str | None = None
    headline: str = ""
    caption: str = ""
    subjects: tuple[str, ...] = ()
    primary_subject: PrimarySubject | None = None
    animal: AnimalAssessment | None = None
    vehicle: VehicleAssessment | None = None
    tags: tuple[str, ...] = ()
    detections: tuple[BoundingBox, ...] = ()
    timings_ms: dict[str, float] = field(default_factory=dict)
    # Local models ("detector", "embedder") that failed, so the result was described without them.
    degraded: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "engine_version": self.engine_version,
            "scene_empty": self.scene_empty,
            "rejection_reason": self.rejection_reason,
            "evidence_frame_id": self.evidence_frame_id,
            "headline": self.headline,
            "caption": self.caption,
            "subjects": list(self.subjects),
            "primary_subject": self.primary_subject.to_dict() if self.primary_subject else None,
            "animal": self.animal.to_dict() if self.animal else None,
            "vehicle": self.vehicle.to_dict() if self.vehicle else None,
            "tags": list(self.tags),
            "detections": [d.to_dict() for d in self.detections],
            "timings_ms": dict(self.timings_ms),
            **({"degraded": list(self.degraded)} if self.degraded else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PerceptionResult:
        def optional(key: str, kind: Any) -> Any:
            value = data.get(key)
            return kind.from_dict(value) if value else None

        return cls(
            schema_version=str(data.get("schema_version") or SCHEMA_VERSION),
            engine_version=str(data.get("engine_version") or ENGINE_VERSION),
            scene_empty=bool(data.get("scene_empty", False)),
            rejection_reason=data.get("rejection_reason"),
            evidence_frame_id=data.get("evidence_frame_id"),
            headline=str(data.get("headline") or ""),
            caption=str(data.get("caption") or ""),
            subjects=_tuple(data.get("subjects")),
            primary_subject=optional("primary_subject", PrimarySubject),
            animal=optional("animal", AnimalAssessment),
            vehicle=optional("vehicle", VehicleAssessment),
            tags=_tuple(data.get("tags")),
            detections=tuple(BoundingBox.from_dict(d) for d in data.get("detections") or ()),
            timings_ms={str(k): float(v) for k, v in (data.get("timings_ms") or {}).items()},
            degraded=_tuple(data.get("degraded")),
        )
