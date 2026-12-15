"""keystone-perception: stateless single-event visual perception for security cameras."""

from .adapters import MultimodalEmbedder, ObjectDetector, TagVocabulary, VisionTransport
from .config import CropConfig, DetectorConfig, EngineConfig, VisionConfig, WildlifeConfig
from .motion_detector import MotionDiffDetector
from .pipeline import PerceptionService, UnsupportedAdapterError, analyze_event, result_from_vision
from .types import (
    ENGINE_VERSION,
    SCHEMA_VERSION,
    AnimalAssessment,
    BoundingBox,
    FrameInput,
    IdentityHint,
    PerceptionOptions,
    PerceptionRequest,
    PerceptionResult,
    PrimarySubject,
    VehicleAssessment,
)

__version__ = "0.1.0"

__all__ = [
    "ENGINE_VERSION",
    "SCHEMA_VERSION",
    "AnimalAssessment",
    "BoundingBox",
    "CropConfig",
    "DetectorConfig",
    "EngineConfig",
    "FrameInput",
    "IdentityHint",
    "MotionDiffDetector",
    "MultimodalEmbedder",
    "ObjectDetector",
    "PerceptionOptions",
    "PerceptionRequest",
    "PerceptionResult",
    "PerceptionService",
    "PrimarySubject",
    "TagVocabulary",
    "UnsupportedAdapterError",
    "VehicleAssessment",
    "VisionConfig",
    "VisionTransport",
    "WildlifeConfig",
    "analyze_event",
    "result_from_vision",
]
