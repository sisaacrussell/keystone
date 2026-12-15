import asyncio

import pytest

from keystone.aiport import AiPortService, PairedCameraState
from keystone.config import DEFAULT_THUMBNAIL_PRIORITY, Config, load_config


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        ("", list(DEFAULT_THUMBNAIL_PRIORITY)),
        ("  thumbnail_priority: null\n", list(DEFAULT_THUMBNAIL_PRIORITY)),
        ("  thumbnail_priority: []\n", []),
        ("  thumbnail_priority: [' PERSON ', vehicle, licenseplate, person]\n", ["person", "vehicle", "licensePlate"]),
        ("  thumbnail_priority: ' animal, PACKAGE, Animal '\n", ["animal", "package"]),
    ],
)
def test_thumbnail_priority_yaml(tmp_path, setting, expected):
    path = tmp_path / "config.yaml"
    path.write_text(f"aiport:\n  enabled: true\n{setting}")
    warnings = []
    cfg = load_config(path, use_env=False, yaml_warnings=warnings)
    assert warnings == []
    assert cfg.aiport.thumbnail_priority == expected


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ("animal,person", ["animal", "person"]),
        ('[PERSON, "", licenseplate, person]', ["person", "licensePlate"]),
        ("[]", []),
    ],
)
def test_thumbnail_priority_env_override(tmp_path, monkeypatch, override, expected):
    path = tmp_path / "config.yaml"
    path.write_text("aiport:\n  thumbnail_priority: [person, vehicle]\n")
    monkeypatch.setenv("KEYSTONE_AIPORT_THUMBNAIL_PRIORITY", override)
    assert load_config(path).aiport.thumbnail_priority == expected


@pytest.mark.parametrize("value", [None, 1, {}, ["squirrel"], ["face"], [""], [" "], [1], [None]])
def test_thumbnail_priority_rejects_invalid_values(value):
    cfg = Config()
    cfg.aiport.thumbnail_priority = value
    with pytest.raises(ValueError, match=r"aiport\.thumbnail_priority.*licensePlate"):
        cfg.resolve_defaults()


async def test_thumbnail_priority_is_wired_to_analyzer_tracker(tmp_path):
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.thumbnail_priority = ["person", "vehicle"]
    service = AiPortService(cfg.resolve_defaults(), expected_fingerprint="0" * 64)
    camera = PairedCameraState("CAM", "rtsp://127.0.0.1/unused")

    service._ensure_analyzer(camera)
    camera.analyzer_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await camera.analyzer_task

    assert camera.tracker.thumbnail_priority == ("person", "vehicle")
