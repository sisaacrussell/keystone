import json
import re
import runpy
import shutil
import tomllib
from pathlib import Path

import pytest
import yaml

from keystone.brand import APP_VERSION

ROOT = Path(__file__).resolve().parents[1]
release = runpy.run_path(str(ROOT / "scripts" / "release.py"))


def test_version_has_one_source():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" not in project["project"] and "version" in project["project"]["dynamic"]
    assert project["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "keystone.brand.APP_VERSION"}
    assert release["read_version"]() == APP_VERSION
    assert re.findall(r"^  release=(.*)$", (ROOT / release["INSTALL_DOCS"]).read_text(), re.M) == [f"v{APP_VERSION}"] * 2


def test_home_assistant_app_runs_this_release():
    # Supervisor offers an update only when config.yaml's version changes, and passes it
    # to the Dockerfile as BUILD_VERSION to choose the Keystone image.
    manifest = yaml.safe_load((ROOT / release["HA_CONFIG"]).read_text(encoding="utf-8"))
    assert manifest["version"] == APP_VERSION, "run scripts/release.py instead of editing versions"
    changelog = (ROOT / release["HA_CHANGELOG"]).read_text(encoding="utf-8")
    assert re.search(rf"^## {re.escape(APP_VERSION)}$", changelog, re.M)


def test_this_release_has_notes():
    assert release["release_notes"](APP_VERSION)


@pytest.fixture
def tree(tmp_path):
    """A copy of the files that prepare() edits."""
    for path in release["VERSIONED_FILES"]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, tmp_path / path)
    return tmp_path


def test_prepare_writes_every_copy_of_the_version(tree):
    release["prepare"]("9.9.9", "Adds a feature. (#1)\n", root=tree)

    assert release["read_version"](tree) == "9.9.9"
    assert re.findall(r"^  release=(.*)$", (tree / release["INSTALL_DOCS"]).read_text(), re.M) == ["v9.9.9"] * 2
    assert yaml.safe_load((tree / release["HA_CONFIG"]).read_text())["version"] == "9.9.9"
    assert json.loads((tree / release["DEMO_FIXTURE"]).read_text())["status"]["version"] == "9.9.9"
    assert release["release_notes"]("9.9.9", tree) == "Adds a feature. (#1)"
    body = release["release_body"]("9.9.9", tree)
    assert body.startswith("Adds a feature. (#1)\n\n") and "`:9.9`" in body and "`:9.9.9-intel`" in body and "`:9.9.9-cuda`" in body
    assert body.endswith(f"[support it]({release['SUPPORT_URL']}) with a tip or a GitHub sponsorship.")
    for changelog in (release["CHANGELOG"], release["HA_CHANGELOG"]):
        text = (tree / changelog).read_text()
        assert text.index("## 9.9.9") < text.index(f"## {APP_VERSION}"), changelog
    assert "/releases/tag/v9.9.9" in (tree / release["HA_CHANGELOG"]).read_text()


def test_prepare_requires_notes_before_release_and_a_newer_version(tree):
    release["prepare"]("9.9.9", root=tree)
    with pytest.raises(ValueError, match="Write the release notes"):
        release["release_notes"]("9.9.9", tree)
    for version in ("9.9.9", "1.0", APP_VERSION):
        with pytest.raises(ValueError):
            release["prepare"](version, root=tree)
