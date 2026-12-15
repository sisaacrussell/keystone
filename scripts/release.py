#!/usr/bin/env python3
"""Prepare a Keystone release, or print the current version or its release notes.

    scripts/release.py 0.1.9 [--notes FILE]   # set the version and add changelog sections
    scripts/release.py --current              # print the version
    scripts/release.py --release-body         # print the GitHub release body for the version

APP_VERSION in src/keystone/brand.py is the only copy of the version that people edit, and
pyproject.toml reads it from there. The installer examples on the docs site's Proxmox and Linux
page, the Home Assistant app config, and the dashboard test fixture need their own literal
copies, so this script writes them, and tests/test_release.py fails when they drift. After the
release pull request merges, the Release workflow tags the commit and publishes the CHANGELOG.md
section as the GitHub release, followed by the list of published images.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRAND = Path("src/keystone/brand.py")
CHANGELOG = Path("CHANGELOG.md")
HA_CONFIG = Path("home-assistant/keystone/config.yaml")
HA_CHANGELOG = Path("home-assistant/keystone/CHANGELOG.md")
DEMO_FIXTURE = Path("web/src/test/fixtures/demo.json")
INSTALL_DOCS = Path("docs/content/docs/install/proxmox-linux.mdx")
VERSIONED_FILES = (BRAND, CHANGELOG, HA_CONFIG, HA_CHANGELOG, DEMO_FIXTURE, INSTALL_DOCS)

RELEASES = "https://github.com/seeARMS/keystone/releases"
SUPPORT_URL = "https://keystone.armstr.ng/support/"
NOTES_PLACEHOLDER = "<!-- Write the release notes for this version here. -->"
_APP_VERSION = re.compile(r'^APP_VERSION = "([^"]*)"$', re.M)


def read_version(root: Path = ROOT) -> str:
    match = _APP_VERSION.search((root / BRAND).read_text(encoding="utf-8"))
    if not match:
        raise ValueError(f"{BRAND} has no APP_VERSION line")
    return match[1]


def release_notes(version: str, root: Path = ROOT) -> str:
    """Return CHANGELOG.md's section for ``version``, failing if it is missing or unwritten."""
    text = (root / CHANGELOG).read_text(encoding="utf-8")
    match = re.search(rf"^## {re.escape(version)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    notes = match[1].strip() if match else ""
    if not notes or NOTES_PLACEHOLDER in notes:
        raise ValueError(f"Write the release notes for {version} in {CHANGELOG}.")
    return notes


def release_body(version: str, root: Path = ROOT) -> str:
    """Return the GitHub release body: the release notes, the published image tags, then a support link."""
    minor = version.rsplit(".", 1)[0]
    return (
        f"{release_notes(version, root)}\n\n"
        "Images for amd64 and arm64: `ghcr.io/seearms/keystone`, `keystone-postgres`, and `keystone-aio`, "
        f"tagged `:{version}`, `:{minor}`, and `:latest`. Intel GPU and NVIDIA CUDA variants of `keystone` and "
        f"`keystone-aio` for amd64 use the `-intel` and `-cuda` suffixes, for example `:{version}-intel` and "
        f"`:{version}-cuda`.\n\n"
        f"Keystone is free. If it's useful to you, you can [support it]({SUPPORT_URL}) with a tip or a GitHub sponsorship."
    )


def prepare(version: str, notes: str = "", root: Path = ROOT) -> None:
    """Write ``version`` to every file that carries it and add its changelog sections."""
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(f"{version!r} is not a version such as 0.1.9")
    current = read_version(root)
    if _parse(version) <= _parse(current):
        raise ValueError(f"{version} is not newer than {current}")

    _replace_line(root / BRAND, _APP_VERSION, f'APP_VERSION = "{version}"')
    _replace_line(root / HA_CONFIG, re.compile(r'^version: "[^"]*"$', re.M), f'version: "{version}"')
    _replace_line(root / DEMO_FIXTURE, re.compile(r'^  "version": "[^"]*",$', re.M), f'  "version": "{version}",')
    pin = re.compile(rf"^  release=v{re.escape(current)}$", re.M)
    _replace_line(root / INSTALL_DOCS, pin, f"  release=v{version}", count=2)
    _add_section(root / CHANGELOG, version, notes.strip() or NOTES_PLACEHOLDER)
    _add_section(
        root / HA_CHANGELOG,
        version,
        f"- Runs Keystone {version}. See its [release notes]({RELEASES}/tag/v{version}).",
    )


def _parse(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _replace_line(path: Path, pattern: re.Pattern[str], line: str, count: int = 1) -> None:
    text, matches = pattern.subn(line, path.read_text(encoding="utf-8"), count=count)
    if matches != count:
        raise ValueError(f"{path}: expected {count} lines matching {pattern.pattern}, found {matches}")
    path.write_text(text, encoding="utf-8")


def _add_section(path: Path, version: str, body: str) -> None:
    """Insert ``## version`` above the newest section, unless the section already exists."""
    text = path.read_text(encoding="utf-8")
    if re.search(rf"^## {re.escape(version)}$", text, re.M):
        return
    section = f"## {version}\n\n{body}\n\n"
    first = re.search(r"^## ", text, re.M)
    at = first.start() if first else len(text)
    path.write_text(text[:at] + section + text[at:], encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", nargs="?", help="The new version, such as 0.1.9")
    parser.add_argument("--notes", type=Path, help="A Markdown file with the release notes")
    parser.add_argument("--current", action="store_true", help="Print the current version")
    parser.add_argument("--release-body", action="store_true", help="Print the current version's GitHub release body")
    args = parser.parse_args()
    try:
        if args.current:
            print(read_version())
        elif args.release_body:
            print(release_body(read_version()))
        elif args.version:
            prepare(args.version, args.notes.read_text(encoding="utf-8") if args.notes else "")
            print(f"Set the version to {args.version} in: {', '.join(map(str, VERSIONED_FILES))}")
            if not args.notes:
                print(f"Write the release notes in {CHANGELOG} before opening the pull request.")
            print(f"Open a pull request titled 'Release {args.version}'. Merging it publishes the release.")
        else:
            parser.error("pass a version, --current or --release-body")
    except ValueError as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
