"""Centralized brand and naming constants.

Edit this file (plus pyproject.toml / package directory) if you rename the project.
APP_VERSION is the only copy of the version: run scripts/release.py to change it.
"""

APP_NAME = "Keystone"
APP_SLUG = "keystone"
APP_VERSION = "0.1.14"
ENV_PREFIX = "KEYSTONE_"
DEFAULT_HOSTNAME = "keystone"
USER_AGENT = f"{APP_SLUG}/{APP_VERSION}"


def env_var(suffix: str) -> str:
    """Return the environment variable name for a config suffix."""
    return f"{ENV_PREFIX}{suffix}"
