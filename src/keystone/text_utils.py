"""Compatibility alias: this module now lives in :mod:`keystone_perception.text_utils`."""

import sys

from keystone_perception import text_utils

sys.modules[__name__] = text_utils
