"""Compatibility alias: this module now lives in :mod:`keystone_perception.taxonomy`."""

import sys

from keystone_perception import taxonomy

sys.modules[__name__] = taxonomy
