"""Compatibility alias: this module now lives in :mod:`keystone_perception.color`."""

import sys

from keystone_perception import color

sys.modules[__name__] = color
