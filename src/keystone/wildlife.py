"""Compatibility alias: this module now lives in :mod:`keystone_perception.wildlife`."""

import sys

from keystone_perception import wildlife

sys.modules[__name__] = wildlife
