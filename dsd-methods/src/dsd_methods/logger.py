"""Lightweight logger for the base kittens package.

Deliberately does not import from the legacy top-level ``kittens.logger``
module, which pulls in Novartis-internal warnings via ``kittens.connection``.
The base library must import cleanly on any Python environment.
"""
from __future__ import annotations

import logging

logger = logging.getLogger("dsd_methods")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(logging.INFO)
