"""Small library-wide helpers used across ``kittens``.

Nothing here should depend on any other kittens module -- utils sit
at the base of the dependency graph.
"""
from __future__ import annotations

from typing import Container


def uniquify_name(name: str, existing: Container[str]) -> str:
    """Return ``name`` if unused, else ``name_2``, ``name_3``, ...
    until one is free.

    ``existing`` is any container supporting ``in`` (typically a
    dict keyed by name, or a set / list of names).
    """
    if name not in existing:
        return name
    i = 2
    while f"{name}_{i}" in existing:
        i += 1
    return f"{name}_{i}"
