"""Shared path bootstrap for the pred-t-enrichment command-line tools.

Resolves the repository root (the folder containing ``src/study_bias_pruning``),
points the vendored package at this repo's ``data/external`` inputs, and puts
``src`` on ``sys.path`` so ``import study_bias_pruning`` works when a tool is run
directly from a shell. Import this module *before* importing the package::

    import _bootstrap            # noqa: F401  (side effects: env + sys.path)
    from study_bias_pruning import datasets

The environment variables are set with ``setdefault`` so an explicit
``SBP_RAW_DIR`` / ``SBP_INTERIM_DIR` in the caller's environment still wins.
"""
from __future__ import annotations

import os
import sys


def bootstrap() -> str:
    """Locate the repo root, wire up paths, and return the repo root path."""
    repo = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        if os.path.isdir(os.path.join(repo, "src", "study_bias_pruning")):
            break
        repo = os.path.dirname(repo)
    else:  # pragma: no cover - only if the tool is moved outside the repo
        raise RuntimeError(
            "could not locate the repo root (a parent containing "
            "src/study_bias_pruning) starting from " + __file__
        )
    os.environ.setdefault("SBP_RAW_DIR", os.path.join(repo, "data", "external"))
    os.environ.setdefault(
        "SBP_INTERIM_DIR", os.path.join(repo, "data", "generated", "interim")
    )
    src = os.path.join(repo, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return repo


REPO = bootstrap()
