"""study_bias_pruning — quantifying how PPI study bias distorts
network-based information-extraction methods.

Pipeline stages (each a module):

* :mod:`datasets`  — build PPI networks from STRING / HuRI / BioGRID files.
* :mod:`features`  — assemble the per-protein feature table.
* :mod:`model`     — fit a degree-projection model (XGBoost, sklearn fallback).
* :mod:`prune`     — bias-aware edge pruning under a global edge budget.
* :mod:`pipeline`  — id-map helpers shared by the notebooks.

The notebooks drive the analysis end-to-end; see ``docs/DATA_SOURCES.md`` for
the raw files each stage needs.
"""
from __future__ import annotations

__all__ = [
    "config",
    "datasets",
    "derive_features",
    "features",
    "idmap",
    "model",
    "prune",
    "pipeline",
]

__version__ = "0.1.0"
