"""Self-contained snapshot of the DSD / local-community analysis code.

These modules are **vendored copies** of the ``kittens.analysis`` package
(``dmpa-kittens-sdk-viz``) at the revision the results in this folder were
produced with, plus the handful of base classes they need (``network``,
``overlay``, ``table``, ``utils``, ``logger``). All imports have been rewired
to be relative, so this package has **no ``kittens`` dependency** and can be
used on its own (only ``numpy`` / ``scipy`` / ``networkx`` are required).

CSV / DuckDB persistence helpers that lived in ``kittens.io`` are **not**
vendored; the corresponding methods raise ``NotImplementedError``. The notebook
loads its inputs from ``data/generated/`` instead. See ``README.md``.

Canonical source: ``dmpa-kittens-sdk-viz/packages/kittens/src/kittens``.
"""
