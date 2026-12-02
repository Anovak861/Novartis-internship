"""Table: named tabular data output from analyses.

Tables sit alongside :class:`~kittens.overlay.Overlay` and
:class:`~kittens.overlay.NodeList` in ``ServerState``. Overlays are
per-node/per-edge attribute mappings that fold back into the graph;
tables are free-form dataframes (e.g. the per-step trace of a
local-community grow, or a metric-per-list heatmap). Both persist
across widget runs and both carry a ``metadata["provenance"]`` stamp
recording which widget produced them and with what parameters.
"""
from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import Any


@dataclass(eq=False)
class Table:
    """Named tabular artifact produced by a widget.

    ``rows`` is a plain list of ``{column: value}`` dicts (matching the
    shape widgets already return via ``WidgetResult.tables_out``).
    ``columns`` is the ordered column list; when omitted it is inferred
    from the union of keys across ``rows`` on construction.
    """

    name: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Monotonic revision counter bumped on every mutation. Consumers
    # cache derived data keyed off (name, revision).
    revision: int = 0

    def __post_init__(self) -> None:
        if not self.columns and self.rows:
            seen: list[str] = []
            seen_set: set[str] = set()
            for row in self.rows:
                for k in row.keys():
                    if k not in seen_set:
                        seen.append(k)
                        seen_set.add(k)
            self.columns = seen
        # Tied-lifetime ownership; see :attr:`owner`.
        self._owner_ref: "weakref.ref | None" = None

    # ------------------------------------------------------------------
    # Ownership (tied to a Network for provenance)
    # ------------------------------------------------------------------
    # Tables are attached the same way overlays are (``Network.attach``)
    # but unlike overlays their rows have arbitrary schemas, so they do
    # not participate in prune propagation when the network's nodes /
    # edges change. The tie is purely provenance.
    @property
    def owner(self):
        return None if self._owner_ref is None else self._owner_ref()

    def detach(self) -> None:
        owner = self.owner
        if owner is not None:
            try:
                owner._tied.discard(self)
            except AttributeError:
                pass
        self._owner_ref = None

    def copy(self, *, detach: bool = False) -> "Table":
        import copy as _copy
        new = type(self)(
            name=self.name,
            rows=[dict(r) for r in self.rows],
            columns=list(self.columns),
            metadata=_copy.deepcopy(self.metadata),
            revision=self.revision,
        )
        if not detach:
            owner = self.owner
            if owner is not None:
                owner.attach(new)
        return new

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.rows)

    def append(self, row: dict[str, Any]) -> None:
        self.rows.append(dict(row))
        for k in row.keys():
            if k not in self.columns:
                self.columns.append(k)
        self.revision += 1

    def extend(self, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            self.append(row)

    def stamp_provenance(
        self, *, source: str, widget: str | None = None,
        params: dict | None = None,
    ) -> None:
        """Record which widget / loader produced this table.

        ``source`` is a coarse tag (``"widget"``, ``"loader"``, etc.);
        ``widget`` is the widget name and ``params`` a shallow copy of
        the parameters it was invoked with. Overwrites any previous
        stamp (widget re-runs replace provenance)."""
        self.metadata["provenance"] = {
            "source": source,
            "widget": widget,
            "params": dict(params or {}),
        }

    # ------------------------------------------------------------------
    # JSON round-trip
    # ------------------------------------------------------------------
    def to_dataframe(self):
        """Return the rows as a :class:`pandas.DataFrame`.

        Column order follows ``self.columns`` (set at construction from
        the union of keys across rows if it was empty). ``metadata``
        is NOT attached to the frame -- consumers wanting provenance
        can read ``self.metadata`` separately.
        """
        import pandas as pd
        # Use columns= so an empty rows list still produces a frame
        # with the right schema (pandas would otherwise return a
        # 0-col DataFrame).
        return pd.DataFrame(self.rows, columns=self.columns or None)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "columns": list(self.columns),
            "rows": [
                {c: _safe(v) for c, v in row.items()} for row in self.rows
            ],
            "metadata": {k: _safe(v) for k, v in self.metadata.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Table":
        return cls(
            name=d["name"],
            rows=[dict(r) for r in (d.get("rows") or [])],
            columns=list(d.get("columns") or []),
            metadata=dict(d.get("metadata") or {}),
        )

    # ------------------------------------------------------------------
    # Disk round-trip (CSV only; Table has no graph structure)
    # ------------------------------------------------------------------
    def to_csv(self, path) -> None:
        """Save this table as a standard CSV via pandas."""
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "save_table(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        save_table(self, path)

    @classmethod
    def from_csv(cls, path, *, name: str | None = None) -> "Table":
        """Load a CSV into a :class:`Table`."""
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "load_table(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        return load_table(path, name=name)


def _safe(v: Any) -> Any:
    """Coerce numpy / pandas / non-JSON-clean values to plain Python.

    Mirrors ``kittens.overlay._safe`` but kept local so this module
    stays a leaf dep (no numpy import at module load time)."""
    import math
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item") and not isinstance(v, (str, bytes, list, tuple, dict)):
        try:
            return v.item()
        except Exception:
            pass
    if isinstance(v, (list, tuple)):
        return [_safe(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _safe(x) for k, x in v.items()}
    return v
