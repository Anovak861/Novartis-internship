"""Overlay: named shadow-graph carrying per-node and per-edge attributes.

Every overlay is a named container of two attribute tables:

* ``node_attrs``: ``{node_id: {column: value}}``
* ``edge_attrs``: ``{edge_key: {column: value}}``

Widgets author + consume overlays. Analyses typically produce one
named overlay carrying many correlated columns (heat -> ``heat``
overlay with columns ``z_delpr``, ``z_heat``, ``weighted_pagerank``,
...). View widgets write to one reserved overlay named
:data:`RENDER_OVERLAY` (``"_render"``) whose columns are the visual
channels the renderer consumes:

* Node columns: ``x``, ``y``, ``visible``, ``color``, ``size``, ``alpha``
* Edge columns: ``visible``, ``alpha``, ``width``, ``color``

:class:`NodeList` is a thin specialisation whose overlay carries a
single boolean ``member`` column and set-algebra helpers.
"""
from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, field
from typing import Any, Iterable

RENDER_OVERLAY = "_render"
"""Reserved overlay name for visual state consumed by the renderer."""

NODE_KIND = "node"
EDGE_KIND = "edge"


@dataclass(eq=False)
class Overlay:
    """Named shadow-graph carrying per-node + per-edge attributes."""

    name: str
    node_attrs: dict[Any, dict[str, Any]] = field(default_factory=dict)
    edge_attrs: dict[Any, dict[str, Any]] = field(default_factory=dict)
    node_columns: list[str] = field(default_factory=list)
    edge_columns: list[str] = field(default_factory=list)
    dtypes: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Monotonic revision counter bumped on every mutation (set_node,
    # set_edge, merge, set_node_series, set_edge_series). Consumers
    # that cache derived data (view widgets) include this in their
    # fingerprint so mutations invalidate stale caches.
    revision: int = 0

    # ------------------------------------------------------------------
    # Ownership (tied lifetime to a Network)
    # ------------------------------------------------------------------
    # Overlays produced by an analysis on a network are tied to that
    # network via ``Network.attach`` -- when the network's node/edge
    # set changes through its mutation API (``remove_nodes``,
    # ``remove_edges``, ``subgraph``), the overlay's rows are pruned
    # to match. Cut the tie with ``.detach()`` or make an independent
    # copy with ``.copy(detach=True)``. Not a dataclass field so it
    # stays out of ``repr`` / ``==`` / ``to_dict``.
    def __post_init__(self) -> None:
        # ``weakref.ref`` so a tied overlay doesn't keep its owner
        # Network alive; equally the owner's WeakSet doesn't keep the
        # overlay alive after the last strong ref goes away.
        self._owner_ref: "weakref.ref | None" = None

    @property
    def owner(self):
        """Return the tied :class:`~kittens.network.Network` or None."""
        return None if self._owner_ref is None else self._owner_ref()

    def detach(self) -> None:
        """Cut the tie to any owner. Overlay values are untouched."""
        owner = self.owner
        if owner is not None:
            try:
                owner._tied.discard(self)
            except AttributeError:
                pass
        self._owner_ref = None

    def copy(self, *, detach: bool = False) -> "Overlay":
        """Return a deep-attr copy of this overlay.

        ``detach=False`` (default): if this overlay is tied to a
        living Network, the copy is attached to the same Network.
        ``detach=True``: the copy is independent (no owner).
        """
        import copy as _copy
        new = type(self)(
            name=self.name,
            node_attrs={k: dict(v) for k, v in self.node_attrs.items()},
            edge_attrs={k: dict(v) for k, v in self.edge_attrs.items()},
            node_columns=list(self.node_columns),
            edge_columns=list(self.edge_columns),
            dtypes=dict(self.dtypes),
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
        return len(self.node_attrs) + len(self.edge_attrs)

    def __contains__(self, key: Any) -> bool:
        return key in self.node_attrs or key in self.edge_attrs

    # ------------------------------------------------------------------
    # Read helpers
    # ------------------------------------------------------------------
    def node(self, nid: Any, column: str, default: Any = None) -> Any:
        return self.node_attrs.get(nid, {}).get(column, default)

    def edge(self, edge_key: Any, column: str, default: Any = None) -> Any:
        return self.edge_attrs.get(edge_key, {}).get(column, default)

    def node_series(self, column: str) -> dict[Any, Any]:
        """Return ``{node_id: value}`` for a single node column."""
        return {k: v[column] for k, v in self.node_attrs.items() if column in v}

    def edge_series(self, column: str) -> dict[Any, Any]:
        return {k: v[column] for k, v in self.edge_attrs.items() if column in v}

    # ------------------------------------------------------------------
    # Write helpers
    # ------------------------------------------------------------------
    def set_node(self, nid: Any, column: str, value: Any) -> None:
        self.node_attrs.setdefault(nid, {})[column] = value
        if column not in self.node_columns:
            self.node_columns.append(column)
        self.revision += 1

    def set_edge(self, edge_key: Any, column: str, value: Any) -> None:
        self.edge_attrs.setdefault(edge_key, {})[column] = value
        if column not in self.edge_columns:
            self.edge_columns.append(column)
        self.revision += 1

    def set_node_series(self, column: str, values: dict[Any, Any]) -> None:
        for nid, val in values.items():
            self.set_node(nid, column, val)
        self.revision += 1

    def set_edge_series(self, column: str, values: dict[Any, Any]) -> None:
        for k, val in values.items():
            self.set_edge(k, column, val)
        self.revision += 1

    def merge(self, other: "Overlay") -> None:
        """Merge ``other``'s attribute columns into ``self`` in place.

        For each node/edge in ``other``, the columns are copied onto
        the corresponding row in ``self`` (creating the row if
        missing). Column ordering follows: existing columns first,
        then any new ones from ``other``. Used by
        :class:`~kittens_viz.state.ServerState.register_overlay` so
        widgets that write to the same overlay accumulate.
        """
        for nid, row in other.node_attrs.items():
            self.node_attrs.setdefault(nid, {}).update(row)
        for col in other.node_columns:
            if col not in self.node_columns:
                self.node_columns.append(col)
        for edge_key, row in other.edge_attrs.items():
            self.edge_attrs.setdefault(edge_key, {}).update(row)
        for col in other.edge_columns:
            if col not in self.edge_columns:
                self.edge_columns.append(col)
        for col, dt in other.dtypes.items():
            self.dtypes.setdefault(col, dt)
        # metadata replaces (widgets can pass fresh metadata each run)
        if other.metadata:
            self.metadata.update(other.metadata)
        self.revision += 1

    def stamp_provenance(
        self, *, source: str, widget: str | None = None,
        params: dict | None = None,
    ) -> None:
        """Record which widget / loader produced this overlay.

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
    # Column manipulation
    # ------------------------------------------------------------------
    def _kind_tables(self, kind: str) -> tuple[list[str], dict]:
        """Return (columns_list, rows_dict) for the given kind."""
        if kind == NODE_KIND:
            return self.node_columns, self.node_attrs
        if kind == EDGE_KIND:
            return self.edge_columns, self.edge_attrs
        raise ValueError(
            f"kind must be {NODE_KIND!r} or {EDGE_KIND!r}, got {kind!r}"
        )

    def remove_column(self, kind: str, col: str) -> bool:
        """Drop column ``col`` from this overlay's ``kind`` table.

        Returns True if the column existed and was removed, False
        otherwise. Removes the column name from the ordered list, the
        per-column dtype, and every row's value for that column.
        """
        cols, rows = self._kind_tables(kind)
        if col not in cols:
            return False
        cols.remove(col)
        # dtype is per-overlay (not per-kind), so only drop it when
        # neither table still references the column.
        other_cols = (self.edge_columns if kind == NODE_KIND
                        else self.node_columns)
        if col not in other_cols:
            self.dtypes.pop(col, None)
        for row in rows.values():
            row.pop(col, None)
        # Prune now-empty rows so the overlay stays lean.
        empties = [k for k, r in rows.items() if not r]
        for k in empties:
            rows.pop(k, None)
        self.revision += 1
        return True

    def remove_columns(self, kind: str, cols: Iterable[str]) -> int:
        """Bulk :meth:`remove_column`. Returns the number actually dropped."""
        return sum(1 for c in list(cols) if self.remove_column(kind, c))

    def extract(
        self, kind: str, cols: Iterable[str], name: str,
    ) -> "Overlay":
        """Return a NEW overlay named ``name`` containing only ``cols``
        from ``kind``. Rows that would end up empty after the projection
        are omitted. Non-existent columns are silently skipped."""
        src_cols, src_rows = self._kind_tables(kind)
        keep = [c for c in cols if c in src_cols]
        dtypes = {c: self.dtypes[c] for c in keep if c in self.dtypes}
        node_cols: list[str] = list(keep) if kind == NODE_KIND else []
        edge_cols: list[str] = list(keep) if kind == EDGE_KIND else []
        new = Overlay(
            name=name,
            node_columns=node_cols,
            edge_columns=edge_cols,
            dtypes=dtypes,
        )
        dest_rows = (new.node_attrs if kind == NODE_KIND
                     else new.edge_attrs)
        for key, row in src_rows.items():
            filtered = {c: row[c] for c in keep if c in row}
            if filtered:
                dest_rows[key] = filtered
        return new

    def copy_columns_from(
        self, other: "Overlay", kind: str, cols: Iterable[str],
    ) -> int:
        """Copy ``cols`` of ``kind`` from ``other`` into self, in place.

        New rows are created; existing rows get the specified column
        values replaced. Column ordering follows: existing columns
        first, then any new columns from ``other``. Returns the number
        of columns actually copied (missing columns are skipped).
        """
        self_cols, self_rows = self._kind_tables(kind)
        other_cols, other_rows = other._kind_tables(kind)
        keep = [c for c in cols if c in other_cols]
        for c in keep:
            if c not in self_cols:
                self_cols.append(c)
            if c not in self.dtypes and c in other.dtypes:
                self.dtypes[c] = other.dtypes[c]
        for key, row in other_rows.items():
            filtered = {c: row[c] for c in keep if c in row}
            if not filtered:
                continue
            self_rows.setdefault(key, {}).update(filtered)
        if keep:
            self.revision += 1
        return len(keep)

    def split_off(
        self, kind: str, cols: Iterable[str], name: str,
    ) -> "Overlay":
        """Return :meth:`extract` + delete the columns from self.

        Equivalent to ``new = overlay.extract(kind, cols, name);
        overlay.remove_columns(kind, cols); return new`` in one call.
        """
        new = self.extract(kind, cols, name)
        self.remove_columns(kind, cols)
        return new

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod

    def from_node_series(
        cls,
        name: str,
        column: str,
        values: dict[Any, Any],
        *,
        dtype: str | None = None,
    ) -> "Overlay":
        """Build a single-column node overlay from ``{node_id: value}``."""
        o = cls(name=name)
        o.set_node_series(column, values)
        if dtype:
            o.dtypes[column] = dtype
        return o

    @classmethod
    def from_edge_series(
        cls,
        name: str,
        column: str,
        values: dict[Any, Any],
        *,
        dtype: str | None = None,
    ) -> "Overlay":
        """Build a single-column edge overlay from ``{edge_key: value}``."""
        o = cls(name=name)
        o.set_edge_series(column, values)
        if dtype:
            o.dtypes[column] = dtype
        return o

    @classmethod
    def from_dataframe(
        cls,
        name: str,
        df,
        *,
        id_column: str,
        kind: str = NODE_KIND,
        columns: list[str] | None = None,
        dtypes: dict[str, str] | None = None,
    ) -> "Overlay":
        """Build an overlay from a ``pandas.DataFrame``.

        ``id_column`` identifies the per-row entity; every other
        column (or the ``columns`` allow-list) becomes an attribute
        column. Great for analysis widgets that already build
        DataFrames.
        """
        import pandas as pd
        cols = list(columns) if columns else [c for c in df.columns if c != id_column]
        o = cls(name=name)
        for _, row in df.iterrows():
            entity_id = row[id_column]
            if pd.isna(entity_id):
                continue
            record = {}
            for c in cols:
                v = row.get(c)
                if isinstance(v, float) and pd.isna(v):
                    v = None
                record[c] = v
            if kind == NODE_KIND:
                o.node_attrs[entity_id] = record
            else:
                o.edge_attrs[entity_id] = record
        if kind == NODE_KIND:
            o.node_columns = cols
        else:
            o.edge_columns = cols
        if dtypes:
            o.dtypes.update(dtypes)
        return o

    # ------------------------------------------------------------------
    # commit / pull  -- interoperate with the underlying nx graph
    # ------------------------------------------------------------------
    def commit_to(self, network, *, prefix: str | None = None) -> None:
        """Copy every attribute onto ``network.nx_graph`` as node/edge
        attributes. Optional ``prefix`` namespaces columns
        (``"{prefix}.{column}"``)."""
        G = network.nx_graph

        def _key(col: str) -> str:
            return f"{prefix}.{col}" if prefix else col

        for nid, row in self.node_attrs.items():
            if nid not in G:
                continue
            for col, val in row.items():
                G.nodes[nid][_key(col)] = val
        if G.is_multigraph():
            for edge_key, row in self.edge_attrs.items():
                if not (isinstance(edge_key, tuple) and len(edge_key) == 3):
                    continue
                u, v, k = edge_key
                if G.has_edge(u, v, key=k):
                    for col, val in row.items():
                        G[u][v][k][_key(col)] = val
        else:
            for edge_key, row in self.edge_attrs.items():
                if not (isinstance(edge_key, tuple) and len(edge_key) == 2):
                    continue
                u, v = edge_key
                if G.has_edge(u, v):
                    for col, val in row.items():
                        G[u][v][_key(col)] = val

    @classmethod
    def pull_from(
        cls,
        network,
        columns: Iterable[str],
        *,
        name: str,
        kind: str = NODE_KIND,
    ) -> "Overlay":
        """Snapshot a set of node OR edge attributes off the network
        into a new overlay."""
        G = network.nx_graph
        columns = list(columns)
        o = cls(name=name)
        if kind == NODE_KIND:
            for nid, data in G.nodes(data=True):
                row = {c: data[c] for c in columns if c in data}
                if row:
                    o.node_attrs[nid] = row
            o.node_columns = list(columns)
        elif kind == EDGE_KIND:
            if G.is_multigraph():
                for u, v, k, data in G.edges(keys=True, data=True):
                    row = {c: data[c] for c in columns if c in data}
                    if row:
                        o.edge_attrs[(u, v, k)] = row
            else:
                for u, v, data in G.edges(data=True):
                    row = {c: data[c] for c in columns if c in data}
                    if row:
                        o.edge_attrs[(u, v)] = row
            o.edge_columns = list(columns)
        return o

    # ------------------------------------------------------------------
    # JSON round-trip (session persistence / API export)
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        payload = {
            "name": self.name,
            "node_columns": list(self.node_columns),
            "edge_columns": list(self.edge_columns),
            "dtypes": dict(self.dtypes),
            "metadata": {k: _safe(v) for k, v in self.metadata.items()},
            "node_attrs": {
                str(k): {c: _safe(v) for c, v in row.items()}
                for k, row in self.node_attrs.items()
            },
            "edge_attrs": [
                [list(k) if isinstance(k, tuple) else k,
                 {c: _safe(v) for c, v in row.items()}]
                for k, row in self.edge_attrs.items()
            ],
        }
        cls_name = type(self).__name__
        if cls_name != "Overlay":
            payload["cls"] = cls_name
        return payload

    @classmethod
    def from_dict(cls, d: dict) -> "Overlay":
        sub = d.get("cls")
        if sub and sub != cls.__name__:
            for c in _all_subclasses(Overlay):
                if c.__name__ == sub:
                    return c._from_dict_raw(d)
        return cls._from_dict_raw(d)

    @classmethod
    def _from_dict_raw(cls, d: dict) -> "Overlay":
        edge_attrs: dict[Any, dict[str, Any]] = {}
        for entry in d.get("edge_attrs") or []:
            key, row = entry
            key_t = tuple(key) if isinstance(key, list) else key
            edge_attrs[key_t] = dict(row)
        return cls(
            name=d["name"],
            node_attrs=dict(d.get("node_attrs") or {}),
            edge_attrs=edge_attrs,
            node_columns=list(d.get("node_columns") or []),
            edge_columns=list(d.get("edge_columns") or []),
            dtypes=dict(d.get("dtypes") or {}),
            metadata=dict(d.get("metadata") or {}),
        )

    # ------------------------------------------------------------------
    # Disk round-trip
    # ------------------------------------------------------------------
    def to_csv(self, dir_path) -> None:
        """Write this overlay as a 3-file bundle
        (``nodes.csv`` / ``edges.csv`` / ``metadata.json``) under ``dir_path``.
        """
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "save_overlay_csv(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        save_overlay_csv(self, dir_path)

    @classmethod
    def from_csv(cls, dir_path) -> "Overlay":
        """Read a directory bundle back into an :class:`Overlay` (or
        :class:`NodeList` if the manifest names one)."""
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "load_overlay_csv(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        return load_overlay_csv(dir_path)

    def to_duckdb(self, path) -> None:
        """Write this overlay to a single ``.duckdb`` file."""
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "save_overlay_duckdb(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        save_overlay_duckdb(self, path)

    @classmethod
    def from_duckdb(cls, path) -> "Overlay":
        """Read a ``.duckdb`` file back into an :class:`Overlay`."""
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "load_overlay_duckdb(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        return load_overlay_duckdb(path)


# ----------------------------------------------------------------------
# NodeList: overlay with a single boolean 'member' column
# ----------------------------------------------------------------------
class NodeList(Overlay):
    """Node overlay carrying a single boolean ``member`` column."""

    @classmethod
    def from_iterable(cls, name: str, ids: Iterable[Any]) -> "NodeList":
        return cls(
            name=name,
            node_attrs={i: {"member": True} for i in ids},
            node_columns=["member"],
            dtypes={"member": "bool"},
        )

    def as_set(self) -> set:
        return set(self.node_attrs.keys())

    def union(self, other: "NodeList", *, name: str | None = None) -> "NodeList":
        return NodeList.from_iterable(name or f"{self.name}|{other.name}",
                                       self.as_set() | other.as_set())

    def intersection(self, other: "NodeList", *, name: str | None = None) -> "NodeList":
        return NodeList.from_iterable(name or f"{self.name}&{other.name}",
                                       self.as_set() & other.as_set())

    def difference(self, other: "NodeList", *, name: str | None = None) -> "NodeList":
        return NodeList.from_iterable(name or f"{self.name}-{other.name}",
                                       self.as_set() - other.as_set())

    # ------------------------------------------------------------------
    # Disk round-trip (CSV only; NodeList is a flat data structure).
    # ------------------------------------------------------------------
    def to_csv(self, path) -> None:
        """Save this :class:`NodeList` as a single-column CSV.

        Thin wrapper over :func:`kittens.io.nodelist.save_nodelist`.
        """
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "save_nodelist(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        save_nodelist(self, path)

    @classmethod
    def from_csv(cls, path, *, name: str | None = None) -> "NodeList":
        """Load a single-column CSV into a :class:`NodeList`."""
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "load_nodelist(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        return load_nodelist(path, name=name)


# ----------------------------------------------------------------------
# Private helpers
# ----------------------------------------------------------------------
def _safe(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if hasattr(v, "item"):
        try:
            return v.item()
        except Exception:  # noqa: BLE001
            return str(v)
    if isinstance(v, tuple):
        return list(v)
    return v


def _all_subclasses(root: type) -> list[type]:
    seen: list[type] = []
    stack = list(root.__subclasses__())
    while stack:
        c = stack.pop()
        if c not in seen:
            seen.append(c)
            stack.extend(c.__subclasses__())
    return seen
