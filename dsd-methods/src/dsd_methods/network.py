"""Network: the one graph type used across the kittens ecosystem.

Wraps ``networkx.MultiGraph`` / ``MultiDiGraph`` and carries the small
amount of metadata the rest of the library needs to cache and
serialize the graph:

* ``source_kind`` / ``source_paths`` -- provenance so a session can
  regenerate this Network from disk / DB without re-running analyses.

Score columns and percentile semantics are *no longer* Network state:
downstream code (visualization widgets, filters, analyses) declares
which edge attribute it wants to rank by. Use
:func:`kittens.analysis.percentile.apply_percentile` for the
percentile filtering primitive.
"""
from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import Any, Iterable

import networkx as nx
import numpy as np

from .utils import uniquify_name


@dataclass
class Network:
    """Domain wrapper around a networkx graph + provenance metadata.

    All fields are public. Callers that want to mutate the underlying
    graph reach through ``.nx_graph``. The dataclass repr is truncated
    (the underlying nx graph would otherwise flood any log / REPL).
    """

    nx_graph: nx.Graph
    source_kind: str = "csv"
    source_paths: dict[str, str | None] = field(default_factory=dict)
    # Human-readable identifier. Used when merging networks to
    # disambiguate tables (which are kept independent and renamed
    # ``<orig>__<owner_name>`` in the result). Empty is fine for
    # single-network work; merge functions synthesize placeholder
    # names when needed.
    name: str = ""

    # Private -- lazy memo built by ``score_index(column)``. Keyed on
    # column name; independent of any "active" score column. Cleared
    # when the caller uses ``clear_score_indices()``.
    _score_indices: dict[str, tuple[list, np.ndarray]] = field(
        default_factory=dict, repr=False, compare=False,
    )

    # ------------------------------------------------------------------
    # Tied-lifetime bookkeeping
    # ------------------------------------------------------------------
    # Strong-ref set of tied Overlay / NodeList / Table instances.
    # Attaching an overlay via ``attach`` keeps it alive as long as
    # this Network is alive; ``detach`` is the only way to release
    # a tied overlay's grip. The overlay's back-reference to us is
    # weak (see ``Overlay._owner_ref``), so overlays never keep
    # their Network alive. Not a dataclass field so it stays out
    # of repr / eq / JSON.
    def __post_init__(self) -> None:
        self._tied: set = set()

    def attach(self, obj) -> None:
        """Tie an Overlay / NodeList / Table to this Network.

        The tied object's rows are pruned when :meth:`remove_nodes` /
        :meth:`remove_edges` / :meth:`subgraph` are called (except for
        :class:`~kittens.table.Table`, which is tied purely for
        provenance -- see its class docstring).

        If a tied object of the same type and name is already present,
        it is DETACHED first: attaching a fresh ``Overlay(name="heat")``
        replaces the previous one. This matches the natural
        expectation that names identify artifacts within a Network,
        and keeps ``net.overlays["heat"]`` unambiguous. Downstream
        serialisers (``save_network_duckdb``) also rely on this
        invariant -- two same-named overlays would collide on the
        DuckDB table name.
        """
        if obj.owner is self:
            return
        # Detach from any previous owner so we don't leak ties.
        if obj.owner is not None:
            obj.detach()
        # Replace any existing tied object of the same (type, name).
        # We iterate a copy because detach() mutates ``_tied``.
        obj_name = getattr(obj, "name", None)
        if obj_name is not None:
            obj_type = type(obj)
            for existing in list(self._tied):
                if type(existing) is obj_type and existing.name == obj_name:
                    existing.detach()
        obj._owner_ref = weakref.ref(self)
        self._tied.add(obj)

    def tied(self) -> list:
        """Return a snapshot list of currently-tied objects."""
        return list(self._tied)

    def fingerprint(self) -> str:
        """Stable content hash of this graph's node/edge *structure*.

        Two Networks with the same node-id set, edge endpoints, graph
        flavour, and ``source_kind`` hash identically across processes.
        Node/edge *attributes* are intentionally excluded -- this
        identifies the graph, not the analysis painted on it. Used to
        detect whether a saved session's network still matches the live
        one, so a session "update" can skip re-sending an unchanged
        graph. O(V + E); computed at save / plan time, not per frame.
        """
        import hashlib

        G = self.nx_graph
        directed = G.is_directed()
        h = hashlib.sha256()
        h.update(f"kind={self.source_kind}".encode("utf-8"))
        h.update(f"|directed={int(directed)}".encode("utf-8"))
        h.update(f"|multigraph={int(G.is_multigraph())}".encode("utf-8"))
        h.update(b"|nodes\x00")
        for nid in sorted(G.nodes(), key=repr):
            h.update(repr(nid).encode("utf-8"))
            h.update(b"\x00")
        # Edges: normalise endpoint order for undirected graphs so the
        # hash is orientation-independent; multiplicity (parallel edges)
        # is captured because duplicate pairs appear multiple times.
        pairs = []
        for u, v in G.edges():
            a, b = repr(u), repr(v)
            if not directed and b < a:
                a, b = b, a
            pairs.append((a, b))
        h.update(b"|edges\x00")
        for a, b in sorted(pairs):
            h.update(a.encode("utf-8"))
            h.update(b"\x01")
            h.update(b.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    @property
    def overlays(self) -> dict:
        """Dict view of tied Overlay instances, keyed by ``.name``.

        NodeList is a subclass of Overlay and appears in
        :attr:`nodelists`, not here. Recomputed on every access so
        attach / detach mutations are reflected immediately.
        """
        from .overlay import Overlay
        return {
            obj.name: obj
            for obj in self._tied
            if type(obj) is Overlay
        }

    @property
    def nodelists(self) -> dict:
        """Dict view of tied :class:`~kittens.overlay.NodeList` instances."""
        from .overlay import NodeList
        return {
            obj.name: obj
            for obj in self._tied
            if isinstance(obj, NodeList)
        }

    @property
    def tables(self) -> dict:
        """Dict view of tied :class:`~kittens.table.Table` instances."""
        from .table import Table
        return {
            obj.name: obj
            for obj in self._tied
            if isinstance(obj, Table)
        }

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        G = self.nx_graph
        return (
            f"Network(name={self.name!r}, nodes={G.number_of_nodes()}, "
            f"edges={G.number_of_edges()}, multigraph={G.is_multigraph()}, "
            f"directed={G.is_directed()}, source_kind={self.source_kind!r})"
        )

    # ------------------------------------------------------------------
    # Score-index cache (built once per (network, column))
    # ------------------------------------------------------------------
    def score_index(self, column: str) -> tuple[list, np.ndarray]:
        """Return ``(edge_keys, scores_array)`` memoized per ``column``.

        ``edge_keys`` holds identifiers accepted by
        :meth:`networkx.Graph.edge_subgraph` (``(u, v)`` or
        ``(u, v, k)``); ``scores_array`` holds the parallel float
        scores (missing values become 0.0). Empty pair when the graph
        has no edges. Repeated calls with the same ``column`` return
        the cached result -- essential for keeping the percentile
        slider responsive on 100k-edge graphs.
        """
        if not column:
            return ([], np.asarray([], dtype=np.float64))
        hit = self._score_indices.get(column)
        if hit is not None:
            return hit

        G = self.nx_graph
        edge_keys: list = []
        scores_list: list[float] = []
        if G.is_multigraph():
            for u, v, k, d in G.edges(keys=True, data=True):
                edge_keys.append((u, v, k))
                val = d.get(column)
                scores_list.append(0.0 if val is None else float(val))
        else:
            for u, v, d in G.edges(data=True):
                edge_keys.append((u, v))
                val = d.get(column)
                scores_list.append(0.0 if val is None else float(val))
        scores = np.asarray(scores_list, dtype=np.float64)
        self._score_indices[column] = (edge_keys, scores)
        return edge_keys, scores

    def clear_score_indices(self) -> None:
        """Invalidate all cached score indices. Call after any in-place
        edit that changes edges or their score attributes."""
        self._score_indices.clear()

    # ------------------------------------------------------------------
    # Overlay integration (attach / detach node or edge Overlays)
    # ------------------------------------------------------------------
    def push_overlay(self, overlay, attr_name: str | None = None) -> None:
        """Push an Overlay's values onto the graph as node/edge attrs.

        The inverse of :meth:`pull_overlay`. Convenience wrapper around
        :meth:`Overlay.commit_to`. ``attr_name`` (defaulting to the
        overlay's own name) is used as the column prefix, so values land
        under ``"{attr_name}.{column}"``.
        """
        overlay.commit_to(self, prefix=attr_name or overlay.name)

    def pull_overlay(self, attr_name: str, kind: str, name: str | None = None):
        """Build a single-column Overlay from an existing node/edge
        attribute on ``self.nx_graph``. The overlay carries one column
        named after ``attr_name`` (or ``name`` if supplied).
        """
        from .overlay import Overlay  # local to avoid import cycle
        return Overlay.pull_from(
            self, [attr_name], kind=kind, name=name or attr_name,
        )

    # ------------------------------------------------------------------
    # Mutation API (propagates to tied overlays / nodelists)
    # ------------------------------------------------------------------
    # Direct edits on ``.nx_graph`` (e.g. ``net.nx_graph.remove_node(x)``)
    # DO NOT propagate to tied overlays -- that's the documented
    # escape hatch for advanced callers. Use these methods for the
    # propagating path.

    def remove_nodes(self, ids: Iterable[Any]) -> None:
        """Remove ``ids`` from the underlying graph and drop the
        corresponding rows from every tied overlay / nodelist.

        Unknown ids are silently skipped. Edges incident to removed
        nodes are auto-removed by ``networkx``; those edge_attr rows
        are dropped from tied overlays too. The score-index cache is
        cleared -- edges changed, so cached scores are stale.
        """
        ids = list(ids)
        if not ids:
            return
        G = self.nx_graph
        removed_nodes: list = []
        removed_edges: list = []
        for nid in ids:
            if nid not in G:
                continue
            # Snapshot incident edges BEFORE removal so tied overlays
            # can prune matching edge_attr rows.
            if G.is_multigraph():
                incident = [(u, v, k) for u, v, k in G.edges(nid, keys=True)]
            else:
                incident = [(u, v) for u, v in G.edges(nid)]
            removed_edges.extend(incident)
            G.remove_node(nid)
            removed_nodes.append(nid)

        if not removed_nodes:
            return
        # Also normalise the edge form so removals match how overlays
        # keyed their rows (u,v,k) or (u,v) -- and consider the
        # reversed direction for undirected multigraphs.
        edge_kill: set = set(removed_edges)
        if not G.is_directed():
            for e in list(edge_kill):
                if len(e) == 3:
                    u, v, k = e; edge_kill.add((v, u, k))
                else:
                    u, v = e; edge_kill.add((v, u))
        removed_node_set = set(removed_nodes)
        for obj in list(self._tied):
            attrs_n = getattr(obj, "node_attrs", None)
            if isinstance(attrs_n, dict):
                for nid in removed_node_set:
                    if nid in attrs_n:
                        del attrs_n[nid]
                obj.revision = getattr(obj, "revision", 0) + 1
            attrs_e = getattr(obj, "edge_attrs", None)
            if isinstance(attrs_e, dict):
                for ek in list(attrs_e.keys()):
                    if ek in edge_kill:
                        del attrs_e[ek]
                obj.revision = getattr(obj, "revision", 0) + 1
        self.clear_score_indices()

    def remove_edges(self, edge_keys: Iterable[Any]) -> None:
        """Remove ``edge_keys`` from the underlying graph and drop the
        corresponding rows from every tied overlay.

        Edge keys are ``(u, v)`` on simple graphs and ``(u, v, k)`` on
        multigraphs. Unknown keys are silently skipped. Node attrs on
        tied overlays are untouched. The score-index cache is cleared.
        """
        keys = list(edge_keys)
        if not keys:
            return
        G = self.nx_graph
        removed: list = []
        for ek in keys:
            try:
                if G.is_multigraph() and len(ek) == 3:
                    u, v, k = ek
                    if G.has_edge(u, v, key=k):
                        G.remove_edge(u, v, key=k)
                        removed.append(ek)
                elif len(ek) == 2:
                    u, v = ek
                    if G.has_edge(u, v):
                        G.remove_edge(u, v)
                        removed.append(ek)
            except (TypeError, ValueError):
                continue
        if not removed:
            return
        edge_kill = set(removed)
        if not G.is_directed():
            for e in list(edge_kill):
                if len(e) == 3:
                    u, v, k = e; edge_kill.add((v, u, k))
                else:
                    u, v = e; edge_kill.add((v, u))
        for obj in list(self._tied):
            attrs_e = getattr(obj, "edge_attrs", None)
            if isinstance(attrs_e, dict):
                for ek in list(attrs_e.keys()):
                    if ek in edge_kill:
                        del attrs_e[ek]
                obj.revision = getattr(obj, "revision", 0) + 1
        self.clear_score_indices()

    def subgraph(
        self,
        *,
        nodes: Iterable[Any] | None = None,
        edges: Iterable[Any] | None = None,
    ) -> "Network":
        """Return a new :class:`Network` restricted to ``nodes`` and/or
        ``edges``, with every tied overlay / nodelist cloned onto it
        (rows pruned to surviving ids). The original Network and its
        tied objects are untouched.

        Provide ``nodes``, ``edges``, or both. When both are given,
        ``edges`` is applied after node restriction (so any edge with
        an endpoint outside ``nodes`` is dropped regardless of
        appearing in ``edges``). ``None`` for a dimension means "keep
        everything".
        """
        G = self.nx_graph
        if nodes is None and edges is None:
            return self._deep_copy(G.copy())

        surviving_nodes = set(nodes) if nodes is not None else set(G.nodes())
        # Node-first subgraph.
        H = G.subgraph(surviving_nodes).copy()
        if edges is not None:
            keep_edges = set(edges)
            if not H.is_directed():
                for e in list(keep_edges):
                    if len(e) == 3:
                        u, v, k = e; keep_edges.add((v, u, k))
                    else:
                        u, v = e; keep_edges.add((v, u))
            if H.is_multigraph():
                to_drop = [
                    (u, v, k) for u, v, k in H.edges(keys=True)
                    if (u, v, k) not in keep_edges
                ]
                for u, v, k in to_drop:
                    H.remove_edge(u, v, key=k)
            else:
                to_drop = [
                    (u, v) for u, v in H.edges()
                    if (u, v) not in keep_edges
                ]
                for u, v in to_drop:
                    H.remove_edge(u, v)

        sub = self._deep_copy(H)
        # Clone every tied object onto the new network, pruned.
        surviving_edges = set(H.edges(keys=True) if H.is_multigraph() else H.edges())
        if not H.is_directed():
            for e in list(surviving_edges):
                if len(e) == 3:
                    u, v, k = e; surviving_edges.add((v, u, k))
                else:
                    u, v = e; surviving_edges.add((v, u))
        for obj in self._tied:
            twin = obj.copy(detach=True)
            attrs_n = getattr(twin, "node_attrs", None)
            if isinstance(attrs_n, dict):
                for nid in list(attrs_n.keys()):
                    if nid not in surviving_nodes:
                        del attrs_n[nid]
            attrs_e = getattr(twin, "edge_attrs", None)
            if isinstance(attrs_e, dict):
                for ek in list(attrs_e.keys()):
                    if ek not in surviving_edges:
                        del attrs_e[ek]
            sub.attach(twin)
        return sub

    # ------------------------------------------------------------------
    # Set operations across whole Networks
    # ------------------------------------------------------------------
    # All four ops (union / intersection / difference / symmetric_
    # difference) return a NEW Network. Originals + their tied objects
    # are never mutated. Semantics:
    #
    #   union         all nodes and edges from either side
    #   intersection  nodes present in both; edges from either graph
    #                 whose endpoints both survive (permissive edges)
    #   edge_intersection  nodes present in both; ONLY edges present
    #                      in both graphs, matched on (u, v[, k])
    #   difference    A \ B on nodes; edges from A among the survivors
    #   symmetric_difference  A \triangle B on nodes; edges from either
    #                         side among the survivors
    #
    # Tied Overlays / NodeLists with matching names on both sides are
    # merged using the same ``attr_policy`` chosen for the graph.
    # Tied Tables are always carried through independent and renamed
    # ``<orig>__<owner_name>`` so provenance is preserved and no data
    # is lost to collisions. Attribute conflict policies:
    #
    #   "left"    left side wins on shared keys (default)
    #   "right"   right side wins
    #   "prefix"  no conflict resolution -- shared keys become
    #             ``<left_name>__<key>`` and ``<right_name>__<key>``,
    #             i.e. both values are kept under disambiguated names.
    #
    # Merged networks share compatibility on graph type: both sides
    # must agree on ``is_directed()`` and ``is_multigraph()``. Users
    # who need to bridge types should convert one side themselves.

    def union(
        self,
        other: "Network",
        *,
        name: str | None = None,
        attr_policy: str = "left",
    ) -> "Network":
        """Return a new Network containing every node and edge from
        ``self`` OR ``other``. Shared node/edge attribute values are
        resolved per ``attr_policy`` (see class docstring).
        """
        _validate_compat(self, other)
        _validate_policy(attr_policy)
        L, R = _resolve_side_names(self, other)
        node_set = set(self.nx_graph.nodes()) | set(other.nx_graph.nodes())
        out_G = _build_graph_like(self.nx_graph)
        _copy_nodes(out_G, self.nx_graph, node_set, side="left",
                    policy=attr_policy, L=L, R=R)
        _copy_nodes(out_G, other.nx_graph, node_set, side="right",
                    policy=attr_policy, L=L, R=R)
        _copy_edges(out_G, self.nx_graph, side="left",
                    policy=attr_policy, L=L, R=R)
        _copy_edges(out_G, other.nx_graph, side="right",
                    policy=attr_policy, L=L, R=R)
        return _finalise(self, other, out_G,
                          new_name=name or f"{L}+{R}",
                          attr_policy=attr_policy)

    def intersection(
        self,
        other: "Network",
        *,
        name: str | None = None,
        attr_policy: str = "left",
    ) -> "Network":
        """Return a new Network on the node intersection.

        Edges are permissive: every edge from ``self`` OR ``other``
        whose endpoints both survive is kept (option C from the
        design discussion). Use :meth:`edge_intersection` if you
        want only edges present in both graphs.
        """
        _validate_compat(self, other)
        _validate_policy(attr_policy)
        L, R = _resolve_side_names(self, other)
        keep = set(self.nx_graph.nodes()) & set(other.nx_graph.nodes())
        out_G = _build_graph_like(self.nx_graph)
        _copy_nodes(out_G, self.nx_graph, keep, side="left",
                    policy=attr_policy, L=L, R=R)
        _copy_nodes(out_G, other.nx_graph, keep, side="right",
                    policy=attr_policy, L=L, R=R)
        _copy_edges(out_G, self.nx_graph, side="left",
                    policy=attr_policy, L=L, R=R, endpoints_in=keep)
        _copy_edges(out_G, other.nx_graph, side="right",
                    policy=attr_policy, L=L, R=R, endpoints_in=keep)
        return _finalise(self, other, out_G,
                          new_name=name or f"{L}&{R}",
                          attr_policy=attr_policy,
                          survivor_nodes=keep)

    def edge_intersection(
        self,
        other: "Network",
        *,
        name: str | None = None,
        attr_policy: str = "left",
    ) -> "Network":
        """Return a new Network keeping only nodes AND edges present
        in both graphs.

        Edges are matched on ``(u, v)`` for simple graphs and on
        ``(u, v, k)`` for multigraphs.
        """
        _validate_compat(self, other)
        _validate_policy(attr_policy)
        L, R = _resolve_side_names(self, other)
        keep_nodes = set(self.nx_graph.nodes()) & set(other.nx_graph.nodes())
        keep_edges = _edge_key_set(self.nx_graph) & _edge_key_set(other.nx_graph)
        # An edge might survive by key match but its endpoints could
        # (in theory) be missing from the intersection under a weird
        # graph; filter defensively.
        keep_edges = {
            e for e in keep_edges
            if e[0] in keep_nodes and e[1] in keep_nodes
        }
        out_G = _build_graph_like(self.nx_graph)
        _copy_nodes(out_G, self.nx_graph, keep_nodes, side="left",
                    policy=attr_policy, L=L, R=R)
        _copy_nodes(out_G, other.nx_graph, keep_nodes, side="right",
                    policy=attr_policy, L=L, R=R)
        _copy_edges(out_G, self.nx_graph, side="left",
                    policy=attr_policy, L=L, R=R,
                    endpoints_in=keep_nodes, edge_keys=keep_edges)
        _copy_edges(out_G, other.nx_graph, side="right",
                    policy=attr_policy, L=L, R=R,
                    endpoints_in=keep_nodes, edge_keys=keep_edges)
        return _finalise(self, other, out_G,
                          new_name=name or f"{L}&&{R}",
                          attr_policy=attr_policy,
                          survivor_nodes=keep_nodes)

    def difference(
        self,
        other: "Network",
        *,
        name: str | None = None,
    ) -> "Network":
        """Return ``self`` restricted to nodes NOT in ``other`` (plus
        edges among the survivors). Attribute values are copied
        verbatim from ``self`` -- no policy needed (no overlap
        possible)."""
        _validate_compat(self, other)
        L, R = _resolve_side_names(self, other)
        keep = set(self.nx_graph.nodes()) - set(other.nx_graph.nodes())
        out_G = _build_graph_like(self.nx_graph)
        _copy_nodes(out_G, self.nx_graph, keep, side="left",
                    policy="left", L=L, R=R)
        _copy_edges(out_G, self.nx_graph, side="left",
                    policy="left", L=L, R=R, endpoints_in=keep)
        return _finalise(self, other, out_G,
                          new_name=name or f"{L}-{R}",
                          attr_policy="left",
                          survivor_nodes=keep,
                          only_side="left")

    def symmetric_difference(
        self,
        other: "Network",
        *,
        name: str | None = None,
    ) -> "Network":
        """Return the node-wise symmetric difference: nodes present in
        one side but not both. Edges are copied from each side where
        both endpoints survive on that side."""
        _validate_compat(self, other)
        L, R = _resolve_side_names(self, other)
        left_only = set(self.nx_graph.nodes()) - set(other.nx_graph.nodes())
        right_only = set(other.nx_graph.nodes()) - set(self.nx_graph.nodes())
        keep = left_only | right_only
        out_G = _build_graph_like(self.nx_graph)
        _copy_nodes(out_G, self.nx_graph, left_only, side="left",
                    policy="left", L=L, R=R)
        _copy_nodes(out_G, other.nx_graph, right_only, side="right",
                    policy="left", L=L, R=R)
        _copy_edges(out_G, self.nx_graph, side="left",
                    policy="left", L=L, R=R, endpoints_in=left_only)
        _copy_edges(out_G, other.nx_graph, side="right",
                    policy="left", L=L, R=R, endpoints_in=right_only)
        return _finalise(self, other, out_G,
                          new_name=name or f"{L}^{R}",
                          attr_policy="left",
                          survivor_nodes=keep)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _deep_copy(self, nx_graph: nx.Graph) -> "Network":
        """Return a fresh ``Network`` wrapping ``nx_graph`` and copying
        provenance metadata. Deliberately does NOT share the score-
        index cache because the underlying graph is different."""
        return Network(
            nx_graph=nx_graph,
            source_kind=self.source_kind,
            source_paths=dict(self.source_paths),
            name=self.name,
        )

    # ------------------------------------------------------------------
    # Disk round-trip -- includes every tied Overlay / NodeList / Table
    # ------------------------------------------------------------------
    def to_csv(self, dir_path) -> None:
        """Save the network + every tied object as a directory bundle
        of CSVs. See :func:`kittens.io.network.save_network_csv`.
        """
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "save_network_csv(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        save_network_csv(self, dir_path)

    @classmethod
    def from_csv(cls, dir_path) -> "Network":
        """Load a directory bundle. Every overlay / nodelist / table
        found is auto-attached to the returned :class:`Network`.
        """
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "load_network_csv(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        return load_network_csv(dir_path)

    def to_duckdb(self, path) -> None:
        """Save the network + every tied object into a single ``.duckdb`` file."""
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "save_network_duckdb(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        save_network_duckdb(self, path)

    @classmethod
    def from_duckdb(cls, path) -> "Network":
        """Load a ``.duckdb`` file. Every tied object round-trips."""
        raise NotImplementedError(  # kittens-free snapshot: CSV/duckdb I/O not vendored
            "load_network_duckdb(...) requires the kittens.io backend, which is not vendored into dsd-methods. Use the notebook's local data instead.")
        return load_network_duckdb(path)


# ======================================================================
# Set-op helpers (module-private; kept out of the Network class body so
# the class stays readable).
# ======================================================================
_ALLOWED_POLICIES = ("left", "right", "prefix")


def _validate_policy(policy: str) -> None:
    if policy not in _ALLOWED_POLICIES:
        raise ValueError(
            f"attr_policy must be one of {_ALLOWED_POLICIES}; got {policy!r}"
        )


def _validate_compat(a: "Network", b: "Network") -> None:
    G, H = a.nx_graph, b.nx_graph
    if G.is_directed() != H.is_directed():
        raise ValueError(
            "Cannot combine directed and undirected networks; convert one "
            "side first (e.g. G.to_undirected())."
        )
    if G.is_multigraph() != H.is_multigraph():
        raise ValueError(
            "Cannot combine a MultiGraph with a simple Graph; convert one "
            "side first (e.g. nx.MultiGraph(G))."
        )


def _resolve_side_names(a: "Network", b: "Network") -> tuple[str, str]:
    """Produce non-empty, distinct names for the two sides.

    Empty names get placeholders. If both are empty (or coincidentally
    equal) the second is uniquified with a ``_2`` suffix so table
    renames stay unambiguous.
    """
    L = a.name or "left"
    R = b.name or "right"
    if L == R:
        R = f"{R}_2"
    return L, R


def _build_graph_like(reference: nx.Graph) -> nx.Graph:
    if reference.is_multigraph() and reference.is_directed():
        return nx.MultiDiGraph()
    if reference.is_multigraph():
        return nx.MultiGraph()
    if reference.is_directed():
        return nx.DiGraph()
    return nx.Graph()


def _merge_two_attr_dicts(
    left: dict, right: dict, policy: str,
    *, L: str = "", R: str = "",
) -> dict:
    """Combine two attribute dicts under ``policy``.

    * ``"left"`` -- shared keys keep the left value; unique keys pass
      through.
    * ``"right"`` -- shared keys keep the right value.
    * ``"prefix"`` -- no conflict: shared keys are recorded as
      ``L__<key>`` and ``R__<key>``. Non-shared keys pass through
      untouched.
    """
    if policy == "left":
        out = dict(right); out.update(left); return out
    if policy == "right":
        out = dict(left); out.update(right); return out
    if policy == "prefix":
        out: dict = {}
        shared = set(left) & set(right)
        for k, v in left.items():
            out[f"{L}__{k}" if k in shared else k] = v
        for k, v in right.items():
            out[f"{R}__{k}" if k in shared else k] = v
        return out
    raise ValueError(policy)


def _copy_nodes(
    out_G: nx.Graph, src_G: nx.Graph, keep: set,
    *, side: str, policy: str, L: str, R: str,
) -> None:
    """Copy ``keep``-restricted nodes from ``src_G`` into ``out_G``.

    ``side`` = ``"left"`` or ``"right"``. Merging is left-side-first
    so subsequent right-side merges see the already-present left
    attrs.
    """
    for nid in src_G.nodes():
        if nid not in keep:
            continue
        src_attrs = dict(src_G.nodes[nid])
        if nid not in out_G:
            out_G.add_node(nid, **src_attrs)
        else:
            existing = dict(out_G.nodes[nid])
            if side == "left":
                merged = _merge_two_attr_dicts(src_attrs, existing, policy, L=L, R=R)
            else:
                merged = _merge_two_attr_dicts(existing, src_attrs, policy, L=L, R=R)
            out_G.nodes[nid].clear()
            out_G.nodes[nid].update(merged)


def _copy_edges(
    out_G: nx.Graph, src_G: nx.Graph,
    *, side: str, policy: str, L: str, R: str,
    endpoints_in: set | None = None,
    edge_keys: set | None = None,
) -> None:
    """Copy edges from ``src_G`` into ``out_G``.

    ``endpoints_in``: if given, keep only edges whose endpoints are
    both in the set.
    ``edge_keys``: if given, keep only edges whose key is in the set
    (used by :meth:`edge_intersection`).
    """
    def _key(u, v, k=None):
        if not src_G.is_directed():
            u, v = sorted([u, v], key=lambda x: (str(type(x)), str(x)))
        return (u, v, k) if k is not None else (u, v)

    if src_G.is_multigraph():
        for u, v, k, data in src_G.edges(keys=True, data=True):
            if endpoints_in is not None and (u not in endpoints_in or v not in endpoints_in):
                continue
            if edge_keys is not None and _key(u, v, k) not in edge_keys:
                continue
            attrs = dict(data)
            if out_G.has_edge(u, v, key=k):
                existing = dict(out_G[u][v][k])
                if side == "left":
                    merged = _merge_two_attr_dicts(attrs, existing, policy, L=L, R=R)
                else:
                    merged = _merge_two_attr_dicts(existing, attrs, policy, L=L, R=R)
                out_G[u][v][k].clear()
                out_G[u][v][k].update(merged)
            else:
                out_G.add_edge(u, v, key=k, **attrs)
    else:
        for u, v, data in src_G.edges(data=True):
            if endpoints_in is not None and (u not in endpoints_in or v not in endpoints_in):
                continue
            if edge_keys is not None and _key(u, v) not in edge_keys:
                continue
            attrs = dict(data)
            if out_G.has_edge(u, v):
                existing = dict(out_G[u][v])
                if side == "left":
                    merged = _merge_two_attr_dicts(attrs, existing, policy, L=L, R=R)
                else:
                    merged = _merge_two_attr_dicts(existing, attrs, policy, L=L, R=R)
                out_G[u][v].clear()
                out_G[u][v].update(merged)
            else:
                out_G.add_edge(u, v, **attrs)


def _edge_key_set(G: nx.Graph) -> set:
    """Return the canonical set of edge keys for ``G``.

    For undirected graphs endpoints are sorted so ``(a, b)`` and
    ``(b, a)`` collide correctly across the two sides of an
    intersection.
    """
    def _canon(u, v):
        if G.is_directed():
            return (u, v)
        return tuple(sorted([u, v], key=lambda x: (str(type(x)), str(x))))
    if G.is_multigraph():
        return {(*_canon(u, v), k) for u, v, k in G.edges(keys=True)}
    return {_canon(u, v) for u, v in G.edges()}


def _finalise(
    a: "Network", b: "Network", out_G: nx.Graph,
    *, new_name: str, attr_policy: str,
    survivor_nodes: set | None = None,
    only_side: str | None = None,
) -> "Network":
    """Wrap ``out_G`` in a Network + attach freshly-cloned tied
    objects merged / pruned per policy.

    ``survivor_nodes``: if given, prune every carried overlay/nodelist
    to only these ids. When None, we infer from the resulting graph.
    ``only_side``: for :meth:`difference`, we take only left-side ties.
    """
    from .overlay import NodeList, Overlay
    from .table import Table

    out = Network(
        nx_graph=out_G,
        source_kind="merged",
        source_paths={"left": a.name or "left", "right": b.name or "right"},
        name=new_name,
    )

    if survivor_nodes is None:
        survivor_nodes = set(out_G.nodes())
    survivor_edges = _edge_key_set(out_G)

    L, R = _resolve_side_names(a, b)

    # Partition tied objects on each side.
    def _partition(net):
        ovs: dict[str, Overlay] = {}
        nls: dict[str, NodeList] = {}
        tbs: list[Table] = []
        for obj in net.tied():
            if isinstance(obj, NodeList):
                nls[obj.name] = obj
            elif isinstance(obj, Overlay):
                ovs[obj.name] = obj
            elif isinstance(obj, Table):
                tbs.append(obj)
        return ovs, nls, tbs

    a_ovs, a_nls, a_tbs = _partition(a) if only_side != "right" else ({}, {}, [])
    b_ovs, b_nls, b_tbs = _partition(b) if only_side != "left" else ({}, {}, [])

    # Overlays -- merge by name if present on both sides.
    for nm in sorted(set(a_ovs) | set(b_ovs)):
        left_ov = a_ovs.get(nm); right_ov = b_ovs.get(nm)
        merged = _combine_overlays(
            left_ov, right_ov,
            attr_policy=attr_policy, L=L, R=R,
            survivor_nodes=survivor_nodes,
            survivor_edges=survivor_edges,
            multigraph=out_G.is_multigraph(),
            directed=out_G.is_directed(),
        )
        out.attach(merged)

    # NodeLists -- same treatment (union of member sets, pruned).
    for nm in sorted(set(a_nls) | set(b_nls)):
        left_nl = a_nls.get(nm); right_nl = b_nls.get(nm)
        merged_nl = _combine_nodelists(
            left_nl, right_nl,
            attr_policy=attr_policy, L=L, R=R,
            survivor_nodes=survivor_nodes,
        )
        out.attach(merged_nl)

    # Tables -- always independent, renamed with source-net name.
    used_names: set[str] = set()
    for tb, tag in [(t, L) for t in a_tbs] + [(t, R) for t in b_tbs]:
        base = f"{tb.name}__{tag}"
        # Defensively guard against L == R collisions after
        # _resolve_side_names uniquification.
        final = uniquify_name(base, used_names)
        used_names.add(final)
        clone = tb.copy(detach=True)
        clone.name = final
        out.attach(clone)

    return out


def _combine_overlays(
    left, right, *, attr_policy: str,
    L: str, R: str,
    survivor_nodes: set,
    survivor_edges: set,
    multigraph: bool,
    directed: bool,
):
    """Combine two overlays with the same name (either may be None) into
    a fresh overlay pruned to ``survivor_nodes`` / ``survivor_edges``.
    """
    from .overlay import Overlay
    name = (left or right).name
    out = Overlay(
        name=name,
        node_columns=list((left or right).node_columns),
        edge_columns=list((left or right).edge_columns),
        dtypes=dict((left or right).dtypes),
        metadata={"merged_from": [L, R]},
    )

    # Extend columns from both sides. Under "prefix", overlapping
    # columns are prefixed; otherwise columns simply union.
    def _cols(o):
        return (list(o.node_columns), list(o.edge_columns)) if o else ([], [])
    ln, le = _cols(left)
    rn, re = _cols(right)
    node_cols_all = _union_columns(ln, rn, attr_policy, L, R)
    edge_cols_all = _union_columns(le, re, attr_policy, L, R)
    out.node_columns = node_cols_all
    out.edge_columns = edge_cols_all

    def _canon_edge(ek):
        if directed:
            return ek
        if isinstance(ek, tuple) and len(ek) == 3:
            u, v, k = ek
            u, v = sorted([u, v], key=lambda x: (str(type(x)), str(x)))
            return (u, v, k)
        u, v = ek
        u, v = sorted([u, v], key=lambda x: (str(type(x)), str(x)))
        return (u, v)

    # Node rows.
    def _node_iter(o):
        return (o.node_attrs.items() if o else ())
    seen_left_nodes: dict = {}
    if left:
        for nid, row in left.node_attrs.items():
            if nid not in survivor_nodes:
                continue
            seen_left_nodes[nid] = _prefix_row(row, L, right.node_columns if right else [], attr_policy)
            out.node_attrs[nid] = dict(seen_left_nodes[nid])
    if right:
        for nid, row in right.node_attrs.items():
            if nid not in survivor_nodes:
                continue
            r_prefixed = _prefix_row(row, R, left.node_columns if left else [], attr_policy)
            if nid in seen_left_nodes:
                merged = _merge_two_attr_dicts(seen_left_nodes[nid], r_prefixed,
                                                 attr_policy, L=L, R=R)
                out.node_attrs[nid] = merged
            else:
                out.node_attrs[nid] = r_prefixed

    # Edge rows -- similar, with canonicalisation for undirected keys.
    seen_left_edges: dict = {}
    if left:
        for ek, row in left.edge_attrs.items():
            canon = _canon_edge(ek)
            if canon not in survivor_edges:
                continue
            seen_left_edges[canon] = _prefix_row(row, L, right.edge_columns if right else [], attr_policy)
            out.edge_attrs[canon] = dict(seen_left_edges[canon])
    if right:
        for ek, row in right.edge_attrs.items():
            canon = _canon_edge(ek)
            if canon not in survivor_edges:
                continue
            r_prefixed = _prefix_row(row, R, left.edge_columns if left else [], attr_policy)
            if canon in seen_left_edges:
                merged = _merge_two_attr_dicts(seen_left_edges[canon], r_prefixed,
                                                 attr_policy, L=L, R=R)
                out.edge_attrs[canon] = merged
            else:
                out.edge_attrs[canon] = r_prefixed
    return out


def _union_columns(a: list, b: list, policy: str, L: str, R: str) -> list:
    if policy != "prefix":
        seen = list(a)
        for c in b:
            if c not in seen:
                seen.append(c)
        return seen
    shared = set(a) & set(b)
    out: list = []
    for c in a:
        out.append(f"{L}__{c}" if c in shared else c)
    for c in b:
        renamed = f"{R}__{c}" if c in shared else c
        if renamed not in out:
            out.append(renamed)
    return out


def _prefix_row(row: dict, side_tag: str, other_cols: list, policy: str) -> dict:
    """When ``policy == "prefix"``, rename columns whose name appears
    in ``other_cols`` (i.e. potential conflicts). Otherwise pass
    through unchanged."""
    if policy != "prefix":
        return dict(row)
    conflict = set(other_cols)
    return {
        (f"{side_tag}__{k}" if k in conflict else k): v
        for k, v in row.items()
    }


def _combine_nodelists(
    left, right, *, attr_policy: str, L: str, R: str,
    survivor_nodes: set,
):
    """Combine two NodeLists sharing a name."""
    from .overlay import NodeList
    name = (left or right).name
    members: set = set()
    if left:
        members.update(k for k in left.node_attrs if k in survivor_nodes)
    if right:
        members.update(k for k in right.node_attrs if k in survivor_nodes)
    return NodeList.from_iterable(name, sorted(members, key=lambda x: str(x)))

