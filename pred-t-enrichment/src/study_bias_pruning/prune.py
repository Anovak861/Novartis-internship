"""Bias-aware edge pruning under a global edge-budget prior.

Given a target network, its feature table, and a fitted :class:`model.DegreeModel`,
we prune edges so that over-connected (relative to the model's projection) nodes
shed more of their edges, while the pruned graph keeps roughly a target fraction
of the original edges.

Method
------
For each node ``i`` with observed degree ``d_i`` and projected degree ``p_i``:

    node_keep_i = clip(p_i / d_i, min_node_keep, max_node_keep)

so a node whose observed degree exceeds its projection (``d_i > p_i``) gets a
keep-probability < 1 (it is over-studied and should lose edges), while a node at
or below projection keeps all of its edges (capped at ``max_node_keep``, default
1.0 — we prune, never add).

An edge ``(i, j)`` combines its endpoints' keep-probabilities (geometric mean by
default) into a base keep-probability ``b_ij``. To honour the global budget
(keep ``keep_fraction`` of edges), we scale every base probability by a single
global factor ``alpha`` found by bisection so that

    sum_ij min(1, alpha * b_ij) == keep_fraction * |E|

and keep edge ``(i, j)`` independently with probability ``min(1, alpha*b_ij)``.
The ``alpha`` coupling is the "prior about the total number of edges" from the
plan: it renormalises the local bias signal to a chosen global sparsity.

Connectivity
------------
When ``cfg.preserve_spanning_tree`` is set, a maximum-weight spanning forest of
``G`` (weighted by the edges' base keep-probabilities, so we protect the edges
we would most likely have kept anyway) is force-kept before the stochastic
draw. This guarantees the pruned graph never becomes more fragmented than the
original — every original connected component stays connected. The protected
edges are counted against the global budget, and the ``alpha`` scaling is solved
over the remaining prunable edges so the target keep-fraction is still honoured
(unless the spanning forest alone already exceeds the budget, in which case the
forest wins and the actual keep-fraction rises accordingly).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from . import config
from .model import DegreeModel


@dataclass
class PruneResult:
    graph: nx.Graph
    node_stats: pd.DataFrame          # per-node observed/projected degree + keep
    alpha: float                      # global budget scaling factor
    n_edges_before: int
    n_edges_after: int
    keep_fraction_target: float
    keep_fraction_actual: float
    params: dict[str, Any] = field(default_factory=dict)


def _combine(ki: float, kj: float, how: str) -> float:
    if how == "min":
        return min(ki, kj)
    if how == "mean":
        return 0.5 * (ki + kj)
    # default geometric mean
    return float(np.sqrt(max(ki, 0.0) * max(kj, 0.0)))


def _solve_alpha(base: np.ndarray, target_edges: float) -> float:
    """Find alpha so sum(min(1, alpha*base)) == target_edges (bisection).

    ``sum(min(1, alpha*base))`` is monotone non-decreasing in alpha, ranging
    from 0 (alpha=0) to |E| (alpha -> inf). If the target exceeds the reachable
    maximum (all base==0 impossible here) we saturate at the largest alpha.
    """
    base = np.asarray(base, dtype=float)
    if base.size == 0:
        return 1.0
    target_edges = float(np.clip(target_edges, 0.0, base.size))
    if target_edges >= base.size:
        # keep everything
        return float(1.0 / max(base.min(), 1e-12))
    lo, hi = 0.0, 1.0
    # grow hi until it over-shoots the target
    while np.minimum(1.0, hi * base).sum() < target_edges and hi < 1e12:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        s = np.minimum(1.0, mid * base).sum()
        if s < target_edges:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _spanning_forest_mask(
    edges: list, base: np.ndarray, node_index: dict
) -> np.ndarray:
    """Boolean mask of edges belonging to a maximum-weight spanning forest.

    The forest is grown greedily (Kruskal via union-find) over edges sorted by
    descending ``base`` keep-probability, so protected edges are the ones least
    driven by the over-study bias signal.
    """
    order = np.argsort(-base, kind="stable")
    parent = list(range(len(node_index)))

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    mask = np.zeros(len(edges), dtype=bool)
    for idx in order:
        u, v, _ = edges[idx]
        ru, rv = find(node_index[u]), find(node_index[v])
        if ru != rv:
            parent[ru] = rv
            mask[idx] = True
    return mask


def _bias_axis_scores(
    G: nx.Graph, table: pd.DataFrame, cfg: config.PruneConfig
) -> np.ndarray:
    """Per-node bias score in [0, 1]: mean percentile over the bias features.

    A high score marks a node the P. falciparum bias would make a hub (many
    orthologs => interolog transfer, and/or heavy literature/screen attention).
    Nodes missing every bias feature fall back to the median score.
    """
    nodes = list(G.nodes())
    feats = table.reindex(nodes)
    cols = [c for c in cfg.bias_features if c in feats.columns]
    if not cols:
        return np.full(len(nodes), 0.5, dtype=float)
    ranks = feats[cols].rank(pct=True)          # per-feature percentile in (0,1]
    b = ranks.mean(axis=1)                       # mean over available features
    fill = b.median() if b.notna().any() else 0.5
    return b.fillna(fill).to_numpy(dtype=float)


def node_keep_probabilities(
    G: nx.Graph,
    table: pd.DataFrame,
    model: DegreeModel | None,
    cfg: config.PruneConfig,
) -> pd.DataFrame:
    """Per-node observed degree, projected degree and keep-probability.

    Two rules, selected by ``cfg.keep_mode``:

    * ``"projection"`` (default) keeps ``clip(projected / observed)`` so
      over-connected hubs shed edges -- this *de-biases* / flattens the tail.
    * ``"bias_axis"`` sets keep to an increasing function of the bias-feature
      percentile, so edges concentrate on high-attention nodes -- this *induces*
      P. falciparum-like study/transfer bias. No model is required.
    """
    nodes = list(G.nodes())
    observed = np.array([d for _, d in G.degree()], dtype=float)

    if cfg.keep_mode == "bias_axis":
        bias = _bias_axis_scores(G, table, cfg)
        span = cfg.max_node_keep - cfg.min_node_keep
        keep = cfg.min_node_keep + span * np.power(np.clip(bias, 0.0, 1.0),
                                                    cfg.bias_strength)
        return pd.DataFrame(
            {
                "observed_degree": observed,
                "projected_degree": np.full(len(nodes), np.nan),
                "bias_score": bias,
                "node_keep": keep,
            },
            index=pd.Index(nodes, name=config.ID_COLUMN),
        )

    if model is None:
        raise ValueError("keep_mode='projection' requires a fitted model")
    feats = table.reindex(nodes)
    projected = model.predict_degree(feats)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(observed > 0, projected / observed, 1.0)
    keep = np.clip(ratio, cfg.min_node_keep, cfg.max_node_keep)
    return pd.DataFrame(
        {
            "observed_degree": observed,
            "projected_degree": projected,
            "node_keep": keep,
        },
        index=pd.Index(nodes, name=config.ID_COLUMN),
    )


def prune_network(
    G: nx.Graph,
    table: pd.DataFrame,
    model: DegreeModel | None = None,
    cfg: config.PruneConfig | None = None,
) -> PruneResult:
    """Prune ``G`` to ~``keep_fraction`` of its edges, biased by over-study.

    ``table`` must be a feature table (same columns the model was trained on)
    covering the nodes of ``G``. Missing nodes fall back to keep-probability 1.
    """
    cfg = cfg or config.PruneConfig()
    rng = np.random.default_rng(cfg.random_state)

    node_stats = node_keep_probabilities(G, table, model, cfg)
    keep_map = node_stats["node_keep"].to_dict()

    edges = list(G.edges(data=True))
    n_before = len(edges)
    if n_before == 0:
        return PruneResult(
            graph=G.copy(), node_stats=node_stats, alpha=1.0,
            n_edges_before=0, n_edges_after=0,
            keep_fraction_target=cfg.keep_fraction, keep_fraction_actual=1.0,
            params={"edge_combine": cfg.edge_combine},
        )

    base = np.array(
        [_combine(keep_map.get(u, 1.0), keep_map.get(v, 1.0), cfg.edge_combine)
         for u, v, _ in edges],
        dtype=float,
    )
    target_edges = cfg.keep_fraction * n_before

    # Protect a maximum-weight spanning forest so pruning never fragments the
    # graph beyond its original connected components.
    if cfg.preserve_spanning_tree:
        node_index = {n: i for i, n in enumerate(G.nodes())}
        protected = _spanning_forest_mask(edges, base, node_index)
    else:
        protected = np.zeros(n_before, dtype=bool)
    n_protected = int(protected.sum())

    # Solve the global budget over the prunable (non-protected) edges only; the
    # protected forest is always kept and counts against the target.
    prunable = ~protected
    remaining_target = max(0.0, target_edges - n_protected)
    if prunable.any():
        alpha = _solve_alpha(base[prunable], remaining_target)
    else:
        alpha = 1.0
    edge_keep = np.minimum(1.0, alpha * base)
    edge_keep[protected] = 1.0
    draws = rng.random(n_before)
    keep_mask = protected | (draws < edge_keep)

    H = nx.Graph()
    H.graph.update(G.graph)
    H.graph["pruned"] = True
    H.add_nodes_from(G.nodes(data=True))
    for (u, v, d), keep in zip(edges, keep_mask):
        if keep:
            H.add_edge(u, v, **d)

    n_after = H.number_of_edges()
    return PruneResult(
        graph=H,
        node_stats=node_stats,
        alpha=float(alpha),
        n_edges_before=n_before,
        n_edges_after=n_after,
        keep_fraction_target=cfg.keep_fraction,
        keep_fraction_actual=n_after / n_before,
        params={
            "edge_combine": cfg.edge_combine,
            "max_node_keep": cfg.max_node_keep,
            "min_node_keep": cfg.min_node_keep,
            "preserve_spanning_tree": cfg.preserve_spanning_tree,
            "n_protected_edges": n_protected,
            "random_state": cfg.random_state,
        },
    )
