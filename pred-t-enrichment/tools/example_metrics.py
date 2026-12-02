"""Example metric plugins for ``prune_degradation.py``.

A *metric* is any callable that scores the nodes of a graph. The degradation
pipeline calls it on the full network and on every pruned network and watches how
each node's score drifts. Two signatures are accepted:

    def my_metric(G):            -> dict[node] -> float | pandas.Series
    def my_metric(G, ctx):       -> dict[node] -> float | pandas.Series

``ctx`` carries a small amount of shared state so seed-based metrics stay
consistent across prunings:

    ctx.base_graph   the full (unpruned) giant component
    ctx.core         nodes present in EVERY pruned graph (sorted list)
    ctx.seeds        a fixed random subset of ctx.core (the "known target" set)
    ctx.rng          a numpy Generator for any metric-side randomness

The pipeline discovers metrics either from a module-level ``METRICS`` dict (as
below) or, failing that, from every top-level function named ``metric_*``.

The four metrics here reproduce the per-node target-discovery methods tracked in
notebook 03 section 4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import networkx as nx

from study_bias_pruning.dsd import _sparse_transition

# Cauchy-L1 stable-projection DSD settings (notebook 03 section 4).
DSD_DIM, DSD_STEPS, DSD_RANDOM_STATE = 1024, 60, 0


def metric_dsd_to_seeds(G, ctx):
    """Mean Cauchy-L1 DSD from every node to the seed set (a distance metric).

    Each coordinate of ``He(u) - He(v)`` is Cauchy with scale equal to the exact
    L1 DSD, so the per-coordinate MEDIAN estimates the cityblock DSD (Indyk 2006).
    """
    seeds = [s for s in ctx.seeds if s in G]
    nodes = list(G.nodes())
    n = len(nodes)
    P, degree = _sparse_transition(G, nodes, None)
    pi = degree / degree.sum()
    R = np.random.default_rng(DSD_RANDOM_STATE).standard_cauchy((n, DSD_DIM))
    pi_R = pi @ R
    emb = np.zeros((n, DSD_DIM))
    cur = R
    for i in range(DSD_STEPS + 1):
        emb += cur - pi_R[None, :]
        if i < DSD_STEPS:
            cur = P @ cur
    idx = {nn: i for i, nn in enumerate(nodes)}
    acc = np.zeros(n)
    for s in seeds:
        acc += np.median(np.abs(emb - emb[idx[s]]), axis=1)
    return pd.Series(acc / max(len(seeds), 1), index=nodes)


def metric_heat(G, ctx):
    """Personalized-PageRank "heat" diffused from the seed set."""
    seeds = [s for s in ctx.seeds if s in G]
    pers = {s: 1 for s in seeds} or None
    return pd.Series(nx.pagerank(G, alpha=0.9, personalization=pers))


def metric_pagerank(G, ctx):
    """Global random-walk-with-restart importance (seed-independent)."""
    return pd.Series(nx.pagerank(G, alpha=0.85))


def metric_eigenvector(G, ctx):
    """Eigenvector centrality (spectral importance, seed-independent)."""
    return pd.Series(nx.eigenvector_centrality_numpy(G))


METRICS = {
    "DSD_to_seeds": metric_dsd_to_seeds,
    "heat": metric_heat,
    "pagerank": metric_pagerank,
    "eigenvector": metric_eigenvector,
}
