"""
Permutation-based greedy local community expansion.

Given a seed set ``s0`` and a weighted graph, iteratively expand the
community ``S`` (initialised to ``s0``) by adding the non-member node
whose statistical attraction to the current ``S`` is greatest relative
to a null built from ``B`` random node-orderings.

Attraction of a candidate ``v`` (with ``v not in S``)::

    T(v) = W_S(v) + (alpha - 1) * W_{s0}(v)

where ``W_X(v)`` is the sum of edge weights between ``v`` and every
node in ``X`` (0 when the edge is absent or the chosen attribute is
missing).

For each of ``B`` precomputed permutations ``pi_b`` of the node set
(each truncated to ``max_s`` entries):

* The permuted seed ``s0_b`` is ``pi_b[:|s0|]``.
* ``S_b`` grows in lock-step with the real ``S``: at iteration ``k``
  the next entry ``pi_b[k]`` joins ``S_b``.
* ``T_b(v)`` is computed identically using ``S_b`` and ``s0_b``.

The p-value for a candidate ``u`` is the empirical fraction of
permutations whose ``T_b(u)`` exceeds the real ``T(u)``. At each step
the node with the smallest p-value is added to ``S``; the process
stops when ``|S|`` reaches ``max_s`` or no remaining candidate beats
the p-value cutoff.
"""

from __future__ import annotations

from typing import Iterable

from .logger import logger

import networkx as nx
import numpy as np
import scipy.sparse as sp


def _build_weighted_adj(
    G: nx.Graph,
    edge_weight_attr: str | None,
) -> tuple[sp.csr_matrix, list, dict]:
    """Construct a symmetric CSR weight matrix and the index <-> node maps.

    When ``edge_weight_attr`` is ``None`` every edge contributes weight 1.
    Edges whose attribute is missing or non-numeric are skipped (weight 0),
    matching the spec's "0 if the edge does not exist" convention.
    """
    nodes = list(G.nodes())
    n = len(nodes)
    idx_of = {node: i for i, node in enumerate(nodes)}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for u, v, data in G.edges(data=True):
        if edge_weight_attr is None:
            w = 1.0
        else:
            raw = data.get(edge_weight_attr)
            if raw is None:
                continue
            try:
                w = float(raw)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(w):
                continue
        i, j = idx_of[u], idx_of[v]
        rows.append(i); cols.append(j); vals.append(w)
        if i != j:
            rows.append(j); cols.append(i); vals.append(w)
    W = sp.csr_matrix(
        (vals, (rows, cols)), shape=(n, n), dtype=np.float64
    )
    return W, nodes, idx_of


def _scatter_add_rows(T: np.ndarray, W: sp.csr_matrix, rows: np.ndarray) -> None:
    """In-place ``T += W[rows, :]`` via CSR-aware scatter-add.

    Avoids the ~B*N dense temporary that ``W[rows, :].toarray()`` would
    allocate every iteration.
    """
    slc = W[rows, :]
    counts = np.diff(slc.indptr)
    row_ids = np.repeat(np.arange(len(rows)), counts)
    np.add.at(T, (row_ids, slc.indices), slc.data)


def numeric_edge_attributes(G: nx.Graph, max_edges: int = 200) -> list[str]:
    """Return edge attribute keys whose values look numeric on this graph.

    Samples up to ``max_edges`` edges to keep the cost bounded on large
    graphs. An attribute is considered numeric if every observed sample
    is a finite int / float (booleans are excluded).
    """
    keys: dict[str, bool] = {}
    seen = 0
    for _, _, data in G.edges(data=True):
        for k, v in data.items():
            if isinstance(v, bool):
                ok = False
            elif isinstance(v, (int, float)) and np.isfinite(v):
                ok = True
            else:
                ok = False
            keys[k] = keys.get(k, True) and ok
        seen += 1
        if seen >= max_edges:
            break
    return sorted([k for k, ok in keys.items() if ok])


def run_local_community(
    G: nx.Graph,
    seed_node_ids: Iterable,
    *,
    edge_weight_attr: str | None,
    B: int = 1000,
    alpha: float = 1.0,
    max_s: int = 50,
    p_value_cutoff: float = 0.05,
    random_seed: int | None = None,
) -> dict:
    """Run permutation-based local community expansion.

    Returns
    -------
    dict with keys:
        ``community``  list of node IDs in addition order (seed first,
                       then each newly recruited node);
        ``seed``       seed IDs that were resolved against the graph;
        ``seed_missing`` seed IDs that were not in the graph;
        ``steps``      per-add diagnostics
                       ({step, node, p_value, t, w_s, w_s0});
        ``stopped_because`` ``"max_s"`` / ``"p_cutoff"`` / ``"no_candidates"``.
    """
    if max_s <= 0:
        raise ValueError("max_s must be positive")
    if B < 1:
        raise ValueError("B must be at least 1")
    if not 0.0 <= p_value_cutoff <= 1.0:
        raise ValueError("p_value_cutoff must be in [0, 1]")

    rng = np.random.default_rng(random_seed)
    W, nodes, idx_of = _build_weighted_adj(G, edge_weight_attr)
    n = len(nodes)
    if n == 0:
        raise ValueError("Graph has no nodes")

    # -- Resolve seed indices ------------------------------------------------
    seed_idx: list[int] = []
    seed_missing: list = []
    seen: set[int] = set()
    for sid in seed_node_ids:
        if sid in idx_of:
            i = idx_of[sid]
            if i not in seen:
                seen.add(i)
                seed_idx.append(i)
        else:
            seed_missing.append(sid)
    m = len(seed_idx)
    if m == 0:
        raise ValueError(
            "None of the seed node ids were found in the graph"
        )
    if m >= max_s:
        return {
            "community": [nodes[i] for i in seed_idx],
            "seed": [nodes[i] for i in seed_idx],
            "seed_missing": seed_missing,
            "steps": [],
            "stopped_because": "max_s",
        }

    # -- Precompute permutations (truncated) ---------------------------------
    pi = np.empty((B, max_s), dtype=np.int64)
    for b in range(B):
        pi[b] = rng.permutation(n)[:max_s]

    # -- Real-graph initialisation ------------------------------------------
    s0_ind = np.zeros(n, dtype=np.float64)
    s0_ind[seed_idx] = 1.0
    W_s0 = W @ s0_ind                                 # (N,) constant
    in_S = np.zeros(n, dtype=bool)
    in_S[seed_idx] = True
    T_real_S = W_s0.copy()                            # W_S(v) at S == s0
    T_real = T_real_S + (alpha - 1.0) * W_s0          # what we compare

    # -- Permutation initialisation -----------------------------------------
    # Build per-perm s0 indicators as a (B, N) sparse matrix and multiply
    # by W once to get W_{s0_b}(v) for every b.
    rows = np.repeat(np.arange(B), m)
    cols = pi[:, :m].ravel()
    data = np.ones(B * m, dtype=np.float64)
    S0_perm = sp.csr_matrix(
        (data, (rows, cols)), shape=(B, n), dtype=np.float64
    )
    W_s0_perm = (S0_perm @ W).toarray()               # (B, N) dense
    T_perm = alpha * W_s0_perm                        # initial S_b == s0_b
    del S0_perm, W_s0_perm

    steps: list[dict] = []
    community_order = [nodes[i] for i in seed_idx]
    stopped = "max_s"

    # -- Greedy expansion ---------------------------------------------------
    for k in range(m, max_s):
        # Upper-tail p-value with ``>=`` so candidates whose T equals
        # the bulk of the null (e.g. zero attraction to S) get p = 1
        # instead of p = 0. Without this, every unconnected node would
        # tie for the most-significant slot.
        ge_counts = (T_perm >= T_real[None, :]).sum(axis=0)
        p_values = ge_counts.astype(np.float64) / B
        # Candidates with no edge into S contribute nothing of interest;
        # mask them out alongside existing members so the algorithm
        # doesn't recruit disconnected nodes by tie-breaking on index.
        no_link = T_real_S <= 0.0
        masked = np.where(in_S | no_link, np.inf, p_values)
        u_star = int(np.argmin(masked))
        if not np.isfinite(masked[u_star]):
            stopped = "no_candidates"
            break
        min_p = float(masked[u_star])
        if min_p > p_value_cutoff:
            stopped = "p_cutoff"
            break

        steps.append({
            "step": k - m + 1,
            "node": nodes[u_star],
            "p_value": min_p,
            "t": float(T_real[u_star]),
            "w_s": float(T_real_S[u_star]),
            "w_s0": float(W_s0[u_star]),
        })

        # Add u_star to real S and update T_real / T_real_S
        col = W[:, u_star].toarray().ravel()
        T_real_S += col
        T_real += col
        in_S[u_star] = True
        community_order.append(nodes[u_star])

        # Each permutation also advances: pi[:, k] joins S_b
        _scatter_add_rows(T_perm, W, pi[:, k])

    return {
        "community": community_order,
        "seed": [nodes[i] for i in seed_idx],
        "seed_missing": seed_missing,
        "steps": steps,
        "stopped_because": stopped,
    }
