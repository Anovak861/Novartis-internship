"""Diffusion State Distance (DSD) — vendored, dependency-free copy.

This module is a self-contained copy of ``kittens.analysis.dsd`` so the
notebooks in this repo can compute DSD **without installing the full
``kittens`` SDK**. The only external requirements are ``networkx``,
``numpy`` and ``scipy`` (already needed elsewhere in the pipeline). The two
``kittens``-internal dependencies of the original module have been removed:

* ``kittens.logger`` -> the standard-library :mod:`logging`.
* ``kittens.network.Network`` -> :func:`diffusion_state_distance` now accepts
  either a bare :class:`networkx.Graph` or any object exposing an
  ``nx_graph`` attribute (e.g. a kittens ``Network``), so call sites keep
  working either way.

The notebooks only use :func:`_sparse_transition`; the full public API
(:class:`DSDResult`, :func:`diffusion_state_distance`) is kept verbatim so the
module can stand in for the upstream one.

Implements the graph distance metric of Cao et al. (2013), *Going the
Distance for Protein Function Prediction: A New Distance Metric for
Protein Interaction Networks* (PLoS ONE 8(10): e76339,
https://doi.org/10.1371/journal.pone.0076339).

DSD is designed to make finer-grained neighbourhood distinctions than
shortest-path distance in "small-world" PPI networks, where almost all
node pairs are 2-3 hops apart. It is built from a random-walk quantity
``He^k(u)``: the vector whose ``v``-th entry is the expected number of
times a ``k``-step random walk that starts at ``u`` visits ``v``.

Let ``A`` be the (weighted) adjacency matrix with a zero diagonal, ``D``
the diagonal degree matrix, and ``P = D^{-1} A`` the row-stochastic
one-step transition matrix. With ``b_u`` the length-``n`` indicator row
vector for node ``u`` (``P^0 = I``),

    He^k(u) = b_u * sum_{i=0}^{k} P^i,

and the Diffusion State Distance for a fixed walk length ``k`` is the
L1 (cityblock) norm of the difference of the He vectors::

    DSD^k(u, v) = || He^k(u) - He^k(v) ||_1.

The paper proves (Lemmas 2-3) that for a connected graph whose walk is
ergodic, ``He^k`` converges as ``k -> infinity`` and DSD has the
parameter-free closed form::

    DSD(u, v) = || (b_u - b_v) (I - P + W)^{-1} ||_1,

where ``W`` is the constant matrix whose every row is the steady-state
distribution ``pi = d / sum(d)``. This limit form is the one the authors
recommend and use in their experiments; it is the default here
(``n_steps=None``).

The public entry point is :func:`diffusion_state_distance`, which returns
a :class:`DSDResult` bundling the dense distance matrix together with the
node ordering and lookup helpers.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Hashable

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist, pdist, squareform

logger = logging.getLogger(__name__)

__all__ = ["DSDResult", "diffusion_state_distance"]


@dataclass
class DSDResult:
    """Result of a Diffusion State Distance computation.

    Two backing representations are supported:

    * ``matrix`` -- a dense symmetric ``(n, n)`` array of exact pairwise
      DSD values (the ``method="exact"`` path). Row/column ``i``
      corresponds to ``nodes[i]``.
    * ``embedding`` -- an ``(n, d)`` random-projection embedding (the
      ``method="rp"`` path) from which distances are computed lazily as
      Euclidean (``L2``) distances between rows. This never materialises
      the ``(n, n)`` matrix, so it scales to large graphs.

    Exactly one of ``matrix`` / ``embedding`` is populated. All the lookup
    helpers work against whichever backing store is present.

    Attributes
    ----------
    matrix : numpy.ndarray | None
        Dense pairwise DSD matrix, or ``None`` for the embedding path.
    nodes : list
        Node ids in matrix/embedding order.
    params : dict
        Keyword args captured at call time (for provenance).
    embedding : numpy.ndarray | None
        ``(n, d)`` random-projection embedding, or ``None`` for the exact
        path. Distances between rows approximate DSD in ``L2``.
    """

    matrix: np.ndarray | None
    nodes: list[Hashable]
    params: dict[str, Any] = field(default_factory=dict)
    embedding: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.matrix is None and self.embedding is None:
            raise ValueError("DSDResult requires either a matrix or an embedding")
        self._index = {node: i for i, node in enumerate(self.nodes)}

    @property
    def is_approximate(self) -> bool:
        """``True`` when distances are computed lazily from an embedding."""
        return self.matrix is None

    def block(
        self, rows: "np.ndarray | list[int]", cols: "np.ndarray | list[int]"
    ) -> np.ndarray:
        """Return the distance sub-block ``D[rows][:, cols]``.

        Works for both the dense and embedding backing stores without ever
        materialising the full ``(n, n)`` matrix.
        """
        rows = np.asarray(rows, dtype=int)
        cols = np.asarray(cols, dtype=int)
        if self.matrix is not None:
            return self.matrix[np.ix_(rows, cols)]
        return cdist(self.embedding[rows], self.embedding[cols])

    def distance(self, u: Hashable, v: Hashable) -> float:
        """Return ``DSD(u, v)`` for two node ids."""
        try:
            i, j = self._index[u], self._index[v]
        except KeyError as exc:  # pragma: no cover - trivial guard
            raise KeyError(f"node {exc.args[0]!r} not in DSD result") from exc
        if self.matrix is not None:
            return float(self.matrix[i, j])
        return float(np.linalg.norm(self.embedding[i] - self.embedding[j]))

    def row(self, u: Hashable) -> np.ndarray:
        """Return the vector of DSDs from ``u`` to every node (matrix order)."""
        i = self._index[u]
        if self.matrix is not None:
            return self.matrix[i]
        return cdist(self.embedding[i : i + 1], self.embedding)[0]

    def nearest(self, u: Hashable, k: int) -> list[tuple[Hashable, float]]:
        """Return the ``k`` closest nodes to ``u`` (excluding ``u`` itself).

        Sorted by ascending DSD; ties broken by matrix order.
        """
        i = self._index[u]
        dists = self.row(u)
        order = np.argsort(dists, kind="stable")
        out: list[tuple[Hashable, float]] = []
        for j in order:
            if j == i:
                continue
            out.append((self.nodes[j], float(dists[j])))
            if len(out) >= k:
                break
        return out

    def to_dataframe(self):
        """Return the distance matrix as a labelled ``pandas.DataFrame``.

        For the embedding path this materialises the full ``(n, n)``
        distance matrix, so use it only on small graphs.
        """
        import pandas as pd

        matrix = self.matrix
        if matrix is None:
            matrix = cdist(self.embedding, self.embedding)
        return pd.DataFrame(matrix, index=self.nodes, columns=self.nodes)


def _transition_matrix(
    G: nx.Graph, nodes: list[Hashable], weight: str | None
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``(P, degree)`` for ``G`` restricted to ``nodes``.

    Parallel edges (multigraphs) are collapsed by summing their weights;
    self-loops are dropped to match the paper's simple-graph convention.
    """
    A = nx.to_numpy_array(G, nodelist=nodes, weight=weight, dtype=float)
    np.fill_diagonal(A, 0.0)
    degree = A.sum(axis=1)
    if np.any(degree <= 0.0):
        isolated = [nodes[i] for i in np.nonzero(degree <= 0.0)[0]]
        raise ValueError(
            "DSD is undefined for isolated nodes (degree 0); "
            f"found {len(isolated)} (e.g. {isolated[:5]}). Restrict to the "
            "graph's connected component before computing DSD."
        )
    P = A / degree[:, None]
    return P, degree


def _he_finite(P: np.ndarray, n_steps: int) -> np.ndarray:
    """Return ``sum_{i=0}^{n_steps} P^i`` (rows are the He vectors)."""
    n = P.shape[0]
    acc = np.eye(n)
    term = np.eye(n)
    for _ in range(n_steps):
        term = term @ P
        acc += term
    return acc


def _he_converged(P: np.ndarray, degree: np.ndarray) -> np.ndarray:
    """Return the converged He matrix ``(I - P + W)^{-1}``.

    ``W`` is the constant matrix whose rows are the steady-state
    distribution ``pi = degree / sum(degree)``. Because ``(b_u - b_v) W``
    is zero for the row-difference used by DSD, this matrix's rows can be
    L1-compared directly.
    """
    n = P.shape[0]
    pi = degree / degree.sum()
    W = np.tile(pi, (n, 1))
    return np.linalg.inv(np.eye(n) - P + W)


# Default truncation cap for the converged random-projection metric. The
# power series converges geometrically at rate |lambda_2|; this many terms
# is ample for the mixing times seen in PPI-scale connected components.
_RP_MAX_STEPS = 60
_RP_TOL = 1e-6


def _sparse_transition(
    G: nx.Graph, nodes: list[Hashable], weight: str | None
) -> tuple["sparse.csr_matrix", np.ndarray]:
    """Build the sparse row-stochastic transition matrix ``P = D^-1 A``.

    Parallel edges are summed and self-loops dropped, matching
    :func:`_transition_matrix` but without densifying the adjacency.
    """
    A = nx.to_scipy_sparse_array(
        G, nodelist=nodes, weight=weight, format="csr", dtype=float
    )
    A = A.tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    degree = np.asarray(A.sum(axis=1)).ravel()
    if np.any(degree <= 0.0):
        isolated = [nodes[i] for i in np.nonzero(degree <= 0.0)[0]]
        raise ValueError(
            "DSD is undefined for isolated nodes (degree 0); "
            f"found {len(isolated)} (e.g. {isolated[:5]}). Restrict to the "
            "graph's connected component before computing DSD."
        )
    dinv = sparse.diags(1.0 / degree)
    P = (dinv @ A).tocsr()
    return P, degree


def _diffusion_embedding_rp(
    G: nx.Graph,
    nodes: list[Hashable],
    weight: str | None,
    *,
    n_components: int,
    n_steps: int | None,
    random_state: int | None,
) -> np.ndarray:
    """Return an ``(n, d)`` random-projection embedding approximating DSD.

    Instead of forming the dense He matrix and inverting it, this projects
    the diffusion signature onto ``d = n_components`` random directions and
    propagates it with sparse power iteration.

    For a Johnson-Lindenstrauss matrix ``R`` (``n x d``, i.i.d. Gaussian
    scaled by ``1/sqrt(d)``) we accumulate::

        H = sum_{i=0}^{K} (P^i - W) R

    where ``W R = 1 . (pi^T R)`` is the stationary projection subtracted at
    every step to keep the accumulator bounded (it is a per-row constant
    that cancels in row differences, exactly as ``W`` does in the exact
    converged form). Euclidean distances between rows of ``H`` then
    approximate the DSD (in ``L2`` rather than the exact ``L1``).

    ``n_steps`` truncates the series; ``None`` iterates to convergence up
    to :data:`_RP_MAX_STEPS`.
    """
    n = len(nodes)
    d = int(n_components)
    P, degree = _sparse_transition(G, nodes, weight)
    pi = degree / degree.sum()

    rng = np.random.default_rng(random_state)
    R = rng.standard_normal((n, d)) / np.sqrt(d)
    pi_R = pi @ R  # (d,) stationary projection

    max_steps = n_steps if n_steps is not None else _RP_MAX_STEPS
    H = np.zeros((n, d), dtype=float)
    cur = R  # P^0 R
    steps_used = 0
    for i in range(max_steps + 1):
        contrib = cur - pi_R[None, :]
        H += contrib
        steps_used = i
        if n_steps is None and i > 0:
            # converged once P^i R has collapsed onto the stationary term
            if float(np.abs(contrib).max()) < _RP_TOL:
                break
        if i < max_steps:
            cur = P @ cur
    logger.info(
        "diffusion_state_distance[rp]: %d nodes, d=%d, %d power steps",
        n,
        d,
        steps_used,
    )
    return H


def diffusion_state_distance(
    network: "nx.Graph | Any",
    *,
    n_steps: int | None = None,
    weight: str | None = None,
    method: str = "exact",
    n_components: int = 128,
    random_state: int | None = None,
) -> DSDResult:
    """Compute the Diffusion State Distance between every pair of nodes.

    Parameters
    ----------
    network : networkx.Graph | object with an ``nx_graph`` attribute
        Source network. Not mutated. Its graph must be undirected and (for
        the default converged metric) connected. A bare ``networkx.Graph``
        or any object exposing ``nx_graph`` (e.g. a kittens ``Network``) is
        accepted.
    n_steps : int | None
        Random-walk length ``k``. ``None`` (default) computes the
        parameter-free converged metric via the ``(I - P + W)^{-1}``
        closed form, which the paper recommends. A non-negative integer
        computes the fixed-length ``DSD^k`` from ``sum_{i=0}^{k} P^i``;
        the finite form does not require the graph to be connected.
    weight : str | None
        Edge attribute used to weight random-walk transitions. ``None``
        (default) gives every edge weight 1, matching the paper's
        equal-probability walk. Parallel edges in a multigraph are
        collapsed by summing their weights.

    Returns
    -------
    DSDResult
        Dense pairwise distance matrix plus node ordering and lookups.

    Raises
    ------
    ValueError
        If the graph is directed, contains isolated nodes, or (for the
        converged metric) is not connected, or if ``n_steps`` is
        negative.

    Notes
    -----
    The computation is dense: it materialises an ``n x n`` matrix and, for
    the converged metric, inverts it (``O(n^3)`` time, ``O(n^2)`` memory).
    This mirrors the reference tool and is intended for a single network
    or connected component, not the whole interactome at once.
    """
    if n_steps is not None and n_steps < 0:
        raise ValueError(f"n_steps must be non-negative or None; got {n_steps}")
    if method not in ("exact", "rp"):
        raise ValueError(f"method must be 'exact' or 'rp'; got {method!r}")

    G = network.nx_graph if hasattr(network, "nx_graph") else network
    if G.is_directed():
        raise ValueError("DSD is defined only for undirected graphs")

    nodes = list(G.nodes())
    n = len(nodes)
    params = {
        "n_steps": n_steps,
        "weight": weight,
        "method": method,
        "n_components": n_components if method == "rp" else None,
    }
    if n == 0:
        return DSDResult(matrix=np.zeros((0, 0)), nodes=[], params=params)

    if n_steps is None and not nx.is_connected(G):
        raise ValueError(
            "the converged DSD metric requires a connected graph; pass an "
            "integer n_steps for the fixed-length metric, or restrict to a "
            "connected component (e.g. via network.subgraph(...))."
        )

    if method == "rp":
        embedding = _diffusion_embedding_rp(
            G,
            nodes,
            weight,
            n_components=n_components,
            n_steps=n_steps,
            random_state=random_state,
        )
        return DSDResult(matrix=None, nodes=nodes, params=params, embedding=embedding)

    P, degree = _transition_matrix(G, nodes, weight)
    if n_steps is None:
        he = _he_converged(P, degree)
    else:
        he = _he_finite(P, n_steps)

    matrix = squareform(pdist(he, metric="cityblock"))
    logger.info(
        "diffusion_state_distance: %d nodes, %s -> mean DSD %.4g",
        n,
        "converged" if n_steps is None else f"k={n_steps}",
        float(matrix[np.triu_indices(n, k=1)].mean()) if n > 1 else 0.0,
    )
    return DSDResult(matrix=matrix, nodes=nodes, params=params)
