"""Self-contained HDBSCAN* clustering on a precomputed distance matrix.

A dependency-light implementation of the HDBSCAN* algorithm
(Campello, Moulavi & Sander, 2013) that operates directly on a dense,
symmetric distance matrix. Only numpy and scipy are required, so it runs
in environments without the ``hdbscan`` or ``scikit-learn`` packages.

The pipeline is the standard one:

1. Core distances -- distance to the ``min_samples``-th nearest neighbour
   (the point itself counts as its own first neighbour, matching the
   reference implementations).
2. Mutual reachability distance
   ``mr(a, b) = max(core(a), core(b), d(a, b))``.
3. Minimum spanning tree of the mutual-reachability graph, converted to a
   single-linkage hierarchy.
4. Condensation of that hierarchy using ``min_cluster_size`` (small
   splits "fall out" as noise rather than forming new clusters).
5. Cluster selection by excess of mass (``"eom"``, the default) or by
   taking every leaf of the condensed tree (``"leaf"``).

Only :func:`hdbscan_labels` is public. It returns a flat integer label
array (``-1`` marks noise), mirroring the ``labels_`` attribute of the
mainstream libraries.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree

__all__ = ["hdbscan_labels"]


def _single_linkage(mst_rows, mst_cols, mst_data, n):
    """Convert MST edges (ascending weight) into a single-linkage tree.

    Returns an ``(n - 1, 4)`` array whose rows are
    ``(left, right, distance, size)`` with point ids ``0..n-1`` and
    internal node ids ``n..2n-2`` (scipy-linkage style ordering).
    """
    order = np.argsort(mst_data, kind="stable")
    parent = list(range(n))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    node_of_root = {i: i for i in range(n)}
    size = {i: 1 for i in range(n)}
    Z = np.empty((n - 1, 4))
    next_id = n
    for out_i, e in enumerate(order):
        u, v, w = int(mst_rows[e]), int(mst_cols[e]), float(mst_data[e])
        ru, rv = find(u), find(v)
        a, b = node_of_root[ru], node_of_root[rv]
        sz = size[a] + size[b]
        Z[out_i] = (a, b, w, sz)
        parent[ru] = rv
        node_of_root[rv] = next_id
        size[next_id] = sz
        next_id += 1
    return Z


def _descendant_points(Z, n, node):
    """All original point ids beneath ``node`` in the single-linkage tree."""
    if node < n:
        return [node]
    out = []
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur < n:
            out.append(cur)
        else:
            left, right = int(Z[cur - n, 0]), int(Z[cur - n, 1])
            stack.append(left)
            stack.append(right)
    return out


def _descendant_nodes(Z, n, node):
    """All node ids (internal and point) beneath and including ``node``."""
    out = []
    stack = [node]
    while stack:
        cur = stack.pop()
        out.append(cur)
        if cur >= n:
            out.append(int(Z[cur - n, 0]))
            out.append(int(Z[cur - n, 1]))
            stack.append(int(Z[cur - n, 0]))
            stack.append(int(Z[cur - n, 1]))
    return out


def _condense_tree(Z, n, min_cluster_size):
    """Condense the single-linkage tree.

    Returns a list of ``(parent_cluster, child, lambda_val, child_size)``
    rows. ``child`` is a point id (``< n``) when a point falls out of a
    cluster, or a condensed-cluster id (``>= n``) when a genuine split
    creates a sub-cluster. Condensed-cluster ids start at ``n`` (root).
    """
    root = 2 * n - 2
    relabel = {root: n}
    next_label = n + 1
    ignore = set()
    rows: list[tuple[int, int, float, int]] = []

    for node in range(root, n - 1, -1):  # parents before children
        if node in ignore or node < n:
            continue
        left, right = int(Z[node - n, 0]), int(Z[node - n, 1])
        dist = Z[node - n, 2]
        lam = np.inf if dist <= 0 else 1.0 / dist
        left_size = int(Z[left - n, 3]) if left >= n else 1
        right_size = int(Z[right - n, 3]) if right >= n else 1

        big_split = left_size >= min_cluster_size and right_size >= min_cluster_size
        if big_split:
            for child, csize in ((left, left_size), (right, right_size)):
                relabel[child] = next_label
                next_label += 1
                rows.append((relabel[node], relabel[child], lam, csize))
        elif left_size < min_cluster_size and right_size < min_cluster_size:
            for child in (left, right):
                for pt in _descendant_points(Z, n, child):
                    rows.append((relabel[node], pt, lam, 1))
                ignore.update(d for d in _descendant_nodes(Z, n, child) if d >= n)
        else:
            big, small = (left, right) if left_size >= min_cluster_size else (right, left)
            relabel[big] = relabel[node]  # cluster continues under same label
            for pt in _descendant_points(Z, n, small):
                rows.append((relabel[node], pt, lam, 1))
            ignore.update(d for d in _descendant_nodes(Z, n, small) if d >= n)
    return rows


def _stability(rows, n, root_dist):
    """Per-cluster stability plus tree bookkeeping.

    Returns ``(stability, child_clusters, parent_cluster, fallout_cluster)``.
    """
    births: dict[int, float] = {}
    if root_dist and root_dist > 0:
        births[n] = 1.0 / root_dist
    else:
        births[n] = 0.0
    for parent, child, lam, _size in rows:
        if child >= n:
            births[child] = lam

    stability: dict[int, float] = {}
    child_clusters: dict[int, list[int]] = {}
    parent_cluster: dict[int, int] = {}
    fallout_cluster: dict[int, int] = {}
    for parent, child, lam, size in rows:
        birth = births.get(parent, 0.0)
        stability[parent] = stability.get(parent, 0.0) + size * (lam - birth)
        child_clusters.setdefault(parent, [])
        if child >= n:
            child_clusters[parent].append(child)
            parent_cluster[child] = parent
        else:
            fallout_cluster[child] = parent
    return stability, child_clusters, parent_cluster, fallout_cluster


def _select_eom(stability, child_clusters, root_label, allow_single_cluster):
    """Excess-of-mass selection; returns the set of selected cluster ids.

    When ``allow_single_cluster`` is false the root cluster is never
    selected (it always propagates to its children), matching the default
    behaviour of the reference HDBSCAN implementation.
    """
    stab = dict(stability)
    selected = {c: True for c in stab}
    for c in sorted(stab, reverse=True):  # leaves (largest id) first
        subs = child_clusters.get(c, [])
        if not subs:
            continue
        sub_stab = sum(stab[s] for s in subs)
        force_propagate = c == root_label and not allow_single_cluster
        if force_propagate or stab[c] < sub_stab:
            stab[c] = sub_stab
            selected[c] = False
        else:
            selected[c] = True
            stack = list(subs)
            while stack:
                d = stack.pop()
                selected[d] = False
                stack.extend(child_clusters.get(d, []))
    if not allow_single_cluster:
        selected[root_label] = False
    return {c for c, keep in selected.items() if keep}


def _select_leaf(stability, child_clusters, root_label, allow_single_cluster):
    """Leaf selection; returns clusters that have no sub-clusters."""
    leaves = {c for c in stability if not child_clusters.get(c)}
    if not allow_single_cluster:
        leaves.discard(root_label)
    return leaves


def hdbscan_labels(
    distance_matrix: np.ndarray,
    *,
    min_cluster_size: int = 5,
    min_samples: int | None = None,
    cluster_selection_method: str = "eom",
    allow_single_cluster: bool = False,
) -> np.ndarray:
    """Cluster a precomputed distance matrix with HDBSCAN*.

    Parameters
    ----------
    distance_matrix : numpy.ndarray
        Dense symmetric ``(n, n)`` distance matrix (zero diagonal).
    min_cluster_size : int
        Smallest number of points that may form a cluster. Splits that
        would create a smaller group instead drop those points to noise.
    min_samples : int | None
        Neighbourhood size for the core-distance estimate. ``None``
        defaults to ``min_cluster_size``. Larger values are more
        conservative (more points labelled noise).
    cluster_selection_method : str
        ``"eom"`` (excess of mass, fewer/larger clusters) or ``"leaf"``
        (every leaf of the condensed tree, more/smaller clusters).

    Returns
    -------
    numpy.ndarray
        Integer labels of length ``n``; ``-1`` marks noise. Non-noise
        labels are contiguous ids ``0..k-1``.
    """
    D = np.asarray(distance_matrix, dtype=float)
    n = D.shape[0]
    if min_cluster_size < 2:
        raise ValueError("min_cluster_size must be >= 2")
    if cluster_selection_method not in ("eom", "leaf"):
        raise ValueError("cluster_selection_method must be 'eom' or 'leaf'")
    if n == 0:
        return np.empty(0, dtype=int)
    if n < min_cluster_size:
        return np.full(n, -1, dtype=int)

    k = min_samples if min_samples is not None else min_cluster_size
    k = max(1, min(k, n))
    core = np.partition(D, k - 1, axis=1)[:, k - 1]

    mr = np.maximum(np.maximum(core[:, None], core[None, :]), D)
    np.fill_diagonal(mr, 0.0)

    mst = minimum_spanning_tree(csr_matrix(mr)).tocoo()
    if mst.nnz < n - 1:
        # Disconnected mutual-reachability graph should not happen for a
        # complete graph, but guard defensively: everything is noise.
        return np.full(n, -1, dtype=int)

    Z = _single_linkage(mst.row, mst.col, mst.data, n)
    root_dist = float(Z[-1, 2])
    rows = _condense_tree(Z, n, min_cluster_size)
    if not rows:
        return np.full(n, -1, dtype=int)

    stability, child_clusters, parent_cluster, fallout_cluster = _stability(
        rows, n, root_dist
    )
    if cluster_selection_method == "eom":
        selected = _select_eom(
            stability, child_clusters, n, allow_single_cluster
        )
    else:
        selected = _select_leaf(
            stability, child_clusters, n, allow_single_cluster
        )

    label_of = {c: i for i, c in enumerate(sorted(selected))}
    labels = np.full(n, -1, dtype=int)
    for pt in range(n):
        c = fallout_cluster.get(pt)
        while c is not None:
            if c in selected:
                labels[pt] = label_of[c]
                break
            c = parent_cluster.get(c)
    return labels
