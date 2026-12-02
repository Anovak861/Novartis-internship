"""DSD-based local community detection.

An alternative to :mod:`kittens.analysis.local_community_adapter` that
recruits community members by *diffusion state distance* rather than a
greedy edge-permutation walk, then partitions the recruited set into
one or more communities with a self-contained HDBSCAN* clusterer.

Pipeline
--------
1. Restrict to the connected component that contains the seeds and
   precompute the full Diffusion State Distance matrix once
   (:func:`kittens.analysis.dsd.diffusion_state_distance`).
2. Bin nodes by degree (rare high-degree nodes are merged so every bin
   has at least ``min_bin_size`` members), mirroring the heat-diffusion
   degree-binning convention.
3. For every seed ``s`` and candidate ``v`` compute an *exact-rank*
   permutation p-value against same-degree-bin nodes::

       p(s, v) = (#{u in bin(s)\\{v, seeds} : DSD(u, v) <= DSD(s, v)} + 1)
                 / (|bin(s)\\{v, seeds}| + 1)

   i.e. "is ``v`` unusually close to ``s`` compared with other nodes of
   the same degree?" (one-sided, left tail, ties counted).
4. Combine each candidate's per-seed p-values with Simes' method. The
   union null ("close to at least one seed's neighbourhood") is the
   right test when seeds span several modules.
5. Control the false-discovery rate across candidates with
   Benjamini-Hochberg (default) or Benjamini-Yekutieli, recruiting every
   candidate whose q-value is at most ``fdr_alpha`` in one batch (no
   iterative seed promotion, which would drift and invalidate the FDR).
6. Cluster seeds + recruited nodes on their DSD submatrix with HDBSCAN*
   (:func:`kittens.analysis.hdbscan._hdbscan.hdbscan_labels`). Points
   that never join a dense enough group become noise, which naturally
   trims Simes' permissiveness.

The result is packaged as a single Overlay so it plugs into the rest of
the Overlay-based ecosystem, matching
:class:`kittens.analysis.local_community_adapter.LocalCommunityResult`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable, Iterable

import networkx as nx
import numpy as np

from ._hdbscan import hdbscan_labels
from .dsd import diffusion_state_distance
from .network import Network
from .overlay import Overlay

# Above this many nodes in the working component, ``dsd_method="auto"``
# switches from the exact dense DSD to the random-projection approximation,
# which avoids the O(n^3) inverse and the O(n^2) distance matrix.
_AUTO_RP_THRESHOLD = 2000


@dataclass
class LocalCommunityDSDResult:
    """Outcome of :func:`local_community_dsd`.

    Attributes
    ----------
    overlay : Overlay
        Node overlay named ``name`` with columns ``seed`` (bool),
        ``candidate_p`` (float, Simes p-value for non-seed candidates),
        ``q_value`` (float, FDR-adjusted), ``recruited`` (bool),
        ``member`` (bool, seed or recruited) and ``cluster_id`` (int,
        ``-1`` marks noise, only set on members).
    clusters : list[set]
        Recovered communities as sets of node ids, ordered by cluster id.
        Noise members are excluded (see :attr:`noise`).
    noise : set
        Member nodes that HDBSCAN* left unclustered.
    recruited : list
        Nodes recruited beyond the seeds, in discovery order.
    seed_missing : list
        Seeds absent from the working component (not in the graph, or in
        a different connected component than the majority of seeds).
    pvalues : dict
        Candidate node id -> combined Simes p-value.
    qvalues : dict
        Candidate node id -> FDR-adjusted q-value.
    params : dict
        Keyword args used at call time (for reproducibility).
    """

    overlay: Overlay
    clusters: list[set]
    noise: set
    recruited: list
    seed_missing: list
    pvalues: dict[Hashable, float]
    qvalues: dict[Hashable, float]
    params: dict[str, Any]


def _degree_bins(degrees: np.ndarray, *, min_bin_size: int) -> np.ndarray:
    """Assign each node a degree-bin id.

    Unique degrees are walked from high to low, accumulating node counts;
    a bin is closed once it holds at least ``min_bin_size`` nodes. This
    merges rare high-degree hubs into shared bins so every bin has enough
    members to support an exact-rank p-value, mirroring the heat-diffusion
    degree-binning convention.
    """
    unique = np.unique(degrees)  # ascending
    bin_of_degree: dict[int, int] = {}
    current = 0
    counter = 0
    for deg in unique[::-1]:  # high degree first
        counter += int((degrees == deg).sum())
        bin_of_degree[int(deg)] = current
        if counter >= min_bin_size:
            current += 1
            counter = 0
    return np.array([bin_of_degree[int(d)] for d in degrees], dtype=int)


def _exact_rank_pvalues(
    dcand: np.ndarray,
    seed_idx: np.ndarray,
    cand_idx: np.ndarray,
    bin_of: np.ndarray,
) -> np.ndarray:
    """Degree-binned exact-rank p-values.

    ``dcand`` is the ``(n_nodes, n_candidates)`` distance block whose rows
    are indexed by full-graph node index and whose columns are the
    candidates in ``cand_idx`` order (i.e. ``dcand[a, j] = DSD(node_a,
    cand_j)``). Passing only this block keeps the caller from ever
    materialising the full ``(n, n)`` matrix.

    Returns an ``(n_seeds, n_candidates)`` array where entry ``(i, j)`` is
    ``p(seed_i, cand_j)``. The null pool for a seed is the other nodes in
    its degree bin, excluding every seed and the candidate under test.
    """
    seed_set = set(seed_idx.tolist())
    n_seeds = seed_idx.size
    n_cand = cand_idx.size
    out = np.ones((n_seeds, n_cand), dtype=float)
    cand_bins = bin_of[cand_idx]

    for i, js in enumerate(seed_idx):
        b = bin_of[js]
        # pool: same-bin nodes that are not seeds
        pool = np.array(
            [u for u in np.where(bin_of == b)[0] if u not in seed_set],
            dtype=int,
        )
        thresh = dcand[js]  # DSD(seed, candidate) per candidate
        in_pool = cand_bins == b  # candidate itself sits in this pool
        if pool.size == 0:
            # no comparison nodes -> no evidence, p = 1
            continue
        # (#pool x #cand) comparison; count pool nodes at least as close
        cmp = dcand[pool] <= thresh[None, :]
        count = cmp.sum(axis=0).astype(float)
        denom = float(pool.size)
        # a candidate in this bin is its own pool member (DSD 0 <= t): drop it
        count = count - in_pool.astype(float)
        denom_v = denom - in_pool.astype(float)
        out[i] = (count + 1.0) / (denom_v + 1.0)
    return out


def _simes(pmatrix: np.ndarray) -> np.ndarray:
    """Column-wise Simes combination.

    ``pmatrix`` is ``(n_seeds, n_candidates)``; returns one combined
    p-value per candidate. Simes tests the union null (close to at least
    one seed neighbourhood).
    """
    m = pmatrix.shape[0]
    if m == 0:
        return np.ones(pmatrix.shape[1])
    ordered = np.sort(pmatrix, axis=0)  # ascending per candidate
    k = np.arange(1, m + 1, dtype=float)[:, None]
    combined = (m / k * ordered).min(axis=0)
    return np.clip(combined, 0.0, 1.0)


def _fdr(pvals: np.ndarray, alpha: float, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg (``"bh"``) or Benjamini-Yekutieli (``"by"``).

    Returns ``(reject, qvalues)`` aligned to the input order. BH assumes
    positive dependence (PRDS); BY is valid under arbitrary dependence at
    the cost of the harmonic penalty.
    """
    m = pvals.size
    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0)
    if method == "none":
        # no multiple-testing correction: recruit on the raw Simes p-value
        # and let the downstream density clustering discard false positives.
        return pvals <= alpha, np.clip(pvals, 0.0, 1.0)
    if method == "by":
        penalty = float(np.sum(1.0 / np.arange(1, m + 1)))
    elif method == "bh":
        penalty = 1.0
    else:
        raise ValueError("fdr_method must be 'bh', 'by' or 'none'")

    order = np.argsort(pvals, kind="stable")
    ranked = pvals[order]
    ranks = np.arange(1, m + 1, dtype=float)
    raw_q = ranked * m * penalty / ranks
    # step-up: enforce monotonicity from the largest rank downwards
    q_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    qvalues = np.empty(m, dtype=float)
    qvalues[order] = q_sorted
    reject = qvalues <= alpha
    return reject, qvalues


def _positive_weight(data: dict, weight: str) -> bool:
    """True when edge ``data`` carries a usable random-walk weight.

    Mirrors :func:`networkx.to_numpy_array` (a missing attribute defaults
    to ``1.0``) but rejects weights that cannot drive a walk -- non-finite
    (NaN / inf) or non-positive -- so the transition matrix never sees a
    row that sums to zero (or negative).
    """
    raw = data.get(weight, 1.0)
    try:
        w = float(raw)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(w)) and w > 0.0


def _diffusion_graph(G: nx.Graph, weight: str | None) -> nx.Graph:
    """Copy ``G`` into a graph suitable for a random-walk transition matrix.

    Self-loops are dropped (they do not move a walker and DSD zeroes the
    diagonal anyway). When a ``weight`` attribute is used, edges whose
    weight is missing-as-invalid, non-finite, or non-positive are dropped
    too: a node whose incident weights sum to zero is structurally
    "connected" yet has transition-degree zero, which is exactly what
    makes :func:`kittens.analysis.dsd.diffusion_state_distance` reject the
    graph. Pruning those edges (and, downstream, any node they leave
    isolated) keeps the component genuinely diffusion-valid.
    """
    H = G.copy()
    H.remove_edges_from(list(nx.selfloop_edges(H)))
    if weight is None:
        return H
    if H.is_multigraph():
        drop = [
            (u, v, k)
            for u, v, k, d in H.edges(keys=True, data=True)
            if not _positive_weight(d, weight)
        ]
    else:
        drop = [
            (u, v)
            for u, v, d in H.edges(data=True)
            if not _positive_weight(d, weight)
        ]
    H.remove_edges_from(drop)
    return H


def _working_component(
    G: nx.Graph, seeds: list, *, weight: str | None = None,
) -> tuple[nx.Graph, list, list]:
    """Return ``(subgraph, present_seeds, seed_missing)``.

    The working subgraph is the single connected component containing the
    seeds, computed on a *diffusion-ready* view of ``G`` (self-loops and
    unusable-weight edges removed via :func:`_diffusion_graph`). This
    guarantees every returned node has a positive transition degree, so
    DSD never rejects the component for isolated nodes. Seeds absent from
    the graph, left isolated after pruning, or in a different component
    from the others are reported as missing.
    """
    present = [s for s in seeds if s in G]
    missing = [s for s in seeds if s not in G]
    if not present:
        return G.subgraph([]).copy(), [], missing

    H = _diffusion_graph(G, weight)
    live_seeds = [s for s in present if H.degree(s) > 0]
    missing += [s for s in present if H.degree(s) == 0]
    if not live_seeds:
        return H.subgraph([]).copy(), [], missing

    components = [c for c in nx.connected_components(H) if len(c) > 1]
    hosting = [c for c in components if any(s in c for s in live_seeds)]
    if len(hosting) != 1:
        raise ValueError(
            "seeds span "
            f"{len(hosting)} connected components; run one component at a "
            "time (DSD is undefined across components)"
        )
    comp = hosting[0]
    kept = [s for s in live_seeds if s in comp]
    missing += [s for s in live_seeds if s not in comp]
    return H.subgraph(comp).copy(), kept, missing


def local_community_dsd(
    network: Network,
    seed_node_ids: Iterable,
    *,
    n_steps: int | None = None,
    weight: str | None = None,
    frontier_hops: int | None = 2,
    min_bin_size: int = 30,
    fdr_alpha: float = 0.05,
    fdr_method: str = "none",
    min_cluster_size: int = 5,
    min_samples: int | None = None,
    cluster_selection_method: str = "eom",
    allow_single_cluster: bool = True,
    dsd_method: str = "auto",
    dsd_n_components: int = 128,
    random_state: int | None = None,
    name: str = "lcd_dsd",
) -> LocalCommunityDSDResult:
    """Recruit and cluster a local community using diffusion state distance.

    Parameters
    ----------
    network : Network
    seed_node_ids : iterable
        Known community members to expand around.
    n_steps : int | None
        Random-walk horizon for DSD. ``None`` (default) uses the
        converged closed form.
    weight : str | None
        Edge attribute for weighted transitions; ``None`` is unweighted.
    frontier_hops : int | None
        Restrict candidates (and thus the multiple-testing family) to
        nodes within this many graph hops of any seed. ``None`` tests
        every node in the component. A local frontier keeps the FDR
        correction from being dominated by distant, irrelevant nodes --
        important because the exact-rank p-value has a discreteness floor
        of ``1 / (bin_size + 1)`` that fights a large testing family.
    min_bin_size : int
        Minimum nodes per degree bin for the exact-rank null.
    fdr_alpha : float
        Target false-discovery rate for recruitment.
    fdr_method : str
        ``"none"`` (default) recruits on the raw Simes p-value with no
        multiple-testing correction, relying on the downstream HDBSCAN*
        density clustering to discard false positives; ``"bh"``
        (Benjamini-Hochberg, assumes PRDS) or ``"by"`` (Benjamini-
        Yekutieli, arbitrary dependence) apply FDR control instead. The
        exact-rank p-value has a discreteness floor of ``1 / (bin_size +
        1)``; under strict FDR this floor limits power once the candidate
        frontier grows, so ``"none"`` with a small ``fdr_alpha`` is
        usually the more useful operating point.
    min_cluster_size, min_samples, cluster_selection_method,
    allow_single_cluster : see
        :func:`kittens.analysis._hdbscan.hdbscan_labels`.
        ``allow_single_cluster`` defaults to ``True`` here because the
        recruited set is already a curated community: when the members
        form one cohesive group we want that single cluster back rather
        than all-noise.
    dsd_method : str
        ``"auto"`` (default) uses the exact dense DSD on small working
        components and switches to the scalable random-projection
        approximation above ``_AUTO_RP_THRESHOLD`` nodes; ``"exact"`` or
        ``"rp"`` force one path. The approximation embeds the diffusion
        signature in ``dsd_n_components`` random dimensions and compares
        rows in L2, trading exactness for tractability on large graphs.
    dsd_n_components : int
        Embedding width for the ``"rp"`` path; larger is more accurate but
        slower and uses more memory.
    random_state : int | None
        Seed for the random-projection matrix (reproducibility).
    name : str
        Overlay name.
    """
    if fdr_method not in ("bh", "by", "none"):
        raise ValueError("fdr_method must be 'bh', 'by' or 'none'")

    G = network.nx_graph
    seeds_in = list(dict.fromkeys(seed_node_ids))  # de-dup, keep order
    subG, present_seeds, seed_missing = _working_component(
        G, seeds_in, weight=weight,
    )

    params = {
        "n_steps": n_steps, "weight": weight, "frontier_hops": frontier_hops,
        "min_bin_size": min_bin_size,
        "fdr_alpha": fdr_alpha, "fdr_method": fdr_method,
        "min_cluster_size": min_cluster_size, "min_samples": min_samples,
        "cluster_selection_method": cluster_selection_method,
        "allow_single_cluster": allow_single_cluster,
        "dsd_method": dsd_method, "dsd_n_components": dsd_n_components,
        "random_state": random_state,
    }

    overlay = Overlay(
        name=name,
        node_columns=[
            "seed", "candidate_p", "q_value", "recruited", "member",
            "cluster_id",
        ],
        dtypes={
            "seed": "bool", "candidate_p": "float", "q_value": "float",
            "recruited": "bool", "member": "bool", "cluster_id": "int",
        },
    )

    if not present_seeds:
        overlay.metadata.update({
            "seed_missing": list(seed_missing), "n_recruited": 0,
            "n_clusters": 0,
        })
        overlay.stamp_provenance(
            source="algorithm", widget="local_community_dsd", params=params,
        )
        network.attach(overlay)
        return LocalCommunityDSDResult(
            overlay=overlay, clusters=[], noise=set(), recruited=[],
            seed_missing=list(seed_missing), pvalues={}, qvalues={},
            params=params,
        )

    # 1. Diffusion state distance over the working component.
    if dsd_method == "auto":
        method = "rp" if subG.number_of_nodes() > _AUTO_RP_THRESHOLD else "exact"
    else:
        method = dsd_method
    dsd = diffusion_state_distance(
        Network(nx_graph=subG),
        n_steps=n_steps,
        weight=weight,
        method=method,
        n_components=dsd_n_components,
        random_state=random_state,
    )
    nodes = list(dsd.nodes)
    index = {node: i for i, node in enumerate(nodes)}

    seed_set = set(present_seeds)
    seed_idx = np.array([index[s] for s in present_seeds], dtype=int)
    if frontier_hops is None:
        frontier = set(nodes)
    else:
        frontier = set()
        for s in present_seeds:
            frontier.update(
                nx.single_source_shortest_path_length(
                    subG, s, cutoff=frontier_hops
                )
            )
    cand_nodes = [nd for nd in nodes if nd in frontier and nd not in seed_set]
    cand_idx = np.array([index[nd] for nd in cand_nodes], dtype=int)

    pvalues: dict[Hashable, float] = {}
    qvalues: dict[Hashable, float] = {}
    recruited: list = []

    if cand_idx.size:
        # 2. Degree bins over the working component.
        degrees = np.array([subG.degree(nd) for nd in nodes], dtype=int)
        bin_of = _degree_bins(degrees, min_bin_size=min_bin_size)

        # 3-4. Per-seed exact-rank p-values, Simes-combined per candidate.
        # Only the (n_nodes x n_candidates) distance block is needed, so the
        # full (n, n) matrix is never materialised (critical for the
        # embedding-backed approximate DSD on large components).
        dcand = dsd.block(np.arange(len(nodes)), cand_idx)
        pmatrix = _exact_rank_pvalues(dcand, seed_idx, cand_idx, bin_of)
        simes = _simes(pmatrix)

        # 5. FDR control -> batch recruitment.
        reject, qv = _fdr(simes, fdr_alpha, fdr_method)
        for j, nd in enumerate(cand_nodes):
            pvalues[nd] = float(simes[j])
            qvalues[nd] = float(qv[j])
        recruited = [cand_nodes[j] for j in np.where(reject)[0]]

    member_nodes = list(present_seeds) + list(recruited)

    # 6. Cluster seeds + recruited on their DSD submatrix.
    labels = np.full(len(member_nodes), -1, dtype=int)
    if member_nodes:
        member_idx = np.array([index[nd] for nd in member_nodes], dtype=int)
        sub = dsd.block(member_idx, member_idx)
        labels = hdbscan_labels(
            sub,
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_method=cluster_selection_method,
            allow_single_cluster=allow_single_cluster,
        )

    # Assemble overlay + cluster sets.
    n_clusters = int(labels.max()) + 1 if labels.size and labels.max() >= 0 else 0
    clusters: list[set] = [set() for _ in range(n_clusters)]
    noise: set = set()
    recruited_set = set(recruited)
    for nd, lab in zip(member_nodes, labels):
        overlay.set_node(nd, "seed", nd in seed_set)
        overlay.set_node(nd, "recruited", nd in recruited_set)
        overlay.set_node(nd, "member", True)
        overlay.set_node(nd, "cluster_id", int(lab))
        if lab >= 0:
            clusters[lab].add(nd)
        else:
            noise.add(nd)
    for nd in cand_nodes:
        if nd not in recruited_set:
            overlay.set_node(nd, "candidate_p", pvalues.get(nd, 1.0))
            overlay.set_node(nd, "q_value", qvalues.get(nd, 1.0))
    for nd in recruited:
        overlay.set_node(nd, "candidate_p", pvalues.get(nd, 1.0))
        overlay.set_node(nd, "q_value", qvalues.get(nd, 1.0))

    overlay.metadata.update({
        "seed_missing": list(seed_missing),
        "n_recruited": len(recruited),
        "n_clusters": n_clusters,
        "n_noise": len(noise),
    })
    overlay.stamp_provenance(
        source="algorithm", widget="local_community_dsd", params=params,
    )
    network.attach(overlay)

    return LocalCommunityDSDResult(
        overlay=overlay,
        clusters=clusters,
        noise=noise,
        recruited=list(recruited),
        seed_missing=list(seed_missing),
        pvalues=pvalues,
        qvalues=qvalues,
        params=params,
    )


__all__ = ["local_community_dsd", "LocalCommunityDSDResult"]
