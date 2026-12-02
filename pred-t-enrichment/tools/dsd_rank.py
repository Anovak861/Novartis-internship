#!/usr/bin/env python
"""dsd_rank.py -- rank a gene's network partners by log-weighted DSD.

Given a *Plasmodium falciparum* gene id, compute the Diffusion State Distance
(DSD) ranking of every other protein to that seed on the full STRING v12
functional network, using the ``1/(-log)`` confidence-weighted edge transform
(the "log adjusted weighted DSD"), for BOTH ranking
methods:

  * ``DSD_to_seed``  -- direct Cauchy-L1 diffusion proximity (nearest first);
  * ``profile_corr`` -- correlation of the full DSD-distance profiles (structural
    / role similarity), the more study-bias-robust ranker.

One plain-text report per method is written under ``reports/`` (or ``--out-dir``),
under ``reports/`` (``dsd_rank_<method>.txt``).

Examples
--------
    python tools/dsd_rank.py UNIPROT_ACC
    python tools/dsd_rank.py STRING_ALIAS --top 20 --out-dir reports
    python tools/dsd_rank.py UNIPROT_ACC --weighting linear

The seed may be given as a STRING/UniProt accession (a network node id, e.g.
a UniProt accession) or as any alias in the STRING alias table (locus, gene name,
GeneID); aliases are resolved to the network node automatically.
"""
from __future__ import annotations

import argparse
import gzip
import os
import sys

import _bootstrap  # noqa: F401  (side effects: SBP_RAW_DIR + sys.path)
import numpy as np
import pandas as pd
import networkx as nx
from scipy.spatial.distance import cdist

from study_bias_pruning import config, datasets
from study_bias_pruning.dsd import _sparse_transition

# Cauchy-L1 random-projection embedding settings -- identical to notebook 04 so
# the output matches reports/nb04_weighting_*.txt exactly.
DIM, STEPS, RANDOM_STATE = 512, 60, 0

_METHOD_LABEL = {
    "profile_corr": "profile_corr (DSD-distance-profile correlation; the more bias-robust ranker)",
    "DSD_to_seed": "DSD_to_seed (exact Cauchy-L1 proximity)",
}


def _giant(G: nx.Graph) -> nx.Graph:
    """Return the largest connected component of ``G`` as a copy."""
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


def build_graph(weighting: str):
    """Return ``(graph, weight_attr, human_label, slug)`` for a weighting scheme.

    Mirrors the four edge-weightings compared in notebook 04 section 1g.
    """
    if weighting == "cutoff400":
        thr = config.PipelineConfig().string_score_threshold
        G = _giant(datasets.load_string(score_threshold=thr))
        return (G, None,
                "STRING confidence %d cutoff, UNWEIGHTED (combined_score >= %d, unit weights)" % (thr, thr),
                "cutoff400_unweighted")

    G = _giant(datasets.load_string(score_threshold=0))
    if weighting == "full":
        return G, None, "all edges (>=150), UNWEIGHTED (unit weights)", "full_unweighted"
    if weighting == "linear":
        return G, "weight", "all edges, LINEAR weight = combined_score / 1000", "linear_weighted"
    if weighting == "log":
        for _u, _v, d in G.edges(data=True):
            d["tweight"] = 1.0 / (-np.log(min(d["weight"], 0.999999)))
        return G, "tweight", "all edges, 1/(-log(combined_score/1000)) weight", "log_weighted"
    raise ValueError("unknown weighting %r" % weighting)


def embed(G: nx.Graph, weight):
    """Cauchy-L1 stable random-projection DSD embedding of ``G`` (nodes, emb)."""
    nodes = list(G.nodes())
    n = len(nodes)
    P, deg = _sparse_transition(G, nodes, weight)
    pi = deg / deg.sum()
    R = np.random.default_rng(RANDOM_STATE).standard_cauchy((n, DIM))
    pi_R = pi @ R
    emb = np.zeros((n, DIM))
    cur = R
    for i in range(STEPS + 1):
        emb += cur - pi_R[None, :]
        if i < STEPS:
            cur = P @ cur
    return nodes, emb


def rank_both(nodes, emb, seed):
    """Return ``{"DSD_to_seed": Series, "profile_corr": Series}`` for ``seed``.

    Both scores are oriented so that a HIGHER value means MORE similar to the
    seed (nearest first), matching the notebook-04 report ordering.
    """
    idx = {x: i for i, x in enumerate(nodes)}
    si = idx[seed]
    to_seed = pd.Series(-np.median(np.abs(emb - emb[si]), axis=1), index=nodes)
    D = cdist(emb, emb, "cityblock")
    Dc = D - D.mean(1, keepdims=True)
    Dn = Dc / (np.linalg.norm(Dc, axis=1, keepdims=True) + 1e-12)
    prof = pd.Series(Dn @ Dn[si], index=nodes)
    return {"DSD_to_seed": to_seed.drop(seed), "profile_corr": prof.drop(seed)}


def load_annotations(nodes_needed):
    """Return ``(locus, product)`` dicts for the accessions in ``nodes_needed``.

    Reads the STRING alias table; locus from ``UniProt_GN_ORFNames`` and product
    from ``KEGG_PRODUCT`` / ``UniProt_DE_SubName_Full`` (first seen wins).
    """
    need = set(nodes_needed)
    locus, desc = {}, {}
    with gzip.open(config.raw_path("string_aliases_plasmodium"), "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            acc = p[0].split(".", 1)[-1]
            if acc not in need:
                continue
            if p[2] == "UniProt_GN_ORFNames":
                locus.setdefault(acc, p[1])
            if p[2] in ("KEGG_PRODUCT", "UniProt_DE_SubName_Full"):
                desc.setdefault(acc, p[1])
    return locus, desc


def resolve_seed(G: nx.Graph, gene: str) -> str:
    """Resolve ``gene`` (accession or any alias) to a node id present in ``G``."""
    if gene in G:
        return gene
    alias2acc = {}
    with gzip.open(config.raw_path("string_aliases_plasmodium"), "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 2:
                continue
            acc = p[0].split(".", 1)[-1]
            if acc not in G:
                continue
            alias2acc.setdefault(p[1], acc)
            alias2acc.setdefault(p[1].upper(), acc)
    hit = alias2acc.get(gene) or alias2acc.get(gene.upper())
    if hit is not None:
        return hit
    raise SystemExit(
        "could not resolve gene id %r to a node in the STRING network. Give a "
        "UniProt accession or a locus / gene name present "
        "in the STRING alias table." % gene
    )


def rank_table(series, locus, desc):
    """Ranked DataFrame (descending score) with locus + product annotation."""
    s = series.sort_values(ascending=False)
    return pd.DataFrame({
        "rank": range(1, len(s) + 1),
        "uniprot": s.index,
        "locus": [locus.get(a, "?") for a in s.index],
        "score": s.values.round(6),
        "product": [desc.get(a, "")[:46] for a in s.index],
    })


def write_report(path, seed, seed_locus, seed_product, method, human_label, table):
    """Write one method's full ranking to ``path`` (nb04_weighting layout)."""
    with open(path, "w") as fh:
        fh.write("Pf DSD target-ranking of %s (%s, %s) -- FULL ranked partner list\n"
                 % (seed, seed_locus, seed_product))
        fh.write("Edge-weighting: %s\n" % human_label)
        fh.write("DSD method: %s\n" % _METHOD_LABEL[method])
        fh.write("Computed by tools/dsd_rank.py with a Cauchy-L1 embedding (dim %d,\n" % DIM)
        fh.write("%d steps, random_state=%d) on the STRING v12 P. falciparum network.\n"
                 % (STEPS, RANDOM_STATE))
        fh.write("\n" + "=" * 108 + "\n")
        fh.write("FULL ranking (%d proteins)\n" % len(table))
        fh.write("=" * 108 + "\n")
        with pd.option_context("display.max_rows", None, "display.width", 200,
                               "display.max_colwidth", 48):
            fh.write(table.to_string(index=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Rank a Pf gene's partners by log-weighted DSD (both DSD methods).")
    ap.add_argument("gene", help="seed gene id: UniProt accession "
                                  "or a STRING alias (PF3D7 locus, gene name)")
    ap.add_argument("--weighting", choices=["log", "linear", "full", "cutoff400"],
                    default="log",
                    help="edge-weighting scheme (default: log = 1/(-log) transform, "
                         "the 'log adjusted weighted DSD')")
    ap.add_argument("--out-dir", default=None,
                    help="output directory for the report files (default: <repo>/reports)")
    ap.add_argument("--top", type=int, default=15,
                    help="how many top partners to also print to stdout (default: 15)")
    args = ap.parse_args(argv)

    out_dir = args.out_dir or os.path.join(_bootstrap.REPO, "reports")
    os.makedirs(out_dir, exist_ok=True)

    print("loading STRING network (weighting=%s) ..." % args.weighting, file=sys.stderr)
    G, weight_attr, human_label, slug = build_graph(args.weighting)
    seed = resolve_seed(G, args.gene)
    print("seed %r -> node %s ; network: %d nodes / %d edges"
          % (args.gene, seed, G.number_of_nodes(), G.number_of_edges()), file=sys.stderr)

    nodes, emb = embed(G, weight_attr)
    ranks = rank_both(nodes, emb, seed)
    locus, desc = load_annotations(set(nodes))
    seed_locus = locus.get(seed, "?")
    seed_product = (desc.get(seed, "") or "?")[:46]

    written = []
    for method in ("profile_corr", "DSD_to_seed"):
        tbl = rank_table(ranks[method], locus, desc)
        path = os.path.join(out_dir, "dsd_rank_%s_%s_%s.txt" % (seed, slug, method))
        write_report(path, seed, seed_locus, seed_product, method, human_label, tbl)
        written.append(path)
        print("\n=== %s -- top %d partners of %s (%s) ==="
              % (method, args.top, seed, seed_locus))
        print(tbl.head(args.top).to_string(index=False))

    print("\nwrote:", file=sys.stderr)
    for p in written:
        print("  " + os.path.relpath(p, _bootstrap.REPO), file=sys.stderr)


if __name__ == "__main__":
    main()
