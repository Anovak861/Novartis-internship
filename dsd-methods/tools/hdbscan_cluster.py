#!/usr/bin/env python
"""hdbscan_cluster.py -- Stage 2 of local community detection: HDBSCAN* clustering
of your gene list on its DSD submatrix (no recruitment).

Unlike ``lcd_recruit.py`` (Stage 1) this RECRUITS NOTHING: it takes exactly the
genes you give, computes their pairwise Diffusion State Distance on the frozen
integrated PPI shipped in ``data/generated/ppi_graph.gpickle`` (the full diffusion signatures are
built on the whole component, so "distance" reflects global topology, then the
submatrix over your genes is taken), and partitions just that set into
sub-communities with HDBSCAN*. Genes that never join a dense enough group are
labelled noise (cluster_id = -1).

Feed it the ``_members.txt`` written by ``lcd_recruit.py`` to run the full
recruit -> cluster pipeline, or hand it any gene list of your own.

Examples
--------
    python tools/hdbscan_cluster.py BRCA1 BRCA2 BARD1 TP53 MDM2 ATM CHEK2
    python tools/hdbscan_cluster.py --genes-file module.txt --min-cluster-size 4
    python tools/hdbscan_cluster.py --genes-file m.txt --dsd-method rp --no-single-cluster
    python tools/hdbscan_cluster.py --genes-file results/lcd_runs/brca_members.txt  # Stage 1 -> 2

Output (under --out-dir, default <repo>/results/hdbscan_runs):
  * <name>_clusters.csv  -- one row per gene: node, symbol, cluster_id
  * <name>_report.txt    -- human-readable per-cluster listing
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import _bootstrap  # noqa: F401  (side effects: sys.path)
import numpy as np
import networkx as nx
import pandas as pd

from dsd_methods.network import Network
from dsd_methods.dsd import diffusion_state_distance
from dsd_methods._hdbscan import hdbscan_labels
from dsd_methods.local_community_dsd import _diffusion_graph, _AUTO_RP_THRESHOLD


def _build_parser():
    ap = argparse.ArgumentParser(
        description="HDBSCAN* clustering of a gene list on its DSD submatrix (no recruitment).")
    ap.add_argument("genes", nargs="*",
                    help="genes to cluster: Entrez ids or HUGO symbols")
    ap.add_argument("--genes-file",
                    help="file with one gene per line (# comments and blank lines ignored)")
    ap.add_argument("--weight", default="ppi_overall_score",
                    help="edge-weight attribute for the walk; 'none' = unweighted "
                         "(default: ppi_overall_score)")
    ap.add_argument("--dsd-method", choices=["auto", "exact", "rp"], default="auto",
                    help="DSD computation over the working component "
                         "(default: auto -> rp above %d nodes)" % _AUTO_RP_THRESHOLD)
    ap.add_argument("--dsd-n-components", type=int, default=256,
                    help="embedding width for --dsd-method rp (default: 256)")
    ap.add_argument("--min-cluster-size", type=int, default=5,
                    help="HDBSCAN* minimum cluster size (default: 5)")
    ap.add_argument("--min-samples", type=int, default=None,
                    help="HDBSCAN* core-distance neighbourhood (default: = min-cluster-size)")
    ap.add_argument("--cluster-selection-method", choices=["eom", "leaf"],
                    default="eom", help="HDBSCAN* cluster selection (default: eom)")
    ap.add_argument("--no-single-cluster", dest="allow_single_cluster",
                    action="store_false",
                    help="disallow returning the whole set as ONE cluster")
    ap.set_defaults(allow_single_cluster=True)
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: <repo>/results/hdbscan_runs)")
    ap.add_argument("--name", default=None,
                    help="basename for the output files (default: derived from the genes)")
    return ap


def main(argv=None):
    args = _build_parser().parse_args(argv)

    tokens = _bootstrap.read_gene_tokens(args.genes, args.genes_file)
    if not tokens:
        _build_parser().error("no genes given -- pass them as arguments or via --genes-file")

    weight = None if args.weight.lower() == "none" else args.weight
    out_dir = args.out_dir or os.path.join(_bootstrap.REPO, "results", "hdbscan_runs")
    os.makedirs(out_dir, exist_ok=True)

    net = _bootstrap.load_ppi()
    G = net.nx_graph
    sym = lambda nid: _bootstrap.gene_symbol(G, nid)

    genes, missing = _bootstrap.resolve_genes(G, tokens)
    if missing:
        print(f"warning: {len(missing)} gene(s) not found in the PPI: "
              f"{', '.join(map(str, missing))}", file=sys.stderr)
    if len(genes) < 2:
        raise SystemExit("need at least 2 genes present in the PPI to cluster")

    # Diffusion signatures are only defined within a connected component, so the
    # DSD is computed on the giant component of the diffusion-ready graph and the
    # submatrix over the supplied genes is taken. Genes outside the giant
    # component (isolated / small islands after weight pruning) are dropped.
    H = _diffusion_graph(G, weight)
    giant = max(nx.connected_components(H), key=len)
    Hc = H.subgraph(giant).copy()
    present = [g for g in genes if g in Hc]
    dropped = [g for g in genes if g not in Hc]
    if dropped:
        print(f"warning: {len(dropped)} gene(s) not in the giant diffusion "
              f"component, dropped: {', '.join(sym(g) for g in dropped)}",
              file=sys.stderr)
    if len(present) < 2:
        raise SystemExit("fewer than 2 genes remain in the giant component")

    method = args.dsd_method
    if method == "auto":
        method = "rp" if Hc.number_of_nodes() > _AUTO_RP_THRESHOLD else "exact"
    print(f"{len(present)} gene(s) to cluster; computing {method} DSD on the "
          f"{Hc.number_of_nodes()}-node component (weight={weight}) ...",
          file=sys.stderr)

    t = time.time()
    dsd = diffusion_state_distance(
        Network(nx_graph=Hc), weight=weight, method=method,
        n_components=args.dsd_n_components, random_state=0,
    )
    index = {nd: i for i, nd in enumerate(dsd.nodes)}
    idx = np.array([index[g] for g in present], dtype=int)
    D = np.asarray(dsd.block(idx, idx), dtype=float)
    labels = hdbscan_labels(
        D,
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        cluster_selection_method=args.cluster_selection_method,
        allow_single_cluster=args.allow_single_cluster,
    )
    dt = time.time() - t

    name = args.name or f"hdbscan_{present[0]}_{len(present)}genes"
    df = pd.DataFrame({
        "node": present,
        "symbol": [sym(g) for g in present],
        "cluster_id": [int(x) for x in labels],
    }).sort_values(["cluster_id", "symbol"], ascending=[True, True])

    csv_path = os.path.join(out_dir, f"{name}_clusters.csv")
    report_path = os.path.join(out_dir, f"{name}_report.txt")
    df.to_csv(csv_path, index=False)

    n_clusters = int(labels.max()) + 1 if labels.size and labels.max() >= 0 else 0
    sizes = [int((labels == c).sum()) for c in range(n_clusters)]
    n_noise = int((labels == -1).sum())
    with open(report_path, "w") as fh:
        fh.write("HDBSCAN* clustering on the DSD submatrix (no recruitment)\n")
        fh.write("=" * 60 + "\n")
        fh.write(f"genes given : {len(tokens)}\n")
        fh.write(f"genes used  : {len(present)}   (missing: {len(missing)}, "
                 f"outside giant component: {len(dropped)})\n")
        fh.write(f"params      : weight={weight}, dsd_method={method}, "
                 f"d={args.dsd_n_components}, min_cluster_size={args.min_cluster_size}, "
                 f"min_samples={args.min_samples}, "
                 f"cluster_selection_method={args.cluster_selection_method}, "
                 f"allow_single_cluster={args.allow_single_cluster}\n")
        fh.write(f"clusters    : {n_clusters} (sizes {sizes}); noise: {n_noise}\n")
        fh.write(f"runtime     : {dt:.1f}s\n\n")
        for c in range(n_clusters):
            mem = sorted(sym(g) for g, lab in zip(present, labels) if lab == c)
            fh.write(f"cluster {c}: {len(mem)} genes\n")
            fh.write("   " + ", ".join(mem) + "\n")
        if n_noise:
            noise = sorted(sym(g) for g, lab in zip(present, labels) if lab == -1)
            fh.write(f"\nnoise (unclustered): {n_noise}\n")
            fh.write("   " + ", ".join(noise) + "\n")

    print(f"\nran in {dt:.1f}s")
    print(f"  genes clustered: {len(present)}")
    print(f"  clusters       : {n_clusters} (sizes {sizes}); noise: {n_noise}")
    for c in range(n_clusters):
        mem = sorted(sym(g) for g, lab in zip(present, labels) if lab == c)
        print(f"  cluster {c} ({len(mem)}): " + ", ".join(mem[:20])
              + (" ..." if len(mem) > 20 else ""))
    print("\nwrote:", file=sys.stderr)
    for p in (csv_path, report_path):
        print("  " + os.path.relpath(p, _bootstrap.REPO), file=sys.stderr)


if __name__ == "__main__":
    main()
