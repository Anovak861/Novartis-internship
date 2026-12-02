#!/usr/bin/env python
"""lcd_recruit.py -- Stage 1 of local community detection: RECRUIT the
diffusion-nearest neighbours of your seed genes (no clustering).

Give a list of seed genes (Entrez ids or HUGO symbols); the tool loads the
frozen integrated PPI shipped in ``data/generated/ppi_graph.gpickle`` and recruits
the diffusion-nearest neighbours of the seeds with the degree-binned DSD rank
test (Simes-combined, optionally FDR-controlled).

It does NOT cluster. Feed its ``_members.txt`` output into ``hdbscan_cluster.py``
for Stage 2 if you want to split the seeds + recruits into sub-communities:

    python tools/lcd_recruit.py BRCA1 BRCA2 BARD1 --name brca
    python tools/hdbscan_cluster.py --genes-file results/lcd_runs/brca_members.txt

Recruitment can be tightened two ways (combine freely, on top of --fdr-alpha):
  * --max-p P         keep only recruits with candidate p-value <= P
  * --max-recruits N  keep only the N most significant recruits (smallest p)

Examples
--------
    python tools/lcd_recruit.py 672 675 580              # BRCA1/BRCA2/BARD1 by id
    python tools/lcd_recruit.py BRCA1 BRCA2 BARD1        # ... or by symbol
    python tools/lcd_recruit.py --genes-file seeds.txt --frontier-hops 1
    python tools/lcd_recruit.py TP53 MDM2 ATM --max-p 0.01 --max-recruits 50

Outputs (under --out-dir, default <repo>/results/lcd_runs):
  * <name>_members.csv  -- seed + recruit rows: node, symbol, seed, recruited,
    candidate_p, q_value
  * <name>_members.txt  -- one node id per line (seeds + recruits), ready to feed
    to ``hdbscan_cluster.py --genes-file``
  * <name>_report.txt   -- human-readable recruitment summary
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import _bootstrap  # noqa: F401  (side effects: sys.path)
import pandas as pd

from dsd_methods.network import Network  # noqa: F401  (fail fast with a clear error if the SDK is missing)
from dsd_methods.local_community_dsd import local_community_dsd


def _build_parser():
    ap = argparse.ArgumentParser(
        description="Stage 1: recruit the diffusion-nearest neighbours of a seed gene list (no clustering).")
    ap.add_argument("genes", nargs="*",
                    help="seed genes: Entrez ids or HUGO symbols")
    ap.add_argument("--genes-file",
                    help="file with one gene per line (# comments and blank lines ignored)")
    ap.add_argument("--weight", default="ppi_overall_score",
                    help="edge-weight attribute for the walk; 'none' = unweighted "
                         "(default: ppi_overall_score)")
    ap.add_argument("--frontier-hops", type=int, default=1,
                    help="candidate radius around the seeds, in hops (default: 1)")
    ap.add_argument("--dsd-method", choices=["auto", "exact", "rp"], default="rp",
                    help="DSD computation (default: rp, the scalable approximation)")
    ap.add_argument("--dsd-n-components", type=int, default=256,
                    help="embedding width for --dsd-method rp (default: 256)")
    ap.add_argument("--min-bin-size", type=int, default=30,
                    help="minimum degree-bin size for the rank null (default: 30)")
    ap.add_argument("--fdr-method", choices=["none", "bh", "by"], default="none",
                    help="multiple-testing control for recruitment (default: none)")
    ap.add_argument("--fdr-alpha", type=float, default=0.05,
                    help="recruitment threshold on the (adjusted) p-value (default: 0.05)")
    ap.add_argument("--max-p", type=float, default=None,
                    help="extra cutoff: drop recruits whose candidate p-value exceeds this "
                         "(applied after --fdr-alpha; default: no extra cutoff)")
    ap.add_argument("--max-recruits", type=int, default=None,
                    help="extra cutoff: keep only the N most significant recruits "
                         "(smallest candidate p; default: no cap)")
    ap.add_argument("--out-dir", default=None,
                    help="output directory (default: <repo>/results/lcd_runs)")
    ap.add_argument("--name", default=None,
                    help="basename for the output files (default: derived from the seeds)")
    ap.add_argument("--top", type=int, default=15,
                    help="how many recruits to also print to stdout (default: 15)")
    return ap


def main(argv=None):
    args = _build_parser().parse_args(argv)

    tokens = _bootstrap.read_gene_tokens(args.genes, args.genes_file)
    if not tokens:
        _build_parser().error("no genes given -- pass them as arguments or via --genes-file")
    if args.max_recruits is not None and args.max_recruits < 0:
        _build_parser().error("--max-recruits must be >= 0")

    weight = None if args.weight.lower() == "none" else args.weight
    out_dir = args.out_dir or os.path.join(_bootstrap.REPO, "results", "lcd_runs")
    os.makedirs(out_dir, exist_ok=True)

    net = _bootstrap.load_ppi()
    G = net.nx_graph
    sym = lambda nid: _bootstrap.gene_symbol(G, nid)

    seeds, missing = _bootstrap.resolve_genes(G, tokens)
    if missing:
        print(f"warning: {len(missing)} gene(s) not found in the PPI: "
              f"{', '.join(map(str, missing))}", file=sys.stderr)
    if not seeds:
        raise SystemExit("none of the supplied genes are in the PPI network")

    name = args.name or f"lcd_{seeds[0]}_{len(seeds)}seeds"
    print(f"{len(seeds)} seed(s) in graph; recruiting neighbours "
          f"(weight={weight}, frontier_hops={args.frontier_hops}, "
          f"dsd_method={args.dsd_method}, d={args.dsd_n_components}) ...",
          file=sys.stderr)

    t = time.time()
    res = local_community_dsd(
        net, seeds,
        weight=weight,
        frontier_hops=args.frontier_hops,
        min_bin_size=args.min_bin_size,
        fdr_alpha=args.fdr_alpha,
        fdr_method=args.fdr_method,
        dsd_method=args.dsd_method,
        dsd_n_components=args.dsd_n_components,
        name=name,
    )
    dt = time.time() - t

    seed_set = set(seeds)
    missing_set = set(res.seed_missing)
    present_seeds = [s for s in seeds if s not in missing_set]

    # Recruits, most-significant first, with the optional extra cutoffs applied.
    recruited = sorted(res.recruited, key=lambda nd: res.pvalues.get(nd, 1.0))
    if args.max_p is not None:
        recruited = [nd for nd in recruited if res.pvalues.get(nd, 1.0) <= args.max_p]
    if args.max_recruits is not None:
        recruited = recruited[:args.max_recruits]
    rec_set = set(recruited)

    members = list(dict.fromkeys(present_seeds + recruited))
    rows = [{
        "node": nd,
        "symbol": sym(nd),
        "seed": nd in seed_set,
        "recruited": nd in rec_set,
        "candidate_p": res.pvalues.get(nd),
        "q_value": res.qvalues.get(nd),
    } for nd in members]
    df = pd.DataFrame(rows, columns=[
        "node", "symbol", "seed", "recruited", "candidate_p", "q_value"])
    df = df.sort_values(["seed", "candidate_p"],
                        ascending=[False, True], na_position="last")

    csv_path = os.path.join(out_dir, f"{name}_members.csv")
    txt_path = os.path.join(out_dir, f"{name}_members.txt")
    report_path = os.path.join(out_dir, f"{name}_report.txt")
    df.to_csv(csv_path, index=False)
    # Plain node-id list (seeds + recruits) for `hdbscan_cluster.py --genes-file`.
    with open(txt_path, "w") as fh:
        fh.write("# seeds + recruits from lcd_recruit.py "
                 f"({name}); feed to hdbscan_cluster.py --genes-file\n")
        for nd in members:
            fh.write(f"{nd}\n")

    cutoff_desc = []
    if args.max_p is not None:
        cutoff_desc.append(f"max_p={args.max_p}")
    if args.max_recruits is not None:
        cutoff_desc.append(f"max_recruits={args.max_recruits}")
    cutoff_desc = ", ".join(cutoff_desc) or "none"

    with open(report_path, "w") as fh:
        fh.write("Local community detection -- Stage 1: recruitment (no clustering)\n")
        fh.write("=" * 64 + "\n")
        fh.write(f"genes given : {len(tokens)}\n")
        fh.write(f"seeds in PPI: {len(seeds)}   (missing: {len(missing) + len(res.seed_missing)})\n")
        fh.write(f"params      : weight={weight}, frontier_hops={args.frontier_hops}, "
                 f"dsd_method={args.dsd_method}, d={args.dsd_n_components}, "
                 f"min_bin_size={args.min_bin_size}, fdr_method={args.fdr_method}, "
                 f"fdr_alpha={args.fdr_alpha}\n")
        fh.write(f"extra cutoff: {cutoff_desc}\n")
        fh.write(f"recruited   : {len(recruited)}\n")
        fh.write(f"members     : {len(members)} (seeds + recruits)\n")
        fh.write(f"runtime     : {dt:.1f}s\n\n")
        fh.write("recruits (by candidate_p):\n")
        rec_rows = df[df["recruited"]]
        for _, r in rec_rows.iterrows():
            fh.write(f"   {r['symbol']:<16} p={r['candidate_p']:.3g} q={r['q_value']:.3g}\n")
        if not len(rec_rows):
            fh.write("   (none)\n")

    # ---- stdout summary ----
    print(f"\nran in {dt:.1f}s")
    print(f"  seeds in graph : {len(seeds)}")
    print(f"  recruited      : {len(recruited)} (extra cutoff: {cutoff_desc})")
    print(f"  members        : {len(members)} (seeds + recruits)")
    if recruited:
        top = df[df["recruited"]].head(args.top)
        print(f"\ntop {min(args.top, len(top))} recruits (by candidate_p):")
        print(top[["symbol", "candidate_p", "q_value"]].to_string(index=False))
    print("\nwrote:", file=sys.stderr)
    for p in (csv_path, txt_path, report_path):
        print("  " + os.path.relpath(p, _bootstrap.REPO), file=sys.stderr)
    print(f"\nnext: cluster the members with\n"
          f"  python tools/hdbscan_cluster.py --genes-file {os.path.relpath(txt_path, _bootstrap.REPO)}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
