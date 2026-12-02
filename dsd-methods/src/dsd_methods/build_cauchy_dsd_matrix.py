#!/usr/bin/env python
"""Precompute the full pairwise Cauchy-L1 DSD matrix for the integrated PPI.

The Cauchy stable-projection embedding H (n x d) and the resulting pairwise
DSD estimate are **seed/disease-independent** — they depend only on the graph,
the edge weight column, the embedding dimension and the projection seed. So this
is a one-time batch job: build H once, materialise the dense n x n matrix to a
float32 memmap, and every downstream ``recruit`` call becomes pure indexing.

Distance estimator (Indyk 2006 median trick): with R ~ i.i.d. standard Cauchy,
each coordinate of H(u) - H(v) is Cauchy with scale ||He(u) - He(v)||_1 =
DSD(u, v), so MEDIAN(|H(u) - H(v)|) over the d coordinates is a consistent
estimate of the exact (cityblock) DSD. No BLAS shortcut exists, so the matrix is
filled in memory-bounded row/column blocks, parallelised over row blocks.

Outputs (in --out-dir):
  cauchy_dsd_d{dim}_{weight}.npy        float32 (n, n) memmap  (np.load(mmap_mode='r'))
  cauchy_dsd_d{dim}_{weight}.nodes.pkl  ordered node-id list (row/col index -> node)
  cauchy_dsd_d{dim}_{weight}.meta.json  provenance (n, d, weight, seed, timing)
  cauchy_H_d{dim}_{weight}.npy          the embedding H (n, d), reused on rerun

Typical run (32-core node, d=1024):  ~10-15 min wall, ~3.5 GB on disk.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from functools import partial
import multiprocessing as mp

import numpy as np

# persistent artifacts (matrix + embedding cache) live inside the repo,
# next to this script, so they survive across nodes/reboots (unlike /tmp).
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_DIR = os.path.join(_SCRIPT_DIR, "dsd_cache")


# --------------------------------------------------------------------------- #
# embedding
# --------------------------------------------------------------------------- #
def build_cauchy_embedding(work_G, weight, *, n_components, random_state, max_steps):
    """H = sum_i (P^i - W) R with R i.i.d. standard Cauchy (no 1/sqrt(d) scaling).

    Mirrors the library rp power iteration but with a heavy-tailed Cauchy
    projection so that MEDIAN(|dH|) over coordinates estimates the L1 DSD.
    Node order matches ``list(work_G.nodes())``.
    """
    from dsd_methods.dsd import _sparse_transition

    nodes_ = list(work_G.nodes())
    n, d = len(nodes_), int(n_components)
    P, degree = _sparse_transition(work_G, nodes_, weight)
    pi = degree / degree.sum()
    rng = np.random.default_rng(random_state)
    R = rng.standard_cauchy(size=(n, d))
    pi_R = pi @ R
    H = np.zeros((n, d))
    cur = R
    for i in range(max_steps + 1):
        H += cur - pi_R[None, :]
        if i < max_steps:
            cur = P @ cur
    return nodes_, H


def load_working_graph(net_cache, weight, *, verbose=True):
    """Giant component of the self-loop-free, positively-weighted diffusion graph."""
    import networkx as nx
    from dsd_methods.local_community_dsd import _diffusion_graph

    if verbose:
        print(f"[graph] loading frozen PPI graph from {net_cache}")
    with open(net_cache, "rb") as fh:
        obj = pickle.load(fh)
    # Accept either a plain networkx graph (data/generated/ppi_graph.gpickle) or
    # a legacy pickled Network wrapper (obj.nx_graph).
    G = getattr(obj, "nx_graph", obj)
    Hg = _diffusion_graph(G, weight)
    giant = max(nx.connected_components(Hg), key=len)
    subG = Hg.subgraph(giant).copy()
    if verbose:
        print(f"[graph] giant component: {subG.number_of_nodes()} nodes, "
              f"{subG.number_of_edges()} edges")
    return subG


# --------------------------------------------------------------------------- #
# L1 median distance block (float32 + partition, no full sort)
# --------------------------------------------------------------------------- #
def median_block(A, B):
    """MEDIAN(|A[:,None,:] - B[None,:,:]|) over the last axis. A:(R,d) B:(C,d)."""
    diff = np.abs(A[:, None, :] - B[None, :, :])   # (R, C, d)
    d = diff.shape[-1]
    if d % 2 == 1:
        return np.partition(diff, d // 2, axis=-1)[..., d // 2]
    lo, hi = d // 2 - 1, d // 2
    part = np.partition(diff, (lo, hi), axis=-1)
    return 0.5 * (part[..., lo] + part[..., hi])


# worker globals (populated by _init in each forked process)
_EMB = None
_OUT = None
_COL_CHUNK = None
_WORK_DTYPE = None


def _init(emb_path, out_path, col_chunk, work_dtype):
    global _EMB, _OUT, _COL_CHUNK, _WORK_DTYPE
    _EMB = np.load(emb_path, mmap_mode="r")           # (n, d) shared page cache
    _OUT = np.load(out_path, mmap_mode="r+")          # (n, n) memmap, disjoint row writes
    _COL_CHUNK = int(col_chunk)
    _WORK_DTYPE = np.dtype(work_dtype)


def _fill_rows(row_start, row_chunk):
    n = _EMB.shape[0]
    r1 = min(row_start + row_chunk, n)
    A = np.asarray(_EMB[row_start:r1], dtype=_WORK_DTYPE)      # (R, d)
    for c0 in range(0, n, _COL_CHUNK):
        c1 = min(c0 + _COL_CHUNK, n)
        B = np.asarray(_EMB[c0:c1], dtype=_WORK_DTYPE)         # (C, d)
        _OUT[row_start:r1, c0:c1] = median_block(A, B).astype(_OUT.dtype, copy=False)
    return row_start, r1


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim", type=int, default=1024, help="embedding dimension d")
    ap.add_argument("--weight-column", default="ppi_overall_score",
                    help="edge weight attribute (use '' for unweighted)")
    ap.add_argument("--random-state", type=int, default=0)
    ap.add_argument("--cache-dir", default="/tmp/lcd_experiments",
                    help="dir holding ppi_net.pkl and where the embedding is cached")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                    help="output dir for the matrix + embedding cache "
                         f"(default: {DEFAULT_OUT_DIR})")
    ap.add_argument("--n-jobs", type=int, default=os.cpu_count(),
                    help="parallel worker processes (default: all cores)")
    ap.add_argument("--row-chunk", type=int, default=128,
                    help="rows filled per task; memory ~= row*col*d*4*2 bytes/worker")
    ap.add_argument("--col-chunk", type=int, default=256, help="columns per inner block")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"],
                    help="stored matrix dtype")
    ap.add_argument("--work-dtype", default="float32", choices=["float32", "float64"],
                    help="compute dtype for the median (float32 is ~2x faster)")
    ap.add_argument("--limit-rows", type=int, default=None,
                    help="only fill the first N rows (smoke test)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="power-iteration truncation (default: library _RP_MAX_STEPS)")
    args = ap.parse_args()

    weight = args.weight_column or None
    wtag = args.weight_column or "unweighted"
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    net_cache = os.path.join(args.cache_dir, "ppi_net.pkl")

    from dsd_methods.dsd import _RP_MAX_STEPS
    max_steps = args.max_steps if args.max_steps is not None else _RP_MAX_STEPS

    emb_path = os.path.join(out_dir, f"cauchy_H_d{args.dim}_{wtag}.npy")
    mat_path = os.path.join(out_dir, f"cauchy_dsd_d{args.dim}_{wtag}.npy")
    nodes_path = os.path.join(out_dir, f"cauchy_dsd_d{args.dim}_{wtag}.nodes.pkl")
    meta_path = os.path.join(out_dir, f"cauchy_dsd_d{args.dim}_{wtag}.meta.json")

    t_all = time.time()

    # 1) embedding (cached) -------------------------------------------------- #
    if os.path.exists(emb_path) and os.path.exists(nodes_path):
        print(f"[embed] loading cached embedding {emb_path}")
        H = np.load(emb_path)
        with open(nodes_path, "rb") as fh:
            nodes = pickle.load(fh)
    else:
        subG = load_working_graph(net_cache, weight)
        print(f"[embed] building Cauchy embedding d={args.dim} "
              f"(weight={wtag}, seed={args.random_state}, max_steps={max_steps}) ...")
        t = time.time()
        nodes, H = build_cauchy_embedding(subG, weight, n_components=args.dim,
                                          random_state=args.random_state,
                                          max_steps=max_steps)
        H = np.ascontiguousarray(H, dtype=np.float64)
        print(f"[embed] done in {time.time()-t:.0f}s; shape={H.shape}")
        np.save(emb_path, H)
        with open(nodes_path, "wb") as fh:
            pickle.dump(nodes, fh)
        print(f"[embed] cached -> {emb_path}")

    n, d = H.shape
    assert len(nodes) == n

    # 2) allocate the memmap matrix (.npy header so it loads via np.load) ---- #
    mat = np.lib.format.open_memmap(mat_path, mode="w+",
                                    dtype=np.dtype(args.dtype), shape=(n, n))
    del mat  # workers reopen in r+ mode; ensures the header/backing file exists

    n_rows = n if args.limit_rows is None else min(args.limit_rows, n)
    starts = list(range(0, n_rows, args.row_chunk))
    est_gb = n * n * np.dtype(args.dtype).itemsize / 1e9
    print(f"[matrix] filling {n_rows}x{n} into {mat_path} "
          f"({est_gb:.1f} GB {args.dtype}) with {args.n_jobs} workers "
          f"(row_chunk={args.row_chunk}, col_chunk={args.col_chunk}, "
          f"work_dtype={args.work_dtype})")

    t = time.time()
    done_rows = 0
    worker = partial(_fill_rows, row_chunk=args.row_chunk)
    # fork so workers inherit nothing heavy and share the embedding via the
    # OS page cache (memmap); fork happens before any BLAS threads start.
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=args.n_jobs, initializer=_init,
                  initargs=(emb_path, mat_path, args.col_chunk, args.work_dtype)) as pool:
        for k, (r0, r1) in enumerate(pool.imap_unordered(worker, starts), 1):
            done_rows += (r1 - r0)
            if k % max(1, len(starts) // 50) == 0 or k == len(starts):
                el = time.time() - t
                rate = done_rows / el if el else 0.0
                eta = (n_rows - done_rows) / rate if rate else float("nan")
                print(f"[matrix] {done_rows:>7d}/{n_rows} rows "
                      f"({100*done_rows/n_rows:5.1f}%)  {rate:6.0f} rows/s  "
                      f"elapsed {el/60:5.1f}m  eta {eta/60:5.1f}m", flush=True)
    fill_s = time.time() - t
    print(f"[matrix] filled in {fill_s/60:.1f} min")

    # 3) provenance ---------------------------------------------------------- #
    meta = {
        "n_nodes": int(n), "dim": int(d), "weight_column": args.weight_column,
        "random_state": args.random_state, "max_steps": int(max_steps),
        "dtype": args.dtype, "work_dtype": args.work_dtype,
        "estimator": "median(|dH|) over d Cauchy coords (L1 DSD, Indyk 2006)",
        "symmetric": True, "rows_filled": int(n_rows),
        "embed_file": os.path.basename(emb_path),
        "matrix_file": os.path.basename(mat_path),
        "nodes_file": os.path.basename(nodes_path),
        "fill_seconds": round(fill_s, 1),
        "total_seconds": round(time.time() - t_all, 1),
    }
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[done] total {(time.time()-t_all)/60:.1f} min\n"
          f"       matrix -> {mat_path}\n       nodes  -> {nodes_path}\n"
          f"       meta   -> {meta_path}")


if __name__ == "__main__":
    main()
