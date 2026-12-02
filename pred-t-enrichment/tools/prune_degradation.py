#!/usr/bin/env python
"""prune_degradation.py -- how do target-discovery metrics degrade as FlyBi is
pruned along the transfer-bias axis?

Standalone version of the notebook-03 section 4 robustness sweep. It always
operates on the **FlyBi** interactome and prunes it two ways, at a series of
removal fractions:

  * **biased** -- remove the edges the Pf-trained transfer model scores lowest
    (``pred_logT``) first, distorting FlyBi TOWARD the ortholog-transfer bias
    that dominates the P. falciparum network;
  * **random** -- remove a uniformly random subset of the same size (control).

For each metric it then measures how far every node's score drifts from its
full-graph value, and writes the three degradation charts and two summary tables.
The Pf network is never pruned -- ``pred_logT`` is the only place it enters, via
the model trained on it (loaded from ``data/generated/interim/flybi_scored.csv``,
produced by notebook 02).

Outputs (in ``--out``):
  * ``degradation_distributions_delta.png`` / ``_pct.png`` -- per-unit change
    distribution at each pruning level (Plot 1);
  * ``degradation_trajectories.png``  -- each unit's path as edges are removed
    (Plot 2);
  * ``degradation_spread.png``        -- spread of change, biased vs random
    (Plot 3);
  * ``degradation_spread.csv`` / ``degradation_pct.csv`` -- the two summary
    tables (standardized SD-unit spread and median |% change|);
  * ``degradation_summary.txt``       -- both tables + the deepest-prune ratios;
  * ``degradation_trajectories.parquet`` (or ``.pkl``) -- the raw per-unit rows.

The four metrics tracked by default (``tools/example_metrics.py``) are the
notebook methods: ``DSD_to_seeds``, ``heat``, ``pagerank``, ``eigenvector``.
Pass ``--metrics your_metrics.py`` to plug in your own instead (see that file's
docstring for the ``fn(G)`` / ``fn(G, ctx)`` contract).

Examples
--------
    # the default FlyBi transfer-bias sweep with the four notebook metrics:
    python tools/prune_degradation.py --out reports/degradation

    # a quick, cheap check (fewer fractions/repeats):
    python tools/prune_degradation.py --fracs 0.0,0.2,0.4 --reps 1 \
        --out reports/degradation_quick

    # your own metric set instead of the built-in four:
    python tools/prune_degradation.py --metrics my_metrics.py --out out/
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import os
import sys
import time

import _bootstrap  # noqa: F401  (side effects: SBP_RAW_DIR + sys.path)
import numpy as np
import pandas as pd
import networkx as nx

import matplotlib
matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt  # noqa: E402


# --------------------------------------------------------------------------- #
# Context passed to metric callables that need shared state (seeds etc.)
# --------------------------------------------------------------------------- #
class Context:
    """Shared state handed to metrics with a two-argument ``fn(G, ctx)`` form."""

    def __init__(self, base_graph, core, seeds, rng):
        self.base_graph = base_graph
        self.core = core
        self.seeds = seeds
        self.rng = rng


def _call_metric(fn, G, ctx):
    """Call ``fn`` with ``(G)`` or ``(G, ctx)`` depending on its arity."""
    try:
        nparams = len(inspect.signature(fn).parameters)
    except (TypeError, ValueError):  # builtins without a signature
        nparams = 1
    return fn(G, ctx) if nparams >= 2 else fn(G)


def _as_series(x):
    return x if isinstance(x, pd.Series) else pd.Series(x)


def _giant(G):
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


# --------------------------------------------------------------------------- #
# Core sweep (mirrors notebook 03 section 4)
# --------------------------------------------------------------------------- #
def prune_graph(H, remove_frac, mode, escore, rng):
    """Remove ``remove_frac`` of edges then return the giant component.

    ``mode="biased"`` drops the lowest-``escore`` edges first; ``mode="random"``
    drops a uniformly random subset of the same size.
    """
    E = list(H.edges())
    k = int(round(remove_frac * len(E)))
    if k == 0:
        return H
    if mode == "biased":
        s = np.array([escore[frozenset(e)] for e in E])
        drop = {frozenset(E[i]) for i in np.argsort(s)[:k]}
    else:
        drop = {frozenset(E[i]) for i in rng.choice(len(E), k, replace=False)}
    K = nx.Graph()
    K.add_nodes_from(H.nodes())
    K.add_edges_from(e for e in E if frozenset(e) not in drop)
    return _giant(K)


def run_degradation(base_graph, metrics, escore, *, fracs=(0.0, 0.1, 0.2, 0.3, 0.4),
                    n_rep=3, random_state=0, seed_k=40, verbose=True):
    """Run the biased-vs-random pruning sweep and return ``(traj_df, ctx)``.

    ``traj_df`` has one row per (node, method, scheme, frac, rep) with columns
    ``delta`` (change standardized to full-graph SD units) and ``pct``
    (percentage change vs the full graph).
    """
    lcc = _giant(base_graph)
    fracs = list(fracs)

    graphs = {("biased", f, 0): prune_graph(lcc, f, "biased", escore, None) for f in fracs}
    for f in fracs:
        for r in range(n_rep):
            graphs[("random", f, r)] = (
                lcc if f == 0.0 else prune_graph(lcc, f, "random", None,
                                                 np.random.default_rng(100 + r)))

    core = set(lcc.nodes())
    for g in graphs.values():
        core &= set(g.nodes())
    core = sorted(core)
    if not core:
        raise SystemExit("no nodes survive every pruning level; lower --fracs or --reps")
    sk = min(seed_k, len(core))
    seeds = list(np.array(core)[np.random.default_rng(7).choice(len(core), sk, replace=False)])
    ctx = Context(lcc, core, seeds, np.random.default_rng(random_state))
    if verbose:
        print("FlyBi giant component: %d nodes / %d edges | persistent CORE: %d | seeds: %d"
              % (lcc.number_of_nodes(), lcc.number_of_edges(), len(core), len(seeds)),
              file=sys.stderr)

    def metrics_on(G):
        return {name: _as_series(_call_metric(fn, G, ctx)) for name, fn in metrics.items()}

    t0 = time.time()
    full = metrics_on(lcc)
    base = {m: full[m].reindex(core) for m in metrics}
    scale = {m: base[m].std() for m in metrics}

    rows = []
    for (mode, f, r), H in graphs.items():
        M = full if f == 0.0 else metrics_on(H)
        for m in metrics:
            cur = M[m].reindex(core)
            dz = (cur - base[m]) / scale[m]
            pc = 100.0 * (cur - base[m]) / base[m].abs()
            for node in core:
                rows.append((node, m, mode, f, r, float(dz[node]), float(pc[node])))
    traj = pd.DataFrame(rows, columns=["node", "method", "scheme", "frac", "rep", "delta", "pct"])
    if verbose:
        print("sweep done in %.0fs; %d rows" % (time.time() - t0, len(traj)), file=sys.stderr)
    return traj, ctx


def summarize(traj):
    """Return ``(spread_df, pct_df)`` -- the two normalized section-4 summaries."""
    spread = (traj.groupby(["method", "scheme", "frac"]).delta.std()
              .rename("spread").reset_index())
    pct_mag = (traj.assign(abs_pct=traj.pct.abs())
               .groupby(["method", "scheme", "frac"]).abs_pct.median()
               .rename("median_abs_pct").reset_index())
    return spread, pct_mag


# --------------------------------------------------------------------------- #
# Plots (Plot 1 / 2 / 3 of notebook 03 section 4)
# --------------------------------------------------------------------------- #
def plot_distributions(traj, methods, fracs, out_dir):
    paths = []
    for value, label, unit, suffix in [
            ("delta", "standardized (SD units)", "d / SD", "delta"),
            ("pct", "percentage change", "% change", "pct")]:
        fig, axes = plt.subplots(len(methods), len(fracs) - 1,
                                 figsize=(16, 2.75 * len(methods)), sharex="row", squeeze=False)
        for i, mth in enumerate(methods):
            sub = traj[traj.method == mth]
            row_rng = tuple(np.percentile(sub[value], [1, 99])) if value == "pct" else None
            for j, f in enumerate(fracs[1:]):
                ax = axes[i, j]
                b = sub[(sub.scheme == "biased") & (sub.frac == f)][value]
                rd = sub[(sub.scheme == "random") & (sub.frac == f)][value]
                rng = row_rng if row_rng is not None else (
                    min(b.min(), rd.min()), max(b.max(), rd.max()))
                ax.hist(rd, bins=40, range=rng, color="0.6", alpha=0.6, density=True, label="random")
                ax.hist(b, bins=40, range=rng, histtype="step", color="crimson", lw=1.5,
                        density=True, label="biased")
                if i == 0:
                    ax.set_title("remove %d%%" % int(f * 100))
                if j == 0:
                    ax.set_ylabel("%s\n(%s)" % (mth, unit), fontsize=9)
        axes[0, -1].legend(fontsize=8)
        fig.suptitle("Per-unit metric change -- %s: biased vs random pruning (density)" % label)
        plt.tight_layout()
        p = os.path.join(out_dir, "degradation_distributions_%s.png" % suffix)
        fig.savefig(p, dpi=110)
        plt.close(fig)
        paths.append(p)
    return paths


def plot_trajectories(traj, methods, fracs, out_dir):
    fig, axes = plt.subplots(len(methods), 2, figsize=(12, 3.1 * len(methods)),
                             sharex=True, sharey="row", squeeze=False)
    for i, mth in enumerate(methods):
        idx_all = traj.loc[traj.method == mth, "node"].unique()
        samp = (idx_all if len(idx_all) <= 120
                else idx_all[np.random.default_rng(1).choice(len(idx_all), 120, replace=False)])
        for j, sch in enumerate(["biased", "random"]):
            ax = axes[i, j]
            piv = (traj.query("method == @mth and scheme == @sch and rep == 0")
                   .pivot_table(index="node", columns="frac", values="delta"))
            for n in samp:
                if n in piv.index:
                    ax.plot(fracs, piv.loc[n, fracs],
                            color="steelblue" if sch == "biased" else "0.5", alpha=0.15, lw=0.6)
            ax.plot(fracs, piv[fracs].median(), color="crimson", lw=2)
            ax.fill_between(fracs, piv[fracs].quantile(.1), piv[fracs].quantile(.9),
                            color="crimson", alpha=0.15)
            ax.axhline(0, color="k", lw=0.5)
            if i == 0:
                ax.set_title(sch)
            if j == 0:
                ax.set_ylabel("%s\n(d / SD)" % mth, fontsize=9)
    axes[-1, 0].set_xlabel("fraction of edges removed")
    axes[-1, 1].set_xlabel("fraction of edges removed")
    fig.suptitle("Per-unit metric trajectories (<=120 sampled units; red = median, band = 10-90%)")
    plt.tight_layout()
    p = os.path.join(out_dir, "degradation_trajectories.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def plot_spread(spread, methods, out_dir):
    fig, axes = plt.subplots(1, len(methods), figsize=(3.7 * len(methods), 4), squeeze=False)
    for ax, mth in zip(axes[0], methods):
        for sch, col in [("biased", "crimson"), ("random", "0.5")]:
            g = spread.query("method == @mth and scheme == @sch")
            ax.plot(g.frac, g.spread, "o-", color=col, label=sch)
        ax.set_title(mth)
        ax.set_xlabel("fraction removed")
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("std of per-unit change (SD units)")
    fig.suptitle("Does bias-aligned pruning move units more than random? (spread of per-unit change)")
    plt.tight_layout()
    p = os.path.join(out_dir, "degradation_spread.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def write_tables(spread, pct_mag, methods, fracs, out_dir):
    order = {m: i for i, m in enumerate(methods)}
    sp = (spread.assign(_o=spread.method.map(order)).sort_values(["_o", "frac"])
          .pivot_table(index=["method", "frac"], columns="scheme", values="spread", sort=False))
    pc = (pct_mag.assign(_o=pct_mag.method.map(order)).sort_values(["_o", "frac"])
          .pivot_table(index=["method", "frac"], columns="scheme", values="median_abs_pct", sort=False))
    sp.to_csv(os.path.join(out_dir, "degradation_spread.csv"))
    pc.to_csv(os.path.join(out_dir, "degradation_pct.csv"))

    f = max(fracs)
    sd = spread.query("frac == @f").pivot_table(index="method", columns="scheme", values="spread")
    sd["ratio"] = sd["biased"] / sd["random"]
    mag = pct_mag.query("frac == @f").pivot_table(index="method", columns="scheme", values="median_abs_pct")
    mag["ratio"] = mag["biased"] / mag["random"]

    txt = os.path.join(out_dir, "degradation_summary.txt")
    with open(txt, "w") as fh:
        fh.write("Degradation of FlyBi node metrics under biased vs random edge pruning\n")
        fh.write("(biased = lowest pred_logT edges removed first; random = matched control)\n\n")
        fh.write("per-node change -- standardized spread (SD units):\n")
        fh.write(sp.round(3).to_string() + "\n\n")
        fh.write("per-node change -- typical magnitude (median |% change|):\n")
        fh.write(pc.round(1).to_string() + "\n\n")
        fh.write("At %d%% of edges removed, biased vs random:\n\n" % int(f * 100))
        fh.write("standardized spread (SD units):\n")
        fh.write(sd.reindex(methods).round(3).to_string() + "\n\n")
        fh.write("typical magnitude (median |% change|):\n")
        fh.write(mag.reindex(methods).round(2).to_string() + "\n")
    return txt, sd.reindex(methods), mag.reindex(methods)


# --------------------------------------------------------------------------- #
# Metric plugin + FlyBi / pred_logT loading
# --------------------------------------------------------------------------- #
def _load_module(path):
    path = os.path.abspath(path)
    spec = importlib.util.spec_from_file_location("_sbp_plugin_%d" % (abs(hash(path)) % 10**8), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_metrics(path):
    """Return an ordered ``{name: callable}`` from a metrics plugin module."""
    mod = _load_module(path)
    if isinstance(getattr(mod, "METRICS", None), dict) and mod.METRICS:
        return dict(mod.METRICS)
    found = {name[len("metric_"):]: obj for name, obj in vars(mod).items()
             if name.startswith("metric_") and callable(obj)}
    if not found:
        raise SystemExit("no metrics found in %s (define a METRICS dict or metric_* functions)" % path)
    return found


def load_flybi(scored_path):
    """Load the FlyBi graph and its per-edge ``pred_logT`` bias axis.

    Returns ``(fly_G, escore)`` where ``escore`` maps ``frozenset((g1, g2))`` to
    the Pf-trained transfer prediction. ``scored_path`` is the CSV written by
    notebook 03 (``data/generated/interim/flybi_scored.csv``: columns
    ``g1, g2, pred_logT``); lower ``pred_logT`` edges are removed first in the
    biased scheme.
    """
    from study_bias_pruning import datasets

    print("loading FlyBi ...", file=sys.stderr)
    fly_G = datasets.load_flybi()

    if not os.path.exists(scored_path):
        raise SystemExit(
            "predicted-transfer scores not found: %s\n"
            "Run notebook 03 (notebooks/03_degradation_dsd_vs_methods.ipynb) once to\n"
            "generate data/generated/interim/flybi_scored.csv, or pass --scored PATH."
            % scored_path)
    print("loading pred_logT from %s ..." % scored_path, file=sys.stderr)
    df = pd.read_csv(scored_path)
    escore = {frozenset((g1, g2)): float(s)
              for g1, g2, s in zip(df.g1, df.g2, df.pred_logT)}

    missing = [e for e in _giant(fly_G).edges() if frozenset(e) not in escore]
    if missing:
        raise SystemExit(
            "%d FlyBi edges have no pred_logT in %s; regenerate it from notebook 03."
            % (len(missing), scored_path))
    return fly_G, escore


def main(argv=None):
    default_metrics = os.path.join(_bootstrap.REPO, "tools", "example_metrics.py")
    default_scored = os.path.join(_bootstrap.REPO, "data", "generated", "interim", "flybi_scored.csv")

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", default=default_metrics,
                    help="Python file defining the metrics (default: tools/example_metrics.py -- "
                         "the four notebook methods)")
    ap.add_argument("--scored", default=default_scored,
                    help="FlyBi pred_logT CSV g1,g2,pred_logT "
                         "(default: data/generated/interim/flybi_scored.csv)")
    ap.add_argument("--fracs", default="0.0,0.1,0.2,0.3,0.4",
                    help="comma-separated edge-removal fractions (default: 0.0,0.1,0.2,0.3,0.4)")
    ap.add_argument("--reps", type=int, default=3, help="random-control repeats (default: 3)")
    ap.add_argument("--seed-k", type=int, default=40,
                    help="size of the seed set for seed-based metrics (default: 40)")
    ap.add_argument("--out", required=True, help="output directory for charts + tables")
    args = ap.parse_args(argv)

    fracs = [float(x) for x in args.fracs.split(",")]
    os.makedirs(args.out, exist_ok=True)

    base, escore = load_flybi(args.scored)
    metrics = load_metrics(args.metrics)
    print("metrics: %s" % ", ".join(metrics), file=sys.stderr)

    traj, ctx = run_degradation(base, metrics, escore, fracs=fracs,
                                n_rep=args.reps, seed_k=args.seed_k)
    methods = list(metrics)
    spread, pct_mag = summarize(traj)

    # raw rows (parquet if available, else pickle)
    try:
        traj.to_parquet(os.path.join(args.out, "degradation_trajectories.parquet"))
    except Exception:
        traj.to_pickle(os.path.join(args.out, "degradation_trajectories.pkl"))

    dist_paths = plot_distributions(traj, methods, fracs, args.out)
    traj_path = plot_trajectories(traj, methods, fracs, args.out)
    spread_path = plot_spread(spread, methods, args.out)
    txt, sd, mag = write_tables(spread, pct_mag, methods, fracs, args.out)

    print("\nAt %d%% of edges removed, biased vs random (SD-unit spread):" % int(max(fracs) * 100))
    print(sd.round(3).to_string())
    print("\nwrote to %s:" % args.out, file=sys.stderr)
    for p in dist_paths + [traj_path, spread_path, txt]:
        print("  " + os.path.relpath(p, _bootstrap.REPO), file=sys.stderr)


if __name__ == "__main__":
    main()
