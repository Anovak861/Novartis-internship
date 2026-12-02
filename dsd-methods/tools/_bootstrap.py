"""Shared path bootstrap + graph helpers for the dsd-methods command-line tools.

Locates the repo root (the folder containing ``src/dsd_methods``), puts ``src``
on ``sys.path`` so ``import dsd_methods`` works when a tool is run straight from a
shell, and provides the two things both tools need: loading the integrated PPI
network (cached) and resolving a user-supplied gene list to node ids.

Import this module *before* importing ``dsd_methods``::

    import _bootstrap            # noqa: F401  (side effects: sys.path)
    from dsd_methods.local_community_dsd import local_community_dsd
"""
from __future__ import annotations

import os
import pickle
import sys
import time


def bootstrap() -> str:
    """Locate the repo root (a parent containing ``src/dsd_methods``), put
    ``src`` on ``sys.path``, and return the repo root path."""
    repo = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        if os.path.isdir(os.path.join(repo, "src", "dsd_methods")):
            break
        repo = os.path.dirname(repo)
    else:  # pragma: no cover - only if the tool is moved outside the repo
        raise RuntimeError(
            "could not locate the repo root (a parent containing "
            "src/dsd_methods) starting from " + __file__
        )
    src = os.path.join(repo, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return repo


REPO = bootstrap()

# Frozen PPI graph shipped in the repo (data/generated). Override with
# $DSD_PPI_CACHE.
DEFAULT_NET_CACHE = os.environ.get(
    "DSD_PPI_CACHE", os.path.join(REPO, "data", "generated", "ppi_graph.gpickle")
)


def load_ppi(cache_path: str = DEFAULT_NET_CACHE, *, verbose: bool = True):
    """Return the integrated PPI as a :class:`dsd_methods.network.Network`.

    Loads the frozen ``networkx`` graph shipped in ``data/generated`` and
    wraps it in the vendored ``Network``.
    """
    from dsd_methods.network import Network

    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"frozen PPI graph not found at {cache_path}. Provide the frozen "
            "PPI graph at this path (data/generated/ppi_graph.gpickle)."
        )
    if verbose:
        print(f"loading frozen PPI graph from {cache_path} ...", file=sys.stderr)
    t = time.time()
    with open(cache_path, "rb") as fh:
        obj = pickle.load(fh)
    G = getattr(obj, "nx_graph", obj)
    if verbose:
        print(f"loaded in {(time.time() - t) / 60:.1f} min "
              f"({G.number_of_nodes()} nodes)", file=sys.stderr)
    return Network(nx_graph=G)


def gene_symbol(G, nid):
    """Human-readable HUGO symbol for a node id (falls back to the id)."""
    return G.nodes.get(nid, {}).get("gene_symbol") or str(nid)


def _symbol_index(G):
    idx: dict = {}
    for nid, data in G.nodes(data=True):
        sym = data.get("gene_symbol")
        if sym:
            idx.setdefault(sym, nid)
            idx.setdefault(sym.upper(), nid)
    return idx


def resolve_genes(G, tokens):
    """Map user tokens to node ids present in ``G``.

    Each token may be a node id (Entrez int or its string form) or a HUGO gene
    symbol (case-insensitive). Returns ``(resolved, missing)`` with ``resolved``
    de-duplicated in first-seen order.
    """
    sym_idx = None
    resolved, missing, seen = [], [], set()
    for tok in tokens:
        nid = None
        if tok in G:
            nid = tok
        else:
            try:
                as_int = int(tok)
            except (TypeError, ValueError):
                as_int = None
            if as_int is not None and as_int in G:
                nid = as_int
            else:
                if sym_idx is None:
                    sym_idx = _symbol_index(G)
                nid = sym_idx.get(tok) or sym_idx.get(str(tok).upper())
        if nid is None:
            missing.append(tok)
        elif nid not in seen:
            seen.add(nid)
            resolved.append(nid)
    return resolved, missing


def read_gene_tokens(positional, genes_file):
    """Collect gene tokens from CLI positionals and/or a file.

    File format: one gene per line; blank lines and ``#`` comments ignored;
    commas / whitespace within a line are also treated as separators.
    """
    tokens = list(positional or [])
    if genes_file:
        with open(genes_file) as fh:
            for line in fh:
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                tokens.extend(t for t in line.replace(",", " ").split() if t)
    return tokens
