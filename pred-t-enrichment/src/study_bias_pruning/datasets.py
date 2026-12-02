"""Build PPI networks from raw STRING / HuRI / BioGRID files.

Every loader returns an undirected :class:`networkx.Graph` whose nodes are
string protein/gene identifiers and whose edges carry a ``weight`` attribute
(and provenance in ``graph.graph``). Loaders raise a clear ``FileNotFoundError``
pointing at ``docs/DATA_SOURCES.md`` when the source file is absent.

ID spaces differ across sources (STRING internal ids, Ensembl gene ids, BioGRID
systematic names). Reconciling them with the feature table is an explicit step —
see :func:`features.assemble_feature_table` and the ``id_map`` hook there.
"""
from __future__ import annotations

import gzip
import os

import networkx as nx
import pandas as pd

from . import config


def _require(path: str, source_key: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing raw file for '{source_key}': {path}\n"
            f"Download it first (see docs/DATA_SOURCES.md)."
        )


def _open_maybe_gzip(path: str):
    """Open plain or .gz text transparently."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "rt")


# --------------------------------------------------------------------------- #
# STRING
# --------------------------------------------------------------------------- #
def load_string(
    path: str | None = None,
    *,
    score_threshold: int = 400,
    strip_taxon_prefix: bool = True,
) -> nx.Graph:
    """Load a STRING ``protein.links`` file.

    Format (space-delimited, header row)::

        protein1 protein2 combined_score

    ``combined_score`` is 0..1000. Edges below ``score_threshold`` are dropped.
    STRING ids look like ``36329.PF3D7_0100100``; with ``strip_taxon_prefix``
    the leading ``<taxon>.`` is removed to ease joins with feature tables.
    """
    path = path or config.raw_path("string_plasmodium")
    _require(path, "string_plasmodium")

    G = nx.Graph()
    G.graph["source"] = "STRING"
    G.graph["score_threshold"] = score_threshold
    with _open_maybe_gzip(path) as fh:
        header = fh.readline()  # skip header
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            a, b, score = parts[0], parts[1], int(parts[2])
            if score < score_threshold:
                continue
            if strip_taxon_prefix:
                a = a.split(".", 1)[-1]
                b = b.split(".", 1)[-1]
            # STRING lists each undirected pair twice; Graph dedups.
            G.add_edge(a, b, weight=score / 1000.0)
    return G


# --------------------------------------------------------------------------- #
# HuRI
# --------------------------------------------------------------------------- #
def load_string_detailed(
    key: str = "string_detailed_plasmodium",
    *,
    path: str | None = None,
    score_threshold: int = 400,
    channels_only: bool = False,
    strip_taxon_prefix: bool = True,
) -> pd.DataFrame:
    """Load a STRING ``protein.links.detailed`` file of per-channel subscores.

    Columns (space-delimited, header row)::

        protein1 protein2 neighborhood fusion cooccurence coexpression
        experimental database textmining combined_score

    Every subscore is 0..1000. Rows with ``combined_score`` below
    ``score_threshold`` are dropped so the frame matches the network actually
    used. ``channels_only`` skips the (memory-heavy) id columns -- use it for
    score-distribution diagnostics on the large human file.
    """
    path = path or config.raw_path(key)
    _require(path, key)
    score_cols = [*config.STRING_CHANNELS, "combined_score"]
    if channels_only:
        dtype = {c: "int16" for c in score_cols}
        df = pd.read_csv(path, sep=" ", usecols=score_cols, dtype=dtype)
    else:
        df = pd.read_csv(path, sep=" ")
        if strip_taxon_prefix:
            df["protein1"] = df["protein1"].str.split(".", n=1).str[-1]
            df["protein2"] = df["protein2"].str.split(".", n=1).str[-1]
    df = df[df["combined_score"] >= score_threshold].reset_index(drop=True)
    return df


def load_string_full(
    key: str = "string_physical_full_plasmodium",
    *,
    path: str | None = None,
    score_threshold: int = 400,
    channels_only: bool = False,
    strip_taxon_prefix: bool = True,
) -> pd.DataFrame:
    """Load a STRING ``protein.physical.links.full`` file of per-channel scores.

    Unlike the ``.detailed`` file, the ``.full`` file keeps the direct evidence
    channels separate from their ``*_transferred`` (interolog / ortholog-
    transferred) twins, e.g.::

        protein1 protein2 homology experiments experiments_transferred
        database database_transferred textmining textmining_transferred
        combined_score

    The exact channel set is read from the file header rather than hard-coded,
    so this also works on the non-physical ``.full`` files. Rows with
    ``combined_score`` below ``score_threshold`` are dropped. ``channels_only``
    skips the id columns for score-distribution diagnostics; keep the ids
    (default) when the edges need to be matched against another network.
    """
    path = path or config.raw_path(key)
    _require(path, key)
    header = list(pd.read_csv(path, sep=" ", nrows=0).columns)
    if channels_only:
        usecols = [c for c in header if c not in ("protein1", "protein2")]
        df = pd.read_csv(
            path, sep=" ", usecols=usecols,
            dtype={c: "int16" for c in usecols},
        )
    else:
        df = pd.read_csv(path, sep=" ")
        if strip_taxon_prefix:
            df["protein1"] = df["protein1"].str.split(".", n=1).str[-1]
            df["protein2"] = df["protein2"].str.split(".", n=1).str[-1]
    df = df[df["combined_score"] >= score_threshold].reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# FlyBi
# --------------------------------------------------------------------------- #
def load_flybi(path: str | None = None) -> nx.Graph:
    """Load the FlyBi systematic Drosophila interactome.

    ``FlyBi_data_20210205.csv`` is a tab-separated table with FlyBase gene ids
    in the ``FBgn1``/``FBgn2`` columns (one interacting pair per row). FlyBi is
    a systematic Y2H screen, so no throughput filtering is needed -- it is used
    as an unbiased target network.
    """
    path = path or config.raw_path("flybi_fly")
    _require(path, "flybi_fly")

    df = pd.read_csv(path, sep="\t", usecols=["FBgn1", "FBgn2"], dtype=str)
    df = df.dropna()
    G = nx.Graph()
    G.graph["source"] = "FlyBi"
    G.add_edges_from((a, b, {"weight": 1.0}) for a, b in df.itertuples(index=False))
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


# --------------------------------------------------------------------------- #
# BioGRID
# --------------------------------------------------------------------------- #
# tab3 columns we rely on (0-based indices are avoided; we key by name).
_BIOGRID_A = "Systematic Name Interactor A"
_BIOGRID_B = "Systematic Name Interactor B"
_BIOGRID_OFFICIAL_A = "Official Symbol Interactor A"
_BIOGRID_OFFICIAL_B = "Official Symbol Interactor B"
_BIOGRID_ENTREZ_A = "Entrez Gene Interactor A"
_BIOGRID_TYPE = "Experimental System Type"
_BIOGRID_THROUGHPUT = "Throughput"
# BioGRID tab3 stores the citation as e.g. "PUBMED:14759368" in this column
_BIOGRID_PUBMED = "Publication Source"
_BIOGRID_SYSTEM = "Experimental System"


def load_biogrid(
    path: str | None = None,
    *,
    high_throughput_only: bool = True,
    physical_only: bool = True,
) -> nx.Graph:
    """Load BioGRID (tab3) filtered to systematic screens.

    "Systematic screens only" is operationalised as
    ``Throughput == 'High Throughput'`` (optionally) and
    ``Experimental System Type == 'physical'`` (optionally). BioGRID marks
    throughput per-record, so high-throughput physical interactions are a
    reasonable proxy for systematic (non study-biased) screens.

    Node ids use the systematic name when present, else the official symbol.
    """
    path = path or config.raw_path("biogrid_plasmodium")
    _require(path, "biogrid_plasmodium")

    df = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    if physical_only and _BIOGRID_TYPE in df.columns:
        df = df[df[_BIOGRID_TYPE].str.lower() == "physical"]
    if high_throughput_only and _BIOGRID_THROUGHPUT in df.columns:
        df = df[df[_BIOGRID_THROUGHPUT].str.contains("High Throughput", na=False)]

    def _pick(row: pd.Series, sys_col: str, off_col: str) -> str | None:
        v = row.get(sys_col)
        if isinstance(v, str) and v and v != "-":
            return v
        v = row.get(off_col)
        if isinstance(v, str) and v and v != "-":
            return v
        return None

    G = nx.Graph()
    G.graph["source"] = "BioGRID"
    G.graph["high_throughput_only"] = high_throughput_only
    G.graph["physical_only"] = physical_only
    for _, row in df.iterrows():
        a = _pick(row, _BIOGRID_A, _BIOGRID_OFFICIAL_A)
        b = _pick(row, _BIOGRID_B, _BIOGRID_OFFICIAL_B)
        if a is None or b is None or a == b:
            continue
        G.add_edge(a, b, weight=1.0)
    return G


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def degree_frame(G: nx.Graph) -> pd.DataFrame:
    """Return a DataFrame of ``protein_id, degree`` for every node."""
    return pd.DataFrame(
        {config.ID_COLUMN: list(G.nodes()),
         config.TARGET_COLUMN: [d for _, d in G.degree()]}
    )


def summarize(G: nx.Graph) -> dict[str, object]:
    """Cheap provenance summary for logging / results manifests."""
    return {
        "source": G.graph.get("source", "?"),
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "density": nx.density(G) if G.number_of_nodes() > 1 else 0.0,
    }
