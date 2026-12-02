"""Assemble the per-protein feature table used to project node degree.

Each raw source has its own small parser that returns a ``pandas.Series`` keyed
by ``protein_id``. :func:`assemble_feature_table` left-joins them onto the node
list of a network, fills sensible defaults, and appends the observed degree as
the supervised target.

Every parser documents the exact file format it expects and raises a clear
``FileNotFoundError`` (via :func:`datasets._require`) when the file is missing,
so real data can be dropped in incrementally.

ID reconciliation: network node ids and feature-source ids often live in
different namespaces. Pass an ``id_map`` (global) and/or ``id_maps`` (per-source)
to :func:`assemble_feature_table` to bridge them. Unmapped / colliding /
off-network ids are dropped AND COUNTED into ``table.attrs['id_reconciliation']``
(see :mod:`idmap`). Build the maps with the loaders in :mod:`idmap`.
"""
from __future__ import annotations

import os

from typing import Mapping

import networkx as nx
import numpy as np
import pandas as pd

from . import config
from . import idmap
from .datasets import _open_maybe_gzip, _require, degree_frame

ID = config.ID_COLUMN


# --------------------------------------------------------------------------- #
# Individual source parsers  (protein_id -> value Series)
# --------------------------------------------------------------------------- #
def parse_orthologs(path: str | None = None) -> pd.Series:
    """``n_ortholog_species`` per protein.

    Expected: a 2-column TSV ``protein_id<TAB>n_ortholog_species`` (header
    optional). Derive it from eggNOG members or OMA groups upstream — see
    :func:`orthologs_from_eggnog_members` for the eggNOG path.
    """
    path = path or config.raw_path("orthologs")
    _require(path, "orthologs")
    df = pd.read_csv(path, sep="\t", dtype={0: str})
    df.columns = [ID, "n_ortholog_species"][: df.shape[1]]
    s = pd.to_numeric(df["n_ortholog_species"], errors="coerce")
    return pd.Series(s.values, index=df[ID].values, name="n_ortholog_species")


def orthologs_from_eggnog_members(path: str, protein_col: int, species_col: int) -> pd.Series:
    """Count distinct species per protein from an eggNOG members table.

    ``path`` is a TSV where each row ties a protein to an orthologous group and
    a species/taxon. ``protein_col`` / ``species_col`` are 0-based column
    indices. Returns ``protein_id -> #distinct species`` over its OGs.
    """
    _require(path, "orthologs")
    counts: dict[str, set] = {}
    with _open_maybe_gzip(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(protein_col, species_col):
                continue
            counts.setdefault(parts[protein_col], set()).add(parts[species_col])
    return pd.Series({p: len(sp) for p, sp in counts.items()}, name="n_ortholog_species")


def parse_studies_as_bait(
    biogrid_path: str | None = None,
    *,
    physical_only: bool = True,
    source_key: str = "biogrid_plasmodium",
    bait_key: str = "systematic",
) -> pd.Series:
    """``n_studies_as_bait``: distinct publications where the protein is bait.

    Uses the BioGRID tab3 file: Interactor A is treated as the bait and we count
    distinct ``Pubmed ID`` per bait protein — the direct "how often was this
    protein pulled on" over-study signal.

    ``bait_key`` selects how the bait is identified:

    * ``"systematic"`` (default) — the *Systematic Name* (falling back to the
      *Official Symbol*). Right for organisms whose node ids are systematic
      names.
    * ``"entrez"`` — the *Entrez Gene Interactor A* NCBI GeneID. Use this when
      the systematic names are a legacy nomenclature (e.g. the P. falciparum
      file uses old PlasmoDB ids) and reconcile with a GeneID -> node id map.
    """
    from . import datasets as _ds

    biogrid_path = biogrid_path or config.raw_path(source_key)
    _require(biogrid_path, source_key)
    df = pd.read_csv(biogrid_path, sep="\t", dtype=str, low_memory=False)
    if physical_only and _ds._BIOGRID_TYPE in df.columns:
        df = df[df[_ds._BIOGRID_TYPE].str.lower() == "physical"]
    if bait_key == "entrez":
        bait = df[_ds._BIOGRID_ENTREZ_A]
    else:
        bait = df[_ds._BIOGRID_A].where(df[_ds._BIOGRID_A].ne("-"), df[_ds._BIOGRID_OFFICIAL_A])
    pub = df[_ds._BIOGRID_PUBMED]
    tmp = pd.DataFrame({ID: bait.values, "pub": pub.values}).dropna()
    tmp = tmp[tmp[ID].ne("-")]
    counts = tmp.groupby(ID)["pub"].nunique()
    counts.name = "n_studies_as_bait"
    return counts


def parse_citations(path: str | None = None, *, taxon: int | None = None) -> pd.Series:
    """``n_citations``: distinct PubMed ids per gene from NCBI gene2pubmed.

    ``gene2pubmed`` format (tab-separated, header line starting with ``#``)::

        #tax_id   GeneID   PubMed_ID

    Optionally restrict to ``taxon``. Returns ``GeneID -> #distinct PMIDs``.
    Map GeneIDs to network ids via ``id_map`` in assembly.
    """
    path = path or config.raw_path("citations")
    _require(path, "citations")
    counts: dict[str, set] = {}
    with _open_maybe_gzip(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            tax, gene, pmid = parts[0], parts[1], parts[2]
            if taxon is not None and tax != str(taxon):
                continue
            counts.setdefault(gene, set()).add(pmid)
    return pd.Series({g: len(p) for g, p in counts.items()}, name="n_citations")


def parse_expression(path: str | None = None) -> pd.DataFrame:
    """``expr_protein`` per protein.

    Expected: a TSV with a ``protein_id`` column plus an ``expr_protein`` column
    (protein abundance from PaxDb). A missing column is filled with NaN and later
    imputed. (An ``expr_mrna`` transcript-abundance source was never located, so
    that feature was dropped from the schema.)
    """
    path = path or config.raw_path("expression")
    _require(path, "expression")
    df = pd.read_csv(path, sep="\t", dtype={ID: str})
    if ID not in df.columns:
        df = df.rename(columns={df.columns[0]: ID})
    out = df.set_index(ID)
    if "expr_protein" not in out.columns:
        out["expr_protein"] = np.nan
    return out[["expr_protein"]]


def parse_pfam(path: str | None = None) -> pd.DataFrame:
    """``has_pfam_domain`` + ``n_domains`` per protein.

    Expected: a TSV ``protein_id<TAB>pfam_accessions`` where ``pfam_accessions``
    is a comma/semicolon-separated list of Pfam ids (e.g. ``PF00069,PF07714``).
    An empty / ``-`` list means no annotated domain.
    """
    path = path or config.raw_path("pfam")
    _require(path, "pfam")
    df = pd.read_csv(path, sep="\t", dtype=str, header=None, names=[ID, "pfam"])

    def _count(v: object) -> int:
        if not isinstance(v, str) or v.strip() in ("", "-"):
            return 0
        return len([t for t in v.replace(";", ",").split(",") if t.strip()])

    n = df["pfam"].map(_count)
    out = pd.DataFrame({
        "has_pfam_domain": (n > 0).astype(int).values,
        "n_domains": n.values,
    }, index=df[ID].values)
    return out


def parse_protein_existence(path: str | None = None) -> pd.Series:
    """``protein_existence`` per protein (UniProt PE level, 1..5).

    Expected: a TSV ``protein_id<TAB>protein_existence`` where the value is the
    integer UniProt protein-existence level (1 = evidence at protein level, ...,
    5 = uncertain); a lower number means stronger experimental evidence.
    """
    path = path or config.raw_path("protein_existence")
    _require(path, "protein_existence")
    df = pd.read_csv(path, sep="\t", dtype={ID: str})
    if ID not in df.columns:
        df = df.rename(columns={df.columns[0]: ID})
    s = pd.to_numeric(df.set_index(ID)["protein_existence"], errors="coerce")
    s.name = "protein_existence"
    return s


def parse_protein_length(path: str | None = None) -> pd.Series:
    """``protein_length`` per protein (UniProt sequence length in residues).

    Expected: a TSV ``protein_id<TAB>protein_length`` where the value is the
    integer amino-acid length of the canonical sequence.
    """
    path = path or config.raw_path("protein_length")
    _require(path, "protein_length")
    df = pd.read_csv(path, sep="\t", dtype={ID: str})
    if ID not in df.columns:
        df = df.rename(columns={df.columns[0]: ID})
    s = pd.to_numeric(df.set_index(ID)["protein_length"], errors="coerce")
    s.name = "protein_length"
    return s


def parse_count_tsv(path: str, name: str) -> pd.Series:
    """Read a pre-mapped ``node_id<TAB>count`` TSV into a named Series.

    Used for target-organism sources that are already keyed by network node id
    (e.g. human ``n_citations`` after Entrez->ENSG reconciliation), so no
    further id mapping is needed at assembly time.
    """
    _require(path, name)
    df = pd.read_csv(path, sep="\t", dtype={ID: str})
    if ID not in df.columns:
        df = df.rename(columns={df.columns[0]: ID})
    value_col = [c for c in df.columns if c != ID][0]
    out = pd.to_numeric(df.set_index(ID)[value_col], errors="coerce")
    out.name = name
    return out


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
# Per-feature default used when a protein is absent from a source. Degree-like
# counts default to 0; expression defaults to NaN and is median-imputed.
_FEATURE_DEFAULTS: dict[str, float] = {
    "n_ortholog_species": 0.0,
    "n_studies_as_bait": 0.0,
    "n_citations": 0.0,
    "expr_protein": np.nan,
    "has_pfam_domain": 0.0,
    "n_domains": 0.0,
    "protein_existence": np.nan,
    "protein_length": np.nan,
}


def _reconcile_index(
    obj: pd.Series | pd.DataFrame,
    id_map: Mapping[str, str] | None,
    network_nodes: set,
    name: str,
) -> tuple[pd.Series | pd.DataFrame, idmap.SourceReconciliation]:
    """Translate a source's index into the network namespace and account for it.

    Drops (and counts) ids that are unmapped, that collide onto an already-used
    network id, or that map to something absent from the network. Returns the
    reconciled object plus a :class:`idmap.SourceReconciliation` tally.
    """
    rec = idmap.SourceReconciliation(source=name, used_id_map=id_map is not None)
    obj = obj[~obj.index.duplicated(keep="first")]
    rec.n_source_ids = int(len(obj.index))

    if id_map is not None:
        mapped = obj.index.map(id_map)          # missing keys -> NaN
        keep = mapped.notna()
        rec.n_unmapped = int((~keep).sum())
        obj = obj[keep]
        obj = obj.copy()
        obj.index = pd.Index(mapped[keep])

    dup = obj.index.duplicated(keep="first")
    rec.n_collision = int(dup.sum())
    obj = obj[~dup]

    in_net = obj.index.isin(network_nodes)
    rec.n_off_network = int((~in_net).sum())
    obj = obj[in_net]

    rec.n_covered_nodes = int(len(obj))
    return obj, rec


def assemble_feature_table(
    G: nx.Graph,
    *,
    sources: Mapping[str, pd.Series | pd.DataFrame] | None = None,
    id_map: Mapping[str, str] | None = None,
    id_maps: Mapping[str, Mapping[str, str]] | None = None,
    impute: bool = True,
) -> pd.DataFrame:
    """Join every feature source onto the node list of ``G`` and append degree.

    ``sources`` maps a feature (or feature-group) name to a Series/DataFrame
    keyed by protein id — typically the output of the ``parse_*`` functions.
    When ``sources`` is ``None`` the caller is expected to have supplied a fully
    materialised table elsewhere.

    ID reconciliation: sources whose ids are in a different namespace than the
    network's nodes are translated with a map. Pass a single ``id_map`` applied
    to every source, and/or ``id_maps`` keyed by source name for per-source maps
    (a per-source entry overrides ``id_map``). Ids that cannot be mapped, that
    collide, or that fall outside the network are dropped and **counted** — the
    tally is stored on ``table.attrs['id_reconciliation']`` (see
    :class:`idmap.ReconciliationReport`).

    Returns a DataFrame indexed by ``protein_id`` with columns
    ``FEATURE_COLUMNS + [degree, log1p_degree]``. Expression columns are
    median-imputed when ``impute`` is set.
    """
    base = degree_frame(G).set_index(ID)
    table = pd.DataFrame(index=base.index)
    network_nodes = set(base.index)

    report = idmap.ReconciliationReport(n_network_nodes=len(base))
    id_maps = dict(id_maps or {})

    provided: dict[str, pd.Series] = {}
    if sources:
        for name, obj in sources.items():
            per_source_map = id_maps.get(name, id_map)
            obj, rec = _reconcile_index(obj, per_source_map, network_nodes, name)
            report.add(rec)
            if isinstance(obj, pd.DataFrame):
                for col in obj.columns:
                    provided[col] = obj[col]
            else:
                provided[obj.name] = obj

    for col in config.FEATURE_COLUMNS:
        if col in provided:
            vals = provided[col].reindex(table.index)
            report.column_coverage[col] = int(vals.notna().sum())
            table[col] = vals
        else:
            report.column_coverage[col] = 0
            table[col] = np.nan
        default = _FEATURE_DEFAULTS[col]
        if not np.isnan(default):
            table[col] = table[col].fillna(default)

    if impute:
        for col in ("expr_protein", "protein_existence", "protein_length"):
            med = table[col].median()
            table[col] = table[col].fillna(0.0 if np.isnan(med) else med)

    table[config.TARGET_COLUMN] = base[config.TARGET_COLUMN]
    table[config.TRAIN_TARGET] = np.log1p(table[config.TARGET_COLUMN].astype(float))
    table.attrs["id_reconciliation"] = report.to_dict()
    return table


def build_real_feature_table(
    G: nx.Graph,
    cfg: config.PipelineConfig,
    *,
    taxon: int,
    id_map: Mapping[str, str] | None = None,
    id_maps: Mapping[str, Mapping[str, str]] | None = None,
    bait_source_key: str | None = None,
    bait_key: str = "systematic",
) -> pd.DataFrame:
    """Convenience: parse every registered raw source and assemble the table.

    Any missing raw file raises ``FileNotFoundError`` naming the source, so you
    can fill sources in one at a time. ``id_map`` / ``id_maps`` are forwarded to
    :func:`assemble_feature_table` for namespace reconciliation; the drop tally
    lands on ``table.attrs['id_reconciliation']``. The source names available
    for per-source ``id_maps`` are: ``orthologs``, ``studies_as_bait``,
    ``citations``, ``expression``, ``pfam``, ``protein_existence``,
    ``protein_length``.
    """
    # Each source is optional at this stage: if its raw file has not been
    # provided yet we skip it (its features fall back to defaults) and record
    # the omission, so real data can be dropped in incrementally.
    def _try(name: str, fn):
        try:
            return fn()
        except FileNotFoundError:
            skipped.append(name)
            return None

    skipped: list[str] = []
    def _citations():
        node_file = config.raw_path("citations_nodes", taxon)
        if os.path.exists(node_file):
            return parse_count_tsv(node_file, "n_citations")
        return parse_citations(taxon=taxon)

    candidates = {
        "orthologs": lambda: parse_orthologs(config.raw_path("orthologs", taxon)),
        "citations": _citations,
        "expression": lambda: parse_expression(config.raw_path("expression", taxon)),
        "pfam": lambda: parse_pfam(config.raw_path("pfam", taxon)),
        "protein_existence": lambda: parse_protein_existence(
            config.raw_path("protein_existence", taxon)),
        "protein_length": lambda: parse_protein_length(
            config.raw_path("protein_length", taxon)),
    }
    # The bait source is optional: only parse it when a BioGRID key is given
    # (targets with no bait file simply skip the n_studies_as_bait feature).
    if bait_source_key is not None:
        candidates["studies_as_bait"] = lambda: parse_studies_as_bait(
            physical_only=cfg.biogrid_physical_only, source_key=bait_source_key,
            bait_key=bait_key,
        )
    sources = {name: obj for name, fn in candidates.items()
               if (obj := _try(name, fn)) is not None}

    table = assemble_feature_table(
        G, sources=sources, id_map=id_map, id_maps=id_maps
    )
    table.attrs["skipped_sources"] = skipped
    return table
