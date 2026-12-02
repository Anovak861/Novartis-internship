"""ID reconciliation between feature-source namespaces and network node ids.

Feature sources speak different id languages: NCBI ``GeneID`` (gene2pubmed),
UniProt accessions (Pfam/InterPro), STRING locus tags, Ensembl gene ids (HuRI).
Before a source can be joined onto a network we translate its ids into the
network's namespace with an ``id_map`` (``{source_id: network_id}``).

This module builds those maps from the common public mapping files and, just as
importantly, **counts what gets dropped** so coverage is never silent:

* ids in a source that have no entry in the map        -> "unmapped"
* several source ids collapsing to one network id      -> "collision"
* mapped ids that are not nodes of the target network   -> "off_network"

:class:`ReconciliationReport` accumulates these per source and is persisted by
the pipeline (``id_reconciliation.json``).

Map builders here are deliberately small and composable
(:func:`compose` chains e.g. GeneID->UniProt->STRING).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .datasets import _open_maybe_gzip, _require


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
@dataclass
class SourceReconciliation:
    source: str
    n_source_ids: int = 0        # distinct ids seen in the source
    n_unmapped: int = 0          # source ids absent from the id_map (dropped)
    n_collision: int = 0         # rows dropped when >1 source id -> same node
    n_off_network: int = 0       # mapped ids that are not nodes of the network
    n_covered_nodes: int = 0     # network nodes that received a value
    used_id_map: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "used_id_map": self.used_id_map,
            "n_source_ids": self.n_source_ids,
            "n_unmapped_dropped": self.n_unmapped,
            "n_collision_dropped": self.n_collision,
            "n_off_network_dropped": self.n_off_network,
            "n_covered_nodes": self.n_covered_nodes,
        }


@dataclass
class ReconciliationReport:
    """Per-source drop/coverage accounting for one feature-table assembly."""

    n_network_nodes: int = 0
    per_source: list[SourceReconciliation] = field(default_factory=list)
    # per network-feature column: how many nodes ended up with a real value
    column_coverage: dict[str, int] = field(default_factory=dict)

    def add(self, rec: SourceReconciliation) -> None:
        self.per_source.append(rec)

    @property
    def total_unmapped(self) -> int:
        return sum(r.n_unmapped for r in self.per_source)

    @property
    def total_off_network(self) -> int:
        return sum(r.n_off_network for r in self.per_source)

    @property
    def total_collision(self) -> int:
        return sum(r.n_collision for r in self.per_source)

    def to_dict(self) -> dict[str, object]:
        return {
            "n_network_nodes": self.n_network_nodes,
            "totals": {
                "unmapped_dropped": self.total_unmapped,
                "collision_dropped": self.total_collision,
                "off_network_dropped": self.total_off_network,
            },
            "per_source": [r.to_dict() for r in self.per_source],
            "column_coverage": dict(self.column_coverage),
        }

    def summary_line(self) -> str:
        return (
            f"id-reconciliation: {len(self.per_source)} sources | "
            f"unmapped dropped={self.total_unmapped} | "
            f"collisions={self.total_collision} | "
            f"off-network dropped={self.total_off_network}"
        )


# --------------------------------------------------------------------------- #
# Map builders
# --------------------------------------------------------------------------- #
def load_two_column_map(
    path: str,
    *,
    source_col: int = 0,
    target_col: int = 1,
    sep: str = "\t",
    has_header: bool = False,
    comment: str = "#",
) -> dict[str, str]:
    """Generic ``source_id -> network_id`` map from a delimited file.

    Blank targets and lines shorter than the requested columns are skipped.
    The first mapping for a given source id wins.
    """
    _require(path, "id_map")
    out: dict[str, str] = {}
    with _open_maybe_gzip(path) as fh:
        if has_header:
            fh.readline()
        for line in fh:
            if comment and line.startswith(comment):
                continue
            parts = line.rstrip("\n").split(sep)
            if len(parts) <= max(source_col, target_col):
                continue
            src, tgt = parts[source_col].strip(), parts[target_col].strip()
            if not src or not tgt or tgt == "-":
                continue
            out.setdefault(src, tgt)
    return out


def load_uniprot_idmapping_dat(
    path: str,
    id_type: str,
    *,
    direction: str = "to_uniprot",
) -> dict[str, str]:
    """Build a map from a UniProt ``idmapping.dat`` file (3 columns).

    Format (tab-separated, one row per cross-reference)::

        <UniProtKB-AC>   <id_type>   <external_id>

    Only rows whose second column equals ``id_type`` are used.
    ``direction="to_uniprot"`` returns ``{external_id: uniprot_ac}`` (useful as
    the first hop when the network is *not* UniProt); ``"from_uniprot"`` returns
    ``{uniprot_ac: external_id}``.
    """
    _require(path, "id_map")
    out: dict[str, str] = {}
    with _open_maybe_gzip(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or parts[1] != id_type:
                continue
            uniprot, ext = parts[0].strip(), parts[2].strip()
            if not uniprot or not ext:
                continue
            if direction == "from_uniprot":
                out.setdefault(uniprot, ext)
            else:
                out.setdefault(ext, uniprot)
    return out


def load_string_aliases(
    path: str,
    *,
    strip_taxon_prefix: bool = True,
    keep_sources: set[str] | None = None,
    source_contains: str | None = None,
) -> dict[str, str]:
    """Build ``alias -> string_protein_id`` from a STRING ``protein.aliases`` file.

    Format (tab-separated, header line beginning ``#``)::

        #string_protein_id   alias   source

    With ``strip_taxon_prefix`` the ``<taxon>.`` prefix is removed from the
    STRING id so it matches :func:`datasets.load_string` node ids. Pass
    ``keep_sources`` (e.g. ``{"Ensembl_UniProt", "BLAST_UniProt_AC"}``) to limit
    which alias sources are trusted.
    """
    _require(path, "id_map")
    out: dict[str, str] = {}
    with _open_maybe_gzip(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            string_id, alias = parts[0].strip(), parts[1].strip()
            source = parts[2].strip() if len(parts) > 2 else ""
            if keep_sources is not None and source not in keep_sources:
                continue
            if source_contains is not None and source_contains.lower() not in source.lower():
                continue
            if strip_taxon_prefix:
                string_id = string_id.split(".", 1)[-1]
            if alias:
                out.setdefault(alias, string_id)
    return out


def geneid_map_from_string_aliases(
    path: str, *, strip_taxon_prefix: bool = True
) -> dict[str, str]:
    """Build ``NCBI GeneID -> STRING node id`` from a ``protein.aliases`` file.

    ``gene2pubmed`` is keyed by numeric NCBI Entrez GeneID while STRING nodes
    are protein ids, so citations need this bridge. Keeps aliases whose source
    names an Entrez/GeneID cross-reference, plus any purely-numeric alias
    (GeneIDs are numeric) as a fallback for release-to-release source-label
    drift.
    """
    _require(path, "id_map")
    out: dict[str, str] = {}
    with _open_maybe_gzip(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            string_id, alias = parts[0].strip(), parts[1].strip()
            source = parts[2].strip().lower() if len(parts) > 2 else ""
            if not (("entrez" in source or "geneid" in source) or alias.isdigit()):
                continue
            if strip_taxon_prefix:
                string_id = string_id.split(".", 1)[-1]
            if alias:
                out.setdefault(alias, string_id)
    return out


def compose(*maps: Mapping[str, str]) -> dict[str, str]:
    """Chain maps: ``compose(a2b, b2c) -> a2c`` (keys with no full path drop out)."""
    if not maps:
        return {}
    result = dict(maps[0])
    for nxt in maps[1:]:
        result = {k: nxt[v] for k, v in result.items() if v in nxt}
    return result


def invert(m: Mapping[str, str]) -> dict[str, str]:
    """Invert a map (first source wins on duplicate targets)."""
    out: dict[str, str] = {}
    for k, v in m.items():
        out.setdefault(v, k)
    return out
