"""Derive the three biology feature files from public source downloads.

`features.parse_orthologs`, `parse_expression` and `parse_pfam` each read a
small per-protein TSV. Those TSVs are not single-URL downloads; they are
reductions of larger public resources. This module turns each raw resource into
the exact file the matching parser expects, **keyed by the STRING node id**
(UniProt accession with the ``<taxon>.`` prefix stripped, e.g. ``A0A143ZUM0``).

Input files (download on the internet machine; see ``docs/DATA_SOURCES.md``)
------------------------------------------------------------------------
orthologs.tsv  (header: ``protein_id  n_ortholog_species``)
    <- eggNOG 6.0 ``e6.og2seqs_and_species.tsv`` (one orthologous group per
       row: ``tax_level, OG, n_species, n_seqs, species_csv, seqs_csv`` where
       ``seqs_csv`` lists ``taxid.protein`` ids -- the same id scheme as STRING).
       ``build_orthologs_from_eggnog``; pass ``level`` (e.g. 2759 Eukaryota) to
       keep it tractable on the 10G file.

expression.tsv  (header: ``protein_id  expr_mrna  expr_protein``)
    <- (mRNA)   EBI Expression Atlas baseline RNA-seq TSV for the organism
                (a ``Gene ID`` column + one TPM column per assay group), and
       (protein) PaxDb abundance file (``#``-commented header, then rows
                ``internal_id <TAB> <taxid>.<protein> <TAB> abundance``).
       ``build_expression``. Atlas gene ids usually need a gene->node id map
       (STRING aliases); PaxDb ids are STRING ids already.

protein2pfam.tsv  (headerless: ``protein_id <TAB> PF00069,PF07714``)
    <- UniProt ``idmapping.dat`` slice (lines ``<acc> <TAB> Pfam <TAB> PFxxxxx``)
       via ``build_pfam_from_idmapping``, or InterProScan TSV output via
       ``build_pfam_from_interproscan``.

CLI
---
    python -m study_bias_pruning.derive_features orthologs --members e6.og2seqs_and_species.tsv --level 2759
    python -m study_bias_pruning.derive_features expression --atlas atlas.tsv --paxdb paxdb.txt --aliases 36329.protein.aliases.v12.0.txt.gz
    python -m study_bias_pruning.derive_features pfam --idmapping idmapping.dat.gz
"""
from __future__ import annotations

import argparse
import os
from collections import defaultdict
from typing import Iterable, Mapping

from . import config
from .datasets import _open_maybe_gzip

ID_HEADER = "protein_id"


# --------------------------------------------------------------------------- #
# small IO helpers
# --------------------------------------------------------------------------- #
def _write_tsv(rows: Iterable[tuple], header: tuple[str, ...] | None, out_path: str) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    n = 0
    with open(out_path, "w") as fh:
        if header is not None:
            fh.write("\t".join(header) + "\n")
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")
            n += 1
    return n


# --------------------------------------------------------------------------- #
# 1. orthologs  (eggNOG members -> n_ortholog_species)
# --------------------------------------------------------------------------- #
def build_orthologs_from_eggnog(
    members_path: str,
    out_path: str | None = None,
    *,
    taxon: int,
    level: int | None = None,
    seqs_col: int = 5,
    species_col: int | None = 4,
    level_col: int = 0,
) -> int:
    """Count, per target-taxon protein, the number of OTHER species with an
    ortholog, from eggNOG 6.0 ``e6.og2seqs_and_species.tsv``.

    That file has one orthologous group per row (tab-separated)::

        tax_level  OG_id  n_species  n_seqs  species_csv  seqs_csv

    ``seqs_csv`` (col ``seqs_col``, default 5) is a comma-separated list of
    ``taxid.protein`` member ids; ``species_csv`` (col ``species_col``, default
    4) lists the member species taxids. Pass ``level`` (a taxid, e.g. ``2759``
    for Eukaryota) to restrict to one taxonomic level -- **recommended**: each
    protein then falls in a single OG (a direct species count) and most of the
    10G file is skipped cheaply. ``level=None`` unions species across every
    level a protein appears in. Set ``species_col=None`` to derive the species
    set from the ``taxid.`` prefixes of ``seqs_csv`` instead of the species col.

    Writes ``protein_id <TAB> n_ortholog_species`` (with header). Proteins in no
    group simply do not appear (the parser defaults them to 0).
    """
    out_path = out_path or config.raw_path("orthologs")
    taxon = str(taxon)
    level = None if level is None else str(level)
    prefix = taxon + "."
    # fast-path: when filtering on the first column we can reject a line without
    # splitting it, which matters a lot on the multi-GB members file.
    level_prefix = (level + "\t") if (level is not None and level_col == 0) else None
    species: dict[str, set] = defaultdict(set)
    with _open_maybe_gzip(members_path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            if level_prefix is not None and not line.startswith(level_prefix):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= seqs_col:
                continue
            if level is not None and parts[level_col] != level:
                continue
            seqs = parts[seqs_col].split(",")
            # cheap check: only pay for species accounting if a target member is present
            targets = [m.split(".", 1)[1] for m in seqs
                       if m.startswith(prefix) and "." in m]
            if not targets:
                continue
            if species_col is not None and species_col < len(parts):
                og_species = {t for t in parts[species_col].split(",") if t}
            else:
                og_species = {m.split(".", 1)[0] for m in seqs if "." in m}
            for prot in targets:
                species[prot].update(og_species)

    rows = []
    for prot, sp in sorted(species.items()):
        sp.discard(taxon)                       # "other species with an ortholog"
        rows.append((prot, len(sp)))
    return _write_tsv(rows, (ID_HEADER, "n_ortholog_species"), out_path)


# --------------------------------------------------------------------------- #
# 2. expression  (Expression Atlas TPM + PaxDb abundance -> expr_mrna/protein)
# --------------------------------------------------------------------------- #
def build_expression(
    out_path: str | None = None,
    *,
    atlas_tpm_path: str | None = None,
    paxdb_path: str | None = None,
    gene_id_map: Mapping[str, str] | None = None,
    strip_taxon_prefix: bool = True,
) -> int:
    """Join per-gene mean TPM (Expression Atlas) and protein abundance (PaxDb)
    into ``protein_id <TAB> expr_mrna <TAB> expr_protein`` (with header).

    ``gene_id_map`` translates Atlas gene ids into node ids (e.g. STRING
    aliases); when ``None`` the Atlas ids are assumed to already be node ids.
    PaxDb ``string_external_id`` values are node ids once the ``<taxid>.``
    prefix is stripped. Either source may be omitted (its column is left blank).
    Returns the number of proteins written.
    """
    import pandas as pd

    out_path = out_path or config.raw_path("expression")

    mrna = pd.Series(dtype=float, name="expr_mrna")
    if atlas_tpm_path is not None:
        adf = pd.read_csv(atlas_tpm_path, sep="\t", comment="#", dtype=str)
        gid_col = adf.columns[0]
        drop = [c for c in adf.columns
                if c == gid_col or c.strip().lower() in ("gene name", "gene_name")]
        vals = adf.drop(columns=drop).apply(pd.to_numeric, errors="coerce")
        means = vals.mean(axis=1, skipna=True)
        idx = adf[gid_col].astype(str)
        if gene_id_map is not None:
            idx = idx.map(lambda g: gene_id_map.get(g))
        mrna = pd.Series(means.values, index=idx, name="expr_mrna").dropna()
        mrna = mrna[~mrna.index.duplicated(keep="first")]

    prot = pd.Series(dtype=float, name="expr_protein")
    if paxdb_path is not None:
        ids: list[str] = []
        vals_p: list[float] = []
        with _open_maybe_gzip(paxdb_path) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                sid, val = parts[1].strip(), parts[2].strip()
                if strip_taxon_prefix and "." in sid:
                    sid = sid.split(".", 1)[1]
                try:
                    vals_p.append(float(val))
                except ValueError:
                    continue
                ids.append(sid)
        prot = pd.Series(vals_p, index=ids, name="expr_protein")
        prot = prot[~prot.index.duplicated(keep="first")]

    out = pd.concat([mrna, prot], axis=1)
    out.index.name = ID_HEADER
    out = out.reset_index()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False)
    return len(out)


# --------------------------------------------------------------------------- #
# 3. pfam  (UniProt idmapping OR InterProScan -> has_pfam_domain/n_domains)
# --------------------------------------------------------------------------- #
def _write_pfam(doms: Mapping[str, list], out_path: str) -> int:
    rows = [(acc, ",".join(sorted(set(p)))) for acc, p in sorted(doms.items()) if p]
    return _write_tsv(rows, None, out_path)     # parse_pfam expects NO header


def build_pfam_from_idmapping(
    idmapping_path: str,
    out_path: str | None = None,
    *,
    accessions: Iterable[str] | None = None,
) -> int:
    """From a UniProt ``idmapping.dat`` file keep ``Pfam`` rows and aggregate
    Pfam accessions per protein. ``accessions`` optionally restricts to a
    proteome (a set/iterable of UniProt ACs). Writes the headerless pfam TSV.
    """
    out_path = out_path or config.raw_path("pfam")
    keep = set(accessions) if accessions is not None else None
    doms: dict[str, list] = defaultdict(list)
    with _open_maybe_gzip(idmapping_path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            acc, db, val = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if db != "Pfam":
                continue
            if keep is not None and acc not in keep:
                continue
            if val:
                doms[acc].append(val)
    return _write_pfam(doms, out_path)


def build_pfam_from_interproscan(
    tsv_path: str,
    out_path: str | None = None,
) -> int:
    """From an InterProScan TSV (protein acc = col 0, analysis = col 3,
    signature accession = col 4) keep ``Pfam`` rows and aggregate PF accessions
    per protein. Writes the headerless pfam TSV.
    """
    out_path = out_path or config.raw_path("pfam")
    doms: dict[str, list] = defaultdict(list)
    with _open_maybe_gzip(tsv_path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            acc, analysis, sig = parts[0].strip(), parts[3].strip(), parts[4].strip()
            if analysis.lower() != "pfam" or not sig:
                continue
            doms[acc].append(sig)
    return _write_pfam(doms, out_path)


def build_pfam_from_uniprot_proteome(
    path: str,
    out_path: str | None = None,
    *,
    entry_col: int = 0,
    pfam_col: int = 8,
) -> int:
    """From a UniProt proteome TSV export, take the Pfam column per entry.

    Default columns match an export of ``Entry, Reviewed, Entry Name, Protein
    names, Gene Names, Organism, Length, Protein existence, Pfam, InterPro``
    (Entry at index 0, Pfam at index 8). Pfam values are ``;``-separated
    (e.g. ``PF13246;PF00689;``). The entry accession is the STRING node id.
    Writes the headerless pfam TSV.
    """
    out_path = out_path or config.raw_path("pfam")
    doms: dict[str, list] = {}
    first = True
    with _open_maybe_gzip(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if first:
                first = False
                if parts and parts[entry_col].strip().lower() == "entry":
                    continue                       # skip a column-name header
            if len(parts) <= pfam_col:
                continue
            acc, pfam = parts[entry_col].strip(), parts[pfam_col].strip()
            if not acc or not pfam:
                continue
            doms[acc] = [t for t in pfam.replace(",", ";").split(";") if t.strip()]
    return _write_pfam(doms, out_path)


# --------------------------------------------------------------------------- #
# 4. protein existence  (UniProt proteome -> protein_existence level 1..5)
# --------------------------------------------------------------------------- #
_PE_LEVEL = {
    "evidence at protein level": 1,
    "evidence at transcript level": 2,
    "inferred from homology": 3,
    "predicted": 4,
    "uncertain": 5,
}


def build_protein_existence_from_uniprot_proteome(
    path: str,
    out_path: str | None = None,
    *,
    entry_col: int = 0,
    pe_col: int = 7,
) -> int:
    """From a UniProt proteome TSV export, map the ``Protein existence`` column
    to its numeric UniProt PE level (1..5) per entry.

    The P. falciparum export orders columns ``... Length, Protein existence,
    Pfam, InterPro`` (Protein existence at index 7, the default). The yeast /
    human exports order them ``... Length, Pfam, InterPro, Protein existence``
    (index 9) - pass ``pe_col=9`` for those. The entry accession is the STRING
    node id. Writes ``protein_id<TAB>protein_existence`` with a header.
    """
    out_path = out_path or config.raw_path("protein_existence")
    rows: list[tuple] = []
    first = True
    with _open_maybe_gzip(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if first:
                first = False
                if parts and parts[entry_col].strip().lower() == "entry":
                    continue                       # skip a column-name header
            if len(parts) <= pe_col:
                continue
            acc = parts[entry_col].strip()
            level = _PE_LEVEL.get(parts[pe_col].strip().lower())
            if not acc or level is None:
                continue
            rows.append((acc, level))
    return _write_tsv(rows, ("protein_id", "protein_existence"), out_path)


# --------------------------------------------------------------------------- #
# 5. protein length  (UniProt proteome -> sequence length in residues)
# --------------------------------------------------------------------------- #
def build_protein_length_from_uniprot_proteome(
    path: str,
    out_path: str | None = None,
    *,
    entry_col: int = 0,
    length_col: int = 6,
) -> int:
    """From a UniProt proteome TSV export, take the ``Length`` column per entry.

    Both the P. falciparum and yeast/human exports order the ``Length`` column at
    index 6 (``Entry, Reviewed, Entry Name, Protein names, Gene Names, Organism,
    Length, ...``). The entry accession is the STRING node id. Writes
    ``protein_id<TAB>protein_length`` with a header.
    """
    out_path = out_path or config.raw_path("protein_length")
    rows: list[tuple] = []
    first = True
    with _open_maybe_gzip(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if first:
                first = False
                if parts and parts[entry_col].strip().lower() == "entry":
                    continue                       # skip a column-name header
            if len(parts) <= length_col:
                continue
            acc = parts[entry_col].strip()
            try:
                length = int(parts[length_col].strip())
            except ValueError:
                continue
            if not acc:
                continue
            rows.append((acc, length))
    return _write_tsv(rows, ("protein_id", "protein_length"), out_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Derive the biology feature files.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("orthologs",
                       help="eggNOG e6.og2seqs_and_species.tsv -> orthologs.tsv")
    o.add_argument("--members", required=True,
                   help="eggNOG e6.og2seqs_and_species.tsv(.gz)")
    o.add_argument("--taxon", type=int, default=config.TAXON_PLASMODIUM)
    o.add_argument("--level", type=int, default=None,
                   help="restrict to one taxonomic level taxid, e.g. 2759 (recommended)")
    o.add_argument("--seqs-col", type=int, default=5)
    o.add_argument("--species-col", type=int, default=4)
    o.add_argument("--out", default=None)

    e = sub.add_parser("expression", help="Atlas TPM + PaxDb -> expression.tsv")
    e.add_argument("--atlas", default=None, help="Expression Atlas baseline TSV")
    e.add_argument("--paxdb", default=None, help="PaxDb abundance file")
    e.add_argument("--aliases", default=None,
                   help="STRING aliases file to map Atlas gene ids -> node ids")
    e.add_argument("--out", default=None)

    pe = sub.add_parser("protein-existence",
                        help="UniProt proteome TSV -> protein_existence.tsv")
    pe.add_argument("--uniprot-proteome", required=True,
                    help="UniProt proteome TSV export (Entry..Protein existence)")
    pe.add_argument("--pe-col", type=int, default=7,
                    help="0-based Protein existence column (7 Pf, 9 yeast/human)")
    pe.add_argument("--out", default=None)

    pl = sub.add_parser("protein-length",
                        help="UniProt proteome TSV -> protein_length.tsv")
    pl.add_argument("--uniprot-proteome", required=True,
                    help="UniProt proteome TSV export (Entry..Length..)")
    pl.add_argument("--length-col", type=int, default=6,
                    help="0-based Length column (6 for Pf/yeast/human)")
    pl.add_argument("--out", default=None)

    p = sub.add_parser("pfam", help="UniProt idmapping or InterProScan -> protein2pfam.tsv")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--idmapping", help="UniProt idmapping.dat(.gz)")
    g.add_argument("--interproscan", help="InterProScan TSV output")
    g.add_argument("--uniprot-proteome",
                   help="UniProt proteome TSV export (Entry..Pfam..InterPro)")
    p.add_argument("--out", default=None)

    args = ap.parse_args(argv)

    if args.cmd == "orthologs":
        n = build_orthologs_from_eggnog(
            args.members, args.out, taxon=args.taxon, level=args.level,
            seqs_col=args.seqs_col, species_col=args.species_col,
        )
        print(f"orthologs: wrote {n} proteins -> {args.out or config.raw_path('orthologs')}")
    elif args.cmd == "expression":
        gene_map = None
        if args.aliases:
            from . import idmap
            gene_map = idmap.load_string_aliases(args.aliases)
        n = build_expression(
            args.out, atlas_tpm_path=args.atlas, paxdb_path=args.paxdb,
            gene_id_map=gene_map,
        )
        print(f"expression: wrote {n} proteins -> {args.out or config.raw_path('expression')}")
    elif args.cmd == "protein-existence":
        n = build_protein_existence_from_uniprot_proteome(
            args.uniprot_proteome, args.out, pe_col=args.pe_col)
        print(f"protein-existence: wrote {n} proteins -> "
              f"{args.out or config.raw_path('protein_existence')}")
    elif args.cmd == "protein-length":
        n = build_protein_length_from_uniprot_proteome(
            args.uniprot_proteome, args.out, length_col=args.length_col)
        print(f"protein-length: wrote {n} proteins -> "
              f"{args.out or config.raw_path('protein_length')}")
    elif args.cmd == "pfam":
        if args.idmapping:
            n = build_pfam_from_idmapping(args.idmapping, args.out)
        elif args.interproscan:
            n = build_pfam_from_interproscan(args.interproscan, args.out)
        else:
            n = build_pfam_from_uniprot_proteome(args.uniprot_proteome, args.out)
        print(f"pfam: wrote {n} proteins -> {args.out or config.raw_path('pfam')}")


if __name__ == "__main__":
    main()
