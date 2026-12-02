"""Build node-id-keyed feature files for the fly target organism (7227).

The training organism (P. falciparum, STRING) keys every raw source by the
STRING protein id, so :func:`features.build_real_feature_table` reads the base
files directly. The fly *target* network lives in a different id namespace —
FlyBase gene ids (``FBgn``) — so this module reconciles the raw fly feature
sources into that namespace and writes taxon-suffixed files
(``orthologs_7227.tsv``, ``pfam_7227.tsv`` ...) that :func:`config.raw_path`
picks up automatically.

Reconciliation summary
----------------------
==========  =========================  ==============================
source      native id                  -> node id (map)
==========  =========================  ==============================
fly eggNOG  FBpp                        FBpp->FBgn (STRING aliases)
fly PaxDb   FBpp                        FBpp->FBgn (STRING aliases)
fly prot.   UniProt AC                 AC->FBgn  (STRING aliases)
==========  =========================  ==============================

``n_studies_as_bait`` needs no file here: the biology-only feature set the
target network uses excludes study-bias sources (BioGRID bait is reconciled
separately by :func:`pipeline._fly_id_maps` for the degree-model build).
"""
from __future__ import annotations

import os
from typing import Mapping

from . import config
from . import derive_features as df
from .datasets import _open_maybe_gzip

RAW = config.RAW_DIR


def _out(key: str, taxon: int) -> str:
    """Taxon-suffixed output path matching :func:`config.raw_path`'s convention
    for a registered source key (so the assembler finds the file)."""
    fn = config.RAW_FILES[key]["filename"]
    if fn.endswith(".tsv.gz"):
        stem, ext = fn[:-7], ".tsv.gz"
    else:
        stem, ext = os.path.splitext(fn)
    return os.path.join(RAW, f"{stem}_{taxon}{ext}")


_PROTEOME = {
    7227: os.path.join(RAW, "uniprotkb_proteome_UP000000803_2026_07_27.tsv.gz"),
}
_PAXDB = {
    7227: os.path.join(RAW, "7227-WHOLE_ORGANISM-integrated.txt"),
}
_EGGNOG = os.path.join(RAW, "e6.og2seqs_and_species.tsv")
_ALIASES = {7227: os.path.join(RAW, "7227.protein.aliases.v12.0.txt.gz")}


# --------------------------------------------------------------------------- #
# id maps
# --------------------------------------------------------------------------- #
def fly_maps() -> dict[str, dict[str, str]]:
    """FBpp->FBgn and UniProt AC->FBgn for fly (7227), parsed from the STRING
    aliases file (our primary ID warehouse has no Drosophila coverage). FlyBi nodes
    and the training namespace are FlyBase gene ids (FBgn); eggNOG/PaxDb key on
    the STRING polypeptide id (FBpp), the UniProt proteome keys on accession."""
    fbpp2fbgn: dict[str, str] = {}
    fbpp2ac: dict[str, str] = {}
    with _open_maybe_gzip(_ALIASES[7227]) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            fbpp = parts[0].split(".", 1)[-1]          # strip "7227." -> FBpp
            if parts[2] == "Ensembl_flybase_gene_id":
                fbpp2fbgn.setdefault(fbpp, parts[1])
            elif parts[2] == "UniProt_AC":
                fbpp2ac.setdefault(fbpp, parts[1])
    ac2fbgn = {ac: fbpp2fbgn[fp] for fp, ac in fbpp2ac.items() if fp in fbpp2fbgn}
    return {"fbpp2fbgn": fbpp2fbgn, "ac2fbgn": ac2fbgn}


# --------------------------------------------------------------------------- #
# file remapping
# --------------------------------------------------------------------------- #
def _remap_tsv(path: str, id_map: Mapping[str, str], *, header: bool) -> int:
    """Rewrite ``path`` in place, translating the first column via ``id_map``
    and dropping unmapped keys and duplicate node ids (keep first)."""
    with open(path) as fh:
        lines = fh.readlines()
    out_lines: list[str] = []
    seen: set[str] = set()
    start = 0
    if header and lines:
        out_lines.append(lines[0])
        start = 1
    for line in lines[start:]:
        key, tab, rest = line.partition("\t")
        node = id_map.get(key.strip())
        if node is None or node in seen:
            continue
        seen.add(node)
        out_lines.append(f"{node}{tab}{rest}")
    with open(path, "w") as fh:
        fh.writelines(out_lines)
    return len(seen)


# --------------------------------------------------------------------------- #
# proteome pass: pfam + protein_existence + protein_length in one scan
# --------------------------------------------------------------------------- #
def build_proteome_features(
    taxon: int,
    *,
    id_map: Mapping[str, str] | None = None,
    pfam_col: int = 7,
    pe_col: int = 9,
    length_col: int = 6,
    gene_col: int = 4,
) -> dict[str, int]:
    """From one UniProt proteome scan, write ``pfam_<taxon>``,
    ``protein_existence_<taxon>`` and ``protein_length_<taxon>``, keyed by node
    id. Column defaults match the default UniProt export order
    (``Length, Pfam, InterPro, Protein existence``); the fly export omits the
    InterPro column, so :func:`build_fly` passes ``pe_col=8``."""
    proteome = _PROTEOME[taxon]
    pfam_out = _out("pfam", taxon)
    pe_out = _out("protein_existence", taxon)
    len_out = _out("protein_length", taxon)

    pfam_rows: list[tuple[str, str]] = []
    pe_rows: list[tuple[str, int]] = []
    len_rows: list[tuple[str, int]] = []
    seen: set[str] = set()
    with _open_maybe_gzip(proteome) as fh:
        first = True
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if first:
                first = False
                if parts and parts[0].strip().lower() == "entry":
                    continue
            if len(parts) <= max(pfam_col, pe_col, length_col):
                continue
            acc = parts[0].strip()
            node = id_map.get(acc) if id_map is not None else acc
            if not node or node in seen:
                continue
            seen.add(node)
            pfam = parts[pfam_col].strip()
            if pfam:
                doms = ",".join(sorted({t for t in pfam.replace(",", ";").split(";") if t}))
                if doms:
                    pfam_rows.append((node, doms))
            level = df._PE_LEVEL.get(parts[pe_col].strip().lower())
            if level is not None:
                pe_rows.append((node, level))
            try:
                len_rows.append((node, int(parts[length_col].strip())))
            except ValueError:
                pass
    n_pfam = df._write_tsv(pfam_rows, None, pfam_out)
    n_pe = df._write_tsv(pe_rows, ("protein_id", "protein_existence"), pe_out)
    n_len = df._write_tsv(len_rows, ("protein_id", "protein_length"), len_out)
    return {"pfam": n_pfam, "protein_existence": n_pe, "protein_length": n_len}


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def build_fly(level: int = 2759) -> dict[str, int]:
    """Build all node-keyed feature files for fly (taxon 7227, node id = FBgn).

    The fly UniProt export omits the InterPro column, so protein-existence sits
    at column 8 (not 9). Citations are skipped: the biology-only feature set the
    target networks use excludes gene2pubmed."""
    maps = fly_maps()
    counts: dict[str, int] = {}
    orth = _out("orthologs", 7227)
    df.build_orthologs_from_eggnog(_EGGNOG, orth, taxon=7227, level=level)
    counts["orthologs"] = _remap_tsv(orth, maps["fbpp2fbgn"], header=True)
    expr = _out("expression", 7227)
    df.build_expression(expr, paxdb_path=_PAXDB[7227], strip_taxon_prefix=True)
    counts["expression"] = _remap_tsv(expr, maps["fbpp2fbgn"], header=True)
    counts.update(build_proteome_features(7227, id_map=maps["ac2fbgn"], pe_col=8))
    return counts


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("organism", choices=["fly"], default="fly", nargs="?")
    ap.add_argument("--level", type=int, default=2759)
    args = ap.parse_args()
    print("fly:", build_fly(level=args.level))
