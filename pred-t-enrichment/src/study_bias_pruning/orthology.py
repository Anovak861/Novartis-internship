"""eggNOG-derived conservation features for interolog-transfer modelling.

The STRING *transferred* subscore on an edge A-B is high when orthologs of BOTH
partners exist in a well-studied source organism whose interaction was already
measured (interolog transfer). The features here quantify that transfer
*opportunity* from eggNOG v6 orthologous groups, using only conservation biology
(no citation / bait attention), so a model fitted on P. falciparum can be
transferred to another organism without importing its study bias.

Source file: ``e6.og2seqs_and_species.tsv`` (registry key ``eggnog_og2seqs``),
one row per orthologous group at one taxonomic level::

    level_taxid  OG_id  n_species  n_seqs  species_csv  members_csv

``members_csv`` entries are ``<taxid>.<protein_id>``. For P. falciparum the
protein id is the same UniProt accession STRING uses (``36329.A0A143ZUM0``), so
stripping the taxon prefix yields ids that join directly to the feature table.
"""
from __future__ import annotations

import os
from typing import Iterable, Mapping

import pandas as pd

from . import config

# Well-studied interolog SOURCE organisms (NCBI taxids). Having an ortholog in
# one of these is what makes a transferred subscore possible in the first place.
SOURCE_TAXIDS: dict[str, set[int]] = {
    "human": {9606},
    "mouse": {10090},
    "rat": {10116},
    "yeast": {4932},
    "worm": {6239},
    "fly": {7227},
    "ecoli": {511145, 83333, 316407},
    "arabidopsis": {3702},
}


def _cache_path(taxon: int) -> str:
    return os.path.join(config.INTERIM_DIR, f"eggnog_profiles_{taxon}.csv")


def build_eggnog_profiles(
    taxon: int,
    *,
    path: str | None = None,
    source_taxids: Mapping[str, Iterable[int]] = SOURCE_TAXIDS,
    cache: bool = True,
    rebuild: bool = False,
) -> pd.DataFrame:
    """Per-protein conservation profile for one organism from eggNOG v6.

    Streams the (large) ``og2seqs_and_species`` file once, keeping only OGs that
    contain a protein of ``taxon``. Returns a DataFrame indexed by the taxon-
    stripped protein id with columns:

    - ``og_max_species``: species count of the protein's broadest (most deeply
      conserved) orthologous group -- a conservation-depth proxy.
    - ``n_ortholog_species_eggnog``: distinct species across all its OGs.
    - ``has_ortholog_<source>`` (0/1) for each key in ``source_taxids``.
    - ``n_wellstudied_sources``: how many of those sources it reaches.

    Results are cached to ``INTERIM_DIR/eggnog_profiles_<taxon>.csv``.
    """
    cpath = _cache_path(taxon)
    if cache and not rebuild and os.path.exists(cpath):
        return pd.read_csv(cpath, index_col=0)

    path = path or config.raw_path("eggnog_og2seqs")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"eggNOG file not found: {path} (registry key 'eggnog_og2seqs')"
        )

    prefix = f"{taxon}.".encode()
    src_bytes = {name: {str(t).encode() for t in tids}
                 for name, tids in source_taxids.items()}

    max_sp: dict[str, int] = {}
    all_species: dict[str, set] = {}
    src_hit: dict[str, set] = {}

    with open(path, "rb") as fh:
        for raw in fh:
            if prefix not in raw:
                continue
            parts = raw.split(b"\t")
            if len(parts) < 6:
                continue
            try:
                n_species = int(parts[2])
            except ValueError:
                continue
            species = set(parts[4].split(b","))
            og_sources = {name for name, tb in src_bytes.items() if tb & species}
            for m in parts[5].split(b","):
                if m.startswith(prefix):
                    pid = m[len(prefix):].decode().strip()
                    if not pid:
                        continue
                    if n_species > max_sp.get(pid, 0):
                        max_sp[pid] = n_species
                    all_species.setdefault(pid, set()).update(species)
                    if og_sources:
                        src_hit.setdefault(pid, set()).update(og_sources)

    ids = list(max_sp)
    df = pd.DataFrame(index=pd.Index(ids, name="protein_id"))
    df["og_max_species"] = [max_sp[p] for p in ids]
    df["n_ortholog_species_eggnog"] = [len(all_species[p]) for p in ids]
    for name in source_taxids:
        df["has_ortholog_" + name] = [int(name in src_hit.get(p, ())) for p in ids]
    df["n_wellstudied_sources"] = [len(src_hit.get(p, ())) for p in ids]

    if cache:
        os.makedirs(config.INTERIM_DIR, exist_ok=True)
        df.to_csv(cpath)
    return df
