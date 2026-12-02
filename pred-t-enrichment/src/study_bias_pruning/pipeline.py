"""ID-map helpers shared by the notebooks.

Bridge feature-source ids (NCBI GeneID for citations, BioGRID systematic gene
names for bait) into the STRING / FlyBi node-id spaces, so the study-bias
feature table can be assembled against a network. Both helpers return ``{}``
when the STRING aliases file has not been downloaded yet, in which case the
affected sources report zero coverage (visible in the notebooks' reconciliation
report) rather than failing.
"""
from __future__ import annotations

import os
from typing import Mapping

from . import config, idmap


def _plasmodium_id_maps() -> dict[str, Mapping[str, str]]:
    """Per-source id maps bridging feature ids to STRING (plasmodium) node ids.

    Built from the STRING ``protein.aliases`` file: NCBI GeneID (gene2pubmed)
    and BioGRID systematic gene names both need translating to STRING node ids.
    Returns ``{}`` when the aliases file has not been downloaded yet, in which
    case the affected sources report zero coverage rather than failing.
    """
    aliases_path = config.raw_path("string_aliases_plasmodium")
    if not os.path.exists(aliases_path):
        return {}
    # gene2pubmed (citations) and the P. falciparum BioGRID (bait) are both
    # keyed by NCBI Entrez GeneID, so both use the same GeneID -> node bridge.
    geneid = idmap.geneid_map_from_string_aliases(aliases_path)
    return {
        "citations": geneid,
        "studies_as_bait": geneid,
    }


def _fly_id_maps() -> dict[str, Mapping[str, str]]:
    """Per-source id maps bridging feature ids to FlyBi (FBgn) node ids.

    The fly target networks live in FlyBase gene (FBgn) space, whereas
    gene2pubmed (citations) and the Drosophila BioGRID (bait, read with
    ``bait_key="entrez"``) are both keyed by NCBI Entrez GeneID. The STRING fly
    aliases file yields GeneID -> STRING protein id (FBpp); composing that with
    the FBpp -> FBgn bridge gives the single GeneID -> FBgn map both sources
    need. Returns ``{}`` when the aliases file is missing (the affected sources
    then report zero coverage rather than failing).
    """
    from . import derive_targets

    aliases_path = config.raw_path("string_aliases_fly")
    if not os.path.exists(aliases_path):
        return {}
    geneid2fbpp = idmap.geneid_map_from_string_aliases(aliases_path)
    fbpp2fbgn = derive_targets.fly_maps()["fbpp2fbgn"]
    geneid2fbgn = idmap.compose(geneid2fbpp, fbpp2fbgn)
    return {
        "citations": geneid2fbgn,
        "studies_as_bait": geneid2fbgn,
    }
