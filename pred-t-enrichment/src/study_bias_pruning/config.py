"""Central configuration: paths, taxon ids, feature schema, model + prune params.

Nothing here talks to the network or the filesystem eagerly; it is a set of
plain dataclasses and constants so the rest of the pipeline stays declarative
and unit-testable.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Any

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
# Directory layout is overridable via environment variables so the package can be
# pointed at ``data/external`` (downloaded inputs). Set them in the notebook setup cell (or the kernel env)
# BEFORE importing the package. Falls back to the in-package ``data/`` layout
# when unset.
DATA_DIR = os.environ.get("SBP_DATA_DIR") or os.path.join(PKG_DIR, "data")
RAW_DIR = os.environ.get("SBP_RAW_DIR") or os.path.join(DATA_DIR, "raw")          # downloaded source files
INTERIM_DIR = os.environ.get("SBP_INTERIM_DIR") or os.path.join(DATA_DIR, "interim")  # parsed / cached artifacts

# --------------------------------------------------------------------------- #
# Organisms (STRING taxon ids)
# --------------------------------------------------------------------------- #
TAXON_PLASMODIUM = 36329   # Plasmodium falciparum 3D7  -> training network
TAXON_FLY = 7227           # Drosophila melanogaster    -> target (FlyBi)

# --------------------------------------------------------------------------- #
# Feature schema
# --------------------------------------------------------------------------- #
# The order here is canonical: model training, prediction and importance
# reporting all key off FEATURE_COLUMNS.
FEATURE_COLUMNS: tuple[str, ...] = (
    "n_ortholog_species",   # breadth of conservation
    "n_studies_as_bait",    # how often the protein was a screen bait
    "n_citations",          # total literature attention (study-bias proxy)
    "expr_protein",         # protein abundance
    "has_pfam_domain",      # 1 if >=1 well-annotated Pfam domain
    "n_domains",            # number of annotated domains
    "protein_existence",    # UniProt PE level (1 protein..5 uncertain); lower = stronger evidence
    "protein_length",       # UniProt sequence length in residues
)

# Study-bias features vs. biology features. Used only for reporting how much of
# the fitted degree signal is attributable to attention rather than biology.
BIAS_FEATURES: tuple[str, ...] = ("n_studies_as_bait", "n_citations")
BIOLOGY_FEATURES: tuple[str, ...] = tuple(
    c for c in FEATURE_COLUMNS if c not in BIAS_FEATURES
)

TARGET_COLUMN = "degree"          # raw node degree in the source network
TRAIN_TARGET = "log1p_degree"     # model is fit on log1p(degree)

# STRING detailed per-channel evidence columns (v12 protein.links.detailed).
STRING_CHANNELS: tuple[str, ...] = (
    "neighborhood", "fusion", "cooccurence", "coexpression",
    "experimental", "database", "textmining",
)

# STRING physical.links.full evidence columns (v12): the direct channels are
# split from their ``*_transferred`` (interolog / ortholog-transferred) twins,
# which is what exposes the study/transfer bias directly.
STRING_FULL_CHANNELS: tuple[str, ...] = (
    "homology",
    "experiments", "experiments_transferred",
    "database", "database_transferred",
    "textmining", "textmining_transferred",
)

ID_COLUMN = "protein_id"


@dataclass
class ModelConfig:
    """Hyper-parameters for the degree-projection regressor.

    Names are intentionally the intersection of the xgboost and sklearn
    ``HistGradientBoostingRegressor`` vocabularies so the same config drives
    either backend (see :mod:`model`).
    """

    # Defaults below are the winner of a 4-fold RandomizedSearchCV (60 draws)
    # scored by holdout Spearman on the real P. falciparum table (see the
    # diagnostics notebook, section 9): holdout Spearman 0.594 -> 0.611.
    n_estimators: int = 600
    learning_rate: float = 0.02
    max_depth: int = 4
    subsample: float = 1.0
    min_child_samples: int = 1
    # xgboost-only regularisation knobs (ignored by the sklearn HGBR fallback)
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    reg_alpha: float = 0.0
    gamma: float = 0.5
    random_state: int = 0
    # sklearn early-stopping validation fraction (ignored by xgboost path)
    validation_fraction: float = 0.1
    # fraction of the training organism held out for diagnostics only; the
    # FINAL shipped model is always refit on 100% of the data (see model.py).
    holdout_test_fraction: float = 0.2


@dataclass
class PruneConfig:
    """Bias-aware pruning parameters.

    ``keep_fraction`` is the global edge-budget prior: the pruned network keeps
    roughly this fraction of the original edges (0.7 == prune ~30%).
    """

    keep_fraction: float = 0.70
    # how endpoint keep-probabilities combine into an edge keep-probability
    edge_combine: str = "geom_mean"   # "geom_mean" | "min" | "mean"
    # nodes whose actual degree is BELOW projection are never up-weighted past 1
    max_node_keep: float = 1.0
    # numerical floor so a single over-studied hub can't zero-out the budget
    min_node_keep: float = 0.0
    # keep a (maximum-weight) spanning forest so pruning never disconnects the
    # graph beyond its original connected components
    preserve_spanning_tree: bool = True
    random_state: int = 0
    # node keep-probability rule:
    #   "projection" -> clip(projected/observed) (de-bias / flatten hubs)
    #   "bias_axis"  -> increasing function of the study/transfer-bias features
    #                   (concentrate edges on high-attention nodes -> INDUCE bias)
    keep_mode: str = "projection"
    # features defining the bias axis (percentile-averaged into a node score);
    # n_ortholog_species is the STRING interolog-transfer proxy, the two others
    # are literature/screen study-bias proxies.
    bias_features: tuple[str, ...] = (
        "n_ortholog_species", "n_citations", "n_studies_as_bait",
    )
    # exponent sharpening the concentration (>1 = more aggressive on top nodes)
    bias_strength: float = 1.0


@dataclass
class PipelineConfig:
    """Everything a single end-to-end run needs."""

    # STRING combined-score cutoff (0..1000) for edges kept from STRING files
    string_score_threshold: int = 400
    # BioGRID "systematic screen" filter (see datasets.load_biogrid)
    biogrid_high_throughput_only: bool = True
    biogrid_physical_only: bool = True
    model: ModelConfig = field(default_factory=ModelConfig)
    prune: PruneConfig = field(default_factory=PruneConfig)
    random_state: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Raw-file registry — mirrors docs/DATA_SOURCES.md. Used by datasets.py for
# default path resolution.
# --------------------------------------------------------------------------- #
RAW_FILES: dict[str, dict[str, str]] = {
    "string_plasmodium": {
        "filename": "36329.protein.links.v12.0.txt.gz",
        "description": "STRING P. falciparum combined-score PPI edges",
    },
    "flybi_fly": {
        "filename": "FlyBi_data_20210205.csv",
        "description": "FlyBi systematic D. melanogaster Y2H interactome (FlyBase gene pairs)",
    },
    "string_full_fly": {
        "filename": "7227.protein.links.full.v12.0.txt.gz",
        "description": "STRING D. melanogaster full functional network, per-channel scores (splits *_transferred)",
    },
    "string_aliases_fly": {
        "filename": "7227.protein.aliases.v12.0.txt.gz",
        "description": "STRING D. melanogaster id aliases; bridges FBpp -> FBgn / UniProt AC",
    },
    "biogrid_plasmodium": {
        "filename": "BIOGRID-ORGANISM-Plasmodium_falciparum_3D7-5.0.260.tab3.txt",
        "description": "BioGRID P. falciparum interactions (tab3); bait source for the model",
    },
    "biogrid_fly": {
        "filename": "BIOGRID-ORGANISM-Drosophila_melanogaster-5.0.260.tab3.txt",
        "description": "BioGRID D. melanogaster interactions (tab3); bait source for the fly degree model (read via bait_key='entrez')",
    },
    "string_detailed_plasmodium": {
        "filename": "36329.protein.links.detailed.v12.0.txt.gz",
        "description": "STRING P. falciparum per-channel subscores (detailed)",
    },
    "string_physical_full_plasmodium": {
        "filename": "36329.protein.physical.links.full.v12.0.txt.gz",
        "description": "STRING P. falciparum physical subnetwork, full per-channel scores (splits *_transferred)",
    },
    "string_aliases_plasmodium": {
        "filename": "36329.protein.aliases.v12.0.txt.gz",
        "description": "STRING P. falciparum id aliases; bridges GeneID/gene-name -> node id",
    },
    "eggnog_og2seqs": {
        "filename": "e6.og2seqs_and_species.tsv",
        "description": "eggNOG v6 OG -> member seqs & species; source of conservation / interolog-transfer features",
    },
    "orthologs": {
        "filename": "orthologs.tsv",
        "description": "protein_id -> n_ortholog_species (eggNOG/OMA derived)",
    },
    "citations": {
        "filename": "gene2pubmed.gz",
        "description": "NCBI gene2pubmed; citations per gene",
    },
    "expression": {
        "filename": "expression.tsv",
        "description": "protein_id -> expr_protein",
    },
    "pfam": {
        "filename": "protein2pfam.tsv",
        "description": "protein_id -> Pfam domain accessions",
    },
    "protein_existence": {
        "filename": "protein_existence.tsv",
        "description": "protein_id -> UniProt protein-existence level (1..5)",
    },
    "protein_length": {
        "filename": "protein_length.tsv",
        "description": "protein_id -> UniProt sequence length (residues)",
    },
    "citations_nodes": {
        "filename": "citations_nodes.tsv",
        "description": "node_id -> n_citations (pre-mapped, for target organisms)",
    },
}


def raw_path(key: str, taxon: int | None = None) -> str:
    """Absolute path to a registered raw file (may not exist yet).

    When ``taxon`` is given, a taxon-suffixed variant ``<stem>_<taxon><ext>`` is
    returned **if it exists on disk**, otherwise the base filename. This lets the
    three organisms keep separate, node-id-keyed feature files (e.g.
    ``orthologs_7227.tsv``, ``pfam_7227.tsv``) while the P. falciparum training
    run transparently falls back to the base files.
    """
    fn = RAW_FILES[key]["filename"]
    if taxon is not None:
        if fn.endswith(".tsv.gz"):
            stem, ext = fn[:-7], ".tsv.gz"
        else:
            stem, ext = os.path.splitext(fn)
        cand = os.path.join(RAW_DIR, f"{stem}_{taxon}{ext}")
        if os.path.exists(cand):
            return cand
    return os.path.join(RAW_DIR, fn)
