# Data sources

All inputs are public. Put them in `data/external/` under the file names below
(the names are registered in `src/study_bias_pruning/config.py::RAW_FILES`).

| File | Source |
|---|---|
| `36329.protein.links.v12.0.txt.gz` | [STRING v12.0](https://string-db.org/cgi/download), *P. falciparum* combined scores |
| `36329.protein.links.detailed.v12.0.txt.gz` | STRING v12.0, *P. falciparum* per-channel subscores |
| `36329.protein.physical.links.full.v12.0.txt.gz` | STRING v12.0, *P. falciparum* physical subnetwork with `*_transferred` channels |
| `36329.protein.aliases.v12.0.txt.gz` | STRING v12.0, *P. falciparum* id aliases |
| `7227.protein.links.full.v12.0.txt.gz` | STRING v12.0, *D. melanogaster* full network with `*_transferred` channels |
| `7227.protein.aliases.v12.0.txt.gz` | STRING v12.0, *D. melanogaster* id aliases |
| `FlyBi_data_20210205.csv` | FlyBi systematic *D. melanogaster* Y2H interactome |
| `BIOGRID-ORGANISM-Plasmodium_falciparum_3D7-5.0.260.tab3.txt` | [BioGRID 5.0.260](https://downloads.thebiogrid.org/BioGRID) organism files |
| `BIOGRID-ORGANISM-Drosophila_melanogaster-5.0.260.tab3.txt` | BioGRID 5.0.260 organism files |
| `e6.og2seqs_and_species.tsv` | eggNOG 6 orthologous groups |
| `gene2pubmed.gz` | [NCBI gene2pubmed](https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene2pubmed.gz) |

The per-protein feature files (`orthologs.tsv`, `expression.tsv`,
`protein2pfam.tsv`, `protein_existence.tsv`, `protein_length.tsv`) are derived
from eggNOG, Expression Atlas / PaxDb and UniProt with
`python -m study_bias_pruning.derive_features` (see that module's docstring for
the exact inputs). Organism-specific variants take a `_<taxon>` suffix, e.g.
`orthologs_7227.tsv`.
