# pred-t-enrichment

STRING's *Plasmodium falciparum* network is dominated by **transferred**
evidence: edges copied from orthologs in well-studied organisms. That makes it
look very different from a systematically measured network. This project asks
whether the bias distorts network-based target-discovery methods, using the
*Drosophila* FlyBi Y2H interactome as an unbiased reference.

## Approach and results

The notebooks run in order and contain all results.

1. **`01_data_and_network_construction`**: builds the Pf STRING network and a
   per-protein feature table. The STRING confidence cutoff changes the network a
   lot (size, transferred-edge share, degree distribution), so conclusions should
   be checked across cutoffs.
2. **`02_transfer_subscore_T`**: trains a model to predict an edge's transferred
   subscore *T* from conservation features (held-out R² 0.52, Spearman 0.56 on Pf).
   It is driven almost entirely by whether both proteins have orthologs in a shared
   well-studied organism. Applied to fly it still ranks edges sensibly (Spearman
   0.37), so it is used to score FlyBi edges.
3. **`03_degradation_dsd_vs_methods`**: prunes FlyBi by lowest predicted *T*
   first, which makes it look more like Pf (degree exponent 1.58 → 2.56; Pf is
   2.47), and compares how each discovery method's node scores move against random
   pruning of the same size. At 40% edges removed, PageRank moves ~2× more than
   under random pruning, while DSD moves no more than random (~0.5–0.6× in median
   % change). **DSD is the most robust to the transfer bias.**

## Layout

```
src/study_bias_pruning/   datasets, features, models, bias-aware pruning, vendored DSD
tools/                    dsd_rank.py (rank a Pf gene's partners by DSD),
                          prune_degradation.py (standalone version of notebook 03 §4)
notebooks/                01–03, with outputs
docs/DATA_SOURCES.md      the public files the pipeline expects
```

## Running

```bash
conda env create -f environment.yml && conda activate pred-t-enrichment
```

Download the inputs listed in [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) into
`data/external/`, then run the notebooks in order. Generated files go to
`data/generated/`.
