# dsd-methods

Two things, both in [`notebooks/dsd_testing.ipynb`](notebooks/dsd_testing.ipynb):

**A. A fast approximation of DSD.** Exact DSD needs an `n × n` matrix inverse,
which is impractical for the ~30k-node human interactome. Projecting the
diffusion signatures onto random *Cauchy* vectors and taking `median |ΔH|` over
the coordinates estimates the L1 DSD directly (Cauchy is 1-stable; a Gaussian
projection would estimate L2 instead). The notebook checks accuracy against exact
DSD on a subgraph as a function of embedding width, and compares runtime scaling.

**B. Local community detection.** Given seed genes for a disease:
1. *Recruit*: admit neighbours that are closer to the seeds in DSD than
   degree-matched nodes are (per-seed rank test, Simes-combined).
2. *Cluster*: split seeds + recruits into sub-communities with HDBSCAN\* on their
   DSD submatrix.

## Layout

```
src/dsd_methods/   vendored DSD, local-community and HDBSCAN* code (numpy/scipy/networkx only)
tools/             lcd_recruit.py (stage 1) and hdbscan_cluster.py (stage 2) as CLIs
notebooks/         dsd_testing.ipynb, with outputs
```

`src/dsd_methods/build_cauchy_dsd_matrix.py` precomputes the full-graph
Cauchy-L1 matrix (a batch job; the notebook loads it as a memmap if present).

## Running

```bash
conda env create -f environment.yml && conda activate dsd-methods
python tools/lcd_recruit.py BRCA1 BRCA2 BARD1 --name brca
python tools/hdbscan_cluster.py --genes-file results/lcd_runs/brca_members.txt
```

Both need the integrated human PPI graph at `data/generated/ppi_graph.gpickle`
(override with `$DSD_PPI_CACHE`); the notebook also reads disease gene sets from
`data/generated/gene_sets.json`. **These inputs are not in the repo.**
