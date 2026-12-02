# Novartis internship

Code from my internship at Novartis on protein–protein interaction (PPI) networks
and **Diffusion State Distance (DSD)**, a random-walk distance between proteins.
There are two independent projects:

| Folder | What it does |
|---|---|
| [`dsd-methods/`](dsd-methods/) | A scalable Cauchy-projection approximation of DSD, and DSD-based local community detection (seed genes → recruited neighbours → HDBSCAN\* sub-communities) on the human PPI. |
| [`pred-t-enrichment/`](pred-t-enrichment/) | Most of STRING's *P. falciparum* network is evidence transferred from orthologs in other species. Does that bias distort network-based target discovery, and is DSD robust to it? |

Each folder is self-contained: its own environment, a vendored copy of the DSD
code (so neither needs the internal SDK it came from), notebooks that hold the
results, and command-line tools. Input data is not included; each README says
what is needed.
