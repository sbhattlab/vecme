# data

What the paper's scripts ([paper/README.md](../paper/README.md)) download and write, run from the repository root.
Git-ignored except the READMEs; the scripts make the folders as they go.

- `datasets/`: the inputs, downloaded and simulated ([datasets/README.md](datasets/README.md))
- `results/`: the `run_*` scripts' run records and trees, read by `make_tables` ([results/README.md](results/README.md))
- `work/`: the programs' own outputs (reports, logs, comparisons), under the paths of `results/`; not published
- `tables/`: the tables and the figures' data (`make_tables`), read by `plots/`
