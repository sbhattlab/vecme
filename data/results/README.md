# Results

The run records and trees behind the paper's tables and figures, read by `paper/make_tables.py`.

`<experiment>/<dataset>/<program>/<n>/` holds one record per run, `<run>.json`, and its tree, `<run>.nwk`. `<n>` is the
number of sequences; the real datasets (`silva144`, `viridian`) have no `<n>` level. Runs are named `rep<r>_seed<s>`
(dataset replicate and seed; `seed<s>` on the real datasets), with `_cap<P>`, `_rounds<k>` or `_boot<rrr>` (a bootstrap
replicate) where the experiment varies them; a few runs are named for what they are. Files that sum up several runs sit
next to the runs they cover.

| Experiment        | Datasets                               | Programs                                                                              | Written by                        | Read by `make_tables`                                                                            |
| ----------------- | -------------------------------------- | ------------------------------------------------------------------------------------- | --------------------------------- | ------------------------------------------------------------------------------------------------ |
| `scaling`         | `rnasim`, `jc10k`, `jc1k`, `yule10k`   | `vecme`, `dipper`, `fasttree_me`, `fasttree_ml`, `veryfasttree_me`, `veryfasttree_ml` | `run_benchmarks`, `run_baselines` | scaling, comparators, random_tree, scaling_methods, baseline_10k, scaling_host_memory            |
| `scaling_release` | `rnasim`, `jc10k`, `jc1k`, `yule10k`   | `vecme`                                                                               |                                   | scaling_host_memory                                                                              |
| `random_start`    | `rnasim`, `jc10k`                      | `vecme`, `fasttree_*`, `veryfasttree_*`, `fastme`                                     | `run_benchmarks`, `run_baselines` | baseline_10k                                                                                     |
| `seqlen`          | `jc10k`, `jc100k`, `jc1000k`           | `vecme`                                                                               | `run_benchmarks`                  | seqlen                                                                                           |
| `representatives` | `rnasim`, `jc10k`                      | `vecme`                                                                               | `run_benchmarks`                  | representative_sensitivity                                                                       |
| `round_limit`     | `rnasim`, `jc10k`, `yule10k`           | `vecme`                                                                               | `run_benchmarks`                  |                                                                                                  |
| `pandemic`        | `cmaple_<scale>` (CMAPLE's nine sets)  | `vecme`, `cmaple`, `maple_published`                                                  | `run_benchmarks`, `run_baselines` | maple                                                                                            |
| `calibration`     | `rnasim`, `yule10k`, `cmaple_0.0001`   | `vecme`                                                                               | `run_calibration`                 | bootstrap, calibration, pandemic_branches                                                        |
| `fastme`          | `jc10k`, `rnasim`, `jc1m`, `rna1m`     | `vecme`, `fastme`                                                                     | `run_fastme`                      | fastme, fastme_cases                                                                             |
| `gtr_fit`         | `gtr_gc` (simulated GTR+GC alignments) | `vecme`                                                                               | `run_gtr_fit_recovery`            | gtr_fit                                                                                          |
| `silva`           | `silva144`                             | `vecme`, `fasttree_me`, `fasttree_ml`                                                 | `run_silva`                       | silva_support, silva_clades, silva_organelles, silva_gtdb, silva_leaveout, silva_repeat_recovery |
| `viridian`        | `viridian`                             | `vecme`, `cmaple`, `maple_published`                                                  | `run_viridian`                    | viridian, viridian_time                                                                          |

`<program>_published`: results taken as published (trees, times), not run here.

## Run records

Every run record has these fields; a value that was not measured is `null`.

| Field                              | Content                                                                                                                                                                    |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `experiment`, `dataset`, `program` | its folders                                                                                                                                                                |
| `sequences`, `sites`               | the alignment                                                                                                                                                              |
| `replicate`, `seed`                | the dataset replicate, and the program's seed                                                                                                                              |
| `software`                         | `name`, `version` (see below), `options` (the command line, without paths)                                                                                                 |
| `hardware`                         | `gpus` (their names; `[]` on the CPU), `cpu` (model), `cpu_threads`                                                                                                        |
| `start_tree`                       | `own` (the program's default), `sample` (vecme's sample and place), `random` (a given random tree)                                                                         |
| `time_s`                           | `wall`: the whole process, timed from outside the program; the times the program reports (vecme: `total` and its stages, `read`, `start_tree`, `search`, `branch_lengths`) |
| `memory_mib`                       | `host_peak`, `gpu_peak`                                                                                                                                                    |
| `bme_length`                       | the balanced minimum-evolution length of the tree, as the program reports it                                                                                               |
| `vs_true`                          | against the true tree: `splits` (n - 3), `missed`, `missed_pct`, `counted_by`                                                                                              |
| `details`                          | anything else the program or the run recorded                                                                                                                              |

Some experiments add `vs_true_backbone` (against the splits of the 100,000-sequence tree that the larger sets expand),
`bme_length_rescored` and `true_bme_length_rescored` (lengths rescored by `bme_scores`), and `vs_reference` (against
another run's tree).

VecME's `version` is a release or the commit of a build. `before 0.1.0` marks a pre-release VecME that read the
alignment from a file packed beforehand; its `time_s.before_search` is the time to convert and load that file.

Times: `make_tables` takes each run's time from `time_s.wall` (start to exit, reading the input and writing the tree
included), else from the program's own `total`, else `before_search` plus the search stages; the tables' `timing_scope`
says which.

## Experiments

- `scaling`: five runs per size; DIPPER once at 10^6 and 10^7 sequences, FastTree and VeryFastTree up to 100,000.
  DIPPER's trees differ from run to run from 50,000 sequences up.
- `scaling_release`: one run of vecme 0.1.0 per size, without trees, for VecME's host memory (Figs S1c-S3c).
- `random_start`: 10,000 sequences from a random start tree; FastTree, VeryFastTree and FastME all start from the same
  one (every edge 0.05 long).
- `representatives`: records without trees; caps of 16 to 256 representatives and a second cap-64 run with another seed;
  lengths rescored exactly at 10,000 sequences and with a cap of 1,024 above.
- `pandemic`: `cmaple`: one run of CMAPLE 2.0.0 per set on 12 threads (`rep0_seed1`); `maple_published`: MAPLE's trees
  and times from CMAPLE's supplementary data (see `datasets/`), scored here; the hardware is not stated there.
- `fastme`: `rep<r>_b200.json`: the same case with VecME on one NVIDIA B200, the source of VecME's times in Table S3.
- `silva`: VecME's reference tree, `vecme/b200_reference.nwk` (9,183,096 leaves: every SILVA sequence, identical copies
  included, named by number; `b200_reference_leaves.tsv` gives each leaf's SILVA accession), summaries of its 100
  bootstrap replicates (support quantiles, biology, GTDB scores), and FastTree's trees of the GTDB subset.
  `vecme/silva144_dedup_tbe_per_branch.tsv.gz`: every internal branch of the tree of the distinct sequences (split size,
  length, exact and transfer support); `vecme/silva144_repeat_search_per_branch.tsv.gz`: for the same branches, whether
  each of three repeat searches (seeds 2 to 4) has the identical split (1) or not (0); `vecme/leaveout.json`: the
  leave-out series, the repeat searches and the searches without a group of sequences, each compared with the tree.
- `viridian`: VecME's tree (`vecme/seed1`); runs on one and eight GPUs (`b200_gpus1`, `b200_gpus8`); a separate run kept
  as a record only (`b200_seed1`), with 100 bootstrap replicates and repeat searches (`b200_seed2` to `b200_seed9`),
  summed up in `summary.json`, `lineages.tsv` and `resolution_by_month.tsv`. CMAPLE ran while other jobs shared the
  machine, so its time is an upper bound.
