# data

What the paper's scripts ([paper/README.md](../paper/README.md)) download and write, run from the repository root.
Everything here is git-ignored except this file; the scripts make the folders as they go.

```text
data/
├── datasets/<name>/        inputs: downloads (download_data) and simulated sets (simulate_data)
├── results/<experiment>/   the run_* scripts' records and trees, read by make_tables
├── work/<experiment>/      the programs' own outputs (reports, logs, comparisons)
└── tables/                 the tables and the figures' data (make_tables), read by plots/
```

## datasets/

| Folder                                     | Written by      | Contents                                                                                                                                                                                                                                                          | Source, version, licence                                                                                          | Cite                                                                                                                                                                 |
| ------------------------------------------ | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rnasim/`                                  | `download_data` | `aln_dna.fa.xz`, `true_topo.tree`: RNASim's 200,000 sequences (1,596 sites) and their true tree, the source of every RNASim and JC set                                                                                                                            | apples2-data, commit `5f8de20`; no licence stated                                                                 | Balaban et al. 2022, doi:10.1111/1755-0998.13527; the simulator: Guo et al. 2009, doi:10.48550/arXiv.0912.2326                                                       |
| `rnasim/<n>/`                              | `simulate_data` | `rep<r>.fa`, `rep<r>.true.nwk`, `rep<r>.random_start.nwk`: n of RNASim's sequences and the tree they induce; above 10^5, replicate 0 at 10^5 with each leaf expanded                                                                                              | made from `rnasim/`                                                                                               | as `rnasim/`                                                                                                                                                         |
| `jc10k/<n>/`                               | `simulate_data` | the same files: JC69 sequences of 10,000 sites simulated on the trees of `rnasim/<n>/` (branch lengths / 3,200)                                                                                                                                                   | made from `rnasim/`                                                                                               | as `rnasim/`                                                                                                                                                         |
| `jc1k/<n>/`, `jc100k/<n>/`, `jc1000k/<n>/` | `simulate_data` | JC69 sequences of 1,000, 100,000 and 1,000,000 sites on the same trees (sequence-length tables)                                                                                                                                                                   | made from `rnasim/`                                                                                               | as `rnasim/`                                                                                                                                                         |
| `yule10k/<n>/`                             | `simulate_data` | JC69 sequences of 10,000 sites on Yule trees (height 0.2 at 10^6 leaves)                                                                                                                                                                                          | simulated                                                                                                         |                                                                                                                                                                      |
| `fastme/<set>/<n>/`                        | `simulate_data` | the same files for the FastME comparison: n sequences of `jc10k/10000/` or `rnasim/10000/` of the same replicate (`jc10k`, `rnasim`), or of `jc10k/1000000/` or `rnasim/1000000/` (`jc1m`, `rna1m`), the true tree restricted to them, a rooted random start tree | made from `jc10k/`, `rnasim/`                                                                                     | as `rnasim/`                                                                                                                                                         |
| `silva144/`                                | `download_data` | `SILVA_144_SSURef_tax_silva_full_align_trunc.fasta.gz`: the aligned sequences with their taxonomy; with `--sources silva144-arb`, the ARB database `SILVA_144_SSURef_opt.arb.gz` (GTDB labels, read by `run_silva`'s gtdb step)                                   | SILVA release 144, SSU Ref; CC BY 4.0 (GTDB: CC BY-SA 4.0)                                                        | Chuvochina et al. 2026, doi:10.1093/nar/gkaf1247; dataset doi:10.82364/144/SSU/Ref/FASTA/aligned; ARB: Westram et al. 2011, doi:10.1002/9781118010518.ch46, and GTDB |
| `cmaple/`                                  | `download_data` | `SupplementaryData.zip`; `simulated/`: the nine pandemic sets extracted from it (`.maple` alignments, true trees, CMAPLE's and MAPLE's trees and logs)                                                                                                            | CMAPLE's supplementary data, version 1.0.0, doi:10.5281/zenodo.11003148 (later versions lack the sets); CC BY 4.0 | Ly-Trong et al. 2024, doi:10.1093/molbev/msae134                                                                                                                     |
| `viridian/`                                | `download_data` | `12733488/`: the 2M SARS-CoV-2 genomes (`.maple`, extracted from the zip); `15546527/`: MAPLE's tree with each genome's lineage and date (`.jsonl.zip`); `alias_key.json`: the Pango alias key, pango-designation `dbfab0d`                                       | doi:10.5281/zenodo.12733488 and doi:10.5281/zenodo.15546527; CC BY 4.0; alias key: CC BY-NC 4.0                   | De Maio et al. 2025, doi:10.1038/s41586-025-09567-x; Pango: Rambaut et al. 2020, doi:10.1038/s41564-020-0770-5                                                       |

- Each source's `download_<source>.json`, in its folder: the URL, size and MD5 of every file, and when it was checked.
- Simulated sets: `<n>` is the number of sequences, `<r>` the replicate (0-4); `simulate_data --help` gives the sizes,
  generators and seeds of each set.

## results/

`results/<experiment>/<dataset>/<program>/<n>/`: one record per run, `<run>.json`, and the run's tree, `<run>.nwk`.
`<n>` is the number of sequences; the real datasets (`silva144`, `viridian`) have no `<n>` level. `<run>` is `rep<r>` (a
dataset replicate) or `rep<r>_seed<s>` (and a seed), plus `_cap<P>`, `_rounds<k>` or `_boot<rrr>` (a bootstrap
replicate) where the experiment varies them; on the real datasets, `seed<s>` and `seed<s>_boot<rrr>`, and a few runs
named for what they are (`leaveout_<name>`, `gtdb_seed1`, `b200_gpus8`). Files that sum up several runs (summaries,
per-branch tables) sit next to the runs they cover. The programs' own outputs (vecme's reports and logs, comparisons
with the true tree, scores) are in `work/`, under the same paths; a script skips a run whose record exists.

| Experiment        | Datasets                                          | Programs                                                                              | Written by                        | Read by `make_tables`                                            |
| ----------------- | ------------------------------------------------- | ------------------------------------------------------------------------------------- | --------------------------------- | ---------------------------------------------------------------- |
| `scaling`         | `rnasim`, `jc10k`, `jc1k`, `yule10k`              | `vecme`, `dipper`, `fasttree_me`, `fasttree_ml`, `veryfasttree_me`, `veryfasttree_ml` | `run_benchmarks`, `run_baselines` | scaling, comparators, random_tree, scaling_methods, baseline_10k |
| `random_start`    | `rnasim`, `jc10k`                                 | `vecme`, `fasttree_*`, `veryfasttree_*`, `fastme`                                     | `run_benchmarks`, `run_baselines` | baseline_10k                                                     |
| `seqlen`          | `jc100k`, `jc1000k` (`jc10k`: the `scaling` runs) | `vecme`                                                                               | `run_benchmarks`                  | seqlen                                                           |
| `representatives` | `rnasim`, `jc10k`                                 | `vecme`                                                                               | `run_benchmarks`                  | representative_sensitivity                                       |
| `round_limit`     | `rnasim`, `jc10k`, `yule10k`                      | `vecme`                                                                               | `run_benchmarks`                  |                                                                  |
| `pandemic`        | `cmaple_<scale>` (CMAPLE's nine sets)             | `vecme`, `cmaple`, `maple`, `cmaple_published`, `maple_published`                     | `run_benchmarks`, `run_baselines` | maple                                                            |
| `calibration`     | `rnasim`, `yule10k`, `cmaple_0.0001`              | `vecme`                                                                               | `run_calibration`                 | bootstrap, calibration, pandemic_branches                        |
| `fastme`          | `jc10k`, `rnasim`, `jc1m`, `rna1m`                | `vecme`, `fastme`                                                                     | `run_fastme`                      | fastme, fastme_cases                                             |
| `gtr_fit`         | the GTR+G test alignments                         | `vecme`                                                                               | `run_gtr_fit_recovery`            | gtr_fit                                                          |
| `silva`           | `silva144`                                        | `vecme`, `fasttree_me`, `fasttree_ml`                                                 | `run_silva`                       | silva_support, silva_clades, silva_organelles, silva_gtdb        |
| `viridian`        | `viridian`                                        | `vecme`, `cmaple`, `maple_published`                                                  | `run_viridian`                    | viridian, viridian_time                                          |

`<program>_published`: results taken as published (trees, times), not run here.

### Run records

Every run record has these fields; a value that was not measured is `null`.

| Field                              | Content                                                                                                                                                                    |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `experiment`, `dataset`, `program` | its folders                                                                                                                                                                |
| `sequences`, `sites`               | the alignment                                                                                                                                                              |
| `replicate`, `seed`                | the dataset replicate, and the program's seed                                                                                                                              |
| `software`                         | `name`, `version`, `options` (the command line, without paths)                                                                                                             |
| `hardware`                         | `gpus` (their names; `[]` on the CPU), `cpu` (model), `cpu_threads`                                                                                                        |
| `start_tree`                       | `own` (the program's default), `sample` (vecme's sample and place), `random` (a given random tree)                                                                         |
| `time_s`                           | `wall`: the whole process, timed from outside the program; the times the program reports (vecme: `total` and its stages, `read`, `start_tree`, `search`, `branch_lengths`) |
| `memory_mib`                       | `host_peak`, `gpu_peak`                                                                                                                                                    |
| `bme_length`                       | the balanced minimum-evolution length of the tree, as the program reports it                                                                                               |
| `vs_true`                          | against the true tree: `splits` (n - 3), `missed`, `missed_pct`, `counted_by`                                                                                              |
| `details`                          | anything else the program or the run recorded                                                                                                                              |

Where the experiment needs them: `vs_true_backbone` (the same on the splits of the 100,000-sequence tree that the larger
sets expand), `bme_length_rescored` (`value`, `cap`: by `bme_scores`), `true_bme_length_rescored`, `vs_reference`
(`run`, `missed_pct`: against another run's tree).
