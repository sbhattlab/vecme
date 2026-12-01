# Results

The run records and trees of the paper's scripts, read by `paper/make_tables.py`.

`<experiment>/<dataset>/<program>/<n>/`: one record per run, `<run>.json`, and the run's tree, `<run>.nwk`. `<n>` is the
number of sequences; the real datasets (`silva144`, `viridian`) have no `<n>` level. `<run>` is `rep<r>` (a dataset
replicate) or `rep<r>_seed<s>` (and a seed), plus `_cap<P>`, `_rounds<k>` or `_boot<rrr>` (a bootstrap replicate) where
the experiment varies them; on the real datasets, `seed<s>` and `seed<s>_boot<rrr>`, and a few runs named for what they
are (`leaveout_<name>`, `gtdb_seed1`; `b200_` or `_b200`: runs on a B200 before 0.1.0). Files that sum up several runs
(summaries, per-branch tables) sit next to the runs they cover. The programs' own outputs (vecme's reports and logs,
comparisons with the true tree, scores) are in `data/work/`, under the same paths (not published); a script skips a run
whose record exists.

| Experiment        | Datasets                               | Programs                                                                              | Written by                        | Read by `make_tables`                                                                 |
| ----------------- | -------------------------------------- | ------------------------------------------------------------------------------------- | --------------------------------- | ------------------------------------------------------------------------------------- |
| `scaling`         | `rnasim`, `jc10k`, `jc1k`, `yule10k`   | `vecme`, `dipper`, `fasttree_me`, `fasttree_ml`, `veryfasttree_me`, `veryfasttree_ml` | `run_benchmarks`, `run_baselines` | scaling, comparators, random_tree, scaling_methods, baseline_10k, scaling_host_memory |
| `scaling_release` | `rnasim`, `jc10k`, `jc1k`, `yule10k`   | `vecme`                                                                               |                                   | scaling_host_memory                                                                   |
| `random_start`    | `rnasim`, `jc10k`                      | `vecme`, `fasttree_*`, `veryfasttree_*`, `fastme`                                     | `run_benchmarks`, `run_baselines` | baseline_10k                                                                          |
| `seqlen`          | `jc10k`, `jc100k`, `jc1000k`           | `vecme`                                                                               | `run_benchmarks`                  | seqlen                                                                                |
| `representatives` | `rnasim`, `jc10k`                      | `vecme`                                                                               | `run_benchmarks`                  | representative_sensitivity                                                            |
| `round_limit`     | `rnasim`, `jc10k`, `yule10k`           | `vecme`                                                                               | `run_benchmarks`                  |                                                                                       |
| `pandemic`        | `cmaple_<scale>` (CMAPLE's nine sets)  | `vecme`, `cmaple_published`, `maple_published`                                        | `run_benchmarks`, `run_baselines` | maple                                                                                 |
| `calibration`     | `rnasim`, `yule10k`, `cmaple_0.0001`   | `vecme`                                                                               | `run_calibration`                 | bootstrap, calibration, pandemic_branches                                             |
| `fastme`          | `jc10k`, `rnasim`, `jc1m`, `rna1m`     | `vecme`, `fastme`                                                                     | `run_fastme`                      | fastme, fastme_cases                                                                  |
| `gtr_fit`         | `gtr_gc` (simulated GTR+GC alignments) | `vecme`                                                                               | `run_gtr_fit_recovery`            | gtr_fit                                                                               |
| `silva`           | `silva144`                             | `vecme`, `fasttree_me`, `fasttree_ml`                                                 | `run_silva`                       | silva_support, silva_clades, silva_organelles, silva_gtdb                             |
| `viridian`        | `viridian`                             | `vecme`, `cmaple`, `maple_published`                                                  | `run_viridian`                    | viridian, viridian_time                                                               |

`<program>_published`: results taken as published (trees, times), not run here.

## Run records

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

Times: every program is timed as one process from outside, from its start to its exit (`time_s.wall`, by the script that
runs it), reading the input and writing the tree included, and nothing else (no scoring, no memory sampling).
`make_tables` gives each run its whole-run time: that, else the program's own clock (`total`: reading the input to the
tree written), else, for the runs before 0.1.0, `before_search` (converting the input file and loading it onto the GPU,
timed from outside on the same hardware: `load_b200.json` next to the runs) plus the start tree, search and branch
lengths; `timing_scope` says which.

## Experiments

Hardware named "the workstation": an AMD Ryzen Threadripper PRO 5995WX (64 cores) with an NVIDIA RTX A6000. "Before
0.1.0": an earlier implementation of VecME's search, not the released program, which reads the alignment from a binary
file packed beforehand; its records keep the run's own fields under `details.recorded`, and the run driver's start and
done stamps (1 s resolution) under `details.driver_stamps_s`, which are no whole-process time: they also hold a
GPU-memory sampler and the scoring against the true tree. vecme versions are given with the commit of the build;
`-dirty` marks a build with local changes.

- `scaling`:
  - `vecme`: before 0.1.0, one NVIDIA B200 and 12 CPU threads per run, 25 to 27 November 2026; 5 runs per size.
  - `dipper`: DIPPER 0.1.5 on one NVIDIA B200 with 12 CPU threads, 26 November 2026; 5 runs per size up to 100,000
    sequences, one at 10^6 and 10^7. The RNASim run at 10^6 finished at the third attempt (the first two stopped with
    "Cluster ... is larger than backbone size"); DIPPER's trees differ from run to run from 50,000 sequences up.
  - GPU memory (`gpu_peak`) of both: the peak of `nvidia-smi` memory.used, read every 20 ms, minus the reading before
    the start.
  - `fasttree_*`, `veryfasttree_*`: FastTree 2.2.0 (double precision) and VeryFastTree (version not recorded), 64
    threads on one node of a CPU cluster (CPU model not recorded), up to 100,000 sequences; wall time and memory from
    GNU time.
- `scaling_release`: `vecme`: vecme 0.1.0 on one NVIDIA B200 with 12 CPU threads, 30 November 2026, on the FASTA files
  DIPPER read, one run per size (`rep0`); whole run timed from outside; no trees kept. Figs S1c-S3c take VecME's host
  memory from these runs, as vecme reads the FASTA itself (the runs before 0.1.0 read a packed file).
- `random_start`: `vecme`: the B200 runs above, from a random start tree (10,000 sequences); FastTree, VeryFastTree and
  FastME (version not recorded) from one random start tree (every edge 0.05 long), as above.
- `seqlen`: vecme 0.1.0 on the workstation's GPU, 24 November 2026. Table S9 takes the RF distance and the length
  difference from the same runs.
- `representatives`: before 0.1.0, one NVIDIA B200 and 12 CPU threads per run, records without trees: five replicates at
  10,000 and 100,000 sequences and one at 10^6, each with the caps 16 to 256 (seed r + 1) and a second cap-64 run (seed
  r + 11); lengths rescored exactly at 10,000 sequences and with a cap of 1,024 representatives above.
- `pandemic`: `vecme`: vecme 0.1.0 on the workstation's GPU, 29 November 2026. `cmaple_published`, `maple_published`:
  CMAPLE's and MAPLE's trees and logs in CMAPLE's supplementary data (see `datasets/`), scored here; their times are
  CMAPLE's own "Runtime" and MAPLE's process wall time, on hardware not stated there.
- `calibration`: vecme 0.1.0 on the workstation (GPU or CPU, as each record gives), 24 to 26 November 2026, builds of
  several commits; reports of the bootstrap and repeat runs give no devices or memory.
- `fastme`: vecme 0.1.0 on the workstation's GPU with 12 CPU threads, one run at a time; FastME 2.1.6.3 on one CPU
  thread of the workstation, 16 cases at once; 26 to 30 November 2026. `rep<r>_b200.json`: the same case with VecME
  before 0.1.0 on one NVIDIA B200 (27 November 2026), of which Table S3 takes VecME's times; its FastME times come from
  another machine and are not used.
- `gtr_fit`: VecME's GTR+GC fit on an NVIDIA RTX A6000 (version not recorded).
- `silva`: before 0.1.0, one NVIDIA B200 per run: the reference tree and 100 bootstrap replicates, as summaries (support
  quantiles, biology, GTDB scores); FastTree's trees of the GTDB subset (machine and version not recorded). The
  reference tree itself is `vecme/b200_reference.nwk`: 9,183,096 leaves, every SILVA sequence including identical
  copies, named by number; `b200_reference_leaves.tsv` gives each leaf's SILVA accession.
- `viridian`: `vecme/seed1`: vecme 0.1.0 on the workstation's GPU, 29 November 2026; `vecme/b200_gpus1`, `b200_gpus8`:
  before 0.1.0, on one and on eight NVIDIA B200, 24 and 25 November 2026; `cmaple`: CMAPLE 2.0.0 with 12 threads on the
  workstation while other jobs ran (its time is an upper bound); `maple_published`: MAPLE's tree as published.
  `vecme/b200_seed1` (the tree), `b200_seed1_boot<rrr>` (100 bootstrap replicates), `b200_seed2` to `b200_seed9` (repeat
  searches): before 0.1.0, one NVIDIA B200 per run, records without trees; `summary.json`, `lineages.tsv` and
  `resolution_by_month.tsv` sum them up.
