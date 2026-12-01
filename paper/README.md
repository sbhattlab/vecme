# Reproducing the paper

The paper's analyses are Python scripts in this folder, run from the repository root through pixi tasks of the `paper`
environment, which also has the comparison programs FastME, FastTree, VeryFastTree and CMAPLE; MAPLE and DIPPER, which
pixi does not provide, are installed into `extern/` by the task `install_baselines` (`scripts/install_baselines.sh`).
Each script writes into `data/` ([data/README.md](../data/README.md)); the figures are scripts in `plots/`.

```bash
pixi run build              # build/vecme and the paper's tools (paper/tools: bme_scores, eval_cmaple_rf, ...)
pixi install -e paper
pixi run -e paper install_baselines   # MAPLE and DIPPER (built with the pixi environment dipper)
pixi run -e paper check-paper
```

`check-paper` runs every script on tiny simulated inputs, on the CPU, in about a minute (CI runs it); the plots, whose
tables need the full runs, only with `--help`. The full runs take hours to days on GPUs. Every script skips the runs
whose outputs exist (`--overwrite` reruns them), so it can be stopped and started again, and its options split the work
(`--sets`, `--sizes`, `--replicates`, `--steps`, ...). Each task passes its arguments to the script, and each script's
`--help` lists its options, inputs and outputs:

```bash
pixi run -e paper run_benchmarks --help
```

The scripts that run vecme use the GPU if one is found (`--accelerator`, `--devices`, as vecme's `-a` and `-d`).

The tasks, in the order they run:

1. [Download the datasets](#download-the-datasets): `download_data`
2. [Simulate the datasets](#simulate-the-datasets): `simulate_data`
3. [Benchmarks](#benchmarks): `run_benchmarks`
4. [Comparison programs](#comparison-programs): `run_baselines`
5. [FastME comparison](#fastme-comparison): `run_fastme`
6. [Bootstrap calibration](#bootstrap-calibration): `run_calibration`
7. [GTR+GC fit recovery](#gtrgc-fit-recovery): `run_gtr_fit_recovery`
8. [SILVA 144](#silva-144): `run_silva`
9. [SARS-CoV-2 genomes](#sars-cov-2-genomes): `run_viridian`
10. [Tables](#tables): `make_tables`
11. [Figures](#figures): `plots/`

## Download the datasets

- **Command:** `pixi run -e paper download_data`
- **Requires:** `curl`; about 25 GB of disk (SILVA's alignment: 20 GB)
- **Inputs:** the deposits' URLs (RNASim, SILVA 144, CMAPLE, Viridian)
- **Outputs:** `data/datasets/<source>/`, with `download_<source>.json`

Fetches each file unless a copy with the deposit's size and MD5 exists, and extracts from the zips the files the scripts
read. `--sources` picks the datasets; `--sources silva144-arb` adds SILVA's ARB database (7.2 GB), needed only by
`run_silva`'s gtdb step; `--dry-run` prints what would be fetched.

## Simulate the datasets

- **Command:** `pixi run -e paper simulate_data`
- **Requires:** `pixi run build` (`sim_jc69_fast`); `download_data --sources rnasim`
- **Inputs:** `data/datasets/rnasim/aln_dna.fa.xz`, `true_topo.tree`
- **Outputs:** `data/datasets/<set>/<n>/rep<r>.fa`, `rep<r>.true.nwk`, `rep<r>.random_start.nwk`; the same files in
  `data/datasets/fastme/<set>/<n>/`

The simulated sets of the scaling, comparison, sequence-length, representative, FastME and calibration tables, with the
paper's generators and seeds: RNASim subsets (`rnasim`), JC69 sequences on their trees (`jc10k`, `jc1k`, `jc100k`,
`jc1000k`) and on Yule trees (`yule10k`), from 1,000 to 10^7 sequences (`--sets`, `--sizes`, `--replicates`). The FastME
comparison's sets (`fastme`) are subsets, as the paper's: `jc10k` and `rnasim` of the 10^4-sequence sets, `jc1m` and
`rna1m` of the 10^6-sequence sets.

## Benchmarks

- **Command:** `pixi run -e paper run_benchmarks`
- **Requires:** `pixi run build` (`vecme`, `bme_scores`, `eval_cmaple_rf`); `simulate_data`;
  `download_data --sources cmaple` (pandemic sets)
- **Inputs:** `data/datasets/<set>/<n>/rep<r>.fa`, `rep<r>.true.nwk`; `data/datasets/cmaple/simulated/`
- **Outputs:** `data/results/<experiment>/<set>/vecme/<n>/rep<r>_seed<s>.{json,nwk}`: each run's record (with its RF
  distance to the true tree) and tree; vecme's own outputs in `data/work/`

vecme (`-m JC69`) on the simulated sets, scored against their true trees. `--experiments`: `scaling`, `random_start`,
`seqlen`, `representatives`, `round_limit`, `pandemic` (default: all), each with the paper's sets, sizes, replicates and
seeds.

## Comparison programs

- **Command:** `pixi run -e paper run_baselines --run FAMILY ...`
- **Requires:** `pixi run build` (`eval_cmaple_rf`); `simulate_data`, `download_data --sources cmaple`, and for
  `--run dipper` the DIPPER program (`--dipper`, e.g. `extern/dipper/bin/dipper`: `install_baselines`)
- **Inputs:** the simulated sets and `data/datasets/cmaple/simulated/`
- **Outputs:** `data/results/<experiment>/<set>/<program>/<n>/rep<r>.{json,nwk}`: each run's record and tree, in the
  experiments `scaling` (`default`, `dipper`), `random_start` and `pandemic` (`cmaple`, `maple`)

FastTree, VeryFastTree, FastME, DIPPER, MAPLE and CMAPLE, each tree scored against the true tree. `--run` takes the
families `default`, `random_start`, `dipper`, `cmaple` (CMAPLE run here) and `maple` (MAPLE's published trees).

## FastME comparison

- **Command:** `pixi run -e paper run_fastme`
- **Requires:** `pixi run build` (`vecme`, `bme_scores`); `simulate_data --sets fastme`
- **Inputs:** `data/datasets/fastme/<set>/<n>/rep<r>.fa`, `rep<r>.true.nwk`, `rep<r>.random_start.nwk`
- **Outputs:** `data/results/fastme/<set>/<n>/rep<r>.json`, one record per case (both programs, every start); the trees
  and the programs' outputs in `data/work/fastme/`

vecme and FastME on the same JC69 distance matrix, from their own and from the same random start trees, every tree
rescored exactly.

## Bootstrap calibration

- **Command:** `pixi run -e paper run_calibration`
- **Requires:** `pixi run build`; `simulate_data` (`rnasim` at 10^5 and 10^6, `yule10k` at 10^6, replicate 0);
  `download_data --sources cmaple`; `run_baselines --run cmaple` (CMAPLE's tree)
- **Inputs:** `data/datasets/<set>/<n>/rep0.fa`, `rep0.true.nwk`; `data/datasets/cmaple/simulated/` (the 100K set and
  MAPLE's tree); `data/results/pandemic/cmaple_0.0001/cmaple/100000/rep0_seed1.nwk` (CMAPLE's tree)
- **Outputs:** `data/results/calibration/<set>/vecme/<n>/`: the runs' records and trees, the per-branch tables and the
  summaries; vecme's outputs and the supports in `data/work/calibration/`

The supports of a reference tree's branches from 64 bootstrap replicates and from 8 repeat searches, against the true
tree. `--steps ref boot seed score`; `--replicates A-B` spreads the bootstrap over jobs.

## GTR+GC fit recovery

- **Command:** `pixi run -e paper run_gtr_fit_recovery`
- **Requires:** `pixi run build` (`vecme`)
- **Inputs:** none (alignments simulated with the paper's settings and seeds)
- **Outputs:** `data/results/gtr_fit/gtr_gc/vecme/<sequences>/recovery.tsv`, one row per alignment; vecme's reports in
  `data/work/gtr_fit/`

vecme's GTR+GC fit (`-m GTR+GC --max-rounds 0`, on the CPU) on alignments of 1,000 sequences simulated under GTR with
gamma rates, compared with the true shape and exchangeabilities.

## SILVA 144

- **Command:** `pixi run -e paper run_silva`
- **Requires:** `pixi run build` (`vecme`, `reattach_left_out`); `download_data --sources silva144`; for the gtdb step,
  SILVA's ARB database dumped as text with ARB's tools (`--arb-dump`; ARB is not in the pixi environments)
- **Inputs:** `data/datasets/silva144/SILVA_144_SSURef_tax_silva_full_align_trunc.fasta.gz`
- **Outputs:** `data/results/silva/silva144/`: the runs' records and trees and the summaries; the searched sequences and
  the programs' outputs in `data/work/silva/`

`--steps`, in order: `distinct` (the columns and sequences searched), `tree` (`-m GTR+GC`), `replicates` (the bootstrap;
`--replicates A-B` spreads it over jobs), `supports`, `records`, `leaveout`, `gtdb`.

## SARS-CoV-2 genomes

- **Command:** `pixi run -e paper run_viridian`
- **Requires:** `pixi run build`; `download_data --sources viridian`
- **Inputs:** `data/datasets/viridian/12733488/extracted/*.maple`, `data/datasets/viridian/15546527/*.jsonl.zip`,
  `data/datasets/viridian/alias_key.json` (the Pango alias key, for the records step)
- **Outputs:** `data/results/viridian/viridian/`: the runs' records and trees and the summaries; the programs' outputs
  in `data/work/viridian/`

`--steps`, in order: `maple` (MAPLE's tree and each genome's lineage and date), `tree` (`-m JC69`), `replicates` (the
bootstrap; `--replicates A-B`), `repeats` (repeat searches), `supports`, `records`.

## Tables

- **Command:** `pixi run -e paper make_tables`
- **Requires:** the `run_*` scripts' results
- **Inputs:** `data/results/` (the layout and the run records: [data/results/README.md](../data/results/README.md))
- **Outputs:** `data/tables/tableS<N>_<name>.md` (one Markdown table per supplementary table) and
  `data/tables/<name>.tsv` (the figures' data)

Every table of the paper (`--tables`; default: all).

| Table                                                         | `--tables`                   | Pipeline dependency               | Reads (`data/results/`)     |
| ------------------------------------------------------------- | ---------------------------- | --------------------------------- | --------------------------- |
| S1: sensitivity to the cap on representatives                 | `representative_sensitivity` | `run_benchmarks`                  | `representatives/`          |
| S2: recovery of the GTR+GC parameters                         | `gtr_fit`                    | `run_gtr_fit_recovery`            | `gtr_fit/`                  |
| S3: VecME and FastME on the same distance matrices            | `fastme`                     | `run_fastme`                      | `fastme/`                   |
| S4: RF error and time of VecME by size, RNASim and JC         | `scaling`                    | `run_benchmarks`                  | `scaling/`                  |
| S5: VecME, CMAPLE and MAPLE on the simulated pandemic sets    | `maple`                      | `run_benchmarks`, `run_baselines` | `pandemic/`                 |
| S6: bootstrap support and repeat searches                     | `bootstrap`                  | `run_calibration`                 | `calibration/`              |
| S7: every method on the RNASim and JC alignments              | `comparators`                | `run_benchmarks`, `run_baselines` | `scaling/`                  |
| S8: recovery from a random start tree, 10,000 sequences       | `baseline_10k`               | `run_benchmarks`, `run_baselines` | `scaling/`, `random_start/` |
| S9: error against alignment length                            | `seqlen`                     | `run_benchmarks`                  | `seqlen/`                   |
| S10: every method on the random-tree JC alignments            | `random_tree`                | `run_benchmarks`, `run_baselines` | `scaling/`                  |
| S11: SARS-CoV-2 branches shared with MAPLE, and their support | `viridian`                   | `run_viridian`                    | `viridian/`                 |
| S12: named variants in the SARS-CoV-2 tree                    | `viridian`                   | `run_viridian`                    | `viridian/`                 |
| S13: resolution of the SARS-CoV-2 tree by support threshold   | `viridian`                   | `run_viridian`                    | `viridian/`                 |
| S14: SILVA 144 transfer support by split size                 | `silva_support`              | `run_silva`                       | `silva/`                    |
| S15: agreement of the SILVA 144 tree with the GTDB taxonomy   | `silva_gtdb`                 | `run_silva`                       | `silva/`                    |

## Figures

- **Command:** `pixi run -e paper <script>`, e.g. `pixi run -e paper fig2a_scaling_time`; `pixi run -e paper fig2`,
  `fig3` and `fig4` draw a whole figure (Fig. 2 with Figs S1-S4)
- **Requires:** `make_tables`
- **Inputs:** `data/tables/<name>.tsv`
- **Outputs:** `img/fig2/` (Fig. 2 with Figs S1-S4), `img/fig3/` (Fig. 3) and `img/fig4/` (Fig. 4): `<figure>.pdf`,
  `<figure>.svg`, `<figure>.png`

| Figure                                                             | Script                          | Pipeline dependency               | Reads                                                           |
| ------------------------------------------------------------------ | ------------------------------- | --------------------------------- | --------------------------------------------------------------- |
| 2a: time of every method on the RNASim alignments                  | `fig2a_scaling_time`            | `run_benchmarks`, `run_baselines` | `scaling_methods.tsv`                                           |
| 2b: RF error of VecME against FastME, per alignment                | `fig2b_fastme`                  | `run_fastme`                      | `fastme_cases.tsv`                                              |
| 2c: RF error of every method on the random-tree JC alignments      | `fig2c_random_trees`            | `run_benchmarks`, `run_baselines` | `scaling_methods.tsv`                                           |
| 2d: RF error on 1,000 and 10,000 sites                             | `fig2d_seqlen_effect`           | `run_benchmarks`, `run_baselines` | `scaling_methods.tsv`                                           |
| 3a: time and RF error of VecME, CMAPLE and MAPLE, pandemic         | `fig3a_pandemic_speed_accuracy` | `run_benchmarks`, `run_baselines` | `maple.tsv`                                                     |
| 3b: time to the SARS-CoV-2 tree, VecME, CMAPLE and MAPLE           | `fig3b_sarscov2_time`           | `run_viridian`                    | `viridian_time.tsv`                                             |
| 3c: genomes per month by variant; resolution of the tree           | `fig3c_sarscov2_resolution`     | `run_viridian`                    | `viridian_resolution.tsv`                                       |
| 4a: the SILVA 144 tree reduced to major clades: support, depths    | `fig4a_silva_clades`            | `run_silva`                       | `silva_clades.tsv`, `silva_clade_paths.tsv`                     |
| 4b: SILVA 144 branches by support class and split size             | `fig4b_silva_support`           | `run_silva`                       | `silva_support.tsv`                                             |
| 4c: mean F1 of the GTDB taxa by rank, four trees                   | `fig4c_gtdb_recovery`           | `run_silva`                       | `silva_gtdb.tsv`                                                |
| 4d: share of each SILVA group placed within Eukaryota, by size     | `fig4d_silva_organelles`        | `run_silva`                       | `silva_organelles.tsv`                                          |
| 4e: ΔRF of the SILVA leave-out series, by kind and share left out  | `fig4e_silva_leaveout`          | `run_silva`                       | `silva_leaveout.tsv`                                            |
| 4f: SILVA branches recovered by a repeat search, by exact support  | `fig4f_silva_repeat_recovery`   | `run_silva`                       | `silva_repeat_recovery.tsv`                                     |
| S1-S3: time, RF error, host and GPU memory of every method         | `figS1_3_scaling`               | `run_benchmarks`, `run_baselines` | `scaling_methods.tsv`, `scaling_host_memory.tsv`, `scaling.tsv` |
| S4: ROC (a) and branches in the true tree (b) by bootstrap support | `figS4_bootstrap_calibration`   | `run_calibration`                 | `roc.tsv`, `calibration.tsv`                                    |

`figS1_3_scaling` writes one figure per dataset (S1: RNASim, S2: JC10k, S3: random-tree JC), e.g.
`img/fig2/figS2_scaling.pdf`.
