"""Every table of the paper and the data behind its figures,
from the raw results (Tables S1-S15; Figs 2-4, S1-S5).

Inputs:  data/results/<experiment>/<set>/<program>/<n>/   the run records (data/results/README.md):
           scaling/, random_start/, seqlen/,              one per run, <run>.json
           representatives/, pandemic/
           fastme/<set>/<n>/rep<r>.json                   one record per case (run_fastme.py)
           calibration/, gtr_fit/, silva/, viridian/      the experiments' records and summaries
                                                          (the run_*.py scripts)
Options: --results-dir, --tables-dir, --tables (default: all), --overwrite
Flow:    each table
           |
           v
         its results -> a table                           (a table whose results are missing or
           |                                              incomplete is skipped, with a note; the
           |                                              exit status is then 1)
           v
         data/tables/tableS<N>_<name>.md (df.to_markdown), and the data a figure reads as a .tsv
Outputs: data/tables/tableS<N>_<name>.md, numbered as in the supplement:
         S1 representative_sensitivity, S2 gtr_fit, S3 fastme, S4 scaling, S5 maple, S6 bootstrap,
         S7 comparators, S8 baseline_10k, S9 seqlen, S10 random_tree, S11 viridian_support,
         S12 viridian_variants, S13 viridian_thresholds, S14 silva_support, S15 silva_gtdb;
         data/tables/<data>.tsv, the figures' data: scaling, maple, calibration, roc,
         silva_support, silva_gtdb, scaling_methods, scaling_host_memory, fastme_cases, silva_clades,
         silva_clade_paths, silva_organelles, silva_leaveout, silva_repeat_recovery,
         viridian_substitutions, viridian_resolution, viridian_time, pandemic_branches

    pixi run -e paper python -m paper.make_tables
    pixi run -e paper python -m paper.make_tables --tables scaling maple --overwrite
"""

# pylint: disable=redefined-outer-name

import json
import re
import sys

from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path

import numpy as np
import pandas as pd

from paper._config import DEFAULT_RESULTS_DIR, DEFAULT_TABLES_DIR
from paper.utils import read_json, run_folder

SIZES_EXPANDED = (
    1_000_000  # from here on, the PASTA-tree datasets expand the 100,000-leaf alignment (backbone)
)
BACKBONE_SIZE = 100_000
FASTME_RAND_MAX_N = 5_000  # run_fastme.py runs the random-start arm only up to this size
# The FastME comparison's sets, by their names in Table S3
FASTME_SETS = {"jc10k": "JC", "jc1m": "JC subsets", "rnasim": "RNASim", "rna1m": "RNASim subsets"}
DATASETS = {"rnasim": "RNASim", "jc10k": "JC"}
# The runs each simulated set must have: its sizes; at each, REPLICATES runs of every method,
# except DIPPER (once from DIPPER_ONCE_FROM on) and the CPU programs (not run above CPU_LARGEST)
SIZES = (1_000, 5_000, 10_000, 50_000, 100_000, 1_000_000, 10_000_000)
SET_SIZES = {"rnasim": SIZES, "jc10k": SIZES, "yule10k": SIZES, "jc1k": (10_000,)}
REPLICATES = 5
DIPPER_ONCE_FROM = 1_000_000
CPU_LARGEST = 100_000
COMPARED = ["P2V", "DIPPER", "FastTree-ME", "VFT-ME", "FastTree-ML", "VFT-ML"]
# What a run's time covers (timing_scope): the whole run, from reading the input to the tree, for every
# program: timed from outside (WALL), by the program's own clock (TOTAL), or, for the runs before
# vecme 0.1.0, converting and loading the input (timed from outside on the same GPU) plus the search
WALL = "whole run, timed from outside: start-up, reading the input, the search, writing the tree"
TOTAL = "whole run by the program's own clock: reading the input, the search, writing the tree"
LOADED = "whole run: converting and loading the input (timed from outside), then the search"
SD = "sample SD (ddof=1); blank for one measurement"

GPU_MODELS = {
    "NVIDIA H200": "H200",
    "NVIDIA H100 80GB HBM3": "H100",
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": "RTX PRO 6000",
}
# Program folder of the run records -> short key of the method (the plots use the same keys)
METHODS = {
    "vecme": "P2V",
    "dipper": "DIPPER",
    "fasttree_me": "FastTree-ME",
    "veryfasttree_me": "VFT-ME",
    "fasttree_ml": "FastTree-ML",
    "veryfasttree_ml": "VFT-ML",
    "fastme": "FastME",
    "cmaple": "CMAPLE",
    "maple_published": "MAPLE",
}
REFERENCE_CAP = 64  # the cap on representatives the others are compared with (Table S1)

# The summaries of run_calibration.py in calibration/ (Table S6, Fig. S4)
RNASIM_SUMMARY = "rnasim/vecme/rnasim_bootstrap_calibration_summary.json"  # 10^5 and 10^6
PANDEMIC_SUMMARY = "cmaple_0.0001/vecme/100000/maple_bootstrap_calibration_summary.json"
RANDOM_TREE_SUMMARY = "yule10k/vecme/1000000/calibration_1000000.json"
# Fig. S4: the calibration sets drawn (name, sequences, summary in calibration/, keys to the entry,
# per-branch table of the bootstrap in calibration/); the summaries' reliability bins (S4b) and the
# per-branch tables (the ROC of S4a) come from the same runs of run_calibration.py
CALIBRATION_SETS = (
    (
        "RNASim",
        1_000_000,
        RNASIM_SUMMARY,
        ("N1M_boot",),
        "rnasim/vecme/1000000/rnasim_1000000_boot_branches.tsv",
    ),
    (
        "SARS-CoV-2-like simulation",
        100_000,
        PANDEMIC_SUMMARY,
        (),
        "cmaple_0.0001/vecme/100000/maple_00001_100000_boot_branches.tsv",
    ),
    (
        "Random tree",
        1_000_000,
        RANDOM_TREE_SUMMARY,
        (),
        "yule10k/vecme/1000000/yule10k_1000000_boot_branches.tsv",
    ),
)
# Fig. 3b: the time to a tree of the Viridian genomes. Ours: the tree step of run_viridian.py, and
# runs on one and eight B200 GPUs recorded in B200_VIRIDIAN (one: vecme 0.1.0, timed from
# outside; eight: the benchmark harness before vecme 0.1.0);
# CMAPLE: one run of version 2.0.0 on the same alignment, its threads and wall time recorded in
# CMAPLE_VIRIDIAN; MAPLE: as reported, "around 10 days" on 14 cores of an Intel Xeon Gold 6252
# (De Maio et al. 2025, Nature, doi:10.1038/s41586-025-09567-x)
VIRIDIAN_GENOMES = 2_072_111
VIRIDIAN_RESULTS = "viridian/viridian"  # <experiment>/<dataset>
VIRIDIAN_TREE = f"{VIRIDIAN_RESULTS}/vecme/seed1.json"
CMAPLE_VIRIDIAN = f"{VIRIDIAN_RESULTS}/cmaple/seed1.json"
B200_VIRIDIAN = tuple(f"{VIRIDIAN_RESULTS}/vecme/b200_gpus{n}.json" for n in (1, 8))
MAPLE_VIRIDIAN_REPORTED = {"days": 10, "cores": 14, "cpu": "Intel Xeon Gold 6252"}
SECONDS_PER_DAY = 86_400
# Fig. S5b: the branches of our tree of the bootstrapped pandemic simulation (100,000 sequences,
# 3 substitutions per branch; run_calibration.py), as its per-branch tables of the bootstrap and the
# repeat searches give them
PANDEMIC_BRANCHES = (
    "calibration/cmaple_0.0001/vecme/100000/maple_00001_100000_{}_branches.tsv"  # boot, seed
)
PANDEMIC_SITES = 30_000  # branch length x sites = substitutions on the branch
# substitutions on the branch, [from, to): the bins of Fig. S5,
# the branches under half a substitution first
PANDEMIC_BINS = ((0.0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5.5), (5.5, None))
# RNASim calibration: bootstrap replicates and repeat searches per reference tree
# (run_calibration.py)
CALIBRATION_BOOTSTRAPS = 64
CALIBRATION_SEEDS = 8


# GTDB scores: the ranks of the table and the trees scored
RANKS = ["domain", "phylum", "class", "order", "family", "genus", "species"]
GTDB_TREES = {
    "full": r"\method, within the full tree",
    "ours": r"\method, these sequences alone",
    "ft_me": "FastTree, distance stage only",
    "ft_ml": "FastTree, with likelihood",
}
# SILVA leave-out series and repeat searches (Figs 4e,f): records in the reference run's folder
SILVA_LEAVEOUT = "leaveout.json"
SILVA_BRANCHES = "silva144_dedup_tbe_per_branch.tsv.gz"
SILVA_REPEATS = "silva144_repeat_search_per_branch.tsv.gz"
# the kinds of run of the leave-out series
LEAVEOUT_KINDS = (
    "repeat search",
    "phylum left out",
    "clades left out",
    "record type left out",
    "length class left out",
    "label left out",
    "one label kept",
)

# SARS-CoV-2 tables
VIRIDIAN_THRESHOLDS = (
    "0.7",
    "0.75",
    "0.8",
    "0.9",
)  # rows of the threshold table, as written in the record
VIRIDIAN_PEAKS = (
    ("2021-06", "June 2021"),
    ("2022-01", "January 2022"),
)  # months whose median the table quotes
VIRIDIAN_BINS = {
    (0.5, 1.5): "1",
    (1.5, 2.5): "2",
    (2.5, 3.5): "3",
    (3.5, 5.5): "4–5",
    (5.5, None): "≥ 6",
}

# What a table function returns: file name -> its table (.tsv) or text (.md)
Outputs = dict[str, pd.DataFrame | list[dict] | str]

# A run record's name: rep<r>, rep<r>_seed<s>, rep<r>_seed<s>_cap<P>
RUN = re.compile(r"rep(\d+)(?:_seed(\d+))?(?:_cap(\d+))?")


# A FastME case record's name
CASE = re.compile(r"rep\d+")


class MissingResults(Exception):
    """A table's results are not there (yet), or not all of them."""


# ---- Checking results ----


def expected_runs(method: str, n: int) -> int:
    """Gives the runs a method must have at a size: (method key, size) -> runs (0: not run)."""
    if method == "P2V":
        return REPLICATES
    if method == "DIPPER":
        return 1 if n >= DIPPER_ONCE_FROM else REPLICATES
    return REPLICATES if n <= CPU_LARGEST else 0


def check_runs(runs: pd.DataFrame, sets: list[str], methods: list[str], largest: int) -> None:
    """Stops unless the runs are exactly those expected, up to a size:
    (runs with set, method and n; set tags; method keys; largest size) -> None."""
    counts = runs.groupby(["set", "method", "n"]).size().to_dict()
    expected = {
        (tag, method, n): expected_runs(method, n)
        for tag in sets
        for method in methods
        for n in SET_SIZES[tag]
        if n <= largest
    }
    wrong = [
        f"{tag} {method} {n:,}: {counts.get((tag, method, n), 0)} runs, not {runs_needed}"
        for (tag, method, n), runs_needed in expected.items()
        if counts.get((tag, method, n), 0) != runs_needed
    ]
    wrong += [
        f"{tag} {method} {n:,}: unexpected runs"
        for tag, method, n in sorted(counts.keys() - expected.keys())
    ]
    if wrong:
        raise MissingResults("runs per set, method and size: " + "; ".join(wrong))


def every(statistic: str):
    """Makes an aggregator that stops when a run has no value:
    statistic ('mean', 'std', ...) -> (values -> the statistic)."""

    def aggregate(values: pd.Series) -> float:
        missing = int(values.isna().sum())
        if missing:
            raise MissingResults(f"{values.name}: {missing} of {len(values)} runs have no value")
        return getattr(values, statistic)()

    return aggregate


def all_or_none(statistic: str):
    """Makes an aggregator for a value that only some groups of runs have (blank if no run has it)
    that stops when only some runs of a group have it: statistic -> (values -> the statistic)."""

    def aggregate(values: pd.Series) -> float:
        return np.nan if values.isna().all() else every(statistic)(values)

    return aggregate


# ---- Reading results ----


def one_file(folder: Path, pattern: str) -> Path:
    """Finds the one file of a folder matching a pattern: (folder, glob) -> path."""
    paths = sorted(folder.glob(pattern))
    if len(paths) != 1:
        raise MissingResults(f"{folder}/{pattern} ({len(paths)} files)")
    return paths[0]


def short_gpu(name: str) -> str:
    """Shortens a GPU name: 'NVIDIA H200' -> 'H200'."""
    return GPU_MODELS.get(name, name.removeprefix("NVIDIA "))


def run_time(record: dict) -> tuple[float, str]:
    """Reads a run's whole-run time: record -> (seconds, what they cover).

    Timed from outside where measured, else by the program's own clock, else (runs before vecme
    0.1.0) the time before the search plus the search's stages.
    """
    t = record["time_s"]
    if t.get("wall") is not None:
        return t["wall"], WALL
    if t.get("total") is not None:
        return t["total"], TOTAL
    if t.get("before_search") is not None:
        return t["before_search"] + stages_time(t), LOADED
    where = f"{record['experiment']}/{record['dataset']}/{record['program']}"
    raise MissingResults(f"{where}: a run without a whole-run time")


def stages_time(t: dict) -> float:
    """Adds up a run's stages: time_s of the record -> start tree, search and branch lengths (s)."""
    search = (
        t["start_tree_and_search"]
        if "start_tree_and_search" in t
        else t["start_tree"] + t["search"]
    )
    return search + t["branch_lengths"]


def run_row(path: Path, results: Path) -> dict | None:
    """Reads one run record as a row of our_runs: (record path, results dir) -> row (None: not a
    record)."""
    m = RUN.fullmatch(path.stem)
    if m is None:
        return None
    record = json.loads(path.read_text())
    t, hardware, memory = record["time_s"], record["hardware"], record["memory_mib"]
    gpus = hardware["gpus"]
    vecme = record["program"] == "vecme"
    cap = int(m[3]) if m[3] else record["details"].get("settings", {}).get("representative_cap", "")
    reference = record.get("vs_reference")

    def missed(key: str) -> float | str:
        counts = record.get(key)
        return counts["missed_pct"] if counts else ""

    return {
        "set": record["dataset"],
        "program": record["program"],
        "method": METHODS[record["program"]],
        "n": record["sequences"],
        "rep": int(m[1]),
        "seed": int(m[2]) if m[2] else "",
        "cap": cap,
        "sites": record["sites"],
        "time_s": run_time(record)[0],
        "timing_scope": run_time(record)[1],
        "stages_time_s": stages_time(t) if vecme else "",
        "topology_time_s": t["start_tree"] + t["search"] if vecme else "",
        "branch_time_s": t["branch_lengths"] if vecme else "",
        "host_memory_mb": memory["host_peak"],
        "gpu_memory_peak_mib": (
            memory["gpu_peak"] if gpus and memory["gpu_peak"] is not None else ""
        ),
        "gpu_count": len(gpus),
        "gpu_model": short_gpu(gpus[0]) if gpus else "",
        "gpu_models": frozenset(gpus),
        "cpu_threads": hardware["cpu_threads"] if hardware["cpu_threads"] is not None else "",
        "start_tree": record["start_tree"],
        "bme_length": record["bme_length"],
        "rf_pct": missed("vs_true"),
        "resolved_rf_pct": missed("vs_true_resolved"),
        "backbone_rf_pct": missed("vs_true_backbone"),
        "rf_vs_cap64_pct": reference["missed_pct"] if reference and cap != REFERENCE_CAP else "",
        "scored_length": record.get("bme_length_rescored", {}).get("value", ""),
        "true_scored_length": record.get("true_bme_length_rescored", {}).get("value", ""),
        "source_path": str(path.relative_to(results)),
    }


def our_runs(results: Path, experiment: str, program: str | None = "vecme") -> pd.DataFrame:
    """Reads the run records of one experiment (data/results/README.md):
    (results dir, experiment, program folder or None for all) -> one row per run, in run order,
    blanks as NaN."""
    folder = results / experiment
    paths = folder.glob(f"*/{program or '*'}/*/*.json")
    rows = [row for path in paths if (row := run_row(path, results)) is not None]
    if not rows:
        raise MissingResults(f"{folder}/<set>/{program or '<program>'}/<n>/<run>.json")
    rows.sort(
        key=lambda r: (
            r["set"],
            r["program"],
            r["n"],
            r["rep"],
            r["seed"] if r["seed"] != "" else 0,
            r["cap"] if r["cap"] != "" else 0,
        )
    )
    return pd.DataFrame(rows).replace("", np.nan).infer_objects()


def one(values: set, what: str):
    """Returns the one value of a set:
    (values, what they are) -> value; mixed values are an error."""
    if len(values) != 1:
        raise SystemExit(f"mixed {what} in the run records: {sorted(map(str, values))}")
    return next(iter(values))


def one_of(what: str):
    """Makes an aggregator for values that must agree:
    what they are -> (values -> the one value)."""
    return lambda values: one(set(values), what)


# ---- Formatting ----


def rounded(table: pd.DataFrame, decimals: dict[str, int]) -> pd.DataFrame:
    """Rounds columns as the paper shows them:
    (table, {column: decimals}) -> the table, whole numbers where 0 decimals, no -0."""
    out = table.copy()
    for column, d in decimals.items():
        values = pd.to_numeric(out[column]).astype("Float64").round(d) + 0.0
        out[column] = values.astype("Int64") if d == 0 else values
    return out


def method_grid(
    means: pd.DataFrame, methods: list[str], names: list[str], sizes: list
) -> pd.DataFrame:
    """Lays out each method's mean RF error and time by size:
    (means by method and n, method keys, their names, sizes) -> one row per size."""
    rf = means["rf_pct"].unstack("method").reindex(index=sizes, columns=methods)
    time = means["time_s"].unstack("method").reindex(index=sizes, columns=methods)
    rf = rf.set_axis([f"{name} normalised RF distance (%)" for name in names], axis=1)
    time = time.set_axis([f"{name} time (s)" for name in names], axis=1)
    table = pd.concat([rf, time], axis=1).rename_axis("Leaves").reset_index()
    return rounded(table, dict.fromkeys(rf.columns, 2) | dict.fromkeys(time.columns, 3))


def scaling_rows(results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregates the sample-and-place runs on the PASTA-tree datasets:
    results -> (per size, per run)."""
    runs = our_runs(results, "scaling")
    runs = runs[runs["set"].isin(list(DATASETS))]
    if runs.empty:
        raise MissingResults(f"{results}/scaling/{{{','.join(DATASETS)}}}")
    check_runs(runs.assign(method="P2V"), list(DATASETS), ["P2V"], max(SIZES))
    runs = runs.assign(order=runs["set"].map(list(DATASETS).index))
    runs = runs.sort_values(["order", "n"], kind="stable")
    per_run = pd.DataFrame(
        {
            "dataset": runs["set"].map(DATASETS),
            "n": runs["n"],
            "initialisation": "sample",
            "replicate": runs.groupby(["set", "n"]).cumcount(),
            "alignment_columns": runs["sites"],
            "time_s": runs["time_s"],
            "topology_time_s": runs["topology_time_s"],
            "branch_time_s": runs["branch_time_s"],
            "rf_pct": runs["rf_pct"],
            # at 100,000 leaves the backbone is the whole tree
            "backbone_rf_pct": runs["rf_pct"].where(
                runs["n"] == BACKBONE_SIZE, runs["backbone_rf_pct"]
            ),
            "gpu_count": runs["gpu_count"],
            "gpu_model": runs["gpu_model"],
            "cpu_threads": runs["cpu_threads"],
            "recorded_init_mode": runs["start_tree"],
            "host_memory_mb": runs["host_memory_mb"],
            "gpu_memory_peak_mib": runs["gpu_memory_peak_mib"],
            "source_path": runs["source_path"],
            "source_key": "run record",
            "timing_scope": runs["timing_scope"],
        }
    )
    aggregate = per_run.groupby(["dataset", "n"], sort=False).agg(
        n_replicates=("replicate", "size"),
        time_s_mean=("time_s", every("mean")),
        time_s_sd=("time_s", every("std")),
        rf_pct_mean=("rf_pct", every("mean")),
        rf_pct_sd=("rf_pct", every("std")),
        backbone_rf_pct_mean=("backbone_rf_pct", all_or_none("mean")),
        backbone_rf_pct_sd=("backbone_rf_pct", all_or_none("std")),
        gpu_count=("gpu_count", one_of("GPU counts")),
        gpu_model=("gpu_model", one_of("GPU models")),
        cpu_threads=("cpu_threads", one_of("CPU thread counts")),
        source_paths=("source_path", "|".join),
        timing_scope=("timing_scope", one_of("timing scopes")),
    )
    aggregate = aggregate.reset_index()
    aggregate.insert(2, "initialisation", "sample")
    # the larger datasets expand replicate 0: its error on the whole tree
    first = runs[(runs["n"] == BACKBONE_SIZE) & (runs["rep"] == 0)].groupby("set")["rf_pct"].first()
    at_base = aggregate["n"] == BACKBONE_SIZE
    aggregate.loc[at_base, "backbone_rf_pct_mean"] = aggregate.loc[at_base, "dataset"].map(
        {DATASETS[k]: v for k, v in first.items()}
    )
    aggregate.loc[at_base, "backbone_rf_pct_sd"] = pd.NA
    aggregate = aggregate.assign(
        source_key="run record",
        large_scale_design=aggregate["n"].map(
            lambda n: "100k-backbone microclade expansion" if n >= SIZES_EXPANDED else ""
        ),
        sd_definition=SD,
    )
    return aggregate, per_run


def table_scaling(results: Path) -> Outputs:
    """Builds Table S4 (scaling) and the data of Figs S1b and S2b:
    results -> {tableS4_scaling.md, scaling.tsv}."""
    scale, _ = scaling_rows(results)
    table = pd.DataFrame(
        {
            "Data": scale["dataset"],
            "Leaves": scale["n"],
            "Replicates": scale["n_replicates"],
            "Time (s)": scale["time_s_mean"],
            "Time SD": scale["time_s_sd"],
            "Normalised RF distance (%)": scale["rf_pct_mean"],
            "Normalised RF distance SD": scale["rf_pct_sd"],
            "Backbone normalised RF distance (%)": scale["backbone_rf_pct_mean"],
            "GPUs": scale["gpu_count"],
        }
    )
    decimals = {
        "Time (s)": 3,
        "Time SD": 3,
        "Normalised RF distance (%)": 2,
        "Normalised RF distance SD": 2,
        "Backbone normalised RF distance (%)": 2,
    }
    return {"tableS4_scaling.md": rounded(table, decimals), "scaling.tsv": scale}


def yule_runs(results: Path) -> pd.DataFrame:
    """Reads our runs on the random-tree (Yule) JC alignments: results -> rows of run_frame."""
    runs = our_runs(results, "scaling")
    runs = runs[runs["set"] == "yule10k"]
    if runs.empty:
        raise MissingResults(f"{results}/scaling/yule10k")
    return runs


def table_random_tree(results: Path) -> Outputs:
    """Builds Table S10 (random_tree): results -> {tableS10_random_tree.md}."""
    ours = yule_runs(results)
    for column, what in (
        ("gpu_count", "GPU counts"),
        ("gpu_model", "GPU models"),
        ("cpu_threads", "CPU thread counts"),
    ):
        one_of(what)(ours[column])  # one setting at every size, as the table's caption gives

    head = [
        "VecME",
        "DIPPER",
        "FastTree ME",
        "VeryFastTree ME",
        "FastTree ML",
        "VeryFastTree ML",
    ]
    others = our_runs(results, "scaling", None)
    others = others[(others["set"] == "yule10k") & (others["program"] != "vecme")]
    columns = ["method", "n", "time_s", "rf_pct"]
    runs = pd.concat([ours[columns], others[columns]])
    check_runs(runs.assign(set="yule10k"), ["yule10k"], COMPARED, max(SIZES))
    means = runs.groupby(["method", "n"]).agg(every("mean"))
    table = method_grid(means, COMPARED, head, sorted(set(ours["n"])))
    return {"tableS10_random_tree.md": table}


def table_maple(results: Path) -> Outputs:
    """Builds Table S5 (maple) and Fig. 3a's data: results -> {tableS5_maple.md, maple.tsv}."""
    runs = our_runs(results, "pandemic", None)
    runs = runs.assign(branch_length=runs["set"].str.removeprefix("cmaple_").astype(float))
    rows: list[dict] = []
    for length, n in sorted(set(zip(runs["branch_length"], runs["n"]))):
        case = runs[(runs["branch_length"] == length) & (runs["n"] == n)]
        for name, program in (
            ("VecME", "vecme"),
            ("CMAPLE", "cmaple"),
            ("MAPLE", "maple_published"),
        ):
            mine = case[case["program"] == program]
            if len(mine) != 1:
                raise MissingResults(
                    f"{results}/pandemic/{case['set'].iloc[0]}/{program}/{n}: {len(mine)} runs"
                )
            r = mine.iloc[0]
            ours, archived = program == "vecme", program == "maple_published"
            rows.append(
                {
                    "n": n,
                    "mean_branch_length": length,
                    "method": name,
                    "time_s": r["time_s"],
                    "rf_pct": r["rf_pct"],
                    "resolved_rf_pct": r["resolved_rf_pct"],
                    "gpu_count": r["gpu_count"],
                    # whole numbers: the other programs' blanks make their columns floats
                    "cpu_threads": "" if archived else int(r["cpu_threads"]),
                    "host_memory_mb": r["host_memory_mb"],
                    "gpu_model": r["gpu_model"] if ours else "",
                    "representative_cap": int(r["cap"]) if ours else "",
                    "exact_check_eta": "",
                    "source_path": r["source_path"],
                    "source_key": "run record",
                    "timing_scope": r["timing_scope"],
                    "hardware_note": (
                        ""
                        if not archived
                        else "archived CPU benchmark; CPU model/thread allocation not established "
                        "locally"
                    ),
                    "resolved_metric": "fraction of true splits missing among branches >=1 expected substitution",
                }
            )
    table = pd.DataFrame(
        [
            {
                "Leaves": p["n"],
                "Mean branch length": p["mean_branch_length"],
                "VecME time (s)": p["time_s"],
                "CMAPLE time (s)": c["time_s"],
                "MAPLE time (s)": m["time_s"],
                "VecME normalised RF distance (%)": p["rf_pct"],
                "CMAPLE normalised RF distance (%)": c["rf_pct"],
                "MAPLE normalised RF distance (%)": m["rf_pct"],
            }
            for p, c, m in zip(rows[0::3], rows[1::3], rows[2::3])
        ]
    )
    decimals = {column: 1 if "time" in column else 2 for column in table.columns[2:]}
    return {"tableS5_maple.md": rounded(table, decimals), "maple.tsv": rows}


def table_bootstrap(results: Path) -> Outputs:
    """Builds Table S6 (bootstrap): results -> {tableS6_bootstrap.md}."""
    folder = results / "calibration"
    data = read_json(folder / RNASIM_SUMMARY)
    y = read_json(folder / RANDOM_TREE_SUMMARY)
    pandemic = read_json(folder / PANDEMIC_SUMMARY)
    rows: list[dict] = []
    sizes = [(100000, "N100k"), (1000000, "N1M")]
    for n, prefix in sizes:
        for kind in ("boot", "seed"):
            m = data[f"{prefix}_{kind}"]
            rows.append(
                {
                    "dataset": "RNASim",
                    "n": n,
                    "replicate_type": (
                        "column bootstrap" if kind == "boot" else "fixed-alignment seeds"
                    ),
                    "n_replicates": CALIBRATION_BOOTSTRAPS if kind == "boot" else CALIBRATION_SEEDS,
                    "n_branches": m["n_branches"],
                    "mean_tbe_pct": m["mean_tbe_pct"],
                    "mean_exact_support_pct": m["mean_exact_pct"],
                    # against the true tree: bootstrap rows only, as for the random tree below
                    "mean_truth_transfer_pct": (
                        m["mean_true_transfer_pct"] if kind == "boot" else ""
                    ),
                    "mean_exact_truth_pct": m["mean_correct_pct"] if kind == "boot" else "",
                    "source_path": f"calibration/{RNASIM_SUMMARY}",
                    "source_key": f"{prefix}_{kind}",
                    "replicate_count_source": "paper/run_calibration.py",
                    "interpretation": "transfer agreement is not probability of an entire split being correct",
                }
            )
    for kind, count in (("boot", y["bootstrap_trees"]), ("seed", y["repeat_searches"])):
        is_boot = kind == "boot"
        m = y if is_boot else y["repeat"]
        rows.append(
            {
                "dataset": "Random tree",
                "n": y["n_leaves"],
                "replicate_type": "column bootstrap" if is_boot else "fixed-alignment seeds",
                "n_replicates": count,
                "n_branches": y["branches"],
                "mean_tbe_pct": m["mean_tbe_pct"],
                "mean_exact_support_pct": m["mean_exact_pct"],
                "mean_truth_transfer_pct": y["mean_true_transfer_pct"] if is_boot else "",
                "mean_exact_truth_pct": 100.0 - y["wrong_pct"] if is_boot else "",
                "source_path": f"calibration/{RANDOM_TREE_SUMMARY}",
                "source_key": "top level" if is_boot else "repeat",
                "replicate_count_source": "paper/run_calibration.py",
                "interpretation": "independent lineages: no sequences added by expansion",
            }
        )
    all_row = pandemic["by_size"][0]
    mutated, zero = pandemic["regimes"]["all_mutated"], pandemic["regimes"]["zero_snp"]
    for label, entry, key_name in (
        ("Pandemic (all splits)", all_row, "by_size[0]"),
        (
            f"Pandemic (≥ 1 SNP, {mutated['share_pct']:.1f}%)",
            mutated,
            "regimes.all_mutated",
        ),
        (
            f"Pandemic (≈ 0 SNPs, {zero['share_pct']:.1f}%)",
            zero,
            "regimes.zero_snp",
        ),
    ):
        for kind, count in (("boot", pandemic["B_boot"]), ("seed", pandemic["S_seed"])):
            is_boot = kind == "boot"
            rows.append(
                {
                    "dataset": label,
                    "n": pandemic["N"],
                    "replicate_type": "column bootstrap" if is_boot else "fixed-alignment seeds",
                    "n_replicates": count,
                    "n_branches": entry["branches"],
                    "mean_tbe_pct": entry["boot_tbe_pct"] if is_boot else entry["seed_tbe_pct"],
                    "mean_exact_support_pct": (
                        entry["boot_fbp_pct"] if is_boot else entry["seed_exact_pct"]
                    ),
                    "mean_truth_transfer_pct": entry["true_tbe_pct"] if is_boot else "",
                    "mean_exact_truth_pct": entry["true_exact_pct"] if is_boot else "",
                    "source_path": f"calibration/{PANDEMIC_SUMMARY}",
                    "source_key": f"{key_name}.{kind}",
                    "replicate_count_source": "paper/run_calibration.py",
                    "interpretation": "distinguishes mutated splits from zero-mutation pandemic polytomies",
                }
            )
    frame = pd.DataFrame(rows).replace("", pd.NA)
    table = pd.DataFrame(
        {
            "Data": frame["dataset"],
            "Leaves": frame["n"],
            "Replicates": frame["replicate_type"],
            "R": frame["n_replicates"],
            "TBE (%)": frame["mean_tbe_pct"],
            "Exact support (%)": frame["mean_exact_support_pct"],
            "Truth transfer (%)": frame["mean_truth_transfer_pct"],
            "Exact truth (%)": frame["mean_exact_truth_pct"],
        }
    )
    return {"tableS6_bootstrap.md": rounded(table, dict.fromkeys(table.columns[4:], 2))}


def table_calibration(results: Path) -> Outputs:
    """Collects Fig. S4's data for each set of CALIBRATION_SETS: the ROC of exact bootstrap support
    (a) and the share of branches in the true tree by support (b); every set must be there:
    results -> {roc.tsv, calibration.tsv}."""
    folder = results / "calibration"
    roc, rows, missing = [], [], []
    for name, n, summary, keys, branches in CALIBRATION_SETS:
        path = folder / summary
        data = read_json(path) if path.exists() else {}
        for key in keys:
            data = data.get(key, {})
        if "reliability" not in data or data.get("N", n) != n or not (folder / branches).exists():
            missing.append(f"{name} {n:,} ({summary}{''.join(f'[{k}]' for k in keys)}, {branches})")
            continue
        rows += [{"dataset": name, "n": n} | b for b in data["reliability"]]
        # The ROC: one point per support value, from the highest down.
        # A branch is correct when its split is in the true tree.
        frame = pd.read_csv(folder / branches, sep="\t", usecols=["exact", "correct"])
        if len(frame) != n - 3 or not frame["correct"].isin([0, 1]).all():
            raise MissingResults(f"calibration: {branches} is not one row per branch of the tree")
        counts = frame.groupby("exact")["correct"].agg(["sum", "count"]).sort_index(ascending=False)
        correct, wrong = counts["sum"], counts["count"] - counts["sum"]
        roc += [
            {
                "dataset": name,
                "n": n,
                "support_pct": round(100 * s, 4),
                "tpr_pct": 100 * t,
                "fpr_pct": 100 * f,
            }
            for s, t, f in zip(
                counts.index, correct.cumsum() / correct.sum(), wrong.cumsum() / wrong.sum()
            )
        ]
    if missing:
        raise MissingResults(f"calibration: no bins or branches for {', '.join(missing)}")
    return {"roc.tsv": pd.DataFrame(roc), "calibration.tsv": pd.DataFrame(rows)}


def table_baseline_10k(results: Path) -> Outputs:
    """Builds Table S8 (baseline_10k): results -> {tableS8_baseline_10k.md}."""
    sample, random = our_runs(results, "scaling", None), our_runs(results, "random_start", None)
    cases = [
        ("VecME sample", sample, "vecme", "sample"),
        ("VecME random", random, "vecme", "random"),
        ("DIPPER", sample, "dipper", "de novo"),
        ("FastTree ME", random, "fasttree_me", "supplied random tree"),
        ("VeryFastTree ME", random, "veryfasttree_me", "supplied random tree"),
        ("FastTree ML", random, "fasttree_ml", "supplied random tree"),
        ("VeryFastTree ML", random, "veryfasttree_ml", "supplied random tree"),
    ]
    runs: list[tuple] = []  # (dataset, method, time, RF, CPU threads, GPUs, source) per run
    columns = ["time_s", "rf_pct", "cpu_threads", "gpu_count", "source_path", "timing_scope"]
    for tag, label in DATASETS.items():
        for method, frame, program, _ in cases:
            mine = frame[
                (frame["set"] == tag) & (frame["n"] == 10000) & (frame["program"] == program)
            ]
            if mine.empty:
                raise MissingResults(f"baseline_10k: no {method} runs on {tag} at 10,000 leaves")
            runs += [(label, method, *r) for r in mine[columns].itertuples(index=False)]
    frame = pd.DataFrame(
        runs,
        columns=[
            "dataset",
            "method",
            "time",
            "rf_pct",
            "cpu_threads",
            "gpu_count",
            "source_path",
            "timing_scope",
        ],
    )
    rows = frame.groupby(["dataset", "method"], sort=False, as_index=False).agg(
        n_replicates=("time", "size"),
        time_s_mean=("time", every("mean")),
        time_s_sd=("time", every("std")),
        rf_pct_mean=("rf_pct", every("mean")),
        rf_pct_sd=("rf_pct", every("std")),
        gpu_count=("gpu_count", one_of("GPU counts")),
        cpu_threads=("cpu_threads", one_of("CPU thread counts")),
        source_paths=("source_path", "|".join),
        timing_scope=("timing_scope", one_of("timing scopes")),
    )
    programs = {method: program for method, _, program, _ in cases}
    rows.insert(1, "n", 10000)
    rows.insert(3, "initialisation", rows["method"].map({m: i for m, _, _, i in cases}))
    rows = rows.assign(
        source_key="run record",
        interpretation="CPU ME/ML and random VecME are random-start search stress tests; "
        "hardware differs",
        sd_definition="sample SD (ddof=1)",
    )
    table = pd.DataFrame(
        {
            "Data": rows["dataset"],
            "Method": rows["method"],
            "Time (s)": rows["time_s_mean"],
            "Time SD": rows["time_s_sd"],
            "Normalised RF distance (%)": rows["rf_pct_mean"],
            "Normalised RF distance SD": rows["rf_pct_sd"],
            "CPU threads": rows["cpu_threads"],
            "GPUs": rows["gpu_count"],
        }
    )
    decimals = {
        "Time (s)": 3,
        "Time SD": 3,
        "Normalised RF distance (%)": 2,
        "Normalised RF distance SD": 2,
    }
    return {"tableS8_baseline_10k.md": rounded(table, decimals)}


def table_comparators(results: Path) -> Outputs:
    """Builds Table S7 (comparators): results -> {tableS7_comparators.md}."""
    sizes_max = BACKBONE_SIZE
    every_run = our_runs(results, "scaling", None)
    every_run = every_run[every_run["set"].isin(list(DATASETS)) & (every_run["n"] <= sizes_max)]
    ours = every_run[every_run["program"] == "vecme"]
    head = [
        "VecME",
        "DIPPER",
        "FastTree ME",
        "VeryFastTree ME",
        "FastTree ML",
        "VeryFastTree ML",
    ]
    runs = every_run[["set", "method", "n", "time_s", "rf_pct"]]
    check_runs(runs, list(DATASETS), COMPARED, sizes_max)
    means = runs.groupby(["set", "method", "n"]).agg(every("mean"))
    tables = []
    for tag, label in DATASETS.items():
        sizes = sorted(set(ours.loc[ours["set"] == tag, "n"]))
        grid = method_grid(means.loc[tag], COMPARED, head, sizes)
        grid.insert(0, "Data", label)
        tables.append(grid)
    return {"tableS7_comparators.md": pd.concat(tables)}


def table_scaling_methods(results: Path) -> Outputs:
    """Collects every method's runs on the simulated sets (Figs 2c,d and S1-S3):
    results -> {scaling_methods.tsv}.

    One row per run: dataset tag, method key, size, time, RF error, host and GPU memory.
    """
    columns = [
        "dataset",
        "method",
        "n",
        "time_s",
        "rf_pct",
        "host_memory_mb",
        "gpu_memory_peak_mib",
    ]
    runs = our_runs(results, "scaling", None).rename(
        columns={"set": "dataset", "source_path": "source"}
    )
    runs = runs[[*columns, "source"]]
    check_runs(runs.rename(columns={"dataset": "set"}), list(SET_SIZES), COMPARED, max(SIZES))
    return {"scaling_methods.tsv": runs}


def table_scaling_host_memory(results: Path) -> Outputs:
    """Collects Figs S1c-S3c's data: the peak host memory of every method's runs on the simulated
    sets, VecME's from the released program (scaling_release, one run per size), which reads the
    FASTA itself; the runs before 0.1.0 read a file packed beforehand by another program:
    results -> {scaling_host_memory.tsv}."""
    others = our_runs(results, "scaling", None)
    others = others[others["program"] != "vecme"]
    ours = our_runs(results, "scaling_release")
    expected = {(s, n) for s, sizes in SET_SIZES.items() for n in sizes}
    if missing := sorted(expected - set(zip(ours["set"], ours["n"]))):
        raise MissingResults(f"scaling_host_memory: no scaling_release run of {missing}")
    runs = pd.concat([others, ours]).rename(columns={"set": "dataset", "source_path": "source"})
    return {"scaling_host_memory.tsv": runs[["dataset", "method", "n", "host_memory_mb", "source"]]}


def table_silva_support(results: Path) -> Outputs:
    """Builds Table S14 (silva_support) and Fig. 4b's data:
    results -> {tableS14_silva_support.md, silva_support.tsv}."""
    path = one_file(
        run_folder(results, "silva", "silva144", "vecme"), "silva144_dedup_tbe_B*_quantiles.json"
    )
    data = read_json(path)
    rows: list[dict] = []
    for index, b in enumerate(data["bins"]):
        rows.append(
            {
                "split_size_bin": b["bin"],
                "p_min": b["p_min"],
                "p_max": b["p_max"],
                "n_branches": b["n_branches"],
                "median_tbe_pct": b["median_tbe_pct"],
                "q25_tbe_pct": b["q25_tbe_pct"],
                "q75_tbe_pct": b["q75_tbe_pct"],
                "mean_tbe_pct": b["mean_tbe_pct"],
                "frac_ge70_pct": b["frac_ge70_pct"],
                "frac_ge80_pct": b["frac_ge80_pct"],
                "frac_ge90_pct": b["frac_ge90_pct"],
                "n_ge70": b["n_ge70"],
                "n_ge80": b["n_ge80"],
                "n_ge90": b["n_ge90"],
                "mean_pos_branch_length": b["mean_pos_branch_length"],
                "k_unique_leaves": data["K_unique_leaves"],
                "n_expanded_leaves": data["N_expanded_leaves"],
                "b_replicates": data["B_replicates"],
                "source_path": str(path.relative_to(results)),
                "source_key": f"bins[{index}]",
            }
        )
    frame = pd.DataFrame(rows)
    table = pd.DataFrame(
        {
            "Split size p": frame["split_size_bin"],
            "Branches": frame["n_branches"],
            "Median TBE (%)": frame["median_tbe_pct"],
            "Q25 TBE (%)": frame["q25_tbe_pct"],
            "Q75 TBE (%)": frame["q75_tbe_pct"],
            "Mean TBE (%)": frame["mean_tbe_pct"],
            "Share TBE ≥ 70% (%)": frame["frac_ge70_pct"],
            "Share TBE ≥ 80% (%)": frame["frac_ge80_pct"],
        }
    )
    table = rounded(table, dict.fromkeys(table.columns[2:], 2))
    return {"tableS14_silva_support.md": table, "silva_support.tsv": rows}


def table_silva_clades(results: Path) -> Outputs:
    """Collects Fig. 4a's data: results
    -> {silva_clades.tsv (one row per clade), silva_clade_paths.tsv}.

    A clade's depth is the median distance from its best node to the sequences below it
    (empty when the clade is the other side of its best split).
    A clade's path is its best node and its ancestors up to the root,
    each with the branch above it (length, TBE and leaves below).
    """
    vecme = run_folder(results, "silva", "silva144", "vecme")
    bio = read_json(one_file(vecme, "silva144_real_biology_B*.json"))
    clades, paths = [], []
    for section, rank in (
        ("domains", "domain"),
        ("phyla", "phylum"),
        ("classes", "class"),
    ):
        for e in bio[section]:
            if "depth_median" not in e:
                raise MissingResults(
                    f"silva144_real_biology: no clade depth (depth_median) for {e['name']}"
                )
            clades.append(
                {
                    "name": e["name"],
                    "rank": rank,
                    "unique_leaves": e["unique_leaves"],
                    "best_node": e["best_node"],
                    "tbe_pct": e["tbe_pct"],
                    "f1": e["f1"],
                    "purity_pct": e["purity_pct"],
                    "recall_pct": e["recall_pct"],
                    "depth_median": e["depth_median"],
                }
            )
            nodes = e["ancestor_nodes"]
            for step, node in enumerate(nodes):
                paths.append(
                    {
                        "name": e["name"],
                        "step": step,
                        "node": node,
                        "parent": nodes[step + 1] if step + 1 < len(nodes) else "",
                        "branch_length": e["ancestor_bl"][step],
                        "tbe_pct": e["ancestor_tbe"][step],
                        "size": e["ancestor_sz"][step],
                    }
                )
    return {"silva_clades.tsv": clades, "silva_clade_paths.tsv": paths}


def table_silva_organelles(results: Path) -> Outputs:
    """Collects Fig. 4d's data: results -> {silva_organelles.tsv}.

    One row per group of sequences by SILVA's label: how many the tree places within its
    Eukaryota clade and within Chloroplastida, out of the group's distinct sequences.
    SILVA files chloroplasts and mitochondria under Bacteria;
    the other bacteria are the rest of Bacteria.
    """
    vecme = run_folder(results, "silva", "silva144", "vecme")
    bio = read_json(one_file(vecme, "silva144_real_biology_B*.json"))
    if "eukaryota_clade_breakdown" not in bio:
        raise MissingResults("silva144_real_biology: no eukaryota_clade_breakdown")
    e = bio["eukaryota_clade_breakdown"]
    total = {d["name"]: d["unique_leaves"] for d in bio["domains"]}
    chloroplasts, mitochondria = e["bacteria_chloroplast_total"], e["bacteria_mitochondria_total"]
    # group -> (within Eukaryota, within Chloroplastida, distinct sequences);
    # the record does not count Archaea within Chloroplastida
    counts: dict[str, tuple[int, int | None, int]] = {
        "mitochondria": (
            e["bacteria_mitochondria_in_clade"],
            e["bacteria_mitochondria_in_chloroplastida"],
            mitochondria,
        ),
        "chloroplasts": (
            e["bacteria_chloroplast_in_clade"],
            e["bacteria_chloroplast_in_chloroplastida"],
            chloroplasts,
        ),
        "other_bacteria": (
            e["other_bacteria_in_clade"],
            e["other_bacteria_in_chloroplastida"],
            total["Bacteria"] - chloroplasts - mitochondria,
        ),
        "archaea": (e["archaea_in_clade"], None, total["Archaea"]),
    }
    for group, (k, inner, n) in counts.items():
        if not 0 <= k <= n or (inner is not None and inner > k):
            raise SystemExit(f"silva144_real_biology: {group}: {k}, {inner} of {n} sequences")
    rows = [
        {
            "group": group,
            "in_eukaryota": k,
            "in_chloroplastida": "" if inner is None else inner,
            "total": n,
        }
        for group, (k, inner, n) in counts.items()
    ]
    return {"silva_organelles.tsv": rows}


def table_silva_gtdb(results: Path) -> Outputs:
    """Builds Table S15 (silva_gtdb) and Fig. 4c's data:
    results -> {tableS15_silva_gtdb.md, silva_gtdb.tsv}."""
    record = read_json(results / "silva" / "silva144" / "gtdb_labelled_scores.json")
    out = record["trees"]
    if missing := [tag for tag in GTDB_TREES if tag not in out]:
        raise MissingResults(
            f"silva/silva144/gtdb_labelled_scores.json: no scores for {', '.join(missing)}"
        )
    ranks = [rank.capitalize() for rank in RANKS[1:6]]
    table = pd.DataFrame(
        [
            {"Tree": name}
            | {rank: out[tag][key]["mean_f1"] for rank, key in zip(ranks, RANKS[1:6])}
            | {"Consistent branches (%)": out[tag]["branches_consistent_pct"]}
            for tag, name in GTDB_TREES.items()
        ]
    )
    decimals = dict.fromkeys(ranks, 2) | {"Consistent branches (%)": 0}
    # one row per tree and rank: the mean F1 of the GTDB taxa and how many there are
    rows = pd.DataFrame(
        [
            {
                "tree": tag,
                "rank": key,
                "taxa": out[tag][key]["taxa"],
                "mean_f1": out[tag][key]["mean_f1"],
            }
            for tag in GTDB_TREES
            for key in RANKS[1:6]
        ]
    )
    return {"tableS15_silva_gtdb.md": rounded(table, decimals), "silva_gtdb.tsv": rows}


def table_silva_leaveout(results: Path) -> Outputs:
    """Collects Fig. 4e's data: results -> {silva_leaveout.tsv}.

    One row per run of the leave-out series: a repeat search, or a search without a group of
    sequences.
    The run's tree is compared with the reference tree restricted to the run's sequences by the
    normalised RF distance (100 - the share of the reference's branches in the run's tree),
    and so are the repeat searches, restricted to the same sequences;
    delta_rf_pct is the difference (for a repeat search: with the other repeat searches).
    """
    path = run_folder(results, "silva", "silva144", "vecme") / SILVA_LEAVEOUT
    if not path.exists():
        raise MissingResults(f"silva_leaveout: no {path}")
    record = read_json(path)
    rows = []
    for run in record["runs"]:
        if run["kind"] not in LEAVEOUT_KINDS:
            raise SystemExit(f"{SILVA_LEAVEOUT}: {run['name']}: unknown kind {run['kind']!r}")
        shares = run["all_branches"]
        rows.append(
            {
                "run": run["name"],
                "kind": run["kind"],
                "taxon": run.get("label", ""),
                "left_out_pct": 100 - run["kept_pct"],
                "rf_run_pct": 100 - shares["in_run_pct"],
                "rf_repeat_pct": 100 - shares["floor_pct"],
                "delta_rf_pct": shares["floor_pct"] - shares["in_run_pct"],
            }
        )
    repeats = [row["run"] for row in rows if row["kind"] == "repeat search"]
    if repeats != record["repeat_searches"]:
        raise SystemExit(
            f"{SILVA_LEAVEOUT}: repeat searches {repeats}, listed as "
            f"{record['repeat_searches']}"
        )
    return {"silva_leaveout.tsv": rows}


def table_silva_repeat_recovery(results: Path) -> Outputs:
    """Collects Fig. 4f's data: results -> {silva_repeat_recovery.tsv}.

    One row per value of exact bootstrap support: the reference tree's branches with that support,
    and the share of them whose identical split is in a repeat search's tree
    (mean, lowest and highest over the repeat searches).
    The repeat searches' shares among the branches with transfer support of at least the leave-out
    record's threshold are checked against that record.
    """
    vecme = run_folder(results, "silva", "silva144", "vecme")
    paths = {name: vecme / name for name in (SILVA_BRANCHES, SILVA_REPEATS, SILVA_LEAVEOUT)}
    if missing := [str(path) for path in paths.values() if not path.exists()]:
        raise MissingResults(f"silva_repeat_recovery: no {', '.join(missing)}")
    columns = ["branch_id", "smaller_side_p", "exact_support_pct", "tbe_support_pct"]
    branches = pd.read_csv(paths[SILVA_BRANCHES], sep="\t", usecols=columns)
    repeats = pd.read_csv(paths[SILVA_REPEATS], sep="\t")
    record = read_json(paths[SILVA_LEAVEOUT])
    seeds = record["repeat_searches"]
    if list(repeats.columns) != ["branch_id", "smaller_side_p", *seeds]:
        raise SystemExit(
            f"{SILVA_REPEATS}: columns {list(repeats.columns)}, not the repeat "
            f"searches {seeds} of {SILVA_LEAVEOUT}"
        )
    same = ["branch_id", "smaller_side_p"]
    if not branches[same].equals(repeats[same]):
        raise SystemExit(f"{SILVA_REPEATS}: not the branches of {SILVA_BRANCHES}")
    if not repeats[seeds].isin([0, 1]).all().all():
        raise SystemExit(f"{SILVA_REPEATS}: values other than 0 and 1")
    runs = {run["name"]: run for run in record["runs"]}
    well = branches["tbe_support_pct"] >= record["support_threshold_pct"]
    for seed in seeds:
        share = 100 * repeats[seed][well].mean()
        if abs(share - runs[seed]["in_run_pct"]) > 1e-6:
            raise SystemExit(
                f"{SILVA_REPEATS}: {seed} recovers {share:.4f}% of the well-supported "
                f"branches, {runs[seed]['in_run_pct']:.4f}% in {SILVA_LEAVEOUT}"
            )
    by_support = repeats[seeds].groupby(branches["exact_support_pct"])
    shares = 100 * by_support.mean()
    rows = pd.DataFrame(
        {
            "exact_support_pct": shares.index,
            "branches": by_support.size().to_numpy(),
            "recovered_pct": shares.mean(axis=1).to_numpy(),
            "recovered_min_pct": shares.min(axis=1).to_numpy(),
            "recovered_max_pct": shares.max(axis=1).to_numpy(),
        }
    )
    return {"silva_repeat_recovery.tsv": rows}


def table_seqlen(results: Path) -> Outputs:
    """Builds Table S9 (seqlen): results -> {tableS9_seqlen.md}.

    Per number of sites, at 10,000 sequences: the RF error, and the relative length difference to
    the true tree from the exact rescoring (in units of 10^-6), both from the same seqlen runs.
    """
    sites = {"jc10k": 10_000, "jc100k": 100_000, "jc1000k": 1_000_000}
    seqlen = our_runs(results, "seqlen")
    runs = seqlen[seqlen["n"] == 10000]
    runs = runs.assign(
        length=1e6
        * (runs["scored_length"] - runs["true_scored_length"])
        / runs["true_scored_length"]
    )
    rows = []
    for tag, label in sites.items():
        mine = runs[runs["set"] == tag]
        if mine.empty or mine["length"].isna().any():
            raise MissingResults(f"seqlen: {tag} at 10,000 sequences, with exact lengths")
        rows.append(
            {
                "Sites": label,
                "Normalised RF distance (%)": every("mean")(mine["rf_pct"]),
                "Length diff. (×10⁻⁶)": every("mean")(mine["length"]),
                "Shorter than truth": f"{(mine['length'] < 0).sum()}/{len(mine)}",
            }
        )
    decimals = {"Normalised RF distance (%)": 2, "Length diff. (×10⁻⁶)": 0}
    return {"tableS9_seqlen.md": rounded(pd.DataFrame(rows), decimals)}


def table_representatives(results: Path) -> Outputs:
    """Builds Table S1 (representative_sensitivity):
    results -> {tableS1_representative_sensitivity.md}.

    Per dataset, size and cap P, over each replicate's first seed: RF to the true tree, the
    scored BME length minus that of the P = 64 tree of the same replicate and seed, and RF to
    that tree. The second P = 64 run of a replicate (another seed) is not part of the rows.
    """
    runs = our_runs(results, "representatives")
    # each replicate's sweep: its first seed; the second seed has a P = 64 run only
    runs = runs[runs["seed"] == runs.groupby(["set", "n", "rep"])["seed"].transform("min")]
    reference = runs.loc[runs["cap"] == 64, ["set", "n", "rep", "scored_length"]]
    if reference.duplicated(["set", "n", "rep"]).any():
        raise SystemExit("representatives: more than one P = 64 run of a replicate and seed")
    runs = runs.merge(reference, on=["set", "n", "rep"], how="left", suffixes=("", "_ref"))
    runs["delta"] = runs["scored_length"] - runs["scored_length_ref"]

    groups = []
    for tag, label in DATASETS.items():
        group = (
            runs[runs["set"] == tag]
            .groupby(["n", "cap"], as_index=False)
            .agg(
                rf=("rf_pct", every("mean")),
                rf_sd=("rf_pct", every("std")),
                delta=("delta", every("mean")),
                delta_sd=("delta", every("std")),
                rf_vs=("rf_vs_cap64_pct", all_or_none("mean")),
                rf_vs_sd=("rf_vs_cap64_pct", all_or_none("std")),
            )
        )
        groups.append(group.assign(dataset=label))
    table = pd.concat(groups)
    table.loc[table["cap"] == 64, ["delta", "delta_sd", "rf_vs", "rf_vs_sd"]] = (
        pd.NA
    )  # the reference
    names = {
        "dataset": "Dataset",
        "n": "N",
        "cap": "P",
        "rf": "Normalised RF distance to truth (%)",
        "rf_sd": "Normalised RF distance SD",
    }
    names |= {
        "delta": "ΔL vs P = 64",
        "delta_sd": "ΔL SD",
        "rf_vs": "Normalised RF distance vs P = 64 (%)",
    }
    names |= {"rf_vs_sd": "Normalised RF distance vs P = 64 SD"}
    table = table.rename(columns=names)[list(names.values())]
    decimals = dict.fromkeys(list(names.values())[3:9], 3)
    return {"tableS1_representative_sensitivity.md": rounded(table, decimals)}


def fastme_cases(results: Path) -> list[dict]:
    """Reads the FastME comparison's case records: results -> one record per case,
    ordered by set, size and replicate."""
    # rep<r>.json; rep<r>_b200.json holds the same case's runs on one B200
    paths = sorted(p for p in (results / "fastme").glob("*/*/rep*.json") if CASE.fullmatch(p.stem))
    if not paths:
        raise MissingResults(f"{results}/fastme/<set>/<n>/rep<r>.json")
    records = [json.loads(p.read_text()) for p in paths]
    return sorted(records, key=lambda c: (c["tag"], c["n"], c["rep"]))


def table_fastme(results: Path) -> Outputs:
    """Builds Table S3 (fastme): results -> {tableS3_fastme.md}.

    Per start tree, dataset and size: mean times, the replicates in which our tree is at least as
    short, and the relative length difference and SPR gain (mean and SD, in units of 10^-6).
    Our times also on one B200 GPU, from the same cases' records rep<r>_b200.json.
    """
    rows = fastme_cases(results)
    order = list(FASTME_SETS)
    per_million = 1e6

    arms = (("sample", "own"), ("rand", "same random"))

    def expected(arm: str, n: int) -> bool:
        return arm != "rand" or n <= FASTME_RAND_MAX_N

    missing = [
        f"{r['tag']} {r['n']:,} rep {r['rep']} ({arm})"
        for r in rows
        for arm, _ in arms
        if expected(arm, r["n"]) and not isinstance(r[arm], dict)
    ]
    if missing:
        raise MissingResults(f"fastme: no FastME comparison for {'; '.join(missing)}")
    # FastME's time to the tree scored: all its runs (fastme_total_s, recorded by run_fastme)
    untimed = [
        f"{r['tag']} {r['n']:,} rep {r['rep']} ({arm})"
        for r in rows
        for arm, _ in arms
        if expected(arm, r["n"]) and "fastme_total_s" not in r[arm]
    ]
    if untimed:
        raise MissingResults(
            f"fastme: no fastme_total_s for {untimed[0]} and {len(untimed) - 1} more"
        )
    # Our runs of the same cases on one B200 GPU: (arm, set, size, replicate) -> solver entry
    b200 = {
        (arm, r["tag"], r["n"], r["rep"]): r[arm]["solver"]
        for p in sorted((results / "fastme").glob("*/*/rep*_b200.json"))
        for r in [json.loads(p.read_text())]
        for arm, _ in arms
        if isinstance(r.get(arm), dict)
    }
    if absent := [
        f"{r['tag']} {r['n']:,} rep {r['rep']} ({arm})"
        for r in rows
        for arm, _ in arms
        if expected(arm, r["n"]) and (arm, r["tag"], r["n"], r["rep"]) not in b200
    ]:
        raise MissingResults(f"fastme: no B200 run (rep<r>_b200.json) for {'; '.join(absent)}")
    cases = []
    for rank, (arm, start) in enumerate(arms):
        for r in rows:
            if not expected(arm, r["n"]):
                continue
            x = r[arm]
            other = b200[(arm, r["tag"], r["n"], r["rep"])]
            cases.append(
                {
                    "Start tree": start,
                    "Dataset": FASTME_SETS[r["tag"]],
                    "N": r["n"],
                    "rank": (rank, order.index(r["tag"]), r["n"]),
                    "time_fastme": x["fastme_total_s"],
                    "time_ours": x["solver"]["wall_s"],
                    "gpu": short_gpu(x["solver"]["gpu_name"]),
                    "time_b200": other["wall_s"],
                    "gpu_b200": short_gpu(other["gpu_name"]),
                    "shorter": x["L"] <= x["L_fastme"] * (1 + 1e-12),
                    "length": per_million * x["rel_diff"],
                    "spr": per_million * max(0.0, x["spr"]["rel_gain"]),
                }
            )
    cases = pd.DataFrame(cases).sort_values("rank", kind="stable")
    ours = f"VecME time, {one(set(cases['gpu']), 'GPU models')} (s)"
    ours_b200 = f"VecME time, {one(set(cases['gpu_b200']), 'GPU models')} (s)"
    table = cases.groupby(["Start tree", "Dataset", "N"], sort=False, as_index=False).agg(
        **{
            "FastME time (s)": ("time_fastme", every("mean")),
            ours: ("time_ours", every("mean")),
            ours_b200: ("time_b200", every("mean")),
            "VecME ≤ FastME": ("shorter", lambda s: f"{int(s.sum())}/{len(s)}"),
            "Length diff. (×10⁻⁶)": ("length", every("mean")),
            "Length diff. SD": ("length", every("std")),
            "SPR gain (×10⁻⁶)": ("spr", every("mean")),
            "SPR gain SD": ("spr", every("std")),
        }
    )
    decimals = {"FastME time (s)": 1, ours: 2, ours_b200: 2}
    spread = ["Length diff. (×10⁻⁶)", "Length diff. SD", "SPR gain (×10⁻⁶)", "SPR gain SD"]
    decimals |= dict.fromkeys(spread, 2)
    return {"tableS3_fastme.md": rounded(table, decimals)}


def table_fastme_cases(results: Path) -> Outputs:
    """Builds Fig. 2b's data, one row per alignment of the FastME comparison,
    each program from its own start tree: results -> {fastme_cases.tsv}."""
    rows = fastme_cases(results)
    missing = [
        f"{r['tag']} {r['n']:,} rep {r['rep']}" for r in rows if not isinstance(r["sample"], dict)
    ]
    if missing:
        raise MissingResults(f"fastme: no own-start comparison for {'; '.join(missing)}")
    cases = pd.DataFrame(
        {
            "dataset": [FASTME_SETS[r["tag"]] for r in rows],
            "n": [r["n"] for r in rows],
            "rep": [r["rep"] for r in rows],
            "rf_vecme_pct": [r["sample"]["rf_truth"] for r in rows],
            "rf_fastme_pct": [r["sample"]["rf_truth_fastme"] for r in rows],
        }
    )
    if blank := [
        f"{c.dataset} {c.n:,} rep {c.rep}" for c in cases[cases.isna().any(axis=1)].itertuples()
    ]:
        raise MissingResults(f"fastme: no RF error for {'; '.join(blank)}")
    return {"fastme_cases.tsv": cases}


def table_gtr_fit(results: Path) -> Outputs:
    """Builds Table S2 (gtr_fit): results -> {tableS2_gtr_fit.md}."""
    rows = pd.read_csv(one_file(results / "gtr_fit", "*/*/*/recovery.tsv"), sep="\t")

    fits = rows.groupby(["alpha_true", "sites", "target_p"], as_index=False).agg(
        median=("alpha_hat", every("median")),
        low=("alpha_hat", every("min")),
        high=("alpha_hat", every("max")),
        error=("rate_rms_log_error", every("mean")),
    )
    names = {
        "alpha_true": "True α",
        "sites": "Sites",
        "target_p": "Median p",
        "median": "α̂ median",
    }
    names |= {"low": "α̂ min", "high": "α̂ max", "error": "Rate error"}
    table = rounded(fits.rename(columns=names), {"Sites": 0, "Median p": 2, "Rate error": 3})
    for column in ("α̂ median", "α̂ min", "α̂ max"):  # above 100: no rate variation detected
        values = table[column].round(2)
        table[column] = values.astype(object).where(values < 100, ">100")
    return {"tableS2_gtr_fit.md": table}


def table_viridian(results: Path) -> Outputs:
    """Builds Tables S11-S13 (viridian_*) and the data of Figs 3c, S5:
    results -> their .md and .tsv."""
    s = read_json(results / VIRIDIAN_RESULTS / "vecme" / "summary.json")
    # read as text: the record goes on unchanged as the figures' data
    path = results / VIRIDIAN_RESULTS / "vecme" / "resolution_by_month.tsv"
    months = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    out: Outputs = {}

    variants = pd.DataFrame(sorted(s["variants"], key=lambda v: -v["genomes"]))
    table = pd.DataFrame(
        {
            "Variant": variants["name"] + " (" + variants["lineage"] + ")",
            "Genomes": variants["genomes"],
            "Misplaced, ours": variants["ours_misplaced"],
            "Misplaced, MAPLE": variants["maple_misplaced"],
            "Differ": variants["ours_to_maple"],
            "Substitutions, ours": variants["ours_sub"],
            "Substitutions, MAPLE": variants["maple_sub"],
            "Exact (%)": 100 * variants["ours_exact"],
            "Transfer (%)": 100 * variants["ours_tbe"],
            "Repeat (%)": 100 * variants["ours_repeat"],
        }
    )
    decimals = dict.fromkeys(table.columns[1:], 0) | {"Transfer (%)": 2}
    out["tableS12_viridian_variants.md"] = rounded(table, decimals)

    ours = {(r["from"], r["to"]): r for r in s["ours"]["by_substitutions"]}
    maple = {(r["from"], r["to"]): r for r in s["maple"]["by_substitutions"]}
    if set(ours) != set(VIRIDIAN_BINS) or set(maple) != set(VIRIDIAN_BINS):
        raise SystemExit(
            "the substitution bins of the SARS-CoV-2 summary are not the ones the table labels"
        )
    lines = [(label, ours[key], maple[key]) for key, label in VIRIDIAN_BINS.items()]
    all_ours = s["ours"]["real_means"] | {"branches": s["ours"]["real"]}
    lines.append(("All", all_ours, s["maple"]["real_means"] | {"branches": s["maple"]["real"]}))
    table = pd.DataFrame(
        [
            {
                "Substitutions": label,
                "Ours branches": o["branches"],
                "Ours shared (%)": o["in_maple_pct"],
                "Ours exact (%)": o["exact_pct"],
                "Ours transfer (%)": o["tbe_pct"],
                "Ours repeat (%)": o["repeat_pct"],
                "MAPLE branches": m["branches"],
                "MAPLE shared (%)": m["in_ours_pct"],
                "MAPLE exact (%)": m["exact_pct"],
                "MAPLE transfer (%)": m["tbe_pct"],
            }
            for label, o, m in lines
        ]
    )
    decimals = dict.fromkeys(table.columns[1:], 0) | {"Ours shared (%)": 1, "MAPLE shared (%)": 1}
    out["tableS11_viridian_support.md"] = rounded(table, decimals)
    # Fig. S5a's bins: the branches under half a substitution first.
    # The summary has no share of MAPLE's branches in ours for them.
    short = s["ours"]["branches"] - s["ours"]["real"]
    if abs(100 * short / s["ours"]["branches"] - s["ours"]["below_half_substitution_pct"]) > 1e-6:
        raise SystemExit(
            "the SARS-CoV-2 summary's branches under half a substitution do not add up"
        )
    out["viridian_substitutions.tsv"] = [
        {
            "substitutions_from": 0.0,
            "substitutions_to": 0.5,
            "ours_branches": short,
            "ours_in_maple_pct": s["ours"]["below_half_in_maple_pct"],
            "maple_branches": s["maple"]["branches"] - s["maple"]["real"],
            "maple_in_ours_pct": "",
        }
    ] + [
        {
            "substitutions_from": key[0],
            "substitutions_to": "" if key[1] is None else key[1],
            "ours_branches": ours[key]["branches"],
            "ours_in_maple_pct": ours[key]["in_maple_pct"],
            "maple_branches": maple[key]["branches"],
            "maple_in_ours_pct": maple[key]["in_ours_pct"],
        }
        for key in VIRIDIAN_BINS
    ]

    lines = []
    for threshold in VIRIDIAN_THRESHOLDS:
        rows_at = months[months["threshold"] == threshold]
        med = dict(zip(rows_at["month"], rows_at["window_median"].astype(float)))
        if not med or any(month not in med for month, _ in VIRIDIAN_PEAKS):
            raise SystemExit(
                f"resolution_by_month.tsv has no complete rows for the threshold {threshold}"
            )
        line = {"Support threshold (%)": 100 * float(threshold)}
        line["Months with median < 100"] = sum(v < 100 for v in med.values())
        lines.append(
            line | {f"Median count, {label}": med[month] for month, label in VIRIDIAN_PEAKS}
        )
    table = pd.DataFrame(lines)
    out["tableS13_viridian_thresholds.md"] = rounded(table, dict.fromkeys(table.columns, 0))
    out["viridian_resolution.tsv"] = months
    return out


def table_viridian_time(results: Path) -> Outputs:
    """Collects Fig. 3b's data: the time to a tree of the Viridian genomes, each run timed as
    run_time gives it (timing_scope). Our runs: the tree step on one GPU and the recorded runs on one
    and eight B200 GPUs; CMAPLE; MAPLE as reported: results -> {viridian_time.tsv}."""
    paths = {
        "our tree": results / VIRIDIAN_TREE,
        "CMAPLE": results / CMAPLE_VIRIDIAN,
    } | {f"B200 run {Path(p).stem}": results / p for p in B200_VIRIDIAN}
    if missing := [f"{name} ({path})" for name, path in paths.items() if not path.exists()]:
        raise MissingResults(f"viridian_time: no {', '.join(missing)}")
    ours, cmaple = read_json(paths["our tree"]), read_json(paths["CMAPLE"])
    b200 = [read_json(results / p) for p in B200_VIRIDIAN]
    genomes = [ours["sequences"], cmaple["sequences"], *(r["sequences"] for r in b200)]
    if set(genomes) != {VIRIDIAN_GENOMES}:
        raise MissingResults(
            f"viridian_time: runs not all on {VIRIDIAN_GENOMES:,} genomes: {genomes}"
        )
    gpus = {short_gpu(g) for g in ours["hardware"]["gpus"]}
    if len(gpus) != 1:
        raise MissingResults(
            f"viridian_time: our run is not on one GPU model: {ours['hardware']['gpus']}"
        )
    rows = [
        {
            "program": "VecME",
            "units": len(ours["hardware"]["gpus"]),
            "unit": "GPU",
            "model": gpus.pop(),
            "cpu_threads": ours["hardware"]["cpu_threads"],
            "time_s": run_time(ours)[0],
            "timing_scope": run_time(ours)[1],
            "source": "measured",
        }
    ]
    rows += [
        {
            "program": "VecME",
            "units": len(r["hardware"]["gpus"]),
            "unit": "GPU",
            "model": short_gpu(r["hardware"]["gpus"][0]),
            "cpu_threads": r["hardware"]["cpu_threads"],
            "time_s": run_time(r)[0],
            "timing_scope": run_time(r)[1],
            "source": "measured",
        }
        for r in sorted(b200, key=lambda r: len(r["hardware"]["gpus"]))
    ]
    rows += [
        {
            "program": "CMAPLE",
            "units": cmaple["hardware"]["cpu_threads"],
            "unit": "CPU core",
            "model": cmaple["hardware"]["cpu"],
            "cpu_threads": cmaple["hardware"]["cpu_threads"],
            "time_s": run_time(cmaple)[0],
            "timing_scope": run_time(cmaple)[1],
            "source": "measured",
        },
        {
            "program": "MAPLE",
            "units": MAPLE_VIRIDIAN_REPORTED["cores"],
            "unit": "CPU core",
            "model": MAPLE_VIRIDIAN_REPORTED["cpu"],
            "cpu_threads": MAPLE_VIRIDIAN_REPORTED["cores"],
            "time_s": MAPLE_VIRIDIAN_REPORTED["days"] * SECONDS_PER_DAY,
            "timing_scope": "as reported",
            "source": "reported",
        },
    ]
    return {"viridian_time.tsv": pd.DataFrame([r | {"genomes": VIRIDIAN_GENOMES} for r in rows])}


def table_pandemic_branches(results: Path) -> Outputs:
    """Collects Fig. S5b's data: the branches of our tree of the bootstrapped pandemic simulation by
    the substitutions on them, with the share also in the true tree, in MAPLE's tree, in CMAPLE's
    tree and, on average, in a repeat search: results -> {pandemic_branches.tsv}."""
    paths = {kind: results / PANDEMIC_BRANCHES.format(kind) for kind in ("boot", "seed")}
    if missing := [str(path) for path in paths.values() if not path.exists()]:
        raise MissingResults(f"pandemic_branches: no {', '.join(missing)}")
    boot, seed = (pd.read_csv(paths[kind], sep="\t") for kind in ("boot", "seed"))
    if not (
        boot["node"].equals(seed["node"]) and boot["branch_length"].equals(seed["branch_length"])
    ):
        raise MissingResults("pandemic_branches: the boot and seed tables are not of the same tree")
    if not (
        boot[["correct", "maple_correct", "cmaple_correct"]].isin([0, 1]).all().all()
        and seed["exact"].between(0, 1).all()
    ):
        raise MissingResults("pandemic_branches: values outside 0-1 in the per-branch tables")
    substitutions = boot["branch_length"] * PANDEMIC_SITES
    rows, covered = [], 0
    for low, high in PANDEMIC_BINS:
        inside = (substitutions >= low) & ((substitutions < high) if high is not None else True)
        covered += int(inside.sum())
        rows.append(
            {
                "substitutions_from": low,
                "substitutions_to": "" if high is None else high,
                "branches": int(inside.sum()),
                "in_true_pct": 100 * boot["correct"][inside].mean(),
                "in_maple_pct": 100 * boot["maple_correct"][inside].mean(),
                "in_cmaple_pct": 100 * boot["cmaple_correct"][inside].mean(),
                "in_repeat_pct": 100 * seed["exact"][inside].mean(),
            }
        )
    if covered != len(boot):
        raise MissingResults("pandemic_branches: the bins do not cover every branch")
    return {"pandemic_branches.tsv": pd.DataFrame(rows)}


TABLES = {
    "scaling": table_scaling,
    "random_tree": table_random_tree,
    "maple": table_maple,
    "bootstrap": table_bootstrap,
    "calibration": table_calibration,
    "baseline_10k": table_baseline_10k,
    "comparators": table_comparators,
    "scaling_methods": table_scaling_methods,
    "scaling_host_memory": table_scaling_host_memory,
    "silva_support": table_silva_support,
    "silva_clades": table_silva_clades,
    "silva_organelles": table_silva_organelles,
    "silva_gtdb": table_silva_gtdb,
    "silva_leaveout": table_silva_leaveout,
    "silva_repeat_recovery": table_silva_repeat_recovery,
    "seqlen": table_seqlen,
    "representative_sensitivity": table_representatives,
    "fastme": table_fastme,
    "fastme_cases": table_fastme_cases,
    "gtr_fit": table_gtr_fit,
    "viridian": table_viridian,
    "viridian_time": table_viridian_time,
    "pandemic_branches": table_pandemic_branches,
}


def main() -> None:
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=Path(DEFAULT_RESULTS_DIR))
    parser.add_argument("--tables-dir", type=Path, default=Path(DEFAULT_TABLES_DIR))
    parser.add_argument(
        "--tables",
        nargs="+",
        choices=list(TABLES),
        default=list(TABLES),
        metavar="TABLE",
        help=f"tables to write (default: all): {', '.join(TABLES)}",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace tables and data files that exist",
    )
    args = parser.parse_args()

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    skipped = []
    for name in args.tables:
        try:
            outputs = TABLES[name](args.results_dir)
        except (MissingResults, FileNotFoundError) as missing:
            skipped.append(name)
            print(f"make_tables: {name}: skipped, missing {missing}", file=sys.stderr)
            continue
        written = []
        for file, content in outputs.items():
            path = args.tables_dir / file
            if path.exists() and not args.overwrite:
                continue
            if file.endswith(".md"):
                table = pd.DataFrame(content).astype(object).fillna("")
                path.write_text(table.to_markdown(index=False, floatfmt="") + "\n")
            else:
                pd.DataFrame(content).to_csv(path, sep="\t", index=False, lineterminator="\n")
            written.append(file)
        kept = len(outputs) - len(written)
        print(
            f"make_tables: {name}: wrote {', '.join(written) or 'nothing'}"
            + (f" ({kept} kept, see --overwrite)" if kept else "")
        )
    if skipped:
        raise SystemExit(
            f"make_tables: skipped for missing or incomplete results: {', '.join(skipped)}"
        )


if __name__ == "__main__":
    main()
