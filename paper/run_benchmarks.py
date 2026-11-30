"""Benchmarks of vecme on simulated alignments
(tables scaling, random_tree, baseline_10k, seqlen, maple, representative_sensitivity;
figures scaling-rnasim, scaling-jc10k, scaling-random-tree, seqlen-effect, method_benchmarks;
the round-limit runs of the supplement).

Inputs:  data/datasets/<set>/<n>/rep<r>.fa, rep<r>.true.nwk                     (simulate_data.py)
         data/datasets/cmaple/simulated/aln_<size>_<scale>.maple, tree_<size>_<scale>.nwk
                                                                                (download_data.py)
Options: --experiments, --sets, --sizes, --replicates, --caps, --round-limits, --accelerator,
         --devices, --exact-max, --score-cap, --datasets-dir, --cmaple-dir, --results-dir, --vecme,
         --bme-scores, --eval-cmaple-rf, --overwrite
Flow:    each experiment x set x size x run of the paper's design
         (dataset replicate r, seed s; see runs_of)
           |
           v
         vecme -s rep<r>.fa -m JC69 --no-dedup --seed s --report-full [+ the experiment's option]
           |      (skipped if done; --no-dedup: every sequence searched, as in the paper)
           |
           v
         RF to the true tree: vecme -t <run>.nwk --supports rep<r>.true.nwk;
         10^6 and 10^7 expanded sequences: also the backbone splits; pandemic sets: eval_cmaple_rf
           |
           v
         the run's record and tree (data/results/README.md)
           |
           v
         seqlen (up to --exact-max sequences): BME lengths of our and the true trees,
         exact by bme_scores;
         representatives: BME lengths by bme_scores --cap, the paper's evaluator
         (cap: the number of sequences up to --exact-max, i.e. exact, else --score-cap);
         RF between the tree of each cap and the cap-64 tree; both added to the records
Outputs: data/results/<experiment>/<set>/vecme/<n>/<run>.{json,nwk}: the run's record and tree
           <run>: rep<r>_seed<s>, + _cap<P> (representatives), + _rounds<k> (round_limit)
         data/work/<experiment>/<set>/vecme/<n>/: vecme's outputs
           <run>.{json,log,host.json}                       the search
           <run>.vs_true.{support.nwk,json}                 RF to the true tree
           <run>.true_vs.{support.nwk,json}                 expanded alignments: backbone splits
           <run>.eval.json                                  pandemic sets (eval_cmaple_rf)
           <run>.score.json, rep<r>.true.score.json         tree lengths (seqlen, representatives)
           <run>.vs_cap64 / .vs_seed2.{support.nwk,json}    representatives: RF to the cap-64 tree
         The seqlen runs on 10^4 sites are the scaling runs of jc10k.

    pixi run -e paper python -m paper.run_benchmarks --experiments scaling --sets rnasim --sizes 1000 5000
"""

import json
import subprocess

from argparse import Namespace
from pathlib import Path
from typing import NamedTuple

from paper._config import BME_SCORES, DEFAULT_DATASETS_DIR, EVAL_CMAPLE_RF
from paper.utils import (
    branch_table,
    compare_to_truth,
    counts_from_supports,
    link_tree,
    parse_common_args,
    read_json,
    run_folder,
    run_vecme,
    search_options,
    split_counts,
    supports,
    vecme_record,
    write_json,
    write_record,
)

MODEL = "JC69"  # the distances of every simulated set
PROGRAM = "vecme"  # the program folder of every run here
SIZES = (1_000, 5_000, 10_000, 50_000, 100_000, 1_000_000, 10_000_000)
N_REPLICATES = 5  # datasets per size, or seeds on one dataset for the expanded alignments
EXPANDED_SETS = (
    "rnasim",
    "jc10k",
)  # from 10^6 sequences: clades grown from the 10^5-sequence alignment
EXPANDED_FROM = 1_000_000
BACKBONE_COUNTED_BY = "vecme --supports of the true tree over the run's tree"
# eval_cmaple_rf: the true branches of at least one expected substitution
RESOLVED_COUNTED_BY = "eval_cmaple_rf, true branches of >= 1 expected substitution"
BACKBONE_N = 100_000  # sequences of the alignment that the expanded ones grow from
CAPS = (16, 32, 64, 128, 256)
REFERENCE_CAP = 64  # the default cap, which the others are compared with
SECOND_SAMPLE = 10  # the second cap-64 run of the sweep: seed s + 10 (the paper's replicate + 11)
ROUND_LIMITS = (1, 2)
PANDEMIC_SCALES = (
    "0.00005",
    "0.0001",
    "0.00015",
)  # mean branch lengths, as in the CMAPLE file names
PANDEMIC_SIZES = (100_000, 200_000, 500_000)
PANDEMIC_SEED = 20261105
EXACT_MAX = 10_000  # sequences up to which trees are scored exactly
SCORE_CAP = 1024  # representatives per clade of the paper's evaluator above EXACT_MAX

# Sets and sizes of each experiment in the paper
DESIGN = {
    "scaling": {"rnasim": SIZES, "jc10k": SIZES, "jc1k": (10_000,), "yule10k": SIZES},
    "random_start": {"rnasim": (10_000,), "jc10k": (10_000,)},
    "seqlen": {
        "jc10k": (10_000,),
        "jc100k": (10_000, 100_000),
        "jc1000k": (10_000, 100_000),
    },
    "representatives": {s: (10_000, 100_000, 1_000_000) for s in ("rnasim", "jc10k")},
    "round_limit": {s: (100_000, 1_000_000, 10_000_000) for s in ("rnasim", "jc10k", "yule10k")},
    "pandemic": {f"cmaple_{scale}": PANDEMIC_SIZES for scale in PANDEMIC_SCALES},
}


class Run(NamedTuple):
    """One vecme run: experiment, set, size, dataset replicate, seed, name, extra options."""

    experiment: str
    set: str
    n: int
    rep: int
    seed: int
    name: str
    options: tuple[str, ...] = ()


def paper_seeds(set_name: str, n: int) -> list[tuple[int, int]]:
    """Gives the paper's runs of one dataset size: (set, n) -> [(dataset replicate, seed)].

    The expanded alignments exist once:
    five seeds on replicate 0; otherwise five replicates, seed replicate + 1.
    """
    if set_name in EXPANDED_SETS and n >= EXPANDED_FROM:
        return [(0, s) for s in range(1, N_REPLICATES + 1)]
    return [(r, r + 1) for r in range(N_REPLICATES)]


def runs_of(
    experiment: str, set_name: str, n: int, caps: list[int], round_limits: list[int]
) -> list[Run]:
    """Lists the paper's runs of one experiment, set and size: (experiment, set, n) -> runs."""
    if experiment == "pandemic":
        return [Run(experiment, set_name, n, 0, PANDEMIC_SEED, f"rep0_seed{PANDEMIC_SEED}")]
    pairs = paper_seeds(set_name, n)
    # One run (replicate 0, seed 1) for the sweep at 10^6 and the round limits at 10^7
    if (experiment == "representatives" and n >= EXPANDED_FROM) or (
        experiment == "round_limit" and n > EXPANDED_FROM
    ):
        pairs = [(0, 1)]
    runs = []
    for r, s in pairs:
        if experiment == "representatives":
            for p in caps:
                runs.append(
                    Run(
                        experiment,
                        set_name,
                        n,
                        r,
                        s,
                        f"rep{r}_seed{s}_cap{p}",
                        ("--representative-cap", str(p)),
                    )
                )
            if REFERENCE_CAP in caps:
                s2, p = s + SECOND_SAMPLE, REFERENCE_CAP
                runs.append(
                    Run(
                        experiment,
                        set_name,
                        n,
                        r,
                        s2,
                        f"rep{r}_seed{s2}_cap{p}",
                        ("--representative-cap", str(p)),
                    )
                )
        elif experiment == "round_limit":
            for k in round_limits:
                runs.append(
                    Run(
                        experiment,
                        set_name,
                        n,
                        r,
                        s,
                        f"rep{r}_seed{s}_rounds{k}",
                        ("--max-rounds", str(k)),
                    )
                )
        elif experiment == "random_start":
            runs.append(Run(experiment, set_name, n, r, s, f"rep{r}_seed{s}", ("-t", "random")))
        else:
            runs.append(Run(experiment, set_name, n, r, s, f"rep{r}_seed{s}"))
    return runs


def design(args: Namespace) -> list[Run]:
    """Lists the runs the options select:
    args -> runs, in the order of the experiments, sets and sizes."""
    runs = []
    for experiment in args.experiments:
        for set_name, sizes in DESIGN[experiment].items():
            if args.sets and set_name not in args.sets:
                continue
            for n in args.sizes or sizes:
                for r in runs_of(experiment, set_name, n, args.caps, args.round_limits):
                    if args.replicates is None or r.rep in args.replicates:
                        runs.append(r)
    return runs


def dataset_files(args: Namespace, r: Run) -> tuple[Path, Path]:
    """Finds a run's alignment and true tree: run -> (alignment, true tree)."""
    if r.experiment == "pandemic":
        scale, size = r.set.removeprefix("cmaple_"), f"{r.n // 1000}K"
        return (
            args.cmaple_dir / f"aln_{size}_{scale}.maple",
            args.cmaple_dir / f"tree_{size}_{scale}.nwk",
        )
    folder = args.datasets_dir / r.set / str(r.n)
    return folder / f"rep{r.rep}.fa", folder / f"rep{r.rep}.true.nwk"


def experiment_of(r: Run) -> str:
    """Gives the experiment whose folders hold a run: run -> experiment.

    The seqlen runs on 10^4 sites are the scaling runs of jc10k.
    """
    return "scaling" if r.experiment == "seqlen" and r.set == "jc10k" else r.experiment


def prefix_of(args: Namespace, r: Run) -> Path:
    """Gives the prefix of vecme's outputs of a run:
    run -> data/work/<experiment>/<set>/vecme/<n>/<name>."""
    return run_folder(args.work_dir, experiment_of(r), r.set, PROGRAM, r.n) / r.name


def record_of(args: Namespace, r: Run) -> Path:
    """Gives the path of a run's record:
    run -> data/results/<experiment>/<set>/vecme/<n>/<name>.json."""
    return run_folder(args.results_dir, experiment_of(r), r.set, PROGRAM, r.n) / f"{r.name}.json"


def infer(args: Namespace, r: Run) -> dict:
    """Runs vecme on a run's alignment unless its report exists: run -> the report."""
    alignment, _ = dataset_files(args, r)
    if not alignment.exists():
        raise FileNotFoundError(
            f"{alignment} is missing: run simulate_data.py or download_data.py first"
        )
    options = [
        *search_options(args, alignment, MODEL),
        "--seed",
        str(r.seed),
        "--report-full",
        *r.options,
    ]
    return run_vecme(args.vecme, options, prefix_of(args, r), args.overwrite)


def backbone_errors(args: Namespace, prefix: Path, true_tree: Path, n: int) -> dict:
    """Counts the backbone splits of the true tree missing from a tree:
    (run prefix, true tree, n) -> vs_true_backbone of the record.

    The 10^6- and 10^7-sequence alignments grow each sequence of a 10^5-sequence alignment into a
    clade of n / 10^5: the true splits with more than n / 10^5 leaves on each side are the
    10^5-sequence tree's.
    Writes <prefix>.true_vs.{support.nwk,json} (the true tree's branches over the run's tree).
    """
    compared = Path(f"{prefix}.true_vs")
    supports(args.vecme, true_tree, Path(f"{prefix}.nwk"), compared, args.overwrite)
    _, branches = branch_table(Path(f"{compared}.support.nwk"))
    backbone = branches["p"] > n // BACKBONE_N
    missing = int((branches["exact"][backbone] < 100.0).sum())
    return split_counts(int(backbone.sum()), missing, BACKBONE_COUNTED_BY)


def eval_pandemic(args: Namespace, prefix: Path, true_tree: Path, sites: int) -> dict:
    """Scores a pandemic-set tree with eval_cmaple_rf unless done:
    (run prefix, true tree) -> its record.

    All-splits RF and RF on the true branches of >= 0.5 and >= 1 expected substitution,
    as in the paper.
    """
    out = Path(f"{prefix}.eval.json")
    if args.overwrite or not out.exists():
        result = subprocess.run(
            [args.eval_cmaple_rf, str(true_tree), f"{prefix}.nwk", str(sites)],
            check=True,
            capture_output=True,
            text=True,
        )
        out.write_text(result.stdout, encoding="utf-8")
    return json.loads(out.read_text(encoding="utf-8"))


def compare(args: Namespace, r: Run, report: dict) -> dict:
    """Compares a run's tree with the true tree:
    (run, its report) -> the record's fields vs_true (None without a true tree) and the others.

    Pandemic sets: eval_cmaple_rf on all splits (its percentage as written) and on the true
    branches of at least one expected substitution (vs_true_resolved).
    """
    _, true_tree = dataset_files(args, r)
    prefix = prefix_of(args, r)
    if not true_tree.exists():
        print(f"no true tree {true_tree}: {prefix} not compared")
        return {"vs_true": None}
    if r.experiment == "pandemic":
        e = eval_pandemic(args, prefix, true_tree, report["details"]["input"]["sites"])
        resolved = e["n_true_res10"], e["n_true_res10"] - e["common_res10"]
        return {
            "vs_true": split_counts(
                e["n_true_splits"], e["n_true_splits"] - e["common_all"], "eval_cmaple_rf"
            )
            | {"missed_pct": e["rf_all_pct"]},
            "vs_true_resolved": split_counts(*resolved, RESOLVED_COUNTED_BY)
            | {"missed_pct": e["rf_res10_pct"]},
            "eval_cmaple_rf": e,
        }
    compare_to_truth(args.vecme, Path(f"{prefix}.nwk"), true_tree, args.overwrite)
    fields = {"vs_true": counts_from_supports(read_json(Path(f"{prefix}.vs_true.json")))}
    if r.set in EXPANDED_SETS and r.n >= EXPANDED_FROM:
        fields["vs_true_backbone"] = backbone_errors(args, prefix, true_tree, r.n)
    return fields


def write_run(args: Namespace, r: Run, report: dict) -> None:
    """Writes a run's record and tree: (run, its report) -> None."""
    prefix = prefix_of(args, r)
    fields = compare(args, r, report)
    details = {"eval_cmaple_rf": fields.pop("eval_cmaple_rf")} if "eval_cmaple_rf" in fields else {}
    host = read_json(Path(f"{prefix}.host.json"))
    record = vecme_record(report, host, experiment_of(r), r.set, r.rep, **fields)
    record["details"] |= details
    write_record(record_of(args, r), record)
    link_tree(Path(f"{prefix}.nwk"), record_of(args, r).with_suffix(".nwk"))


def add_to_record(args: Namespace, r: Run, fields: dict) -> None:
    """Adds fields to a run's record: (run, fields) -> None."""
    path = record_of(args, r)
    write_record(path, read_json(path) | fields)


def score(
    args: Namespace,
    alignment: Path,
    trees: list[Path],
    outputs: list[Path],
    cap: int | None = None,
) -> list[float]:
    """Computes the BME lengths of trees on one alignment unless done:
    (alignment, trees, outputs) -> lengths.

    bme_scores: exact from the full distance matrix, or with cap, the paper's evaluator with at most
    cap representatives per clade (exact when cap >= the number of sequences).
    Each output is a JSON object with "bme_length".
    """
    todo = [(t, o) for t, o in zip(trees, outputs) if args.overwrite or not o.exists()]
    if todo:
        command = [
            args.bme_scores,
            "-s",
            str(alignment),
            "-m",
            MODEL,
            *(["--cap", str(cap)] if cap else []),
            *(str(t) for t, _ in todo),
        ]
        lines = subprocess.run(
            command, check=True, capture_output=True, text=True
        ).stdout.splitlines()
        assert len(lines) == len(
            todo
        ), f"bme_scores gave {len(lines)} lengths for {len(todo)} trees"
        for (tree, out), line in zip(todo, lines):
            record = json.loads(line)
            assert record["tree"] == str(tree), (record["tree"], tree)
            write_json(
                out,
                {
                    "tree": str(tree),
                    "bme_length": record["bme_length"],
                    "scorer": "bme_scores",
                    "cap": cap,
                },
            )
    return [read_json(o)["bme_length"] for o in outputs]


def rf_between(args: Namespace, prefix: Path, other: Path, label: str) -> float:
    """Computes the RF distance between two runs' trees:
    (run prefix, other run's prefix) -> RF in %.

    Writes <prefix>.<label>.{support.nwk,json};
    for binary trees on the same leaves, RF = 100 - mean exact support.
    """
    compared = Path(f"{prefix}.{label}")
    report = supports(
        args.vecme,
        Path(f"{prefix}.nwk"),
        Path(f"{other}.nwk"),
        compared,
        args.overwrite,
    )
    return 100.0 - report["supports"]["mean_exact"]


def representative_records(args: Namespace, runs: list[Run]) -> None:
    """Scores the sweep of the cap on representatives: runs -> their records, completed.

    Per tree: its BME length by the paper's evaluator (bme_length_rescored; cap = n when exact)
    and, for the caps other than 64, its RF distance to the cap-64 tree of the same seed
    (vs_reference); for the first cap-64 tree, the RF distance to the second sample's.
    """
    sweep = [r for r in runs if r.experiment == "representatives"]
    for set_name, n, rep in sorted({(r.set, r.n, r.rep) for r in sweep}):
        group = [r for r in sweep if (r.set, r.n, r.rep) == (set_name, n, rep)]
        prefixes = {r.name: prefix_of(args, r) for r in group}
        trees = [Path(f"{p}.nwk") for p in prefixes.values()]
        if not all(t.exists() for t in trees):
            print(f"representatives {set_name} {n} rep{rep}: trees missing, not scored")
            continue
        alignment, _ = dataset_files(args, group[0])
        score_cap = n if n <= args.exact_max else args.score_cap
        lengths = score(
            args,
            alignment,
            trees,
            [Path(f"{p}.score.json") for p in prefixes.values()],
            score_cap,
        )
        seed = min(r.seed for r in group)  # the first sample; the second is seed + SECOND_SAMPLE
        reference = f"rep{rep}_seed{seed}_cap{REFERENCE_CAP}"
        second = f"rep{rep}_seed{seed + SECOND_SAMPLE}_cap{REFERENCE_CAP}"
        for r, length in zip(group, lengths):
            cap, prefix = int(r.options[-1]), prefixes[r.name]
            fields: dict = {"bme_length_rescored": {"value": length, "cap": score_cap}}
            other = None
            if r.seed == seed and cap != REFERENCE_CAP:
                other, label = reference, "vs_cap64"
            elif r.seed == seed and cap == REFERENCE_CAP:
                other, label = second, "vs_seed2"
            if other in prefixes:
                rf = rf_between(args, prefix, prefixes[other], label)
                fields["vs_reference"] = {"run": other, "missed_pct": rf}
            add_to_record(args, r, fields)


def seqlen_records(args: Namespace, runs: list[Run]) -> None:
    """Scores the seqlen trees and their true trees exactly: runs -> their records, completed.

    Per dataset of at most --exact-max sequences (the paper: 10^4): the BME lengths of our tree
    (bme_length_rescored) and of the true tree on the same alignment (true_bme_length_rescored).
    """
    for r in runs:
        if r.experiment != "seqlen" or r.n > args.exact_max:
            continue
        alignment, true_tree = dataset_files(args, r)
        prefix = prefix_of(args, r)
        tree = Path(f"{prefix}.nwk")
        if not (tree.exists() and true_tree.exists()):
            print(f"seqlen {r.set} rep{r.rep}: trees missing, not scored")
            continue
        true_score = prefix.parent / f"rep{r.rep}.true.score.json"
        ours, truth = score(
            args,
            alignment,
            [tree, true_tree],
            [Path(f"{prefix}.score.json"), true_score],
        )
        add_to_record(
            args,
            r,
            {
                "bme_length_rescored": {"value": ours, "cap": None},
                "true_bme_length_rescored": {"value": truth, "cap": None},
            },
        )


def main() -> None:
    parser = parse_common_args(__doc__)
    parser.add_argument("--experiments", nargs="+", choices=list(DESIGN), default=list(DESIGN))
    parser.add_argument("--sets", nargs="+", help="only these sets (default: each experiment's)")
    parser.add_argument("--sizes", nargs="+", type=int, help="these sizes instead of each set's")
    parser.add_argument(
        "--replicates",
        nargs="+",
        type=int,
        help="only these dataset replicates (default: all)",
    )
    parser.add_argument(
        "--caps",
        nargs="+",
        type=int,
        default=list(CAPS),
        help="representatives: caps to run",
    )
    parser.add_argument(
        "--round-limits",
        nargs="+",
        type=int,
        default=list(ROUND_LIMITS),
        help="round_limit: rounds",
    )
    parser.add_argument(
        "--exact-max",
        type=int,
        default=EXACT_MAX,
        help="score exactly up to N sequences",
    )
    parser.add_argument(
        "--score-cap",
        type=int,
        default=SCORE_CAP,
        help=f"representatives per clade when scoring above --exact-max sequences (default: {SCORE_CAP})",
    )
    parser.add_argument("--datasets-dir", type=Path, default=Path(DEFAULT_DATASETS_DIR))
    parser.add_argument(
        "--cmaple-dir",
        type=Path,
        default=Path(DEFAULT_DATASETS_DIR) / "cmaple" / "simulated",
    )
    parser.add_argument("--bme-scores", default=BME_SCORES)
    parser.add_argument("--eval-cmaple-rf", default=EVAL_CMAPLE_RF)
    args = parser.parse_args()

    runs = design(args)
    for i, r in enumerate(runs, 1):
        print(f"[{i}/{len(runs)}] {r.experiment} {r.set} {r.n} {r.name}", flush=True)
        if args.overwrite or not record_of(args, r).exists():
            write_run(args, r, infer(args, r))
    if "representatives" in args.experiments:
        representative_records(args, runs)
    if "seqlen" in args.experiments:
        seqlen_records(args, runs)


if __name__ == "__main__":
    main()
