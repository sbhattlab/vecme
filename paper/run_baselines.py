"""Comparison programs: FastTree, VeryFastTree, FastME, DIPPER, MAPLE and CMAPLE
(tables comparators, baseline_10k, maple; the comparator series of the scaling figures).

Each family of runs, as the paper made them:
  default       FastTree and VeryFastTree, each from its own start tree (experiment scaling):
                -nt -fastest -nosupport, -nocat on the JC69 sets (no rate variation simulated),
                -noml for the ME rows; 64 threads
  random_start  the same programs and FastME (BME SPR, its own JC69 distances)
                from one random start tree (experiment random_start)
  dipper        DIPPER on one GPU: -i m -o t -d 2 --force-binary; 12 threads (experiment scaling)
  cmaple        CMAPLE on the CMAPLE benchmark sets: default search and model, --seed 1;
                12 threads (experiment pandemic)
  maple         MAPLE: its published trees and logs (CMAPLE benchmark sets)
                scored against the truth (experiment pandemic)
Every tree is scored against the true tree by eval_cmaple_rf (true splits missed, all splits).

Inputs:  data/datasets/<set>/<n>/rep<r>.fa, rep<r>.true.nwk (simulate_data.py);
         MAPLE and CMAPLE: data/datasets/cmaple/simulated/ (download_data.py)
Options: --run FAMILY..., --sets, --sizes, --replicates, --threads, --gpu, --dipper, --cmaple,
         --overwrite,
         paths
Flow:    each family x set x size x replicate
           |
           v
         the program (wall time, CPU time and peak memory from the OS)
           |      (skipped if its record exists)
           v
         eval_cmaple_rf against the true tree -> the run's record and tree (data/results/README.md)
Outputs: data/results/<experiment>/<set>/<program>/<n>/rep<r>.{json,nwk}: each run's record and tree
           programs: fasttree_me, fasttree_ml, veryfasttree_me, veryfasttree_ml, fastme, dipper;
           cmaple: cmaple (rep0_seed1); maple: maple_published
         data/work/<experiment>/<set>/<program>/<n>/: the programs' trees and inputs;
           random_start/<set>/random_tree/<n>/rep<r>.nwk: the random start tree (vecme)

    pixi run -e paper python -m paper.run_baselines --run default --sets rnasim --sizes 1000 --replicates 0
"""

import json
import os
import re
import subprocess

from argparse import Namespace
from pathlib import Path

from paper._config import (
    CMAPLE,
    DEFAULT_DATASETS_DIR,
    EVAL_CMAPLE_RF,
    FASTME,
    FASTTREE,
    VERYFASTTREE,
)
from paper.utils import (
    RESOLVED_COUNTED_BY,
    cpu_model,
    link_tree,
    parse_common_args,
    run_folder,
    run_vecme,
    split_counts,
    timed,
    with_edge_lengths,
    write_record,
)

SIZES = (1000, 5000, 10000, 50000, 100000)
# Sets, sizes and replicates of each family, as recorded
GRIDS = {
    "default": {"rnasim": SIZES, "jc10k": SIZES, "jc1k": (10000,), "yule10k": SIZES},
    "random_start": {"rnasim": SIZES, "jc10k": SIZES, "jc1k": (10000,)},
    "dipper": {
        "rnasim": (*SIZES, 1000000),
        "jc10k": (*SIZES, 1000000),
        "jc1k": (10000,),
        "yule10k": (*SIZES, 1000000),
    },
}
REPLICATES = 5  # up to 100,000 sequences; one above
THREADS = 64  # CPU programs, as recorded
DIPPER_THREADS = 12  # DIPPER: the CPU threads of every vecme run of the paper
CMAPLE_THREADS = 12  # CMAPLE: as many as DIPPER
CMAPLE_SEED = 1
FAMILIES = ("default", "random_start", "dipper", "cmaple", "maple")
# The experiment whose folders each family writes
EXPERIMENTS = {
    "default": "scaling",
    "random_start": "random_start",
    "dipper": "scaling",
    "cmaple": "pandemic",
    "maple": "pandemic",
}
DEFAULT_METHODS = ("FastTree-ML", "VeryFastTree-ML", "FastTree-ME", "VeryFastTree-ME")
# Method -> its program folder and the program's name
PROGRAMS = {
    "FastTree-ME": ("fasttree_me", "FastTree"),
    "FastTree-ML": ("fasttree_ml", "FastTree"),
    "VeryFastTree-ME": ("veryfasttree_me", "VeryFastTree"),
    "VeryFastTree-ML": ("veryfasttree_ml", "VeryFastTree"),
    "VFT-ME": ("veryfasttree_me", "VeryFastTree"),
    "VFT-ML": ("veryfasttree_ml", "VeryFastTree"),
    "FastME-SPR": ("fastme", "FastME"),
}
JC69_SETS_PREFIXES = ("jc", "yule")  # simulated under JC69: -nocat
RANDOM_START_EDGE = 0.05  # branch length of every edge of the random start tree, as recorded
START_TREE = "random_tree"  # the work folder of the random start trees
DIPPER_FLAGS = ["-i", "m", "-o", "t", "-d", "2", "--force-binary"]
# MAPLE and CMAPLE: the CMAPLE benchmark's simulated sets (sequences, mean branch length),
# 30,000 sites
MAPLE_SIZES = ("100K", "200K", "500K")
MAPLE_BRANCH_LENGTHS = ("0.00005", "0.0001", "0.00015")
MAPLE_SITES = 30000
MAPLE_RUN = "rep0"  # one alignment per set
CMAPLE_RUN = f"rep0_seed{CMAPLE_SEED}"


# ---- Runs ----------------------------------------------------------------------------------------


def version(program: str) -> str:
    """Asks a program for its version: program -> its name and version, as it prints them."""
    for flag in ("-V", "-h", "-expert", "--version"):
        # A flag the program does not know fails: the next one is tried
        out = subprocess.run(
            [program, flag], capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False
        )
        if m := re.search(
            r"[A-Za-z]+ \d+(\.\d+)+( (Double|Single) precision)?",
            out.stdout + out.stderr,
        ):
            return m.group(0)
    return "unknown"


def score(eval_rf: str, true_tree: Path, tree: Path, sites: int) -> dict:
    """Scores a tree against the true tree with eval_cmaple_rf:
    (truth, tree, sites) -> its JSON record."""
    out = subprocess.run(
        [eval_rf, str(true_tree), str(tree), str(sites)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def true_counts(scores: dict) -> dict:
    """Reduces eval_cmaple_rf's record to the true splits missed:
    record -> vs_true of the run record (the percentage as eval_cmaple_rf writes it)."""
    missed = scores["n_true_splits"] - scores["common_all"]
    counts = split_counts(scores["n_true_splits"], missed, "eval_cmaple_rf")
    return counts | {"missed_pct": scores["rf_all_pct"]}


def resolved_counts(scores: dict) -> dict:
    """Reduces eval_cmaple_rf's record to the true splits of at least one expected substitution
    missed: record -> vs_true_resolved of the run record (the percentage as eval_cmaple_rf
    writes it)."""
    missed = scores["n_true_res10"] - scores["common_res10"]
    counts = split_counts(scores["n_true_res10"], missed, RESOLVED_COUNTED_BY)
    return counts | {"missed_pct": scores["rf_res10_pct"]}


def paths_of(args: Namespace, family: str, tag: str, program: str, n: int, run: str) -> tuple:
    """Names a run's record and the prefix of its program's outputs:
    (family, set, program folder, size, run) -> (record, work prefix)."""
    experiment = EXPERIMENTS[family]
    record = run_folder(args.results_dir, experiment, tag, program, n) / f"{run}.json"
    return record, run_folder(args.work_dir, experiment, tag, program, n) / run


def baseline_record(
    family: str,
    tag: str,
    program: str,
    n: int,
    sites: int,
    rep: int,
    software: dict,
    hardware: dict,
    start_tree: str,
    measured: dict,
    scores: dict,
    **details,
) -> dict:
    """Builds the record of one comparison run (data/results/README.md):
    (its set, program, size, replicate, software, hardware, start, measures, scores) -> record."""
    return {
        "experiment": EXPERIMENTS[family],
        "dataset": tag,
        "program": program,
        "sequences": n,
        "sites": sites,
        "replicate": rep,
        "seed": None,
        "software": software,
        "hardware": hardware,
        "start_tree": start_tree,
        "time_s": {"wall": measured["time"]},
        "memory_mib": {"host_peak": measured["peak_ram_mb"], "gpu_peak": None},
        "bme_length": None,
        "vs_true": true_counts(scores),
        "details": {"cpu_time_s": measured["cpu_time_sec"], "eval_cmaple_rf": scores, **details},
    }


def cpu_hardware(threads: int) -> dict:
    """Describes a CPU run's hardware: threads -> hardware of the record."""
    return {"gpus": [], "cpu": cpu_model(), "cpu_threads": threads}


def alignment_sites(fasta: Path) -> int:
    """Counts the sites of an aligned FASTA file from its first sequence: path -> sites."""
    sites = 0
    with open(fasta, encoding="utf-8") as handle:
        handle.readline()
        for line in handle:
            if line.startswith(">"):
                break
            sites += len(line.strip())
    return sites


def run_default(args, tag: str, n: int, rep: int) -> None:
    """Runs FastTree and VeryFastTree in their default pipelines on one alignment:
    -> one record per method."""
    fasta = args.datasets_dir / tag / str(n) / f"rep{rep}.fa"
    true_tree = fasta.with_name(f"rep{rep}.true.nwk")
    for method in DEFAULT_METHODS:
        program, name = PROGRAMS[method]
        record_path, prefix = paths_of(args, "default", tag, program, n, f"rep{rep}")
        if record_path.exists() and not args.overwrite:
            continue
        flags = ["-nt", "-fastest", "-nosupport"]
        flags += ["-nocat"] if tag.startswith(JC69_SETS_PREFIXES) else []
        flags += ["-noml"] if method.endswith("-ME") else []
        tree = prefix.with_suffix(".nwk")
        tree.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
        if method.startswith("FastTree"):
            binary, measured = args.fasttree, timed([args.fasttree, *flags, str(fasta)], env, tree)
            options = flags
        else:
            binary = args.veryfasttree
            options = [*flags, "-threads", str(args.threads)]
            measured = timed([binary, *options, "-out", str(tree), str(fasta)], env)
        sites = alignment_sites(fasta)
        software = {
            "name": name,
            "version": version(binary).split(" ", 1)[-1],
            "options": " ".join(options),
        }
        scores = score(args.eval_cmaple_rf, true_tree, tree, sites)
        record = baseline_record(
            "default", tag, program, n, sites, rep, software, cpu_hardware(args.threads), "own",
            measured, scores,
        )  # fmt: skip
        write_record(record_path, record)
        link_tree(tree, record_path.with_suffix(".nwk"))


def write_phylip_alignment(fasta: Path, out: Path) -> None:
    """Writes an aligned FASTA file as sequential PHYLIP for FastME: (fasta, out) -> file."""
    names, seqs = [], []
    with open(fasta, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                names.append(line[1:].split()[0])
                seqs.append([])
            else:
                seqs[-1].append(line.strip())
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(f" {len(names)} {len(''.join(seqs[0]))}\n")
        for name, parts in zip(names, seqs):
            handle.write(f"{name} {''.join(parts)}\n")


def run_random_start(args, tag: str, n: int, rep: int) -> None:
    """Runs the programs from one random start tree on one alignment: -> one record per program."""
    fasta = args.datasets_dir / tag / str(n) / f"rep{rep}.fa"
    true_tree = fasta.with_name(f"rep{rep}.true.nwk")
    sites = alignment_sites(fasta)
    # The random start: vecme's random tree (no search), every edge 0.05 long
    _, start_prefix = paths_of(args, "random_start", tag, START_TREE, n, f"rep{rep}")
    start_args = [
        "-s",
        str(fasta),
        "-m",
        "JC69",
        "-t",
        "random",
        "--max-rounds",
        "0",
        "--no-branch-lengths",
    ]
    run_vecme(
        args.vecme,
        [*start_args, "--seed", str(rep + 1), "-a", "cpu"],
        start_prefix,
        args.overwrite,
    )
    start = with_edge_lengths(
        Path(f"{start_prefix}.nwk"), RANDOM_START_EDGE, Path(f"{start_prefix}.lengths.nwk")
    )
    start_scores = score(args.eval_cmaple_rf, true_tree, start, sites)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
    jc = ["-nocat"] if tag.startswith(JC69_SETS_PREFIXES) else []
    vft = ["-nt", "-fastest"]
    tail = ["-intree", str(start), "-threads", str(args.threads), "-quiet"]
    ft = ["-nt", "-fastest"]
    # Each program up to the sizes it was recorded at: method -> (wanted, binary, options,
    # tree written to the standard output)
    runs = {
        "VFT-ME": (True, args.veryfasttree, [*vft, "-noml", "-nosupport", *tail], False),
        "VFT-ML": (n <= 10000, args.veryfasttree, [*vft, *jc, "-nosupport", *tail], False),
        "FastTree-ME": (
            n <= 50000 or (tag == "rnasim" and n <= 100000),
            args.fasttree,
            [*ft, "-noml", "-nosupport", "-intree", str(start), "-quiet"],
            True,
        ),
        "FastTree-ML": (
            n <= 10000,
            args.fasttree,
            [*ft, *jc, "-nosupport", "-intree", str(start), "-quiet"],
            True,
        ),
        "FastME-SPR": (n <= 5000, args.fastme, ["-dJ", "-s", "-T", str(args.threads)], False),
    }
    for method, (wanted, binary, options, to_stdout) in runs.items():
        if not wanted:
            continue
        program, name = PROGRAMS[method]
        record_path, prefix = paths_of(args, "random_start", tag, program, n, f"rep{rep}")
        if record_path.exists() and not args.overwrite:
            continue
        tree = prefix.with_suffix(".nwk")
        tree.parent.mkdir(parents=True, exist_ok=True)
        if method == "FastME-SPR":
            phylip = prefix.with_suffix(".phy")
            write_phylip_alignment(fasta, phylip)
            cmd = [binary, "-i", str(phylip), "-u", str(start), *options, "-o", str(tree)]
        elif to_stdout:
            cmd = [binary, *options, str(fasta)]
        else:
            cmd = [binary, *options, "-out", str(tree), str(fasta)]
        measured = timed(cmd, env, tree if to_stdout else None)
        if method == "FastME-SPR":
            phylip.unlink(missing_ok=True)
        software = {
            "name": name,
            "version": version(binary).split(" ", 1)[-1],
            "options": " ".join(o.replace(str(start), "<random start>") for o in options),
        }
        record = baseline_record(
            "random_start", tag, program, n, sites, rep, software, cpu_hardware(args.threads),
            "random", measured, score(args.eval_cmaple_rf, true_tree, tree, sites),
            start_tree_vs_true=true_counts(start_scores), start_tree_edge=RANDOM_START_EDGE,
        )  # fmt: skip
        write_record(record_path, record)
        link_tree(tree, record_path.with_suffix(".nwk"))


def run_dipper(args, tag: str, n: int, rep: int) -> None:
    """Runs DIPPER on one GPU on one alignment: -> its record."""
    record_path, prefix = paths_of(args, "dipper", tag, "dipper", n, f"rep{rep}")
    if record_path.exists() and not args.overwrite:
        return
    if not args.dipper:
        raise SystemExit(
            "run_baselines: --run dipper needs --dipper (DIPPER is not in the paper environment)"
        )
    fasta = args.datasets_dir / tag / str(n) / f"rep{rep}.fa"
    true_tree = fasta.with_name(f"rep{rep}.true.nwk")
    tree = prefix.with_suffix(".nwk")
    tree.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS=str(args.threads))
    measured = timed([args.dipper, *DIPPER_FLAGS, "-I", str(fasta), "-O", str(tree)], env)
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", args.gpu],
        capture_output=True,
        text=True,
        check=False,  # without nvidia-smi, the record keeps no GPU name
    ).stdout.strip()
    sites = alignment_sites(fasta)
    software = {
        "name": "DIPPER",
        "version": version(args.dipper).split(" ", 1)[-1],
        "options": " ".join(DIPPER_FLAGS),
    }
    hardware = {"gpus": [gpu] if gpu else [], "cpu": cpu_model(), "cpu_threads": args.threads}
    record = baseline_record(
        "dipper", tag, "dipper", n, sites, rep, software, hardware, "own", measured,
        score(args.eval_cmaple_rf, true_tree, tree, sites),
    )  # fmt: skip
    write_record(record_path, record)
    link_tree(tree, record_path.with_suffix(".nwk"))


def run_cmaple(args) -> None:
    """Runs CMAPLE on the CMAPLE benchmark's sets, with its default search and model:
    -> one record per set (cmaple)."""
    folder = args.datasets_dir / "cmaple" / "simulated"
    options = ["--seed", str(CMAPLE_SEED), "-nt", str(args.threads), "--overwrite"]
    software = {
        "name": "CMAPLE",
        "version": version(args.cmaple).split(" ", 1)[-1],
        "options": " ".join(options),
    }
    for bl in MAPLE_BRANCH_LENGTHS:
        for size in MAPLE_SIZES:
            n, tag = int(size[:-1]) * 1000, f"cmaple_{bl}"
            record_path, prefix = paths_of(args, "cmaple", tag, "cmaple", n, CMAPLE_RUN)
            if record_path.exists() and not args.overwrite:
                continue
            prefix.parent.mkdir(parents=True, exist_ok=True)
            alignment = folder / f"aln_{size}_{bl}.maple"
            measured = timed(
                [args.cmaple, "-aln", str(alignment), "--prefix", str(prefix), *options]
            )
            tree = Path(f"{prefix}.treefile")
            scores = score(args.eval_cmaple_rf, folder / f"tree_{size}_{bl}.nwk", tree, MAPLE_SITES)
            record = baseline_record(
                "cmaple", tag, "cmaple", n, MAPLE_SITES, 0, software, cpu_hardware(args.threads),
                "own", measured, scores,
            )  # fmt: skip
            resolved = {"vs_true_resolved": resolved_counts(scores)}
            write_record(record_path, record | {"seed": CMAPLE_SEED} | resolved)
            link_tree(tree, record_path.with_suffix(".nwk"))
            print(f"run_baselines: cmaple {tag} {n} done", flush=True)


def log_time_memory(log: Path) -> tuple[dict, float | None]:
    """Reads a program's run time and peak memory from its log:
    path -> ({"wall": s} from GNU time, or {"wall": None, "total": s} as the program reports it,
    {} if absent; MiB or None)."""
    if not log.exists():
        return {}, None
    text = log.read_text(errors="replace")
    times: dict = {}
    if m := re.search(r"Elapsed \(wall clock\) time.*?:\s*(?:(\d+):)?(\d+):([0-9.]+)", text):
        times = {"wall": int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))}
    elif m := re.search(
        r"Time spent in total updating the topology and branch lengths:\s*([0-9.]+)",
        text,
    ):
        times = {"wall": None, "total": float(m.group(1))}
    ram = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
    return times, int(ram.group(1)) / 1024.0 if ram else None


def run_maple(args) -> None:
    """Scores MAPLE's published trees of the CMAPLE benchmark:
    -> one record per set (maple_published)."""
    folder = args.datasets_dir / "cmaple" / "simulated"
    for bl in MAPLE_BRANCH_LENGTHS:
        for size in MAPLE_SIZES:
            n = int(size[:-1]) * 1000
            true_tree = folder / f"tree_{size}_{bl}.nwk"
            tree, log = f"aln_{size}_{bl}_wo_ref_tree.tree", f"Maple_{size}_{bl}.log"
            record_path, _ = paths_of(
                args, "maple", f"cmaple_{bl}", "maple_published", n, MAPLE_RUN
            )
            if record_path.exists() and not args.overwrite:
                continue
            times, ram = log_time_memory(folder / log)
            scores = score(args.eval_cmaple_rf, true_tree, folder / tree, MAPLE_SITES)
            record = {
                "experiment": EXPERIMENTS["maple"],
                "dataset": f"cmaple_{bl}",
                "program": "maple_published",
                "sequences": n,
                "sites": MAPLE_SITES,
                "replicate": 0,
                "seed": None,
                "software": {"name": "MAPLE", "version": None, "options": None},
                "hardware": {"gpus": [], "cpu": None, "cpu_threads": None},
                "start_tree": "own",
                "time_s": times or {"wall": None},
                "memory_mib": {"host_peak": ram, "gpu_peak": None},
                "bme_length": None,
                "vs_true": true_counts(scores),
                "details": {"eval_cmaple_rf": scores, "log": log},
            }
            write_record(record_path, record)
            link_tree(folder / tree, record_path.with_suffix(".nwk"))


def main() -> None:
    parser = parse_common_args(__doc__, devices=False)
    parser.add_argument("--run", nargs="+", choices=FAMILIES, required=True, help="these families")
    parser.add_argument("--sets", nargs="+", help="datasets (default: each family's)")
    parser.add_argument("--sizes", nargs="+", type=int, help="sequences (default: each family's)")
    parser.add_argument(
        "--replicates",
        nargs="+",
        type=int,
        help="only these replicates (default: 0-4, only 0 from 10^6)",
    )
    parser.add_argument(
        "--threads", type=int, help="CPU threads (default: 64, DIPPER and CMAPLE 12)"
    )
    parser.add_argument("--gpu", default="0", help="--run dipper: GPU index (CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--dipper", help="--run dipper: the DIPPER program")
    parser.add_argument("--datasets-dir", type=Path, default=Path(DEFAULT_DATASETS_DIR))
    parser.add_argument("--eval-cmaple-rf", default=EVAL_CMAPLE_RF)
    parser.add_argument("--fasttree", default=FASTTREE)
    parser.add_argument("--veryfasttree", default=VERYFASTTREE)
    parser.add_argument("--fastme", default=FASTME)
    parser.add_argument("--cmaple", default=CMAPLE)
    args = parser.parse_args()

    steps = {
        "default": run_default,
        "random_start": run_random_start,
        "dipper": run_dipper,
    }
    for family in args.run:
        if family == "maple":
            run_maple(args)
            continue
        default = {"dipper": DIPPER_THREADS, "cmaple": CMAPLE_THREADS}.get(family, THREADS)
        family_args = Namespace(**{**vars(args), "threads": args.threads or default})
        if family == "cmaple":
            run_cmaple(family_args)
            continue
        for tag in args.sets or GRIDS[family]:
            for n in args.sizes or GRIDS[family][tag]:
                replicates = (
                    args.replicates
                    if args.replicates is not None
                    else range(REPLICATES if n <= 100000 else 1)
                )
                for rep in replicates:
                    steps[family](family_args, tag, n, rep)
                    print(f"run_baselines: {family} {tag} {n} rep{rep} done", flush=True)


if __name__ == "__main__":
    main()
