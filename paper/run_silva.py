"""SILVA Release 144: tree, bootstrap, supports, biology, domains, leave-out series, GTDB
(Fig. 4a,b; tables silva_support, silva_gtdb).

Inputs:  data/datasets/silva144/SILVA_144_SSURef_tax_silva_full_align_trunc.fasta[.gz]
                                                                                (download_data.py)
         --arb-dump: the SILVA 144 ARB database as text, made with ARB's tools
         (only for the gtdb step)
Options: --steps, --replicates, --bootstrap, --max-sites, --min-sites, --rank-first, --seed,
         --accelerator, --devices, --leaveout-runs, --arb-dump, --fasttree, --workers,
         --results-dir, --work-dir, --overwrite
Flow:    distinct     the alignment vecme searches: the 1,600 columns most occupied in the
           |          first 50,000 sequences (--max-sites, --rank-first),
           |          the sequences with at least 1,200 valid sites there
           |          (--min-sites; the others are left out);
           |          one sequence per group of identical ones (the paper's representative);
           |          every sequence's taxonomy
           v
         tree         vecme -s searched.fa -m GTR+GC --seed 1 (run seed1); reattach_left_out
           |          puts each sequence left out next to its nearest searched sequence
           |          (seed1.all.nwk)
           v
         replicates   vecme -s searched.fa ... -b r-r      (one run per replicate; spread them
           |          with --replicates)
           v
         supports     vecme -t seed1.all.nwk --supports seed1_boot.nwk
           |
           v
         records      the tree of the distinct sequences: support by split size, taxonomic F1,
           |          clade depth and organelles, the domains in every bootstrap tree
           v
         leaveout     repeat searches, and searches without groups of sequences,
           |          compared with the tree
           |
           v
         gtdb         the sequences with a GTDB classification: their own trees
                      (vecme, FastTree with --fasttree) and the tree, scored against GTDB's ranks
         Each run (a search) is skipped if its record exists, the other outputs if they exist.
Outputs: data/results/silva/silva144/                   records and trees (data/results/README.md)
           vecme/<run>.{json,nwk}                       one record and tree per run:
                                                        seed1 (the searched sequences),
                                                        seed1_boot<r> (bootstrap replicate r),
                                                        leaveout_<name>, gtdb_seed1
           vecme/seed1.all.nwk                          the tree of every sequence
           vecme/silva144_dedup_tbe_summary.json, silva144_dedup_tbe_B100_quantiles.json,
           silva144_real_biology_B100.json, domain_arrangements.json
             (the paper's record names and fields)
           fasttree_me/gtdb.{json,nwk}, fasttree_ml/gtdb.{json,nwk}
           gtdb_labelled_scores.json
         data/work/silva/silva144/                      the steps' own outputs
           taxonomy.tsv, searched.fa, left_out.fa, distinct.fa, distinct.json,
           gtdb.fa, gtdb_labels.tsv
           vecme/<run>.{nwk,json,log,host.json}         vecme's outputs (bootstrap: .boottrees)
           vecme/seed1.all.json                         reattach_left_out's counts
           vecme/seed1_boot.nwk, seed1.boot.{support.nwk,json}
           vecme/leaveout_runs.json,
           vecme/leaveout_<name>.{cmp.support.nwk,cmp.json,summary.json,branches.npz}
           fasttree_me/gtdb.{nwk,log}, fasttree_ml/gtdb.{nwk,log}

    pixi run -e paper python -m paper.run_silva --steps tree replicates --replicates 1-25
"""

# pylint: disable=redefined-outer-name

import gzip
import hashlib
import re
import shutil
import subprocess
import time

from argparse import Namespace
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from paper._config import DEFAULT_DATASETS_DIR, FASTTREE, REATTACH_LEFT_OUT
from paper.utils import (
    concatenate_trees,
    cpu_model,
    link_tree,
    options_of,
    parse_common_args,
    read_json,
    read_tree,
    run_folder,
    run_vecme,
    search_options,
    span,
    supports,
    vecme_record,
    write_json,
    write_record,
)

ALIGNMENT = f"{DEFAULT_DATASETS_DIR}/silva144/SILVA_144_SSURef_tax_silva_full_align_trunc.fasta"
# results/<experiment>/<dataset>/ (data/results/README.md)
EXPERIMENT, DATASET = "silva", "silva144"
STEPS = ("distinct", "tree", "replicates", "supports", "records", "leaveout", "gtdb")
SIZE_BINS = (
    ("2", 2, 2),
    ("3-10", 3, 10),
    ("11-100", 11, 100),
    ("101-1k", 101, 1000),
    ("1k-10k", 1001, 10000),
    (">10k", 10001, 2000000000),
)
TOP = 30  # largest phyla and classes in the biology summary
# Domain arrangements: share of misplaced sequences with which a group still counts as one
TOLERANCES = (0.01, 0.02, 0.05)
TOLERANCE = 0.02
# Names of the archaeal kingdoms in SILVA 144's paths, and the names in common use
KINGDOMS = {
    "Asgard": "Promethearchaeati",
    "TACK": "Thermoproteati",
    "DPANN": "Nanobdellati",
    "Euryarchaeota": "Methanobacteriati",
}
DPANN_NAMES = (
    "Nanobdell|Aenigmat|Micrarchae|Altarchae|Iainarchae|Woesearchae|Nanohalo|"
    "Huberarchae|Undinarchae"
)
ORGANISMS = ("metagenome", "uncultured", "unnamed_isolate", "named_species")
MIN_SEQUENCES = 4  # the fewest vecme searches
# Leave-out runs: one per phylum of at least this many distinct sequences
BIG_PHYLUM = 10000
SUPPORT_BINS = ((0, 10), (10, 30), (30, 50), (50, 70), (70, 90), (90, 95), (95, 99), (99, 100.01))
RANKS = ("domain", "phylum", "class", "order", "family", "genus", "species")
UNCLASSIFIED = "Unclassified"  # the paper's dedup label of a sequence without a path
INCERTAE_SEDIS = "Incertae Sedis"  # SILVA's name for an unplaced rank
MIN_TAXON = 5  # GTDB taxa with fewer labelled sequences are not scored
# Columns of the GTDB-classified sequences kept: at least this share of A/C/G/T
GTDB_MIN_OCCUPANCY = 0.10
GTDB_RUN = "gtdb"  # FastTree's run on the GTDB-classified sequences (it takes no seed)
CANONICAL = np.full(256, ord("-"), np.uint8)  # the base vecme reads, '-' for a missing site
for _c, _b in zip(b"ACGTUacgtu", b"ACGTTACGTT"):
    CANONICAL[_c] = _b
OCCUPIED = np.ones(256, bool)  # what the paper's column ranking counts: all but '-', '.', ' '
OCCUPIED[list(b"-. ")] = False


# ---- The alignment vecme searches ----


def fasta_records(path: Path) -> Iterator[tuple[bytes, bytes]]:
    """Reads a FASTA file (plain or .gz) one record at a time:
    path -> (header without '>', sequence)."""
    with gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb") as fh:
        header, parts = None, []
        for line in fh:
            if line.startswith(b">"):
                if header is not None:
                    yield header, b"".join(parts)
                header, parts = line[1:].rstrip(), []
            else:
                parts.append(line.rstrip())
        if header is not None:
            yield header, b"".join(parts)


def source(alignment: Path) -> Path:
    """Finds the alignment to read: path -> the path, or its .gz if only that exists."""
    gz = Path(f"{alignment}.gz")
    return gz if not alignment.exists() and gz.exists() else alignment


def dedup_labels(path: str) -> tuple[str, str]:
    """Reads a SILVA path as the paper's dedup does: path -> (phylum, genus).

    Phylum: the domain and the third name (SILVA 144: domain, kingdom, phylum),
    or the second if there are two; genus: the second-to-last name,
    or the nearest above it that is not "Incertae Sedis"; one name: that name for both.
    """
    names = [x for x in path.split(";") if x]
    if not names:
        return UNCLASSIFIED, UNCLASSIFIED
    if len(names) == 1:
        return names[0], names[0]
    phylum = f"{names[0]};{names[2] if len(names) >= 3 else names[1]}"
    genus = names[-2]
    if genus == INCERTAE_SEDIS and len(names) >= 3:
        genus = next((x for x in reversed(names[:-1]) if x != INCERTAE_SEDIS), genus)
    return phylum, genus


def majority(group: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Finds each group's most frequent label:
    (group and label id of each sequence) -> label per group.

    Ties go to the smaller id, the label met first in the file (as the paper's dedup).
    """
    n_labels = int(label.max()) + 1
    pairs, counts = np.unique(group * n_labels + label, return_counts=True)
    g, x = pairs // n_labels, pairs % n_labels
    order = np.lexsort((x, -counts, g))
    first = np.r_[True, g[order][1:] != g[order][:-1]]
    best = np.full(int(group.max()) + 1, -1, np.int64)
    best[g[order][first]] = x[order][first]
    return best


def representatives(group: np.ndarray, phylum: np.ndarray, genus: np.ndarray) -> np.ndarray:
    """Picks the sequence that stands for each group of identical ones, as the paper's dedup does:
    (group, phylum and genus ids of each searched sequence, in file order)
    -> mask of the representatives.

    The first sequence with the group's majority phylum and majority genus,
    else the first with its majority phylum.
    """
    position = np.arange(group.size)
    major_phylum = phylum == majority(group, phylum)[group]
    both = major_phylum & (genus == majority(group, genus)[group])
    first = np.full(int(group.max()) + 1, group.size, np.int64)
    np.minimum.at(first, group[major_phylum], position[major_phylum])
    has_both = np.zeros(first.size, bool)
    has_both[group[both]] = True
    first[has_both] = group.size
    np.minimum.at(first, group[both], position[both])
    mask = np.zeros(group.size, bool)
    mask[first] = True
    assert np.count_nonzero(mask) == first.size, "a group without a representative"
    return mask


def distinct(
    alignment: Path, out: Path, max_sites: int, min_sites: int, rank_first: int, overwrite: bool
) -> None:
    """Writes the alignment vecme searches:
    alignment -> searched.fa, left_out.fa, distinct.fa, distinct.json, taxonomy.tsv.

    Columns: the max_sites with the most characters other than '-', '.' and ' '
    in the first rank_first sequences (all if 0), as in the paper (ties: the earlier column),
    in order, with characters other than A, C, G, T/U as '-' (missing).
    Sequences with fewer than min_sites valid sites there go to left_out.fa,
    the others to searched.fa.
    distinct.fa: one of each group of identical searched sequences
    (the same bases and missing sites), as the paper counts distinct sequences
    (vecme searches two of each group), chosen by representatives.
    """
    if not overwrite and (out / "distinct.json").exists():
        return
    alignment = source(alignment)
    print(
        f"distinct: reading {alignment} twice (column counts, then the kept columns); "
        "this might take a while",
        flush=True,
    )
    out.mkdir(parents=True, exist_ok=True)
    counts = None
    label_ids: tuple[dict[str, int], dict[str, int]] = ({}, {})
    labels: tuple[list[int], list[int]] = ([], [])
    with open(out / "taxonomy.tsv", "w", encoding="utf-8") as tax:
        for i, (header, seq) in enumerate(fasta_records(alignment)):
            name, _, path = header.decode().partition(" ")
            tax.write(f"{name}\t{path.strip()}\n")
            for ids, label, x in zip(label_ids, labels, dedup_labels(path.strip())):
                label.append(ids.setdefault(x, len(ids)))
            if rank_first == 0 or i < rank_first:
                occupied = OCCUPIED[np.frombuffer(seq, np.uint8)]
                counts = occupied.astype(np.int64) if counts is None else counts + occupied
    if counts is None:
        raise SystemExit(f"{alignment}: no sequences")
    n_columns = counts.size
    columns = np.arange(n_columns)
    if 0 < max_sites < n_columns:
        columns = np.sort(np.lexsort((np.arange(n_columns), -counts))[:max_sites])
    groups: dict[bytes, int] = {}
    group_of, searched_index = [], []
    n_sequences = n_left_out = 0
    parts = [out / f"{name}.fa.part" for name in ("searched", "left_out", "distinct")]
    with open(parts[0], "wb") as searched, open(parts[1], "wb") as left_out:
        for i, (header, seq) in enumerate(fasta_records(alignment)):
            n_sequences += 1
            row = CANONICAL[np.frombuffer(seq, np.uint8)[columns]]
            record = b">" + header.split()[0] + b"\n" + row.tobytes() + b"\n"
            if np.count_nonzero(row != ord("-")) < min_sites:
                n_left_out += 1
                left_out.write(record)
                continue
            searched.write(record)
            key = hashlib.blake2b(row.tobytes(), digest_size=16).digest()
            group_of.append(groups.setdefault(key, len(groups)))
            searched_index.append(i)
    group, index = np.array(group_of, np.int64), np.array(searched_index, np.int64)
    phylum, genus = (np.array(x, np.int64)[index] for x in labels)
    keep = representatives(group, phylum, genus) if group.size else np.zeros(0, bool)
    with open(parts[2], "wb") as fo:
        for k, (header, seq) in enumerate(fasta_records(parts[0])):
            if keep[k]:
                fo.write(b">" + header + b"\n" + seq + b"\n")
    sizes = np.bincount(group) if group.size else np.zeros(0, np.int64)
    for part in parts:
        part.rename(part.with_suffix(""))
    write_json(
        out / "distinct.json",
        {
            "sequences": n_sequences,
            "columns": n_columns,
            "max_sites": max_sites,
            "min_sites": min_sites,
            "rank_first": rank_first,
            "left_out": n_left_out,
            "searched": n_sequences - n_left_out,
            "distinct": len(groups),
            # vecme keeps two of each group in the search and sets the others aside
            "identical_set_aside": int(np.maximum(sizes - 2, 0).sum()),
            "columns_kept": columns.tolist(),
        },
    )


def check_distinct(data: Path, report: Path) -> dict:
    """Checks that the distinct sequences are those vecme searched:
    (the distinct step's folder, the search's report) -> distinct.json's record.

    vecme's report counts the sequences it searched and the identical ones it set aside;
    both must match.
    """
    d, searched = (
        read_json(data / "distinct.json"),
        read_json(report)["details"]["input"],
    )
    ours = (d["searched"], d["identical_set_aside"])
    theirs = (searched["sequences"], searched["identical_set_aside"])
    if ours != theirs:
        raise SystemExit(f"distinct.json (searched, set aside) {ours} != vecme's {theirs}")
    return d


def reattach(data: Path, work: Path, run: str, tool: str, overwrite: bool) -> None:
    """Puts the sequences left out of the search back into its tree:
    (the distinct step's folder, vecme's folder, the search) -> <run>.all.nwk, <run>.all.json.

    Each joins its nearest searched sequence by zero-length branches
    (paper/tools/reattach_left_out.cpp, whose counts go to <run>.all.json).
    """
    out = work / f"{run}.all.json"
    if not overwrite and out.exists():
        return
    d = read_json(data / "distinct.json")
    if d["left_out"] == 0:
        shutil.copyfile(work / f"{run}.nwk", work / f"{run}.all.nwk")
        write_json(out, {"searched": d["searched"], "left_out": 0, "no_shared_site": 0})
        return
    files = (
        work / f"{run}.nwk",
        data / "searched.fa",
        data / "left_out.fa",
        work / f"{run}.all.nwk",
    )
    part = work / f"{run}.all.json.part"
    with open(part, "w", encoding="utf-8") as fo:
        subprocess.run([tool, *(str(f) for f in files)], stdout=fo, check=True)
    part.rename(out)


def read_taxonomy(data: Path) -> dict[str, str]:
    """Reads every sequence's SILVA taxonomy: the distinct step's folder -> {name: path}."""
    lines = (data / "taxonomy.tsv").read_text(encoding="utf-8").splitlines()
    return dict(line.split("\t", 1) for line in lines)


def fasta_names(path: Path) -> list[str]:
    """Reads the names of a FASTA file's sequences: path -> names, in order."""
    with open(path, "rb") as fh:
        return [line[1:].split()[0].decode() for line in fh if line.startswith(b">")]


def write_subset(source: Path, keep: set[str], out: Path) -> None:
    """Copies the named sequences of a FASTA file: (source, names) -> out."""
    with open(out, "wb") as fo:
        for header, seq in fasta_records(source):
            if header.split()[0].decode() in keep:
                fo.write(b">" + header + b"\n" + seq + b"\n")


# ---- Trees as arrays (paper.utils.read_tree) ----


def prune(tree: dict, keep: np.ndarray) -> dict:
    """Restricts a tree to some of its leaves:
    (tree, keep mask over the leaves) -> the induced tree, same arrays.

    A branch of the induced tree that merges a chain of branches gets their summed length and their
    largest TBE and exact support (none for leaves).
    Leaves keep their order; internal nodes keep their order, the root last.
    """
    parent, first, size = tree["parent"], tree["first"], tree["size"]
    cum = np.concatenate([[0], np.cumsum(keep)])
    m = int(cum[-1])
    before, below = cum[first], cum[first + size] - cum[first]
    alive = np.flatnonzero(below > 0)
    # A chain of branches merged into one has one set of kept leaves:
    # (kept before it, kept below it).
    keys, group = np.unique(before[alive] * (m + 1) + below[alive], return_inverse=True)
    n_groups = keys.size
    top = np.full(n_groups, -1, np.int64)
    np.maximum.at(top, group, alive)
    g_before, g_below = keys // (m + 1), keys % (m + 1)
    leaf = g_below == 1
    order = np.concatenate(
        [
            np.flatnonzero(leaf)[np.argsort(g_before[leaf])],
            np.flatnonzero(~leaf)[np.argsort(top[~leaf])],
        ]
    )
    new_id = np.empty(n_groups, np.int64)
    new_id[order] = np.arange(n_groups)
    group_of = np.full(parent.size, -1, np.int64)
    group_of[alive] = group
    above = parent[top]
    new_parent = np.where(above >= 0, new_id[group_of[above]], -1)
    length = np.bincount(group, weights=np.nan_to_num(tree["length"][alive]), minlength=n_groups)
    has_length = np.zeros(n_groups, bool)
    np.logical_or.at(has_length, group, ~np.isnan(tree["length"][alive]))
    length[~has_length | (g_below == m)] = np.nan
    tbe, exact = np.full(n_groups, np.nan), np.full(n_groups, np.nan)
    np.fmax.at(tbe, group, tree["tbe"][alive])
    np.fmax.at(exact, group, tree["exact"][alive])
    tbe[leaf], exact[leaf] = np.nan, np.nan
    names = tree["names"]
    return {
        "names": [names[i] for i in np.flatnonzero(keep)],
        "parent": new_parent[order],
        "first": g_before[order],
        "size": g_below[order],
        "length": length[order],
        "tbe": tbe[order],
        "exact": exact[order],
    }


def branch_rows(tree: dict) -> dict[str, np.ndarray]:
    """Lists the internal branches of the unrooted tree once each:
    tree -> {node, p, length, tbe, exact}.

    p: leaves on the smaller side; branches with p < 2 are not internal.
    When the root has two children, their branches are one:
    it is listed once, with the larger supports of the two.
    """
    n, parent, size = len(tree["names"]), tree["parent"], tree["size"]
    root = parent.size - 1
    node = np.arange(n, root)
    p = np.minimum(size[node], n - size[node])
    tbe, exact, length = (
        tree["tbe"][node].copy(),
        tree["exact"][node].copy(),
        tree["length"][node].copy(),
    )
    keep = p >= 2
    children = np.flatnonzero(parent == root)
    if children.size == 2 and (children >= n).all():
        a, b = children - n
        tbe[a], exact[a] = np.fmax(tbe[a], tbe[b]), np.fmax(exact[a], exact[b])
        length[a] = np.nansum([length[a], length[b]])
        keep[b] = False
    return {
        "node": node[keep],
        "p": p[keep],
        "length": length[keep],
        "tbe": tbe[keep],
        "exact": exact[keep],
    }


def distinct_tree(data: Path, work: Path, run: str) -> dict:
    """Reads the tree of the distinct sequences, with the bootstrap supports:
    (the distinct step's folder, vecme's folder, the search) -> tree arrays."""
    full_tree = read_tree(work / f"{run}.boot.support.nwk")
    names = set(fasta_names(data / "distinct.fa"))
    return prune(full_tree, np.array([x in names for x in full_tree["names"]]))


# ---- Records ----


def support_records(tree: dict, out: Path, n_all: int, n_boot: int, version: str, run: str) -> None:
    """Writes the supports by split size:
    (tree of the distinct sequences, folder, sequences, bootstrap trees, vecme's version,
    the search) -> the summary and quantile records."""
    b = branch_rows(tree)
    p, tbe, exact, length = b["p"], b["tbe"], b["exact"], b["length"]
    if np.isnan(tbe).any():
        raise SystemExit(
            f"{int(np.isnan(tbe).sum())} branches of the distinct sequences' tree have no support"
        )
    k = len(tree["names"])
    summary_bins, quantile_bins = [], []
    for name, lo, hi in SIZE_BINS:
        m = (p >= lo) & (p <= hi)
        x = tbe[m]
        if not m.any():
            continue
        q10, q25, q50, q75, q90 = np.percentile(x, [10, 25, 50, 75, 90])
        summary_bins.append(
            {
                "bin": name,
                "p_min": lo,
                "p_max": hi,
                "n_branches": int(m.sum()),
                "mean_tbe_pct": float(x.mean()),
                "median_tbe_pct": float(q50),
                "mean_exact_fbp_pct": float(exact[m].mean()),
                "mean_branch_length": float(np.nanmean(length[m])),
            }
        )
        positive = length[m][length[m] > 0]
        rec = {
            "bin": name,
            "p_min": lo,
            "p_max": hi,
            "n_branches": int(m.sum()),
            "mean_tbe_pct": float(x.mean()),
            "median_tbe_pct": float(q50),
            "q25_tbe_pct": float(q25),
            "q75_tbe_pct": float(q75),
            "q10_tbe_pct": float(q10),
            "q90_tbe_pct": float(q90),
            "mean_exact_fbp_pct": float(exact[m].mean()),
            "mean_pos_branch_length": float(positive.mean()) if positive.size else np.nan,
        }
        for c in (70, 80, 90):
            rec[f"n_ge{c}"] = int((x >= c).sum())
            rec[f"frac_ge{c}_pct"] = 100.0 * rec[f"n_ge{c}"] / rec["n_branches"]
        quantile_bins.append(rec)
    head = {
        "K_unique_leaves": k,
        "B_replicates": n_boot,
        "total_internal_branches": int(p.size),
        "overall_mean_tbe_pct": float(tbe.mean()),
        "overall_mean_exact_fbp_pct": float(exact.mean()),
    }
    write_json(out / "silva144_dedup_tbe_summary.json", head | {"bins": summary_bins})
    write_json(
        out / "silva144_dedup_tbe_B100_quantiles.json",
        {"K_unique_leaves": k, "N_expanded_leaves": n_all}
        | head
        | {
            "version": version,
            "source": f"{run}.boot.support.nwk, restricted to distinct.fa",
            "bins": quantile_bins,
        },
    )


def root_distances(tree: dict) -> np.ndarray:
    """Measures every node's distance from the root: tree -> one distance per node.

    Negative branch lengths (least-squares fits give some) count as 0.
    """
    length = np.maximum(np.nan_to_num(tree["length"]), 0.0).tolist()
    parent = tree["parent"].tolist()
    dist = [0.0] * len(parent)
    # children come before their parent: from the root down
    for u in range(len(parent) - 2, -1, -1):
        dist[u] = dist[parent[u]] + length[u]
    return np.array(dist)


def best_split(tree: dict, leaves: np.ndarray, name: str, dist: np.ndarray) -> dict:
    """Finds the branch whose split matches a set of leaves best, by F1:
    (tree, leaves, root_distances(tree)) -> its record.

    depth_median: the median distance from the branch's node to the leaves below it
    (None when the taxon matches the other side of the split best).
    """
    k, size, parent = len(tree["names"]), tree["size"], tree["parent"]
    root = parent.size - 1
    total = leaves.size
    below = counts(tree, leaves)[:root]
    size = size[:root]
    f1_clade = 2.0 * below / (size + total)
    f1_comp = 2.0 * (total - below) / ((k - size) + total)
    u, v = int(np.argmax(f1_clade)), int(np.argmax(f1_comp))
    comp = bool(f1_comp[v] > f1_clade[u])
    node = v if comp else u
    tp = int(total - below[node]) if comp else int(below[node])
    clade = int(k - size[node]) if comp else int(size[node])
    chain = [node]
    while chain[-1] != root:
        chain.append(int(parent[chain[-1]]))

    def val(arr: np.ndarray, x: int) -> float:
        return 0.0 if x == root or np.isnan(arr[x]) else float(arr[x])

    depth = None
    if not comp:
        below_node = np.arange(tree["first"][node], tree["first"][node] + tree["size"][node])
        depth = round(float(np.median(dist[below_node] - dist[node])), 6)

    return {
        "name": name,
        "unique_leaves": int(total),
        "best_node": node,
        "is_complement": comp,
        "clade_size": clade,
        "tp_leaves": tp,
        "purity_pct": round(100.0 * tp / clade, 4),
        "recall_pct": round(100.0 * tp / total, 4),
        "f1": round(2.0 * tp / (clade + total), 5),
        "tbe_pct": round(val(tree["tbe"], node), 4),
        "fbp_pct": round(val(tree["exact"], node), 4),
        "bl": val(tree["length"], node),
        "depth_median": depth,
        "ancestor_nodes": chain,
        "ancestor_sz": [int(tree["size"][x]) for x in chain],
        "ancestor_tbe": [round(val(tree["tbe"], x), 4) for x in chain],
        "ancestor_fbp": [round(val(tree["exact"], x), 4) for x in chain],
        "ancestor_bl": [val(tree["length"], x) for x in chain],
    }


def counts(tree: dict, leaves: np.ndarray) -> np.ndarray:
    """Counts the given leaves below every node: (tree, leaf ids) -> one count per node."""
    mark = np.zeros(len(tree["names"]) + 1, np.int64)
    mark[leaves + 1] = 1
    cum = np.cumsum(mark)
    return cum[tree["first"] + tree["size"]] - cum[tree["first"]]


def inside(tree: dict, entry: dict, leaves: np.ndarray) -> int:
    """Counts the given leaves on a taxon's side of its best split:
    (tree, its record, leaves) -> count."""
    below = int(counts(tree, leaves)[entry["best_node"]])
    return int(leaves.size - below) if entry["is_complement"] else below


def groups_of(labels: list[str]) -> dict[str, np.ndarray]:
    """Groups leaves by label, largest group first: labels -> {label: leaf ids}."""
    arr = np.array(labels)
    names, inverse, count = np.unique(arr, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(count)])
    return {
        str(names[i]): order[bounds[i] : bounds[i + 1]] for i in np.argsort(-count, kind="stable")
    }


def biology(tree: dict, taxonomy: dict[str, str], alpha: float) -> dict:
    """Scores the tree against SILVA's taxonomy:
    (tree of the distinct sequences, taxonomy) -> the biology record.

    For every domain and the TOP largest phyla and classes:
    the best-matching branch, its purity, recall, F1 and support, and its ancestors;
    and where the organelle sequences filed under Bacteria are placed.
    """
    paths = [taxonomy[x].split(";") for x in tree["names"]]

    def field(p: list[str], i: int) -> str:
        return p[i] if len(p) > i else ""

    domains = groups_of([p[0] for p in paths])
    phyla = groups_of([f"{p[0]};{field(p, 2)}" for p in paths])
    classes = groups_of([f"{p[0]};{field(p, 3)}" for p in paths])
    root = tree["parent"].size - 1
    dist = root_distances(tree)
    record = {
        "K_unique": len(paths),
        "root_node": root,
        "total_tree_length": round(float(np.nansum(tree["length"][:root])), 2),
        "gamma_alpha": alpha,
        "domains": [best_split(tree, v, n, dist) for n, v in domains.items()],
        "phyla": [best_split(tree, v, n, dist) for n, v in list(phyla.items())[:TOP]],
        "classes": [best_split(tree, v, n, dist) for n, v in list(classes.items())[:TOP]],
    }
    is_bac = np.array([p[0] == "Bacteria" for p in paths])
    chl = np.flatnonzero(is_bac & np.array(["Chloroplast" in p for p in paths]))
    mit = np.flatnonzero(is_bac & np.array(["Mitochondria" in p for p in paths]))
    organelle = np.zeros(len(paths), bool)
    organelle[chl] = organelle[mit] = True
    other = np.flatnonzero(is_bac & ~organelle)
    euk = next(e for e in record["domains"] if e["name"] == "Eukaryota")
    plant = next(e for e in record["phyla"] if e["name"] == "Eukaryota;Chloroplastida")
    record["eukaryota_clade_breakdown"] = {
        "node_id": euk["best_node"],
        "clade_size": euk["clade_size"],
        "eukaryota_total": euk["unique_leaves"],
        "bacteria_chloroplast_in_clade": inside(tree, euk, chl),
        "bacteria_chloroplast_total": int(chl.size),
        "bacteria_mitochondria_in_clade": inside(tree, euk, mit),
        "bacteria_mitochondria_total": int(mit.size),
        "other_bacteria_in_clade": inside(tree, euk, other),
        "archaea_in_clade": inside(tree, euk, domains.get("Archaea", np.array([], np.int64))),
        "chloroplastida_node_id": plant["best_node"],
        "chloroplastida_clade_size": plant["clade_size"],
        "bacteria_chloroplast_in_chloroplastida": inside(tree, plant, chl),
        "bacteria_mitochondria_in_chloroplastida": inside(tree, plant, mit),
        "other_bacteria_in_chloroplastida": inside(tree, plant, other),
    }
    return record


# Domain arrangements: masks of each distinct sequence, set by records() in this process and by
# set_codes() in each worker process of domains()
CODES: dict[str, int] = {}


def set_codes(codes: dict[str, int]) -> None:
    """Sets the domain codes in a worker process (the pool's initializer): codes -> None.

    Workers started by forkserver or spawn, the default from Python 3.14, do not inherit CODES.
    """
    CODES.clear()
    CODES.update(codes)


def domain_codes(taxonomy: dict[str, str], names: list[str]) -> dict[str, int]:
    """Encodes each sequence's domain and archaeal kingdom as bits:
    (taxonomy, names) -> {name: bits of DOMAIN_BITS}."""
    codes = {}
    for x in names:
        path = taxonomy[x]
        domain = path.split(";")[0]
        code = 1 if domain == "Eukaryota" else 0
        if domain == "Archaea":
            code |= 2
            for i, key in enumerate(KINGDOMS.values()):
                code |= (key in path) << (2 + i)
        codes[x] = code
    return codes


def nearest_branch(tree: dict, mask: np.ndarray) -> tuple[int, np.ndarray]:
    """Finds the branch nearest to a set of leaves:
    (tree, leaf mask) -> (misplaced leaves, the leaves on its side)."""
    k, first, size = len(tree["names"]), tree["first"], tree["size"]
    cum = np.r_[0, np.cumsum(mask)]
    total = int(mask.sum())
    below = cum[first + size] - cum[first]
    as_clade = (total - below) + (size - below)  # missed members plus strangers inside
    as_rest = below + ((k - size) - (total - below))  # the same for the other side of the branch
    node = int(np.argmin(np.minimum(as_clade, as_rest)))
    side = np.zeros(k, bool)
    side[first[node] : first[node] + size[node]] = True
    return int(min(as_clade[node], as_rest[node])), (
        side if as_clade[node] <= as_rest[node] else ~side
    )


def domain_distances(tree: dict) -> dict[str, float]:
    """Measures how the domains are arranged in one tree:
    tree of the distinct sequences -> distances as fractions.

    archaea_alone: the Archaea's transfer distance to the nearest branch, per archaeon;
    eukaryota_with_<X>: that of the eukaryotes' best side together with the archaea X,
    per archaeon of X outside that side.
    """
    code = np.array([CODES[x] for x in tree["names"]])
    eukaryota = (code & 1) > 0
    groups = {name: (code & (1 << (2 + i))) > 0 for i, name in enumerate(KINGDOMS)}
    groups = groups | {
        "Asgard+TACK": groups["Asgard"] | groups["TACK"],
        "Archaea": (code & 2) > 0,
    }
    archaea = groups["Archaea"]
    out = {"archaea_alone": nearest_branch(tree, archaea)[0] / max(1, int(archaea.sum()))}
    _, estar = nearest_branch(tree, eukaryota)
    for name, group in groups.items():
        distance = nearest_branch(tree, estar | group)[0]
        out[f"eukaryota_with_{name}"] = distance / max(1, int((group & ~estar).sum()))
    return out


def replicate_distances(path: Path) -> dict[str, float]:
    """Measures the domains in one bootstrap tree:
    tree file -> domain_distances of its distinct sequences."""
    tree = read_tree(path)
    return domain_distances(prune(tree, np.array([x in CODES for x in tree["names"]])))


def domains(reference: dict, boot: list[Path], workers: int) -> dict:
    """Records the domains' arrangement in the tree and each bootstrap tree:
    (tree, bootstrap trees) -> record."""
    with Pool(workers, initializer=set_codes, initargs=(dict(CODES),)) as pool:
        bootstrap = pool.map(replicate_distances, boot)
    ref = domain_distances(reference)
    counted = []
    for tolerance in TOLERANCES:
        split = [t for t in bootstrap if t["archaea_alone"] >= tolerance]
        with_asgard_tack = sum(t["eukaryota_with_Asgard+TACK"] < tolerance for t in split)
        counted.append(
            {
                "tolerance": tolerance,
                "archaea_one_group": len(bootstrap) - len(split),
                "archaea_not_one_group": len(split),
                "of_those_eukaryota_with_asgard_tack": with_asgard_tack,
            }
        )
    code = np.array(list(CODES.values()))
    sizes = {"Eukaryota": int((code & 1).sum())}
    sizes |= {name: int(((code >> (2 + i)) & 1).sum()) for i, name in enumerate(KINGDOMS)}
    sizes["Asgard+TACK"] = int(
        ((code & ((1 << 2) | (1 << 3))) > 0).sum()
    )  # Asgard is bit 2, TACK bit 3
    sizes["Archaea"] = int(((code & 2) > 0).sum())
    return {
        "bootstrap_trees": len(bootstrap),
        "tolerance_used": TOLERANCE,
        "sequences": sizes,
        "reference_archaea_one_group": bool(ref["archaea_alone"] < TOLERANCE),
        "counts": counted,
        "reference": ref,
        "bootstrap": bootstrap,
    }


def records(data: Path, work: Path, out: Path, run: str, n_boot: int, workers: int) -> None:
    """Writes the records of the tree and its bootstrap:
    (the distinct step's folder, vecme's work and results folders, the search) -> the four records.

    The runs' own records are written as they run.
    """
    d = check_distinct(data, work / f"{run}.json")
    report = read_json(work / f"{run}.json")
    tree = distinct_tree(data, work, run)
    if len(tree["names"]) != d["distinct"]:
        raise SystemExit(
            f"the tree holds {len(tree['names'])} distinct sequences, distinct.fa {d['distinct']}"
        )
    support_records(tree, out, d["sequences"], n_boot, report["version"], run)
    taxonomy = read_taxonomy(data)
    alpha = report["substitution_model"].get("alpha", np.nan)
    write_json(out / "silva144_real_biology_B100.json", biology(tree, taxonomy, alpha))
    CODES.clear()
    CODES.update(domain_codes(taxonomy, tree["names"]))
    boot = [work / f"{run}_boot{r:03d}.boottrees" for r in range(1, n_boot + 1)]
    write_json(out / "domain_arrangements.json", domains(tree, boot, workers))
    print(f"records: {len(tree['names'])} distinct sequences, {n_boot} bootstrap trees")


# ---- Leave-out series ----


def leaveout_runs(
    names: list[str], taxonomy: dict[str, str]
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Lists the leave-out runs: (distinct sequences, taxonomy) -> (categories per sequence, runs).

    Runs: three repeat searches on all sequences, then each group left out or kept alone,
    and each phylum of at least BIG_PHYLUM sequences left out.
    """
    k = len(names)
    phylum, org = np.zeros(k, np.int16), np.zeros(k, np.int8)
    wgs, length = np.zeros(k, np.int8), np.zeros(k, np.int8)
    organelle, cpr, dpann = np.zeros(k, bool), np.zeros(k, bool), np.zeros(k, bool)
    ids: dict[str, int] = {}
    for i, name in enumerate(names):
        p = taxonomy[name]
        f = p.split(";")
        o = f[-1].lower()
        phylum[i] = ids.setdefault(";".join(f[:3]), len(ids))
        if "metagenome" in o:
            org[i] = 0
        elif o.startswith("uncultured") or "unidentified" in o or "environmental" in o:
            org[i] = 1
        elif re.search(
            r"\bsp\.|\bbacterium\b|\barchaeon\b|candidatus|\bclone\b|endosymbiont|symbiont",
            o,
        ):
            org[i] = 2
        else:
            org[i] = 3
        accession, start, stop = (name.split(".") + ["0", "0"])[:3]
        m = re.match(r"^([A-Z]+)\d+$", accession)
        wgs[i] = 1 if (m and len(m.group(1)) >= 4) else 0
        span = int(stop) - int(start) + 1
        length[i] = 0 if span < 1400 else 1 if span < 1600 else 2
        organelle[i] = f[0] == "Bacteria" and ("Chloroplast" in p or "Mitochondria" in p)
        cpr[i] = "Minisyncoccota" in p
        dpann[i] = f[0] == "Archaea" and bool(re.search(DPANN_NAMES, p))
    cats = {
        "phylum": phylum,
        "org": org,
        "wgs": wgs,
        "length": length,
        "organelle": organelle,
        "cpr": cpr,
        "dpann": dpann,
    }
    runs: list[dict] = [{"name": f"seed{s}", "seed": s, "all": True} for s in (2, 3, 4)]
    for j, o in enumerate(ORGANISMS):
        runs += [
            {"name": f"drop_org_{o}", "drop": ["org", j]},
            {"name": f"only_org_{o}", "only": ["org", j]},
        ]
    runs += [
        {"name": "drop_organelles", "drop": ["organelle", 1]},
        {"name": "drop_dpann", "drop": ["dpann", 1]},
        {
            "name": "drop_fast_lineages",
            "drop_any": [["organelle", 1], ["cpr", 1], ["dpann", 1]],
        },
        {"name": "drop_genome_derived", "drop": ["wgs", 1]},
        {"name": "drop_gene_records", "drop": ["wgs", 0]},
        {"name": "drop_len_1200_1399", "drop": ["length", 0]},
        {"name": "drop_len_1400_1599", "drop": ["length", 1]},
        {"name": "drop_len_1600plus", "drop": ["length", 2]},
    ]
    count = np.bincount(phylum)
    label = {v: key for key, v in ids.items()}
    for x in (int(x) for x in np.argsort(-count, kind="stable") if count[x] >= BIG_PHYLUM):
        tag = re.sub(r"[^A-Za-z0-9]+", "_", label[x].split(";", 1)[1]).strip("_")
        runs.append(
            {
                "name": f"drop_phylum_{tag}",
                "drop": ["phylum", x],
                "label": label[x],
                "size": int(count[x]),
            }
        )
    return cats, runs


def keep_mask(run_spec: dict, cats: dict[str, np.ndarray]) -> np.ndarray:
    """Selects the sequences of a leave-out run:
    (run, categories) -> mask over the distinct sequences."""
    k = cats["phylum"].size
    if run_spec.get("all"):
        return np.full(k, True)
    if "drop" in run_spec:
        return cats[run_spec["drop"][0]] != run_spec["drop"][1]
    if "only" in run_spec:
        return cats[run_spec["only"][0]] == run_spec["only"][1]
    keep = np.full(k, True)
    for f, v in run_spec["drop_any"]:
        keep &= cats[f] != v
    return keep


def leaveout_summary(name: str, n_leaves: int, b: dict[str, np.ndarray]) -> dict:
    """Summarises a leave-out comparison:
    (run, branches) -> the share of the tree's branches found again.

    b: per branch of the tree restricted to the run's sequences: p, sup (its bootstrap TBE), exact
    (the identical split is in the new tree) and agree (transfer agreement with the new tree, in %).
    """
    p, sup, exact, agree = b["p"], b["sup"], b["exact"], b["agree"]
    out: dict = {
        "name": name,
        "leaves": n_leaves,
        "branches": int(p.size),
        "identical_pct": float(100 * exact.mean()),
        "by_support": {},
    }
    for a, c in SUPPORT_BINS:
        m = (sup >= a) & (sup < c)
        out["by_support"][f"{a}-{c}"] = [
            int(m.sum()),
            float(100 * exact[m].mean()),
            float(agree[m].mean()),
        ]
    for label, m in (
        ("deep_ge95", (p > 10000) & (sup >= 95)),
        ("mid_ge95", (p > 100) & (p <= 10000) & (sup >= 95)),
        ("all_ge95", sup >= 95),
        ("all_ge70", sup >= 70),
    ):
        if m.any():
            out[label] = {
                "n": int(m.sum()),
                "identical_pct": float(100 * exact[m].mean()),
                "mean_agreement": float(agree[m].mean()),
                "median_agreement": float(np.median(agree[m])),
                "p05_agreement": float(np.percentile(agree[m], 5)),
                "below95": int((agree[m] < 95).sum()),
                "below90": int((agree[m] < 90).sum()),
            }
    return out


def leaveout(
    data: Path,
    work: Path,
    out: Path,
    run: str,
    exe: str,
    args: Namespace,
    seed: int,
    selected: list[str] | None,
    overwrite: bool,
) -> None:
    """Runs the leave-out series:
    (the distinct step's folder, vecme's work and results folders, the search, options)
    -> the record of each run, leaveout_<name>.json, with vs_reference.

    Each run searches the distinct sequences it keeps
    (GTR+GC fitted to them; repeat searches: another seed), and every branch of the tree,
    restricted to those sequences, is looked up in the new tree
    (vecme --supports with the new tree as the one replicate);
    the comparison goes to leaveout_<name>.summary.json and .branches.npz in the work folder.
    """
    check_distinct(data, work / f"{run}.json")
    names = fasta_names(data / "distinct.fa")
    taxonomy = read_taxonomy(data)
    cats, runs = leaveout_runs(names, taxonomy)
    if overwrite or not (work / "leaveout_runs.json").exists():
        write_json(work / "leaveout_runs.json", {"runs": runs})
    reference = read_tree(work / f"{run}.boot.support.nwk")
    for spec in runs:
        if selected and spec["name"] not in selected:
            continue
        name = f"leaveout_{spec['name']}"
        if not overwrite and (out / f"{name}.json").exists():
            continue
        keep = keep_mask(spec, cats)
        subset = set(x for x, k in zip(names, keep) if k)
        if len(subset) < MIN_SEQUENCES:
            print(f"leave-out {spec['name']}: {len(subset)} sequences, not run")
            continue
        fasta = data / "distinct.fa"
        if not spec.get("all"):
            fasta = work / f"{name}.fa"
            write_subset(data / "distinct.fa", subset, fasta)
        options = [
            *search_options(args, fasta, "GTR+GC", dedup=True),
            "--seed",
            str(spec.get("seed", seed)),
            "--report-full",
        ]
        report = run_vecme(exe, options, work / name, overwrite)
        if not spec.get("all"):
            fasta.unlink()
        supports(
            exe, work / f"{run}.all.nwk", work / f"{name}.nwk", work / f"{name}.cmp", overwrite
        )
        compared = read_tree(work / f"{name}.cmp.support.nwk")
        if compared["names"] != reference["names"] or (compared["size"] != reference["size"]).any():
            raise SystemExit(f"{name}.cmp.support.nwk is not the tree of {run}.boot.support.nwk")
        mask = np.array([x in subset for x in reference["names"]])
        ref_b = branch_rows(prune(reference, mask))
        cmp_b = branch_rows(prune(compared, mask))
        branch = {
            "p": ref_b["p"],
            "sup": np.nan_to_num(ref_b["tbe"]),
            "exact": cmp_b["exact"] == 100,
            "agree": cmp_b["tbe"],
        }
        branch["delta"] = (1 - branch["agree"] / 100) * (branch["p"] - 1)
        summary = leaveout_summary(spec["name"], len(subset), branch)
        write_json(work / f"{name}.summary.json", summary)
        np.savez_compressed(
            work / f"{name}.branches.npz",
            p=branch["p"].astype("int32"),
            support=branch["sup"].astype("float32"),
            delta=branch["delta"].astype("float32"),
            exact=branch["exact"],
        )
        # the branches of the search's tree, on these sequences, that the new tree lacks
        missed = {"run": run, "missed_pct": 100.0 - summary["identical_pct"]}
        record_search(report, work, out, name, vs_reference=missed)
        print(
            f"leave-out {spec['name']}: {len(subset)} sequences, {100 * branch['exact'].mean():.1f}% identical"
        )


# ---- GTDB ----

ARB_FIELD = re.compile(
    r'^\t\t(name|acc|start|stop|tax_gtdb|tax_slv|tax_ltp)\t+(?::\d+\t)?(?:%i (\d+)|"(.*)")'
)
ARB_DATA = re.compile(r'^\t\t\tdata\t+(?::\d+\t)?"(.*)"')


def gtdb_sequences(arb_dump: Path, names: set[str], out: Path) -> None:
    """Extracts the distinct sequences with a GTDB classification:
    (ARB text dump, names) -> gtdb.fa, gtdb_labels.tsv.

    Columns kept: those with at least GTDB_MIN_OCCUPANCY A/C/G/T among these sequences.
    """
    rows: list[tuple[str, str, str, str, str]] = []
    seqs: list[bytes] = []
    cur: dict[str, str] = {}

    def flush() -> None:
        g = cur.get("tax_gtdb", "Unclassified;")
        name = f'{cur.get("acc")}.{cur.get("start")}.{cur.get("stop")}'
        if "name" in cur and not g.startswith("Unclassified") and "data" in cur and name in names:
            rows.append((name, cur["name"], g, cur.get("tax_slv", ""), cur.get("tax_ltp", "")))
            seqs.append(cur["data"].upper().encode().translate(bytes.maketrans(b"U.", b"T-")))

    with open(arb_dump, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("\tspecies\t"):
                flush()
                cur = {}
            elif line.startswith("\t\t\tdata") and "data" not in cur:
                m = ARB_DATA.match(line)
                if m:
                    cur["data"] = m.group(1)
            elif line.startswith("\t\t") and line[2] != "\t":
                m = ARB_FIELD.match(line)
                if m:
                    cur[m.group(1)] = m.group(2) or m.group(3)
            elif line.startswith("\t%)"):
                flush()
                cur = {}
    flush()
    if not rows:
        raise SystemExit(f"{arb_dump}: no GTDB-classified sequence of the tree")
    a = np.frombuffer(b"".join(seqs), dtype=np.uint8).reshape(len(seqs), -1)
    acgt = np.isin(a, np.frombuffer(b"ACGT", dtype=np.uint8))
    columns = np.flatnonzero(acgt.mean(axis=0) >= GTDB_MIN_OCCUPANCY)
    out.mkdir(parents=True, exist_ok=True)
    with (
        open(out / "gtdb.fa", "w", encoding="utf-8") as fa,
        open(out / "gtdb_labels.tsv", "w", encoding="utf-8") as tl,
    ):
        for (name, arb_name, g, slv, ltp), row in zip(rows, a[:, columns]):
            fa.write(f">{name}\n{row.tobytes().decode()}\n")
            tl.write(f"{name}\t{name}\t{arb_name}\t{g}\t{slv}\t{ltp}\n")
    print(f"GTDB: {len(rows)} sequences of the tree, {columns.size} columns")


def read_labels(path: Path) -> tuple[list[str], np.ndarray, list[np.ndarray], np.ndarray]:
    """Reads the GTDB labels: path
    -> (names, taxon id per rank and sequence, taxon sizes, Archaea mask)."""
    lab = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        lab[f[0]] = [x for x in f[3].split(";") if x]
    names = sorted(lab)
    tax = np.zeros((len(RANKS), len(names)), dtype=np.int64)
    for r in range(len(RANKS)):
        ids: dict[str, int] = {}
        for i, x in enumerate(names):
            p = lab[x]
            # an empty rank (for example "g__") is a taxon of its own
            key = ";".join(p[: r + 1]) if len(p) > r and len(p[r]) > 3 else f"?{i}"
            tax[r, i] = ids.setdefault(key, len(ids))
    sizes = [np.bincount(tax[r]) for r in range(len(RANKS))]
    archaea = np.array([lab[x][0] == "d__Archaea" for x in names])
    return names, tax, sizes, archaea


def intervals(tree: dict, index: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restricts a tree to the labelled sequences:
    (tree, label index) -> (their order, first and size of each split)."""
    labelled = np.array([x in index for x in tree["names"]])
    cum = np.concatenate([[0], np.cumsum(labelled)])
    order = np.array([index[x] for x, k in zip(tree["names"], labelled) if k])
    n = len(tree["names"])
    lo, size = (
        cum[tree["first"][n:]],
        cum[tree["first"][n:] + tree["size"][n:]] - cum[tree["first"][n:]],
    )
    keep = size >= 2
    _, first = np.unique(
        lo[keep] * (order.size + 1) + size[keep], return_index=True
    )  # several nodes, one split
    return order, lo[keep][first], size[keep][first]


def score(
    order: np.ndarray,
    lo: np.ndarray,
    size: np.ndarray,
    tax: np.ndarray,
    sizes: list[np.ndarray],
    archaea: np.ndarray,
) -> dict:
    """Scores one tree against GTDB:
    (its splits, labels) -> mean best F1 per rank and consistent branches."""
    n = order.size
    keep = (size >= 2) & (size <= n - 2)
    lo, size = lo[keep], size[keep]
    t = tax[:, order]
    res: dict = {"splits": int(lo.size)}
    for r in range(1, 6):
        best = []
        for taxon in np.flatnonzero(sizes[r] >= MIN_TAXON):
            cum = np.r_[0, np.cumsum(t[r] == taxon)]
            a = sizes[r][taxon]
            ins = cum[lo + size] - cum[lo]
            best.append(
                float(np.maximum(2 * ins / (size + a), 2 * (a - ins) / (n - size + a)).max())
            )
        best_f1 = np.array(best)
        res[RANKS[r]] = {
            "taxa": int(best_f1.size),
            "mean_f1": float(best_f1.mean()) if best_f1.size else np.nan,
            "median_f1": float(np.median(best_f1)) if best_f1.size else np.nan,
            "exact_pct": float(100 * (best_f1 == 1).mean()) if best_f1.size else np.nan,
        }
    ca = np.r_[0, np.cumsum(archaea[order])]
    na = int(archaea.sum())
    pos = np.arange(n)
    ok = np.zeros(lo.size, dtype=bool)
    for j in range(lo.size):
        a_in = ca[lo[j] + size[j]] - ca[lo[j]]
        inner = 2 * a_in < na or (
            2 * a_in == na and 2 * size[j] <= n
        )  # clades read with the root between domains
        sl = pos[lo[j] : lo[j] + size[j]] if inner else np.r_[pos[: lo[j]], pos[lo[j] + size[j] :]]
        r = len(RANKS) - 1
        while r >= 0 and t[r, sl].min() != t[r, sl].max():
            r -= 1
        if r == len(RANKS) - 1:
            ok[j] = True
            continue
        u, c = np.unique(t[r + 1, sl], return_counts=True)
        ok[j] = bool((c == sizes[r + 1][u]).all())
    res["branches_consistent_pct"] = float(100 * ok.mean())
    return res


def gtdb_fasttree(
    fasttree: str, options: list[str], program: str, args: Namespace, data: Path
) -> None:
    """Builds FastTree's tree of the GTDB-classified sequences unless its record exists:
    (FastTree, its options, program name, args, the distinct step's folder)
    -> gtdb.json and gtdb.nwk in the program's results folder.

    FastTree's tree and log (stderr) go to its work folder;
    the log's first line gives FastTree's version and threads.
    """
    work, out = (
        run_folder(root, EXPERIMENT, DATASET, program) for root in (args.work_dir, args.results_dir)
    )
    tree, record = out / f"{GTDB_RUN}.nwk", out / f"{GTDB_RUN}.json"
    if not args.overwrite and record.exists():
        return
    alignment = data / "gtdb.fa"
    command = [fasttree, *options, str(alignment)]
    work.mkdir(parents=True, exist_ok=True)
    log = work / f"{GTDB_RUN}.log"
    start = time.perf_counter()
    with (
        open(work / f"{GTDB_RUN}.nwk", "w", encoding="utf-8") as fo,
        open(log, "w", encoding="utf-8") as fe,
    ):
        subprocess.run(command, stdout=fo, stderr=fe, check=True)
    wall = time.perf_counter() - start
    header = log.read_text(encoding="utf-8").partition("\n")[0]
    version = re.search(r"Version (\S+)", header)
    threads = re.search(r"OpenMP \((\d+) threads\)", header)
    link_tree(work / f"{GTDB_RUN}.nwk", tree)
    write_record(
        record,
        {
            "experiment": EXPERIMENT,
            "dataset": DATASET,
            "program": program,
            "sequences": len(fasta_names(alignment)),
            "sites": len(next(fasta_records(alignment))[1]),
            "replicate": None,
            "seed": None,
            "software": {
                "name": "FastTree",
                "version": version.group(1) if version else None,
                "options": options_of(command),
            },
            "hardware": {
                "gpus": [],
                "cpu": cpu_model(),
                "cpu_threads": int(threads.group(1)) if threads else None,
            },
            "start_tree": "own",
            "time_s": {"wall": wall},
            "memory_mib": {"host_peak": None, "gpu_peak": None},
            "bme_length": None,
            "vs_true": None,
            "details": {},
        },
    )


def gtdb(
    data: Path,
    run: str,
    exe: str,
    args: Namespace,
    seed: int,
    arb_dump: Path | None,
    fasttree: str | None,
    ow: bool,
) -> None:
    """Scores the trees of the GTDB-classified sequences:
    (the distinct step's folder, the search, options) -> gtdb.fa and gtdb_labels.tsv there,
    the GTDB runs, gtdb_labelled_scores.json.

    Trees: the tree of the distinct sequences restricted to them ("full"),
    vecme on them alone ("ours", run gtdb_seed<s>), and FastTree's distance and likelihood trees
    ("ft_me", "ft_ml", runs gtdb of fasttree_me and fasttree_ml)
    when --fasttree is given or their records exist.
    """
    if ow or not (data / "gtdb.fa").exists():
        if arb_dump is None:
            raise SystemExit(
                "the gtdb step needs --arb-dump (SILVA 144's ARB database as text, from ARB's tools)"
            )
        gtdb_sequences(arb_dump, set(fasta_names(data / "distinct.fa")), data)
    work, out = (
        run_folder(root, EXPERIMENT, DATASET, "vecme") for root in (args.work_dir, args.results_dir)
    )
    ours = f"gtdb_seed{seed}"
    options = [
        *search_options(args, data / "gtdb.fa", "GTR+GC", dedup=True),
        "--seed",
        str(seed),
        "--report-full",
    ]
    search(exe, options, work, out, ours, ow)
    paths = {"ours": out / f"{ours}.nwk"}
    for tag, program, ft_options in (
        ("ft_me", "fasttree_me", ["-nt", "-noml"]),
        ("ft_ml", "fasttree_ml", ["-nt", "-gtr"]),
    ):
        paths[tag] = run_folder(args.results_dir, EXPERIMENT, DATASET, program) / f"{GTDB_RUN}.nwk"
        if fasttree:
            gtdb_fasttree(fasttree, ft_options, program, args, data)
    names, tax, sizes, archaea = read_labels(data / "gtdb_labels.tsv")
    index = {x: i for i, x in enumerate(names)}
    full_tree = distinct_tree(data, work, run)
    root = full_tree["parent"].size - 1
    trees = {"full": score(*intervals(full_tree, index), tax, sizes, archaea)}
    for tag, path in paths.items():
        if path.exists():
            trees[tag] = score(*intervals(read_tree(path), index), tax, sizes, archaea)
    write_json(
        args.results_dir / EXPERIMENT / DATASET / "gtdb_labelled_scores.json",
        {
            "n_sequences": len(names),
            "min_taxon": MIN_TAXON,
            "full_tree_length": round(float(np.nansum(full_tree["length"][:root])), 2),
            "trees": trees,
        },
    )


# ---- Runs ----


def record_search(
    report: dict, work: Path, out: Path, run: str, tree: str = ".nwk", **extra
) -> None:
    """Writes the record of a vecme search and puts its tree next to it:
    (its report, vecme's work and results folders, the run, the suffix of its tree, extra fields)
    -> <run>.json and <run>.nwk in the results folder.

    The record goes last: a run without it runs again.
    """
    link_tree(work / f"{run}{tree}", out / f"{run}.nwk")
    host = read_json(work / f"{run}.host.json")
    record = vecme_record(report, host, EXPERIMENT, DATASET, None, None, **extra)
    write_record(out / f"{run}.json", record)


def search(
    exe: str,
    options: list[str],
    work: Path,
    out: Path,
    run: str,
    overwrite: bool,
    tree: str = ".nwk",
) -> None:
    """Runs a vecme search unless its record exists:
    (vecme, its options without -p, vecme's work and results folders, the run) -> its record.

    vecme writes to the work folder; tree: the suffix of the tree it writes
    (.boottrees for a bootstrap replicate).
    """
    if overwrite or not (out / f"{run}.json").exists():
        record_search(run_vecme(exe, options, work / run, overwrite), work, out, run, tree)


def main() -> None:
    parser = parse_common_args(__doc__)
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=STEPS,
        default=list(STEPS[:-1]),
        help="steps to run, in order",
    )
    parser.add_argument(
        "--alignment",
        type=Path,
        default=Path(ALIGNMENT),
        help="SILVA's aligned FASTA (or .gz)",
    )
    parser.add_argument("--reattach-left-out", default=REATTACH_LEFT_OUT)
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=100,
        help="bootstrap trees B used by the supports",
    )
    parser.add_argument(
        "--replicates", default=None, help="replicates to run, e.g. 1-25 (default: 1-B)"
    )
    parser.add_argument(
        "--max-sites", type=int, default=1600, help="columns kept: the best occupied"
    )
    parser.add_argument(
        "--min-sites",
        type=int,
        default=1200,
        help="sequences with fewer valid sites left out",
    )
    parser.add_argument(
        "--rank-first",
        type=int,
        default=50000,
        help="columns ranked on the first this many sequences, as in the paper (0: all)",
    )
    parser.add_argument("--seed", type=int, default=1, help="seed of the tree and of the bootstrap")
    parser.add_argument(
        "--leaveout-runs",
        nargs="+",
        default=None,
        help="leave-out runs to make (default: all)",
    )
    parser.add_argument(
        "--arb-dump",
        type=Path,
        default=None,
        help="SILVA 144's ARB database as text (gtdb step)",
    )
    parser.add_argument(
        "--fasttree",
        nargs="?",
        const=FASTTREE,
        default=None,
        help="also build FastTree's trees",
    )
    parser.add_argument(
        "--workers", type=int, default=16, help="processes reading the bootstrap trees"
    )
    args = parser.parse_args()
    exe, ow = args.vecme, args.overwrite
    # The distinct step's outputs; vecme's outputs; the runs' records and trees
    data = args.work_dir / EXPERIMENT / DATASET
    work = run_folder(args.work_dir, EXPERIMENT, DATASET, "vecme")
    out = run_folder(args.results_dir, EXPERIMENT, DATASET, "vecme")
    run = f"seed{args.seed}"
    run_args = [
        *search_options(args, data / "searched.fa", "GTR+GC", dedup=True),
        "--seed",
        str(args.seed),
        "--report-full",
    ]
    for step in args.steps:
        if step == "distinct":
            distinct(args.alignment, data, args.max_sites, args.min_sites, args.rank_first, ow)
        elif step == "tree":
            search(exe, run_args, work, out, run, ow)
            reattach(data, work, run, args.reattach_left_out, ow)
            link_tree(work / f"{run}.all.nwk", out / f"{run}.all.nwk")
        elif step == "replicates":
            for r in span(args.replicates or f"1-{args.bootstrap}"):
                boot = f"{run}_boot{r:03d}"
                search(exe, [*run_args, "-b", f"{r}-{r}"], work, out, boot, ow, ".boottrees")
        elif step == "supports":
            boot = [work / f"{run}_boot{r:03d}.boottrees" for r in range(1, args.bootstrap + 1)]
            supports(
                exe,
                work / f"{run}.all.nwk",
                concatenate_trees(boot, work / f"{run}_boot.nwk", ow),
                work / f"{run}.boot",
                ow,
            )
        elif step == "records":
            records(data, work, out, run, args.bootstrap, args.workers)
        elif step == "leaveout":
            leaveout(data, work, out, run, exe, args, args.seed, args.leaveout_runs, ow)
        elif step == "gtdb":
            gtdb(data, run, exe, args, args.seed, args.arb_dump, args.fasttree, ow)


if __name__ == "__main__":
    main()
