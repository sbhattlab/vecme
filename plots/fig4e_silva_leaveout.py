"""Fig. 4e: the SILVA leave-out series: how much more the tree changes without a group of sequences
than when the search is only repeated, by kind of group (left) and against the share of sequences
left out (right).

Inputs:  data/tables/silva_leaveout.tsv                                 (make_tables.py)
Options: --tables-dir, --img-dir
Flow:    one point per run: ΔRF, the normalised RF distance between the run's tree and the reference
           |          tree restricted to the run's sequences, minus that of the repeat searches;
           v          the repeat searches' range as a grey band
         left: one row per kind of run, under its group (taxonomic groups, sequence categories)
         right: ΔRF against the share of sequences left out (the same markers),
         the largest phylum labelled
Outputs: img/fig4/fig4e_silva_leaveout.{pdf,svg,png}

    pixi run -e paper python -m plots.fig4e_silva_leaveout
"""

from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.ticker import MultipleLocator

from plots._config import FIG4EF_AXES_Y, FIG4EF_HEIGHT, STYLE
from plots.utils import parser, read_tsv, save

WIDTH = 130  # mm: with 4f's 60 mm, the 190 mm of Fig. 4's rows
LABELS_X = 0.5  # mm: left edge of the row labels
ROWS_X = (50, 76)  # mm: left and right edge of the rows' axes
SCATTER_X = (90, 126)  # mm: the same for the scatter (room for its last tick label)
INK, GREY, HEADING, GRID, BAND = "#4a5568", "#9A9A9A", "#6B6B6B", "#E5E5E5", "#E8E8E8"
DELTA_LABEL = "ΔRF vs. repeat search\n(%; normalised)"
DELTA_RANGE = (-0.5, 8.5)
TAXON_KEY, CATEGORY_KEY = "Taxonomic groups left out", "Sequence categories left out"
# kind of run in the table -> markers: the same in both parts
GROUP = {
    "repeat search": "repeat",
    "phylum left out": "taxon",
    "clades left out": "taxon",
    "record type left out": "category",
    "length class left out": "category",
    "label left out": "category",
    "one label kept": "all_but_one",
}
# group -> marker, face colour, edge colour, size (points)
MARKERS = {
    "repeat": ("o", GREY, GREY, 4.0),
    "taxon": ("o", INK, INK, 4.5),
    "category": ("s", "white", INK, 4.5),
    "all_but_one": ("D", "white", INK, 4.0),
}
# rows, top to bottom: (kind, label), or (None, heading); a heading's rows indented
ROWS = [
    ("repeat search", "Repeat search"),
    (None, TAXON_KEY),
    ("phylum left out", "Phylum"),
    ("clades left out", "Fast-evolving lineages"),
    (None, CATEGORY_KEY),
    ("record type left out", "Record type"),
    ("length class left out", "Length class"),
    ("label left out", "Organism class"),
    ("one label kept", "All but one organism class"),
]
INDENT = "    "
JITTER = 0.18  # rows: vertical spread of a kind's points


class Run(NamedTuple):
    """One run of the leave-out series, as in silva_leaveout.tsv."""

    kind: str
    taxon: str
    left_out: float  # % of the sequences
    delta: float  # ΔRF, percentage points


def points(ax: plt.Axes, x, y, group: str) -> None:
    """Draws runs with their group's markers: (axes, x, y, group) -> None."""
    marker, face, edge, size = MARKERS[group]
    ax.plot(x, y, ls="none", marker=marker, mfc=face, mec=edge, ms=size, mew=1, zorder=3)


def rows_part(ax: plt.Axes, runs: list[Run], band: tuple[float, float]) -> None:
    """Draws the runs by kind, one row each, labels flush left: (axes, runs, band) -> None."""
    ax.axvspan(*band, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=GREY, lw=0.6, zorder=1)
    rng = np.random.default_rng(1)
    labels = []
    for i, (kind, text) in enumerate(ROWS):
        if kind is None:
            labels.append(text)
            continue
        x = np.array([r.delta for r in runs if r.kind == kind])
        y = len(ROWS) - 1 - i + (rng.uniform(-JITTER, JITTER, x.size) if x.size > 1 else 0)
        points(ax, x, y, GROUP[kind])
        indent = "" if kind == "repeat search" else INDENT
        labels.append(f"{indent}{text} ({x.size})")
    ax.set_yticks(range(len(ROWS) - 1, -1, -1), labels)
    ax.tick_params(axis="y", length=0, pad=(ROWS_X[0] - LABELS_X) / 25.4 * 72)
    for tick, (kind, _) in zip(ax.get_yticklabels(), ROWS):
        tick.set_horizontalalignment("left")
        if kind is None:
            tick.set_color(HEADING)
    ax.set_ylim(-0.6, len(ROWS) - 0.4)
    ax.set_xlim(*DELTA_RANGE)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlabel(DELTA_LABEL, loc="right", multialignment="center")
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.spines["left"].set_visible(False)


def scatter_part(ax: plt.Axes, runs: list[Run], band: tuple[float, float]) -> None:
    """Draws ΔRF against the share of sequences left out: (axes, runs, band) -> None.
    The left part's rows name the markers; the largest phylum is labelled."""
    ax.axhspan(*band, color=BAND, lw=0, zorder=0)
    for group in ("taxon", "category", "all_but_one"):
        sel = [r for r in runs if GROUP[r.kind] == group]
        points(ax, [r.left_out for r in sel], [r.delta for r in sel], group)
    big = max((r for r in runs if r.kind == "phylum left out"), key=lambda r: r.left_out)
    ax.annotate(
        big.taxon.split(";")[-1],
        (big.left_out, big.delta),
        xytext=(6, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8,
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(*DELTA_RANGE)
    ax.set_xlabel("Sequences left out (%)")
    ax.set_ylabel(DELTA_LABEL)
    ax.grid(color=GRID, linewidth=0.5)


def main() -> None:
    args = parser(__doc__).parse_args()
    plt.style.use(STYLE)
    runs = [
        Run(r["kind"], r["taxon"], float(r["left_out_pct"]), float(r["delta_rf_pct"]))
        for r in read_tsv(args.tables_dir, "silva_leaveout")
    ]
    if unknown := {r.kind for r in runs} - set(GROUP):
        raise SystemExit(f"silva_leaveout.tsv: kinds without a row: {sorted(unknown)}")
    if off := [r for r in runs if not DELTA_RANGE[0] <= r.delta <= DELTA_RANGE[1]]:
        raise SystemExit(f"silva_leaveout.tsv: {len(off)} runs off the ΔRF axis")
    repeat = [r.delta for r in runs if r.kind == "repeat search"]
    band = (min(repeat), max(repeat))
    height = FIG4EF_HEIGHT
    bottom, top = FIG4EF_AXES_Y

    def axes(x0: float, x1: float) -> plt.Axes:
        return fig.add_axes(
            (x0 / WIDTH, bottom / height, (x1 - x0) / WIDTH, (top - bottom) / height)
        )

    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4))
    rows_part(axes(*ROWS_X), runs, band)
    scatter_part(axes(*SCATTER_X), runs, band)
    for ax in fig.axes:
        ax.set_axisbelow(True)
    save(fig, args.img_dir, "fig4e_silva_leaveout")


if __name__ == "__main__":
    main()
