"""Fig. 3a: time and normalised RF distance of VecME, CMAPLE and MAPLE on the simulated pandemic
alignments.

Inputs:  data/tables/maple.tsv                                          (make_tables.py)
Options: --tables-dir, --img-dir
Flow:    left: each program's time against the number of genomes;
           the line through the geometric mean over the three branch lengths, the band their range;
           at the largest size, how many times longer CMAPLE and MAPLE take than VecME
           |
           v
         right: each program's RF distance per mean branch length;
           the bar the mean over the three sizes, the dots the sizes (smallest to largest)
Outputs: img/fig3/fig3a_pandemic_speed_accuracy.{pdf,svg,png}

    pixi run -e paper python -m plots.fig3a_pandemic_speed_accuracy
"""

import matplotlib.pyplot as plt
import numpy as np

from plots._config import FIG3_AXES_Y, FIG3_HEIGHT, PANDEMIC, SPEC, STYLE
from plots.utils import (
    OURS,
    PANDEMIC_BRANCH_LENGTHS,
    PANDEMIC_SIZES,
    data_label_above,
    method_style,
    pandemic_rows,
    parser,
    save,
)

FIGSIZE = (105 / 25.4, FIG3_HEIGHT)  # in the row of Figs 3a,b (105 + 75 mm) across the page
TIME_AXES_X = (0.125, 0.335)  # left and width of the time panel, in figure widths
RF_AXES_X = (0.585, 0.385)  # left and width of the RF panel
ORDER = PANDEMIC[::-1]  # VecME, CMAPLE, MAPLE: the bars and the key in Fig. 3b's order
GENOMES_XLIM = (8.5e4, 5.9e5)  # a margin around the three sizes
BAND_ALPHA = 0.18
# the fold labels above MAPLE's line and below CMAPLE's, as factors of time;
# CMAPLE's further down, clear of its rising line
FOLD_OFFSETS = (("MAPLE", 1.9, "bottom"), ("CMAPLE", 1 / 3, "top"))
SLOT = 0.27  # the distance between the programs' bars within a branch length, in bar groups
BAR_WIDTH = 0.9 * SLOT
SIZE_OFFSETS = (-0.075, 0.0, 0.075)  # the sizes' dots on a bar, smallest to largest
DOT_COLOR = "#222222"
DOT_SIZE = 2.4
RF_STEP = 10  # the RF axis ends at the next multiple of this above the largest distance
SMALL_FONTSIZE = 8  # the key and the branch lengths
FOLD_FONTSIZE = 7
LEGEND_ANCHOR = (0.10, 0.045)  # the key's lower left corner, in the strip under the x labels

Cells = dict[tuple[str, int, float], tuple[float, float]]


def power_of_ten(value: float, drop_one: bool = False) -> str:
    """Writes a value as a multiple of a power of ten, in the text font: 1.5e-4 -> "1.5 x 10^-4";
    with drop_one, a multiple of one as the power alone: 1e5 -> "10^5"."""
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / 10**exponent
    if drop_one and mantissa == 1:
        return rf"$\mathdefault{{10^{{{exponent}}}}}$"
    return rf"$\mathdefault{{{mantissa:g}\times10^{{{exponent}}}}}$"


def geometric_mean(values) -> np.ndarray:
    """Averages on a log scale: (values, axis 0 averaged) -> geometric mean."""
    return np.exp(np.log(values).mean(axis=0))


def time_panel(ax: plt.Axes, cells: Cells) -> None:
    """Draws each program's time against the number of genomes on log-log axes,
    with the fold differences at the largest size: (axes, cells) -> None."""
    sizes = np.array(PANDEMIC_SIZES, dtype=float)
    for method, key in PANDEMIC:
        times = np.array(
            [[cells[method, n, b][0] for n in PANDEMIC_SIZES] for b in PANDEMIC_BRANCH_LENGTHS]
        )
        style = method_style(key)
        order = 5 if key == OURS else 3
        ax.fill_between(
            sizes,
            times.min(axis=0),
            times.max(axis=0),
            color=style["color"],
            alpha=BAND_ALPHA,
            linewidth=0,
            zorder=order - 1,
        )
        ax.plot(sizes, geometric_mean(times), label=method, zorder=order, **style)
    # at the largest size: how many times longer than VecME, from the three branch lengths
    largest = PANDEMIC_SIZES[-1]
    keys = dict(PANDEMIC)
    for method, factor, va in FOLD_OFFSETS:
        times = [cells[method, largest, b][0] for b in PANDEMIC_BRANCH_LENGTHS]
        folds = [t / cells["VecME", largest, b][0] for t, b in zip(times, PANDEMIC_BRANCH_LENGTHS)]
        ax.text(
            largest,
            geometric_mean(times) * factor,
            f"{min(folds):.0f}–{max(folds):.0f}×",
            color=SPEC[keys[method]]["color"],
            ha="right",
            va=va,
            fontsize=FOLD_FONTSIZE,
            fontweight="bold",
        )
    all_times = [time for time, _ in cells.values()]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*GENOMES_XLIM)
    ax.set_xticks(sizes, [power_of_ten(n, drop_one=True) for n in sizes])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(10 ** np.floor(np.log10(min(all_times))), 10 ** np.ceil(np.log10(max(all_times))))
    ax.set_xlabel("Genomes")
    ax.set_ylabel("Time (s)")


def rf_panel(ax: plt.Axes, cells: Cells) -> None:
    """Draws each program's RF distance per mean branch length as a bar, the mean over the three
    sizes, with each size as a dot: (axes, cells) -> None."""
    for group, length in enumerate(PANDEMIC_BRANCH_LENGTHS):
        for slot, (method, key) in enumerate(ORDER):
            x = group + (slot - (len(ORDER) - 1) / 2) * SLOT
            distances = [cells[method, n, length][1] for n in PANDEMIC_SIZES]
            ax.bar(x, np.mean(distances), width=BAR_WIDTH, color=SPEC[key]["color"], linewidth=0)
            ax.plot(
                [x + offset for offset in SIZE_OFFSETS],
                distances,
                linestyle="none",
                marker="o",
                markersize=DOT_SIZE,
                color=DOT_COLOR,
                markeredgecolor="white",
                markeredgewidth=0.4,
                zorder=4,
            )
    groups = range(len(PANDEMIC_BRANCH_LENGTHS))
    ax.set_xticks(
        groups, [power_of_ten(b) for b in PANDEMIC_BRANCH_LENGTHS], fontsize=SMALL_FONTSIZE
    )
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(groups[0] - 0.55, groups[-1] + 0.55)
    largest = max(rf for _, rf in cells.values())
    ax.set_ylim(0, RF_STEP * np.ceil(largest / RF_STEP))
    ax.set_xlabel("Branch length (subs per site)")
    ax.set_ylabel("Normalised RF distance (%)")


def main() -> None:
    args = parser(__doc__).parse_args()
    plt.style.use(STYLE)
    cells: Cells = {
        (r["method"], int(r["n"]), float(r["mean_branch_length"])): (
            float(r["time_s"]),
            float(r["rf_pct"]),
        )
        for r in pandemic_rows(args.tables_dir)
    }
    fig = plt.figure(figsize=FIGSIZE)
    bottom, top = FIG3_AXES_Y
    ax_time = fig.add_axes((TIME_AXES_X[0], bottom, TIME_AXES_X[1], top - bottom))
    ax_rf = fig.add_axes((RF_AXES_X[0], bottom, RF_AXES_X[1], top - bottom))
    time_panel(ax_time, cells)
    rf_panel(ax_rf, cells)
    data_label_above(ax_time, "simulations")
    # one key for both panels, in the empty strip under the x labels, in the bars' order
    handles, labels = ax_time.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(
        handles=[by_label[method] for method, _ in ORDER],
        loc="lower left",
        bbox_to_anchor=LEGEND_ANCHOR,
        ncol=len(ORDER),
        fontsize=SMALL_FONTSIZE,
        handlelength=2.2,
        columnspacing=1.4,
        frameon=False,
    )
    save(fig, args.img_dir, "fig3a_pandemic_speed_accuracy", bbox_inches=None)


if __name__ == "__main__":
    main()
