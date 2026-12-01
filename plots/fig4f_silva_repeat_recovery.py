"""Fig. 4f: the SILVA reference tree's branches recovered by a repeat search, against their exact
bootstrap support (top), over the number of branches with each support (bottom).

Inputs:  data/tables/silva_repeat_recovery.tsv                          (make_tables.py)
Options: --tables-dir, --img-dir
Flow:    top: for each value of exact support, the share of the branches whose identical split is
           |  in a repeat search's tree (mean over the repeat searches)
           v
         bottom: the branches with each support (log scale), on the same x-axis
Outputs: img/fig4/fig4f_silva_repeat_recovery.{pdf,svg,png}

    pixi run -e paper python -m plots.fig4f_silva_repeat_recovery
"""

import matplotlib.pyplot as plt

from matplotlib.ticker import LogLocator, NullFormatter

from plots._config import FIG4EF_AXES_Y, FIG4EF_HEIGHT, STYLE
from plots.utils import parser, read_tsv, save

WIDTH = 60  # mm: with 4e's 130 mm, the 190 mm of Fig. 4's rows
AXES_X = (16, 56)  # mm: left and right edge of both axes
HIST_HEIGHT, GAP = 13, 3  # mm: the histogram's axes, and the space above them
LINE, BARS, GRID = "#1a202c", "#9A9A9A", "#E5E5E5"
BRANCHES_RANGE = (5e3, 3e6)  # branches per support value: 9,460 to 1,306,434


def main() -> None:
    args = parser(__doc__).parse_args()
    plt.style.use(STYLE)
    rows = read_tsv(args.tables_dir, "silva_repeat_recovery")
    support = [float(r["exact_support_pct"]) for r in rows]
    recovered = [float(r["recovered_pct"]) for r in rows]
    branches = [int(r["branches"]) for r in rows]
    if not all(BRANCHES_RANGE[0] <= n <= BRANCHES_RANGE[1] for n in branches):
        raise SystemExit(
            f"silva_repeat_recovery.tsv: branches {min(branches):,} to "
            f"{max(branches):,}, off the histogram's axis"
        )
    height = FIG4EF_HEIGHT
    bottom, top = FIG4EF_AXES_Y
    x0, x1 = AXES_X

    def rect(y0: float, y1: float) -> tuple[float, float, float, float]:
        return (x0 / WIDTH, y0 / height, (x1 - x0) / WIDTH, (y1 - y0) / height)

    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4))
    curve = fig.add_axes(rect(bottom + HIST_HEIGHT + GAP, top))
    hist = fig.add_axes(rect(bottom, bottom + HIST_HEIGHT), sharex=curve)
    curve.plot(support, recovered, color=LINE, lw=1.5)
    curve.set_ylim(0, 100)
    curve.set_ylabel("Branches recovered by\na repeat search (%)")
    curve.tick_params(labelbottom=False)
    hist.bar(support, branches, width=1, color=BARS, lw=0)
    hist.set_yscale("log")
    hist.set_ylim(*BRANCHES_RANGE)
    hist.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
    hist.yaxis.set_minor_formatter(NullFormatter())
    hist.set_ylabel("Branches")
    hist.set_xlim(-0.5, 100.5)
    hist.set_xlabel("Exact bootstrap support (%)")
    for ax in (curve, hist):
        ax.grid(color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    fig.align_ylabels([curve, hist])
    save(fig, args.img_dir, "fig4f_silva_repeat_recovery")


if __name__ == "__main__":
    main()
