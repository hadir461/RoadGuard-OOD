"""Recreate the report figure from the bundled local-audit snapshot only.

Requires matplotlib for optional regeneration, not for LaTeX compilation.
The input contains real counts, including the one flagged D20 box. No raw
dataset, network call, training result or model prediction is used.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    folder = Path(__file__).resolve().parent
    with (folder / "classes_par_pays.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = {"India": "Inde", "Japan": "Japon", "Czech": "République tchèque"}
    classes = ("D00", "D10", "D20", "D40")
    colors = ("#142D45", "#147D87", "#B78031", "#8A9CA7")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "axes.labelcolor": "#273C49",
                         "text.color": "#273C49", "xtick.color": "#60727D"})
    figure, axis = plt.subplots(figsize=(7.1, 2.35))
    left = [0.0] * len(rows)
    for label, color in zip(classes, colors):
        percentages = [100 * int(row[label]) / int(row["target_instances"]) for row in rows]
        axis.barh(range(len(rows)), percentages, left=left, color=color,
                  label=label, height=0.51, linewidth=0)
        for index, (offset, value) in enumerate(zip(left, percentages)):
            if value >= 7:
                axis.text(offset + value / 2, index, f"{value:.1f}%".replace(".", ","),
                          ha="center", va="center",
                          color="#142D45" if label == "D40" else "white", fontsize=9)
        left = [offset + value for offset, value in zip(left, percentages)]
    axis.set_yticks(range(len(rows)), [names[row["country"]] for row in rows])
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_xticks((0, 25, 50, 75, 100))
    axis.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axis.set_xlabel("Part des instances des quatre classes cibles dans chaque pays", fontsize=9)
    axis.tick_params(axis="both", length=0, pad=6)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#E5ECEF", linewidth=0.6)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.04), ncols=4, frameon=False,
                handlelength=1.4, columnspacing=2)
    figure.subplots_adjust(left=0.24, right=0.94, top=0.80, bottom=0.26)
    figure.savefig(folder / "classes_par_pays.pdf", metadata={"Title": "RDD2022 - audit local des classes", "Author": "RoadGuard-OOD"})
    figure.savefig(folder / "classes_par_pays.png", dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    main()
