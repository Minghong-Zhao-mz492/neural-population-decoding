"""Plot saved means and between-seed variation for the synthetic experiment."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
INK, GREY, TEAL, RED = "#142e46", "#415b70", "#007b79", "#bd521c"


def plot(results):
    sweep = results["gain_sweep"]
    ranks = [r for r in results["rank_sweep"] if r["rank"] <= 8]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), facecolor="white")
    fig.subplots_adjust(left=.075, right=.97, bottom=.22, top=.76, wspace=.26)
    fig.text(.025, .899, "Can PCA keep the variance and lose the signal?",
             size=18, weight="bold", color=INK)
    fig.text(.025, .84, f"Eight directions  /  32 simulated units  /  {len(results['seeds'])} independent populations",
             size=11, color=GREY)
    for panel, title in [(left, "A   What four components miss"),
                         (right, "B   Accuracy as nuisance grows")]:
        panel.set_title(title, loc="left", pad=11, color=INK, weight="bold", size=12)
        panel.set_ylim(-.01, 1.055)
        panel.set_yticks([0, .25, .5, .75, 1])
        panel.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        panel.tick_params(length=0, colors=GREY, labelsize=9, pad=6)
        panel.spines[:].set_visible(False)
        panel.grid(axis="y", color="#dfe7ed", linewidth=.8)
        panel.set_axisbelow(True)
        panel.axhline(results["chance"], lw=1, dashes=[3, 3], color="#8697a5")

    def show(panel, records, xkey, field, colour, symbol):
        x = np.array([r[xkey] for r in records])
        m = np.array([r[field]["mean"] for r in records])
        s = np.array([r[field]["sd"] for r in records])
        panel.fill_between(x, m - s, m + s, color=colour, alpha=.14, lw=0)
        panel.plot(x, m, symbol, color=colour, lw=2.2, ms=4.5)

    left.axvspan(3.83, 4.17, color="#f2e9dc", zorder=-2)
    show(left, ranks, "rank", "variance", INK, "s--")
    show(left, ranks, "rank", "accuracy", RED, "o-")
    left.set(xlim=(.85, 8.15), xticks=range(1, 9))
    left.set_xlabel("Principal components retained  ·  gain = 5", labelpad=8, color=GREY)
    left.text(1.08, .89, "Variance retained", color=INK, size=10, weight="bold")
    left.text(1.88, .30, "Test accuracy", color=RED, size=10, weight="bold")
    left.text(6.95, .70, f"{ranks[5]['accuracy']['mean']:.1%}",
              ha="center", color=RED, weight="bold", size=12)
    left.text(4.38, .84, f"{ranks[3]['variance']['mean']:.1%}", color=INK, weight="bold", size=11)

    show(right, sweep, "gain", "six", TEAL, "s--")
    show(right, sweep, "gain", "pca95", RED, "o-")
    right.set(xlim=(-.08, 5.08), xticks=range(6))
    right.set_xlabel("Strength of unrelated activity (gain)", labelpad=8, color=GREY)
    right.text(4.99, .72, "Six PCs", color=TEAL, weight="bold", size=10, ha="right")
    right.text(.15, .60, "95% variance rule", color=RED, weight="bold", size=10)
    right.annotate("", xy=(3.26, .45), xytext=(1.98, .61),
                   arrowprops={"arrowstyle": "-", "color": RED, "lw": 1.3})
    right.text(.1, .18, "Chance  12.5%", color=GREY, size=9)
    fig.text(.025, .035, "Lines show means. Shading spans one standard deviation across populations.",
             size=9, color=GREY)
    return fig


if __name__ == "__main__":
    data = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    plot(data).savefig(ROOT / "overview.png", dpi=160)
