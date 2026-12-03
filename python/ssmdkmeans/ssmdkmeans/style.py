"""Plot style and colours (as in the figures of the paper).

Author: Xiaohua Douglas Zhang.  Date: December 1, 2026.
"""
import matplotlib.pyplot as plt

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6a4fd1"]
INK, INK2, GRID = "#1f1f1f", "#4d4d4d", "#e4e4e1"


def apply():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.edgecolor": "#cccccc", "savefig.bbox": "tight"})
