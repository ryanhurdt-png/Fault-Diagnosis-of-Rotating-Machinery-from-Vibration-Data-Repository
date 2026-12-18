"""Side-by-side comparison of all models on all three tests.

Reads results/baseline_metrics.csv and the CNN result file(s), writes
results/comparison.csv and figures/compare_models.png.

Run:  python -I src/compare_models.py
      python -I src/compare_models.py --cnn "cnn_metrics_e80_s*.csv"
          pools several CNN runs (e.g. seeds); mean/std are then over folds x runs
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import ROOT  # noqa: E402

TESTS = [("LOLO", "Unseen load\n(10 classes)"), ("LOSO", "Unseen fault size + load\n(4 classes)"),
         ("LEAKY_random", "LEAKY random split\n(10 classes)")]
MODELS = ["SVM", "RF", "CNN"]
COLOR = {"SVM": "#2a78d6", "RF": "#eb6834", "CNN": "#1baf7a"}
INK2, GRID, SURFACE = "#52514e", "#e4e3df", "#fcfcfb"
RESULTS = ROOT / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", default="cnn_metrics.csv", help="CNN result file name or pattern in results/")
    a = ap.parse_args()
    cnn_files = sorted(RESULTS.glob(a.cnn))
    if not cnn_files:
        sys.exit(f"no results/{a.cnn}")
    cnn = pd.concat([pd.read_csv(f).assign(file=f.name) for f in cnn_files])
    print("CNN runs used:", ", ".join(f.name for f in cnn_files))
    if len(cnn_files) > 1:
        print("\nCNN mean macro-F1 per run (spread between runs = effect of the random start):")
        print(cnn.pivot_table(index="file", columns="split", values="macro_f1").round(3).to_string())

    m = pd.concat([pd.read_csv(RESULTS / "baseline_metrics.csv"), cnn])
    table = (m.groupby(["split", "model"]).macro_f1.agg(["mean", "std", "min", "max", "count"])
             .round(3).reindex(pd.MultiIndex.from_product([[t for t, _ in TESTS], MODELS])))
    table.to_csv(RESULTS / "comparison.csv")
    print("\n" + table.to_string())

    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 9, "legend.frameon": False})
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x, w = np.arange(len(TESTS)), 0.26
    for i, name in enumerate(MODELS):
        vals = [table.loc[(t, name), "mean"] for t, _ in TESTS]
        lo = [table.loc[(t, name), "min"] for t, _ in TESTS]
        hi = [table.loc[(t, name), "max"] for t, _ in TESTS]
        xs = x + (i - 1) * w
        bars = ax.bar(xs, vals, w - 0.03, color=COLOR[name], label=name, zorder=2)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, color=INK2, padding=2)
        ax.vlines(xs, lo, hi, color=INK2, lw=1, zorder=3)
    ax.set_xticks(x, [lbl for _, lbl in TESTS])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("macro-F1")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    runs = f", CNN pooled over {len(cnn_files)} runs" if len(cnn_files) > 1 else ""
    ax.set_title(f"Features (SVM, RF) vs 1D CNN   (bar = mean, line = min-max{runs})", loc="left",
                 fontweight="bold")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2))
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "compare_models.png", dpi=150)
    print("wrote results/comparison.csv, figures/compare_models.png")


if __name__ == "__main__":
    main()
