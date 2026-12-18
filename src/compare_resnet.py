"""Compare the ResNets with the plain CNN and the feature baselines (professor's suggestion).

Reads results/baseline_metrics.csv, results/cnn_metrics.csv and results/resnet_metrics_<variant>.csv.
Writes
  results/comparison_resnet.csv         mean/std/min/max macro-F1 per test and model
  results/comparison_resnet_loso.csv    unseen-bearing score per held-out crack size
  figures/compare_resnet.png            bar chart, all models x all tests
  figures/resnet_training_curves.png    train/val loss per epoch, ResNet-D vs Plain-D (LOLO folds)

Run:  python -I src/compare_resnet.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import ROOT  # noqa: E402

RES, FIGS = ROOT / "results", ROOT / "figures"
TESTS = [("LOLO", "Unseen load\n(10 classes)"), ("LOSO", "Unseen bearing\n(4 classes)"),
         ("LEAKY_random", "Random split, leaky\n(10 classes)")]
ORDER = ["SVM", "RF", "CNN", "ResNet-S", "ResNet-D", "Plain-D"]
COLOR = {"SVM": "#2a78d6", "RF": "#eb6834", "CNN": "#1baf7a", "ResNet-S": "#8c5fd6", "ResNet-D": "#c03f8f",
         "Plain-D": "#9a958c"}
INK2, GRID, SURFACE = "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "legend.frameon": False})


def main() -> None:
    files = sorted(RES.glob("resnet_metrics_*.csv"))
    if not files:
        sys.exit("no results/resnet_metrics_*.csv yet")
    res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    m = pd.concat([pd.read_csv(RES / "baseline_metrics.csv"), pd.read_csv(RES / "cnn_metrics.csv"), res],
                  ignore_index=True)
    models = [x for x in ORDER if x in set(m.model)]
    table = (m.groupby(["split", "model"]).macro_f1.agg(["mean", "std", "min", "max", "count"]).round(3)
             .reindex(pd.MultiIndex.from_product([[t for t, _ in TESTS], models])))
    table.to_csv(RES / "comparison_resnet.csv")
    print(table.to_string())

    loso = m[m.split == "LOSO"].copy()
    loso["size"] = loso.fold.str.extract(r"s(\d{3})")[0].map(lambda s: f"0.{s} in")
    by_size = loso.pivot_table(index="size", columns="model", values="macro_f1", aggfunc="mean")[models].round(3)
    by_size.to_csv(RES / "comparison_resnet_loso.csv")
    print("\nUnseen bearing, mean over 4 loads, by held-out crack size:\n" + by_size.to_string())

    fit = res[res.split == "LOLO"].groupby("model").agg(params=("params", "first"), fit_s=("fit_s", "mean"),
                                                         best_epoch=("best_epoch", "mean"))
    print("\nResNet size and LOLO training time per fold (s):\n" + fit.round(1).to_string())

    # ---- bar chart
    fig, ax = plt.subplots(figsize=(9.5, 4))
    x, w = np.arange(len(TESTS)), 0.8 / len(models)
    for i, name in enumerate(models):
        vals = [table.loc[(t, name), "mean"] for t, _ in TESTS]
        lo = [table.loc[(t, name), "min"] for t, _ in TESTS]
        hi = [table.loc[(t, name), "max"] for t, _ in TESTS]
        xs = x + (i - (len(models) - 1) / 2) * w
        bars = ax.bar(xs, vals, w - 0.02, color=COLOR[name], label=name, zorder=2)
        ax.bar_label(bars, fmt="%.2f", fontsize=6.5, color=INK2, padding=2)
        ax.vlines(xs, lo, hi, color=INK2, lw=0.9, zorder=3)
    ax.set_xticks(x, [lbl for _, lbl in TESTS])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("macro-F1")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Features vs plain CNN vs ResNets   (bar = mean over folds, line = min-max)", loc="left",
                 fontweight="bold")
    ax.legend(ncol=6, loc="upper left", bbox_to_anchor=(0, -0.2))
    fig.tight_layout()
    fig.savefig(FIGS / "compare_resnet.png", dpi=150)
    plt.close(fig)

    # ---- training curves: does the skip connection help the deep net train?
    curves = {}
    for v, name in (("resnet_d", "ResNet-D"), ("plain_d", "Plain-D"), ("resnet_s", "ResNet-S")):
        f = RES / f"resnet_history_{v}.csv"
        if f.exists():
            h = pd.read_csv(f)
            curves[name] = h[h.run.str.startswith("LOLO")]
    if curves:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
        for name, h in curves.items():
            g = h.groupby("epoch")
            a1.plot(g.train_loss.mean().index, g.train_loss.mean(), color=COLOR[name], lw=1.8, label=name)
            a2.plot(g.val_loss.mean().index, g.val_loss.mean(), color=COLOR[name], lw=1.8, label=name)
        for ax, t in ((a1, "Training loss"), (a2, "Validation loss")):
            ax.set_yscale("log")
            ax.set_xlabel("epoch")
            ax.set_title(f"{t} (mean of 4 LOLO folds, log scale)", loc="left", fontweight="bold")
            ax.grid(color=GRID, lw=0.6)
            ax.legend()
        fig.tight_layout()
        fig.savefig(FIGS / "resnet_training_curves.png", dpi=150)
        plt.close(fig)
    print("\nwrote results/comparison_resnet.csv, results/comparison_resnet_loso.csv, "
          "figures/compare_resnet.png, figures/resnet_training_curves.png")


if __name__ == "__main__":
    main()
