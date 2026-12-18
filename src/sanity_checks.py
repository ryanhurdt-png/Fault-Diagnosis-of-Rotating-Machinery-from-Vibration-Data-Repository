"""Sanity checks on the processed data. Saves plots to figures/ and count
tables to data/processed/. Exits non-zero if any leakage check fails.

Run (after catalog.py and dataset.py):  python -I src/sanity_checks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import CLASSES, CLASSES10, PROCESSED_DIR, ROOT  # noqa: E402
from dataset import (FAULT_SIZES, INDEX_PATH, LEAKY_PATH, LOADS, WINDOW, fold_path,  # noqa: E402
                     load_manifest, load_signals, loso_fold_id, verify_lolo, verify_loso,
                     window_starts)

FIG_DIR = ROOT / "figures"
# Categorical slots 1-4 of the validated default palette (fixed order).
CLASS_COLOR = dict(zip(CLASSES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
IMBALANCE_WARN = 0.5  # flag a split when smallest class < 50 % of largest

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
})


# ------------------------------------------------------------------- leakage
def check_leakage(idx: pd.DataFrame, n_samples: dict[int, int]) -> bool:
    ok = True
    print("\n== Leakage checks ==")
    for L in LOADS:
        # (a) the index rules
        try:
            verify_lolo(idx[idx.fold == L].reset_index(drop=True), n_samples)
        except AssertionError as e:
            print(f"  FAIL fold {L}: {e}")
            ok = False
            continue
        # (b) independently, on the arrays actually saved to disk
        with np.load(fold_path(L)) as z:
            f_tr, f_va, f_te = (set(z[k].tolist()) for k in ("file_train", "file_val", "file_test"))
            l_te = set(z["load_test"].tolist())
            l_trva = set(z["load_train"].tolist()) | set(z["load_val"].tolist())
            shapes = {s: z[f"X_{s}"].shape for s in ("train", "val", "test")}
        shared = (f_tr | f_va) & f_te
        if shared or l_te != {L} or L in l_trva:
            print(f"  FAIL fold {L}: shared file_ids {sorted(shared)}, test loads {l_te}, train/val loads {l_trva}")
            ok = False
        else:
            print(f"  PASS fold {L} (test load {L} HP): 0 file_ids shared between train/val "
                  f"({len(f_tr | f_va)} files, loads {sorted(l_trva)}) and test ({len(f_te)} files); "
                  f"shapes {shapes}")
    with np.load(LEAKY_PATH) as z:
        shared = set(z["file_train"]) & set(z["file_test"])
    print(f"  (expected) LEAKY random split shares {len(shared)} of 40 file_ids between train and test")
    return ok


def check_loso(idx: pd.DataFrame, n_samples: dict[int, int]) -> bool:
    """Unseen-bearing folds: LOLO rules + held-out size absent from train/val."""
    print("\n== Leakage checks: unseen fault size (LOSO, size x load) ==")
    ok, counts = True, []
    for size in FAULT_SIZES:
        for L in LOADS:
            fid = loso_fold_id(size, L)
            d = idx[idx.fold == fid].reset_index(drop=True)
            try:
                verify_loso(d, n_samples, size, L)
            except AssertionError as e:
                print(f"  FAIL {fid}: {e}")
                ok = False
                continue
            c = d.groupby(["split", "class"]).size().unstack("class").reindex(columns=CLASSES)
            counts.append(c.assign(fold=fid).set_index("fold", append=True))
    if ok:
        print(f"  PASS all {len(FAULT_SIZES) * len(LOADS)} folds: no shared recordings, test load and "
              "held-out size never in train/val")
    table = pd.concat(counts).reorder_levels(["fold", "split"]).sort_index()
    table.to_csv(PROCESSED_DIR / "window_counts_loso.csv")
    test = table.xs("test", level="split")
    print("  test windows per fold (Normal/IR/Ball/OR):",
          ", ".join(f"{f[5:]}={'/'.join(str(int(v)) for v in r)}" for f, r in test.iterrows()))
    return ok


# ------------------------------------------------------------- window counts
def counts_tables(man: pd.DataFrame, idx: pd.DataFrame, train_stride: int):
    nonoverlap = man.assign(windows=[len(window_starts(int(n))) for n in man.n_samples])
    by_cl = nonoverlap.pivot_table(index="class", columns="load_hp", values="windows", aggfunc="sum")
    by_cl = by_cl.loc[CLASSES]
    by_cl["total"] = by_cl.sum(axis=1)
    by_cl.loc["total"] = by_cl.sum()

    per_fold = (idx.groupby(["fold", "split", "class"]).size().unstack("class")[CLASSES]
                .reindex(pd.MultiIndex.from_product([list(LOADS), ["train", "val", "test"]],
                                                    names=["fold", "split"])))
    per_fold["total"] = per_fold.sum(axis=1)
    return by_cl, per_fold


def plot_class_load(by_cl: pd.DataFrame, path: Path):
    t = by_cl.drop(index="total", columns="total")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.2
    x = np.arange(len(LOADS))
    for i, c in enumerate(CLASSES):
        bars = ax.bar(x + (i - 1.5) * w, t.loc[c].values, w - 0.02, color=CLASS_COLOR[c], label=c, zorder=2)
        ax.bar_label(bars, fmt="%d", fontsize=7, color=INK2, padding=1)
    ax.set_xticks(x, [f"{L} HP" for L in LOADS])
    ax.set_ylabel("non-overlapping 2048-sample windows")
    ax.set_title("Non-overlapping windows per class and load", loc="left")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.1))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_fold(per_fold: pd.DataFrame, path: Path, train_stride: int):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
    w = 0.2
    splits = ["train", "val", "test"]
    for ax, L in zip(axes, LOADS):
        sub = per_fold.loc[L]
        x = np.arange(len(splits))
        for i, c in enumerate(CLASSES):
            ax.bar(x + (i - 1.5) * w, sub.loc[splits, c].values, w - 0.02, color=CLASS_COLOR[c],
                   label=c, zorder=2)
        for j, s in enumerate(splits):
            ax.text(j, sub.loc[s, CLASSES].max() * 1.03, f"n={int(sub.loc[s, 'total'])}",
                    ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_xticks(x, splits)
        ax.set_title(f"Fold {L}: test on {L} HP", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, per_fold[CLASSES].to_numpy().max() * 1.15)
    axes[0].set_ylabel("windows")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower left", bbox_to_anchor=(0.01, 0))
    fig.suptitle(f"Windows per fold (train stride {train_stride}; val and test stride {WINDOW})",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def flag_imbalance(per_fold: pd.DataFrame, classes: list[str]) -> list[str]:
    flags = []
    for (fold, split), row in per_fold.iterrows():
        r = row[classes]
        ratio = r.min() / r.max()
        if ratio < IMBALANCE_WARN:
            flags.append(f"fold {fold} {split}: {r.idxmin()} has {int(r.min())} windows vs "
                         f"{int(r.max())} for {r.idxmax()} (ratio {ratio:.2f})")
    return flags


# ----------------------------------------------------------- example signals
def plot_examples(man: pd.DataFrame, sig: dict[int, np.ndarray], path: Path, load: int = 1):
    fs = 12_000
    dur = 0.1
    n = int(dur * fs)
    fig, axes = plt.subplots(len(CLASSES), 2, figsize=(11, 7), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for row, c in zip(axes, CLASSES):
        r = man[(man["class"] == c) & (man.load_hp == load)].sort_values("fault_size_in").iloc[0]
        x = sig[int(r.file_id)]
        t = np.arange(n) / fs * 1000
        row[0].plot(t, x[:n], lw=0.8, color=CLASS_COLOR[c])
        size = "" if c == "Normal" else f", {r.fault_size_in:.3f} in"
        row[0].set_title(f"{c}{size}: file {r.file_id} ({r.cwru_name}), {load} HP, {r.rpm:.0f} rpm", loc="left")
        row[0].set_ylabel("DE accel. (g)")
        seg = x[: (x.size // WINDOW) * WINDOW].reshape(-1, WINDOW)
        seg = seg - seg.mean(axis=1, keepdims=True)
        spec = np.sqrt(np.mean(np.abs(np.fft.rfft(seg * np.hanning(WINDOW), axis=1)) ** 2, axis=0))
        f = np.fft.rfftfreq(WINDOW, 1 / fs)
        row[1].semilogy(f / 1000, spec, lw=0.8, color=CLASS_COLOR[c])
        row[1].set_ylabel("|X(f)| (avg.)")
        row[1].set_xlim(0, 6)
    axes[-1][0].set_xlabel("time (ms)")
    axes[-1][1].set_xlabel("frequency (kHz)")
    axes[0][1].set_title("Average spectrum (2048-pt windows)", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    man = load_manifest()
    sig = load_signals()
    idx = pd.read_csv(INDEX_PATH, dtype={"fold": str})
    n_samples = {int(k): int(v) for k, v in zip(man.file_id, man.n_samples)}
    cfg = dict(line.split("=", 1) for line in (PROCESSED_DIR / "split_config.txt").read_text().splitlines())
    train_stride = int(cfg["train_stride"])
    idx_lolo = idx[idx.fold.isin([str(L) for L in LOADS])].copy()
    idx_lolo["fold"] = idx_lolo.fold.astype(int)

    ok = check_leakage(idx_lolo, n_samples)
    ok = check_loso(idx, n_samples) and ok

    by_cl, per_fold = counts_tables(man, idx_lolo, train_stride)
    by_cl.to_csv(PROCESSED_DIR / "window_counts_class_load.csv")
    per_fold.to_csv(PROCESSED_DIR / "window_counts_per_fold.csv")
    print("\n== Non-overlapping windows per class x load ==")
    print(by_cl.to_string())
    print(f"\n== Windows per fold (train stride {train_stride}, val/test stride {WINDOW}) ==")
    print(per_fold.to_string())

    # 10-class labels (main task): type x size
    per_fold10 = (idx_lolo.assign(c10=idx_lolo.label10.map(dict(enumerate(CLASSES10))))
                  .groupby(["fold", "split", "c10"]).size().unstack("c10")[CLASSES10]
                  .reindex(per_fold.index))
    per_fold10["total"] = per_fold10.sum(axis=1)
    per_fold10.to_csv(PROCESSED_DIR / "window_counts_per_fold_10class.csv")
    print("\n== Windows per fold, 10-class (main task) ==")
    print(per_fold10.to_string())

    for name, table, cls in (("4-class", per_fold, CLASSES), ("10-class", per_fold10, CLASSES10)):
        flags = flag_imbalance(table, cls)
        print(f"\n== {name} imbalance flags (min/max < {IMBALANCE_WARN:.2f}) ==")
        print("\n".join("  " + f for f in flags) if flags else "  none")

    plot_class_load(by_cl, FIG_DIR / "window_counts_class_load.png")
    plot_per_fold(per_fold, FIG_DIR / "window_counts_per_fold.png", train_stride)
    plot_examples(man, sig, FIG_DIR / "example_signals_per_class.png")
    print(f"\nFigures written to {FIG_DIR.relative_to(ROOT)}/")
    if not ok:
        sys.exit("LEAKAGE CHECK FAILED")
    print("All leakage checks passed.")


if __name__ == "__main__":
    main()
