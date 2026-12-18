"""Step 1 baseline: hand-crafted features + classical classifiers.

For each leave-one-load-out fold (main task = 10 classes):
  1. features from RAW (low-passed, not z-scored) windows   -> features.py
  2. pick hyper-parameters on the fold's validation split (macro-F1)
  3. refit on train + val (both from the training loads), test on the held-out load
Scaler lives inside the sklearn Pipeline, so it is fitted on training data only.

Also runs the same models on the LEAKY random split, as a negative control.

Run:  python -I src/baseline.py
Outputs: results/baseline_*.csv, figures/baseline_*.png
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import CLASSES, CLASSES10, PROCESSED_DIR, ROOT  # noqa: E402
from dataset import (FAULT_SIZES, INDEX_PATH, LOADS, load_manifest, load_signals,  # noqa: E402
                     loso_fold_id, materialise)
from features import FEATURE_NAMES, window_features  # noqa: E402

RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FEATURES_PATH = PROCESSED_DIR / "window_features.csv"
SEED = 492
TYPE_OF10 = np.array([CLASSES.index("Normal" if c == "Normal" else c.rstrip("0123456789")) for c in CLASSES10])

GRIDS = {
    "SVM": [dict(C=C, gamma=g) for C in (1, 10, 100) for g in ("scale", 0.01)],
    "RF": [dict(min_samples_leaf=m, max_features=mf) for m in (1, 5) for mf in ("sqrt", 0.5)],
}


def make_model(name: str, params: dict):
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", **params))
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1,
                                  random_state=SEED, **params)


# ------------------------------------------------------------------ features
def all_features() -> pd.DataFrame:
    """Features for every distinct (file_id, start) window in window_index.csv (cached)."""
    idx = pd.read_csv(INDEX_PATH, dtype={"fold": str})
    if FEATURES_PATH.exists() and FEATURES_PATH.stat().st_mtime > INDEX_PATH.stat().st_mtime:
        return pd.read_csv(FEATURES_PATH)
    man = load_manifest()
    sig = load_signals()
    uniq = idx[["file_id", "start"]].drop_duplicates().reset_index(drop=True)
    rpm = uniq.file_id.map(dict(zip(man.file_id, man.rpm))).to_numpy()
    print(f"computing {len(FEATURE_NAMES)} features for {len(uniq)} windows ...")
    F = window_features(materialise(uniq, sig, normalise=False), rpm)
    feats = pd.concat([uniq, pd.DataFrame(F, columns=FEATURE_NAMES)], axis=1)
    assert np.isfinite(F).all(), "non-finite feature values"
    feats.to_csv(FEATURES_PATH, index=False)
    return feats


def split_xy(idx: pd.DataFrame, feats: pd.DataFrame, split: str, label: str = "label10"):
    d = idx[idx.split == split].merge(feats, on=["file_id", "start"], how="left", validate="many_to_one")
    return d[FEATURE_NAMES].to_numpy(), d[label].to_numpy(), d


# ------------------------------------------------------------------- metrics
def scores(y, p) -> dict:
    return dict(acc=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"),
                bal_acc=balanced_accuracy_score(y, p),
                type_acc=accuracy_score(TYPE_OF10[y], TYPE_OF10[p]))


def run_lolo(idx_all: pd.DataFrame, feats: pd.DataFrame):
    rows, preds, chosen = [], [], {m: [] for m in GRIDS}
    for L in LOADS:
        idx = idx_all[idx_all.fold == str(L)]
        Xtr, ytr, dtr = split_xy(idx, feats, "train")
        Xva, yva, dva = split_xy(idx, feats, "val")
        Xte, yte, dte = split_xy(idx, feats, "test")
        # guard: project rule 1 and 3
        assert not (set(dtr.file_id) | set(dva.file_id)) & set(dte.file_id)
        assert L not in set(dtr.load_hp) | set(dva.load_hp)
        for name, grid in GRIDS.items():
            val_f1 = [f1_score(yva, make_model(name, g).fit(Xtr, ytr).predict(Xva), average="macro") for g in grid]
            best = grid[int(np.argmax(val_f1))]
            chosen[name].append(tuple(sorted(best.items())))
            model = make_model(name, best).fit(np.vstack([Xtr, Xva]), np.r_[ytr, yva])
            p = model.predict(Xte)
            rows.append(dict(split="LOLO", fold=L, test_load_hp=L, model=name, params=str(best),
                             val_macro_f1=max(val_f1), **scores(yte, p)))
            preds.append(dte[["file_id", "start", "load_hp", "label10"]].assign(fold=L, model=name, pred10=p))
            print(f"fold {L} {name:<3} best={best} val F1={max(val_f1):.3f} -> test "
                  + " ".join(f"{k}={v:.3f}" for k, v in scores(yte, p).items()))
            if name == "RF":
                imp = pd.Series(model.feature_importances_, FEATURE_NAMES)
                rows[-1]["top_features"] = ", ".join(imp.nlargest(5).index)
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True), chosen


def run_loso(idx_all: pd.DataFrame, feats: pd.DataFrame):
    """Unseen fault size (and unseen load): 4-class fault TYPE, 12 folds."""
    rows, preds = [], []
    for size in FAULT_SIZES:
        for L in LOADS:
            fid = loso_fold_id(size, L)
            idx = idx_all[idx_all.fold == fid]
            Xtr, ytr, dtr = split_xy(idx, feats, "train", "label")
            Xva, yva, dva = split_xy(idx, feats, "val", "label")
            Xte, yte, dte = split_xy(idx, feats, "test", "label")
            assert not (set(dtr.file_id) | set(dva.file_id)) & set(dte.file_id)
            for name, grid in GRIDS.items():
                val_f1 = [f1_score(yva, make_model(name, g).fit(Xtr, ytr).predict(Xva), average="macro")
                          for g in grid]
                best = grid[int(np.argmax(val_f1))]
                p = make_model(name, best).fit(np.vstack([Xtr, Xva]), np.r_[ytr, yva]).predict(Xte)
                s = dict(acc=accuracy_score(yte, p), macro_f1=f1_score(yte, p, average="macro"),
                         bal_acc=balanced_accuracy_score(yte, p))
                rows.append(dict(split="LOSO", fold=fid, test_size_in=size, test_load_hp=L, model=name,
                                 params=str(best), val_macro_f1=max(val_f1), **s))
                preds.append(dte[["file_id", "start", "load_hp", "label"]].assign(fold=fid, model=name, pred=p))
            print(f"{fid}: " + "  ".join(f"{r['model']} F1={r['macro_f1']:.3f}" for r in rows[-2:]))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def run_leaky(idx_all: pd.DataFrame, feats: pd.DataFrame, chosen: dict) -> pd.DataFrame:
    idx = idx_all[idx_all.fold == "LEAKY_random"]
    Xtr, ytr, _ = split_xy(idx, feats, "train")
    Xte, yte, _ = split_xy(idx, feats, "test")
    rows = []
    for name in GRIDS:
        params = dict(Counter(chosen[name]).most_common(1)[0][0])  # most-chosen LOLO setting
        p = make_model(name, params).fit(Xtr, ytr).predict(Xte)
        rows.append(dict(split="LEAKY_random", fold="LEAKY", model=name, params=str(params), **scores(yte, p)))
        print(f"LEAKY {name:<3} " + " ".join(f"{k}={v:.3f}" for k, v in scores(yte, p).items()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- figures
INK2, GRID, SURFACE = "#52514e", "#e4e3df", "#fcfcfb"
MODEL_COLOR = {"SVM": "#2a78d6", "RF": "#eb6834"}
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False})


def plot_scores(m: pd.DataFrame, path: Path):
    groups = [f"test {L} HP" for L in LOADS] + ["LOLO mean", "LEAKY\nrandom"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(groups))
    w = 0.38
    for i, name in enumerate(GRIDS):
        lolo = m[(m.split == "LOLO") & (m.model == name)].sort_values("fold").macro_f1.to_list()
        vals = lolo + [np.mean(lolo), m[(m.split == "LEAKY_random") & (m.model == name)].macro_f1.item()]
        bars = ax.bar(x + (i - 0.5) * w, vals, w - 0.03, color=MODEL_COLOR[name], label=name, zorder=2)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, color=INK2, padding=1)
    ax.axvline(len(LOADS) + 0.5, color=GRID, lw=1)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("macro-F1 (10 classes)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Hand-crafted features: leave-one-load-out vs leaky random split", loc="left")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_loso(loso: pd.DataFrame, path: Path):
    sizes = [f"{s:.3f} in" for s in FAULT_SIZES]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(sizes) + 1)
    w = 0.38
    for i, name in enumerate(GRIDS):
        d = loso[loso.model == name]
        by = d.groupby("test_size_in").macro_f1
        mean, lo, hi = by.mean().to_list(), by.min().to_list(), by.max().to_list()
        vals = mean + [d.macro_f1.mean()]
        xs = x + (i - 0.5) * w
        bars = ax.bar(xs, vals, w - 0.03, color=MODEL_COLOR[name], label=name, zorder=2)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, color=INK2, padding=1)
        for j in range(len(sizes)):  # min-max line across the 4 test loads
            ax.plot([xs[j]] * 2, [lo[j], hi[j]], color=INK2, lw=1, zorder=3)
    ax.axvline(len(sizes) - 0.5, color=GRID, lw=1)
    ax.set_xticks(x, [f"unseen\n{s}" for s in sizes] + ["mean"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("macro-F1 (4 fault types)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Unseen fault size + unseen load (bar = mean of 4 loads, line = min-max)", loc="left")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(0, -0.18))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(preds: pd.DataFrame, model: str, path: Path, classes: list[str] = CLASSES10,
                   true_col: str = "label10", pred_col: str = "pred10", title: str = "all 4 LOLO test folds"):
    d = preds[preds.model == model]
    cm = confusion_matrix(d[true_col], d[pred_col], labels=range(len(classes)))
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.6) if len(classes) > 4 else (4.6, 3.9))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                txt = "1" if round(cmn[i, j], 2) == 1 else f"{cmn[i, j]:.2f}".lstrip("0")
                if round(cmn[i, j], 2) == 0:
                    txt = f"n={cm[i, j]}"
                ax.text(j, i, txt,
                        ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.6 else INK2)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{model}: confusion over {title}\n(each row sums to 1)", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    idx_all = pd.read_csv(INDEX_PATH, dtype={"fold": str})
    feats = all_features()
    lolo, preds, chosen = run_lolo(idx_all, feats)
    leaky = run_leaky(idx_all, feats, chosen)
    loso, preds_loso = run_loso(idx_all, feats)
    metrics = pd.concat([lolo, leaky, loso], ignore_index=True)
    metrics.to_csv(RESULTS_DIR / "baseline_metrics.csv", index=False)
    preds.to_csv(RESULTS_DIR / "baseline_predictions.csv", index=False)
    preds_loso.to_csv(RESULTS_DIR / "baseline_predictions_loso.csv", index=False)
    print("\n== Unseen fault size + load (LOSO, 4-class macro-F1) ==")
    print(loso.pivot_table(index=["model", "test_size_in"], columns="test_load_hp", values="macro_f1")
          .assign(mean=lambda t: t.mean(axis=1)).round(3).to_string())
    plot_loso(loso, FIG_DIR / "baseline_loso_unseen_size.png")
    for name in GRIDS:
        plot_confusion(preds_loso, name, FIG_DIR / f"baseline_confusion_loso_{name}.png", CLASSES,
                       "label", "pred", "12 unseen-size folds")

    summary = (lolo.groupby("model")[["acc", "macro_f1", "bal_acc", "type_acc"]]
               .agg(["mean", "std"]).round(3))
    print("\n== LOLO summary (mean / std over 4 folds) ==")
    print(summary.to_string())
    print("\n== LEAKY random split ==")
    print(leaky[["model", "acc", "macro_f1", "bal_acc", "type_acc"]].round(3).to_string(index=False))

    plot_scores(metrics, FIG_DIR / "baseline_lolo_vs_leaky.png")
    for name in GRIDS:
        plot_confusion(preds, name, FIG_DIR / f"baseline_confusion_10class_{name}.png")
    print(f"\nWrote results/baseline_metrics.csv, results/baseline_predictions.csv, figures/baseline_*.png")


if __name__ == "__main__":
    main()
