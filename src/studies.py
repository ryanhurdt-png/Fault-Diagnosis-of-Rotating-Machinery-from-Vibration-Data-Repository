"""Studies the report brief asks for (PROJECT_PLAN.md, T2-T5).

  curve      T2  error vs amount of training data: keep the first 10/25/50/100 % of
                 every training recording (contiguous time, i.e. fewer seconds recorded)
  size       T3  error vs CNN size: width x0.25 / 0.5 / 1 / 2 (filters per layer)
  timing     T4  training time and prediction time per window, CNN vs SVM / RF
  confusion  T5  CNN confusion matrices from results/cnn_predictions.csv
  all        everything above

Same splits and rules as the main runs: LOLO (10 classes) and LOSO (4 classes),
validation from training loads only, test recordings never seen. The CNN uses
the default training settings (max 40 epochs, patience 8, seed 492). For speed
the SVM / RF use the hyper-parameters picked most often in baseline.py
(SVM C=1, gamma='scale'; RF min_samples_leaf=1, max_features='sqrt') and are
fitted on the training split only (no refit on train+val), so every model sees
the same data.

Run:  python -I -u src/studies.py all        (~25 min on CPU)
      python -I -u src/studies.py curve --quick   (smoke test: 1 fold, 2 epochs)
Outputs: results/study_*.csv, figures/study_*.png, figures/cnn_confusion_*.png
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cnn  # noqa: E402
from baseline import (FEATURE_NAMES, INK2, GRID, MODEL_COLOR, all_features, make_model,  # noqa: E402
                      plot_confusion)
from catalog import CLASSES, CLASSES10, ROOT  # noqa: E402
from cnn import BearingCNN  # noqa: E402
from dataset import (FAULT_SIZES, LOADS, load_fold, load_index, load_signals, load_split,  # noqa: E402
                     loso_fold_id, materialise)
from features import window_features  # noqa: E402

RESULTS, FIGS = ROOT / "results", ROOT / "figures"
FRACTIONS = (0.10, 0.25, 0.50, 1.00)
WIDTHS = (0.25, 0.5, 1.0, 2.0)
FIXED = {"SVM": dict(C=1, gamma="scale"), "RF": dict(min_samples_leaf=1, max_features="sqrt")}
MODEL_COLOR = {**MODEL_COLOR, "CNN": "#1baf7a"}
SECONDS_PER_TRAIN_RECORDING = 0.8 * 121_000 / 12_000   # first 80 % of a ~10 s recording


# ------------------------------------------------------------------ helpers
def folds(quick: bool):
    """(test name, fold id, n_classes, label key) for every LOLO and LOSO fold."""
    out = [("LOLO", L, 10, "y10") for L in LOADS]
    out += [("LOSO", loso_fold_id(s, L), 4, "y") for s in FAULT_SIZES for L in LOADS]
    return [out[1], out[4 + 5]] if quick else out


def get_data(fold) -> dict:
    return load_fold(fold) if isinstance(fold, int) else load_split(fold)


def first_fraction(files: np.ndarray, starts: np.ndarray, frac: float) -> np.ndarray:
    """Mask keeping the earliest `frac` of each recording's training windows."""
    keep = np.zeros(len(files), dtype=bool)
    for f in np.unique(files):
        idx = np.flatnonzero(files == f)
        idx = idx[np.argsort(starts[idx])]
        keep[idx[: max(1, int(np.ceil(frac * len(idx))))]] = True
    return keep


def feature_matrix(feats: pd.DataFrame, files, starts) -> np.ndarray:
    key = pd.MultiIndex.from_arrays([files, starts], names=["file_id", "start"])
    return feats.set_index(["file_id", "start"]).loc[key, FEATURE_NAMES].to_numpy()


def macro_f1(y, p) -> float:
    return float(f1_score(y, p, average="macro"))


# ----------------------------------------------------------- T2: data amount
def study_curve(quick: bool) -> pd.DataFrame:
    feats = all_features()
    rows = []
    for test, fold, k, lab in folds(quick):
        d = get_data(fold)
        ytr, yva, yte = d[f"{lab}_train"], d[f"{lab}_val"], d[f"{lab}_test"]
        Ftr = feature_matrix(feats, d["file_train"], d["start_train"])
        Fte = feature_matrix(feats, d["file_test"], d["start_test"])
        for frac in FRACTIONS:
            keep = first_fraction(d["file_train"], d["start_train"], frac)
            base = dict(test=test, fold=str(fold), fraction=frac, n_train=int(keep.sum()),
                        seconds_per_recording=round(frac * SECONDS_PER_TRAIN_RECORDING, 2))
            for name in ("SVM", "RF"):
                t0 = time.perf_counter()
                p = make_model(name, FIXED[name]).fit(Ftr[keep], ytr[keep]).predict(Fte)
                rows.append(dict(base, model=name, macro_f1=macro_f1(yte, p), fit_s=time.perf_counter() - t0))
            t0 = time.perf_counter()
            model, info = train_cnn.train(d["X_train"][keep], ytr[keep], d["X_val"], yva, k,
                                          log=f"curve {fold} {int(frac * 100)}%")
            p, _ = train_cnn.predict(model, d["X_test"])
            rows.append(dict(base, model="CNN", macro_f1=macro_f1(yte, p), fit_s=time.perf_counter() - t0,
                             epochs=info["epochs_run"]))
            print(f"  {test} {fold} {int(frac * 100):>3}%: " + "  ".join(
                f"{r['model']} {r['macro_f1']:.3f}" for r in rows[-3:]), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"study_learning_curve{'_quick' if quick else ''}.csv", index=False)
    plot_curve(df, FIGS / f"study_learning_curve{'_quick' if quick else ''}.png")
    return df


def plot_curve(df: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (test, title) in zip(axes, [("LOLO", "Unseen load (10 classes)"),
                                        ("LOSO", "Unseen fault size + load (4 classes)")]):
        d = df[df.test == test]
        for name in ("SVM", "RF", "CNN"):
            g = d[d.model == name].groupby("seconds_per_recording").macro_f1
            m, s = g.mean(), g.std().fillna(0)
            ax.errorbar(m.index, m.values, yerr=s.values, color=MODEL_COLOR[name], lw=2, marker="o",
                        ms=6, capsize=3, label=name)
        ax.set_xscale("log")
        ticks = sorted(d.seconds_per_recording.unique())
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("training signal per recording (s)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(color=GRID, lw=0.6)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("test macro-F1 (mean ± std over folds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------ T3: model size
def study_size(quick: bool) -> pd.DataFrame:
    rows = []
    for test, fold, k, lab in folds(quick):
        d = get_data(fold)
        for w in WIDTHS:
            t0 = time.perf_counter()
            model, info = train_cnn.train(d["X_train"], d[f"{lab}_train"], d["X_val"], d[f"{lab}_val"], k,
                                          log=f"size {fold} x{w}", width=w)
            fit_s = time.perf_counter() - t0
            p, _ = train_cnn.predict(model, d["X_test"])
            rows.append(dict(test=test, fold=str(fold), width=w,
                             params=sum(q.numel() for q in model.parameters()),
                             macro_f1=macro_f1(d[f"{lab}_test"], p), fit_s=fit_s, epochs=info["epochs_run"]))
            print(f"  {test} {fold} width x{w}: {rows[-1]['params']:,} params, F1 {rows[-1]['macro_f1']:.3f}, "
                  f"{fit_s:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"study_model_size{'_quick' if quick else ''}.csv", index=False)
    plot_size(df, FIGS / f"study_model_size{'_quick' if quick else ''}.png")
    return df


def plot_size(df: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (test, title) in zip(axes, [("LOLO", "Unseen load (10 classes)"),
                                        ("LOSO", "Unseen fault size + load (4 classes)")]):
        d = df[df.test == test]
        g = d.groupby("params").macro_f1
        m, s = g.mean(), g.std().fillna(0)
        ax.errorbar(m.index, m.values, yerr=s.values, color=MODEL_COLOR["CNN"], lw=2, marker="o", ms=6,
                    capsize=3, label="CNN")
        for p, wv in d.groupby("params").width.first().items():
            ax.annotate(f"x{wv:g}", (p, m[p]), textcoords="offset points", xytext=(7, -12), ha="left",
                        fontsize=8, color=INK2)
        ax.set_xscale("log")
        ax.set_xlabel("CNN parameters (log scale)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(color=GRID, lw=0.6)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("test macro-F1 (mean ± std over folds)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------- T4: timing
def best_of(fn, repeats: int = 5) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def study_timing(quick: bool) -> pd.DataFrame:
    """Everything on LOLO fold 1 (10 classes), same machine, median of repeats."""
    L = 1
    d = load_fold(L)
    idx = load_index(L)
    sig = load_signals()
    man = pd.read_csv(ROOT / "data" / "manifest.csv")
    rpm_of = dict(zip(man.file_id, man.rpm))
    tr, te = idx[idx.split == "train"], idx[idx.split == "test"]
    Xtr_raw, Xte_raw = materialise(tr, sig, normalise=False), materialise(te, sig, normalise=False)
    rpm_tr, rpm_te = tr.file_id.map(rpm_of).to_numpy(), te.file_id.map(rpm_of).to_numpy()
    n_te = len(te)

    feat_s = best_of(lambda: window_features(Xte_raw, rpm_te), 3)
    Ftr = window_features(Xtr_raw, rpm_tr)
    Fte = window_features(Xte_raw, rpm_te)
    rows = []
    for name in ("SVM", "RF"):
        model = make_model(name, FIXED[name])
        fit_s = best_of(lambda: model.fit(Ftr, d["y10_train"]), 3)
        pred_s = best_of(lambda: model.predict(Fte))
        rows.append(dict(model=name, train_s=fit_s + feat_s * len(tr) / n_te,
                         train_s_excl_features=fit_s,
                         predict_ms_per_window=1000 * (pred_s + feat_s) / n_te,
                         predict_ms_per_window_excl_features=1000 * pred_s / n_te,
                         params=None))
    # warm-up: PyTorch's first forward/backward pass has a one-off start-up cost
    warm = BearingCNN(10)
    warm(torch.from_numpy(d["X_train"][:64])).sum().backward()
    t0 = time.perf_counter()
    cnn, info = train_cnn.train(d["X_train"], d["y10_train"], d["X_val"], d["y10_val"], 10, log="timing")
    cnn_fit = time.perf_counter() - t0
    cnn.eval()
    pred_s = best_of(lambda: train_cnn.predict(cnn, d["X_test"]))
    one = torch.from_numpy(d["X_test"][:1])
    with torch.no_grad():
        single_ms = 1000 * best_of(lambda: [cnn(one) for _ in range(100)]) / 100
    rows.append(dict(model="CNN", train_s=cnn_fit, train_s_excl_features=cnn_fit,
                     predict_ms_per_window=1000 * pred_s / n_te,
                     predict_ms_per_window_excl_features=1000 * pred_s / n_te,
                     single_window_latency_ms=single_ms, epochs=info["epochs_run"],
                     params=sum(p.numel() for p in cnn.parameters())))
    df = pd.DataFrame(rows).assign(
        fold=L, n_train_windows=len(tr), n_test_windows=n_te, feature_ms_per_window=1000 * feat_s / n_te,
        cpu=platform.processor() or platform.machine(), torch_threads=torch.get_num_threads())
    df.to_csv(RESULTS / f"study_timing{'_quick' if quick else ''}.csv", index=False)
    print(df[["model", "train_s", "predict_ms_per_window", "params"]].round(3).to_string(index=False))
    return df


# ------------------------------------------------------------ T5: confusion
def study_confusion(quick: bool) -> None:
    p = pd.read_csv(RESULTS / "cnn_predictions.csv").assign(model="CNN")
    lolo, loso = p[p.split == "LOLO"], p[p.split == "LOSO"]
    plot_confusion(lolo.astype({"label10": int, "pred10": int}), "CNN", FIGS / "cnn_confusion_lolo_10class.png")
    plot_confusion(loso.astype({"label": int, "pred": int}), "CNN", FIGS / "cnn_confusion_loso_4class.png",
                   CLASSES, "label", "pred", "12 unseen-size folds")
    print("wrote figures/cnn_confusion_lolo_10class.png, figures/cnn_confusion_loso_4class.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["curve", "size", "timing", "confusion", "all"])
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 folds, 2 epochs, files *_quick")
    a = ap.parse_args()
    if a.quick:
        train_cnn.EPOCHS = 2
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    todo = ["timing", "confusion", "curve", "size"] if a.study == "all" else [a.study]
    for s in todo:
        print(f"\n===== {s} =====", flush=True)
        globals()[f"study_{s}"](a.quick)
    print(f"\nall done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
