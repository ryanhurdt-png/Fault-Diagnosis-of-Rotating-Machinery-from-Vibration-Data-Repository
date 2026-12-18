"""Train the 1D ResNets (src/resnet.py) on exactly the CNN's splits and training loop.

Same data, same splits, same training as src/train_cnn.py (Adam 1e-3, batch 64,
class-weighted cross-entropy, early stop on validation macro-F1, max 40 epochs, patience 8,
seed 492). Only the network changes.

  LOLO   10-class, 4 folds (unseen load, professor's split)
  LOSO   4-class, 12 folds (unseen fault size + load = unseen bearing)
  LEAKY  10-class random window split (negative control)

Outputs per variant (so variants can run in parallel without clashing):
  results/resnet_metrics_<variant>.csv      one row per fold (macro-F1, accuracy, epochs, fit time)
  results/resnet_predictions_<variant>.csv  per-window predictions (LOLO + LOSO)
  results/resnet_history_<variant>.csv      per-epoch train/val loss and val macro-F1 of every run

Run:  python -I src/train_resnet.py --variant resnet_s
      python -I src/train_resnet.py --variant resnet_d --threads 4
      python -I src/train_resnet.py --variant resnet_s --quick   (smoke test: 1 fold, 2 epochs)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cnn  # noqa: E402
from catalog import ROOT  # noqa: E402
from dataset import FAULT_SIZES, LEAKY_PATH, LOADS, load_fold, load_split, loso_fold_id  # noqa: E402
from resnet import LABEL, VARIANTS, make, n_params  # noqa: E402

RESULTS = ROOT / "results"


def fit(variant, Xtr, ytr, Xva, yva, n_classes, log):
    t0 = time.perf_counter()
    model, info = train_cnn.train(Xtr, ytr, Xva, yva, n_classes, log=f"{LABEL[variant]} {log}",
                                  make_model=lambda k: make(variant, k))
    info["fit_s"] = round(time.perf_counter() - t0, 1)
    info["params"] = n_params(model)
    hist = pd.DataFrame(train_cnn.LAST_HISTORY).assign(run=log)
    return model, info, hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS) + ["all"], help="'all' runs them one after another")
    ap.add_argument("--only", choices=["lolo", "loso", "leaky"])
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--quick", action="store_true", help="smoke test: first fold only, 2 epochs, no files")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.quick:
        train_cnn.EPOCHS = 2
    for v in (VARIANTS if a.variant == "all" else [a.variant]):
        run_variant(v, a)
    print("\nALL RESNET RUNS FINISHED")


def run_variant(v: str, a: argparse.Namespace) -> None:
    print(f"{LABEL[v]}: {n_params(make(v, 10)):,} params | epochs={train_cnn.EPOCHS} patience={train_cnn.PATIENCE} "
          f"seed={train_cnn.SEED} threads={torch.get_num_threads()}", flush=True)
    t_start = time.time()
    rows, preds, hists = [], [], []

    if a.only in (None, "lolo"):
        print("LOLO, 10 classes", flush=True)
        for L in LOADS[:1] if a.quick else LOADS:
            d = load_fold(L)
            assert not set(d["file_train"]) & set(d["file_test"]), "leakage"
            model, info, h = fit(v, d["X_train"], d["y10_train"], d["X_val"], d["y10_val"], 10, f"LOLO fold {L}")
            p, _ = train_cnn.predict(model, d["X_test"])
            rows.append(dict(split="LOLO", fold=str(L), test_load_hp=L, model=LABEL[v], **info,
                             **train_cnn.scores(d["y10_test"], p, True)))
            preds.append(pd.DataFrame(dict(split="LOLO", fold=str(L), file_id=d["file_test"], start=d["start_test"],
                                           label10=d["y10_test"], pred10=p)))
            hists.append(h)
            print(f"  fold {L} test macro-F1 {rows[-1]['macro_f1']:.3f}  ({info['fit_s']} s)", flush=True)

    if a.only in (None, "leaky") and not a.quick:
        print("LEAKY random split, 10 classes (negative control)", flush=True)
        with np.load(LEAKY_PATH) as z:
            X, y, Xte, yte = z["X_train"], z["y10_train"], z["X_test"], z["y10_test"]
        va = np.random.default_rng(train_cnn.SEED).random(len(X)) < 0.1     # same carve as train_cnn.run_leaky
        model, info, h = fit(v, X[~va], y[~va], X[va], y[va], 10, "LEAKY")
        p, _ = train_cnn.predict(model, Xte)
        rows.append(dict(split="LEAKY_random", fold="LEAKY", model=LABEL[v], **info, **train_cnn.scores(yte, p, True)))
        hists.append(h)
        print(f"  LEAKY test macro-F1 {rows[-1]['macro_f1']:.3f}  ({info['fit_s']} s)", flush=True)

    if a.only in (None, "loso"):
        print("LOSO (unseen bearing), 4 classes", flush=True)
        folds = [(s, L) for s in FAULT_SIZES for L in LOADS]
        for size, L in folds[:1] if a.quick else folds:
            fid = loso_fold_id(size, L)
            d = load_split(fid)
            assert not set(d["file_train"]) & set(d["file_test"]), "leakage"
            model, info, h = fit(v, d["X_train"], d["y_train"], d["X_val"], d["y_val"], 4, fid)
            p, _ = train_cnn.predict(model, d["X_test"])
            rows.append(dict(split="LOSO", fold=fid, test_size_in=size, test_load_hp=L, model=LABEL[v], **info,
                             **train_cnn.scores(d["y_test"], p, False)))
            preds.append(pd.DataFrame(dict(split="LOSO", fold=fid, file_id=d["file_test"], start=d["start_test"],
                                           label=d["y_test"], pred=p)))
            hists.append(h)
            print(f"  {fid} test macro-F1 {rows[-1]['macro_f1']:.3f}  ({info['fit_s']} s)", flush=True)

    m = pd.DataFrame(rows).assign(variant=v, seed=train_cnn.SEED, max_epochs=train_cnn.EPOCHS,
                                  patience=train_cnn.PATIENCE)
    print(f"\n== {LABEL[v]} summary (macro-F1) ==")
    print(m.groupby("split").macro_f1.agg(["mean", "std", "min", "max"]).round(3).to_string())
    print(f"done in {(time.time() - t_start) / 60:.1f} min")
    if a.quick:
        print("(quick mode: nothing written)")
        return
    suffix = f"_{v}" if not a.only else f"_{v}_{a.only}"
    m.to_csv(RESULTS / f"resnet_metrics{suffix}.csv", index=False)
    if preds:
        pd.concat(preds, ignore_index=True).to_csv(RESULTS / f"resnet_predictions{suffix}.csv", index=False)
    pd.concat(hists, ignore_index=True).to_csv(RESULTS / f"resnet_history{suffix}.csv", index=False)
    print(f"wrote results/resnet_metrics{suffix}.csv (+ predictions, history)")


if __name__ == "__main__":
    main()
