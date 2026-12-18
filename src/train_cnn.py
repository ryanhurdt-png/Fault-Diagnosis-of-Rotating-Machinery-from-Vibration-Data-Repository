"""Step 2: train and evaluate the 1D CNN on the same splits as the baseline.

Runs
  LOLO   10-class, 4 folds (professor's split)         -> models/cnn10_lolo_fold{k}.pt
  LOSO   4-class, 12 folds (unseen fault size + load)
  LEAKY  10-class, random window split (negative control)
  VIZ    4-class, LOLO fold 1 (test on 1 HP)            -> models/cnn4_lolo_fold1_viz.pt
         (the checkpoint the 3D visualisation explains)

Training: Adam, class-weighted cross-entropy, early stopping on validation
macro-F1 (validation comes from the training loads only). Inputs are the
z-scored windows.

Run:  python -I src/train_cnn.py            (all runs, ~5-10 min on CPU)
      python -I src/train_cnn.py --only viz (just the visualisation model)

Options for repeat / longer runs (results go to results/cnn_metrics_<tag>.csv,
so runs never overwrite each other; the viz model is skipped when --tag is set):
      --epochs 80 --patience 15     train longer
      --seed 1 --tag e80_s1         a different random start, saved under its own name
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import CLASSES, CLASSES10, ROOT  # noqa: E402
from cnn import BearingCNN  # noqa: E402
from dataset import FAULT_SIZES, LEAKY_PATH, LOADS, load_fold, load_split, loso_fold_id  # noqa: E402

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
SEED = 492
EPOCHS = 40
PATIENCE = 8
BATCH = 64
LR = 1e-3
VIZ_FOLD = 1
TAG = ""        # set by --tag; added to output file names
LAST_HISTORY: list[dict] = []   # per-epoch train/val loss of the last train() call (read by train_resnet.py)
TYPE_OF10 = np.array([CLASSES.index("Normal" if c == "Normal" else c.rstrip("0123456789")) for c in CLASSES10])


def predict(model: nn.Module, X: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
    """Predicted class per window, and the raw logits."""
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(torch.from_numpy(X[i:i + 512])) for i in range(0, len(X), 512)])
    return logits.argmax(1).numpy(), logits


def train(Xtr, ytr, Xva, yva, n_classes: int, seed: int | None = None, log: str = "",
          width: float = 1.0, make_model=None) -> tuple[nn.Module, dict]:
    """make_model(n_classes) -> nn.Module lets other architectures (src/resnet.py) use the
    exact same training loop; default is the plain BearingCNN."""
    seed = SEED if seed is None else seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(n_classes) if make_model else BearingCNN(n_classes, width=width)
    counts = np.bincount(ytr, minlength=n_classes)
    weights = torch.tensor(len(ytr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.int64))
    global LAST_HISTORY
    LAST_HISTORY = []
    best, best_state, best_epoch, bad = (-1.0, -np.inf), None, 0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        batch_losses = []
        for b in np.array_split(rng.permutation(len(Xt)), max(1, len(Xt) // BATCH)):
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())
        p, logits = predict(model, Xva)
        val_loss = loss_fn(logits, torch.from_numpy(yva.astype(np.int64))).item()
        score = (f1_score(yva, p, average="macro"), -val_loss)  # F1 first, loss breaks ties
        LAST_HISTORY.append(dict(epoch=epoch, train_loss=float(np.mean(batch_losses)), val_loss=val_loss,
                                 val_macro_f1=score[0]))
        if score > best:
            best, best_epoch, bad = score, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    info = dict(best_epoch=best_epoch, epochs_run=epoch, val_macro_f1=best[0], val_loss=-best[1])
    print(f"  {log} best epoch {best_epoch}/{epoch}, val F1 {best[0]:.3f}", flush=True)
    return model, info


def scores(y, p, ten_class: bool) -> dict:
    s = dict(acc=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"),
             bal_acc=balanced_accuracy_score(y, p))
    if ten_class:
        s["type_acc"] = accuracy_score(TYPE_OF10[y], TYPE_OF10[p])
    return s


def save_checkpoint(model: nn.Module, path: Path, **meta) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "n_classes": model.fc.out_features, **meta}, path)


def run_lolo(rows, preds):
    print("LOLO, 10 classes")
    for L in LOADS:
        d = load_fold(L)
        assert not set(d["file_train"]) & set(d["file_test"])
        model, info = train(d["X_train"], d["y10_train"], d["X_val"], d["y10_val"], 10, log=f"fold {L}")
        p, _ = predict(model, d["X_test"])
        rows.append(dict(split="LOLO", fold=L, test_load_hp=L, model="CNN", **info,
                         **scores(d["y10_test"], p, True)))
        preds.append(pd.DataFrame(dict(split="LOLO", fold=str(L), file_id=d["file_test"], start=d["start_test"],
                                       label10=d["y10_test"], pred10=p)))
        save_checkpoint(model, MODELS_DIR / f"cnn10_lolo_fold{L}{'_' + TAG if TAG else ''}.pt",
                        task="LOLO 10-class", test_load_hp=L, seed=SEED)
        print(f"  fold {L} test macro-F1 {rows[-1]['macro_f1']:.3f}", flush=True)


def run_loso(rows, preds):
    print("LOSO (unseen fault size + load), 4 classes")
    for size in FAULT_SIZES:
        for L in LOADS:
            fid = loso_fold_id(size, L)
            d = load_split(fid)
            assert not set(d["file_train"]) & set(d["file_test"])
            model, info = train(d["X_train"], d["y_train"], d["X_val"], d["y_val"], 4, log=fid)
            p, _ = predict(model, d["X_test"])
            rows.append(dict(split="LOSO", fold=fid, test_size_in=size, test_load_hp=L, model="CNN", **info,
                             **scores(d["y_test"], p, False)))
            preds.append(pd.DataFrame(dict(split="LOSO", fold=fid, file_id=d["file_test"], start=d["start_test"],
                                           label=d["y_test"], pred=p)))
            print(f"  {fid} test macro-F1 {rows[-1]['macro_f1']:.3f}", flush=True)


def run_leaky(rows):
    print("LEAKY random split, 10 classes")
    with np.load(LEAKY_PATH) as z:
        X, y, Xte, yte = z["X_train"], z["y10_train"], z["X_test"], z["y10_test"]
    va = np.random.default_rng(SEED).random(len(X)) < 0.1  # leaky anyway
    model, info = train(X[~va], y[~va], X[va], y[va], 10, log="LEAKY")
    p, _ = predict(model, Xte)
    rows.append(dict(split="LEAKY_random", fold="LEAKY", model="CNN", **info, **scores(yte, p, True)))
    print(f"  LEAKY test macro-F1 {rows[-1]['macro_f1']:.3f}", flush=True)


def run_viz():
    print(f"VIZ model: 4 classes, LOLO fold {VIZ_FOLD}")
    d = load_fold(VIZ_FOLD)
    model, info = train(d["X_train"], d["y_train"], d["X_val"], d["y_val"], 4, log=f"viz fold {VIZ_FOLD}")
    p, _ = predict(model, d["X_test"])
    s = scores(d["y_test"], p, False)
    save_checkpoint(model, MODELS_DIR / f"cnn4_lolo_fold{VIZ_FOLD}_viz.pt", task="LOLO 4-class",
                    test_load_hp=VIZ_FOLD, test_macro_f1=s["macro_f1"], **info)
    print(f"  viz model test macro-F1 {s['macro_f1']:.3f} -> models/cnn4_lolo_fold{VIZ_FOLD}_viz.pt")


def main() -> None:
    global EPOCHS, PATIENCE, SEED, TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["lolo", "loso", "leaky", "viz"])
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="max epochs per run (default 40)")
    ap.add_argument("--patience", type=int, default=PATIENCE, help="stop after this many epochs without improvement")
    ap.add_argument("--seed", type=int, default=SEED, help="random seed (default 492)")
    ap.add_argument("--tag", default="", help="name for this run's output files, e.g. e80_s1")
    a = ap.parse_args()
    EPOCHS, PATIENCE, SEED, TAG = a.epochs, a.patience, a.seed, a.tag
    suffix = f"_{TAG}" if TAG else ""
    print(f"settings: epochs={EPOCHS} patience={PATIENCE} seed={SEED} tag={TAG or '(none)'}")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    t0 = time.time()
    if a.only == "viz":
        run_viz()
        return
    RESULTS_DIR.mkdir(exist_ok=True)
    rows, preds = [], []
    if a.only in (None, "lolo"):
        run_lolo(rows, preds)
    if a.only in (None, "leaky"):
        run_leaky(rows)
    if a.only in (None, "loso"):
        run_loso(rows, preds)
    if a.only is None and not TAG:
        run_viz()   # tagged runs leave the presentation model alone
    m = pd.DataFrame(rows).assign(seed=SEED, max_epochs=EPOCHS, patience=PATIENCE, run=TAG or "default")
    m.to_csv(RESULTS_DIR / f"cnn_metrics{suffix}.csv", index=False)
    if preds:
        pd.concat(preds, ignore_index=True).to_csv(RESULTS_DIR / f"cnn_predictions{suffix}.csv", index=False)
    print(f"\nwrote results/cnn_metrics{suffix}.csv")
    print("\n== CNN summary (macro-F1) ==")
    print(m.groupby("split").macro_f1.agg(["mean", "std", "min", "max"]).round(3).to_string())
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
