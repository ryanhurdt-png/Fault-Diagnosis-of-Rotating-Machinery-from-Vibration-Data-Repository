"""Windowing and train/val/test splitting for the CWRU drive-end data.

Rules (see CLAUDE.md):
  * Splits are leave-one-load-out (LOLO): 4 folds, fold k tests on load k HP
    and trains on the other three loads.
  * No recording (file_id) ever contributes windows to both train and test.
  * Validation comes from the training loads only.
  * Overlap (stride < window) is allowed for TRAIN windows only; validation
    and test windows never overlap.

Every window is z-score normalised on its own (zero mean, unit std), so no
statistic is shared across splits.

Validation modes
  "time" (default): the last `val_frac` of every training-load recording is
      held out as validation. Train windows are cut only from the first part,
      validation windows only from the last part, so no window spans the cut
      and no samples are shared. Validation recordings are the same as train
      recordings (but never test recordings).
  "load": one of the three training loads is held out entirely as validation
      (val_load = (test_load + 2) % 4 by default, so each load is validation
      exactly once). Stricter - it mirrors the unseen-load test - but leaves
      only two loads for training.

Leaky split
  `leaky_random_split()` pools every window of every recording (with overlap)
  and splits at random at window level. It is DELIBERATELY WRONG and exists
  only to show how much it inflates accuracy. Its outputs are prefixed LEAKY_.

Run:  python -I src/dataset.py [--train-stride 1024] [--val-mode time|load]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import CLASSES, CLASSES10, MANIFEST_PATH, PROCESSED_DIR, SIGNALS_PATH  # noqa: E402

WINDOW = 2048
LOADS = (0, 1, 2, 3)
DEFAULT_TRAIN_STRIDE = 1024  # 50 % overlap in train windows
DEFAULT_VAL_FRAC = 0.2
SEED = 492


# --------------------------------------------------------------------------- io
def load_manifest() -> pd.DataFrame:
    return pd.read_csv(MANIFEST_PATH)


def load_signals() -> dict[int, np.ndarray]:
    with np.load(SIGNALS_PATH) as z:
        return {int(k): z[k] for k in z.files}


# --------------------------------------------------------------- window helpers
def window_starts(n: int, window: int = WINDOW, stride: int = WINDOW, offset: int = 0) -> np.ndarray:
    """Start indices of all full windows in a segment of length n."""
    if n < window:
        return np.empty(0, dtype=np.int64)
    return offset + np.arange(0, n - window + 1, stride, dtype=np.int64)


def zscore(w: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-window z-score along the last axis."""
    mu = w.mean(axis=-1, keepdims=True)
    sd = w.std(axis=-1, keepdims=True)
    return ((w - mu) / (sd + eps)).astype(np.float32)


def materialise(index: pd.DataFrame, signals: dict[int, np.ndarray], window: int = WINDOW,
                normalise: bool = True) -> np.ndarray:
    """Turn an index (file_id, start) into an (n, window) float32 array.

    normalise=True  -> per-window z-score (what the CNN uses).
    normalise=False -> raw acceleration in g (for hand-crafted features)."""
    X = np.empty((len(index), window), dtype=np.float32)
    for i, (fid, s) in enumerate(zip(index.file_id.to_numpy(), index.start.to_numpy())):
        X[i] = signals[int(fid)][s : s + window]
    return zscore(X) if normalise else X


def load_index(fold) -> pd.DataFrame:
    """Window index of one fold (0-3, or 'LEAKY_random') from window_index.csv."""
    idx = pd.read_csv(INDEX_PATH, dtype={"fold": str})
    return idx[idx.fold == str(fold)].reset_index(drop=True)


def _rows(rec, starts: np.ndarray, split: str) -> pd.DataFrame:
    return pd.DataFrame(
        dict(
            file_id=rec.file_id,
            start=starts,
            split=split,
            load_hp=rec.load_hp,
            label=rec.label,
            label10=rec.label10,
            fault_size_in=rec.fault_size_in,
            **{"class": rec.cls},
        )
    )


# -------------------------------------------------------------------- splitting
def lolo_index(
    manifest: pd.DataFrame,
    test_load: int,
    train_stride: int = DEFAULT_TRAIN_STRIDE,
    val_mode: str = "time",
    val_frac: float = DEFAULT_VAL_FRAC,
    val_load: int | None = None,
    window: int = WINDOW,
) -> pd.DataFrame:
    """Window index (one row per window) for one leave-one-load-out fold."""
    if test_load not in LOADS:
        raise ValueError(test_load)
    if val_mode == "load":
        val_load = (test_load + 2) % 4 if val_load is None else val_load
        if val_load == test_load:
            raise ValueError("val_load must be a training load")
    elif val_mode != "time":
        raise ValueError(f"val_mode must be 'time' or 'load', got {val_mode!r}")

    m = manifest.rename(columns={"class": "cls"})
    parts = []
    for rec in m.itertuples(index=False):
        n = int(rec.n_samples)
        if rec.load_hp == test_load:
            parts.append(_rows(rec, window_starts(n, window, window), "test"))
        elif val_mode == "load":
            if rec.load_hp == val_load:
                parts.append(_rows(rec, window_starts(n, window, window), "val"))
            else:
                parts.append(_rows(rec, window_starts(n, window, train_stride), "train"))
        else:  # time
            cut = int(round(n * (1 - val_frac)))
            parts.append(_rows(rec, window_starts(cut, window, train_stride), "train"))
            parts.append(_rows(rec, window_starts(n - cut, window, window, offset=cut), "val"))
    idx = pd.concat(parts, ignore_index=True)
    idx.insert(0, "fold", test_load)
    idx.attrs.update(dict(train_stride=train_stride, val_mode=val_mode, val_frac=val_frac,
                          val_load=val_load, window=window))
    return idx


def leaky_random_split(
    manifest: pd.DataFrame,
    stride: int = DEFAULT_TRAIN_STRIDE,
    test_frac: float = 0.2,
    seed: int = SEED,
    window: int = WINDOW,
) -> pd.DataFrame:
    """!!! LEAKY !!!  Random window-level split over ALL loads and recordings.

    Windows of the same recording - and, with stride < window, windows that
    share samples - land in both train and test. Use ONLY as a negative
    control to show how much this inflates accuracy versus LOLO."""
    m = manifest.rename(columns={"class": "cls"})
    idx = pd.concat(
        [_rows(r, window_starts(int(r.n_samples), window, stride), "train") for r in m.itertuples(index=False)],
        ignore_index=True,
    )
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(idx), dtype=bool)
    is_test[rng.permutation(len(idx))[: int(round(test_frac * len(idx)))]] = True
    idx.loc[is_test, "split"] = "test"
    idx.insert(0, "fold", "LEAKY_random")
    return idx


FAULT_SIZES = (0.007, 0.014, 0.021)


def loso_fold_id(test_size: float, test_load: int) -> str:
    return f"LOSO_s{int(round(test_size * 1000)):03d}_L{test_load}"


def loso_index(
    manifest: pd.DataFrame,
    test_size: float,
    test_load: int,
    train_stride: int = DEFAULT_TRAIN_STRIDE,
    val_frac: float = DEFAULT_VAL_FRAC,
    window: int = WINDOW,
) -> pd.DataFrame:
    """Unseen-bearing test: leave one fault SIZE *and* one LOAD out (4-class task).

    Each fault type x size is one physical bearing, so holding out a size means
    the test bearings were never heard in training. The load is held out too,
    so every LOLO rule still holds.
      test  = faults of `test_size` at `test_load`  + Normal at `test_load`
      train = faults of the other sizes at the other loads + Normal at the other loads
              (val = last `val_frac` of each training recording, as in LOLO)
      unused = `test_size` at other loads, other sizes at `test_load`
    Normal has only one bearing, so its test file is unseen load, not unseen bearing."""
    m = manifest.rename(columns={"class": "cls"})
    parts = []
    for rec in m.itertuples(index=False):
        n = int(rec.n_samples)
        normal = rec.cls == "Normal"
        held_size = (not normal) and np.isclose(rec.fault_size_in, test_size)
        if rec.load_hp == test_load:
            if normal or held_size:
                parts.append(_rows(rec, window_starts(n, window, window), "test"))
        elif not held_size:
            cut = int(round(n * (1 - val_frac)))
            parts.append(_rows(rec, window_starts(cut, window, train_stride), "train"))
            parts.append(_rows(rec, window_starts(n - cut, window, window, offset=cut), "val"))
    idx = pd.concat(parts, ignore_index=True)
    idx.insert(0, "fold", loso_fold_id(test_size, test_load))
    return idx


# ---------------------------------------------------------------- leakage check
def verify_lolo(idx: pd.DataFrame, n_samples: dict[int, int], window: int = WINDOW) -> None:
    """Raise AssertionError if a LOLO fold breaks any of the project rules."""
    _verify(idx, n_samples, int(idx.fold.iloc[0]), window, all_10=True)


def verify_loso(idx: pd.DataFrame, n_samples: dict[int, int], test_size: float, test_load: int,
                window: int = WINDOW) -> None:
    """LOLO rules + the held-out fault size never appears in train/val."""
    _verify(idx, n_samples, test_load, window, all_10=False)
    fold = idx.fold.iloc[0]
    faults = idx[idx["class"] != "Normal"]
    for s in ("train", "val"):
        sizes = set(faults[faults.split == s].fault_size_in.round(3))
        assert round(test_size, 3) not in sizes, f"{fold}: held-out size in {s}"
    test_sizes = set(faults[faults.split == "test"].fault_size_in.round(3))
    assert test_sizes == {round(test_size, 3)}, f"{fold}: test sizes {test_sizes}"


def _verify(idx: pd.DataFrame, n_samples: dict[int, int], test_load: int, window: int, all_10: bool) -> None:
    fold = idx.fold.iloc[0]
    by = {s: idx[idx.split == s] for s in ("train", "val", "test")}
    for s, d in by.items():
        assert len(d), f"fold {fold}: empty {s} split"

    # 1. no recording in both train(+val) and test
    test_files = set(by["test"].file_id)
    for s in ("train", "val"):
        both = set(by[s].file_id) & test_files
        assert not both, f"fold {fold}: file_id {sorted(both)} in both {s} and test"
    # 2. test = exactly the held-out load; train/val never touch it
    assert set(by["test"].load_hp) == {test_load}, f"fold {fold}: test loads {set(by['test'].load_hp)}"
    for s in ("train", "val"):
        assert test_load not in set(by[s].load_hp), f"fold {fold}: test load in {s}"
    # 3. every window lies inside its recording
    ends = idx.start + window
    assert (idx.start >= 0).all() and (ends <= idx.file_id.map(n_samples)).all(), f"fold {fold}: window out of range"
    # 4. test and val windows never overlap each other
    for s in ("val", "test"):
        for fid, g in by[s].groupby("file_id"):
            st = np.sort(g.start.to_numpy())
            assert (np.diff(st) >= window).all(), f"fold {fold}: overlapping {s} windows in {fid}"
    # 5. train and val share no samples
    for fid, v in by["val"].groupby("file_id"):
        t = by["train"][by["train"].file_id == fid]
        if len(t):
            assert t.start.max() + window <= v.start.min(), f"fold {fold}: train/val samples overlap in {fid}"
    # 6. every class appears in every split
    for s, d in by.items():
        assert d.label.nunique() == len(CLASSES), f"fold {fold}: {s} lacks a class"
        if all_10:
            assert d.label10.nunique() == len(CLASSES10), f"fold {fold}: {s} lacks a 10-class label"


# ------------------------------------------------------------------------ save
def save_split(idx: pd.DataFrame, signals: dict[int, np.ndarray], path: Path) -> None:
    arrays = {}
    for s in ("train", "val", "test"):
        d = idx[idx.split == s]
        if not len(d):
            continue
        arrays[f"X_{s}"] = materialise(d, signals)
        arrays[f"y_{s}"] = d.label.to_numpy(np.int64)
        arrays[f"y10_{s}"] = d.label10.to_numpy(np.int64)
        arrays[f"file_{s}"] = d.file_id.to_numpy(np.int64)
        arrays[f"load_{s}"] = d.load_hp.to_numpy(np.int64)
        arrays[f"start_{s}"] = d.start.to_numpy(np.int64)
    arrays["classes"] = np.array(CLASSES)
    arrays["classes10"] = np.array(CLASSES10)
    np.savez_compressed(path, **arrays)


def fold_path(test_load: int) -> Path:
    return PROCESSED_DIR / f"lolo_fold{test_load}_test-load{test_load}hp.npz"


LEAKY_PATH = PROCESSED_DIR / "LEAKY_random_window_split.npz"
INDEX_PATH = PROCESSED_DIR / "window_index.csv"


def load_fold(test_load: int) -> dict[str, np.ndarray]:
    """Load the saved arrays of one LOLO fold (X_train, y_train, file_train, ...)."""
    with np.load(fold_path(test_load)) as z:
        return {k: z[k] for k in z.files}


def load_split(fold_id: str, normalise: bool = True) -> dict[str, np.ndarray]:
    """Arrays for any fold in window_index.csv (e.g. loso_fold_id(0.014, 2)),
    built on demand from signals_12k.npz. Same keys as load_fold()."""
    idx = load_index(fold_id)
    if idx.empty:
        raise KeyError(fold_id)
    sig = load_signals()
    out = {}
    for s in ("train", "val", "test"):
        d = idx[idx.split == s]
        if len(d):
            out[f"X_{s}"] = materialise(d, sig, normalise=normalise)
            for k, col in (("y", "label"), ("y10", "label10"), ("file", "file_id"), ("load", "load_hp"),
                           ("start", "start")):
                out[f"{k}_{s}"] = d[col].to_numpy(np.int64)
    return out


def build_all(train_stride: int = DEFAULT_TRAIN_STRIDE, val_mode: str = "time",
              val_frac: float = DEFAULT_VAL_FRAC) -> pd.DataFrame:
    man = load_manifest()
    sig = load_signals()
    n_samples = {int(k): int(v) for k, v in zip(man.file_id, man.n_samples)}
    assert all(sig[k].size == n for k, n in n_samples.items()), "signals_12k.npz out of sync with manifest"

    indices = []
    for L in LOADS:
        idx = lolo_index(man, L, train_stride=train_stride, val_mode=val_mode, val_frac=val_frac)
        verify_lolo(idx, n_samples)
        save_split(idx, sig, fold_path(L))
        indices.append(idx)
        print(f"fold {L}: " + ", ".join(f"{s}={int((idx.split == s).sum())}" for s in ("train", "val", "test"))
              + f"  -> {fold_path(L).name}")
    # Unseen-bearing test (no npz: build arrays on demand with load_split()).
    for size in FAULT_SIZES:
        for L in LOADS:
            idx = loso_index(man, size, L, train_stride=train_stride, val_frac=val_frac)
            verify_loso(idx, n_samples, size, L)
            indices.append(idx)
    loso = pd.concat(indices[len(LOADS):], ignore_index=True)
    print(f"LOSO: {len(FAULT_SIZES) * len(LOADS)} folds (size x load), test windows per fold "
          f"{loso[loso.split == 'test'].groupby('fold').size().min()}-"
          f"{loso[loso.split == 'test'].groupby('fold').size().max()}")

    leaky = leaky_random_split(man, stride=train_stride)
    save_split(leaky, sig, LEAKY_PATH)
    indices.append(leaky)
    print(f"LEAKY random split: train={int((leaky.split == 'train').sum())}, "
          f"test={int((leaky.split == 'test').sum())}  -> {LEAKY_PATH.name}")

    all_idx = pd.concat(indices, ignore_index=True)
    all_idx.to_csv(INDEX_PATH, index=False)
    (PROCESSED_DIR / "split_config.txt").write_text(
        f"window={WINDOW}\ntrain_stride={train_stride}\nval_mode={val_mode}\nval_frac={val_frac}\n"
        f"val_load_rule=(test_load+2)%4 (val_mode=load only)\nleaky_seed={SEED}\nleaky_test_frac=0.2\n"
        "normalisation=per-window z-score\n"
    )
    return all_idx


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-stride", type=int, default=DEFAULT_TRAIN_STRIDE)
    ap.add_argument("--val-mode", choices=["time", "load"], default="time")
    ap.add_argument("--val-frac", type=float, default=DEFAULT_VAL_FRAC)
    a = ap.parse_args()
    build_all(a.train_stride, a.val_mode, a.val_frac)
