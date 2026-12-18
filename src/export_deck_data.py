"""Export the real data the presentation deck draws (deck/deck_data.js).

Everything on the deck's charts comes from here, so the slides always match
results/ and the models. Re-run after retraining or re-running the studies.

  audio     1 s of drive-end vibration per class at 1 HP (int16, peak-normalised)
  window    one 2048-sample window per class (z-scored) + envelope of the OR window
  envspec   envelope spectrum (0-600 Hz) and raw spectrum (0-6 kHz) per class at 1 HP
  filters   |frequency response| of the 16 Conv-1 filters of the viz model + their taps
  results   comparison table, per-fold LOSO scores, learning curve, model size, timing
  confusion CNN LOLO 10-class and LOSO (0.021 in held out) 4-class confusion counts
  embed     2-D PCA of features and of CNN GAP outputs for fold LOSO_s021_L1
  envcheck  envelope check counts per fault type x size

Run:  python -I src/export_deck_data.py            (~30 s; trains one small CNN for 'embed')
      python -I src/export_deck_data.py --no-embed (skip the CNN training)
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import hilbert, sosfiltfilt, welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import CLASSES, CLASSES10, ROOT  # noqa: E402
from cnn import BearingCNN  # noqa: E402
from dataset import WINDOW, load_signals, zscore  # noqa: E402
from features import DEFECT_ORDERS  # noqa: E402
from physics_figs import _ENV_SOS, envelope_spectrum  # noqa: E402

FS = 12_000
OUT = ROOT / "deck" / "deck_data.js"
RES = ROOT / "results"
PICK_LOAD, PICK_SIZE = 1, 0.021   # recordings used for sound / window demos (loud, clear faults)


def b64_int16(x: np.ndarray) -> str:
    x = x / (np.abs(x).max() + 1e-12)
    return base64.b64encode((x * 32000).astype("<i2").tobytes()).decode()


def r(a, n=4):
    return np.round(np.asarray(a, dtype=float), n).tolist()


def pick(man: pd.DataFrame, cls: str, size: float) -> pd.Series:
    m = man[(man["class"] == cls) & (man.load_hp == PICK_LOAD)]
    if cls != "Normal":
        m = m[np.isclose(m.fault_size_in, size)]
    return m.iloc[0]


def signals_part(man, sig) -> dict:
    audio, windows, envspec, rawspec, meta = {}, {}, {}, {}, {}
    for c in CLASSES:
        row = pick(man, c, PICK_SIZE)
        x = sig[int(row.file_id)]
        audio[c] = b64_int16(x[:FS])
        start = 4 * WINDOW
        windows[c] = r(zscore(x[start:start + WINDOW]), 3)
        f, a = envelope_spectrum(x)
        m = f <= 600
        envspec[c] = r(a[m] / a[m].max(), 4)
        fw, p = welch(x, fs=FS, nperseg=1024)
        rawspec[c] = r(10 * np.log10(p + 1e-20), 2)
        meta[c] = dict(file_id=int(row.file_id), name=row.cwru_name, rpm=float(row.rpm),
                       load_hp=int(row.load_hp), size_in=float(row.fault_size_in), std_g=float(x.std()))
    f, _ = envelope_spectrum(sig[int(pick(man, 'OR', PICK_SIZE).file_id)])
    # envelope of the OR window (what the baseline features look at)
    x = sig[int(pick(man, "OR", PICK_SIZE).file_id)]
    band = sosfiltfilt(_ENV_SOS, x.astype(np.float64))
    env = np.abs(hilbert(band))[4 * WINDOW:5 * WINDOW]
    sd = x[4 * WINDOW:5 * WINDOW].std()
    return dict(fs=FS, window=WINDOW, audio=audio, windows=windows, meta=meta,
                envspec=dict(f=r(f[f <= 600], 3), a=envspec),
                rawspec=dict(f=r(fw, 1), db=rawspec),
                or_band=r(band[4 * WINDOW:5 * WINDOW] / sd, 3), or_env=r(env / sd, 3),
                defect_orders=DEFECT_ORDERS)


def filters_part() -> dict:
    ck = torch.load(ROOT / "models" / "cnn4_lolo_fold1_viz.pt", map_location="cpu")
    model = BearingCNN(ck["n_classes"])
    model.load_state_dict(ck["state_dict"])
    w = model.block1.conv.weight.detach().numpy()[:, 0, :]
    H = np.abs(np.fft.rfft(w, n=256, axis=1))
    f = np.fft.rfftfreq(256, 1 / FS)
    H = H / H.max(axis=1, keepdims=True)
    order = np.argsort(f[H.argmax(axis=1)])
    return dict(f=r(f, 1), H=[r(H[i], 3) for i in order], taps=[r(w[i], 4) for i in order],
                peak_khz=r(f[H.argmax(axis=1)][order] / 1000, 2))


def results_part() -> dict:
    base = pd.read_csv(RES / "baseline_metrics.csv")
    cnn = pd.read_csv(RES / "cnn_metrics.csv")
    allm = pd.concat([base, cnn], ignore_index=True)
    summary = {}
    for (split, model), g in allm.groupby(["split", "model"]):
        summary.setdefault(split, {})[model] = dict(mean=round(g.macro_f1.mean(), 3), std=round(g.macro_f1.std(ddof=1), 3)
                                                     if len(g) > 1 else 0.0, min=round(g.macro_f1.min(), 3),
                                                     max=round(g.macro_f1.max(), 3), n=int(len(g)))
    loso = allm[allm.split == "LOSO"].copy()
    loso["size"] = loso.fold.str.extract(r"s(\d{3})")[0].map(lambda s: f"0.{s}")
    loso_by = {m: {s: round(g.macro_f1.mean(), 3) for s, g in gm.groupby("size")} for m, gm in loso.groupby("model")}
    loso_folds = {m: {f: round(v, 3) for f, v in zip(g.fold, g.macro_f1)} for m, g in loso.groupby("model")}
    lolo = allm[allm.split == "LOLO"].assign(k=lambda x: x.fold.astype(float))
    lolo_folds = {m: r(g.sort_values("k").macro_f1, 3) for m, g in lolo.groupby("model")}

    lc = pd.read_csv(RES / "study_learning_curve.csv")
    curve = {t: {m: dict(seconds=r(g.groupby("seconds_per_recording").macro_f1.mean().index, 2),
                         mean=r(g.groupby("seconds_per_recording").macro_f1.mean(), 3),
                         std=r(g.groupby("seconds_per_recording").macro_f1.std(), 3))
                 for m, g in gt.groupby("model")} for t, gt in lc.groupby("test")}
    ms = pd.read_csv(RES / "study_model_size.csv")
    size = {t: dict(width=r(g.groupby("width").macro_f1.mean().index, 2),
                    params=[int(v) for v in g.groupby("width").params.first()],
                    mean=r(g.groupby("width").macro_f1.mean(), 3), std=r(g.groupby("width").macro_f1.std(), 3),
                    fit_s=r(g.groupby("width").fit_s.mean(), 1)) for t, g in ms.groupby("test")}
    tm = pd.read_csv(RES / "study_timing.csv")
    timing = [dict(model=t.model, train_s=round(t.train_s, 2), predict_ms=round(t.predict_ms_per_window, 3),
                   feature_ms=round(t.feature_ms_per_window, 3) if t.model != "CNN" else 0.0,
                   single_ms=None if pd.isna(t.single_window_latency_ms) else round(t.single_window_latency_ms, 2))
              for t in tm.itertuples()]
    return dict(summary=summary, loso_by_size=loso_by, loso_folds=loso_folds, lolo_folds=lolo_folds,
                curve=curve, size=size, timing=timing)


def confusion_part() -> dict:
    p = pd.read_csv(RES / "cnn_predictions.csv")
    lolo = p[p.split == "LOLO"]
    C10 = np.zeros((10, 10), int)
    np.add.at(C10, (lolo.label10.astype(int), lolo.pred10.astype(int)), 1)
    out = dict(lolo10=dict(classes=CLASSES10, counts=C10.tolist()))
    for s in ("007", "014", "021"):
        q = p[(p.split == "LOSO") & p.fold.str.contains(f"_s{s}_")]
        C4 = np.zeros((4, 4), int)
        np.add.at(C4, (q.label.astype(int), q.pred.astype(int)), 1)
        out[f"loso_{s}"] = dict(classes=CLASSES, counts=C4.tolist())
    return out


def embed_part() -> dict:
    import physics_figs as pf
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from baseline import FEATURE_NAMES, all_features
    from dataset import load_split, loso_fold_id
    import train_cnn

    fid = loso_fold_id(0.021, 1)
    d = load_split(fid)
    man = pd.read_csv(ROOT / "data" / "manifest.csv")
    size_of = dict(zip(man.file_id, man.fault_size_in))
    feats = all_features().set_index(["file_id", "start"])
    key = lambda s: pd.MultiIndex.from_arrays([d[f"file_{s}"], d[f"start_{s}"]])  # noqa: E731
    Ftr, Fte = feats.loc[key("train"), FEATURE_NAMES].to_numpy(), feats.loc[key("test"), FEATURE_NAMES].to_numpy()
    sc = StandardScaler().fit(Ftr)
    pa = PCA(2).fit(sc.transform(Ftr))
    Za = np.vstack([pa.transform(sc.transform(Ftr)), pa.transform(sc.transform(Fte))])
    model, _ = train_cnn.train(d["X_train"], d["y_train"], d["X_val"], d["y_val"], 4, log=f"embed {fid}")
    Etr, Ete = pf.gap_embedding(model, d["X_train"]), pf.gap_embedding(model, d["X_test"])
    pb = PCA(2).fit(Etr)
    Zb = np.vstack([pb.transform(Etr), pb.transform(Ete)])
    cls = np.r_[d["y_train"], d["y_test"]]
    size = np.array([size_of[int(f)] for f in np.r_[d["file_train"], d["file_test"]]])
    test = np.r_[np.zeros(len(Ftr), bool), np.ones(len(Fte), bool)]
    rng = np.random.default_rng(0)
    keep = np.r_[rng.choice(np.flatnonzero(~test), 700, replace=False), np.flatnonzero(test)]
    _, pred = train_cnn.predict(model, d["X_test"])
    return dict(fold=fid, feat=r(Za[keep], 3), cnn=r(Zb[keep], 3), cls=cls[keep].tolist(),
                size=r(size[keep], 3), test=test[keep].astype(int).tolist(),
                test_pred=pred.tolist(), test_true=d["y_test"].tolist())


def resnet_part() -> dict | None:
    """ResNet comparison (src/train_resnet.py): scores per model and test, early training loss curves."""
    files = sorted(RES.glob("resnet_metrics_*.csv"))
    if not files:
        return None
    res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    allm = pd.concat([pd.read_csv(RES / "baseline_metrics.csv"), pd.read_csv(RES / "cnn_metrics.csv"), res],
                     ignore_index=True)
    order = ["SVM", "RF", "CNN", "ResNet-S", "ResNet-D", "Plain-D"]
    scores = {t: {m: dict(mean=round(g.macro_f1.mean(), 3), min=round(g.macro_f1.min(), 3), max=round(g.macro_f1.max(), 3))
                  for m, g in allm[allm.split == t].groupby("model")} for t in ("LOLO", "LOSO")}
    info = {m: dict(params=int(g.params.iloc[0]), fit_s=round(g[g.split == "LOLO"].fit_s.mean(), 1))
            for m, g in res.groupby("model")}
    info["CNN"] = dict(params=22170, fit_s=18.4)
    curves = {}
    for v, name in (("resnet_d", "ResNet-D"), ("plain_d", "Plain-D"), ("resnet_s", "ResNet-S")):
        h = pd.read_csv(RES / f"resnet_history_{v}.csv")
        h = h[h.run.str.startswith("LOLO")]
        last = h.groupby("run").epoch.max().min()          # only epochs that every fold ran
        g = h[h.epoch <= last].groupby("epoch").train_loss.mean()
        curves[name] = dict(epoch=[int(e) for e in g.index], train_loss=r(g.values, 4))
    return dict(order=order, scores=scores, info=info, curves=curves)


def envcheck_part() -> dict:
    e = pd.read_csv(RES / "envelope_check.csv")
    t = e.pivot_table(index="fault", columns="size_in", values="detected", aggfunc="sum").astype(int)
    return {f: {f"{s:.3f}": int(t.loc[f, s]) for s in t.columns} for f in t.index}


def main() -> None:
    man = pd.read_csv(ROOT / "data" / "manifest.csv")
    sig = load_signals()
    data = dict(signals=signals_part(man, sig), filters=filters_part(), results=results_part(),
                confusion=confusion_part(), envcheck=envcheck_part(), resnet=resnet_part())
    if "--no-embed" not in sys.argv:
        data["embed"] = embed_part()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("// generated by src/export_deck_data.py - do not edit\nwindow.DECK_DATA = "
                   + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
