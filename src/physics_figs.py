"""Physics check and model interpretation (PROJECT_PLAN.md, T6-T8).

  envelope  T6  Envelope spectra (2-5 kHz band) of one recording per class at 1 HP,
                with shaft speed and the theoretical defect frequencies marked.
                Plus a check over ALL 36 fault recordings: is the strongest envelope
                peak at the defect frequency of the labelled fault type?
                -> figures/physics_envelope_spectra.png, results/envelope_check.csv
  filters   T7  Frequency response of the 16 learned Conv-1 filters (viz model)
                next to the average spectrum of each class.
                -> figures/cnn_conv1_filters.png
  embed     T8  Why unseen bearings fail: 2-D PCA of (a) the hand-crafted features
                and (b) the CNN's 64 GAP outputs for the unseen-0.021-in fold.
                -> figures/why_loso_fails.png
  all       everything

Run:  python -I src/physics_figs.py all
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.signal import butter, hilbert, sosfiltfilt, welch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cnn  # noqa: E402
from baseline import FEATURE_NAMES, all_features  # noqa: E402
from catalog import CLASSES, ROOT  # noqa: E402
from cnn import BearingCNN  # noqa: E402
from dataset import load_fold, load_signals, load_split, loso_fold_id  # noqa: E402
from features import DEFECT_ORDERS  # noqa: E402

FS = 12_000
FIGS, RESULTS = ROOT / "figures", ROOT / "results"
CLASS_COLOR = dict(zip(CLASSES, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
DEFECT_OF = {"IR": "BPFI", "Ball": "BSF", "OR": "BPFO"}  # BSF here = CWRU factor 4.7135 = 2 x ball spin
DEFECT_LABEL = {"BPFI": "BPFI", "BPFO": "BPFO", "BSF": "2·BSF"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False})
_ENV_SOS = butter(4, (2000, 5000), btype="band", fs=FS, output="sos")


# ------------------------------------------------------------ T6: envelope
def envelope_spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Band-pass 2-5 kHz (resonance band), Hilbert envelope, Welch spectrum (0.73 Hz bins)."""
    env = np.abs(hilbert(sosfiltfilt(_ENV_SOS, x.astype(np.float64))))
    f, p = welch(env - env.mean(), fs=FS, nperseg=16_384)
    return f, np.sqrt(p)


def peak_db(f, a, target, floor) -> float:
    band = (f >= target * 0.98) & (f <= target * 1.02)
    return 20 * np.log10(a[band].max() / floor)


def envelope_check(man: pd.DataFrame, sig: dict) -> pd.DataFrame:
    rows = []
    for _, r in man[man["class"] != "Normal"].iterrows():
        f, a = envelope_spectrum(sig[int(r.file_id)])
        fr = r.rpm / 60
        floor = np.median(a[(f >= 10) & (f <= 600)])
        snr = {k: peak_db(f, a, o * fr, floor) for k, o in DEFECT_ORDERS.items()}
        expected = DEFECT_OF[r["class"]]
        rows.append(dict(file_id=int(r.file_id), cwru_name=r.cwru_name, fault=r["class"], size_in=r.fault_size_in,
                         load_hp=r.load_hp, expected=expected, **{f"snr_db_{k}": round(v, 1) for k, v in snr.items()},
                         strongest=max(snr, key=snr.get),
                         detected=bool(max(snr, key=snr.get) == expected and snr[expected] >= 6)))
    return pd.DataFrame(rows)


def fig_envelope() -> None:
    man = pd.read_csv(ROOT / "data" / "manifest.csv")
    sig = load_signals()
    chk = envelope_check(man, sig)
    chk.to_csv(RESULTS / "envelope_check.csv", index=False)
    print("Envelope check: strongest peak at the labelled fault's defect frequency (>= 6 dB)")
    print(chk.pivot_table(index="fault", columns="size_in", values="detected", aggfunc="sum").astype(int)
          .astype(str).add(" / 4").to_string())

    picks = [man[(man["class"] == c) & (man.load_hp == 1) & (man.fault_size_in.isin([0.0, 0.007]))].iloc[0]
             for c in CLASSES]
    fig, axes = plt.subplots(len(picks), 1, figsize=(9, 8.2), sharex=True)
    for ax, r in zip(axes, picks):
        f, a = envelope_spectrum(sig[int(r.file_id)])
        fr = r.rpm / 60
        m = f <= 600
        ax.plot(f[m], a[m] / a[m].max(), color=CLASS_COLOR[r["class"]], lw=1)
        ax.axvline(fr, color=INK2, lw=0.8, ls=":")
        ax.text(fr, 1.02, "$f_r$", ha="center", va="bottom", fontsize=8, color=INK2)
        for k, order in DEFECT_ORDERS.items():
            cls = {v: c for c, v in DEFECT_OF.items()}[k]
            for h in (1, 2, 3):
                ax.axvline(h * order * fr, color=CLASS_COLOR[cls], lw=1.2 if h == 1 else 0.7, ls="--",
                           alpha=0.9 if h == 1 else 0.5)
            ax.text(order * fr, 1.16 if k == "BSF" else 1.02, DEFECT_LABEL[k], ha="center", va="bottom",
                    fontsize=8, color=CLASS_COLOR[cls], fontweight="bold")   # 2·BSF raised: avoids overlap
        size = "" if r["class"] == "Normal" else f" {r.fault_size_in:.3f} in"
        row = chk[chk.file_id == r.file_id]
        verdict = "" if row.empty else ("  →  peak at expected frequency" if row.detected.item()
                                        else f"  →  strongest peak at {DEFECT_LABEL[row.strongest.item()]}, not expected")
        ax.set_title(f"{r['class']}{size}: file {r.file_id}, {r.load_hp} HP, {r.rpm:.0f} rpm{verdict}",
                     loc="left", pad=14)
        ax.set_ylim(0, 1.3)
        ax.set_yticks([0, 0.5, 1])
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[-1].set_xlabel("envelope frequency (Hz)")
    fig.supylabel("envelope amplitude (normalised)", color=INK2, fontsize=9)
    fig.suptitle("Envelope spectra (2–5 kHz band): dashed lines = theoretical defect frequency and harmonics",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "physics_envelope_spectra.png", dpi=150)
    plt.close(fig)
    print("wrote figures/physics_envelope_spectra.png, results/envelope_check.csv")


# --------------------------------------------------------- T7: conv-1 filters
def fig_filters() -> None:
    ck = torch.load(ROOT / "models" / "cnn4_lolo_fold1_viz.pt", map_location="cpu")
    model = BearingCNN(ck["n_classes"])
    model.load_state_dict(ck["state_dict"])
    w = model.block1.conv.weight.detach().numpy()[:, 0, :]          # (16 filters, 64 taps)
    H = np.abs(np.fft.rfft(w, n=1024, axis=1))                       # frequency response
    f = np.fft.rfftfreq(1024, 1 / FS)
    H = H / H.max(axis=1, keepdims=True)
    order = np.argsort(f[H.argmax(axis=1)])                          # sort filters by peak frequency

    d = load_fold(1)
    X, y = d["X_train"], d["y_train"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1]))
    im = a1.imshow(H[order], aspect="auto", origin="lower", cmap="magma", extent=(0, FS / 2000, -0.5, 15.5))
    a1.set_ylabel("Conv-1 filter (sorted by peak)")
    a1.set_title("What the 16 first-layer filters respond to (|frequency response|, each filter scaled to 1)",
                 loc="left")
    fig.colorbar(im, ax=a1, fraction=0.03, pad=0.01)
    for c, name in enumerate(CLASSES):
        fw, p = welch(X[y == c], fs=FS, nperseg=512, axis=1)
        a2.plot(fw / 1000, 10 * np.log10(p.mean(axis=0)), color=CLASS_COLOR[name], lw=1.5, label=name)
    a2.set_xlabel("frequency (kHz)")
    a2.set_ylabel("power (dB, z-scored windows)")
    a2.set_title("Average input spectrum per class (training windows, fold 1)", loc="left")
    a2.grid(color=GRID, lw=0.6)
    a2.legend(ncol=4, loc="lower left")
    a2.axvline(5, color=INK2, ls=":", lw=0.8)
    a2.text(5.05, a2.get_ylim()[1], "5 kHz low-pass", va="top", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(FIGS / "cnn_conv1_filters.png", dpi=150)
    plt.close(fig)
    peaks = np.sort(f[H.argmax(axis=1)]) / 1000
    print("Conv-1 filter peak frequencies (kHz):", np.round(peaks, 2).tolist())
    print("wrote figures/cnn_conv1_filters.png")


# ----------------------------------------------------- T8: why LOSO fails
def gap_embedding(model: BearingCNN, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = []
        for i in range(0, len(X), 512):
            h = torch.from_numpy(X[i:i + 512]).unsqueeze(1)
            h = model.block4(model.block3(model.block2(model.block1(h))))
            out.append(model.gap(h).squeeze(-1))
    return torch.cat(out).numpy()


def scatter(ax, Z, cls, size, test_size, title):
    for c, name in enumerate(CLASSES):
        for s, marker in ((0.0, "o"), (0.007, "o"), (0.014, "s"), (0.021, "^")):
            m = (cls == c) & np.isclose(size, s)
            if not m.any():
                continue
            held = np.isclose(s, test_size)
            ax.scatter(Z[m, 0], Z[m, 1], s=34 if held else 12, marker="X" if held else marker,
                       c=CLASS_COLOR[name], edgecolors=INK if held else "none", linewidths=0.5,
                       alpha=0.95 if held else 0.45, zorder=3 if held else 2)
    ax.set_title(title, loc="left")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.grid(color=GRID, lw=0.6)


def fig_embed() -> None:
    size_s, load_s = 0.021, 1
    fid = loso_fold_id(size_s, load_s)
    d = load_split(fid)
    man = pd.read_csv(ROOT / "data" / "manifest.csv")
    size_of = dict(zip(man.file_id, man.fault_size_in))

    # (a) hand-crafted features, PCA fitted on the training windows of this fold
    feats = all_features().set_index(["file_id", "start"])
    key = lambda s: pd.MultiIndex.from_arrays([d[f"file_{s}"], d[f"start_{s}"]])  # noqa: E731
    Ftr, Fte = feats.loc[key("train"), FEATURE_NAMES].to_numpy(), feats.loc[key("test"), FEATURE_NAMES].to_numpy()
    sc = StandardScaler().fit(Ftr)
    pa = PCA(2).fit(sc.transform(Ftr))
    Za = np.vstack([pa.transform(sc.transform(Ftr)), pa.transform(sc.transform(Fte))])

    # (b) CNN GAP embedding (same fold, same seed as the main run)
    model, _ = train_cnn.train(d["X_train"], d["y_train"], d["X_val"], d["y_val"], 4, log=f"embed {fid}")
    Etr, Ete = gap_embedding(model, d["X_train"]), gap_embedding(model, d["X_test"])
    pb = PCA(2).fit(Etr)
    Zb = np.vstack([pb.transform(Etr), pb.transform(Ete)])

    cls = np.r_[d["y_train"], d["y_test"]]
    size = np.array([size_of[int(f)] for f in np.r_[d["file_train"], d["file_test"]]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    scatter(axes[0], Za, cls, size, size_s, "(a) Hand-crafted features (27 → PCA 2-D)")
    scatter(axes[1], Zb, cls, size, size_s, "(b) CNN global-average-pool output (64 → PCA 2-D)")
    # legend: colour = fault type, marker = fault size; X = held-out (never trained on)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", color=CLASS_COLOR[c], label=c) for c in CLASSES]
    h += [Line2D([], [], ls="", marker="o", color=INK2, label="0.007 in (train)"),
          Line2D([], [], ls="", marker="s", color=INK2, label="0.014 in (train)"),
          Line2D([], [], ls="", marker="X", color=INK2, markeredgecolor=INK, label="0.021 in (unseen test)")]
    fig.legend(handles=h, ncol=7, loc="lower center", frameon=False)
    fig.suptitle(f"Why unseen bearings fail: fold {fid} (test = 0.021 in faults at {load_s} HP)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGS / "why_loso_fails.png", dpi=150)
    plt.close(fig)

    # how far is each unseen-bearing cluster from each training type's centre? (CNN space)
    cent = {CLASSES[c]: Etr[d["y_train"] == c].mean(0) for c in range(4)}
    print("CNN embedding: nearest training-type centre for each unseen 0.021 in fault type")
    for c in range(1, 4):
        mu = Ete[d["y_test"] == c].mean(0)
        dist = {k: float(np.linalg.norm(mu - v)) for k, v in cent.items()}
        print(f"  {CLASSES[c]:<5} -> nearest {min(dist, key=dist.get):<6} "
              + "  ".join(f"{k} {v:.2f}" for k, v in dist.items()))
    print("wrote figures/why_loso_fails.png")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (["envelope", "filters", "embed"] if which == "all" else [which]):
        print(f"\n===== {name} =====")
        globals()[f"fig_{name}"]()
