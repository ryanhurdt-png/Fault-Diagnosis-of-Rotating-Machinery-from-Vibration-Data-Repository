"""Export CNN activations for the 3D visualisation (viz/index.html).

1. Load the 4-class viz checkpoint (models/cnn4_lolo_fold1_viz.pt, made by
   train_cnn.py). If it does not exist, use the randomly initialised model and
   mark the data "trained": false (the page then shows an ILLUSTRATIVE banner).
2. From the LOLO test fold, pick one correctly classified window per class
   (the most confident one). Untrained: the first test window per class.
3. Run each window through the model with forward hooks and record every
   layer's output, plus the softmax probabilities.
4. Normalise to 0-255 per layer (shared across the 4 examples, so a strong
   response looks brighter than a weak one), cap strips at 128 cells for
   display, and write
      viz/activations.json   (plain data)
      viz/activations.js     (same data as `window.VIZ_DATA = ...`, so the page
                              works when opened by double-click, no server)

Re-run after training to replace placeholder data:  python -I src/export_viz_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import ROOT  # noqa: E402
from cnn import BearingCNN, layer_shapes  # noqa: E402
from dataset import load_fold  # noqa: E402

CHECKPOINT = ROOT / "models" / "cnn4_lolo_fold1_viz.pt"
VIZ_DIR = ROOT / "viz"
CLASS_NAMES = ["Normal", "Inner race", "Ball", "Outer race"]  # same order as catalog.CLASSES
DEFAULT_TEST_LOAD = 1
MAX_CELLS = 128      # max cells per strip shown on screen
INPUT_POINTS = 512   # points in the input waveform ribbon

# Layers drawn as strip stacks, in order. Conv = output after conv+BN+ReLU.
SHOWN = [("block1.relu", "Conv 1", "conv"), ("block1.pool", "Pool 1", "pool"),
         ("block2.relu", "Conv 2", "conv"), ("block2.pool", "Pool 2", "pool"),
         ("block3.relu", "Conv 3", "conv"), ("block3.pool", "Pool 3", "pool"),
         ("block4.relu", "Conv 4", "conv"), ("block4.pool", "Pool 4", "pool")]


def load_model() -> tuple[BearingCNN, dict]:
    if CHECKPOINT.exists():
        ck = torch.load(CHECKPOINT, map_location="cpu")
        model = BearingCNN(ck["n_classes"])
        model.load_state_dict(ck["state_dict"])
        meta = dict(trained=True, checkpoint=CHECKPOINT.name, test_load_hp=int(ck["test_load_hp"]),
                    test_macro_f1=round(float(ck.get("test_macro_f1", float("nan"))), 4))
    else:
        torch.manual_seed(0)
        model = BearingCNN(4)
        meta = dict(trained=False, checkpoint=None, test_load_hp=DEFAULT_TEST_LOAD, test_macro_f1=None)
    model.eval()
    return model, meta


def run_with_hooks(model: BearingCNN, X: np.ndarray) -> tuple[dict, np.ndarray]:
    """Forward pass that records the output of every named layer."""
    acts = {}
    hooks = [m.register_forward_hook(lambda m, i, o, n=name: acts.__setitem__(n, o.detach().numpy()))
             for name, m in model.named_modules() if name]
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()
    for h in hooks:
        h.remove()
    return acts, probs


def pick_windows(model: BearingCNN, d: dict, trained: bool) -> list[int]:
    _, probs = run_with_hooks(model, d["X_test"])
    picks = []
    for c in range(len(CLASS_NAMES)):
        idx = np.flatnonzero(d["y_test"] == c)
        if trained:
            ok = idx[probs[idx].argmax(1) == c]
            if len(ok) == 0:
                sys.exit(f"No correctly classified test window for class {CLASS_NAMES[c]}")
            idx = ok[np.argsort(-probs[ok, c])]
        picks.append(int(idx[0]))
    return picks


def shrink(a: np.ndarray, n: int) -> np.ndarray:
    """(channels, length) -> (channels, <=n) by max over equal groups."""
    L = a.shape[-1]
    if L <= n:
        return a
    g = L // n
    return a[..., : n * g].reshape(*a.shape[:-1], n, g).max(-1)


def waveform(x: np.ndarray, n: int = INPUT_POINTS) -> list[float]:
    """Peak-preserving decimation: keep the sample with the largest |value| per group."""
    g = len(x) // n
    groups = x[: n * g].reshape(n, g)
    w = groups[np.arange(n), np.abs(groups).argmax(1)]
    return np.round(w / np.abs(w).max(), 3).tolist()


def main() -> None:
    model, meta = load_model()
    d = load_fold(meta["test_load_hp"])
    picks = pick_windows(model, d, meta["trained"])
    X = d["X_test"][picks]
    acts, probs = run_with_hooks(model, X)

    shapes = dict(layer_shapes(model))
    print("Output shape after every layer:")
    for name, shape in shapes.items():
        print(f"  {name:<14} {' x '.join(map(str, shape))}")

    conv1 = model.block1.conv
    layers = [dict(id="input", name="Input", type="input", shape=list(shapes["input"]))]
    for lid, name, kind in SHOWN:
        a = acts[lid]  # (4 examples, channels, length)
        scale = float(np.percentile(a, 99.5)) or 1.0
        q = np.clip(np.round(255 * shrink(a, MAX_CELLS) / scale), 0, 255).astype(int)
        layers.append(dict(id=lid, name=name, type=kind, shape=list(shapes[lid]), display_len=int(q.shape[-1]),
                           values=[q[e].ravel().tolist() for e in range(len(picks))]))
    gap = acts["gap"].squeeze(-1)                       # (4, 64)
    W = model.fc.weight.detach().numpy()                # (4 classes, 64)
    contrib = W[None, :, :] * gap[:, None, :]           # (example, class, 64): what each cube adds to each vote
    layers.append(dict(id="gap", name="Global avg pool", type="gap", shape=list(shapes["gap"][:1]),
                       values=[np.round(gap[e] / gap.max(), 3).tolist() for e in range(len(picks))]))
    layers.append(dict(id="fc", name="Output", type="dense", shape=list(shapes["fc"]),
                       contrib=[np.round(contrib[e] / np.abs(contrib).max(), 3).tolist() for e in range(len(picks))]))

    data = dict(
        **meta,
        classes=CLASS_NAMES, fs=12000, window=int(X.shape[1]),
        conv1=dict(kernel=conv1.kernel_size[0], stride=conv1.stride[0], padding=conv1.padding[0]),
        all_shapes={k: list(v) for k, v in shapes.items()},
        layers=layers,
        examples=[dict(label=CLASS_NAMES[c], file_id=int(d["file_test"][i]), start=int(d["start_test"][i]),
                       probs=np.round(probs[c], 4).tolist(), pred=int(probs[c].argmax()),
                       input=waveform(X[c]))
                  for c, i in enumerate(picks)],
    )
    VIZ_DIR.mkdir(exist_ok=True)
    text = json.dumps(data, separators=(",", ":"))
    (VIZ_DIR / "activations.json").write_text(text)
    (VIZ_DIR / "activations.js").write_text("// generated by src/export_viz_data.py\nwindow.VIZ_DATA = " + text + ";\n")
    kb = len(text) / 1024
    print(f"\n{'REAL (trained)' if meta['trained'] else 'PLACEHOLDER (untrained)'} data, "
          f"test load {meta['test_load_hp']} HP, picks {[int(d['file_test'][i]) for i in picks]}")
    for e in data["examples"]:
        print(f"  {e['label']:<11} file {e['file_id']} start {e['start']:>6}: predicted "
              f"{CLASS_NAMES[e['pred']]} ({max(e['probs']):.2f})")
    print(f"wrote viz/activations.json and viz/activations.js ({kb:.0f} KB each)")


if __name__ == "__main__":
    main()
