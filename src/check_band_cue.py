"""Does the 5.5-6 kHz band still give Normal away?

The 12 kHz recorder rolls off above ~5.5 kHz; the resampled Normal data does
not. This prints, per class, the power in 5.5-6 kHz relative to 0.5-5 kHz
(dB, median over recordings) for the raw signals and for the processed
(low-passed) ones. After filtering, Normal should no longer stand out.

Run:  python -I src/check_band_cue.py
"""
import sys
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly, welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import CLASSES, RAW_DIR, TARGET_FS  # noqa: E402
from dataset import load_manifest, load_signals  # noqa: E402


def band_db(x: np.ndarray, fs: int = TARGET_FS) -> float:
    f, p = welch(x, fs=fs, nperseg=2048)
    hi = p[(f >= 5500) & (f <= 6000)].sum()
    lo = p[(f >= 500) & (f <= 5000)].sum()
    return 10 * np.log10(hi / lo)


def main() -> None:
    man = load_manifest()
    sig = load_signals()
    res = {c: {"raw": [], "processed": []} for c in CLASSES}
    for _, r in man.iterrows():
        x = np.ravel(loadmat(RAW_DIR / f"{r.file_id}.mat")[r.de_variable]).astype(np.float64)
        fs0 = int(r.original_sample_rate_hz)
        if fs0 != TARGET_FS:
            g = gcd(TARGET_FS, fs0)
            x = resample_poly(x, TARGET_FS // g, fs0 // g)
        c = r["class"]
        res[c]["raw"].append(band_db(x))
        res[c]["processed"].append(band_db(sig[int(r.file_id)]))
    print("5.5-6 kHz power relative to 0.5-5 kHz (dB, median [min, max] over recordings)")
    print(f"{'class':<8}{'before filter':>26}{'after filter':>26}")
    for c in CLASSES:
        cells = []
        for k in ("raw", "processed"):
            v = np.array(res[c][k])
            cells.append(f"{np.median(v):7.1f} [{v.min():6.1f},{v.max():6.1f}]")
        print(f"{c:<8}{cells[0]:>26}{cells[1]:>26}")


if __name__ == "__main__":
    main()
