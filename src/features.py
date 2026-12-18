"""Hand-crafted features for one 2048-sample window (12 kHz, low-passed, in g).

Use RAW windows (dataset.materialise(..., normalise=False)): several features
(RMS, peak) measure loudness, which z-scoring would erase.

Three groups, 27 features:
  time (10)      log RMS, log peak, log peak-to-peak, crest, kurtosis, skewness,
                 impulse, shape, clearance factors, zero-crossing rate
  spectrum (11)  share of energy in ten 500 Hz bands from 0-5 kHz (log),
                 spectral centroid
  envelope (6)   envelope-spectrum peak at the bearing defect frequencies
                 BPFI, BPFO, BSF (1x and 2x), relative to the envelope floor.
                 Uses each recording's rpm (shaft speed would be known from a
                 tachometer in practice). 2-5 kHz band-pass before the envelope.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import kurtosis, skew

FS = 12_000
# Drive-end bearing SKF 6205-2RS JEM: defect frequency / shaft frequency
# (CWRU "Bearing Information" page, checked 2026-11-29).
DEFECT_ORDERS = {"BPFI": 5.4152, "BPFO": 3.5848, "BSF": 4.7135}
BANDS_HZ = [(lo, lo + 500) for lo in range(0, 5000, 500)]
ENV_BAND_HZ = (2000, 5000)
ENV_NFFT = 16_384  # zero-padded: 0.73 Hz bins
_ENV_SOS = butter(4, ENV_BAND_HZ, btype="band", fs=FS, output="sos")

FEATURE_NAMES = (
    ["log_rms", "log_peak", "log_p2p", "crest", "kurtosis", "skewness",
     "impulse", "shape", "clearance", "zero_cross_rate"]
    + [f"band_{lo // 100:02d}-{hi // 100:02d}" for lo, hi in BANDS_HZ]  # e.g. band_05-10 = 0.5-1 kHz
    + ["spec_centroid_khz"]
    + [f"env_{k}_{h}x" for k in DEFECT_ORDERS for h in (1, 2)]
)


def time_features(X: np.ndarray) -> np.ndarray:
    x = X.astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    a = np.abs(x)
    rms = np.sqrt(np.mean(x ** 2, axis=1))
    peak = a.max(axis=1)
    p2p = x.max(axis=1) - x.min(axis=1)
    mean_abs = a.mean(axis=1)
    zcr = np.mean(np.diff(np.signbit(x).astype(np.int8), axis=1) != 0, axis=1)
    return np.column_stack([
        np.log10(rms), np.log10(peak), np.log10(p2p),
        peak / rms, kurtosis(x, axis=1, fisher=False), skew(x, axis=1),
        peak / mean_abs, rms / mean_abs, peak / np.mean(np.sqrt(a), axis=1) ** 2,
        zcr,
    ])


def spectral_features(X: np.ndarray) -> np.ndarray:
    x = X.astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    P = np.abs(np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)) ** 2
    f = np.fft.rfftfreq(x.shape[1], 1 / FS)
    in_range = f < 5000
    total = P[:, in_range].sum(axis=1)
    bands = [P[:, (f >= lo) & (f < hi)].sum(axis=1) / total for lo, hi in BANDS_HZ]
    centroid = (P[:, in_range] * f[in_range]).sum(axis=1) / total / 1000
    return np.column_stack([np.log10(np.column_stack(bands) + 1e-12), centroid])


def envelope_features(X: np.ndarray, rpm: np.ndarray) -> np.ndarray:
    x = sosfiltfilt(_ENV_SOS, X.astype(np.float64), axis=1)
    env = np.abs(hilbert(x, axis=1))
    env -= env.mean(axis=1, keepdims=True)
    E = np.abs(np.fft.rfft(env * np.hanning(env.shape[1]), n=ENV_NFFT, axis=1))
    f = np.fft.rfftfreq(ENV_NFFT, 1 / FS)
    floor_band = (f >= 10) & (f <= 500)
    floor = np.median(E[:, floor_band], axis=1)
    fr = rpm / 60.0
    out = []
    for order in DEFECT_ORDERS.values():
        for h in (1, 2):
            target = h * order * fr  # per window
            lo, hi = target * 0.98, target * 1.02
            mask = (f[None, :] >= lo[:, None]) & (f[None, :] <= hi[:, None])
            out.append(np.log10(np.where(mask, E, 0).max(axis=1) / floor))
    return np.column_stack(out)


def window_features(X: np.ndarray, rpm: np.ndarray, chunk: int = 512) -> np.ndarray:
    """(n, 2048) raw windows + per-window rpm -> (n, 27) feature matrix."""
    parts = []
    for i in range(0, len(X), chunk):
        xb, rb = X[i:i + chunk], np.asarray(rpm[i:i + chunk], dtype=np.float64)
        parts.append(np.hstack([time_features(xb), spectral_features(xb), envelope_features(xb, rb)]))
    F = np.vstack(parts)
    assert F.shape[1] == len(FEATURE_NAMES)
    return F
