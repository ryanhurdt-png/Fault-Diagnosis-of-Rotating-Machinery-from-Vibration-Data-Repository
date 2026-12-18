"""File catalogue for the CWRU subset used in MECH 492 / T26, and the
inspection step that turns data/raw/*.mat into:

    data/manifest.csv                  one row per recording
    data/processed/signals_12k.npz     the drive-end signal of every recording,
                                       all at 12 kHz (key = str(file_id))

Run:  python -I src/catalog.py
"""
from __future__ import annotations

import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MANIFEST_PATH = ROOT / "data" / "manifest.csv"
SIGNALS_PATH = PROCESSED_DIR / "signals_12k.npz"

TARGET_FS = 12_000
# Zero-phase 8th-order Butterworth low-pass applied to every recording (0 = off).
LOWPASS_HZ = 5_000
_LOWPASS_SOS = butter(8, LOWPASS_HZ, btype="low", fs=TARGET_FS, output="sos") if LOWPASS_HZ else None
BASE_URL = "https://engineering.case.edu/sites/default/files/{}.mat"

# Approximate motor speed per load, as printed in the CWRU tables.
SITE_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}

# File ids for loads 0, 1, 2, 3 HP. Checked against the CWRU "Normal Baseline
# Data" and "12k Drive End Bearing Fault Data" tables on 2026-11-28; every id
# matched the list in the project brief. Outer race = centred @6:00 only;
# 0.028 in faults deliberately excluded.
FILE_TABLE: dict[tuple[str, float], tuple[int, int, int, int]] = {
    ("Normal", 0.000): (97, 98, 99, 100),
    ("IR", 0.007): (105, 106, 107, 108),
    ("Ball", 0.007): (118, 119, 120, 121),
    ("OR", 0.007): (130, 131, 132, 133),
    ("IR", 0.014): (169, 170, 171, 172),
    ("Ball", 0.014): (185, 186, 187, 188),
    ("OR", 0.014): (197, 198, 199, 200),
    ("IR", 0.021): (209, 210, 211, 212),
    ("Ball", 0.021): (222, 223, 224, 225),
    ("OR", 0.021): (234, 235, 236, 237),
}

CLASSES = ["Normal", "IR", "Ball", "OR"]  # 4-class label order
# 10-class label order: Normal + each (fault type, size)
CLASSES10 = ["Normal"] + [
    f"{c}{int(round(s * 1000)):03d}" for s in (0.007, 0.014, 0.021) for c in ("IR", "Ball", "OR")
]

# The .mat files do not store a sample rate. The 12k drive-end page is 12 kHz
# by definition. The normal-baseline page does not state a rate; it is
# documented in the CWRU literature (e.g. Smith & Randall 2015) as 48 kHz, and
# this is cross-checked below from the recording length (all CWRU recordings
# here are ~5-10 s long; a normal file read at 12 kHz would be ~20-40 s).
DOCUMENTED_FS = {"Normal": 48_000, "IR": 12_000, "Ball": 12_000, "OR": 12_000}

_KNOWN_VAR = re.compile(r"X(\d+)(_DE_time|_FE_time|_BA_time|RPM)")


def cwru_name(cls: str, size: float, load: int) -> str:
    if cls == "Normal":
        return f"Normal_{load}"
    tag = {"IR": "IR", "Ball": "B", "OR": "OR"}[cls]
    pos = "@6" if cls == "OR" else ""
    return f"{tag}{int(round(size * 1000)):03d}{pos}_{load}"


def catalogue() -> pd.DataFrame:
    rows = []
    for (cls, size), ids in FILE_TABLE.items():
        for load, fid in enumerate(ids):
            label10 = "Normal" if cls == "Normal" else f"{cls}{int(round(size * 1000)):03d}"
            rows.append(
                dict(
                    file_id=fid,
                    cwru_name=cwru_name(cls, size, load),
                    **{"class": cls},
                    label=CLASSES.index(cls),
                    label10=CLASSES10.index(label10),
                    class10=label10,
                    fault_size_in=size,
                    load_hp=load,
                )
            )
    return pd.DataFrame(rows).sort_values("file_id").reset_index(drop=True)


def _signal_flags(x: np.ndarray) -> list[str]:
    flags = []
    if not np.all(np.isfinite(x)):
        flags.append(f"{int(np.sum(~np.isfinite(x)))} non-finite samples")
    if np.std(x) == 0:
        flags.append("constant signal")
    peak = np.max(np.abs(x))
    at_peak = np.mean(np.abs(x) >= 0.999 * peak)
    if at_peak > 1e-3:
        flags.append(f"possible clipping ({at_peak:.2%} of samples at |peak|)")
    # longest run of identical consecutive samples (stuck sensor / dropout)
    same = np.diff(x) == 0
    if same.any():
        edges = np.flatnonzero(np.diff(np.r_[0, same.astype(np.int8), 0]))
        longest = int(np.max(edges[1::2] - edges[::2]))
        if longest >= 10:
            flags.append(f"flat run of {longest + 1} identical samples")
    return flags


def inspect_file(rec: pd.Series):
    """Load one .mat, choose the DE channel, read rpm, resample to 12 kHz.

    Returns (manifest fields, DE signal at 12 kHz, foreign DE arrays found in
    the file keyed by variable name, DE signal as stored in the file)."""
    fid = int(rec.file_id)
    path = RAW_DIR / f"{fid}.mat"
    mat = loadmat(path)
    variables = sorted(k for k in mat if not k.startswith("__"))
    prefix = f"X{fid:03d}"
    notes: list[str] = []

    # --- drive-end variable -------------------------------------------------
    expected = f"{prefix}_DE_time"
    if expected in mat:
        de_var = expected
    else:
        cands = [k for k in variables if k.endswith("_DE_time")]
        if len(cands) != 1:
            raise ValueError(f"{fid}.mat: no unambiguous DE variable in {variables}")
        de_var = cands[0]
        notes.append(f"expected {expected} missing; used {de_var}")

    foreign = {}
    other_ids = sorted(
        {m.group(1) for k in variables if (m := _KNOWN_VAR.fullmatch(k)) and int(m.group(1)) != fid}
    )
    if other_ids:
        names = [k for k in variables if (m := _KNOWN_VAR.fullmatch(k)) and int(m.group(1)) != fid]
        notes.append(f"contains variables of other record(s) {names}; ignored")
        foreign = {k: np.asarray(mat[k], dtype=np.float64).ravel() for k in names if k.endswith("_DE_time")}
    unknown = [k for k in variables if not _KNOWN_VAR.fullmatch(k)]
    if unknown:
        notes.append(f"unrecognised variable(s) {unknown}; ignored")

    x = np.asarray(mat[de_var], dtype=np.float64).ravel()
    x_raw = x
    n_orig = x.size
    notes += _signal_flags(x)

    # --- rpm ------------------------------------------------------------------
    rpm_var = f"{prefix}RPM"
    rpm_vars = [k for k in variables if k.endswith("RPM")]
    if rpm_var in mat:
        rpm, rpm_source = float(np.ravel(mat[rpm_var])[0]), "file"
    elif len(rpm_vars) == 1 and de_var != expected:
        rpm, rpm_source = float(np.ravel(mat[rpm_vars[0]])[0]), f"file ({rpm_vars[0]})"
    else:
        rpm, rpm_source = float(SITE_RPM[int(rec.load_hp)]), "website"
        notes.append("no RPM variable in file; used website rpm")
    site = SITE_RPM[int(rec.load_hp)]
    if abs(rpm - site) / site > 0.02:
        notes.append(f"file rpm {rpm:g} differs from website {site} by >2%")

    # --- sample rate ------------------------------------------------------------
    fs0 = DOCUMENTED_FS[rec["class"]]
    dur = n_orig / fs0
    if not 4.0 <= dur <= 12.0:
        notes.append(
            f"duration {dur:.1f} s at documented {fs0} Hz is atypical "
            f"({n_orig / 12_000:.1f} s @12k, {n_orig / 48_000:.1f} s @48k)"
        )
    resampled = fs0 != TARGET_FS
    if resampled:
        g = gcd(TARGET_FS, fs0)
        x = resample_poly(x, TARGET_FS // g, fs0 // g)  # polyphase FIR anti-alias
        notes.append(f"resampled {fs0} -> {TARGET_FS} Hz (scipy resample_poly)")

    # Same low-pass on EVERY recording: removes the 5.5-6 kHz band where the
    # 12 kHz recorder's anti-alias roll-off differs from the resampled Normal data.
    if LOWPASS_HZ:
        x = sosfiltfilt(_LOWPASS_SOS, x)

    fields = dict(
        rpm=rpm,
        rpm_source=rpm_source,
        sample_rate_hz=TARGET_FS,
        original_sample_rate_hz=fs0,
        resampled=resampled,
        lowpass_hz=LOWPASS_HZ,
        de_variable=de_var,
        n_samples=x.size,
        n_samples_original=n_orig,
        duration_s=round(n_orig / fs0, 3),
        de_mean=float(np.mean(x)),
        de_std=float(np.std(x)),
        variables=";".join(variables),
        notes="",  # filled in by build_manifest
        _notes=notes,
    )
    return fields, x, foreign, x_raw


def build_manifest() -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cat = catalogue()
    missing = [f for f in cat.file_id if not (RAW_DIR / f"{f}.mat").exists()]
    if missing:
        sys.exit(f"Missing raw files {missing}: run python -I src/download.py first.")

    fields, signals, foreign_all = {}, {}, {}
    raw_de = {}
    for _, rec in cat.iterrows():
        f, x, foreign, x_raw = inspect_file(rec)
        fields[rec.file_id] = f
        signals[rec.file_id] = x
        foreign_all[rec.file_id] = foreign
        raw_de[rec.file_id] = x_raw

    # Foreign DE arrays: is this a duplicate of another file we already use?
    for fid, foreign in foreign_all.items():
        for name, arr in foreign.items():
            other = int(_KNOWN_VAR.fullmatch(name).group(1))
            if other in raw_de:
                ref = raw_de[other]
                same = arr.size == ref.size and np.array_equal(arr, ref)
                verdict = f"identical to {other}.mat" if same else f"NOT identical to {other}.mat ({arr.size} vs {ref.size} samples)"
            else:
                verdict = f"record {other} not in our file set"
            fields[fid]["_notes"].append(f"{name}: {verdict}")

    # Duplicate-recording check across files we use
    keys = {fid: (x.size, round(float(x[:1000].sum()), 6)) for fid, x in raw_de.items()}
    for a in raw_de:
        for b in raw_de:
            if a < b and keys[a] == keys[b] and np.array_equal(raw_de[a], raw_de[b]):
                fields[a]["_notes"].append(f"DE signal identical to {b}.mat")
                fields[b]["_notes"].append(f"DE signal identical to {a}.mat")

    for f in fields.values():
        f["notes"] = " | ".join(f.pop("_notes"))
    man = cat.merge(pd.DataFrame.from_dict(fields, orient="index"), left_on="file_id", right_index=True)
    man.to_csv(MANIFEST_PATH, index=False)
    np.savez(SIGNALS_PATH, **{str(k): v.astype(np.float32) for k, v in signals.items()})
    return man


if __name__ == "__main__":
    man = build_manifest()
    with pd.option_context("display.width", 200, "display.max_colwidth", 120, "display.max_rows", 100):
        print(man[["file_id", "cwru_name", "class", "fault_size_in", "load_hp", "rpm", "rpm_source",
                   "original_sample_rate_hz", "de_variable", "n_samples_original", "n_samples", "duration_s"]])
        print("\nFiles with notes:")
        for r in man[man.notes != ""].itertuples():
            print(f"  {r.file_id:>4} {r.cwru_name:<12} variables=[{r.variables}]\n        {r.notes}")
    print(f"\nWrote {MANIFEST_PATH.relative_to(ROOT)} and {SIGNALS_PATH.relative_to(ROOT)}")
