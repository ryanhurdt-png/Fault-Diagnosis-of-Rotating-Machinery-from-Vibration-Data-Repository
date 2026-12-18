"""Download the 40 CWRU .mat files listed in catalog.FILE_TABLE into data/raw.

Skips files that already exist. Run:  python -I src/download.py
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog import BASE_URL, RAW_DIR, catalogue  # noqa: E402


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for fid in catalogue().file_id:
        out = RAW_DIR / f"{fid}.mat"
        if out.exists():
            continue
        try:
            urllib.request.urlretrieve(BASE_URL.format(fid), out)
            if out.read_bytes()[:10] != b"MATLAB 5.0":
                out.unlink()
                raise ValueError("response is not a MATLAB 5.0 .mat file")
            print(f"downloaded {fid}.mat")
        except Exception as e:  # noqa: BLE001
            failed.append((fid, e))
    if failed:
        for fid, e in failed:
            print(f"FAILED {fid}.mat: {e}")
        sys.exit("Some downloads failed - fetch them manually from "
                 "https://engineering.case.edu/bearingdatacenter into data/raw/")
    print("All files present.")


if __name__ == "__main__":
    main()
