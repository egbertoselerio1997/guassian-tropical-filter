"""Koeln-Weiden WWTP (Germany) inflow, sewer levels and rain rate, 15 min, 2017-2019 (Zenodo 10.5281/zenodo.6992694,
CC BY 4.0). Downloads the series to data/raw/koeln_weiden and checks its SHA-256 digest.

usage: python scripts/get_koeln.py
"""
from pathlib import Path

from get_bellinge import fetch, sha256

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "koeln_weiden"
URL = "https://zenodo.org/records/6992694/files/wtp_network_rain.csv?download=1"
SHA = "4b3e2ecc1b15fb6d80b1777e71b2a71cf796d4b51b40bc5a4428f46e532a8575"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "wtp_network_rain.csv"
    fetch(URL, dest)
    d = sha256(dest)
    print(dest.name, dest.stat().st_size, d, flush=True)
    if d != SHA:
        raise SystemExit("checksum mismatch")
