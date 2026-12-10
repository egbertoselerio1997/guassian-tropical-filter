"""WWTP Fehraltorf (Switzerland), Urban Water Observatory accompanying data (Blumensaat et al., Eawag,
doi 10.25678/000991; package CC0, inflow series CC BY 4.0).

The archive holds the validated WWTP inflow (10 min, 2016-04 .. 2019-09, `_ref_data/link_2_f00_...dat`) and the
1-min rain gauge r02 (2016-02 .. 2020-04).

usage: python scripts/get_fehraltorf.py
"""
from pathlib import Path

from get_bellinge import fetch, sha256

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "uwo_fehraltorf"
URL = ("https://opendata.eawag.ch/dataset/4a7b2c38-84dc-475e-8887-0e606163d8d4/resource/"
       "7281eb11-8a94-44ee-b248-d61cc979276e/download/swmm_mdl_fehraltorf_qinobs_rev.zip")
SHA = "eed3949cce9271f78cc93b875fe14de330600a7b0189a5c2eb8e4abbde53996a"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "swmm_qinobs.zip"
    fetch(URL, dest)
    d = sha256(dest)
    print(dest.name, dest.stat().st_size, d, flush=True)
    if d != SHA:
        raise SystemExit("checksum mismatch")
