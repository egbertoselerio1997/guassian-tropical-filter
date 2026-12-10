"""Bellinge (Denmark) open sewer monitoring data (Pedersen et al. 2021, figshare article 12509249, CC BY 4.0).

Downloads the cleaned sensor archive and the rain-gauge archive with resumable HTTP range requests and
checks SHA-256.

usage: python scripts/get_bellinge.py
"""
import hashlib
import time
from pathlib import Path

from net import SESSION

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "bellinge"
FILES = {
    "rain_gauges.zip": ("https://ndownloader.figshare.com/files/30592644",
                        "631e26b16c232fdb1dff5b9161c74c313f5f217d9e3cc3411fbd91e18bd9e0b3"),
    "2_cleaned_data.zip": ("https://ndownloader.figshare.com/files/30592524",
                           "0801435a0077d9db18e3f07fd8671160004f7b44d460229c0be1674972c26279"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url: str, dest: Path, tries: int = 50) -> None:
    for _ in range(tries):
        have = dest.stat().st_size if dest.exists() else 0
        head = {"Range": f"bytes={have}-"} if have else {}
        try:
            with SESSION.get(url, headers=head, stream=True, timeout=(30, 60)) as r:
                if r.status_code == 416:
                    return
                r.raise_for_status()
                if have and r.status_code != 206:
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                with dest.open("ab" if have else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                if dest.stat().st_size >= total:
                    return
        except Exception as e:  # noqa: BLE001 - network errors: resume
            print("  retry after", type(e).__name__, dest.stat().st_size if dest.exists() else 0, flush=True)
            time.sleep(5)
    raise RuntimeError(f"download failed: {url}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        dest = OUT / name
        fetch(url, dest)
        d = sha256(dest)
        print(name, dest.stat().st_size, d, flush=True)
        if digest and d != digest:
            raise SystemExit(f"checksum mismatch for {name}")
