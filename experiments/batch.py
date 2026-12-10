"""Run several (case, variant) GTF fits in parallel subprocesses.

usage: python batch.py CASES VARIANTS [N_JOBS=8] [PHASE=dev]    (comma-separated lists)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE.parent / "results" / "logs"
LOG.mkdir(parents=True, exist_ok=True)
cases, names = sys.argv[1].split(","), sys.argv[2].split(",")
n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
phase = sys.argv[4] if len(sys.argv) > 4 else "dev"
script = os.environ.get("GTF_RUNNER", "run_gtf.py")
queue = [(c, v) for v in names for c in cases]
env = dict(os.environ, PYTHONIOENCODING="utf-8", NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1")
running = []
while queue or running:
    while queue and len(running) < n_jobs:
        c, v = queue.pop(0)
        fo = open(LOG / f"{c}_{phase}_{v}.txt", "w")
        p = subprocess.Popen([sys.executable, script, c, v, phase], cwd=HERE, stdout=fo, stderr=subprocess.STDOUT,
                             env=env)
        running.append((p, fo, c, v))
    for item in list(running):
        if item[0].poll() is not None:
            item[1].close()
            running.remove(item)
            txt = (LOG / f"{item[2]}_{phase}_{item[3]}.txt").read_text(encoding="utf-8", errors="ignore")
            lines = [ln for ln in txt.splitlines() if ln.startswith(item[2])]
            print(lines[-1] if lines else f"{item[2]} {item[3]} FAILED:\n{txt[-1500:]}", flush=True)
    time.sleep(2)
