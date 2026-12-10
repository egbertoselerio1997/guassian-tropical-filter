"""Throttle-capacity profile. The base GTF (variant gtf2) is fitted on the development training block for each C of a
grid, and the training RMSE is reported. The validation block is never used.

usage: python profile_cap.py CASE C1,C2,... [N_JOBS]
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def one(case, C):
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(ROOT / "src"))
    from gtf.harness import scores, setup
    from gtf.model import GTFForecaster
    df, fit, ev, Yf, Ye = setup(case, "dev")
    t0 = time.time()
    m = GTFForecaster(C=C, trop=True).fit(df, Yf, fit)
    P = m.predict(df)[0]
    st = scores(Yf, np.where(fit[:, None], P, np.nan))
    return C, st["RMSE"], float(np.nansum((P - Yf) ** 2)), time.time() - t0


if __name__ == "__main__":
    case, grid = sys.argv[1], [float(c) for c in sys.argv[2].split(",")]
    nj = int(sys.argv[3]) if len(sys.argv) > 3 else len(grid)
    for C, r, sse, sec in Parallel(n_jobs=nj)(delayed(one)(case, C) for C in grid):
        print(f"{case} C={C:7.1f} train RMSE {r:9.4f} SSE {sse:.6g} ({sec:.0f}s)", flush=True)
