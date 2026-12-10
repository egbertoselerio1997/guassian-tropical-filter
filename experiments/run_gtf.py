"""Fit one GTF variant on a case and score it (dev: train -> validation block; test: all dev -> test block).

usage: python run_gtf.py CASE VARIANT [PHASE=dev]
Writes results/preds/{case}_{phase}_{variant}.npy and appends a JSON line to results/gtf_runs.jsonl.
"""
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gtf.harness import scores, setup  # noqa: E402
from variants import build  # noqa: E402

case, name = sys.argv[1], sys.argv[2]
phase = sys.argv[3] if len(sys.argv) > 3 else "dev"
df, fit, ev, Yf, Ye = setup(case, phase)
t0 = time.time()
m = build(case, name, phase).fit(df, Yf, fit)
P = m.predict(df)[0]
sec = time.time() - t0
s = scores(Ye, np.where(ev[:, None], P, np.nan))
st = scores(Yf, np.where(fit[:, None], P, np.nan))
out = ROOT / "results" / "preds"
out.mkdir(parents=True, exist_ok=True)
np.save(out / f"{case}_{phase}_{name}.npy", P)
(ROOT / "results" / "models").mkdir(exist_ok=True)
m.warm = None  # do not nest the warm-start model inside the pickle
if hasattr(m, "_cache"):
    m._cache = {}
with open(ROOT / "results" / "models" / f"{case}_{phase}_{name}.pkl", "wb") as fh:
    pickle.dump(m, fh)
rec = dict(case=case, phase=phase, variant=name, seconds=round(sec, 1), nfev=int(m.sol_.nfev),
           train_RMSE=round(st["RMSE"], 4), RMSE=round(s["RMSE"], 4), MAE=round(s["MAE"], 4), NSE=round(s["NSE"], 4),
           RMSE_h=np.round(s["RMSE_h"], 2).tolist(), C=m.C_,
           params={k: float(f"{v:.4g}") for k, v in m.v_.items()}, beta=np.round(m.beta_, 3).tolist())
with open(ROOT / "results" / "gtf_runs.jsonl", "a") as fh:
    fh.write(json.dumps(rec) + "\n")
print(f"{case:8s} {phase} {name:14s} {sec:6.0f}s nfev {m.sol_.nfev:3d} train {st['RMSE']:8.3f} | RMSE {s['RMSE']:8.3f} "
      f"MAE {s['MAE']:7.3f} NSE {s['NSE']:.4f} h[1,3,6,12] {np.round(s['RMSE_h'][[0, 2, 5, 11]], 2)}", flush=True)
print("   ", rec["params"], flush=True)
