"""Tuned SOTA competitors. PHASE=dev: tune and fit on the training block, score on the validation block.
PHASE=test (one-shot confirmatory run): re-tune and refit on training + validation, score on the test block.

usage: python sota_dev.py CASE [model,model,...] [PHASE=dev]
models: lgbm, xgb, cat, lgbm_phys, mlp, lstm. Predictions are merged into results/sota/{case}_{phase}_preds.npz.
lgbm_phys adds the stage-1 physical demand (routed rain u and dry-weather pattern d, fitted on the fitting block
with the case capacity) as GBM features.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gtf.harness import scores, setup  # noqa: E402
from gtf.routing import Stage1  # noqa: E402
from gtf.sota import neural, rich_features, tuned_gbm  # noqa: E402
from variants import CAP, TROP  # noqa: E402

OUT = ROOT / "results" / "sota"
OUT.mkdir(parents=True, exist_ok=True)
case = sys.argv[1]
models = sys.argv[2].split(",") if len(sys.argv) > 2 else ["lgbm", "xgb", "cat", "lgbm_phys", "mlp", "lstm"]
phase = sys.argv[3] if len(sys.argv) > 3 else "dev"
# SOTA_CLOCK=civil gives the competitors the civil-clock calendar of GTF-A (files tagged _civ)
clock = os.environ.get("SOTA_CLOCK", "record")
tag = "" if clock == "record" else "_civ"
TRIALS = dict(lgbm=40, xgb=30, cat=15, lgbm_phys=30)

df, fit, ev, Yfit, Yev = setup(case, phase)
npz = OUT / f"{case}_{phase}{tag}_preds.npz"
js = OUT / f"{case}_{phase}{tag}.json"
preds = dict(np.load(npz)) if npz.exists() else {}
info = json.loads(js.read_text()) if js.exists() else {}
Xs = rich_features(df, clock=clock)
for name in models:
    t0 = time.time()
    if name in ("lgbm", "xgb", "cat"):
        P, inf = tuned_gbm(name, df, Xs, Yfit, fit, ev, n_trials=TRIALS[name])
    elif name == "lgbm_phys":
        st1 = Stage1(clock=clock).fit(df, fit, C=CAP[case], trop=TROP[case])
        R, Zd = st1.design(df)
        Xp = rich_features(df, extra={"u_phys": R @ st1.beta_, "d_phys": Zd @ st1.gamma_}, clock=clock)
        P, inf = tuned_gbm("lgbm", df, Xp, Yfit, fit, ev, n_trials=TRIALS[name])
    else:
        P, inf = neural(name, df, Xs, Yfit, fit, ev, log=lambda d: print("   ", d, flush=True))
    s = scores(Yev, P)
    inf.update(seconds=round(time.time() - t0, 1), RMSE=s["RMSE"], MAE=s["MAE"], NSE=s["NSE"],
               RMSE_h=np.round(s["RMSE_h"], 2).tolist())
    print(f"{case} {name:10s} RMSE {s['RMSE']:8.2f} MAE {s['MAE']:8.2f} NSE {s['NSE']:.3f} "
          f"h[1,3,6,12] {np.round(s['RMSE_h'][[0, 2, 5, 11]], 1)} ({inf['seconds']}s)", flush=True)
    preds[name] = P
    info[name] = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in inf.items()}
    np.savez_compressed(npz, **preds)
    js.write_text(json.dumps(info, indent=1, default=float))
