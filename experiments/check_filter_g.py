"""Numerical check of the seven-state engine gtfg_run used by GTF-A (variant g3_aps).

The engine reproduces the five-state filter gtf_run of GTF-S (variant gtfws) for the development fits of GTF-S, both
when it is called directly and when the GTF-A forecaster runs on the recorded clock without its adaptive states.
Requires results/models/{case}_dev_gtfws.pkl.
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gtf.filter_g import gtfg_run  # noqa: E402
from gtf.harness import H, setup  # noqa: E402

for case in ("koeln", "bellinge"):
    df, fit, ev, Yf, Ye = setup(case, "dev")
    with open(ROOT / "results" / "models" / f"{case}_dev_gtfws.pkl", "rb") as fh:
        m = pickle.load(fh)
    from gtf.model import GTFWForecaster
    GTFWForecaster.prepare(m, df, fit)  # rebuild caches only (GTFSForecaster.prepare would re-append beta_F)
    m._scache = {}
    m.season_ = np.cos(2 * np.pi * (df.index.dayofyear.to_numpy() - 172) / 365.25)
    q = df.q.to_numpy(float)
    n = q.size
    v = m.v_
    u = m._u(v, m.beta_, n)
    d = m.Zd_ @ m.gamma_
    kin = m._kin(v, n)
    P_ref = m._run(q, v, u, d)[0]
    G = np.column_stack([np.ones(n), u, np.ones(n), np.ones(n), np.ones(n)])
    F = np.array([1.0, v["rho_k"], v["phi1"], v["phi2"], 1.0])
    Q = np.tile([v["qlev"], v["qk"], v["qf1"], v["qf2"], 0.0], (n, 1))
    KIN = np.zeros((n, 5))
    KIN[:, 1] = (1.0 - v["rho_k"]) * kin
    P0 = np.array([1e2 * v["s0"] ** 2, v["pk0"], v["qf1"] / max(1e-9, 1 - v["phi1"] ** 2),
                   v["qf2"] / max(1e-9, 1 - v["phi2"] ** 2), 0.0])
    P_g = gtfg_run(q, d + u, G, v["s0"] ** 2 + (v["s1"] * u) ** 2, F, Q, KIN, P0, m.C_, v["B"], m.m_, v["sm"], H,
                   float(v.get("om", 0.0)))[0]
    ok = np.isfinite(P_ref)
    print(case, "max |diff|", float(np.nanmax(np.abs(P_g[ok] - P_ref[ok]))), "nan pattern equal",
          bool(np.array_equal(np.isnan(P_g), np.isnan(P_ref))))
    from gtf.model import GTFSForecaster
    b0 = m.beta_.copy()
    b0[m.nb_:] = 0.0
    P_s0 = m._run(q, v, GTFSForecaster._u(m, v, b0, n), d)[0]
    P_w = m._run(q, v, GTFWForecaster._u(m, v, m.beta_[:m.nb_], n), d)[0]
    print(case, "beta_F = 0 vs nested model without surface queue max |diff|",
          float(np.nanmax(np.abs(P_s0[ok] - P_w[ok]))))
    from gtf.model import GTF3Forecaster
    m.__class__ = GTF3Forecaster
    m.clock, m.amp, m.phase, m.slow, m.f2 = "record", False, False, False, False
    P3 = m._run(q, v, u, d)[0]
    print(case, "GTF-A forecaster (recorded clock, no adaptive states) vs GTF-S max |diff|",
          float(np.nanmax(np.abs(P3[ok] - P_ref[ok]))))
