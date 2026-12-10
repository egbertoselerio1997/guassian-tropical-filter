"""Numerical checks of the Gaussian tropical filter on seeded synthetic data (no case-study data needed).

1. Linear limit. With C = inf the filter gtf_run must equal an independent Kalman filter of the same linear
   state-space model. The script reports the largest absolute forecast difference over all leads.
2. Censored (Tobit) step. One hour observed at the throttle (q = C) from a Gaussian prior with an unbounded backlog.
   The filtered backlog mean E[X - C | X >= C] and runoff-gain mean E[k | X >= C] are compared with Monte Carlo.

usage: python check_filter.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gtf.filter import gtf_run  # noqa: E402

H = 12
PAR = dict(s0=3.0, s1=0.1, sm=1.0, qlev=0.01, qk=0.001, rho_k=0.99, pk0=0.01, qf1=2.0, phi1=0.7, qf2=0.5, phi2=0.97)


def kalman(q, d, u, kin, p):
    """Independent Kalman filter of X = d + u + l + k u + f1 + f2 + w, q = X + v, with the forecasts of gtf_run."""
    n = q.size
    F = np.diag([1.0, p["rho_k"], p["phi1"], p["phi2"]])
    Q = np.diag([p["qlev"], p["qk"], p["qf1"], p["qf2"]])
    m = np.zeros(4)
    P = np.diag([1e2 * p["s0"] ** 2, p["pk0"], p["qf1"] / (1 - p["phi1"] ** 2), p["qf2"] / (1 - p["phi2"] ** 2)])
    out = np.full((n, H), np.nan)
    e1 = np.array([0.0, 1.0, 0.0, 0.0])
    for t in range(n):
        g = np.array([1.0, u[t], 1.0, 1.0])
        if not np.isnan(q[t]):
            S = g @ P @ g + p["s0"] ** 2 + (p["s1"] * u[t]) ** 2 + p["sm"] ** 2
            K = P @ g / S
            m = m + K * (q[t] - d[t] - u[t] - g @ m)
            P = P - np.outer(K, K) * S
        m, P = F @ m, F @ P @ F.T + Q
        if t + 1 < n:
            m = m + (1 - p["rho_k"]) * kin[t + 1] * e1
        mf = m.copy()
        for h in range(1, H + 1):
            k = t + h
            if k >= n:
                break
            out[t, h - 1] = d[k] + u[k] + np.array([1.0, u[k], 1.0, 1.0]) @ mf
            mf = F @ mf
            if k + 1 < n:
                mf = mf + (1 - p["rho_k"]) * kin[k + 1] * e1
    return out


def run(q, d, u, kin, p, C, B, m_c=0.0, om=0.0):
    return gtf_run(q, d, u, C, B, m_c, p["s0"], p["s1"], p["sm"], p["qlev"], p["qk"], p["rho_k"], p["pk0"],
                   p["qf1"], p["phi1"], p["qf2"], p["phi2"], H, kin, om)


def linear_limit(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    d = 50.0 + 20.0 * np.sin(2 * np.pi * t / 24)
    rain = np.where(rng.random(n) < 0.05, rng.exponential(3.0, n), 0.0)
    u = np.convolve(rain, 8.0 * 0.8 ** np.arange(48))[:n]
    kin = 0.2 * np.tanh(np.convolve(rain, 0.97 ** np.arange(240))[:n] / 20.0)
    q = d + u + rng.normal(0.0, 3.0, n)
    q[rng.random(n) < 0.05] = np.nan
    P_gtf = run(q, d, u, kin, PAR, np.inf, np.inf)[0]
    P_kf = kalman(q, d, u, kin, PAR)
    ok = np.isfinite(P_kf)
    assert np.array_equal(ok, np.isfinite(P_gtf))
    return float(np.max(np.abs(P_gtf[ok] - P_kf[ok])))


def tobit_step(C=100.0, d=60.0, u=30.0, n_mc=4_000_000, seed=1):
    p = PAR
    _, S, K = run(np.array([C]), np.array([d]), np.array([u]), np.zeros(1), p, C, np.inf)
    rng = np.random.default_rng(seed)
    sd = np.sqrt([1e2 * p["s0"] ** 2, p["pk0"], p["qf1"] / (1 - p["phi1"] ** 2), p["qf2"] / (1 - p["phi2"] ** 2)])
    l, k, f1, f2 = (rng.normal(0.0, s, n_mc) for s in sd)
    X = d + u + l + k * u + f1 + f2 + rng.normal(0.0, np.hypot(p["s0"], p["s1"] * u), n_mc)
    sel = X >= C
    return dict(filter_S=float(S[0]), mc_S=float(np.mean(X[sel] - C)), filter_k=float(K[0]),
                mc_k=float(np.mean(k[sel])), mc_draws=int(sel.sum()))


if __name__ == "__main__":
    print(f"linear limit (C = inf): max |GTF - Kalman| = {linear_limit():.2e}")
    r = tobit_step()
    print(f"Tobit step: E[S] filter {r['filter_S']:.3f} vs Monte Carlo {r['mc_S']:.3f}; "
          f"E[k] filter {r['filter_k']:.4f} vs Monte Carlo {r['mc_k']:.4f} ({r['mc_draws']} censored draws)")
