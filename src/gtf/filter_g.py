"""Generic Gaussian tropical filter: the GTF assumed-density filter for an arbitrary linear-Gaussian latent state with
time-varying loadings, plus the throttle storage S in the last slot.

Pre-throttle flow at hour t:  X(t) = c0(t) + G(t) . z(t) + w(t),  w ~ N(0, Rw(t)),  G(t)[S] = 1,
latent dynamics             :  z(t+1) = F z(t) + kin(t+1) + eta,  eta ~ N(0, diag Q(t+1)),  (S: F = 1, Q = 0, then
                               S' = min(B, (1 - om) max(0, X - C)) by moment matching),
observation                 :  q = min(X, C + om (X - C)) + v,  v ~ N(0, sm^2).

Identical update rules to filter.gtf_run (linear Kalman update and exact queue reset below the crest, Tobit update
on capped hours, soft-crest update above C + m_c, rectified moments for forecasts and missing data); gtf_run is the
special case z = [l, k, f1, f2, S], G = [1, u, 1, 1, 1] (verified in tests/test_filter_g.py).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .filter import _cdf, _mills, _pdf, _rectify  # noqa: F401


@njit(cache=True)
def _set_s(m, P, c, mean, var, ns):
    s = ns - 1
    m[s] = mean
    for i in range(s):
        P[i, s] = c[i]
        P[s, i] = c[i]
    P[s, s] = var


@njit(cache=True)
def _cap_s(m, P, B, c, ns):
    if not np.isfinite(B):
        return
    s = ns - 1
    e1, v1, Pb = _rectify(B - m[s], P[s, s])
    for i in range(s):
        c[i] = Pb * P[i, s]
    _set_s(m, P, c, B - e1, v1, ns)


@njit(cache=True)
def _xmom(m, P, g, c0, Rw, Pg, ns):
    mu = c0
    for i in range(ns):
        mu += g[i] * m[i]
        s = 0.0
        for j in range(ns):
            s += P[i, j] * g[j]
        Pg[i] = s
    v = Rw
    for i in range(ns):
        v += g[i] * Pg[i]
    return mu, v


@njit(cache=True)
def _qstep(m, P, muX, vX, Pg, C, B, c, om, ns):
    e1, v1, Pb = _rectify(muX - C, vX)
    a = 1.0 - om
    for i in range(ns - 1):
        c[i] = a * Pb * Pg[i]
    _set_s(m, P, c, a * e1, a * a * v1, ns)
    _cap_s(m, P, B, c, ns)


@njit(cache=True)
def _tupd(m, P, F, Qt, kt, ns):
    for i in range(ns):
        m[i] = m[i] * F[i] + kt[i]
    for i in range(ns):
        for j in range(ns):
            P[i, j] *= F[i] * F[j]
        P[i, i] += Qt[i]


@njit(cache=True)
def gtfg_run(q, c0, G, Rw, F, Q, KIN, P0, C, B, m_c, sm, horizon, om):
    """q (n,), c0 (n,), G (n, ns), Rw (n,), F (ns,), Q (n, ns) noise of the transition into t, KIN (n, ns) additive
    drift of the transition into t, P0 (ns,) initial variances. Returns (forecasts (n, H), filtered means (n, ns))."""
    n = q.size
    ns = G.shape[1]
    sl = ns - 1
    P_out = np.full((n, horizon), np.nan)
    Mtr = np.zeros((n, ns))
    m = np.zeros(ns)
    P = np.zeros((ns, ns))
    for i in range(ns):
        P[i, i] = P0[i]
    Pg = np.zeros(ns)
    c = np.zeros(ns)
    mf = np.zeros(ns)
    Pf = np.zeros((ns, ns))
    y = np.zeros(ns + 1)
    Py = np.zeros((ns + 1, ns + 1))
    cyx = np.zeros(ns + 1)
    finite = np.isfinite(C)
    for t in range(n):
        g = G[t]
        muX, vX = _xmom(m, P, g, c0[t], Rw[t], Pg, ns)
        if not np.isnan(q[t]):
            if (not finite) or q[t] < C - m_c:
                s = vX + sm * sm
                nu = q[t] - muX
                for i in range(ns):
                    m[i] += Pg[i] / s * nu
                for i in range(ns):
                    for j in range(ns):
                        P[i, j] -= Pg[i] * Pg[j] / s
                m[sl] = 0.0
                for i in range(ns):
                    P[sl, i] = 0.0
                    P[i, sl] = 0.0
            else:
                sX = math.sqrt(vX)
                a = (C - muX) / sX
                lam = _mills(a)
                dl = lam * (lam - a)
                for i in range(ns):
                    cyx[i] = Pg[i]
                    y[i] = m[i]
                    for j in range(ns):
                        Py[i, j] = P[i, j]
                    Py[i, ns] = 0.0
                    Py[ns, i] = 0.0
                cyx[ns] = Rw[t]
                y[ns] = 0.0
                Py[ns, ns] = Rw[t]
                for i in range(ns + 1):
                    y[i] += cyx[i] * lam / sX
                for i in range(ns + 1):
                    for j in range(ns + 1):
                        Py[i, j] -= cyx[i] * cyx[j] * dl / vX
                if om > 0.0 and q[t] > C + m_c:
                    mx = c0[t] - C + y[ns]
                    for j in range(ns):
                        mx += g[j] * y[j]
                    for i in range(ns + 1):
                        s = Py[i, ns]
                        for j in range(ns):
                            s += Py[i, j] * g[j]
                        cyx[i] = om * s
                    sv = sm * sm
                    for j in range(ns + 1):
                        sv += om * (1.0 if j == ns else g[j]) * cyx[j]
                    nu = q[t] - C - om * mx
                    for i in range(ns + 1):
                        y[i] += cyx[i] / sv * nu
                    for i in range(ns + 1):
                        for j in range(ns + 1):
                            Py[i, j] -= cyx[i] * cyx[j] / sv
                mS = c0[t] - C + y[ns]
                for j in range(ns):
                    mS += g[j] * y[j]
                for i in range(sl):
                    s = Py[i, ns]
                    for j in range(ns):
                        s += Py[i, j] * g[j]
                    c[i] = s
                vS = Py[ns, ns]
                for j in range(ns):
                    vS += 2 * g[j] * Py[j, ns]
                    for k2 in range(ns):
                        vS += g[j] * g[k2] * Py[j, k2]
                a = 1.0 - om
                for i in range(sl):
                    m[i] = y[i]
                    c[i] *= a
                    for j in range(sl):
                        P[i, j] = Py[i, j]
                _set_s(m, P, c, a * mS, a * a * max(vS, 0.0), ns)
                _cap_s(m, P, B, c, ns)
        elif finite:
            _qstep(m, P, muX, vX, Pg, C, B, c, om, ns)
        for i in range(ns):
            Mtr[t, i] = m[i]
        t1 = min(t + 1, n - 1)
        _tupd(m, P, F, Q[t1], KIN[t1] if t + 1 < n else np.zeros(ns), ns)
        for i in range(ns):
            mf[i] = m[i]
            for j in range(ns):
                Pf[i, j] = P[i, j]
        for h in range(1, horizon + 1):
            k = t + h
            if k >= n:
                break
            g = G[k]
            muX, vX = _xmom(mf, Pf, g, c0[k], Rw[k], Pg, ns)
            if finite:
                e1, _, _ = _rectify(muX - C, vX)
                P_out[t, h - 1] = muX - (1.0 - om) * e1
                _qstep(mf, Pf, muX, vX, Pg, C, B, c, om, ns)
            else:
                P_out[t, h - 1] = muX
            k1 = min(k + 1, n - 1)
            _tupd(mf, Pf, F, Q[k1], KIN[k1] if k + 1 < n else np.zeros(ns), ns)
    return P_out, Mtr
