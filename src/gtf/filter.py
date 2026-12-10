"""Gaussian tropical filter (GTF): closed-form moment propagation through min-plus throttle-storage dynamics.

Latent state z = [l, k, f1, f2, S]: residual level l (random walk), runoff-multiplier deviation k (AR, rho_k, reverting
to a known target kin(t), e.g. an antecedent-wetness index; kin = 0 in the base GTF, variant gtf2),
fast and slow residuals f1, f2 (AR, phi1 < phi2) and throttle storage S. Pre-throttle flow at hour t

    X(t) = d(t) + u(t) + l + k u(t) + f1 + f2 + S + w,   w ~ N(0, s0^2 + (s1 u(t))^2),

with d the dry-weather demand and u >= 0 the routed rain demand (exogenous, from stage 1).
The plant receives q = min(X, C + om (X - C)) (om = 0: hard throttle q = min(C, X)); the storage evolves
S' = min(B, (1 - om) max(0, X - C)) (Lindley recursion).
Observation update: q < C - m -> linear Kalman update and exact queue reset (S' = 0);
q >= C - m -> censored (Tobit) update X >= C by truncated-normal moments; missing -> rectified moments.
Forecast mean E[min(C, X)] and S' use exact rectified/clipped-Gaussian moments (Clark 1961) with
Cov(max(0, Y), z) = Phi(mu/sigma) Cov(Y, z) (Stein's lemma); C = inf recovers a linear Kalman filter.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .harness import H

SQ2 = math.sqrt(2.0)
ISQ2PI = 1.0 / math.sqrt(2.0 * math.pi)
NS = 5  # state dimension; index 4 is the storage S


@njit(cache=True)
def _pdf(x):
    return ISQ2PI * math.exp(-0.5 * x * x)


@njit(cache=True)
def _cdf(x):
    return 0.5 * math.erfc(-x / SQ2)


@njit(cache=True)
def _mills(a):
    """phi(a) / (1 - Phi(a)), stable for large a."""
    if a < 6.0:
        return _pdf(a) / max(0.5 * math.erfc(a / SQ2), 1e-300)
    ia = 1.0 / a
    return a + ia - 2 * ia ** 3 + 10 * ia ** 5


@njit(cache=True)
def _rectify(mu, var):
    """Moments of max(0, Y), Y ~ N(mu, var): (mean, var, Phi(mu/sd))."""
    if var <= 1e-12:
        v = max(0.0, mu)
        return v, 0.0, 1.0 if mu > 0 else 0.0
    sd = math.sqrt(var)
    b = mu / sd
    Pb = _cdf(b)
    pb = _pdf(b)
    m1 = mu * Pb + sd * pb
    m2 = (mu * mu + var) * Pb + mu * sd * pb
    return m1, max(m2 - m1 * m1, 0.0), Pb


@njit(cache=True)
def _set_storage(m, P, c, mean, var):
    """Replace S (slot 4) by a new variable with given moments and Cov(new, z_i) = c[i] for i < 4."""
    m[4] = mean
    for i in range(4):
        P[i, 4] = c[i]
        P[4, i] = c[i]
    P[4, 4] = var


@njit(cache=True)
def _cap_storage(m, P, B, c):
    """S := min(B, S) by moment matching (min(B, S) = B - max(0, B - S)); c is scratch (len 4)."""
    if not np.isfinite(B):
        return
    e1, v1, Pb = _rectify(B - m[4], P[4, 4])  # max(0, B - S); Pb = P(S < B)
    for i in range(4):
        c[i] = Pb * P[i, 4]
    _set_storage(m, P, c, B - e1, v1)


@njit(cache=True)
def _xmoments(m, P, g, c0, Rw, Pg):
    """X = c0 + g.z + w: returns (mean, var), fills Pg = P g."""
    mu = c0
    for i in range(NS):
        mu += g[i] * m[i]
        s = 0.0
        for j in range(NS):
            s += P[i, j] * g[j]
        Pg[i] = s
    v = Rw
    for i in range(NS):
        v += g[i] * Pg[i]
    return mu, v


@njit(cache=True)
def _queue_step(m, P, muX, vX, Pg, C, B, c, om):
    """S' = min(B, (1 - om) max(0, X - C)) (no observation)."""
    e1, v1, Pb = _rectify(muX - C, vX)
    a = 1.0 - om
    for i in range(4):
        c[i] = a * Pb * Pg[i]
    _set_storage(m, P, c, a * e1, a * a * v1)
    _cap_storage(m, P, B, c)


@njit(cache=True)
def _time_update(m, P, F, Q):
    for i in range(NS):
        m[i] *= F[i]
    for i in range(NS):
        for j in range(NS):
            P[i, j] *= F[i] * F[j]
        P[i, i] += Q[i]


@njit(cache=True)
def gtf_run(q, d, u, C, B, m_c, s0, s1, sm, qlev, qk, rho_k, pk0, qf1, phi1, qf2, phi2, horizon, kin, om):
    """kin: mean-reversion target of the runoff multiplier, k(t+1) = rho_k k(t) + (1 - rho_k) kin(t+1) + eta
    (zeros: base GTF; a wetness index: GTF-W). om: soft-crest slope, q = min(X, C + om (X - C)) and the stored
    excess is (1 - om)(X - C) (om = 0: hard throttle). Observations above C + m_c are then informative about X."""
    n = q.size
    P_out = np.full((n, horizon), np.nan)
    Str = np.zeros(n)
    Ktr = np.zeros(n)
    m = np.zeros(NS)
    P = np.zeros((NS, NS))
    P[0, 0] = 1e2 * s0 * s0
    P[1, 1] = pk0
    P[2, 2] = qf1 / max(1e-9, 1 - phi1 * phi1)
    P[3, 3] = qf2 / max(1e-9, 1 - phi2 * phi2)
    F = np.array([1.0, rho_k, phi1, phi2, 1.0])
    Q = np.array([qlev, qk, qf1, qf2, 0.0])
    g = np.ones(NS)
    Pg = np.zeros(NS)
    c = np.zeros(4)
    mf = np.zeros(NS)
    Pf = np.zeros((NS, NS))
    y = np.zeros(NS + 1)
    Py = np.zeros((NS + 1, NS + 1))
    cyx = np.zeros(NS + 1)
    finite = np.isfinite(C)
    for t in range(n):
        g[1] = u[t]
        c0 = d[t] + u[t]
        Rw = s0 * s0 + (s1 * u[t]) ** 2
        muX, vX = _xmoments(m, P, g, c0, Rw, Pg)
        if not np.isnan(q[t]):
            if (not finite) or q[t] < C - m_c:
                s = vX + sm * sm
                nu = q[t] - muX
                for i in range(NS):
                    m[i] += Pg[i] / s * nu
                for i in range(NS):
                    for j in range(NS):
                        P[i, j] -= Pg[i] * Pg[j] / s
                m[4] = 0.0
                for i in range(NS):
                    P[4, i] = 0.0
                    P[i, 4] = 0.0
            else:
                # Tobit update on y = [z, w] given X >= C, then z' = [l, k, f1, f2, X - C]
                sX = math.sqrt(vX)
                a = (C - muX) / sX
                lam = _mills(a)
                dl = lam * (lam - a)
                for i in range(NS):
                    cyx[i] = Pg[i]
                    y[i] = m[i]
                    for j in range(NS):
                        Py[i, j] = P[i, j]
                    Py[i, NS] = 0.0
                    Py[NS, i] = 0.0
                cyx[NS] = Rw
                y[NS] = 0.0
                Py[NS, NS] = Rw
                for i in range(NS + 1):
                    y[i] += cyx[i] * lam / sX
                for i in range(NS + 1):
                    for j in range(NS + 1):
                        Py[i, j] -= cyx[i] * cyx[j] * dl / vX
                if om > 0.0 and q[t] > C + m_c:
                    # above the crest: q - C = om (X - C) + v, a linear update of [z, w] after the truncation
                    mx = c0 - C + y[NS]
                    for j in range(NS):
                        mx += g[j] * y[j]
                    for i in range(NS + 1):
                        s = Py[i, NS]
                        for j in range(NS):
                            s += Py[i, j] * g[j]
                        cyx[i] = om * s
                    sv = sm * sm
                    for j in range(NS + 1):
                        sv += om * (1.0 if j == NS else g[j]) * cyx[j]
                    nu = q[t] - C - om * mx
                    for i in range(NS + 1):
                        y[i] += cyx[i] / sv * nu
                    for i in range(NS + 1):
                        for j in range(NS + 1):
                            Py[i, j] -= cyx[i] * cyx[j] / sv
                # X - C = c0 - C + sum_j g_j y_j + y_w
                mS = c0 - C + y[NS]
                for j in range(NS):
                    mS += g[j] * y[j]
                for i in range(4):  # Cov(z_i, X) = sum_j Py[i, j] g_j + Py[i, w]
                    s = Py[i, NS]
                    for j in range(NS):
                        s += Py[i, j] * g[j]
                    c[i] = s
                vS = Py[NS, NS]
                for j in range(NS):
                    vS += 2 * g[j] * Py[j, NS]
                    for k2 in range(NS):
                        vS += g[j] * g[k2] * Py[j, k2]
                a = 1.0 - om
                for i in range(4):
                    m[i] = y[i]
                    c[i] *= a
                    for j in range(4):
                        P[i, j] = Py[i, j]
                _set_storage(m, P, c, a * mS, a * a * max(vS, 0.0))
                _cap_storage(m, P, B, c)
        elif finite:
            _queue_step(m, P, muX, vX, Pg, C, B, c, om)
        Str[t] = m[4]
        Ktr[t] = m[1]
        _time_update(m, P, F, Q)
        if t + 1 < n:
            m[1] += (1.0 - rho_k) * kin[t + 1]
        for i in range(NS):
            mf[i] = m[i]
            for j in range(NS):
                Pf[i, j] = P[i, j]
        for h in range(1, horizon + 1):
            k = t + h
            if k >= n:
                break
            g[1] = u[k]
            c0 = d[k] + u[k]
            Rw = s0 * s0 + (s1 * u[k]) ** 2
            muX, vX = _xmoments(mf, Pf, g, c0, Rw, Pg)
            if finite:
                e1, _, _ = _rectify(muX - C, vX)
                P_out[t, h - 1] = muX - (1.0 - om) * e1
                _queue_step(mf, Pf, muX, vX, Pg, C, B, c, om)
            else:
                P_out[t, h - 1] = muX
            _time_update(mf, Pf, F, Q)
            if k + 1 < n:
                mf[1] += (1.0 - rho_k) * kin[k + 1]
    return P_out, Str, Ktr
