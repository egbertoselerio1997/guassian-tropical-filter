"""GTF-R: Gaussian tropical filter with routed stochastic rain-input error (general state dimension).

State z = [l, k, f1, kap, e_0, ..., e_{J-1}, S]:
  l    residual level (random walk, variance qlev)
  k    runoff-multiplier deviation of the base GTF acting on the routed demand u(t) (AR rho_k; optional, ablation)
  f1   fast residual (AR phi1, variance qf1)
  kap  storm multiplier of the *rain input* (AR rho_kap, unit stationary variance)
  e_j  routed rain-input error stores: e_j(t) = rho_j e_j(t-1) + b_j (1 - rho_j) r(t) (kap(t) + eta(t)),
       eta white with variance q_eta; rho_0 = 0 gives an instantaneous component
  S    off-line storage fed by the throttle spill and returning kd S per hour:
       S' = min(B, (1 - kd) S + max(0, X - C)); kd = 1 is the Lindley queue of the base GTF (backlog released at
       throttle capacity), kd < 1 a linear-reservoir return (e.g. a storage basin draining back by gravity)
Pre-throttle flow X(t) = d(t) + u(t) (1 + k) + l + f1 + sum_j e_j + kd S + w,  w ~ N(0, s0^2 + (s1 u)^2).
With J = 0, kd = 1 the filter is the base GTF with f2 switched off.
Inference is the same closed-form censored moment filter as the base GTF (Kalman / Tobit / rectified moments).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .filter import _mills, _rectify

IL, IK, IF, IKAP, IE = 0, 1, 2, 3, 4


@njit(cache=True)
def _build(F, Q, rt, J, rho, b, rho_k, qk, phi1, qf1, qlev, rho_kap, q_eta):
    """Transition F(t) and process covariance Q(t) for the step t-1 -> t (rain r(t) = rt)."""
    n = F.shape[0]
    for i in range(n):
        for j in range(n):
            F[i, j] = 0.0
            Q[i, j] = 0.0
    F[IL, IL] = 1.0
    F[IK, IK] = rho_k
    F[IF, IF] = phi1
    F[IKAP, IKAP] = rho_kap
    F[n - 1, n - 1] = 1.0
    Q[IL, IL] = qlev
    Q[IK, IK] = qk
    Q[IF, IF] = qf1
    q_kap = 1.0 - rho_kap * rho_kap
    Q[IKAP, IKAP] = q_kap
    for j in range(J):
        a = b[j] * (1.0 - rho[j]) * rt
        F[IE + j, IE + j] = rho[j]
        F[IE + j, IKAP] = a * rho_kap
        Q[IE + j, IKAP] = a * q_kap
        Q[IKAP, IE + j] = a * q_kap
        for i in range(J):
            ai = b[i] * (1.0 - rho[i]) * rt
            Q[IE + j, IE + i] = a * ai * (q_kap + q_eta)


@njit(cache=True)
def _tu(m, P, F, Q, T1, mt):
    n = m.size
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += F[i, j] * m[j]
        mt[i] = s
    for i in range(n):
        m[i] = mt[i]
    for i in range(n):
        for j in range(n):
            s = 0.0
            for k in range(n):
                s += F[i, k] * P[k, j]
            T1[i, j] = s
    for i in range(n):
        for j in range(i, n):
            s = Q[i, j]
            for k in range(n):
                s += T1[i, k] * F[j, k]
            P[i, j] = s
            P[j, i] = s


@njit(cache=True)
def _xmom(m, P, g, c0, Rw, Pg):
    n = m.size
    mu = c0
    for i in range(n):
        mu += g[i] * m[i]
        s = 0.0
        for j in range(n):
            s += P[i, j] * g[j]
        Pg[i] = s
    v = Rw
    for i in range(n):
        v += g[i] * Pg[i]
    return mu, v


@njit(cache=True)
def _set_S(m, P, c, mean, var):
    n = m.size
    m[n - 1] = mean
    for i in range(n - 1):
        P[i, n - 1] = c[i]
        P[n - 1, i] = c[i]
    P[n - 1, n - 1] = var


@njit(cache=True)
def _cap_S(m, P, B, c):
    if not np.isfinite(B):
        return
    n = m.size
    e1, v1, Pb = _rectify(B - m[n - 1], P[n - 1, n - 1])
    for i in range(n - 1):
        c[i] = Pb * P[i, n - 1]
    _set_S(m, P, c, B - e1, v1)


@njit(cache=True)
def _queue(m, P, muX, vX, Pg, C, B, c, kd):
    """S' = min(B, (1 - kd) S + max(0, X - C)) by moment matching (Stein: Cov(z, max(0, X - C)) = Phi Cov(z, X))."""
    n = m.size
    S_ = n - 1
    e1, v1, Pb = _rectify(muX - C, vX)
    a = 1.0 - kd
    for i in range(S_):
        c[i] = a * P[i, S_] + Pb * Pg[i]
    var = a * a * P[S_, S_] + v1 + 2.0 * a * Pb * Pg[S_]
    _set_S(m, P, c, a * m[S_] + e1, max(var, 0.0))
    _cap_S(m, P, B, c)


@njit(cache=True)
def gtfr_run(q, d, u, r, want, C, B, m_c, s0, s1, sm, qlev, qk, rho_k, pk0, qf1, phi1, rho_kap, q_eta, rho, b, kd,
             horizon):
    n_t = q.size
    J = rho.size
    n = IE + J + 1
    P_out = np.full((n_t, horizon), np.nan)
    Str = np.zeros(n_t)
    Kap = np.zeros(n_t)
    m = np.zeros(n)
    P = np.zeros((n, n))
    P[IL, IL] = 1e2 * s0 * s0
    P[IK, IK] = pk0
    P[IF, IF] = qf1 / max(1e-9, 1 - phi1 * phi1)
    P[IKAP, IKAP] = 1.0
    F = np.zeros((n, n))
    Q = np.zeros((n, n))
    T1 = np.zeros((n, n))
    mt = np.zeros(n)
    g = np.ones(n)
    g[IKAP] = 0.0
    S_ = n - 1
    g[S_] = kd
    Pg = np.zeros(n)
    c = np.zeros(n)
    mf = np.zeros(n)
    Pf = np.zeros((n, n))
    y = np.zeros(n + 1)
    Py = np.zeros((n + 1, n + 1))
    cyx = np.zeros(n + 1)
    finite = np.isfinite(C)
    for t in range(n_t):
        g[IK] = u[t]
        c0 = d[t] + u[t]
        Rw = s0 * s0 + (s1 * u[t]) ** 2
        muX, vX = _xmom(m, P, g, c0, Rw, Pg)
        if not np.isnan(q[t]):
            if (not finite) or q[t] < C - m_c:
                s = vX + sm * sm
                nu = q[t] - muX
                for i in range(n):
                    m[i] += Pg[i] / s * nu
                for i in range(n):
                    for j in range(n):
                        P[i, j] -= Pg[i] * Pg[j] / s
                # no spill (X < C): S' = (1 - kd) S, exact and linear
                a_ = 1.0 - kd
                m[S_] *= a_
                for i in range(n):
                    P[S_, i] *= a_
                    P[i, S_] *= a_
            else:
                # Tobit update on y = [z, w] given X >= C; then S' = (1 - kd) S + X - C (linear in y)
                sX = math.sqrt(vX)
                a = (C - muX) / sX
                lam = _mills(a)
                dl = lam * (lam - a)
                for i in range(n):
                    cyx[i] = Pg[i]
                    y[i] = m[i]
                    for j in range(n):
                        Py[i, j] = P[i, j]
                    Py[i, n] = 0.0
                    Py[n, i] = 0.0
                cyx[n] = Rw
                y[n] = 0.0
                Py[n, n] = Rw
                for i in range(n + 1):
                    y[i] += cyx[i] * lam / sX
                for i in range(n + 1):
                    for j in range(n + 1):
                        Py[i, j] -= cyx[i] * cyx[j] * dl / vX
                g[S_] = 1.0  # coefficient of S in (1 - kd) S + X - C
                mS = c0 - C + y[n]
                for j in range(n):
                    mS += g[j] * y[j]
                for i in range(S_):
                    s = Py[i, n]
                    for j in range(n):
                        s += Py[i, j] * g[j]
                    c[i] = s
                vS = Py[n, n]
                for j in range(n):
                    vS += 2 * g[j] * Py[j, n]
                    for k2 in range(n):
                        vS += g[j] * g[k2] * Py[j, k2]
                g[S_] = kd
                for i in range(S_):
                    m[i] = y[i]
                    for j in range(S_):
                        P[i, j] = Py[i, j]
                _set_S(m, P, c, mS, max(vS, 0.0))
                _cap_S(m, P, B, c)
        elif finite:
            _queue(m, P, muX, vX, Pg, C, B, c, kd)
        Str[t] = m[S_]
        Kap[t] = m[IKAP]
        if t + 1 < n_t:
            _build(F, Q, r[t + 1], J, rho, b, rho_k, qk, phi1, qf1, qlev, rho_kap, q_eta)
            _tu(m, P, F, Q, T1, mt)
        if not want[t]:
            continue
        for i in range(n):
            mf[i] = m[i]
            for j in range(n):
                Pf[i, j] = P[i, j]
        for h in range(1, horizon + 1):
            k = t + h
            if k >= n_t:
                break
            g[IK] = u[k]
            c0 = d[k] + u[k]
            Rw = s0 * s0 + (s1 * u[k]) ** 2
            muX, vX = _xmom(mf, Pf, g, c0, Rw, Pg)
            if finite:
                e1, _, _ = _rectify(muX - C, vX)
                P_out[t, h - 1] = muX - e1
                _queue(mf, Pf, muX, vX, Pg, C, B, c, kd)
            else:
                P_out[t, h - 1] = muX
            if k + 1 < n_t and h < horizon:
                _build(F, Q, r[k + 1], J, rho, b, rho_k, qk, phi1, qf1, qlev, rho_kap, q_eta)
                _tu(mf, Pf, F, Q, T1, mt)
    return P_out, Str, Kap
