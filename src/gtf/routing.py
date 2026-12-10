"""Rain routing dictionary, dry-weather basis and the stage-1 (uncensored-hours) demand estimate.

Sewer demand (pre-throttle flow) a(t) = d(t) + u(t): d = Zd(t) gamma is the weekday/weekend diurnal pattern
(Fourier basis), u = R(t) beta >= 0 is rain routed by a non-negative dictionary of impulse responses
(instantaneous + FIR lags, linear reservoirs, two-reservoir Nash cascades). Stage 1 fits (beta, gamma) by
non-negative least squares on uncapped hours only; it is the initial value for end-to-end learning through
the censored filter (stage 1 alone is biased by Tobit selection).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import nnls

TAUS = (1.0, 2.0, 4.0, 8.0, 16.0, 48.0, 168.0)
GAMMA_TAUS = (1.0, 2.0, 4.0, 8.0)
N_LAGS = 6


@njit(cache=True)
def expfilt(x, rho):
    """Unit-gain linear reservoir: y(t) = rho y(t-1) + (1 - rho) x(t)."""
    y = np.empty_like(x)
    s = 0.0
    for i in range(x.size):
        s = rho * s + (1.0 - rho) * x[i]
        y[i] = s
    return y


def rain_features(r: np.ndarray, taus=TAUS, gamma_taus=GAMMA_TAUS, n_lags=N_LAGS) -> np.ndarray:
    cols = [r] + [np.r_[np.zeros(k), r[:-k]] for k in range(1, n_lags + 1)]
    cols += [expfilt(r, np.exp(-1.0 / t)) for t in taus]
    cols += [expfilt(expfilt(r, np.exp(-1.0 / t)), np.exp(-1.0 / t)) for t in gamma_taus]
    return np.column_stack(cols)


@njit(cache=True)
def bucket_overflow(r, dmax, loss):
    """Initial-loss (depression) store as a min-plus queue: D+ = max(0, D - loss); overflow o = max(0, D+ + r - dmax);
    D' = min(dmax, D+ + r). Returns the overflow series (pervious-area effective rain)."""
    o = np.empty_like(r)
    D = 0.0
    for i in range(r.size):
        D = max(0.0, D - loss) + r[i]
        o[i] = max(0.0, D - dmax)
        D = min(dmax, D)
    return o


@njit(cache=True)
def depression_queue(r, dmax, loss):
    """Surface depression store as a deterministic finite-buffer (Lindley) queue with time-varying drain loss[t]:
    D+ = max(0, D - loss_t) + r_t; overflow o_t = max(0, D+ - dmax); D' = min(dmax, D+)."""
    o = np.empty_like(r)
    D = 0.0
    for i in range(r.size):
        D = max(0.0, D - loss[i]) + r[i]
        o[i] = max(0.0, D - dmax)
        D = min(dmax, D)
    return o


def rain_inputs(r: np.ndarray, mode: str = "lin", **kw) -> tuple[np.ndarray, list[np.ndarray]]:
    """(main input routed by the full dictionary, extra inputs routed by a small dictionary)."""
    if mode == "lin":
        return r, []
    if mode == "pow":
        return r ** kw["alpha"], []
    if mode == "wet":
        W = expfilt(r, np.exp(-1.0 / kw["tau_w"]))
        return r * (1.0 + kw["gamma"] * W / max(W.mean(), 1e-12)), []
    if mode == "bucket":
        return r, [bucket_overflow(r, kw["dmax"], kw["loss"])]
    raise ValueError(mode)


EXTRA_TAUS = (2.0, 8.0, 48.0)


def eu_summer_time(index: pd.DatetimeIndex) -> np.ndarray:
    """1 during EU summer time (last Sunday of March 01:00 UTC .. last Sunday of October 01:00 UTC), else 0; the
    index is read as a fixed (UTC or standard-time) clock, as in all three records."""
    out = np.zeros(len(index))
    for y in np.unique(index.year):
        a = pd.Timestamp(f"{y}-03-31") - pd.Timedelta(days=(pd.Timestamp(f"{y}-03-31").dayofweek + 1) % 7)
        b = pd.Timestamp(f"{y}-10-31") - pd.Timedelta(days=(pd.Timestamp(f"{y}-10-31").dayofweek + 1) % 7)
        out[(index >= a + pd.Timedelta(hours=1)) & (index < b + pd.Timedelta(hours=1))] = 1.0
    return out


def civil_index(index: pd.DatetimeIndex, clock: str = "record") -> pd.DatetimeIndex:
    """Clock of water use: 'record' (the logger's fixed clock) or 'civil' (local civil time, +1 h in summer time)."""
    if clock == "record":
        return index
    return index + pd.to_timedelta(eu_summer_time(index), unit="h")


def dwf_basis(index: pd.DatetimeIndex, n_harm: int = 4, clock: str = "record", deriv: bool = False) -> np.ndarray:
    """Weekday / weekend daily Fourier bases (intercept + harmonics), shape (n, 2 (1 + 2 n_harm)), on the recorded or
    the civil clock; deriv=True returns the derivative of each column with respect to the hour of day."""
    index = civil_index(index, clock)
    hr = index.hour.to_numpy() + 0.5
    we = (index.dayofweek.to_numpy() >= 5).astype(float)
    cols = [np.zeros(len(index)) if deriv else np.ones(len(index))]
    for k in range(1, n_harm + 1):
        w = 2 * np.pi * k / 24
        if deriv:
            cols += [-w * np.sin(w * hr), w * np.cos(w * hr)]
        else:
            cols += [np.cos(w * hr), np.sin(w * hr)]
    Z = np.column_stack(cols)
    return np.hstack([Z * (1 - we)[:, None], Z * we[:, None]])


def slow_basis(index: pd.DatetimeIndex, knot_days: float = 30.0) -> np.ndarray:
    """Piecewise-linear hat functions in calendar time (nuisance level, used only in stage 1)."""
    t = (index - index[0]).total_seconds().to_numpy() / 86400
    knots = np.arange(0, t.max() + knot_days, knot_days)
    return np.maximum(0, 1 - np.abs(t[:, None] - knots[None, :]) / knot_days)


def detect_capacity(q: np.ndarray, fit_rows: np.ndarray) -> float:
    """Throttle capacity = mode of the upper 3% of training observations (the pile-up of throttled hours)."""
    qf = q[fit_rows & ~np.isnan(q)]
    hi = qf[qf >= np.quantile(qf, 0.97)]
    hist, edges = np.histogram(hi, bins=30)
    return float(0.5 * (edges[hist.argmax()] + edges[hist.argmax() + 1]))


class Stage1:
    """Linear demand by NNLS on uncapped hours (and the hour before uncapped) of the fitting block."""

    def __init__(self, n_harm: int = 4, rain_mode: str = "lin", rain_kw: dict | None = None, clock: str = "record"):
        self.n_harm = n_harm
        self.rain_mode = rain_mode
        self.rain_kw = rain_kw or {}
        self.clock = clock

    def design(self, df: pd.DataFrame):
        r = df.rain.fillna(0.0).clip(lower=0).to_numpy(float)
        main, extra = rain_inputs(r, self.rain_mode, **self.rain_kw)
        R = [rain_features(main)]
        R += [np.column_stack([expfilt(x, np.exp(-1.0 / t)) for t in EXTRA_TAUS]) for x in extra]
        return np.hstack(R), dwf_basis(df.index, self.n_harm, self.clock)

    def fit(self, df: pd.DataFrame, fit_rows: np.ndarray, C: float | None = None, cap_margin: float = 0.03,
            trop: bool = True):
        q = df.q.to_numpy(float)
        R, Zd = self.design(df)
        X = np.hstack([R, Zd, slow_basis(df.index)])
        nR, nD = R.shape[1], Zd.shape[1]
        if trop:
            C = detect_capacity(q, fit_rows) if C is None else float(C)
            m = cap_margin * C
        else:
            C, m = np.inf, 0.0
        capped = q >= C - m
        unc = fit_rows & ~capped & ~np.isnan(q)
        unc[1:] &= ~capped[:-1]
        Xa, ya = X[unc], q[unc]
        Xn = np.hstack([Xa[:, :nR], Xa[:, nR:], -Xa[:, nR:]])
        sc = np.sqrt((Xn ** 2).mean(0)) + 1e-12
        c, _ = nnls(Xn / sc, ya, maxiter=50000)
        c /= sc
        nf = X.shape[1] - nR
        th = np.r_[c[:nR], c[nR:nR + nf] - c[nR + nf:]]
        self.beta_, self.gamma_ = th[:nR], th[nR:nR + nD]
        self.C_, self.m_ = float(C), float(m)
        return self
