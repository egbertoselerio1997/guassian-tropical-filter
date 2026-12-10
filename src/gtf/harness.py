"""Multi-horizon forecasting harness: information set, splits, metrics, tests.

At issue time t a model may use q(s) for s <= t, rain r(s) for s <= t + H (future rain is a perfect forecast,
as in the DHI WaterBench definition) and the calendar; it returns q(t+h), h = 1..H. Scores use issue times
with observed q(t) and observed targets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .data import LOADERS, TEST_START

H = 12
SPLITS = {  # (start of validation block, start of test block)
    "koeln": (pd.Timestamp("2018-01-01"), TEST_START["koeln"]),
    "bellinge": (pd.Timestamp("2017-01-01"), TEST_START["bellinge"]),
    "dhi": (pd.Timestamp("2024-07-01"), TEST_START["dhi"]),
    # second sealed test: hydrological years (train 2016-04 .. 2017-09, validation 2017-10 .. 2018-09,
    # test 2018-10 .. 2019-09)
    "fehraltorf": (pd.Timestamp("2017-10-01"), TEST_START["fehraltorf"]),
    # second sealed test: fresh Bellinge block; 'test' fits on 2015-2019 and scores 2020-01..10
    "bellinge20": (pd.Timestamp("2018-01-01"), TEST_START["bellinge20"]),
}


def load_case(case: str) -> pd.DataFrame:
    return LOADERS[case]()[["q", "rain"]].astype(float)


def target_matrix(q: pd.Series, horizon: int = H) -> np.ndarray:
    """Y[i, h-1] = q(t_i + h)."""
    v = q.to_numpy(float)
    Y = np.full((v.size, horizon), np.nan)
    for h in range(1, horizon + 1):
        Y[:-h, h - 1] = v[h:]
    return Y


def issue_mask(df: pd.DataFrame, start, end) -> np.ndarray:
    idx = df.index
    return ((idx >= start) & (idx < end) & df.q.notna()).to_numpy()


def block_masks(df: pd.DataFrame, case: str, phase: str = "dev") -> tuple[np.ndarray, np.ndarray]:
    """(fit, eval) issue-time masks. phase='dev': train vs validation block; 'test': all dev data vs test."""
    val0, test0 = SPLITS[case]
    if phase == "dev":
        return issue_mask(df, df.index[0], val0), issue_mask(df, val0, test0)
    return issue_mask(df, df.index[0], test0), issue_mask(df, test0, df.index[-1] + pd.Timedelta(hours=1))


def eval_start(case: str, phase: str):
    return SPLITS[case][0] if phase == "dev" else SPLITS[case][1]


def no_leak_targets(df: pd.DataFrame, fit: np.ndarray, end, horizon: int = H) -> np.ndarray:
    """Fitting targets with every target at or beyond `end` (start of the evaluation block) removed."""
    Y = target_matrix(df.q, horizon)
    t = df.index.to_numpy()
    for h in range(1, horizon + 1):
        Y[t + np.timedelta64(h, "h") >= np.datetime64(end), h - 1] = np.nan
    Y[~fit] = np.nan
    return Y


def setup(case: str, phase: str = "dev"):
    """(df, fit mask, eval mask, fitting targets, evaluation targets)."""
    df = load_case(case)
    fit, ev = block_masks(df, case, phase)
    Yf = no_leak_targets(df, fit, eval_start(case, phase))
    Ye = np.where(ev[:, None], target_matrix(df.q), np.nan)
    return df, fit, ev, Yf, Ye


def scores(Y: np.ndarray, P: np.ndarray) -> dict:
    """Lead-averaged RMSE / MAE, pooled NSE, per-lead RMSE (NaN predictions are dropped: use common masks)."""
    ok = ~np.isnan(Y) & ~np.isnan(P)
    e = np.where(ok, P - Y, np.nan)
    rmse_h = np.sqrt(np.nanmean(e ** 2, axis=0))
    mae_h = np.nanmean(np.abs(e), axis=0)
    yv = Y[ok]
    nse = 1 - np.nansum(e ** 2) / np.sum((yv - yv.mean()) ** 2)
    return {"RMSE": float(np.nanmean(rmse_h)), "MAE": float(np.nanmean(mae_h)), "NSE": float(nse),
            "RMSE_h": rmse_h, "n": int(ok.sum())}


def dm_test(Y: np.ndarray, P1: np.ndarray, P2: np.ndarray, power: int = 2, lag: int | None = None):
    """Diebold-Mariano test on the per-issue-time loss averaged over leads (HAC, Bartlett kernel).

    Returns (mean loss differential model1 - model2, two-sided p-value). Negative favours model 1.
    """
    ok = ~np.isnan(Y) & ~np.isnan(P1) & ~np.isnan(P2)
    l1 = np.where(ok, np.abs(P1 - Y) ** power, np.nan)
    l2 = np.where(ok, np.abs(P2 - Y) ** power, np.nan)
    d = np.nanmean(l1 - l2, axis=1)
    d = d[~np.isnan(d)]
    n = d.size
    lag = lag if lag is not None else int(np.ceil(1.5 * n ** (1 / 3))) + H
    dc = d - d.mean()
    s = np.dot(dc, dc) / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n
    t = d.mean() / np.sqrt(s / n)
    return float(d.mean()), float(2 * stats.norm.sf(abs(t)))


def regimes(df: pd.DataFrame, C: float, horizon: int = H) -> np.ndarray:
    """Regime of each target q(t+h): capped (q >= 0.97 C), onset (>0.5 mm in the 6 h before the target and
    rising by > 3% C), wet (>0.5 mm in 6 h), recession (>0.5 mm in 48 h), dry."""
    q = df.q.to_numpy(float)
    r = df.rain.fillna(0).to_numpy(float)
    n = q.size
    cs = np.r_[0, np.cumsum(r)]
    T = np.arange(n)[:, None] + np.arange(1, horizon + 1)[None, :]
    Tc = np.clip(T, 0, n - 1)

    def win(a):
        return cs[np.clip(Tc + 1, 0, n)] - cs[np.clip(Tc - a + 1, 0, n)]

    qk = np.where(T < n, q[Tc], np.nan)
    prev = np.r_[np.nan, q[:-1]][Tc]
    reg = np.full(T.shape, "dry", dtype=object)
    reg[win(48) > 0.5] = "recess"
    reg[win(6) > 0.5] = "wet"
    reg[(win(6) > 0.5) & (qk > prev + 0.03 * C)] = "onset"
    reg[qk >= 0.97 * C] = "capped"
    return reg
