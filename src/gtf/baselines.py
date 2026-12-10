"""Competitive data-driven baselines for multi-horizon inflow forecasting."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .harness import H


def persistence(df: pd.DataFrame, horizon: int = H) -> np.ndarray:
    return np.repeat(df.q.to_numpy(float)[:, None], horizon, axis=1)


def seasonal_naive(df: pd.DataFrame, period: int = 168, horizon: int = H) -> np.ndarray:
    v = df.q.to_numpy(float)
    P = np.full((v.size, horizon), np.nan)
    for h in range(1, horizon + 1):
        P[period - h:, h - 1] = v[: v.size - period + h]
    return P


def lag_features(df: pd.DataFrame, horizon: int = H, clock: str = "record") -> list[pd.DataFrame]:
    """Per-lead feature tables X_h (rows = issue times) using only the admissible information set. clock='civil'
    gives the hour and weekday of the target on local civil time, plus a summer-time flag."""
    from .routing import civil_index, eu_summer_time
    q, r = df.q, df.rain.fillna(0.0)
    base = pd.DataFrame(index=df.index)
    for k in (0, 1, 2, 3, 6, 12, 23):
        base[f"q_l{k}"] = q.shift(k)
    base["dq1"] = q - q.shift(1)
    base["q_m24"] = q.rolling(24, min_periods=12).mean()
    base["q_m168"] = q.rolling(168, min_periods=84).mean()
    base["q_min24"] = q.rolling(24, min_periods=12).min()
    for w in (3, 6, 24, 72, 168, 720):
        base[f"r_p{w}"] = r.rolling(w, min_periods=1).sum()
    out = []
    for h in range(1, horizon + 1):
        X = base.copy()
        X["h"] = h
        for k in range(0, 12):  # rain at target-aligned lags; all lie at or before t + h <= t + H
            X[f"r_t{k}"] = r.shift(k - h)
        X["r_fut"] = sum(r.shift(-j) for j in range(1, h + 1))
        X["q_s24"] = q.shift(24 - h)
        X["q_s168"] = q.shift(168 - h)
        tt = df.index + pd.Timedelta(hours=h)
        tc = civil_index(tt, clock)
        X["hour"] = tc.hour
        X["dow"] = tc.dayofweek
        if clock == "civil":
            X["dst"] = eu_summer_time(tt)
        X["doy_s"] = np.sin(2 * np.pi * tt.dayofyear / 365.25)
        X["doy_c"] = np.cos(2 * np.pi * tt.dayofyear / 365.25)
        out.append(X)
    return out


def stack(Xs: list[pd.DataFrame], Y: np.ndarray, rows: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Long format over leads for a global direct model."""
    Xl, yl, ids = [], [], []
    for h, X in enumerate(Xs):
        Xl.append(X[rows])
        yl.append(Y[rows, h])
        ids.append(np.c_[np.flatnonzero(rows), np.full(rows.sum(), h)])
    return pd.concat(Xl, ignore_index=True), np.concatenate(yl), np.vstack(ids)


def fit_predict_gbm(Xs, Y, fit, pred, params: dict, target: str = "delta", engine: str = "lgbm", seed: int = 0):
    """Global direct GBM over all leads. target='delta' learns q(t+h) - q(t)."""
    Xf, yf, _ = stack(Xs, Y, fit)
    okf = ~np.isnan(yf) & Xf["q_l0"].notna().to_numpy()
    off_f = Xf["q_l0"].to_numpy() if target == "delta" else 0.0
    yt = (yf - off_f)[okf]
    if engine == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(verbose=-1, random_state=seed, **params)
    elif engine == "xgb":
        import xgboost as xgb
        m = xgb.XGBRegressor(random_state=seed, tree_method="hist", **params)
    else:
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(verbose=0, random_seed=seed, **params)
    m.fit(Xf[okf], yt)
    Xp, _, idp = stack(Xs, np.zeros((len(Xs[0]), len(Xs))), pred)
    p = m.predict(Xp) + (Xp["q_l0"].to_numpy() if target == "delta" else 0.0)
    P = np.full((len(Xs[0]), len(Xs)), np.nan)
    P[idp[:, 0], idp[:, 1]] = p
    return P, m


def fit_predict_ridge(Xs, Y, fit, pred, alphas=np.logspace(-3, 3, 13)):
    """Per-lead ridge ARX with causal forward-fill imputation of missing inputs."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import ColumnTransformer
    P = np.full(Y.shape, np.nan)
    for h, X in enumerate(Xs):
        X = X.ffill().fillna(0.0)
        num = [c for c in X.columns if c not in ("hour", "dow", "h")]
        ct = ColumnTransformer([("num", StandardScaler(), num),
                                ("cal", OneHotEncoder(handle_unknown="ignore"), ["hour", "dow"])])
        m = make_pipeline(ct, RidgeCV(alphas=alphas))
        ok = fit & ~np.isnan(Y[:, h])
        m.fit(X[ok], Y[ok, h])
        P[pred, h] = m.predict(X[pred])
    return P
