"""Tuned state-of-the-art data-driven competitors under the common information set.

All tuning uses only the fitting block: an inner time-ordered split (first 75% inner-train, last 25%
inner-validation, inner-train targets truncated at the cut). Selected settings are refitted on the whole
fitting block. Models: Optuna-tuned LightGBM / XGBoost / CatBoost (global direct multi-horizon, delta or
level target as a tuned choice), a feed-forward network on the same features and a sequence-to-sequence
LSTM (past window encoder, known-future rain decoder).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baselines import lag_features, stack
from .harness import H, no_leak_targets
from .routing import expfilt as _expfilt


def rich_features(df: pd.DataFrame, extra: dict | None = None, horizon: int = H,
                  clock: str = "record") -> list[pd.DataFrame]:
    """lag_features + routed-rain stores evaluated at the target time t+h (admissible: rain <= t+h)
    + optional exogenous physics features (e.g. stage-1 demand) aligned at t+h."""
    Xs = lag_features(df, horizon, clock)
    r = df.rain.fillna(0.0).to_numpy(float)
    stores = {f"rs_e{t}": _expfilt(r, np.exp(-1 / t)) for t in (2, 6, 24, 72, 240)}
    stores.update({f"rs_g{t}": _expfilt(_expfilt(r, np.exp(-1 / t)), np.exp(-1 / t)) for t in (1, 2, 4)})
    if extra:
        stores.update(extra)
    S = pd.DataFrame(stores, index=df.index)
    for h, X in enumerate(Xs, start=1):
        for c in S.columns:
            X[c + "_th"] = S[c].shift(-h)
    return Xs


def inner_split(df, fit, frac=0.75):
    rows = np.flatnonzero(fit)
    cut = df.index[rows[int(frac * rows.size)]]
    tr = fit & (df.index < cut).astype(bool)
    va = fit & (df.index >= cut).astype(bool)
    return tr, va, cut


def _rmse_q(P, Y):
    ok = ~np.isnan(P) & ~np.isnan(Y)
    e = np.where(ok, P - Y, np.nan)
    return float(np.nanmean(np.sqrt(np.nanmean(e ** 2, axis=0))))


def _gbm(engine, params, seed=0):
    if engine == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(verbose=-1, random_state=seed, n_jobs=8, **params)
    if engine == "xgb":
        import xgboost as xgb
        return xgb.XGBRegressor(random_state=seed, tree_method="hist", n_jobs=8, **params)
    from catboost import CatBoostRegressor
    return CatBoostRegressor(verbose=0, random_seed=seed, thread_count=8, **params)


def _space(trial, engine):
    if engine == "lgbm":
        return dict(num_leaves=trial.suggest_int("num_leaves", 7, 255, log=True),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    min_child_samples=trial.suggest_int("min_child_samples", 5, 300, log=True),
                    subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True))
    if engine == "xgb":
        return dict(max_depth=trial.suggest_int("max_depth", 3, 10),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                    min_child_weight=trial.suggest_float("min_child_weight", 1, 300, log=True),
                    subsample=trial.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True))
    return dict(depth=trial.suggest_int("depth", 4, 10),
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.1, 30, log=True),
                min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 1, 200, log=True))


def _fit_gbm(engine, params, Xs, Y, rows, target, n_est, Xs_va=None, Y_va=None, rows_va=None, seed=0):
    Xf, yf, _ = stack(Xs, Y, rows)
    ok = ~np.isnan(yf) & Xf["q_l0"].notna().to_numpy()
    off = Xf["q_l0"].to_numpy() if target == "delta" else 0.0
    yt = (yf - off)[ok]
    p = dict(params)
    key = "iterations" if engine == "cat" else "n_estimators"
    p[key] = n_est
    m = _gbm(engine, p, seed)
    if Xs_va is None:
        m.fit(Xf[ok], yt)
        return m
    Xv, yv, _ = stack(Xs_va, Y_va, rows_va)
    okv = ~np.isnan(yv) & Xv["q_l0"].notna().to_numpy()
    offv = Xv["q_l0"].to_numpy() if target == "delta" else 0.0
    ev = (Xv[okv], (yv - offv)[okv])
    if engine == "lgbm":
        import lightgbm as lgb
        m.fit(Xf[ok], yt, eval_set=[ev], callbacks=[lgb.early_stopping(100, verbose=False)])
        best = m.best_iteration_
    elif engine == "xgb":
        m.set_params(early_stopping_rounds=100)
        m.fit(Xf[ok], yt, eval_set=[ev], verbose=False)
        best = m.best_iteration + 1
    else:
        m.fit(Xf[ok], yt, eval_set=ev, early_stopping_rounds=100)
        best = m.get_best_iteration() + 1
    return m, max(best, 10)


def _predict_gbm(m, Xs, rows, target):
    Xp, _, idp = stack(Xs, np.zeros((len(Xs[0]), len(Xs))), rows)
    p = m.predict(Xp) + (Xp["q_l0"].to_numpy() if target == "delta" else 0.0)
    P = np.full((len(Xs[0]), len(Xs)), np.nan)
    P[idp[:, 0], idp[:, 1]] = p
    return P


def tuned_gbm(engine, df, Xs, Yfit, fit, pred, n_trials=40, seed=0, log=None):
    """Optuna TPE on the inner split; returns (P on pred rows, best settings)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tr, va, cut = inner_split(df, fit)
    Ytr = no_leak_targets(df, tr, cut)
    Yva = np.where(va[:, None], Yfit, np.nan)

    def obj(trial):
        target = trial.suggest_categorical("target", ["delta", "level"])
        params = _space(trial, engine)
        m, best = _fit_gbm(engine, params, Xs, Ytr, tr, target, 3000, Xs, Yva, va, seed)
        trial.set_user_attr("best_iter", best)
        return _rmse_q(_predict_gbm(m, Xs, va, target), Yva)

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj, n_trials=n_trials)
    bp = dict(st.best_params)
    target = bp.pop("target")
    if engine == "lgbm":
        bp["subsample_freq"] = 1
    n_est = int(st.best_trial.user_attrs["best_iter"] * 1.25)
    m = _fit_gbm(engine, bp, Xs, Yfit, fit, target, n_est, seed=seed)
    info = dict(engine=engine, target=target, n_est=n_est, inner_rmse=st.best_value, **bp)
    if log:
        log(info)
    return _predict_gbm(m, Xs, pred, target), info


# ----------------------------------------------------------------------------- neural competitors

def _design_matrix(Xs):
    """Per-issue-time flat design (n, p): all lead tables concatenated, NaN -> causal ffill -> 0 + masks."""
    cols = []
    for h, X in enumerate(Xs):
        X = X.drop(columns=["h"])
        if h > 0:  # past-only columns are identical across leads
            X = X[[c for c in X.columns if c.startswith(("r_t", "r_fut", "q_s", "hour", "dow", "doy", "rs_"))]]
        cols.append(X.add_suffix(f"_{h}"))
    D = pd.concat(cols, axis=1)
    miss = D.isna().any(axis=0)
    M = D.loc[:, miss].isna().astype(float).add_suffix("_na")
    return pd.concat([D.ffill().fillna(0.0), M], axis=1).to_numpy(np.float32)


def _train_torch(model, Xtr, Ytr, Xva, Yva, lr, wd, epochs=200, patience=15, bs=256, seed=0):
    import torch
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, state, bad, best_ep = np.inf, None, 0, 1
    n = Xtr[0].shape[0]
    g = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        perm = g.permutation(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            yb = Ytr[b]
            mk = ~torch.isnan(yb)
            out = model(*[x[b] for x in Xtr])
            loss = ((out - torch.nan_to_num(yb)) ** 2 * mk).sum() / mk.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            out = model(*Xva)
            mk = ~torch.isnan(Yva)
            vl = float((((out - torch.nan_to_num(Yva)) ** 2) * mk).sum() / mk.sum())
        if vl < best - 1e-6:
            best, bad, best_ep = vl, 0, ep + 1
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model, best, best_ep


class _MLP:
    def __init__(self, p, hidden, depth, dropout):
        import torch.nn as nn
        layers, d = [], p
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, H))
        self.net = nn.Sequential(*layers)


def _seq_tensors(df, rows, L=72, scale=None):
    """Encoder (L past hours: q, observed flag, rain, hour sin/cos) and decoder (H future: rain, hour sin/cos)."""
    q = df.q.to_numpy(float)
    r = df.rain.fillna(0.0).to_numpy(float)
    qs = pd.Series(q).ffill().fillna(np.nanmean(q)).to_numpy()
    mu, sd = scale
    hr = df.index.hour.to_numpy()
    hs, hc = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    we = (df.index.dayofweek.to_numpy() >= 5).astype(float)
    n = q.size
    idx = np.flatnonzero(rows)
    enc_i = idx[:, None] + np.arange(-L + 1, 1)[None, :]
    dec_i = idx[:, None] + np.arange(1, H + 1)[None, :]
    enc_i = np.clip(enc_i, 0, n - 1)
    dec_i = np.clip(dec_i, 0, n - 1)
    enc = np.stack([(qs[enc_i] - mu) / sd, np.isnan(q[enc_i]).astype(float), r[enc_i], hs[enc_i], hc[enc_i],
                    we[enc_i]], axis=-1)
    dec = np.stack([r[dec_i], hs[dec_i], hc[dec_i], we[dec_i]], axis=-1)
    return enc.astype(np.float32), dec.astype(np.float32), (qs[idx] - mu) / sd


def neural(kind, df, Xs, Yfit, fit, pred, seed=0, log=None, grid=None):
    """kind in {'mlp', 'lstm'}; small grid search on the inner split, refit on fit rows with the selected
    configuration and epoch count. Targets are standardised deltas q(t+h) - q(t)."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(8)
    tr, va, cut = inner_split(df, fit)
    Ytr = no_leak_targets(df, tr, cut)
    Yva = np.where(va[:, None], Yfit, np.nan)
    q = df.q.to_numpy(float)
    mu, sd = float(np.nanmean(q[fit])), float(np.nanstd(q[fit]))

    if kind == "mlp":
        D = _design_matrix(Xs)
        # columns constant on the fitting rows (e.g. a missingness flag never raised in training) carry no learnable
        # signal; standardising them by ~0 would blow up any later non-zero value, so they are dropped
        dsd = D[fit].std(0)
        D = D[:, dsd > 1e-8]
        dm, ds = D[fit].mean(0), D[fit].std(0)
        D = (D - dm) / ds

        def tensors(rows, Y):
            x = torch.tensor(D[rows])
            y = torch.tensor(((Y[rows] - q[rows][:, None]) / sd).astype(np.float32))
            return (x,), y

        def build(cfg):
            mod = _MLP(D.shape[1], cfg["hidden"], cfg["depth"], cfg["dropout"]).net
            return mod

        grid = grid or [dict(hidden=hd, depth=dp, dropout=do, lr=1e-3, wd=wd)
                        for hd in (128, 256) for dp in (2, 3) for do in (0.1,) for wd in (1e-4, 1e-2)]
    else:
        def tensors(rows, Y):
            e, d, q0 = _seq_tensors(df, rows, scale=(mu, sd))
            y = torch.tensor(((Y[rows] - q[rows][:, None]) / sd).astype(np.float32))
            return (torch.tensor(e), torch.tensor(d)), y

        class S2S(nn.Module):
            def __init__(self, hidden, dropout):
                super().__init__()
                self.enc = nn.LSTM(6, hidden, batch_first=True)
                self.dec = nn.LSTM(4, hidden, batch_first=True)
                self.drop = nn.Dropout(dropout)
                self.out = nn.Linear(hidden, 1)

            def forward(self, e, d):
                _, st = self.enc(e)
                o, _ = self.dec(d, st)
                return self.out(self.drop(o)).squeeze(-1)

        def build(cfg):
            return S2S(cfg["hidden"], cfg["dropout"])

        grid = grid or [dict(hidden=hd, dropout=do, lr=lr, wd=1e-4) for hd in (32, 64, 128) for do in (0.0, 0.2)
                        for lr in (2e-3,)]

    Xtr, ytr = tensors(tr, Ytr)
    Xva, yva = tensors(va, Yva)
    best = (np.inf, None, None)
    for cfg in grid:
        mod, vl, ep = _train_torch(build(cfg), Xtr, ytr, Xva, yva, cfg["lr"], cfg["wd"], seed=seed)
        if log:
            log(dict(kind=kind, **cfg, inner_mse=vl, epochs=ep))
        if vl < best[0]:
            best = (vl, cfg, ep)
    cfg, ep = best[1], best[2]
    Xf, yf = tensors(fit, Yfit)
    import torch as _t
    _t.manual_seed(seed)
    mod = build(cfg)
    opt = _t.optim.AdamW(mod.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    g = np.random.default_rng(seed)
    n = yf.shape[0]
    for _ in range(max(1, int(round(ep * 1.25)))):
        mod.train()
        perm = g.permutation(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            mk = ~_t.isnan(yf[b])
            out = mod(*[x[b] for x in Xf])
            loss = ((out - _t.nan_to_num(yf[b])) ** 2 * mk).sum() / mk.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    mod.eval()
    Xp, _ = tensors(pred, np.zeros((q.size, H)))
    with _t.no_grad():
        out = mod(*Xp).numpy()
    P = np.full((q.size, H), np.nan)
    P[pred] = out * sd + q[pred][:, None]
    return P, dict(kind=kind, epochs=ep, inner_mse=best[0], **cfg)
