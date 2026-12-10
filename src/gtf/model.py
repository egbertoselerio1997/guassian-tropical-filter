"""GTF forecasters: stage-1 demand initialisation + end-to-end least-squares learning through the censored filter.

GTFForecaster  : base GTF, variant gtf2 (state [l, k, f1, f2, S]).
GTFRForecaster : GTF-R (routed stochastic rain-input error, filter_r.py).
GTFWForecaster : GTF-W (runoff multiplier reverting to an antecedent-wetness index; optional runoff exponent).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, nnls

from .filter import gtf_run
from .filter_g import gtfg_run
from .filter_r import gtfr_run
from .harness import H
from .routing import Stage1, depression_queue, dwf_basis, expfilt, rain_features

TINY = 1e-9


class GTFForecaster:
    LOG = {"s0", "s1", "sm", "qlev", "qk", "pk0", "qf1", "qf2", "B"}

    def __init__(self, C=None, trop=True, fixed=None, learn_beta=True, rain_mode="lin", rain_kw=None, max_nfev=80,
                 warm=None, warm_init=None, warm_beta=True):
        self.C, self.trop = C, trop
        self.fixed = dict(self.default_fixed(), **(fixed or {}))
        self.learn_beta = learn_beta
        self.rain_mode, self.rain_kw = rain_mode, rain_kw
        self.max_nfev = max_nfev
        # warm start from a fitted (nested) model: shared parameters and routing gains start at its optimum,
        # new parameters at warm_init (near the nesting point), so the extension can only lower the training loss
        self.warm, self.warm_init = warm, dict(warm_init or {})
        self.warm_beta = warm_beta

    def default_fixed(self):
        return dict(qf2=TINY, phi2=0.5)

    def spec(self, sc, C, ubar):
        init = dict(s0=0.1 * sc, s1=0.1, sm=0.05 * sc, qlev=(0.01 * sc) ** 2, qk=0.01, rho_k=0.95, pk0=0.1,
                    qf1=(0.1 * sc) ** 2, phi1=0.6, qf2=(0.03 * sc) ** 2, phi2=0.97, B=10 * C)
        bnd = dict(s0=(1e-3 * sc, 2 * sc), s1=(1e-4, 5.0), sm=(1e-3 * sc, sc), qlev=(1e-8 * sc ** 2, 0.1 * sc ** 2),
                   qk=(1e-6, 1.0), rho_k=(0.0, 0.999), pk0=(1e-4, 10.0), qf1=(1e-6 * sc ** 2, sc ** 2),
                   phi1=(0.0, 0.95), qf2=(1e-8 * sc ** 2, sc ** 2), phi2=(0.5, 0.999), B=(1e-3 * C, 1e3 * C))
        return init, bnd

    def _run(self, q, v, u, d, want=None):
        n = q.size
        return gtf_run(q, d[:n], u[:n], self.C_, v["B"], self.m_, v["s0"], v["s1"], v["sm"], v["qlev"], v["qk"],
                       v["rho_k"], v["pk0"], v["qf1"], v["phi1"], v["qf2"], v["phi2"], H, self._kin(v, n),
                       float(v.get("om", 0.0)))

    def _kin(self, v, n):
        return np.zeros(n)

    def _u(self, v, beta, n):
        """Routed rain demand u = R beta (subclasses may make the dictionary R parameter-dependent)."""
        return self.R_[:n] @ beta

    def prepare(self, df, fit_rows):
        """Hook for subclasses (called after stage 1, before learning)."""

    def fit(self, df, Y, fit_rows, verbose=0):
        st1 = Stage1(rain_mode=self.rain_mode, rain_kw=self.rain_kw,
                     clock=getattr(self, "clock", "record")).fit(df, fit_rows, C=self.C, trop=self.trop)
        R, Zd = st1.design(df)
        self.R_, self.Zd_ = R, Zd
        self.beta_, self.gamma_ = st1.beta_.copy(), st1.gamma_.copy()
        self.C_, self.m_ = st1.C_, st1.m_
        if not np.isfinite(self.C_):
            self.fixed["B"] = np.inf
        self._Yfit = Y
        self.prepare(df, fit_rows)
        q_all = df.q.to_numpy(float)
        rows = np.flatnonzero(fit_rows)
        end = min(q_all.size, rows.max() + H + 1)  # causal filter: later data cannot affect fitted forecasts
        q = q_all[:end]
        d = Zd @ self.gamma_
        want = np.zeros(end, dtype=bool)
        want[rows] = True
        Yf = Y[rows]
        ok = ~np.isnan(Yf)
        sc = float(np.nanstd(q_all[fit_rows]))
        C = self.C_ if np.isfinite(self.C_) else sc
        ubar = float(np.mean((R @ self.beta_[:R.shape[1]])[fit_rows]))
        init, bnd = self.spec(sc, C, ubar)
        if self.warm is not None:
            for k in init:
                v0 = self.warm_init.get(k, self.warm.v_.get(k, init[k]))
                lo_, hi_ = bnd[k]
                init[k] = float(np.clip(v0, lo_ + 1e-6 * abs(lo_), hi_ - 1e-6 * abs(hi_)))
            if self.warm_beta:
                nw = min(self.warm.beta_.size, self.beta_.size)  # a longer warm vector: extra gains are dropped
                self.beta_[:nw] = self.warm.beta_[:nw]
        names = [k for k in init if k not in self.fixed]
        lg = [k in self.LOG for k in names]

        def to_p(x):
            return [np.exp(xi) if l_ else xi for l_, xi in zip(lg, x)]

        x0 = [np.log(init[k]) if l_ else init[k] for k, l_ in zip(names, lg)]
        lo = [np.log(bnd[k][0]) if l_ else bnd[k][0] for k, l_ in zip(names, lg)]
        hi = [np.log(bnd[k][1]) if l_ else bnd[k][1] for k, l_ in zip(names, lg)]
        nf = len(names)

        def res(x, beta):
            v = dict(zip(names, to_p(x[:nf])))
            v.update(self.fixed)
            P = self._run(q, v, self._u(v, beta, end), d, want)[0]
            e = P[rows] - Yf
            return np.where(ok & ~np.isnan(e), e, 0.0)[ok]

        # the loss is bimodal in B (spill, B -> 0, vs backlog, B >> C): start from both, keep the better fit
        starts = [x0]
        if "B" in names and self.warm is None:
            xs = list(x0)
            xs[names.index("B")] = np.log(0.01 * C)
            starts.append(xs)
        sol = None
        for xs in starts:
            s_ = least_squares(lambda x: res(x, self.beta_), xs, bounds=(lo, hi), max_nfev=self.max_nfev,
                               diff_step=1e-3, verbose=verbose)
            if sol is None or s_.cost < sol.cost:
                sol = s_
        x = sol.x
        if self.learn_beta:
            # joint refinement of the routing gains through the censored filter (E[min(C, X)] is smooth in beta)
            bs = np.maximum(np.abs(self.beta_), 0.05 * np.abs(self.beta_).max())
            z0 = np.r_[x, self.beta_ / bs]
            lo2, hi2 = np.r_[lo, np.zeros(bs.size)], np.r_[hi, np.full(bs.size, np.inf)]
            sol = least_squares(lambda z: res(z[:nf], z[nf:] * bs), np.clip(z0, lo2, hi2), bounds=(lo2, hi2),
                                max_nfev=self.max_nfev, diff_step=1e-3, verbose=verbose)
            x = sol.x[:nf]
            self.beta_ = sol.x[nf:] * bs
        self.v_ = dict(zip(names, to_p(x)))
        self.v_.update(self.fixed)
        self.sol_ = sol
        return self

    def predict(self, df, want=None):
        """(P, S, K): forecasts (n, H), filtered storage and a model-specific latent trace."""
        q = df.q.to_numpy(float)
        want = np.ones(q.size, dtype=bool) if want is None else want
        return self._run(q, self.v_, self._u(self.v_, self.beta_, q.size), self.Zd_ @ self.gamma_, want)


class GTFRForecaster(GTFForecaster):
    """GTF with routed stochastic rain-input error. taus: residence times of the error stores; tau = 0 is an
    instantaneous component; the others are learned within (0.5 tau, 3 tau)."""

    LOG = GTFForecaster.LOG | {"q_eta"} | {f"b{j}" for j in range(8)} | {f"tau{j}" for j in range(8)}

    def __init__(self, taus=(0.0, 4.0, 24.0), learn_s1=False, learn_kd=False, **kw):
        self.taus = tuple(taus)
        self.learn_s1, self.learn_kd = learn_s1, learn_kd
        super().__init__(**kw)

    def default_fixed(self):
        fx = dict(qf2=TINY, phi2=0.5)
        if not self.learn_s1:
            fx["s1"] = TINY
        if not self.learn_kd:
            fx["kd"] = 1.0
        fx.update({f"tau{j}": 0.0 for j, t in enumerate(self.taus) if t == 0})
        if not self.taus:
            fx.update(rho_kap=0.5, q_eta=TINY)
        return fx

    def prepare(self, df, fit_rows):
        self.r_ = df.rain.fillna(0.0).clip(lower=0).to_numpy(float)
        self.rbar_ = float(self.r_[fit_rows].mean())

    def spec(self, sc, C, ubar):
        init, bnd = super().spec(sc, C, ubar)
        for k in ("qf2", "phi2"):
            init.pop(k), bnd.pop(k)
        init.update(rho_kap=0.9, q_eta=0.5, kd=0.3)
        bnd.update(rho_kap=(0.0, 0.999), q_eta=(1e-4, 100.0), kd=(1e-3, 1.0))
        # gain scale: a unit-variance storm multiplier on the mean routed rain response
        bscale = max(ubar / max(self.rbar_, 1e-9), 1e-6)
        for j, t in enumerate(self.taus):
            init[f"b{j}"] = 0.3 * bscale
            bnd[f"b{j}"] = (1e-4 * bscale, 30 * bscale)
            if t > 0:
                init[f"tau{j}"] = t
                bnd[f"tau{j}"] = (0.5 * t, 3.0 * t)
        return init, bnd

    def _run(self, q, v, u, d, want=None):
        n = q.size
        want = np.ones(n, dtype=bool) if want is None else want
        J = len(self.taus)
        tau = np.array([v.get(f"tau{j}", 0.0) for j in range(J)])
        rho = np.where(tau > 0, np.exp(-1.0 / np.maximum(tau, 1e-9)), 0.0)
        b = np.array([v[f"b{j}"] for j in range(J)])
        return gtfr_run(q, d[:n], u[:n], self.r_[:n], want[:n], self.C_, v["B"], self.m_, v["s0"], v["s1"],
                        v["sm"], v["qlev"], v["qk"], v["rho_k"], v["pk0"], v["qf1"], v["phi1"], v["rho_kap"],
                        v["q_eta"], rho, b, v["kd"], H)


class GTFWForecaster(GTFForecaster):
    """GTF-W: wetness-dependent runoff generation inside the censored filter.

    The runoff-multiplier deviation k reverts to kin(t) = gam_w (2 W / (W + Wbar) - 1), W the unit-gain exponential
    rain index with residence time tau_w (IHACRES catchment wetness index), Wbar its fitting-block mean; so the
    expected runoff gain 1 + E[k] rises in wet and falls in dry antecedent conditions, while the filter still
    corrects k online. learn_alpha: rain enters the routing dictionary as r ** alpha. learn_wh: free half-saturation
    of the wetness response (Wh = wh Wbar). learn_om: soft crest q = min(X, C + om (X - C)).
    gam_w = 0, alpha = 1, om = 0 is the base GTF."""

    LOG = GTFForecaster.LOG | {"tau_w", "wh"}

    def __init__(self, learn_wet=True, learn_alpha=False, learn_wh=False, learn_om=False, **kw):
        self.learn_wet, self.learn_alpha, self.learn_wh, self.learn_om = learn_wet, learn_alpha, learn_wh, learn_om
        super().__init__(**kw)

    def default_fixed(self):
        fx = super().default_fixed()
        if not self.learn_wet:
            fx.update(gam_w=0.0, tau_w=24.0)
        if not self.learn_alpha:
            fx["alpha"] = 1.0
        if not self.learn_wh:
            fx["wh"] = 1.0
        if not self.learn_om:
            fx["om"] = 0.0
        return fx

    def prepare(self, df, fit_rows):
        self.r_ = df.rain.fillna(0.0).clip(lower=0).to_numpy(float)
        self.fit_rows_ = np.asarray(fit_rows, bool)
        self._cache = {}

    def spec(self, sc, C, ubar):
        init, bnd = super().spec(sc, C, ubar)
        init.update(gam_w=0.05, tau_w=24.0, alpha=1.0, wh=1.0, om=0.0)
        bnd.update(gam_w=(0.0, 0.999), tau_w=(0.2, 2000.0), alpha=(0.4, 1.6), wh=(1e-3, 1e3), om=(0.0, 0.9))
        return init, bnd

    def _kin(self, v, n):
        if v["gam_w"] == 0.0:
            return np.zeros(n)
        W = expfilt(self.r_, np.exp(-1.0 / v["tau_w"]))
        Wh = v.get("wh", 1.0) * W[self.fit_rows_].mean()  # half-saturation, relative to the mean index
        return (v["gam_w"] * (2.0 * W / (W + Wh + 1e-12) - 1.0))[:n]

    def _u(self, v, beta, n):
        a = float(v["alpha"])
        if a == 1.0:
            return self.R_[:n] @ beta
        if a not in self._cache:
            self._cache = {a: rain_features(self.r_ ** a)}
        return self._cache[a][:n] @ beta


FAST = (0, 1, 2, 3, 7, 8, 14, 15)  # instantaneous, lags 1-3, exp tau 1, 2, gamma-2 tau 1, 2
DP_GRID, E_GRID = (0.5, 1.0, 2.0, 3.0, 5.0), (0.05, 0.1, 0.2, 0.4, 0.8)


class GTFSForecaster(GTFWForecaster):
    """GTF-S, the static configuration (variant gtfws): GTF-W plus a surface depression store, a deterministic
    min-plus (Lindley) finite-buffer queue at the
    catchment surface that mirrors the stochastic storage queue at the plant:

        D_t = min(dp, (D_{t-1} - es)^+ + r_t),      o_t = ((D_{t-1} - es)^+ + r_t - dp)^+,

    dp the depression (initial-loss) capacity [mm], es its recovery (evaporation + infiltration) rate [mm/h]; the
    overflow o (fast impervious runoff) is routed through the fast kernels with gains beta_F >= 0:
    u = R(r^alpha) beta + R_F(o) beta_F. beta_F = 0 is GTF-W. Initialisation (training block only): (dp, es) on a grid
    and beta_F by NNLS of the warm model's multi-step residual on R_F(o) at the target hours."""

    LOG = GTFWForecaster.LOG | {"dp", "es"}

    def __init__(self, learn_surf=True, learn_season=False, **kw):
        self.learn_surf, self.learn_season = learn_surf, learn_season
        super().__init__(**kw)

    def default_fixed(self):
        fx = super().default_fixed()
        if not self.learn_surf:
            fx.update(dp=2.0, es=0.2)
        if not self.learn_season:
            fx["cs"] = 0.0
        return fx

    def spec(self, sc, C, ubar):
        init, bnd = super().spec(sc, C, ubar)
        init.update(dp=self.dp0_, es=self.es0_, cs=0.0)
        bnd.update(dp=(0.05, 50.0), es=(1e-3, 5.0), cs=(-3.0, 3.0))
        return init, bnd

    def _surf(self, dp, es, cs=0.0):
        key = (float(dp), float(es), float(cs))
        if key not in self._scache:
            n = self.r_.size
            loss = np.full(n, key[1]) if key[2] == 0.0 else key[1] * np.exp(key[2] * self.season_)
            self._scache = {key: rain_features(depression_queue(self.r_, key[0], loss))[:, FAST]}
        return self._scache[key]

    def prepare(self, df, fit_rows):
        super().prepare(df, fit_rows)
        self._scache = {}
        # potential-evaporation seasonality of the store's recovery: peaks at the summer solstice (day 172)
        self.season_ = np.cos(2 * np.pi * (df.index.dayofyear.to_numpy() - 172) / 365.25)
        nb = self.beta_.size
        self.dp0_, self.es0_, bF = 2.0, 0.2, np.zeros(len(FAST))
        if self.warm is not None and isinstance(self.warm, GTFSForecaster):
            self.dp0_, self.es0_ = self.warm.v_["dp"], self.warm.v_["es"]
            bF = self.warm.beta_[self.warm.nb_:].copy()
        elif self.warm is not None:
            P = self.warm.predict(df)[0]
            rows = np.flatnonzero(fit_rows)
            tgt = np.minimum(rows[:, None] + np.arange(1, H + 1)[None, :], self.r_.size - 1)
            E = self._Yfit[rows] - P[rows]
            ok = np.isfinite(E)
            best = np.inf
            for dp in DP_GRID:
                for es in E_GRID:
                    F = self._surf(dp, es)[tgt][ok]
                    b, rn = nnls(F, E[ok])
                    if rn < best:
                        best, self.dp0_, self.es0_, bF = rn, dp, es, b
        self.beta_ = np.r_[self.beta_, bF]
        self.nb_ = nb

    def _u(self, v, beta, n):
        u = super()._u(v, beta[:self.nb_], n)
        if not self.learn_surf and not np.any(beta[self.nb_:]):
            return u
        return u + self._surf(v["dp"], v["es"], v.get("cs", 0.0))[:n] @ beta[self.nb_:]


class GTF3Forecaster(GTFSForecaster):
    """GTF-A, the adaptive configuration (variant g3_aps): GTF-S on the generic engine (filter_g) with

    clock='civil' : the dry-weather pattern d is indexed by local civil time (EU summer time), the clock of water use;
    amp           : diurnal amplitude state a, loading the zero-mean harmonic part d~(t) of the pattern;
    phase         : diurnal phase state th [h], loading the hour-derivative d'(t) (d(t + th) ~ d + th d');
                    (a, th) make the pattern shape-invariant, d(t) + a d~(t) + th d'(t), with AR(1) dynamics;
    slow          : slow-runoff gain state ks on a unit-mean slow carrier s(t) (linear reservoir of r^alpha with
                    residence time tau_s): the event- and season-specific slow (RDII) response, learned online;
    f2            : slow AR residual (otherwise fixed off, as in GTF-S);
    ev='add'      : persistent rain-input error e_t = phi_e e_{t-1} + xi_t, Var xi_t = q_e u_t^2 (phi_e = 0 is the
                    white rain-scaled noise s1^2 u^2 already in w);
    ev='fast'     : the same state with a dry-weather floor, Var xi_t = q_e0 + q_e u_t^2 (fast heteroscedastic
                    residual);
    ev='gain'     : zero-mean fast storm gain kf_t = rho_f kf_{t-1} + xi_t loading u_t.
    With clock='record' and no extra states it is GTF-S (identical filter). GTF-A uses clock='civil', amp, phase
    and slow; the options f2 and ev are not part of GTF-A."""

    LOG = GTFSForecaster.LOG | {"q_a", "q_th", "q_s", "tau_s", "q_e", "q_e0", "q_kf"}

    def __init__(self, clock="civil", amp=False, phase=False, slow=False, f2=False, ev=None, **kw):
        self.clock, self.amp, self.phase, self.slow, self.f2, self.ev = clock, amp, phase, slow, f2, ev
        super().__init__(**kw)

    def default_fixed(self):
        fx = super().default_fixed()
        if self.f2:
            fx.pop("qf2", None)
            fx.pop("phi2", None)
        return fx

    def states(self):
        s = ["l", "k"] + ["ks"] * self.slow + ["a"] * self.amp + ["th"] * self.phase + ["f1"] + ["f2"] * self.f2
        s += ["e"] * (getattr(self, "ev", None) in ("add", "fast")) + ["kf"] * (getattr(self, "ev", None) == "gain")
        return s + ["S"]

    def spec(self, sc, C, ubar):
        init, bnd = super().spec(sc, C, ubar)
        if self.amp:
            init.update(rho_a=0.99, q_a=1e-4)
            bnd.update(rho_a=(0.0, 0.9999), q_a=(1e-9, 0.1))
        if self.phase:
            init.update(rho_th=0.99, q_th=1e-3)
            bnd.update(rho_th=(0.0, 0.9999), q_th=(1e-8, 1.0))
        if self.slow:
            init.update(rho_s=0.999, q_s=(0.01 * sc) ** 2, tau_s=48.0)
            bnd.update(rho_s=(0.0, 0.9999), q_s=(1e-8 * sc ** 2, sc ** 2), tau_s=(4.0, 2000.0))
        ev = getattr(self, "ev", None)
        if ev in ("add", "fast"):
            init.update(phi_e=0.5, q_e=1e-3)
            bnd.update(phi_e=(0.0, 0.99), q_e=(1e-10, 10.0))
            if ev == "fast":
                init.update(phi_e=0.6, q_e0=(0.05 * sc) ** 2)
                bnd.update(q_e0=(1e-8 * sc ** 2, sc ** 2))
        elif ev == "gain":
            init.update(rho_f=0.5, q_kf=1e-3)
            bnd.update(rho_f=(0.0, 0.99), q_kf=(1e-10, 10.0))
        return init, bnd

    def prepare(self, df, fit_rows):
        super().prepare(df, fit_rows)
        nh = self.Zd_.shape[1] // 2
        mask = np.ones(self.Zd_.shape[1])
        mask[[0, nh]] = 0.0
        self.Zh_ = self.Zd_ * mask
        self.dZ_ = dwf_basis(df.index, (nh - 1) // 2, self.clock, deriv=True)
        self._sk = None
        sc = float(np.nanstd(df.q.to_numpy(float)[fit_rows]))
        if self.warm is not None and self.f2 and self.warm.v_.get("qf2", TINY) <= 10 * TINY:
            self.warm_init.setdefault("qf2", (0.01 * sc) ** 2)
            self.warm_init.setdefault("phi2", 0.97)
        if self.warm is not None and getattr(self, "ev", None) is not None:
            # start the new state at a tenth of the white rain-scaled variance it can take over (s1^2 u^2)
            q0 = max(0.1 * float(self.warm.v_.get("s1", 0.1)) ** 2, 1e-6)
            self.warm_init.setdefault("q_kf" if self.ev == "gain" else "q_e", q0)
            if self.ev == "fast":
                # a fast residual taking a small share of the measurement-noise variance
                self.warm_init.setdefault("q_e0", 0.1 * float(self.warm.v_.get("sm", 0.05 * sc)) ** 2)

    def _scar(self, v, n):
        key = (float(v["tau_s"]), float(v["alpha"]))
        if key != self._sk:
            s = expfilt(self.r_ ** key[1], np.exp(-1.0 / key[0]))
            self._sc, self._sk = s / max(s[self.fit_rows_].mean(), 1e-12), key
        return self._sc[:n]

    def _run(self, q, v, u, d, want=None):
        n = q.size
        st = self.states()
        ns = len(st)
        G, F, Qv, P0, KIN = np.ones((n, ns)), np.ones(ns), np.zeros(ns), np.zeros(ns), np.zeros((n, ns))
        for i, s in enumerate(st):
            if s == "l":
                Qv[i], P0[i] = v["qlev"], 1e2 * v["s0"] ** 2
            elif s == "k":
                G[:, i], F[i], Qv[i], P0[i] = u[:n], v["rho_k"], v["qk"], v["pk0"]
                KIN[:, i] = (1.0 - v["rho_k"]) * self._kin(v, n)
            elif s == "S":
                continue
            else:
                rho, qq = {"ks": ("rho_s", "q_s"), "a": ("rho_a", "q_a"), "th": ("rho_th", "q_th"),
                           "f1": ("phi1", "qf1"), "f2": ("phi2", "qf2"), "e": ("phi_e", "q_e"),
                           "kf": ("rho_f", "q_kf")}[s]
                F[i], Qv[i] = v[rho], v[qq]
                P0[i] = Qv[i] / max(1e-9, 1.0 - F[i] ** 2)
                if s == "e":
                    ie = i
                elif s == "kf":
                    G[:, i] = u[:n]
                elif s == "ks":
                    G[:, i] = self._scar(v, n)
                elif s == "a":
                    G[:, i] = self.Zh_[:n] @ self.gamma_
                elif s == "th":
                    G[:, i] = self.dZ_[:n] @ self.gamma_
        Qm = np.tile(Qv, (n, 1))
        if "e" in st:
            Qm[:, ie] = v.get("q_e0", 0.0) + v["q_e"] * u[:n] ** 2
            P0[ie] = Qm[0, ie] / max(1e-9, 1.0 - F[ie] ** 2)
        return gtfg_run(q, d[:n] + u[:n], G, v["s0"] ** 2 + (v["s1"] * u[:n]) ** 2, F, Qm, KIN,
                        P0, self.C_, v["B"], self.m_, v["sm"], H, float(v.get("om", 0.0)))
