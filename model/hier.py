"""General hierarchical logistic skill model with player-level random effects.

    logit P(make_i) = logit(xFG_i) + sum of the player's active effects for shot i

Each shot switches on a fixed number of a player's parameters (e.g. career skill, the
season deviation for that shot's season, the zone deviation for that shot's zone). Every
parameter belongs to a variance group with its own sigma, estimated by maximizing the
Laplace-approximate marginal likelihood. All parameters are player-specific, so the
posterior splits into small independent blocks per player and fits quickly.

Specs used in the comparison:
    zone      = [u, v_zone]                       one skill per player, any seasons pooled
    linked    = [u, w_season, v_zone]             career skill + season deviation + zone
    linked, season_ar=True                        same, but season deviations are correlated over time
                                                  (AR(1): neighboring seasons share more than distant
                                                  ones), so long careers don't over-anchor recent seasons
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from xfg import FAMILIES


class HierSkill:
    def __init__(self, seasons=None, use_season=False, fixed_sigmas=None, season_ar=False):
        self.seasons = list(seasons or [])
        self.use_season = use_season
        self.season_ar = season_ar and use_season
        self.groups = ["career"] + (["season"] if use_season else []) + ["zone"]
        self.rho = 0.0
        # parameter layout per player: [u, w_s1..w_sS?, v_f1..v_fF]
        self.S = len(self.seasons) if use_season else 0
        self.F = len(FAMILIES)
        self.K = 1 + self.S + self.F
        self.group_of = np.r_[0, np.full(self.S, 1), np.full(self.F, len(self.groups) - 1)].astype(int)
        self.fixed = fixed_sigmas

    def _prior(self, sig, rho=0.0):
        """Prior precision matrix (K x K), shared by every player."""
        sig = np.asarray(sig, float)
        Q = np.diag(1.0 / sig[self.group_of] ** 2)
        if self.season_ar and self.S > 1:
            idx = np.arange(self.S)
            cov = sig[1] ** 2 * rho ** np.abs(idx[:, None] - idx[None, :])
            Q[1:1 + self.S, 1:1 + self.S] = np.linalg.inv(cov)
        return Q

    def _cols(self, df, players):
        pi = players.get_indexer(df.PLAYER_ID)
        fi = pd.Index(FAMILIES).get_indexer(df.family)
        cols = [np.zeros(len(df), int)]
        if self.use_season:
            si = pd.Index(self.seasons).get_indexer(df.season)
            cols.append(1 + si)
        cols.append(1 + self.S + fi)
        return pi, np.column_stack(cols)

    def _sums(self, vals):
        out = np.zeros((self.P, self.K))
        for c in range(self.C.shape[1]):
            np.add.at(out, (self.pi, self.C[:, c]), vals)
        return out

    def _hess(self, w, Q):
        H = np.zeros((self.P, self.K, self.K))
        m = self.C.shape[1]
        for a in range(m):
            for b in range(m):
                np.add.at(H, (self.pi, self.C[:, a], self.C[:, b]), w)
        return H + Q

    def _eta(self, theta):
        e = self.off.copy()
        for c in range(self.C.shape[1]):
            e += theta[self.pi, self.C[:, c]]
        return e

    def _mode(self, sig, theta=None, iters=60, rho=0.0):
        Q = self._prior(sig, rho)
        theta = np.zeros((self.P, self.K)) if theta is None else theta.copy()
        for _ in range(iters):
            p = expit(self._eta(theta))
            g = self._sums(self.y - p) - theta @ Q
            H = self._hess(p * (1 - p), Q)
            step = np.linalg.solve(H, g[..., None])[..., 0]
            theta += step
            if np.abs(step).max() < 1e-7:
                break
        p = expit(self._eta(theta))
        return theta, self._hess(p * (1 - p), Q), p, Q

    def _split(self, x):
        """Optimizer vector -> (sigmas, rho). rho is on a logit scale so it stays in (0, 1)."""
        if self.season_ar:
            return np.exp(x[:-1]), float(expit(x[-1]))
        return np.exp(x), 0.0

    def _neg_marg(self, x):
        sig, rho = self._split(x)
        theta, H, p, Q = self._mode(sig, getattr(self, "_warm", None), rho=rho)
        self._warm = theta
        ll = np.sum(self.y * np.log(p) + (1 - self.y) * np.log1p(-p))
        prior = -0.5 * np.einsum("pk,kl,pl->", theta, Q, theta) + 0.5 * self.P * np.linalg.slogdet(Q)[1]
        return -(ll + prior - 0.5 * np.linalg.slogdet(H)[1].sum())

    def fit(self, df):
        self.players = pd.Index(df.PLAYER_ID.unique())
        self.P = len(self.players)
        self.pi, self.C = self._cols(df, self.players)
        self.y = df.SHOT_MADE_FLAG.to_numpy(float)
        self.off = logit(np.clip(df.xfg.to_numpy(float), 1e-4, 1 - 1e-4))
        if self.fixed is None:
            x0 = np.log(np.full(len(self.groups), 0.1))
            if self.season_ar:
                x0 = np.r_[x0, 0.0]  # rho starts at 0.5
            simplex = np.vstack([x0] + [x0 + 0.5 * np.eye(len(x0))[i] for i in range(len(x0))])
            res = minimize(self._neg_marg, x0, method="Nelder-Mead",
                           options={"xatol": 2e-3, "fatol": 1e-2, "maxiter": 600, "initial_simplex": simplex})
            sig, self.rho = self._split(res.x)
            self.sigma = dict(zip(self.groups, sig))
        else:
            self.sigma = dict(zip(self.groups, self.fixed))
        sig = np.array([self.sigma[g] for g in self.groups])
        self.theta, H, _, _ = self._mode(sig, getattr(self, "_warm", None), rho=self.rho)
        self.cov = np.linalg.inv(H)
        x = np.log(sig) if not self.season_ar else np.r_[np.log(sig), logit(np.clip(self.rho, 1e-6, 1 - 1e-6))]
        self.marginal_loglik = -self._neg_marg(x)
        return self

    def slim(self):
        """Drop the training arrays before saving; prediction only needs players,
        seasons, theta and cov."""
        for a in ("pi", "C", "y", "off", "_warm"):
            if hasattr(self, a):
                delattr(self, a)
        return self

    def _new(self, df):
        pi, C = self._cols(df, self.players)
        known = pi >= 0
        if self.use_season:  # seasons not in training -> season effect 0 (unknown index -1)
            C[:, 1] = np.where(C[:, 1] >= 1, C[:, 1], -1)
        return pi, C, known

    def predict(self, df):
        pi, C, known = self._new(df)
        eta = logit(np.clip(df.xfg.to_numpy(float), 1e-4, 1 - 1e-4)).copy()
        for c in range(C.shape[1]):
            ok = known & (C[:, c] >= 0)
            eta[ok] += self.theta[pi[ok], C[ok, c]]
        return expit(eta)

    def predict_makes_interval(self, df, z=1.2816):
        p = self.predict(df)
        pi, C, known = self._new(df)
        w = p * (1 - p)
        rows = []
        for pid, idx in pd.Series(np.arange(len(df))).groupby(df.PLAYER_ID.values):
            idx = idx.to_numpy()
            var = w[idx].sum()
            if known[idx[0]]:
                g = np.zeros(self.K)
                for c in range(C.shape[1]):
                    ok = C[idx, c] >= 0
                    np.add.at(g, C[idx[ok], c], w[idx[ok]])
                var += g @ self.cov[pi[idx[0]]] @ g
            mu, sd = p[idx].sum(), np.sqrt(var)
            rows.append((pid, len(idx), df.SHOT_MADE_FLAG.values[idx].sum(), mu, mu - z * sd, mu + z * sd))
        return pd.DataFrame(rows, columns=["PLAYER_ID", "n", "makes", "pred", "lo", "hi"])
