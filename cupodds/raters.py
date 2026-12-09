"""Team-strength models ("raters") behind one interface, so the simulator and the
backtest can swap them.

Each rater:
  fit(games)                         learn from the final games it is given
  predict(home, away) -> float       P(home team wins) for one game, point estimate
  draw(abbrevs, n, rng) -> Draw      n plausible "true" strength sets (one per simulation)
  probs(draw, h, a, per_sim)         P(home wins) and P(game goes past regulation)

Models
------
elo      Elo ratings (see elo.py). Uncertainty: fixed Gaussian noise (rating_sd).
poisson  Bayesian Poisson goals model, in the spirit of Maher (1982) and
         Dixon & Coles (1997): regulation goals for the home side are
         Poisson(exp(mu + home + att[home] + dfn[away])), and likewise for the
         away side without the home term. att and dfn get a Normal(0, prior_sd)
         prior (shrinks small samples toward average), and older games are
         down-weighted with an exponential half-life. Fitted by Newton's
         method to the posterior mode; the Laplace approximation (inverse
         Hessian) gives the posterior covariance, so each simulation draws
         correlated attack/defence values instead of using an arbitrary noise
         level. Regulation ties go to OT/shootout, where the stronger side
         has a modest edge.
blend    Weighted average of the two win probabilities.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np

from .elo import EloConfig, EloModel
from .models import Game

MAX_GOALS = 13          # P(13+ regulation goals) is negligible
OT_STRENGTH_SHARE = 0.6  # how much of the regulation edge carries into OT/shootout
DEFAULT_OT_RATE = 0.23


def _pick(M: np.ndarray, idx: np.ndarray, per_sim: bool) -> np.ndarray:
    """M is (sims, teams). per_sim: one team per sim -> (sims,). Else shared -> (sims, len(idx))."""
    if per_sim:
        return M[np.arange(len(idx)), idx]
    return M[:, idx]


# ===================================================================== Elo

@dataclass
class EloRater:
    config: EloConfig = field(default_factory=EloConfig)
    rating_sd: float = 25.0      # uncertainty in today's rating (Elo points)
    drift_sd: float = 0.0        # extra change over a full season (injuries, trades, form)
    ot_rate: float = DEFAULT_OT_RATE
    name: str = "elo"

    def fit(self, games: list[Game], as_of: str | None = None,
            season: int | None = None) -> "EloRater":
        self.model = EloModel(self.config)
        self.model.fit(games)
        if season is not None:
            self.model.new_season(season)   # summer regression if no games yet this season
        return self

    def predict(self, home: str, away: str, playoff: bool = False) -> float:
        bonus = self.config.playoff_home_ice if playoff else self.config.home_ice
        r = self.model.ratings
        return 1 / (1 + 10 ** (-(r.get(home, 1500) + bonus - r.get(away, 1500)) / 400))

    def strengths(self, abbrevs: list[str]) -> dict[str, float]:
        return {a: self.model.rating(a) for a in abbrevs}

    def draw(self, abbrevs, n, rng, horizon: float = 1.0):
        """horizon: share of a season still to be played (drift grows with it)."""
        base = np.array([self.model.ratings.get(a, 1500.0) for a in abbrevs])
        sd = np.sqrt(self.rating_sd ** 2 + self.drift_sd ** 2 * horizon)
        noise = rng.normal(0, sd, (n, len(base))) if sd > 0 else 0.0
        return {"R": np.tile(base, (n, 1)) + noise}

    def probs(self, D, h, a, per_sim, playoff=False):
        bonus = self.config.playoff_home_ice if playoff else self.config.home_ice
        diff = _pick(D["R"], h, per_sim) + bonus - _pick(D["R"], a, per_sim)
        p = 1 / (1 + 10 ** (-diff / 400))
        return p, np.full_like(p, self.ot_rate)


# ================================================================ Poisson

def _days(date: str) -> int:
    return dt.date.fromisoformat(date[:10]).toordinal()


def regulation_goals(g: Game) -> tuple[int, int]:
    """Goals in regulation: OT/SO games were tied after 60 minutes."""
    if g.went_to_extra_time:
        m = min(g.home_score, g.away_score)
        return m, m
    return g.home_score, g.away_score


def _poisson_pmf(lam: np.ndarray) -> np.ndarray:
    """pmf for k = 0..MAX_GOALS-1, stacked on a new last axis."""
    k = np.arange(MAX_GOALS)
    log_fact = np.cumsum(np.log(np.maximum(k, 1)))
    lam = np.maximum(lam, 1e-9)[..., None]
    return np.exp(k * np.log(lam) - lam - log_fact)


def outcome_probs(lam_h: np.ndarray, lam_a: np.ndarray):
    """P(home wins the game) and P(regulation tie) from two Poisson means."""
    ph, pa = _poisson_pmf(lam_h), _poisson_pmf(lam_a)
    cdf_a = np.cumsum(pa, axis=-1)
    p_reg_home = (ph[..., 1:] * cdf_a[..., :-1]).sum(-1)
    p_tie = (ph * pa).sum(-1)
    share = lam_h / (lam_h + lam_a)
    p_ot_home = 0.5 + OT_STRENGTH_SHARE * (share - 0.5)
    return p_reg_home + p_tie * p_ot_home, p_tie


@dataclass
class PoissonRater:
    half_life_days: float = 180.0
    prior_sd: float = 0.15
    uncertainty: bool = True
    cov_scale: float = 1.0       # inflate the Laplace posterior covariance
    drift_sd: float = 0.0        # extra change in log attack/defence over a full season
    name: str = "poisson"

    def fit(self, games: list[Game], as_of: str | None = None,
            season: int | None = None) -> "PoissonRater":
        final = [g for g in games if g.is_final]
        if not final:
            raise ValueError("no final games to fit")
        now = _days(as_of) if as_of else max(_days(g.date) for g in final)
        # Ignore games with negligible weight (and anything over ~4 seasons old).
        cutoff = now - min(5 * self.half_life_days, 4 * 365)
        final = [g for g in final if _days(g.date) >= cutoff]
        teams = sorted({g.home for g in final} | {g.away for g in final})
        self.teams = teams
        ti = {t: i for i, t in enumerate(teams)}
        T = len(teams)
        P = 2 + 2 * T                                       # mu, home, att[T], dfn[T]
        n = len(final)

        y = np.empty(2 * n)
        w = np.empty(2 * n)
        rows_att = np.empty(2 * n, int)
        rows_dfn = np.empty(2 * n, int)
        is_home = np.zeros(2 * n)
        for k, g in enumerate(final):
            hg, ag = regulation_goals(g)
            wt = 0.5 ** ((now - _days(g.date)) / self.half_life_days)
            y[2 * k], y[2 * k + 1] = hg, ag
            w[2 * k] = w[2 * k + 1] = wt
            rows_att[2 * k], rows_dfn[2 * k] = ti[g.home], ti[g.away]
            rows_att[2 * k + 1], rows_dfn[2 * k + 1] = ti[g.away], ti[g.home]
            is_home[2 * k] = 1.0
        X = np.zeros((2 * n, P))
        X[:, 0] = 1.0
        X[:, 1] = is_home
        X[np.arange(2 * n), 2 + rows_att] = 1.0
        X[np.arange(2 * n), 2 + T + rows_dfn] = 1.0

        prec = np.full(P, 1.0 / self.prior_sd ** 2)
        prec[:2] = 1e-4                                     # near-flat prior on mu and home
        beta = np.zeros(P)
        beta[0] = np.log(max(np.average(y, weights=w), 0.1))
        prev = getattr(self, "beta", None)
        if prev is not None and getattr(self, "teams_prev", None) == teams:
            beta = prev.copy()                              # warm start from the last fit
        for _ in range(50):
            lam = np.exp(X @ beta)
            grad = X.T @ (w * (y - lam)) - prec * beta
            H = (X * (w * lam)[:, None]).T @ X + np.diag(prec)
            step = np.linalg.solve(H, grad)
            beta += step
            if np.max(np.abs(step)) < 1e-7:
                break
        lam = np.exp(X @ beta)
        H = (X * (w * lam)[:, None]).T @ X + np.diag(prec)
        self.beta = beta
        self.teams_prev = teams
        self.cov = np.linalg.inv(H)
        self.ti = ti
        return self

    # parameters for a list of teams; unseen teams get the prior
    def _index(self, abbrevs):
        T = len(self.teams)
        return [self.ti.get(a, -1) for a in abbrevs], T

    def strengths(self, abbrevs) -> dict[str, tuple[float, float]]:
        idx, T = self._index(abbrevs)
        return {a: ((self.beta[2 + i], self.beta[2 + T + i]) if i >= 0 else (0.0, 0.0))
                for a, i in zip(abbrevs, idx)}

    def _lams(self, mu, home, att_h, dfn_h, att_a, dfn_a, playoff=False):
        return np.exp(mu + home + att_h + dfn_a), np.exp(mu + att_a + dfn_h)

    def predict(self, home: str, away: str, playoff: bool = False) -> float:
        s = self.strengths([home, away])
        (ah, dh), (aa, da) = s[home], s[away]
        lh, la = self._lams(self.beta[0], self.beta[1], ah, dh, aa, da)
        return float(outcome_probs(np.array(lh), np.array(la))[0])

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        s = self.strengths([home, away])
        (ah, dh), (aa, da) = s[home], s[away]
        lh, la = self._lams(self.beta[0], self.beta[1], ah, dh, aa, da)
        return float(lh), float(la)

    def draw(self, abbrevs, n, rng, horizon: float = 1.0):
        idx, T = self._index(abbrevs)
        if self.uncertainty:
            L = np.linalg.cholesky(self.cov_scale * self.cov + 1e-12 * np.eye(len(self.beta)))
            B = self.beta + rng.standard_normal((n, len(self.beta))) @ L.T
        else:
            B = np.tile(self.beta, (n, 1))
        att = np.zeros((n, len(abbrevs)))
        dfn = np.zeros((n, len(abbrevs)))
        for j, i in enumerate(idx):
            if i >= 0:
                att[:, j] = B[:, 2 + i]
                dfn[:, j] = B[:, 2 + T + i]
            elif self.uncertainty:                           # unseen team: prior draw
                att[:, j] = rng.normal(0, self.prior_sd, n)
                dfn[:, j] = rng.normal(0, self.prior_sd, n)
        if self.uncertainty and self.drift_sd > 0:
            s = self.drift_sd * np.sqrt(horizon)
            att = att + rng.normal(0, s, att.shape)
            dfn = dfn + rng.normal(0, s, dfn.shape)
        return {"mu": B[:, 0], "home": B[:, 1], "att": att, "dfn": dfn}

    def probs(self, D, h, a, per_sim, playoff=False):
        mu, home = D["mu"], D["home"]
        if not per_sim:
            mu, home = mu[:, None], home[:, None]
        lh, la = self._lams(mu, home, _pick(D["att"], h, per_sim), _pick(D["dfn"], h, per_sim),
                            _pick(D["att"], a, per_sim), _pick(D["dfn"], a, per_sim))
        return outcome_probs(lh, la)


# ================================================================== Blend

@dataclass
class BlendRater:
    elo: EloRater
    poisson: PoissonRater
    weight_poisson: float = 0.5
    name: str = "blend"

    def fit(self, games, as_of=None, season=None):
        self.elo.fit(games, season=season)
        self.poisson.fit(games, as_of)
        return self

    def predict(self, home, away, playoff=False):
        w = self.weight_poisson
        return (1 - w) * self.elo.predict(home, away, playoff) + w * self.poisson.predict(home, away, playoff)

    def draw(self, abbrevs, n, rng, horizon: float = 1.0):
        return {"elo": self.elo.draw(abbrevs, n, rng, horizon),
                "poisson": self.poisson.draw(abbrevs, n, rng, horizon)}

    def probs(self, D, h, a, per_sim, playoff=False):
        pe, _ = self.elo.probs(D["elo"], h, a, per_sim, playoff)
        pp, tie = self.poisson.probs(D["poisson"], h, a, per_sim, playoff)
        w = self.weight_poisson
        return (1 - w) * pe + w * pp, tie


def make_rater(name: str, params: dict | None = None):
    p = params or {}
    pe = p.get("elo", {})
    elo_cfg = EloConfig(**{k: v for k, v in pe.items() if k not in ("rating_sd", "drift_sd")})
    elo = EloRater(elo_cfg, rating_sd=pe.get("rating_sd", 25.0), drift_sd=pe.get("drift_sd", 0.0))
    poi = PoissonRater(**p.get("poisson", {}))
    if name == "elo":
        return elo
    if name == "poisson":
        return poi
    if name == "blend":
        return BlendRater(elo, poi, p.get("blend", {}).get("weight_poisson", 0.5))
    raise ValueError(f"unknown model {name!r}; use elo, poisson or blend")
