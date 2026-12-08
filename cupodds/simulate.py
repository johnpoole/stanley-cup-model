"""Monte Carlo simulation of the rest of the regular season and the playoffs.

Everything is vectorised across simulations with numpy, so 20,000 runs of a
full season take a few seconds.

Regular season: each remaining game is decided with the Elo win probability.
A share of games (ot_rate) go past regulation and give the loser one point.

Playoffs (current NHL format): in each conference the top 3 of each division
qualify, plus 2 wild cards. The better division winner plays the second
wild card, the other plays the first wild card, and 2nd plays 3rd in each
division. Series are best of seven, 2-2-1-1-1, with home ice to the team
with the better regular season record.

Uncertainty: Elo ratings are estimates. With rating_sd > 0 each simulation
draws its own "true" strength for every team around its Elo rating, which
keeps the odds from being overconfident.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .elo import EloModel
from .models import Game, Team

# Home team of each game in a best-of-seven: True = higher seed is home.
SERIES_HOME = [True, True, False, False, True, False, True]


@dataclass
class SimConfig:
    n_sims: int = 20_000
    ot_rate: float = 0.23        # share of NHL games decided in OT or a shootout
    rating_sd: float = 25.0      # per-simulation uncertainty in each team's rating
    seed: int | None = 42


@dataclass
class SimResult:
    teams: list[str]
    make_playoffs: np.ndarray
    win_round1: np.ndarray
    win_round2: np.ndarray
    win_conference: np.ndarray
    win_cup: np.ndarray
    mean_points: np.ndarray

    def table(self) -> list[dict]:
        rows = []
        for i, t in enumerate(self.teams):
            rows.append({
                "team": t,
                "proj_points": round(float(self.mean_points[i]), 1),
                "playoffs": float(self.make_playoffs[i]),
                "round2": float(self.win_round1[i]),
                "conf_final": float(self.win_round2[i]),
                "cup_final": float(self.win_conference[i]),
                "cup": float(self.win_cup[i]),
            })
        return sorted(rows, key=lambda r: (-r["cup"], -r["proj_points"]))


def current_standings(teams: list[Team], games: list[Game], season: int):
    """Points and regulation wins so far this regular season."""
    idx = {t.abbrev: i for i, t in enumerate(teams)}
    points = np.zeros(len(teams))
    reg_wins = np.zeros(len(teams))
    for g in games:
        if g.season != season or g.game_type != 2 or not g.is_final:
            continue
        if g.home not in idx or g.away not in idx:
            continue
        winner, loser = (g.home, g.away) if g.home_won else (g.away, g.home)
        points[idx[winner]] += 2
        if g.went_to_extra_time:
            points[idx[loser]] += 1
        else:
            reg_wins[idx[winner]] += 1
    return points, reg_wins


def _p_win(r_a, r_b, bonus):
    return 1.0 / (1.0 + 10 ** (-(r_a + bonus - r_b) / 400.0))


def series_win_prob(p_hi_home: np.ndarray, p_hi_away: np.ndarray) -> np.ndarray:
    """Probability the higher seed wins a best-of-seven (exact, vectorised).

    p_hi_home: chance the higher seed wins a home game; p_hi_away: an away game.
    """
    # state[(a, b)] = probability the series reaches a wins for the higher seed, b for the lower
    state = {(0, 0): np.ones_like(p_hi_home)}
    win = np.zeros_like(p_hi_home)
    for game_no in range(7):
        p = p_hi_home if SERIES_HOME[game_no] else p_hi_away
        nxt = {}
        for (a, b), prob in state.items():
            if a == 4 or b == 4:
                continue
            for (na, nb), q in (((a + 1, b), p), ((a, b + 1), 1 - p)):
                nxt[(na, nb)] = nxt.get((na, nb), 0) + prob * q
        for (a, b), prob in nxt.items():
            if a == 4:
                win = win + prob
        state = {k: v for k, v in nxt.items() if k[0] < 4 and k[1] < 4}
    return win


class Simulator:
    def __init__(self, teams: list[Team], games: list[Game], model: EloModel,
                 season: int, config: SimConfig | None = None):
        self.teams = teams
        self.abbrevs = [t.abbrev for t in teams]
        self.idx = {a: i for i, a in enumerate(self.abbrevs)}
        self.model = model
        self.season = season
        self.cfg = config or SimConfig()
        self.rng = np.random.default_rng(self.cfg.seed)

        self.points0, self.reg_wins0 = current_standings(teams, games, season)
        remaining = [g for g in games if g.season == season and g.game_type == 2
                     and not g.is_final and g.home in self.idx and g.away in self.idx]
        self.rem_home = np.array([self.idx[g.home] for g in remaining], dtype=int)
        self.rem_away = np.array([self.idx[g.away] for g in remaining], dtype=int)
        self.playoff_games_played = sum(1 for g in games if g.season == season
                                        and g.game_type == 3 and g.is_final)

        # conference -> [division A team indices, division B team indices]
        self.conferences: dict[str, list[np.ndarray]] = {}
        for conf in sorted({t.conference for t in teams}):
            divs = sorted({t.division for t in teams if t.conference == conf})
            if len(divs) != 2:
                raise ValueError(f"{conf} has {len(divs)} divisions; the bracket expects 2")
            self.conferences[conf] = [
                np.array([i for i, t in enumerate(teams) if t.division == d]) for d in divs
            ]

    # ------------------------------------------------------------ season

    def _draw_ratings(self) -> np.ndarray:
        base = np.array([self.model.rating(a) for a in self.abbrevs])
        n = self.cfg.n_sims
        if self.cfg.rating_sd > 0:
            return base + self.rng.normal(0, self.cfg.rating_sd, size=(n, len(base)))
        return np.tile(base, (n, 1))

    def _simulate_regular_season(self, R: np.ndarray):
        n, n_teams = R.shape
        points = np.tile(self.points0, (n, 1))
        reg_wins = np.tile(self.reg_wins0, (n, 1))
        if len(self.rem_home):
            h, a = self.rem_home, self.rem_away
            p_home = _p_win(R[:, h], R[:, a], self.model.config.home_ice)
            home_win = self.rng.random(p_home.shape) < p_home
            extra = self.rng.random(p_home.shape) < self.cfg.ot_rate
            H = np.zeros((len(h), n_teams)); H[np.arange(len(h)), h] = 1
            A = np.zeros((len(a), n_teams)); A[np.arange(len(a)), a] = 1
            hw, aw, ex = home_win.astype(float), (~home_win).astype(float), extra.astype(float)
            points += (2 * hw + aw * ex) @ H + (2 * aw + hw * ex) @ A
            reg_wins += (hw * (1 - ex)) @ H + (aw * (1 - ex)) @ A
        # Tiebreak: points, then regulation wins, then a coin flip.
        key = points * 1e4 + reg_wins * 10 + self.rng.random(points.shape)
        return points, key

    # ------------------------------------------------------------ playoffs

    def _series(self, R, key, a, b):
        """Play a series between team-index arrays a and b (one per sim). Returns winners."""
        rows = np.arange(len(a))
        a_hi = key[rows, a] >= key[rows, b]
        hi = np.where(a_hi, a, b)
        lo = np.where(a_hi, b, a)
        r_hi, r_lo = R[rows, hi], R[rows, lo]
        bonus = self.model.config.playoff_home_ice
        p = series_win_prob(_p_win(r_hi, r_lo, bonus), _p_win(r_hi, r_lo, -bonus))
        return np.where(self.rng.random(len(a)) < p, hi, lo)

    def _conference_bracket(self, R, key, divs, made, won1, won2):
        n = key.shape[0]
        rows = np.arange(n)
        seeds = []
        taken = np.zeros_like(key, dtype=bool)
        for d in divs:
            order = d[np.argsort(-key[:, d], axis=1)]       # (n, len(d)) team indices
            seeds.append(order[:, :3])
            taken[rows[:, None], order[:, :3]] = True
        conf = np.concatenate(divs)
        wc_key = np.where(taken[:, conf], -np.inf, key[:, conf])
        wc = conf[np.argsort(-wc_key, axis=1)[:, :2]]       # (n, 2): WC1, WC2

        for s in seeds:
            made[rows[:, None], s] = True
        made[rows[:, None], wc] = True

        d1, d2 = seeds
        d1_better = key[rows, d1[:, 0]] >= key[rows, d2[:, 0]]
        opp1 = np.where(d1_better, wc[:, 1], wc[:, 0])
        opp2 = np.where(d1_better, wc[:, 0], wc[:, 1])

        side_winners = []
        for d, opp in ((d1, opp1), (d2, opp2)):
            w_a = self._series(R, key, d[:, 0], opp)
            w_b = self._series(R, key, d[:, 1], d[:, 2])
            won1[rows, w_a] = True
            won1[rows, w_b] = True
            w = self._series(R, key, w_a, w_b)
            won2[rows, w] = True
            side_winners.append(w)
        return self._series(R, key, side_winners[0], side_winners[1])

    def run(self) -> SimResult:
        R = self._draw_ratings()
        points, key = self._simulate_regular_season(R)
        n, n_teams = points.shape
        rows = np.arange(n)
        made = np.zeros((n, n_teams), bool)
        won1 = np.zeros_like(made)
        won2 = np.zeros_like(made)
        won3 = np.zeros_like(made)
        champs = []
        for conf, divs in self.conferences.items():
            c = self._conference_bracket(R, key, divs, made, won1, won2)
            won3[rows, c] = True
            champs.append(c)
        if len(champs) != 2:
            raise ValueError("expected exactly two conferences")
        cup = self._series(R, key, champs[0], champs[1])
        won_cup = np.zeros_like(made)
        won_cup[rows, cup] = True
        return SimResult(self.abbrevs, made.mean(0), won1.mean(0), won2.mean(0),
                         won3.mean(0), won_cup.mean(0), points.mean(0))
