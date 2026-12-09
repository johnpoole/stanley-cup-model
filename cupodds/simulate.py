"""Monte Carlo simulation of the rest of the regular season and the playoffs.

Everything is vectorised across simulations with numpy.

Regular season: each remaining game is decided with the rater's win
probability, and goes past regulation (loser gets a point) with the rater's
OT probability.

Playoffs (current NHL format): in each conference the top 3 of each division
qualify, plus 2 wild cards. The better division winner plays the second
wild card, the other plays the first wild card, and 2nd plays 3rd in each
division. Series are best of seven, 2-2-1-1-1, with home ice to the team
with the better regular season record.

Uncertainty: ratings are estimates, so each simulation first draws its own
plausible "true" strength for every team from the rater (see raters.py),
which keeps the odds from being overconfident.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import Game, Team

# Home team of each game in a best-of-seven: True = higher seed is home.
SERIES_HOME = [True, True, False, False, True, False, True]


@dataclass
class SimConfig:
    n_sims: int = 20_000
    seed: int | None = 42
    chunk: int = 2_000           # simulations per batch (bounds memory use)
    # Confidence ranges: simulations come in groups of this size that share one draw of
    # team strengths. The spread of results between groups (minus the coin-flip noise
    # inside each group) shows how much the odds depend on how good teams really are.
    # 0 turns ranges off.
    group_size: int = 100
    range_z: float = 1.2816      # 80% range (10th to 90th percentile)


@dataclass
class SimResult:
    teams: list[str]
    make_playoffs: np.ndarray
    win_round1: np.ndarray
    win_round2: np.ndarray
    win_conference: np.ndarray
    win_cup: np.ndarray
    mean_points: np.ndarray
    ranges: dict | None = None   # column -> (low, high) arrays, if computed

    def table(self) -> list[dict]:
        rows = []
        for i, t in enumerate(self.teams):
            row = {
                "team": t,
                "proj_points": round(float(self.mean_points[i]), 1),
                "playoffs": float(self.make_playoffs[i]),
                "round2": float(self.win_round1[i]),
                "conf_final": float(self.win_round2[i]),
                "cup_final": float(self.win_conference[i]),
                "cup": float(self.win_cup[i]),
            }
            for col, (lo, hi) in (self.ranges or {}).items():
                row[f"{col}_lo"] = float(lo[i])
                row[f"{col}_hi"] = float(hi[i])
            rows.append(row)
        return sorted(rows, key=lambda r: (-r["cup"], -r["proj_points"]))


def _repeat(D, k: int, m: int):
    """Repeat each of k strength draws m times (keys starting with _ are shared, not per draw)."""
    if isinstance(D, dict):
        return {key: (v if key.startswith("_") else _repeat(v, k, m)) for key, v in D.items()}
    if isinstance(D, np.ndarray) and D.ndim >= 1 and D.shape[0] == k:
        return np.repeat(D, m, axis=0)
    return D


RANGE_COLS = ("playoffs", "round2", "conf_final", "cup_final", "cup")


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
    def __init__(self, teams: list[Team], games: list[Game], rater,
                 season: int, config: SimConfig | None = None):
        """rater: a fitted rater from raters.py. games: this season's schedule and results."""
        self.teams = teams
        self.abbrevs = [t.abbrev for t in teams]
        self.idx = {a: i for i, a in enumerate(self.abbrevs)}
        self.rater = rater
        self.season = season
        self.cfg = config or SimConfig()
        self.rng = np.random.default_rng(self.cfg.seed)

        self.points0, self.reg_wins0 = current_standings(teams, games, season)
        remaining = [g for g in games if g.season == season and g.game_type == 2
                     and not g.is_final and g.home in self.idx and g.away in self.idx]
        self.rem_home = np.array([self.idx[g.home] for g in remaining], dtype=int)
        self.rem_away = np.array([self.idx[g.away] for g in remaining], dtype=int)
        n_reg = sum(1 for g in games if g.season == season and g.game_type == 2)
        # share of the season still to come (regular season + about 1/8 extra for playoffs)
        self.horizon = (len(remaining) + 0.125 * n_reg) / (1.125 * n_reg) if n_reg else 1.0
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

    def _simulate_regular_season(self, D, n: int):
        n_teams = len(self.abbrevs)
        points = np.tile(self.points0, (n, 1))
        reg_wins = np.tile(self.reg_wins0, (n, 1))
        if len(self.rem_home):
            h, a = self.rem_home, self.rem_away
            if hasattr(self.rater, "simulate_games"):      # e.g. ratings that update as games are played
                home_win, extra = self.rater.simulate_games(D, h, a, self.rng)
            else:
                p_home, p_extra = self.rater.probs(D, h, a, per_sim=False)
                home_win = self.rng.random(p_home.shape) < p_home
                extra = self.rng.random(p_home.shape) < p_extra
            H = np.zeros((len(h), n_teams)); H[np.arange(len(h)), h] = 1
            A = np.zeros((len(a), n_teams)); A[np.arange(len(a)), a] = 1
            hw, aw, ex = home_win.astype(float), (~home_win).astype(float), extra.astype(float)
            points += (2 * hw + aw * ex) @ H + (2 * aw + hw * ex) @ A
            reg_wins += (hw * (1 - ex)) @ H + (aw * (1 - ex)) @ A
        # Tiebreak: points, then regulation wins, then a coin flip.
        key = points * 1e4 + reg_wins * 10 + self.rng.random(points.shape)
        return points, key

    # ------------------------------------------------------------ playoffs

    def _series(self, D, key, a, b):
        """Play a series between team-index arrays a and b (one per sim). Returns winners."""
        rows = np.arange(len(a))
        a_hi = key[rows, a] >= key[rows, b]
        hi = np.where(a_hi, a, b)
        lo = np.where(a_hi, b, a)
        p_home, _ = self.rater.probs(D, hi, lo, per_sim=True, playoff=True)
        p_lo_home, _ = self.rater.probs(D, lo, hi, per_sim=True, playoff=True)
        p = series_win_prob(p_home, 1 - p_lo_home)
        return np.where(self.rng.random(len(a)) < p, hi, lo)

    def _conference_bracket(self, D, key, divs, made, won1, won2):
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
            w_a = self._series(D, key, d[:, 0], opp)
            w_b = self._series(D, key, d[:, 1], d[:, 2])
            won1[rows, w_a] = True
            won1[rows, w_b] = True
            w = self._series(D, key, w_a, w_b)
            won2[rows, w] = True
            side_winners.append(w)
        return self._series(D, key, side_winners[0], side_winners[1])

    def _run_chunk(self, n):
        m = self.cfg.group_size
        if m and n % m == 0:
            k = n // m
            D = _repeat(self.rater.draw(self.abbrevs, k, self.rng, self.horizon), k, m)
        else:
            D = self.rater.draw(self.abbrevs, n, self.rng, self.horizon)
        points, key = self._simulate_regular_season(D, n)
        n_teams = points.shape[1]
        rows = np.arange(n)
        made = np.zeros((n, n_teams), bool)
        won1 = np.zeros_like(made)
        won2 = np.zeros_like(made)
        won3 = np.zeros_like(made)
        champs = []
        for conf, divs in self.conferences.items():
            c = self._conference_bracket(D, key, divs, made, won1, won2)
            won3[rows, c] = True
            champs.append(c)
        if len(champs) != 2:
            raise ValueError("expected exactly two conferences")
        cup = self._series(D, key, champs[0], champs[1])
        won_cup = np.zeros_like(made)
        won_cup[rows, cup] = True
        levels = (made, won1, won2, won3, won_cup)
        groups = None
        if m and n % m == 0:
            groups = [x.reshape(n // m, m, -1).mean(1) for x in levels]
        return [x.sum(0) for x in (*levels, points)], groups

    def run(self) -> SimResult:
        m = self.cfg.group_size
        chunk = max(m, self.cfg.chunk - self.cfg.chunk % m) if m else self.cfg.chunk
        total, groups = None, []
        left = self.cfg.n_sims
        while left > 0:
            n = min(chunk, left)
            part, g = self._run_chunk(n)
            total = part if total is None else [t + p for t, p in zip(total, part)]
            if g is not None:
                groups.append(g)
            left -= n
        avg = [t / self.cfg.n_sims for t in total]
        ranges = None
        if m and sum(len(g[0]) for g in groups) >= 20:
            ranges = {}
            for j, col in enumerate(RANGE_COLS):
                G = np.concatenate([g[j] for g in groups])        # (groups, teams)
                p = G.mean(0)
                # between-group variance minus the binomial noise within a group
                var = np.maximum(G.var(0, ddof=1) - p * (1 - p) / m, 0.0)
                # Build the range on the log-odds scale (delta method) so small chances
                # get a range that leans upward instead of being cut off at 0.
                q = np.clip(avg[j], 1e-4, 1 - 1e-4)
                lo_odds = np.log(q / (1 - q))
                half = self.cfg.range_z * np.sqrt(var) / (q * (1 - q))
                ranges[col] = (1 / (1 + np.exp(-(lo_odds - half))),
                               1 / (1 + np.exp(-(lo_odds + half))))
        return SimResult(self.abbrevs, *avg, ranges=ranges)
