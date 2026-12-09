"""Expected goals (xG) and goaltending from MoneyPuck, as rating adjustments.

Data: MoneyPuck.com team game-by-game file (free for non-commercial use; credit
MoneyPuck.com wherever results are shown). One row per team, game and situation.
    data/moneypuck/all_teams.csv
    https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv

Two team stats, each measured from games played before a given date:
  xg     5-on-5 expected-goals share, score-and-venue adjusted:
         xGF / (xGF + xGA). Process stat: how much of the dangerous play a team owns.
  gsax   goals saved above expected per game, all situations: xGA - GA.
         Goaltending (plus finishing luck against). Very noisy, so it gets shrunk hard.

Estimation (both stats, same method). Older games count less (exponential half-life,
so last season still counts early in this one). For each team: weighted mean m,
effective games n = (sum w)^2 / sum w^2. Per-game noise variance s2 is measured from
the spread of games around each team's own mean. Between teams, the observed spread is
talent + noise, so talent variance tau2 = var(m) - mean(s2 / n) (method of moments).
Each team's estimate is shrunk toward the league mean by tau2 / (tau2 + s2 / n), then
expressed in talent standard deviations: z = shrunk deviation / tau. A team with few
games, or a stat that is mostly noise, ends up near 0. The rating adjustment is
beta * z Elo points; beta is chosen by leave-one-season-out backtesting.
"""
from __future__ import annotations

import csv
import datetime as dt
from collections import defaultdict
from pathlib import Path

import numpy as np

FEATURES = ("xg", "gsax")
MP_ALIASES = {"T.B": "TBL", "N.J": "NJD", "L.A": "LAK", "S.J": "SJS",
              "ARI": "UTA", "PHX": "UTA"}


def _date(s: str) -> str:
    s = s.strip()
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 and s.isdigit() else s[:10]


def load_moneypuck(data_dir: Path) -> list[dict]:
    """One record per team-game: date, team, playoff flag, xg share (5v5) and gsax."""
    path = Path(data_dir) / "moneypuck" / "all_teams.csv"
    if not path.exists():
        raise SystemExit(f"No MoneyPuck file at {path}. Download all_teams.csv from "
                         "moneypuck.com/data.htm (team game-by-game) into data/moneypuck/.")
    rows: dict[tuple, dict] = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            sit = r.get("situation")
            if sit not in ("all", "5on5"):
                continue
            team = MP_ALIASES.get(r["team"], r["team"])
            key = (r["gameId"], team)
            rec = rows[key]
            rec.update(game_id=int(r["gameId"]), team=team, date=_date(r["gameDate"]),
                       season=int(r["season"]), playoff=r.get("playoffGame", "0") in ("1", "1.0"))
            if sit == "5on5":
                f = float(r["scoreVenueAdjustedxGoalsFor"])
                a = float(r["scoreVenueAdjustedxGoalsAgainst"])
                rec["xg"] = f / (f + a) if f + a > 0 else 0.5
            else:
                rec["gsax"] = float(r["xGoalsAgainst"]) - float(r["goalsAgainst"])
    out = [r for r in rows.values() if "xg" in r and "gsax" in r]
    out.sort(key=lambda r: (r["date"], r["game_id"]))
    return out


def _days(a: str, b: str) -> int:
    return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days


class Records:
    """Team-game stats as arrays, for fast as-of-date estimates."""

    def __init__(self, records: list[dict]):
        self.teams = sorted({r["team"] for r in records})
        idx = {t: i for i, t in enumerate(self.teams)}
        self.day = np.array([dt.date.fromisoformat(r["date"]).toordinal() for r in records])
        self.team = np.array([idx[r["team"]] for r in records])
        self.vals = {f: np.array([r[f] for r in records], dtype=float) for f in FEATURES}

    def scores(self, before: str, teams: list[str], half_life: float = 180.0,
               feature: str = "xg") -> dict[str, float]:
        """Shrunk talent z-score per team from games strictly before `before`."""
        b = dt.date.fromisoformat(before).toordinal()
        age = b - self.day
        w_all = 0.5 ** (age / half_life)
        keep = (age > 0) & (w_all > 1e-3)
        if not keep.any():
            return {t: 0.0 for t in teams}
        w, ti, x = w_all[keep], self.team[keep], self.vals[feature][keep]
        k = len(self.teams)
        sw = np.bincount(ti, w, k); sw2 = np.bincount(ti, w * w, k); swx = np.bincount(ti, w * x, k)
        have = sw > 0
        if have.sum() < 4:
            return {t: 0.0 for t in teams}
        m = np.where(have, swx / np.where(have, sw, 1), 0.0)
        neff = np.where(have, sw ** 2 / np.where(have, sw2, 1), 0.0)
        s2 = float(np.sum(w * (x - m[ti]) ** 2) / np.sum(w))     # per-game noise variance
        present = [self.teams.index(t) for t in teams if t in self.teams and have[self.teams.index(t)]]
        mm = m[present]
        mu = float(mm.mean())
        noise = float(np.mean(s2 / neff[present]))
        tau2 = max(float(mm.var()) - noise, 1e-4 * float(mm.var()) + 1e-12)
        tau = np.sqrt(tau2)
        out = {t: 0.0 for t in teams}
        for i in present:
            r = tau2 / (tau2 + s2 / neff[i])
            out[self.teams[i]] = float(r * (m[i] - mu) / tau)
        return out


class RatingBoost:
    """Wrap a fitted rater: add a fixed Elo-point boost per team to every simulated game
    (or to playoff games only)."""

    def __init__(self, rater, boost: dict[str, float], playoffs_only: bool = False):
        self.rater = rater
        self.boost = boost
        self.playoffs_only = playoffs_only

    def draw(self, abbrevs, n, rng, horizon: float = 1.0):
        D = self.rater.draw(abbrevs, n, rng, horizon)
        D["_boost"] = np.array([self.boost.get(a, 0.0) for a in abbrevs])
        return D

    def probs(self, D, h, a, per_sim, playoff=False):
        if self.playoffs_only and not playoff:
            return self.rater.probs(D, h, a, per_sim, playoff)
        D2 = dict(D)
        if "elo" in D:                                   # blend
            D2["elo"] = {**D["elo"], "R": D["elo"]["R"] + D["_boost"]}
        else:
            D2["R"] = D["R"] + D["_boost"]
        return self.rater.probs(D2, h, a, per_sim, playoff)


def boosts(z: dict[str, dict[str, float]], betas: dict[str, float]) -> dict[str, float]:
    teams = set().union(*[set(v) for v in z.values()])
    return {t: sum(betas.get(f, 0.0) * z[f].get(t, 0.0) for f in z) for t in teams}


# ------------------------------------------------------------------ game-level test

BETA_GRID = {"xg": (0, 10, 20, 30, 45, 60, 80), "gsax": (0, 5, 10, 20, 30, 45)}


def game_test(games, records, seasons, params, half_life=180.0, refit_days=7, log=print):
    """Pre-game log loss on every game of `seasons` with Elo/blend + beta * (z_home - z_away).

    Base probabilities come from the walk-forward blend (no peeking). Stats are measured
    from games before each week's start. beta is chosen leave-one-season-out.
    """
    from .backtest import walk_forward
    base = walk_forward("blend", games, seasons, params, refit_days)
    targets = sorted([g for g in games if g.season in seasons and g.is_final and g.game_id in base],
                     key=lambda g: (g.date, g.game_id))
    zcache: dict[str, dict] = {}
    rows = []                                   # (season, d0, dz_xg, dz_gsax, y)
    week_start = None
    for g in targets:
        if week_start is None or _days(week_start, g.date) >= refit_days:
            week_start = g.date
            teams = sorted({x.home for x in targets} | {x.away for x in targets})
            zcache = {f: records.scores(week_start, teams, half_life, f) for f in FEATURES}
        p0 = min(max(base[g.game_id], 1e-4), 1 - 1e-4)
        d0 = 400 * np.log10(p0 / (1 - p0))
        rows.append((g.season, d0,
                     zcache["xg"].get(g.home, 0) - zcache["xg"].get(g.away, 0),
                     zcache["gsax"].get(g.home, 0) - zcache["gsax"].get(g.away, 0),
                     1.0 if g.home_won else 0.0))
    A = np.array(rows)
    S, D0, DX, DG, Y = A.T

    def ll(bx, bg, mask):
        p = 1 / (1 + 10 ** (-(D0[mask] + bx * DX[mask] + bg * DG[mask]) / 400))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-np.mean(Y[mask] * np.log(p) + (1 - Y[mask]) * np.log(1 - p)))

    grid = [(bx, bg) for bx in BETA_GRID["xg"] for bg in BETA_GRID["gsax"]]
    allm = np.ones(len(Y), bool)
    table = {(bx, bg): ll(bx, bg, allm) for bx, bg in grid}
    held = []
    for s in sorted(set(S)):
        tr, te = S != s, S == s
        bx, bg = min(grid, key=lambda b: ll(*b, tr))
        held.append((int(s), bx, bg, ll(0, 0, te), ll(bx, bg, te), int(te.sum())))
    return {"table": table, "held": held, "n": len(Y)}


def print_game_test(res, log=print):
    log(f"\n== Game-level log loss, {res['n']:,} games (lower is better; base = current model) ==")
    log("  rows: xG weight, columns: goaltending weight (Elo points per talent SD)")
    log("  xg\\gsax " + "".join(f"{b:>8d}" for b in BETA_GRID["gsax"]))
    for bx in BETA_GRID["xg"]:
        log(f"  {bx:7d} " + "".join(f"{res['table'][(bx, bg)]:8.4f}" for bg in BETA_GRID["gsax"]))
    log("\n  Held-out seasons (weights chosen on the other seasons):")
    tot0 = tot1 = n = 0
    for s, bx, bg, l0, l1, k in res["held"]:
        log(f"  {s}  xg {bx:3d} gsax {bg:3d}   {l0:.4f} -> {l1:.4f}   ({k} games)")
        tot0 += l0 * k; tot1 += l1 * k; n += k
    log(f"  all     {tot0 / n:.4f} -> {tot1 / n:.4f}")


# ---------------------------------------------------------------- season-level test

SEASON_GRID = [(bx, bg) for bx in (0, 20, 40, 60) for bg in (0, 10, 25)]


def season_test(teams_by_season, games, records, seasons, fracs, params, grid=SEASON_GRID,
                half_life=180.0, n_sims=3000, log=print):
    """Season checkpoints: ratings and stats as of each date, rest of season + playoffs
    simulated, scored on John's correct-picks metric and log loss. Same random numbers
    for every weight pair, so differences are not simulation noise."""
    from .backtest import actual_outcomes, as_of, build, checkpoint_date, score_table, _fit
    from .simulate import SimConfig, Simulator
    out = defaultdict(list)                  # (bx, bg) -> [SeasonScore]
    for season in seasons:
        actual = actual_outcomes(games, season)
        if not any(r == 4 for r in actual.values()):
            log(f"  {season}: no completed playoffs, skipped")
            continue
        teams = teams_by_season[season]
        abbrevs = [t.abbrev for t in teams]
        if len({t.conference for t in teams}) != 2:
            log(f"  {season}: no two-conference bracket that year, skipped")
            continue
        for frac in fracs:
            cutoff = checkpoint_date(games, season, frac)
            history, this = as_of(games, season, cutoff)
            start = min(g.date for g in this)
            as_of_date = cutoff if frac > 0 else start
            rater = _fit(build("blend", params), history + [g for g in this if g.is_final],
                         as_of_date, season)
            before = (dt.date.fromisoformat(as_of_date) + dt.timedelta(days=1)).isoformat() \
                if frac > 0 else start
            z = {f: records.scores(before, abbrevs, half_life, f) for f in FEATURES}
            for bx, bg in grid:
                r = RatingBoost(rater, boosts(z, {"xg": bx, "gsax": bg})) if (bx or bg) else rater
                res = Simulator(teams, this, r, season, SimConfig(n_sims=n_sims, seed=11)).run()
                s = score_table({x["team"]: x for x in res.table()}, actual, season, frac,
                                f"xg{bx}_g{bg}")
                out[(bx, bg)].append(s)
            b = out[(0, 0)][-1]
            log(f"  {season} @ {frac:>4.0%}: done ({len(grid)} weight pairs); base picks "
                f"{b.hits_playoffs}/{b.hits_round2}/{b.hits_conf_final}/{b.hits_final}/{b.hits_cup}")
    return dict(out)


def _loss(s):
    return s.playoff_logloss + s.rounds_logloss


def print_season_test(out, fracs, log=print):
    grid = list(out)
    seasons = sorted({s.season for s in out[(0, 0)]})
    log("\n== Season checkpoints: playoff + rounds log loss (lower is better), all checkpoints ==")
    for key in grid:
        L = np.mean([_loss(s) for s in out[key]])
        picks = np.sum([[s.hits_playoffs, s.hits_round2, s.hits_conf_final, s.hits_final,
                         s.hits_cup] for s in out[key]], axis=0)
        log(f"  xg {key[0]:3d} gsax {key[1]:3d}   loss {L:.4f}   correct picks "
            f"{'/'.join(map(str, picks))}")
    log("\n== Held out season by season (weights chosen on the other seasons) ==")
    rows = []
    for s in seasons:
        best = min(grid, key=lambda k: np.mean([_loss(x) for x in out[k] if x.season != s]))
        for frac in fracs:
            a = [x for x in out[best] if x.season == s and x.frac == frac]
            b = [x for x in out[(0, 0)] if x.season == s and x.frac == frac]
            if a and b:
                rows.append((s, frac, best, b[0], a[0]))
    for frac in fracs:
        sub = [r for r in rows if r[1] == frac]
        if not sub:
            continue
        b = np.mean([_loss(r[3]) for r in sub]); a = np.mean([_loss(r[4]) for r in sub])
        pb = np.sum([[r[3].hits_playoffs, r[3].hits_round2, r[3].hits_conf_final,
                      r[3].hits_final, r[3].hits_cup] for r in sub], axis=0)
        pa = np.sum([[r[4].hits_playoffs, r[4].hits_round2, r[4].hits_conf_final,
                      r[4].hits_final, r[4].hits_cup] for r in sub], axis=0)
        better = sum(1 for r in sub if _loss(r[4]) < _loss(r[3]))
        log(f"  @ {frac:>4.0%}  loss {b:.4f} -> {a:.4f}  better in {better}/{len(sub)} seasons   "
            f"picks {'/'.join(map(str, pb))} -> {'/'.join(map(str, pa))}")
    log("  weights chosen per held-out season: " +
        ", ".join(f"{s}: xg {k[0]} gsax {k[1]}" for s, k in
                  {(r[0]): r[2] for r in rows}.items()))
