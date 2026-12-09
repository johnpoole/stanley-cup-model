"""Experiment bench: try many ideas for honest playoff odds, side by side.

Every idea ("variant") has a small grid of settings. Scoring is
leave-one-season-out: for each past season, the variant picks the setting
that did best on the OTHER seasons, then is scored on the held-out season.
So every number in the report is out-of-sample, and all seasons are used.

Score per season checkpoint = playoff log loss + mean log loss of the
"reaches round k" odds (lower is better; log loss punishes confident misses).
The report also gives John's correct-picks counts (top 16 / 8 / 4 / 2 / 1)
and calibration of playoff odds.

Variants (all built on Elo, which carries 90% of the tuned blend):

base        Current settings, nothing tuned.
noise       How unsure today's ratings are, plus drift over the rest of season.
shrink      Pull every rating gap toward zero for future games (hockey luck,
            injuries, trades make the future closer than the past suggests).
playoffs    Shrink rating gaps only in the playoffs (tighter, lower-scoring games,
            better goalies: upsets are common).
hot         Ratings keep updating inside each simulated season, so a team on a
            simulated hot streak stays hot (spreads outcomes realistically).
carryover   How much of last season's rating survives the summer.
mix         Blend the simulated odds with the standings-only baseline.
combo       Joint grid of shrink, playoffs and mix.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .backtest import actual_outcomes, as_of, calibration_table, checkpoint_date, score_table
from .elo import EloConfig
from .models import Game, Team
from .raters import EloRater
from .simulate import SimConfig, Simulator


@dataclass
class TweakedElo(EloRater):
    compress: float = 1.0           # scale on rating gaps, regular season
    playoff_compress: float = 1.0   # extra scale on rating gaps in the playoffs
    hot_k: float = 0.0              # in-simulation Elo K (0 = ratings frozen)

    def probs(self, D, h, a, per_sim, playoff=False):
        bonus = self.config.playoff_home_ice if playoff else self.config.home_ice
        c = self.compress * (self.playoff_compress if playoff else 1.0)
        R = D["R"]
        if per_sim:
            rows = np.arange(len(h))
            gap = R[rows, h] - R[rows, a]
        else:
            gap = R[:, h] - R[:, a]
        p = 1 / (1 + 10 ** (-(c * gap + bonus) / 400))
        return p, np.full_like(p, self.ot_rate)

    def simulate_games(self, D, h, a, rng):
        """Play the remaining schedule in order; with hot_k > 0 ratings move as it goes."""
        if self.hot_k <= 0:
            p, ex = self.probs(D, h, a, per_sim=False)
            return rng.random(p.shape) < p, rng.random(p.shape) < ex
        R = D["R"]
        n = R.shape[0]
        hw = np.empty((n, len(h)), bool)
        for j, (hi, ai) in enumerate(zip(h, a)):
            p = 1 / (1 + 10 ** (-(self.compress * (R[:, hi] - R[:, ai]) + self.config.home_ice) / 400))
            w = rng.random(n) < p
            delta = self.hot_k * (w - p)
            R[:, hi] += delta
            R[:, ai] -= delta
            hw[:, j] = w
        return hw, rng.random(hw.shape) < self.ot_rate


# ------------------------------------------------------------------ bench

@dataclass
class Case:
    season: int
    frac: float
    actual: dict
    this: list
    teams: list
    history: list
    elo: EloRater            # fitted with the game-level params
    standings: dict | None = None


def build_cases(teams_by_season, games, seasons, fracs, params, log=print) -> list[Case]:
    cases = []
    pe = dict(params.get("elo", {}))
    cfg = EloConfig(**{k: v for k, v in pe.items() if k not in ("rating_sd", "drift_sd")})
    for season in seasons:
        actual = actual_outcomes(games, season)
        if not any(r == 4 for r in actual.values()):
            log(f"  {season}: no finished playoffs in the data, skipped")
            continue
        for frac in fracs:
            cutoff = checkpoint_date(games, season, frac)
            history, this = as_of(games, season, cutoff)
            known = history + [g for g in this if g.is_final]
            elo = EloRater(cfg, rating_sd=pe.get("rating_sd", 25.0)).fit(known, season=season)
            cases.append(Case(season, frac, actual, this, teams_by_season[season], known, elo))
    return cases


def run_case(case: Case, rater, n_sims: int) -> dict:
    res = Simulator(case.teams, case.this, rater, case.season, SimConfig(n_sims=n_sims, seed=11)).run()
    return {r["team"]: r for r in res.table()}


def tweaked(case: Case, **kw) -> TweakedElo:
    base = case.elo
    t = TweakedElo(base.config, rating_sd=kw.pop("rating_sd", base.rating_sd),
                   drift_sd=kw.pop("drift_sd", 0.0), **kw)
    t.model = base.model
    return t


COLS = ["playoffs", "round2", "conf_final", "cup_final", "cup"]


def mix_tables(a: dict, b: dict, w: float) -> dict:
    return {t: {**a[t], **{c: w * a[t][c] + (1 - w) * b[t][c] for c in COLS}} for t in a}


def variants(params):
    """name -> (list of settings, function(case, setting, n_sims) -> table)."""
    base_sd = params.get("elo", {}).get("rating_sd", 25.0)

    def standings(case, n):
        if case.standings is None:
            r = EloRater(rating_sd=0.0).fit([])
            case.standings = run_case(case, r, n)
        return case.standings

    def v_base(case, s, n):
        return run_case(case, tweaked(case), n)

    def v_noise(case, s, n):
        return run_case(case, tweaked(case, rating_sd=s[0], drift_sd=s[1]), n)

    def v_shrink(case, s, n):
        return run_case(case, tweaked(case, compress=s), n)

    def v_playoffs(case, s, n):
        return run_case(case, tweaked(case, playoff_compress=s), n)

    def v_hot(case, s, n):
        return run_case(case, tweaked(case, hot_k=s), n)

    def v_carry(case, s, n):
        cfg = EloConfig(**{**case.elo.config.__dict__, "season_carryover": s})
        r = EloRater(cfg, rating_sd=base_sd).fit(case.history, season=case.season)
        return run_case(case, r, n)

    def v_mix(case, s, n):
        return mix_tables(run_case(case, tweaked(case), n), standings(case, n), s)

    def v_combo(case, s, n):
        c, pc, w = s
        t = run_case(case, tweaked(case, compress=c, playoff_compress=pc), n)
        return mix_tables(t, standings(case, n), w) if w < 1 else t

    return {
        "base": ([None], v_base),
        "noise": ([(sd, d) for sd in (15, 25, 40, 60) for d in (0, 50, 100)], v_noise),
        "shrink": ([1.0, 0.9, 0.8, 0.7, 0.6, 0.5], v_shrink),
        "playoffs": ([1.0, 0.8, 0.6, 0.4, 0.2], v_playoffs),
        "hot": ([0.0, 4.0, 8.0, 12.0], v_hot),
        "carryover": ([0.4, 0.5, 0.6, 0.7, 0.8, 0.9], v_carry),
        "mix": ([1.0, 0.9, 0.8, 0.7, 0.6, 0.5], v_mix),
        "combo": (list(itertools.product((1.0, 0.85, 0.7), (1.0, 0.7, 0.4), (1.0, 0.8))), v_combo),
    }


def run_bench(teams_by_season, games, seasons, fracs, params, n_sims=2000,
              only: list[str] | None = None, log=print):
    cases = build_cases(teams_by_season, games, seasons, fracs, params, log)
    seasons = sorted({c.season for c in cases})
    log(f"  {len(cases)} checkpoints over {len(seasons)} seasons, {n_sims:,} sims each\n")
    report = {}
    for name, (grid, fn) in variants(params).items():
        if only and name not in only:
            continue
        # score every setting on every case once
        per = {}
        for s in grid:
            tables = [fn(c, s, n_sims) for c in cases]
            scores = [score_table(t, c.actual, c.season, c.frac, name) for t, c in zip(tables, cases)]
            per[s] = (tables, scores)

        def mean_score(s, season_set):
            v = [sc.playoff_logloss + sc.rounds_logloss
                 for sc, c in zip(per[s][1], cases) if c.season in season_set]
            return sum(v) / len(v)

        held_scores, picks, calib, chosen = [], [], [], {}
        for held in seasons:
            s = min(grid, key=lambda g: mean_score(g, set(seasons) - {held}))
            chosen[held] = s
            for t, sc, c in zip(*per[s], cases):
                if c.season != held:
                    continue
                held_scores.append(sc.playoff_logloss + sc.rounds_logloss)
                picks.append((c.frac, [sc.hits_playoffs, sc.hits_round2, sc.hits_conf_final,
                                       sc.hits_final, sc.hits_cup]))
                for team, row in t.items():
                    calib.append((row["playoffs"], 1 if c.actual.get(team, -1) >= 0 else 0))
        best_all = min(grid, key=lambda g: mean_score(g, set(seasons)))
        report[name] = {"score": float(np.mean(held_scores)), "picks": picks, "calib": calib,
                        "chosen": chosen, "best_all": best_all}
        log(f"  {name:10s} held-out score {report[name]['score']:.4f}   "
            f"setting chosen on all seasons: {best_all}")
    return report, cases


def print_report(report, log=print):
    base = report.get("base", {}).get("score")
    log("\n== Held-out score (playoff + round log loss; lower is better) ==")
    for name, r in sorted(report.items(), key=lambda kv: kv[1]["score"]):
        d = f"{r['score'] - base:+.4f}" if base is not None else ""
        log(f"  {name:10s} {r['score']:.4f}  {d:>8s}   chosen on all seasons: {r['best_all']}")

    log("\n== Correct picks per playoff level, held out (top 16 / 8 / 4 / 2 / 1) ==")
    fracs = sorted({f for r in report.values() for f, _ in r["picks"]})
    header = "  ".join(f"{f:>4.0%} played       " for f in fracs)
    log(f"  {'variant':10s}  {header}")
    for name, r in report.items():
        cells = []
        for f in fracs:
            rows = [h for ff, h in r["picks"] if ff == f]
            m = np.mean(rows, axis=0)
            cells.append(f"{m[0]:4.1f}/{m[1]:3.1f}/{m[2]:3.1f}/{m[3]:3.1f}/{m[4]:3.1f}")
        log(f"  {name:10s}  " + "  ".join(f"{c:20s}" for c in cells))

    log("\n== Calibration of held-out playoff odds (predicted -> actual) ==")
    for name, r in report.items():
        cells = [f"{b} {p:4.0%}->{y:4.0%} (n={n})" for b, n, p, y in calibration_table(r["calib"])]
        log(f"  {name}: " + " | ".join(cells))
