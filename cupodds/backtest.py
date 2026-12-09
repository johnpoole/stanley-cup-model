"""Backtesting: replay past seasons using only what was known at the time.

game    Walk-forward, game by game. Before each game the model only knows
        earlier results; we score its P(home wins) with log loss, Brier score
        and accuracy. Lots of data (about 1,400 games a season), so it's the
        best signal for tuning model parameters.

season  For each past season and checkpoint (e.g. 0%, 25%, 50%, 75% of the
        regular season played), hide everything after the checkpoint, run the
        full simulation, and score the predicted odds against what actually
        happened: who made the playoffs, how far each team went, who won the
        Cup. Only one Cup winner a season, so read it alongside the game test.

A "standings" baseline treats all teams as equally good and only uses the
points already banked. Any rating model should beat it.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .models import Game, Team
from .raters import EloRater, make_rater
from .simulate import SimConfig, Simulator


# ------------------------------------------------------------------ helpers

def actual_outcomes(games: list[Game], season: int) -> dict[str, int]:
    """Rounds won by each playoff team (0-4; 4 = Cup). Non-playoff teams are absent."""
    wins: dict[frozenset, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for g in games:
        if g.season == season and g.game_type == 3 and g.is_final:
            w = g.home if g.home_won else g.away
            wins[frozenset((g.home, g.away))][w] += 1
    out: dict[str, int] = {}
    for pair, w in wins.items():
        for t in pair:
            out.setdefault(t, 0)
        winner = max(pair, key=lambda t: w.get(t, 0))
        if w.get(winner, 0) >= 4:
            out[winner] += 1
    return out


def checkpoint_date(games: list[Game], season: int, frac: float) -> str:
    """The date by which `frac` of the regular season had been played."""
    dates = sorted(g.date for g in games if g.season == season and g.game_type == 2)
    if frac <= 0:
        return "0000-00-00"
    return dates[min(int(frac * len(dates)), len(dates) - 1)]


def as_of(games: list[Game], season: int, cutoff: str):
    """(history, this season's schedule) with results after `cutoff` hidden."""
    history = [g for g in games if g.season < season]
    this = []
    for g in games:
        if g.season != season or g.game_type != 2:
            continue
        this.append(g if g.date <= cutoff else replace(g, home_score=None, away_score=None,
                                                       last_period=None))
    return history, this


class StandingsOnly(EloRater):
    """Baseline: every team equally good; only banked points matter."""
    name = "standings"

    def fit(self, games, as_of=None, season=None):
        EloRater.fit(self, [])
        self.rating_sd = 0.0
        return self


def build(name: str, params: dict | None):
    if name == "standings":
        return StandingsOnly()
    return make_rater(name, params)


def _fit(rater, games, as_of_date=None, season=None):
    return rater.fit(games, as_of=as_of_date, season=season)


# --------------------------------------------------------------- game test

def _logloss(p, y):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def score_games(preds: dict[int, float], games_by_id: dict[int, Game]) -> dict:
    n = len(preds)
    if not n:
        return {"games": 0}
    ll = br = acc = 0.0
    for gid, p in preds.items():
        y = 1.0 if games_by_id[gid].home_won else 0.0
        ll += _logloss(p, y)
        br += (p - y) ** 2
        acc += (p >= 0.5) == (y == 1)
    return {"games": n, "log_loss": ll / n, "brier": br / n, "accuracy": acc / n}


def walk_forward(name: str, games: list[Game], seasons: list[int], params: dict | None = None,
                 refit_days: int = 7) -> dict[int, float]:
    """Pre-game P(home wins) for every final game in `seasons`, game id -> prob."""
    games = sorted(games, key=lambda g: (g.date, g.game_id))
    targets = [g for g in games if g.season in seasons and g.is_final]
    rater = build(name, params)

    if name == "elo":                     # Elo is naturally online: use pre-game ratings
        from .elo import EloModel
        model = EloModel(rater.config)
        hist = model.fit(games)
        keep = {g.game_id for g in targets}
        return {g.game_id: p for g, p in hist if g.game_id in keep}

    if name == "blend":
        pe = walk_forward("elo", games, seasons, params, refit_days)
        pp = walk_forward("poisson", games, seasons, params, refit_days)
        w = (params or {}).get("blend", {}).get("weight_poisson", 0.5)
        return {k: (1 - w) * pe[k] + w * pp[k] for k in pe if k in pp}

    if name == "standings":
        return {g.game_id: rater.fit([]).predict(g.home, g.away, g.game_type == 3) for g in targets}

    # poisson: refit every refit_days on games strictly before the refit date
    import datetime as dt
    preds: dict[int, float] = {}
    i = 0
    while i < len(targets):
        start = targets[i].date
        end = (dt.date.fromisoformat(start) + dt.timedelta(days=refit_days)).isoformat()
        known = [g for g in games if g.date < start and g.is_final]
        if known:
            rater.fit(known, as_of=start)
        while i < len(targets) and targets[i].date < end:
            g = targets[i]
            preds[g.game_id] = rater.predict(g.home, g.away, g.game_type == 3) if known else 0.5
            i += 1
    return preds


# ------------------------------------------------------------- season test

LEVELS = [("playoffs", 16, 0), ("round2", 8, 1), ("conf_final", 4, 2),
          ("cup_final", 2, 3), ("cup", 1, 4)]   # (column, teams that reach it, rounds won)


def level_hits(table: dict[str, dict], actual: dict[str, int]) -> list[int]:
    """At each playoff level, pick the N teams the model rates most likely to get there
    and count how many actually did."""
    hits = []
    for col, n, rounds in LEVELS:
        picks = sorted(table, key=lambda t: table[t][col], reverse=True)[:n]
        hits.append(sum(1 for t in picks if actual.get(t, -1) >= rounds))
    return hits


@dataclass
class SeasonScore:
    season: int
    frac: float
    model: str
    playoff_brier: float
    playoff_logloss: float
    rounds_brier: float       # mean Brier over "wins at least k rounds", k = 1..4
    cup_logloss: float        # -log P(actual champion)
    champ_prob: float
    champ_rank: int
    # correct picks at each level: top 16 for playoffs, top 8 for round 2, top 4 for
    # conference finals, top 2 for the final, top 1 for the Cup
    hits_playoffs: int = 0
    hits_round2: int = 0
    hits_conf_final: int = 0
    hits_final: int = 0
    hits_cup: int = 0
    rounds_logloss: float = 0.0   # mean log loss over "wins at least k rounds", k = 1..4


def score_table(table: dict[str, dict], actual: dict[str, int], season: int, frac: float,
                name: str) -> "SeasonScore":
    """Score one simulated table against what happened."""
    champ = [t for t, r in actual.items() if r == 4][0]
    pb = pl = rb = rl = 0.0
    for t in table:
        r_act = actual.get(t, -1)
        made = 1 if r_act >= 0 else 0
        p = table[t]["playoffs"]
        pb += (p - made) ** 2
        pl += _logloss(p, made)
        for k, col in enumerate(["round2", "conf_final", "cup_final", "cup"], 1):
            y = 1 if r_act >= k else 0
            rb += (table[t][col] - y) ** 2
            rl += _logloss(table[t][col], y)
    n = len(table)
    pc = table.get(champ, {}).get("cup", 0.0)
    rank = 1 + sum(1 for t in table if table[t]["cup"] > pc)
    hits = level_hits(table, actual)
    return SeasonScore(season, frac, name, pb / n, pl / n, rb / (4 * n),
                       -math.log(max(pc, 1e-3)), pc, rank, *hits, rounds_logloss=rl / (4 * n))


def season_backtest(teams_by_season: dict[int, list[Team]], games: list[Game],
                    seasons: list[int], fracs: list[float], models: list[str],
                    params: dict | None = None, n_sims: int = 5000, seed: int = 1,
                    log=print):
    scores: list[SeasonScore] = []
    calib: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for season in seasons:
        actual = actual_outcomes(games, season)
        champs = [t for t, r in actual.items() if r == 4]
        if not champs:
            log(f"  {season}: no completed playoffs in the data, skipped")
            continue
        champ = champs[0]
        teams = teams_by_season[season]
        for frac in fracs:
            cutoff = checkpoint_date(games, season, frac)
            history, this = as_of(games, season, cutoff)
            for name in models:
                as_of_date = cutoff if frac > 0 else min(g.date for g in this)
                rater = _fit(build(name, params), history + [g for g in this if g.is_final],
                             as_of_date, season)
                res = Simulator(teams, this, rater, season,
                                SimConfig(n_sims=n_sims, seed=seed)).run()
                table = {r["team"]: r for r in res.table()}
                s = score_table(table, actual, season, frac, name)
                hits = [s.hits_playoffs, s.hits_round2, s.hits_conf_final, s.hits_final, s.hits_cup]
                pc, rank = s.champ_prob, s.champ_rank
                for t in table:
                    calib[name].append((table[t]["playoffs"], 1 if actual.get(t, -1) >= 0 else 0))
                scores.append(s)
                log(f"  {season} @ {frac:>4.0%}  {name:9s} correct picks "
                    f"{'/'.join(str(h) for h in hits)} of 16/8/4/2/1   "
                    f"champ {champ} {pc:5.1%} (#{rank})")
    return scores, calib


def summarize(scores: list[SeasonScore]) -> list[dict]:
    rows = []
    keys = sorted({(s.frac, s.model) for s in scores})
    for frac, model in keys:
        sub = [s for s in scores if s.frac == frac and s.model == model]
        rows.append({
            "checkpoint": f"{frac:.0%}", "model": model, "seasons": len(sub),
            "playoff_brier": np.mean([s.playoff_brier for s in sub]),
            "playoff_logloss": np.mean([s.playoff_logloss for s in sub]),
            "rounds_brier": np.mean([s.rounds_brier for s in sub]),
            "rounds_logloss": np.mean([s.rounds_logloss for s in sub]),
            "cup_logloss": np.mean([s.cup_logloss for s in sub]),
            "champ_prob": np.mean([s.champ_prob for s in sub]),
            "champ_rank": np.mean([s.champ_rank for s in sub]),
            "hits": [np.mean([getattr(s, f) for s in sub]) for f in
                     ("hits_playoffs", "hits_round2", "hits_conf_final", "hits_final", "hits_cup")],
        })
    return rows


def calibration_table(pairs: list[tuple[float, int]], bins=(0, .05, .2, .4, .6, .8, .95, 1.0001)):
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = [(p, y) for p, y in pairs if lo <= p < hi]
        if sel:
            out.append((f"{lo:.0%}-{min(hi, 1):.0%}", len(sel),
                        float(np.mean([p for p, _ in sel])), float(np.mean([y for _, y in sel]))))
    return out


# ------------------------------------------------------------------ tuning

def tune(games: list[Game], seasons: list[int], refit_days: int = 14, log=print) -> dict:
    """Grid-search parameters on walk-forward game log loss over `seasons`."""
    by_id = {g.game_id: g for g in games}
    best: dict = {}

    log("Elo grid (K, home ice, carryover, OT/SO win value):")
    best_ll = 9.0
    for k in (4, 6, 8, 10, 12):
        for home in (30, 45, 60):
            for carry in (0.5, 0.6, 0.7, 0.8):
                for ot in (0.5, 0.6, 1.0):
                    p = {"elo": {"k": k, "home_ice": home, "playoff_home_ice": home,
                                 "season_carryover": carry, "extra_time_result": ot}}
                    s = score_games(walk_forward("elo", games, seasons, p), by_id)
                    if s["log_loss"] < best_ll:
                        best_ll, best["elo"] = s["log_loss"], p["elo"]
    log(f"  best {best['elo']}  log loss {best_ll:.4f}")

    log("Poisson grid (half-life days, prior sd):")
    best_ll = 9.0
    for hl in (90, 180, 365, 730):
        for sd in (0.05, 0.1, 0.2):
            p = {"poisson": {"half_life_days": hl, "prior_sd": sd}}
            s = score_games(walk_forward("poisson", games, seasons, p, refit_days), by_id)
            log(f"  half-life {hl:4d}  prior sd {sd:.2f}  log loss {s['log_loss']:.4f}")
            if s["log_loss"] < best_ll:
                best_ll, best["poisson"] = s["log_loss"], p["poisson"]
    log(f"  best {best['poisson']}  log loss {best_ll:.4f}")

    pe = walk_forward("elo", games, seasons, best)
    pp = walk_forward("poisson", games, seasons, best, refit_days)
    best_ll, best_w = 9.0, 0.5
    for w in np.linspace(0, 1, 11):
        s = score_games({k: (1 - w) * pe[k] + w * pp[k] for k in pe if k in pp}, by_id)
        if s["log_loss"] < best_ll:
            best_ll, best_w = s["log_loss"], float(round(w, 2))
    best["blend"] = {"weight_poisson": best_w}
    log(f"Blend: best Poisson weight {best_w}  log loss {best_ll:.4f}")
    return best


# --------------------------------------------------- uncertainty (calibration)

def tune_uncertainty(teams_by_season: dict[int, list[Team]], games: list[Game],
                     seasons: list[int], fracs: list[float], params: dict,
                     n_sims: int = 2000, log=print) -> dict:
    """Pick how much uncertainty each model puts into its simulations.

    Scored on season odds, not single games: for every past season and
    checkpoint, simulate, then score playoff odds and each round's odds
    (log loss, which punishes confident misses hardest) against what actually
    happened. Ratings are fitted once per checkpoint and only the uncertainty
    settings change between runs.
    """
    cases = []
    for season in seasons:
        actual = actual_outcomes(games, season)
        if not any(r == 4 for r in actual.values()):
            continue
        for frac in fracs:
            cutoff = checkpoint_date(games, season, frac)
            history, this = as_of(games, season, cutoff)
            as_of_date = cutoff if frac > 0 else min(g.date for g in this)
            rater = make_rater("blend", params).fit(
                history + [g for g in this if g.is_final], as_of=as_of_date, season=season)
            cases.append((season, frac, actual, this, rater))
    log(f"  {len(cases)} season checkpoints, {n_sims:,} sims each")

    def objective(view) -> float:
        total = 0.0
        for season, frac, actual, this, blend in cases:
            rater = blend if view.part == "blend" else getattr(blend, view.part)
            res = Simulator(teams_by_season[season], this, rater, season,
                            SimConfig(n_sims=n_sims, seed=7)).run()
            s = score_table({r["team"]: r for r in res.table()}, actual, season, frac, "")
            total += s.playoff_logloss + s.rounds_logloss
        return total / len(cases)

    out = {k: dict(v) for k, v in params.items()}

    log("Elo (rating sd now, drift over a full season):")
    best = (9.0, None)
    for sd in (15, 25, 40, 60, 80):
        for drift in (0, 50, 100, 150):
            for *_, r in cases:
                r.elo.rating_sd, r.elo.drift_sd = sd, drift
            score = objective(_View(cases, "elo"))
            log(f"  rating sd {sd:3d}  drift {drift:3d}  score {score:.4f}")
            if score < best[0]:
                best = (score, (sd, drift))
    sd, drift = best[1]
    out.setdefault("elo", {}).update({"rating_sd": sd, "drift_sd": drift})
    log(f"  best rating sd {sd}, drift {drift}")

    log("Goals model (covariance scale, drift over a full season):")
    best = (9.0, None)
    for scale in (1, 2, 4, 8):
        for drift in (0.0, 0.05, 0.1, 0.15):
            for *_, r in cases:
                r.poisson.cov_scale, r.poisson.drift_sd = scale, drift
            score = objective(_View(cases, "poisson"))
            log(f"  cov scale {scale}  drift {drift:.2f}  score {score:.4f}")
            if score < best[0]:
                best = (score, (scale, drift))
    scale, drift = best[1]
    out.setdefault("poisson", {}).update({"cov_scale": scale, "drift_sd": drift})
    log(f"  best cov scale {scale}, drift {drift}")

    log("Blend weight on the goals model:")
    for *_, r in cases:
        r.elo.rating_sd, r.elo.drift_sd = out["elo"]["rating_sd"], out["elo"]["drift_sd"]
        r.poisson.cov_scale, r.poisson.drift_sd = scale, drift
    best = (9.0, None)
    for w in (0.1, 0.3, 0.5, 0.7, 0.9):
        for *_, r in cases:
            r.weight_poisson = w
        score = objective(_View(cases, "blend"))
        log(f"  weight {w:.1f}  score {score:.4f}")
        if score < best[0]:
            best = (score, w)
    out.setdefault("blend", {})["weight_poisson"] = best[1]
    log(f"  best weight {best[1]}")
    return out


class _View:
    """Marker telling objective() which part of each case's blend rater to use."""
    def __init__(self, cases, part):
        self.part = part


ELO_GRID = [(sd, d) for sd in (15, 25, 40, 60, 80) for d in (0, 50, 100, 150)]
POI_GRID = [(c, d) for c in (1, 2, 4, 8) for d in (0.0, 0.05, 0.1, 0.15)]
W_GRID = (0.1, 0.3, 0.5, 0.7, 0.9)


def cv_uncertainty(teams_by_season: dict[int, list[Team]], games: list[Game],
                   seasons: list[int], fracs: list[float], params: dict,
                   n_sims: int = 2000, log=print):
    """Leave-one-season-out cross-validation of the simulation uncertainty.

    For each season, choose the uncertainty settings that score best on the
    OTHER seasons, then score the held-out season with them. Every season is
    tested honestly, and all of them are used for tuning. Returns
    (settings tuned on all seasons, per-season results, held-out calibration pairs).
    """
    cases = []
    for season in seasons:
        actual = actual_outcomes(games, season)
        if not any(r == 4 for r in actual.values()):
            continue
        for frac in fracs:
            cutoff = checkpoint_date(games, season, frac)
            history, this = as_of(games, season, cutoff)
            as_of_date = cutoff if frac > 0 else min(g.date for g in this)
            rater = make_rater("blend", params).fit(
                history + [g for g in this if g.is_final], as_of=as_of_date, season=season)
            cases.append((season, frac, actual, this, rater))
    seasons = sorted({c[0] for c in cases})
    log(f"  {len(cases)} season checkpoints over {len(seasons)} seasons, {n_sims:,} sims each")

    def run(case, part):
        season, frac, actual, this, blend = case
        rater = blend if part == "blend" else getattr(blend, part)
        res = Simulator(teams_by_season[season], this, rater, season,
                        SimConfig(n_sims=n_sims, seed=7)).run()
        table = {r["team"]: r for r in res.table()}
        s = score_table(table, actual, season, frac, part)
        return s.playoff_logloss + s.rounds_logloss, table

    def set_elo(sd, d):
        for c in cases:
            c[4].elo.rating_sd, c[4].elo.drift_sd = sd, d

    def set_poi(sc, d):
        for c in cases:
            c[4].poisson.cov_scale, c[4].poisson.drift_sd = sc, d

    def mean_on(scores, season_set):
        v = [x for c, x in zip(cases, scores) if c[0] in season_set]
        return sum(v) / len(v)

    log("Scoring the Elo grid...")
    elo_scores = {}
    for g in ELO_GRID:
        set_elo(*g)
        elo_scores[g] = [run(c, "elo")[0] for c in cases]
    log("Scoring the goals-model grid...")
    poi_scores = {}
    for g in POI_GRID:
        set_poi(*g)
        poi_scores[g] = [run(c, "poisson")[0] for c in cases]

    blend_cache: dict = {}

    def blend_scores(eg, pg, w):
        key = (eg, pg, w)
        if key not in blend_cache:
            set_elo(*eg); set_poi(*pg)
            for c in cases:
                c[4].weight_poisson = w
            blend_cache[key] = [run(c, "blend") for c in cases]
        return blend_cache[key]

    def choose(train):
        eg = min(ELO_GRID, key=lambda g: mean_on(elo_scores[g], train))
        pg = min(POI_GRID, key=lambda g: mean_on(poi_scores[g], train))
        w = min(W_GRID, key=lambda w: mean_on([x for x, _ in blend_scores(eg, pg, w)], train))
        return eg, pg, w

    # baseline: the settings we started with
    base_e = (params.get("elo", {}).get("rating_sd", 25.0), params.get("elo", {}).get("drift_sd", 0))
    base_p = (params.get("poisson", {}).get("cov_scale", 1), params.get("poisson", {}).get("drift_sd", 0.0))
    base_w = params.get("blend", {}).get("weight_poisson", 0.5)
    base = blend_scores(base_e, base_p, base_w)

    results, calib = [], {"before": [], "cross-validated": []}
    for held in seasons:
        train = set(seasons) - {held}
        eg, pg, w = choose(train)
        cv = blend_scores(eg, pg, w)
        idx = [i for i, c in enumerate(cases) if c[0] == held]
        results.append({
            "season": held, "elo": eg, "poisson": pg, "weight": w,
            "score_before": sum(base[i][0] for i in idx) / len(idx),
            "score_cv": sum(cv[i][0] for i in idx) / len(idx),
        })
        for i in idx:
            actual = cases[i][2]
            for t, row in base[i][1].items():
                calib["before"].append((row["playoffs"], 1 if actual.get(t, -1) >= 0 else 0))
            for t, row in cv[i][1].items():
                calib["cross-validated"].append((row["playoffs"], 1 if actual.get(t, -1) >= 0 else 0))
        log(f"  {held}: tuned on the other seasons -> Elo sd/drift {eg}, goals scale/drift {pg}, "
            f"weight {w}; score {results[-1]['score_before']:.4f} -> {results[-1]['score_cv']:.4f}")

    eg, pg, w = choose(set(seasons))
    out = {k: dict(v) for k, v in params.items()}
    out.setdefault("elo", {}).update({"rating_sd": eg[0], "drift_sd": eg[1]})
    out.setdefault("poisson", {}).update({"cov_scale": pg[0], "drift_sd": pg[1]})
    out.setdefault("blend", {})["weight_poisson"] = w
    return out, results, calib
