"""NHL EDGE (puck and player tracking) team stats as a rating adjustment.

EDGE is only published as season totals (from 2021-22), not game by game, so it
can't be replayed at past mid-season dates. Two honest uses:

1. Playoff test: at the end of each past regular season the full-season totals
   were known, so we can add them to the ratings and test the PLAYOFF
   predictions (about 15 series a year).
2. This season: today's totals are known today.

Data files (written by `fetch-edge`, see edge_fetch.py):
  data/edge_{season}_{game_type}.json
    {"season": 20252026, "game_type": 2, "fetched": "YYYY-MM-DD",
     "teams": {"CAR": {"gp": 82, "oz_pct_es": 0.44, "hd_sog_for": 300,
                       "hd_sog_against": 250 or null, ...}, ...}}
  data/edge_snapshots/  dated copies of every fetch, so real mid-season history
                        builds up for future tests.

Features (z-scored across teams within a season):
  oz     share of even-strength time spent in the offensive zone
  hd     high-danger shots on goal per game (for minus against when available)
  both   average of the two
A team's Elo rating is moved by beta * feature (Elo points per standard deviation).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

FEATURES = ("oz", "hd", "both")


def load_edge(data_dir: Path, season: int, game_type: int = 2) -> dict[str, dict] | None:
    path = Path(data_dir) / f"edge_{season}_{game_type}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["teams"]


def _z(values: dict[str, float]) -> dict[str, float]:
    v = np.array(list(values.values()), dtype=float)
    sd = v.std()
    if not np.isfinite(sd) or sd == 0:
        return {k: 0.0 for k in values}
    return {k: (x - v.mean()) / sd for k, x in values.items()}


def edge_scores(teams: dict[str, dict], feature: str) -> dict[str, float]:
    """z-score per team for one feature (positive = better)."""
    oz = _z({t: d["oz_pct_es"] for t, d in teams.items() if d.get("oz_pct_es") is not None})
    hd_for = {t: d["hd_sog_for"] / max(d.get("gp") or 1, 1)
              for t, d in teams.items() if d.get("hd_sog_for") is not None}
    hd_against = {t: d["hd_sog_against"] / max(d.get("gp") or 1, 1)
                  for t, d in teams.items() if d.get("hd_sog_against") is not None}
    if hd_against and set(hd_against) == set(hd_for):
        hd = _z({t: hd_for[t] - hd_against[t] for t in hd_for})
    else:
        hd = _z(hd_for)
    if feature == "oz":
        return oz
    if feature == "hd":
        return hd
    if feature == "both":
        return {t: (oz.get(t, 0.0) + hd.get(t, 0.0)) / 2 for t in set(oz) | set(hd)}
    raise ValueError(f"unknown EDGE feature {feature!r}; use one of {FEATURES}")


def apply_edge(rater, scores: dict[str, float], beta: float):
    """Copy of a fitted Elo or blend rater with Elo ratings moved by beta * score."""
    r = copy.deepcopy(rater)
    elo = r.elo if hasattr(r, "elo") else r
    for team, z in scores.items():
        elo.model.ratings[team] = elo.model.rating(team) + beta * z
    return r


# --------------------------------------------------------------- playoff test

BETAS = (0, 10, 20, 30, 45, 60, 80)


def playoff_test(teams_by_season, games, seasons, params, data_dir, model="elo",
                 n_sims=5000, log=print):
    """Leave-one-season-out test of EDGE on playoff predictions.

    For each season: ratings as of the end of the regular season, EDGE season
    totals added with weight beta, then only the playoffs are simulated (the
    field is already set). beta is chosen on the other seasons.
    Score: log loss of "reaches round k" odds for k = 2..Cup (lower is better).
    """
    from .backtest import actual_outcomes, as_of, checkpoint_date, score_table
    from .raters import make_rater
    from .simulate import SimConfig, Simulator

    cases = []
    for season in seasons:
        actual = actual_outcomes(games, season)
        feats = load_edge(data_dir, season)
        if not any(r == 4 for r in actual.values()) or not feats:
            log(f"  {season}: skipped ({'no EDGE file' if not feats else 'no finished playoffs'})")
            continue
        history, this = as_of(games, season, checkpoint_date(games, season, 1.0))
        rater = make_rater(model, params).fit(history + [g for g in this if g.is_final],
                                              season=season)
        cases.append((season, actual, this, feats, rater))
    log(f"  {len(cases)} playoffs, {n_sims:,} sims each, model {model}")

    results = {}
    for feature in FEATURES:
        per = {}
        for beta in BETAS:
            rows = []
            for season, actual, this, feats, rater in cases:
                r = apply_edge(rater, edge_scores(feats, feature), beta) if beta else rater
                res = Simulator(teams_by_season[season], this, r, season,
                                SimConfig(n_sims=n_sims, seed=5)).run()
                rows.append(score_table({x["team"]: x for x in res.table()}, actual, season,
                                        1.0, feature))
            per[beta] = rows
        held = []
        for i, (season, *_rest) in enumerate(cases):
            train = [j for j in range(len(cases)) if j != i]
            beta = min(BETAS, key=lambda b: np.mean([per[b][j].rounds_logloss for j in train]))
            held.append((season, beta, per[beta][i], per[0][i]))
        best_all = min(BETAS, key=lambda b: np.mean([s.rounds_logloss for s in per[b]]))
        results[feature] = {"held": held, "best_all": best_all,
                            "by_beta": {b: float(np.mean([s.rounds_logloss for s in per[b]]))
                                        for b in BETAS}}
    return results


def print_playoff_test(results, log=print):
    log("\n== Rounds log loss by EDGE weight (all seasons; Elo points per SD; 0 = no EDGE) ==")
    log("  feature " + "".join(f"{b:>9d}" for b in BETAS))
    for f, r in results.items():
        log(f"  {f:7s} " + "".join(f"{r['by_beta'][b]:9.4f}" for b in BETAS))

    log("\n== Held out season by season (weight chosen on the other seasons) ==")
    for f, r in results.items():
        log(f"{f}:")
        for season, beta, s, s0 in r["held"]:
            log(f"  {season}  weight {beta:3d}  rounds log loss {s0.rounds_logloss:.4f} -> "
                f"{s.rounds_logloss:.4f}   correct picks R2/ConfF/Final/Cup "
                f"{s0.hits_round2}/{s0.hits_conf_final}/{s0.hits_final}/{s0.hits_cup} -> "
                f"{s.hits_round2}/{s.hits_conf_final}/{s.hits_final}/{s.hits_cup}")
        b = np.mean([s0.rounds_logloss for *_x, s0 in r["held"]])
        a = np.mean([s.rounds_logloss for _s, _b, s, _s0 in r["held"]])
        picks0 = np.sum([[s0.hits_round2, s0.hits_conf_final, s0.hits_final, s0.hits_cup]
                         for *_x, s0 in r["held"]], axis=0)
        picks = np.sum([[s.hits_round2, s.hits_conf_final, s.hits_final, s.hits_cup]
                        for _s, _b, s, _s0 in r["held"]], axis=0)
        log(f"  total   rounds log loss {b:.4f} -> {a:.4f}   correct picks "
            f"{'/'.join(map(str, picks0))} -> {'/'.join(map(str, picks))}   "
            f"(weight on all seasons: {r['best_all']})")


class PlayoffBoost:
    """Wrap a fitted rater so the EDGE boost applies to playoff games only.

    The EDGE weight was tested on the playoffs alone; applying it to the rest of
    the regular season as well would count it twice (results already feed Elo).
    """

    def __init__(self, rater, boost: dict[str, float]):
        self.rater = rater
        self.boost = boost

    def draw(self, abbrevs, n, rng, horizon: float = 1.0):
        D = self.rater.draw(abbrevs, n, rng, horizon)
        D["_boost"] = np.array([self.boost.get(a, 0.0) for a in abbrevs])
        return D

    def probs(self, D, h, a, per_sim, playoff=False):
        if not playoff:
            return self.rater.probs(D, h, a, per_sim, playoff)
        D2 = dict(D)
        if "elo" in D:                                   # blend
            D2["elo"] = {**D["elo"], "R": D["elo"]["R"] + D["_boost"]}
        else:
            D2["R"] = D["R"] + D["_boost"]
        return self.rater.probs(D2, h, a, per_sim, playoff)


# ------------------------------------------------------- partial-season shrinkage

def _raw(teams: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Raw per-team feature values: OZ share and high-danger shots on goal per game."""
    oz = {t: d["oz_pct_es"] for t, d in teams.items() if d.get("oz_pct_es") is not None}
    hd = {t: d["hd_sog_for"] / max(d.get("gp") or 1, 1)
          for t, d in teams.items() if d.get("hd_sog_for") is not None}
    return {"oz": oz, "hd": hd}


def full_season_reference(data_dir: Path, season: int, min_gp: float = 70) -> dict:
    """Between-team spread of each feature in past complete seasons.

    Returns {"oz": {"var": mean within-season variance, "gp": mean games}, "hd": ...,
    "seasons": [...]} from every edge_*_2.json other than `season` with >= min_gp.
    """
    out = {"oz": [], "hd": [], "gp": [], "seasons": []}
    for path in sorted(Path(data_dir).glob("edge_*_2.json")):
        s = int(path.stem.split("_")[1])
        if s == season:
            continue
        teams = json.loads(path.read_text())["teams"]
        gp = float(np.mean([d.get("gp") or 0 for d in teams.values()]))
        if gp < min_gp:
            continue
        raw = _raw(teams)
        for f in ("oz", "hd"):
            out[f].append(np.var(list(raw[f].values())))
        out["gp"].append(gp)
        out["seasons"].append(s)
    if not out["seasons"]:
        return {}
    return {"oz": float(np.mean(out["oz"])), "hd": float(np.mean(out["hd"])),
            "gp": float(np.mean(out["gp"])), "seasons": out["seasons"]}


def shrunk_scores(teams: dict[str, dict], ref: dict, feature: str,
                  log=print) -> dict[str, float]:
    """Partial-season EDGE scores on the full-season scale the weight was fitted on.

    Empirical Bayes (method of moments). A team's observed value after n games is
    true level + noise, with noise variance s2 / n. Between teams:
        var_now  = tau2 + s2 / n_now     (this season, few games)
        var_full = tau2 + s2 / n_full    (past complete seasons)
    so s2 = (var_now - var_full) / (1/n_now - 1/n_full) and tau2 follows.
    The weight was fitted on full-season z-scores, x_full - mean over sd_full.
    Given this season's value x, the best estimate of what that z-score measures is
        (x - mean) * sd_full / var_now
    which is the usual shrinkage toward the mean, r_now = tau2 / var_now, rescaled to
    full-season units (in general r_now / (sd_full * r_full), the same thing when s2 is
    not clipped). For high-danger shots the noise is floored at Poisson, since shot
    counts cannot be less noisy than that. At a full season it gives the plain z-score.
    Assumes the spread of true team levels (tau2) is similar from season to season.
    """
    n_now = float(np.mean([d.get("gp") or 0 for d in teams.values()]))
    raw = _raw(teams)
    out = {}
    for f in ("oz", "hd"):
        x = raw[f]
        v = np.array(list(x.values()), dtype=float)
        mean, var_now = v.mean(), v.var()
        var_full, n_full = ref[f], ref["gp"]
        if n_now >= n_full - 1:                       # a full season: plain z-score
            s2, tau2, factor = 0.0, var_now, 1 / np.sqrt(var_now)
        else:
            s2 = max(0.0, (var_now - var_full) / (1 / n_now - 1 / n_full))
            if f == "hd":
                # Shots are counts, so per-game noise is at least Poisson (variance = mean).
                s2 = max(s2, mean)
            tau2 = max(var_full - s2 / n_full, 1e-12)
            r_full = tau2 / (tau2 + s2 / n_full)
            factor = (tau2 / (tau2 + s2 / n_now)) / (np.sqrt(tau2 + s2 / n_full) * r_full)
        r_now = tau2 / (tau2 + s2 / n_now)
        out[f] = {t: (val - mean) * factor for t, val in x.items()}
        msg = (f"  {f}: spread now {np.sqrt(var_now):.4g} at {n_now:.0f} games, "
               f"full seasons {np.sqrt(var_full):.4g} at {n_full:.0f}; "
               f"reliability now {r_now:.2f}, full season "
               f"{tau2 / (tau2 + s2 / n_full):.2f}")
        if f == "hd":
            msg += f"; noise variance per game {s2:.2f} (Poisson floor {mean:.2f})"
        log(msg)
    if feature in ("oz", "hd"):
        return out[feature]
    if feature == "both":
        teams_all = set(out["oz"]) | set(out["hd"])
        return {t: (out["oz"].get(t, 0.0) + out["hd"].get(t, 0.0)) / 2 for t in teams_all}
    raise ValueError(f"unknown EDGE feature {feature!r}; use one of {FEATURES}")
