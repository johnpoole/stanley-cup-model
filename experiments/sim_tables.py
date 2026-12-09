"""Stage 1: simulate every past season at four checkpoints under each model variant,
and cache the odds tables to output/experiments/tables.json.

Each table is what the variant would have said on that day, using only games
played before it. Stage 2 (analyze.py) scores them and tries corrections.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cupodds import backtest as bt  # noqa: E402
from cupodds.cli import load_all  # noqa: E402
from cupodds.raters import EloRater, make_rater  # noqa: E402
from cupodds.simulate import SimConfig, Simulator  # noqa: E402

# Seasons with a finished playoff in the current format (2019-20 and 2020-21 used one-off formats).
SEASONS = [20142015, 20152016, 20162017, 20172018, 20182019,
           20212022, 20222023, 20232024, 20242025, 20252026]
FRACS = [0.0, 0.25, 0.5, 0.75]
N_SIMS = 4000
OUT = ROOT / "output" / "experiments" / "tables.json"
BASE_PARAMS = json.loads((ROOT / "output" / "params_before_calibration.json").read_text())


class TEloRater(EloRater):
    """Elo with heavy-tailed (Student t) rating draws: most teams are what their rating
    says, but now and then one is far better or worse (injuries, a hot goalie)."""
    df: float = 3.0

    def draw(self, abbrevs, n, rng, horizon: float = 1.0):
        base = np.array([self.model.ratings.get(a, 1500.0) for a in abbrevs])
        # Scale so the t draws have the same spread as a normal with sd rating_sd.
        scale = self.rating_sd * np.sqrt((self.df - 2) / self.df)
        noise = scale * rng.standard_t(self.df, (n, len(base)))
        return {"R": np.tile(base, (n, 1)) + noise}


@dataclass
class Variant:
    name: str
    kind: str            # "elo", "telo", "poisson", "standings"
    params: dict
    sd: float = 0.0
    df: float = 3.0


def elo_params(**over) -> dict:
    p = json.loads(json.dumps(BASE_PARAMS))
    p["elo"].update(over)
    return p


ORIGINAL = {"elo": {"k": 6, "home_ice": 50, "playoff_home_ice": 50, "season_carryover": 0.7,
                    "extra_time_result": 0.6}}

VARIANTS = (
    [Variant(f"elo_sd{sd}", "elo", elo_params(), sd) for sd in (0, 15, 25, 50, 75, 100, 150)]
    + [Variant(f"telo_sd{sd}", "telo", elo_params(), sd) for sd in (25, 50, 75, 100)]
    + [Variant(f"elo_carry{c}_sd{sd}", "elo", elo_params(season_carryover=c), sd)
       for c in (0.5, 0.6) for sd in (25, 50)]
    + [Variant("original_sd25", "elo", ORIGINAL, 25)]
    + [Variant("poisson", "poisson", BASE_PARAMS)]
    + [Variant("standings", "standings", {})]
)


def build(v: Variant):
    if v.kind == "standings":
        return bt.StandingsOnly()
    if v.kind == "poisson":
        return make_rater("poisson", v.params)
    r = make_rater("elo", v.params)
    if v.kind == "telo":
        t = TEloRater(r.config, rating_sd=v.sd)
        t.df = v.df
        return t
    r.rating_sd = v.sd
    r.drift_sd = 0.0
    return r


def main():
    teams_by_season, games = load_all(ROOT / "data")
    cache = json.loads(OUT.read_text()) if OUT.exists() else {}
    t0 = time.time()
    for season in SEASONS:
        actual = bt.actual_outcomes(games, season)
        champs = [t for t, r in actual.items() if r == 4]
        if len(champs) != 1 or sum(1 for r in actual.values() if r >= 0) != 16:
            raise ValueError(f"{season}: expected 16 playoff teams and 1 champion, got "
                             f"{sum(1 for r in actual.values() if r >= 0)} teams, champions {champs}")
        for frac in FRACS:
            cutoff = bt.checkpoint_date(games, season, frac)
            history, this = bt.as_of(games, season, cutoff)
            as_of_date = cutoff if frac > 0 else min(g.date for g in this)
            known = history + [g for g in this if g.is_final]
            for v in VARIANTS:
                key = f"{season}|{frac}|{v.name}"
                if key in cache:
                    continue
                rater = build(v).fit(known, as_of=as_of_date, season=season)
                res = Simulator(teams_by_season[season], this, rater, season,
                                SimConfig(n_sims=N_SIMS, seed=11)).run()
                cache[key] = {r["team"]: {k: r[k] for k in
                                          ("playoffs", "round2", "conf_final", "cup_final", "cup")}
                              for r in res.table()}
            print(f"  {season} @ {frac:.0%} done  ({time.time() - t0:.0f}s)", flush=True)
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(cache))
    actual_all = {s: bt.actual_outcomes(games, s) for s in SEASONS}
    (OUT.parent / "actual.json").write_text(json.dumps({str(s): a for s, a in actual_all.items()}))
    print(f"Saved {len(cache)} tables to {OUT}")


if __name__ == "__main__":
    main()
