"""Command line entry point: python -m cupodds <command>."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

from .elo import EloConfig, EloModel, evaluate
from .nhl_api import fetch_all, load_json
from .simulate import SimConfig, Simulator


def current_season(today: dt.date | None = None) -> int:
    today = today or dt.date.today()
    start = today.year if today.month >= 8 else today.year - 1
    return start * 10000 + start + 1


def load_data(data_dir: Path):
    files = sorted(data_dir.glob("season_*.json"))
    if not files:
        sys.exit(f"No data in {data_dir}/. Run `python -m cupodds fetch` first.")
    games, teams = [], []
    for f in files:
        t, g = load_json(f)
        games.extend(g)
        teams = t                     # alignment of the latest season
    season = max(g.season for g in games)
    return teams, games, season


def fitted_model(games, args) -> tuple[EloModel, list]:
    cfg = EloConfig(k=args.k, home_ice=args.home_ice, season_carryover=args.carryover)
    model = EloModel(cfg)
    history = model.fit(games)
    return model, history


def cmd_fetch(args):
    latest = current_season()
    seasons = [latest - i * 10001 for i in range(args.seasons)]
    print(f"Fetching seasons {', '.join(map(str, sorted(seasons)))} from api-web.nhle.com")
    fetch_all(seasons, args.data_dir)


def cmd_ratings(args):
    teams, games, season = load_data(args.data_dir)
    model, _ = fitted_model(games, args)
    print(f"Elo ratings after {season} games played so far")
    for i, t in enumerate(sorted((t.abbrev for t in teams), key=model.rating, reverse=True), 1):
        print(f"{i:3d}. {t:4s} {model.rating(t):7.1f}")


def cmd_evaluate(args):
    _, games, _ = load_data(args.data_dir)
    model, history = fitted_model(games, args)
    first_season = min(g.season for g in games)
    warmup = sum(1 for g, _ in history if g.season == first_season)
    stats = evaluate(history, skip_first=warmup)
    print(f"Pre-game predictions after the first season (warm-up): {stats}")
    print("Baseline to beat: always picking the home team scores log loss ~0.69 and ~53-55% accuracy.")


def cmd_simulate(args):
    teams, games, season = load_data(args.data_dir)
    model, _ = fitted_model(games, args)
    sim = Simulator(teams, games, model, season,
                    SimConfig(n_sims=args.sims, rating_sd=args.rating_sd, seed=args.seed))
    if sim.playoff_games_played:
        print("Warning: playoffs have started. This version re-simulates the playoffs from "
              "scratch and ignores series already in progress.", file=sys.stderr)
    print(f"Season {season}: {len(sim.rem_home)} regular season games left, {args.sims:,} simulations\n")
    rows = sim.run().table()
    print(f"{'Team':5s} {'Pts':>6s} {'Playoffs':>9s} {'Rd 2':>7s} {'Conf F':>7s} {'Final':>7s} {'Cup':>7s}")
    for r in rows:
        print(f"{r['team']:5s} {r['proj_points']:6.1f} {r['playoffs']:9.1%} {r['round2']:7.1%} "
              f"{r['conf_final']:7.1%} {r['cup_final']:7.1%} {r['cup']:7.1%}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {args.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="cupodds", description="Stanley Cup odds from Elo + Monte Carlo")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--k", type=float, default=6.0, help="Elo K factor")
    p.add_argument("--home-ice", type=float, default=50.0, help="Elo points for home ice")
    p.add_argument("--carryover", type=float, default=0.7, help="share of rating kept between seasons")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download games from the NHL API")
    f.add_argument("--seasons", type=int, default=3, help="how many seasons, counting this one")
    f.set_defaults(func=cmd_fetch)

    sub.add_parser("ratings", help="print current Elo ratings").set_defaults(func=cmd_ratings)
    sub.add_parser("evaluate", help="score Elo's game predictions").set_defaults(func=cmd_evaluate)

    s = sub.add_parser("simulate", help="estimate playoff and Cup odds")
    s.add_argument("--sims", type=int, default=20_000)
    s.add_argument("--rating-sd", type=float, default=25.0,
                   help="per-sim rating noise; 0 treats Elo as exact")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", type=Path, default=Path("output/cup_odds.csv"))
    s.set_defaults(func=cmd_simulate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
