"""Command line entry point: python -m cupodds <command>."""
from __future__ import annotations

import argparse
import csv
import json
import datetime as dt
import sys
from pathlib import Path

import numpy as np

from .elo import EloConfig, EloModel, evaluate
from .nhl_api import fetch_all, load_json
from .raters import make_rater
from .simulate import SimConfig, Simulator
from . import backtest as bt


def current_season(today: dt.date | None = None) -> int:
    today = today or dt.date.today()
    start = today.year if today.month >= 8 else today.year - 1
    return start * 10000 + start + 1


def load_all(data_dir: Path):
    """(teams by season, all games). Teams carry each season's divisions."""
    files = sorted(data_dir.glob("season_*.json"))
    if not files:
        sys.exit(f"No data in {data_dir}/. Run `python -m cupodds fetch` (or `sample`) first.")
    games, teams_by_season = [], {}
    for f in files:
        t, g = load_json(f)
        games.extend(g)
        teams_by_season[int(f.stem.split("_")[1])] = t
    return teams_by_season, games


def load_data(data_dir: Path):
    teams_by_season, games = load_all(data_dir)
    season = max(g.season for g in games)
    return teams_by_season[season], games, season


def load_params(args) -> dict:
    """Tuned parameters (from `tune`) if present, then command line Elo overrides."""
    params: dict = {}
    if args.params and args.params.exists():
        params = json.loads(args.params.read_text())
    elo = params.setdefault("elo", {})
    for flag, key in (("k", "k"), ("home_ice", "home_ice"), ("carryover", "season_carryover")):
        if getattr(args, flag) is not None:
            elo[key] = getattr(args, flag)
    if getattr(args, "rating_sd", None) is not None:
        elo["rating_sd"] = args.rating_sd
    return params


def fitted_model(games, args) -> tuple[EloModel, list]:
    p = load_params(args).get("elo", {})
    cfg = EloConfig(**{k: v for k, v in p.items() if k not in ("rating_sd", "drift_sd")})
    model = EloModel(cfg)
    history = model.fit(games)
    return model, history


def cmd_fetch(args):
    latest = current_season()
    seasons = [latest - i * 10001 for i in range(args.seasons)]
    print(f"Fetching seasons {', '.join(map(str, sorted(seasons)))} from api-web.nhle.com")
    fetch_all(seasons, args.data_dir)


def cmd_sample(args):
    from .sample import write_sample
    strengths = write_sample(args.data_dir, current_season())
    best = sorted(strengths, key=strengths.get, reverse=True)[:5]
    print(f"Wrote sample data to {args.data_dir}/. Strongest made-up teams: {', '.join(best)}")


def cmd_ratings(args):
    teams, games, season = load_data(args.data_dir)
    rater = make_rater(args.model, load_params(args)).fit(
        [g for g in games if g.is_final], season=season)
    abbrevs = [t.abbrev for t in teams]
    if args.model == "elo":
        st = rater.strengths(abbrevs)
        print(f"Elo ratings, {season}")
        for i, t in enumerate(sorted(abbrevs, key=st.get, reverse=True), 1):
            print(f"{i:3d}. {t:4s} {st[t]:7.1f}")
        return
    poi = rater if args.model == "poisson" else rater.poisson
    st = poi.strengths(abbrevs)
    base = float(np.exp(poi.beta[0]))
    print(f"Goals model, {season}: league average {base:.2f} regulation goals per team-game, "
          f"home ice x{np.exp(poi.beta[1]):.3f}")
    print("  Goals for/against are per game vs an average opponent on neutral ice. "
          "Net = expected goal differential.")
    rows = [(t, base * np.exp(st[t][0]), base * np.exp(st[t][1])) for t in abbrevs]
    rows.sort(key=lambda r: r[1] - r[2], reverse=True)
    for i, (t, gf, ga) in enumerate(rows, 1):
        print(f"{i:3d}. {t:4s}  GF {gf:4.2f}  GA {ga:4.2f}  net {gf - ga:+5.2f}")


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
    rater = make_rater(args.model, load_params(args)).fit(
        [g for g in games if g.is_final], season=season)
    this = [g for g in games if g.season == season]
    if args.edge:
        from . import edge
        feats = edge.load_edge(args.data_dir, season)
        if not feats:
            sys.exit(f"No EDGE data for {season}. Run `python -m cupodds fetch-edge` first.")
        # The weight was fitted on full-season totals. Shrink partial-season values
        # toward the mean by how noisy they still are (empirical Bayes).
        ref = edge.full_season_reference(args.data_dir, season)
        if not ref:
            sys.exit("Need at least one complete past season of EDGE data. Run fetch-edge.")
        print(f"EDGE: {args.edge}, weight {args.edge_weight} per full-season SD, "
              f"applied to {args.edge_scope}; reference seasons {ref['seasons']}")
        scores = edge.shrunk_scores(feats, ref, args.edge)
        if args.edge_scope == "playoffs":
            rater = edge.PlayoffBoost(rater, {t: args.edge_weight * z for t, z in scores.items()})
        else:
            rater = edge.apply_edge(rater, scores, args.edge_weight)
        top = sorted(scores.items(), key=lambda kv: -kv[1])[:5]
        print("  largest boosts (Elo points): " +
              ", ".join(f"{t} {args.edge_weight * z:+.0f}" for t, z in top))
    params = load_params(args)
    xg_weight = args.xg_weight if args.xg_weight is not None else \
        params.get("xg", {}).get("weight", 0.0)
    if xg_weight:
        from . import xg
        import datetime as _dt
        records = xg.Records(xg.load_moneypuck(args.data_dir))
        last = max(g.date for g in this if g.is_final) if any(g.is_final for g in this) \
            else min(g.date for g in this)
        before = (_dt.date.fromisoformat(last) + _dt.timedelta(days=1)).isoformat()
        z = records.scores(before, [t.abbrev for t in teams],
                           params.get("xg", {}).get("half_life_days", 180.0), "xg")
        rater = xg.RatingBoost(rater, {t: xg_weight * v for t, v in z.items()})
        top = sorted(z.items(), key=lambda kv: -kv[1])[:5]
        print(f"xG (MoneyPuck.com): weight {xg_weight:g} Elo points per talent SD; largest: "
              + ", ".join(f"{t} {xg_weight * v:+.0f}" for t, v in top))
    sim = Simulator(teams, this, rater, season, SimConfig(n_sims=args.sims, seed=args.seed))
    if sim.playoff_games_played:
        print("Warning: playoffs have started. This version re-simulates the playoffs from "
              "scratch and ignores series already in progress.", file=sys.stderr)
    print(f"Season {season}, model {args.model}: {len(sim.rem_home)} regular season games left, "
          f"{args.sims:,} simulations\n")
    rows = sim.run().table()
    has_range = "cup_lo" in rows[0]
    print(f"{'Team':5s} {'Pts':>6s} {'Playoffs':>9s} {'Rd 2':>7s} {'Conf F':>7s} {'Final':>7s} {'Cup':>7s}"
          + ("   Cup 80% range" if has_range else ""))
    for r in rows:
        print(f"{r['team']:5s} {r['proj_points']:6.1f} {r['playoffs']:9.1%} {r['round2']:7.1%} "
              f"{r['conf_final']:7.1%} {r['cup_final']:7.1%} {r['cup']:7.1%}"
              + (f"   {r['cup_lo']:5.1%} - {r['cup_hi']:5.1%}" if has_range else ""))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {args.out}")


def cmd_web(args):
    """Build a single-file web page (D3.js) of the latest odds and open it."""
    import webbrowser
    from .simulate import current_standings

    def read(path):
        if not path.exists():
            return None
        with path.open(newline="") as fh:
            return {r["team"]: {k: (float(v) if k != "team" else v) for k, v in r.items()}
                    for r in csv.DictReader(fh)}

    default = read(args.odds)
    if default is None:
        sys.exit(f"No odds at {args.odds}. Run `python -m cupodds simulate` first.")
    edge_odds = read(args.edge_odds)
    teams, games, season = load_data(args.data_dir)
    points, _ = current_standings(teams, games, season)
    reg = [g for g in games if g.season == season and g.game_type == 2]
    gp = {t.abbrev: 0 for t in teams}
    for g in reg:
        if g.is_final:
            for t in (g.home, g.away):
                if t in gp:
                    gp[t] += 1
    played = sum(1 for g in reg if g.is_final)
    stamp = dt.datetime.fromtimestamp(args.odds.stat().st_mtime).strftime("%b %d, %Y %H:%M")
    data = {
        "season_label": f"{season // 10000}-{str(season % 10000)[2:]}",
        "updated": stamp,
        "games_played": f"{played:,}", "games_total": f"{len(reg):,}",
        "sims": f"{args.sims:,}",
        "teams": {t.abbrev: {"name": t.name, "conf": (t.conference or "?")[0].upper(),
                             "points": int(points[i]), "gp": gp[t.abbrev]}
                  for i, t in enumerate(teams)},
        "default": default,
        "edge": edge_odds,
        "footnote": (
            "Default forecast: Elo ratings (90%) blended with a goals model (10%), "
            "adjusted for each team's 5-on-5 expected-goals share (shrunk toward average "
            "by how many games back it), with the rest of the season and the playoff "
            "bracket simulated many times. "
            "\"With tracking data\" adds NHL EDGE zone time and high-danger shots as a "
            "playoff-only boost. It is experimental and not yet trusted."
            " Data: NHL API, personal non-commercial use. Expected goals data from "
            "<a href=\"https://moneypuck.com\">MoneyPuck.com</a>."),
    }
    template = (Path(__file__).parent / "web_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data).replace("</", "<\\/")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(template.replace("/*DATA*/", payload), encoding="utf-8")
    print(f"Saved {args.out}" + ("" if edge_odds else " (no tracking odds found, that toggle is off)"))
    if not args.no_open:
        webbrowser.open(args.out.resolve().as_uri())


def _backtest_seasons(games, args):
    have = sorted({g.season for g in games})
    if args.seasons:
        return [int(x) for x in args.seasons.split(",")]
    # default: every complete season after the first two (they warm the models up)
    latest = max(have)
    return [s for s in have[2:] if s != latest]


def cmd_backtest(args):
    teams_by_season, games = load_all(args.data_dir)
    seasons = _backtest_seasons(games, args)
    models = args.models.split(",")
    params = load_params(args)
    by_id = {g.game_id: g for g in games}
    print(f"Backtest seasons: {', '.join(map(str, seasons))}")
    print("Parameters:", json.dumps(params) if params else "defaults")

    print("\n== Game by game (walk-forward) ==")
    print(f"{'model':10s} {'games':>6s} {'log loss':>9s} {'Brier':>7s} {'accuracy':>9s}")
    for m in models:
        s = bt.score_games(bt.walk_forward(m, games, seasons, params, args.refit_days), by_id)
        print(f"{m:10s} {s['games']:6d} {s['log_loss']:9.4f} {s['brier']:7.4f} {s['accuracy']:9.1%}")
    print("(lower log loss / Brier is better; a coin flip scores 0.6931 / 0.2500)")

    if args.games_only:
        return
    print(f"\n== Season odds vs what happened ({args.sims:,} sims per run) ==")
    fracs = [float(x) for x in args.checkpoints.split(",")]
    scores, calib = bt.season_backtest(teams_by_season, games, seasons, fracs, models,
                                       params, args.sims)
    rows = bt.summarize(scores)
    print(f"\n{'chkpt':>6s} {'model':10s} {'PO Brier':>9s} {'PO logl':>8s} {'Rounds Br':>10s} "
          f"{'Rnds logl':>10s} {'Cup logl':>9s} {'P(champ)':>9s} {'champ rank':>11s}")
    for r in rows:
        print(f"{r['checkpoint']:>6s} {r['model']:10s} {r['playoff_brier']:9.4f} "
              f"{r['playoff_logloss']:8.4f} {r['rounds_brier']:10.4f} {r['rounds_logloss']:10.4f} "
              f"{r['cup_logloss']:9.3f} {r['champ_prob']:9.1%} {r['champ_rank']:11.1f}")
    print("(Cup log loss: uniform guess = 3.466. Champ rank: where the eventual winner ranked.)")
    print("\n== Correct picks per playoff level (average per season) ==")
    print("Model's top 16 to make the playoffs, top 8 to reach round 2, top 4 to reach the")
    print("conference finals, top 2 to reach the Cup final, top 1 to win it.")
    print(f"{'chkpt':>6s} {'model':10s} {'Playoffs/16':>12s} {'Round2/8':>9s} {'ConfF/4':>8s} "
          f"{'Final/2':>8s} {'Cup/1':>6s}")
    for r in rows:
        h = r["hits"]
        print(f"{r['checkpoint']:>6s} {r['model']:10s} {h[0]:12.1f} {h[1]:9.1f} {h[2]:8.1f} "
              f"{h[3]:8.1f} {h[4]:6.2f}")
    print(f"{'':>6s} {'random':10s} {8.0:12.1f} {2.0:9.1f} {0.5:8.1f} {0.125:8.1f} {1 / 32:6.2f}"
          "   (expected from blind guessing)")

    print("\n== Calibration of playoff odds (all seasons and checkpoints) ==")
    for m in models:
        print(f"{m}:  predicted bucket -> teams, mean predicted, actual rate")
        for b, n, p, y in bt.calibration_table(calib[m]):
            print(f"   {b:>9s}  n={n:4d}  predicted {p:6.1%}  actual {y:6.1%}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(scores[0].__dict__))
            w.writeheader()
            w.writerows(s.__dict__ for s in scores)
        print(f"\nSaved per-season scores to {args.out}")


def cmd_tune(args):
    _, games = load_all(args.data_dir)
    seasons = _backtest_seasons(games, args)
    print(f"Tuning on walk-forward game log loss over {', '.join(map(str, seasons))}")
    best = bt.tune(games, seasons, args.refit_days)
    best["elo"]["rating_sd"] = 25.0
    args.params.parent.mkdir(parents=True, exist_ok=True)
    args.params.write_text(json.dumps(best, indent=2))
    print(f"\nSaved {args.params}; ratings, simulate and backtest now use it.")


def cmd_tune_odds(args):
    teams_by_season, games = load_all(args.data_dir)
    seasons = _backtest_seasons(games, args)
    params = load_params(args)
    fracs = [float(x) for x in args.checkpoints.split(",")]
    print(f"Tuning simulation uncertainty on season odds over {', '.join(map(str, seasons))}")
    best = bt.tune_uncertainty(teams_by_season, games, seasons, fracs, params, args.sims)
    args.params.parent.mkdir(parents=True, exist_ok=True)
    args.params.write_text(json.dumps(best, indent=2))
    print(f"\nSaved {args.params}")


def cmd_cv_odds(args):
    teams_by_season, games = load_all(args.data_dir)
    seasons = _backtest_seasons(games, args)
    params = load_params(args)
    fracs = [float(x) for x in args.checkpoints.split(",")]
    print(f"Cross-validating simulation uncertainty over {', '.join(map(str, seasons))}")
    best, results, calib = bt.cv_uncertainty(teams_by_season, games, seasons, fracs, params,
                                             args.sims)
    print("\n== Held-out score per season (playoff + round log loss, lower is better) ==")
    for r in results:
        print(f"  {r['season']}  before {r['score_before']:.4f}   cross-validated {r['score_cv']:.4f}")
    n = len(results)
    print(f"  mean      before {sum(r['score_before'] for r in results) / n:.4f}   "
          f"cross-validated {sum(r['score_cv'] for r in results) / n:.4f}")
    print("\n== Calibration of held-out playoff odds (blend) ==")
    for name, pairs in calib.items():
        print(f"{name}:")
        for b, k, p, y in bt.calibration_table(pairs):
            print(f"   {b:>9s}  n={k:4d}  predicted {p:6.1%}  actual {y:6.1%}")
    print("\nSettings tuned on all seasons:", json.dumps({k: best[k] for k in ("elo", "poisson", "blend")}))
    if args.save:
        args.params.write_text(json.dumps(best, indent=2))
        print(f"Saved {args.params}")


def cmd_experiment(args):
    from . import experiments as ex
    teams_by_season, games = load_all(args.data_dir)
    seasons = _backtest_seasons(games, args)
    params = load_params(args)
    fracs = [float(x) for x in args.checkpoints.split(",")]
    print(f"Experiment bench over {', '.join(map(str, seasons))}")
    only = args.only.split(",") if args.only else None
    report, _ = ex.run_bench(teams_by_season, games, seasons, fracs, params, args.sims, only)
    ex.print_report(report)

    # This season with the winning variant
    best = min(report, key=lambda k: report[k]["score"])
    setting = report[best]["best_all"]
    teams, _, season = load_data(args.data_dir)
    this = [g for g in games if g.season == season]
    case = ex.Case(season, 0.0, {}, this, teams, [g for g in games if g.is_final],
                   make_rater("elo", params).fit([g for g in games if g.is_final], season=season))
    fn = ex.variants(params)[best][1]
    table = fn(case, setting, 20_000)
    rows = sorted(table.values(), key=lambda r: -r["cup"])
    print(f"\n== {season} with the best variant: {best} {setting} (20,000 sims) ==")
    print(f"{'Team':5s} {'Playoffs':>9s} {'Rd 2':>7s} {'Conf F':>7s} {'Final':>7s} {'Cup':>7s}")
    for r in rows:
        print(f"{r['team']:5s} {r['playoffs']:9.1%} {r['round2']:7.1%} {r['conf_final']:7.1%} "
              f"{r['cup_final']:7.1%} {r['cup']:7.1%}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {args.out}")


def cmd_fetch_edge(args):
    from .edge_fetch import fetch_edge
    latest = current_season()
    seasons = [s for s in (latest - i * 10001 for i in range(args.seasons)) if s >= 20212022]
    fetch_edge(sorted(seasons), args.data_dir)


def cmd_edge_test(args):
    from . import edge
    teams_by_season, games = load_all(args.data_dir)
    seasons = _backtest_seasons(games, args)
    params = load_params(args)
    print(f"EDGE playoff test over {', '.join(map(str, seasons))}")
    res = edge.playoff_test(teams_by_season, games, seasons, params, args.data_dir,
                            args.model, args.sims)
    edge.print_playoff_test(res)


def cmd_xg_test(args):
    from . import xg
    teams_by_season, games = load_all(args.data_dir)
    seasons = _backtest_seasons(games, args)
    params = load_params(args)
    records = xg.Records(xg.load_moneypuck(args.data_dir))
    print(f"xG / goaltending test over {', '.join(map(str, seasons))} "
          f"(half-life {args.half_life:g} days). Data: MoneyPuck.com")
    if args.what in ("games", "both"):
        res = xg.game_test(games, records, seasons, params, args.half_life)
        xg.print_game_test(res)
    if args.what in ("seasons", "both"):
        fracs = [float(x) for x in args.fracs.split(",")]
        out = xg.season_test(teams_by_season, games, records, seasons, fracs, params,
                             half_life=args.half_life, n_sims=args.sims)
        xg.print_season_test(out, fracs)


def main(argv=None):
    p = argparse.ArgumentParser(prog="cupodds", description="Stanley Cup odds from Elo + Monte Carlo")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--params", type=Path, default=Path("output/params.json"),
                   help="tuned parameters written by `tune` (used if it exists)")
    p.add_argument("--k", type=float, help="Elo K factor (default 6)")
    p.add_argument("--home-ice", type=float, help="Elo points for home ice (default 50)")
    p.add_argument("--carryover", type=float, help="share of Elo kept between seasons (default 0.7)")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download games from the NHL API")
    f.add_argument("--seasons", type=int, default=3, help="how many seasons, counting this one")
    f.set_defaults(func=cmd_fetch)

    sub.add_parser("sample", help="write made-up data for offline testing").set_defaults(func=cmd_sample)
    r = sub.add_parser("ratings", help="print current team ratings")
    r.add_argument("--model", default="elo", choices=["elo", "poisson", "blend"])
    r.set_defaults(func=cmd_ratings)
    sub.add_parser("evaluate", help="score Elo's game predictions").set_defaults(func=cmd_evaluate)

    s = sub.add_parser("simulate", help="estimate playoff and Cup odds")
    s.add_argument("--sims", type=int, default=20_000)
    s.add_argument("--model", default="blend", choices=["elo", "poisson", "blend"])
    s.add_argument("--rating-sd", type=float,
                   help="Elo per-sim rating noise (default 25; 0 treats Elo as exact)")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--edge", choices=["oz", "hd", "both"], help="add NHL EDGE tracking stats")
    s.add_argument("--edge-weight", type=float, default=30.0,
                   help="Elo points per standard deviation of the EDGE feature at a full season")
    s.add_argument("--edge-scope", choices=["playoffs", "all"], default="playoffs",
                   help="apply the EDGE boost to playoff games only (default) or to all games")
    s.add_argument("--xg-weight", type=float, default=None,
                   help="Elo points per talent SD of MoneyPuck 5v5 xG share "
                        "(default: params xg.weight, else 0)")
    s.add_argument("--out", type=Path, default=Path("output/cup_odds.csv"))
    s.set_defaults(func=cmd_simulate)

    b = sub.add_parser("backtest", help="score models on past seasons")
    b.add_argument("--seasons", help="comma list, e.g. 20222023,20232024 (default: all complete "
                                     "seasons after the first two)")
    b.add_argument("--models", default="standings,elo,poisson,blend")
    b.add_argument("--checkpoints", default="0,0.25,0.5,0.75",
                   help="share of the regular season played at each test point")
    b.add_argument("--sims", type=int, default=5000)
    b.add_argument("--refit-days", type=int, default=7, help="goals model refit interval")
    b.add_argument("--games-only", action="store_true", help="skip the season simulations")
    b.add_argument("--rating-sd", type=float, help="Elo per-sim rating noise")
    b.add_argument("--out", type=Path, default=Path("output/backtest_seasons.csv"))
    b.set_defaults(func=cmd_backtest)

    t = sub.add_parser("tune", help="grid-search model parameters on past seasons")
    t.add_argument("--seasons", help="comma list (default: as backtest)")
    t.add_argument("--refit-days", type=int, default=14)
    t.set_defaults(func=cmd_tune)

    o = sub.add_parser("tune-odds", help="tune simulation uncertainty on past season odds "
                                         "(run after `tune`)")
    o.add_argument("--seasons", help="comma list (default: as backtest)")
    o.add_argument("--checkpoints", default="0,0.25,0.5,0.75")
    o.add_argument("--sims", type=int, default=2000)
    o.set_defaults(func=cmd_tune_odds)

    v = sub.add_parser("cv-odds", help="leave-one-season-out check of simulation uncertainty")
    v.add_argument("--seasons", help="comma list (default: as backtest)")
    v.add_argument("--checkpoints", default="0,0.25,0.5,0.75")
    v.add_argument("--sims", type=int, default=2000)
    v.add_argument("--save", action="store_true", help="write the all-season settings to --params")
    v.set_defaults(func=cmd_cv_odds)

    e = sub.add_parser("experiment", help="try many calibration ideas, season-by-season held out")
    e.add_argument("--seasons", help="comma list (default: as backtest)")
    e.add_argument("--checkpoints", default="0,0.25,0.5,0.75")
    e.add_argument("--sims", type=int, default=2000)
    e.add_argument("--only", help="comma list of variants to run, e.g. base,shrink,mix")
    e.add_argument("--out", type=Path, default=Path("output/cup_odds_experiment.csv"))
    e.set_defaults(func=cmd_experiment)

    fe = sub.add_parser("fetch-edge", help="download NHL EDGE team tracking stats (2021-22 on)")
    fe.add_argument("--seasons", type=int, default=6, help="how many seasons, counting this one")
    fe.set_defaults(func=cmd_fetch_edge)

    w = sub.add_parser("web", help="build an interactive web page of the odds and open it")
    w.add_argument("--odds", type=Path, default=Path("output/cup_odds.csv"))
    w.add_argument("--edge-odds", type=Path, default=Path("output/cup_odds_edge.csv"))
    w.add_argument("--sims", type=int, default=20000, help="simulation count to show on the page")
    w.add_argument("--out", type=Path, default=Path("output/cup_odds.html"))
    w.add_argument("--no-open", action="store_true", help="don't open a browser")
    w.set_defaults(func=cmd_web)

    et = sub.add_parser("edge-test", help="test EDGE stats on past playoffs")
    et.add_argument("--seasons", help="comma list (default: as backtest)")
    et.add_argument("--model", default="elo", choices=["elo", "blend"])
    et.add_argument("--sims", type=int, default=5000)
    et.set_defaults(func=cmd_edge_test)

    xt = sub.add_parser("xg-test", help="test MoneyPuck expected goals and goaltending")
    xt.add_argument("--seasons", help="comma list (default: as backtest)")
    xt.add_argument("--what", choices=["games", "seasons", "both"], default="both")
    xt.add_argument("--fracs", default="0,0.25,0.5,0.75")
    xt.add_argument("--sims", type=int, default=3000)
    xt.add_argument("--half-life", type=float, default=180.0)
    xt.set_defaults(func=cmd_xg_test)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
