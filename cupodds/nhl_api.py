"""Fetch teams and games from the NHL's public web API (api-web.nhle.com).

The API is free and needs no key, but nhl.com terms allow personal,
non-commercial use only. Be polite: results are cached to data/ so each
season is downloaded once, and a fetch only re-downloads the current season.

Endpoints used (community docs: https://github.com/Zmalski/NHL-API-Reference):
  /v1/standings/now                          -> teams, conferences, divisions
  /v1/standings/{YYYY-MM-DD}                 -> same, for a past date
  /v1/club-schedule-season/{TEAM}/{season}   -> one team's full schedule + scores
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

from .models import Game, Team

BASE = "https://api-web.nhle.com/v1"
FINAL_STATES = {"OFF", "FINAL"}


def _get(path: str, session: requests.Session, retries: int = 3) -> dict:
    url = f"{BASE}/{path.lstrip('/')}"
    for attempt in range(retries):
        resp = session.get(url, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 404:
            raise FileNotFoundError(url)
        time.sleep(1.5 * (attempt + 1))
    resp.raise_for_status()
    return {}


def fetch_teams(session: requests.Session, date: str | None = None,
                conferences: bool = True) -> list[Team]:
    """Teams with their conference and division, from the standings endpoint.

    In 2020-21 the league used four divisions and no conferences; pass
    conferences=False for such a season and each team's conference is "".
    """
    data = _get(f"standings/{date or 'now'}", session)
    teams = []
    for row in data.get("standings", []):
        abbrev = row["teamAbbrev"]["default"]
        name = row.get("teamName", {}).get("default", abbrev)
        conference = row["conferenceName"] if conferences else ""
        teams.append(Team(abbrev, name, conference, row["divisionName"]))
    return sorted(teams, key=lambda t: t.abbrev)


def parse_game(raw: dict) -> Game | None:
    if raw.get("gameType") not in (2, 3):   # skip preseason (1) and all-star games
        return None
    final = raw.get("gameState") in FINAL_STATES
    home, away = raw["homeTeam"], raw["awayTeam"]
    return Game(
        game_id=int(raw["id"]),
        season=int(raw["season"]),
        game_type=int(raw["gameType"]),
        date=raw.get("gameDate") or raw.get("startTimeUTC", "")[:10],
        home=home["abbrev"],
        away=away["abbrev"],
        home_score=home.get("score") if final else None,
        away_score=away.get("score") if final else None,
        last_period=(raw.get("gameOutcome") or {}).get("lastPeriodType") if final else None,
    )


def fetch_season_games(season: int, team_abbrevs: list[str],
                       session: requests.Session, pause: float = 0.25) -> list[Game]:
    """All regular season and playoff games of a season, deduplicated across teams."""
    games: dict[int, Game] = {}
    for abbrev in team_abbrevs:
        try:
            data = _get(f"club-schedule-season/{abbrev}/{season}", session)
        except FileNotFoundError:
            continue    # team did not exist that season (e.g. relocation)
        for raw in data.get("games", []):
            game = parse_game(raw)
            if game is not None:
                games[game.game_id] = game
        time.sleep(pause)
    return sorted(games.values(), key=lambda g: (g.date, g.game_id))


# ---------------------------------------------------------------- caching

def save_json(path: Path, teams: list[Team], games: list[Game]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "teams": [t.__dict__ for t in teams],
        "games": [g.__dict__ for g in games],
    }
    path.write_text(json.dumps(payload, indent=1))


# Phoenix became Arizona in 2014, and Arizona's players and staff moved to Utah in 2024.
# One franchise, so one rating.
ALIASES = {"PHX": "UTA", "ARI": "UTA"}


def load_json(path: Path) -> tuple[list[Team], list[Game]]:
    payload = json.loads(path.read_text())
    teams = [Team(**{**t, "abbrev": ALIASES.get(t["abbrev"], t["abbrev"])}) for t in payload["teams"]]
    games = [Game(**{**g, "home": ALIASES.get(g["home"], g["home"]),
                     "away": ALIASES.get(g["away"], g["away"])}) for g in payload["games"]]
    return teams, games


def fetch_all(seasons: list[int], data_dir: Path, refresh_current: bool = True) -> None:
    """Download each season to data/season_{season}.json.

    Past seasons are skipped if already cached; the latest season is
    re-downloaded so new results are picked up.
    """
    session = requests.Session()
    session.headers["User-Agent"] = "cupodds/0.1 (personal research)"
    current_teams = fetch_teams(session)
    if not current_teams:
        raise RuntimeError(f"{BASE}/standings/now returned no teams; cannot fetch")
    abbrevs = [t.abbrev for t in current_teams]
    season_info = {s["id"]: s for s in _get("standings-season", session)["seasons"]}
    latest = max(seasons)
    for season in sorted(seasons):
        path = data_dir / f"season_{season}.json"
        if path.exists() and not (refresh_current and season == latest):
            print(f"  {season}: cached")
            continue
        if season == latest:
            teams = current_teams
        else:
            # Standings on the last day of that regular season give that year's alignment.
            if season not in season_info:
                raise RuntimeError(f"{BASE}/standings-season has no entry for season {season}")
            info = season_info[season]
            teams = fetch_teams(session, info["standingsEnd"], info["conferencesInUse"])
            if not teams:
                raise RuntimeError(f"{BASE}/standings/{info['standingsEnd']} returned no teams "
                                   f"for season {season}")
        season_abbrevs = sorted(set(abbrevs) | {t.abbrev for t in teams})
        games = fetch_season_games(season, season_abbrevs, session)
        save_json(path, teams, games)
        done = sum(g.is_final for g in games)
        print(f"  {season}: {len(games)} games ({done} final) -> {path}")
