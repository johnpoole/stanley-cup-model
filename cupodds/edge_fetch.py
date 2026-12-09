"""Download NHL EDGE team tracking stats to data/edge_{season}_2.json.

Endpoints:
  https://api.nhle.com/stats/rest/en/team                        -> team ids by abbreviation
  https://api-web.nhle.com/v1/edge/team-detail/{id}/{season}/2   -> one team's season totals

EDGE gives high-danger shots on goal for a team but not against it, so
hd_sog_against is always null.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import requests

from .nhl_api import ALIASES

TEAMS_URL = "https://api.nhle.com/stats/rest/en/team"
DETAIL_URL = "https://api-web.nhle.com/v1/edge/team-detail/{team_id}/{season}/2"
PAUSE = 0.3


def _get_json(session: requests.Session, url: str) -> dict | None:
    """JSON body, or None on 404 (team id not valid for that season)."""
    for attempt in range(3):
        resp = session.get(url, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 404:
            return None
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed with HTTP {resp.status_code} after 3 tries")


def _team_ids(session: requests.Session) -> dict[str, list[int]]:
    data = _get_json(session, TEAMS_URL)
    if not data or not data.get("data"):
        raise RuntimeError(f"{TEAMS_URL} returned no teams")
    ids: dict[str, list[int]] = {}
    for row in data["data"]:
        ids.setdefault(row["triCode"], []).append(int(row["id"]))
    return {k: sorted(v, reverse=True) for k, v in ids.items()}


def _season_abbrevs(data_dir: Path, season: int) -> list[str]:
    path = data_dir / f"season_{season}.json"
    if not path.exists():
        raise RuntimeError(f"{path} is missing. Run `python -m cupodds fetch` first so the "
                           f"team list for {season} is known.")
    return [t["abbrev"] for t in json.loads(path.read_text())["teams"]]


def _detail(session, ids: dict[str, list[int]], abbrev: str, season: int) -> dict:
    if abbrev not in ids:
        raise RuntimeError(f"No team id for {abbrev} in {TEAMS_URL}")
    for team_id in ids[abbrev]:
        data = _get_json(session, DETAIL_URL.format(team_id=team_id, season=season))
        time.sleep(PAUSE)
        if data and data.get("team", {}).get("abbrev") == abbrev:
            return data
    raise RuntimeError(f"EDGE has no {season} regular season stats for {abbrev} "
                       f"(tried ids {ids[abbrev]} at {DETAIL_URL})")


def _parse(data: dict, abbrev: str, season: int) -> dict:
    where = f"EDGE team-detail for {abbrev} {season}"
    zone = data.get("zoneTimeDetails")
    if not zone or zone.get("offensiveZoneEvPctg") is None:
        raise RuntimeError(f"{where}: no zoneTimeDetails.offensiveZoneEvPctg")
    sog = {row["locationCode"]: row for row in data.get("sogSummary") or []}
    if "high" not in sog:
        raise RuntimeError(f"{where}: no high-danger row in sogSummary")
    team = data["team"]
    skating = data.get("skatingSpeed") or {}
    shot_speed = data.get("shotSpeed") or {}
    return {
        "gp": int(team["gamesPlayed"]),
        "oz_pct_es": float(zone["offensiveZoneEvPctg"]),
        "hd_sog_for": int(sog["high"]["shots"]),
        "hd_sog_against": None,
        "extra": {
            "points": team.get("points"),
            "oz_pct_all": zone.get("offensiveZonePctg"),
            "nz_pct_all": zone.get("neutralZonePctg"),
            "dz_pct_all": zone.get("defensiveZonePctg"),
            "sog_all": sog.get("all", {}).get("shots"),
            "goals_all": sog.get("all", {}).get("goals"),
            "sog_mid": sog.get("mid", {}).get("shots"),
            "sog_long": sog.get("long", {}).get("shots"),
            "hd_goals_for": sog["high"].get("goals"),
            "distance_skated_miles": ((data.get("distanceSkated") or {}).get("total") or {})
                                     .get("imperial"),
            "bursts_over_20mph": (skating.get("burstsOver20") or {}).get("value"),
            "bursts_over_22mph": (skating.get("burstsOver22") or {}).get("value"),
            "max_speed_mph": (skating.get("speedMax") or {}).get("imperial"),
            "shot_attempts_over_90mph": (shot_speed.get("shotAttemptsOver90") or {}).get("value"),
        },
    }


def fetch_edge(seasons: list[int], data_dir: Path) -> None:
    data_dir = Path(data_dir)
    snap_dir = data_dir / "edge_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    session = requests.Session()
    session.headers["User-Agent"] = "cupodds/0.1 (personal research)"
    ids = _team_ids(session)
    latest = max(seasons)

    for season in seasons:
        path = data_dir / f"edge_{season}_2.json"
        if season != latest and path.exists():
            # Only a copy fetched after that season's regular season ended is final.
            fetched = json.loads(path.read_text())["fetched"]
            if fetched >= f"{season % 10000}-07-01":
                print(f"  {season}: cached")
                continue
        teams = {}
        for abbrev in _season_abbrevs(data_dir, season):
            key = ALIASES.get(abbrev, abbrev)
            if key in teams:
                raise RuntimeError(f"{season}: two teams map to {key}")
            teams[key] = _parse(_detail(session, ids, abbrev, season), abbrev, season)
        payload = {"season": season, "game_type": 2, "fetched": today, "teams": teams}
        text = json.dumps(payload, indent=1)
        path.write_text(text)
        (snap_dir / f"edge_{season}_2_{today}.json").write_text(text)
        oz = [t["oz_pct_es"] for t in teams.values()]
        gps = [t["gp"] for t in teams.values()]
        print(f"  {season}: {len(teams)} teams, games played {min(gps)}-{max(gps)}, "
              f"mean even-strength offensive-zone share {sum(oz) / len(oz):.3f}, "
              f"high-danger shots against: not available -> {path}")
