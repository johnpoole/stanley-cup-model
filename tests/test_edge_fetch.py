import json

from cupodds import edge_fetch


def _write(path, season, fetched):
    path.write_text(json.dumps({"season": season, "game_type": 2, "fetched": fetched,
                                "teams": {"CAR": {"gp": 82}}}))


def test_skips_final_past_seasons_and_refetches_the_rest(tmp_path, monkeypatch):
    for season in (20242025, 20252026, 20262027):
        (tmp_path / f"season_{season}.json").write_text(json.dumps({"teams": [{"abbrev": "CAR"}]}))
    _write(tmp_path / "edge_20242025_2.json", 20242025, "2025-12-08")   # after season end
    _write(tmp_path / "edge_20252026_2.json", 20252026, "2026-03-01")   # mid-season copy
    _write(tmp_path / "edge_20262027_2.json", 20262027, "2026-12-08")   # current season

    fetched = []
    monkeypatch.setattr(edge_fetch, "_team_ids", lambda session: {"CAR": [12]})
    monkeypatch.setattr(edge_fetch, "_detail",
                        lambda session, ids, abbrev, season: fetched.append(season) or {})
    monkeypatch.setattr(edge_fetch, "_parse",
                        lambda data, abbrev, season: {"gp": 82, "oz_pct_es": 0.4,
                                                      "hd_sog_for": 600, "hd_sog_against": None,
                                                      "extra": {}})

    edge_fetch.fetch_edge([20242025, 20252026, 20262027], tmp_path)

    assert fetched == [20252026, 20262027]
    snaps = sorted(p.name.split("_")[1] for p in (tmp_path / "edge_snapshots").iterdir())
    assert snaps == ["20252026", "20262027"]
