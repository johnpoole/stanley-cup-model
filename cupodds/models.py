"""Plain data types shared across the package."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Team:
    abbrev: str
    name: str
    conference: str
    division: str


@dataclass(frozen=True)
class Game:
    game_id: int
    season: int          # e.g. 20262027
    game_type: int       # 2 = regular season, 3 = playoffs
    date: str            # YYYY-MM-DD
    home: str
    away: str
    home_score: int | None = None
    away_score: int | None = None
    last_period: str | None = None   # "REG", "OT" or "SO" once final

    @property
    def is_final(self) -> bool:
        return self.home_score is not None and self.away_score is not None

    @property
    def home_won(self) -> bool:
        assert self.is_final
        return self.home_score > self.away_score

    @property
    def went_to_extra_time(self) -> bool:
        return self.last_period in ("OT", "SO")
