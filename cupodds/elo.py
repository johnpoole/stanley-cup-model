"""Elo team ratings and game win probabilities.

Defaults follow the approach FiveThirtyEight published for its NHL model:
K around 6, a home-ice bonus of about 50 Elo points, a margin-of-victory
multiplier, and regressing each team a share of the way back to the mean
between seasons. All of these are knobs in EloConfig; tune them with
`cupodds evaluate`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .models import Game

MEAN_RATING = 1500.0


@dataclass
class EloConfig:
    k: float = 6.0
    home_ice: float = 50.0
    playoff_home_ice: float = 50.0
    season_carryover: float = 0.7   # keep 70%, regress 30% to the mean each summer
    extra_time_result: float = 0.6  # an OT/SO win counts as 0.6 of a win, not 1.0
    use_margin: bool = True


def win_probability(rating_a: float, rating_b: float, bonus_a: float = 0.0) -> float:
    """Probability team A beats team B (no ties; OT/SO decide every game)."""
    return 1.0 / (1.0 + 10 ** (-(rating_a + bonus_a - rating_b) / 400.0))


def margin_multiplier(goal_diff: int, elo_diff_winner: float) -> float:
    """Bigger wins move ratings more, damped when the favourite wins (autocorrelation fix)."""
    return math.log(abs(goal_diff) + 1) * (2.2 / (elo_diff_winner * 0.001 + 2.2))


@dataclass
class EloModel:
    config: EloConfig = field(default_factory=EloConfig)
    ratings: dict[str, float] = field(default_factory=dict)
    season: int | None = None

    def rating(self, team: str) -> float:
        return self.ratings.setdefault(team, MEAN_RATING)

    def new_season(self, season: int) -> None:
        if self.season is not None and season != self.season:
            c = self.config.season_carryover
            self.ratings = {t: MEAN_RATING + c * (r - MEAN_RATING) for t, r in self.ratings.items()}
        self.season = season

    def home_bonus(self, game: Game) -> float:
        return self.config.playoff_home_ice if game.game_type == 3 else self.config.home_ice

    def predict(self, game: Game) -> float:
        """Probability the home team wins."""
        return win_probability(self.rating(game.home), self.rating(game.away), self.home_bonus(game))

    def update(self, game: Game) -> float:
        """Apply one final game; returns the pre-game home win probability."""
        if game.season != self.season:
            self.new_season(game.season)
        p_home = self.predict(game)
        if not game.is_final:
            return p_home

        actual = 1.0 if game.home_won else 0.0
        if game.went_to_extra_time:
            w = self.config.extra_time_result
            actual = w if game.home_won else 1.0 - w

        mult = 1.0
        if self.config.use_margin:
            goal_diff = game.home_score - game.away_score
            elo_diff = self.rating(game.home) + self.home_bonus(game) - self.rating(game.away)
            winner_diff = elo_diff if game.home_won else -elo_diff
            mult = margin_multiplier(goal_diff, winner_diff)

        delta = self.config.k * mult * (actual - p_home)
        self.ratings[game.home] = self.rating(game.home) + delta
        self.ratings[game.away] = self.rating(game.away) - delta
        return p_home

    def fit(self, games: list[Game]) -> list[tuple[Game, float]]:
        """Run through final games in date order. Returns (game, pre-game prob) pairs."""
        history = []
        for game in sorted(games, key=lambda g: (g.date, g.game_id)):
            if game.is_final:
                history.append((game, self.update(game)))
        return history


def evaluate(history: list[tuple[Game, float]], skip_first: int = 0) -> dict[str, float]:
    """Log loss, Brier score and accuracy of pre-game predictions."""
    rows = history[skip_first:]
    if not rows:
        return {"games": 0}
    ll = brier = correct = 0.0
    for game, p in rows:
        y = 1.0 if game.home_won else 0.0
        p = min(max(p, 1e-6), 1 - 1e-6)
        ll -= y * math.log(p) + (1 - y) * math.log(1 - p)
        brier += (p - y) ** 2
        correct += (p >= 0.5) == (y == 1.0)
    n = len(rows)
    return {"games": n, "log_loss": ll / n, "brier": brier / n, "accuracy": correct / n}
