import numpy as np

from cupodds.xg import Records


def _records(signal_sd, n_games=40, n_teams=16, seed=0):
    rng = np.random.default_rng(seed)
    talent = rng.normal(0.5, signal_sd, n_teams)
    recs = []
    for g in range(n_games):
        day = f"2025-{10 + g // 28:02d}-{1 + g % 28:02d}"
        for t in range(n_teams):
            recs.append({"team": f"T{t:02d}", "date": day,
                         "xg": float(np.clip(talent[t] + rng.normal(0, 0.1), 0, 1)),
                         "gsax": float(rng.normal(0, 1.2))})
    return Records(recs), talent


def test_pure_noise_is_shrunk_to_nothing():
    spreads = []
    for seed in range(5):
        rec, _ = _records(signal_sd=0.0, seed=seed)
        z = rec.scores("2026-01-01", rec.teams, feature="gsax")
        spreads.append(np.std(list(z.values())))
    assert np.mean(spreads) < 0.3            # a real signal gives about 0.9-1


def test_real_signal_is_recovered():
    rec, talent = _records(signal_sd=0.04)
    z = rec.scores("2026-01-01", rec.teams, feature="xg")
    est = np.array([z[t] for t in rec.teams])
    assert np.corrcoef(est, talent)[0, 1] > 0.8


def test_no_games_before_date_gives_zero():
    rec, _ = _records(signal_sd=0.04)
    z = rec.scores("2025-01-01", rec.teams, feature="xg")
    assert all(v == 0.0 for v in z.values())
