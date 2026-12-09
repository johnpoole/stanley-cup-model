"""Stage 2: score the cached tables and try corrections on top of them.

Every tunable correction is scored on seasons it did not see:
  leave-one-season-out (LOSO): choose the setting on the other nine seasons
  forward: choose the setting only on earlier seasons (the first season is skipped)

Score per season = playoff log loss + rounds log loss (lower is better), the same
measure `tune-odds` uses. Correct picks per level are reported alongside.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cupodds.backtest import score_table  # noqa: E402

DIR = ROOT / "output" / "experiments"
TABLES = json.loads((DIR / "tables.json").read_text())
ACTUAL = {int(s): a for s, a in json.loads((DIR / "actual.json").read_text()).items()}
SEASONS = sorted(ACTUAL)
FRACS = [0.0, 0.25, 0.5, 0.75]
COLS = ["playoffs", "round2", "conf_final", "cup_final", "cup"]
SLOTS = {"playoffs": 16, "round2": 8, "conf_final": 4, "cup_final": 2, "cup": 1}
BASELINE = "elo_sd25"   # the settings in use before today's uncertainty change


def table(season, frac, variant):
    key = f"{season}|{frac}|{variant}"
    if key not in TABLES:
        raise KeyError(f"no cached table {key}; rerun experiments/sim_tables.py")
    return TABLES[key]


def score(tab, season, frac):
    s = score_table(tab, ACTUAL[season], season, frac, "")
    return s.playoff_logloss + s.rounds_logloss, s


# ------------------------------------------------------------- corrections

def mix(a, b, w):
    """w * a + (1 - w) * b, team by team and column by column."""
    return {t: {c: w * a[t][c] + (1 - w) * b[t][c] for c in COLS} for t in a}


def shrink_uniform(a, w):
    n = len(a)
    return {t: {c: w * a[t][c] + (1 - w) * SLOTS[c] / n for c in COLS} for t in a}


def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def temper(a, alpha):
    """Scale every team's log-odds by alpha at each level, then shift them so the level
    still holds its slots (16 playoff teams, 8 in round 2, ...). alpha < 1 softens."""
    out = {t: {} for t in a}
    for c in COLS:
        z = {t: alpha * _logit(a[t][c]) for t in a}
        lo, hi = -30.0, 30.0
        for _ in range(80):                   # bisection on the shift
            mid = (lo + hi) / 2
            total = sum(1 / (1 + math.exp(-(z[t] + mid))) for t in a)
            if total > SLOTS[c]:
                hi = mid
            else:
                lo = mid
        for t in a:
            out[t][c] = 1 / (1 + math.exp(-(z[t] + (lo + hi) / 2)))
    return out


# Each method: name -> (list of settings, function(season, frac, setting) -> table)
def methods():
    m = {}
    for v in sorted({k.split("|")[2] for k in TABLES}):
        m[v] = ([None], lambda s, f, _, v=v: table(s, f, v))
    elo_sds = [k for k in m if k.startswith("elo_sd")]
    m["elo, noise chosen"] = (elo_sds, lambda s, f, v: table(s, f, v))
    tvars = [k for k in m if k.startswith("telo_sd")]
    m["heavy tails, noise chosen"] = (tvars, lambda s, f, v: table(s, f, v))
    W = [round(x, 2) for x in np.linspace(0, 1, 11)]
    for base in ("elo_sd15", "elo_sd25", "poisson", "original_sd25", "elo_carry0.6_sd25",
                 "elo_carry0.5_sd25"):
        m[f"{base} + standings mix"] = (W, lambda s, f, w, b=base: mix(table(s, f, b),
                                                                     table(s, f, "standings"), w))
        m[f"{base} + shrink to even"] = (W, lambda s, f, w, b=base: shrink_uniform(table(s, f, b), w))
        m[f"{base} + tempering"] = ([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
                                    lambda s, f, a, b=base: temper(table(s, f, b), a))
    m["elo_sd25 + poisson mix"] = (W, lambda s, f, w: mix(table(s, f, "elo_sd25"),
                                                          table(s, f, "poisson"), w))
    # Two corrections at once: mix with standings, then temper.
    combo = [(w, a) for w in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0) for a in (0.6, 0.7, 0.8, 0.9, 1.0)]
    m["elo_sd25 + standings mix + tempering"] = (
        combo, lambda s, f, wa: temper(mix(table(s, f, "elo_sd25"), table(s, f, "standings"), wa[0]),
                                       wa[1]))
    return m


def evaluate(settings, fn, per_checkpoint: bool):
    """Returns per-season held-out scores for LOSO and forward selection, plus the
    held-out tables' SeasonScore objects for LOSO."""
    # score[setting][(season, frac)]
    cache = {}
    for st in settings:
        for s in SEASONS:
            for f in FRACS:
                cache[(repr(st), s, f)] = score(fn(s, f, st), s, f)

    def pick(train_seasons, f=None):
        fr = [f] if f is not None else FRACS
        best = min(settings, key=lambda st: np.mean([cache[(repr(st), s, x)][0]
                                                     for s in train_seasons for x in fr]))
        return best

    loso, fwd, detail, chosen = {}, {}, [], {}
    for s in SEASONS:
        others = [x for x in SEASONS if x != s]
        earlier = [x for x in SEASONS if x < s]
        vals, fvals = [], []
        for f in FRACS:
            st = pick(others, f if per_checkpoint else None)
            chosen.setdefault(f, []).append(st)
            sc, obj = cache[(repr(st), s, f)]
            vals.append(sc)
            detail.append((s, f, obj, fn(s, f, st)))
            if earlier:
                stf = pick(earlier, f if per_checkpoint else None)
                fvals.append(cache[(repr(stf), s, f)][0])
        loso[s] = float(np.mean(vals))
        if fvals:
            fwd[s] = float(np.mean(fvals))
    return loso, fwd, detail, chosen


def calib_5_20(detail):
    pairs = [(tab[t]["playoffs"], 1 if ACTUAL[s].get(t, -1) >= 0 else 0)
             for s, f, _, tab in detail for t in tab]
    sel = [(p, y) for p, y in pairs if 0.05 <= p < 0.20]
    big = [(p, y) for p, y in pairs if 0.60 <= p < 0.80]
    return (len(sel), np.mean([p for p, _ in sel]), np.mean([y for _, y in sel]),
            len(big), np.mean([p for p, _ in big]), np.mean([y for _, y in big]))


def main():
    rows = []
    base_loso = None
    for per_cp in (False, True):
        for name, (settings, fn) in methods().items():
            if per_cp and len(settings) == 1:
                continue
            label = name + (" [per checkpoint]" if per_cp else "")
            loso, fwd, detail, chosen = evaluate(settings, fn, per_cp)
            hits = np.mean([[d[2].hits_playoffs, d[2].hits_round2, d[2].hits_conf_final,
                             d[2].hits_final, d[2].hits_cup] for d in detail], axis=0)
            pl = np.mean([d[2].playoff_logloss for d in detail])
            rl = np.mean([d[2].rounds_logloss for d in detail])
            c = calib_5_20(detail)
            common = {"label": label, "loso": loso, "fwd": fwd, "hits": hits, "pl": pl, "rl": rl,
                      "calib": c, "chosen": {f: [repr(x) for x in v] for f, v in chosen.items()}}
            rows.append(common)
            if name == BASELINE and not per_cp:
                base_loso = loso
    if base_loso is None:
        raise RuntimeError(f"baseline {BASELINE} missing from the cached tables")

    def stats(r):
        d = np.array([r["loso"][s] - base_loso[s] for s in SEASONS])
        fd = np.array([r["fwd"][s] - base_loso[s] for s in r["fwd"]])
        return d.mean(), d.std(ddof=1) / math.sqrt(len(d)), int((d < 0).sum()), fd.mean()

    rows.sort(key=lambda r: np.mean(list(r["loso"].values())))
    print(f"Held-out score per season (playoff log loss + rounds log loss), {len(SEASONS)} seasons x 4 "
          f"checkpoints. Lower is better. Baseline: {BASELINE}.")
    print(f"{'method':48s} {'score':>6s} {'vs base':>8s} {'± se':>6s} {'wins':>5s} {'fwd vs':>7s} "
          f"{'PO ll':>6s} {'Rd ll':>6s}  picks 16/8/4/2/1          5-20%: pred->actual   60-80%: pred->actual")
    for r in rows:
        m, se, wins, fm = stats(r)
        h = r["hits"]
        c = r["calib"]
        print(f"{r['label']:48s} {np.mean(list(r['loso'].values())):6.4f} {m:+8.4f} {se:6.4f} "
              f"{wins:3d}/10 {fm:+7.4f} {r['pl']:6.4f} {r['rl']:6.4f}  "
              f"{h[0]:4.1f} {h[1]:3.1f} {h[2]:3.1f} {h[3]:3.1f} {h[4]:4.2f}   "
              f"n={c[0]:3d} {c[1]:5.1%}->{c[2]:5.1%}   n={c[3]:3d} {c[4]:5.1%}->{c[5]:5.1%}")
    print("\nSettings chosen (LOSO, one per held-out season) for the tuned methods:")
    for r in rows:
        ch = r["chosen"]
        if len(set(sum(ch.values(), []))) > 1 or "chosen" in r["label"] or "mix" in r["label"] \
                or "temper" in r["label"] or "shrink" in r["label"]:
            if "[per checkpoint]" in r["label"]:
                print(f"  {r['label']}: " + "; ".join(f"{f:.0%}: {sorted(set(v))}" for f, v in ch.items()))
            else:
                print(f"  {r['label']}: {sorted(set(ch[0.0]))}")
    (DIR / "results.json").write_text(json.dumps(
        [{**r, "hits": list(map(float, r["hits"])), "calib": list(map(float, r["calib"])),
          "loso": {str(k): v for k, v in r["loso"].items()},
          "fwd": {str(k): v for k, v in r["fwd"].items()}} for r in rows], indent=1, default=float))


if __name__ == "__main__":
    main()
