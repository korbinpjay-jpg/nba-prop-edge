"""
Walk-forward backtest of the stats model.

For every past game of every player the app has seen, rebuild the projection using ONLY
information available before tip-off (earlier games, opponent stats as of that date), then
compare it with what actually happened.

No historical prop lines are available on the free Odds API plan, so each game is scored at a
stand-in line: the half-point just above the player's pre-game baseline (where books usually
hang it). That tests whether the model's PROBABILITIES are accurate, not whether it beats real lines.

Three models are compared:
  full     - the app's model: recency weighting + shrinkage + matchup/minutes/home-away/rest adjustments
  baseline - recency weighting + shrinkage, no adjustments
  naive    - plain season-to-date average and standard deviation
"""
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import app

RESULTS_PATH = os.path.join(app.DATA, "backtest.json")
MARKETS = ["player_points", "player_rebounds", "player_assists", "player_threes", "player_points_rebounds_assists"]
MIN_PRIOR_GAMES = 10
STATE = {"running": False, "progress": "", "error": None}


# ---------------------------------------------------------------- probabilities (same math as the page)
def _phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def prob_over(dist, mu, var, line):
    f = math.floor(line)
    if mu <= 1e-9:
        return 0.0 if line >= 0 else 1.0
    if dist == "normal":
        sd = math.sqrt(max(var, 1e-6))
        return 1 - _phi((f + 0.5 - mu) / sd)
    if var <= mu * 1.0001:  # Poisson
        p, cdf = math.exp(-mu), 0.0
        for k in range(f + 1):
            cdf += p
            p *= mu / (k + 1)
        return max(0.0, 1 - cdf)
    r = mu * mu / (var - mu)
    q = r / (r + mu)
    p, cdf = q ** r, 0.0
    for k in range(f + 1):
        cdf += p
        p *= (k + r) / (k + 1) * (1 - q)
    return max(0.0, 1 - cdf)


# ---------------------------------------------------------------- opponent stats as of each date
def season_start_year(date_str):
    d = app.parse_time(date_str)
    return d.year if d.month >= 9 else d.year - 1


def team_snapshots(start_year):
    """date 'YYYYMMDD' -> team_stats-shaped dict built only from games BEFORE that date."""
    now = datetime.now(timezone.utc) - timedelta(hours=5)
    today = now.strftime("%Y%m%d")
    d, end = datetime(start_year, 10, 15), min(datetime(start_year + 1, 6, 30), now.replace(tzinfo=None))
    days = []
    while d < end:
        days.append(d.strftime("%Y%m%d"))
        d += timedelta(days=1)
    with ThreadPoolExecutor(max_workers=8) as pool:
        per_day = list(pool.map(lambda x: app._safe(app._scoreboard_day, x, today, default=[]), days))
    sums, snaps = {}, {}
    league_sum, league_n = {k: 0.0 for k in app.TEAM_COMPS}, 0
    for day, games in zip(days, per_day):
        # snapshot BEFORE this day's games
        teams = {}
        for tid, t in sums.items():
            n = t["n"]
            teams[tid] = {"id": tid, "name": t["name"], "n": n,
                          "for": {k: v / n for k, v in t["for"].items()},
                          "against": {k: v / n for k, v in t["against"].items()}}
        league = {k: v / league_n for k, v in league_sum.items()} if league_n else {}
        snaps[day] = {"teams": teams, "league": league}
        for g in games:
            a, b = g["teams"]
            for me, op in ((a, b), (b, a)):
                t = sums.setdefault(me["id"], {"name": me["name"], "n": 0,
                                               "for": {k: 0.0 for k in app.TEAM_COMPS},
                                               "against": {k: 0.0 for k in app.TEAM_COMPS}})
                t["n"] += 1
                for k in app.TEAM_COMPS:
                    t["for"][k] += me[k]
                    t["against"][k] += op[k]
                    league_sum[k] += me[k]
                league_n += 1
    return snaps


# ---------------------------------------------------------------- the replay
def _local_day(date_str):
    return (app.parse_time(date_str) - timedelta(hours=5)).strftime("%Y%m%d")


def replay_player(log, snaps_by_season):
    """Yield one record per (past game, market) using only pre-game information."""
    prev = log["previous"]
    out = []
    for label, games, prior_season in (("cur", log["current"], log["previous"]), ("prev", prev, [])):
        chron = list(reversed(games))  # oldest first
        for i in range(MIN_PRIOR_GAMES, len(chron)):
            g = chron[i]
            before = list(reversed(chron[:i]))  # most recent first, strictly before this game
            sliced = {"current": before, "previous": prior_season}
            snaps = snaps_by_season.get(season_start_year(g["date"]), {})
            snap = snaps.get(_local_day(g["date"]))
            ctx = {"home": g["home"], "opp_id": g.get("opp_id"), "team_stats": snap or {}, "commence": g["date"],
                   "injuries": {}, "teammates_out": [], "espn_id": None}
            for mk in MARKETS:
                parts = app.MARKETS[mk][1]
                actual = sum(g[p] for p in parts)
                full = app.build_model(sliced, mk, ctx)
                base = app.build_model(sliced, mk, None)
                if not full or not base:
                    continue
                vals = [sum(x[p] for p in parts) for x in before]
                nm = sum(vals) / len(vals)
                nv = sum((v - nm) ** 2 for v in vals) / max(len(vals) - 1, 1)
                dist = full["dist"]
                nv = max(nv, nm * 1.05, 0.25) if dist == "count" else max(nv, 4.0)
                line = math.floor(base["mu_base"]) + 0.5  # stand-in line near where books hang it
                rec = {"market": mk, "season": label, "actual": actual, "line": line, "over": actual > line}
                for name, mu, var in (("full", full["mu"], full["var"]), ("baseline", base["mu"], base["var"]),
                                      ("naive", nm, nv)):
                    rec[name] = {"mu": mu, "p_over": prob_over(dist, mu, var, line)}
                out.append(rec)
    return out


def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def apply_slope(p, a):
    return 1 / (1 + math.exp(-a * _logit(p)))


def fit_slope(ps, ys):
    """Grid-search the slope that minimizes log loss (simple and robust)."""
    lg = [_logit(p) for p in ps]
    best, best_a = float("inf"), 1.0
    for i in range(40, 131):
        a = i / 100
        ll = 0.0
        for z, y in zip(lg, ys):
            q = 1 / (1 + math.exp(-a * z))
            ll -= math.log(max(q if y else 1 - q, 1e-9))
        if ll < best:
            best, best_a = ll, a
    return best_a


def summarize(records):
    def metrics(recs, name):
        if not recs:
            return None
        n = len(recs)
        mae = sum(abs(r[name]["mu"] - r["actual"]) for r in recs) / n
        brier = sum((r[name]["p_over"] - r["over"]) ** 2 for r in recs) / n
        ll = -sum(math.log(min(max(r[name]["p_over"] if r["over"] else 1 - r[name]["p_over"], 1e-6), 1))
                  for r in recs) / n
        # calibration of the side the app would pick
        bins = [(0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 1.01)]
        cal = []
        for lo, hi in bins:
            sel = []
            for r in recs:
                p = r[name]["p_over"]
                side_p, hit = (p, r["over"]) if p >= 0.5 else (1 - p, not r["over"])
                if lo <= side_p < hi:
                    sel.append((side_p, hit))
            cal.append({"lo": lo, "hi": min(hi, 1.0), "n": len(sel),
                        "pred": sum(s for s, _ in sel) / len(sel) if sel else None,
                        "actual": sum(h for _, h in sel) / len(sel) if sel else None})
        return {"n": n, "mae": mae, "brier": brier, "logloss": ll, "calibration": cal}

    models = ("full", "baseline", "naive") + (("calibrated",) if records and "calibrated" in records[0] else ())
    out = {"overall": {m: metrics(records, m) for m in models}, "by_market": {}}
    for mk in MARKETS:
        sub = [r for r in records if r["market"] == mk]
        if sub:
            out["by_market"][mk] = {"label": app.MARKETS[mk][0], **{m: metrics(sub, m) for m in models}}
    out["base_rate_over"] = sum(r["over"] for r in records) / len(records) if records else None
    return out


def run():
    STATE.update(running=True, error=None, progress="Collecting players…")
    t0 = time.time()
    try:
        ids = [i for i in app.load_json(app.IDS_PATH, {}).values() if i]
        ids = sorted(set(ids))
        if not ids:
            raise RuntimeError("No players yet. Load the Board (or demo mode) once first.")
        STATE["progress"] = f"Loading game logs for {len(ids)} players…"
        with ThreadPoolExecutor(max_workers=8) as pool:
            logs = [l for l in pool.map(lambda i: app._safe(app.gamelog, i), ids) if l]
        years = set()
        for l in logs:
            for g in l["current"] + l["previous"]:
                years.add(season_start_year(g["date"]))
        snaps = {}
        for y in sorted(years):
            STATE["progress"] = f"Loading {y}-{(y + 1) % 100:02d} box scores for opponent stats (first run is slow)…"
            snaps[y] = team_snapshots(y)
        records = []
        for k, l in enumerate(logs):
            if k % 10 == 0:
                STATE["progress"] = f"Replaying games: player {k + 1} of {len(logs)}…"
            records.extend(replay_player(l, snaps))
        # Fit a calibration slope: p_cal = sigmoid(a * logit(p)). a < 1 shrinks overconfident probabilities toward 50%.
        STATE["progress"] = "Fitting calibration…"
        a = fit_slope([r["full"]["p_over"] for r in records], [r["over"] for r in records])
        for r in records:
            r["calibrated"] = {"mu": r["full"]["mu"], "p_over": apply_slope(r["full"]["p_over"], a)}
        res = summarize(records)
        res["calibration_slope"] = a
        res.update({"players": len(logs), "records": len(records), "ran_at": time.time(),
                    "seconds": round(time.time() - t0, 1)})
        app.save_json(RESULTS_PATH, res)
        STATE["progress"] = "Done."
    except Exception as e:
        import traceback
        traceback.print_exc()
        STATE["error"] = str(e)
        STATE["progress"] = ""
    finally:
        STATE["running"] = False


def start():
    if STATE["running"]:
        return False
    threading.Thread(target=run, daemon=True).start()
    return True


def status():
    return {**STATE, "results": app.load_json(RESULTS_PATH, None)}


if __name__ == "__main__":
    run()
    print(STATE)
    r = app.load_json(RESULTS_PATH, {})
    for m, v in (r.get("overall") or {}).items():
        if v:
            print(m, {k: round(v[k], 4) for k in ("n", "mae", "brier", "logloss")})
